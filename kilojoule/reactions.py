"""
    reactions
    ~~~~~~~~~
    Equilibrium constants of ideal-gas reactions, and their standard
    enthalpy, Gibbs function and entropy changes, from each gas's Gibbs
    function as NASA's fits give it, at any temperature the fits cover.
    Nothing is interpolated from a table, so this is the recommended way
    to get Kp::

        from kilojoule import reactions

        reactions.ln_Kp("O2 <-> 2 O", T)
        reactions.Kp("CO + H2O <-> CO2 + H2", T)
        reactions.T("N2 <-> 2 N", ln_Kp=-5)   # the temperature at which ln Kp is -5

        dissociation = reactions.Reaction("CO2 <-> CO + 1/2 O2")
        dissociation.ln_Kp(T)
        dissociation.T(Kp=0.1)      # the temperature at which Kp is 0.1
        dissociation.delta_h(T)     # the enthalpy of reaction

    For ``nu_A A + nu_B B <-> nu_C C + nu_D D``,
    ``Kp = (p_C/p0)**nu_C * (p_D/p0)**nu_D / ((p_A/p0)**nu_A * (p_B/p0)**nu_B)``
    with partial pressures p and standard pressure p0, 1 bar unless the
    reaction is given another: ``Reaction(..., p0=Quantity(1, "atm"))``
    gives Kp for pressures in atm, as in textbook tables.

    A reaction can include any gas in kiloJoule's substance registry that
    NASA has fits for (:func:`gases`): more than 1,200, from the products
    of combustion and their dissociation to fuels and radicals. A
    species is written as :mod:`kilojoule.substances` describes, by a
    formula or a name with no spaces (``"isooctane"``, ``"carbon_dioxide"``);
    a formula several isomers share is taken as the default one, with an
    :class:`~kilojoule.common.AmbiguousSubstanceWarning`. Coefficients
    are whole numbers, fractions or decimals; the arrow is ``<->``,
    ``<=>``, ``=`` or ``⇌``. Ions can't be written in a reaction, since
    ``+`` separates its terms.

    A reaction's terms can be grouped in parentheses, as a stream of
    several species is written: ``"C3H8 + 5 (O2 + 3.76 N2) -> 3 CO2 +
    4 H2O + 18.8 N2"``. ``Reaction.reactants`` and ``Reaction.products``
    keep the groups, which a reacting process puts in its inlets and
    outlets (``kj.processes.add(..., reaction=...)``).
    :func:`complete` writes out complete combustion of a fuel with air.

    :func:`equilibrium` (``kj.equilibrium``) finds a mixture's chemical
    equilibrium by minimizing its Gibbs function under the element
    balances, as NASA's CEA does, and fills a state's species rows with
    it.

    Source: the NASA Glenn thermodynamic database (McBride, Zehe and
    Gordon, NASA/TP-2002-211556) as distributed with NASA CEA, evaluated
    by :mod:`kilojoule._backends._nasa`. The fits cover 200 K (or 298.15 K for most
    fuels) to 6000 K or more.
"""

from __future__ import annotations

import functools
import math
import re
from fractions import Fraction
from typing import Any, Sequence

import numpy as np
from scipy.optimize import brentq

from kilojoule import substances
from kilojoule._backends import _nasa
from kilojoule._uncertainty import _digits
from kilojoule.references import _sources
from kilojoule.tables import combustion
from kilojoule.units import Quantity

R = _nasa.R  # kJ/(kmol K), the value of NASA's fits
P_STANDARD = Quantity(1, "bar")
T_STANDARD = 298.15  # K


@functools.cache
def _gases():
    """The registry's substances with NASA gas fits, by name"""
    names = {}
    for sub in substances.all_substances():
        key = sub.nasa("g")
        if key is not None and _nasa.species(key).fits:
            names[sub.name] = sub
    return names


def gases() -> tuple[str, ...]:
    """The names of the gases a reaction can include: every substance
    kiloJoule has NASA's ideal-gas data for::

        gases = kj.reactions.gases()
        "carbon dioxide" in gases                          # True
        [name for name in gases if "octane" in name]       # ['n-octane', 'isooctane']

    :returns: the names, as the substance registry has them
    """
    return tuple(_gases())


#: a coefficient and a group in parentheses, ``5 (O2 + 3.76 N2)``
_GROUP = re.compile(r"(\d+/\d+|\d*\.\d+|\d+)?\s*\((.*)\)", re.DOTALL)


def _terms(side):
    """The terms of one side of a reaction, split at each ``+`` outside
    parentheses"""
    terms, depth, start = [], 0, 0
    for i, char in enumerate(side):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "+" and depth == 0:
            terms.append(side[start:i])
            start = i + 1
    terms.append(side[start:])
    return [term.strip() for term in terms]


def _term(term, reaction):
    """A term's species, as written, and its coefficient"""
    match = combustion._TERM.fullmatch(term)
    if match is None:
        raise ValueError(f"{term!r} in {reaction!r} is not a coefficient and a species, such as "
                         f"'2 H2O' or '1/2 O2', or a group, such as '5 (O2 + 3.76 N2)'")
    count, species = match.groups()
    return species, Fraction(count or 1)


def parse_groups(reaction: str) -> tuple[list[dict], list[dict]]:
    """A reaction's species as written, side by side and group by group

    Each term is a group of its own, and a coefficient and terms in
    parentheses, ``5 (O2 + 3.76 N2)``, one group: ``"C3H8 + 5 (O2 + 3.76
    N2) -> 3 CO2 + 4 H2O + 18.8 N2"`` gives ``([{"C3H8": 1}, {"O2": 5,
    "N2": 94/5}], [{"CO2": 3}, {"H2O": 4}, {"N2": 94/5}])``.

    :returns: ``(reactants, products)``, lists of dicts of species to a
        positive coefficient, a Fraction
    :raises ValueError: if the text isn't a reaction
    """
    sides = combustion._ARROW.split(reaction)
    if len(sides) != 2:
        raise ValueError(f"{reaction!r} needs one arrow, as in 'O2 <-> 2 O'")
    result = []
    for side in sides:
        groups = []
        for term in _terms(side):
            match = _GROUP.fullmatch(term)
            if match is not None and combustion._TERM.fullmatch(term) is None:
                factor = Fraction(match.group(1) or 1)
                group = {}
                for inner in _terms(match.group(2)):
                    species, n = _term(inner, reaction)
                    group[species] = group.get(species, 0) + factor * n
            else:
                species, n = _term(term, reaction)
                group = {species: n}
            groups.append(group)
        result.append(groups)
    return tuple(result)


def _resolve(reaction, stacklevel):
    """Each gas's name and coefficient, after checking the reaction
    balances, and the groups with each species as a registry substance"""
    nu = {}
    subs = {}
    groups = ([], [])
    for sign, side, resolved in zip((-1, 1), parse_groups(reaction), groups):
        for group in side:
            found = {}
            for species, n in group.items():
                sub = substances.get(species, stacklevel=stacklevel)
                state = sub.condensed_phase(species)
                if state is not None:  # NASA's name of a condensed phase: H2O(L)
                    raise ValueError(
                        f"{species} in {reaction!r} is {state} {sub.name}; the reactions here are "
                        f"among ideal gases, so write {sub.nasa('g') or sub.name!r}")
                if sub.name not in _gases():
                    raise ValueError(f"{species} in {reaction!r} is {sub}, which NASA has no gas "
                                     f"fits for")
                subs[sub.name] = sub
                nu[sub.name] = nu.get(sub.name, 0) + sign * n
                found[sub] = found.get(sub, 0) + n
            resolved.append(found)
    balance = {}
    for name, n in nu.items():
        sub = subs[name]
        for element, count in (sub.composition or {}).items():
            balance[element] = balance.get(element, 0) + n * Fraction(count).limit_denominator()
        if sub.charge:
            balance["charge"] = balance.get("charge", 0) + n * sub.charge
    if any(balance.values()):
        raise ValueError(f"{reaction!r} doesn't balance: " + "; ".join(
            f"{el} is {float(-n):g} short on the right" if n < 0 else
            f"{el} is {float(n):g} short on the left" for el, n in balance.items() if n))
    return {name: n for name, n in nu.items() if n}, groups


class _Gas:
    """One gas's ideal-gas h and s at 1 bar, in kJ/kmol and kJ/(kmol K),
    with h on the formation basis"""

    def __init__(self, name):
        self.name = name
        self.species = _nasa.species(_gases()[name].nasa("g"))
        self.T_min = self.species.T_min
        self.T_max = self.species.T_max

    def h(self, T):
        return self.species.h(T)

    def s(self, T):
        return self.species.s(T)


def _result(values, units):
    """A Quantity: a float for one temperature, an array for several"""
    return Quantity(float(values) if np.ndim(values) == 0 else values, units)


class Reaction:
    """A reaction between ideal gases: its equilibrium constant, and its
    standard changes in enthalpy, Gibbs function and entropy, at any
    temperature::

        reaction = kj.reactions.Reaction("CO2 <-> CO + 1/2 O2")
        K_p = reaction.Kp(Quantity(2500, "K"))

    What it has: ``equation``; ``nu``, each gas's coefficient by name,
    negative for a reactant; ``delta_nu``, the change in moles of gas;
    ``T_min`` and ``T_max``, the range of temperature every gas's data
    covers; and ``reactants`` and ``products``, the groups as written,
    each a dict of substance to coefficient.

    :param equation: the reaction, such as ``"CO2 <-> CO + 1/2 O2"``,
        with ``<->``, ``<=>``, ``=`` or ``⇌`` for the arrow
    :param p0: the standard pressure its equilibrium constant is defined
        with
    :raises ValueError: if a species isn't a gas kiloJoule has data for,
        or the reaction doesn't balance
    """

    def __init__(self, equation: str, p0: Quantity = P_STANDARD, _stacklevel: int = 2) -> None:
        if not isinstance(p0, Quantity):
            raise TypeError(f"p0 needs units, e.g. Quantity(1, 'atm'), not {p0!r}")
        self.equation = equation
        self.p0 = p0
        self.nu, (self.reactants, self.products) = _resolve(equation, stacklevel=_stacklevel + 1)
        self._gases = {name: _Gas(name) for name in self.nu}
        self.delta_nu = float(sum(self.nu.values()))
        self.T_min = Quantity(max(g.T_min for g in self._gases.values()), "K")
        self.T_max = Quantity(min(g.T_max for g in self._gases.values()), "K")

    def __repr__(self):
        p0 = "" if self.p0 == P_STANDARD else f", p0={self.p0!r}"
        return f"Reaction({self.equation!r}{p0})"

    def _kelvin(self, T):
        """T as an array of K, checked against the fits' range"""
        if not isinstance(T, Quantity):
            raise TypeError(f"T needs units, e.g. Quantity(2000, 'K'), not {T!r}")
        T = np.asarray(T.to("K").magnitude, float)
        low, high = self.T_min.magnitude, self.T_max.magnitude
        if np.any(T < low) or np.any(T > high):
            raise ValueError(
                f"the fits for {self.equation} cover {low:g} to {high:g} K, "
                f"not {T.min() if np.any(T < low) else T.max():g} K"
            )
        return T

    def _sum(self, T, prop):
        _sources.record_software("NumPy", _sources.NUMERICAL["NumPy"])
        return sum(float(n) * getattr(self._gases[name], prop)(T) for name, n in self.nu.items())

    def _ln_kp(self, T):
        g = self._sum(T, "h") - T * self._sum(T, "s")
        return -g / (R * T) - self.delta_nu * math.log((self.p0 / P_STANDARD).to("").magnitude)

    def delta_h(self, T: Quantity) -> Quantity:
        """The standard enthalpy of reaction at a temperature: the
        products' less the reactants'::

            reaction = kj.reactions.Reaction("CH4 + 2 O2 -> CO2 + 2 H2O")
            reaction.delta_h(Quantity(25, "degC"))
            # -8.0256×10⁵ kJ/kmol: the heat 1 kmol of methane gives off, with the water left as vapor

        :param T: the temperature
        :returns: the enthalpy of reaction, in kJ/kmol
        """
        return _result(self._sum(self._kelvin(T), "h"), "kJ/kmol")  # J/mol is kJ/kmol

    def delta_s(self, T: Quantity) -> Quantity:
        """The standard change in entropy at a temperature and 1 bar::

            reaction = kj.reactions.Reaction("CO2 <-> CO + 1/2 O2")
            reaction.delta_s(Quantity(2500, "K"))      # 82.65 kJ/K/kmol

        :param T: the temperature
        :returns: the change in entropy, in kJ/(kmol·K)
        """
        return _result(self._sum(self._kelvin(T), "s"), "kJ/kmol/K")

    def delta_g(self, T: Quantity) -> Quantity:
        """The standard change in the Gibbs function at a temperature and
        1 bar::

            reaction = kj.reactions.Reaction("CO2 <-> CO + 1/2 O2")
            reaction.delta_g(Quantity(2500, "K"))      # 68650 kJ/kmol, which is delta_h - T*delta_s

        :param T: the temperature
        :returns: the change in the Gibbs function, in kJ/kmol
        """
        T = self._kelvin(T)
        return _result(self._sum(T, "h") - T * self._sum(T, "s"), "kJ/kmol")

    def ln_Kp(self, T: Quantity) -> Quantity:
        """The natural logarithm of the equilibrium constant at a
        temperature::

            reaction = kj.reactions.Reaction("CO2 <-> CO + 1/2 O2")
            reaction.ln_Kp(Quantity(2500, "K"))        # -3.3027

        :param T: the temperature
        :returns: ln Kp, for partial pressures relative to the standard
            pressure
        """
        return _result(self._ln_kp(self._kelvin(T)), "dimensionless")

    def Kp(self, T: Quantity) -> Quantity:
        """The equilibrium constant at a temperature::

            reaction = kj.reactions.Reaction("CO2 <-> CO + 1/2 O2")
            reaction.Kp(Quantity(2500, "K"))                      # 0.036785
            reaction.Kp(Quantity([2000, 2500, 3000], "K"))        # [0.0013199 0.036785 0.33119]

        :param T: the temperature
        :returns: Kp, for partial pressures relative to the standard
            pressure
        """
        return _result(np.exp(self._ln_kp(self._kelvin(T))), "dimensionless")

    def T(self, Kp: float | None = None, ln_Kp: float | None = None) -> Quantity:
        """The temperature at which the reaction has a given equilibrium
        constant::

            reaction = kj.reactions.Reaction("CO2 <-> CO + 1/2 O2")
            reaction.T(Kp=0.1)        # 2704.6 K
            reaction.T(ln_Kp=-5)      # 2216.7 K

        :param Kp: the equilibrium constant
        :param ln_Kp: its natural logarithm, in place of `Kp`
        :returns: the temperature
        :raises ValueError: if the constant has the value nowhere, or
            more than once, in the range of temperature the gases' data
            covers
        """
        if (Kp is None) == (ln_Kp is None):
            raise TypeError("T() needs one of Kp=... or ln_Kp=...")
        target = np.log(Kp) if ln_Kp is None else ln_Kp
        target = float(getattr(target, "magnitude", target))
        grid = np.linspace(self.T_min.magnitude, self.T_max.magnitude, 600)
        values = self._ln_kp(grid) - target
        crossings = np.nonzero(np.sign(values[1:]) != np.sign(values[:-1]))[0]
        if len(crossings) != 1:
            raise ValueError(
                f"ln Kp of {self.equation} reaches {target:g} "
                f"{'nowhere' if not len(crossings) else f'{len(crossings)} times'} "
                f"from {grid[0]:g} to {grid[-1]:g} K "
                f"(it goes from {values[0] + target:g} to {values[-1] + target:g})"
            )
        i = crossings[0]
        root = brentq(lambda T: float(self._ln_kp(np.array(T))) - target,
                      grid[i], grid[i + 1], xtol=1e-9)
        _sources.record_software("SciPy", "solving equations")
        return Quantity(root, "K")


def ln_Kp(reaction: str, T: Quantity, p0: Quantity = P_STANDARD) -> Quantity:
    """The natural logarithm of a reaction's equilibrium constant at a
    temperature: ``Reaction(reaction, p0).ln_Kp(T)`` in one call::

        kj.reactions.ln_Kp("O2 <-> 2 O", Quantity(3000, "K"))      # -4.358

    :param reaction: the reaction, as :class:`Reaction` takes it
    :param T: the temperature
    :param p0: the standard pressure
    :returns: ln Kp
    """
    return Reaction(reaction, p0, _stacklevel=3).ln_Kp(T)


def Kp(reaction: str, T: Quantity, p0: Quantity = P_STANDARD) -> Quantity:
    """A reaction's equilibrium constant at a temperature:
    ``Reaction(reaction, p0).Kp(T)`` in one call::

        kj.reactions.Kp("CO + H2O <-> CO2 + H2", Quantity(1000, "K"))      # 1.4339
        kj.reactions.Kp("CO2 <-> CO + 1/2 O2", Quantity(2500, "K"), p0=Quantity(1, "atm"))
        # 0.036543, for partial pressures in atm; 0.036785 for pressures in bar

    :param reaction: the reaction, as :class:`Reaction` takes it
    :param T: the temperature
    :param p0: the standard pressure
    :returns: Kp
    """
    return Reaction(reaction, p0, _stacklevel=3).Kp(T)


def T(reaction: str, Kp: float | None = None, ln_Kp: float | None = None, p0: Quantity = P_STANDARD) -> Quantity:
    """The temperature at which a reaction has a given equilibrium
    constant: ``Reaction(reaction, p0).T(Kp=...)`` in one call::

        kj.reactions.T("CO2 <-> CO + 1/2 O2", Kp=0.1)      # 2704.6 K
        kj.reactions.T("N2 <-> 2 N", ln_Kp=-5)             # 5417.2 K

    :param reaction: the reaction, as :class:`Reaction` takes it
    :param Kp: the equilibrium constant
    :param ln_Kp: its natural logarithm, in place of `Kp`
    :param p0: the standard pressure
    :returns: the temperature
    """
    return Reaction(reaction, p0, _stacklevel=3).T(Kp=Kp, ln_Kp=ln_Kp)


def _number(value):
    """A coefficient as a reaction writes it: ``7.5``, or ``1/3`` where a
    decimal wouldn't be exact, so the reaction still balances"""
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    text = f"{float(value):.12g}"
    return text if Fraction(text) == value else f"{value.numerator}/{value.denominator}"


def complete(fuel: str, air: float = 1, p0: Quantity = P_STANDARD) -> Reaction:
    """The complete combustion of a fuel with air, as a reaction::

        kj.reactions.complete("C3H8", air=1.5)
        # C3H8 + 7.5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 2.5 O2 + 28.2 N2

    Air is O2 + 3.76 N2, as textbooks write it. The fuel's carbon burns
    to CO2, its hydrogen to H2O and its sulfur to SO2, and its nitrogen
    leaves as N2. The air beyond the theoretical amount leaves as O2.

    Besides what a :class:`Reaction` has, the reaction has ``fuel``, the
    substance; ``air``, the fraction of theoretical air;
    ``theoretical_O2``, the kmol of O2 per kmol of fuel with 100 % air;
    and ``AF``, the air-fuel ratio by mass.

    :param fuel: a substance of C, H, O, N and S, by formula or by name
    :param air: the air, as a fraction of the theoretical amount: 1.5 for
        150 %
    :param p0: the standard pressure, as for :class:`Reaction`
    :returns: the reaction
    :raises ValueError: for less than the theoretical air, which leaves
        CO or fuel in the products: write that reaction out
    """
    from kilojoule.units import with_substance

    sub = substances.get(fuel, stacklevel=2)
    composition = sub.composition or {}
    if not composition or set(composition) - set("CHONS"):
        raise ValueError(f"complete() burns a fuel of C, H, O, N and S; {sub.name} is "
                         f"{sub.formula or 'not one'}")
    C, H, O, N, S = (Fraction(composition.get(e, 0)).limit_denominator() for e in "CHONS")
    theoretical = C + H / 4 + S - O / 2
    if theoretical <= 0:
        raise ValueError(f"{sub.name} needs no oxygen to burn")
    air = getattr(air, "magnitude", air)
    fraction = Fraction(air).limit_denominator(10_000)  # 1.1 is 11/10, 4/3 is 4/3
    if fraction < 1:
        raise ValueError(f"air={air:g} is less than the theoretical air, so the products hold CO "
                         f"or fuel; write the reaction out, as Reaction('...')")
    a = fraction * theoretical
    products = [(C, "CO2"), (H / 2, "H2O"), (S, "SO2"), (a - theoretical, "O2"),
                (N / 2 + Fraction(376, 100) * a, "N2")]
    name = sub.formula if sub.formula and " " not in sub.formula else str(fuel).replace(" ", "_")
    equation = (f"{name} + {_number(a)} (O2 + 3.76 N2) -> "
                + " + ".join(f"{_number(n)} {species}" if n != 1 else species
                             for n, species in products if n))
    reaction = Reaction(equation, p0, _stacklevel=3)
    reaction.fuel = sub
    reaction.air = float(fraction)
    reaction.theoretical_O2 = float(theoretical)
    def molar_mass(species):
        return species.M.to(f"{species.M.units:~}").magnitude

    # kg of O2 + 3.76 N2 per kmol of O2, over the fuel's molar mass
    M_air = molar_mass(substances.get("O2")) + 3.76 * molar_mass(substances.get("N2"))
    ratio = float(a) * M_air / molar_mass(sub)
    reaction.AF = with_substance(Quantity(ratio, "kg_a/kg"), sub)
    return reaction


# ------------------------------------------------------------ equilibrium

#: the smallest mole fraction :func:`equilibrium` puts in a state's rows,
#: CEA's default for the species it prints
TRACE = 5e-6


def _atoms(states, ids):
    """kmol of each element's atoms in states `ids`, and their kg: from
    each state's N rows, or its amount (N, else m) and its substance"""
    from kilojoule.mixtures import components_of
    from kilojoule.units import to_keeping_substance

    atoms, mass = {}, 0.0

    def add(sub, kmol, where):
        nonlocal mass
        composition = sub.composition
        if not composition:
            raise ValueError(f"State {where}'s {sub.name} has no chemical formula to count its "
                             f"atoms by")
        for element, count in composition.items():
            atoms[element] = atoms.get(element, 0.0) + kmol * float(count)
        mass += kmol * sub.M.magnitude

    N = states.dict.get("N")
    for state in ids:
        state = str(state)
        rows = {key.substance: value for key, value in (N.species.items() if N else ())
                if key.state == state and isinstance(value, Quantity)}
        if rows:
            for sub, value in rows.items():
                add(sub, to_keeping_substance(value, "kmol").magnitude, state)
            continue
        sub = states._state_substance(state)
        amount = N.dict.get(state) if N else None
        m = states.dict["m"].dict.get(state) if "m" in states.dict else None
        if sub is None or not isinstance(amount, Quantity) and not isinstance(m, Quantity):
            raise ValueError(
                f"State {state} needs its atoms: N rows (N[{state!r}, 'CO2']), or a substance "
                f"and an amount, N[{state!r}] or m[{state!r}]")
        parts = components_of(sub)
        if parts is not None and any(y is None for y in parts.values()):
            raise ValueError(f"State {state} is {sub.name}, whose composition depends on the "
                             f"state; give its N rows")
        parts = parts or {sub: 1.0}
        M = sum(y * part.M.magnitude for part, y in parts.items())
        kmol = (to_keeping_substance(amount, "kmol").magnitude if isinstance(amount, Quantity)
                else to_keeping_substance(m, "kg").magnitude / M)
        for part, y in parts.items():
            add(part, kmol * y, state)
    return {element: n for element, n in atoms.items() if n > 0}, mass


def _candidates(elements, species, stacklevel):
    """The NASA gases the equilibrium is over: `species`, or every
    neutral gas made of `elements` only"""
    if species is None:
        found, seen = [], set()
        for sub in _gases().values():
            composition = sub.composition
            key = sub.nasa("g")
            if (composition and not sub.charge and key not in seen
                    and set(composition) <= set(elements)):
                seen.add(key)
                found.append(sub)
        return found
    found = []
    for name in species:
        sub = name if isinstance(name, substances.Substance) else substances.get(
            name, stacklevel=stacklevel)
        if sub.name not in _gases() or sub.charge:
            raise ValueError(f"species=: {sub} isn't a neutral gas NASA has fits for")
        extra = set(sub.composition or {}) - set(elements)
        if extra:
            raise ValueError(f"species=: {sub.name} has {', '.join(sorted(extra))}, which the "
                             f"reactants don't")
        if sub not in found:
            found.append(sub)
    return found


class Equilibrium:
    """What :func:`equilibrium` found, shown as the problem and the
    composition by a ``%%kilojoule`` cell, or by a cell that ends with it::

        amount[1, "CO2"] = Quantity(1, "kmol")      # state 1: carbon dioxide, which splits up when it's hot
        found = kj.equilibrium(1, p=Quantity(1, "atm"), T=Quantity(2500, "K"))
        found.T, found.p                            # 2500 K and 1 atm
        {substance.formula: round(float(y), 4) for substance, y in found.y.items() if y > 0.001}
        # {'CO2': 0.8149, 'CO': 0.1222, 'O2': 0.0594, 'O': 0.0035}

    :ivar state: the state the mixture is in
    :ivar T: its temperature
    :ivar p: its pressure
    :ivar N: each species' amount, by substance, largest first, traces
        included. ``y`` has the mole fractions the same way
    :ivar elements: the amount of each element's atoms, in kmol
    :ivar reactants: the states the atoms came from
    :ivar problem: ``"Tp"`` when the temperature was given, ``"hp"`` when
        the enthalpy was
    :ivar iterations: how many steps the solution took
    :ivar trace: the smallest mole fraction that was put in the state's
        entries
    """

    def __init__(self, state: str, T: Quantity, p: Quantity, N: dict, elements: dict, reactants: list | None,
                 problem: str, iterations: int, trace: float) -> None:
        self.state = state
        self.T = T
        self.p = p
        total = sum(N.values())
        order = sorted(N, key=N.get, reverse=True)
        self.N = {sub: Quantity(N[sub], "kmol") for sub in order}
        self.y = {sub: N[sub] / total for sub in order}
        self.elements = elements
        self.reactants = reactants
        self.problem = problem
        self.iterations = iterations
        self.trace = trace

    def __repr__(self):
        top = ", ".join(f"{sub.formula or sub.name}: {_digits.as_text(y, 4)}" for sub, y in list(self.y.items())[:4])
        T, p = _digits.quantity_text(self.T, 6), _digits.quantity_text(self.p, 6)
        return f"<Equilibrium of state {self.state} at {T}, {p}: {top}, …>"

    def markdown(self) -> str:
        """The problem and the composition, as Markdown with LaTeX"""
        from kilojoule.display import numeric_to_string
        from kilojoule.organization import species_latex

        source = (f"the atoms of {_and(self.reactants)}" if self.reactants
                  else "its own atoms")
        given = r"$h$ given" if self.problem == "hp" else "$T$ given"
        lines = [
            f"Chemical equilibrium of state {self.state} at $T = {numeric_to_string(self.T)}$ "
            f"and $p = {numeric_to_string(self.p)}$ ({given}), from {source}: the minimum of its "
            r"Gibbs function $G = \sum_j N_j \overline{g}_j$ over the ideal gases of "
            f"{', '.join(self.elements)} under the element balances "
            "(Gordon and McBride, NASA RP-1311).",
            "",
            r"| Species | $N$ (kmol) | $y$ |",
            "|---|---:|---:|",
        ]
        shown = [(sub, y) for sub, y in self.y.items() if y >= self.trace]
        for sub, y in shown:
            lines.append(f"| ${species_latex(sub)}$ | {_digits.as_text(self.N[sub].magnitude, 5)} | "
                         f"{_digits.as_text(y, 5)} |")
        rest = len(self.y) - len(shown)
        if rest:
            lines += ["", f"{rest} more species are below $y = {_latex_number(self.trace)}$ and "
                          f"aren't in state {self.state}'s rows."]
        return "\n".join(lines)

    __str__ = markdown

    def _repr_markdown_(self):
        return self.markdown()


def _latex_number(value):
    """5e-06 as 5 \\times 10^{-6}"""
    mantissa, _, exponent = f"{value:g}".partition("e")
    if not exponent:
        return mantissa
    power = f"10^{{{int(exponent)}}}"
    return power if mantissa == "1" else rf"{mantissa} \times {power}"


def _and(items):
    items = [str(item) for item in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def equilibrium(state: str | int, reactants: Sequence[str | int] | None = None, p: Quantity | None = None,
                T: Quantity | None = None, h: Quantity | None = None, species: Sequence[str] | None = None,
                trace: float = TRACE, table: Any = None) -> Equilibrium:
    """Find the composition of an ideal-gas mixture at chemical
    equilibrium, and fill a state's species entries with it::

        kj.equilibrium("P", reactants=["F", "A"], p=p["P"], T=T["P"])
        kj.equilibrium("P", reactants=["F", "A"], p=p["P"], h=H_in["burner"])   # adiabatic

    It works for any reaction. The atoms come from the reactant states'
    amounts, and the equilibrium is over every gas made of those
    elements, or over the `species` you name. With no reactants, the
    atoms are the state's own, so the products of a reaction shift to
    equilibrium where they are. Given `h` in place of `T`, it finds the
    temperature too.

    The state's species entries are replaced by each species down to a
    mole fraction of `trace`, and the state's substance becomes a mixture
    of them if it had none. The method is the one NASA's CEA program
    uses: the Gibbs function is made as small as the element balances
    allow (Gordon and McBride, NASA RP-1311).

    :param state: the state the mixture is in
    :param reactants: the states its atoms come from (default: the state
        itself)
    :param p: its pressure (default: the state's)
    :param T: its temperature (default: the state's, unless `h` is given)
    :param h: its enthalpy, counted from the elements, in place of `T`:
        in kJ for the whole mixture, as ``H_in["burner"]`` gives it, or
        in kJ/kg. The temperature is then the one at which the mixture
        at equilibrium has that enthalpy
    :param species: the gases to consider, by name or formula (default:
        every gas of the reactants' elements)
    :param trace: the smallest mole fraction to put in the state's
        entries
    :param table: the states table (default: ``kj.states``)
    :returns: what it found, which a ``%%kilojoule`` cell shows
    :raises ValueError: for an amount, a temperature or a pressure that's
        missing, or a state of another substance
    """
    from kilojoule import references
    from kilojoule._backends import _gibbs
    from kilojoule.mixtures import COMPOSITION_COLUMNS, Mixture
    from kilojoule.organization import _mixture_name, _rows_define
    from kilojoule.units import to_keeping_substance

    if table is None:
        import kilojoule

        table = kilojoule.states
    state = str(state)
    if isinstance(reactants, (str, int)):
        reactants = [reactants]
    sources = [str(r) for r in reactants] if reactants is not None else [state]
    if T is not None and h is not None:
        raise ValueError("equilibrium() takes T or h, not both: with h it finds T")
    current = table._state_substance(state)
    if current is not None and not _rows_define(current, state):
        raise ValueError(f"State {state} is {current.name}; give it no substance (equilibrium "
                         f"makes it kj.Mixture(species={state!r})) or that mixture")
    p = p if p is not None else table.dict["p"].dict.get(state)
    if not isinstance(p, Quantity):
        raise ValueError(f"equilibrium() needs the pressure: p=, or p[{state!r}]")
    if h is None:
        T = T if T is not None else table.dict["T"].dict.get(state)
        if not isinstance(T, Quantity):
            raise ValueError(f"equilibrium() needs T=, h=, or T[{state!r}]")
    elements, mass = _atoms(table, sources)
    if not elements:
        raise ValueError(f"{_and(sources)} hold no atoms")
    found = _candidates(elements, species, stacklevel=3)
    names = sorted(elements)
    held = {element for sub in found for element in sub.composition}
    if set(names) - held:
        raise ValueError(f"no species has {', '.join(sorted(set(names) - held))}: add one to "
                         f"species=")
    gases = [_nasa.species(sub.nasa("g")) for sub in found]
    A = np.array([[float(sub.composition.get(e, 0)) for sub in found] for e in names])
    b = np.array([elements[e] for e in names])
    ln_p = math.log(to_keeping_substance(p, "kPa").magnitude / _nasa.P0)

    def solve(T_K, ln_n=None):
        g_RT = np.array([gas.h(T_K) / (R * T_K) - gas.s(T_K) / R for gas in gases])
        return _gibbs.minimize(A, g_RT, b, ln_p, ln_n)

    if h is None:
        T_K = T.to("K").magnitude
        found_gases = [(sub, gas) for sub, gas in zip(found, gases)
                       if gas.T_min <= T_K <= gas.T_max]
        if len(found_gases) < len(found):
            found = [sub for sub, _ in found_gases]
            gases = [gas for _, gas in found_gases]
            A = np.array([[float(sub.composition.get(e, 0)) for sub in found] for e in names])
        ln_n, iterations = solve(T_K)
        problem = "Tp"
    else:
        try:
            target = to_keeping_substance(h, "kJ").magnitude
        except Exception:
            try:
                target = to_keeping_substance(h, "kJ/kg").magnitude * mass
            except Exception:
                raise ValueError(f"h= is the mixture's enthalpy in kJ (H_in['burner']) or kJ/kg; "
                                 f"got {h!r}") from None
        low = max(gas.T_min for gas in gases)
        high = min(gas.T_max for gas in gases)
        last = {"ln_n": None, "iterations": 0}

        def excess(T_K):
            ln_n, iterations = solve(T_K, last["ln_n"])
            last.update(ln_n=ln_n, iterations=last["iterations"] + iterations)
            return float(np.exp(ln_n) @ np.array([gas.h(T_K) for gas in gases])) - target

        ends = excess(low), excess(high)
        if ends[0] > 0 or ends[1] < 0:
            side = "below" if ends[0] > 0 else "above"
            raise ValueError(f"h= puts the equilibrium {side} the {low:g} to {high:g} K the "
                             f"NASA fits cover")
        T_K = brentq(excess, low, high, xtol=1e-9, rtol=1e-12)
        ln_n, _ = solve(T_K, last["ln_n"])
        iterations = last["iterations"]
        T = Quantity(T_K, "K")
        problem = "hp"
    n = np.exp(ln_n)
    total = n.sum()
    amounts = dict(zip(found, n))
    kept = {sub: value for sub, value in sorted(amounts.items(), key=lambda item: -item[1])
            if value / total >= trace}

    # the state's composition: its old rows go, the species above trace come in
    for name in COMPOSITION_COLUMNS:
        column = table.dict.get(name)
        if column is not None:
            for key in [key for key in column.species if key.state == state]:
                column.species.pop(key)
    if current is None:
        Mixture(species=state, table=table, abbreviation=_mixture_name(state))
    N = table.dict["N"]
    for sub, value in kept.items():
        N[state, sub] = Quantity(float(value), "kmol")
    N[state] = Quantity(float(sum(kept.values())), "kmol")
    table.dict["T"][state] = T
    table.dict["p"][state] = p
    _sources.record(references.get("Gordon1994"), "chemical equilibrium", kind=_sources.FORMULA)
    _sources.record(references.get("McBride2002"), "equilibrium species", "g")
    _sources.record_software("NumPy", "chemical equilibrium")
    if problem == "hp":  # the temperature with that enthalpy
        _sources.record_software("SciPy", "chemical equilibrium")
    return Equilibrium(state, T, p, amounts, {e: Quantity(elements[e], "kmol") for e in names},
                       reactants and sources, problem, iterations, trace)
