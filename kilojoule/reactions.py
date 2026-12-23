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
    outlets (``kj.processes.add(..., reaction=...)``, D66).
    :func:`complete` writes out complete combustion of a fuel with air.

    Source: the NASA Glenn thermodynamic database (McBride, Zehe and
    Gordon, NASA/TP-2002-211556) as distributed with NASA CEA, evaluated
    by :mod:`kilojoule._nasa`. The fits cover 200 K (or 298.15 K for most
    fuels) to 6000 K or more.
"""
import functools
import math
import re
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq

from kilojoule import _nasa, substances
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


def gases():
    """The names of the gases reactions can include: every substance in
    the registry that NASA has gas fits for"""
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


def parse_groups(reaction):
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
    """An ideal-gas reaction, for its equilibrium constant and its standard
    enthalpy, Gibbs function and entropy changes at any temperature

    :param equation: the reaction, e.g. ``"CO2 <-> CO + 1/2 O2"``, with
        ``<->``, ``<=>``, ``=`` or ``⇌`` for the arrow
    :param p0: the standard pressure Kp is defined with (Default value = 1 bar)
    :raises ValueError: if a species is not a gas kiloJoule has fits
        for, or the reaction doesn't balance

    Attributes: ``equation``; ``nu``, each gas's name and coefficient,
    negative for reactants; ``delta_nu``, the change in moles of gas;
    ``T_min`` and ``T_max``, the range every gas's fits cover;
    ``reactants`` and ``products``, the groups as written (a term, or
    terms in parentheses), each a dict of substance to coefficient.
    """

    def __init__(self, equation, p0=P_STANDARD, _stacklevel=2):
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
        return sum(float(n) * getattr(self._gases[name], prop)(T) for name, n in self.nu.items())

    def _ln_kp(self, T):
        g = self._sum(T, "h") - T * self._sum(T, "s")
        return -g / (R * T) - self.delta_nu * math.log((self.p0 / P_STANDARD).to("").magnitude)

    def delta_h(self, T):
        """The standard enthalpy of reaction at T: products minus reactants"""
        return _result(self._sum(self._kelvin(T), "h"), "kJ/kmol")  # J/mol is kJ/kmol

    def delta_s(self, T):
        """The standard entropy change at T and 1 bar"""
        return _result(self._sum(self._kelvin(T), "s"), "kJ/kmol/K")

    def delta_g(self, T):
        """The standard Gibbs function change at T and 1 bar"""
        T = self._kelvin(T)
        return _result(self._sum(T, "h") - T * self._sum(T, "s"), "kJ/kmol")

    def ln_Kp(self, T):
        """ln Kp at T, for partial pressures relative to p0"""
        return _result(self._ln_kp(self._kelvin(T)), "dimensionless")

    def Kp(self, T):
        """Kp at T, for partial pressures relative to p0"""
        return _result(np.exp(self._ln_kp(self._kelvin(T))), "dimensionless")

    def T(self, Kp=None, ln_Kp=None):
        """The temperature at which the reaction has the Kp or ln Kp given

        :raises ValueError: if ln Kp reaches the value nowhere, or more
            than once, in the range the fits cover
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
        return Quantity(root, "K")


def ln_Kp(reaction, T, p0=P_STANDARD):
    """ln Kp of a reaction at T: ``Reaction(reaction, p0).ln_Kp(T)``"""
    return Reaction(reaction, p0, _stacklevel=3).ln_Kp(T)


def Kp(reaction, T, p0=P_STANDARD):
    """Kp of a reaction at T: ``Reaction(reaction, p0).Kp(T)``"""
    return Reaction(reaction, p0, _stacklevel=3).Kp(T)


def T(reaction, Kp=None, ln_Kp=None, p0=P_STANDARD):
    """The temperature at which a reaction has the Kp or ln Kp given:
    ``Reaction(reaction, p0).T(Kp=..., ln_Kp=...)``"""
    return Reaction(reaction, p0, _stacklevel=3).T(Kp=Kp, ln_Kp=ln_Kp)


def _number(value):
    """A coefficient as a reaction writes it: ``7.5``, or ``1/3`` where a
    decimal wouldn't be exact, so the reaction still balances"""
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    text = f"{float(value):.12g}"
    return text if Fraction(text) == value else f"{value.numerator}/{value.denominator}"


def complete(fuel, air=1, p0=P_STANDARD):
    """Complete combustion of `fuel` with air, as a :class:`Reaction`:
    ``complete("C3H8", air=1.5)`` is ``C3H8 + 7.5 (O2 + 3.76 N2) -> 3 CO2
    + 4 H2O + 2.5 O2 + 28.2 N2``, with 150 % of the theoretical air

    Air is O2 + 3.76 N2, as the textbook writes it. The fuel's carbon
    burns to CO2, hydrogen to H2O and sulfur to SO2, and its nitrogen
    leaves as N2; the air beyond the theoretical leaves as O2.

    The reaction has, besides :class:`Reaction`'s attributes:
    ``fuel`` (the substance), ``air`` (the fraction of theoretical air),
    ``theoretical_O2`` (kmol of O2 per kmol of fuel, for air=1) and
    ``AF``, the air-fuel ratio by mass (kg_a/kg of fuel).

    :param fuel: a substance of C, H, O, N and S, by formula or name
    :param air: the air as a fraction of the theoretical: 1 for 100 %
        (Default value = 1)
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
