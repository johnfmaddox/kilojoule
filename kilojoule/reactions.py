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

    Source: the NASA Glenn thermodynamic database (McBride, Zehe and
    Gordon, NASA/TP-2002-211556) as distributed with NASA CEA, evaluated
    by :mod:`kilojoule._nasa`. The fits cover 200 K (or 298.15 K for most
    fuels) to 6000 K or more.
"""
import functools
import math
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


def _resolve(reaction, stacklevel):
    """Each gas's name and coefficient, after checking the reaction balances"""
    nu = {}
    subs = {}
    for species, n in combustion.parse_reaction(reaction).items():
        sub = substances.get(species, stacklevel=stacklevel)
        phase = next((label for label in sub.phases if label != "g" and sub.nasa(label) == species),
                     None)
        if phase is not None:  # NASA's name of a condensed phase: H2O(L)
            state = "liquid" if phase == "l" else "solid"
            raise ValueError(f"{species} in {reaction!r} is {state} {sub.name}; the reactions "
                             f"here are among ideal gases, so write {sub.nasa('g') or sub.name!r}")
        if sub.name not in _gases():
            raise ValueError(f"{species} in {reaction!r} is {sub}, which NASA has no gas fits for")
        subs[sub.name] = sub
        nu[sub.name] = nu.get(sub.name, 0) + n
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
    return {name: n for name, n in nu.items() if n}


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
    ``T_min`` and ``T_max``, the range every gas's fits cover.
    """

    def __init__(self, equation, p0=P_STANDARD, _stacklevel=2):
        if not isinstance(p0, Quantity):
            raise TypeError(f"p0 needs units, e.g. Quantity(1, 'atm'), not {p0!r}")
        self.equation = equation
        self.p0 = p0
        self.nu = _resolve(equation, stacklevel=_stacklevel + 1)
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
