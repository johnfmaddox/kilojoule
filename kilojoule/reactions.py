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

    The gases are those of :func:`kilojoule.tables.combustion.ideal_gases`:
    the products of combustion and their dissociation, and the fuels that
    are gases at room temperature. A reaction is written as
    :func:`kilojoule.tables.combustion.parse_reaction` describes, with
    formulas or one-word names; a formula several isomers share is taken
    as the default one, with a warning, as in the combustion tables.

    Source: the NASA Glenn thermodynamic database (McBride, Zehe and
    Gordon, NASA/TP-2002-211556) as distributed with NASA CEA. The fits
    cover 200 K (or 298.15 K for most fuels) to 6000 K or more.
"""
import csv
import functools
import math

import numpy as np
from scipy.optimize import brentq

from kilojoule.tables import combustion
from kilojoule.units import Quantity

R = 8.314472  # J/(mol K), the value of NASA's fits
P_STANDARD = Quantity(1, "bar")
T_STANDARD = 298.15  # K


@functools.cache
def _fits():
    """Each gas's NASA fits: name to [(T_low, T_high, a[7], b[2]), ...]"""
    fits = {}
    with open(combustion.DATA_DIR / "nasa9.csv", encoding="utf-8") as f:
        reader = csv.reader(line for line in f if not line.startswith("#"))
        next(reader)  # column names
        for name, _formula, lo, hi, *c in reader:
            fits.setdefault(name, []).append(
                (float(lo), float(hi), np.array(c[:7], float), np.array(c[7:], float))
            )
    return fits


def gases():
    """The names of the gases reactions can include"""
    return tuple(_fits())


class _Gas:
    """One gas's ideal-gas h and s at 1 bar from NASA's fits, in J/mol and
    J/(mol K), with h on the formation basis"""

    def __init__(self, name):
        self.name = name
        self.fits = _fits()[name]
        # A fit from 300 K applies at 298.15 K too: NASA evaluates its
        # enthalpies of formation there.
        self.T_min = min(self.fits[0][0], T_STANDARD)
        self.T_max = self.fits[-1][1]

    def _evaluate(self, T, function):
        out = np.full(T.shape, np.nan)
        for i, (lo, hi, a, b) in enumerate(self.fits):
            mask = np.isnan(out) & (T >= (self.T_min if i == 0 else lo)) & (T <= hi)
            out[mask] = function(a, b, T[mask])
        return out

    def h(self, T):
        return self._evaluate(T, lambda a, b, T: R * T * (
            -a[0] / T**2 + a[1] * np.log(T) / T + a[2] + a[3] * T / 2
            + a[4] * T**2 / 3 + a[5] * T**3 / 4 + a[6] * T**4 / 5 + b[0] / T))

    def s(self, T):
        return self._evaluate(T, lambda a, b, T: R * (
            -a[0] / (2 * T**2) - a[1] / T + a[2] * np.log(T) + a[3] * T
            + a[4] * T**2 / 2 + a[5] * T**3 / 3 + a[6] * T**4 / 4 + b[1]))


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
        self.nu = combustion.resolve_reaction(
            equation, gases(), "NASA fits", stacklevel=_stacklevel
        )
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
