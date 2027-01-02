"""
    _nasa
    ~~~~~
    kiloJoule's native ideal-gas backend: NASA's 9-coefficient fits,
    evaluated directly, for every species of the NASA Glenn database
    (McBride, Zehe and Gordon, NASA/TP-2002-211556, as distributed with
    NASA CEA), and ideal-gas mixtures of them such as air.

    Values are plain floats or numpy arrays in K, kPa, kJ/kmol and
    kJ/(kmol K); the property modules add units. Enthalpy includes the
    enthalpy of formation (NASA's basis) and entropy is absolute; the
    property modules apply reference states on top.

    ::

        from kilojoule import _nasa

        air = _nasa.IdealGas.of("air")
        air.h_molar(1000.0)                  # kJ/kmol
        air.s_molar(1000.0, 500.0)           # at 500 kPa
        air.T_from_h_molar(20000.0)
        air.T_from_s_molar(220.0, 100.0)

    Temperature range: each species' fits as NASA gives them, with two
    extensions. A fit from 300 K also applies down to 298.15 K, where
    NASA evaluates the enthalpy of formation. A first fit with constant
    c_p = 5/2 R (helium and the other monatomic gases NASA lists that
    way) holds at any temperature the ideal-gas model does, and is used
    from 10 K. Outside the range, a ValueError says what it is.

    Built by ``tools/build_substances.py`` into
    ``kilojoule/substance_data/nasa9.csv``.
"""

from __future__ import annotations

import csv
import functools
from importlib import resources

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..mixtures import Mixture
    from ..substances import Substance

R = 8.314472  # kJ/(kmol K), the value NASA's fits were made with
P0 = 100.0  # kPa, the standard-state pressure of the fits
T_STANDARD = 298.15  # K
T_MONATOMIC = 10.0  # K, the lowest temperature of a constant-c_p fit
_MONATOMIC = (0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0)


class Species:
    """One NASA species: its fits, molar mass and enthalpy of formation

    Attributes: ``name`` (NASA's), ``condensed``, ``M`` (kg/kmol), ``hf``
    (kJ/kmol at 298.15 K), ``fits`` [(T_low, T_high, a[7], b[2])],
    ``T_min`` and ``T_max`` (K; NaN for a species with no fit).
    """

    def __init__(self, name: str, condensed: bool, M: float, hf: float, fits: list[tuple[float, float, tuple, tuple]],
                 T_assigned: float | None = None) -> None:
        self.name = name
        self.condensed = condensed
        self.M = M
        self.hf = hf
        self.fits = fits
        self.T_assigned = T_assigned
        if fits:
            low = fits[0][0]
            if tuple(fits[0][2]) == _MONATOMIC and not condensed:
                low = T_MONATOMIC
            elif not condensed:
                low = min(low, T_STANDARD)
            self.T_min, self.T_max = low, fits[-1][1]
        else:
            self.T_min = self.T_max = float("nan")
        self._bounds = np.array([lo for lo, *_ in fits[1:]])
        self._a = np.array([a for _, _, a, _ in fits]) if fits else np.empty((0, 7))
        self._b = np.array([b for _, _, _, b in fits]) if fits else np.empty((0, 2))

    def __repr__(self):
        return f"<NASA species {self.name}, {self.T_min:g} to {self.T_max:g} K>"

    def _coefficients(self, T):
        """T as an array, checked against the range, and each value's a and b"""
        if not self.fits:
            raise ValueError(f"NASA's {self.name} has no fits, only an enthalpy of "
                             f"formation at {self.T_assigned:g} K")
        T = np.asarray(T, float)
        if np.any(np.isnan(T)):
            raise ValueError(f"a temperature for {self.name} is NaN")
        if np.any(T < self.T_min - 1e-9) or np.any(T > self.T_max + 1e-9):
            bad = T.min() if np.any(T < self.T_min - 1e-9) else T.max()
            raise ValueError(f"NASA's fits for {self.name} cover {self.T_min:g} to "
                             f"{self.T_max:g} K, not {bad:g} K")
        i = np.searchsorted(self._bounds, T, side="right")
        return T, self._a[i], self._b[i]

    def cp(self, T: float | np.ndarray) -> float | np.ndarray:
        """Molar c_p at T, kJ/(kmol K)"""
        T, a, _ = self._coefficients(T)
        a = np.moveaxis(a, -1, 0)
        return R * (a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2
                    + a[5] * T**3 + a[6] * T**4)

    def h(self, T: float | np.ndarray) -> float | np.ndarray:
        """Molar enthalpy at T, kJ/kmol, including the enthalpy of formation"""
        T, a, b = self._coefficients(T)
        a, b = np.moveaxis(a, -1, 0), np.moveaxis(b, -1, 0)
        return R * T * (-a[0] / T**2 + a[1] * np.log(T) / T + a[2] + a[3] * T / 2
                        + a[4] * T**2 / 3 + a[5] * T**3 / 4 + a[6] * T**4 / 5 + b[0] / T)

    def s(self, T: float | np.ndarray) -> float | np.ndarray:
        """Absolute molar entropy at T and 1 bar, kJ/(kmol K)"""
        T, a, b = self._coefficients(T)
        a, b = np.moveaxis(a, -1, 0), np.moveaxis(b, -1, 0)
        return R * (-a[0] / (2 * T**2) - a[1] / T + a[2] * np.log(T) + a[3] * T
                    + a[4] * T**2 / 2 + a[5] * T**3 / 3 + a[6] * T**4 / 4 + b[1])


@functools.cache
def _species():
    path = resources.files("kilojoule").joinpath("substance_data", "nasa9.csv")
    rows = {}
    with path.open(encoding="utf-8") as f:
        reader = csv.reader(line for line in f if not line.startswith("#"))
        next(reader)
        for name, phase, M, hf, lo, hi, *c in reader:
            entry = rows.setdefault(name, [phase == "c", float(M), float(hf), [], None])
            if c[0] == "":
                entry[4] = float(lo)
            else:
                values = [float(x) for x in c]
                entry[3].append((float(lo), float(hi), tuple(values[:7]), tuple(values[7:])))
    return {name: Species(name, condensed, M, hf, fits, T_assigned)
            for name, (condensed, M, hf, fits, T_assigned) in rows.items()}


def species(name: str) -> Species:
    """The NASA species of that name

    :raises KeyError: if NASA has no such species
    """
    try:
        return _species()[name]
    except KeyError:
        raise KeyError(f"NASA's database has no species {name!r}") from None


def _solve(f, df, target, low, high, what):
    """T at which the increasing function f reaches target, by Newton's
    method kept inside a bracket, elementwise"""
    target = np.asarray(target, float)
    shape = target.shape
    target = target.ravel()
    f_low, f_high = f(np.full(target.shape, low)), f(np.full(target.shape, high))
    if np.any(target < f_low) or np.any(target > f_high):
        bad = target[(target < f_low) | (target > f_high)][0]
        raise ValueError(f"{what} {bad:g} is outside the range of the fits, "
                         f"{f_low.flat[0]:g} to {f_high.flat[0]:g} ({low:g} to {high:g} K)")
    a, b = np.full(target.shape, low), np.full(target.shape, high)
    T = low + (target - f_low) / np.where(f_high > f_low, f_high - f_low, 1) * (high - low)
    for _ in range(100):
        r = f(T) - target
        if np.all(np.abs(r) <= 1e-11 * np.maximum(1.0, np.abs(target))):
            break
        a = np.where(r < 0, T, a)
        b = np.where(r > 0, T, b)
        step = T - r / df(T)
        T = np.where((step > a) & (step < b), step, (a + b) / 2)
    return T.reshape(shape) if shape else float(T[0])


def _float(value):
    return float(value) if np.ndim(value) == 0 else value


class IdealGas:
    """An ideal gas, pure or a mixture of NASA species at fixed mole
    fractions, in K, kPa, kJ/kmol and kJ/(kmol K)

    :param components: NASA species name, or dict of species names to
        mole fractions (normalized here)
    """

    _data = "NASA's fits"  # how an error names what the values come from

    def __init__(self, components: str | dict[str, float]) -> None:
        if isinstance(components, str):
            components = {components: 1.0}
        total = sum(components.values())
        if total <= 0:
            raise ValueError("an ideal-gas mixture needs a positive amount of something")
        self.y = {name: x / total for name, x in components.items() if x}
        self.species = {name: species(name) for name in self.y}
        for sp in self.species.values():
            if sp.condensed:
                raise ValueError(f"NASA's {sp.name} is a condensed phase, not a gas")
            if not sp.fits:
                raise ValueError(f"NASA's {sp.name} has no fits, only an enthalpy of "
                                 f"formation at {sp.T_assigned:g} K")
        self.M = sum(x * self.species[n].M for n, x in self.y.items())
        self.R = R / self.M  # kJ/(kg K)
        self.T_min = max(sp.T_min for sp in self.species.values())
        self.T_max = min(sp.T_max for sp in self.species.values())
        self._mixing = -R * sum(x * np.log(x) for x in self.y.values())  # kJ/(kmol K)

    @classmethod
    def of(cls, substance: str | Mixture | Substance) -> IdealGas:
        """The ideal gas of a registry substance: its NASA gas, or for a
        mixture such as air, its components

        :param substance: a :class:`~kilojoule.substances.Substance` or a
            name, formula or identifier
        :raises ValueError: if NASA has no gas for the substance
        """
        from .. import substances

        sub = substances.get(substance, stacklevel=2)
        if sub.components:
            return cls(dict(sub.components))
        gas = sub.nasa("g")
        if gas is None:
            raise ValueError(f"NASA's database has no gas for {sub}")
        return cls(gas)

    def __repr__(self):
        if len(self.y) == 1:
            return f"IdealGas({next(iter(self.y))!r})"
        return f"IdealGas({self.y!r})"

    def _sum(self, method, T):
        return sum(x * getattr(self.species[n], method)(T) for n, x in self.y.items())

    def _check(self, T):
        T = np.asarray(T, float)
        if np.any(T < self.T_min - 1e-9) or np.any(T > self.T_max + 1e-9):
            bad = T.min() if np.any(T < self.T_min - 1e-9) else T.max()
            raise ValueError(f"{self._data} for {self} cover {self.T_min:g} to "
                             f"{self.T_max:g} K, not {bad:g} K")
        return T

    def cp_molar(self, T: float | np.ndarray) -> float | np.ndarray:
        """c_p, kJ/(kmol K)"""
        return _float(self._sum("cp", self._check(T)))

    def cv_molar(self, T: float | np.ndarray) -> float | np.ndarray:
        """c_v = c_p - R, kJ/(kmol K)"""
        return _float(self._sum("cp", self._check(T)) - R)

    def gamma(self, T: float | np.ndarray) -> float | np.ndarray:
        """c_p/c_v"""
        cp = self._sum("cp", self._check(T))
        return _float(cp / (cp - R))

    def h_molar(self, T: float | np.ndarray) -> float | np.ndarray:
        """Enthalpy, kJ/kmol, including the enthalpy of formation"""
        return _float(self._sum("h", self._check(T)))

    def u_molar(self, T: float | np.ndarray) -> float | np.ndarray:
        """Internal energy h - R T, kJ/kmol"""
        T = self._check(T)
        return _float(self._sum("h", T) - R * T)

    def so_molar(self, T: float | np.ndarray) -> float | np.ndarray:
        """Entropy at 1 bar, kJ/(kmol K), with the entropy of mixing"""
        return _float(self._sum("s", self._check(T)) + self._mixing)

    def s_molar(self, T: float | np.ndarray, p: float | np.ndarray) -> float | np.ndarray:
        """Entropy at T and p (kPa), kJ/(kmol K)"""
        p = np.asarray(p, float)
        if np.any(p <= 0):
            raise ValueError(f"an ideal gas's entropy needs a positive pressure, not {p.min():g} kPa")
        return _float(self._sum("s", self._check(T)) + self._mixing - R * np.log(p / P0))

    def T_from_h_molar(self, h: float | np.ndarray) -> float | np.ndarray:
        """The temperature at which the molar enthalpy is h"""
        return self._solve_T(lambda T: self._sum("h", T), lambda T: self._sum("cp", T), h,
                             "a molar enthalpy of")

    def T_from_u_molar(self, u: float | np.ndarray) -> float | np.ndarray:
        """The temperature at which the molar internal energy is u"""
        return self._solve_T(lambda T: self._sum("h", T) - R * T,
                             lambda T: self._sum("cp", T) - R, u, "a molar internal energy of")

    def T_from_s_molar(self, s: float | np.ndarray, p: float | np.ndarray) -> float | np.ndarray:
        """The temperature at which the molar entropy at p (kPa) is s"""
        target = np.asarray(s, float) - self._mixing + R * np.log(np.asarray(p, float) / P0)
        return self._solve_T(lambda T: self._sum("s", T), lambda T: self._sum("cp", T) / T,
                             target, "an entropy at 1 bar of")

    def p_from_s_molar(self, s: float | np.ndarray, T: np.ndarray) -> float | np.ndarray:
        """The pressure (kPa) at which the molar entropy at T is s"""
        T = self._check(T)
        return _float(P0 * np.exp((self._sum("s", T) + self._mixing - np.asarray(s, float)) / R))

    def _solve_T(self, f, df, target, what):
        return _solve(f, df, target, self.T_min, self.T_max, f"{what}")
