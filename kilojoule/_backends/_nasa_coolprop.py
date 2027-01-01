"""
    _nasa_coolprop
    ~~~~~~~~~~~~~~
    A gas from NASA's fits, carried below the 298.15 K where they start by
    the ideal-gas part of CoolProp's equation of state for it.

    NASA's 2002 data starts at 298.15 or 300 K for many fuels and
    refrigerants (propane, ethane, benzene, R14). CoolProp's equation of
    state for a fluid has an ideal-gas part, a fit of its c_p at zero
    pressure, which holds well below that. For the gases both have, the
    registry says ``"nasa+coolprop"`` (``ideal_gas`` in
    :mod:`kilojoule.substances`): hydrocarbons and refrigerants mostly,
    and gases such as hydrogen sulfide and sulfur dioxide.

    From 298.15 K up every value is NASA's. Below it, h and s are NASA's at
    298.15 K plus CoolProp's change from there, so neither has a step, and
    c_p is CoolProp's, which is within 1 % of NASA's at 298.15 K for
    every one of these gases.

    Temperature range: down to the lowest temperature of CoolProp's
    equation of state, usually the triple point (85.5 K for propane). Three
    gases stop sooner (:data:`LOWEST`).

    How good the values are: c_p was compared with published values over
    the range, the statistical calculations the NIST Chemistry WebBook
    (SRD 69) lists, and for small molecules with the c_p that follows from
    their vibration frequencies. They agree within 1.5 %, most within
    0.5 %. Ethylene oxide agrees with its frequencies but is 1.9 % above the
    WebBook's c_p at 273 K, where NASA's fit is high as well. Cyclohexane,
    cyclopropane, deuterium, n-octane and R116 haven't been compared.
"""

from __future__ import annotations

import functools

import numpy as np

from . import _nasa

T_JOIN = _nasa.T_STANDARD  # K, NASA's at and above it

#: CoolProp's name of a gas whose ideal-gas part drifts away from published values at low temperature -> the
#: lowest temperature (K) it's used at. Its c_p is 3.2 % low for 1-butene at 100 K, 5.5 % for R1123 at 195 K and
#: 3.3 % for vinyl chloride at 135 K, and within 1.2 % down to these temperatures
LOWEST = {"1-Butene": 200.0, "R1123": 260.0, "VinylChloride": 225.0}

_P = 1e-6  # kPa: a gas for every fluid. The ideal-gas part's c_p and h, and its change of s, don't depend on it


@functools.lru_cache(maxsize=None)
def _state(key):
    import CoolProp

    return CoolProp.AbstractState("HEOS", key)


def _part(key, method, T):
    """CoolProp's ideal-gas c_p (``"cp"``), h or s of the fluid `key` at each
    temperature of a one-dimensional array, molar, with its own zeros"""
    import CoolProp

    state = _state(key)
    read = {"cp": state.cp0molar, "h": state.hmolar_idealgas, "s": state.smolar_idealgas}[method]
    values = np.empty(len(T))
    for i, t in enumerate(T):
        state.update(CoolProp.DmolarT_INPUTS, _P*1000/(_nasa.R*t), t)
        values[i] = read()
    return values


class IdealGas(_nasa.IdealGas):
    """An ideal gas of NASA's down to 298.15 K, and of CoolProp's below it,
    with the interface of :class:`kilojoule._backends._nasa.IdealGas`

    :param name: NASA's species
    :param key: CoolProp's name of the same fluid

    ``below`` says whether the last state asked for was below 298.15 K.
    """

    _data = "NASA's fits, and CoolProp's below 298.15 K,"

    def __init__(self, name: str, key: str) -> None:
        super().__init__(name)
        self.key = key
        self.below = False
        self.T_min = max(float(_state(key).Tmin()), LOWEST.get(key, 0.0))

    def _sum(self, method, T):
        T = np.asarray(T, float)
        low = T < T_JOIN
        if not np.any(low):
            return super()._sum(method, T)
        total = np.array(super()._sum(method, np.where(low, T_JOIN, T)), float)
        part = _part(self.key, method, np.append(T[low], T_JOIN))
        total[low] = part[:-1] if method == "cp" else total[low] + part[:-1] - part[-1]
        return total

    def _check(self, T):
        T = super()._check(T)
        self.below = bool(np.any(T < T_JOIN))
        return T

    def _solve_T(self, f, df, target, what):
        T = super()._solve_T(f, df, target, what)
        self.below = bool(np.any(np.less(T, T_JOIN)))
        return T
