"""
    _liquids
    ~~~~~~~~
    Liquids that CoolProp does not have -- engine oil, ethylene glycol,
    glycerin, mercury, sodium and solar salt -- from cited correlations,
    at atmospheric pressure. They open through :class:`kilojoule.realfluid.Properties`::

        from kilojoule import realfluid
        from kilojoule.units import Quantity

        oil = realfluid.Properties("SAE 40 engine oil")
        T = Quantity(80, "degC")
        oil.rho(T), oil.c_p(T), oil.k(T), oil.mu(T), oil.nu(T)
        oil.alpha(T), oil.Pr(T), oil.beta(T)
        print(oil.source)        # the correlation behind each property
        realfluid.liquids()      # the names

    Each property holds over the range of temperature its source gives;
    outside it, the property raises ValueError. The liquids are treated
    as incompressible: a pressure, if given, is not used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from typing import TYPE_CHECKING

from .._uncertainty import _digits
from ..aliases import PropertyNames, keywords
from ..common import preferred_units_from_type, input_units_from_type, to_preferred
from ..references import Correlation, get as _ref
from ..units import Quantity

if TYPE_CHECKING:
    from ..mixtures import Mixture
    from ..references import Reference

__all__ = ["LiquidProperties", "liquids", "find"]

_R_NASA = 8.314472  # J/(mol K), the value NASA's fits use (as in kilojoule.solid)
_R_ZAB = 8.31451  # J/(mol K), the value Zabransky et al. (2001) use
_N_A = 6.02214076e23  # 1/mol
_BTU_PER_LB_F = 4186.8  # J/(kg K) in 1 Btu/(lb degF), IT units
_BTU_IN_PER_HR_FT2_F = 0.1442279  # W/(m K) in 1 Btu in/(hr ft^2 degF), IT units


def _fahrenheit(T):
    return (T - 273.15) * 1.8 + 32


# ---------------------------------------------------------------- mercury

def _hg_rho(T):
    """Holman and ten Seldam (1994), Eqs. (6), (8) and (9)"""
    alpha_bar = 182.3887e-6 - 1.01689e-8 * T + 2.2231e-11 * T**2 + 1.5558e-14 * T**3
    return 13595.08 / (1 + alpha_bar * (T - 273.15))


def _hg_mu(T):
    """Assael et al. (2012), Eq. (2): log10(mu/mPa s) = -a1 + a2/T"""
    return 1e-3 * 10 ** (-0.2561 + 132.29 / T)


# NSRDS-NBS 8, Table 2b, column "Mercury" (liquid), W/(m K)
_HG_K_T = (250, 273, 300, 350, 400, 500, 600, 700, 800)
_HG_K = (7.3, 7.8, 8.4, 9.2, 9.8, 10.9, 12.0, 12.7, 13.0)


def _hg_k(T):
    return np.interp(T, _HG_K_T, _HG_K)


# NASA Glenn Hg(L), 234.29 K to 600 K: c_p/R = a1/T^2 + a2/T + a3 + ... + a7 T^4
_HG_CP = (1.058325418e5, -1.993826150e3, 1.880577074e1, -5.994680920e-2,
          1.228327030e-4, -1.293155349e-7, 5.530734430e-11)
_HG_M = 200.59e-3  # kg/mol


def _hg_cp(T):
    a = _HG_CP
    cp_R = (a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2 + a[5] * T**3
            + a[6] * T**4)
    return _R_NASA * cp_R / _HG_M


# ------------------------------------------------------------ engine oils
_WATER_RHO60 = 999.017  # kg/m^3 at 60 degF and 1 atm (IAPWS-95)


def _oil_volume_ratio(T):
    """V60/Vt, the volume at 60 degF of oil filling a unit volume at T, for
    Group I oils (up to 34.9 degrees API) in the NBS Circular 154
    supplement (1925): a least-squares quadratic through its values at
    0, 10, ..., 250 degF, within 0.00008 of each"""
    x = _fahrenheit(T) - 60
    return 1 - 3.99362e-4 * x + 8.0308e-8 * x**2


def _walther(points):
    """(A, B) of log10(log10(nu + 0.7)) = A - B log10(T) through two (T, nu) points"""
    (T1, nu1), (T2, nu2) = points
    Y1, Y2 = (math.log10(math.log10(nu + 0.7)) for nu in (nu1, nu2))
    B = (Y1 - Y2) / (math.log10(T2) - math.log10(T1))
    return Y1 + B * math.log10(T1), B


class _EngineOil:
    """A mineral engine oil known by its density at 15 degC and its
    kinematic viscosities at 40 and 100 degC

    :param rho15: density at 15 degC, kg/m^3
    :param nu40: kinematic viscosity at 40 degC, mm^2/s
    :param nu100: kinematic viscosity at 100 degC, mm^2/s
    """

    def __init__(self, rho15, nu40, nu100):
        self.rho15, self.nu40, self.nu100 = rho15, nu40, nu100
        self.rho60 = rho15 / _oil_volume_ratio(288.15)  # kg/m^3 at 60 degF
        self.d = self.rho60 / _WATER_RHO60  # specific gravity at 60/60 degF
        self.A, self.B = _walther(((313.15, nu40), (373.15, nu100)))

    def rho(self, T):
        return self.rho60 * _oil_volume_ratio(T)

    def c_p(self, T):
        """Cragoe (1929), Eq. (5): c = (0.388 + 0.00045 t)/sqrt(d) Btu/(lb degF)"""
        return (0.388 + 0.00045 * _fahrenheit(T)) / math.sqrt(self.d) * _BTU_PER_LB_F

    def k(self, T):
        """Cragoe (1929), Eq. (4): K = (0.813/d)[1 - 0.0003(t - 32)] Btu in/(hr ft^2 degF)"""
        return 0.813 / self.d * (1 - 0.0003 * (_fahrenheit(T) - 32)) * _BTU_IN_PER_HR_FT2_F

    def nu(self, T):
        """the Walther equation, in mm^2/s"""
        return 10 ** 10 ** (self.A - self.B * np.log10(T)) - 0.7

    def mu(self, T):
        return self.nu(T) * 1e-6 * self.rho(T)


# Agip Cladium 120 SAE 30 CD and SAE 40 CD, as Chybowski (2023), Table 4, specifies them
_SAE30 = _EngineOil(895.0, 108.0, 12.0)
_SAE40 = _EngineOil(900.0, 160.0, 15.7)


# --------------------------------------------------------------- glycerin

def _gly_rho(T):
    """Volk and Kahler (2018), Eq. (7): rho = 1273 - 0.612 t kg/m^3, t in degC"""
    return 1273 - 0.612 * (T - 273.15)


def _gly_mu(T):
    """Cheng (2008), Eq. (22): mu = 12.100 exp((-1233 + t) t/(9900 + 70 t)) Pa s, t in degC"""
    t = T - 273.15
    return 12.100 * np.exp((-1233 + t) * t / (9900 + 70 * t))


def _gly_k(T):
    """Berger Bioucas et al. (2024), Eq. (1) and Table 2, in mW/(m K)"""
    return (402.42 - 0.81155 * T + 0.0013903 * T**2) * 1e-3


def _gly_cp(T):
    """Zabransky et al. (2001), Table 42.12.3: C/R = A1 + A2 (T/100)"""
    return _R_ZAB * (9.16889 + 5.73727 * T / 100) / 92.09e-3


# -------------------------------------------------------- ethylene glycol
_EG_TC = 719.0  # K
_EG_RHOC = 364.9589  # kg/m^3, viscosity correlation (364.959 in the conductivity one)
_EG_M = 62.06784e-3  # kg/mol
# Density at 0.1 MPa: a cubic through the values Mebelli et al. (2021a,
# Table 7; 2021b, Table 6) give from 265 K to 450 K, computed from the
# equation of state of Zhou and Lemmon; within 0.012 kg/m^3 of each.
_EG_RHO = (-1.82021705e-06, 1.48699688e-03, -1.10458742e+00, 1.35526411e+03)
# Viscosity, Mebelli et al. (2021a): Eq. (5) and Table 2; Eq. (8) and
# Table 2; Eq. (9) and Table 3
_EG_A = (4.14421e-1, 1.69125e1, 4.88979, -2.46114)
_EG_B = (-1.9572881e1, 2.1973999e2, -1.0153226e3, 2.4710125e3, -3.3751717e3, 2.4916597e3,
         -7.8726086e2, 1.4085455e1, -3.4664158e-1)
_EG_C = (2.5357387, 1.8519087, 6.9643296e-2, 1.9804739e-3, -1.5781297, -1.8187941e-1)
_EG_EPS_K = 570.9  # K, epsilon/k_B
_EG_SIGMA = 0.4482e-9  # m
# Thermal conductivity, Mebelli et al. (2021b): Eq. (3); Eq. (4) and Table 2
_EG_L0 = (-0.59047, -29.94381, 212.14796, -142.01157, 32.40568)  # Tr^0 .. Tr^4, mW/(m K)
_EG_B1 = (-7.569160e-2, 5.117180e-1, -5.127560e-1, 1.858730e-1, -2.240910e-2)
_EG_B2 = (1.013690e-1, -4.435490e-1, 4.196610e-1, -1.358010e-1, 1.467970e-2)


def _eg_rho(T):
    return np.polyval(_EG_RHO, T)


def _eg_viscosity(T, rho):
    """Mebelli et al. (2021a), Eq. (1) without the critical enhancement, in Pa s"""
    Tr, rr = T / _EG_TC, rho / _EG_RHOC
    eta0 = sum(a * Tr**i for i, a in enumerate(_EG_A))  # uPa s
    Ts = T / _EG_EPS_K
    B_star = sum(_EG_B[i] * Ts ** (-0.25 * i) for i in range(7)) \
        + _EG_B[7] * Ts**-2.5 + _EG_B[8] * Ts**-5.5
    B_eta = B_star * _N_A * _EG_SIGMA**3 / _EG_M  # m^3/kg
    c = _EG_C
    d_eta = rr ** (2 / 3) * Tr**0.5 * np.exp(
        c[0] + c[1] * rr + c[2] * rr / Tr**2 + c[3] * rr**4 / Tr**3 + c[4] * Tr + c[5] * rr**2)
    return (eta0 + B_eta * eta0 * rho + d_eta) * 1e-6


def _eg_conductivity(T, rho):
    """Mebelli et al. (2021b), Eq. (1) without the critical enhancement,
    which is negligible below 475 K, in W/(m K)"""
    Tr, rr = T / _EG_TC, rho / 364.959
    lam0 = sum(a * Tr**i for i, a in enumerate(_EG_L0))
    d_lam = 1000 * sum((b1 + b2 * Tr) * rr ** (i + 1)
                       for i, (b1, b2) in enumerate(zip(_EG_B1, _EG_B2)))
    return (lam0 + d_lam) * 1e-3


def _eg_mu(T):
    return _eg_viscosity(T, _eg_rho(T))


def _eg_k(T):
    return _eg_conductivity(T, _eg_rho(T))


def _eg_cp(T):
    """Zabransky et al. (2001), Table 42.6.3: C/R = A1 + A2 (T/100) + A3 (T/100)^2"""
    x = T / 100
    return _R_ZAB * (5.88415 + 4.37971 * x - 1.09376e-1 * x**2) / 62.07e-3


# ----------------------------------------------------------------- sodium

_NA_TC = 2503.7  # K, the critical temperature Fink and Leibowitz use


def _na_rho(T):
    """Fink and Leibowitz (1995), section 1.3, Eq. (1)"""
    return 219 + 275.32*(1 - T/_NA_TC) + 511.58*np.sqrt(1 - T/_NA_TC)


def _na_cp(T):
    """Fink and Leibowitz (1995), section 1.1, Eq. (35), kJ/(kg K) there"""
    return 1e3*(1.6582 - 8.4790e-4*T + 4.4541e-7*T**2 - 2992.6/T**2)


def _na_k(T):
    """Fink and Leibowitz (1995), section 2.1"""
    return 124.67 - 0.11381*T + 5.5226e-5*T**2 - 1.1842e-8*T**3


def _na_mu(T):
    """Fink and Leibowitz (1995), section 2.2: ln(mu/Pa s)"""
    return np.exp(-6.4406 - 0.3958*np.log(T) + 556.835/T)


# ------------------------------------------------------------- solar salt

def _salt_rho(T):
    """Zavoico (2001), section 1.6.3, with T in degC there"""
    return 2090 - 0.636*(T - 273.15)


def _salt_cp(T):
    return 1443 + 0.172*(T - 273.15)


def _salt_k(T):
    return 0.443 + 1.9e-4*(T - 273.15)


def _salt_mu(T):
    """mPa s there"""
    t = T - 273.15
    return 1e-3*(22.714 - 0.120*t + 2.281e-4*t**2 - 1.474e-7*t**3)


# ------------------------------------------------------------------ specs

@dataclass(frozen=True)
class _Liquid:
    name: str
    aliases: tuple
    description: str
    functions: dict  # property -> function of T in K, SI units
    correlations: dict = field(default_factory=dict)  # property -> Correlation


def _engine_oil(grade, oil):
    C = Correlation
    product = f"Agip Cladium 120 {grade} CD"
    spec = (f"{oil.rho15:g} kg/m^3 at 15 degC, {oil.nu40:g} and {oil.nu100:g} mm^2/s at "
            f"40 and 100 degC")
    return _Liquid(
        f"{grade} engine oil", (f"{grade} motor oil", grade, f"{grade} oil"),
        f"an {grade} mineral engine oil, unused ({product} as specified by Chybowski "
        f"(2023): {spec}), at atmospheric pressure",
        {"rho": oil.rho, "c_p": oil.c_p, "k": oil.k, "mu": oil.mu},
        {
            "rho": C("density", _ref("NBS1925"), "Group I, up to 34.9 degrees API",
                     255.37, 394.26,
                     note=f"from {oil.rho15:g} kg/m^3 at 15 degC (Chybowski 2023, Table 4), "
                          "with a quadratic through the table's values; the table "
                          "extrapolates above 203 degF (368 K)"),
            "c_p": C("specific heat", _ref("Cragoe1929"), "Eq. (5)", 273.15, 672.04, "5 %",
                     f"d = {_digits.to_places(oil.d, 4)}, the specific gravity at 60/60 degF"),
            "k": C("thermal conductivity", _ref("Cragoe1929"), "Eq. (4)", 273.15, 477.59,
                   "10 %", f"d = {_digits.to_places(oil.d, 4)}"),
            "mu": C("viscosity", _ref("ASTMD341"), "the Walther equation", 273.15, 394.26,
                    note=f"through the kinematic viscosities at 40 and 100 degC given by "
                         f"Chybowski (2023), Table 4 ({oil.nu40:g} and {oil.nu100:g} mm^2/s), "
                         "extrapolated outside them; mu = nu rho"),
        },
    )


@lru_cache(maxsize=None)
def _liquids():
    C = Correlation
    oils = tuple(_engine_oil(grade, oil) for grade, oil in (("SAE 30", _SAE30), ("SAE 40", _SAE40)))
    return oils + (
        _Liquid(
            "ethylene glycol",
            ("ethane-1,2-diol", "1,2-ethanediol", "ethanediol", "C2H6O2"),
            "ethylene glycol (ethane-1,2-diol), pure, at atmospheric pressure",
            {"rho": _eg_rho, "c_p": _eg_cp, "k": _eg_k, "mu": _eg_mu},
            {
                "rho": C("density", _ref("Mebelli2021a"), "Table 7, 0.1 MPa", 265, 450,
                         note="a cubic through the table's values, which come from the "
                              "equation of state of Zhou and Lemmon (uncertainty 0.15 % "
                              "from 260 K to 360 K)"),
                "c_p": C("specific heat", _ref("Zabransky2001"), "Table 42.6.3", 262.0,
                         493.1, "1 %"),
                "k": C("thermal conductivity", _ref("Mebelli2021b"), "Eqs. (1), (3) and (4)",
                       265, 450, "2.2 %", "with the density above"),
                "mu": C("viscosity", _ref("Mebelli2021a"), "Eqs. (1), (5) to (9)", 265, 450,
                        "4.5 %", "with the density above"),
            },
        ),
        _Liquid(
            "glycerin",
            ("glycerol", "glycerine", "propane-1,2,3-triol", "1,2,3-propanetriol", "C3H8O3"),
            "glycerin (glycerol), pure, at atmospheric pressure",
            {"rho": _gly_rho, "c_p": _gly_cp, "k": _gly_k, "mu": _gly_mu},
            {
                "rho": C("density", _ref("Volk2018"), "Eq. (7)", 273.15, 373.15, "0.03 %",
                         "checked against data from 15 to 30 degC; the authors' code "
                         "applies it from 0 to 100 degC"),
                "c_p": C("specific heat", _ref("Zabransky2001"), "Table 42.12.3", 293.1,
                         382.7, "3 %"),
                "k": C("thermal conductivity", _ref("BergerBioucas2024"),
                       "Eq. (1) and Table 2", 268, 413,
                       note="the data it fits lie within 1.64 % of it"),
                "mu": C("viscosity", _ref("Cheng2008"), "Eq. (22)", 273.15, 373.15,
                        note="as written in the supplementary code of Volk and Kahler "
                             "(2018)"),
            },
        ),
        _Liquid(
            "mercury", ("Hg", "liquid mercury"),
            "liquid mercury at atmospheric pressure",
            {"rho": _hg_rho, "c_p": _hg_cp, "k": _hg_k, "mu": _hg_mu},
            {
                "rho": C("density", _ref("Holman1994"), "Eqs. (6), (8) and (9)", 253, 573,
                         "0.02 kg/m^3 from 273 K to 323 K, more outside it"),
                "c_p": C("specific heat", _ref("McBride2002"), "Hg(L)", 234.29, 600),
                "k": C("thermal conductivity", _ref("Powell1966"),
                       "Table 2b, p. 16, column 'Mercury'", 250, 800,
                       note="straight lines between its rows"),
                "mu": C("viscosity", _ref("Assael2012"), "Eq. (2)", 234, 600, "2.1 %"),
            },
        ),
        _Liquid(
            "sodium", ("Na", "liquid sodium"),
            "liquid sodium along its saturation curve, which is close to atmospheric "
            "pressure or below it up to its boiling point, 1155 K",
            {"rho": _na_rho, "c_p": _na_cp, "k": _na_k, "mu": _na_mu},
            {
                "rho": C("density", _ref("FinkLeibowitz1995"), "section 1.3, Eq. (1)", 371, 1500,
                         "0.3 % to 700 K, 0.4 % to 1400 K"),
                "c_p": C("specific heat", _ref("FinkLeibowitz1995"), "section 1.1, Eq. (35)", 371,
                         1500, note="a polynomial within 0.3 % of the report's recommended "
                                    "values up to 1900 K"),
                "k": C("thermal conductivity", _ref("FinkLeibowitz1995"), "section 2.1", 371, 1500),
                "mu": C("viscosity", _ref("FinkLeibowitz1995"), "section 2.2", 371, 1500,
                        "3 to 5 %"),
            },
        ),
        _Liquid(
            "solar salt", ("nitrate salt", "molten nitrate salt", "60% NaNO3 40% KNO3",
                           "sodium potassium nitrate"),
            "molten nitrate salt of concentrating solar power plants, 60% sodium nitrate and "
            "40% potassium nitrate by mass, at atmospheric pressure",
            {"rho": _salt_rho, "c_p": _salt_cp, "k": _salt_k, "mu": _salt_mu},
            {
                prop: C(quantity, _ref("Zavoico2001"), "section 1.6.3", 573.15, 873.15,
                        note="it freezes between 494 K and 511 K (221 to 238 degC)")
                for prop, quantity in (("rho", "density"), ("c_p", "specific heat"),
                                       ("k", "thermal conductivity"), ("mu", "viscosity"))
            },
        ),
    )


_INDEX = None
_OILS = ["SAE 30 engine oil", "SAE 40 engine oil"]
_AMBIGUOUS = {"engineoil": _OILS, "motoroil": _OILS, "oil": _OILS, "lubricatingoil": _OILS}


def _index():
    """({key: liquid}, {formula: liquid})"""
    global _INDEX
    if _INDEX is None:
        by_key, by_formula = {}, {}
        for liquid in _liquids():
            for name in (liquid.name, *liquid.aliases):
                if _is_formula(name):
                    by_formula[name] = liquid
                else:
                    by_key[_key(name)] = liquid
        _INDEX = by_key, by_formula
    return _INDEX


def _key(name):
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _is_formula(name):
    return re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", name) is not None


def find(name: str | Mixture) -> _Liquid | None:
    """The liquid named, or None if kiloJoule has no such native liquid

    :param name: a name or alias, case and punctuation aside, or a formula
        written exactly (``"Hg"``)
    :raises ValueError: for a name that could be more than one liquid,
        such as ``"engine oil"``
    """
    if not isinstance(name, str):
        return None
    choices = _AMBIGUOUS.get(_key(name))
    if choices:
        raise ValueError(f"{name!r} could be any of " + ", ".join(repr(c) for c in choices)
                         + "; name one of them. SAE 40 is about 1.5 times as viscous as SAE 30.")
    by_key, by_formula = _index()
    return by_formula.get(name) or by_key.get(_key(name))


def liquids() -> list[str]:
    """The names of the liquids kiloJoule computes itself, which CoolProp
    doesn't have, such as glycols and engine oils::

        kj.realfluid.liquids()
        # ['SAE 30 engine oil', 'SAE 40 engine oil', 'ethylene glycol', 'glycerin',
        #  'mercury', 'sodium', 'solar salt']
        oil = kj.realfluid.Properties("SAE 40 engine oil")   # a name opens its properties
        oil.dynamic_viscosity(Quantity(80, "degC"))          # 0.0245 Pa s

    :returns: the names, each of which ``kj.realfluid.Properties`` opens
    """
    return [liquid.name for liquid in _liquids()]


_NEEDS = {"rho": ("rho",), "c_p": ("c_p",), "k": ("k",), "mu": ("mu",),
          "nu": ("mu", "rho"), "alpha": ("k", "rho", "c_p"), "Pr": ("mu", "c_p", "k"),
          "beta": ("rho",)}


class LiquidProperties(PropertyNames):
    """Properties of a liquid kiloJoule computes from cited correlations,
    at atmospheric pressure. Opened by :class:`kilojoule.realfluid.Properties`
    for the names in :func:`liquids`.

    Each method takes the temperature, as a Quantity or as a number in the
    unit system's temperature unit, positionally or as ``T=``. A pressure
    may be given too, as for realfluid's fluids, but is not used: the
    liquid is treated as incompressible. The methods are named in full
    (``density``, ``thermal_conductivity``, ...), with the short names
    of :mod:`kilojoule.aliases` (``rho``, ``k``, ...).

    :param liquid: a name from :func:`liquids`, or an alias
    :param unit_system: units of the results, and of temperatures given
        as plain numbers (Default value = "kSI_C")
    :param aliases: shortcuts for this object only (Default value = None)
    """

    _label = "realfluid.Properties"

    def __init__(self, liquid: _Liquid, unit_system: str | None = None, aliases: dict[str, str] | None = None) -> None:
        self._set_aliases(aliases)
        spec = liquid if isinstance(liquid, _Liquid) else find(liquid)
        if spec is None:
            raise ValueError(f"kiloJoule has no native liquid named {liquid!r}; "
                             f"it has {', '.join(liquids())}")
        self._spec = spec
        self.fluid = self.name = spec.name
        self.description = spec.description
        from .._setup import session_unit_system

        self.unit_system = session_unit_system("kSI_C") if unit_system is None else unit_system
        preferred_units_from_type("temperature", self.unit_system)  # an unknown system fails here

    def __repr__(self):
        return f"realfluid.Properties({self.name!r}, unit_system={self.unit_system!r})"

    @property
    def correlations(self) -> dict[str, Correlation]:
        """The :class:`~kilojoule.references.Correlation` behind each
        property, keyed ``"rho"``, ``"c_p"``, ``"k"`` and ``"mu"``"""
        return dict(self._spec.correlations)

    @property
    def references(self) -> list[Reference]:
        """The sources of this liquid's properties, as
        :class:`~kilojoule.references.Reference` objects"""
        refs = []
        for corr in self._spec.correlations.values():
            if corr.reference not in refs:
                refs.append(corr.reference)
        return refs

    def _sources_for(self, name):
        """The correlations behind property `name`, for ``kj.Sources()``"""
        from ..references._sources import symbol

        short = "rho" if name == "specific_volume" else symbol(name)
        correlations = self._spec.correlations
        return [(correlations[key].reference, key) for key in _NEEDS.get(short, ())
                if key in correlations]

    def _sources_software(self, name):
        return ("NumPy",)

    @property
    def source(self) -> str:
        """Where each property comes from, with its range of temperature"""
        lines = [f"{self.name}: {self.description}"]
        lines += [f"{p}: {c.citation}" for p, c in self._spec.correlations.items()]
        lines.append("nu = mu/rho, alpha = k/(rho c_p), Pr = mu c_p/k, "
                     "beta = -(1/rho)(d rho/dT)")
        return "\n".join(lines)

    @property
    def minimum_temperature(self) -> Quantity:
        """The lowest temperature at which every property is known"""
        low = max(c.T_min for c in self._spec.correlations.values())
        return to_preferred(Quantity(low, "K"), "temperature", self.unit_system)

    @property
    def maximum_temperature(self) -> Quantity:
        """The highest temperature at which every property is known"""
        high = min(c.T_max for c in self._spec.correlations.values())
        return to_preferred(Quantity(high, "K"), "temperature", self.unit_system)

    # ---- helpers
    def _units(self, quantity_type):
        return preferred_units_from_type(quantity_type, self.unit_system)

    def _metric(self):
        return self._units("density") == "kg/m^3"

    def _kelvin(self, args, kwargs):
        kwargs = keywords(kwargs)
        T, p = kwargs.pop("T", None), kwargs.pop("p", None)
        if kwargs:
            raise TypeError(f"{self.name}: properties depend on the temperature alone; "
                            f"not {', '.join(kwargs)}")
        for arg in args:
            if isinstance(arg, Quantity) and arg.check("[pressure]"):
                p = arg
            elif T is None:
                T = arg
            else:
                raise TypeError(f"{self.name}: give one temperature, not {T!r} and {arg!r}")
        if p is not None and not (isinstance(p, Quantity) and p.check("[pressure]")):
            raise TypeError(f"{self.name}: p must be a pressure, not {p!r}")
        if T is None:
            raise TypeError(f"{self.name}: give the temperature, e.g. .rho(T)")
        if not isinstance(T, Quantity):
            T = Quantity(T, input_units_from_type("temperature", self.unit_system))
        return np.asarray(T.to("K").magnitude, dtype=float)

    def _value(self, prop, T):
        """prop in SI units at T in K, after checking T is in range"""
        corr = self._spec.correlations[prop]
        outside = (T < corr.T_min - 1e-9) | (T > corr.T_max + 1e-9)
        if np.any(outside):
            bad = np.atleast_1d(T[outside] if T.ndim else T)
            raise ValueError(
                f"{self.name}: {corr.quantity} is known from {corr.T_min:g} K to "
                f"{corr.T_max:g} K ({corr.reference.short}), not at "
                f"{', '.join(f'{v:g}' for v in bad)} K")
        value = self._spec.functions[prop](T)
        return float(value) if np.ndim(T) == 0 else np.asarray(value, dtype=float)

    # ---- properties
    def density(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Density

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: density as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        return Quantity(self._value("rho", T), "kg/m^3").to(self._units("density"))

    def specific_volume(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Specific volume, 1/rho

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: specific volume as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        return Quantity(1 / self._value("rho", T), "m^3/kg").to(
            self._units("specific volume"))

    def isobaric_specific_heat(self, *args: Quantity | float,
                               **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Specific heat

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: specific heat as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        return Quantity(self._value("c_p", T), "J/kg/K").to(self._units("specific heat"))

    def thermal_conductivity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Thermal conductivity

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: thermal conductivity as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        return Quantity(self._value("k", T), "W/m/K").to(self._units("conductivity"))

    def dynamic_viscosity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Dynamic viscosity

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: dynamic viscosity as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        return Quantity(self._value("mu", T), "Pa*s").to(self._units("viscosity"))

    def kinematic_viscosity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Kinematic viscosity, mu/rho

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: kinematic viscosity as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        nu = Quantity(self._value("mu", T) / self._value("rho", T), "m^2/s")
        return nu if self._metric() else nu.to("ft^2/s")

    def thermal_diffusivity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Thermal diffusivity, k/(rho c_p)

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: thermal diffusivity as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        a = Quantity(self._value("k", T)
                     / (self._value("rho", T) * self._value("c_p", T)), "m^2/s")
        return a if self._metric() else a.to("ft^2/hr")

    def prandtl_number(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Prandtl number, mu c_p/k

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: Prandtl number as a dimensionless quantity
        """
        T = self._kelvin(args, kwargs)
        return Quantity(self._value("mu", T) * self._value("c_p", T) / self._value("k", T),
                        "")

    def isobaric_expansion_coefficient(self, *args: Quantity | float,
                                       **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Volumetric thermal expansion coefficient, -(1/rho)(d rho/dT)

        :param T: temperature (or ``temperature=``)
        :param p: pressure, not used (or ``pressure=``)
        :returns: the expansion coefficient as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        rho = self._value("rho", T)  # checks the range
        h = 0.01
        f = self._spec.functions["rho"]
        drho = (f(T + h) - f(T - h)) / (2 * h)
        value = -drho / rho
        value = float(value) if np.ndim(T) == 0 else value
        units = "1/K" if self._metric() else "1/delta_degF"
        return Quantity(value, "1/K").to(units)
