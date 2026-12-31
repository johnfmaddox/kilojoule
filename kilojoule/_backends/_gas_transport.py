"""
    _gas_transport
    ~~~~~~~~~~~~~~
    The viscosity and thermal conductivity of gases CoolProp has no
    transport model for, such as carbon monoxide, from NASA's fits for
    dilute gases (Svehla, NASA TM-4647, 1995, as distributed with NASA
    CEA). :mod:`kilojoule.realfluid` uses them on its own::

        from kilojoule import realfluid
        from kilojoule.units import Quantity

        co = realfluid.Properties("CarbonMonoxide")
        co.mu(T=Quantity(300, "K"), p=Quantity(1, "atm"))
        print(co.source)

    The fits give the low-density limit, which the gas reaches as its
    pressure falls. kiloJoule uses them up to a density of
    :data:`DILUTE` times the critical density. Up to that density, the
    viscosity of nitrogen, oxygen, argon and methane at room temperature
    is within about 1% of the low-density value, and the conductivity
    within about 2% (3% for carbon dioxide, nearer its critical point). Denser states, liquids and two-phase states raise
    :class:`~kilojoule.common.MissingPropertyError`, and a temperature
    outside a fit's range raises ValueError.

    ``tools/build_gas_transport.py`` builds ``gas_data/nasa_transport.csv``
    from NASA's ``trans.inp``, and ``--check`` compares the fits with
    CoolProp's models where CoolProp has them.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from typing import TYPE_CHECKING

from .._uncertainty import _digits
from ..common import MissingPropertyError
from ..references import Correlation, get as _ref

if TYPE_CHECKING:
    from .._lazy import LazyModule
    from ..units import Quantity

DATA = Path(__file__).resolve().parent.parent / "gas_data" / "nasa_transport.csv"

DILUTE = 0.05
"""The highest density the fits are used at, as a fraction of the
critical density"""

# CoolProp's names for the two properties, and the factor from the fits'
# units (micropoise; microwatts per cm K) to SI (Pa s; W/(m K))
_PROPERTIES = {"V": ("viscosity", 1e-7), "C": ("thermal conductivity", 1e-4)}
_COOLPROP_SYMBOL = {"V": "V", "C": "L"}

ACCURACY = (
    "NASA states no uncertainty; where CoolProp has a reference model to compare with, at "
    "1 atm, the fits for simple gases (N2, O2, Ar, He, H2, CH4, Xe, CO2) agree with it "
    "within about 1% for viscosity and 3% for conductivity, and those for polar and "
    "many-atom gases within 7% for viscosity and 23% for conductivity"
)


@lru_cache(maxsize=None)
def _fits():
    """CoolProp fluid -> {"V" or "C": (species, basis, [(T_low, T_high, A, B, C, D)])}"""
    table = {}
    with open(DATA, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(line for line in f if not line.startswith("#"))
        for row in reader:
            if not row["coolprop"]:
                continue
            entry = table.setdefault(row["coolprop"], {}).setdefault(
                row["property"], (row["species"], row["basis"], []))
            entry[2].append(tuple(float(row[k]) for k in ("T_low", "T_high", "A", "B", "C", "D")))
    return table


def has(fluid: str, prop: str) -> bool:
    """True if NASA has a fit of `prop` ("V" or "C") for CoolProp's `fluid`"""
    return prop in _fits().get(fluid, {})


def _basis(text):
    """trans.inp's citation of a fit, ``"BICH ET AL (1990)"``, as
    ``"Bich et al. (1990)"``"""
    words = re.sub(r"(\S)\(", r"\1 (", text).title().split()
    return " ".join("et al." if w == "Al" and i and words[i - 1] == "Et" else w
                    for i, w in enumerate(words) if w != "Et" or words[i + 1:i + 2] != ["Al"])


def correlation(fluid: str, prop: str) -> Correlation:
    """The :class:`~kilojoule.references.Correlation` of `prop` ("V" or
    "C") for CoolProp's `fluid`"""
    species, basis, pieces = _fits()[fluid][prop]
    return Correlation(
        quantity=_PROPERTIES[prop][0],
        reference=_ref("Svehla1995"),
        where=f"trans.inp, {species} (fit by {_basis(basis)})",
        T_min=min(p[0] for p in pieces),
        T_max=max(p[1] for p in pieces),
        uncertainty="",
        note=f"the dilute-gas limit, used up to {DILUTE:g} times the critical density "
             f"because CoolProp has no {_PROPERTIES[prop][0]} model for {fluid}",
    )


def _evaluate(fluid, prop, T):
    """`prop` in SI units at `T` in K (a float or an array)"""
    species, basis, pieces = _fits()[fluid][prop]
    T = np.asarray(T, dtype=float)
    low, high = pieces[0][0], pieces[-1][1]
    outside = (T < low - 1e-9) | (T > high + 1e-9)
    if np.any(outside):
        bad = np.atleast_1d(T[outside] if T.ndim else T)
        raise ValueError(
            f"{fluid}: NASA's {_PROPERTIES[prop][0]} fit (Svehla, NASA TM-4647) holds from "
            f"{low:g} K to {high:g} K, not at {', '.join(f'{v:g}' for v in bad)} K")
    result = np.full(T.shape, np.nan)
    for T_low, T_high, A, B, C, D in reversed(pieces):  # the lower interval wins at a join
        inside = (T >= T_low - 1e-9) & (T <= T_high + 1e-9)
        lnT = np.log(T)
        result = np.where(inside, np.exp(A * lnT + B / T + C / T**2 + D), result)
    result = result * _PROPERTIES[prop][1]
    return float(result) if result.ndim == 0 else result


TRANSPORT = {"VISCOSITY": "V", "CONDUCTIVITY": "C", "PRANDTL": "VC"}
"""CoolProp's output names that :func:`lookup` can stand in for, and the
fits each needs"""


@lru_cache(maxsize=None)
def coolprop_lacks(CP: LazyModule, fluid: str, prop: str) -> bool:
    """True if CoolProp has no model of `prop` ("V" or "C") for `fluid`.
    Asked once per fluid, at a dilute state: with arrays, CoolProp's error
    doesn't say why."""
    try:
        T = max(300.0, CP.PropsSI("Tmin", fluid))
        CP.PropsSI(_COOLPROP_SYMBOL[prop], "T", T, "P", 1.0, fluid)
    except ValueError as e:
        return "model is not available" in str(e)
    return False


def needed(CP: LazyModule, desired: str, fluid: str) -> bool:
    """True if a PropsSI call for `desired` needs a property CoolProp has
    no model of, so :func:`lookup` should answer it"""
    return any(coolprop_lacks(CP, fluid, prop) for prop in TRANSPORT.get(desired, ""))


def lookup(CP: LazyModule, desired: str, PropsSI_args: list[Quantity | str | np.ndarray | float]) -> float | np.ndarray:
    """Viscosity, conductivity or Prandtl number for a PropsSI call that
    needs a transport model CoolProp lacks (see :func:`needed`)

    :param CP: CoolProp.CoolProp
    :param desired: CoolProp's output name: ``"VISCOSITY"``,
        ``"CONDUCTIVITY"`` or ``"PRANDTL"``
    :param PropsSI_args: the arguments of the PropsSI call
    :returns: the value in SI units, as PropsSI would give it
    :raises MissingPropertyError: when NASA has no fit either, or the
        state is not a dilute gas
    """
    fluid = PropsSI_args[-1]
    inputs = PropsSI_args[1:-1]

    def one(prop):
        if not coolprop_lacks(CP, fluid, prop):
            return CP.PropsSI(_COOLPROP_SYMBOL[prop], *inputs, fluid)
        what = _PROPERTIES[prop][0]
        if not has(fluid, prop):
            raise MissingPropertyError(
                f"CoolProp has no {what} model for {fluid}, and kiloJoule has no other "
                "public source for it yet")
        _check_dilute(CP, fluid, inputs, what)
        return _evaluate(fluid, prop, CP.PropsSI("T", *inputs, fluid))

    if desired == "VISCOSITY":
        return one("V")
    if desired == "CONDUCTIVITY":
        return one("C")
    if desired == "PRANDTL":
        c_p = CP.PropsSI("CPMASS", *inputs, fluid)
        return one("V") * c_p / one("C")
    raise ValueError(f"no NASA fit stands in for {desired}")


def _check_dilute(CP, fluid, inputs, what):
    pairs = dict(zip(inputs[::2], inputs[1::2]))
    if "Q" in pairs and np.any(np.asarray(pairs["Q"], dtype=float) < 1):
        raise MissingPropertyError(
            f"kiloJoule has {what} for {fluid} only as a gas (NASA's dilute-gas fit, since "
            f"CoolProp has no {what} model for it), not for a liquid or a two-phase mixture "
            "(quality below 1)")
    rho = np.asarray(CP.PropsSI("D", *inputs, fluid), dtype=float)
    limit = DILUTE * CP.PropsSI("rhocrit", fluid)
    if np.any(rho > limit):
        densest = float(np.max(rho))
        raise MissingPropertyError(
            f"kiloJoule has {what} for {fluid} only for a dilute gas, up to "
            f"{_digits.as_text(limit, 4)} kg/m^3 ({DILUTE:g} times the critical density), from NASA's "
            f"dilute-gas fit, since CoolProp has no {what} model for it. This state's "
            f"density is {_digits.as_text(densest, 4)} kg/m^3.")


def correlations(CP: LazyModule, fluid: str) -> dict[str, Correlation]:
    """The NASA fits realfluid uses for CoolProp's `fluid`, keyed "mu"
    and "k": those it has for properties CoolProp has no model of"""
    return {key: correlation(fluid, prop) for prop, key in (("V", "mu"), ("C", "k"))
            if has(fluid, prop) and coolprop_lacks(CP, fluid, prop)}
