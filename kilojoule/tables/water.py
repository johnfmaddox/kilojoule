"""
    water
    ~~~~~
    Deprecated. This module held a textbook's table of saturated water,
    which is under copyright, so kiloJoule no longer ships it. Its
    functions now answer from :mod:`kilojoule.realfluid` (CoolProp's
    IAPWS equations for water), with the same names and units, and
    importing it warns with
    :class:`~kilojoule.common.KilojouleDeprecationWarning`. ``_f`` is
    the saturated liquid and ``_g`` the saturated vapor.

    ======================  ==============================  ===========
    Function                Property at saturation          Unit
    ======================  ==============================  ===========
    ``p_sat(T)``            saturation pressure             bar
    ``v_f(T)``, ``v_g(T)``  specific volume                 m^3/kg
    ``h_fg(T)``             enthalpy of vaporization        kJ/kg
    ``cp_f(T)``, ``cp_g``   isobaric specific heat          kJ/kg/K
    ``mu_f(T)``, ``mu_g``   dynamic viscosity               N*s/m^2
    ``k_f(T)``, ``k_g``     thermal conductivity            W/m/K
    ``Pr_f(T)``, ``Pr_g``   Prandtl number                  --
    ``sigma_f(T)``          surface tension                 N/m
    ======================  ==============================  ===========

    ``c_p_f`` and ``c_p_g`` are the same as ``cp_f`` and ``cp_g``. The
    values differ slightly from the old table's.

    To move a notebook, use realfluid directly. It gives any state, not
    only saturation (``x=0`` is the saturated liquid, ``x=1`` the
    vapor)::

        from kilojoule import realfluid

        water = realfluid.Properties("Water")
        water.p(T=T, x=0)                          # was p_sat(T)
        water.k(T=T, x=0)                          # was k_f(T)
        water.h(T=T, x=1) - water.h(T=T, x=0)      # was h_fg(T)

        water.sigma(T=T, x=0)                      # was sigma_f(T)
"""

from __future__ import annotations

import importlib
import os
import warnings

from kilojoule.common import KilojouleDeprecationWarning
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..units import Quantity

MESSAGE = """\
kilojoule.tables.water is deprecated: kiloJoule no longer ships the textbook table it held. Its functions now answer from realfluid (CoolProp), with the same names and units, at saturation.

To move to realfluid, which gives any state (x=0 is the saturated liquid, x=1 the vapor):

    from kilojoule import realfluid
    water = realfluid.Properties("Water")
    water.p(T=T, x=0)                        # was tables.water.p_sat(T)
    water.k(T=T, x=0)                        # was k_f(T); also v, c_p, mu, Pr
    water.h(T=T, x=1) - water.h(T=T, x=0)    # was h_fg(T)
    water.sigma(T=T, x=0)                    # was sigma_f(T)

The values differ slightly from the old table's. help(kilojoule.tables.water) repeats this."""

# Point the warning at the notebook's import, past the import machinery.
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
warnings.warn(
    MESSAGE,
    KilojouleDeprecationWarning,
    skip_file_prefixes=("<frozen importlib", os.path.dirname(importlib.__file__), _PACKAGE),
)

_water = None


def _property(name, T, x, units):
    """Water's property ``name`` at temperature ``T`` and quality ``x``, in ``units``."""
    global _water
    if _water is None:
        from kilojoule import realfluid

        _water = realfluid.Properties("Water")
    return getattr(_water, name)(T=T, x=x).to(units)


def p_sat(T: Quantity) -> Quantity:
    """Saturation pressure of water, in bar"""
    return _property("pressure", T, 0, "bar")


def v_f(T: Quantity) -> Quantity:
    """Specific volume of saturated liquid water, in m^3/kg"""
    return _property("specific_volume", T, 0, "m^3/kg")


def v_g(T: Quantity) -> Quantity:
    """Specific volume of saturated water vapor, in m^3/kg"""
    return _property("specific_volume", T, 1, "m^3/kg")


def h_fg(T: Quantity) -> Quantity:
    """Enthalpy of vaporization of water, in kJ/kg"""
    return _property("specific_enthalpy", T, 1, "kJ/kg") - _property(
        "specific_enthalpy", T, 0, "kJ/kg"
    )


def cp_f(T: Quantity) -> Quantity:
    """Isobaric specific heat of saturated liquid water, in kJ/kg/K"""
    return _property("isobaric_specific_heat", T, 0, "kJ/kg/K")


c_p_f = cp_f


def cp_g(T: Quantity) -> Quantity:
    """Isobaric specific heat of saturated water vapor, in kJ/kg/K"""
    return _property("isobaric_specific_heat", T, 1, "kJ/kg/K")


c_p_g = cp_g


def mu_f(T: Quantity) -> Quantity:
    """Dynamic viscosity of saturated liquid water, in N*s/m^2"""
    return _property("dynamic_viscosity", T, 0, "N*s/m^2")


def mu_g(T: Quantity) -> Quantity:
    """Dynamic viscosity of saturated water vapor, in N*s/m^2"""
    return _property("dynamic_viscosity", T, 1, "N*s/m^2")


def k_f(T: Quantity) -> Quantity:
    """Thermal conductivity of saturated liquid water, in W/m/K"""
    return _property("thermal_conductivity", T, 0, "W/m/K")


def k_g(T: Quantity) -> Quantity:
    """Thermal conductivity of saturated water vapor, in W/m/K"""
    return _property("thermal_conductivity", T, 1, "W/m/K")


def Pr_f(T: Quantity) -> Quantity:
    """Prandtl number of saturated liquid water"""
    return _property("prandtl_number", T, 0, "")


def Pr_g(T: Quantity) -> Quantity:
    """Prandtl number of saturated water vapor"""
    return _property("prandtl_number", T, 1, "")


def sigma_f(T: Quantity) -> Quantity:
    """Surface tension of saturated liquid water, in N/m"""
    return _property("surface_tension", T, 0, "N/m")
