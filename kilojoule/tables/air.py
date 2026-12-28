"""
    air
    ~~~
    Deprecated. This module held a textbook's table of air at 1 atm,
    which is under copyright, so kiloJoule no longer ships it. Its
    functions now answer from :mod:`kilojoule.realfluid` (CoolProp's
    reference equations for air), with the same names and units, and
    importing it warns with
    :class:`~kilojoule.common.KilojouleDeprecationWarning`.

    ============  =====================================  ===========
    Function      Property of air at 1 atm               Unit
    ============  =====================================  ===========
    ``rho(T)``    density                                kg/m^3
    ``c_p(T)``    isobaric specific heat                 kJ/kg/K
    ``mu(T)``     dynamic viscosity                      N*s/m^2
    ``nu(T)``     kinematic viscosity                    m^2/s
    ``k(T)``      thermal conductivity                   W/m/K
    ``alpha(T)``  thermal diffusivity                    m^2/s
    ``Pr(T)``     Prandtl number                         --
    ============  =====================================  ===========

    The values differ slightly from the old table's, by about 1% up to
    1000 K and more toward 2000 K. The equations hold to 2000 K and leave
    out dissociation, so above 2000 K, where the old table went on to
    3000 K, the functions raise ``ValueError``.

    To move a notebook, use realfluid directly. It takes any pressure,
    not only 1 atm::

        from kilojoule import realfluid
        from kilojoule.units import Quantity

        air = realfluid.Properties("Air")
        air.k(T=T, p=Quantity(1, "atm"))
"""

from __future__ import annotations

import importlib
import os
import warnings

import numpy as np

from kilojoule.common import KilojouleDeprecationWarning
from kilojoule.units import Quantity

MESSAGE = """\
kilojoule.tables.air is deprecated: kiloJoule no longer ships the textbook table it held. Its functions now answer from realfluid (CoolProp), with the same names and units, at 1 atm.

To move to realfluid, which takes any pressure:

    from kilojoule import realfluid
    from kilojoule.units import Quantity
    air = realfluid.Properties("Air")
    air.k(T=T, p=Quantity(1, "atm"))  # was tables.air.k(T); also rho, c_p, mu, nu, alpha, Pr

The values differ slightly from the old table's, and they stop at 2000 K, where the old table went to 3000 K. help(kilojoule.tables.air) repeats this."""

# Point the warning at the notebook's import, past the import machinery.
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
warnings.warn(
    MESSAGE,
    KilojouleDeprecationWarning,
    skip_file_prefixes=("<frozen importlib", os.path.dirname(importlib.__file__), _PACKAGE),
)

_P = Quantity(1, "atm")
_air = None


def _property(name, T, units):
    """Air's property ``name`` at temperature ``T`` and 1 atm, in ``units``."""
    global _air
    if _air is None:
        from kilojoule import realfluid

        _air = realfluid.Properties("Air")
    T_max = _air.maximum_temperature.to("K")
    if np.any(_air.temperature(T=T, p=_P).to("K") > T_max):
        raise ValueError(
            f"kilojoule.tables.air now answers from realfluid, whose equations for air "
            f"hold up to {T_max.magnitude:.0f} K and leave out dissociation. The old table went to "
            "3000 K; above 2000 K no public replacement ships with kiloJoule yet."
        )
    return getattr(_air, name)(T=T, p=_P).to(units)


def rho(T: Quantity) -> Quantity:
    """Density of air at 1 atm, in kg/m^3"""
    return _property("density", T, "kg/m^3")


def c_p(T: Quantity) -> Quantity:
    """Isobaric specific heat of air at 1 atm, in kJ/kg/K"""
    return _property("isobaric_specific_heat", T, "kJ/kg/K")


def mu(T: Quantity) -> Quantity:
    """Dynamic viscosity of air at 1 atm, in N*s/m^2"""
    return _property("dynamic_viscosity", T, "N*s/m^2")


def nu(T: Quantity) -> Quantity:
    """Kinematic viscosity of air at 1 atm, in m^2/s"""
    return _property("kinematic_viscosity", T, "m^2/s")


def k(T: Quantity) -> Quantity:
    """Thermal conductivity of air at 1 atm, in W/m/K"""
    return _property("thermal_conductivity", T, "W/m/K")


def alpha(T: Quantity) -> Quantity:
    """Thermal diffusivity of air at 1 atm, in m^2/s"""
    return _property("thermal_diffusivity", T, "m^2/s")


def Pr(T: Quantity) -> Quantity:
    """Prandtl number of air at 1 atm"""
    return _property("prandtl_number", T, "")
