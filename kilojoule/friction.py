"""
    friction
    ~~~~~~~~
    The Darcy friction factor for fully developed flow in a circular
    duct (:func:`moody_friction_factor`), from the Colebrook equation.
"""

from __future__ import annotations

from typing import Any

from ._lazy import scipy  # scipy.optimize loads on first use
from .references import _sources
from .units import Quantity
from numpy import log10, sqrt


def bisect(*args: Any, **kwargs: Any) -> float:
    """`scipy.optimize.bisect`, imported on first use"""
    return scipy.optimize.bisect(*args, **kwargs)


def moody_friction_factor(Re: Quantity | float, e: Quantity | None = None, D: Quantity | None = None,
                          relative_roughness: Quantity | float = 0, Re_cr: Quantity | float = Quantity(2300, ""),
                          **kwargs: Any) -> Quantity | float:
    """The friction factor for fully developed flow in a circular duct, as
    the Moody chart gives it::

        moody_friction_factor(Re=Quantity(1000, ""))                                            # 0.064
        moody_friction_factor(Re=Quantity(25000, ""))                                           # 0.0245
        moody_friction_factor(Re=Quantity(25000, ""), relative_roughness=Quantity(0.02, ""))    # 0.0502

    With no roughness given, the surface is taken as smooth. If the size
    of the roughness, `e`, is given, the diameter, `D`, must be given too.

    :param Re: the Reynolds number, based on the hydraulic diameter
    :param e: the size of the surface's roughness
    :param D: the hydraulic diameter
    :param relative_roughness: the relative roughness, e/D, in place of
        `e` and `D`
    :param Re_cr: the Reynolds number at which the flow turns from laminar
        to turbulent
    :param **kwargs: not used
    :returns: the friction factor
    """
    if Re <= Re_cr:  # Laminar if less than the critical Reynolds
        f = 64 / Re
    else:
        if e is not None:
            rel_rough = (e / D).to("").magnitude
        else:
            rel_rough = relative_roughness

        def RHS(f):
            """Colebrook equation residual, zeroed by `bisect` to solve for `f`"""
            return 1 / f ** (0.5) + 2 * log10(rel_rough / 3.7 + 2.51 / (Re * sqrt(f)))

        f = Quantity(bisect(RHS, 1e-15, 1), "")
        _sources.record_software("NumPy", "math functions")
        _sources.record_software("SciPy", "solving equations")
    return f
