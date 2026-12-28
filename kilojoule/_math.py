"""
    _math
    ~~~~~
    The math functions and constants that both star imports give
    (``from kilojoule import *`` and ``from kilojoule.symbols import *``,
    D56). Private, so it isn't a third import path; ``pi`` and ``e`` are
    here, not in :mod:`kilojoule.constants`, which holds physical
    constants.

    numpy's trigonometric functions take angles as Quantities
    (``sin(Quantity(30, "deg"))`` is 0.5), so they are numpy's.
"""

from __future__ import annotations

from math import e

import numpy as np
from numpy import (
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctanh,
    cos,
    cosh,
    exp,
    log,
    log10,
    pi,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
)

from kilojoule._lazy import scipy
from kilojoule.units import Quantity

ln = log


def sec(angle: Quantity | float) -> Quantity | float:
    """Secant, 1/cos(angle)

    :param angle: the angle, as a quantity in degrees or radians, or a
        number in radians
    :returns: the secant
    """
    return 1 / np.cos(angle)


def csc(angle: Quantity | float) -> Quantity | float:
    """Cosecant, 1/sin(angle)

    :param angle: the angle, as a quantity in degrees or radians, or a
        number in radians
    :returns: the cosecant
    """
    return 1 / np.sin(angle)


def cot(angle: Quantity | float) -> Quantity | float:
    """Cotangent, 1/tan(angle)

    :param angle: the angle, as a quantity in degrees or radians, or a
        number in radians
    :returns: the cotangent
    """
    return 1 / np.tan(angle)


# Special functions of a dimensionless argument: a number, an array or a
# dimensionless quantity (scipy.special loads at the first call). The
# formula library uses them by these names.
def _carried(function):
    """`function`, which takes its argument as a plain number, giving a
    result with the uncertainty the argument gives it, by sequential
    perturbation (roadmap feature 28)"""
    from ._uncertainty._core import propagate

    return propagate(function, elementwise=True)


def _dimensionless(x):
    """`x` as a plain number or array: a quantity's magnitude, once it's
    converted to dimensionless"""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        return x.to("").magnitude
    return x


@_carried
def I_0(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Modified Bessel function of the first kind, order 0

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.iv(0, _dimensionless(x))


@_carried
def I_1(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Modified Bessel function of the first kind, order 1

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.iv(1, _dimensionless(x))


@_carried
def I_2(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Modified Bessel function of the first kind, order 2

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.iv(2, _dimensionless(x))


@_carried
def K_0(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Modified Bessel function of the second kind, order 0

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.kv(0, _dimensionless(x))


@_carried
def K_1(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Modified Bessel function of the second kind, order 1

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.kv(1, _dimensionless(x))


@_carried
def J_0(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Bessel function of the first kind, order 0

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.jv(0, _dimensionless(x))


@_carried
def J_1(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Bessel function of the first kind, order 1

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.jv(1, _dimensionless(x))


@_carried
def Y_0(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Bessel function of the second kind, order 0

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.yv(0, _dimensionless(x))


@_carried
def Y_1(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Bessel function of the second kind, order 1

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.yv(1, _dimensionless(x))


@_carried
def erf(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """The error function

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.erf(_dimensionless(x))


@_carried
def erfc(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """The complementary error function, 1 - erf(x)

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.erfc(_dimensionless(x))


@_carried
def erfinv(y: Quantity | float | np.ndarray) -> float | np.ndarray:
    """The inverse error function: the x for which erf(x) = y

    :param y: the error function's value, between -1 and 1
    :returns: x, an array of them for an array
    """
    return scipy.special.erfinv(_dimensionless(y))


@_carried
def ierfc(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """The integral of the complementary error function from x to
    infinity, exp(-x²)/√π - x erfc(x)

    It appears in the temperature of a semi-infinite solid with a
    constant heat flux at its surface.

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    x = _dimensionless(x)
    return np.exp(-np.square(x)) / np.sqrt(np.pi) - x * scipy.special.erfc(x)


@_carried
def Gamma(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """The gamma function, Γ(x), which is (x - 1)! for a whole number x

    It's written with a capital: ``gamma`` is the ratio of specific
    heats.

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.gamma(_dimensionless(x))


@_carried
def exp1(x: Quantity | float | np.ndarray) -> float | np.ndarray:
    """The exponential integral E₁(x), the integral of exp(-t)/t from x
    to infinity

    It appears in the line-source solution for a well or a probe. The
    name is SciPy's: ``E_1`` would read as the energy of state 1.

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.exp1(_dimensionless(x))


#: hc/k, the second radiation constant, in μm·K (CODATA 2018)
_C_2 = 14387.768775


@_carried
def blackbody_fraction(lambda_T: Quantity | float | np.ndarray) -> float | np.ndarray:
    """The fraction of a blackbody's emission at wavelengths shorter than
    λ, F(0→λ)

    It depends on the product λT alone, and is the value a textbook's
    table of blackbody radiation functions lists. The fraction in the
    band from λ₁ to λ₂ is
    ``blackbody_fraction(λ₂*T) - blackbody_fraction(λ₁*T)``.

    :param lambda_T: the wavelength times the temperature: a quantity (a
        length times a temperature, in any units), or a number in μm·K
    :returns: the fraction, from 0 to 1; an array of them for an array
    """
    if hasattr(lambda_T, "magnitude") and hasattr(lambda_T, "to"):
        lambda_T = lambda_T.to("micrometer*K").magnitude
    lambda_T = np.asarray(lambda_T, dtype=float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        x = _C_2 / np.where(lambda_T > 0, lambda_T, np.nan)
        # x = hc/(kλT): the series in exp(-n x) where it converges fast,
        # the Bernoulli series of the rest of the integral where it's small
        n = np.arange(1, 41).reshape((-1,) + (1,) * x.ndim)
        long = 15 / np.pi**4 * np.sum(np.exp(-n * x) / n * (x**3 + 3 * x**2 / n + 6 * x / n**2 + 6 / n**3),
                                      axis=0)
        k = np.arange(0, 21).reshape((-1,) + (1,) * x.ndim)
        B = scipy.special.bernoulli(20).reshape(k.shape)
        rest = np.sum(B * x ** (k + 3) / (scipy.special.factorial(k) * (k + 3)), axis=0)
        short = 1 - 15 / np.pi**4 * rest
        F = np.where(x >= 1, long, short)
    F = np.where(lambda_T > 0, F, 0.0)
    return F.item() if F.ndim == 0 else F


__all__ = [
    "pi", "e",
    "sqrt", "exp", "log", "ln", "log10",
    "sin", "cos", "tan", "sec", "csc", "cot",
    "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh",
    "I_0", "I_1", "I_2", "K_0", "K_1", "J_0", "J_1", "Y_0", "Y_1",
    "erf", "erfc", "erfinv", "ierfc", "Gamma", "exp1", "blackbody_fraction",
]
