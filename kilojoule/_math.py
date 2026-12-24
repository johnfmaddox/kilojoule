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

ln = log


def sec(angle):
    """Secant, 1/cos(angle)"""
    return 1 / np.cos(angle)


def csc(angle):
    """Cosecant, 1/sin(angle)"""
    return 1 / np.sin(angle)


def cot(angle):
    """Cotangent, 1/tan(angle)"""
    return 1 / np.tan(angle)


# Special functions of a dimensionless argument: a number, an array or a
# dimensionless quantity (scipy.special loads at the first call). The
# formula library uses them by these names.
def _dimensionless(x):
    """`x` as a plain number or array: a quantity's magnitude, once it's
    converted to dimensionless"""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        return x.to("").magnitude
    return x


def I_0(x):
    """Modified Bessel function of the first kind, order 0"""
    return scipy.special.iv(0, _dimensionless(x))


def I_1(x):
    """Modified Bessel function of the first kind, order 1"""
    return scipy.special.iv(1, _dimensionless(x))


def I_2(x):
    """Modified Bessel function of the first kind, order 2"""
    return scipy.special.iv(2, _dimensionless(x))


def K_0(x):
    """Modified Bessel function of the second kind, order 0"""
    return scipy.special.kv(0, _dimensionless(x))


def K_1(x):
    """Modified Bessel function of the second kind, order 1"""
    return scipy.special.kv(1, _dimensionless(x))


def J_0(x):
    """Bessel function of the first kind, order 0"""
    return scipy.special.jv(0, _dimensionless(x))


def J_1(x):
    """Bessel function of the first kind, order 1"""
    return scipy.special.jv(1, _dimensionless(x))


def Y_0(x):
    """Bessel function of the second kind, order 0"""
    return scipy.special.yv(0, _dimensionless(x))


def Y_1(x):
    """Bessel function of the second kind, order 1"""
    return scipy.special.yv(1, _dimensionless(x))


def erf(x):
    """The error function"""
    return scipy.special.erf(_dimensionless(x))


def erfc(x):
    """The complementary error function, 1 - erf(x)"""
    return scipy.special.erfc(_dimensionless(x))


def erfinv(y):
    """The inverse error function: the x for which erf(x) = y"""
    return scipy.special.erfinv(_dimensionless(y))


def ierfc(x):
    """The integral of the complementary error function from x to
    infinity, exp(-x²)/√π - x erfc(x), as in a semi-infinite solid with a
    constant surface heat flux"""
    x = _dimensionless(x)
    return np.exp(-np.square(x)) / np.sqrt(np.pi) - x * scipy.special.erfc(x)


def Gamma(x):
    """The gamma function, Γ(x) = (x - 1)! for a whole number x. Not
    ``gamma``, which is the heat capacity ratio column"""
    return scipy.special.gamma(_dimensionless(x))


def exp1(x):
    """The exponential integral E₁(x), the integral of exp(-t)/t from x to
    infinity, as in the line-source solution for a well or a probe. Named
    as scipy names it: ``E_1`` would be the energy at state 1"""
    return scipy.special.exp1(_dimensionless(x))


__all__ = [
    "pi", "e",
    "sqrt", "exp", "log", "ln", "log10",
    "sin", "cos", "tan", "sec", "csc", "cot",
    "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh",
    "I_0", "I_1", "I_2", "K_0", "K_1", "J_0", "J_1", "Y_0", "Y_1",
    "erf", "erfc", "erfinv", "ierfc", "Gamma", "exp1",
]
