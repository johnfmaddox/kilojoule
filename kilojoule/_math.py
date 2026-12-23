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


# Bessel functions of a dimensionless argument (scipy.special loads at the
# first call)
def I_0(x):
    """Modified Bessel function of the first kind, order 0"""
    return scipy.special.iv(0, x.to("").magnitude)


def I_1(x):
    """Modified Bessel function of the first kind, order 1"""
    return scipy.special.iv(1, x.to("").magnitude)


def I_2(x):
    """Modified Bessel function of the first kind, order 2"""
    return scipy.special.iv(2, x.to("").magnitude)


def K_0(x):
    """Modified Bessel function of the second kind, order 0"""
    return scipy.special.kv(0, x.to("").magnitude)


def K_1(x):
    """Modified Bessel function of the second kind, order 1"""
    return scipy.special.kv(1, x.to("").magnitude)


def J_0(x):
    """Bessel function of the first kind, order 0"""
    return scipy.special.jv(0, x.to("").magnitude)


def J_1(x):
    """Bessel function of the first kind, order 1"""
    return scipy.special.jv(1, x.to("").magnitude)


__all__ = [
    "pi", "e",
    "sqrt", "exp", "log", "ln", "log10",
    "sin", "cos", "tan", "sec", "csc", "cot",
    "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh",
    "I_0", "I_1", "I_2", "K_0", "K_1", "J_0", "J_1",
]
