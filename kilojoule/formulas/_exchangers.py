"""
    _exchangers
    ~~~~~~~~~~~
    Heat exchanger effectiveness that takes a sum: single-pass cross flow
    with neither fluid mixed, for the formula library's equations to call
    and for :mod:`kilojoule.exchangers`. Not star-exported: the name would
    clash with a notebook's own.

    With each fluid kept in its own passages, the temperatures vary in
    both directions, and Nusselt's solution of the two energy balances is
    a double series. Summed over one index it is

    ``epsilon = 1/(C_r NTU) * sum over n >= 1 of P(n, NTU) P(n, C_r NTU)``

    where ``P(n, x) = 1 - exp(-x) (1 + x + ... + x**(n-1)/(n-1)!)`` is the
    regularized lower incomplete gamma function. Every term is positive
    and at most 1, so the sum loses no digits at large NTU. A term is 1
    until n nears the smaller of the two arguments and then falls away, so
    past a set number of terms the flat start is counted and only the
    falling end is integrated: a root finder may ask for any NTU at all.
"""

from __future__ import annotations

import numpy as np

from kilojoule._lazy import scipy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..units import Quantity


def _plain(x):
    """`x` as a float array: a quantity's magnitude once dimensionless"""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        x = x.to("").magnitude
    return np.asarray(x, dtype=float)


#: the most terms summed one by one; past this the sum's flat start is
#: counted and only its falling end is integrated
MAX_TERMS = 20000


def _series(first, second, gammainc, np):
    """Sum over n >= 1 of P(n, first) P(n, second), for first <= second

    A term is 1 while n is well below `first` and falls to nothing within a
    few times sqrt(first) above it, so the work doesn't grow with the size
    of the arguments."""
    spread = 12*np.sqrt(first) + 40
    top = first + spread
    if top <= MAX_TERMS:
        n = np.arange(1, int(top) + 1)
        return float(np.sum(gammainc(n, first)*gammainc(n, second)))
    flat = np.floor(first - spread)             # every term up to here is 1 to the last digit
    n = np.linspace(flat + 0.5, top, MAX_TERMS)
    terms = gammainc(n, first)*gammainc(n, second)
    return float(flat + np.sum((terms[1:] + terms[:-1])/2*np.diff(n)))


def _cross_flow_unmixed(NTU, C_r):
    if not (NTU >= 0 and C_r >= 0 and np.isfinite(NTU) and np.isfinite(C_r)):
        return float("nan")
    if NTU == 0:
        return 0.0
    other = C_r*NTU                             # the other fluid's number of transfer units
    if other < 1e-12:
        return float(-np.expm1(-NTU))
    return _series(min(NTU, other), max(NTU, other), scipy.special.gammainc, np)/other


def cross_flow_unmixed(NTU: Quantity | float, C_r: Quantity | float) -> float | np.ndarray:
    """Effectiveness of a single-pass cross-flow exchanger with neither
    fluid mixed

    :param NTU: number of transfer units, U A/C_min
    :param C_r: heat capacity rate ratio, C_min/C_max; 0 for a fluid that
        changes phase
    :returns: the effectiveness, an array when an argument is one
    """
    values = np.broadcast_arrays(_plain(NTU), _plain(C_r))
    out = np.vectorize(_cross_flow_unmixed, otypes=[float])(*values)
    return out.item() if out.ndim == 0 else out


#: code that copied formulas import the sum from: the function above,
#: standalone (numpy and scipy only)
CODE = '''import numpy as _np
from scipy.special import gammainc as _gammainc


def cross_flow_unmixed(NTU, C_r):
    """Effectiveness of single-pass cross flow with neither fluid mixed"""
    if NTU == 0:
        return 0.0
    other = C_r*NTU
    if other < 1e-12:
        return float(-_np.expm1(-NTU))
    first, second = min(NTU, other), max(NTU, other)
    spread = 12*_np.sqrt(first) + 40
    top = first + spread
    if top <= 20000:
        n = _np.arange(1, int(top) + 1)
        return float(_np.sum(_gammainc(n, first)*_gammainc(n, second)))/other
    flat = _np.floor(first - spread)
    n = _np.linspace(flat + 0.5, top, 20000)
    terms = _gammainc(n, first)*_gammainc(n, second)
    return float(flat + _np.sum((terms[1:] + terms[:-1])/2*_np.diff(n)))/other

'''

#: the sum, by the name the formula grammar knows it by
FUNCTIONS = {
    "cross_flow_unmixed": cross_flow_unmixed,
}
