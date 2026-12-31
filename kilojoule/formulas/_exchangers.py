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
    and at most 1, so the sum loses no digits at large NTU.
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


def _cross_flow_unmixed(NTU, C_r):
    if not (NTU >= 0 and C_r >= 0):
        return float("nan")
    if NTU == 0:
        return 0.0
    if C_r*NTU < 1e-12:
        return float(-np.expm1(-NTU))
    # the terms are near 1 while n is below both arguments, then fall away
    # faster than any power
    top = max(NTU, C_r*NTU)
    n = np.arange(1, int(top + 12*np.sqrt(top) + 40))
    gammainc = scipy.special.gammainc
    return float(np.sum(gammainc(n, NTU)*gammainc(n, C_r*NTU))/(C_r*NTU))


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
    if C_r*NTU < 1e-12:
        return float(-_np.expm1(-NTU))
    top = max(NTU, C_r*NTU)
    n = _np.arange(1, int(top + 12*_np.sqrt(top) + 40))
    return float(_np.sum(_gammainc(n, NTU)*_gammainc(n, C_r*NTU))/(C_r*NTU))

'''

#: the sum, by the name the formula grammar knows it by
FUNCTIONS = {
    "cross_flow_unmixed": cross_flow_unmixed,
}
