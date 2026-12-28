"""
    _gibbs
    ~~~~~~
    Chemical equilibrium of an ideal-gas mixture by minimizing its Gibbs
    function under the element balances, as NASA's CEA program does it
    (Gordon and McBride, NASA RP-1311, 1994, sections 2.2, 2.3 and 3).
    Numbers only: kmol, K and NASA's g°/RT; :func:`kilojoule.reactions.equilibrium`
    reads the states table and fills it.

    At fixed T and p each species' chemical potential is
    ``mu_j/RT = g°_j/RT + ln(n_j/n) + ln(p/p0)``, and the minimum of
    ``G = Σ n_j mu_j`` with ``Σ_j a_ij n_j = b_i`` for each element i is
    found by Newton's method on the Lagrange conditions, in the logs of
    the amounts so none goes negative. Each step solves the RP-1311
    equations (2.24) and (2.26) for the Lagrange multipliers π_i and
    Δln n, gives Δln n_j from (2.18), and is shortened as section 3.3
    says (equations 3.1 to 3.3), so no amount changes by more than a
    factor of e² and a trace species doesn't jump above a mole fraction of
    1e-4. It has converged when (3.5) and (3.6a) hold and no species'
    ln n_j would change by more than 1e-4, but a trace's (a mole
    fraction below 1e-8) that stays one. The traces' amounts aren't
    converged: a mixture whose major species alone balance the elements
    (CO2, H2O and N2 from a stoichiometric flame, cooled) leaves them
    undetermined to within the precision of floating point.
"""

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

#: ln(1e-8): below it a species is a trace, kept from growing past 1e-4
#: in one step (RP-1311 section 3.3)
SIZE = -math.log(1e8)
#: RP-1311's convergence tolerances: equations (3.5) and (3.6a)
TOLERANCE = 0.5e-5
ELEMENT_TOLERANCE = 1e-6
#: and every species' own step, unless it's a trace that its step keeps
#: one: RP-1311's (3.5) weighs a step by the species' amount, which
#: passes a species near zero that should grow (one a warm start left
#: there), and lets a minor species' amount be off by a factor of e
LOG_TOLERANCE = 1e-4
#: the smallest ln n_j, so no amount underflows to zero
FLOOR = -700.0
MAX_ITERATIONS = 500


class EquilibriumError(ValueError):
    """The iteration didn't converge, or the elements can't be balanced
    with the species given"""


def minimize(A: list[list[float]] | np.ndarray, g_RT: list[float] | np.ndarray, b: list[float] | np.ndarray,
             ln_p: float, ln_n: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """The amounts that minimize the Gibbs function at fixed T and p

    :param A: the atoms of each element in each species, shape
        (elements, species)
    :param g_RT: each species' standard Gibbs function over RT, at T and p0
    :param b: kmol of each element's atoms
    :param ln_p: ln(p/p0)
    :param ln_n: a starting estimate of each species' ln n_j (Default
        value = None: RP-1311's 0.1/(number of species) kmol of each)
    :returns: ``(ln n_j, iterations)``
    :raises EquilibriumError: if it doesn't converge
    """
    A = np.asarray(A, float)
    g_RT = np.asarray(g_RT, float)
    b = np.asarray(b, float)
    elements, count = A.shape
    if ln_n is None:
        ln_nj = np.full(count, math.log(0.1 / count))
        ln_total = math.log(0.1)
    else:
        ln_nj = np.array(ln_n, float)
        ln_total = math.log(np.exp(ln_nj).sum())
    b_max = b.max()
    for iteration in range(1, MAX_ITERATIONS + 1):
        n_j = np.exp(ln_nj)
        total = math.exp(ln_total)
        mu = g_RT + ln_nj - ln_total + ln_p
        An = A * n_j  # a_ij n_j
        b_now = An.sum(axis=1)
        # RP-1311 (2.24) for each element and (2.26), with the unknowns
        # π_i and Δln n
        M = np.empty((elements + 1, elements + 1))
        M[:elements, :elements] = An @ A.T
        M[:elements, elements] = b_now
        M[elements, :elements] = b_now
        M[elements, elements] = n_j.sum() - total
        rhs = np.empty(elements + 1)
        rhs[:elements] = b - b_now + An @ mu
        rhs[elements] = total - n_j.sum() + n_j @ mu
        try:
            x = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            x = np.linalg.lstsq(M, rhs, rcond=None)[0]
        pi, d_ln_total = x[:elements], x[elements]
        d_ln_nj = d_ln_total + pi @ A - mu  # (2.18)
        if not np.all(np.isfinite(d_ln_nj)):
            raise EquilibriumError("the equilibrium iteration failed (a step isn't finite)")
        # convergence, before the step: (3.5) and (3.6a)
        sum_n = n_j.sum()
        ln_y = ln_nj - ln_total
        settled = (np.abs(d_ln_nj) <= LOG_TOLERANCE) | ((ln_y <= SIZE) & (ln_y + d_ln_nj <= SIZE))
        if (np.all(n_j * np.abs(d_ln_nj) <= TOLERANCE * sum_n) and np.all(settled)
                and total * abs(d_ln_total) <= TOLERANCE * sum_n
                and np.all(np.abs(b - b_now) <= ELEMENT_TOLERANCE * b_max)):
            logger.debug("equilibrium converged in %d iterations", iteration)
            return ln_nj, iteration
        # the step's length, RP-1311 (3.1) to (3.3)
        major = (ln_y > SIZE) & (d_ln_nj > 0)
        largest = max(5 * abs(d_ln_total), np.abs(d_ln_nj[major]).max(initial=0.0))
        step = 2 / largest if largest > 2 else 1.0
        minor = (ln_y <= SIZE) & (d_ln_nj >= 0)
        if np.any(minor):
            with np.errstate(divide="ignore"):
                limits = np.abs((-ln_y[minor] - 9.2103404) / (d_ln_nj[minor] - d_ln_total))
            step = min(step, limits.min())
        ln_nj = ln_nj + step * d_ln_nj
        ln_total = ln_total + step * d_ln_total
        np.maximum(ln_nj, FLOOR, out=ln_nj)
    raise EquilibriumError(f"the equilibrium iteration didn't converge in {MAX_ITERATIONS} "
                           f"iterations")
