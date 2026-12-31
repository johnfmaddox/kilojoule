"""
    _exchangers
    ~~~~~~~~~~~
    Heat exchanger relations that take a sum or a numerical solution, for
    the formula library's equations to call and for
    :mod:`kilojoule.exchangers`. Not star-exported: the names would clash
    with a notebook's own.

    **Cross flow with neither fluid mixed.** With each fluid kept in its
    own passages, the temperatures vary in both directions, and Nusselt's
    solution of the two energy balances is a double series. Summed over
    one index it is

    ``epsilon = 1/(C_r NTU) * sum over n >= 1 of P(n, NTU) P(n, C_r NTU)``

    where ``P(n, x) = 1 - exp(-x) (1 + x + ... + x**(n-1)/(n-1)!)`` is the
    regularized lower incomplete gamma function. Every term is positive
    and at most 1, so the sum loses no digits at large NTU. A term is 1
    until n nears the smaller of the two arguments and then falls away, so
    past a set number of terms the flat start is counted and only the
    falling end is integrated: a root finder may ask for any NTU at all.

    **Shells with any number of tube passes.** The energy balances of the
    shell fluid and of each tube pass are linear with constant
    coefficients, so they are solved exactly (:class:`_Network`), for a
    one-pass shell and for a divided-flow shell.

    **A regenerator, and a wall that conducts along its length.** Both are
    solved on a row of cells, twice, and the two answers are combined so
    that the cells' error (which falls as their number squared) cancels.

    Each function here does a bounded amount of work whatever it is given:
    a root finder tries arguments far outside any exchanger's.
"""

from __future__ import annotations

import inspect
import math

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

# ---------------------------------------------- exact and numerical solutions
#
# The functions from here to COPIED are also what a copied formula carries
# (CODES): they use numpy as _np, math as _math and scipy's matrix
# exponential, banded solver and sparse solver as _expm, _solve_banded and _solve_sparse, and nothing else of this module.

_np, _math = np, math


def _expm(matrix):
    return scipy.linalg.expm(matrix)


def _solve_banded(bands, matrix, known):
    return scipy.linalg.solve_banded(bands, matrix, known)


def _solve_sparse(matrix, known):
    return scipy.sparse.linalg.spsolve(scipy.sparse.csc_matrix(matrix), known)


#: transfer units of either fluid past which a shell with more than one
#: pass is at the effectiveness it tends to, to every digit
_SATURATED = 500.0

#: the most tube passes a shell is solved with
_MAX_PASSES = 16

#: the fewest and the most cells of the coarser of the two solutions of a
#: regenerator, and of a conducting wall: between them, enough that no
#: stream has more than one transfer unit in a cell (half a one for a wall)
_REGENERATOR_CELLS, _WALL_CELLS = (40, 100), (60, 4000)


class _Network:
    """The energy balances of an exchanger's streams, solved exactly

    An exchanger is a row of zones. In a zone each stream has a heat
    capacity rate and a direction along the zone (+1 or -1), and pairs of
    streams exchange heat through a conductance spread evenly along it.
    The balances are linear with constant coefficients, so a zone's two
    ends are related by a matrix exponential; each stream's inlet (a given
    temperature, or other streams' outlets, mixed) then closes a linear
    system for the temperatures at one end of every zone.
    """

    #: the most transfer units, of any one stream, in a part of a zone
    PART = 6.0

    def __init__(self):
        self.zones = []     # each (streams, conductances): [(C, direction)], {(i, j): UA}
        self.inlets = {}    # (zone, stream) -> temperature, or [(weight, (zone, stream))]

    def zone(self, streams, conductances):
        self.zones.append((streams, conductances))
        return len(self.zones) - 1

    def inlet(self, where, source):
        self.inlets[where] = source

    def solve(self):
        # A long zone's two ends are related by exponentials too large and
        # too small to solve with together, so each zone is cut into parts
        # short enough (PART transfer units at the most), joined end to end.
        parts, matrices, offsets, n = [], [], [], 0
        for streams, conductances in self.zones:
            A = _np.zeros((len(streams), len(streams)))
            for (i, j), UA in conductances.items():
                for a, b in ((i, j), (j, i)):
                    C, direction = streams[a]
                    A[a, a] -= UA/(direction*C)
                    A[a, b] += UA/(direction*C)
            count = max(1, _math.ceil(_np.abs(_np.diag(A)).max()/self.PART))
            parts.append(count)
            matrices.append(_expm(A/count))     # across one part
            offsets.append(n)
            n += count*len(streams)

        def end(zone, stream, which):
            """The row that gives a stream's temperature where it enters or leaves a zone"""
            row = _np.zeros(n)
            m = len(self.zones[zone][0])
            if (which == "in") == (self.zones[zone][0][stream][1] > 0):
                row[offsets[zone] + stream] = 1
            else:
                last = offsets[zone] + (parts[zone] - 1)*m
                row[last:last + m] = matrices[zone][stream]
            return row

        matrix, known = _np.zeros((n, n)), _np.zeros(n)
        row = 0
        for zone, (streams, _) in enumerate(self.zones):
            m = len(streams)
            for part in range(parts[zone] - 1):             # each part starts where the one before ends
                here = offsets[zone] + part*m
                matrix[row:row + m, here:here + m] = matrices[zone]
                matrix[row:row + m, here + m:here + 2*m] = -_np.eye(m)
                row += m
            for stream in range(m):
                source = self.inlets[(zone, stream)]
                matrix[row] = end(zone, stream, "in")
                if isinstance(source, (int, float)):
                    known[row] = source
                else:
                    for weight, (other_zone, other) in source:
                        matrix[row] -= weight*end(other_zone, other, "out")
                row += 1
        # a long exchanger has many parts, each linked only to the next: few of the matrix's entries are filled
        self._end, self._solution = end, (_solve_sparse if n > 100 else _np.linalg.solve)(matrix, known)
        return self

    def out(self, zone, stream):
        return float(self._end(zone, stream, "out") @ self._solution)


def _one_pass_network(NTU, R, passes):
    """One shell pass, its fluid mixed across each section; the first tube
    pass runs against it"""
    net = _Network()
    net.zone([(1.0, 1)] + [(1/R, -(-1)**i) for i in range(passes)], {(0, i + 1): NTU/passes for i in range(passes)})
    net.inlet((0, 0), 1.0)
    net.inlet((0, 1), 0.0)
    for i in range(1, passes):
        net.inlet((0, i + 1), [(1.0, (0, i))])
    net.solve()
    return 1 - net.out(0, 0)


def _divided_flow_network(NTU, R, passes):
    """The shell fluid enters at the middle and half leaves at each end;
    the tube passes run the whole length"""
    net = _Network()
    for half, direction in ((0, -1), (1, 1)):
        net.zone([(0.5, direction)] + [(1/R, (-1)**i) for i in range(passes)],
                 {(0, i + 1): NTU/passes/2 for i in range(passes)})
        net.inlet((half, 0), 1.0)
    for i in range(passes):
        first, second = (0, 1) if i % 2 == 0 else (1, 0)    # the half the pass enters, then the other
        if i == 0:
            net.inlet((first, 1), 0.0)
        else:
            net.inlet((first, i + 1), [(1.0, (first, i))])  # the pass before leaves from this half
        net.inlet((second, i + 1), [(1.0, (first, i + 1))])
    net.solve()
    return 1 - (net.out(0, 0) + net.out(1, 0))/2


def _shell_value(network, NTU, R, passes):
    """The shell fluid's temperature effectiveness in a shell with a whole
    number of tube passes, or nan where there is none"""
    if not (_np.isfinite(NTU) and _np.isfinite(R) and _np.isfinite(passes)):
        return float("nan")
    if NTU < 0 or R < 0 or not 0.5 <= passes < _MAX_PASSES + 0.5:
        return float("nan")
    if NTU == 0:
        return 0.0
    if R < 1e-12:
        return float(-_np.expm1(-NTU))
    return network(min(NTU, _SATURATED/max(1.0, R)), R, int(round(passes)))


def _one_pass_shell(NTU, R, passes):
    return _shell_value(_one_pass_network, NTU, R, passes)


def _divided_flow_shell(NTU, R, passes):
    return _shell_value(_divided_flow_network, NTU, R, passes)


def _regenerator_cells(NTU_o, C_r, C_ratio, hA_ratio, n):
    """A regenerator's effectiveness with its matrix in `n` cells along the flow

    Each cell is at one temperature. The heating period and the cooling
    period are each integrated exactly in time, and the temperatures the
    matrix returns to after both come from a linear system."""
    hA_min = NTU_o*(1 + hA_ratio)               # with C_min = 1
    periods = []
    for hA, C, gas_in, forward in ((hA_min, 1.0, 1.0, True), (hA_min/hA_ratio, 1/C_ratio, 0.0, False)):
        # a cell passes its gas on at T_cell + (t_in - T_cell) exp(-NTU of the cell)
        keep = _math.exp(-hA/C/n)
        # the gas entering each cell, from the inlet and the cells upstream of it
        cell = _np.arange(n)
        from_inlet = keep**cell
        upstream = cell[:, None] - 1 - cell[None, :]
        from_cells = _np.where(upstream >= 0, (1 - keep)*keep**_np.maximum(upstream, 0), 0.0)
        # a cell's temperature rises at n C (t_in - t_out)/C_r per rotation; the
        # stream sees it for the share of a rotation that makes h A what it is
        rate = n*C*(1 - keep)/C_r
        A = rate*(from_cells - _np.eye(n))
        b = rate*from_inlet*gas_in
        augmented = _np.zeros((n + 1, n + 1))
        augmented[:n, :n], augmented[:n, n] = A, b
        step = _expm(augmented)
        E, g = step[:n, :n], step[:n, n]
        if not forward:                         # the other stream runs the other way through the matrix
            E, g = E[::-1, ::-1], g[::-1]
        periods.append((E, g))
    (E_h, g_h), (E_c, g_c) = periods
    # the matrix returns to where it began: T = E_c (E_h T + g_h) + g_c
    start = _np.linalg.solve(_np.eye(n) - E_c @ E_h, E_c @ g_h + g_c)
    heated = E_h @ start + g_h
    return float(C_r*_np.mean(heated - start))


def _wall_cells(NTU, C_ratio, lam, hA_ratio, n):
    """A counterflow exchanger's effectiveness with a wall that conducts
    along its length, the exchanger in `n` cells and the wall's ends insulated"""
    hA_min = NTU*(1 + hA_ratio)                 # with C_min = 1, the hot stream
    C_hot, C_cold = 1.0, 1/C_ratio
    keep_hot = _math.exp(-hA_min/C_hot/n)
    keep_cold = _math.exp(-hA_min/hA_ratio/C_cold/n)
    # unknowns, in the order that keeps each equation's unknowns close: the
    # hot stream at face i (3 i), the cold stream there (3 i + 1) and the
    # wall in cell i (3 i + 2). An equation is in the row of the unknown
    # named first below, so the matrix has three bands on each side.
    size, i = 3*n + 2, _np.arange(n)
    band = _np.zeros((7, size))

    def put(row, column, value):
        band[3 + row - column, column] = value

    known = _np.zeros(size)
    put(0, 0, 1.0)
    known[0] = 1.0                              # the hot stream enters at 1
    put(3*n + 1, 3*n + 1, 1.0)                  # and the cold stream at 0, at the far end
    # each stream leaves a cell nearer the wall's temperature there
    for column, value in ((3*i + 3, 1.0), (3*i, -keep_hot), (3*i + 2, keep_hot - 1)):
        put(3*i + 3, column, value)
    for column, value in ((3*i + 1, 1.0), (3*i + 4, -keep_cold), (3*i + 2, keep_cold - 1)):
        put(3*i + 1, column, value)
    # the wall cell: what the hot stream gives, less what the cold one takes, plus conduction along it
    neighbors = _np.where((i > 0) & (i < n - 1), 2.0, 1.0) if n > 1 else _np.zeros(1)
    for column, value in ((3*i, C_hot), (3*i + 3, -C_hot), (3*i + 1, -C_cold), (3*i + 4, C_cold),
                          (3*i + 2, -lam*n*neighbors)):
        put(3*i + 2, column, value)
    put(3*i[1:] + 2, 3*i[1:] - 1, lam*n)
    put(3*i[:-1] + 2, 3*i[:-1] + 5, lam*n)
    solution = _solve_banded((3, 3), band, known)
    return float(1 - solution[3*n])


def _twice(solve, cells):
    """`solve(n)` at `cells` and at twice as many, with the error that falls
    as the number of cells squared taken out"""
    return (4*solve(2*cells) - solve(cells))/3


def _regenerator(NTU_o, C_r, C_ratio, hA_ratio):
    values = (NTU_o, C_r, C_ratio, hA_ratio)
    if not all(_np.isfinite(value) for value in values) or NTU_o < 0 or C_r <= 0 or not 0 < C_ratio <= 1 or hA_ratio <= 0:
        return float("nan")
    if NTU_o == 0:
        return 0.0
    NTU_o, C_r = min(NTU_o, 1e3), min(max(C_r, 1e-4), 1e6)
    hA_ratio = min(max(hA_ratio, 1e-3), 1e3)
    most = NTU_o*(1 + hA_ratio)*max(1.0, C_ratio/hA_ratio)      # the larger of the two streams' own transfer units
    cells = int(min(max(_math.ceil(most), _REGENERATOR_CELLS[0]), _REGENERATOR_CELLS[1]))
    found = _twice(lambda n: _regenerator_cells(NTU_o, C_r, C_ratio, hA_ratio, n), cells)
    return min(max(found, 0.0), 1.0)


def _conducting_wall(NTU, C_ratio, lam, hA_ratio):
    values = (NTU, C_ratio, lam, hA_ratio)
    if not all(_np.isfinite(value) for value in values) or NTU < 0 or not 0 < C_ratio <= 1 or lam < 0 or hA_ratio <= 0:
        return float("nan")
    if NTU == 0:
        return 0.0
    NTU, lam = min(NTU, 1e3), min(lam, 1e6)
    hA_ratio = min(max(hA_ratio, 1e-3), 1e3)
    most = NTU*(1 + hA_ratio)*max(1.0, C_ratio/hA_ratio)
    cells = int(min(max(_math.ceil(2*most), _WALL_CELLS[0]), _WALL_CELLS[1]))
    found = _twice(lambda n: _wall_cells(NTU, C_ratio, lam, hA_ratio, n), cells)
    return min(max(found, 0.0), 1.0)


#: what a copied formula carries for each function: the solutions above, in this order
COPIED = (_Network, _one_pass_network, _divided_flow_network, _shell_value, _one_pass_shell, _divided_flow_shell,
          _regenerator_cells, _wall_cells, _twice, _regenerator, _conducting_wall)


def _over_arrays(function, *arguments):
    values = np.broadcast_arrays(*(_plain(argument) for argument in arguments))
    out = np.vectorize(function, otypes=[float])(*values)
    return out.item() if out.ndim == 0 else out


def one_pass_shell(NTU_1: Quantity | float, R_1: Quantity | float, N: Quantity | float) -> float | np.ndarray:
    """Temperature effectiveness of the shell fluid in a shell with one
    shell pass (TEMA E) and `N` tube passes, the first of them against the
    shell fluid

    :param NTU_1: the shell fluid's number of transfer units, U A/C_1
    :param R_1: the shell fluid's heat capacity rate over the tube fluid's
    :param N: the number of tube passes, a whole number from 1 to 16
    :returns: P_1, an array when an argument is one; nan for any other `N`
    """
    return _over_arrays(_one_pass_shell, NTU_1, R_1, N)


def divided_flow_shell(NTU_1: Quantity | float, R_1: Quantity | float, N: Quantity | float) -> float | np.ndarray:
    """Temperature effectiveness of the shell fluid in a divided-flow shell
    (TEMA J) with `N` tube passes: the shell fluid enters at the middle and
    half leaves at each end

    :param NTU_1: the shell fluid's number of transfer units, U A/C_1
    :param R_1: the shell fluid's heat capacity rate over the tube fluid's
    :param N: the number of tube passes, a whole number from 1 to 16
    :returns: P_1, an array when an argument is one; nan for any other `N`
    """
    return _over_arrays(_divided_flow_shell, NTU_1, R_1, N)


def regenerator(NTU_o: Quantity | float, C_r: Quantity | float, C_ratio: Quantity | float,
                hA_ratio: Quantity | float) -> float | np.ndarray:
    """Effectiveness of a counterflow regenerator in periodic operation,
    its matrix conducting no heat along the flow

    :param NTU_o: number of transfer units, 1/(C_min (1/(h A)_h + 1/(h A)_c))
    :param C_r: the matrix's heat capacity rate over C_min
    :param C_ratio: C_min/C_max of the two streams
    :param hA_ratio: (h A) on the side of the smaller heat capacity rate over
        (h A) on the other
    :returns: the effectiveness, an array when an argument is one
    """
    return _over_arrays(_regenerator, NTU_o, C_r, C_ratio, hA_ratio)


def conducting_wall(NTU: Quantity | float, C_ratio: Quantity | float, conduction: Quantity | float,
                    hA_ratio: Quantity | float) -> float | np.ndarray:
    """Effectiveness of a counterflow exchanger whose wall conducts heat
    along its length, the wall's ends insulated

    :param NTU: number of transfer units, 1/(C_min (1/(h A)_h + 1/(h A)_c))
    :param C_ratio: C_min/C_max of the two streams
    :param conduction: the wall's conduction parameter, k A_w/(L C_min)
    :param hA_ratio: (h A) on the side of the smaller heat capacity rate over
        (h A) on the other
    :returns: the effectiveness, an array when an argument is one
    """
    return _over_arrays(_conducting_wall, NTU, C_ratio, conduction, hA_ratio)


def _copied():
    """The lines a copied formula needs for the solutions above: their own
    source, standalone (numpy and scipy only)"""
    header = ("import math as _math\n\nimport numpy as _np\n"
              "from scipy.linalg import expm as _expm, solve_banded as _solve_banded\n"
              "from scipy.sparse import csc_matrix as _csc_matrix\n"
              "from scipy.sparse.linalg import spsolve as _spsolve\n\n\n"
              "def _solve_sparse(matrix, known):\n    return _spsolve(_csc_matrix(matrix), known)\n\n\n"
              f"_SATURATED, _MAX_PASSES = {_SATURATED}, {_MAX_PASSES}\n"
              f"_REGENERATOR_CELLS, _WALL_CELLS = {_REGENERATOR_CELLS}, {_WALL_CELLS}\n\n\n")
    try:
        body = "\n\n".join(inspect.getsource(part) for part in COPIED)
    except (OSError, TypeError):    # no source at hand: the copy leans on kiloJoule
        return ("from kilojoule.formulas._exchangers import one_pass_shell, divided_flow_shell, regenerator, "
                "conducting_wall\n")
    names = ("\n\none_pass_shell, divided_flow_shell = _one_pass_shell, _divided_flow_shell\n"
             "regenerator, conducting_wall = _regenerator, _conducting_wall\n\n")
    return header + body + names


#: the functions, by the names the formula grammar knows them by
FUNCTIONS = {
    "cross_flow_unmixed": cross_flow_unmixed,
    "one_pass_shell": one_pass_shell,
    "divided_flow_shell": divided_flow_shell,
    "regenerator": regenerator,
    "conducting_wall": conducting_wall,
}

#: the code a copied formula imports each from
CODES = {"cross_flow_unmixed": CODE, **dict.fromkeys(("one_pass_shell", "divided_flow_shell", "regenerator",
                                                      "conducting_wall"), _copied())}
