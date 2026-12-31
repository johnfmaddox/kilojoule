"""A field that changes with time: a partial differential equation of first
order in one of its function's three variables and of second order in the
other two, solved numerically

Such an equation is that of conduction in the cross section of a bar as it
cools ::

    rho*c_p*kj.d(T(t, x, y))/kj.d(t) == k*(kj.d(T, 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2)

or in a short cylinder, ``T(t, r, z)``. It needs the function at the start,
everywhere, and a condition on each of the four sides, for every time: the
function there, or its slope across the side, which may depend on the
function (convection, radiation). Each can change along its side and with
time.

- :func:`taken_apart` reads the equation and its five conditions, and
  raises :class:`.pde.NotSolved`, saying why, if they aren't that.
  :func:`read` makes them a :class:`Problem`.
- :class:`Solution` solves it by the method of lines, on the grid of a
  steady field (:mod:`.field`): the equation at each point is an ordinary
  differential equation in time, and they're integrated together as far as
  the solution is used. It's done again with half as many intervals each
  way, and how far the two are apart shows how good the grid is.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._uncertainty import _core as _uncertainty, _digits
from ..references import _sources
from . import field, pde
from .pde import NotSolved, _and, _Condition, _latex, _number

if TYPE_CHECKING:
    import numpy as np
    import sympy

logger = logging.getLogger(__name__)

#: the most intervals each way: with more, the equations at all the points take minutes to integrate
MOST_INTERVALS = 60


# ---------------------------------------------------------------- the equation


def orders(equation: sympy.Basic, call: sympy.Basic) -> list[int] | None:
    """The order of `equation` in each variable of the function `call`, or
    ``None`` if it has a derivative of another function, or in two
    variables at once"""
    import sympy

    highest = dict.fromkeys(call.args, 0)
    for derivative in equation.atoms(sympy.Derivative):
        if derivative.expr != call or len(derivative.variable_count) > 1:
            return None
        symbol, count = derivative.variable_count[0]
        highest[symbol] = max(highest.get(symbol, 0), int(count))
    return list(highest.values())


def is_one(equation: sympy.Basic, call: sympy.Basic) -> bool:
    """Whether `equation` is of first order in one variable of the
    function `call`, ``T(t, x, y)``, and of second order in the other two"""
    return len(call.args) == 3 and sorted(orders(equation, call) or ()) == [1, 2, 2]


def check(equation: sympy.Basic, call: sympy.Basic, where: str) -> tuple[int, tuple[int, int]]:
    """``(along, across)``: the places in `call`, ``T(t, x, y)``, of the
    variable `equation` is of first order in, and of the two it's of
    second order in

    :raises NotSolved: for an equation of any other kind, saying which
    """
    names = [f"${_latex(s)}$" for s in call.args]
    if any(a != call and a.func == call.func for a in equation.atoms(type(call))):
        raise NotSolved(f"{where} uses {call.func.__name__} at a point, which a partial differential equation isn't "
                        "solved with yet")
    highest = orders(equation, call)
    if highest is None:
        raise NotSolved(f"{where} has a derivative in two of {_and(names)} at once, or of a function the solver can't "
                        "work out")
    if sorted(highest) != [1, 2, 2]:
        listed = _and([f"{order} in {name}" for order, name in zip(highest, names)])
        raise NotSolved(f"{where} is of order {listed}: with three variables it's solved for first order in one, the "
                        "time, and second in the other two")
    along = highest.index(1)
    return along, tuple(i for i in range(3) if i != along)


@dataclass
class Parts:
    """A field's equation and its conditions, taken apart

    :ivar call: the unknown function applied to its variables, ``T(t, x,
        y)``
    :ivar where: how the report names the equation
    :ivar along: the place, among the function's variables, of the one
        it's solved along, the time
    :ivar rate: the function's derivative in that variable, in terms of
        `u`, `first` and `second`, the symbols for the function and its
        first and second derivatives in each of the other two, and the
        three variables
    :ivar begin: the condition at the start
    :ivar sides: for each of the two variables across, the conditions at
        its two ends, in no order
    """

    call: sympy.Basic
    where: str
    along: int
    rate: sympy.Basic
    u: sympy.Symbol
    first: tuple
    second: tuple
    begin: _Condition
    sides: tuple

    @property
    def across(self) -> tuple[int, int]:
        """The places of the two variables across"""
        return tuple(i for i in range(3) if i != self.along)

    @property
    def variables(self) -> tuple:
        """The symbols of the variable along and the two across"""
        return (self.call.args[self.along], *(self.call.args[i] for i in self.across))

    @property
    def endless(self) -> bool:
        """Whether a variable across goes to infinity"""
        return any(not math.isfinite(float(condition.place[i])) for i, pair in zip(self.across, self.sides)
                   for condition in pair)

    def slope(self, variable: int) -> tuple[int, int, int]:
        """The slope in the variable across number `variable` (0 or 1), as
        :attr:`.pde._Condition.slopes` has it"""
        return tuple(int(i == self.across[variable]) for i in range(3))


def taken_apart(call: sympy.Basic, equation: sympy.Basic, forms: dict[sympy.Basic, sympy.Basic], where: str,
                conditions: list[tuple[sympy.Basic, str]], known: frozenset = frozenset()) -> Parts:
    """The parts of a field's equation and its conditions

    The parameters are :func:`.pde.taken_apart`'s.

    :raises NotSolved: if they aren't an equation and the five conditions
        it needs
    """
    import sympy
    from sympy.core.function import AppliedUndef

    along, across = check(equation, call, where)
    t, x, y = call.args[along], *(call.args[i] for i in across)
    name = f"${_latex(call.func.__name__)}$"
    ut, u, ux, uy, uxx, uyy = sympy.symbols("u_t u u_x u_y u_xx u_yy", cls=sympy.Dummy, real=True)
    put = {sympy.Derivative(call, t): ut, sympy.Derivative(call, x): ux, sympy.Derivative(call, y): uy,
           sympy.Derivative(call, (x, 2)): uxx, sympy.Derivative(call, (y, 2)): uyy}
    equation = equation.xreplace(put).xreplace({call: u})
    if equation.free_symbols - {t, x, y, ut, u, ux, uy, uxx, uyy} - known or equation.atoms(sympy.Derivative) or any(
            not hasattr(f.func, "_imp_") for f in equation.atoms(AppliedUndef)):
        raise NotSolved(f"{where} has something in it that has no value yet")
    factor = sympy.diff(equation, ut)
    if factor == 0 or factor.has(ut):
        raise NotSolved(f"{where} can't be rearranged for ${name.strip('$')}$'s derivative in ${_latex(t)}$")
    rate = sympy.expand(-equation.subs(ut, 0)/factor) if not factor.free_symbols else -equation.subs(ut, 0)/factor
    needs = (f"it needs {name} at the start of ${_latex(t)}$, for every ${_latex(x)}$ and ${_latex(y)}$, and a "
             f"condition at each end of ${_latex(x)}$ and of ${_latex(y)}$, for every ${_latex(t)}$")
    begins, sides = [], ([], [])
    for residual, there in conditions:
        condition = _Condition(residual, call, forms, there, known)
        fixed = condition.fixed()
        if len(fixed) > 1:
            raise NotSolved(f"{there} gives {name} at one point, or along one line, only: {needs}")
        left = condition.expression.free_symbols - {condition.function, *condition.slopes.values()} - known
        if not fixed or left - (set(call.args) - {call.args[fixed[0]]}):
            raise NotSolved(f"{there} has something in it that has no value yet")
        if fixed == [along]:
            begins.append(condition)
        else:
            sides[across.index(fixed[0])].append(condition)
    if len(begins) != 1 or [len(pair) for pair in sides] != [2, 2]:
        raise NotSolved(f"{needs}; these are {len(begins)}, {len(sides[0])} and {len(sides[1])}")
    begin, = begins
    if begin.slopes:
        raise NotSolved(f"{begin.where} gives a derivative at the start of ${_latex(t)}$: it needs {name} itself there")
    parts = Parts(call, where, along, rate, u, (ux, uy), (uxx, uyy), begin, tuple(map(tuple, sides)))
    for i, (one, other) in enumerate(parts.sides):
        symbol = f"${_latex(call.args[across[i]])}$"
        for condition in (one, other):
            if any(order != parts.slope(i) for order in condition.slopes):
                raise NotSolved(f"{condition.where} has a derivative other than the slope in {symbol}, which a "
                                "partial differential equation isn't solved with yet")
        if one.place[across[i]] == other.place[across[i]]:
            raise NotSolved(f"{_and([one.where, other.where])} are both at the same end of {symbol}: it needs one at "
                            "each end")
    return parts


# ---------------------------------------------------------------- the problem


@dataclass
class Side:
    """The condition on one side

    :ivar at: where the side is, in the variable across it
    :ivar value: for one that gives the function, ``value(t, s)`` of the
        time and the place along the side; else ``None``
    :ivar rise: how fast that value changes, ``rise(t, s)``
    :ivar slope: for one that gives the slope, ``slope(t, s, u)``, toward
        larger x whichever side it's on
    :ivar slope_u: how that slope changes with the function
    :ivar special: the rate and its derivatives there, where a term such as
        ``u_x/x`` has only a limit; ``None`` where the rate holds
    """

    at: float
    value: Callable | None = None
    rise: Callable | None = None
    slope: Callable | None = None
    slope_u: Callable | None = None
    special: list | None = None


@dataclass
class Problem:
    """A field's equation with its conditions, in numbers: ``u_t = rate(t,
    x, y, u, u_x, u_y, u_xx, u_yy)``

    :ivar along: the place of the time among the function's variables
    :ivar start: where the time starts
    :ivar initial: the function there, ``initial(x, y)``
    :ivar sides: ``((low, high), (low, high))``, the :class:`Side` at each
        end of each variable across
    :ivar rate: the rate, and one for each of its derivatives in the last
        five of its arguments
    """

    along: int
    start: float
    initial: Callable
    sides: tuple
    rate: list

    @property
    def across(self) -> tuple[int, int]:
        return tuple(i for i in range(3) if i != self.along)

    @property
    def lengths(self) -> tuple[float, float]:
        return tuple(high.at - low.at for low, high in self.sides)


def read(parts: Parts) -> Problem:
    """The problem an equation and its conditions make

    :raises NotSolved: if it isn't a problem :class:`Solution` solves
    """
    import numpy as np
    import sympy

    t, *space = parts.variables
    name = f"${_latex(parts.call.func.__name__)}$"
    arguments = (t, *space, parts.u, *parts.first, *parts.second)
    start = float(parts.begin.place[parts.along])
    initial = sympy.sympify(parts.begin.solved_for(parts.begin.function, name))
    sides = []
    for i, conditions in enumerate(parts.sides):
        x, along = space[i], space[1 - i]
        at = [float(c.place[parts.across[i]]) for c in conditions]
        if not all(map(math.isfinite, (*at, start))):
            raise NotSolved(f"${_latex(x)}$ goes to infinity: give the condition at a distance the change doesn't reach")
        built = []
        for condition, position in sorted(zip(conditions, at), key=lambda item: item[1]):
            there = parts.rate.subs(x, position)
            single = there.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo)
            if condition.slopes:
                given = sympy.sympify(condition.solved_for(condition.slopes[parts.slope(i)], f"the slope of {name}"))
                value = condition.function if condition.function is not None else sympy.Dummy("u", real=True)
                side = Side(position, slope=_number((t, along, value), given),
                            slope_u=_number((t, along, value), sympy.diff(given, value)))
                if single:
                    special = pde._limit(parts.rate, x, position, parts.first[i], parts.second[i]) if given == 0 else None
                    if special is None:
                        raise NotSolved(f"{parts.where} has a term that grows without limit at "
                                        f"${_latex(x)} = {position:g}$, where the slope of {name} has to be 0: "
                                        f"`kj.at(kj.d({parts.call.func.__name__})/kj.d({x}), {x}=...) == 0`")
                    side.special = _derived(special, arguments)
            else:
                given = sympy.sympify(condition.solved_for(condition.function, name))
                side = Side(position, value=_number((t, along), given), rise=_number((t, along), sympy.diff(given, t)))
            built.append(side)
        sides.append(tuple(built))
    problem = Problem(parts.along, start, _number(tuple(space), initial), tuple(sides), _derived(parts.rate, arguments))
    # it has to spread out, not gather: k*T_xx, not -k*T_xx
    x, y = (pair[0].at + length*np.linspace(0.05, 0.95, 7) for pair, length in zip(problem.sides, problem.lengths))
    with np.errstate(all="ignore"):
        values = np.broadcast_to(np.asarray(problem.initial(x[:, None], y), dtype=float), (x.size, y.size))
        spreading = [np.asarray(problem.rate[which](start, x[:, None], y, values, 0.0, 0.0, 0.0, 0.0), dtype=float)
                     for which in (4, 5)]
    if not np.all(np.isfinite(values)):
        raise NotSolved(f"{parts.begin.where} has no value at some ${_latex(space[0])}$ and ${_latex(space[1])}$")
    if any(np.any(~np.isfinite(part)) or np.any(part <= 0) for part in spreading):
        raise NotSolved(f"with the signs of {parts.where}, {name} would grow without limit instead of spreading out: "
                        f"check the signs of the second derivatives in ${_latex(space[0])}$ and ${_latex(space[1])}$")
    return problem


def _derived(rate, arguments):
    """`rate` and its derivatives in the last five of `arguments`, as
    numeric functions of them"""
    import sympy

    return [_number(arguments, e) for e in (rate, *(sympy.diff(rate, s) for s in arguments[3:]))]


# ---------------------------------------------------------------- the grid


class _Grid:
    """A problem's solution on a grid of `n` by `n` intervals, integrated
    in time as far as it's asked for, and kept"""

    def __init__(self, problem, n, rough=False):
        import numpy as np
        from scipy.sparse import identity, kron

        self.problem = problem
        self.tolerance = pde._ROUGH if rough else pde._TOLERANCE
        self.left = pde._ROUGH_WORK if rough else math.inf
        self.lines = [field._Line(*pair, n) for pair in problem.sides]
        self.x, self.y = (line.x for line in self.lines)
        self.shape = shape = self.x.size, self.y.size
        self.fixed = np.zeros(shape, dtype=bool)
        for i, pair in enumerate(problem.sides):
            for side, end in zip(pair, (0, -1)):
                if side.value is not None:
                    self.fixed[(end, slice(None)) if i == 0 else (slice(None), end)] = True
        self.inside = np.flatnonzero(~self.fixed.ravel())
        nx, ny = shape
        self.across = [kron(self.lines[0].first, identity(ny)).tocsr(), kron(identity(nx), self.lines[1].first).tocsr(),
                       kron(self.lines[0].second, identity(ny)).tocsr(),
                       kron(identity(nx), self.lines[1].second).tocsr()]
        with np.errstate(all="ignore"):
            begin = np.array(np.broadcast_to(np.asarray(problem.initial(self.x[:, None], self.y), dtype=float), shape))
        self.begin = begin
        self.pieces = []
        self.edge = problem.start, begin.ravel()[self.inside]
        first = self.full(problem.start, self.edge[1])
        sizes = [np.max(np.abs(begin), initial=0.0), np.max(np.abs(first), initial=0.0)]
        sizes += [float(np.max(np.abs(slope), initial=0.0))*length for (i, _), slope in
                  self._slopes(problem.start, first).items() for length in [problem.lengths[i]]]
        self.scale = max([s for s in sizes if np.isfinite(s)], default=0.0) or 1.0
        self._states = OrderedDict()

    # -- the values at every point

    def given(self, t, which="value"):
        """What the sides that give the function give, or how fast that
        changes: at a corner between two, halfway between them"""
        import numpy as np

        total, count = np.zeros(self.shape), np.zeros(self.shape)
        for i, pair in enumerate(self.problem.sides):
            for side, end in zip(pair, (0, -1)):
                if side.value is not None:
                    along = self.lines[1 - i].x
                    at = (end, slice(None)) if i == 0 else (slice(None), end)
                    with np.errstate(all="ignore"):
                        total[at] += np.broadcast_to(np.asarray(getattr(side, which)(t, along), dtype=float), along.shape)
                    count[at] += 1
        return total/np.maximum(count, 1)

    def full(self, t, y):
        """The values at every point: `y`, those integrated, with the given
        ones on the sides"""
        u = self.given(t)
        u.ravel()[self.inside] = y
        return u

    def _slopes(self, t, u, which="slope"):
        """The slopes that sides give, ``{(variable, end): one for each
        place along it}``, or how they change with the function"""
        import numpy as np

        found = {}
        for i, pair in enumerate(self.problem.sides):
            for side, end in zip(pair, (0, -1)):
                if side.slope is not None:
                    along = self.lines[1 - i].x
                    with np.errstate(all="ignore"):
                        values = getattr(side, which)(t, along, u[end] if i == 0 else u[:, end])
                    found[i, end] = np.broadcast_to(np.asarray(values, dtype=float), along.shape)
        return found

    def derivatives(self, t, u):
        """``(u_x, u_y, u_xx, u_yy)`` at every point"""
        slopes = self._slopes(t, u)
        found = []
        for order in ("first", "second"):
            for i, line in enumerate(self.lines):
                matrix = getattr(line, order)
                part = matrix @ u if i == 0 else (matrix @ u.T).T
                for (j, end), slope in slopes.items():
                    if j == i:
                        added = slope if order == "first" else line.of_slope[end]*slope
                        if i == 0:
                            part[end] += added
                        else:
                            part[:, end] += added
                found.append(part)
        return found

    def _rates(self, t, u, derivatives, which=0):
        """The rate at every point, or its derivative in the function or
        one of its derivatives (`which` of 1 to 5)"""
        import numpy as np

        problem = self.problem
        found = np.empty_like(u)
        with np.errstate(all="ignore"):
            found[...] = problem.rate[which](t, self.x[:, None], self.y[None, :], u, *derivatives)
            for i, pair in enumerate(problem.sides):
                for side, end in zip(pair, (0, -1)):
                    if side.special is not None:
                        at = (end, slice(None)) if i == 0 else (slice(None), end)
                        found[at] = side.special[which](t, *(self.x[end], self.y) if i == 0 else (self.x, self.y[end]),
                                                        u[at], *(d[at] for d in derivatives))
        return found

    # -- in time

    def rate(self, t, y):
        self.left -= 1
        if self.left < 0:
            raise ValueError(f"the partial differential equation takes too many steps to be integrated past {t:g}")
        u = self.full(t, y)
        return self._rates(t, u, self.derivatives(t, u)).ravel()[self.inside]

    def jacobian(self, t, y):
        """The rates' derivatives in the values, a sparse matrix: they're 0
        but for a point's own value and its four neighbors'"""
        from scipy.sparse import diags

        u = self.full(t, y)
        derivatives = self.derivatives(t, u)
        parts = [self._rates(t, u, derivatives, which) for which in range(1, 6)]
        diagonal = parts[0].copy()
        for (i, end), change in self._slopes(t, u, "slope_u").items():
            at = (end, slice(None)) if i == 0 else (slice(None), end)
            diagonal[at] += (parts[1 + i][at] + parts[3 + i][at]*self.lines[i].of_slope[end])*change
        matrix = diags(diagonal.ravel()) + sum(diags(part.ravel()) @ d for part, d in zip(parts[1:], self.across))
        return matrix.tocsr()[self.inside][:, self.inside].tocsc()

    def cover(self, t):
        """Integrate as far as `t`

        :raises ValueError: if it can't be: the solution grows without limit
        """
        import numpy as np
        from scipy.integrate import solve_ivp

        edge, y = self.edge
        if t <= edge:
            return
        # a little past it, so a search nearby doesn't integrate again each step
        reach = t + 0.1*(t - self.problem.start)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")  # how it stopped is said below
            result = solve_ivp(self.rate, (edge, reach), y, method="BDF", dense_output=True, rtol=self.tolerance,
                               atol=self.tolerance*1e-2*self.scale, jac=self.jacobian)
        end = float(result.t[-1])
        good = result.t.size > 1 and np.all(np.isfinite(result.y[:, -1]))
        if good:
            _sources.record_software("SciPy", "solving differential equations")
            self.pieces.append((edge, end, result.sol))
            self.edge = end, result.y[:, -1]
            self.scale = max(self.scale, float(np.max(np.abs(result.y))))
        if not good or end < t:
            raise ValueError(f"the partial differential equation couldn't be integrated past {end:g} ({result.message})")

    def state(self, t):
        """The function at every point at time `t`"""
        t = float(t)
        if t <= self.problem.start:
            return self.begin
        if t in self._states:
            self._states.move_to_end(t)
            return self._states[t]
        self.cover(t)
        for start, end, solution in self.pieces:
            if t <= end:
                found = self.full(t, solution(t))
                break
        self._states[t] = found
        if len(self._states) > 64:
            self._states.popitem(last=False)
        return found

    def at(self, t, x, y, orders):
        """The function at time `t`, or its derivative of `orders` (in the
        time, then in each variable across), at each of places `x` (a row)
        and `y` (a column): cubic splines through the points, with the
        slopes at the sides that give them"""
        import numpy as np
        from scipy.interpolate import CubicSpline

        u = self.state(t)
        slopes = self._slopes(t, u) if t > self.problem.start else {}
        if orders[0]:
            # how fast it changes: the rate, and on a side that gives the function, how fast that does
            shown = self._rates(t, u, self.derivatives(t, u))
            shown[self.fixed] = self.given(t, "rise")[self.fixed]
            u, slopes = shown, {}

        def ends(i, along):
            return tuple((1, along(slopes[i, end])) if (i, end) in slopes else "not-a-knot" for end in (0, -1))

        rows = CubicSpline(self.x, u, axis=0, bc_type=ends(0, lambda s: s))(x, orders[1])
        columns = CubicSpline(self.y, rows, axis=1, bc_type=ends(1, lambda s: CubicSpline(self.x, s)(x, orders[1])))
        return np.asarray(columns(y, orders[2]))


# ---------------------------------------------------------------- the solution


class Solution(pde.Evaluated):
    """A :class:`Problem`'s solution on a grid, evaluated at a time and a
    place in each of the two variables across

    :param names: the function's three variables' names, in its own order,
        and `units` their units as text
    :param compared: whether it's solved with half as many intervals too,
        to see how good the grid is
    :param rough: whether it's a coarse trial, quick and close

    The other parameters are :class:`.pde.Evaluated`'s.
    """

    def __init__(self, problem: Problem, name: str, names: tuple[str, str, str], units: tuple[str, str, str],
                 compared: bool = True, beyond: bool = False, rough: bool = False) -> None:
        super().__init__(problem, name, names, units, beyond)
        most = min(pde.intervals, MOST_INTERVALS)
        self.intervals = min(most, pde._ROUGH_INTERVALS) if rough else most
        self.fine = _Grid(problem, self.intervals, rough)
        self.coarse = _Grid(problem, max(self.intervals//2, 4), rough) if compared else None

    def evaluate(self, orders: tuple[int, int, int], *points: float | np.ndarray) -> np.ndarray:
        """The function, or its derivative of `orders` in its three
        variables, at the magnitudes `points` of the three

        :raises ValueError: for a point outside the solution
        """
        import numpy as np

        problem = self.problem
        along, across = problem.along, problem.across
        t, x, y = np.broadcast_arrays(*(np.asarray(points[i], dtype=float) for i in (along, *across)))
        shape = t.shape
        t, x, y = self._within(t.ravel(), x.ravel(), y.ravel())
        order = orders[along], orders[across[0]], orders[across[1]]
        halved = pde._halved.get() and self.coarse is not None
        grid = self.coarse if halved else self.fine
        found = self._on(grid, t, x, y, order)
        if self.coarse is not None and not halved and not _uncertainty.trying() and not _uncertainty.perturbing():
            self._compare(found, self._on(self.coarse, t, x, y, order), t, x, y, order)
        return found.reshape(shape)

    def _on(self, grid, t, x, y, order):
        """The values on one grid, a time at a time"""
        import numpy as np

        found = np.empty(t.shape)
        for time in np.unique(t):
            these = np.flatnonzero(t == time)
            # each point by its own row and column of the splines' table
            xs, where_x = np.unique(x[these], return_inverse=True)
            ys, where_y = np.unique(y[these], return_inverse=True)
            found[these] = grid.at(time, xs, ys, order)[where_x, where_y]
        return found

    def _within(self, t, x, y):
        """The points, each within the solution's range: an error for one
        outside it"""
        import numpy as np

        problem = self.problem
        if not all(np.all(np.isfinite(values)) for values in (t, x, y)):
            raise ValueError(f"{self.name} is evaluated at finite values of {', '.join(self.names)}")
        if self.beyond:
            return t, x, y
        name, units = self.names[problem.along], self.units[problem.along]
        if t.size and np.min(t) < problem.start - 1e-9*max(abs(problem.start), self.span()):
            raise ValueError(f"{self.name} is solved from {name} = {problem.start:g}{units} on, not at {name} = "
                             f"{np.min(t):g}{units}")
        found = [np.maximum(t, problem.start)]
        for values, i, (low, high) in zip((x, y), problem.across, problem.sides):
            name, units = self.names[i], self.units[i]
            slack = 1e-9*(high.at - low.at)
            if values.size and (np.min(values) < low.at - slack or np.max(values) > high.at + slack):
                out = np.min(values) if np.min(values) < low.at - slack else np.max(values)
                raise ValueError(f"{self.name} is solved for {name} from {low.at:g} to {high.at:g}{units}, not at "
                                 f"{name} = {out:g}{units}")
            found.append(np.clip(values, low.at, high.at))
        return found

    def _compare(self, found, coarse, t, x, y, order):
        """Warn if half as many intervals change what's asked for by more
        than a part of it"""
        import numpy as np

        apart = np.abs(coarse - found)
        u = self.fine.state(float(np.max(t)))
        begin = self.fine.begin
        size = float(np.max(np.abs(found))) if any(order) else float(
            max(np.max(u), np.max(begin)) - min(np.min(u), np.min(begin)))
        worst = float(np.max(apart)) if apart.size else 0.0
        if worst > pde.COARSE*size and worst > 1e-9*self.fine.scale:
            i = int(np.argmax(apart))
            what = self.name if not any(order) else f"{self.name}'s derivative"
            places = [None]*3
            places[self.problem.along], places[self.problem.across[0]], places[self.problem.across[1]] = t[i], x[i], y[i]
            there = ", ".join(f"{name} = {_digits.as_text(at, 4)}{unit}" for name, at, unit in
                              zip(self.names, places, self.units))
            pde.warn_coarse(f"{what} at {there}", worst/size if size else 1.0, self)

    @property
    def divided(self) -> tuple[int, ...]:
        return self.problem.across

    def looked_at(self) -> list[tuple[int, np.ndarray]]:
        import numpy as np

        problem = self.problem
        return [*((problem.along, stage) for stage in self.times()),
                *((i, np.linspace(low.at, high.at, 41)) for i, (low, high) in zip(problem.across, problem.sides))]

    def not_kept(self, orders: tuple[int, int, int]) -> str | None:
        along, across = self.problem.along, self.problem.across
        if orders[along] > 1 or max(orders[i] for i in across) > 2 or orders[along] and any(orders[i] for i in across):
            return f"of order 1 in {self.names[along]} and 2 in {self.names[across[0]]} and {self.names[across[1]]}"
        return None

    def largest(self, orders: tuple[int, int, int]) -> float:
        import numpy as np

        if orders not in self._largest:
            problem = self.problem
            points = [None]*3
            points[problem.along] = problem.start + self.span()*np.array([0.01, 0.1, 1.0])[:, None, None]
            for i, (low, high) in zip(problem.across, problem.sides):
                points[i] = np.linspace(low.at, high.at, 9).reshape((1, -1, 1) if i == problem.across[0] else (1, 1, -1))
            with _uncertainty.trials(), pde.halved():
                self._largest[orders] = float(np.max(np.abs(self.evaluate(orders, *points))))
        return self._largest[orders]

    def span(self) -> float:
        """About how long a change takes to cross it: the shorter of its
        two lengths, squared, over the diffusivity at the start"""
        import numpy as np

        problem = self.problem
        x, y = (pair[0].at + length*np.linspace(0.05, 0.95, 7) for pair, length in zip(problem.sides, problem.lengths))
        with np.errstate(all="ignore"):
            values = np.broadcast_to(np.asarray(problem.initial(x[:, None], y), dtype=float), (x.size, y.size))
            times = [length**2/np.asarray(problem.rate[which](problem.start, x[:, None], y, values, 0.0, 0.0, 0.0, 0.0),
                                          dtype=float) for which, length in zip((4, 5), problem.lengths)]
        found = min(float(np.min(part[np.isfinite(part) & (part > 0)], initial=math.inf)) for part in times)
        return found if math.isfinite(found) else 1.0

    def checked(self) -> tuple[float, float, float]:
        """``(the most the function changes with half as many intervals,
        from when, to when)``: over the time a change takes to cross it,
        but for the first hundredth, when a sudden change at a side is
        still within an interval of it"""
        import numpy as np

        problem = self.problem
        span = self.span()
        times = problem.start + span*np.array([0.01, 0.03, 0.1, 0.3, 1.0])
        x, y = (pair[0].at + length*np.linspace(0.02, 0.98, 25) for pair, length in zip(problem.sides, problem.lengths))
        apart = 0.0
        for time in times:
            apart = max(apart, float(np.max(np.abs(self.fine.at(time, x, y, (0, 0, 0))
                                                    - self.coarse.at(time, x, y, (0, 0, 0))))))
        return apart, float(times[0]), float(times[-1])
