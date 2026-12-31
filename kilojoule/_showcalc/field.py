"""A steady field: a partial differential equation of second order in both
of its function's variables, solved numerically

Such an equation is that of steady conduction in a rectangle ::

    kj.d(T(x, y), 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2 == 0

or in a short cylinder, of flow along a rectangular duct, or of a
potential. Every side of the rectangle has a condition: the function
there, which can change along the side, or its slope across it, which may
depend on the function (convection, radiation).

- :func:`taken_apart` reads the equation and its four conditions, and
  raises :class:`.pde.NotSolved`, saying why, if they aren't that.
  :mod:`.exact_field` then solves the ones with an exact solution, and
  :func:`read` makes the others a :class:`Problem` for here.
- :class:`Solution` solves it with differences on a grid whose lines are
  closest together at the sides, where a corner between two temperatures
  makes the field steep. An equation that isn't linear is solved by
  Newton's method. It's done again with half as many intervals each way,
  and how far the two are apart shows how good the grid is.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._uncertainty import _core as _uncertainty, _digits
from ..references import _sources
from . import pde
from .pde import NotSolved, _and, _Condition, _latex, _number

if TYPE_CHECKING:
    import numpy as np
    import sympy

logger = logging.getLogger(__name__)

#: the most steps of Newton's method
_MOST_STEPS = 40


# ---------------------------------------------------------------- the equation


def is_one(equation: sympy.Basic, call: sympy.Basic) -> bool:
    """Whether `equation` is of second order in both variables of the
    function `call`, ``T(x, y)``"""
    import sympy

    highest = dict.fromkeys(call.args, 0)
    for derivative in equation.atoms(sympy.Derivative):
        if derivative.expr != call:
            return False
        for symbol, count in derivative.variable_count:
            highest[symbol] = max(highest.get(symbol, 0), int(count))
    return len(call.args) == 2 and list(highest.values()) == [2, 2]


def _curvatures(equation, call):
    """What the second derivatives in the two variables are multiplied by"""
    import sympy

    found = []
    for symbol in call.args:
        second = sympy.Dummy("u_xx", real=True)
        found.append(sympy.diff(equation.xreplace({sympy.Derivative(call, (symbol, 2)): second}), second))
    return found


def check(equation: sympy.Basic, call: sympy.Basic, where: str) -> None:
    """
    :raises NotSolved: if the equation of second order in both variables is
        a wave's, or has a derivative in both at once
    """
    pde.orders_apart(equation, call, where)
    a, b = _curvatures(equation, call)
    if a.is_number and b.is_number and float(a)*float(b) < 0:
        raise NotSolved(f"{where} is a wave's, with second derivatives of opposite signs, which isn't solved yet")


@dataclass
class Parts:
    """A steady field's equation and its conditions, taken apart

    :ivar call: the unknown function applied to its variables, ``T(x, y)``
    :ivar where: how the report names the equation
    :ivar residual: the equation's, in terms of `u`, `first` and `second`,
        the symbols for the function and its first and second derivatives
        in each variable, and the two variables
    :ivar sides: for each variable, the conditions at its two ends, in no
        order
    """

    call: sympy.Basic
    where: str
    residual: sympy.Basic
    u: sympy.Symbol
    first: tuple
    second: tuple
    sides: tuple

    @property
    def variables(self) -> tuple:
        return self.call.args

    @property
    def endless(self) -> bool:
        """Whether a variable goes to infinity"""
        return any(c.place[i].is_infinite for i, conditions in enumerate(self.sides) for c in conditions)

    @staticmethod
    def slope(variable: int) -> tuple[int, int]:
        """The slope in variable number `variable`, as
        :attr:`.pde._Condition.slopes` has it"""
        return (1, 0) if variable == 0 else (0, 1)


def taken_apart(call: sympy.Basic, equation: sympy.Basic, forms: dict[sympy.Basic, sympy.Basic], where: str,
                conditions: list[tuple[sympy.Basic, str]], known: frozenset = frozenset()) -> Parts:
    """The parts of a steady field's equation and its conditions

    The parameters are :func:`.pde.taken_apart`'s.

    :raises NotSolved: if they aren't an equation and the four conditions
        it needs
    """
    import sympy
    from sympy.core.function import AppliedUndef

    check(equation, call, where)
    x, y = call.args
    name = f"${_latex(call.func.__name__)}$"
    u, ux, uy, uxx, uyy = sympy.symbols("u u_x u_y u_xx u_yy", cls=sympy.Dummy, real=True)
    put = {sympy.Derivative(call, x): ux, sympy.Derivative(call, y): uy, sympy.Derivative(call, (x, 2)): uxx,
           sympy.Derivative(call, (y, 2)): uyy}
    residual = equation.xreplace(put).xreplace({call: u})
    if residual.free_symbols - {x, y, u, ux, uy, uxx, uyy} - known or residual.atoms(sympy.Derivative) or any(
            not hasattr(f.func, "_imp_") for f in residual.atoms(AppliedUndef)):
        raise NotSolved(f"{where} has something in it that has no value yet")
    sides = [], []
    for given, there in conditions:
        condition = _Condition(given, call, forms, there, known)
        fixed = condition.fixed()
        if len(fixed) == 2:
            raise NotSolved(f"{there} gives {name} at one point only: it needs a condition on each side, "
                            f"at each end of ${_latex(x)}$ for every ${_latex(y)}$, and the other way around")
        left = condition.expression.free_symbols - {condition.function, *condition.slopes.values()} - known
        if not fixed or left - {call.args[1 - fixed[0]]}:
            raise NotSolved(f"{there} has something in it that has no value yet")
        place, = fixed
        if any(order != Parts.slope(place) for order in condition.slopes):
            raise NotSolved(f"{there} has a derivative other than the slope in ${_latex(call.args[place])}$, which a "
                            "partial differential equation isn't solved with yet")
        sides[place].append(condition)
    if [len(s) for s in sides] != [2, 2]:
        raise NotSolved(f"it needs one condition at each end of ${_latex(x)}$ and one at each end of ${_latex(y)}$; "
                        f"these are {len(sides[0])} and {len(sides[1])}")
    for i, (one, other) in enumerate(sides):
        if one.place[i] == other.place[i]:
            raise NotSolved(f"{_and([one.where, other.where])} are both at the same end of ${_latex(call.args[i])}$: "
                            "it needs one at each end")
    return Parts(call, where, residual, u, (ux, uy), (uxx, uyy), tuple(map(tuple, sides)))


# ---------------------------------------------------------------- the problem


@dataclass
class Side:
    """The condition on one side

    :ivar at: where the side is, in the variable across it
    :ivar value: for one that gives the function, ``value(s)`` of the
        place along the side; else ``None``
    :ivar slope: for one that gives the slope, ``slope(s, u)``, toward
        larger x whichever side it's on
    :ivar slope_u: how that slope changes with the function
    :ivar special: the equation's residual and its derivatives there, where
        a term such as ``u_x/x`` has only a limit; ``None`` where the
        residual holds
    """

    at: float
    value: Callable | None = None
    slope: Callable | None = None
    slope_u: Callable | None = None
    special: list | None = None


@dataclass
class Problem:
    """A steady field's equation with its conditions, in numbers

    :ivar residual: a function of ``(x, y, u, u_x, u_y, u_xx, u_yy)``,
        and one for each of its derivatives in the last five
    :ivar sides: ``((low, high), (low, high))``, the :class:`Side` at each
        end of each variable
    :ivar along: the variable whose places are the columns of what a
        solution gives (:meth:`.pde.Evaluated.values`)
    """

    residual: list
    sides: tuple
    along: int = 1

    @property
    def lengths(self) -> tuple[float, float]:
        return tuple(high.at - low.at for low, high in self.sides)


def places(parts: Parts, variable: int) -> list[float]:
    return [float(c.place[variable]) for c in parts.sides[variable]]


def read(parts: Parts) -> Problem:
    """The problem an equation and its conditions make

    :raises NotSolved: if it isn't a problem :class:`Solution` solves
    """
    import numpy as np
    import sympy

    name = f"${_latex(parts.call.func.__name__)}$"
    arguments = (*parts.variables, parts.u, *parts.first, *parts.second)
    sides = []
    for i, conditions in enumerate(parts.sides):
        at = places(parts, i)
        x, along = parts.variables[i], parts.variables[1 - i]
        if not all(map(math.isfinite, at)):
            raise NotSolved(f"${_latex(x)}$ goes to infinity: give the condition at a distance where nothing changes "
                            "any more")
        built = []
        for condition, position in sorted(zip(conditions, at), key=lambda item: item[1]):
            special = None
            there = parts.residual.subs(x, position)
            single = there.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo)
            if condition.slopes:
                given = sympy.sympify(condition.solved_for(condition.slopes[parts.slope(i)], f"the slope of {name}"))
                value = condition.function if condition.function is not None else sympy.Dummy("u", real=True)
                side = Side(position, slope=_number((along, value), given),
                            slope_u=_number((along, value), sympy.diff(given, value)))
                if single:
                    special = pde._limit(parts.residual, x, position, parts.first[i], parts.second[i]) \
                        if given == 0 else None
                    if special is None:
                        raise NotSolved(f"{parts.where} has a term that grows without limit at "
                                        f"${_latex(x)} = {position:g}$, where the slope of {name} has to be 0: "
                                        f"`kj.at(kj.d({parts.call.func.__name__})/kj.d({x}), {x}=...) == 0`")
                    side.special = _derived(special, arguments)
            else:
                given = sympy.sympify(condition.solved_for(condition.function, name))
                side = Side(position, value=_number((along,), given))
            built.append(side)
        sides.append(tuple(built))
    problem = Problem(_derived(parts.residual, arguments), tuple(sides))
    x, y = (side[0].at + length*np.linspace(0.05, 0.95, 7) for side, length in zip(problem.sides, problem.lengths))
    guess = _guess(problem)
    with np.errstate(all="ignore"):
        a, b = (np.asarray(problem.residual[i](x[:, None], y, guess, 0.0, 0.0, 0.0, 0.0), dtype=float) for i in (4, 5))
    if not np.all(a*b > 0):
        raise NotSolved(f"with the signs of {parts.where}, {name} isn't a steady field: the second derivatives in "
                        f"${_latex(parts.variables[0])}$ and ${_latex(parts.variables[1])}$ need the same sign")
    if all(side.value is None and not np.any(side.slope_u(0.5, guess)) for pair in problem.sides for side in pair) and \
            not parts.residual.has(parts.u):
        raise NotSolved(any_constant(name))
    return problem


def any_constant(name: str) -> str:
    """Why a field with only slopes on its sides isn't solved"""
    return f"every side gives the slope of {name} only, and any constant can be added to it: give {name} itself on one side"


def _derived(residual, arguments):
    """`residual` and its derivatives in the last five of `arguments`, as
    numeric functions of them"""
    import sympy

    return [_number(arguments, e) for e in (residual, *(sympy.diff(residual, s) for s in arguments[2:]))]


def _guess(problem) -> float:
    """A constant to start from, near what the sides keep the function at:
    the average of those given, and of where a slope that depends on it is
    0, such as the temperature of the air"""
    import numpy as np
    from scipy.optimize import brentq

    found = []
    for i, pair in enumerate(problem.sides):
        low, high = (side.at for side in problem.sides[1 - i])
        middle = (low + high)/2
        for side in pair:
            with np.errstate(all="ignore"):
                if side.value is not None:
                    found.append(float(side.value(middle)))
                    continue
                points = np.concatenate((-np.logspace(6, -3, 40), [0.0], np.logspace(-3, 6, 200)))
                slopes = np.array([float(side.slope(middle, u)) for u in points])
                for k in np.flatnonzero(slopes[:-1]*slopes[1:] <= 0)[::-1]:
                    if np.isfinite(slopes[k:k + 2]).all() and slopes[k] != slopes[k + 1]:
                        found.append(brentq(lambda u: float(side.slope(middle, u)), points[k], points[k + 1]))
                        break
    return float(np.mean(found)) if found else 0.0


# ---------------------------------------------------------------- the grid


class _Line:
    """The grid's places in one variable, `n` intervals from the low side
    to the high one, and the derivatives there as matrices

    Where a side gives the slope, its row of the first derivative is empty
    and the slope is added; its row of the second derivative is that of
    the curve with that slope through the next place, ``2((u_1 - u_0)/h -
    slope)/h``.
    """

    def __init__(self, low, high, n):
        import numpy as np
        from scipy.sparse import diags

        x = low.at + (high.at - low.at)*(1 - np.cos(np.pi*np.arange(n + 1)/n))/2
        x[0], x[-1] = low.at, high.at
        self.x = x
        h = np.diff(x)
        before, after = h[:-1], h[1:]
        zero = [0.0]
        self.first = diags([np.concatenate((-after/(before*(before + after)), zero)),
                            np.concatenate((zero, (after - before)/(before*after), zero)),
                            np.concatenate((zero, before/(after*(before + after))))], [-1, 0, 1], format="csr")
        self.second = diags([np.concatenate((2/(before*(before + after)), [2/h[-1]**2])),
                             np.concatenate(([-2/h[0]**2], -2/(before*after), [-2/h[-1]**2])),
                             np.concatenate(([2/h[0]**2], 2/(after*(before + after))))], [-1, 0, 1], format="csr")
        #: what an end's slope adds to the second derivative there
        self.of_slope = -2/h[0], 2/h[-1]


class _Grid:
    """A problem's solution on a grid of `n` by `n` intervals"""

    def __init__(self, problem, n):
        import numpy as np

        self.problem = problem
        self.lines = [_Line(*pair, n) for pair in problem.sides]
        self.x, self.y = (line.x for line in self.lines)
        shape = self.x.size, self.y.size
        self.fixed = np.zeros(shape, dtype=bool)
        given, count = np.zeros(shape), np.zeros(shape)
        for i, pair in enumerate(problem.sides):
            for side, end in zip(pair, (0, -1)):
                if side.value is not None:
                    at = (end, slice(None)) if i == 0 else (slice(None), end)
                    given[at] += np.broadcast_to(np.asarray(side.value(self.lines[1 - i].x), dtype=float),
                                                 self.lines[1 - i].x.shape)
                    count[at] += 1
        self.fixed = count > 0
        # a corner between two sides with different values: halfway between them
        self.given = given/np.maximum(count, 1)
        self.u = self._solved()

    def _slopes(self, u, which="slope"):
        """The slopes that sides give, ``{(variable, end): one for each
        place along it}``, or how they change with the function"""
        import numpy as np

        found = {}
        for i, pair in enumerate(self.problem.sides):
            for side, end in zip(pair, (0, -1)):
                if side.slope is not None:
                    along = self.lines[1 - i].x
                    values = getattr(side, which)(along, u[end] if i == 0 else u[:, end])
                    found[i, end] = np.broadcast_to(np.asarray(values, dtype=float), along.shape)
        return found

    def derivatives(self, u):
        """``(u_x, u_y, u_xx, u_yy)`` at every point"""
        slopes = self._slopes(u)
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

    def _equation(self, u, derivatives, which):
        """The equation's residual at every point, or its derivative in the
        function or one of its derivatives (`which` of 1 to 5)"""
        import numpy as np

        x, y = self.x[:, None], self.y[None, :]
        problem = self.problem
        found = np.empty_like(u)
        with np.errstate(all="ignore"):
            found[...] = problem.residual[which](x, y, u, *derivatives)
            for i, pair in enumerate(problem.sides):
                for side, end in zip(pair, (0, -1)):
                    if side.special is not None:
                        at = (end, slice(None)) if i == 0 else (slice(None), end)
                        found[at] = side.special[which](*(self.x[end], self.y) if i == 0 else (self.x, self.y[end]),
                                                        u[at], *(d[at] for d in derivatives))
        return found

    def _solved(self):
        import numpy as np
        from scipy.sparse import diags, identity, kron
        from scipy.sparse.linalg import splu

        shape = self.fixed.shape
        fixed = self.fixed.ravel()
        guess = _guess(self.problem)
        u = np.where(self.fixed, self.given, guess)
        nx, ny = shape
        across = [kron(self.lines[0].first, identity(ny)), kron(identity(nx), self.lines[1].first),
                  kron(self.lines[0].second, identity(ny)), kron(identity(nx), self.lines[1].second)]
        scale = max(float(np.max(np.abs(u))), 1e-300)
        inside = np.flatnonzero(~fixed)
        before = math.inf
        for _ in range(_MOST_STEPS):
            derivatives = self.derivatives(u)
            residual = self._equation(u, derivatives, 0)
            parts = [self._equation(u, derivatives, which) for which in range(1, 6)]
            if not all(np.all(np.isfinite(part.ravel()[inside])) for part in (residual, *parts)):
                raise NotSolved("it couldn't be solved on a grid: it has no value at some places")
            diagonal = parts[0].copy()
            for (i, end), change in self._slopes(u, "slope_u").items():
                at = (end, slice(None)) if i == 0 else (slice(None), end)
                diagonal[at] += (parts[1 + i][at] + parts[3 + i][at]*self.lines[i].of_slope[end])*change
            matrix = diags(diagonal.ravel()) + sum(diags(part.ravel()) @ d for part, d in zip(parts[1:], across))
            matrix = matrix.tocsr()[inside][:, inside].tocsc()
            step = np.zeros(u.size)
            try:
                step[inside] = splu(matrix).solve(-residual.ravel()[inside])
            except RuntimeError as error:  # a singular matrix
                raise NotSolved(f"it couldn't be solved on a grid ({error})") from None
            step = step.reshape(shape)
            size = float(np.max(np.abs(step)))
            if not math.isfinite(size):
                raise NotSolved("it couldn't be solved on a grid: it has more than one solution, or none")
            u = u + step*min(1.0, 2*before/size if size else 1.0)
            scale = max(scale, float(np.max(np.abs(u))))
            if size <= 1e-11*scale or size <= 1e-8*scale and size >= before/2:
                _sources.record_software("SciPy", "solving differential equations")
                return u
            before = size
        raise NotSolved("it couldn't be solved on a grid: Newton's method didn't settle")

    def at(self, x, y, orders):
        """The function, or its derivative of `orders`, at each of places
        `x` (a row) and `y` (a column): cubic splines through the points,
        with the slopes at the sides that give them"""
        import numpy as np
        from scipy.interpolate import CubicSpline

        slopes = self._slopes(self.u)

        def ends(i, along):
            """The end conditions of a spline in variable `i`; `along`
            takes a side's slopes to the places along it"""
            return tuple((1, along(slopes[i, end])) if (i, end) in slopes else "not-a-knot" for end in (0, -1))

        rows = CubicSpline(self.x, self.u, axis=0, bc_type=ends(0, lambda s: s))(x, orders[0])
        columns = CubicSpline(self.y, rows, axis=1, bc_type=ends(
            1, lambda s: CubicSpline(self.x, s)(x, orders[0])))
        return np.asarray(columns(y, orders[1]))


# ---------------------------------------------------------------- the solution


class Field(pde.Evaluated):
    """A steady field's solution, evaluated at places in both its
    variables. `beyond` is :class:`.pde.Evaluated`'s: whether it goes on a
    little past the sides"""

    def _inside(self, t, x):
        import numpy as np

        found = [None, None]
        found[self.problem.along], found[1 - self.problem.along] = t, x
        for i, values in enumerate(found):
            name, units = self.names[i], self.units[i]
            low, high = (side.at for side in self.problem.sides[i])
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{self.name} is evaluated at finite values of {self.names[0]} and {self.names[1]}")
            if self.beyond:
                continue
            finite = [abs(v) for v in (low, high) if math.isfinite(v)]
            slack = 1e-9*(high - low if math.isfinite(high - low) else max(finite))
            if values.size and (np.min(values) < low - slack or np.max(values) > high + slack):
                out = np.min(values) if np.min(values) < low - slack else np.max(values)
                ends = f"from {low:g} to {high:g}{units}" if math.isfinite(high - low) else (
                    f"from {low:g}{units} on" if math.isfinite(low) else f"up to {high:g}{units}")
                raise ValueError(f"{self.name} is solved for {name} {ends}, not at {name} = {out:g}{units}")
            found[i] = np.clip(values, low, high)
        return found[self.problem.along], found[1 - self.problem.along]

    @property
    def divided(self) -> tuple[int, ...]:
        return 0, 1

    def looked_at(self) -> list[tuple[int, np.ndarray]]:
        import numpy as np

        return [(i, np.linspace(low.at, high.at, 81)) for i, (low, high) in enumerate(self.problem.sides)]

    def given(self, variable: int, end: int, along: float) -> float | None:
        """The value that the side at an end (0 or 1) of a variable gives
        at `along`, a place in the other; ``None`` if it gives the slope"""
        value = self.problem.sides[variable][end].value
        return None if value is None else float(value(along))

    def jumps(self) -> list[tuple[tuple[int, int], tuple[float, float]]]:
        """The corners where two sides give different values, and the
        slope has no limit: for each, which end of each variable it's at,
        and the values of the sides at those"""
        found = []
        for ends in itertools.product((0, 1), repeat=2):
            corner = [pair[end].at for pair, end in zip(self.problem.sides, ends)]
            if not all(map(math.isfinite, corner)):
                continue
            values = tuple(self.given(i, end, corner[1 - i]) for i, end in enumerate(ends))
            if None not in values and not math.isclose(*values, rel_tol=1e-9):
                found.append((ends, values))
        return found

    def not_kept(self, orders: tuple[int, int]) -> str | None:
        return "of order 2 in both" if max(orders) > 2 else None


class Solution(Field):
    """A :class:`Problem`'s solution on a grid

    The parameters are :class:`.pde.Solution`'s.
    """

    def __init__(self, problem: Problem, name: str, names: tuple[str, str], units: tuple[str, str],
                 compared: bool = True, beyond: bool = False, rough: bool = False) -> None:
        super().__init__(problem, name, names, units, beyond)
        self.intervals = min(pde.intervals, pde._ROUGH_INTERVALS) if rough else pde.intervals
        self.fine = _Grid(problem, self.intervals)
        self.coarse = _Grid(problem, max(self.intervals//2, 4)) if compared else None

    def values(self, times: np.ndarray, places: np.ndarray, orders: tuple[int, int]) -> np.ndarray:
        import numpy as np

        halved = pde._halved.get() and self.coarse is not None
        found = (self.coarse if halved else self.fine).at(places, times, orders)
        if self.coarse is not None and not halved and not _uncertainty.trying() and not _uncertainty.perturbing():
            apart = np.abs(self.coarse.at(places, times, orders) - found)
            u = self.fine.u
            size = float(np.max(np.abs(found))) if any(orders) else float(np.max(u) - np.min(u))
            worst = float(np.max(apart))
            if worst > pde.COARSE*size and worst > 1e-9*float(np.max(np.abs(u))):
                i, j = np.unravel_index(int(np.argmax(apart)), apart.shape)
                what = self.name if not any(orders) else f"{self.name}'s derivative"
                there = " and ".join(f"{name} = {_digits.as_text(at, 4)}{unit}" for name, at, unit in
                                     zip(self.names, (places[i], times[j]), self.units))
                pde.warn_coarse(f"{what} at {there}", worst/size if size else 1.0, self)
        return found

    def checked(self) -> float:
        """The most the function changes with half as many intervals, but
        for the corners, where it can jump"""
        import numpy as np

        x, y = (side[0].at + length*np.linspace(0.02, 0.98, 41) for side, length in
                zip(self.problem.sides, self.problem.lengths))
        return float(np.max(np.abs(self.fine.at(x, y, (0, 0)) - self.coarse.at(x, y, (0, 0)))))
