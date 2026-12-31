"""Exact solutions of a field that changes with time, where it's the
product of a solution in each of its two directions::

    dT/dt = a_x (d²T/dx² + (m/x) dT/dx) + a_y d²T/dy²        m = 0 a wall, 1 a cylinder of radius x

That's so where the equation is linear with constant coefficients and no
source, every side is insulated, or is at one temperature ``T_inf``, or
loses heat to it, and the start, less ``T_inf``, is a function of x times a
function of y: most often the same everywhere. Then ::

    T = T_inf + S X(t, x) Y(t, y)

where X and Y each solve the equation in one direction with what its two
sides say of ``T - T_inf`` (:class:`.exact.Series`): a bar is the product of
two walls, and a short cylinder that of a long cylinder and a wall.

:func:`linear` reads an equation and its conditions into numbers, or raises
:class:`.exact.NotExact`, saying why it isn't such a product;
:func:`solution` gives the product. How it's reached is written with the
notebook's names by :mod:`.exact_field_time_steps`, whose results are
checked against these.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import exact, field_time, pde
from .exact import Mistaken, NotExact

if TYPE_CHECKING:
    import numpy as np
    import sympy


# ---------------------------------------------------------------- the problem


@dataclass
class Linear:
    """A field that's the product of a solution in each direction, in
    numbers: ``T = surroundings + scale*X*Y``

    :ivar along: the place of the time among the function's variables
    :ivar start: where the time starts
    :ivar surroundings: the temperature the sides are at, or lose heat to:
        0 where they're all insulated
    :ivar scale: what the product is multiplied by
    :ivar directions: the problem in each direction
        (:class:`.exact.Linear`), which starts at its function of the
        place and has 0 on the right of its two conditions
    """

    along: int
    start: float
    surroundings: float
    scale: float
    directions: tuple

    @property
    def across(self) -> tuple[int, int]:
        """The places of the two variables across"""
        return tuple(i for i in range(3) if i != self.along)

    @property
    def sides(self) -> tuple:
        """The two ends of each variable across"""
        return tuple((direction.low, direction.high) for direction in self.directions)

    @property
    def lengths(self) -> tuple[float, float]:
        return tuple(direction.length for direction in self.directions)


def _nothing(value) -> bool:
    """Whether `value`, a number or an expression, is 0"""
    import sympy

    value = sympy.sympify(value)
    if not value.is_number:
        value = sympy.simplify(value)
    return value == 0 or bool(value.is_number and complex(value) == 0)


def shape(parts: field_time.Parts) -> tuple:
    """``((m, a), (m, a))`` of an equation: for each direction, which body
    it's for, and what its second derivative is multiplied by

    :raises NotExact: if it isn't linear with constant coefficients and no
        source
    """
    import sympy

    t, *space = parts.variables
    name, where = f"${pde._latex(parts.call.func.__name__)}$", parts.where
    own = {parts.u, *parts.first, *parts.second}
    curved = [sympy.diff(parts.rate, s) for s in parts.second]
    slopes = [sympy.diff(parts.rate, s) for s in parts.first]
    alone = sympy.diff(parts.rate, parts.u)
    if any(part.free_symbols & own for part in (*curved, *slopes, alone)):
        raise NotExact(f"{where} isn't linear in {name}")
    if not _nothing(alone):
        raise NotExact(f"{where} has a term with {name} itself in it, not only its derivatives")
    found = []
    for x, a, first in zip(space, curved, slopes):
        a = sympy.simplify(a)
        if a.free_symbols & {t, *space}:
            raise NotExact(f"{where} has a coefficient that changes with " + " or ".join(
                f"${pde._latex(s)}$" for s in (t, *space)))
        m = sympy.simplify(first*x/a)
        if m.is_number and abs(float(m) - round(float(m))) < exact._ROUNDING:
            m = round(float(m))
        if m not in (0, 1):
            raise NotExact(f"{where} has a term with a slope of {name} that isn't that of a cylinder's radius")
        found.append((int(m), a))
    if sum(m for m, _ in found) > 1:
        raise NotExact(f"{where} has the terms of a cylinder's radius in both directions")
    if not _nothing(parts.rate.subs(dict.fromkeys(own, 0))):
        raise NotExact(f"{where} has a source, and with one {name} isn't the product of a solution in each direction")
    return tuple(found)


def end(parts: field_time.Parts, condition: pde._Condition, variable: int) -> tuple:
    """``(A, B, C)`` of the `condition` at an end of the variable across
    number `variable`: ``A*u + B*(the slope) == C``

    :raises NotExact: if it isn't linear, or changes along its side or
        with the time
    """
    import sympy

    u, slope = condition.function, condition.slopes.get(parts.slope(variable))
    A, B = (sympy.diff(condition.expression, s) if s is not None else sympy.Integer(0) for s in (u, slope))
    own = {s for s in (u, slope) if s is not None}
    if (A.free_symbols | B.free_symbols) & own:
        raise NotExact(f"{condition.where} isn't linear in ${condition.name}$")
    C = -condition.expression.subs(dict.fromkeys(own, 0))
    if any(part.free_symbols & set(parts.variables) for part in (A, B, C)):
        raise NotExact(f"{condition.where} changes along its side, or with ${pde._latex(parts.variables[0])}$")
    return A, B, C


def surroundings(ends: list, name: str) -> sympy.Basic | float | None:
    """The one temperature that the sides are at, or lose heat to, from
    ``(A, B, C, where)`` of each; ``None`` where every side is insulated.
    The numbers can be symbols.

    :raises NotExact: if a side gives a slope that isn't 0, or two of them
        differ
    """
    import sympy

    found = None
    for A, B, C, where in ends:
        if _nothing(A):
            if not _nothing(C):
                raise NotExact(f"{where} gives a slope that isn't 0: only where every side is insulated, or at or "
                               f"losing heat to one temperature, is {name} the product of a solution in each "
                               "direction")
            continue
        its = sympy.simplify(sympy.sympify(C)/A)
        if found is None:
            found = its, where
            continue
        apart = sympy.simplify(its - found[0])
        if not (_nothing(apart) or apart.is_number and abs(float(apart)) <= exact._ROUNDING*max(
                abs(float(its)), abs(float(found[0])))):
            raise NotExact(f"{found[1]} and {where} are at, or lose heat to, different temperatures: then {name} isn't "
                           "the product of a solution in each direction")
    return None if found is None else found[0]


def separated(left: sympy.Basic, space: tuple) -> tuple | None:
    """``(scale, a function of x, a function of y)`` whose product
    expression `left` is, with the functions 1 where it doesn't change;
    ``None`` if it isn't such a product"""
    import sympy

    x, y = space
    left = sympy.simplify(left)
    if not left.free_symbols & {x, y}:
        return left, sympy.Integer(1), sympy.Integer(1)
    found = sympy.separatevars(left, symbols=[x, y], dict=True)
    if found is None:
        return None
    return found["coeff"], found[x], found[y]


def taken_off(begin: sympy.Basic, around: sympy.Basic | float | None, space: tuple) -> tuple | None:
    """``(what the start is measured from, scale, a function of x, a
    function of y)``: `begin`, the function at the start, less the first,
    is the product of the other three (:func:`separated`). It's measured
    from `around`, the sides' temperature; with every side insulated
    (``None``), from the part of it that's the same everywhere, or from 0.
    ``None`` if it isn't such a product."""
    import sympy

    begin = sympy.sympify(begin)
    candidates = [around] if around is not None else [begin.as_independent(*space, as_Add=True)[0], sympy.Integer(0)]
    for candidate in candidates:
        apart = separated(begin - candidate, space)
        if apart is not None:
            return candidate, *apart
    return None


def _size(value, number) -> float:
    """How large `value` is, as a number: 0 for one that isn't finite"""
    try:
        size = abs(number(value))
    except (TypeError, ValueError):
        return 0.0
    return size if math.isfinite(size) else 0.0


def normalized(scale: sympy.Basic, functions: list, space: tuple, ends: list, number: Callable = float) -> tuple:
    """``(scale, functions)`` with each of the two `functions` of a place
    made 1 at the first of its lower end, its upper end and the middle
    where it isn't 0, and `scale` multiplied by what it was there: one way
    to share a product between its factors, whatever names or numbers it's
    written with

    :param ends: the two ends of each direction
    :param number: gives an expression without the places as a number
    """
    import sympy

    found = []
    for f, x, (low, high) in zip(functions, space, ends):
        values = [f.subs(x, place) for place in (low, high, (low + high)/2)] if f.has(x) else [f]
        sizes = [_size(value, number) for value in values]
        at = next((value for value, size in zip(values, sizes) if size > 1e-9*max(sizes)), None)
        if at is not None:
            scale, f = scale*at, sympy.simplify(f/at)
        found.append(f)
    return scale, found


def linear(parts: field_time.Parts, again: bool = False) -> Linear:
    """The problem that the `parts` of an equation in numbers make

    :param again: whether it's solved again for its uncertainty, with a
        value moved
    :raises NotExact: if it isn't one that's a product here
    """
    import sympy

    t, *space = parts.variables
    name = f"${pde._latex(parts.call.func.__name__)}$"
    shapes = shape(parts)
    start = float(parts.begin.place[parts.along])
    read = []
    for i, conditions in enumerate(parts.sides):
        x_name = f"${pde._latex(space[i])}$"
        m, a = shapes[i]
        a = exact._constant(a)
        if a is None:
            raise NotExact(f"{parts.where} has something in it that has no value yet")
        if a <= 0:
            raise Mistaken(f"with the signs of {parts.where}, {name} would grow without limit")
        ends = []
        for condition in conditions:
            numbers = [exact._constant(part) for part in end(parts, condition, i)]
            if any(n is None for n in numbers):
                raise NotExact(f"{condition.where} has something in it that isn't a number")
            at = float(condition.place[parts.across[i]])
            if not math.isfinite(at):
                raise NotExact(f"{x_name} goes to infinity, which the product of a solution in each direction isn't "
                               "worked out for")
            ends.append((at, numbers, condition))
        ends.sort(key=lambda item: item[0])
        (low, at_low, first), (high, _, _) = ends
        if m and low < -exact._ROUNDING*high:
            raise Mistaken(f"{parts.where} is for a cylinder, and {x_name} starts below 0, at {low:g}")
        if m and abs(low) <= exact._ROUNDING*high and (at_low[0]*1.0 != 0 or abs(at_low[2]) > 0):
            raise NotExact(f"{first.where} isn't that the slope is 0 at the center")
        for (_, (A, B, _), condition), side in zip(ends, (-1, 1)):
            if A*B*side < 0:
                raise Mistaken(f"with the signs of {condition.where}, {name} would grow without limit")
        read.append((m, a, ends))
    around = surroundings([(A, B, C, condition.where) for _, _, ends in read for _, (A, B, C), condition in ends], name)
    begin = sympy.sympify(parts.begin.solved_for(parts.begin.function, name))
    if begin.free_symbols - set(space):
        raise NotExact(f"{parts.begin.where} has something in it that has no value yet")
    apart = taken_off(begin, around, tuple(space))
    if apart is None:
        raise NotExact(f"{name} starts at values that aren't a function of ${pde._latex(space[0])}$ times a function "
                       f"of ${pde._latex(space[1])}$, once the sides' temperature is taken off")
    around, scale, *functions = apart
    scale, functions = normalized(scale, functions, space, [(ends[0][0], ends[1][0]) for _, _, ends in read])
    around = float(around)
    directions = tuple(
        exact.Linear(0, start, pde.End(ends[0][0]), pde.End(ends[1][0]), m, a, 0.0, t, x, function,
                     tuple((A, B, 0.0) for _, (A, B, _), _ in ends))
        for (m, a, ends), x, function in zip(read, space, functions))
    return Linear(parts.along, start, around, float(scale), directions)


def solution(parts: field_time.Parts, name: str, names: tuple[str, str, str], units: tuple[str, str, str],
             beyond: bool = False) -> Product:
    """The exact solution of a field that changes with time, with its
    conditions, `parts`, in numbers

    The other parameters are :class:`.pde.Evaluated`'s.

    :raises NotExact: if there's none here
    """
    return Product(linear(parts, again=beyond), name, names, units, beyond)


# ---------------------------------------------------------------- the product


class Product(exact.Exact):
    """``T_inf + S X(t, x) Y(t, y)``: the product of a solution in each
    direction

    :ivar parts: the solution in each direction, a
        :class:`.exact.Series`: with nothing on the right of its
        conditions, it's a sum of terms that each die out in their own
        time, and a constant where both its sides are insulated
    """

    def __init__(self, problem: Linear, name: str, names: tuple[str, str, str], units: tuple[str, str, str],
                 beyond: bool = False) -> None:
        super().__init__(problem, name, names, units, beyond)
        self.parts = tuple(
            (exact.Hollow if exact.is_hollow(direction) else exact.Series)(
                direction, name, (names[problem.along], names[i]), (units[problem.along], units[i]), beyond)
            for direction, i in zip(problem.directions, problem.across))

    # -- its values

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
        t, x, y = field_time.Solution._within(self, t.ravel(), x.ravel(), y.ravel())
        order = orders[along], orders[across[0]], orders[across[1]]
        found = np.empty(t.shape)
        for time in np.unique(t):
            these = np.flatnonzero(t == time)
            found[these] = self._at(float(time), x[these], y[these], order)
        return found.reshape(shape)

    def _at(self, time, x, y, order):
        """The values at one time, at pairs of places"""
        import numpy as np

        problem = self.problem
        xs, where_x = np.unique(x, return_inverse=True)
        ys, where_y = np.unique(y, return_inverse=True)
        times = np.array([time])

        def part(i, places, where, rate):
            return self.parts[i].values(times, places, (rate, order[1 + i]))[where, 0]

        if order[0] == 0:
            product = part(0, xs, where_x, 0)*part(1, ys, where_y, 0)
        else:
            # how fast a product changes: each of the two in turn
            product = (part(0, xs, where_x, 1)*part(1, ys, where_y, 0)
                       + part(0, xs, where_x, 0)*part(1, ys, where_y, 1))
        return problem.scale*product + (problem.surroundings if not any(order) else 0.0)

    def not_kept(self, orders: tuple[int, int, int]) -> str | None:
        along, across = self.problem.along, self.problem.across
        if orders[along] > 1 or max(orders[i] for i in across) > 2:
            return f"of order 1 in {self.names[along]} and 2 in {self.names[across[0]]} and {self.names[across[1]]}"
        return None

    def largest(self, orders: tuple[int, int, int]) -> float:
        return field_time.Solution.largest(self, orders)

    @property
    def divided(self) -> tuple[int, ...]:
        return self.problem.across

    def looked_at(self) -> list[tuple[int, np.ndarray]]:
        return field_time.Solution.looked_at(self)

    def span(self) -> float:
        """How long a change takes to cross it, the shorter way"""
        return min(part.span() for part in self.parts)

    # -- its terms

    def _terms(self, i: int, count: int) -> list:
        """The first `count` terms of the solution in direction `i`, the
        slowest to die out first: for each, ``(how fast it dies out, its
        coefficient, its number)``, the number 0 for the constant a
        direction has where both its sides are insulated"""
        part = self.parts[i]
        a = part.problem.a
        found = []
        if part.keeps and (constant := part.constant()) != 0:
            found.append((0.0, float(constant), 0.0))
        z, c = part.terms(count)
        found += [(float(a*zi**2), float(ci), float(zi)) for zi, ci in zip(z, c)]
        return found[:count]

    def _shapes(self, i: int, numbers: list, places: np.ndarray) -> np.ndarray:
        """The functions of the place that terms `numbers` of direction `i`
        have, a column for each, at each of `places`"""
        import numpy as np

        z = np.array(numbers, dtype=float)
        found = np.ones((places.size, z.size))
        if (dying := z > 0).any():
            found[:, dying] = self.parts[i].shapes(z[dying], places)
        return found

    def _pairs(self, count: int) -> list:
        """The `count` terms of the product that are the slowest to die
        out: each a term of one direction times a term of the other,
        ``(how fast, coefficient, (number, number))``, its coefficient
        without the scale"""
        each = [self._terms(i, max(count, 8)) for i in (0, 1)]
        size = max((abs(cx*cy) for _, cx, _ in each[0] for _, cy, _ in each[1]), default=0.0)
        pairs = [(dx + dy, cx*cy, (zx, zy)) for dx, cx, zx in each[0] for dy, cy, zy in each[1]
                 if abs(cx*cy) > 1e-12*size]  # some are 0 by symmetry
        return sorted(pairs, key=lambda pair: pair[0])[:count]

    def alone_from(self, part: float = 0.01) -> float | None:
        import numpy as np

        problem = self.problem
        if not problem.scale:
            return None
        places = [low.at + (high.at - low.at)*np.linspace(0, 1, 13) for low, high in problem.sides]
        pairs = self._pairs(1)
        if not pairs:
            return None
        rate, coefficient, numbers = pairs[0]
        first = coefficient*self._shapes(0, [numbers[0]], places[0])*self._shapes(1, [numbers[1]], places[1]).T
        begin = np.abs(self.evaluate((0, 0, 0), *self._points(problem.start, *places)) - problem.surroundings)
        size = float(np.max(begin))/abs(problem.scale)
        if not size:
            return None
        last = None
        for after in self.span()*np.logspace(-3, 1.5, 120):
            whole = (self.evaluate((0, 0, 0), *self._points(problem.start + after, *places))
                     - problem.surroundings)/problem.scale
            if np.max(np.abs(whole - first*math.exp(-rate*after))) > part*size:
                last = None
            elif last is None:
                last = float(after)
        return last

    def _points(self, time, x, y) -> list:
        """A time, and a grid of places, as :meth:`evaluate` takes them: in
        the order of the function's variables"""
        problem = self.problem
        found = [None]*3
        found[problem.along], found[problem.across[0]], found[problem.across[1]] = time, x[:, None], y[None, :]
        return found

    def terms_shown(self, count: int = 2) -> tuple[list, bool]:
        import sympy

        problem = self.problem
        t = problem.directions[0].t
        after = sympy.UnevaluatedExpr(t - problem.start) if problem.start else t
        total = [sympy.Float(problem.surroundings)]
        pairs = self._pairs(count + 2) if problem.scale else []
        shown = pairs[:count + (not pairs[0][0] if pairs else 0)]
        for rate, coefficient, numbers in shown:
            term = sympy.Float(problem.scale*coefficient)
            for part, z in zip(self.parts, numbers):
                if z:
                    front, X = part.shown(z)
                    term = term*front*X
            if rate:
                total.append(term*sympy.exp(-rate*after))
            else:
                total[0] += term  # what's left in the end, where no side lets heat out
        return total, len(shown) == len(pairs)
