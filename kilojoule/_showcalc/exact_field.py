"""Exact solutions of a steady field that's linear, with constant
coefficients, in a rectangle or a cylinder, solid or with a hole in it::

    a (d²T/dx² + (m/x) dT/dx) + d²T/dy² + s = 0        m = 0 a rectangle, 1 a cylinder of radius x

By separating the variables: a part that meets the conditions at the two
ends of x, and a sum of terms ``X_n(x) Y_n(y)`` whose ``X_n`` meet them
with 0 on their right sides, just as in :class:`.exact.Series`, and whose
``Y_n`` rise from one end of y to the other as ``sinh`` and ``cosh`` do.
So the conditions at the ends of x have to be constant, and those at the
ends of y can change with x. y can go to infinity.

:func:`linear` reads an equation and its conditions into numbers for one
choice of x and y, or raises :class:`.exact.NotExact`; :func:`solution`
takes the choice whose solution takes less to write. How it's reached is
written with the notebook's names by :mod:`.exact_field_steps`, whose
results are checked against these.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..references import _sources
from . import exact, field, pde
from .exact import Mistaken, NotExact

if TYPE_CHECKING:
    import numpy as np
    import sympy

logger = logging.getLogger(__name__)

#: a term is left out once it's smaller than exp(-_GONE) of its size at the side it comes from
_GONE = 40.0
#: the most terms used. At an end that adds a sum they give a slope that has no limit at a corner to within about
#: 1/4000 of the length across from it
_MOST = 20_000
#: about how many values of X_n are worked out at a time, and at most for one evaluation
_AT_ONCE, _BUDGET = 4_000_000, 40_000_000
#: a side adds nothing where what's left of its condition is smaller than this part of it
_NOTHING = 1e-12


# ---------------------------------------------------------------- the problem


@dataclass
class Edge:
    """The condition at one end of a variable: ``A*u + B*u' == C``, with
    the slope toward larger values

    :ivar at: where it is, or infinity
    :ivar C: a number, or an expression in the other variable
    """

    at: float
    A: float
    B: float
    C: float | sympy.Basic


@dataclass
class Linear:
    """A linear steady field with constant coefficients, in numbers

    :ivar along: the place, 0 or 1, of y among the function's variables
    :ivar m: 0 for a rectangle, 1 for a cylinder whose radius is x
    :ivar a: what the second derivative in x is multiplied by, for 1 times
        that in y
    :ivar source: what's added to them
    :ivar x: the symbol of the variable whose functions make the series
    :ivar y: the symbol of the other
    :ivar across: the :class:`Edge` at each end of x
    :ivar ends: the :class:`Edge` at each end of y
    """

    along: int
    m: int
    a: float
    source: float
    x: sympy.Symbol
    y: sympy.Symbol
    across: tuple[Edge, Edge]
    ends: tuple[Edge, Edge]

    @property
    def sides(self) -> tuple:
        """The two ends of each of the function's variables, in order"""
        return (self.ends, self.across) if self.along == 0 else (self.across, self.ends)


def shape(parts: field.Parts, across: int) -> tuple:
    """``(m, a, source)`` of an equation, divided by what its second
    derivative in y is multiplied by

    :param across: the place of x among the function's variables
    :raises NotExact: if it isn't linear with constant coefficients
    """
    import sympy

    name, where = f"${pde._latex(parts.call.func.__name__)}$", parts.where
    x = parts.variables[across]
    own = {parts.u, *parts.first, *parts.second}
    curved, first, alone = ([sympy.diff(parts.residual, s) for s in symbols]
                            for symbols in (parts.second, parts.first, (parts.u,)))
    if any(part.free_symbols & own for part in (*curved, *first, *alone)):
        raise NotExact(f"{where} isn't linear in {name}")
    if sympy.simplify(alone[0]) != 0:
        raise NotExact(f"{where} has a term with {name} itself in it, not only its derivatives")
    a = sympy.simplify(curved[across]/curved[1 - across])
    if a.free_symbols & set(parts.variables):
        raise NotExact(f"{where} has a coefficient that changes with ${pde._latex(parts.variables[0])}$ or "
                       f"${pde._latex(parts.variables[1])}$")
    m = sympy.simplify(first[across]*x/curved[across])
    if m.is_number and abs(float(m) - round(float(m))) < exact._ROUNDING:
        m = round(float(m))
    if m not in (0, 1) or sympy.simplify(first[1 - across]) != 0:
        raise NotExact(f"{where} has a term with a slope of {name} that isn't that of a cylinder's radius")
    source = sympy.simplify(parts.residual.subs(dict.fromkeys(own, 0))/curved[1 - across])
    if source.free_symbols & set(parts.variables):
        raise NotExact(f"{where} has a source that changes with ${pde._latex(parts.variables[0])}$ or "
                       f"${pde._latex(parts.variables[1])}$")
    return int(m), a, source


def end(parts: field.Parts, condition: pde._Condition, place: int) -> tuple:
    """``(A, B, C)`` of the `condition` at an end of variable number
    `place`: ``A*u + B*(the slope) == C``. C can change along the side.

    :raises NotExact: if it isn't linear, or its A or B changes
    """
    import sympy

    u, slope = condition.function, condition.slopes.get(parts.slope(place))
    A, B = (sympy.diff(condition.expression, s) if s is not None else sympy.Integer(0) for s in (u, slope))
    own = {s for s in (u, slope) if s is not None}
    if (A.free_symbols | B.free_symbols) & own:
        raise NotExact(f"{condition.where} isn't linear in ${condition.name}$")
    if (A.free_symbols | B.free_symbols) & set(parts.variables):
        raise NotExact(f"{condition.where} has a coefficient that changes along its side")
    return A, B, -condition.expression.subs(dict.fromkeys(own, 0))


def linear(parts: field.Parts, across: int, again: bool = False) -> Linear:
    """The problem that the `parts` of an equation in numbers make, with
    variable number `across` as x

    :param again: whether it's solved again for its uncertainty, with a
        value moved
    :raises NotExact: if it isn't one with an exact solution here
    """
    import sympy

    along = 1 - across
    x, y = parts.variables[across], parts.variables[along]
    name, x_name, y_name = (f"${pde._latex(s)}$" for s in (parts.call.func.__name__, x, y))
    if not all(map(math.isfinite, field.places(parts, across))):
        raise NotExact(f"{x_name} goes to infinity")
    m, a, source = shape(parts, across)
    a, source = exact._constant(a), exact._constant(source)
    if a is None or source is None or a <= 0:
        raise NotExact(f"{parts.where} has something in it that isn't a number")
    edges = [], []
    for place, found in ((across, edges[0]), (along, edges[1])):
        for condition, at in zip(parts.sides[place], field.places(parts, place)):
            A, B, C = end(parts, condition, place)
            A, B = exact._constant(A), exact._constant(B)
            if A is None or B is None:
                raise NotExact(f"{condition.where} has something in it that isn't a number")
            if place == across:
                if (C := exact._constant(C)) is None:
                    raise NotExact(f"{condition.where} changes along its side")
            elif sympy.sympify(C).free_symbols - {x}:
                raise NotExact(f"{condition.where} has something in it that has no value yet")
            found.append((at, Edge(at, A, B, C), condition))
        found.sort(key=lambda item: item[0])
        for (_, edge, condition), side in zip(found, (-1, 1)):
            if edge.A*edge.B*side < 0:
                raise NotExact(f"with the signs of {condition.where}, {name}'s slope there is the wrong way around")
    if m:
        (low, edge, condition), (high, _, _) = edges[0]
        if low < -exact._ROUNDING*high:
            raise Mistaken(f"{parts.where} is for a cylinder, and {x_name} starts below 0, at {low:g}")
        if abs(low) <= exact._ROUNDING*high and (edge.A or edge.C):
            raise NotExact(f"{condition.where} isn't that the slope is 0 at the center")
    if all(edge.A == 0 for pair in edges for _, edge, _ in pair):
        raise Mistaken(field.any_constant(name))
    endless = [item for item in edges[1] if not math.isfinite(item[0])]
    if len(endless) == 2:
        raise NotExact(f"{y_name} has no end on either side")
    problem = Linear(along, m, a, source, x, y, *(tuple(edge for _, edge, _ in pair) for pair in edges))
    for _, edge, condition in endless:
        _check_far(problem, edge, condition, name, again)
    return problem


def _check_far(problem, edge, condition, name, again):
    """
    :raises NotExact: if the condition at infinity isn't what the ends of
        x bring the function to
    """
    series = _series(problem, "", ("", ""), ("", ""))
    constant, *changing = series.steady
    value = exact._constant(edge.C)
    if edge.B and (edge.A or value != 0) or value is None:
        raise Mistaken(f"{condition.where} has to give {name}, or a slope of 0: nothing is left of the other sides' "
                       "changes that far")
    if series.keeps:
        if series.rate or edge.A:
            raise Mistaken(f"{condition.where} can't hold: with those slopes on its two long sides, {name} is what "
                           "its near end makes it")
    elif edge.A and not again:
        size = max(abs(constant), abs(value/edge.A))
        if any(abs(c) > 0 for c in changing) or abs(constant - value/edge.A) > exact._ROUNDING*size:
            raise Mistaken(f"{condition.where} isn't what the two long sides bring {name} to that far away: give a "
                           "slope of 0 there")


def _series(problem, name, names, units):
    """The functions of x, with the part of the solution that meets the
    conditions at its ends: those of a time series that starts at 0"""
    import sympy

    low, high = problem.across
    across = exact.Linear(
        problem.along, 0.0, pde.End(low.at), pde.End(high.at), problem.m, problem.a, problem.source, problem.y,
        problem.x, sympy.Integer(0), ((low.A, low.B, low.C), (high.A, high.B, high.C)))
    return (exact.Hollow if exact.is_hollow(across) else exact.Series)(across, name, names, units)


def solution(parts: field.Parts, name: str, names: tuple[str, str], units: tuple[str, str],
             beyond: bool = False) -> Separated:
    """The exact solution of a steady field with its conditions, `parts`,
    in numbers

    The other parameters are :class:`.pde.Evaluated`'s.

    :raises NotExact: if there's none here
    """
    found, reasons = [], []
    for across in (0, 1):
        try:
            found.append(Separated(linear(parts, across, again=beyond), name, names, units, beyond))
        except NotExact as why:
            logger.debug("no exact solution across %s: %s", names[across], why)
            reasons.append((across, why))
    if not found:
        ended = [all(map(math.isfinite, field.places(parts, across))) for across in (0, 1)]
        if not any(ended):
            raise NotExact(" and ".join(f"${pde._latex(v)}$" for v in parts.variables) + " both go to infinity")
        # why not across a variable that has two ends
        raise min(reasons, key=lambda item: (not isinstance(item[1], Mistaken), not ended[item[0]]))[1]
    best = min(found, key=lambda one: one.cost)
    best.terms(1)  # which raises for a condition with no value at some places
    return best


# ---------------------------------------------------------------- the series


class Separated(exact.Exact, field.Field):
    """``P(x) + Q(y) + sum of X_n(x) (p_n exp(-k_n (y - y0)) + q_n
    exp(-k_n (y1 - y)))``, with ``k_n = z_n sqrt(a)``

    ``P`` meets the conditions at the two ends of x, and each ``X_n``
    meets them with 0 on their right sides. ``Q`` is 0 but where both
    those ends give the slope: then the average over x can change along y,
    as ``Q`` does. ``p_n`` and ``q_n`` come from the conditions at the
    ends of y: written with ``sinh`` and ``cosh`` the terms would be a
    small number times a large one.
    """

    def __init__(self, problem: Linear, name: str, names: tuple[str, str], units: tuple[str, str],
                 beyond: bool = False) -> None:
        super().__init__(problem, name, names, units, beyond)
        self.series = _series(problem, name, names, units)
        low, high = problem.ends
        self.height = high.at - low.at
        self.left, means = zip(*map(self._left, problem.ends))
        """what's left of the condition at each end of y once P is taken
        out, and Q its average, an expression in x: 0 if that's all there
        is"""
        self.average = self._average(means)
        self._most = min(_MOST, *(exact._MOST if self.series._chain(left) is not None else exact._MOST_INTEGRATED
                                  for left in self.left))
        self._found = None

    def _left(self, edge):
        """``(left, mean)``: `edge`'s C less A times P, 0 where that's
        nothing but rounding; and its average over x where Q takes that,
        with only the rest left"""
        import numpy as np
        import sympy

        if not math.isfinite(edge.at):
            return sympy.Integer(0), 0.0
        x = self.problem.x
        steady = edge.A*self.series._expression(self.series.steady)
        left = sympy.sympify(edge.C - steady)
        mean = self.series.average(left) if self.series.keeps else 0.0
        left = sympy.expand(left - mean) if left.is_polynomial(x) else left - mean
        low, high = (e.at for e in self.problem.across)
        across = low + (high - low)*(np.arange(64) + 0.5)/64
        size, given, taken = (float(np.max(np.abs(exact.at_places(e, x, across)))) for e in (left, edge.C, steady))
        if not math.isfinite(size):
            raise NotExact(f"a condition of ${pde._latex(self.name)}$ has no value at some places")
        return sympy.Integer(0) if size <= _NOTHING*max(given, taken) else left, mean

    def _average(self, means):
        """Q's ``(coefficients of 1, y - y0 and (y - y0)²)``, from where y
        has an end"""
        import numpy as np

        low, high = self.problem.ends
        if not self.series.keeps:
            return 0.0, 0.0, 0.0
        square = -self.series.rate/2
        if not math.isfinite(self.height):
            near, mean = (low, means[0]) if math.isfinite(low.at) else (high, means[1])
            return mean/near.A, 0.0, 0.0
        H = self.height
        c0, c1 = np.linalg.solve([[low.A, low.B], [high.A, high.A*H + high.B]],
                                 [means[0], means[1] - square*(high.A*H**2 + 2*high.B*H)])
        return float(c0), float(c1), square

    @property
    def cost(self) -> tuple[bool, bool, int]:
        """How much its solution takes to write: whether both ends of x
        give the slope, so that the average over x is worked out apart;
        whether the part that meets the conditions there changes with x;
        and how many ends of y add a sum"""
        return self.series.keeps, bool(any(self.series.steady[1:])), sum(left != 0 for left in self.left)

    def most(self) -> int:
        """The most terms it can have"""
        return self._most

    def terms(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(z_n, p_n, q_n)`` of the first `n` terms"""
        import numpy as np

        if self._found is None or self._found[0].size < n:
            size = min(max(n, 64), self.most())
            series, (low, high) = self.series, self.problem.ends
            z = series.numbers(size)/series.problem.length
            sizes = series.sizes(z)
            c0, c1 = (series.amounts(z, left)/sizes if left != 0 else np.zeros(size) for left in self.left)
            k = z*math.sqrt(self.problem.a)
            across = np.exp(-k*self.height) if math.isfinite(self.height) else np.zeros(size)
            # each end's A u + B u', for a term that falls away from it and one that falls toward it
            (from0, to0), (to1, from1) = ((edge.A - edge.B*k, edge.A + edge.B*k) for edge in (low, high))
            size0 = np.where(from0 == 0, 1.0, from0)  # at infinity: its own term is 0
            size1 = np.where(from1 == 0, 1.0, from1)
            both = 1 - to0/size0*to1/size1*across**2
            p = (c0/size0 - to0/size0*c1/size1*across)/both
            q = (c1/size1 - to1/size1*c0/size0*across)/both
            self._found = z, p, q
        z, p, q = self._found
        return z[:n], p[:n], q[:n]

    # -- its values

    def values(self, times: np.ndarray, places: np.ndarray, orders: tuple[int, int]) -> np.ndarray:
        import numpy as np

        problem = self.problem
        order, slope = orders[problem.along], orders[1 - problem.along]
        if self.beyond:  # past an end, its terms would grow
            inside = np.clip(times, problem.ends[0].at, problem.ends[1].at)
            if np.any(inside != times):
                return self._at(inside, places, order, slope) + (times - inside)*self._at(inside, places, order + 1,
                                                                                         slope)
        return self._at(times, places, order, slope)

    def _at(self, y, places, order, slope):
        """The function, or its derivative of `order` in y and `slope` in
        x, one row for each of `places` and one column for each of `y`"""
        import numpy as np

        found = np.zeros((places.size, y.size))
        given = np.zeros(y.size, dtype=bool)
        for edge, left in zip(self.problem.ends, self.left):
            at = y == edge.at
            if at.any() and (values := self._given(edge, places, order, slope)) is not None:
                found[:, at] = values[:, None]
                given |= at
        rest = ~given
        if rest.any():
            found[:, rest] = self._even(y[rest], places, order, slope) + self._summed(y[rest], places, order, slope)
        return found

    def _given(self, edge, places, order, slope):
        """What the condition at an end of y gives there without the sum:
        the function's value, or how it curves, where that's given, or its
        slope from its value; else ``None``"""
        import numpy as np
        import sympy

        problem, x = self.problem, self.problem.x
        given = sympy.sympify(edge.C)
        if edge.B == 0 and order == 0:
            given = given/edge.A
        elif edge.B == 0 and order == 2:
            given = -problem.a*exact._spread(given/edge.A, x, problem.m) - problem.source
        elif edge.B and order == 1:
            given = given/edge.B
        else:
            return None
        found = exact.at_places(sympy.diff(given, x, slope), x, places)
        if not np.all(np.isfinite(found)):
            return None
        if edge.B and edge.A:
            found -= edge.A/edge.B*self._at(np.array([edge.at]), places, 0, slope)[:, 0]
        return found

    def _even(self, y, places, order, slope):
        """P and Q, or a derivative"""
        import numpy as np

        low, high = (edge.at for edge in self.problem.ends)
        found = np.zeros((places.size, y.size))
        if order == 0:
            found += self.series._steady_at(places, slope)[:, None]
        if slope == 0:
            found += np.polynomial.polynomial.polyval(y - (low if math.isfinite(low) else high),
                                                      _derivative(self.average, order))
        return found

    def _summed(self, y, places, order, slope):
        """The sum of the terms, or of their derivative: as many as aren't
        gone at each of `y`

        That's more of them the closer to an end that adds a sum. Where
        it's more than can be used, the last of those used fade out: a sum
        of a slope may not settle on its own, and this gives what it
        stands for but for next to a corner where the function jumps.
        """
        import numpy as np
        from scipy.special import erfc

        problem = self.problem
        found = np.zeros((places.size, y.size))
        adding = [edge.at for edge, left in zip(problem.ends, self.left) if left != 0]
        if not adding:
            return found
        away = np.min([np.abs(y - at) for at in adding], axis=0)
        root = math.sqrt(problem.a)
        most = max(min(self.most(), _BUDGET//places.size), 500)
        with np.errstate(divide="ignore"):
            needed = np.minimum(np.ceil(_GONE*self.series.problem.length/(np.pi*root*away)) + 2, 1e9)
        groups = np.ceil(np.log2(np.minimum(needed, 2*most))).astype(int)
        low, high = (edge.at for edge in problem.ends)
        for group in np.unique(groups):
            these = groups == group
            wanted = int(np.max(needed[these]))
            z, p, q = self.terms(min(wanted, most))
            if wanted > most:
                _sources.record_software("SciPy", "special functions")
                fading = erfc(12*(np.arange(1, z.size + 1)/z.size - 0.5))/2
                p, q = p*fading, q*fading
            for part in np.array_split(np.arange(z.size), max(1, z.size*(places.size + y.size)//_AT_ONCE)):
                k = z[part]*root
                along = 0.0
                if math.isfinite(low):
                    along = (p[part]*(-k)**order)[:, None]*np.exp(np.outer(-k, y[these] - low))
                if math.isfinite(high):
                    along = along + (q[part]*k**order)[:, None]*np.exp(np.outer(-k, high - y[these]))
                found[:, these] += self.series.shapes(z[part], places, slope) @ along
        return found

    def looked_at(self) -> list[tuple[int, np.ndarray]]:
        import numpy as np

        found = []
        for i, (low, high) in enumerate(self.problem.sides):
            if math.isfinite(high.at - low.at):
                found.append((i, np.linspace(low.at, high.at, 81)))
            else:  # its first term dies out over about the length across
                far = self.series.problem.length/math.sqrt(self.problem.a)*np.concatenate(([0.0], np.logspace(-4, 2, 97)))
                found.append((i, low.at + far if math.isfinite(low.at) else high.at - far))
        return found

    def given(self, variable: int, end: int, along: float) -> float | None:
        edge = self.problem.sides[variable][end]
        return None if edge.B else float(exact.at_places(edge.C/edge.A, self.problem.x, along))

    # -- for the report

    def terms_shown(self, count: int = 2) -> tuple[list, bool]:
        import sympy

        problem, series, x, y = self.problem, self.series, self.problem.x, self.problem.y
        low, high = problem.ends

        def since(symbol, start):
            return sympy.UnevaluatedExpr(symbol - start) if start else symbol

        start = low.at if math.isfinite(low.at) else high.at
        total = [series._expression(series.steady) + sum(
            c*since(y, start)**n for n, c in enumerate(self.average))]
        z, p, q = (part.tolist() for part in self.terms(max(count, 40)))
        size = max(map(abs, [*p, *q]))
        there = [terms for terms in zip(z, p, q) if max(map(abs, terms[1:])) > 1e-12*size]
        for zi, pi, qi in there[:count]:
            along = since(x, problem.across[0].at)
            turn = math.atan2(series.outflow[0], zi) if problem.m == 0 else 0
            if isinstance(series, exact.Hollow):
                front, X = series.shown(zi)
                pi, qi = front*pi, front*qi
            else:
                X = sympy.besselj(0, zi*x) if problem.m else sympy.cos(zi*along) if turn == 0 else \
                    sympy.sin(zi*along) if series.outflow[0] == math.inf else sympy.cos(zi*along - turn)
            total.append(X*self._along_shown(zi*math.sqrt(problem.a), pi, qi, since, 1e-12*size))
        return total, len(there) <= count

    def _along_shown(self, k, p, q, since, least):
        """The function of y that a term has, in ``sinh`` and ``cosh`` of
        the distance from the end that it's 0 at, for the report, without
        what's below `least`: what rounding left"""
        import sympy

        y, (low, high) = self.problem.y, self.problem.ends
        if not math.isfinite(high.at):
            return p*sympy.exp(-k*since(y, low.at))
        if not math.isfinite(low.at):
            return q*sympy.exp(k*(sympy.UnevaluatedExpr(y - high.at) if high.at else y))
        # a term's part from each end is 0 at the other: from y1, c sinh(k(y - y0)) + ...
        found = 0
        across = math.exp(-k*self.height)
        for edge, other, away, left in ((high, low, since(y, low.at), self.left[1]),
                                        (low, high, sympy.UnevaluatedExpr(high.at - y), self.left[0])):
            if left == 0:
                continue
            # p e^(-k away) + q e^(-k (H - away)), for this end's share alone
            falls = abs(other.A/other.B)/k if other.B else math.inf
            F = sympy.sinh(k*away) if math.isinf(falls) else sympy.cosh(k*away) if not falls else \
                sympy.cosh(k*away) + falls*sympy.sinh(k*away)
            found += self._share(k, p, q, edge is high, across, least)*F
        return found

    def _share(self, k, p, q, of_high, across, least):
        """What the function of an end's own is multiplied by in a term:
        its size at that end, 0 if below `least`, over the function's
        there"""
        low, high = self.problem.ends
        reflected = [(edge.A + side*edge.B*k)/(edge.A - side*edge.B*k) for edge, side in ((low, 1), (high, -1))]
        # u = p e^(-k η) + q e^(-k(H - η)); the high end's own part has p = -reflected[0]*q*E
        whole = 1 - reflected[0]*reflected[1]*across**2
        if of_high:
            own = (q + reflected[1]*p*across)/whole
            other = low
        else:
            own = (p + reflected[0]*q*across)/whole
            other = high
        if abs(own) < least:
            return 0
        # own*(e^(k away) - r e^(-k away))*E, and sinh is (e^+ - e^-)/2, cosh (e^+ + e^-)/2
        scale = 2*own*across
        return scale if not other.B else scale/(1 + abs(other.A/other.B)/k)


def _derivative(coefficients, order):
    """The coefficients of a polynomial's derivative, of 1, x, x²"""
    import numpy as np

    return np.polynomial.polynomial.polyder(np.array(coefficients, dtype=float), order) if order else coefficients
