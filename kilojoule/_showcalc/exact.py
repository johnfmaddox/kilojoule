"""Exact solutions of a linear partial differential equation with constant
coefficients::

    dT/dt = a (d²T/dx² + (m/x) dT/dx) + s        m = 0 a wall, 1 a cylinder, 2 a sphere

- :class:`Series`, between two ends (or from the center of a cylinder or a
  sphere to its surface): a steady part, and a sum of terms that each die
  out in their own time, by separating the variables.
- :class:`Penetration`, from a surface on without an end: in terms of
  ``erfc(x/(2 sqrt(a t)))``.

:func:`linear` reads an equation and its conditions into numbers, or
raises :class:`NotExact`, saying why there's no exact solution here;
:func:`solution` gives the one of the two that fits. How each is reached
is written with the notebook's names by :mod:`.exact_steps`, whose results
are checked against these.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import pde

if TYPE_CHECKING:
    import numpy as np
    import sympy

logger = logging.getLogger(__name__)

#: a term is left out once it has died out to exp(-_GONE) of its size
_GONE = 40.0
#: the most terms used. Just after the start it takes many: 2/sqrt(Fo), with Fo the part of the
#: time a change takes to cross
_MOST = 200_000
#: the most terms whose coefficients are integrated numerically
_MOST_INTEGRATED = 2000
#: how far apart two values that are the same but for rounding can be
_ROUNDING = 1e-9


class NotExact(Exception):
    """Why an equation has no exact solution here, for the solver's report"""


class Mistaken(NotExact):
    """What looks like a mistake in an equation or a condition: with no
    end to its range, a numeric solution wouldn't help either"""


# ---------------------------------------------------------------- the problem


@dataclass
class Linear:
    """A linear problem with constant coefficients, in numbers

    :ivar along: the place, 0 or 1, of the variable it's solved along
        among the function's variables
    :ivar start: where that variable starts
    :ivar low: the end of the other with the smaller x, ``-inf`` for none
    :ivar high: the other end
    :ivar m: 0 for a wall, 1 for a cylinder, 2 for a sphere
    :ivar a: what the second derivative is multiplied by, the diffusivity
    :ivar source: the rate that's added everywhere, such as that of heat
        generated inside
    :ivar t: the symbol of the variable along
    :ivar x: the symbol of the variable across
    :ivar initial: the function at the start, an expression in `x`
    :ivar conditions: ``(A, B, C)`` for each end: ``A*u + B*u_x == C``
    """

    along: int
    start: float
    low: pde.End
    high: pde.End
    m: int
    a: float
    source: float
    t: sympy.Symbol
    x: sympy.Symbol
    initial: sympy.Basic
    conditions: tuple

    @property
    def length(self) -> float:
        return self.high.at - self.low.at

    @property
    def finite(self) -> bool:
        return math.isfinite(self.length)


def _constant(expression) -> float | None:
    """`expression` as a number, if it is one"""
    import sympy

    expression = sympy.sympify(expression)
    if expression.free_symbols:
        expression = sympy.simplify(expression)
    if expression.free_symbols or not expression.is_number:
        return None
    found = complex(expression.evalf())
    return found.real if math.isfinite(found.real) and found.imag == 0 else None


def shape(parts: pde.Parts) -> tuple:
    """``(m, a, source)`` of an equation: which body it's for, what its
    second derivative is multiplied by, and the rate that's added

    :raises NotExact: if it isn't linear with coefficients that don't
        change with the function, the time or the place
    """
    import sympy

    t, x = parts.variables
    name, where = f"${pde._latex(parts.call.func.__name__)}$", parts.where
    own = {parts.u, parts.ux, parts.uxx}
    a = sympy.diff(parts.rate, parts.uxx)
    first = sympy.diff(parts.rate, parts.ux)
    alone = sympy.diff(parts.rate, parts.u)
    if any(part.free_symbols & own for part in (a, first, alone)):
        raise NotExact(f"{where} isn't linear in {name}")
    a, alone = sympy.simplify(a), sympy.simplify(alone)
    if a.free_symbols & {t, x}:
        raise NotExact(f"{where} has a coefficient that changes with ${pde._latex(t)}$ or ${pde._latex(x)}$")
    m = sympy.simplify(first*x/a)
    if m.is_number and abs(float(m) - round(float(m))) < _ROUNDING:
        m = round(float(m))
    if m not in (0, 1, 2):
        raise NotExact(f"{where} has a term with {name}'s slope that isn't a cylinder's or a sphere's")
    if alone != 0:
        raise NotExact(f"{where} has a term with {name} itself in it, not only its derivatives")
    source = sympy.simplify(parts.rate.subs({parts.uxx: 0, parts.ux: 0, parts.u: 0}))
    if source.free_symbols & {t, x}:
        raise NotExact(f"{where} has a source that changes with ${pde._latex(t)}$ or ${pde._latex(x)}$")
    return int(m), a, source


def end(parts: pde.Parts, condition: pde._Condition) -> tuple:
    """``(A, B, C)`` of the `condition` at an end: ``A*u + B*u_x == C``

    :raises NotExact: if it isn't linear, or changes with time
    """
    import sympy

    t, x = parts.variables
    u = condition.function
    slope = condition.slopes.get(parts.slope)
    A = sympy.diff(condition.expression, u) if u is not None else sympy.Integer(0)
    B = sympy.diff(condition.expression, slope) if slope is not None else sympy.Integer(0)
    own = {s for s in (u, slope) if s is not None}
    if (A.free_symbols | B.free_symbols) & own:
        raise NotExact(f"{condition.where} isn't linear in ${condition.name}$")
    C = -condition.expression.subs(dict.fromkeys(own, 0))
    if any(part.free_symbols & {t, x} for part in (A, B, C)):
        raise NotExact(f"{condition.where} changes with ${pde._latex(t)}$")
    return A, B, C


def linear(parts: pde.Parts, again: bool = False) -> Linear:
    """The problem that the `parts` of an equation in numbers make

    :param again: whether it's solved again for its uncertainty, with a
        value moved: far away the function then is what it starts at,
        whatever the condition there says
    :raises NotExact: if it isn't one with an exact solution here
    """
    import sympy

    t, x = parts.variables
    name, x_name = f"${pde._latex(parts.call.func.__name__)}$", f"${pde._latex(x)}$"
    m, a, source = shape(parts)
    a, source = _constant(a), _constant(source)
    if a is None or source is None:
        raise NotExact(f"{parts.where} has something in it that has no value yet")
    if a <= 0:
        raise Mistaken(f"with the signs of {parts.where}, {name} would grow without limit")
    ends = []
    for condition in parts.ends:
        numbers = [_constant(part) for part in end(parts, condition)]
        if any(n is None for n in numbers):
            raise NotExact(f"{condition.where} has something in it that isn't a number")
        ends.append((float(condition.place[parts.across]), tuple(numbers), condition))
    ends.sort(key=lambda item: item[0])
    (low, at_low, _), (high, at_high, _) = ends
    initial = sympy.sympify(parts.begin.solved_for(parts.begin.function, name))
    if initial.free_symbols - {x}:
        raise NotExact(f"{parts.begin.where} has something in it that has no value yet")
    problem = Linear(parts.along, float(parts.begin.place[parts.along]), pde.End(low), pde.End(high), m, a, source, t,
                     x, initial, (at_low, at_high))
    if problem.finite:
        if m and abs(low) > _ROUNDING*high:
            raise NotExact(f"{parts.where} is for a cylinder or a sphere with a hole in it, from {x_name} = {low:g}")
        if m and at_low[0]*1.0 != 0:
            raise NotExact(f"{ends[0][2].where} isn't that the slope is 0 at the center")
        if m and abs(at_low[2]) > 0:
            raise NotExact(f"{ends[0][2].where} gives a slope at the center")
        for (A, B, _), side, (_, _, condition) in zip(problem.conditions, (-1, 1), ends):
            if A*B*side < 0:
                raise Mistaken(f"with the signs of {condition.where}, {name} would grow without limit")
        return problem
    without_end = [item for item in ends if not math.isfinite(item[0])]
    if len(without_end) == 2:
        raise NotExact(f"{x_name} has no end on either side")
    if m:
        raise NotExact(f"{parts.where} is for a cylinder or a sphere, and {x_name} goes to infinity")
    if source:
        raise NotExact(f"{parts.where} has a source, and {x_name} goes to infinity")
    if _constant(initial) is None:
        raise NotExact(f"{name} starts at values that change with {x_name}, and {x_name} goes to infinity")
    (_, (A, B, C), far), = without_end
    begin = _constant(initial)
    size = max(abs(begin), abs(C/A) if A else 0.0)
    if (A and B) or (not A and C) or (A and not again and abs(C/A - begin) > _ROUNDING*size):
        raise Mistaken(f"{far.where} has to be {name}'s value at the start, or a slope of 0: a change at the surface "
                       "never gets that far")
    (at, (A, B, _), near), = (item for item in ends if math.isfinite(item[0]))
    if A*B*(-1 if at == low else 1) < 0:
        raise Mistaken(f"with the signs of {near.where}, {name} would grow without limit")
    return problem


def solution(parts: pde.Parts, name: str, names: tuple[str, str], units: tuple[str, str],
             beyond: bool = False) -> Exact:
    """The exact solution of an equation with its conditions, `parts`, in
    numbers

    The other parameters are :class:`.pde.Evaluated`'s.

    :raises NotExact: if there's none here
    """
    problem = linear(parts, again=beyond)
    return (Series if problem.finite else Penetration)(problem, name, names, units, beyond)


class Exact(pde.Evaluated):
    """An exact solution, evaluated by its formula"""

    def terms_shown(self) -> tuple[list, bool]:
        """``(its terms, whether they're all)``, in its variables' symbols
        and its own units, for the report"""
        raise NotImplementedError

    def alone_from(self, part: float = 0.01) -> float | None:
        """How long after the start its first term alone gives the
        function to `part` of its first range, everywhere: ``None`` if
        there are no others"""
        return None

    def values(self, times: np.ndarray, places: np.ndarray, orders: tuple[int, int]) -> np.ndarray:
        import numpy as np

        problem = self.problem
        order, slope = orders[problem.along], orders[1 - problem.along]
        after = times - problem.start
        found = np.empty((places.size, times.size))
        first = after <= 0
        if first.any():
            found[:, first] = self._at_start(places, order, slope)[:, None]
        if not first.all():
            found[:, ~first] = self._after(after[~first], places, order, slope)
        return found

    def _at_start(self, places, order, slope):
        """The function at the start, or a derivative, at each place"""
        import numpy as np
        import sympy

        problem, x = self.problem, self.problem.x
        begin = problem.initial
        for _ in range(order):
            begin = problem.a*_spread(begin, x, problem.m) + (problem.source if _ == 0 else 0)
        found = pde._number((x,), sympy.diff(begin, x, slope))
        with np.errstate(all="ignore"):
            values = np.broadcast_to(np.asarray(found(places), dtype=float), places.shape).copy()
            wrong = ~np.isfinite(values)
            if wrong.any():  # f'/x at x = 0: a little way off
                values[wrong] = np.broadcast_to(found(places[wrong] + 1e-6*problem.length), places[wrong].shape)
        return values

    def _after(self, after, places, order, slope):
        """The function, or a derivative, at times `after` the start"""
        raise NotImplementedError


def _spread(f, x, m):
    """``f'' + (m/x) f'``, what the equation's second-order part does to
    expression `f`"""
    import sympy

    slope = sympy.diff(f, x)
    return sympy.expand(sympy.diff(slope, x) + (m*slope/x if m else 0))


# ---------------------------------------------------------------- a sum of terms


def _between(f, slope, low, high):
    """Where `f` is 0 between each of `low` and `high`, at which it has
    different signs: Newton's method, halving the range where a step
    leaves it"""
    import numpy as np

    low, high = np.array(low, dtype=float), np.array(high, dtype=float)
    rising = f(low) < 0
    z = (low + high)/2
    for _ in range(200):
        value = f(z)
        below = (value < 0) == rising
        low, high = np.where(below, z, low), np.where(below, high, z)
        with np.errstate(all="ignore"):
            after = z - value/slope(z)
        after = np.where((after > low) & (after < high), after, (low + high)/2)
        done = np.abs(after - z) <= 4e-16*np.abs(after)
        z = after
        if done.all() or np.all(high - low <= 4e-16*high):
            break
    return z


def _bessel_zeros(order, n):
    """The first `n` zeros of J0 or J1 past 0: from McMahon's expansion,
    by Newton's method"""
    import numpy as np
    from scipy.special import j0, j1

    b = (np.arange(1, n + 1) + order/2 - 0.25)*np.pi
    mu = 4*order**2
    z = b - (mu - 1)/(8*b) - 4*(mu - 1)*(7*mu - 31)/(3*(8*b)**3)
    for _ in range(4):
        z = z + j0(z)/j1(z) if order == 0 else z - j1(z)/(j0(z) - j1(z)/z)
    return z


class Series(Exact):
    """A steady part and a sum of terms that die out: ``P(x) + rate*t + sum
    of c_n X_n(x) exp(-a z_n² t)``

    ``P`` meets the conditions at the two ends, so what's left of the
    function meets them with 0 on their right sides, and each ``X_n``
    does. With heat supplied and no way out there's no steady part: then
    ``P`` keeps its shape as it rises at `rate`.
    """

    def __init__(self, problem: Linear, name: str, names: tuple[str, str], units: tuple[str, str],
                 beyond: bool = False) -> None:
        super().__init__(problem, name, names, units, beyond)
        self.keeps = not any(A for A, _, _ in problem.conditions)
        """whether nothing it holds gets out: both ends' slopes are given,
        and one of its terms is a constant"""
        self.steady, self.rate = self._steady_part()
        self.outflow = tuple(math.inf if not B else abs(A/B) for A, B, _ in problem.conditions)
        """each end's ``|A/B|``, such as h/k: 0 for a given slope, ``inf``
        for a given value"""
        self._begin = problem.initial - self._expression(self.steady)
        self._found = None

    def _expression(self, coefficients):
        return sum(c*self.problem.x**n for n, c in enumerate(coefficients))

    def _steady_part(self):
        """``(coefficients, rate)``: P's, of 1, x and x²; and how fast it
        rises"""
        import numpy as np

        p, two = self.problem, 2*(self.problem.m + 1)
        low, high = p.low.at, p.high.at
        (A0, B0, C0), (A1, B1, C1) = p.conditions
        if self.keeps:
            if p.m:
                square = C1/B1/(2*high)
                return (0.0, 0.0, square), p.source + two*p.a*square
            square = (C1/B1 - C0/B0)/(2*p.length)
            return (0.0, C0/B0 - 2*square*low, square), p.source + two*p.a*square
        square = -p.source/(two*p.a)
        if p.m:
            return ((C1 - B1*2*square*high)/A1 - square*high**2, 0.0, square), 0.0
        c0, c1 = np.linalg.solve([[A0, A0*low + B0], [A1, A1*high + B1]],
                                 [C0 - square*(A0*low**2 + 2*B0*low), C1 - square*(A1*high**2 + 2*B1*high)])
        return (float(c0), float(c1), square), 0.0

    def span(self) -> float:
        return self.problem.length**2/self.problem.a

    # -- its terms

    def numbers(self, n: int) -> np.ndarray:
        """The first `n` of the numbers z_n that a term can have, times the
        length: where a function that meets the condition at the lower end
        meets that at the other"""
        import numpy as np
        from scipy.special import j0, j1

        count = np.arange(1, n + 1)
        low, high = (h*self.problem.length for h in self.outflow)
        if self.problem.m == 0:
            turns = (count if self.keeps else count - 1)*np.pi
            if {low, high} <= {0.0, math.inf}:
                return turns + np.pi/2*[low, high].count(math.inf)
            return _between(lambda z: z - np.arctan2(low, z) - np.arctan2(high, z) - turns,
                            lambda z: 1 + _ratio(low, z) + _ratio(high, z), np.maximum(turns, 1e-9), turns + np.pi)
        if self.problem.m == 1:
            if high == 0:
                return _bessel_zeros(1, n)
            zeros = _bessel_zeros(0, n)
            if math.isinf(high):
                return zeros
            before = np.concatenate(([1e-9], _bessel_zeros(1, n)[:-1]))
            return _between(lambda z: z*j1(z) - high*j0(z), lambda z: z*j0(z) + high*j1(z), before, zeros)
        if math.isinf(high):
            return count*np.pi
        before, after = (count*np.pi, (count + 0.5)*np.pi) if high == 0 else (
            np.maximum((count - 1)*np.pi, 1e-6), count*np.pi)
        return _between(lambda z: z*np.cos(z) - (1 - high)*np.sin(z), lambda z: high*np.cos(z) - z*np.sin(z), before,
                        after)

    def shapes(self, z: np.ndarray, x: np.ndarray, slope: int = 0) -> np.ndarray:
        """``X_n``, or a derivative, for each of `z` (a column) at each of
        `x` (a row)"""
        import numpy as np
        from scipy.special import j0, j1

        x = np.asarray(x, dtype=float)[:, None]
        if slope > 1:
            m, inner = self.problem.m, self.shapes(z, x[:, 0], slope - 2)
            if slope > 2 and m:
                raise ValueError(f"{self.name}'s derivative of order {slope} isn't kept")
            if not m:
                return -z**2*inner
            with np.errstate(all="ignore"):
                return np.where(x == 0, -z**2/(m + 1), -z**2*inner - m*self.shapes(z, x[:, 0], 1)/np.where(x == 0, 1, x))
        if self.problem.m == 0:
            angle = z*(x - self.problem.low.at) - np.arctan2(self.outflow[0], z)
            return np.cos(angle) if slope == 0 else -z*np.sin(angle)
        if self.problem.m == 1:
            return j0(z*x) if slope == 0 else -z*j1(z*x)
        angle = z*x
        small = np.abs(angle) < 1e-3
        safe = np.where(small, 1.0, angle)
        if slope == 0:
            return np.where(small, 1 - angle**2/6, np.sin(safe)/safe)
        return z*np.where(small, -angle/3 + angle**3/30, (safe*np.cos(safe) - np.sin(safe))/safe**2)

    def sizes(self, z: np.ndarray) -> np.ndarray:
        """The integral of ``X_n²`` over the body, with ``x**m`` for its
        area"""
        import numpy as np
        from scipy.special import j0, j1

        length, double = self.problem.length, 2*z*self.problem.length
        if self.problem.m == 0:
            turn = np.arctan2(self.outflow[0], z)
            return length/2 + (np.sin(double - 2*turn) + np.sin(2*turn))/(4*z)
        if self.problem.m == 1:
            return length**2/2*(j0(z*length)**2 + j1(z*length)**2)
        return (length/2 - np.sin(double)/(4*z))/z**2

    def amounts(self, z: np.ndarray, f: sympy.Basic) -> np.ndarray:
        """The integral over the body of `f`, an expression in x, times X_n

        For a polynomial f, by parts, with X_n'' + (m/x) X_n' = -z² X_n:
        each time leaves the integral of ``f'' + (m/x) f'``, until that's 0.
        """
        import numpy as np
        import sympy

        problem, x = self.problem, self.problem.x
        total, factor = 0.0, 1.0
        if (chain := _chain(f, x, problem.m)) is not None:
            places = np.array([problem.low.at, problem.high.at])
            weights = np.array([-1.0, 1.0])*(places**problem.m if problem.m else 1.0)
            X, slopes = self.shapes(z, places), self.shapes(z, places, 1)
            for part in chain:
                value, rise = (at_places(e, x, places) for e in (part, sympy.diff(part, x)))
                factor = factor/z**2 if np.ndim(factor) else 1/z**2
                total = total - (weights*value) @ slopes*factor + (weights*rise) @ X*factor
                factor = -factor
            return total
        panels = max(64, z.size)
        nodes, weights = np.polynomial.legendre.leggauss(8)
        edges = np.linspace(problem.low.at, problem.high.at, panels + 1)
        half = np.diff(edges)/2
        at = ((edges[:-1] + half)[:, None] + half[:, None]*nodes).ravel()
        values = at_places(f, x, at)
        if not np.all(np.isfinite(values)):
            raise NotExact(f"a condition of ${pde._latex(self.name)}$ has no value at some places")
        weighted = values*(half[:, None]*weights).ravel()*at**problem.m
        found = np.empty(z.size)
        for part in np.array_split(np.arange(z.size), max(1, z.size*at.size//4_000_000)):
            found[part] = weighted @ self.shapes(z[part], at)
        return found

    def most(self) -> int:
        """The most terms it can have"""
        return most(self._begin, self.problem.x, self.problem.m)

    def terms(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """``(z_n, c_n)`` of the first `n` terms that die out"""
        if self._found is None or self._found[0].size < n:
            size = min(max(n, 64), self.most())
            z = self.numbers(size)/self.problem.length
            self._found = z, self.amounts(z, self._begin)/self.sizes(z)
        z, c = self._found
        return z[:n], c[:n]

    def constant(self) -> float:
        """The term that doesn't die out where nothing gets out: how far
        the average is from P's at the start"""
        return self.average(self._begin) if self.keeps else 0.0

    def average(self, f: sympy.Basic) -> float:
        """The average over the body of `f`, an expression in x"""
        import numpy as np
        import sympy
        from scipy.integrate import quad

        p = self.problem
        weight = p.x**p.m
        whole = (p.high.at**(p.m + 1) - p.low.at**(p.m + 1))/(p.m + 1)
        if f.is_polynomial(p.x):
            return float(sympy.integrate(sympy.expand(f*weight), (p.x, p.low.at, p.high.at)))/whole
        weighted = pde._number((p.x,), f*weight)
        return quad(lambda x: float(np.asarray(weighted(x))), p.low.at, p.high.at, epsrel=1e-11, limit=200)[0]/whole

    # -- its values

    def _after(self, after, places, order, slope):
        import numpy as np

        problem = self.problem
        found = np.zeros((places.size, after.size))
        if order == 0:
            c0, c1, c2 = self.steady
            found += (np.polyval((c2, c1, c0), places) if slope == 0 else 2*c2*places + c1 if slope == 1 else
                      np.full(places.size, 2*c2 if slope == 2 else 0.0))[:, None]
            if slope == 0:
                found += self.rate*after + self.constant()
        elif order == 1 and slope == 0:
            found += self.rate
        # the terms that haven't died out, more of them the sooner after the start
        fo = problem.a*after/problem.length**2
        shortest = _GONE/(np.pi*(self.most() - 2))**2
        fo = np.maximum(fo, shortest)
        needed = np.ceil(np.sqrt(_GONE/fo)/np.pi).astype(int) + 2
        groups = np.ceil(np.log2(needed)).astype(int)
        for group in np.unique(groups):
            these = groups == group
            z, c = self.terms(min(int(np.max(needed[these])), self.most()))
            decays = -problem.a*z**2
            times = fo[these]*problem.length**2/problem.a
            for part in np.array_split(np.arange(z.size), max(1, z.size*(places.size + times.size)//4_000_000)):
                sizes = c[part]*decays[part]**order
                found[:, these] += (self.shapes(z[part], places, slope)*sizes) @ np.exp(np.outer(decays[part], times))
        return found

    def alone_from(self, part: float = 0.01) -> float | None:
        import numpy as np

        problem = self.problem
        across = np.linspace(problem.low.at, problem.high.at, 41)
        begin = np.broadcast_to(np.asarray(pde._number((problem.x,), self._begin)(across), dtype=float), across.shape)
        size = np.max(np.abs(begin - self.constant()))
        z, c = self.terms(60)
        if not size:
            return None
        times = problem.length**2/problem.a*np.logspace(-3, 1.5, 400)
        rest = np.abs((self.shapes(z[1:], across)*c[1:]) @ np.exp(np.outer(-problem.a*z[1:]**2, times)))
        over = np.max(rest, axis=0) > part*size
        if not over.any():
            return None
        last = int(np.flatnonzero(over)[-1])
        return float(times[min(last + 1, times.size - 1)])

    def terms_shown(self, count: int = 2) -> tuple[list, bool]:
        import sympy

        problem, t, x = self.problem, self.problem.t, self.problem.x
        after = sympy.UnevaluatedExpr(t - problem.start) if problem.start else t
        total = [self._expression(self.steady) + self.rate*after + self.constant()]
        z, c = (part.tolist() for part in self.terms(max(count, 40)))
        size = max(map(abs, [*c, *(float(problem.initial.subs(x, end.at)) for end in (problem.low, problem.high))]))
        there = [(zi, ci) for zi, ci in zip(z, c) if abs(ci) > 1e-12*size]  # some are 0 by symmetry
        for zi, ci in there[:count]:
            if problem.m == 0:
                along = sympy.UnevaluatedExpr(x - problem.low.at) if problem.low.at else x
                turn = math.atan2(self.outflow[0], zi)
                X = sympy.cos(zi*along) if turn == 0 else sympy.sin(zi*along) if self.outflow[0] == math.inf else \
                    sympy.cos(zi*along - turn)
            else:
                X = sympy.besselj(0, zi*x) if problem.m == 1 else sympy.sin(zi*x)/x
                ci = ci/zi if problem.m == 2 else ci
            total.append(ci*X*sympy.exp(-problem.a*zi**2*after))
        return total, len(there) <= count


def at_places(f: sympy.Basic, x: sympy.Symbol, places: np.ndarray) -> np.ndarray:
    """The values of `f`, an expression in `x`, at each of `places`; not
    finite where it has none"""
    import numpy as np
    import sympy

    f = sympy.sympify(f)
    if f.is_polynomial(x):
        coefficients = [float(c) for c in sympy.Poly(f, x).all_coeffs()]
        return np.polyval(coefficients, np.asarray(places, dtype=float))
    with np.errstate(all="ignore"):
        return np.broadcast_to(np.asarray(pde._number((x,), f)(places), dtype=float), np.shape(places)).copy()


def _chain(f, x, m):
    """`f` and what the equation's second-order part makes of it again and
    again, up to 0: what integrating `f` times a term by parts leaves.
    ``None`` if that isn't a few polynomials, as of ``x`` in a cylinder,
    which gives ``1/x``."""
    import sympy

    f, found = sympy.expand(f), []
    while f != 0:
        if len(found) == 8 or not f.is_polynomial(x):
            return None
        found.append(f)
        f = _spread(f, x, m)
    return found


def most(f: sympy.Basic, x: sympy.Symbol, m: int) -> int:
    """The most terms used for a series whose coefficients come from the
    integral of `f`, an expression in `x`; `m` is :class:`Linear`'s"""
    return _MOST if _chain(f, x, m) is not None else _MOST_INTEGRATED


def _ratio(h, z):
    """``h/(z² + h²)``, 0 for an ``h`` without limit: how fast
    ``-arctan(h/z)`` rises"""
    return 0.0 if math.isinf(h) else h/(z**2 + h**2)


# ---------------------------------------------------------------- without an end


class Penetration(Exact):
    """Below a surface at x0, without an end: T starts at one value, and the
    surface has a fixed value, a fixed slope, or convection

    With ``y`` the depth, ``G = exp(-y²/(4 a t))/sqrt(pi a t)`` and
    ``H`` the convection coefficient over the conductivity, what's added to
    the starting value is a constant times ::

        erfc(y/(2 sqrt(a t)))                                              a fixed value
        a t G*2 - y erfc(y/(2 sqrt(a t)))                                  a fixed slope
        erfc(y/(2 sqrt(a t))) - exp(H y + H² a t) erfc(y/(2 sqrt(a t)) + H sqrt(a t))      convection

    The slope of the first is -G, of the second minus the first, and of
    the last -H times its own last term.
    """

    def __init__(self, problem: Linear, name: str, names: tuple[str, str], units: tuple[str, str],
                 beyond: bool = False) -> None:
        super().__init__(problem, name, names, units, beyond)
        self.side = 1 if math.isfinite(problem.low.at) else -1
        """1 where x rises into the solid, -1 where it falls"""
        self.surface = problem.low.at if self.side == 1 else problem.high.at
        A, B, C = problem.conditions[0 if self.side == 1 else 1]
        self.begin = _constant(problem.initial)
        self.kind = "value" if not B else "slope" if not A else "convection"
        self.H = 0.0 if self.kind != "convection" else -A/(B*self.side)
        self.size = -C/(B*self.side) if self.kind == "slope" else C/A - self.begin
        """what's multiplied: the surface's or the fluid's value less the
        starting one, or minus the slope into the solid"""

    def times(self) -> list[np.ndarray]:
        import numpy as np

        # with no length to go by: as long as changes take over 1e-4 to 1e4 of its unit
        after = np.concatenate(([0.0], np.logspace(-8, 8, 97)))/self.problem.a
        return [self.problem.start + after]

    def places(self) -> np.ndarray:
        import numpy as np

        return self.surface + self.side*np.concatenate(([0.0], np.logspace(-6, 6, 73)))

    def _after(self, after, places, order, slope):
        import numpy as np
        from scipy.special import erfc, erfcx

        a = self.problem.a
        y = np.broadcast_to((self.side*(places - self.surface))[:, None], (places.size, after.size))
        at = a*after
        n = slope + 2*order  # each derivative along is a times two across
        depth = y/(2*np.sqrt(at))
        gone = np.exp(-depth**2)
        G = [gone/np.sqrt(np.pi*at)]  # and its derivatives in y
        for k in range(n):
            G.append(-(y*G[k] + (k*G[k - 1] if k else 0))/(2*at))
        first = [erfc(depth), *(-g for g in G)]
        if self.kind == "value":
            found = first[n]
        elif self.kind == "slope":
            found = 2*at*G[0] - y*first[0] if n == 0 else -first[n - 1]
        else:
            last = [gone*erfcx(depth + self.H*np.sqrt(at))]
            for k in range(n):
                last.append(self.H*last[k] - G[k])
            found = first[n] - last[n]
        found = self.size*found*self.side**slope*a**order
        return found + (self.begin if order == 0 and slope == 0 else 0)

    def terms_shown(self) -> tuple[list, bool]:
        import sympy

        problem, t, x = self.problem, self.problem.t, self.problem.x
        after = t - problem.start if problem.start else t
        y = self.side*(x - self.surface) if self.surface else self.side*x
        at = problem.a*after
        root = math.sqrt(problem.a)*sympy.sqrt(after)
        first = sympy.erfc(y/(2*root))
        if self.kind == "value":
            return [sympy.Float(self.begin + self.size), -self.size*sympy.erf(y/(2*root))], True
        elif self.kind == "slope":
            terms = [2*self.size/math.sqrt(math.pi)*root*sympy.exp(-y**2/(4*at)), -self.size*y*first]
        else:
            terms = [self.size*first,
                     -self.size*sympy.exp(self.H*sympy.UnevaluatedExpr(y)
                                          + self.H**2*problem.a*sympy.UnevaluatedExpr(after))
                     * sympy.erfc(y/(2*root) + self.H*root)]
        return [sympy.Float(self.begin), *terms], True
