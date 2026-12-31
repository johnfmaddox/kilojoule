"""A partial differential equation of one unknown function of two
variables, solved numerically

The solver hands over an equation such as ::

    rho*c_p*kj.d(T)/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2

and its conditions as residuals, sympy expressions that are 0 where the
equation holds. It's one this module solves when it's of first order in
one variable, the one it's solved *along* (time, or the distance down a
pipe), and of second order in the other, the one it's solved *across*
(the depth in a wall, or a radius). It needs the function where the first
variable starts, and one condition at each end of the second: the
function there, or its slope, which may depend on the function
(convection, radiation).

- :func:`reduced` takes the functions given in terms of others out of a
  system (``q == -k*kj.d(T)/kj.d(x)``), to leave one equation in one
  function.
- An equation of second order in both variables, a steady field, goes to
  :mod:`.field`, which has the same parts as this module.
- :func:`taken_apart` reads that and the conditions. :mod:`.exact` then
  solves the ones with an exact solution, and :func:`read` makes the
  others a :class:`Problem` for here. Either raises :class:`NotSolved`,
  saying why it can't.
- :class:`Solution` solves it by the method of lines. The range across is
  divided into intervals, closest together at the two ends, where a sudden
  change at a surface starts. With differences in place of the derivatives
  across, the equation is an ordinary differential equation for each node,
  and they're integrated together as far along as the solution is
  evaluated. It's done again with half as many intervals, and how far the
  two are apart shows how good the grid is.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import math
import os
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from .._uncertainty import _core as _uncertainty, _digits
from ..references import _sources

if TYPE_CHECKING:
    import numpy as np
    import sympy

logger = logging.getLogger(__name__)

#: how many intervals the range across is divided into: the
#: ``solver.intervals`` setting
intervals = 100

#: a value is warned about when half as many intervals change it by more
#: than this part of the solution's range there
COARSE = 0.01

#: the integration's relative tolerance, small beside the grid's error
_TOLERANCE = 1e-8
#: the tolerance and the most intervals of a rough solution, to look for a value with
_ROUGH, _ROUGH_INTERVALS = 1e-5, 20
#: how many times a rough solution's equation is evaluated at most. A few hundred are enough, unless
#: the range is so thin for the time that rounding keeps the steps small
_ROUGH_WORK = 2000

_halved = contextvars.ContextVar("kilojoule_pde_halved", default=False)

_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class NotSolved(Exception):
    """Why an equation isn't one solved here, for the solver's report"""


# ---------------------------------------------------------------- the equation


def reduced(equations: list[tuple[sympy.Basic, str]],
            calls: list[sympy.Basic]) -> tuple[sympy.Basic, sympy.Basic, dict[sympy.Basic, sympy.Basic]]:
    """A system with the functions that others give taken out: ``(call,
    equation, forms)``, the one function left, ``T(t, x)``, its equation,
    and the others in terms of it, ``{q(t, x): -k*Derivative(T(t, x), x)}``

    :param equations: ``(residual, how the report names it)`` for each
    :param calls: the functions, applied to their variables
    :raises NotSolved: if more than one equation is left
    """
    import sympy

    left = [(sympy.sympify(residual).doit(), where) for residual, where in equations]
    calls = list(calls)
    forms = {}
    while len(calls) > 1:
        found = _given_by_another(left, calls)
        if found is None:
            raise NotSolved(f"{_and([where for _, where in left])} are a system of partial differential equations, "
                            "which isn't solved yet")
        index, call, form = found
        del left[index]
        calls.remove(call)
        left = [(e.subs(call, form).doit(), where) for e, where in left]
        forms = {c: f.subs(call, form).doit() for c, f in forms.items()}
        forms[call] = form
    return calls[0], left[0][0], forms


def _given_by_another(equations, calls):
    """``(index, call, form)``: the first equation that gives one of the
    functions `calls` in terms of the others, with no derivative of it"""
    import sympy

    # the last ones written first: q is usually named after T
    for index, (equation, _) in enumerate(equations):
        derived = {d.expr for d in equation.atoms(sympy.Derivative)}
        for call in reversed(calls):
            if call in derived or not equation.has(call):
                continue
            factor = sympy.diff(equation, call)
            if factor == 0 or factor.has(call):
                continue
            if any(call in d.free_symbols or d.has(call) for d in equation.atoms(sympy.Derivative)):
                continue
            others = [e for i, (e, _) in enumerate(equations) if i != index]
            if not any(e.has(c) for e in others for c in calls if c != call) and not any(e.has(call) for e in others):
                continue
            return index, call, sympy.expand(-(equation - factor*call)/factor)
    return None


def orders(equation: sympy.Basic, call: sympy.Basic, where: str) -> tuple[int, int]:
    """``(along, across)``: the places in `call`, ``T(t, x)``, of the
    variable `equation` is of first order in and of the one it's of
    second order in

    :raises NotSolved: for an equation of any other kind, saying which
    """
    highest = orders_apart(equation, call, where)
    first, second = (f"${_latex(s)}$" for s in call.args)
    if sorted(highest) == [1, 2]:
        return (0, 1) if highest[0] == 1 else (1, 0)
    if highest == [1, 1]:
        raise NotSolved(f"{where} has no second derivative: flow without conduction or diffusion needs a method of "
                        "its own, which the solver doesn't have")
    if 0 in highest:
        missing = first if highest[0] == 0 else second
        raise NotSolved(f"{where} has no derivative in {missing}")
    raise NotSolved(f"{where} is of order {highest[0]} in {first} and {highest[1]} in {second}: it's solved for "
                    "first order in one and second in the other, or second in both")


def orders_apart(equation: sympy.Basic, call: sympy.Basic, where: str) -> list[int]:
    """The order of `equation` in each variable of the function `call`

    :raises NotSolved: if it has a derivative in both at once, or uses the
        function in a way that isn't solved
    """
    import sympy

    symbols = call.args
    if len(symbols) != 2:
        raise NotSolved(f"{where} has a function of {len(symbols)} variables: only two are solved for yet")
    if any(isinstance(a, sympy.Basic) and a != call and a.func == call.func for a in equation.atoms(type(call))):
        raise NotSolved(f"{where} uses {call.func.__name__} at a point, which a partial differential equation isn't "
                        "solved with yet")
    highest = [0, 0]
    for derivative in equation.atoms(sympy.Derivative):
        if derivative.expr != call:
            raise NotSolved(f"{where} has a derivative of a function the solver can't work out")
        if len(derivative.variable_count) > 1:
            raise NotSolved(f"{where} has a derivative in both ${symbols[0]}$ and ${symbols[1]}$ at once")
        symbol, count = derivative.variable_count[0]
        place = symbols.index(symbol)
        highest[place] = max(highest[place], int(count))
    return highest


# ---------------------------------------------------------------- the problem


@dataclass
class End:
    """The condition at one end of the range across

    :ivar at: where the end is
    :ivar value: for one that gives the function, ``value(t)``; else ``None``
    :ivar rise: how fast that value changes, ``rise(t)``
    :ivar slope: for one that gives the slope, ``slope(t, u)``, with the
        slope toward larger x whichever end it's at
    :ivar slope_u: how that slope changes with the function
    :ivar slope_t: how it changes with t, the function staying the same
    """

    at: float
    value: Callable | None = None
    rise: Callable | None = None
    slope: Callable | None = None
    slope_u: Callable | None = None
    slope_t: Callable | None = None


@dataclass
class Problem:
    """A partial differential equation with its conditions, in numbers:
    ``u_t = rate(t, x, u, u_x, u_xx)``

    :ivar along: the place, 0 or 1, of the variable it's solved along
        among the function's variables
    :ivar start: where that variable starts
    :ivar initial: the function there, ``initial(x)``, and its first and
        second derivatives
    :ivar low: the end of the range across with the smaller x
    :ivar high: the other end
    :ivar rate: the rate, a function of ``(t, x, u, u_x, u_xx)``, and one
        for each of its derivatives in u, u_x and u_xx
    :ivar at_low: the same four at the lower end, where a term such as
        ``u_x/r`` has only a limit; ``None`` where `rate` holds
    :ivar at_high: the same at the upper end
    """

    along: int
    start: float
    initial: list
    low: End
    high: End
    rate: list
    at_low: list | None = None
    at_high: list | None = None

    @property
    def length(self) -> float:
        return self.high.at - self.low.at


def _latex(symbol) -> str:
    from ..display import name_to_latex

    return name_to_latex(str(symbol))


def _and(parts) -> str:
    parts = list(dict.fromkeys(parts))
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _number(arguments, expression):
    """`expression` as a numeric function of `arguments`, numbers or arrays:
    a number, for one that doesn't change with an array it's given"""
    import scipy.special
    import sympy

    return sympy.lambdify(arguments, expression, [{"expint": scipy.special.expn}, "scipy", "numpy"])


class _Condition:
    """One condition, read: the function and its derivatives at the place
    it takes them at, as symbols

    :ivar place: that place, a value or the variable's symbol for each of
        the function's variables
    :ivar expression: its residual in those symbols
    :ivar function: the symbol for the function there
    :ivar slopes: ``{(derivatives in the first variable, in the second, and
        in the third if there is one): symbol}`` for each derivative it has
    :param known: the symbols in it that stand for values
    """

    def __init__(self, residual, call, forms, where, known=frozenset()):
        import sympy

        self.where = where
        self.name = _latex(call.func.__name__)
        self._call, self._forms, self._known = call, forms, known
        self._found = {}
        self._itself = (0,)*len(call.args)  # the order of no derivative
        self.expression = self._take(sympy.sympify(residual), {})
        places = {place for place, _ in self._found}
        if not places:
            raise NotSolved(f"{where} doesn't have ${self.name}$ in it")
        if len(places) > 1:
            raise NotSolved(f"{where} uses ${self.name}$ at more than one place, which a partial differential "
                            "equation isn't solved with yet")
        self.place, = places
        self.function = self._found.get((self.place, self._itself))
        self.slopes = {order: symbol for (_, order), symbol in self._found.items() if order != self._itself}
        if not self.expression.free_symbols & set(self._found.values()):
            # r*dT/dr at r = 0: that it's 0 says no heat crosses there, so the slope is 0
            if self.expression != 0 or self.function is not None or len(self.slopes) != 1:
                raise NotSolved(f"{where} says nothing about ${self.name}$: what multiplies it there is 0")
            self.expression, = self.slopes.values()

    def _is_value(self, part) -> bool:
        return part.is_number or bool(self._known) and part.free_symbols <= self._known

    def _symbol(self, place, order):
        import sympy

        for part, symbol in zip(place, self._call.args):
            if not self._is_value(part) and part != symbol:
                raise NotSolved(f"{self.where} takes ${self.name}$ at a place that isn't a value of ${_latex(symbol)}$")
        for known, _ in self._found:
            # 0.01*L and L/100 are the same place, to rounding
            if all(a == b or a.is_number and b.is_number and abs(float(a) - float(b)) <= 1e-12*abs(float(a))
                   for a, b in zip(known, place)):
                place = known
                break
        return self._found.setdefault((place, order), sympy.Dummy("u", real=True))

    def _take(self, expression, fixed):
        """`expression` with the function and its derivatives as symbols;
        `fixed` are the variables a ``kj.at(...)`` around it gives values"""
        import sympy
        from sympy.core.function import AppliedUndef

        call = self._call
        if isinstance(expression, sympy.Subs):
            inside = {**dict(zip(expression.variables, expression.point)), **fixed}
            return self._take(expression.expr, inside)
        if isinstance(expression, sympy.Derivative):
            inner = expression.expr
            if getattr(inner, "func", None) != call.func or not all(a.is_Symbol for a in inner.args):
                worked = expression.doit()
                if isinstance(worked, sympy.Derivative):
                    raise NotSolved(f"{self.where} has a derivative the solver can't work out")
                return self._take(worked, fixed)
            # by its place, not its name: to sympy, dT/dx at x = 0 is dT/dr at
            # r = 0, and it can give back the one it made first
            counts = dict(expression.variable_count)
            place = tuple(sympy.sympify(fixed.get(a, a)) for a in inner.args)
            return self._symbol(place, tuple(int(counts.get(a, 0)) for a in inner.args))
        if isinstance(expression, AppliedUndef):
            place = tuple(a.subs(fixed) for a in expression.args)
            if expression.func == call.func:
                return self._symbol(place, self._itself)
            for other, form in self._forms.items():
                if other.func == expression.func:  # q(t, x=L), with q == -k*dT/dx
                    inside = {s: a for s, a in zip(call.args, place) if a != s}
                    return self._take(form, inside)
        if not expression.args:
            return sympy.sympify(fixed.get(expression, expression))
        return expression.func(*(self._take(a, fixed) for a in expression.args))

    def fixed(self) -> list:
        """The places, among the function's variables, of those it gives a
        value"""
        return [i for i, part in enumerate(self.place) if self._is_value(part)]

    def solved_for(self, symbol, what):
        """`symbol` from the condition, an expression in what's left

        :raises NotSolved: if it isn't given, or not by one value
        """
        import sympy

        factor = sympy.diff(self.expression, symbol)
        if not factor.has(symbol):
            rest = self.expression.subs(symbol, 0)
            return -rest/factor
        if not self.expression.free_symbols - {symbol}:
            roots = [r for r in sympy.solve(self.expression, symbol) if r.is_real]
            if len(roots) == 1:
                return roots[0]
        raise NotSolved(f"{self.where} can't be rearranged for {what}")


@dataclass
class Parts:
    """A partial differential equation and its conditions, taken apart

    :ivar call: the unknown function applied to its variables, ``T(t, x)``
    :ivar where: how the report names the equation
    :ivar along: the place, 0 or 1, of the variable it's solved along
    :ivar rate: the function's derivative in that variable, in terms of
        `u`, `ux` and `uxx`, the symbols for the function and its first
        and second derivatives in the other variable, and the two variables
    :ivar begin: the condition at the start
    :ivar ends: the condition at each end, in no order
    """

    call: sympy.Basic
    where: str
    along: int
    rate: sympy.Basic
    u: sympy.Symbol
    ux: sympy.Symbol
    uxx: sympy.Symbol
    begin: _Condition
    ends: list

    @property
    def across(self) -> int:
        return 1 - self.along

    @property
    def variables(self) -> tuple:
        """The symbols of the variables it's solved along and across"""
        return self.call.args[self.along], self.call.args[self.across]

    @property
    def endless(self) -> bool:
        """Whether the variable across goes to infinity"""
        return any(condition.place[self.across].is_infinite for condition in self.ends)

    @property
    def slope(self) -> tuple[int, int]:
        """The slope across, as :attr:`_Condition.slopes` has it"""
        return (0, 1) if self.across == 1 else (1, 0)


def taken_apart(call: sympy.Basic, equation: sympy.Basic, forms: dict[sympy.Basic, sympy.Basic], where: str,
                conditions: list[tuple[sympy.Basic, str]], known: frozenset = frozenset()) -> Parts:
    """The parts of an equation and its conditions

    :param call: the unknown function applied to its variables, ``T(t, x)``
    :param equation: the equation's residual, as :func:`reduced` leaves it
    :param forms: the functions it took out, in terms of `call`
    :param where: how the report names the equation
    :param conditions: ``(residual, how the report names it)`` for each
    :param known: the symbols in them that stand for values, if they're
        written with symbols
    :raises NotSolved: if they aren't an equation and the three conditions
        it needs
    """
    import sympy
    from sympy.core.function import AppliedUndef

    along, across = orders(equation, call, where)
    t, x = call.args[along], call.args[across]
    name = f"${_latex(call.func.__name__)}$"
    ut, u, ux, uxx = sympy.symbols("u_t u u_x u_xx", cls=sympy.Dummy, real=True)
    equation = equation.xreplace({sympy.Derivative(call, t): ut, sympy.Derivative(call, x): ux,
                                  sympy.Derivative(call, (x, 2)): uxx}).xreplace({call: u})
    stray = equation.free_symbols - {t, x, ut, u, ux, uxx} - known
    if stray or equation.atoms(sympy.Derivative) or any(not hasattr(f.func, "_imp_")
                                                         for f in equation.atoms(AppliedUndef)):
        raise NotSolved(f"{where} has something in it that has no value yet")
    factor = sympy.diff(equation, ut)
    if factor == 0 or factor.has(ut):
        raise NotSolved(f"{where} can't be rearranged for ${name.strip('$')}$'s derivative in ${_latex(t)}$")
    rate = sympy.expand(-equation.subs(ut, 0)/factor) if not factor.free_symbols else -equation.subs(ut, 0)/factor
    begins, ends = [], []
    for residual, there in conditions:
        condition = _Condition(residual, call, forms, there, known)
        fixed = condition.fixed()
        left = condition.expression.free_symbols - {condition.function, *condition.slopes.values()} - known
        if len(fixed) == 2:
            raise NotSolved(f"{there} gives {name} at one point only: it needs {name} at the start of ${_latex(t)}$, "
                            f"for every ${_latex(x)}$, and a condition at each end of ${_latex(x)}$, for every "
                            f"${_latex(t)}$")
        if not fixed or left - {call.args[1 - fixed[0]]}:
            raise NotSolved(f"{there} has something in it that has no value yet")
        (begins if fixed == [along] else ends).append(condition)
    if len(begins) != 1 or len(ends) != 2:
        raise NotSolved(f"it needs one condition at the start of ${_latex(t)}$ and one at each end of ${_latex(x)}$; "
                        f"these are {len(begins)} and {len(ends)}")
    begin, = begins
    if begin.slopes:
        raise NotSolved(f"{begin.where} gives a derivative at the start of ${_latex(t)}$: it needs {name} itself there")
    parts = Parts(call, where, along, rate, u, ux, uxx, begin, ends)
    for condition in ends:
        if any(order != parts.slope for order in condition.slopes):
            raise NotSolved(f"{condition.where} has a derivative other than the slope in ${_latex(x)}$, which a "
                            "partial differential equation isn't solved with yet")
    if ends[0].place[across] == ends[1].place[across]:
        raise NotSolved(f"{_and([c.where for c in ends])} are both at the same end of ${_latex(x)}$: it needs one at "
                        "each end")
    return parts


def read(parts: Parts) -> Problem:
    """The problem an equation and its conditions make

    :raises NotSolved: if it isn't a problem :class:`Solution` solves
    """
    import numpy as np
    import sympy

    along, across, where, rate = parts.along, parts.across, parts.where, parts.rate
    u, ux, uxx, begin, ends = parts.u, parts.ux, parts.uxx, parts.begin, parts.ends
    call = parts.call
    t, x = parts.variables
    name = f"${_latex(call.func.__name__)}$"
    start = float(begin.place[along])
    first = begin.solved_for(begin.function, name)
    initial = [_number((x,), sympy.diff(first, x, order)) for order in range(3)]
    positions = [float(c.place[across]) for c in ends]
    if not all(math.isfinite(p) for p in (*positions, start)):
        raise NotSolved(f"${_latex(x)}$ goes to infinity: give the condition at a distance the change doesn't reach")
    built = []
    for condition, position in sorted(zip(ends, positions), key=lambda item: item[1]):
        there = rate.subs(x, position)
        single = there.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo)
        special = None
        if condition.slopes:
            given = condition.solved_for(condition.slopes[parts.slope], f"the slope of {name}")
            value = condition.function if condition.function is not None else sympy.Dummy("u", real=True)
            given = sympy.sympify(given)
            end = End(position, *(None, None), *(_number((t, value), e)
                                                 for e in (given, sympy.diff(given, value), sympy.diff(given, t))))
            if single:
                special = _limit(rate, x, position, ux, uxx) if given == 0 else None
                if special is None:
                    raise NotSolved(f"{where} has a term that grows without limit at ${_latex(x)} = {position:g}$, "
                                    f"where the slope of {name} has to be 0: "
                                    f"`kj.at(kj.d({call.func.__name__})/kj.d({x}), {x}=...) == 0`")
                special = _with_slopes(special, (t, x, u, ux, uxx))
        else:
            given = sympy.sympify(condition.solved_for(condition.function, name))
            end = End(position, value=_number((t,), given), rise=_number((t,), sympy.diff(given, t)))
        built.append((end, special))
    problem = Problem(along, start, initial, built[0][0], built[1][0], _with_slopes(rate, (t, x, u, ux, uxx)),
                      built[0][1], built[1][1])
    # it has to spread out, not gather: k*T_xx, not -k*T_xx
    inside = problem.low.at + problem.length*np.linspace(0.05, 0.95, 19)
    with np.errstate(all="ignore"):
        values = np.broadcast_to(np.asarray(initial[0](inside), dtype=float), inside.shape)
        spreading = np.asarray(problem.rate[3](start, inside, values, 0.0, 0.0), dtype=float)
    if not np.all(np.isfinite(values)):
        raise NotSolved(f"{begin.where} has no value at some ${_latex(x)}$")
    if np.any(~np.isfinite(spreading)) or np.any(spreading <= 0):
        raise NotSolved(f"with the signs of {where}, {name} would grow without limit instead of spreading out: check "
                        f"the sign of the second derivative in ${_latex(x)}$")
    return problem


def _with_slopes(rate, arguments):
    """`rate` and its derivatives in u, u_x and u_xx, as numeric functions
    of `arguments`"""
    import sympy

    return [_number(arguments, e) for e in (rate, *(sympy.diff(rate, s) for s in arguments[2:]))]


def _limit(rate, x, at, ux, uxx):
    """`rate` where it has a term such as ``u_x/x`` at ``x = 0``, with no
    slope there: the slope a little way off is ``(x - at)*u_xx``, which
    leaves the term a limit. ``None`` if it has none"""
    import sympy

    near = sympy.cancel(sympy.together(rate.subs(ux, (x - at)*uxx)))
    found = near.subs(x, at)
    if found.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        try:
            found = sympy.limit(near, x, at)
        except Exception:
            return None
    return None if found.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo, sympy.Limit) else found


# ---------------------------------------------------------------- the grid


class _Grid:
    """A problem's solution with the range across divided into `n`
    intervals, integrated along as far as it's asked for, and kept"""

    def __init__(self, problem, n, rough=False):
        import numpy as np

        self.problem = problem
        self.tolerance = _ROUGH if rough else _TOLERANCE
        self.left = _ROUGH_WORK if rough else math.inf
        low, high = problem.low, problem.high
        x = low.at + problem.length*(1 - np.cos(np.pi*np.arange(n + 1)/n))/2
        x[0], x[-1] = low.at, high.at
        self.x = x
        h = np.diff(x)
        self.h = h
        before, after = h[:-1], h[1:]
        #: the first and second derivatives at the nodes inside, from the
        #: node before, the node and the one after
        self.first = np.array([-after/(before*(before + after)), (after - before)/(before*after),
                               before/(after*(before + after))])
        self.second = np.array([2/(before*(before + after)), -2/(before*after), 2/(after*(before + after))])
        #: the nodes that are integrated: not one whose value is given
        self.free = slice(0 if low.value is None else 1, n + 1 if high.value is None else n)
        self.inside = x[self.free]
        start = np.array(np.broadcast_to(np.asarray(problem.initial[0](x), dtype=float), x.shape))
        self.begin = start
        y = start[self.free]
        self.pieces = []
        self.edge = problem.start, y
        ends = self.full(problem.start, y)
        sizes = [np.max(np.abs(start), initial=0.0), np.max(np.abs(ends), initial=0.0)]
        ux, _ = self.slopes(problem.start, ends)
        sizes.append(np.max(np.abs(ux[[0, -1]]))*problem.length)
        self.scale = max([s for s in sizes if np.isfinite(s)], default=0.0) or 1.0
        self._splines = OrderedDict()

    def full(self, t, y):
        """The values at every node: `y`, those integrated, with the given
        ones at the ends"""
        import numpy as np

        u = np.empty((len(self.x), *np.shape(y)[1:]))
        u[self.free] = y
        for end, i in ((self.problem.low, 0), (self.problem.high, -1)):
            if end.value is not None:
                u[i] = end.value(t)
        return u

    def slopes(self, t, u):
        """``(u_x, u_xx)`` at every node. Where an end's slope is given,
        its second derivative is that of the curve with that slope through
        the next node; where its value is, the two aren't needed"""
        import numpy as np

        ux, uxx = np.zeros_like(u), np.zeros_like(u)
        a, b = (self.first, self.second) if u.ndim == 1 else (self.first[..., None], self.second[..., None])
        ux[1:-1] = a[0]*u[:-2] + a[1]*u[1:-1] + a[2]*u[2:]
        uxx[1:-1] = b[0]*u[:-2] + b[1]*u[1:-1] + b[2]*u[2:]
        low, high = self.problem.low, self.problem.high
        if low.slope is not None:
            ux[0] = low.slope(t, u[0])
            uxx[0] = 2*((u[1] - u[0])/self.h[0] - ux[0])/self.h[0]
        if high.slope is not None:
            ux[-1] = high.slope(t, u[-1])
            uxx[-1] = 2*(ux[-1] - (u[-1] - u[-2])/self.h[-1])/self.h[-1]
        return ux, uxx

    def _rates(self, t, u, ux, uxx, which=0):
        """The rate, or its derivative in u, u_x or u_xx (`which` of 1 to
        3), at the nodes integrated"""
        import numpy as np

        found = np.empty_like(u[self.free])
        found[...] = self.problem.rate[which](t, self.inside if u.ndim == 1 else self.inside[:, None], u[self.free],
                                              ux[self.free], uxx[self.free])
        for special, i in ((self.problem.at_low, 0), (self.problem.at_high, -1)):
            if special is not None:
                found[i] = special[which](t, self.x[i], u[i], ux[i], uxx[i])
        return found

    def rate(self, t, y):
        self.left -= 1
        if self.left < 0:
            raise ValueError(f"the partial differential equation takes too many steps to be integrated past {t:g}")
        u = self.full(t, y)
        return self._rates(t, u, *self.slopes(t, u))

    def jacobian(self, t, y):
        """The rates' derivatives in the values, a sparse matrix: they're 0
        but for a node's own value and its two neighbors'"""
        import numpy as np
        from scipy.sparse import dia_matrix

        u = self.full(t, y)
        ux, uxx = self.slopes(t, u)
        r, rx, rxx = (self._rates(t, u, ux, uxx, which) for which in (1, 2, 3))
        n = len(self.x)
        first, second = np.zeros((3, n)), np.zeros((3, n))
        first[:, 1:-1], second[:, 1:-1] = self.first, self.second
        h = self.h
        if self.problem.low.slope is not None:
            low = first[1, 0] = self.problem.low.slope_u(t, u[0])
            second[1, 0], second[2, 0] = -2*(1/h[0] + low)/h[0], 2/h[0]**2
        if self.problem.high.slope is not None:
            high = first[1, -1] = self.problem.high.slope_u(t, u[-1])
            second[1, -1], second[0, -1] = 2*(high - 1/h[-1])/h[-1], 2/h[-1]**2
        rows = rx*first[:, self.free] + rxx*second[:, self.free]
        rows[1] += r
        # each diagonal's values where dia_matrix has them, by their column
        diagonals = np.zeros((3, rows.shape[1]))
        diagonals[0, 1:] = rows[2, :-1]
        diagonals[1] = rows[1]
        diagonals[2, :-1] = rows[0, 1:]
        return dia_matrix((diagonals, [1, 0, -1]), shape=(rows.shape[1],)*2).tocsc()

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
            # (LSODA, which starts with a method for equations that aren't stiff, can stay
            # with it when it goes on from a smooth profile, and take tiny steps all the way)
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

    def values(self, times):
        """The function at every node (the first axis) at each of `times`"""
        import numpy as np

        self.cover(float(np.max(times)))
        y = np.empty((len(self.edge[1]), len(times)))
        done = times <= self.problem.start
        y[:, done] = self.begin[self.free][:, None]
        for start, end, solution in self.pieces:
            mask = (times <= end) & ~done
            if mask.any():
                y[:, mask] = solution(times[mask])
                done |= mask
        u = self.full(times, y)
        if (first := times <= self.problem.start).any():
            u[:, first] = self.begin[:, None]
        return u

    def spline(self, times, order):
        """A smooth curve across through the nodes' values at each of
        `times`, of the function (`order` 0) or its derivative along"""
        import numpy as np
        from scipy.interpolate import CubicSpline

        key = (float(times[0]), order) if len(times) == 1 else None
        if key in self._splines:
            self._splines.move_to_end(key)
            return self._splines[key]
        u = self.values(times)
        ux, uxx = self.slopes(times, u)
        ends = ["not-a-knot", "not-a-knot"]
        if order:
            shown = np.empty_like(u)
            shown[self.free] = self._rates(times, u, ux, uxx)
            for i, end in enumerate((self.problem.low, self.problem.high)):
                if end.value is not None:
                    shown[-i] = end.rise(times)
                else:
                    change = end.slope_t(times, u[-i]) + end.slope_u(times, u[-i])*shown[-i]
                    ends[i] = (1, np.broadcast_to(change, times.shape))
            u = shown
        else:
            for i, end in enumerate((self.problem.low, self.problem.high)):
                if end.slope is not None:
                    ends[i] = (1, ux[-i])
        found = CubicSpline(self.x, u, bc_type=tuple(ends))
        if key is not None:
            self._splines[key] = found
            if len(self._splines) > 256:
                self._splines.popitem(last=False)
        return found


# ---------------------------------------------------------------- the solution


class GridWarning(UserWarning):
    """A partial differential equation's solution was used where its grid is
    too coarse for it"""


class InfiniteWarning(UserWarning):
    """An integral of a partial differential equation's solution has no
    limit"""


@contextlib.contextmanager
def halved() -> Iterator[None]:
    """Evaluate solutions inside a ``with`` on their grids of half as many
    intervals, to see how much that changes a result"""
    token = _halved.set(True)
    try:
        yield
    finally:
        _halved.reset(token)


def warn_infinite(message: str) -> None:
    """Warn that an integral of a solution has no limit"""
    warnings.warn(message, InfiniteWarning, skip_file_prefixes=(_PACKAGE, "<lambdifygenerated"))


def warn_coarse(what: str, part: float, solution: Solution) -> None:
    """Warn that `what` changes by `part` of itself with half as many
    intervals"""
    warnings.warn(
        f"{what} changes by {_digits.as_text(100*min(part, 1), 2)}% with half as many intervals of "
        f"{' and '.join(solution.names[i] for i in solution.divided)}: the grid is coarse for it. More intervals "
        f"({solution.intervals} now) are the solver.intervals setting: "
        f"kj.setup(..., solver={{'intervals': {2*solution.intervals}}})",
        GridWarning, skip_file_prefixes=(_PACKAGE, "<lambdifygenerated"))


class Evaluated:
    """A solution of a partial differential equation, evaluated at a time
    and a place

    :param problem: what it solves: `along`, the place of the variable it's
        solved along among the function's; `start`, where that starts; and
        `low.at` and `high.at`, the ends of the other
    :param name: the function's name, for messages
    :param names: its variables' names, and `units` their units as text
    :param beyond: whether it goes on a little past its ends and before
        its start, which have moved from where it's evaluated
    """

    coarse = None
    """the same with half as many intervals, for one solved on a grid"""

    def __init__(self, problem: Any, name: str, names: tuple[str, str], units: tuple[str, str],
                 beyond: bool = False) -> None:
        self.problem = problem
        self.name, self.names, self.units = name, names, units
        self.beyond = beyond
        self._largest = {}

    def values(self, times: np.ndarray, places: np.ndarray, orders: tuple[int, int]) -> np.ndarray:
        """The function, or its derivative of `orders` in its two
        variables, one row for each of `places` and one column for each of
        `times`, each in order and different from the others"""
        raise NotImplementedError

    def evaluate(self, orders: tuple[int, int], *points: float | np.ndarray) -> np.ndarray:
        """The function, or its derivative of `orders` in its two variables,
        at the magnitudes `points` of the two

        :raises ValueError: for a point outside the solution
        """
        import numpy as np

        along, across = self.problem.along, 1 - self.problem.along
        t, x = np.broadcast_arrays(*(np.asarray(points[i], dtype=float) for i in (along, across)))
        shape = t.shape
        t, x = self._inside(t.ravel(), x.ravel())
        if not t.size:
            return np.empty(shape)
        times, by_time = np.unique(t, return_inverse=True)
        places, by_place = np.unique(x, return_inverse=True)
        found = self.values(times, places, orders)
        self._largest[orders] = max(self._largest.get(orders, 0.0), float(np.max(np.abs(found))))
        return found[by_place, by_time].reshape(shape)

    def _inside(self, t, x):
        """The points, checked; one outside by rounding only is put on the
        edge"""
        import numpy as np

        along, across = self.names[self.problem.along], self.names[1 - self.problem.along]
        u_along, u_across = self.units[self.problem.along], self.units[1 - self.problem.along]
        start, low, high = self.problem.start, self.problem.low.at, self.problem.high.at
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(x))):
            raise ValueError(f"{self.name} is evaluated at finite values of {along} and {across}")
        if t.size and not self.beyond and np.min(t) < start - 1e-9*max(abs(start), 1e-3):
            raise ValueError(f"{self.name} is solved from {along} = {start:g}{u_along} on, "
                             f"not at {along} = {np.min(t):g}{u_along}")
        if self.beyond:
            return np.maximum(t, start), x
        slack = 1e-9*(high - low if math.isfinite(high - low) else max(abs(x) for x in (low, high) if math.isfinite(x)))
        if x.size and (np.min(x) < low - slack or np.max(x) > high + slack):
            out = np.min(x) if np.min(x) < low - slack else np.max(x)
            ends = f"from {low:g} to {high:g}{u_across}" if math.isfinite(high - low) else (
                f"from {low:g}{u_across} on" if math.isfinite(low) else f"up to {high:g}{u_across}")
            raise ValueError(f"{self.name} is solved for {across} {ends}, not at {across} = {out:g}{u_across}")
        return np.maximum(t, start), np.clip(x, low, high)

    def largest(self, orders: tuple[int, int]) -> float:
        """The largest size of the function, or a derivative, where it's
        been evaluated so far"""
        return self._largest.get(orders, 0.0)

    @property
    def divided(self) -> tuple[int, ...]:
        """The places among its variables of those a grid divides into
        intervals"""
        return 1 - self.problem.along,

    def not_kept(self, orders: tuple[int, int]) -> str | None:
        """What its equation is of, for the message about a derivative of
        `orders` in the two variables that isn't kept; ``None`` for one
        that is"""
        along = self.problem.along
        return "of order 1 and 2" if orders[along] > 1 or orders[1 - along] > 2 else None

    def looked_at(self) -> list[tuple[int, np.ndarray]]:
        """Where to look for a value it takes at an unknown time or place,
        in stages: ``(which variable, its values)`` for each"""
        along = self.problem.along
        return [*((along, stage) for stage in self.times()), (1 - along, self.places())]

    def span(self) -> float:
        """How far along a change at one end takes to reach the other"""
        raise NotImplementedError

    def times(self) -> list[np.ndarray]:
        """Where to look along it for a value it takes: as far as a change
        takes to cross, and then farther, for one it doesn't take by then"""
        import numpy as np

        times = self.problem.start + self.span()*np.concatenate(([0.0], np.logspace(-4, 2, 73)))
        return [times[:50], times[49:62], times[61:]]

    def places(self) -> np.ndarray:
        """Where to look across it"""
        import numpy as np

        return np.linspace(self.problem.low.at, self.problem.high.at, 41)


class Solution(Evaluated):
    """A :class:`Problem`'s solution, integrated as far as it's evaluated

    :param compared: whether to solve with half as many intervals too, to
        tell how good the grid is: not when it's solved again for an
        uncertainty, or to try a value
    :param rough: whether a quick solution is enough, with fewer intervals
        and a larger tolerance

    The other parameters are :class:`Evaluated`'s.
    """

    def __init__(self, problem: Problem, name: str, names: tuple[str, str], units: tuple[str, str],
                 compared: bool = True, beyond: bool = False, rough: bool = False) -> None:
        super().__init__(problem, name, names, units, beyond)
        n = min(intervals, _ROUGH_INTERVALS) if rough else intervals
        self.intervals = n
        self.fine = _Grid(problem, n, rough)
        self.coarse = _Grid(problem, max(n//2, 4)) if compared else None

    def values(self, times: np.ndarray, places: np.ndarray, orders: tuple[int, int]) -> np.ndarray:
        order, slope = orders[self.problem.along], orders[1 - self.problem.along]
        halved = _halved.get() and self.coarse is not None
        found = self._on(self.coarse if halved else self.fine, times, places, order, slope)
        if self.coarse is not None and not halved and not _uncertainty.trying() and not _uncertainty.perturbing():
            self._compare(found, times, places, order, slope)
        return found

    def _on(self, grid, times, places, order, slope):
        """The values on `grid`, one row for each of `places` and one column
        for each of `times`"""
        import numpy as np

        found = grid.spline(times, order)(places, slope)
        first = times <= self.problem.start
        if order == 0 and first.any():
            # exactly what the condition there says, not a curve through the nodes
            begin = np.empty(len(places))
            begin[:] = self.problem.initial[slope](places)
            found[:, first] = begin[:, None]
        return found

    def _compare(self, found, times, places, order, slope):
        """Warn where half as many intervals give something else"""
        import numpy as np

        after = times > self.problem.start
        if not after.any():
            return
        times, found = times[after], found[:, after]
        apart = np.max(np.abs(self._on(self.coarse, times, places, order, slope) - found), axis=0)
        nodes = self._on(self.fine, times, self.fine.x, order, slope)
        if order or slope:
            size = np.max(np.abs(nodes), axis=0)
        else:  # how far apart its values are, not how far from absolute zero
            begin = self.fine.begin
            size = np.maximum(np.max(nodes, axis=0), np.max(begin)) - np.minimum(np.min(nodes, axis=0), np.min(begin))
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.where(apart > 1e-9*self.fine.scale, apart/size, 0.0)
        worst = int(np.argmax(part))
        if part[worst] > COARSE:
            along, unit = self.names[self.problem.along], self.units[self.problem.along]
            what = self.name if not (order or slope) else f"{self.name}'s derivative"
            warn_coarse(f"{what} at {along} = {_digits.as_text(times[worst], 4)}{unit}", part[worst], self)

    def span(self) -> float:
        """The range across squared, over the coefficient of u_xx"""
        import numpy as np

        x = self.fine.x[1:-1]
        u = self.fine.begin[1:-1]
        spreading = self.problem.rate[3](self.problem.start, x, u, 0.0, 0.0)
        return self.problem.length**2/float(np.median(spreading))

    def checked(self) -> tuple[float, float, float]:
        """``(difference, from, to)``: the most the function changes with
        half as many intervals, from a hundredth of :meth:`span` to all of
        it

        :raises ValueError: if it can't be integrated that far
        """
        import numpy as np

        span = self.span()
        times = self.problem.start + span*np.logspace(-2, 0, 25)
        x = self.fine.x
        apart = np.abs(self.fine.spline(times, 0)(x) - self.coarse.spline(times, 0)(x))
        return float(np.max(apart)), float(times[0]), float(times[-1])


def described(value: float, digits: int = 3) -> str:
    """A number for a message in the report: ``0.02``, ``1.4 × 10⁶``"""
    from ..display import times_ten

    text = times_ten(_digits.as_text(value, digits))
    return f"${text}$" if "\\" in text else text
