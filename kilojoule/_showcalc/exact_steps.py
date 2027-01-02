"""How an exact solution of a partial differential equation is reached,
written with the notebook's names

For a wall, a cylinder or a sphere, by separating the variables::

    theta(t, x) = T - T_inf                          (measured from the steady solution)
    dtheta/dt = alpha d²theta/dx²                    (substituting)
    theta(t, x) = G(t) X(x)                          (separating the variables)
    1/(alpha G) dG/dt = 1/X d²X/dx² = -lambda²       (one side has only t, the other only x)
    G(t) = exp(-lambda² alpha t)
    X(x) = C_1 cos(lambda x) + C_2 sin(lambda x)
    ...                                              (the condition at each end)
    lambda_n tan(lambda_n L) = h/k,  n = 1, 2, ...
    T(t, x) = T_inf + sum of C_n exp(-lambda_n² alpha t) cos(lambda_n x)
    C_n = ...                                        (from the condition at the start)

and for a solid without an end, with one variable in place of two,
``eta = x/(2 sqrt(alpha t))``.

:mod:`.exact` has the solution in numbers. Here the equation and its
conditions are read again with a symbol for each known name, as
:mod:`.steps` reads an ordinary differential equation's, and the way to
the solution, which is known for each kind of problem, is written with
them. What it ends in is evaluated and compared with the solution in
numbers: steps that don't give it aren't shown.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, TYPE_CHECKING

from .._uncertainty import _core as _uncertainty
from . import conditions as _conditions
from . import exact as _exact
from . import exact_field as _exact_field
from . import exact_field_time as _exact_field_time
from . import pde as _pde
from . import steps as _steps
from .conditions import Tex
from .steps import Derivation, NotWritten, OutOfTime, Pieces, Product, Row
from .width import can_be_read

if TYPE_CHECKING:
    import sympy

    from ..units import Quantity
    from .calculus import SolvedFunction
    from .solver import Block
    from .unknowns import Registry

logger = logging.getLogger(__name__)

__all__ = ["partial_steps"]

#: how many of a sum's terms are put in to compare it with the solution, and with how many of them integrated
_COMPARED, _INTEGRATED = 40, 12


def partial_steps(block: Block, namespace: dict[str, Any], registry: Registry, known: dict,
                  values: dict[str, Quantity | SolvedFunction], timed: Callable) -> Derivation:
    """The steps of solved `block`, a partial differential equation with
    its conditions, solved exactly

    The parameters are :func:`.steps.function_steps`'s.

    :raises OutOfTime: if they take longer than `timed` allows
    :raises NotWritten: if they can't be written with symbols
    """
    from . import solver

    group = block.group[0]
    reading = _steps._Reading(namespace, known)
    try:
        with reading.reading(group.names, registry) as (functions, _):
            # (measurements an unknown was fitted to aren't steps of the solution: the report has them)
            sides = [(rel, *map(_with_pi, reading.sides(rel))) for rel in block.relations if not rel.fit]
    except NotWritten:
        raise
    except Exception as error:
        raise NotWritten(f"a side couldn't be read with symbols: {error}") from None
    equations = [side for side in sides if side[0] in group.odes]
    readings = [side for side in sides if side[0] not in group.odes and solver._is_reading(side[0], group.names)]
    conditions = [side for side in sides if side not in equations and side not in readings]
    found = {s: float(_steps._in_base(values[name]).magnitude if hasattr(values[name], "to_base_units")
                      else values[name]) for s, name in reading.unknowns.items() if name in values}
    if any(isinstance(v, complex) for v in reading.values.values()):
        raise NotWritten("a complex number")

    kind = _Work
    solutions = [getattr(value, "solution", None) for value in values.values()]
    if any(isinstance(solution, _exact_field.Separated) for solution in solutions):
        from .exact_field_steps import FieldWork as kind
    elif any(isinstance(solution, _exact_field_time.Product) for solution in solutions):
        from .exact_field_time_steps import ProductWork as kind

    def work():
        return {"derivation": kind(reading, functions, equations, conditions, readings, {**reading.values, **found},
                                   values, registry).derivation()}

    outcome = timed(work)
    if outcome is None:
        raise OutOfTime("no steps within the time limit")
    if "derivation" not in outcome:
        raise NotWritten(str(outcome.get("why") or outcome.get("error")))
    return outcome["derivation"]


class _Work:
    """The steps of one solution, as they're worked out

    :param functions: ``(name, sympy function, it applied to its
        variables)`` for each function of the equations
    :param equations: ``(relation, left side, right side)`` for each
    :param conditions: the same
    :param readings: the same, of those an unknown is found from
    :param numbers: symbol -> value, of the known names and the unknowns,
        in base units
    :param values: what the solver found, name -> solved function or value
    """

    #: what its two constants' symbols end in, for steps that have the constants of two solutions
    mark = ""

    def __init__(self, reading, functions, equations, conditions, readings, numbers, values, registry):
        import sympy

        self.reading, self.functions, self.numbers, self.values = reading, functions, numbers, values
        self.conditions, self.readings, self.registry = conditions, readings, registry
        self.rows = []
        # a name that is 0, as x_0 is, is written as 0, as by hand
        self.plain = {s: sympy.oo if math.isinf(v) else sympy.Integer(0) for s, v in numbers.items()
                      if v == 0 or math.isinf(v)}
        symbols = frozenset(reading.names) | frozenset(reading.unknowns)
        residuals = {id(rel): (a - b).xreplace(self.plain) for rel, a, b in (*equations, *conditions)}
        try:
            self.call, equation, self.forms = _pde.reduced([(residuals[id(rel)], "") for rel, _, _ in equations],
                                                           [c for _, _, c in functions])
            self.name = next(name for name, _, c in functions if c == self.call)
            self.solution = values[self.name].solution
            self.along, self.across = self.solution.problem.along, 1 - self.solution.problem.along
            self._take_apart(equation, [(residuals[id(rel)], str(i)) for i, (rel, _, _) in enumerate(conditions)],
                             symbols)
        except (_pde.NotSolved, _exact.NotExact) as why:
            raise NotWritten(f"with symbols it isn't one with an exact solution: {why}") from None
        self.names = {**reading.names, **reading.unknowns}
        self.sympy_functions = dict(reading.functions)
        self.words = self._described()
        self.alpha = self._diffusivity()

    def _take_apart(self, equation, conditions, symbols):
        """Read the `equation` and its `conditions`, which have known names
        as `symbols`"""
        import sympy

        self.parts = parts = _pde.taken_apart(self.call, equation, self.forms, "", conditions, symbols)
        self.m, self.a, self.source = _exact.shape(parts)
        ends = self._in_order(parts.ends, self.across)
        #: ``(A, B, C)`` at each end, the lower one first: ``A*u + B*u_x == C``
        self.ends = [tuple(sympy.simplify(part) for part in _exact.end(parts, condition)) for condition in ends]
        self.low, self.high = (condition.place[self.across] for condition in ends)
        self.initial = _steps._clean(sympy.sympify(parts.begin.solved_for(parts.begin.function, "it")))
        self.t, self.x = parts.variables
        self.start = parts.begin.place[self.along]
        self.after = self.t - self.start
        self.end_indices = [int(condition.where) for condition in ends]
        self.begin_index = int(parts.begin.where)
        #: which conditions are at values of which variable, together
        self.placed = ([self.begin_index], self.along), (self.end_indices, self.across)

    def _in_order(self, conditions, variable):
        """The conditions at two ends of a variable, the lower one first"""
        return sorted(conditions, key=lambda condition: float(condition.place[variable].subs(self.numbers)))

    # -- names of its own

    def _unused(self, *candidates, numbered=False):
        """The first of the names `candidates` that nothing in the
        equations has, nor, if it's one to be `numbered`, ``C_1``"""
        from . import solver

        taken = {solver.name_latex(name) for name in (*self.names.values(), *self.sympy_functions.values(),
                                                      *self.call.args) if not isinstance(name, _steps._Typed)}
        for name in candidates:
            wanted = [name, *(f"{name}_{i}" for i in (0, 1, 2, "n"))] if numbered else [name]
            if not any(solver.name_latex(w) in taken for w in wanted):
                return name
        raise NotWritten(f"every name the steps could have for {candidates[0]} is in use")

    def _symbol(self, name, order="j", **assumptions):
        """A symbol of the steps' own, written as `name`; those of `order`
        ``j`` come before the notebook's names in a product"""
        import sympy

        symbol = sympy.Symbol(f"{order}_{name}", **(assumptions or {"positive": True}))
        self.names[symbol] = name
        return symbol

    def _diffusivity(self):
        """What the second derivative is multiplied by, under one name: a
        name of the notebook's, or one of the steps' own and its row"""
        from ..display import name_to_latex
        from ..units import Quantity

        a = self.a
        if a.is_number or a.is_Symbol and not isinstance(self.names.get(a), _steps._Typed):
            return a
        value = float(a.subs(self.numbers))
        taken = {name_to_latex(str(name)) for name in self.names.values()}
        for name in ("alpha", "a", "kappa", "D"):
            if name_to_latex(name) in taken:
                continue
            theirs = self.reading.namespace.get(name)
            if theirs is not None:
                # the notebook's own alpha, if that's what it is
                try:
                    same = float(_steps._in_base(theirs).magnitude)
                except (AttributeError, TypeError, ValueError):
                    continue
                if abs(same - value) > 1e-6*value:
                    continue
            alpha = self._symbol(name)
            self.numbers[alpha] = value
            across, along = (self.values[self.name].variables[i] for i in (self.across, self.along))
            units = Quantity(1, _unit_of(across))**2/Quantity(1, _unit_of(along))
            self._row(alpha, a, "diffusivity" if units.dimensionality == Quantity(1, "m^2/s").dimensionality else "")
            return alpha
        return a

    def _function(self, name, *arguments, of=""):
        """A function of the steps' own, written as `name`, applied to
        `arguments`"""
        import sympy

        function = sympy.Function(f"{name}{of}")
        self.sympy_functions[function] = name
        return function(*arguments)

    # -- rows

    def _row(self, lhs, rhs, *note, chain=(), bare=False):
        note = "" if not note else note[0] if len(note) == 1 and isinstance(note[0], str) else tuple(note)
        self.rows.append(Row(lhs, rhs, note, chain=tuple(chain), bare=bare))

    def _as_written(self, index, *more):
        """The row of condition number `index` as the cell has it, with the
        words for what it is, and `more` of them"""
        rel, lhs, rhs = self.conditions[index]
        self.rows.append(Row(lhs, rhs, relation=rel, words=(*self.words[index], *more)))

    def _described(self) -> list:
        """The words for each condition"""
        import sympy

        dimensions = {name: _steps._dimensions(getattr(self.registry.entries[name].value, "units", None))
                      for name, _, _ in self.functions}
        variables = {s: _steps._dimensions(getattr(v, "units", None)) for s, v in
                     zip(self.call.args, self.values[self.name].variables)}
        words = [()]*len(self.conditions)
        one = {function: sympy.Function(f"one_{name}") for name, function, _ in self.functions}
        named = {one[function]: (name, dimensions[name]) for name, function, _ in self.functions}

        def in_one(side, place):
            # T(t, x=L) as a function of x alone, for what is written about an ordinary one
            for function, single in one.items():
                side = side.replace(function, lambda *arguments, single=single: single(arguments[place]))
            return side

        for these, place in self.placed:
            conditions = []
            for index in these:
                rel, lhs, rhs = self.conditions[index]
                conditions.append(_conditions.Condition(in_one(lhs, place), in_one(rhs, place),
                                                        self.reading.dimensions.get(id(rel)), rel.condition))
            symbol = self.call.args[place]
            try:
                found = _conditions.described(conditions, named, symbol, variables[symbol], set(), self.names,
                                              self.numbers, [], len(these))
            except Exception:
                # a fault in the words: the rows are shown without them
                logger.debug("the conditions couldn't be described", exc_info=True)
                continue
            for index, pieces in zip(these, found):
                words[index] = pieces
        return words

    def derivation(self) -> Derivation:
        """The steps

        :raises NotWritten: if they don't give the solver's solution
        """
        self._solve()
        for reading in self.readings:
            self._measured(*reading)
        rows = self._that_can_be_read()
        return Derivation(rows, self.names, self.call.args, self.sympy_functions, across=self.x,
                          left_out=rows != self.rows)

    def _fits(self, part) -> bool:
        """Whether a right side isn't too wide for a page"""
        import sympy

        from . import solver

        alone = Derivation([Row(sympy.Integer(0), part)], self.names, self.call.args, self.sympy_functions, across=self.x)
        return can_be_read(_steps.written_lines(alone, solver.name_latex)[0].right)

    def _that_can_be_read(self) -> list:
        """The rows without what's too wide for a page"""
        rows = []
        for row in self.rows:
            if row.relation is None:
                first, *more = [part for part in (row.rhs, *row.chain) if self._fits(part)] or [None]
                if first is None:
                    continue
                if first is not row.rhs or len(more) < len(row.chain):
                    row = replace(row, rhs=first, chain=tuple(more))
            rows.append(row)
        return rows

    def _solve(self):
        (self._series if self.solution.problem.finite else self._penetration)()

    def _measured(self, rel, lhs, rhs):
        """The row of what an unknown is found from: a value at one time
        and place"""
        unknown = [s for s in self.reading.unknowns if s in self.numbers]
        try:
            place = _pde._Condition(lhs - rhs, self.call, self.forms, "", frozenset(self.names)).place
        except _pde.NotSolved:
            place = ()
        words = ["condition"]
        for i, (symbol, value) in enumerate(zip(self.call.args, place)):
            words += [" and " if i else " at ", (symbol, value)]
        if rel.condition is not None:
            words = list(_conditions.own_words(rel.condition))
        if len(unknown) == 1:
            words += [", which gives ", unknown[0]]
        self.rows.append(Row(lhs, rhs, relation=rel, words=tuple(words)))

    def _value(self, t, x) -> float:
        """The solver's solution at a time and a place, or at places in the
        variables along and across, in base units"""
        from ..units import Quantity

        solved, at = self.values[self.name], [None, None]
        at[self.along], at[self.across] = t, x
        points = [Quantity(point/_unit(variable), variable.units) if getattr(variable, "units", None) is not None
                  else point for point, variable in zip(at, solved.variables)]
        with _uncertainty.untracked():
            found = solved(*points)
        return float(_steps._in_base(found).magnitude if hasattr(found, "to_base_units") else found)

    def _compare(self, evaluate, times, places):
        """Raise :class:`NotWritten` unless ``evaluate(t, x)`` is the
        solver's solution at each of the times and places"""
        pairs = [(evaluate(t, x), self._value(t, x)) for t in times for x in places]
        theirs = [b for _, b in pairs]
        size = max(theirs) - min(theirs) + 1e-6*max(map(abs, theirs))
        if not all(abs(a - b) <= 1e-6*size for a, b in pairs):
            raise NotWritten("the steps don't give the solver's solution")

    # -- between two ends

    def _spread(self, u, front=1):
        """``front (u_xx + (m/x) u_x)``, in pieces"""
        import sympy

        x, m = self.x, self.m
        if not m:
            return _times(front, sympy.Derivative(u, (x, 2)))
        return _times(front/x**m, sympy.Derivative(x**m*sympy.Derivative(u, x), x))

    def _steady_part(self):
        """What meets the equation and the conditions at the ends, a
        polynomial in the place, and rises at one rate everywhere where
        nothing gets out: ``(it at the start, how fast it rises)``"""
        import sympy

        x, low, high = self.x, self.low, self.high
        (A0, B0, C0), (A1, B1, C1) = self.ends
        two = 2*(self.m + 1)
        if self.hollow:
            return self._hollow_steady()
        if self.keeps:
            if self.m:
                square, linear = C1/B1/(2*high), 0
            else:
                square = (C1/B1 - C0/B0)/(2*(high - low))
                linear = C0/B0 - 2*square*low
            rate = sympy.simplify(self.source + two*self.a*square)
            return sympy.expand(linear*x + square*x**2), rate
        square = sympy.simplify(-self.source/(two*self.a))
        if self.m:
            constant = (C1 - 2*B1*square*high)/A1
            return sympy.expand(constant + square*(x**2 - high**2)), sympy.Integer(0)
        c0, c1 = sympy.symbols("c0 c1", cls=sympy.Dummy)
        steady = c0 + c1*x + square*x**2
        slope = sympy.diff(steady, x)
        found, = sympy.solve([(A*steady + B*slope).subs(x, at) - C for (A, B, C), at in
                              zip(self.ends, (low, high))], [c0, c1], dict=True)
        found = {c: sympy.factor(value) for c, value in found.items()}
        if found[c1] == square == 0:
            return _steps._tidy(found[c0]), sympy.Integer(0)
        return steady.subs(found), sympy.Integer(0)

    def _hollow_steady(self):
        """:meth:`_steady_part` for a cylinder or a sphere with a hole in
        it, whose steady part has ``ln x`` or ``1/x`` besides a polynomial.
        Written out with the conditions' values in it, it's wider than a
        page, so its two constants get names (`steady_rows`: its form with
        them, each one's row, and the rate with them)."""
        import sympy

        x, two = self.x, 2*(self.m + 1)
        other = sympy.log(x) if self.m == 1 else 1/x
        c0, c1, c2 = sympy.symbols("c0 c1 c2", cls=sympy.Dummy)
        ends = list(zip(self.ends, (self.low, self.high)))
        letter = self._unused("A", "B", "D", "K", numbered=True)
        first, second = (self._symbol(f"{letter}_{i}", "C", real=True) for i in (1, 2))

        def met(steady, wanted):
            slope = sympy.diff(steady, x)
            found, = sympy.solve([(A*steady + B*slope).subs(x, at) - C for (A, B, C), at in ends], wanted, dict=True)
            return steady.subs(found), found

        def tidy(value):
            """The shortest of a few ways to write it, its logarithms as one"""
            forms = [sympy.cancel(value), sympy.factor(sympy.cancel(value)), sympy.expand(sympy.cancel(value))]
            forms += [sympy.logcombine(form, force=True) for form in forms]
            return _steps._signed(min(forms, key=lambda form: len(sympy.latex(form))))

        def left_over(end, rest):
            """What an end's condition leaves for a constant, the other one being in `rest`"""
            (A, B, C), at = end
            return C - A*rest.subs(x, at) - B*sympy.diff(rest, x).subs(x, at)

        def named(form, rows, rising=sympy.Integer(0)):
            """Keep the form and its constants' rows; one that's 0 is written as 0, with no row"""
            zero = {symbol: 0 for symbol, value in rows if sympy.simplify(value) == 0}
            while True:  # (one can be 0 because the other is)
                rows = [(symbol, sympy.simplify(value.subs(zero)) if value.subs(zero) != value else value)
                        for symbol, value in rows if symbol not in zero]
                more = {symbol: 0 for symbol, value in rows if value == 0}
                if not more:
                    break
                zero.update(more)
            self.steady_rows = form.subs(zero), rows, sympy.simplify(rising.subs(zero))

        if self.keeps:
            steady, found = met(c1*other + c2*x**2, [c1, c2])
            # the second from the inner radius, with the first in it
            (_, B, _), at = ends[0]
            named(first*other + second*x**2,
                  [(first, tidy(found[c1])), (second, tidy(left_over(ends[0], first*other)/(2*B*at)))],
                  self.source + two*self.a*second)
            return steady, sympy.simplify(self.source + two*self.a*found[c2])
        square = sympy.simplify(-self.source/(two*self.a))
        steady, found = met(c0 + c1*other + square*x**2, [c0, c1])
        # the first from an end that gives the value, or else has convection, with the second in it
        end = min((end for end in ends if end[0][0] != 0), key=lambda end: end[0][1] != 0)
        named(first + second*other + square*x**2,
              [(second, tidy(found[c1])), (first, tidy(left_over(end, second*other + square*x**2)/end[0][0]))])
        return steady, sympy.Integer(0)

    def _steady_rows(self, shown, *note, rate=False):
        """The rows of a hollow body's steady part `shown`, and of its two
        constants"""
        form, rows, rising = self.steady_rows
        self._row(shown, _plus(_steps._tidy(rising)*self.after, form) if rate else form, *note)
        for symbol, value in rows:
            self._row(symbol, value, "from the conditions at the ends")

    def _written(self, steady, square):
        """The steady part as it's written by hand: from its value at an
        end, with what the source, `square` of ``x²``, adds to it"""
        x, low, high, length = self.x, self.low, self.high, self.high - self.low
        flat = [A == 0 and C == 0 for A, _, C in self.ends]
        slope = [A == 0 for A, _, _ in self.ends]
        given = [B == 0 for _, B, _ in self.ends]

        def at(place):
            return _steps._tidy(steady.subs(x, place))

        def between():
            rise = _steps._signed(at(high) - at(low))
            return [_times(rise, (x - low)/length)] if rise != 0 else []

        if square == 0 and all(given):
            return _plus(at(low), *between())
        if self.m or flat[0] and low == 0:
            return _plus(at(high), _times(-square, high**2 - x**2))
        if flat[1]:
            return _plus(at(low), _times(-square, x - low, 2*length - (x - low)))
        if square == 0 and (slope[0] or given[1]):
            return _plus(at(high), _times(-steady.diff(x), high - x))
        if square == 0 and (slope[1] or given[0]):
            return _plus(at(low), _times(steady.diff(x), x - low))
        if all(given):
            return _plus(at(low), *between(), _times(-square, x - low, high - x))
        return _plus(_steps._tidy(steady, x))

    def _series(self):
        import sympy

        t, x, a, m, call = self.t, self.x, self.alpha, self.m, self.call
        self.keeps = not any(A != 0 for A, _, _ in self.ends)
        self.hollow = _exact.is_hollow(self.solution.problem)
        steady, rate = self._steady_part()
        moving = steady + rate*self.after
        length = sympy.simplify(self.high - self.low)

        # what's left of the function once the steady part is taken off, whose conditions have 0 on the right
        u, shown = call, moving
        begin = left = self.initial - steady  # what's left of it at the start
        if moving != 0:
            theta = self._function(self._unused("theta", "phi", "psi", "vartheta"), *call.args)
            if rate != 0:
                part = self._function(self._unused(f"{self.name}_p", f"{self.name}_part"), *call.args)
                if self.hollow:
                    self._steady_rows(part, "a solution that meets the conditions at the ends", rate=True)
                else:
                    self._row(part, _plus(_steps._tidy(rate)*self.after, _steps._tidy(steady, x)),
                              "a solution that meets the conditions at the ends")
                shown, left = part, self.initial - part.subs(t, self.start)
            elif steady.has(x):
                shown = self._function(self._unused(f"{self.name}_ss", f"{self.name}_steady"), x)
                left = self.initial - shown
                if self.hollow:
                    self._steady_rows(shown, "steady solution, which meets the conditions at the ends")
                else:
                    self._row(shown, self._written(steady, sympy.diff(steady, x, 2)/2),
                              "steady solution, which meets the conditions at the ends")
            self._row(theta, call - shown, "what dies out" if shown is not moving else
                      "measured from the steady solution")
            u = theta
            self._row(sympy.Derivative(u, t), self._spread(u, a), "substituting")

        if left == begin:
            left = min((form(begin) for form in (lambda f: _steps._tidy(f, x), sympy.factor)),
                       key=lambda f: len(sympy.latex(f)))

        letter = self._letters()
        lam, lam_n, n = self.lam, self.lam_n, self.n
        X = self._function(self._unused(str(x).upper()[:1], "X", "F", "Phi"), x)
        G = self._function(self._unused("G", "g", "Gamma", "H"), t)

        self._row(u, _times(G, X), "separating the variables")
        self._row(_times(1/(a*G), sympy.Derivative(G, t)), Pieces((self._spread(X, 1/X), Tex("="), -lam**2)),
                  "one side has only ", t, " and the other only ", x, ": both are constant", bare=True)
        self._row(G, sympy.exp(-lam**2*a*self.after), "solution in ", t)

        shape, X_n = self._shape(X, u, length)

        # their sum, which the condition at the start gives the coefficients of
        C = self._symbol(f"{letter}_{self.names[self.n]}", "C", real=True)
        C0 = self._symbol(f"{letter}_0", "C", real=True) if self.keeps else sympy.Integer(0)
        dying = sympy.exp(-lam_n**2*a*self.after)

        self._row(call, _plus(shown, C0, self._summed(C, dying, X_n)), "the sum of all these solutions")
        self._as_written(self.begin_index)
        self._row(_plus(C0, self._summed(C, X_n)), left, "from the sum at ", (t, self.start))
        weight = x**m
        area = (x, self.low, self.high)
        constant = sympy.Integer(0)
        if self.keeps:
            whole = sympy.integrate(sympy.expand(begin*weight), area) if begin.is_polynomial(x) else None
            size = (self.high**(m + 1) - self.low**(m + 1))/(m + 1)
            average = _in_front(left, weight, area)/(sympy.Integral(weight, area) if m else length)
            constant = _steps._tidy(whole/size, x) if whole is not None else average
            if not left.has(x):
                average = constant
            self._row(C0, average, "the average at the start", chain=[constant] if constant != average else [])
        ratio = _in_front(left, weight*X_n, area)/sympy.Integral(weight*X_n**2, area)
        factors = self._coefficient(begin, length)
        self._compare_series(moving, constant, factors, begin, shape, dying)
        self._row(C, ratio, "multiplied by ", weight*X_n, " and integrated, every other term is 0",
                  chain=[] if factors is None else [_times(*factors)])
        if factors is None:
            return
        if factors == (0,):
            self._row(call, _plus(shown, constant), "putting the coefficients in")
            return
        front, inside = self._front(factors)
        self._row(call, _plus(shown, constant, _times(*front, self._summed(*inside, dying, X_n))),
                  f"putting the coefficient{'s'*self.keeps} in")

    def _letters(self):
        """Give the solutions their symbols: lambda, the numbers lambda_n
        and n that number them, and the constants of the function of x.
        Returns the constants' letter."""
        import sympy

        self.lam = self._symbol(self._unused("lambda", "beta", "zeta", "mu", numbered=True))
        self.n = self._symbol(self._unused("n", "i", "j", "m"), integer=True, positive=True)
        self.lam_n = self._symbol(f"{self.names[self.lam]}_{self.names[self.n]}")
        letter = self._unused("C", "B", "D", "K", numbered=True)
        self.constants = tuple(sympy.Symbol(f"C{i}{self.mark}") for i in (1, 2))
        self.names.update({symbol: f"{letter}_{i}" for i, symbol in enumerate(self.constants, 1)})
        return letter

    def _summed(self, *factors):
        """The sum over n of a product"""
        return Pieces((Tex("\\sum_{"), self.n, Tex("= 1}^{\\infty}"), _times(*factors)))

    def _front(self, factors):
        """``(those in front of the sum, those inside it)``"""
        front = [part for part in factors if not _symbols(part) & {self.n, self.lam_n}]
        return front, [part for part in factors if part not in front]

    def _shape(self, X, u, length):
        """The rows for the function `X` of x that a solution has, and what
        the two conditions at its ends make of it; gives the function, with
        lambda_n in it, and what it's written as after that: itself, or
        ``X_n(x)`` where it has two terms

        :param u: the function that's separated, whose conditions have 0 on
            the right
        """
        import sympy

        x, m, lam = self.x, self.m, self.lam
        one, two = self.constants
        if self.hollow:
            return self._hollow_shape(X, u, length)
        kinds = [_kind(end) for end in self.ends]
        flipped = kinds[0] == "convection" and kinds[1] != "convection"
        order = (1, 0) if flipped else (0, 1)
        depth = self.high - x if flipped else x - self.low  # from the end whose condition is the simpler
        first, second = (kinds[i] for i in order)
        if m == 0:
            basic = sympy.cos(lam*depth), sympy.sin(lam*depth)
        elif m == 1:
            basic = sympy.besselj(0, lam*x), sympy.bessely(0, lam*x)
        else:
            basic = sympy.sin(lam*x)/x, sympy.cos(lam*x)/x
        general = one*basic[0] + two*basic[1] if m < 2 else (one*sympy.sin(lam*x) + two*sympy.cos(lam*x))/x
        self._row(X, general, "solution in ", x)
        self._end_rows(order[0], u)
        H = [_outflow(self.ends[i], end) for i, end in enumerate((-1, 1))]
        H1, H2 = (H[i] for i in order)
        from_x = "from the solution in ", x
        if m:
            self._row(two, sympy.Integer(0), basic[1], " is infinite at ", (x, sympy.Integer(0)))
            shape = basic[0]
        elif first == "value":
            self._row(one, sympy.Integer(0), *from_x)
            shape = basic[1]
        elif first == "slope":
            self._row(two, sympy.Integer(0), *from_x)
            shape = basic[0]
        else:
            self._row(two, H1*one/lam, *from_x)
            shape = basic[0] + H1/lam*basic[1]
        self._end_rows(order[1], u)
        explicit = self._numbers(first, second, length, H1, H2, self.ends[order[1]], from_x)
        self.met = flipped, first, second, H1, H2, explicit
        shape = shape.subs(lam, self.lam_n)
        if not shape.is_Add:
            return shape, shape
        X_n = self._function(f"{self.sympy_functions[X.func]}_{self.names[self.n]}", x)
        self._row(X_n, shape, "the function for each ", self.lam_n)
        return shape, X_n

    def _hollow_shape(self, X, u, length):
        """:meth:`_shape` for a cylinder or a sphere with a hole in it: the
        function of x keeps both of its parts, in the ratio that the
        condition at the inner radius gives, and the one at the outer
        radius leaves the numbers lambda"""
        import sympy

        x, m, lam, lam_n, n = self.x, self.m, self.lam, self.lam_n, self.n
        one, two = self.constants
        low, high = self.low, self.high
        self.width = width = sympy.Dummy("L", positive=True)
        # a sphere's is written from the inner radius, as a wall's is from its first face: `depth` stands
        # for x less that radius, so that nothing here turns the difference around
        depth = sympy.Dummy("w", positive=True)
        if m == 1:
            basic = sympy.besselj(0, lam*x), sympy.bessely(0, lam*x)
            places = [{x: low}, {x: high}]
        else:
            basic = sympy.sin(lam*depth)/x, sympy.cos(lam*depth)/x
            places = [{depth: 0, x: low}, {depth: width, x: high}]

        def written(expression):
            """`expression` in x and the two radii, without the names that stand for them here"""
            return expression.subs({depth: x - low, width: high - low}, simultaneous=True)

        kinds = [_kind(end) for end in self.ends]
        H = [_outflow(end, side) for end, side in zip(self.ends, (-1, 1))]

        def unmet(i, function):
            """What's left of the condition at end `i` for a function of x"""
            slope = sympy.diff(function, x) + (sympy.diff(function, depth) if m == 2 else 0)
            value, slope = function.subs(places[i]), slope.subs(places[i])
            return {"value": value, "slope": slope, "convection": slope + (-1, 1)[i]*H[i]*value}[kinds[i]]

        def without_factors(expression, keep):
            """`expression` less the factors that don't have one of `keep`
            in them, or are a power of lambda alone: what's 0 where it is,
            or changes with x as it does. Its sines and cosines, or Bessel
            functions, are each in front of what multiplies them."""
            whole = sympy.factor_terms(sympy.together(sympy.expand(expression)))
            kept = [part for part in sympy.Mul.make_args(whole)
                    if part.has(*keep) and not (part.is_Pow and part.base == lam) and part != lam]
            found = sympy.Mul(*kept)
            if m == 2:
                top, bottom = sympy.fraction(found)
                waves = sorted(top.atoms(sympy.sin, sympy.cos), key=str, reverse=True)
                top = sympy.collect(sympy.expand(top), waves, sympy.factor)
                return top/bottom
            return _steps._signed(found)

        self._row(X, written(sum(c*part*x for c, part in zip((one, two), basic))/x if m == 2 else
                             one*basic[0] + two*basic[1]), "solution in ", x)
        self._end_rows(0, u)
        from_x = "from the solution in ", x
        first, second = (sympy.simplify(unmet(0, part)) for part in basic)
        if first == 0:
            self._row(two, sympy.Integer(0), *from_x)
            shape = basic[0]
        else:
            self._row(two, _steps._signed(sympy.simplify(-one*first/second)), *from_x)
            shape = without_factors(second*basic[0] - first*basic[1], (x, depth))
        self._end_rows(1, u)
        # in braces: its own equals sign is no place to break the row
        counted = Tex(",\\quad {"), n, Tex("= 1, 2, \\ldots}")
        explicit = None
        if m == 2 and kinds == ["value", "value"]:
            explicit = n*sympy.pi/width
            shown = _times(explicit*width, 1/length) if length.is_Add else explicit.subs(width, length)
            self._row(lam_n, Pieces((shown, *counted)), "where it holds")
            lhs, rhs = lam_n, explicit.subs(width, length)
        else:
            lhs, rhs = written(without_factors(unmet(1, shape), (lam,)).subs(lam, lam_n)), sympy.Integer(0)
            self._row(lhs, Pieces((rhs, *counted)), "its roots are ", lam_n)
        z = self.solution.terms(5)[0]/_unit(self.values[self.name].variables[self.across])
        for i, value in enumerate(z, 1):
            both = [float(sympy.N(side.subs(self.numbers).subs({lam_n: value, n: i}))) for side in (lhs, rhs)]
            if abs(both[0] - both[1]) > 1e-6*max(abs(both[0]), abs(both[1]), 1.0):
                raise NotWritten("the steps don't give the solver's numbers lambda")
        self.met = False, kinds[0], kinds[1], H[0], H[1], explicit
        shape = written(shape.subs(lam, lam_n))
        if not any(part.is_Add for part in sympy.Mul.make_args(shape)):
            return shape, shape
        X_n = self._function(f"{self.sympy_functions[X.func]}_{self.names[self.n]}", x)
        self._row(X_n, shape, "the function for each ", self.lam_n)
        return shape, X_n

    def _end_rows(self, i, u):
        """The rows of the condition at end `i` of x"""
        self._homogeneous(self.end_indices[i], u, self.x, (self.low, self.high)[i], self.ends[i])

    def _homogeneous(self, index, u, variable, at, end):
        """The rows of condition number `index`: as it's written, and for
        what's left of the function, `u`, for which it has 0 on the right"""
        import sympy

        self._as_written(index)
        if u == self.call:
            return
        A, B, _ = end
        slope = sympy.Subs(sympy.Derivative(u, variable), variable, at)
        here = u.subs(variable, at)
        zero = sympy.Integer(0)
        lhs, rhs = {"value": (here, zero), "slope": (slope, zero), "convection": (B*slope, -A*here)}[_kind(end)]
        self._row(lhs, rhs, "for ", u)

    def _numbers(self, first, second, length, H1, H2, end, from_x):
        """The rows for which numbers lambda the condition at the second
        end leaves; gives them where they're written out, ``n pi/L``"""
        import sympy

        lam, lam_n, n, m = self.lam, self.lam_n, self.n, self.m
        zero, at = sympy.Integer(0), lam*length
        A, B, _ = end
        cos, sin, cot, tan = sympy.cos, sympy.sin, sympy.cot, sympy.tan
        # in braces: its own equals sign is no place to break the row
        counted = Tex(",\\quad {"), n, Tex("= 0, 1, 2, \\ldots}" if self.keeps else "= 1, 2, \\ldots}")
        self.width = width = sympy.Dummy("L", positive=True)
        whole, half = n*sympy.pi/width, (2*n - 1)*sympy.pi/(2*width)
        explicit = None
        if m == 0 and first == "convection":
            condition = None
            equation = tan(lam_n*length), lam_n*(H1 + H2)/(lam_n**2 - H1*H2)
        elif m == 1:
            J0, J1 = sympy.besselj(0, at), sympy.besselj(1, at)
            condition = {"value": None, "slope": None, "convection": (B*lam*J1, A*J0)}[second]
            equation = {"value": (J0, zero), "slope": (J1, zero), "convection": (lam*J1/J0, H2)}[second]
        elif m == 2:
            condition = {"value": (sin(at), zero), "slope": (at*cos(at), sin(at)),
                         "convection": (B*(at*cos(at) - sin(at)), -A*length*sin(at))}[second]
            equation = {"value": (sin(at), zero), "slope": (tan(at), at), "convection": (1 - at*cot(at), H2*length)}[
                second]
            explicit = whole if second == "value" else None
        else:
            even = first == "slope"
            X, slope = (cos(at), -lam*sin(at)) if even else (sin(at), lam*cos(at))
            condition = {"value": (X, zero), "slope": (slope/(-lam if even else lam), zero),
                         "convection": (B*slope, -A*X)}[second]
            equation = {"value": (X, zero), "slope": (slope/lam, zero),
                        "convection": (lam*tan(at), H2) if even else (lam*cot(at), -H2)}[second]
            if second != "convection":
                explicit = whole if even == (second == "slope") else half
        if condition is not None:
            lhs, rhs = condition
            if rhs != 0 and lhs.could_extract_minus_sign() and rhs.could_extract_minus_sign():
                lhs, rhs = -lhs, -rhs
            self._row(lhs, rhs, *from_x)
        z = self.solution.terms(5)[0]/_unit(self.values[self.name].variables[self.across])
        lhs, rhs = (side.subs(lam, lam_n) for side in equation)
        if explicit is not None:
            shown = _times(explicit*width, 1/length) if length.is_Add else explicit.subs(width, length)
            self._row(lam_n, Pieces((shown, *counted)), "where it holds")
            lhs, rhs = lam_n, explicit.subs(width, length)
        else:
            self._row(lhs, Pieces((rhs, *counted)), "its roots are ", lam_n)
        for i, value in enumerate(z, 1):
            both = [float(sympy.N(side.subs(self.numbers).subs({lam_n: value, n: i}))) for side in (lhs, rhs)]
            if abs(both[0] - both[1]) > 1e-6*max(abs(both[0]), abs(both[1]), 1.0):
                raise NotWritten("the steps don't give the solver's numbers lambda")
        return explicit

    def _coefficient(self, begin, length):
        """The coefficient that gives `begin`, an expression in x, as the
        sum of C_n times the shape, with its integrals worked out: its
        factors, ``None`` if `begin` isn't a polynomial

        By parts, with ``X'' + (m/x) X' = -lambda² X``: each time leaves
        the integral of the function's own ``f'' + (m/x) f'``, until that
        is 0. What's between the limits comes from each end's condition: a
        factor of the shape X, and one of the function f at the start.
        """
        import sympy

        lam, n, m = self.lam_n, self.n, self.m
        if self.hollow:
            return None  # written as its two integrals: worked out, they're longer than a row
        flipped, first, second, H1, H2, explicit = self.met
        y = sympy.Dummy("y", positive=True)  # from the first end
        f = sympy.expand(begin.subs(self.x, self.high - y if flipped else self.low + y if not m else y))
        if not f.is_polynomial(y):
            return None

        def at_end(kind, place, H):
            """``f - f''/lambda² + ...`` there, or its slope, or as the
            convection condition has the two together"""
            total, factor, each = sympy.Integer(0), sympy.Integer(1), f
            while each != 0:
                slope = sympy.diff(each, y)
                total += factor*{"value": each, "slope": slope, "convection": each + slope/H if H != 0 else each}[
                    kind].subs(y, place)
                each, factor = _exact._spread(each, y, m), -factor/lam**2
            total = sympy.expand(sympy.cancel(sympy.expand(total)))
            forms = total, _steps._signed(sympy.factor(total)), _steps._signed(sympy.factor_terms(total))
            return min(forms, key=lambda e: len(sympy.latex(e)))

        width = self.width  # one symbol for the length, which cancels in most
        z = lam*width
        sin, cos, twice = sympy.sin(z), sympy.cos(z), sympy.sin(2*z)
        whole, odd = (-1)**n, (-1)**(n + 1)
        near = sympy.Integer(0)
        if m == 0 and first == "convection":
            size = (lam**2 + H1**2)*(width + H2/(lam**2 + H2**2)) + H1
            near, far = 2*H1/size, 2*(lam*sin - H1*cos)/size
        elif m == 0:
            # of X²'s integral, over lambda
            size = 2/(lam*width) if explicit is not None else 4/(2*z + twice if first == "slope" else 2*z - twice)
            near = size if first == "value" else -size/lam
            far = {("slope", "value"): odd*size, ("slope", "slope"): whole*size/lam, ("slope", "convection"): sin*size,
                   ("value", "value"): -whole*size, ("value", "slope"): odd*size/lam,
                   ("value", "convection"): -cos*size}[first, second]
        elif m == 1:
            J0, J1 = sympy.besselj(0, z), sympy.besselj(1, z)
            far = {"value": 2/(z*J1), "slope": 2/(lam*z*J0), "convection": 2*J1/(z*(J0**2 + J1**2))}[second]
        else:
            size = 4/(lam*(2*z - twice))
            far = {"value": 2*odd/lam, "slope": width*sin*size, "convection": (sin - z*cos)*size}[second]
        of_far = at_end(second, length, H2)
        of_near = at_end(first, sympy.Integer(0), -H1) if near != 0 else sympy.Integer(0)
        if explicit is not None:
            near, far = (sympy.powsimp(part.subs(lam, explicit)) for part in (near, far))
        near, far = (part.subs(self.width, length) for part in (near, far))
        if of_near == of_far == 0:
            return (sympy.Integer(0),)
        if of_near == 0:
            return _sign_first(of_far, far)
        if of_far == 0:
            return _sign_first(of_near, near)
        ratio = sympy.powsimp(sympy.simplify(far/near))
        less = (-1, whole) if ratio == odd else (ratio,)  # sympy makes -(-1)^n into (-1)^(n + 1)
        if of_near == of_far:
            return (*_sign_first(of_far, near), _plus(sympy.Integer(1), _times(*less)))
        return (*_sign_first(near), _plus(of_near, _times(*_sign_first(*less, of_far, into_a_sum=False))))

    def _compare_series(self, moving, constant, factors, begin, shape, dying):
        """Raise :class:`NotWritten` unless the sum, with its coefficients
        put in, is the solver's solution"""
        import numpy as np
        import sympy
        from scipy.integrate import quad

        t, x, lam, n = self.t, self.x, self.lam_n, self.n

        def number(expression):
            return _pde._number((t, x, lam, n), sympy.sympify(expression).subs(self.numbers))

        low, high = (float(sympy.sympify(at).subs(self.numbers)) for at in (self.low, self.high))
        a, start = (float(sympy.sympify(part).subs(self.numbers)) for part in (self.a, self.start))
        count = _COMPARED if factors is not None else _INTEGRATED
        z = self.solution.terms(count)[0]/_unit(self.values[self.name].variables[self.across])
        base, X, falling = number(moving + constant), number(shape), number(dying)
        order = np.arange(1, z.size + 1)
        if factors is not None:
            size = number(_expression(_times(*factors)))
            sizes = np.broadcast_to(size(0.0, 0.0, z, order.astype(float)), z.shape)
        else:
            f, weight = number(begin), number(x**self.m)

            def integrated(of):
                return quad(of, low, high, limit=200)[0]

            sizes = np.array([integrated(lambda at: weight(0, at, zi, 1)*f(0, at, zi, 1)*X(0, at, zi, 1))
                              / integrated(lambda at: weight(0, at, zi, 1)*X(0, at, zi, 1)**2) for zi in z])

        def evaluate(time, place):
            return float(base(time, place, 1.0, 1) + np.sum(sizes*falling(time, place, z, order)*X(time, place, z,
                                                                                               order)))

        spans = (0.02, 0.1, 0.5) if factors is not None else (0.15, 0.4, 1.0)
        self._compare(evaluate, [start + fo*(high - low)**2/a for fo in spans],
                      [low + part*(high - low) for part in (0.07, 0.4, 0.93)])

    # -- without an end

    def _similar(self, u, surface, start, meets, *rows):
        """The rows that solve ``u_t = a u_xx`` for a function `u` that's
        `surface` at the surface from the start on, and `start` at the
        start and far away, both constant: with one variable in place of
        two

        :param meets: ``meets(which)`` writes the row of the condition
            at the ``"surface"`` or the ``"start"``, for `u`
        :returns: u, in terms of its two variables
        """
        import sympy

        t, x, a, after = self.t, self.x, self.alpha, self.after
        name = self.sympy_functions[u.func]
        eta = self._symbol(self._unused("eta", "zeta", "xi", "s"))
        U = self._function(name, eta, of="_of_one")
        dU = sympy.Derivative(U, eta)
        self._row(u, Pieces((U, Tex(",\\quad "), eta, Tex("="), self.depth/(2*sympy.sqrt(a*after)))),
                  "one variable in place of two")
        rate = (-eta/2, 1/after) if after.is_Add else (-eta/(2*after),)
        self._row(sympy.Derivative(u, t), _times(*rate, dU), "chain rule")
        self._row(sympy.Derivative(u, (x, 2)), _times(1/(4*a*after), sympy.Derivative(U, (eta, 2))))
        self._row(sympy.Derivative(U, (eta, 2)), _times(-2*eta, dU), "substituting")
        letter = self._unused("C", "B", "D", "K", numbered=True)
        one, two = (sympy.Symbol(f"C{i}") for i in (1, 2))
        self.names.update({one: f"{letter}_1", two: f"{letter}_2"})
        self._row(dU, one*sympy.exp(-eta**2), "separating the variables and integrating")
        inside = self._inside
        half = sympy.sqrt(sympy.pi)/2
        self._row(U, _plus(two, one*sympy.Integral(sympy.exp(-inside**2), (inside, 0, eta))), "integrating again",
                  chain=[_plus(two, half*one*sympy.erf(eta))])
        meets("surface")
        self._row(two, surface, "from ", U, " at ", (eta, sympy.Integer(0)))
        meets("start")
        self._row(_plus(two, half*one), start, "from ", U, " at ", (eta, sympy.oo))
        self._row(one, (start - surface)/sympy.sqrt(sympy.pi)*2, "solving for the constant")
        self.eta = eta

    def _penetration(self):
        import sympy

        t, x, a, after, call = self.t, self.x, self.alpha, self.after, self.call
        side = self.solution.side  # 1 where x rises into the solid
        near, far = (0, 1) if side == 1 else (1, 0)
        at = (self.low, self.high)[near]
        A, B, C = self.ends[near]
        self.depth = depth = x - at if side == 1 else at - x
        self._inside = v = self._symbol(self._unused("u", "s", "v", "z", "w"), "u", real=True)
        start = self.initial
        root = sympy.sqrt(a*after)
        within = depth.subs(x, v)
        beyond = (v, x, sympy.oo) if side == 1 else (v, -sympy.oo, x)
        slope = sympy.Derivative(call, x)
        integrating = ("integrating from ", x, " to ", sympy.oo) if side == 1 else (
            "integrating from ", -sympy.oo, " to ", x)

        def rate_of(u, *note):
            self._row(sympy.Derivative(u, t), _times(a, sympy.Derivative(u, (x, 2))), *note)

        def surface_row(u, value):
            self._as_written(self.end_indices[near])
            if u != call and u not in self.forms:
                self._row(u.subs(x, at), value, "for ", u)

        def start_row(u, value):
            self._as_written(self.begin_index)
            if u != call:
                self._row(u.subs(t, self.start), value, "for ", u, ", since ", slope,
                          " is 0 at the start")

        def solved(u, value, begin):
            rows = {"surface": (surface_row, value), "start": (start_row, begin)}
            self._similar(u, value, begin, lambda which: rows[which][0](u, rows[which][1]))

        if B == 0:
            surface = _steps._tidy(C/A)
            solved(call, surface, start)
            self._as_written(self.end_indices[far], ", met too, since ", (self.eta, sympy.oo), " there")
            rest = (start - surface)*sympy.erf(depth/(2*root))
            self._row(call, _plus(surface, rest), "putting the constants in")
            result = surface + rest
        elif A == 0:
            # what's proportional to the slope meets the same equation, and has a value at the surface
            given = next((c for c, form in self.forms.items() if sympy.simplify(form - B*slope) == 0), None)
            if given is None:
                given = self._function(self._unused(*(("q", "w") if B.free_symbols else ()), "g", "p", "w", "s"),
                                       *call.args)
            self._row(given, _times(B, slope), "what the condition at the surface gives")
            rate_of(given, "the derivative of the equation in ", x)
            value = _steps._tidy(C)
            solved(given, value, sympy.Integer(0))
            self._row(given, value*sympy.erfc(depth/(2*root)), "putting the constants in")
            size = _steps._tidy(C/B)
            self._row(slope, _times(size, sympy.erfc(depth/(2*root))), "from what ", given, " is")
            self._as_written(self.end_indices[far])
            self._row(call, _plus(start, _times(-side*size, sympy.Integral(sympy.erfc(within/(2*root)), beyond))),
                      *integrating, ", where it's still ", start)
            rest = 2*sympy.sqrt(a*after/sympy.pi)*sympy.exp(-depth**2/(4*a*after)) - depth*sympy.erfc(depth/(2*root))
            self._row(call, _plus(start, _times(-side*size, rest)), "integrating by parts")
            result = start - side*size*rest
        else:
            H = _outflow(self.ends[near], -side)
            outside = _steps._tidy(C/A)
            w = self._function(self._unused("w", "p", "g", "s"), *call.args)
            self._row(w, _plus(call, _times(-side/H, slope)), "what the condition at the surface gives")
            rate_of(w, call, " and ", slope, " both meet the equation")
            solved(w, outside, start)
            size = outside - start
            self._row(w, _plus(start, size*sympy.erfc(depth/(2*root))), "putting the constants in")
            falling = sympy.exp(-side*H*x)
            self._row(sympy.Derivative(falling*call, x), _times(-side*H, falling, w), "from what ", w,
                      " is, times ", -side*H*falling)
            self._as_written(self.end_indices[far])
            inside = falling.subs(x, v)
            self._row(call, _times(H, 1/falling, sympy.Integral(inside*w.subs(x, v), beyond)),
                      *integrating, chain=[_plus(start, _times(
                          size, H, 1/falling, sympy.Integral(inside*sympy.erfc(within/(2*root)), beyond)))])
            rest = sympy.erfc(depth/(2*root)) - sympy.exp(H*depth + H**2*a*after)*sympy.erfc(depth/(2*root) + H*root)
            self._row(call, _plus(start, _times(size, rest)), "integrating by parts, with the square in the exponent "
                      "completed")
            result = start + size*rest
        self._compare_penetration(result, side)

    def _compare_penetration(self, result, side):
        """Raise :class:`NotWritten` unless `result` is the solver's
        solution"""
        import sympy

        t, x = self.t, self.x
        evaluate = _pde._number((t, x), result.subs(self.numbers))
        a, start = (float(sympy.sympify(part).subs(self.numbers)) for part in (self.a, self.start))
        surface = float((self.low if side == 1 else self.high).subs(self.numbers))
        depth = _unit(self.values[self.name].variables[self.across])
        if self.solution.H:
            depth /= self.solution.H
        self._compare(lambda time, place: float(evaluate(time, place)),
                      [start + part*depth**2/a for part in (0.1, 0.8, 3.0)],
                      [surface + side*part*depth for part in (0.0, 0.5, 2.0)])


def _unit(variable) -> float:
    """What one of a variable's units is in base units"""
    from ..units import Quantity

    return float(_steps._in_base(Quantity(1, _unit_of(variable))).magnitude)


def _unit_of(variable) -> str:
    units = getattr(variable, "units", None)
    return "" if units is None else str(units)


def _times(*factors) -> Product:
    """A product written in this order, without its ones"""
    return Product(factor for factor in factors if factor != 1)


def _sign_first(*factors, into_a_sum=True) -> tuple:
    """`factors` without their minus signs, and one minus sign before them,
    or put `into_a_sum`: ``-(T_s - T_i)`` is ``T_i - T_s``"""
    import sympy

    factors = [sympy.sympify(factor) for factor in factors]
    negative = [not factor.is_Add and factor.could_extract_minus_sign() for factor in factors]
    positive = [-factor if minus else factor for factor, minus in zip(factors, negative)]
    if sum(negative) % 2 == 0:
        return tuple(positive)
    for i, factor in enumerate(positive if into_a_sum else ()):
        turned = _steps._signed(-factor)
        if not turned.could_extract_minus_sign():
            return (*positive[:i], turned, *positive[i + 1:])
    return (-1, *positive)


def _plus(*terms) -> Pieces:
    """A sum written in this order, without its zeros: of a sum among
    `terms`, a name on its own is first, and what's taken away last"""
    import sympy

    pieces = []
    for term in _separate(terms):
        first = term[0] if isinstance(term, Product) else term
        first = first if isinstance(first, tuple) else sympy.sympify(first)
        minus = not isinstance(first, tuple) and first.could_extract_minus_sign() and not first.is_Add
        if minus and pieces:
            term = _times(-first, *term[1:]) if isinstance(term, Product) else -term
        if pieces:
            pieces.append(Tex("-" if minus else "+"))
        pieces.append(term)
    return Pieces(pieces)


def _separate(terms) -> list:
    """`terms` with a sum's own in its place"""
    found = []
    for term in terms:
        if isinstance(term, tuple):
            found.append(term)
        elif term != 0:
            parts = term.args if getattr(term, "is_Add", False) else (term,)
            found += sorted(parts, key=lambda part: (part.could_extract_minus_sign(), not part.is_Symbol))
    return found


def _expression(part):
    """What's written in pieces as one expression"""
    import sympy

    if isinstance(part, Product):
        return sympy.Mul(*map(_expression, part))
    if isinstance(part, Pieces):
        total, sign = sympy.Integer(0), 1
        for piece in part:
            if isinstance(piece, Tex):
                sign = -1 if piece == "-" else 1
            else:
                total += sign*_expression(piece)
        return total
    return sympy.sympify(part)


def _symbols(part) -> set:
    return _expression(part).free_symbols


def _kind(end):
    """What an end's condition gives"""
    A, B, _ = end
    return "value" if B == 0 else "slope" if A == 0 else "convection"


def _outflow(end, side):
    """An end's ``h/k``, for a slope of ``-side (h/k) u`` there: `side` is
    1 at the higher end and -1 at the lower"""
    import sympy

    A, B, _ = end
    return sympy.Integer(0) if B == 0 else sympy.simplify(side*A/B)


def _with_pi(side):
    """`side` of a relation with pi for a number that is a multiple of it,
    as ``np.pi`` gives"""
    import sympy

    def multiple(number):
        part = sympy.nsimplify(float(number)/math.pi, rational=True, tolerance=1e-15)
        return part*sympy.pi if part != 0 and part.q <= 12 and abs(part.p) <= 144 and math.isclose(
            float(part*sympy.pi), float(number), rel_tol=1e-15) else number

    side = sympy.sympify(side)
    return side.xreplace({number: multiple(number) for number in side.atoms(sympy.Float)})


def _in_front(function, times, limits):
    """The integral of a function `times` a shape, with the function's
    constants in front of it"""
    import sympy

    constant, varying = _parted(function, limits)
    return constant*sympy.Integral(varying*times, limits)


def _parted(function, limits):
    """``(constant, varying)``, the two factors of a function between
    `limits`: of ``(T_s - T_i)*(r² - R²)``, the second as ``R² - r²``,
    which is positive between them"""
    import sympy
    from sympy.core.function import AppliedUndef

    x, low, high = limits
    constant, varying = sympy.factor_terms(function).as_independent(x, as_Add=False)
    if not varying.atoms(AppliedUndef):
        middle = {x: (low + high)/2}
        for factor in sympy.Mul.make_args(varying):
            if factor.is_Add and factor.subs(middle).subs({s: 1 for s in varying.free_symbols | high.free_symbols
                                                           | low.free_symbols}).is_negative:
                constant, varying = _steps._signed(-constant), varying.xreplace({factor: sympy.expand(-factor)})
    return constant, varying
