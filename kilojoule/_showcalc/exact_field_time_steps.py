"""How the exact solution of a field that changes with time is reached,
written with the notebook's names

For a bar or a short cylinder whose sides are insulated, or at one
temperature, or lose heat to it, as the product of a solution in each
direction::

    theta(t, x, y) = T - T_inf                        (measured from T_inf)
    dtheta/dt = alpha (d²theta/dx² + d²theta/dy²)     (substituting)
    theta(t, x, y) = (T_i - T_inf) P(t, x) Q(t, y)    (the product of a solution in each direction)
    Q (dP/dt - alpha d²P/dx²) + P (dQ/dt - alpha d²Q/dy²) = 0
    dP/dt = alpha d²P/dx²                             (it holds if P meets the equation in x alone,
    dQ/dt = alpha d²Q/dy²                              and Q that in y)
    ...                                               (P, by separating its variables, as a wall's)
    ...                                               (Q, the same)
    T(t, x, y) = T_inf + (T_i - T_inf) P(t, x) Q(t, y)

:mod:`.exact_field_time` has the solution in numbers, and
:class:`.exact_steps._Work` the steps of a solution in one direction, which
each of the two here is.
"""

from __future__ import annotations

from types import SimpleNamespace

from . import exact_field_time as _exact_field_time
from . import field_time as _field_time
from . import steps as _steps
from .exact_field_time import _nothing
from .exact_steps import _kind, _plus, _times, _unit, _Work
from .steps import NotWritten

__all__ = ["ProductWork"]

#: the names the second direction's solution has, where the first's are free
_SECOND = {"lambda": ("mu", "beta", "zeta", "gamma"), "n": ("m", "i", "j", "l"), "C": ("D", "B", "E", "K"),
           "G": ("H", "g", "Gamma")}


class ProductWork(_Work):
    """The steps of the solution of a field that changes with time, as
    they're worked out. The parameters are :class:`.exact_steps._Work`'s."""

    def _take_apart(self, equation, conditions, symbols):
        import sympy

        self.parts = parts = _field_time.taken_apart(self.call, equation, self.forms, "", conditions, symbols)
        self.across = self.solution.problem.across
        self.t, *self.space = parts.variables
        self.x = self.space[0]
        #: ``(m, a)`` of each direction: which body it's of, and what its second derivative is multiplied by
        self.shapes = _exact_field_time.shape(parts)
        self.start = parts.begin.place[self.along]
        self.after = self.t - self.start
        self.begin_index = int(parts.begin.where)
        self.initial = _steps._clean(sympy.sympify(parts.begin.solved_for(parts.begin.function, "it")))
        #: for each direction: ``(A, B, C)`` at each end, the lower one first; where each is; its condition's number
        self.sides = []
        for i, variable in enumerate(self.across):
            pair = self._in_order(parts.sides[i], variable)
            self.sides.append(([tuple(sympy.simplify(part) for part in _exact_field_time.end(parts, condition, i))
                                for condition in pair], [condition.place[variable] for condition in pair],
                               [int(condition.where) for condition in pair]))
        self.placed = (([self.begin_index], self.along),
                       *((indices, variable) for (_, _, indices), variable in zip(self.sides, self.across)))

    def _diffusivity(self):
        """Each direction's, under one name where they're the same"""
        found, across = [], self.across
        for (_, a), variable in zip(self.shapes, across):
            if found and _nothing(a - self.shapes[0][1]):
                found.append(found[0])
                continue
            self.a, self.across = a, variable
            found.append(super()._diffusivity())
        self.across = across
        return tuple(found)

    def _spread_in(self, i, u, front=1):
        """``front (u_xx + (m/x) u_x)`` in direction `i`, in pieces"""
        import sympy

        x, m = self.space[i], self.shapes[i][0]
        if not m:
            return _times(front, sympy.Derivative(u, (x, 2)))
        return _times(front/x**m, sympy.Derivative(x**m*sympy.Derivative(u, x), x))

    def _number(self, expression) -> float:
        import sympy

        return float(sympy.sympify(expression).subs(self.numbers))

    def _surroundings(self):
        """The temperature every side that isn't insulated is at, or loses
        heat to, with the notebook's names: ``None`` if they're all
        insulated"""
        import sympy

        ends = [end for ends, _, _ in self.sides for end in ends]
        if any(not _nothing(C) for A, _, C in ends if _nothing(A)):
            raise NotWritten("a side gives a slope that isn't 0")
        found = [sympy.simplify(C/A) for A, _, C in ends if not _nothing(A)]
        if not found:
            return None
        # (two names for one temperature: the first is written)
        size = max(abs(self._number(value)) for value in found)
        if any(abs(self._number(value) - self._number(found[0])) > 1e-9*size for value in found[1:]):
            raise NotWritten("the sides are at different temperatures")
        return found[0]

    def _solve(self):
        import sympy

        t, (x, y), call = self.t, self.space, self.call
        sides = self._surroundings()
        apart = _exact_field_time.taken_off(self.initial, sides, (x, y))
        if apart is None or _nothing(apart[1]):
            raise NotWritten("it doesn't start as a function of one direction times a function of the other")
        around, scale, *begins = apart
        scale, begins = _exact_field_time.normalized(scale, begins, (x, y), [at for _, at, _ in self.sides],
                                                     self._number)
        scale = min((_steps._tidy(scale), sympy.factor(scale)), key=lambda form: len(sympy.latex(form)))

        # measured from the sides' temperature, every side's condition has 0 on its right
        u = call
        self._as_written(self.begin_index)
        if around != 0:
            u = self._function(self._unused("theta", "phi", "psi", "vartheta"), *call.args)
            self._row(u, call - around, "measured from ", around, *(
                (": each side's condition then has 0 on its right",) if sides is not None else
                (": what's left at the start is a function of ", x, " times one of ", y)))
            same = self.alpha[0] == self.alpha[1]
            spread = [self._spread_in(i, u, 1 if same else self.alpha[i]) for i in (0, 1)]
            self._row(sympy.Derivative(u, t), _times(self.alpha[0], _plus(*spread)) if same else _plus(*spread),
                      "substituting")
            self._row(u.subs(t, self.start), _times(scale, *begins) or sympy.Integer(1), "at the start")

        # a product of two functions, each of the time and one direction
        P = self._function(self._unused("P", "U", "Phi", "F_1"), t, x)
        Q = self._function(self._unused("Q", "V", "Psi", "F_2"), t, y)
        factors = P, Q
        self._row(u, _times(scale, P, Q), "the product of a solution in each direction")
        each = [_plus(sympy.Derivative(f, t), self._spread_in(i, f, -self.alpha[i])) for i, f in enumerate(factors)]
        self._row(_plus(_times(Q, each[0]), _times(P, each[1])), sympy.Integer(0), "substituting", bare=True)
        self._row(sympy.Derivative(P, t), self._spread_in(0, P, self.alpha[0]),
                  "it holds if ", P, " meets the equation in ", x, " alone")
        self._row(sympy.Derivative(Q, t), self._spread_in(1, Q, self.alpha[1]), "and ", Q, " the one in ", y)
        self._row(_times(P.subs(t, self.start), Q.subs(t, self.start)), _times(*begins) or sympy.Integer(1),
                  "from the start")

        for i, (factor, begin) in enumerate(zip(factors, begins)):
            ends = self.sides[i][0]
            if not begin.has(self.space[i]) and all(_nothing(A) for A, _, _ in ends):
                for index in self.sides[i][2]:
                    self._as_written(index)
                self._row(factor, begin, "with no heat through either side, and the same all along ", self.space[i],
                          " at the start, nothing changes with it")
                continue
            _Direction(self, i, factor, begin)._series()
        self._row(call, _plus(around, _times(scale, P, Q)), "the two together")
        self._compare_product(around, scale)

    def _compare_product(self, around, scale):
        """Raise :class:`.steps.NotWritten` unless what the sides are
        measured from, and what the product is multiplied by, give the
        solver's solution"""
        import numpy as np

        product, problem = self.solution, self.solution.problem
        around, scale = self._number(around), self._number(scale)
        # (the solution's own numbers are in the units its function and variables have)
        theirs = self._base(problem.surroundings + problem.scale) - self._base(problem.surroundings)
        if abs(around - self._base(problem.surroundings)) > 1e-9*max(abs(around), 1.0) or abs(
                scale - theirs) > 1e-9*abs(scale):
            raise NotWritten("the steps don't give the solver's solution")
        times = problem.start + product.span()*np.array([0.05, 0.3])
        places = [low.at + (high.at - low.at)*np.array([0.1, 0.6]) for low, high in problem.sides]
        ours = np.array([[[product.parts[0].values(np.array([time]), np.array([at_x]), (0, 0))[0, 0]
                           * product.parts[1].values(np.array([time]), np.array([at_y]), (0, 0))[0, 0]
                           for at_y in places[1]] for at_x in places[0]] for time in times])
        theirs = (product.evaluate((0, 0, 0), *product._points(times[:, None, None], *places))
                  - problem.surroundings)/problem.scale
        if not np.allclose(ours, theirs, rtol=1e-9, atol=1e-12):
            raise NotWritten("the steps don't give the solver's solution")

    def _base(self, value) -> float:
        """A magnitude of the function, in its own units, in base units"""
        from ..units import Quantity

        units = getattr(self.values[self.name], "units", None)
        return float(value) if units is None else float(_steps._in_base(Quantity(float(value), units)).magnitude)


class _Direction(_Work):
    """The steps of one of the two solutions a product is of, a function
    of the time and one direction that starts at its part of the start and
    has 0 on the right of each side's condition: a wall's or a cylinder's,
    written among the product's rows, with its names

    :param whole: the product's steps
    :param i: which of the two directions
    :param call: the function, applied to the time and the place
    :param initial: what it starts at, an expression in the place
    """

    def __init__(self, whole: ProductWork, i: int, call, initial) -> None:
        import sympy

        self.whole, self.number = whole, i
        self.mark = "ab"[i]
        self.rows, self.names, self.sympy_functions, self.numbers = (whole.rows, whole.names, whole.sympy_functions,
                                                                     whole.numbers)
        self.reading, self.registry = whole.reading, whole.registry
        self.call, self.name = call, whole.sympy_functions[call.func]
        self.solution = whole.solution.parts[i]
        self.along, self.across = 0, 1
        solved = whole.values[whole.name]
        self.values = {self.name: SimpleNamespace(variables=(solved.variables[whole.along],
                                                             solved.variables[whole.across[i]]))}
        self.t, self.x = whole.t, whole.space[i]
        self.m, self.a = whole.shapes[i]
        self.alpha, self.source = whole.alpha[i], sympy.Integer(0)
        ends, (self.low, self.high), self.end_indices = whole.sides[i]
        self.ends = [(A, B, sympy.Integer(0)) for A, B, _ in ends]
        self.initial, self.start, self.after = initial, whole.start, whole.after
        self.begin_index = None

    def _unused(self, *candidates, numbered=False):
        if self.number:
            candidates = _SECOND.get(candidates[0], candidates)
        return super()._unused(*candidates, numbered=numbered)

    def _as_written(self, index, *more):
        """The row of a side's condition as the cell has it, and what it
        is for this direction's function; for `index` ``None``, what the
        function starts at"""
        import sympy

        if index is None:
            self._row(self.call.subs(self.t, self.start), self.initial, "its part of the start")
            return
        self.whole._as_written(index, *more)
        i = self.end_indices.index(index)
        (A, B, _), at = self.ends[i], (self.low, self.high)[i]
        slope = sympy.Subs(sympy.Derivative(self.call, self.x), self.x, at)
        here = self.call.subs(self.x, at)
        zero = sympy.Integer(0)
        lhs, rhs = {"value": (here, zero), "slope": (slope, zero), "convection": (B*slope, -A*here)}[
            _kind(self.ends[i])]
        if rhs != 0 and lhs.could_extract_minus_sign() and rhs.could_extract_minus_sign():
            lhs, rhs = -lhs, -rhs
        self._row(lhs, rhs, "for ", self.call)

    def _value(self, t, x) -> float:
        """This direction's solution in numbers at a time and a place in
        base units; it's a ratio, with no units of its own"""
        import numpy as np

        along, across = self.values[self.name].variables
        return float(self.solution.values(np.array([t/_unit(along)]), np.array([x/_unit(across)]), (0, 0))[0, 0])
