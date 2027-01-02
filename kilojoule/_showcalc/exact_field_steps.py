"""How a steady field's exact solution is reached, written with the
notebook's names

For a rectangle or a solid cylinder, by separating the variables::

    theta(x, y) = T - T_1                             (measured from T_1)
    d²theta/dx² + d²theta/dy² = 0                     (substituting)
    theta(x, y) = X(x) Y(y)                           (separating the variables)
    -1/X d²X/dx² = 1/Y d²Y/dy² = lambda²              (one side has only x, the other only y)
    X(x) = C_1 cos(lambda x) + C_2 sin(lambda x)
    ...                                               (the condition at each end of x)
    lambda_n = n pi/L,  n = 1, 2, ...
    Y(y) = C_3 cosh(lambda y) + C_4 sinh(lambda y)
    ...                                               (the condition at the end of y that has 0 on its right)
    T(x, y) = T_1 + sum of C_n sin(lambda_n x) sinh(lambda_n y)
    C_n = ...                                         (from the condition at the other end)

:mod:`.exact_field` has the solution in numbers and :class:`.exact_steps._Work`
what these steps share with those of a solution that changes with time.
"""

from __future__ import annotations

import math

from . import exact as _exact
from . import exact_field as _exact_field
from . import field as _field
from . import pde as _pde
from . import steps as _steps
from .conditions import Tex
from .exact_steps import _expression, _in_front, _kind, _outflow, _parted, _plus, _times, _unit, _Work
from .steps import NotWritten, Pieces

__all__ = ["FieldWork"]

#: how many of a sum's terms are put in to compare it with the solution, at most
_COMPARED = 2000


class FieldWork(_Work):
    """The steps of a steady field's solution, as they're worked out. The
    parameters are :class:`.exact_steps._Work`'s."""

    def _take_apart(self, equation, conditions, symbols):
        import sympy

        self.parts = parts = _field.taken_apart(self.call, equation, self.forms, "", conditions, symbols)
        self.m, self.a, self.source = _exact_field.shape(parts, self.across)
        self.x, self.y = (parts.variables[i] for i in (self.across, self.along))
        read = []
        for variable in (self.across, self.along):
            pair = self._in_order(parts.sides[variable], variable)
            read.append(([tuple(sympy.simplify(part) for part in _exact_field.end(parts, condition, variable))
                          for condition in pair], [condition.place[variable] for condition in pair],
                         [int(condition.where) for condition in pair]))
        #: ``(A, B, C)`` at each end of x, and of y, the lower one first; where each is, and its condition's number
        (self.ends, (self.low, self.high), self.end_indices), (self.y_ends, self.y_at, self.y_indices) = read
        self.placed = (self.end_indices, self.across), (self.y_indices, self.along)

    def _diffusivity(self):
        return self.a

    def _solve(self):
        import sympy

        x, y, a, call = self.x, self.y, self.a, self.call
        if not any(A != 0 for A, _, _ in self.ends):
            raise NotWritten("both ends of the variable whose functions make the series give the slope")
        self.keeps = False
        self.hollow = isinstance(self.solution.series, _exact.Hollow)
        steady, _ = self._steady_part()
        length = sympy.simplify(self.high - self.low)
        u, shown = call, steady
        if steady != 0:
            if steady.has(x):
                shown = self._function(self._unused(f"{self.name}_p", f"{self.name}_part"), x)
                note = "meets the equation, and the conditions at both ends of ", x
                if self.hollow:
                    self._steady_rows(shown, *note)
                else:
                    self._row(shown, self._written(steady, sympy.diff(steady, x, 2)/2), *note)
        live = [i for i in (0, 1) if self._left(i, steady) != 0]
        if not live:
            self._compare_field(steady, [], None)
            self._row(call, shown, "meets the other two conditions too")
            return
        if steady != 0:
            u = self._function(self._unused("theta", "phi", "psi", "vartheta"), *call.args)
            self._row(u, call - shown, *(("what's left",) if steady.has(x) else ("measured from ", steady)))
            self._row(_plus(self._spread(u, a), sympy.Derivative(u, (y, 2))), sympy.Integer(0), "substituting")

        letter = self._letters()
        X = self._function(self._unused(str(x).upper()[:1], "X", "F", "Phi"), x)
        Y = self._function(self._unused(str(y).upper()[:1], "Y", "G", "Psi"), y)
        self._row(u, _times(X, Y), "separating the variables")
        self._row(self._spread(X, -1/X), Pieces((_times(1/(a*Y), sympy.Derivative(Y, (y, 2))), Tex("="), self.lam**2)),
                  "one side has only ", x, " and the other only ", y, ": both are constant", bare=True)
        shape, X_n = self._shape(X, u, length)
        rises = self._rises(Y, u, live, letter)

        # their sum, which the condition at each other end gives the coefficients of
        lam, lam_n = self.lam, self.lam_n
        rises = {i: rise.subs(lam, lam_n) for i, rise in rises.items()}
        letters = [letter] if len(live) == 1 else [letter, self._unused("D", "B", "E", "K", numbered=True)]
        coefficients = [self._symbol(f"{name}_{self.names[self.n]}", "C", real=True) for name in letters]
        parts = [_times(C, rises[i]) for C, i in zip(coefficients, live)]
        whole = _plus(shown, self._summed(coefficients[0], X_n, rises[live[0]]) if len(live) == 1 else
                      self._summed(_plus(*parts), X_n))
        if len(live) == 2 and not self._fits(whole):  # two sums can be on two lines
            whole = _plus(shown, *(self._summed(C, X_n, rises[i]) for C, i in zip(coefficients, live)))
        self._row(call, whole, "the sum of all these solutions")
        sums = []
        for C, i in zip(coefficients, live):
            sums.append(self._coefficient_rows(C, i, u, shown, steady, shape, X_n, rises[i], length))
        self._compare_field(steady, sums, shape)
        if any(factors is None for _, factors, _, _ in sums):
            return
        put_in = []
        for _, factors, ratio, single in sums:
            if single is not None:
                put_in.append(_times(*factors, single, ratio))
            elif factors != (0,):
                front, inside = self._front(factors)
                put_in.append(_times(*front, self._summed(*inside, X_n, ratio)))
        self._row(call, _plus(shown, *put_in), "putting the coefficients in" if len(live) > 1 else
                  "putting the coefficient in")

    # -- along y

    def _left(self, i, steady):
        """What the condition at end `i` of y makes the function that's
        left, `steady` taken off, or for a condition with its slope, the
        slope toward that end plus ``h/k`` times it: 0 for nothing"""
        import sympy

        A, B, C = self.y_ends[i]
        if self.y_at[i].is_infinite:
            return sympy.Integer(0)
        left = C/A - steady if B == 0 else (C - A*steady)/((1 if i else -1)*B)
        return sympy.simplify(left)

    def _outflow_y(self, i):
        return _outflow(self.y_ends[i], 1 if i else -1)

    def _rises(self, Y, u, live, letter):
        """The rows for the function `Y` of y that a solution has: for each
        end in `live`, the part that the condition at the other end leaves,
        an expression in y and lambda"""
        import sympy

        y, k = self.y, self.lam*sympy.sqrt(self.a)
        low, high = self.y_at
        three, four = (sympy.Symbol(f"C{i}") for i in (3, 4))
        self.names.update({three: f"{letter}_3", four: f"{letter}_4"})
        zero, from_y = sympy.Integer(0), ("from the solution in ", y)
        other = 1 - live[0]
        if len(live) == 1 and self.y_at[other].is_infinite:
            depth = y - low if other else high - y
            self._row(Y, three*sympy.exp(k*depth) + four*sympy.exp(-k*depth), "solution in ", y)
            self._homogeneous(self.y_indices[other], u, y, self.y_at[other], self.y_ends[other])
            self._row(three, zero, sympy.exp(k*depth), " grows without limit")
            return {live[0]: sympy.exp(-k*depth)}

        def rise(i):
            """The part that meets the condition at end `i`, with 0 on its right"""
            depth, H = (high - y if i else y - low), self._outflow_y(i)
            cosh, sinh = sympy.cosh(k*depth), sympy.sinh(k*depth)
            return {"value": sinh, "slope": cosh, "convection": cosh + H/k*sinh}[_kind(self.y_ends[i])]

        if len(live) == 2:
            self._row(Y, _plus(_times(three, rise(1)), _times(four, rise(0))), "solution in ", y,
                      ", written so that each part is 0 in the condition at one end")
            return {0: rise(1), 1: rise(0)}
        depth = high - y if other else y - low
        self._row(Y, three*sympy.cosh(k*depth) + four*sympy.sinh(k*depth), "solution in ", y)
        self._homogeneous(self.y_indices[other], u, y, self.y_at[other], self.y_ends[other])
        kind = _kind(self.y_ends[other])
        if kind == "value":
            self._row(three, zero, *from_y)
        elif kind == "slope":
            self._row(four, zero, *from_y)
        else:
            self._row(four, self._outflow_y(other)*three/k, *from_y)
        return {live[0]: rise(other)}

    def _coefficient_rows(self, C, i, u, shown, steady, shape, X_n, rise, length):
        """The rows that give the coefficient `C` of the terms with `rise`,
        from the condition at end `i` of y

        :param X_n: the function of x, as it's written; `shape` in full
        :returns: ``(what the sum there is, the coefficient's factors
            without what `rise` is there, rise over that, None)``; for a
            condition that is one term alone, its factors, and that term in
            place of the last. The factors are ``None`` if the
            coefficient's integral isn't worked out.
        """
        import sympy

        x, y, m, at = self.x, self.y, self.m, self.y_at[i]
        side = 1 if i else -1
        A, B, given = self.y_ends[i]
        H, kind = self._outflow_y(i), _kind(self.y_ends[i])
        self._as_written(self.y_indices[i])
        size = rise.subs(y, at) if kind == "value" else (side*sympy.diff(rise, y) + H*rise).subs(y, at)
        size = sympy.simplify(size) if kind == "convection" else size
        begin = left = self._left(i, steady)
        if shown.has(x):  # in terms of the part taken off, by its name
            left = given/A - shown if kind == "value" else sympy.factor_terms(side*given/B - H*shown)
        else:
            left = min((form(begin) for form in (lambda f: _steps._tidy(f, x), sympy.factor)),
                       key=lambda f: len(sympy.latex(f)))
            if left.has(x):
                left = sympy.Mul(*_parted(left, (x, self.low, self.high)))
        if kind == "convection":
            slope = sympy.Subs(sympy.Derivative(u, y), y, at)
            self._row(_plus(_times(side, slope), _times(H, u.subs(y, at))), left, "for ", u)
        self._row(self._summed(C, size, X_n), left,
                  "from the slope of the sum at " if kind == "slope" else "from the sum at ", (y, at))
        ratio = _ratio(rise, size)
        single = self._single(begin, shape, length)
        if single is not None:
            number, factor, term = single
            ratio = ratio.subs(self.lam_n, term)
            self._row(self.n, sympy.Integer(number), "that term alone is the condition")
            return begin, (factor,), ratio, shape.subs(self.lam_n, term)
        weight = x**m
        area = (x, self.low, self.high)
        factors = self._coefficient(begin, length)
        self._row(C, _in_front(left, weight*X_n, area)/(size*sympy.Integral(weight*X_n**2, area)),
                  "multiplied by ", weight*X_n, " and integrated, every other term is 0",
                  chain=[] if factors is None else [_times(*factors, 1/size)] if factors != (0,) else [factors[0]])
        return begin, factors, ratio, None

    def _single(self, begin, shape, length):
        """``(n, factor, lambda)`` if `begin` is one term's shape times a
        factor, as ``T_m sin(pi x/L)`` is; else ``None``"""
        import sympy

        explicit = self.met[-1]
        if explicit is None or begin.is_polynomial(self.x):
            return None
        for number in range(1, 7):
            term = explicit.subs({self.width: length, self.n: number})
            factor = sympy.simplify(begin/shape.subs(self.lam_n, term))
            if not factor.has(self.x):
                return number, _steps._tidy(factor), term
        return None

    # -- compared with the solution

    def _compare_field(self, steady, sums, shape):
        """Raise :class:`.steps.NotWritten` unless `steady` and the `sums`,
        as :meth:`_coefficient_rows` gives them, are the solver's solution"""
        import numpy as np
        import sympy

        x, y, lam, n = self.x, self.y, self.lam_n if sums else self.x, self.n if sums else self.y
        arguments = tuple(dict.fromkeys((x, y, lam, n)))

        def number(expression, of=arguments):
            return _pde._number(of, sympy.sympify(expression).subs(self.numbers))

        low, high, bottom, top = (float(sympy.sympify(at).subs(self.numbers)) for at in
                                  (self.low, self.high, *self.y_at))
        across = low + (high - low)*np.array([0.07, 0.4, 0.93])
        length = (high - low)/math.sqrt(float(sympy.sympify(self.a).subs(self.numbers)))
        near = min(length, top - bottom)
        adding = [at for at, left in ((bottom, self._left(0, steady)), (top, self._left(1, steady))) if left != 0]
        ends = adding or [bottom if math.isfinite(bottom) else top]
        along = [end + part*near*(1 if end == bottom else -1) for end in ends for part in (0.15, 0.4)]
        base = number(steady, (x,))
        total = {(place, at): float(base(at)) for place in along for at in across}
        if sums:
            count = min(math.ceil(18*length/(math.pi*0.15*near)) + 2, _COMPARED)
            z = self.solution.terms(count)[0]/_unit(self.values[self.name].variables[self.across])
            order = np.arange(1, z.size + 1, dtype=float)
            X = number(shape, (x, lam))
        for begin, factors, ratio, single in sums:
            if single is not None:
                term = number(_expression(_times(*factors, single)), (x,))
                rising = _each(ratio.subs(self.numbers), (y,))
                for place, at in total:
                    total[place, at] += float(term(at))*float(rising(np.array([place]))[0])
                continue
            if factors is None:
                nodes, weights = np.polynomial.legendre.leggauss(8)
                edges = np.linspace(low, high, 4*z.size + 65)
                half = np.diff(edges)/2
                at = ((edges[:-1] + half)[:, None] + half[:, None]*nodes).ravel()
                weights = (half[:, None]*weights).ravel()*at**self.m
                f = np.broadcast_to(number(begin, (x,))(at), at.shape)
                sizes = np.array([weights @ (f*shapes)/(weights @ shapes**2) for shapes in (X(at, zi) for zi in z)])
            else:
                sizes = np.broadcast_to(number(_expression(_times(*factors)), (lam, n))(z, order), z.shape)
            rising = _each(ratio.subs(self.numbers), (y, lam))
            for place in along:
                rises = rising(np.full(z.size, place), z)
                for at in across:
                    total[place, at] += float(np.sum(sizes*X(at, z)*rises))
        self._compare(lambda place, at: total[place, at], along, across)


def _ratio(rise, size):
    """`rise` over what it is at the end, as one fraction"""
    import sympy

    return rise/size if not isinstance(rise, sympy.exp) else sympy.powsimp(rise/size)


def _each(expression, arguments):
    """`expression` as a function of arrays of its `arguments`, right where
    a ``sinh`` in it is too large for a float and the whole isn't"""
    import mpmath
    import numpy as np
    import sympy

    quick, slow = _pde._number(arguments, expression), sympy.lambdify(arguments, expression, "mpmath")

    def evaluate(*values):
        with np.errstate(all="ignore"):
            found = np.array(np.broadcast_to(quick(*values), values[0].shape), dtype=float)
        for i in np.flatnonzero(~np.isfinite(found)):
            found[i] = float(slow(*(mpmath.mpf(float(v[i])) for v in values)))
        return found

    return evaluate
