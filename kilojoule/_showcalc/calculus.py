"""Unknown functions, and their derivatives (roadmap feature 4, step 5)

An equation can hold an unknown function and its derivatives (D100–D103)::

    t = kj.Variable("min")
    T = Unknown("degC", of=t)
    m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
    T(t_0) == T_0

- ``kj.Variable(units)`` is an independent variable: a quantity whose
  magnitude is a sympy symbol (a :class:`VariableSymbol`, so it's never
  taken for an unknown).
- ``Unknown(units, of=t)`` is an unknown function of it: a
  :class:`FunctionQuantity` whose magnitude is a sympy function applied to
  the variable's symbol, ``T(t)``. The function is made with
  ``Function("T", kilojoule=True)``, which sympy keeps apart from a
  notebook's own ``Function("T")``. Calling it gives its value at a point,
  ``T(0)``, the argument in the variable's units.
- ``kj.d(T)/kj.d(t)`` is its derivative, ``kj.d(T, 2)/kj.d(t)**2`` the
  second; ``kj.at(f, x=a)`` is `f` at a point, for a condition on a
  derivative. They're shown as the ``#=`` lines' ``d`` and ``at`` are
  (D41).

All of it runs in plain Python too (guideline 1): the values are pint
quantities with sympy magnitudes, as ``Unknown(...)``'s are.
"""

import itertools
import numbers

from . import unknowns as _unknowns

_COUNT = itertools.count(1)
_CLASSES = None


def _classes():
    """``(VariableSymbol, VariableDummy)``, made when first needed, so
    sympy loads only when there's a variable"""
    global _CLASSES
    if _CLASSES is None:
        import sympy

        class VariableSymbol(sympy.Symbol):
            """An independent variable named after its variable"""

        class VariableDummy(sympy.Dummy):
            """``kj.Variable(...)`` before it's assigned to a name"""

        _CLASSES = (VariableSymbol, VariableDummy)
    return _CLASSES


# ---------------------------------------------------------------- variables


def Variable(units=None, *, name=None):
    """An independent variable, in `units`: what an unknown function is a
    function of (``Unknown(units, of=t)``), and what a derivative is taken
    with respect to (``kj.d(T)/kj.d(t)``)

    It isn't an unknown: nothing solves for it. In plain Python it's a
    pint quantity whose magnitude is a sympy symbol.

    :param units: its units, e.g. ``"min"`` or ``"m"``; ``None`` for none
    :param name: the symbol's name; in ``%%showcalc`` it is the name the
        variable is assigned to (Default value = None)
    """
    symbol_class, dummy_class = _classes()
    symbol = symbol_class(name) if name else dummy_class("variable")
    return _unknowns._with_units(symbol, units)


def is_variable(value) -> bool:
    """Whether `value` is an independent variable, ``kj.Variable(...)``"""
    if _CLASSES is None:
        return False
    return isinstance(_unknowns._magnitude(value), _CLASSES)


def _is_unnamed_variable(value) -> bool:
    return _CLASSES is not None and isinstance(_unknowns._magnitude(value), _CLASSES[1])


def named_variable(name, value):
    """Variable `value`, named `name`: what ``t = kj.Variable("min")``
    stores in a ``%%showcalc`` cell"""
    if not _is_unnamed_variable(value):
        return value
    return _unknowns._with_units(_classes()[0](name), getattr(value, "units", None))


def _variable_parts(variable, what="of="):
    """``(symbol, units)`` of independent variable `variable`

    :raises TypeError: if it isn't one
    """
    if not is_variable(variable):
        raise TypeError(f"{what} takes an independent variable, made with kj.Variable(...), as in "
                        f"t = kj.Variable('min'); not {variable!r}")
    return _unknowns._magnitude(variable), getattr(variable, "units", None)


# ---------------------------------------------------------------- functions


def _function_quantity():
    """The :class:`FunctionQuantity` class, made on first use (it
    subclasses kiloJoule's Quantity)"""
    global FunctionQuantity
    if FunctionQuantity is None:
        from ..units import Quantity

        class _FunctionQuantity(Quantity):
            """An unknown function, ``T(t)``: a quantity whose magnitude is
            the function applied to its variable. Calling it gives its
            value at a point: ``T(t_0)``."""

            def __call__(self, at):
                return call(self, at)

        _FunctionQuantity.__name__ = _FunctionQuantity.__qualname__ = "FunctionQuantity"
        FunctionQuantity = _FunctionQuantity
    return FunctionQuantity


FunctionQuantity = None


def unknown_function(units, name, of, declaration=None):
    """``Unknown(units, of=t)``: an unknown function of variable `of`"""
    symbol, _ = _variable_parts(of)
    function = _function(name or f"unknown{next(_COUNT)}", of, declaration)
    function.kilojoule_dummy = not name
    return _quantity(function(symbol), units)


def _function(name, of, declaration=None):
    """sympy's function `name`, as kiloJoule's unknown function of `of`:
    ``Function(name, kilojoule=True)``, which sympy keeps apart from a
    notebook's own ``Function(name)``. sympy keeps one per name, so it
    takes the latest declaration, as a named unknown's symbol does."""
    import sympy

    function = sympy.Function(name, kilojoule=True)
    function.kilojoule_of = of
    function.kilojoule_declaration = declaration
    function.kilojoule_dummy = False
    return function


def _quantity(magnitude, units, display=None):
    """`magnitude` as a :class:`FunctionQuantity` in `units`"""
    from ..units import ABSOLUTE_UNITS, mark_temperature

    if units is None:
        return magnitude
    units = str(units)
    if units in ABSOLUTE_UNITS:
        display, units = units, ABSOLUTE_UNITS[units]
    return mark_temperature(_function_quantity()(magnitude, units), display)


def applied(value):
    """The unknown function `value` is, applied to its variable (sympy's
    ``T(t)``), or ``None`` if it isn't one itself"""
    from sympy.core.function import AppliedUndef

    magnitude = _unknowns._magnitude(value)
    if isinstance(magnitude, AppliedUndef) and getattr(magnitude.func, "kilojoule", None) is True:
        of = getattr(magnitude.func, "kilojoule_of", None)
        if of is not None and magnitude.args == (_unknowns._magnitude(of),):
            return magnitude
    return None


def is_function(value) -> bool:
    """Whether `value` is an unknown function itself, ``Unknown(..., of=t)``"""
    # (none exists until the first is made)
    return FunctionQuantity is not None and applied(value) is not None


def is_unnamed_function(value) -> bool:
    """Whether `value` is ``Unknown(..., of=t)`` before it's assigned to a name"""
    magnitude = applied(value)
    return magnitude is not None and getattr(magnitude.func, "kilojoule_dummy", False)


def named_function(name, value):
    """Unknown function `value`, named `name`: what ``T = Unknown("degC",
    of=t)`` makes in a ``%%showcalc`` cell"""
    from ..units import display_units

    magnitude = applied(value)
    old = magnitude.func
    function = _function(name, old.kilojoule_of, old.kilojoule_declaration)
    return _quantity(function(*magnitude.args), getattr(value, "units", None), display_units(value))


def function_declaration(value):
    """The :class:`~.unknowns.Declaration` an unknown function was made
    with, if any"""
    magnitude = applied(value)
    return getattr(magnitude.func, "kilojoule_declaration", None) if magnitude is not None else None


def function_variable(value):
    """The independent variable unknown function `value` is a function of"""
    return applied(value).func.kilojoule_of


def call(function, at):
    """``T(at)``: unknown function `function`'s value at the point `at`,
    a quantity in its variable's units (or one that converts)

    :raises TypeError: if `function` isn't an unknown function itself
        (``(2*T)(t_0)``), or `at` isn't a value of its variable
    """
    from ..units import display_units

    magnitude = applied(function)
    if magnitude is None:
        raise TypeError("only an unknown function itself can be called, as T(t_0); not an expression of one")
    variable = magnitude.func.kilojoule_of
    point = argument(at, variable, f"{magnitude.func.__name__}(...)")
    value = magnitude.func(point)
    units = getattr(function, "units", None)
    if units is None:
        return value
    return _unknowns._with_units(value, units, display_units(function))


def argument(at, variable, what):
    """`at`, a value of `variable`, as the number (or expression) in the
    variable's units that a function of it takes"""
    from pint import DimensionalityError

    from ..units import Quantity

    units = getattr(variable, "units", None)
    if isinstance(at, Quantity):
        try:
            return at.to(units if units is not None else "").magnitude
        except DimensionalityError:
            raise TypeError(f"{what} takes a value of {_name(variable)}, in "
                            f"{units:~P}; not one in {at.units:~P}") from None
    if units is not None and not (isinstance(at, numbers.Number) and at == 0):
        raise TypeError(f"{what} takes a value of {_name(variable)}, with its units ({units:~P}): "
                        f"Quantity(...) or a name that holds one; not {at!r}")
    return at


def _name(variable) -> str:
    return str(_unknowns._magnitude(variable))


# ---------------------------------------------------------------- derivatives


class Differential:
    """``kj.d(x)`` or ``kj.d(x, n)``: a differential, divided by another to
    give a derivative, ``kj.d(T)/kj.d(t)``. Python works out
    ``m*c_p*kj.d(T)/kj.d(t)`` from the left, so a differential times a
    value is one with that coefficient."""

    __slots__ = ("of", "order", "coefficient")

    def __init__(self, of, order=1, coefficient=None):
        self.of = of
        self.order = order
        self.coefficient = coefficient

    def __truediv__(self, other):
        if isinstance(other, Differential):
            if other.coefficient is not None:
                raise TypeError(_DIFFERENTIAL)
            other = _Power(other, 1)
        if isinstance(other, _Power):
            found = derivative(self.of, other.differential.of, self.order, other.power)
            return found if self.coefficient is None else self.coefficient * found
        if _is_value(other):
            return Differential(self.of, self.order, self._times(1 / other))
        raise TypeError(_DIFFERENTIAL)

    def __mul__(self, other):
        if not _is_value(other):
            raise TypeError(_DIFFERENTIAL)
        return Differential(self.of, self.order, self._times(other))

    def __rmul__(self, other):
        if not _is_value(other):
            raise TypeError(_DIFFERENTIAL)
        return Differential(self.of, self.order, other if self.coefficient is None else other * self.coefficient)

    def __neg__(self):
        return Differential(self.of, self.order, self._times(-1))

    def _times(self, value):
        return value if self.coefficient is None else self.coefficient * value

    def __pow__(self, power):
        if self.coefficient is not None or not isinstance(power, int) or isinstance(power, bool) or power < 1:
            raise TypeError("a differential's power is a whole number, as in kj.d(x)**2")
        return _Power(self, power)

    def __repr__(self):
        text = f"kj.d({self.of!r}" + (f", {self.order})" if self.order != 1 else ")")
        return text if self.coefficient is None else f"{self.coefficient!r}*{text}"

    def _refuse(self, *_):
        raise TypeError(_DIFFERENTIAL)

    __add__ = __radd__ = __sub__ = __rsub__ = __rtruediv__ = __pos__ = __float__ = _refuse


def _is_value(other) -> bool:
    """Whether `other` can be a differential's coefficient: a number or a
    quantity, not another differential"""
    return not isinstance(other, (Differential, _Power, str))


class _Power:
    """``kj.d(x)**n``, a derivative's denominator"""

    __slots__ = ("differential", "power")

    def __init__(self, differential, power):
        self.differential = differential
        self.power = power


def _register_with_pint():
    """pint leaves ``quantity * kj.d(T)`` to the differential, as it does
    an xarray: an upcast type"""
    from pint.compat import upcast_type_map

    upcast_type_map[f"{__name__}.Differential"] = Differential
    upcast_type_map[f"{__name__}._Power"] = _Power


_DIFFERENTIAL = ("a differential is divided by another to make a derivative: kj.d(T)/kj.d(t), "
                 "or kj.d(T, 2)/kj.d(t)**2")


def d(x, n=1):
    """The differential of `x`, or its `n`\\ th: ``kj.d(T)/kj.d(t)`` is
    the derivative dT/dt, ``kj.d(T, 2)/kj.d(t)**2`` the second (D100)

    Shown as the ``#=`` lines' ``d`` is, with an upright d
    (``display.differential``).
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise TypeError(f"kj.d(x, n) takes a whole number n of 1 or more; not {n!r}")
    _register_with_pint()
    return Differential(x, n)


def derivative(of, variable, order=1, power=1):
    """The `order`\\ th derivative of `of` with respect to `variable`"""
    import sympy

    symbol, units = _variable_parts(variable, "a derivative's kj.d(...) below the line")
    if power != order:
        raise TypeError(f"kj.d(..., {order}) is divided by kj.d(...)**{power}: the orders differ, "
                        f"as in kj.d(T, 2)/kj.d(t)**2")
    if isinstance(of, SolvedFunction):
        if of.symbol != symbol:
            raise TypeError(f"{of.name} is a function of {of.symbol}, not {symbol}")
        return of.derivative(order)
    magnitude = _unknowns._magnitude(of)
    result = sympy.Derivative(magnitude, (symbol, order))
    if not _unknowns.is_unknown(magnitude):
        result = result.doit()
    of_units = getattr(of, "units", None)
    if of_units is None and units is None:
        return result
    from ..units import Quantity

    if of_units is None:
        return Quantity(result, 1 / units**order)
    return Quantity(result, of_units / units**order if units is not None else of_units)


def at(f, *args, **point):
    """`f` at one point of its variable: ``kj.at(kj.d(T)/kj.d(x), x=L)``,
    for a condition on a derivative (D102)

    Shown as the ``#=`` lines' ``at`` is, ``f`` with a bar and ``x = L``
    under it. The keyword is the variable's name, which the caller's
    namespace holds.
    """
    from ..common import get_caller_namespace

    if args or len(point) != 1:
        raise TypeError("in code, kj.at(f, x=a) gives f at one point: one keyword, the variable's name")
    (name, value), = point.items()
    variable = get_caller_namespace().get(name)
    symbol, _ = _variable_parts(variable, f"kj.at(..., {name}=...)'s {name}")
    if isinstance(f, SolvedFunction):
        if f.symbol != symbol:
            raise TypeError(f"{f.name} is a function of {f.symbol}, not {symbol}")
        return f(value)
    magnitude = _unknowns._magnitude(f)
    result = magnitude.subs(symbol, argument(value, variable, f"kj.at(..., {name}=...)"))
    units = getattr(f, "units", None)
    if units is None:
        return result
    from ..units import display_units

    return _unknowns._with_units(result, units, display_units(f))


# ---------------------------------------------------------------- solved functions


def is_kilojoule(value) -> bool:
    """Whether `value` is the kilojoule module, under any name (``kj``)"""
    import kilojoule

    return value is kilojoule


def is_callable(value) -> bool:
    """Whether `value` is an unknown function or one the solver solved:
    ``T(t_0)`` is its value at a point"""
    return isinstance(value, SolvedFunction) or is_function(value)


class SolvedFunction:
    """An unknown function the solver solved (D94, D103): called with a
    value of its variable, ``T(t_2)``, or an array of them, ``T(times)``,
    it gives its value there, in its units.

    A symbolic solution keeps its closed form, `expression`, a sympy
    expression in the variable's symbol: the variable's magnitude in its
    units in, the function's in its units out. A numeric one is
    integrated from its initial point as far as it's evaluated, and kept
    (:class:`_Integrated`).
    """

    def __init__(self, name, variable, units, display=None, *, expression=None, integrated=None, order=0):
        self.name = name
        self.variable = variable
        """the independent variable, ``kj.Variable(...)``"""
        self.symbol = _unknowns._magnitude(variable)
        self.units = units
        self.display = display
        self.expression = expression
        self.integrated = integrated
        self.order = order
        """the derivative of the solution it is (numeric)"""
        self._lambda = None

    @property
    def symbolic(self) -> bool:
        return self.expression is not None

    def __call__(self, at):
        import sympy

        point = argument(at, self.variable, f"{self.name}(...)")
        if isinstance(point, sympy.Basic) and not point.is_number:
            if self.expression is None:
                raise TypeError(f"{self.name} was solved numerically: {self.name}(...) takes a value, "
                                f"not an unknown")
            return self._quantity(self.expression.subs(self.symbol, point))
        return self._quantity(self._numbers(point))

    def _numbers(self, point):
        import numpy as np

        x = np.asarray(point, dtype=float)
        if self.expression is not None:
            if self._lambda is None:
                import sympy

                self._lambda = sympy.lambdify(self.symbol, self.expression, "numpy")
            values = np.broadcast_to(np.asarray(self._lambda(x), dtype=float), x.shape)
        else:
            values = self.integrated.value(x, self.order)
        return float(values) if values.ndim == 0 else np.array(values)

    def _quantity(self, value):
        if self.units is None:
            return value
        from ..units import Quantity, mark_temperature

        return mark_temperature(Quantity(value, self.units), self.display)

    def derivative(self, order=1):
        """Its `order`\\ th derivative, a solved function too"""
        units = self.units
        variable_units = getattr(self.variable, "units", None)
        if variable_units is not None:
            from ..units import Quantity

            units = (Quantity(1, units) / Quantity(1, variable_units) ** order).units if units is not None \
                else (1 / Quantity(1, variable_units) ** order).units
        name = f"d{self.name}/d{self.symbol}"
        if self.expression is not None:
            import sympy

            return SolvedFunction(name, self.variable, units,
                                  expression=sympy.diff(self.expression, self.symbol, order))
        if self.order + order > self.integrated.n:
            raise TypeError(f"{self.name}'s derivative of order {self.order + order} isn't kept: its "
                            f"differential equation is of order {self.integrated.n}")
        return SolvedFunction(name, self.variable, units, integrated=self.integrated, order=self.order + order)

    def describe_latex(self, significant_figures=5) -> str:
        """Its right side in the report: the closed form, in the units it's
        shown in, or how it was solved"""
        import sympy

        from ..display import name_to_latex
        from ..units import Quantity

        variable = name_to_latex(str(self.symbol))
        variable_units = getattr(self.variable, "units", None)
        if self.expression is None:
            start = self.integrated.x0
            point = f"{start:.{significant_figures}g}"
            if variable_units is not None:
                point += f"\\ {Quantity(1, variable_units).units:~L}"
            return f"\\text{{solved numerically, from }} {variable} = {point}"
        expression, units = self.expression, self.units
        if units is not None and self.display:
            try:
                expression = Quantity(expression, units).to(self.display).magnitude
                units = Quantity(1, self.display).units
            except Exception:
                pass
        expression = sympy.sympify(expression)
        rounded = expression.xreplace({f: sympy.Float(f, significant_figures) for f in expression.atoms(sympy.Float)})
        text = sympy.latex(rounded, symbol_names={self.symbol: variable})
        unit_text = f"{units:~L}" if units is not None else ""
        if unit_text:
            if isinstance(rounded, sympy.Add):
                text = f"\\left( {text} \\right)"
            text += f"\\ {unit_text}"
        if variable_units is not None and self.symbol in rounded.free_symbols:
            text += f"\\quad \\left( {variable}\\ \\text{{in}}\\ {Quantity(1, variable_units).units:~L} \\right)"
        return text

    def __repr__(self):
        if self.expression is not None:
            units = f" {self.units:~P}" if self.units is not None else ""
            return f"{self.name}({self.symbol}) = {self.expression}{units}"
        return f"<{self.name}({self.symbol}), solved numerically>"

    def _refuse(self, *_):
        raise TypeError(f"{self.name} is a solved function: call it at a point, as {self.name}(...)")

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _refuse
    __truediv__ = __rtruediv__ = __pow__ = __neg__ = __float__ = _refuse


class _Integrated:
    """A numeric solution of an initial-value problem: integrated from its
    initial point as far as it's evaluated, either way, and kept (D103)

    :param rhs: ``rhs(x, y)``, the derivative of the state ``y = [F, F',
        ..., F^(n-1)]``
    """

    def __init__(self, rhs, x0, y0, n):
        import numpy as np

        self.rhs = rhs
        self.x0 = float(x0)
        self.y0 = np.array(y0, dtype=float)
        self.n = n
        self.pieces = {1: [], -1: []}
        """each way, ``(start, end, dense solution)``, away from `x0`"""
        self.edges = {1: (self.x0, self.y0), -1: (self.x0, self.y0)}
        self.atol = 1e-12 * max(1.0, float(np.max(np.abs(self.y0))) if n else 1.0)

    def _cover(self, low, high):
        from scipy.integrate import solve_ivp

        for way, target in ((1, high), (-1, low)):
            edge, y = self.edges[way]
            if (target - edge) * way <= 0:
                continue
            # a little past it, so a search nearby doesn't integrate again each step
            reach = target + way * 0.25 * abs(target - self.x0)
            result = solve_ivp(self.rhs, (edge, reach), y, method="LSODA", dense_output=True, rtol=1e-10,
                               atol=self.atol)
            end = float(result.t[-1])
            if result.t.size > 1:
                self.pieces[way].append((edge, end, result.sol))
                self.edges[way] = (end, result.y[:, -1])
            if (target - end) * way > 0:
                raise ValueError(f"the differential equation couldn't be integrated past {end:g} "
                                 f"({result.message})")

    def value(self, x, k=0):
        """The `k`\\ th derivative of the solution at `x`, an array"""
        import numpy as np

        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError("a solved function is evaluated at finite values of its variable")
        flat = x.reshape(-1)
        if flat.size:
            self._cover(min(flat.min(), self.x0), max(flat.max(), self.x0))
        out = np.full(flat.shape, np.nan)
        states = np.full((self.n, flat.size), np.nan)
        at_start = flat == self.x0
        states[:, at_start] = self.y0[:, None]
        for way in (1, -1):
            for start, end, solution in self.pieces[way]:
                low, high = min(start, end), max(start, end)
                mask = (flat >= low) & (flat <= high) & ~at_start & np.isnan(states[0])
                if mask.any():
                    states[:, mask] = solution(flat[mask]).reshape(self.n, -1)
        if k < self.n:
            out = states[k]
        else:
            out = np.array([self.rhs(xi, states[:, i])[-1] for i, xi in enumerate(flat)])
        return out.reshape(x.shape)
