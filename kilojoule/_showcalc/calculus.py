"""Unknown functions, and their derivatives

An equation can hold an unknown function and its derivatives::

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
  derivative. They're shown as the ``#=`` lines' ``d`` and ``at`` are.

All of it runs in plain Python too: the values are pint
quantities with sympy magnitudes, as ``Unknown(...)``'s are.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import math
import numbers
import operator
import sys
from typing import TYPE_CHECKING, Any
from collections.abc import Callable, Iterator

from .. import _complex, _uncertainty as _package
from .._uncertainty import _core as _uncertainty, _digits, _symbolic
from ..references import _sources
from . import unknowns as _unknowns

if TYPE_CHECKING:
    from ..units import Quantity
    import ast
    import numpy as np
    import pint
    import sympy
    import types
    from .._tensors._index import Indexed
    from .pde import Solution

_COUNT = itertools.count(1)
#: inside :func:`uncertain_places`, the list they're put in
_places = contextvars.ContextVar("kilojoule_uncertain_places", default=None)
_CLASSES = None
#: an unnamed variable's ``dummy_index`` -> the number it prints with
_PRINTED = {}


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

            def _sympystr(self, printer):
                from .. import display

                if display._in_calculations.get():
                    return f"_{self.name}"  # a %%kilojoule cell names its variables, and shows the rest as sympy does
                # numbered in the order they're first printed, so that two in one expression can be told apart
                return f"_{self.name}{_PRINTED.setdefault(self.dummy_index, len(_PRINTED) + 1)}"

        _CLASSES = (VariableSymbol, VariableDummy)
    return _CLASSES


# ---------------------------------------------------------------- variables


def Variable(units: str | pint.Unit | None = None, *, name: str | None = None,
             complex: bool = False) -> Quantity | sympy.Symbol:
    """Declare an independent variable, such as time or position::

        t = kj.Variable("s")
        T = Unknown("degC", of=t)

    It's what an unknown function is a function of, and what a derivative
    is taken with respect to: ``kj.d(T)/kj.d(t)``. Nothing solves for it.
    In a ``%%kilojoule`` cell ``t``, ``x``, ``y``, ``z`` and ``r`` need no
    declaration where they're used as one; declare them for other units.

    :param units: its units, such as ``"min"`` or ``"m"`` (default: none)
    :param name: the symbol's name (default, in a ``%%kilojoule`` cell:
        the name it's assigned to; elsewhere it prints as ``_variable1``,
        ``_variable2`` and so on)
    :param complex: whether its values are complex numbers, as the
        position ``z = x + 1j*y`` in a potential flow is. The real part of
        a function of one is worked out as for a complex number
    :returns: the variable, to calculate with
    """
    symbol_class, dummy_class = _classes()
    assumptions = _complex.assumptions(complex)
    symbol = symbol_class(name, **assumptions) if name else dummy_class("variable", **assumptions)
    return _unknowns._with_units(symbol, units)


def is_variable(value: Any) -> bool:
    """Whether `value` is an independent variable, ``kj.Variable(...)``"""
    if _CLASSES is None:
        return False
    return isinstance(_unknowns._magnitude(value), _CLASSES)


def of_variables(value: Any) -> bool:
    """Whether `value` is an expression of independent variables, or an
    array of them, with no unknown in it. Never loads sympy."""
    if _CLASSES is None:
        return False
    magnitude = _unknowns._magnitude(value)
    if getattr(magnitude, "dtype", None) == object and getattr(magnitude, "ndim", 0):
        return any(of_variables(item) for item in magnitude.flat) and not _unknowns.is_unknown(value)
    symbols = getattr(magnitude, "free_symbols", None)
    return bool(symbols) and any(isinstance(s, _CLASSES[0]) for s in symbols) and not isinstance(
        value, SolvedFunction) and not _unknowns.is_unknown(value)


def count_variables(value: Quantity | SolvedFunction) -> int:
    """How many independent variables `value`, a function or a known
    expression, is of"""
    if of_variables(value):
        magnitude = _unknowns._magnitude(value)
        items = magnitude.flat if getattr(magnitude, "ndim", 0) else [magnitude]
        return len({s for item in items for s in getattr(item, "free_symbols", ()) if isinstance(s, _CLASSES[0])})
    return len(function_variables(value))


def is_unnamed_variable(value: Any) -> bool:
    """Whether `value` is what ``kj.Variable(...)`` gave, not yet named"""
    return _CLASSES is not None and isinstance(_unknowns._magnitude(value), _CLASSES[1])


def named_variable(name: str, value: Any) -> Any:
    """Variable `value`, named `name`: what ``t = kj.Variable("min")``
    stores in a ``%%kilojoule`` cell"""
    if not is_unnamed_variable(value):
        return value
    assumptions = _complex.assumptions(_complex.said_complex(_unknowns._magnitude(value)))
    return _unknowns._with_units(_classes()[0](name, **assumptions), getattr(value, "units", None))


def _variable_parts(variable, what="of="):
    """``(symbol, units)`` of independent variable `variable`

    :raises TypeError: if it isn't one
    """
    if not is_variable(variable):
        raise TypeError(f"{what} takes an independent variable, made with kj.Variable(...), as in "
                        f"t = kj.Variable('min'); not {variable!r}")
    return _unknowns._magnitude(variable), getattr(variable, "units", None)


def with_named_variables(value: Quantity | sympy.Basic,
                         variables: dict[sympy.Basic, Quantity]) -> Quantity | sympy.Basic:
    """Unknown function `value`, ``Unknown("degC", of=t)`` made in plain
    Python, as a function of its variable once that's named; any other
    value as it is

    :param variables: the unnamed variable's symbol -> the named variable
    """
    if not is_function(value):
        return value
    from ..units import display_units

    old = applied(value).func
    of = old.kilojoule_of
    many = isinstance(of, tuple)
    named = tuple(variables.get(_unknowns._magnitude(v), v) for v in (of if many else (of,)))
    if all(a is b for a, b in zip(named, of if many else (of,))):
        return value
    function = _function(old.__name__, named if many else named[0], old.kilojoule_declaration)
    made = function(*_symbols(named if many else named[0]))
    return _quantity(made, getattr(value, "units", None), display_units(value))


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
            value at a point: ``T(t_0)``, or ``T(t=t_0)``; ``T(t)`` is T
            itself."""

            def __call__(self, *args, **point):
                magnitude = applied(self)
                if magnitude is not None and len(_variables_of(magnitude.func)) > 1:
                    return call_at(self, args, point)
                name = magnitude.func.__name__ if magnitude is not None else "the function"
                variable = magnitude.func.kilojoule_of if magnitude is not None else None
                return call(self, one_point(name, variable, args, point))

            def __getitem__(self, key):
                magnitude = applied(self)
                if magnitude is None:
                    return super().__getitem__(key)
                of = ", ".join(_name(v) for v in _variables_of(magnitude.func))
                raise TypeError(subscripted(magnitude.func.__name__, of))

        _FunctionQuantity.__name__ = _FunctionQuantity.__qualname__ = "FunctionQuantity"
        FunctionQuantity = _FunctionQuantity
    return FunctionQuantity


FunctionQuantity = None


def unknown_function(units: str, name: str | None, of: Quantity | float | tuple[Quantity, Quantity],
                     declaration: str | None = None) -> Quantity:
    """``Unknown(units, of=t)``: an unknown function of variable `of`, or
    of each of a tuple of them, ``of=(t, x)``"""
    symbols = _symbols(of)
    function = _function(name or f"unknown{next(_COUNT)}", of, declaration)
    function.kilojoule_dummy = True  # a declaration, with name= too, until it's assigned to a name
    return _quantity(function(*symbols), units)


def _symbols(of) -> tuple:
    """The symbols of variable `of`, or of each of a tuple of them"""
    variables = tuple(of) if isinstance(of, tuple | list) else (of,)
    if not variables:
        raise TypeError("of= takes an independent variable, or a tuple of them")
    symbols = tuple(_variable_parts(v)[0] for v in variables)
    if len(set(symbols)) != len(symbols):
        raise TypeError("of= takes each variable once")
    return symbols


def _variables_of(function) -> tuple:
    """The variables unknown function `function` (sympy's) is a function of"""
    of = getattr(function, "kilojoule_of", None)
    if of is None:
        return ()
    return tuple(of) if isinstance(of, tuple) else (of,)


def _function(name, of, declaration=None):
    """sympy's function `name`, as kiloJoule's unknown function of `of`:
    ``Function(name, kilojoule=True)``, which sympy keeps apart from a
    notebook's own ``Function(name)``. sympy keeps one per name, so it
    takes the latest declaration, as a named unknown's symbol does."""
    import sympy

    both = declaration is not None and declaration.complex
    function = sympy.Function(name, kilojoule=True, **_complex.assumptions(both))
    function.kilojoule_of = tuple(of) if isinstance(of, tuple | list) and len(of) > 1 else (
        of[0] if isinstance(of, tuple | list) else of)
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


def applied(value: Any) -> sympy.Basic | None:
    """The unknown function `value` is, applied to its variable (sympy's
    ``T(t)``), or ``None`` if it isn't one itself"""
    from sympy.core.function import AppliedUndef

    magnitude = _unknowns._magnitude(value)
    if isinstance(magnitude, AppliedUndef) and getattr(magnitude.func, "kilojoule", None) is True:
        of = _variables_of(magnitude.func)
        if of and magnitude.args == tuple(_unknowns._magnitude(v) for v in of):
            return magnitude
    return None


def is_function(value: Any) -> bool:
    """Whether `value` is an unknown function itself, ``Unknown(..., of=t)``"""
    # (none exists until the first is made)
    return FunctionQuantity is not None and applied(value) is not None


def is_unnamed_function(value: Quantity | sympy.Basic) -> bool:
    """Whether `value` is ``Unknown(..., of=t)`` before it's assigned to a name"""
    magnitude = applied(value)
    return magnitude is not None and getattr(magnitude.func, "kilojoule_dummy", False)


def named_function(name: str, value: Quantity) -> Quantity:
    """Unknown function `value`, named `name`: what ``T = Unknown("degC",
    of=t)`` makes in a ``%%kilojoule`` cell"""
    from ..units import display_units

    magnitude = applied(value)
    old = magnitude.func
    function = _function(name, old.kilojoule_of, old.kilojoule_declaration)
    return _quantity(function(*magnitude.args), getattr(value, "units", None), display_units(value))


def variable_of(value: Quantity | sympy.Basic | None) -> Quantity | tuple[Quantity, ...] | None:
    """The independent variable an expression of unknown functions applied
    to it depends on (``UA*(T - T_inf)`` with ``T = Unknown(..., of=t)``
    depends on t), or a tuple of them where one of the functions is of
    several; ``None`` for none, or functions of different variables"""
    if FunctionQuantity is None:
        return None
    import sympy

    magnitude = _unknowns._magnitude(value)
    if not isinstance(magnitude, sympy.Basic):
        return None
    found = {}
    several = {}
    free = magnitude.free_symbols  # an integral's t is bound: kj.Integral(T, (t, a, b)) is a value
    for atom in _unknowns._unknown_functions(magnitude):
        of = getattr(atom.func, "kilojoule_of", None)
        if isinstance(of, tuple):
            # -k*kj.d(T)/kj.d(x) is of t and x, h*(T(t, x=0) - T_inf) of t
            several.update((symbol, v) for v in of if (symbol := _unknowns._magnitude(v)) in atom.args and symbol in free)
            continue
        if of is not None and atom.args == (_unknowns._magnitude(of),) and atom.args[0] in free:
            found[atom.args[0]] = of
    if several:
        found = {**several, **found}
        return next(iter(found.values())) if len(found) == 1 else tuple(found.values())
    return next(iter(found.values())) if len(found) == 1 else None


def implied_function(name: str, of: Quantity | tuple[Quantity, Quantity], units: str | pint.Unit,
                     display: str | None = None, declaration: _unknowns.Declaration | None = None) -> Quantity:
    """Unknown function `name` of variable `of` (or of a tuple of them), in
    `units`: what ``q = UA*(T - T_inf)`` makes of q while T is unknown, and what ``T(t)`` makes of T"""
    return _quantity(_function(name, of, declaration)(*_symbols(of)), units, display)


def function_declaration(value: Quantity) -> None:
    """The :class:`~.unknowns.Declaration` an unknown function was made
    with, if any"""
    magnitude = applied(value)
    return getattr(magnitude.func, "kilojoule_declaration", None) if magnitude is not None else None


def function_variable(value: Quantity) -> Quantity | tuple[Quantity, Quantity]:
    """The independent variable unknown function `value` is a function of
    (a tuple of them for a function of more than one)"""
    return applied(value).func.kilojoule_of


def function_variables(value: Quantity | SolvedFunction) -> tuple:
    """The independent variables `value` is a function of: ``()`` if it
    isn't an unknown function itself"""
    if isinstance(value, SolvedFunction):
        return value.variables
    magnitude = applied(value) if FunctionQuantity is not None else None
    return _variables_of(magnitude.func) if magnitude is not None else ()


def variables_text(value: Quantity | SolvedFunction) -> str:
    """The names of the variables unknown function `value` is a function
    of, as LaTeX: ``$t$`` or ``$t$ and $x$``"""
    from ..display import name_to_latex

    names = [f"${name_to_latex(_name(v))}$" for v in function_variables(value)]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def call_at(function: Quantity, args: tuple[Quantity, ...], point: dict[str, Quantity | float]) -> Quantity:
    """``T(t_0, x)`` or ``T(t=t_0, x=x)``: function `function` of more than
    one variable at a point of some or all of them, its variables
    taken in order, or by name

    :raises TypeError: for too many values, a name that isn't one of its
        variables, or a variable given twice
    """
    from ..units import display_units

    magnitude = applied(function)
    name = magnitude.func.__name__
    variables = _variables_of(magnitude.func)
    given = points_given(name, variables, args, point)

    def value(at, v):
        return _unknowns._magnitude(v) if at is None else argument(at, v, f"{name}(...)")

    values = [value(at, v) for at, v in zip(given, variables)]
    result = magnitude.func(*values)
    if result == magnitude:
        return function  # T(t, x): the function itself
    units = getattr(function, "units", None)
    if units is None:
        return result
    return _unknowns._with_units(result, units, display_units(function))


def points_given(name: str, variables: tuple[Quantity, ...], args: tuple[Quantity, ...],
                 point: dict[str, Quantity | float]) -> list:
    """What a call of function `name` of several `variables` gives for
    each of them, in order; ``None`` for one it leaves as it is
    (``T(t, x=L)`` leaves t)

    :raises TypeError: as :func:`call_at` does
    """
    names = [_name(v) for v in variables]
    if len(args) > len(variables):
        raise TypeError(f"{name} is a function of {', '.join(names)}: {name}(...) takes at most {len(names)} values")
    if point and any(is_unnamed_variable(v) for v in variables):
        raise TypeError(f"in plain Python a variable has no name: give {name}'s points in its variables' "
                        f"order, {name}(a, b)")
    given = [*args, *([None] * (len(variables) - len(args)))]
    for key, value in point.items():
        if key not in names:
            raise TypeError(f"{name} is a function of {', '.join(names)}, not {key}")
        index = names.index(key)
        if given[index] is not None:
            raise TypeError(f"{name}(...) gives {key} twice")
        given[index] = value
    return [None if at is not None and is_variable(at) and _unknowns._magnitude(at) == _unknowns._magnitude(v) else at
            for at, v in zip(given, variables)]


def call(function: Quantity, at: Quantity | float) -> Quantity:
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
    if is_variable(at) and _unknowns._magnitude(at) == _unknowns._magnitude(variable):
        # T(t): the function itself
        return function
    point = argument(at, variable, f"{magnitude.func.__name__}(...)")
    value = magnitude.func(point)
    units = getattr(function, "units", None)
    if units is None:
        return value
    return _unknowns._with_units(value, units, display_units(function))


def one_point(name: str, variable: Quantity | sympy.Basic | None, args: tuple[Quantity | float, ...],
              point: dict[str, Quantity | float]) -> Quantity | float:
    """The one point a call ``name(...)`` of a function of `variable`
    gives: ``T(t_0)`` or ``T(t=t_0)``, the variable's name as the keyword


    :raises TypeError: for none, more than one, or another keyword
    """
    of = _name(variable) if variable is not None else "its variable"
    if len(args) + len(point) != 1:
        raise TypeError(f"{name}(...) takes one value of {of}: {name}(a), or {name}({of}=a)")
    if point:
        (key, value), = point.items()
        if variable is not None and not is_unnamed_variable(variable) and key != of:
            # (in plain Python a variable has no name: any keyword names it)
            raise TypeError(f"{name} is a function of {of}, not {key}: {name}({of}=a)")
        return value
    return args[0]


def subscripted(name: str, of: str) -> str:
    """Why ``T[2]`` isn't a table entry when T is a function"""
    return (f"{name} is a function of {of} here, so {name}[...] isn't a table entry: {name}({of}=a) is its "
            f"value at a point. A cell that writes {name}({of}) or kj.d({name})/kj.d({of}) makes {name} a "
            f"function, in place of a table column of that name; a function named otherwise "
            f"({name}_f({of})) leaves the column as it is")


@contextlib.contextmanager
def uncertain_places() -> Iterator[list]:
    """Gather the uncertain places that functions are taken at inside a
    ``with``, as ``(symbol, number, changes)``: the variable's symbol,
    the place in its units, and how it changes with each cause of its
    uncertainty. An unknown function there doesn't change with its place
    as well: that's left to :func:`moved`."""
    token = _places.set(found := [])
    try:
        yield found
    finally:
        _places.reset(token)


def moved(expression: sympy.Basic, places: list) -> sympy.Basic:
    """`expression` with its unknown functions taken at other places:
    ``T(t, 0.1)`` at 0.101, and so ``kj.at(...)`` of them

    :param places: ``(symbol, number, by)`` for each place that moves
    """
    import sympy
    from sympy.core.function import AppliedUndef

    def put(symbol, at):
        for of, number, by in places:
            if of != symbol:
                continue
            number = sympy.sympify(number)
            if at == number or at.is_number and number.is_number and \
                    abs(float(at) - float(number)) <= 1e-9*abs(float(number)):
                return at + by
        return at

    if isinstance(expression, sympy.Subs):
        return sympy.Subs(moved(expression.expr, places), expression.variables,
                          tuple(map(put, expression.variables, expression.point)))
    if isinstance(expression, AppliedUndef) and _variables_of(expression.func):
        return expression.func(*map(put, map(_unknowns._magnitude, _variables_of(expression.func)), expression.args))
    if not expression.args or isinstance(expression, sympy.Derivative):
        return expression
    return expression.func(*(moved(a, places) for a in expression.args))


def argument(at: Quantity | float, variable: Quantity | sympy.Basic, what: str) -> float | np.ndarray | sympy.Basic:
    """`at`, a value of `variable`, as the number (or expression) in the
    variable's units that a function of it takes; 0 and infinity are the
    same in any

    :raises TypeError: for one in other units, or a complex number for a
        variable that's real
    """
    from pint import DimensionalityError

    from ..units import Quantity

    units = getattr(variable, "units", None)
    if _complex.is_complex(at) and _unknowns._magnitude(variable).is_complex is not True:
        raise TypeError(f"{what} was given a complex number, and {_name(variable)} is a real variable: "
                        f"declare it with kj.Variable(..., complex=True)")
    if isinstance(at, Quantity):
        try:
            number = at.to(units if units is not None else "").magnitude
            if _places.get() is not None and (changes := _point_changes(at, variable)):
                _places.get().append((_unknowns._magnitude(variable), number, changes))
            return number
        except DimensionalityError:
            raise TypeError(f"{what} takes a value of {_name(variable)}, in "
                            f"{units:~P}; not one in {at.units:~P}") from None
    if units is not None and not (isinstance(at, numbers.Real) and (at == 0 or math.isinf(at))):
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
    _kj_differential = True

    def __init__(self, of: Quantity | SolvedFunction | Indexed, order: int = 1,
                 coefficient: Quantity | Indexed | None = None) -> None:
        self.of = of
        self.order = order
        self.coefficient = coefficient

    def __truediv__(self, other):
        if isinstance(other, Differential):
            if other.coefficient is not None:
                raise TypeError(_DIFFERENTIAL)
            other = _Power(other, 1)
        if isinstance(other, _Power):
            found = derivative(self.of, other.differential.of, self.order, other.power, written=True)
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
    """pint leaves ``quantity * kj.d(T)`` to the differential, and
    ``quantity * T`` to a solved function, as it does an xarray: upcast
    types"""
    from pint.compat import upcast_type_map

    upcast_type_map[f"{__name__}.Differential"] = Differential
    upcast_type_map[f"{__name__}._Power"] = _Power
    upcast_type_map[f"{__name__}.SolvedFunction"] = SolvedFunction


#: an absolute temperature's units -> those of its differences
ABSOLUTE = {"degree_Celsius": "kelvin", "degree_Fahrenheit": "degree_Rankine"}


def in_absolute(value: Quantity) -> Quantity:
    """`value` in K or °R if it's a temperature in °C or °F, whose units
    can't be divided by a length's"""
    names = list(getattr(getattr(value, "units", None), "_units", ()))
    return value.to(ABSOLUTE[names[0]]) if len(names) == 1 and names[0] in ABSOLUTE else value


_DIFFERENTIAL = ("a differential is divided by another to make a derivative: kj.d(T)/kj.d(t), "
                 "or kj.d(T, 2)/kj.d(t)**2")


class NotAFunctionError(TypeError):
    """A derivative of an unknown that isn't a function of the variable,
    ``kj.d(x)/kj.d(t)`` with ``x = Unknown("K")``: taken as the number
    it is, its derivative would be 0, and the equation solved as if the
    derivative weren't in it. A ``%%kilojoule`` line with one stops with
    this error."""


def not_a_function(name: str | None, variable: str | None, vector: bool = False) -> str:
    """Why ``kj.d(name)/kj.d(variable)`` can't be taken: unknown `name`
    isn't a function of `variable`; with what to write instead

    :param name: the unknown's name, or ``None`` for one that has none (in
        plain Python, or an expression)
    :param variable: the variable's name, or ``None`` for one that has none
    :param vector: whether `name` is a vector of unknowns
    """
    t = variable or "t"
    written = f"kj.d({name or '...'})/kj.d({variable or '...'})"
    of = f"functions of {variable}" if variable else "functions of the variable"
    if vector:
        return (f"{written}: {name or 'it'} is a vector of unknown numbers, not of {of}, so it has no derivative "
                f"to solve for. Declare each function, x_1 = Unknown('units', of={t}), and make the vector of "
                f"them, {name or 'X'} = kj.vector([x_1, x_2])")
    what = f"{name} is" if name else "it's the derivative of"
    return (f"{written}: {what} an unknown number, not a function of {variable or 'the variable'}, so it has no "
            f"derivative to solve for. Declare it as {name or 'x'} = Unknown('units', of={t})")


def _check_is_function(magnitude, variable, symbol):
    """Raise :class:`NotAFunctionError` for the derivative in `variable`
    (its `symbol`) of the expression `magnitude`, which holds an unknown,
    if `symbol` isn't in it"""
    import sympy

    expression = sympy.sympify(magnitude)
    if symbol in expression.free_symbols:
        return
    t = None if is_unnamed_variable(variable) else str(symbol)
    written = f"/kj.d({t or '...'})"

    def named(function):
        return None if getattr(function.func, "kilojoule_dummy", False) else function.func.__name__

    functions = sorted(_unknowns._unknown_functions(expression), key=str)
    of_others = [f for f in functions if f.args and all(getattr(a, "is_Symbol", False) for a in f.args)]
    if of_others:
        # T = Unknown("K", of=x), and kj.d(T)/kj.d(t)
        function = of_others[0]
        variables = _variables_of(function.func)
        own = _listed(function.args) if variables and not any(map(is_unnamed_variable, variables)) else (
            "another variable")
        raise NotAFunctionError(f"kj.d({named(function) or '...'}){written}: {named(function) or 'it'} is a function "
                                f"of {own}, not of {t or 'this one'}")
    if functions:
        # kj.d(T(t_0))/kj.d(t): a value at a point
        name = named(functions[0]) or "T"
        raise NotAFunctionError(f"kj.d(...){written} of a function's value at a point, which doesn't change with "
                                f"{t or 'the variable'}: take the derivative first, and then its value there, "
                                f"kj.at(kj.d({name})/kj.d({t or 't'}), {t or 't'}=...)")
    symbols = sorted(_unknowns._unknown_symbols(expression), key=str)
    elements = [s for s in symbols if hasattr(s, "kilojoule_base")]
    if elements:
        raise NotAFunctionError(not_a_function(elements[0].kilojoule_base, t, vector=True))
    alone = expression if expression in symbols and not isinstance(expression, _unknowns._classes()[1]) else None
    raise NotAFunctionError(not_a_function(None if alone is None else str(alone), t))


def d(x: Any, n: int = 1) -> Differential:
    """A differential, to write a derivative with: ``kj.d(T)/kj.d(t)`` is
    dT/dt, and ``kj.d(T, 2)/kj.d(t)**2`` is the second derivative::

        %%kilojoule --solve
        m, c_p, UA = Quantity(1, "kg"), Quantity(4200, "J/kg/K"), Quantity(7, "W/K")    # hot water, cooling
        T_inf, T_0 = Quantity(20, "degC"), Quantity(90, "degC")
        t = kj.Variable("min")
        T = Unknown("degC", of=t)
        m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)      # its energy balance
        T(Quantity(0, "min")) == T_0                  # solved: T(t) = 20 + 70 exp(-0.1 t) °C, t in min

    ``from kilojoule.symbols import *`` gives it as ``d`` too:
    ``d(T)/d(t)``. In a ``%%kilojoule`` cell only a call of ``d`` is the
    derivative, and ``d`` by itself is a name of your own, such as a
    diameter.

    It's shown with an upright d, which the ``display.differential``
    setting changes.

    A vector's derivative is the vector of its elements' derivatives:
    ``kj.d(X)/kj.d(t)`` with ``X = kj.vector([x_1, x_2])``.

    :param x: what it's the differential of: an unknown function, a
        vector of them, or a variable. On a line of its own in a
        ``%%kilojoule`` cell it can be an equation,
        ``kj.d(2*s_A + s_B == l)/kj.d(t)``, which gives the equation
        between the two sides' rates, ``2*v_A + v_B == 0``
    :param n: the order: 2 for the top of a second derivative
    :returns: the differential, to divide by another
    :raises NotAFunctionError: when it's divided by another, for an
        unknown that isn't a function of that variable: its derivative
        would be 0
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise TypeError(f"kj.d(x, n) takes a whole number n of 1 or more; not {n!r}")
    if isinstance(x, bool):
        raise TypeError("the derivative of an equation is a line of its own in a %%kilojoule cell: "
                        "kj.d(2*s_A + s_B == l)/kj.d(t)")
    _register_with_pint()
    return Differential(x, n)


def derivative(of: Quantity | SolvedFunction | Indexed, variable: Quantity | Indexed, order: int = 1,
               power: int = 1, written: bool = False) -> Quantity | SolvedFunction | Indexed:
    """The `order`\\ th derivative of `of` with respect to `variable`

    :param written: whether it's one written as itself,
        ``kj.d(x)/kj.d(t)``, which is an error for an unknown that isn't a
        function of the variable (:class:`NotAFunctionError`). One of a
        gradient's or a divergence's is 0 then: a component needn't change
        with every coordinate
    """
    import sympy

    from .._tensors import _index, _matrix

    if isinstance(of, _index.Indexed) or isinstance(variable, _index.Indexed):
        return _index.derivative(of, variable, order)
    if _matrix.is_array(of):
        # a vector's derivative is the vector of its elements' derivatives
        import numpy as np

        items = np.empty(_matrix.shape(of), dtype=object)
        for index, item in _matrix.elements(of):
            items[index] = derivative(item, variable, order, power, written)
        return _matrix.collected(items)
    symbol, units = _variable_parts(variable, "a derivative's kj.d(...) below the line")
    if power != order:
        raise TypeError(f"kj.d(..., {order}) is divided by kj.d(...)**{power}: the orders differ, "
                        f"as in kj.d(T, 2)/kj.d(t)**2")
    if isinstance(of, SolvedFunction):
        if symbol not in of.symbols:
            named = "" if not is_unnamed_variable(variable) else (
                f": give the variable its name, as in kj.Variable(..., name={str(of.symbols[0])!r})")
            raise TypeError(f"{of.name} is a function of {_listed(of.symbols)}, not {symbol}{named}")
        return of.derivative(order, symbol)
    if not _unknowns.is_unknown(of):
        of = in_absolute(of)  # a field in °C: its derivative is K per meter
    magnitude = _unknowns._magnitude(of)
    if written and _unknowns.is_unknown(magnitude):
        _check_is_function(magnitude, variable, symbol)
    result = sympy.Derivative(magnitude, (symbol, order))
    if not _unknowns.is_unknown(magnitude):
        result = result.doit()
        if isinstance(result, sympy.Basic):
            result = with_derivatives(result)  # of a numeric solution in it: a vector of solved functions
        _sources.record_software("SymPy", "derivatives")
    of_units = getattr(of, "units", None)
    if of_units is None and units is None:
        return result
    from ..units import Quantity

    if of_units is None:
        return Quantity(result, 1 / units**order)
    found = Quantity(result, of_units / units**order if units is not None else of_units)
    changes = _symbolic.changes_of(of)
    if changes:  # a derivative changes by the derivative of the change
        _symbolic.attach(found, _symbolic.each(changes, lambda change: sympy.diff(change, (symbol, order))))
    return found


def at(f: Any, *args: Any, **point: Any) -> Any:
    """A function, or a derivative, at one point, as a boundary condition
    needs: ``kj.at(kj.d(T)/kj.d(x), x=L)``::

        %%kilojoule --solve
        k, qdot, L = Quantity(15, "W/m/K"), Quantity(60, "kW/m^3"), Quantity(20, "mm")    # half a heated plate
        h, T_inf = Quantity(50, "W/m^2/K"), Quantity(25, "degC")
        x = kj.Variable("mm")
        T = Unknown("degC", of=x)
        k*kj.d(T, 2)/kj.d(x)**2 + qdot == 0
        kj.at(kj.d(T)/kj.d(x), x=Quantity(0, "mm")) == 0       # no heat crosses the middle of the plate
        -k*kj.at(kj.d(T)/kj.d(x), x=L) == h*(T(L) - T_inf)     # solved: T(x) = 49.8 - 0.002 x² °C, x in mm

    For a field, give a value of each coordinate, ``kj.at(q, x=L,
    y=0*m)``, or arrays of them. It's shown as the function with a bar
    after it and the point under the bar.

    :param f: the function or the derivative
    :param *args: not taken: the point is given by name
    :param **point: the point: a value for each variable, by the
        variable's name
    :returns: `f` there
    :raises TypeError: without a point given by name
    """
    from ..common import get_caller_namespace

    if args or not point:
        raise TypeError("in code, kj.at(f, x=a) gives f at one point: a keyword for each variable, by its name")
    namespace, outer = get_caller_namespace(), sys._getframe(1).f_globals  # in a function, the module's too
    made = _unknowns.registry(namespace).variables  # x, the variable of an earlier cell's and a value since
    given = {}
    for name, value in point.items():
        variable = namespace.get(name, outer.get(name))
        given[name] = made[name].value if name in made and not is_variable(variable) else variable, value
    if any(_size(value) for _, value in given.values()):
        return _at_arrays(f, given)
    for name, (variable, value) in given.items():
        f = _at_one(f, name, variable, value)
    return f


def _size(value) -> tuple:
    return tuple(getattr(getattr(value, "magnitude", value), "shape", ()) or ())


def _at_arrays(f, given):
    """Known field `f` at arrays of its coordinates, for a plot: an array
    of their (broadcast) shape, with a vector's components first"""
    import numpy as np
    import sympy

    from .._tensors import _matrix
    from ..units import Quantity, display_units, mark_temperature

    if isinstance(f, SolvedFunction) and len(f.variables) > 1:
        return f(**{str(_variable_parts(variable, f"kj.at(..., {name}=...)'s {name}")[0]): value
                    for name, (variable, value) in given.items()})
    if isinstance(f, SolvedFunction):
        f = f if len(given) > 1 or not f.symbolic else f.quantity()
        if isinstance(f, SolvedFunction):
            (name, (variable, value)), = given.items()
            return _at_one(f, name, variable, value)
    symbols = [_variable_parts(variable, f"kj.at(..., {name}=...)'s {name}")[0]
               for name, (variable, _) in given.items()]
    values = np.broadcast_arrays(*(_complex.settled(argument(value, variable, f"kj.at(..., {name}=...)"), part=0)
                                   for name, (variable, value) in given.items()))
    real = all(_complex.is_real(item) for item in (
        np.asarray(getattr(f, "magnitude", f), dtype=object).flat)) if not isinstance(f, _matrix.MixedArray) else True

    def worked_out(expression):
        expression = sympy.sympify(expression)
        left = sorted(str(s) for s in expression.free_symbols - set(symbols))
        if left or expression.atoms(sympy.core.function.AppliedUndef):
            raise TypeError("kj.at(...) with an array takes a known field, and a value for each of its variables"
                            + (f": {', '.join(left)} has none" if left else ""))
        found = sympy.lambdify(symbols, expression, ["scipy", "numpy"])(*values)
        found = np.array(np.broadcast_to(np.asarray(found), values[0].shape))
        return _complex.settled(found) if real else np.asarray(found, dtype=complex)

    shape = _matrix.shape(f)
    if isinstance(f, _matrix.MixedArray):
        raise TypeError("kj.at(...) with an array takes a vector whose components have the same units: take one, V[0]")
    magnitude = getattr(f, "magnitude", f)
    if shape:
        found = np.array([worked_out(item) for item in np.asarray(magnitude, dtype=object).flat])
        found = found.reshape((*shape, *values[0].shape))
    else:
        found = worked_out(magnitude)
    units = getattr(f, "units", None)
    if units is None:
        return found
    result = mark_temperature(Quantity(found, units), display_units(f))
    changes = _symbolic.changes_of(f)
    if changes and _complex.is_complex(found):
        _uncertainty.not_followed(result)
    elif changes and _uncertainty.tracking():
        def numbers(change):
            if not isinstance(change, np.ndarray):
                return worked_out(change) if not shape else np.broadcast_to(worked_out(change), found.shape)
            return np.array([worked_out(item) for item in change.flat]).reshape(found.shape)

        _uncertainty.attach(result, _symbolic.as_spread(_symbolic.each(changes, numbers)))
    return result


def _at_one(f, name, variable, value):
    """`f` with `value` for its variable `variable`, named `name`"""
    import numpy as np

    from .._tensors import _matrix

    if _matrix.shape(f) and not isinstance(f, SolvedFunction):
        items = np.empty(_matrix.shape(f), dtype=object)
        for index, _ in _matrix.elements(f):
            items[index] = _at_one(f[index], name, variable, value)
        return _matrix.collected(items)
    symbol, _ = _variable_parts(variable, f"kj.at(..., {name}=...)'s {name}")
    if isinstance(f, SolvedFunction):
        if symbol not in f.symbols:
            raise TypeError(f"{f.name} is a function of {_listed(f.symbols)}, not {symbol}")
        return f(value) if len(f.symbols) == 1 else f(**{str(symbol): value})
    import sympy
    from sympy.core.function import AppliedUndef

    magnitude = _unknowns._magnitude(f)
    point = argument(value, variable, f"kj.at(..., {name}=...)")
    if isinstance(magnitude, sympy.Basic) and magnitude.atoms(AppliedUndef):
        # kept as it is until the function is known: r*dT/dr at r = 0
        # isn't 0 before T is (``.subs`` would make it 0)
        result = sympy.Subs(magnitude, symbol, point)
    else:
        result = sympy.sympify(magnitude).subs(symbol, point)
        if result.is_number and result.is_real:
            result = float(result)
        elif result.is_number and result.is_finite is not False:
            result = _complex.number(result.evalf(), _complex.NOISE)
        if isinstance(magnitude, sympy.Basic) and isinstance(result, (float, complex)):
            _sources.record_software("SymPy", "values of a field")
    units = getattr(f, "units", None)
    if units is None:
        return result
    from ..units import display_units

    found = _unknowns._with_units(result, units, display_units(f))
    if _uncertainty.tracking():
        with _symbolic.guarded("a value at a point"):
            def there(change):
                change = sympy.sympify(change)
                return sympy.Subs(change, symbol, point) if change.atoms(AppliedUndef) else change.subs(symbol, point)

            parts = [(1, _symbolic.each(_symbolic.changes_of(f), there))]
            by = _point_changes(value, variable)
            if by and (_places.get() is None or not isinstance(result, sympy.Subs)):
                # the point's own uncertainty: the slope there times it
                parts.append((there(sympy.diff(sympy.sympify(magnitude), symbol)), by))
            _symbolic.attach(found, _symbolic.plus(parts))
    return found


def _point_changes(at, variable):
    """How the point `at`, a value of `variable`, changes with each cause
    of its uncertainty, in the variable's units"""
    from ..units import Quantity

    if not isinstance(at, Quantity) or _uncertainty.spread_of(at) is None:
        return None
    units = getattr(variable, "units", None)
    try:
        return _symbolic.changes_of(at.to(units if units is not None else ""))
    except Exception:
        return None


# ---------------------------------------------------------------- call forms


class CallForm:
    """A call form in a ``%%kilojoule`` statement: ``T(t)``,
    ``q(r=R_o)``, or ``kj.d(T)/kj.d(t)``, which make `function` an
    unknown function of `variables` when it isn't defined

    `variables` is ``None`` for a call that names no variable
    (``T(t_0)``, ``T(0)``): one that can't make T a function. `keywords`
    are the variables named by a keyword (``r`` in ``q(r=R_o)``), whose
    values are points.
    """

    __slots__ = ("function", "variables", "keywords", "node")

    def __init__(self, function: str, variables: tuple[str, ...] | None, keywords: frozenset[str] = frozenset(),
                 node: ast.expr | None = None) -> None:
        self.function = function
        self.variables = variables
        self.keywords = keywords
        self.node = node

    def __repr__(self):
        return f"CallForm({self.function!r}, {self.variables!r})"


def _is_d(node, namespace) -> bool:
    """Whether `node` is ``kj.d`` (the module under any name) or a name for it"""
    import ast

    match node:
        case ast.Attribute(value=ast.Name(id=module), attr="d"):
            return is_kilojoule(namespace.get(module))
        case ast.Name(id=name):
            return namespace.get(name) is d
    return False


def _differential_of(node, namespace):
    """The name `node`, ``kj.d(name)``, ``kj.d(name, n)`` or
    ``kj.d(name)**n``, takes the differential of; else ``None``"""
    import ast

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        node = node.left
    if (isinstance(node, ast.Call) and _is_d(node.func, namespace) and node.args
            and isinstance(node.args[0], ast.Name)):
        return node.args[0].id
    return None


def call_forms(node: ast.stmt, namespace: dict[str, Any], bound: frozenset[str] = frozenset()) -> list:
    """The call forms statement `node` writes, in the order written: ``T(t)`` and ``q(r=R_o)``, a call of a name with names
    or one keyword; ``kj.d(T)/kj.d(t)``, a derivative of a name with
    respect to a name; and any other call of a name, with ``None`` for its
    variables. Calls in a ``lambda`` or ``def`` body aren't counted, nor
    names the statement binds itself (`bound`)."""
    import ast

    forms = []

    def visit(child):
        match child:
            case ast.Lambda() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                return
            case ast.Call(func=ast.Name(id=name), args=args, keywords=keywords) if name not in bound:
                named = [kw.arg for kw in keywords]
                if ((args or keywords) and all(isinstance(a, ast.Name) for a in args) and None not in named
                        and len(set(named) | {a.id for a in args}) == len(args) + len(named)):
                    # T(t), T(t, x), q(r=R_o), T(t, x=L)
                    forms.append(CallForm(name, (*(a.id for a in args), *named), frozenset(named), child))
                else:
                    forms.append(CallForm(name, None, frozenset(), child))
            case ast.BinOp(op=ast.Div(), left=left, right=right):
                variable = _differential_of(right, namespace)
                if variable is not None and variable not in bound:
                    for inner in _numerator_differentials(left, namespace):
                        if inner not in bound:
                            forms.append(CallForm(inner, (variable,), frozenset(), child))
            case ast.Call(args=[ast.Name(id=name), ast.Name(id=system)]) if (
                name not in bound and system not in bound and _is_operator(child, namespace)
            ):
                # kj.laplacian(T, xy): T is a function of x and y
                variables = _coordinate_names(namespace.get(system), namespace)
                if variables:
                    forms.append(CallForm(name, variables, frozenset(), child))
        for grandchild in ast.iter_child_nodes(child):
            visit(grandchild)

    visit(node)
    return forms


def _is_operator(node, namespace) -> bool:
    """Whether call `node` is ``kj.grad`` or ``kj.laplacian``, of a scalar"""
    from .._tensors import _matrix

    return _matrix.function_name(node, namespace) in ("grad", "laplacian")


def _coordinate_names(system, namespace) -> tuple:
    """The names the variables of coordinate `system` have in the
    namespace; none if one has no name there"""
    from .._tensors._fields import Coordinates

    if not isinstance(system, Coordinates):
        return ()
    names = tuple(str(symbol) for symbol in system.symbols)
    return names if all(namespace.get(n) is v or _same(namespace.get(n), v)
                        for n, v in zip(names, system.variables)) else ()


def _same(a, b) -> bool:
    return is_variable(a) and _unknowns._magnitude(a) == _unknowns._magnitude(b)


def _numerator_differentials(node, namespace) -> list:
    """The names a derivative's numerator takes differentials of: the
    ``kj.d(T)`` in ``m*c_p*kj.d(T)``, not in a quotient of its own"""
    import ast

    found = []

    def visit(child):
        if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Div):
            visit(child.left)
            return
        name = _differential_of(child, namespace) if isinstance(child, ast.Call) else None
        if name is not None:
            found.append(name)
            return
        if isinstance(child, (ast.BinOp, ast.UnaryOp)):
            for grandchild in ast.iter_child_nodes(child):
                visit(grandchild)

    visit(node)
    return found


def points(tree: ast.Module, name: str) -> list:
    """The values a cell's code takes variable `name` at, in the order
    written: the ``R_o`` of ``q(r=R_o)`` and of ``kj.at(f, r=R_o)``. A
    method's keywords (``water.h(T=..., x=0)``) aren't counted."""
    import ast

    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Name)
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "at")):
            continue
        found.extend(kw.value for kw in node.keywords if kw.arg == name)
    return sorted(found, key=lambda n: (n.lineno, n.col_offset))


# ---------------------------------------------------------------- solved functions


def is_kilojoule(value: types.ModuleType) -> bool:
    """Whether `value` is the kilojoule module, under any name (``kj``)"""
    import kilojoule

    return value is kilojoule


def is_callable(value: Quantity | Callable | SolvedFunction | sympy.Basic | None) -> bool:
    """Whether `value` is an unknown function or one the solver solved:
    ``T(t_0)`` is its value at a point"""
    return isinstance(value, SolvedFunction) or is_function(value)


def _listed(symbols) -> str:
    """``t``, or ``t and x``"""
    return " and ".join(str(s) for s in symbols)


class SolvedFunction:
    """A function of an independent variable with no unknowns: an unknown
    function the solver solved, an expression of one,
    or an antiderivative, ``kj.Integral(f, t)``

    One solved from a partial differential equation is a function of
    several variables, ``T(t, x)``. Given a value of one of them,
    ``T(t=t_1)``, it's a function of the other; given both, a value.

    Called with a value of its variable, ``T(t_2)``, or an array of them,
    ``T(times)``, it gives its value there, in its units. In arithmetic
    it's a function too: ``UA*(T - T_inf)`` is one.

    Its `expression` is a sympy expression in the variable's symbol: the
    variable's magnitude in its units in, the function's in its units
    out. A numeric solution is in it as a sympy function that evaluates
    itself (``implemented_function``), so the expression can be
    evaluated, combined and integrated all the same.
    """

    def __init__(self, name: str, variable: Quantity | sympy.Basic | tuple[Quantity, ...], units: pint.Unit,
                 display: str | None = None, *,
                 expression: sympy.Basic | None = None, evaluate: Callable | None = None,
                 derivative: Callable | None = None, start: float | None = None, how: str = "solved",
                 changes: dict | Callable | None = None, complex: bool | None = None,
                 solution: Solution | None = None) -> None:
        """
        :param variable: its independent variable, or a tuple of them
        :param changes: how it changes with each cause of its uncertainty,
            ``{cause: expression}`` in its variable and its units
            (:mod:`kilojoule._uncertainty._symbolic`); or a function that
            gives them when they're first needed
        :param expression: its closed form; or else
        :param evaluate: ``evaluate(x)``, its magnitudes at the magnitudes
            `x` of the variable (an array); one argument for each of
            several
        :param derivative: ``derivative(order)``, its derivative, a solved
            function, for one given by `evaluate`; of several variables,
            ``derivative((1, 0))``, the order in each
        :param start: where a numeric solution starts from, for the report
        :param how: ``"solved"`` or ``"integrated"``, for the report
        :param complex: whether its values can be complex numbers
            (default: whether its expression's can; ``False`` for one
            given by `evaluate`)
        :param solution: a partial differential equation's solution, for
            the function itself
        """
        import sympy

        _register_with_pint()
        self.name = name
        self.variables = tuple(variable) if isinstance(variable, tuple) else (variable,)
        """its independent variables, ``kj.Variable(...)`` each"""
        self.symbols = tuple(_unknowns._magnitude(v) for v in self.variables)
        """their symbols, in `expression`"""
        self.variable = self.variables[0] if len(self.variables) == 1 else self.variables
        """the independent variable, or the tuple of them"""
        self.symbol = self.symbols[0] if len(self.symbols) == 1 else self.symbols
        self.units = units
        self.display = display
        self.start = start
        self.how = how
        self._derivative = derivative
        self.solution = solution
        """for a function solved from a partial differential equation, its
        numeric solution (:class:`.pde.Solution`)"""
        self.of_solutions = ()
        """for a function worked out from others' numeric solutions, such as
        an integral, those (:func:`solutions_in`)"""
        self.form = None
        """its closed form with the notebook's names as symbols
        (:class:`.steps.Form`), if the solver could write its steps"""
        if expression is None:
            from sympy.utilities.lambdify import implemented_function

            # (two solutions of the same equation can be in one expression)
            own = str(name) if len(self.symbols) == 1 else f"{name}_{next(_COUNT)}"
            function = implemented_function(sympy.Function(own, **_complex.assumptions(bool(complex))), evaluate)
            function.kilojoule_solved = self
            expression = function(*self.symbols)
        self.expression = sympy.sympify(expression)
        self._lambda = None
        self._special = False  # whether that function calls scipy's special functions
        self._complex = complex if evaluate is None else bool(complex)
        self._changes = changes
        self._change_lambdas = {}
        self._terms = None

    @property
    def changes(self) -> dict:
        """How it changes with each cause of its uncertainty: for each,
        an expression in its variable, in its units"""
        if callable(self._changes):
            if not _uncertainty.tracking():
                return {}  # not asked for now: worked out when it is
            work, self._changes = self._changes, {}
            with _symbolic.guarded(f"{self.name}"):
                self._changes = dict(work() or {})
        return self._changes or {}

    @property
    def complex(self) -> bool:
        """Whether its values can be complex numbers"""
        if self._complex is None:
            self._complex = not _complex.is_real(self.expression)
        return self._complex

    def _uncertain(self, found, numbers, points):
        """`found`, its value at `points` (`numbers` in its variables'
        units), with its uncertainty there: its changes at the point, and
        the slope times the point's own uncertainty"""
        import numpy as np

        if not _uncertainty.tracking():
            return found
        if _complex.is_complex(found):
            if self.changes or any(_uncertainty.spread_of(at) is not None for at in points):
                _uncertainty.not_followed(found)
            return found
        shared = {}
        shape = np.broadcast_shapes(*(np.shape(x) for x in numbers))
        with _symbolic.guarded(f"{self.name}(...)"), _uncertainty.quietly():
            for cause, change in self.changes.items():
                function = self._change_lambdas.get(cause)
                if function is None:
                    function = self._change_lambdas[cause] = self._lambdified(change)
                number = np.broadcast_to(np.asarray(function(*numbers), dtype=float), shape)
                if np.all(np.isfinite(number)) and np.any(number):
                    # one it can't change with there, as where it's given, has only rounding
                    number = _uncertainty.settled(number, self._size(*numbers))
                    if np.any(number):
                        shared[cause] = number
            from ..units import Quantity

            for variable, symbol, at in zip(self.variables, self.symbols, points):
                spread = _uncertainty.spread_of(at) if isinstance(at, Quantity) else None
                if spread is None or spread.own:
                    continue
                units = getattr(variable, "units", None)
                moved = _uncertainty.spread_of(at.to(units if units is not None else ""))
                derivative = self.derivative(1, symbol)
                slope = _uncertainty.settled(derivative._numbers(*numbers), derivative._size(*numbers))
                for cause, change in moved.shared.items():
                    # where a condition is, the solution there doesn't change as the place moves: what's left
                    # of the two is the error of a change found by moving it a little
                    total = _uncertainty.settled(shared.get(cause, 0.0) + slope*change, np.abs(slope*change), 1e-4)
                    if np.any(total):
                        shared[cause] = float(total) if np.ndim(total) == 0 else total
                    else:
                        shared.pop(cause, None)
        if not shared:
            return found
        if not hasattr(found, "units"):
            found = _package.dimensionless(found)
        return _uncertainty.attach(found, _uncertainty.Spread(shared, (), _uncertainty.UNKNOWN, linear=True))

    def _lambdified(self, expression):
        import sympy

        import scipy.special

        # scipy: Bessel functions, erf and the rest; sympy's expint(n, x) is scipy's expn
        return sympy.lambdify(self.symbols, expression, [{"expint": scipy.special.expn}, "scipy", "numpy"])

    @property
    def symbolic(self) -> bool:
        """Whether it has a closed form, rather than a numeric solution in it"""
        return not _implemented(self.expression)

    def __call__(self, *args, **at):
        import sympy

        if len(self.variables) > 1:
            return self._at(args, at)
        at = one_point(self.name, self.variable, args, at)
        if is_variable(at) and _unknowns._magnitude(at) == self.symbol:
            # T(t): the function itself
            return self
        point = argument(at, self.variable, f"{self.name}(...)")
        if isinstance(point, sympy.Basic) and not point.is_number:
            if not self.symbolic:
                raise TypeError(f"{self.name} was solved numerically: {self.name}(...) takes a value, "
                                f"not an unknown")
            found = self._quantity(self.expression.subs(self.symbol, point))
            return _symbolic.attach(found, _symbolic.at(self.changes, {self.symbol: point}))
        return self._uncertain(self._quantity(self._numbers(point)), (point,), (at,))

    def _at(self, args, point):
        """Of several variables, at values of some or all of them: a value,
        or a function of the ones left"""
        import numpy as np
        import sympy

        points = points_given(self.name, self.variables, args, point)
        numbers = [None if at is None else argument(at, v, f"{self.name}(...)") for at, v in zip(points, self.variables)]
        left = tuple(v for v, number in zip(self.variables, numbers) if number is None)
        if len(left) == len(numbers):
            return self
        for number in numbers:
            if isinstance(number, sympy.Basic) and not number.is_number:
                raise TypeError(f"{self.name}(...), a function of several variables, takes values, not an unknown")
        if not left:
            return self._uncertain(self._quantity(self._numbers(*numbers)), numbers, points)
        if any(np.ndim(number) for number in numbers if number is not None):
            raise TypeError(f"{self.name}(...) at an array takes a value of each of its variables, "
                            f"{_listed(self.symbols)}")
        put = {symbol: float(number) for symbol, number in zip(self.symbols, numbers) if number is not None}

        def changes():
            parts = [(1, _symbolic.at(self.changes, put))]
            for variable, symbol, at in zip(self.variables, self.symbols, points):
                moved = _point_changes(at, variable) if at is not None else None
                if moved:  # the point's own uncertainty: the slope there times it
                    parts.append((self.derivative(1, symbol).expression.subs(put), moved))
            return _symbolic.plus(parts)

        return SolvedFunction(self.name, left if len(left) > 1 else left[0], self.units, self.display,
                              expression=self.expression.subs(put), changes=changes)

    def __getitem__(self, key):
        raise TypeError(subscripted(self.name, ", ".join(str(s) for s in self.symbols)))

    def size_at(self, *args: Quantity, **at: Any) -> Quantity:
        """The size its value at a point is checked at, a quantity: the
        largest term of its closed form there (θ'(L) = 159.5 − 159.5 is
        checked against 159.5, not the float noise left over), with a sine
        or cosine as large as it gets, not the 0 it has there; for a
        numeric solution, its largest value from where it starts to the
        point, or for one of several variables, so far"""
        import numpy as np
        import sympy

        if len(self.variables) > 1:
            points = points_given(self.name, self.variables, args, at)
            numbers = [argument(p, v, f"{self.name}(...)") for p, v in zip(points, self.variables)]
            return self._quantity(float(np.max(self._size(*numbers))))
        point = argument(one_point(self.name, self.variable, args, at), self.variable, f"{self.name}(...)")
        x = _complex.number(point)
        if self.symbolic:
            terms = sympy.Add.make_args(sympy.expand(self.expression.rewrite((sympy.sin, sympy.cos), sympy.exp)))
            sizes = [abs(complex(sympy.N(term.subs(self.symbol, x)))) for term in terms]
        else:
            start = float(self.start) if self.start is not None else x
            sizes = np.abs(np.atleast_1d(self._numbers(np.linspace(start, x, 51))))
        return self._quantity(float(max(sizes, default=0.0)))

    def _size(self, *x):
        """The size of what its numbers at `x`, a value of each of its
        variables, are worked out from: the largest term of its expression
        there, or for a numeric solution its largest value"""
        import numpy as np
        import sympy

        if self._terms is None:
            self._terms = self._lambdified(list(sympy.Add.make_args(sympy.expand(self.expression))))
        shape = np.broadcast_shapes(*(np.shape(v) for v in x))
        with np.errstate(all="ignore"):
            terms = [np.broadcast_to(np.abs(term), shape)
                     for term in self._terms(*(_complex.settled(v, part=0) for v in x))]
        return np.maximum(np.max(terms, axis=0), self.largest())

    def _numbers(self, *points):
        import numpy as np

        points = [_complex.settled(point, part=0) for point in points]
        if self._lambda is None:
            self._lambda = self._lambdified(self.expression)
            self._special = _has_special_functions(self.expression)
        if self._special:
            _sources.record_software("SciPy", "special functions")
        shape = np.broadcast_shapes(*(point.shape for point in points))
        values = np.broadcast_to(np.asarray(self._lambda(*points)), shape)
        if self._complex or (values.dtype.kind == "c" and self.complex):
            values = np.asarray(values, dtype=complex)
        else:
            values = _complex.settled(values)
        return values.item() if values.ndim == 0 else np.array(values)

    def _quantity(self, value):
        if self.units is None:
            return value
        from ..units import Quantity, mark_temperature

        return mark_temperature(Quantity(value, self.units), self.display)

    def quantity(self) -> Quantity:
        """It as a quantity whose magnitude is its expression"""
        return _symbolic.attach(self._quantity(self.expression), self.changes)

    @property
    def real(self) -> SolvedFunction | Quantity:
        """Its real part, a function too: the velocity potential of a
        complex potential"""
        return self._changed_to(_complex.real_part)

    @property
    def imag(self) -> SolvedFunction | Quantity:
        """Its imaginary part, a function too: the stream function of a
        complex potential"""
        return self._changed_to(_complex.imaginary_part)

    def conjugate(self) -> SolvedFunction | Quantity:
        """Its complex conjugate, a function too"""
        return self._changed_to(_complex.conjugate)

    def _changed_to(self, part):
        """`part` of it, a function that is linear in what it's given"""
        import sympy

        expression = part(self.expression)
        found = self._quantity(_complex.number(expression) if expression.is_number else expression)
        changes = _symbolic.each(self.changes, lambda change: part(sympy.sympify(change)))
        return as_function(_symbolic.attach(found, changes) if self.units is not None else found, self.variable)

    def largest(self) -> float:
        """The largest size of a numeric solution where it's been
        integrated so far; 0 for any other function"""
        if self.solution is not None:
            return self.solution.largest(self._state)
        return 0.0 if self.integrated is None else self.integrated.largest(self._state)

    @property
    def integrated(self) -> _Integrated:
        """A numeric solution's integration (:class:`_Integrated`), if it is one"""
        return getattr(self, "_integrated", None)

    def derivative(self, order: int = 1, symbol: sympy.Symbol | None = None) -> SolvedFunction:
        """Its `order`\\ th derivative, a solved function too

        :param symbol: the symbol of the variable it's taken in, for a
            function of several
        """
        import sympy

        symbol = self.symbols[0] if symbol is None else symbol
        units = self.units
        variable_units = getattr(self.variables[self.symbols.index(symbol)], "units", None)
        if variable_units is not None:
            from ..units import Quantity

            units = (Quantity(1, units) / Quantity(1, variable_units) ** order).units if units is not None \
                else (1 / Quantity(1, variable_units) ** order).units
        def changes():  # a derivative changes by the derivative of the change
            return _symbolic.each(self.changes,
                                  lambda change: self._differentiated(sympy.sympify(change), order, symbol))

        bare = self.expression.func if self._derivative is not None else None
        if bare is not None and self.expression == bare(*self.symbols):
            found = self._derivative(order if len(self.symbols) == 1 else
                                     tuple(order if s == symbol else 0 for s in self.symbols))
            if self._changes:
                found._changes = changes
            return found
        found = self._differentiated(self.expression, order, symbol)
        nth = f"^{order}" if order > 1 else ""  # d^2T/dt^2
        return SolvedFunction(f"d{nth}{self.name}/d{symbol}{nth}", self.variable, units, expression=found,
                              changes=changes if self._changes else None)

    def _differentiated(self, expression, order, symbol):
        """The `order`\\ th derivative of `expression` in `symbol`, with
        those of the numeric solutions in it"""
        import sympy

        found = with_derivatives(sympy.diff(expression, symbol, order))
        if found.atoms(sympy.Derivative):
            raise TypeError(f"{self.name}'s derivative isn't known: part of it was worked out numerically")
        return found

    def describe_latex(self, significant_figures: int = 5) -> str:
        """Its right side in a report or a value: the closed form, in the
        units it's shown in, or how it was worked out"""
        import sympy

        from ..display import name_to_latex
        from ..units import Quantity

        if len(self.variables) > 1:
            return self._several_latex(significant_figures)
        variable = name_to_latex(str(self.symbol))
        variable_units = getattr(self.variable, "units", None)
        if self.start is not None and not self.symbolic:
            from ..display import times_ten

            point = times_ten(_digits.as_text(self.start, significant_figures))
            if variable_units is not None:
                point += f"\\ {Quantity(1, variable_units).units:~L}"
            return f"\\text{{{self.how} numerically, from }} {variable} = {point}"
        if not self.symbolic:
            # an expression of a solution: its magnitudes aren't the units it's shown in
            return self._described(variable)
        expression, units = self.expression, self.units
        if units is not None and self.display:
            try:
                expression = Quantity(expression, units).to(self.display).magnitude
                units = Quantity(1, self.display).units
            except Exception:
                pass
        expression = sympy.sympify(expression)
        floats = expression.atoms(sympy.Float)
        largest = max((abs(f) for f in floats), default=0)
        # a float's leftover (1.4e-12 from 293.15 - 293.15) is 0
        rounded = expression.xreplace({f: _rounded(f, significant_figures, 1e-10*largest) for f in floats})
        text = _complex.expression_latex(rounded, symbol_names={self.symbol: variable})
        unit_text = f"{units:~L}" if units is not None else ""
        if unit_text:
            if isinstance(rounded, sympy.Add):
                text = f"\\left( {text} \\right)"
            text += f"\\ {unit_text}"
        if variable_units is not None and self.symbol in rounded.free_symbols:
            text += f"\\quad \\left( {variable}\\ \\text{{in}}\\ {Quantity(1, variable_units).units:~L} \\right)"
        return text

    def _described(self, variables: str) -> str:
        """What's shown for one that isn't written out"""
        return f"\\text{{a function of }} {variables} \\text{{, from {self._source()}}}"

    def _source(self) -> str:
        """What solution it's worked out from, for the report"""
        from . import exact

        solutions = [solution for solution, _ in solutions_in(self)]
        return "the exact solution" if solutions and all(isinstance(s, exact.Exact) for s in solutions) \
            else "a numeric solution"

    def _terms_latex(self, significant_figures) -> str:
        """:meth:`_several_latex` for an exact solution: its first terms,
        in the units it's shown in"""
        import sympy

        from ..display import name_to_latex
        from ..units import Quantity

        from .width import PAGE, can_be_read, printed_width

        units, scale, zero = self.units, 1, 0
        if units is not None and self.display:
            zero, one = (float(Quantity(v, units).to(self.display).magnitude) for v in (0.0, 1.0))
            scale = 1 if math.isclose(one - zero, 1) else one - zero  # K to °C: no 1.0 in front of a term
            units = Quantity(1, self.display).units
        names = {symbol: name_to_latex(str(symbol)) for symbol in self.symbols}

        def written(terms):
            size = max((abs(float(f)) for term in terms for f in term.as_coeff_Mul()[:1]), default=0.0)
            text = ""
            for i, term in enumerate(terms):
                rounded = term.xreplace({f: _rounded(f, significant_figures, 1e-10*size if i == 0 else 0.0)
                                         for f in term.atoms(sympy.Float)})
                if rounded == 0:
                    continue
                latex = _complex.expression_latex(rounded, symbol_names=names)
                text += latex if not text else f" - {latex[1:].lstrip()}" if latex.startswith("-") else f" + {latex}"
            return text

        terms, whole = self.solution.terms_shown()
        terms = [term*scale + (zero if i == 0 else 0) for i, term in enumerate(terms)]
        text = written(terms)
        if not can_be_read(text) and len(terms) > 2:
            text, whole = written(terms[:2]), False
        if not can_be_read(text):
            return self._described(" \\text{ and } ".join(names.values()))
        text += "" if whole else " + \\cdots"
        found = f"{units:~L}" if units is not None else ""
        # a page's width can't hold a long sum in parentheses, which can't go on over a second line
        apart = found and printed_width(text) > 0.75*PAGE
        if found and not apart:
            text = f"\\left( {text} \\right)\\ {found}"
        of = [f"{name_to_latex(self.name)}\\ \\text{{in}}\\ {found}"] if apart else []
        of += [f"{names[s]}\\ \\text{{in}}\\ {Quantity(1, v.units).units:~L}" for s, v in zip(self.symbols, self.variables)
               if getattr(v, "units", None) is not None]
        return text + (f"\\quad \\left( {',\\ '.join(of)} \\right)" if of else "")

    def _several_latex(self, significant_figures: int = 5) -> str:
        """:meth:`describe_latex` for a function of several variables: how
        it was solved, and where"""
        from ..display import name_to_latex, times_ten
        from ..units import Quantity
        from . import exact, field

        names = [name_to_latex(str(s)) for s in self.symbols]
        if self.solution is None:
            return self._described(" \\text{ and } ".join(names))
        problem = self.solution.problem
        if isinstance(self.solution, exact.Exact):
            return self._terms_latex(significant_figures)

        def point(value, i):
            units = getattr(self.variables[i], "units", None)
            text = times_ten(_digits.as_text(value, 5))
            return text if units is None else f"{text}\\ {Quantity(1, units).units:~L}"

        if isinstance(self.solution, field.Field):
            return f"\\text{{{self.how} numerically, for }} " + " \\text{ and } ".join(
                f"{names[i]} \\text{{ from }} {point(low.at, i)} \\text{{ to }} {point(high.at, i)}"
                for i, (low, high) in enumerate(problem.sides))
        if len(names) == 3:
            return (f"\\text{{{self.how} numerically, from }} {names[problem.along]} = "
                    f"{point(problem.start, problem.along)} \\text{{, for }} " + " \\text{ and } ".join(
                        f"{names[i]} \\text{{ from }} {point(low.at, i)} \\text{{ to }} {point(high.at, i)}"
                        for i, (low, high) in zip(problem.across, problem.sides)))
        along, across = problem.along, 1 - problem.along
        return (f"\\text{{{self.how} numerically, from }} {names[along]} = {point(problem.start, along)}"
                f" \\text{{, for }} {names[across]} \\text{{ from }} {point(problem.low.at, across)}"
                f" \\text{{ to }} {point(problem.high.at, across)}")

    def __repr__(self):
        of = ", ".join(str(s) for s in self.symbols)
        if self.symbolic:
            units = f" {self.units:~P}" if self.units is not None else ""
            return f"{self.name}({of}) = {self.expression}{units}"
        if self._source() == "the exact solution":
            return f"<{self.name}({of}), worked out from its exact solution>"
        return f"<{self.name}({of}), worked out numerically>"

    # in arithmetic, a function too
    def _operate(self, operation, other, reverse=False):
        mine = self.quantity()
        variables = list(self.variables)
        if isinstance(other, SolvedFunction):
            if len(self.variables) > 1 or len(other.variables) > 1:
                variables += [v for v, s in zip(other.variables, other.symbols) if s not in self.symbols]
            other = other.quantity()
        result = operation(other, mine) if reverse else operation(mine, other)
        return as_function(result, tuple(variables))

    def __add__(self, other):
        return self._operate(operator.add, other)

    def __radd__(self, other):
        return self._operate(operator.add, other, True)

    def __sub__(self, other):
        return self._operate(operator.sub, other)

    def __rsub__(self, other):
        return self._operate(operator.sub, other, True)

    def __mul__(self, other):
        return self._operate(operator.mul, other)

    def __rmul__(self, other):
        return self._operate(operator.mul, other, True)

    def __truediv__(self, other):
        return self._operate(operator.truediv, other)

    def __rtruediv__(self, other):
        return self._operate(operator.truediv, other, True)

    def __pow__(self, other):
        return self._operate(operator.pow, other)

    def __rpow__(self, other):
        return self._operate(operator.pow, other, True)

    def __neg__(self):
        return as_function(-self.quantity(), self.variable)

    def __pos__(self):
        return self

    def __abs__(self):
        return as_function(abs(self.quantity()), self.variable)

    def to(self, units: str | pint.Unit) -> SolvedFunction:
        """It in other units, a function too"""
        return as_function(self.quantity().to(units), self.variable)


_changes = itertools.count(1)


def _rounded(number, significant_figures, least=0.0):
    """sympy float `number` rounded for reading, 0 if it's below `least`"""
    import sympy

    return _digits.sympy_float(number, significant_figures) if abs(number) > least else sympy.Integer(0)


def half_difference(above: SolvedFunction, below: SolvedFunction) -> SolvedFunction:
    """Half of ``above - below``, two solutions of the same equations with
    a value raised and lowered by its uncertainty: how the solution
    changes with that value. In closed form if both are; else one numeric
    function, with its derivatives, under a name of its own. That one is 0
    where the two differ by rounding only, as at a boundary where the
    solution is given."""
    import numpy as np

    if above.symbolic and below.symbolic:
        return SolvedFunction("change", above.variable, above.units, expression=(above.expression - below.expression)/2)
    can_be_complex = above.complex or below.complex

    def evaluate(*x):
        up, down = above._numbers(*x), below._numbers(*x)
        size = np.maximum(np.maximum(np.abs(up), np.abs(down)), max(above.largest(), below.largest()))
        return _uncertainty.settled((up - down)/2, size)

    def derivative(order):
        if isinstance(order, tuple):
            up, down = above, below
            for n, symbol in zip(order, above.symbols):
                if n:
                    up, down = up.derivative(n, symbol), down.derivative(n, symbol)
            return half_difference(up, down)
        return half_difference(above.derivative(order), below.derivative(order))

    found = SolvedFunction(f"change_{next(_changes)}", above.variable, above.units, evaluate=evaluate,
                           derivative=derivative, complex=can_be_complex)
    found.of_solutions = tuple(solutions_in(above))
    return found


def with_derivatives(expression: sympy.Basic) -> sympy.Basic:
    """`expression` with the derivatives of the numeric solutions in it
    (``Derivative(T(t), t)``) as numeric functions too"""
    import sympy

    put = {}
    for term in expression.atoms(sympy.Derivative):
        solved = getattr(term.expr.func, "kilojoule_solved", None)
        if solved is None or solved._derivative is None:
            continue
        counts = dict(term.variable_count)
        orders = [int(counts.get(a, 0)) for a in term.expr.args]
        part = solved._derivative(orders[0] if len(orders) == 1 else tuple(orders))
        put[term] = part.expression.subs(dict(zip(solved.symbols, term.expr.args)), simultaneous=True)
    return expression.xreplace(put) if put else expression


def _implemented(expression) -> bool:
    """Whether `expression` holds a numeric solution"""
    from sympy.core.function import AppliedUndef

    return any(hasattr(f.func, "_imp_") for f in expression.atoms(AppliedUndef))


def _has_special_functions(expression) -> bool:
    """Whether `expression` has a function that numpy doesn't: a Bessel
    function, erf and the like"""
    import sympy

    return any((type(f).__module__ or "").startswith("sympy.functions.special")
               for f in expression.atoms(sympy.Function))


def as_function(value: Quantity, variable: Quantity | tuple[Quantity, ...]) -> SolvedFunction:
    """`value`, a quantity whose magnitude is an expression in `variable`
    (or in some of a tuple of them), as a :class:`SolvedFunction`; a value
    with an unknown in it, or none of the variables, as it is"""
    import sympy

    from ..units import display_units

    magnitude = _unknowns._magnitude(value)
    if _unknowns.is_unknown(value) or not isinstance(magnitude, sympy.Basic):
        return value
    variables = variable if isinstance(variable, tuple) else (variable,)
    used = tuple(v for v in variables if _unknowns._magnitude(v) in magnitude.free_symbols)
    if not used and not _implemented(magnitude):
        return value
    variable = used if len(used) > 1 else (used or variables)[0]
    units = getattr(value, "units", None)
    return SolvedFunction("f", variable, units, display_units(value) or None if units is not None else None,
                          expression=magnitude, changes=_symbolic.changes_of(value))


def pde_function(name: str, variables: tuple[Quantity, ...], units: pint.Unit, display: str | None,
                 solution: Solution, orders: tuple[int, ...] | None = None) -> SolvedFunction:
    """A partial differential equation's numeric `solution`, or its
    derivative of `orders` in its two or three variables (default: the
    function itself), as a :class:`SolvedFunction`"""
    from ..units import Quantity

    own = units
    if orders is None:
        orders = (0,)*len(variables)
    for order, variable in zip(orders, variables):
        variable_units = getattr(variable, "units", None)
        if order and variable_units is not None:
            units = ((Quantity(1, units) if units is not None else 1) / Quantity(1, variable_units) ** order).units

    def derivative(more):
        total = tuple(a + b for a, b in zip(orders, more))
        if (of := solution.not_kept(total)) is not None:
            asked = " and ".join(f"{order} in {variable}" for order, variable in zip(total, solution.names))
            raise TypeError(f"{name}'s derivative of order {asked} isn't kept: its partial differential equation is "
                            f"{of}")
        return pde_function(name, variables, own, display, solution, total)

    found = SolvedFunction(name if not any(orders) else f"d{name}", variables, units,
                           display if not any(orders) else None,
                           evaluate=lambda *points: solution.evaluate(orders, *points), derivative=derivative,
                           solution=solution)
    found._state = orders
    return found


def ode_function(name: str, variable: Quantity, units: pint.Unit, display: str | None, integrated: _Integrated,
                 order: int = 0, offset: int | sympy.Basic = 0, n: sympy.Basic | None = None) -> SolvedFunction:
    """A numeric solution of an initial-value problem, or its `order`\\ th
    derivative, as a :class:`SolvedFunction`: the function whose values
    and derivatives are the integration's states `offset` on (of a
    system's, those of one of its functions), `n` of them (its order)"""
    from ..units import Quantity

    if n is None:
        n = integrated.n
    derivative_units = units
    variable_units = getattr(variable, "units", None)
    if order and variable_units is not None:
        derivative_units = (Quantity(1, units) / Quantity(1, variable_units) ** order).units if units is not None \
            else (1 / Quantity(1, variable_units) ** order).units

    def derivative(more):
        if order + more > n:
            raise TypeError(f"{name}'s derivative of order {order + more} isn't kept: its differential "
                            f"equation is of order {n}")
        return ode_function(name, variable, units, display, integrated, order + more, offset, n)

    state = offset + order if order < n else None
    if state is not None:
        def evaluate(x):
            return integrated.value(x, state)
    else:
        def evaluate(x):
            return integrated.value(x, offset + n - 1, slope=True)

    found = SolvedFunction(name if not order else f"d{order}{name}", variable, derivative_units,
                           display if not order else None, evaluate=evaluate, derivative=derivative,
                           start=integrated.x0, complex=integrated.complex)
    found._integrated, found._state = integrated, state
    return found


class _Integrated:
    """A numeric solution of an initial-value problem: integrated from its
    initial point as far as it's evaluated, either way, and kept

    :param rhs: ``rhs(x, y)``, the derivative of the state ``y = [F, F',
        ..., F^(n-1)]``. With a complex number in the initial state,
        the state is complex
    """

    def __init__(self, rhs, x0, y0, n):
        import numpy as np

        self.rhs = rhs
        self.x0 = float(x0)
        self.complex = any(map(_complex.is_complex, y0))
        self.y0 = np.array(y0, dtype=complex if self.complex else float)
        self.n = n
        self.pieces = {1: [], -1: []}
        """each way, ``(start, end, dense solution)``, away from `x0`"""
        self.edges = {1: (self.x0, self.y0), -1: (self.x0, self.y0)}
        self.sizes = np.abs(self.y0)
        """the largest size of each state, over the steps taken"""
        self.atol = 1e-12 * max(1.0, float(np.max(np.abs(self.y0))) if n else 1.0)

    def _cover(self, low, high):
        import numpy as np
        from scipy.integrate import solve_ivp

        def parts(y):  # the integrator takes real numbers
            return np.concatenate([y.real, y.imag]) if self.complex else y

        def whole(y):
            return y[:self.n] + 1j*y[self.n:] if self.complex else y

        def rhs(x, y):
            with np.errstate(all="ignore"):
                slopes = np.asarray(self.rhs(x, whole(y)))
            if not np.all(np.isfinite(slopes)):  # the integrator would go on trying, without end
                raise ValueError(f"the differential equation has no finite value at {float(x):g}, as where it "
                                 "divides by zero")
            if not self.complex and _complex.is_complex(slopes := _complex.settled(slopes)):
                raise ValueError(f"the differential equation has a complex value at {float(x):g}")
            return parts(slopes)

        for way, target in ((1, high), (-1, low)):
            edge, y = self.edges[way]
            if (target - edge) * way <= 0:
                continue
            # a little past it, so a search nearby doesn't integrate again each step
            reach = target + way * 0.25 * abs(target - self.x0)
            result = solve_ivp(rhs, (edge, reach), parts(y), method="LSODA", dense_output=True, rtol=1e-10,
                               atol=self.atol)
            end = float(result.t[-1])
            if result.t.size > 1:
                _sources.record_software("SciPy", "solving differential equations")
                states = whole(result.y)
                self.pieces[way].append((edge, end, lambda x, solution=result.sol: whole(solution(x))))
                self.edges[way] = (end, states[:, -1])
                self.sizes = np.maximum(self.sizes, np.max(np.abs(states), axis=1))
            if (target - end) * way > 0:
                raise ValueError(f"the differential equation couldn't be integrated past {end:g} "
                                 f"({result.message})")

    def largest(self, k):
        """The largest size of state `k` so far; 0 for ``None``, a slope
        worked out from the equations"""
        return 0.0 if k is None else float(self.sizes[k])

    def value(self, x, k=0, slope=False):
        """State `k` of the solution at `x`, an array: for a single
        equation, its `k`\\ th derivative; with `slope`, the derivative of
        state `k` instead, from the equations"""
        import numpy as np

        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError("a solved function is evaluated at finite values of its variable")
        flat = x.reshape(-1)
        if flat.size:
            self._cover(min(flat.min(), self.x0), max(flat.max(), self.x0))
        out = np.full(flat.shape, np.nan)
        states = np.full((self.n, flat.size), np.nan, dtype=self.y0.dtype)
        at_start = flat == self.x0
        states[:, at_start] = self.y0[:, None]
        for way in (1, -1):
            for start, end, solution in self.pieces[way]:
                low, high = min(start, end), max(start, end)
                mask = (flat >= low) & (flat <= high) & ~at_start & np.isnan(states[0])
                if mask.any():
                    states[:, mask] = solution(flat[mask]).reshape(self.n, -1)
        if not slope:
            out = states[k]
        else:
            out = np.array([self.rhs(xi, states[:, i])[k] for i, xi in enumerate(flat)])
        return out.reshape(x.shape)


# ---------------------------------------------------------------- integrals


_INTEGRAL = ("kj.Integral(f, (t, a, b)) is the integral of f from t = a to b; kj.Integral(f, t), with no "
             "limits, is a function of t, 0 at t = 0")


def Integral(f: Any, limits: Any) -> Any:
    """The integral of a function over an independent variable::

        kj.Integral(f, (t, a, b))     # from t = a to t = b: a value
        kj.Integral(f, t)             # a function of t, zero at t = 0
        kj.Integral(u, y)             # of a field u(x, y): its antiderivative in y, x held

    A definite integral of known values is worked out numerically. One
    with an unknown in it (in the function, or in a limit) is left for
    the solver, as one side of an equation. It's shown as an integral
    sign with its limits.

    A known field of several variables, integrated over one of them with
    no limits, gives an expression of them all: its antiderivative with
    the others held, to which a function of the others can be added, as
    when a stream function is found from a velocity.

    :param f: what's integrated: a quantity, or an expression of the
        variable and of unknown or solved functions of it
    :param limits: the variable and its limits, ``(t, a, b)``; or the
        variable alone, from :func:`Variable`
    :returns: the integral: a value, a function, or an expression for the
        solver
    """
    import sympy

    if isinstance(limits, tuple):
        if len(limits) != 3:
            raise TypeError(_INTEGRAL)
        variable, low, high = limits
    else:
        variable, low, high = limits, None, None
    symbol, variable_units = _variable_parts(variable, "kj.Integral(f, (t, a, b))'s t")
    if isinstance(f, (Differential, _Power)):
        raise TypeError(_INTEGRAL + "; its integrand is a value, not a differential: the dt is the t")
    changes = f.changes if isinstance(f, SolvedFunction) else _symbolic.changes_of(f)
    several = f.variables if isinstance(f, SolvedFunction) and len(f.variables) > 1 else ()
    if isinstance(f, SolvedFunction):
        if several and symbol not in f.symbols:
            raise TypeError(f"{f.name} is a function of {_listed(f.symbols)}, not {symbol}")
        f = f.quantity()
    magnitude = sympy.sympify(_unknowns._magnitude(f))
    f_units = getattr(f, "units", None)
    units = _product_units(f_units, variable_units)
    if low is None:
        if several:
            raise TypeError(f"the integral of a function of {_listed(_unknowns._magnitude(v) for v in several)} takes "
                            f"limits: kj.Integral(f, ({symbol}, a, b))")
        if _unknowns.is_unknown(f):
            raise TypeError("kj.Integral(f, t), with no limits, is a function of t once f is known: f has an "
                            "unknown in it. Give limits, kj.Integral(f, (t, a, b)), or write it after the "
                            "unknown is solved")
        if any(isinstance(other, _CLASSES[0]) and other != symbol for other in magnitude.free_symbols):
            return _held_antiderivative(magnitude, symbol, units, changes)
        return _antiderivative(magnitude, variable, f_units, units, changes)
    a = argument(low, variable, "kj.Integral(f, (t, a, b))'s a")
    b = argument(high, variable, "kj.Integral(f, (t, a, b))'s b")
    a, b = sympy.sympify(a), sympy.sympify(b)
    if _unknowns.is_unknown(f) or not (a.is_number and b.is_number):
        # a side of an equation for the solver
        integral = sympy.Integral(magnitude, (symbol, a, b))
        if not _unknowns.is_unknown(f) and not _implemented(magnitude):
            worked = _worked_out(lambda: integral.doit())
            if worked is not None and not worked.has(sympy.Integral):
                integral = worked
                _sources.record_software("SymPy", "integrals")
        found = _unknowns._with_units(integral, units)
        if changes and units is not None:  # an integral changes by the integral of the change
            _symbolic.attach(found, _symbolic.each(changes, lambda change: sympy.Integral(change, (symbol, a, b))))
        return found
    if several:
        return _over_one(magnitude, symbol, float(a), float(b), several, f_units, units, changes)
    a, b = _complex.number(a), _complex.number(b)
    value = _quad(magnitude, symbol, a, b)
    from ..units import Quantity

    found = value if units is None else Quantity(value, units)
    if changes and _complex.is_complex(value):
        _uncertainty.not_followed(found)
    elif _uncertainty.tracking() and not _complex.is_complex(value) and math.isfinite(value):
        with _symbolic.guarded("an integral"):
            parts = [(1, _symbolic.each(changes, lambda change: _quad(sympy.sympify(change), symbol, a, b)))]
            # a limit's own uncertainty: the integrand there times it
            for limit, at, sign in ((high, b, 1), (low, a, -1)):
                moved = _point_changes(limit, variable)
                if moved:
                    parts.append((sign*float(magnitude.subs(symbol, at)), moved))
            spread = _symbolic.as_spread(_symbolic.plus(parts))
            if spread is not None:
                found = _uncertainty.attach(_package.dimensionless(found) if units is None else found, spread)
    return found


def _product_units(f_units, variable_units):
    """The units of an integral: the integrand's times the variable's"""
    if variable_units is None:
        return f_units
    from ..units import Quantity

    return (Quantity(1, f_units) * Quantity(1, variable_units)).units if f_units is not None else variable_units


def _worked_out(work):
    """``work()``'s sympy result within the solver's time limit, or ``None``"""
    from . import solver

    outcome = solver._timed(lambda: {"result": work()})
    if outcome is None or "error" in outcome:
        return None
    return outcome["result"]


def _quad(magnitude, symbol, a, b) -> float | complex:
    """The integral of `magnitude`, an expression in `symbol`, from `a` to
    `b`, worked out numerically; along the straight line between two
    complex numbers"""
    import numpy as np
    import sympy
    from scipy.integrate import quad

    if solutions_in(magnitude):
        if (limit := _without_limit(magnitude, symbol, a, b)) is not None:
            return limit
        function = sympy.lambdify(symbol, magnitude, ["scipy", "numpy"])
        return float(_on_grids(function, a, b, solutions_in(magnitude)))
    _sources.record_software("SciPy", "integrals")
    function = sympy.lambdify(symbol, magnitude, "numpy")
    if _complex.is_complex(a) or _complex.is_complex(b) or not _complex.is_real(magnitude):
        def along(s, part):
            return getattr(complex(function(a + s*(b - a))), part)

        # each part to a share of the whole: one that is 0 has nothing to be a share of
        sizes = np.abs([complex(function(a + s*(b - a))) for s in np.linspace(0.0, 1.0, 9)[1:-1]])
        limit = 1e-11 * max(np.max(sizes[np.isfinite(sizes)], initial=0.0), 1e-290)
        return (b - a) * complex(*(quad(along, 0.0, 1.0, args=(part,), epsabs=limit, epsrel=1e-10, limit=200)[0]
                                   for part in ("real", "imag")))

    def at(x):
        return float(_complex.settled(function(x)))

    value, _ = quad(at, a, b, epsabs=0.0, epsrel=1e-10, limit=200)
    return value


def solutions_in(function: SolvedFunction | sympy.Basic) -> list:
    """The numeric solutions of partial differential equations in solved
    function `function`, or in an expression: ``(solution, its variables)``
    for each"""
    from sympy.core.function import AppliedUndef

    found = {}
    for term in getattr(function, "expression", function).atoms(AppliedUndef):
        solved = getattr(term.func, "kilojoule_solved", None)
        if solved is None:
            continue
        for solution, of in [(solved.solution, solved.variables)] if solved.solution is not None else solved.of_solutions:
            found[id(solution)] = solution, of
    return list(found.values())


def _without_limit(magnitude, symbol, a, b):
    """The integral of `magnitude` from `a` to `b` if it's infinite, with a
    warning, or else ``None``

    It is along a side of a steady field, of the slope across that side, up
    to a corner where the function jumps from that side's value to the
    next one's: the slope then goes as 1/(the distance to the corner).
    """
    import numpy as np
    import sympy
    from sympy.core.function import AppliedUndef

    from . import field, pde

    signs, message = set(), ""
    for term in magnitude.atoms(AppliedUndef):
        solved = getattr(term.func, "kilojoule_solved", None)
        if solved is None or not isinstance(solved.solution, field.Field):
            continue
        fixed = [i for i, arg in enumerate(term.args) if arg.is_number]
        if len(fixed) != 1:
            continue
        across = fixed[0]
        if solved._state != ((1, 0) if across == 0 else (0, 1)):
            continue
        sides, others = solved.solution.problem.sides, 1 - across
        for ends, values in solved.solution.jumps():
            corner = [pair[end].at for pair, end in zip(sides, ends)]
            if not math.isclose(float(term.args[across]), corner[across], rel_tol=1e-9, abs_tol=1e-12):
                continue
            for limit in (a, b):
                if not math.isclose(float(term.args[others].subs(symbol, limit)), corner[others], rel_tol=1e-9,
                                    abs_tol=1e-12):
                    continue
                times = sympy.lambdify(symbol, sympy.diff(magnitude, term), ["scipy", "numpy"])
                with np.errstate(all="ignore"), _uncertainty.quietly():
                    size = float(times(limit))
                if size == 0:
                    continue
                signs.add(math.copysign(1.0, size*(values[across] - values[others])*(1 if ends[across] else -1)*(b - a)))
                side, end = (f"{solved.solution.names[i]} = {_digits.as_text(corner[i], 4)}{solved.solution.units[i]}"
                             for i in (across, others))
                message = message or (
                    f"the integral of {solved.solution.name}'s slope along the side at {side} is infinite: at its "
                    f"corner, {end}, {solved.solution.name} jumps to the next side's value, and its slope has no limit. "
                    "End the integral a little before the corner, or give one side a value that changes along it to "
                    "meet the other's")
    if not signs:
        return None
    if not _uncertainty.trying() and not _uncertainty.perturbing():
        pde.warn_infinite(message)
    return math.inf*signs.pop() if len(signs) == 1 else math.nan


def _on_grids(function, a, b, solutions):
    """:func:`_panels` for a `function` with partial differential
    equations' `solutions` in it, with a warning where their grids are too
    coarse for the integral itself: what one is too coarse for at a time or
    a place may hardly matter to it"""
    import numpy as np

    from . import pde

    _sources.record_software("NumPy", "integrals")
    with _uncertainty.quietly():
        found = _panels(function, a, b)
    compared = [solution for solution, _ in solutions if solution.coarse is not None]
    if compared and not _uncertainty.trying() and not _uncertainty.perturbing():
        with _uncertainty.quietly(), pde.halved():
            apart = np.max(np.abs(_panels(function, a, b) - found))
        size = np.max(np.abs(found))
        if apart > pde.COARSE*size:
            pde.warn_coarse(f"an integral with {compared[0].name}", float(apart/size) if size else 1.0, compared[0])
    return found


def _panels(function, a, b):
    """The integral of `function`, which takes an array, from `a` to `b`,
    by Gauss's rule on panels of an angle: ``x = a + (b - a)(1 - cos
    angle)/2``. That makes a smooth integrand of a flux just after a sudden
    change, which goes as ``1/sqrt(t)``. The panels are halved until the
    result stays the same; an integrand that gives a row of values gives an
    integral for each row."""
    import numpy as np

    nodes, weights = np.polynomial.legendre.leggauss(4)
    before = None
    for n in (32, 64, 128, 256, 512):
        half = np.pi/n/2
        angle = ((2*np.arange(n) + 1)[:, None] + nodes)*half
        x = (a + (b - a)*np.sin(angle/2)**2).ravel()  # (1 - cos)/2, without the rounding of a small angle's
        values = np.asarray(function(x), dtype=float)
        found = np.sum(np.broadcast_to(values, (*values.shape[:-1], x.size) if values.ndim else x.size)
                       * (half*(b - a)/2*np.sin(angle)*weights).ravel(), axis=-1)
        if before is not None and np.all(np.abs(found - before) <= 1e-8*np.max(np.abs(found), initial=0.0)):
            break
        before = found
    return found


def _over_one(magnitude, symbol, a, b, variables, f_units, units, changes):
    """The integral over one variable, from `a` to `b`, of a function of
    several: a function of the others

    :param changes: how `magnitude` changes with each cause of its
        uncertainty
    """
    import numpy as np
    import sympy

    left = tuple(v for v in variables if _unknowns._magnitude(v) != symbol)
    symbols = [_unknowns._magnitude(v) for v in left]
    function = sympy.lambdify([*symbols, symbol], magnitude, ["scipy", "numpy"])

    def evaluate(*points):
        points = [np.asarray(p, dtype=float)[..., None] for p in points]
        return _on_grids(lambda x: np.broadcast_to(function(*points, x), (*np.broadcast_shapes(
            *(p.shape[:-1] for p in points)), x.size)), a, b, solutions_in(magnitude))

    def moved():
        return _symbolic.each(changes, lambda change: _over_one(sympy.sympify(change), symbol, a, b, variables, f_units,
                                                                 units, None).expression)

    found = SolvedFunction("Integral", left if len(left) > 1 else left[0], units, evaluate=evaluate, how="integrated",
                           changes=moved if changes else None)
    found.of_solutions = tuple(solutions_in(magnitude))
    return found


def _held_antiderivative(magnitude, symbol, units, changes=None):
    """``kj.Integral(f, y)`` of a field of several variables: its
    antiderivative in `symbol` with the others held, an expression of
    them all, with no constant added

    :raises TypeError: if sympy finds no closed form in time
    """
    import sympy

    def integrated(expression):
        worked = _worked_out(lambda: sympy.integrate(sympy.sympify(expression), symbol))
        if worked is None or worked.has(sympy.Integral):
            raise TypeError(f"no antiderivative in {symbol} was found for this field: give limits, "
                            f"kj.Integral(f, ({symbol}, a, b))")
        return worked

    found = _unknowns._with_units(integrated(magnitude), units)
    _sources.record_software("SymPy", "integrals")
    if changes and units is not None:  # an integral changes by the integral of the change
        with _symbolic.guarded("an integral"):
            _symbolic.attach(found, _symbolic.each(changes, integrated))
    return found


def _antiderivative(magnitude, variable, f_units, units, changes=None):
    """``kj.Integral(f, t)``: the integral of `magnitude` from 0 to t, a
    :class:`SolvedFunction`; in closed form if sympy finds one in time

    :param changes: how `magnitude` changes with each cause of its
        uncertainty: the integral changes by their integrals, worked out
        when they're first needed
    """
    import numpy as np
    import sympy

    symbol = _unknowns._magnitude(variable)

    def integrated():
        return _symbolic.each(given, lambda change: _antiderivative(sympy.sympify(change), variable, f_units,
                                                                     units).expression)

    given, changes = changes, integrated if changes else None
    if not _implemented(magnitude):
        dummy = sympy.Dummy("s")
        worked = _worked_out(lambda: sympy.integrate(magnitude.subs(symbol, dummy), (dummy, 0, symbol)))
        if worked is not None and not worked.has(sympy.Integral):
            _sources.record_software("SymPy", "integrals")
            return SolvedFunction("Integral", variable, units, expression=worked, changes=changes)

    def evaluate(x):
        x = _complex.settled(x, part=0)
        values = [_quad(magnitude, symbol, 0.0, _complex.number(xi)) for xi in x.reshape(-1)]
        return np.array(values).reshape(x.shape)

    integrand = SolvedFunction("f", variable, f_units, expression=magnitude)

    def derivative(order):
        return integrand if order == 1 else integrand.derivative(order - 1)

    return SolvedFunction("Integral", variable, units, evaluate=evaluate, derivative=derivative, start=0.0,
                          how="integrated", changes=changes, complex=not _complex.is_real(magnitude))
