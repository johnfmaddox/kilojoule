"""Unknowns in ``%%kilojoule`` (incremental development).

A showcalc cell keeps going past a name that isn't defined yet. The name
becomes an *unknown*, shown highlighted wherever it appears, and every
line that uses it gives an unknown of its own: ``h = c_p*(T_2 - T_1)``
with ``T_2`` undefined makes ``h`` an unknown that depends on ``T_2``.
The cell ends with a list of its unknowns, with close matches for likely
typos.

An unknown is a pint Quantity whose magnitude is a sympy symbol, so
arithmetic, unit conversion and dimension checks work on it. Its units
come from an explicit declaration (``T_s = Unknown("degC")``), from the
right side of the line that made it, or from its name: a name that
starts like a column of the ``states`` table (``T_s``, ``h_2``) has that
column's units. A name with none of these is a plain sympy symbol, and a
line that adds it to a quantity can't be worked out; its target is still
an unknown.

Unknowns never become ordinary values in the notebook's namespace, so
that running a cell again gives the same result: they live in a
:class:`Registry` kept for that namespace, so a plain cell that uses one
gets ``NameError`` as usual. A name that held a value from an earlier run
and is now an unknown is removed from the namespace, with a note.

Each statement runs with :class:`LenientLocals` as its local namespace.
Python looks a top-level name up there before the cell's globals, so an
undefined name can be given an unknown without changing Python's
``NameError`` anywhere else. Names in nested scopes (a generator, a
lambda) look in the globals directly; for those the ``NameError`` names
the missing name, and the statement is evaluated again with an unknown in
the globals for as long as it runs.

A table entry works the same way. ``T[2] = T[1] + dT`` with ``dT``
undefined makes the entry ``T[2]`` an unknown, in the column's units,
and leaves the table as it is: nothing is added to it, and a value it
held from an earlier run is removed, with a note. Cell code that reads
an entry the table doesn't have (``T[5]``) gets an unknown too. Code
outside the cell (``states.fix`` looking for a state's properties) still
gets ``KeyError``.

A name that isn't defined and is only used with an index (``cp[3]``)
is a family of unknowns, one for each index: ``cp[3]`` is an unknown of
its own, in the units the name gives, and ``h[4] = cp[3]*dT`` with ``h``
undefined makes ``h[4]`` one. Nothing is created for the name itself.

A known value for such an element is different (*auto
columns*): ``cp[3] = 4.18*kJ/kg/K`` with ``cp`` undefined adds a ``cp``
column to the notebook's ``states`` table, binds ``cp`` to it and stores
the value, with a note at the end of the cell that gives the line plain
Python needs instead. :func:`reset` (``setup()``) takes the column away
again, so running the notebook from the top starts clean.

``x = ...`` is a *placeholder*: ``x`` is an unknown with
nothing to calculate it from, listed as still to do, in the units of a
unit comment (``Wdot_T = ...   # [MW]``) or else those its name gives.
The student version of a notebook asks for its answers this way
(:mod:`kilojoule.assignments`). Plain Python binds ``Ellipsis``.

Every unknown a line makes keeps that line's right side, as written and
worked out with the unknowns as symbols where that's possible, for the
solver: ``h = c_p*(T_2 - T_1)`` is an equation in
``h`` and ``T_2``.

``%%kilojoule --strict``, or the ``display.strict`` setting, turns all of
this off.
"""

from __future__ import annotations

import ast
import builtins
import contextvars
import difflib
import numbers
import logging
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np
from collections.abc import Callable, Collection

from .. import _complex
from .._tensors import _index, _matrix
from .._uncertainty import _digits, _infer
from . import indices

if TYPE_CHECKING:
    from ..units import Quantity
    import sympy
    import types
    from .._tensors._matrix import MixedArray
    from ..organization._columns import Column, SpeciesKey
    from ..organization._processes import DifferenceColumn, FlowColumn, ProcessColumn
    from .solver import Relation

logger = logging.getLogger(__name__)

# names an unknown's units can come from that aren't states columns: the
# energy and power columns' units
_ENERGY_NAMES = {"Q": "X", "W": "X", "E": "X", "Qdot": "Xdot", "Wdot": "Xdot", "Edot": "Xdot"}
# columns that don't hold quantities
_NOT_QUANTITIES = frozenset({"phase"})


def _sympy():
    import sympy

    return sympy


_CLASSES = None
#: an unnamed unknown's ``dummy_index`` -> the number it prints with
_PRINTED = {}


def _classes():
    """``(UnknownSymbol, UnknownDummy, UnknownElement, UnknownNamed)``: sympy's ``Symbol`` and ``Dummy``
    as kiloJoule's unknowns, so a notebook's own sympy symbols
    (``x, y = symbols('x y')``) are never taken for one. Made when first
    needed, so sympy loads only when there is an unknown."""
    global _CLASSES
    if _CLASSES is None:
        sympy = _sympy()

        class UnknownSymbol(sympy.Symbol):
            """An unknown named after its variable"""

        class UnknownDummy(sympy.Dummy):
            """``Unknown(...)`` before it's assigned to a name"""

            def _sympystr(self, printer):
                from .. import display

                if display._in_calculations.get():
                    return f"_{self.name}"  # a %%kilojoule cell names its unknowns, and shows the rest as sympy does
                # numbered in the order they're first printed, so that two in one expression can be told apart
                return f"_{self.name}{_PRINTED.setdefault(self.dummy_index, len(_PRINTED) + 1)}"

        class UnknownElement(UnknownSymbol):
            """An element of an unknown vector or matrix, ``d[1]``, with its
            name and its index"""

        class UnknownNamed(UnknownSymbol):
            """``Unknown(..., name=...)`` before it's assigned to a name: a
            class of its own, so that it's a declaration as an unnamed one
            is, and the unknown of that name in a cell never is"""

        _CLASSES = (UnknownSymbol, UnknownDummy, UnknownElement, UnknownNamed)
    return _CLASSES


def element_symbol(base: str, index: int | tuple[int, int], can_be_complex: bool = False) -> sympy.Basic:
    """The symbol of element `index` of unknown vector or matrix `base`,
    ``d[1]``"""
    shown = ",".join(str(i) for i in index) if isinstance(index, tuple) else str(index)
    symbol = _classes()[2](f"{base}[{shown}]", **_complex.assumptions(can_be_complex))
    symbol.kilojoule_base, symbol.kilojoule_index = base, index
    symbol.kilojoule_declaration = None
    return symbol


def _symbol(name, can_be_complex=False):
    """The unknown symbol named `name`, with no declaration: sympy keeps
    one symbol per name, so it may still hold the guess and bounds an
    earlier ``Unknown(...)`` or ``Design(...)`` of that name gave it"""
    symbol = _classes()[0](name, **_complex.assumptions(can_be_complex))
    symbol.kilojoule_declaration = None
    return symbol


def _unknown_symbols(magnitude) -> set:
    if _CLASSES is None:
        return set()  # none has been made
    classes = _CLASSES
    return {s for s in magnitude.free_symbols if isinstance(s, classes)}


def _unknown_functions(magnitude) -> set:
    """kiloJoule's unknown functions applied in `magnitude`, ``T(t)`` or
    ``T(0)`` (``Unknown(units, of=t)``)"""
    from . import calculus

    if calculus.FunctionQuantity is None:
        return set()  # none has been made
    from sympy.core.function import AppliedUndef

    return {a for a in magnitude.atoms(AppliedUndef) if getattr(a.func, "kilojoule", None) is True}


def _magnitude(value):
    try:
        return getattr(value, "magnitude", value)
    except Exception:
        return value


def is_unknown(value: Any) -> bool:
    """Whether `value` holds an unknown: a sympy expression with one of
    kiloJoule's unknown symbols in it, alone or as a quantity's magnitude

    Never loads sympy: until an unknown is made, nothing can be one.
    """
    from . import calculus

    if isinstance(value, _index.Indexed):
        value = value.array
    if _CLASSES is None and calculus.FunctionQuantity is None:
        # no unknown has been made
        return False
    from sympy import Basic

    magnitude = _magnitude(value)
    if _holds_objects(magnitude):
        return any(is_unknown(item) for _, item in _matrix.elements(magnitude))
    return isinstance(magnitude, Basic) and bool(_unknown_symbols(magnitude) or _unknown_functions(magnitude))


def _holds_objects(magnitude) -> bool:
    """Whether `magnitude` is an array that can hold an unknown: one of
    objects, or of elements with units of their own"""
    return isinstance(magnitude, _matrix.MixedArray) or (
        isinstance(magnitude, np.ndarray) and magnitude.dtype == object and magnitude.ndim > 0)


def is_vector(value: Quantity | float | MixedArray | sympy.Basic | None) -> bool:
    """Whether `value` is an unknown vector or matrix: an array with an
    unknown in it"""
    return _holds_objects(_magnitude(value)) and is_unknown(value)


def _is_vector_entry(entry) -> bool:
    return entry is not None and _holds_objects(_magnitude(entry.value))


def _unnamed_functions(value) -> list:
    """The unknown functions in vector `value` that have no name:
    ``Unknown(units, of=t)`` written in ``kj.vector([...])`` itself"""
    found = []
    for _, item in _matrix.elements(_magnitude(value)):
        part = _magnitude(item)
        found += [f for f in (_unknown_functions(part) if hasattr(part, "atoms") else ())
                  if getattr(f.func, "kilojoule_dummy", False)]
    return found


def holds_functions(value: Any) -> bool:
    """Whether `value` is a vector or matrix with an unknown function in an
    element: ``kj.vector([x_1, x_2])`` of two ``Unknown(units, of=t)``"""
    magnitude = _magnitude(value)
    if not _holds_objects(magnitude):
        return False
    return any(hasattr(part := _magnitude(item), "atoms") and _unknown_functions(part)
               for _, item in _matrix.elements(magnitude))


def contains_unknown(value: Any) -> bool:
    """Whether `value`, or an item of a tuple or list it is, holds an unknown"""
    if isinstance(value, (tuple, list)):
        return any(contains_unknown(item) for item in value)
    return is_unknown(value)


def unknown_names(value: Any) -> set:
    """The names of the unknowns `value` depends on"""
    if isinstance(value, (tuple, list)):
        return set().union(*(unknown_names(item) for item in value)) if value else set()
    if not is_unknown(value):
        return set()
    if isinstance(value, _index.Indexed):
        value = value.array
    magnitude = _magnitude(value)
    if _holds_objects(magnitude):
        return set().union(*(unknown_names(item) for _, item in _matrix.elements(magnitude)))
    # an element of a vector, d[1]: the vector
    return ({getattr(symbol, "kilojoule_base", symbol.name) for symbol in _unknown_symbols(magnitude)}
            | {applied.func.__name__ for applied in _unknown_functions(magnitude)})


@dataclass(frozen=True)
class Declaration:
    """What ``Unknown(...)`` says about an unknown besides its units: a
    starting guess and bounds for the solver. Each is
    in the unknown's units (a temperature in K or °R, shown in °C or °F),
    or a plain number for an unknown with no units."""

    guess: object = None
    low: object = None
    """the lower bound, or ``None`` for none"""
    high: object = None
    """the upper bound, or ``None`` for none"""
    values: tuple | None = None
    """for a design variable from a list, the values allowed"""
    design: bool = False
    """whether ``Design(...)`` made it: a variable the optimizer picks,
    which the equations leave free"""
    complex: bool = False
    """whether its value can be a complex number"""


def Unknown(units: str | None = None, *, name: str | None = None, guess: Quantity | float | None = None,
            bounds: Sequence | None = None, of: Quantity | tuple[Quantity, ...] | None = None,
            size: int | tuple[int, int] | None = None, complex: bool = False) -> Quantity | sympy.Symbol:
    """Declare an unknown quantity, with the units to find it in::

        T_s = Unknown("degC")
        T_s = Unknown("degC", guess=25, bounds=(0, None))

    In a ``%%kilojoule`` cell, later lines show it as a symbol, marked as
    unknown, and the cell lists it at the end. The solver finds its value
    from the cell's equations. `guess` says where to start looking, and
    picks between solutions: the one nearest it. `bounds` is the range
    the value must be in. It works in plain Python too, with
    ``kj.solve()``.

    :param units: its units, such as ``"kJ/kg"``. A temperature in
        ``"degC"`` or ``"degF"`` is an absolute temperature shown in that
        unit, as a table's are. ``None`` is a symbol with no units
    :param name: the name its symbol has until it's assigned to one
        (default: none, and it prints as ``_unknown1``, ``_unknown2`` and
        so on). Assigned to a name, as in ``L = Unknown("m", name="L")``,
        it's the unknown of that name, in a ``%%kilojoule`` cell and for
        ``kj.solve()``: the name it's assigned to is the one used, also
        when `name` is another
    :param guess: where to start looking: a quantity, or a number in
        `units`
    :param bounds: the range it must be in, ``(low, high)``: each a
        quantity, a number in `units`, or ``None`` for no limit on that
        side
    :param of: an independent variable from :func:`Variable`, which makes
        this an unknown function of it, for an equation with its
        derivatives: ``kj.d(T)/kj.d(t)``. ``T(t_0)`` is its value at a
        point, and `guess` and `bounds` are for its values. Several of
        them make a vector of unknown functions,
        ``kj.vector([x_1, x_2])``, for ``kj.d(X)/kj.d(t) == A @ X``
    :param size: a number of elements, for an unknown vector, or
        ``(rows, columns)`` for a matrix, as an equation such as
        ``K @ d == F`` needs. `guess` and `bounds` are for each element.
        In a ``%%kilojoule`` cell ``d`` can go undeclared: its size and
        units come from ``K`` and ``F``
    :param complex: whether its value can be a complex number, as a
        potential flow's stagnation point ``z`` can. The solver then keeps
        complex solutions, which it otherwise leaves out, and gives an
        unknown function in complex exponentials rather than sines and
        cosines. `guess` can be complex too; there are no `bounds`, since
        complex numbers have no order
    :returns: the unknown, to calculate with
    :raises TypeError: for a guess or a bound that isn't one number or
        quantity, or whose units don't fit `units`, an `of` that isn't
        an independent variable, or `bounds` for a complex unknown
    :raises ValueError: for one that isn't finite, bounds that aren't low
        below high, or a guess outside them
    """
    declaration = None
    if guess is not None or bounds is not None or complex:
        declaration = _declaration(units, guess, bounds, bool(complex))
    if size is not None:
        return _unknown_vector(units, name, size, of, declaration)
    if of is not None:
        from . import calculus

        return calculus.unknown_function(units, name, of, declaration)
    _, dummy_class, _, named_class = _classes()
    assumptions = _complex.assumptions(complex)
    symbol = named_class(name, **assumptions) if name else dummy_class("unknown", **assumptions)
    # sympy keeps one symbol per name, so a named one takes the latest
    # declaration, or none
    symbol.kilojoule_declaration = declaration
    return _with_units(symbol, units)


def _unknown_vector(units, name, size, of, declaration):
    """``Unknown(units, size=3)``'s array of unknowns"""
    if of is not None:
        raise TypeError("Unknown(...) takes size= or of=, not both. For a vector of unknown functions, declare "
                        "each with of=, x_1 = Unknown('units', of=t), and make the vector of them, "
                        "kj.vector([x_1, x_2])")
    sizes = size if isinstance(size, tuple) else (size,)
    if not 1 <= len(sizes) <= 2 or any(
            isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1 for n in sizes):
        raise TypeError(f"size= is a vector's number of elements, or a matrix's (rows, columns); not {size!r}")
    symbols = np.empty(sizes, dtype=object)
    for index in np.ndindex(*sizes):
        both = declaration is not None and declaration.complex
        symbol = _classes()[1]("unknown", **_complex.assumptions(both)) if not name else element_symbol(
            name, index[0] if len(index) == 1 else index, both)
        symbol.kilojoule_declaration = declaration
        symbols[index] = symbol
    return _matrix.mark(_with_units(symbols, "" if units is None else units))


def Design(units: str | None = None, *, name: str | None = None, bounds: tuple | None = None,
           values: Sequence | Quantity | None = None,
           guess: Quantity | float | None = None) -> Quantity | sympy.Symbol:
    """Declare a design variable: one the optimizer picks, within a range
    or from a list::

        r_p = Design(bounds=(2, 30))
        D = Design("in", values=[0.5, 0.75, 1])

    ``kj.maximize()``, ``kj.minimize()``, ``kj.target()`` and
    ``kj.tradeoff()`` search over it. Until one does, it's an unknown, as
    :func:`Unknown` gives: later lines show it as a symbol, and the cell
    lists it at the end.

    :param units: its units, as for :func:`Unknown`
    :param name: the symbol's name, as for :func:`Unknown`
    :param bounds: the range to search, ``(low, high)``: each a quantity
        or a number in `units`. Both ends are needed
    :param values: in place of `bounds`, the values to choose from:
        numbers in `units`, or quantities; or, for a design variable with
        no units, other things, such as the names of refrigerants. At
        least two, and none twice
    :param guess: where in `bounds` to start (not with `values`)
    :returns: the design variable, to calculate with
    :raises TypeError: for neither or both of `bounds` and `values`, a
        guess with `values`, or a value or a bound that isn't one number
        or quantity, or whose units don't fit `units`
    :raises ValueError: for a range with an open end, a bound that isn't
        finite, bounds that aren't low below high, a guess outside them,
        fewer than two values, or one listed twice
    """
    if (bounds is None) == (values is None):
        raise TypeError(
            "Design(...) takes a range, bounds=(low, high), or a list of the values allowed, "
            "values=[...]" + (", not both" if bounds is not None else ""))
    if values is not None:
        if guess is not None:
            raise TypeError("guess= is a starting point within a range: Design(..., values=[...]) "
                            "tries every value, so it takes none")
        declared = Declaration(values=_design_values(units, values), design=True)
    else:
        declared = _declaration(units, guess, bounds)
        if declared.low is None or declared.high is None:
            raise ValueError("a design variable's range needs both ends: bounds=(low, high), "
                             "with no None")
        declared = Declaration(declared.guess, declared.low, declared.high, design=True)
    value = Unknown(units, name=name)
    _magnitude(value).kilojoule_declaration = declared
    return value


def _design_values(units, values) -> tuple:
    """``Design(units, values=...)``'s values, checked: each in the
    design variable's units, or, with no units, anything but a number"""
    from ..units import Quantity

    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise TypeError(f"values= takes a list of the values allowed, e.g. [1, 2, 3]; not {values!r}")
    if isinstance(values, Quantity) and units is None:
        raise TypeError(f"values= is in {values.units:~P}, but the design variable has no units: "
                        f"give them, Design('{values.units:~C}', values=...)")
    items = list(values)
    if len(items) < 2:
        raise ValueError(f"values= lists {len(items)} value{'' if len(items) == 1 else 's'}, so there's "
                         "nothing to choose: a design variable needs at least two")
    numeric = [isinstance(v, numbers.Real | Quantity) and not isinstance(v, bool) for v in items]
    if units is None and not any(numeric):
        checked = items  # names, such as refrigerants: tried one by one
    elif not all(numeric):
        wrong = next(v for v, n in zip(items, numeric) if not n)
        raise TypeError(
            f"values= mixes numbers and {wrong!r}: a design variable's values are all numbers "
            "(or quantities), or, with no units, all something else")
    else:
        checked = [_declared("a value in values=", v, units) for v in items]
    seen = []
    for given, value in zip(items, checked):
        if any(_same_value(value, other) for other in seen):
            raise ValueError(f"values= lists {given!r} twice")
        seen.append(value)
    return tuple(checked)


def _same_value(a, b) -> bool:
    try:
        return bool(a == b)
    except Exception:
        return False


def is_design(value: Quantity | float | MixedArray | sympy.Basic | None) -> bool:
    """Whether `value` is a design variable itself: what ``Design(...)``
    gave, or the name it was assigned to"""
    if not is_unknown(value):
        return False
    declared = declaration(value)
    return declared is not None and declared.design and not is_vector(value) and _magnitude(value).is_Symbol


def _declaration(units, guess, bounds, can_be_complex=False) -> Declaration:
    """``Unknown(units, guess=, bounds=, complex=)``'s :class:`Declaration`, checked"""
    low = high = None
    if can_be_complex:
        if bounds is not None:
            raise TypeError("an unknown with complex=True takes no bounds=: complex numbers have no order. "
                            "A guess= picks between solutions")
        return Declaration(None if guess is None else _declared("guess=", guess, units, True), complex=True)
    if bounds is not None:
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise TypeError(
                f"bounds= takes a pair, (low, high), with None for no bound on one side, "
                f"e.g. (0, None); not {bounds!r}")
        low, high = (None if b is None else _declared(f"the {side} bound", b, units)
                     for side, b in zip(("low", "high"), bounds))
        if low is None and high is None:
            raise ValueError("bounds=(None, None) sets no bound: leave bounds= out")
        if low is not None and high is not None and not low < high:
            raise ValueError(f"bounds=: the low bound, {_as_given(bounds[0], units)}, must be below "
                             f"the high bound, {_as_given(bounds[1], units)}")
    if guess is not None:
        given, guess = guess, _declared("guess=", guess, units)
        if (low is not None and guess < low) or (high is not None and guess > high):
            raise ValueError(f"guess= {_as_given(given, units)} is outside bounds={bounds!r}")
    return Declaration(guess, low, high)


def _as_given(value, units) -> str:
    """A guess or bound as it was written, with its units"""
    if hasattr(value, "units"):
        return f"{value.magnitude:g} {value.units:~P}"
    return f"{value} {units}" if units else f"{value}"


def _declared(what, value, units, can_be_complex=False):
    """`value`, a guess or a bound given to ``Unknown(units, ...)``, in
    the unknown's units: a quantity, or a plain number for an unknown with
    no units"""
    import math

    from pint import DimensionalityError

    from ..units import ABSOLUTE_UNITS, Quantity, mark_temperature

    if isinstance(value, bool) or not isinstance(value, numbers.Complex | Quantity) or is_unknown(value):
        raise TypeError(f"{what} must be a number or a quantity, not {value!r}")
    if not can_be_complex and _complex.is_complex(value):
        raise TypeError(f"{what} is a complex number: an unknown is a real one unless it's declared with "
                        "complex=True")
    if units is None:
        if isinstance(value, Quantity):
            if not value.dimensionless:
                raise TypeError(
                    f"{what} is in {value.units:~P}, but the unknown has no units: give them, "
                    f"Unknown('{value.units:~C}', ...)")
            value = value.to("").magnitude
        result = magnitude = value
    else:
        written = str(units)
        stored = ABSOLUTE_UNITS.get(written, written)
        quantity = value if isinstance(value, Quantity) else Quantity(value, written)
        try:
            result = quantity.to(stored)
        except DimensionalityError:
            raise TypeError(f"{what} is in {quantity.units:~P}, which doesn't convert to {written}") from None
        result = mark_temperature(result, written if written in ABSOLUTE_UNITS else None)
        magnitude = result.magnitude
    try:
        magnitude = abs(_complex.number(magnitude))
    except TypeError:
        raise TypeError(f"{what} must be one number, not {value!r}") from None
    if not math.isfinite(magnitude):
        raise ValueError(f"{what} must be finite, not {value!r}")
    return result


def declaration(value: Quantity | float | MixedArray | sympy.Basic) -> Declaration | None:
    """The :class:`Declaration` that ``Unknown(...)`` made `value` with, if
    it was given a guess or bounds"""
    from . import calculus

    if calculus.is_function(value):
        return calculus.function_declaration(value)
    if is_vector(value):
        found = (declaration(item) for _, item in _matrix.elements(_magnitude(value)))
        return next((d for d in found if d is not None), None)
    return getattr(_magnitude(value), "kilojoule_declaration", None)


def _with_units(symbol, units, display=None):
    if units is None:
        return symbol
    from ..units import ABSOLUTE_UNITS, Quantity, mark_temperature

    units = str(units)
    if units in ABSOLUTE_UNITS:
        display, units = units, ABSOLUTE_UNITS[units]
    return mark_temperature(Quantity(symbol, units), display)


def _named(name, value, can_be_complex=False):
    """An unknown named `name`, in the units of `value` (an unknown, or
    ``None`` for none)"""
    from ..units import display_units

    if is_vector(value):
        return _named_vector(name, value)
    symbol = _symbol(name, can_be_complex)
    if value is None or not hasattr(value, "units"):
        return symbol
    return _with_units(symbol, value.units, display_units(value))


def _named_vector(name, value):
    """Unknown vector (or matrix) `value` under the name `name`: each
    element that isn't known is the unknown ``name[i]``. In one declared
    with some of its elements (``kj.vector([R_1, Unknown("kN")])``) only
    those not named are."""
    from ..units import Quantity, display_units, mark_temperature

    declared = _is_dummy(value)

    def named(index, item):
        magnitude = _magnitude(item)
        if not is_unknown(item) or (declared and not isinstance(magnitude, _classes()[1])):
            return item
        symbol = element_symbol(name, index, _complex.said_complex(magnitude))
        symbol.kilojoule_declaration = getattr(magnitude, "kilojoule_declaration", None)
        return Quantity(symbol, item.units) if hasattr(item, "units") else symbol

    array = value if isinstance(value, _matrix.MixedArray) else _magnitude(value)
    items = np.empty(array.shape, dtype=object)
    for index, item in _matrix.elements(array):
        items[index] = named(index, item)
    if isinstance(array, _matrix.MixedArray):
        return _matrix.MixedArray(items)
    if not hasattr(value, "units"):
        return _matrix.mark(Quantity(items, ""))
    return _matrix.mark(mark_temperature(Quantity(items, value.units), display_units(value)))


def units_from_name(name: str) -> tuple[str | None, str | None]:
    """``(units, display)`` for an undefined name that starts like a
    ``states`` column (``T_s`` -> the T column's K, shown in degC), or
    ``(None, None)``

    The name is tried whole, then without its last ``_`` part, and so
    on; a first part's trailing digits (``T2``) are dropped. ``Q`` and
    ``W`` (``Qdot``, ``Wdot``) take the energy (power) column's units,
    and a name that starts like a column the ``processes`` table shows
    (``q_in``, ``w_net``) that column's. A name that is another quantity
    (``temperature_ratio``, ``T_ratio``) takes none.
    """
    import kilojoule
    from ..nomenclature import other_quantity

    columns = getattr(kilojoule, "states", None)
    columns = columns.dict if columns is not None else {}
    processes = getattr(kilojoule, "processes", None)
    # the names as they stand: reading ``columns`` works the differences out again, once for each name looked up
    shown = {} if processes is None else {name: processes.dict[name] for name in processes._shown}
    parts = name.split("_")
    bases = ["_".join(parts[:n]) for n in range(len(parts), 0, -1)]
    if (stripped := re.sub(r"\d+$", "", parts[0])) and stripped != parts[0]:
        bases.append(stripped)
    from .. import _setup

    kinds = _setup.name_kinds()
    for base in bases:
        if base in kinds:  # a coordinate or a length, under a preset that has them
            if other_quantity(name[len(base):]) is not None:
                return None, None  # L_ratio is no length
            return _setup.kind_units(kinds[base]), None
        # by a column's key, its full name or its symbol in the nomenclature
        column = shown.get(processes.dict.key(base)) if processes is not None else None
        if column is None:
            column = columns.get(_ENERGY_NAMES.get(base, base))
            if column is not None and _setup.leaves_out(columns.key(_ENERGY_NAMES.get(base, base))):
                column = None  # a name the preset leaves to the notebook: under dynamics h is no enthalpy
        if column is not None and base not in _NOT_QUANTITIES and column.units is not None:
            if other_quantity(name[len(base):]) is not None:
                return None, None
            return column.units, column.display_units
    return None, None


@dataclass
class Entry:
    """An unknown in a namespace's :class:`Registry`"""

    name: str
    kind: str
    """``"undefined"`` (a name nothing defines), ``"declared"``
    (``Unknown(...)``), ``"placeholder"`` (``x = ...``, still to do) or
    ``"depends"`` (calculated from unknowns)"""
    value: object
    units_from: str | None = None
    """where its units came from: ``"name"``, ``"declaration"``,
    ``"equation"``, ``"column"`` (a table entry's), ``"comment"`` (a
    placeholder's unit comment), or ``None`` for none"""
    depends: tuple = ()
    line: int | None = None
    source: str | None = None
    """the right side of the line that made it, as written: with `name`,
    the equation the solver will use"""
    expression: object = None
    """that right side worked out with the unknowns as symbols, or
    ``None`` if it couldn't be (a property lookup)"""
    column: object = None
    """for a table entry (``T[2]``), its column (a
    :class:`~kilojoule.organization.Column`)"""
    state: str | None = None
    """for a table entry, its state (``"2"``)"""
    base: str | None = None
    """for an element of an undefined name (``cp[3]``), the name"""
    index: object = None
    """for an element of an undefined name, its index"""
    declaration: Declaration | None = None
    """for a declared unknown, the guess and bounds ``Unknown(...)`` gave,
    or ``None`` if it gave neither"""
    cell: object = None
    """the run of a ``%%kilojoule`` cell that made it (a
    :class:`~kilojoule._showcalc.solver.CellRef`)"""
    stands: bool = False
    """for a vector of unknown functions, ``X = kj.vector([x_1, x_2])``:
    it stands for what it's made of, and has no unknowns of its own. A
    line with ``X`` in it is one with the functions in it."""


class Cell(str):
    """A table entry as a registry name, ``"T[2]"``, with its column and
    state"""

    column: object
    state: str

    def __new__(cls, column, state, symbol=None):
        key = getattr(column, "_key", str)
        state = key(state)
        symbol = getattr(column, "property_symbol", None) or symbol or "?"
        index = column.index_text(state) if hasattr(column, "index_text") else state
        cell = super().__new__(cls, f"{symbol}[{index}]")
        cell.column = column
        cell.state = state
        return cell

    @property
    def held(self) -> bool:
        """Whether the table has a value for it (``Delta_h[2, 3]``: or its
        states have the property)"""
        holds = getattr(self.column, "_holds", None)
        return (holds(self.state) if holds else self.state in self.column.dict) or (
            hasattr(self.column, "difference") and self.column.difference(self.state) is not None)


class Indexed(str):
    """An element of a name that isn't defined, as a registry name,
    ``"cp[3]"``, with the name and the index"""

    base: str
    index: object

    def __new__(cls, base, index):
        shown = ",".join(str(i) for i in index) if isinstance(index, tuple) else str(index)
        name = super().__new__(cls, f"{base}[{shown}]")
        name.base = base
        name.index = index
        return name


class Family:
    """What an undefined name that's only used with an index stands for:
    ``cp[3]`` gives the unknown ``cp[3]``. Nothing can be stored in it."""

    def __init__(self, session: Session, name: str) -> None:
        self.session = session
        self.name = name

    def __getitem__(self, index):
        if _index.has_index(index):
            raise TypeError(f"{self.name} isn't defined, so its size isn't known: declare it, "
                            f"{self.name} = Unknown('units', size=...)")
        if isinstance(index, (slice, list)) or contains_unknown(index):
            raise TypeError(f"{self.name} isn't defined: {self.name}[{index!r}] can't be an unknown")
        return self.session.supply(Indexed(self.name, index))

    def __setitem__(self, index, value):
        raise TypeError(f"{self.name} isn't defined")

    def __repr__(self):
        return f"<unknown {self.name}[...]>"


def _indexed_only(node) -> frozenset:
    """The names `node` uses only with an index (``cp`` in
    ``cp[3]*dT``), never alone"""
    if node is None:
        return frozenset()
    bases = {
        child.value for child in ast.walk(node)
        if isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name)
    }
    plain = {child.id for child in ast.walk(node) if isinstance(child, ast.Name) and child not in bases}
    return frozenset({base.id for base in bases} - plain)


def table_cell(container: Any, key: str | int | tuple[str | int, ...], symbol: str | None = None) -> Cell | None:
    """The :class:`Cell` that ``container[key]`` names, if `container` is
    a table column (``T[2]``) or a table with a ``(state, property)`` key
    whose column exists (``states[2, "T"]``), else ``None``

    :param symbol: the name `container` has in the notebook, for a column
        with no property symbol
    """
    from ..organization import Column, ProcessColumn, ProcessTable, QuantityTable

    container = getattr(container, "__dict__", {}).get("kilojoule_column", container)  # x, a variable too
    if isinstance(container, ProcessColumn):
        # q[2, 3], q['comp']
        parts = key if isinstance(key, tuple) else (key,)
        if len(parts) in (1, 2) and all(isinstance(k, (str, int)) and not isinstance(k, bool) for k in parts):
            return Cell(container, key, symbol)
    elif isinstance(container, Column):
        if isinstance(key, (str, int)) and not isinstance(key, bool):
            return Cell(container, key, symbol)
        # N[2, 'CO2']: a state's species
        if (isinstance(key, tuple) and len(key) == 2
                and all(isinstance(k, (str, int)) and not isinstance(k, bool) for k in key)):
            try:
                return Cell(container, key, symbol)
            except (KeyError, ValueError):
                return None
    elif isinstance(container, ProcessTable) and isinstance(key, tuple):
        # processes[2, 3, 'q'], processes['comp', 'q']
        pid, name = container._split(key) if len(key) in (2, 3) else (None, None)
        if name is not None:
            return Cell(container.dict[name], pid, name)
    elif isinstance(container, QuantityTable) and isinstance(key, tuple) and len(key) == 2:
        column = container.dict.get(str(key[1]))
        if column is not None:
            return Cell(column, key[0], str(key[1]))
    return None


#: the :class:`Session` whose statement is running, while it runs
_ACTIVE = contextvars.ContextVar("kilojoule_unknowns_session", default=None)


def _cell_session(frame):
    """The running :class:`Session`, if `frame` is the cell's own code (or
    a function the notebook defined), else ``None``"""
    session = _ACTIVE.get()
    if session is None or frame is None or frame.f_globals is not session.namespace:
        return None
    return session


def table_unknown(column: Column | DifferenceColumn | FlowColumn | ProcessColumn, state: str | SpeciesKey,
                  depth: int = 2) -> Quantity | sympy.Basic | None:
    """The unknown for table entry ``column[state]``, which the table
    doesn't have, if a ``%%kilojoule`` cell's code reads it in lenient
    mode, else ``None`` (the caller raises ``KeyError``)

    :param depth: how far up the stack the reading code is, from here
    """
    from ..common import past_indexing
    from .solver import trial_entry

    frame = past_indexing(sys._getframe(depth))
    trial = trial_entry(column, state, frame)
    if trial is not None:
        return trial
    session = _cell_session(frame)
    if session is None:
        return None
    return session.supply(Cell(column, state))


def entry_unknown(column: ProcessColumn, state: str, depth: int = 2) -> Quantity | None:
    """The unknown table entry ``column[state]`` already is, if a
    ``%%kilojoule`` cell's code reads it and an earlier line made it one,
    else ``None``: a sum such as ``q.net(1, 2, 3)`` leaves out an entry
    that isn't there, but not one that's unknown

    :param depth: how far up the stack the reading code is, from here
    """
    frame = sys._getframe(depth)
    from .solver import trial_entry

    trial = trial_entry(column, state, frame)
    if trial is not None:
        return trial
    session = _cell_session(frame)
    if session is None:
        return None
    cell = Cell(column, state)
    if cell not in session.registry.entries:
        return None
    return session.supply(cell)


def table_store(column: Column, state: str, value: Quantity, depth: int = 2) -> bool:
    """Whether storing `value` in table entry ``column[state]`` was taken
    over: in lenient mode, a value holding an unknown makes the entry an
    unknown, and never goes into the table

    :param depth: how far up the stack the storing code is, from here
    """
    if not is_unknown(value):
        return False
    session = _cell_session(sys._getframe(depth))
    if session is None:
        return False
    session.make_unknown(Cell(column, state), value)
    return True


def _species_index(index, states) -> bool:
    """Whether a two-part index of an undefined name is a state and a
    species, ``x_i[2, 'CO2']``, not a process, ``Q_loss[2, 3]``

    :raises ValueError: for a second index that is both a state of
        `states` and a substance, whose meaning can't be told
    """
    from ..organization import QuantityTable, as_species

    second = index[1]
    if not isinstance(second, str) or as_species(second) is None:
        return False
    if isinstance(states, QuantityTable) and second in states:
        raise ValueError(
            f"[{index[0]!r}, {second!r}]: {second!r} is a state and a substance, so this could be "
            f"a process or a species. Give the state another name, as 'A' for air.")
    return True


def _table_name(table, namespace=None) -> str:
    """What a notebook calls `table`: its own name for it (``states``,
    from a template), else ``kj.states`` or ``kj.processes`` with the
    notebook's name for the package (``kilojoule.states``)"""
    import kilojoule
    from ..organization import ProcessTable

    namespace = namespace or {}
    for name, value in namespace.items():
        if value is table and not name.startswith("_"):
            return name
    attribute = "processes" if isinstance(table, ProcessTable) else "states"
    package = next((name for name, value in namespace.items()
                    if value is kilojoule and not name.startswith("_")), "kj")
    return f"{package}.{attribute}"


@dataclass
class AutoColumn:
    """A column of ``states`` that a statement such as ``cp[3] = 4.18``
    added because ``cp`` wasn't defined"""

    name: str
    column: object
    table: object
    line: int | None
    statement: str
    """the statement, unparsed: when it runs again the note is repeated,
    so a re-run cell shows what it showed the first time"""
    units_from: str | None
    """``"value"``, ``"name"``, ``"column"`` (the table had the column,
    hidden), or ``None`` (a plain number: dimensionless)"""
    created: bool
    """whether the column is new, rather than one the table had"""
    match: str | None = None
    """a defined name `name` is likely a typo of"""


class Registry:
    """The unknowns of one namespace, by name, kept across cells: a cell
    that uses an unknown from an earlier cell knows what it depends on"""

    def __init__(self, namespace: dict[str, Any]) -> None:
        self.namespace = namespace
        self.entries = {}
        self.columns = {}
        """name -> :class:`AutoColumn`, the columns statements added"""
        self.relations = []
        """the equations the solver can use, in the order they were
        entered (:class:`~kilojoule._showcalc.solver.Relation`)"""
        self.limits = []
        """the limits with unknowns (``x[6] >= 0.88``), for the optimizer: relations with an ``op``"""
        self.given = {}
        """name -> the relation that gave an unknown a value"""
        self.solved = {}
        """name -> where its solved value came from
        (:class:`~kilojoule._showcalc.solver.Solved`)"""
        self.failed = {}
        """blocks tried and not solved, so they aren't tried again until
        their relations change: key -> why not"""
        self.needs = {}
        """unknown function -> what its equation still needs to be solved,
        as Markdown, for one with too few conditions"""
        self.outputs = []
        """the shown outputs of cells with lines the solver can draw
        again (:class:`~kilojoule.display.Calculations`, each with its
        display ID), so a later cell's solve can update them in place"""
        self.variables = {}
        """name -> :class:`AutoVariable`, the independent variables call
        forms made (``T(t)``)"""
        self.replaced = {}
        """name -> what a call form's function or variable replaced in the
        namespace (a table column), as Markdown"""
        self.unsettled = set()
        """the functions call forms made whose units no equation has
        settled yet"""
        self.declared = {}
        """name -> what ``Unknown(...)`` or ``Design(...)`` gave it in
        plain Python, for plain calls (:mod:`kilojoule._plain`): put back
        in the namespace while it isn't solved"""
        self.named_variables = {}
        """the symbol of a ``kj.Variable(...)`` made in plain Python ->
        the variable, named, that took its place"""
        self.plain_runs = {}
        """cell ID -> the execution count of its last run that made a
        plain call: the first call of another run takes away what the
        cell's calls left"""

    def is_variable(self, name: str | Cell) -> bool:
        """Whether `name` is an unknown of a relation the solver hasn't
        solved"""
        return any(name in rel.variables for rel in self.relations if rel.given is None and not rel.closed)

    def drop_solved(self) -> None:
        """Take the solved values out of the namespace and their tables"""
        from . import solver

        for name, solved in self.solved.items():
            if solver.holds(name, solved, self.namespace):
                solver.clear(name, self.namespace)
        self.solved.clear()

    def drop_columns(self) -> None:
        """Take the added columns out of their tables and the namespace"""
        for name in list(self.columns):
            self.drop_column(name)

    def drop_column(self, name: str) -> None:
        """Take the column a statement added for `name` out of its table
        and the namespace"""
        auto = self.columns.pop(name)
        if self.namespace.get(auto.name) is auto.column:
            del self.namespace[auto.name]
        table = auto.table
        if auto.created and table.dict.get(auto.name) is auto.column:
            del table.dict[auto.name]
            table._removed.discard(auto.name)
        if table.dict.key(auto.name) in table._shown and (auto.created or not auto.column.dict):
            table._shown.remove(auto.name)


_REGISTRIES = {}


def registry(namespace: dict[str, Any]) -> Registry:
    """The :class:`Registry` of `namespace`"""
    found = _REGISTRIES.get(id(namespace))
    if found is None or found.namespace is not namespace:
        found = _REGISTRIES[id(namespace)] = Registry(namespace)
    return found


def reset() -> None:
    """Forget every namespace's unknowns, and take away the columns
    statements added to ``states`` (:func:`kilojoule.setup` does)"""
    for found in _REGISTRIES.values():
        found.drop_solved()
        found.drop_columns()
    _REGISTRIES.clear()


@dataclass
class AutoVariable:
    """An independent variable a call form made (``T(t)``)"""

    name: str
    value: object
    line: int | None = None
    units_from: str | None = None
    """``"point"`` (the first value the cell takes it at), ``"setting"``
    (``solver.variables``) or ``None`` (no units)"""
    point: str | None = None
    """for units from a point, the point as written"""
    default: bool = False
    """whether a name of the ``solver.variables`` setting was used as a
    variable (``d(h)/d(t)``), with no call form"""
    column: object = None
    """the table column the name is too: ``x[1]`` is still its entry"""
    released: bool = False
    """whether a later cell has it as an unknown instead"""


class LenientLocals(dict):
    """The local namespace a statement runs with in lenient mode

    Python looks a top-level name up here first: a name the cell's
    namespace or the builtins have is left to them (``KeyError``), and any
    other is an unknown. An assignment stores a value in the cell's
    namespace, or, if the value holds an unknown, makes its target an
    unknown instead.
    """

    def __init__(self, session: Session) -> None:
        super().__init__()
        self.session = session

    @property
    def kilojoule_namespace(self) -> dict[str, Any]:
        """The cell's namespace, for a function that looks up its
        caller's (:func:`kilojoule.common.get_caller_namespace`)"""
        return self.session.namespace

    def __getitem__(self, name):
        refused = self.session.refused.get(name)
        if refused is not None:
            raise TypeError(refused)
        if self.session.defined(name) or name in self.session.bound:
            raise KeyError(name)
        return self.session.supply(name)

    def __setitem__(self, name, value):
        self.session.store(name, value)

    def __delitem__(self, name):
        namespace = self.session.namespace
        if name in namespace:
            del namespace[name]
        elif self.session.registry.entries.pop(name, None) is None:
            raise KeyError(name)

    def __contains__(self, name):
        return not self.session.defined(name)


@dataclass
class _Skipped:
    line: int
    uses: tuple


@dataclass
class Session:
    """Lenient mode for one run of a ``%%kilojoule`` cell: what it
    supplied, made unknown, removed and skipped, for the list at the end"""

    namespace: dict
    registry: Registry = None
    line: int | None = None
    supplied: set = field(default_factory=set)
    """the unknowns the current statement used"""
    used: dict = field(default_factory=dict)
    """name -> the lines that used it, for every unknown this run used"""
    made: list = field(default_factory=list)
    """names this run made unknown, in order"""
    removed: dict = field(default_factory=dict)
    """name -> the value it held before this run made it unknown, as LaTeX"""
    skipped: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    """names of the columns this run's statements added to ``states``
    (or added on an earlier run of the same statement), for the note"""
    indexed: frozenset = frozenset()
    """names the current statement uses only with an index: undefined,
    each is a :class:`Family`"""
    families: set = field(default_factory=set)
    """the undefined names the current statement used as a family"""
    bound: frozenset = frozenset()
    """names the current statement binds in a nested scope (a
    comprehension's index, a lambda's arguments): the renderer evaluates
    the parts of a comprehension on their own, where they aren't defined,
    and they aren't unknowns"""
    node: object = None
    """the current statement"""
    pending: list = field(default_factory=list)
    """the relations the current statement made, for the solver: the
    cell adds them to the registry once it has run"""
    _locals: LenientLocals = None
    shown: dict | None = None
    """the unknowns' entries when the cell ended, so its list can be
    shown again later without those solved since"""
    tree: object = None
    """the cell's code, parsed: the points a call form's variable takes
    its units from"""
    refused: dict = field(default_factory=dict)
    """name -> why the current statement's call of it can't make it a
    function (``T(t_0)`` with no T), raised where it's used"""
    variables_used: dict = field(default_factory=dict)
    """name -> the lines that used it, for each variable a call form made"""
    functions_used: dict = field(default_factory=dict)
    """name -> the lines that used it, for each function a call form made
    in place of a table column"""
    explored: dict = field(default_factory=dict)
    """name -> the line of the trade-off that explored the design
    variable without fixing it"""
    running: object = None
    """the run of the cell (a :class:`~kilojoule._showcalc.solver.CellRef`)"""
    started: set = field(default_factory=set)
    """the unknowns this run has started over: declared again, or
    given again by an assignment whose own unknowns all have been"""
    redeclared: list = field(default_factory=list)
    """the names this run declared, or found declared in an ordinary cell,
    in order"""
    set_aside: list = field(default_factory=list)
    """the relations starting those over took out of use, for the note"""
    solved_before: bool = False
    """whether one of them had a value from the solver"""
    as_variables: frozenset = frozenset()
    """the names of the ``solver.variables`` setting that the cell uses as
    independent variables and gives no value"""
    worked_out: dict = field(default_factory=dict)
    """a variable made in this cell -> the names earlier cells couldn't
    work out while it was undefined, which are functions of it now"""
    _not_used: set = field(default_factory=set)
    """the variables of earlier cells' that this one doesn't use as one"""
    _without_d: bool = False

    def __post_init__(self):
        if self.registry is None:
            self.registry = registry(self.namespace)
        self._locals = LenientLocals(self)

    @property
    def locals(self) -> LenientLocals:
        return self._locals

    # ------------------------------------------ unknowns made in plain Python

    def adopt(self) -> None:
        """Name the unknowns and independent variables made in plain
        Python (``x = Unknown("m")`` in an ordinary cell): the registry
        has each by its name while this runs, as those a ``%%kilojoule``
        cell declares. :meth:`give_back` puts back those not solved."""
        from . import calculus

        registry, namespace = self.registry, self.namespace
        for name, made in registry.declared.items():
            if name not in namespace:
                if not self._replaced(name):
                    namespace[name] = made  # solved before, and cleared now
            elif namespace[name] is not made and name not in registry.solved:
                registry.entries.pop(name, None)  # given a value
        named = registry.named_variables
        names = [name for name in namespace if isinstance(name, str) and not name.startswith("_")]
        for name in names:
            if calculus.is_unnamed_variable(namespace[name]):
                # t = kj.Variable("min"): t from here on
                symbol = _magnitude(namespace[name])
                named[symbol] = namespace[name] = calculus.named_variable(name, namespace[name])
        line, made_here = self.line, list(self.made)
        self.line = None
        for name in names:
            value = namespace[name]
            if not is_declaration(value):
                continue
            if registry.declared.get(name) is not value:
                # a new unknown: what plain calls said of that name is over
                def about(relation):
                    return (name in relation.variables and relation.cell is not None
                            and relation.cell.noun == "equation")

                registry.relations = [r for r in registry.relations if not about(r)]
                registry.limits = [r for r in registry.limits if not about(r)]
                self._close_used(name)
                registry.declared[name] = value
            del namespace[name]
            self.store(name, calculus.with_named_variables(value, named))
        self.line, self.made, self.pending = line, made_here, []
        logger.debug("unknowns from plain Python: %s", ", ".join(registry.declared) or "none")

    def start(self) -> None:
        """Before the cell's first statement: find the names it uses as
        independent variables, and those an earlier cell did and it
        doesn't. ``d`` read on its own is a name like any other, not
        ``kj.d``, while the cell runs."""
        from .. import params
        from . import calculus, default_variables

        tree, namespace = self.tree, self.namespace
        if tree is None:
            return
        names = [n for n in ast.walk(tree) if isinstance(n, ast.Name)]
        given = {n.id for n in names if not isinstance(n.ctx, ast.Load)}
        used = default_variables.used_as_variables(tree, namespace)
        self.as_variables = frozenset(used & set(params["solver.variables"]) - given)
        if namespace.get("d") is calculus.d and not default_variables.calls_only(tree, "d"):
            del namespace["d"]
            self._without_d = True
        for form in (form for node in tree.body for form in calculus.call_forms(node, namespace)):
            used |= set(form.variables or ())
        self._not_used = {name for name, auto in self.registry.variables.items()
                          if name not in used | given and namespace.get(name) is auto.value}

    def _finds(self, node, name) -> bool:
        """Whether statement `node` is an equation with nothing to find but
        `name`, a variable of an earlier cell's"""
        from . import calculus, default_variables

        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Compare)
                and all(isinstance(op, ast.Eq) for op in node.value.ops)):
            return False
        names = default_variables.read_alone(node)
        if name not in names or self.missing(node):
            return False
        values = [self.namespace.get(other) for other in names - {name}]
        return not any(calculus.is_callable(v) or calculus.of_variables(v) for v in values)

    def _release(self, name, auto):
        """Variable `name` is what it was before: an undefined name, or a
        table's column"""
        del self.namespace[name]
        if auto.column is not None:
            self.namespace[name] = auto.column
        auto.released = True
        self._not_used.discard(name)
        logger.debug("variable %s is an unknown in this cell", name)

    def _close_used(self, name) -> bool:
        """Before `name` is declared again: take the equations and limits
        that gave it a value, if the solver or the optimizer did, out of
        use, so that others can give it another

        :returns: whether it had been given one
        """
        from . import solver

        self.redeclared.append(name)
        solved = self.registry.solved.pop(name, None)
        if solved is None:
            return False
        # (the optimizer took its own out of use when it wrote what it found)
        self._set_aside(solved.relations, optimized=solved.entry is not None)
        self.solved_before = True
        solver.close(solved.relations)
        return True

    def _set_aside(self, relations, optimized=False):
        """Keep `relations`, about to be taken out of use, for the note
        that says so: not a plain call's equations, which are written in
        the call, a line that only gives a value, or the optimizer's call"""
        entered = {id(rel) for rel in self.registry.relations + self.registry.limits}
        for rel in relations:
            rel = rel.whole
            if (id(rel) in entered and (optimized or not rel.closed) and rel.given is None
                    and not (rel.cell is not None and rel.cell.noun == "equation")
                    and not any(rel is kept for kept in self.set_aside)):
                self.set_aside.append(rel)

    def _start_over(self, name):
        """Unknown `name` starts over in this cell: take the other cells'
        equations and limits all of whose unknowns have started over out
        of use"""
        from . import solver

        self.started.add(name)
        over = [rel for rel in self.registry.relations + self.registry.limits
                if rel.variables and not rel.closed and rel.cell is not None and rel.cell is not self.running
                and self.started.issuperset(rel.variables)]
        self._set_aside(over)
        solver.close(over, self.running)

    def _replaced(self, name) -> bool:
        """Whether a line of a cell has made `name`, an unknown from plain
        Python, one of its own: ``q = m*c*dT``, or ``q = ...``"""
        entry = self.registry.entries.get(name)
        return entry is not None and entry.kind in ("depends", "placeholder")

    def give_back(self, everything: bool = False) -> None:
        """Put the plain-Python unknowns that have no value back in their
        names, where plain Python left them: those no line replaced, or
        `everything`, after a plain call"""
        from . import calculus

        for name, made in self.registry.declared.items():
            if name not in self.namespace and (everything or not self._replaced(name)):
                self.namespace[name] = made
        if self._without_d and "d" not in self.namespace and "d" not in self.registry.entries:
            self.namespace["d"] = calculus.d

    # ---------------------------------------------------------- statements

    def begin(self, line: int, node: ast.stmt | None = None) -> None:
        """Start statement `node`, on cell line `line`"""
        self.line = line
        self.node = node
        self.supplied = set()
        self.families = set()
        self.bound = _nested_bindings(node) if node is not None else frozenset()
        self.indexed = _indexed_only(node)
        if self.indexed:
            # sigma[i, j], i a kj.Index: one unknown, not one for each element
            self.indexed -= {n.value.id for n in ast.walk(node)
                             if indices.is_indexed(n, self.namespace) and isinstance(n.value, ast.Name)}
        self.refused = {}
        if node is not None:
            for name in [name for name in self._not_used if self._finds(node, name)]:
                self._release(name, self.registry.variables[name])
            self._default_variables(node)
            self._vectors(node)
            self._call_forms(node)
            if self.registry.unsettled:
                self._settle_units(node)

    # --------------------------------------------- variables not declared

    def _default_variables(self, node):
        """Make the names the cell uses as independent variables, and the
        statement reads, variables"""
        from .. import params
        from ..organization import Column
        from . import default_variables

        for name in sorted(default_variables.read_alone(node) - self.bound):
            value, entry = self.namespace.get(name), self.registry.entries.get(name)
            if name in self.as_variables and (value is None or isinstance(value, Column)) and (
                    entry is None or entry.kind == "undefined"):
                self._make_variable(name, default=True)
            elif isinstance(value, Column) and name in default_variables.worked_with(node):
                # s = v*t under the dynamics preset, whose column t is the time at each instant
                units = params["solver.variables"].get(name)
                if units and value.units is not None and _same_dimensions(self._one(value.units), units):
                    self._make_variable(name, default=True)
            auto = self.registry.variables.get(name)
            if auto is not None and auto.default and self.namespace.get(name) is auto.value:
                _note_line(self.variables_used, name, self.line)

    @staticmethod
    def _one(units):
        from ..units import Quantity

        return Quantity(1, units)

    def _make_variable(self, name, default=False):
        """Make `name` an independent variable: the one an earlier cell
        made and a later one had as an unknown, or a new one"""
        from ..organization import Column
        from . import calculus

        value, auto = self.namespace.get(name), self.registry.variables.get(name)
        if auto is None or not auto.released:
            units, units_from, point = self._variable_units(name, limits=default)
            made = calculus.Variable(units, name=name)
            auto = AutoVariable(name, made, self.line, units_from, point, default)
            if isinstance(value, Column):
                auto.column = value
                if hasattr(made, "units"):
                    made.kilojoule_column = value  # x[1] is still the table's
            if value is not None:
                self.registry.replaced[name] = _column_text(value, self.namespace)
            self.registry.variables[name] = auto
        auto.released = False
        self.namespace[name] = auto.value
        self.registry.entries.pop(name, None)  # t used before as an unknown
        _note_line(self.variables_used, name, self.line)
        if default:
            self._worked_out_from(name)
        logger.debug("variable %s, units from %s", name, auto.units_from)
        return auto.value

    def _worked_out_from(self, name):
        """Work out what earlier cells left unknown because `name` was
        undefined, now that it's a variable: ``h = g*t**2/2`` in one cell
        and ``d(h)/d(t)`` in the next"""
        from . import solver

        entries, known = self.registry.entries, {name}
        waiting = True
        while waiting:
            waiting = False
            for other, entry in list(entries.items()):
                if (entry.kind != "depends" or entry.source is None or isinstance(other, (Cell, Indexed))
                        or not entry.depends or not known.issuperset(entry.depends)):
                    continue
                try:
                    code = compile(ast.parse(entry.source.strip(), mode="eval"), _infer.cell_filename(), "eval")
                    value = eval(code, self.namespace)
                except Exception as error:
                    logger.debug("%s isn't worked out from the variable %s: %s", other, name, error)
                    continue
                if contains_unknown(value):
                    continue
                del entries[other]
                self.namespace[other] = value
                solver.close([rel for rel in self.registry.relations if rel.target == other])
                known.add(other)
                self.worked_out.setdefault(name, []).append(other)
                waiting = True

    # ------------------------------------------------------------- vectors

    def _vectors(self, node):
        """Make each undefined name the statement multiplies by a known
        matrix (``K @ d == F``) an unknown vector: its size is the
        matrix's, and its units those that make the equation hold, or
        those its name gives

        :raises TypeError: for a table column's name (``u``, ``T``),
            which has to be declared first
        """
        if indices.uses(node, self.namespace):
            self._indexed_vectors(node)
        products = [n for n in ast.walk(node) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult)]
        if not products:
            return
        sides = {}  # a product that's a term of an equation -> the others
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Compare) and len(node.value.ops) == 1 \
                and isinstance(node.value.ops[0], ast.Eq):
            from .equations import _terms

            a, b = node.value.left, node.value.comparators[0]
            terms = [*_terms(a), *_terms(b)]
            sides = {term: [other for other in (b if term in terms[:len(_terms(a))] else a, *terms)
                            if other is not term] for term in terms}
        for product in products:
            for operand, other, after in ((product.right, product.left, True), (product.left, product.right, False)):
                if not isinstance(operand, ast.Name) or operand.id in self.bound:
                    continue
                name = operand.id
                if self.defined(name):
                    self._check_vector(name)
                    continue
                entry = self.registry.entries.get(name)
                if entry is not None and entry.kind != "undefined":
                    continue
                matrix = self._known_matrix(other)
                if matrix is None:
                    continue
                result = next((found for side in sides.get(product, ())
                               if (found := self._units_vector(side)) is not None), None)
                self._undeclared_vector(name, matrix if after else matrix.T, result)

    def _indexed_vectors(self, node):
        """Make each undefined name with an index, the ``d`` of ``K[i,
        j]*d[j] == F[i]``, an unknown array: its size is that of the known
        arrays' indices, and its units those that make the equation
        hold"""
        sizes, undefined = {}, {}
        for n in ast.walk(node):
            if not (indices.is_indexed(n, self.namespace) and isinstance(n.ctx, ast.Load)
                    and isinstance(n.value, ast.Name)):
                continue
            name, found = n.value.id, indices.parts(n)
            entry = self.registry.entries.get(name)
            if self.defined(name) or (entry is not None and _is_vector_entry(entry) and entry.kind != "undefined"):
                self._check_vector(name)
                whole = self.namespace[name] if self.defined(name) else entry.value
                for part, size in zip(found, _matrix.shape(whole)):
                    if isinstance(part, ast.Name):
                        sizes.setdefault(part.id, size)
            elif entry is None or entry.kind == "undefined":
                undefined.setdefault(name, found)
        for name, found in undefined.items():
            shape = tuple(sizes.get(part.id) if isinstance(part, ast.Name) else None for part in found)
            if name in self.bound or None in shape:
                continue
            units = self._units_in(node, name, shape)
            units_from = "equation"
            if units is None and len(shape) == 1 and (mixed := self._mixed_product(node, name)) is not None:
                self._undeclared_vector(name, *mixed)
                continue
            if units is None:
                units, _, units_from = _units_for(name)
                units_from = units_from if units is not None else None
            items = np.empty(shape, dtype=object)
            for index in np.ndindex(*shape):
                key = index[0] if len(index) == 1 else index
                items[index] = _with_units(element_symbol(name, key), "" if units is None else units)
            self.registry.entries[name] = Entry(
                name, "undefined", _matrix.collected(items), units_from, line=self.line)

    def _mixed_product(self, node, name):
        """``(matrix, result)`` for undefined vector `name` multiplied by a
        matrix whose elements have units of their own, in an equation with
        a known vector: ``K[i, j]*u[j] == R[i]``. ``None`` if that isn't
        the equation"""
        from .equations import _terms

        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Compare)):
            return None
        terms = [term for side in (node.value.left, *node.value.comparators) for term in _terms(side)]
        matrix = result = None
        for term in terms:
            match term:
                case ast.BinOp(op=ast.Mult(), left=ast.Subscript(value=a) as x, right=ast.Subscript(value=b) as y) if (
                    name in (getattr(a, "id", None), getattr(b, "id", None))
                ):
                    whole, own = (x, y) if getattr(b, "id", None) == name else (y, x)
                    known = self._known_matrix(whole.value)
                    found = [getattr(part, "id", None) for part in indices.parts(whole)]
                    summed = getattr(indices.parts(own)[0], "id", None)
                    if known is not None and len(found) == 2 and summed in found:
                        matrix = known if found[1] == summed else known.T
                case ast.Subscript(value=value) if indices.is_indexed(term, self.namespace):
                    known = self._known_matrix(value, dimensions=1)
                    result = known if known is not None else result
        return None if matrix is None or result is None else (matrix, result)

    def _units_in(self, node, name, shape):
        """The units undefined `name`, an array of `shape`, has in an
        equation, for its terms to have the same: ``None`` if the others
        don't say"""
        from ..units import Quantity
        from .equations import _terms

        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Compare)):
            return None

        def units(term, extra):
            names = {**self.namespace, **{key: entry.value for key, entry in self.registry.entries.items()
                                          if isinstance(key, str) and entry.units_from is not None}, **extra}
            value = eval(compile(ast.Expression(term), _infer.cell_filename(), "eval"), names)
            value = value.array if isinstance(value, _index.Indexed) else value
            return Quantity(1, getattr(value, "units", ""))

        mine, others = [], []
        for side in (node.value.left, *node.value.comparators):
            for term in _terms(side):
                inside = any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(term))
                (mine if inside else others).append(term)
        if not only_calculates(node.value, self.namespace):
            return None
        for term in mine:
            for other in others:
                try:
                    ratio = units(other, {})/units(term, {name: Quantity(np.ones(shape), "")})
                    return ratio.to_reduced_units().units
                except Exception:
                    continue
        return None

    def _check_vector(self, name):
        from ..organization import Column

        if isinstance(self.namespace.get(name), Column):
            raise TypeError(f"{name} is a table's column, so it can't be the vector in a matrix product: "
                            f"declare it first, {name} = Unknown('units', size=n), or use another name")

    def _known_matrix(self, node, dimensions=2):
        """The value of expression `node` if it's a known matrix (or, with
        `dimensions` 1, a vector), else ``None``"""
        if not only_calculates(node, self.namespace) or any(
                isinstance(n, ast.Name) and not self.defined(n.id) for n in ast.walk(node)):
            return None
        try:
            value = eval(compile(ast.Expression(node), _infer.cell_filename(), "eval"), self.namespace)
        except Exception:
            return None
        return value if _matrix.is_array(value) and len(_matrix.shape(value)) == dimensions else None

    def _units_vector(self, node):
        """The value of expression `node` if it's a vector, with its
        unknowns that have units in it, else ``None``"""
        if not only_calculates(node, self.namespace):
            return None
        names = {}
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and not self.defined(n.id):
                entry = self.registry.entries.get(n.id)
                if entry is None or entry.units_from is None and entry.kind == "undefined":
                    return None
                names[n.id] = entry.value
        try:
            value = eval(compile(ast.Expression(node), _infer.cell_filename(), "eval"), {**self.namespace, **names})
        except Exception:
            return None
        return value if _matrix.is_array(value) and len(_matrix.shape(value)) == 1 else None

    def _undeclared_vector(self, name, matrix, result):
        from ..units import Quantity

        rows, size = _matrix.shape(matrix)
        items = np.empty(size, dtype=object)
        units_from = "equation"
        for j in range(size):
            if result is not None and _matrix.shape(result) == (rows,):
                units = (Quantity(1, getattr(result[0], "units", ""))/Quantity(1, getattr(matrix[0, j], "units", "")))
                units = units.to_reduced_units().units
            else:
                units, _, units_from = units_from_name(name) + ("name",)
                units_from = units_from if units is not None else None
            items[j] = Quantity(element_symbol(name, j), "" if units is None else units)
        self.registry.entries[name] = Entry(name, "undefined", _matrix.collected(items), units_from, line=self.line)

    # ---------------------------------------------------------- call forms

    def _call_forms(self, node):
        """Make the unknown functions and independent variables the
        statement's call forms name: ``T(t)``, ``q(r=R_o)``,
        ``kj.d(T)/kj.d(t)``"""
        from . import calculus

        def alone(form):
            """0 for a form with more than one variable, each of them free: T(x, y) says more of T than
            kj.d(T)/kj.d(x) does, wherever in the statement it is"""
            free = (name not in self.namespace or calculus.is_variable(self.namespace[name])
                    for name in form.variables or ())
            return 0 if len(form.variables or ()) > 1 and all(free) else 1

        forms = sorted(calculus.call_forms(node, self.namespace, self.bound), key=alone)
        if not forms:
            return
        for form in forms:
            if form.variables is None or not self._free_function(form.function):
                continue
            variables = [self._variable(name, form) for name in form.variables]
            if None in variables:
                continue
            # T(t, x): a function of more than one variable, not solved yet
            self._function(form.function, variables[0] if len(variables) == 1 else tuple(variables))
        for form in forms:
            if form.variables is None and self._free_function(form.function) and form.function not in self.refused:
                self.refused[form.function] = self._not_a_function(form)
        for form in forms:
            for name in form.variables or ():
                if name in self.registry.variables and self.namespace.get(name) is self.registry.variables[name].value:
                    _note_line(self.variables_used, name, self.line)
            if form.function in self.registry.replaced and _is_function_entry(
                    self.registry.entries.get(form.function)):
                _note_line(self.functions_used, form.function, self.line)

    def _free_function(self, name) -> bool:
        """Whether a call form can make `name` a function: it isn't
        defined, or names a table column, and isn't an unknown already"""
        from ..organization import Column

        if name in self.bound or _is_display_form(name):
            return False
        if name in self.namespace:
            return isinstance(self.namespace[name], Column)
        return not hasattr(builtins, name) and name not in self.registry.entries

    def _variable(self, name, form):
        """Independent variable `name` for call form `form`: the one the
        namespace holds, or one made now; ``None`` if `name` holds a value
        (refused)"""
        from ..organization import Column
        from . import calculus

        value = self.namespace.get(name)
        if calculus.is_variable(value):
            return value
        if name in self.bound or (value is None and hasattr(builtins, name)) or (
                value is not None and not isinstance(value, Column)):
            if name not in form.keywords:
                # T(t_0), with no T: t_0 is a point, and T's variable isn't named
                self.refused[form.function] = self._not_a_function(form)
            else:
                self.refused[form.function] = (
                    f"{_written(form)}: {name} is already defined, so it can't be {form.function}'s variable: "
                    f"a name that isn't defined is made one, or one declared with kj.Variable('units')")
            return None
        return self._make_variable(name)

    def _variable_units(self, name, limits=False):
        """``(units, units_from, point)`` for a variable that isn't
        declared: those of the first value the cell takes it at, or with
        `limits` of an integral's limits, else its ``solver.variables``
        setting, else none"""
        import ast

        from .. import params
        from ..units import Quantity
        from . import calculus, default_variables

        points = calculus.points(self.tree, name) if self.tree is not None else []
        if limits and self.tree is not None:
            points += default_variables.limits_of(self.tree, name, self.namespace)
        for node in points:
            try:
                value = eval(compile(ast.Expression(node), _infer.cell_filename(), "eval"), self.namespace)
            except Exception:
                continue
            if isinstance(value, Quantity) and not is_unknown(value):
                return value.units, "point", ast.unparse(node)
        units = params["solver.variables"].get(name)
        if units:
            return units, "setting", None
        return None, None, None

    def _function(self, name, variable):
        """Make `name` an unknown function of `variable`, in the
        units its name gives, else dimensionless; it takes the place of a
        table column of that name"""
        from . import calculus

        units, display, units_from = _units_for(name)
        if units is None:
            units, display, units_from = "", None, None
        value = calculus.implied_function(name, variable, units, display)
        self.registry.entries[name] = Entry(name, "undefined", value, units_from, line=self.line)
        self.registry.unsettled.add(name)
        if name in self.namespace:
            self.registry.replaced[name] = _column_text(self.namespace.pop(name), self.namespace)
        logger.debug("unknown function %s of %s (call form), units %s", name, variable, units)

    def _settle_units(self, node):
        """Give the functions call forms made the units of the first
        equation they're in: their name's, if those fit it, else the
        equation's"""
        from ..units import display_units
        from . import calculus

        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Compare)
                and len(node.value.ops) == 1 and isinstance(node.value.ops[0], ast.Eq)):
            return
        sides = [node.value.left, node.value.comparators[0]]
        used = [{n.id for n in ast.walk(side) if isinstance(n, ast.Name)} for side in sides]
        for name in sorted((used[0] | used[1]) & self.registry.unsettled):
            entry = self.registry.entries.get(name)
            if entry is None or not calculus.is_function(entry.value):
                self.registry.unsettled.discard(name)
                continue
            if (name in used[0]) == (name in used[1]):
                continue  # on both sides, or neither: the next equation
            variable = calculus.function_variable(entry.value)
            within = 0 if name in used[0] else 1
            if entry.units_from is not None:
                named = self._side_values(sides, entry, entry.value)
                if named is not None and (_same_units(*named) or any(_bare_zero(v) for v in named)):
                    self.registry.unsettled.discard(name)
                    continue  # the name's units fit
            found = self._side_values(sides, entry, calculus.implied_function(name, variable, "", None))
            if found is None:
                continue
            a, b = found[within], found[1 - within]
            if _bare_zero(b):
                continue  # a bare 0 has any units: it doesn't say the function's
            units = getattr(b, "units", None) / getattr(a, "units", 1) if hasattr(b, "units") else (
                1 / a.units if hasattr(a, "units") else None)
            if units is None:
                units = ""
            display = display_units(b) if hasattr(b, "units") and not getattr(a, "units", None) else None
            trial = calculus.implied_function(name, variable, units, display or None)
            checked = self._side_values(sides, entry, trial)
            if checked is None or not _same_units(*checked):
                continue
            self.registry.unsettled.discard(name)
            if _same_units(entry.value, trial) and entry.units_from is not None:
                continue  # the name's units fit
            entry.value, entry.units_from = trial, "equation"
            logger.debug("unknown function %s: units %s from line %s", name, units, self.line)

    def _side_values(self, sides, entry, trial):
        """The values of an equation's `sides` with `entry`'s function
        `trial`; ``None`` if they can't be worked out"""
        original = entry.value
        entry.value = trial
        try:
            return [eval(compile(ast.Expression(side), _infer.cell_filename(), "eval"), self.namespace, self.locals)
                    for side in sides]
        except Exception:
            return None
        finally:
            entry.value = original

    def _not_a_function(self, form) -> str:
        """Why call form `form`, ``T(t_0)`` with T not defined, can't make
        T a function"""
        name = form.function
        if name in self.namespace:
            text = f"{_written(form)}: {name} is {_column_text(self.namespace[name], self.namespace)}, not a function"
        else:
            text = f"{_written(form)}: {name} isn't defined"
            match = self._close_match(name)
            if match:
                text += f" (did you mean `{match}`?)"
        return (text + f". To make {name} an unknown function, call it with its variable's name, {name}(t), "
                f"or give a point with it, {name}(t=t_0)")

    def defined(self, name: str) -> bool:
        return name in self.namespace or hasattr(builtins, name)

    def supply(self, name: str | Cell | Indexed) -> Quantity | Family | MixedArray | sympy.Basic:
        """The unknown for undefined `name`, made the first time it's used

        A name the statement uses only with an index is a :class:`Family`,
        listed by its elements."""
        refused = self.refused.get(name)
        if refused is not None:
            raise TypeError(refused)
        entry = self.registry.entries.get(name)
        if (name in self.indexed and not isinstance(name, (Cell, Indexed)) and not _is_function_entry(entry)
                and not _is_vector_entry(entry)):
            self.families.add(name)
            return Family(self, name)
        if entry is None:
            units, display, units_from = _units_for(name)
            symbol = _symbol(name)
            value = symbol if units is None else _with_units(symbol, units, display)
            entry = Entry(name, "undefined", value, units_from if units is not None else None, line=self.line,
                          **_cell_fields(name))
            self.registry.entries[name] = entry
            logger.debug("unknown %s (undefined), units %s", name, units)
        self.supplied.add(name)
        if name not in self.made:
            # (a name this run made unknown is listed where it was made)
            lines = self.used.setdefault(name, [])
            if self.line is not None and self.line not in lines:
                lines.append(self.line)
        return entry.value

    def missing(self, node: ast.AST, assigned_inside: bool = False) -> set:
        """The undefined names `node` reads, which are unknowns

        Read from the code, before it runs: a statement that uses an
        unknown isn't run, so it can't put one where it would stay (a
        list's ``append``, a table's ``fix``). Names bound in a nested
        scope aren't counted, nor names in a ``lambda`` or ``def`` body,
        which are looked up when it's called.

        :param assigned_inside: don't count names the statement assigns
            anywhere in it (a loop's body sets ``s`` and reads it later)
        """
        bound = _nested_bindings(node)
        if assigned_inside:
            bound |= {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        # t[i] = ..., i a kj.Index, gives t: it doesn't read it
        given = {id(n): n.value.id for n in ast.walk(node)
                 if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)
                 and indices.is_indexed(n, self.namespace)}
        if assigned_inside:
            bound |= set(given.values())
        names = set()
        cells = set()
        indexed = _indexed_only(node)

        def visit(child):
            if id(child) in given:
                return
            match child:
                case ast.Lambda(args=arguments):
                    for default in (*arguments.defaults, *arguments.kw_defaults):
                        if default is not None:
                            visit(default)
                    return
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    return
                case ast.Name(id=name, ctx=ast.Load()):
                    names.add(name)
                case ast.Subscript(value=ast.Name(id=container), slice=index, ctx=ast.Load()) if (
                    container in indexed and container not in bound and not self.defined(container)
                    and not _is_function_entry(self.registry.entries.get(container))
                    and not _is_vector_entry(self.registry.entries.get(container))
                ):
                    # cp[3] with no cp: the unknown cp[3]
                    key = self._index(index, bound)
                    if key is None:
                        names.add(container)
                    else:
                        cells.add(Indexed(container, key))
                    visit(index)
                    return
                case ast.Subscript(value=ast.Name(id=container), slice=index, ctx=ast.Load()):
                    cell = self.cell(container, index, bound)
                    if cell is not None and not cell.held:
                        cells.add(cell)
            for grandchild in ast.iter_child_nodes(child):
                visit(grandchild)

        visit(node)
        return {name for name in names if name not in bound and not self.defined(name)} | cells

    def cell(self, container: str, index: ast.expr, bound: frozenset[str] = frozenset()) -> Cell | None:
        """The :class:`Cell` that ``container[index]`` names, read from
        the code: `container` a name for a table or a column, and `index`
        a constant or a name, or a pair of them; else ``None``

        :param bound: names the statement binds itself (a comprehension's
            or a loop's index), whose values in the namespace aren't theirs
        """
        table = self.namespace.get(container)
        if table is None:
            return None
        key = self._index(index, bound)
        return None if key is None else table_cell(table, key, container)

    def _index(self, index, bound=frozenset()):
        """The value of subscript `index`, read from the code: a constant,
        a name, or a tuple of them; else ``None``

        :param bound: names the statement binds itself, whose values in
            the namespace aren't theirs
        """

        def value(node):
            match node:
                case ast.Constant(value=constant):
                    return constant
                case ast.Name(id=name) if name in self.namespace and name not in bound:
                    return self.namespace[name]
                case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=constant)) if isinstance(constant, int):
                    return -constant
            raise LookupError

        try:
            if isinstance(index, ast.Tuple):
                key = tuple(value(element) for element in index.elts)
            else:
                key = value(index)
        except LookupError:
            return None
        if not all(isinstance(k, (str, int)) and not isinstance(k, bool)
                   for k in (key if isinstance(key, tuple) else (key,))):
            return None
        return key

    def forget(self, name: Cell, value: Any = None) -> None:
        """`name` has a value now, `value`: it isn't an unknown

        If it was an unknown of an equation, the assignment that gave it
        the value is an equation too: the solver uses both.
        """
        if name in self.registry.entries:
            self._given(name, value)
        self.registry.entries.pop(name, None)

    def store(self, name: str, value: Any) -> None:
        """An assignment to `name`: into the namespace, or an unknown"""
        from . import calculus

        # t = kj.Variable("min"): the variable is named t
        value = calculus.named_variable(name, value)
        if contains_unknown(value):
            self.make_unknown(name, value)
        else:
            if name in self.registry.entries:
                self._given(name, value)
            self.namespace[name] = value
            self.registry.entries.pop(name, None)

    def _given(self, name, value):
        """Keep the assignment giving unknown `name` the known `value`,
        if an equation uses `name`"""
        if not self.registry.is_variable(name):
            return
        from . import solver

        statement = ast.unparse(self.node) if self.node is not None else name
        if value is None:
            value = solver.current(name, self.namespace)
        self.pending.append(solver.given(name, value, self.line, statement))

    def relate(self, lhs: ast.expr, rhs: str | ast.expr, name: str | Cell | Indexed | None = None,
               value: Quantity | sympy.Basic | tuple[Quantity | MixedArray | sympy.Basic | float, Any] | None = None,
               depends: set[str | Cell | Indexed] = (), op: str | None = None) -> Relation:
        """Keep equation ``lhs == rhs`` for the solver, made by the
        current statement

        :param lhs: the left side, an expression node (an assignment's
            target)
        :param rhs: the right side, an expression node or its code
        :param name: an assignment's target, a registry name: an unknown
            of the equation
        :param value: the right side worked out with the unknowns as
            symbols, if it could be; with `name`, the target's unknown is
            the left side's. For ``==``, the sides' values, a pair.
        :param depends: the unknowns the right side uses
        :param op: for a limit, ``lhs op rhs``, its operator (``"<="``):
            kept for the optimizer, not the solver
        """
        from . import solver

        keys = {key: key for key in self.registry.entries}
        variables = []
        for v in ([name] if name is not None else []) + sorted(set(depends) | unknown_names(value), key=str):
            v = keys.get(v, v)
            if v not in variables:
                variables.append(v)
        stands = False
        if name is not None:
            entry = self.registry.entries.get(keys.get(name, name))
            # X = kj.vector([x_1, x_2]), functions of t: what X is made of, not an equation of them
            stands = entry is not None and entry.stands
            values = (entry.value, value) if entry is not None and is_unknown(value) and not stands else None
        else:
            values = value
        statement = ast.unparse(self.node) if self.node is not None else ""
        found = solver.relation(lhs, rhs, variables, self.namespace, self.registry, self.line, statement,
                                values=values, target=keys.get(name, name), op=op, stands=stands)
        self.pending.append(found)
        if name is not None and op is None and self.running is not None:
            others = [v for v in variables if v != found.target]
            if others and self.started.issuperset(others):
                self._start_over(found.target)
        return found

    def make_unknown(self, name: str | Cell | Indexed, value: Quantity | sympy.Basic | None = None,
                     depends: Collection[str | Cell | Indexed] = (), source: str | None = None) -> Entry:
        """Make `name` an unknown, from the line's value if it has one
        (its units), else in the units its name gives

        `name` may be a table entry (a :class:`Cell`): the table isn't
        changed, but for removing a value it held from an earlier run.

        :param value: what the right side gave, holding unknowns, or
            ``None`` if it couldn't be worked out
        :param depends: the unknowns the line used
        :param source: the line's right side, as written
        """
        cell = _cell_fields(name)
        if is_declaration(value):
            # T_s = Unknown("K"): a declaration
            from . import calculus

            declared = declaration(value)  # before naming: a function given its own name is the same one
            if calculus.is_function(value):
                # T = Unknown("degC", of=t): its function keeps the declaration
                named = calculus.named_function(name, value)
            else:
                named = _named(name, value, declared is not None and declared.complex)
                # later lines see the named symbol: it keeps the declaration
                # (a design variable's, for over= in maximize(...)); a
                # vector's elements keep their own
                if not is_vector(value):
                    _magnitude(named).kilojoule_declaration = declared
            entry = Entry(name, "declared", named, "declaration" if hasattr(value, "units") else None,
                          line=self.line, declaration=declared, **cell)
            if self.line is not None and self.running is not None:
                # this cell declares it: a new unknown, or one declared or
                # solved before, which starts over. One an earlier cell
                # used undeclared is only being given its units.
                before = self.registry.entries.get(name)
                if self._close_used(name) or before is None or before.kind == "declared":
                    self._start_over(name)
        else:
            # x += 1 with no x: x isn't defined, rather than depending on itself
            depends = tuple(sorted((set(depends) | unknown_names(value)) - {name}))
            from . import calculus

            of = calculus.variable_of(value)
            # X = kj.vector([x_1, x_2]), functions of t: a name for the two of them
            stands = of is None and not isinstance(name, Cell) and holds_functions(value)
            if stands and (unnamed := _unnamed_functions(value)):
                raise TypeError(
                    f"{name} = ...: an unknown function in a vector needs a name of its own, for its conditions and "
                    f"its solution. Declare each first, x_1 = Unknown('units', of=...), and make the vector of "
                    f"them, {name} = kj.vector([x_1, x_2])")
            # w = U*(1 - R**2/z**2) with a complex z: w is one too
            both = is_unknown(value) and not is_vector(value) and not _complex.is_real(_magnitude(value))
            declared = Declaration(complex=True) if both else None
            if of is not None and not isinstance(name, Cell):
                # q = UA*(T - T_inf), T an unknown function of t: q is one too
                from ..units import display_units

                units, display, _ = _units_for(name)
                if not (units is not None and hasattr(value, "units") and _same_dimensions(value, units)):
                    units = getattr(value, "units", None)
                    display = display_units(value) or None if units is not None else None
                unknown, units_from = calculus.implied_function(name, of, units, display, declared), "equation"
            elif stands:
                unknown, units_from = value, "equation"
            elif is_vector(value):
                unknown, units_from = _named(name, value), "equation"
            elif is_unknown(value) and hasattr(value, "units"):
                units, display, _ = _units_for(name)
                if units is not None and _same_dimensions(value, units) and not _converted(source):
                    # Qdot in kW, not the kJ/s the line works out; but
                    # m = (...).to('g') in the g it asks for
                    unknown, units_from = _with_units(_symbol(name, both), units, display), "equation"
                else:
                    unknown, units_from = _named(name, value, both), "equation"
            elif is_unknown(value):
                unknown, units_from = _named(name, value, both), None
            else:
                units, display, units_from = _units_for(name)
                symbol = _symbol(name)
                unknown = symbol if units is None else _with_units(symbol, units, display)
                units_from = units_from if units is not None else None
            if declared is not None and of is None:
                _magnitude(unknown).kilojoule_declaration = declared
            entry = Entry(name, "depends", unknown, units_from, depends=depends, line=self.line, source=source,
                          expression=value if is_unknown(value) else None, declaration=declared, stands=stands,
                          **cell)
        return self._register(name, entry)

    def make_placeholder(self, name: str | Cell, units: str | None = None) -> Entry:
        """Make `name` a placeholder (``x = ...``): an unknown
        nothing calculates, still to do

        :param units: the units of its unit comment (``"MW"``, ``"degC"``,
            ``""`` for dimensionless), or ``None`` for those of its column
            or its name
        """
        if units is None:
            units, display, units_from = _units_for(name)
            units_from = units_from if units is not None else None
        else:
            display, units_from = None, "comment"
        symbol = _symbol(name)
        value = symbol if units is None else _with_units(symbol, units, display)
        entry = Entry(name, "placeholder", value, units_from, line=self.line, **_cell_fields(name))
        return self._register(name, entry)

    def _register(self, name, entry):
        """Keep unknown `entry` for `name`, taking away the value `name`
        held from an earlier run"""
        if isinstance(name, Cell):
            if name.held:
                # a value from an earlier run: the table doesn't keep it
                self.removed[name] = _held(name.column._pop(name.state) if hasattr(name.column, "_pop")
                                          else name.column.dict.pop(name.state))
        elif name in self.namespace:
            self.removed[name] = _held(self.namespace.pop(name))
        self.registry.entries[name] = entry
        if name not in self.made:
            self.made.append(name)
        logger.debug("unknown %s (%s), depends on %s", name, entry.kind, entry.depends)
        return entry

    def skip(self, names: set[str]) -> None:
        """The current statement wasn't run (fully): it uses `names`, and
        the undefined names it used with an index"""
        self.skipped.append(_Skipped(self.line, tuple(sorted(set(names) | self.families))))

    # ---------------------------------------------------------- auto columns

    def add_column(self, name: str, value: Quantity | str | float, statement: str,
                   index: int | tuple[int, str | int] | None = None) -> Column | ProcessColumn | None:
        """The column of ``states`` for undefined `name`, which `statement`
        stores `value` in (``cp[3] = 4.18``), added and bound to `name`
        in the namespace; or ``None`` if there's no column to add, and the
        statement isn't run

        There's none to add if the namespace has no ``states`` table, if
        `value` isn't a number or a quantity, or if `name` is an unknown
        of its own from an earlier line. The column's units are those its
        name gives when they fit the value (``T_s`` in K, shown in °C),
        else the value's, else none (a plain number). A column the table
        holds but doesn't show is shown and used as it is.

        Elements of `name` that were unknowns (``cp[2]``, from step 2b)
        are now entries of the column the table doesn't have.

        An index of two states (``Qdot_loss[2, 3] = …``) adds the column
        to the ``processes`` table instead.

        :param index: the target's index (Default value = None)
        """
        from ..organization import ProcessTable, QuantityTable
        from ..units import Quantity

        import kilojoule

        # kj.states and kj.processes, whatever the notebook's own names
        table = kilojoule.states
        if isinstance(index, tuple) and len(index) == 2 and not _species_index(index, table):
            table = kilojoule.processes
        if not isinstance(table, QuantityTable) or name in self.registry.entries or self.defined(name):
            return None
        if isinstance(value, bool) or not isinstance(value, Quantity | numbers.Number):
            return None
        match = self._close_match(name)
        created = name not in table.dict
        if created:
            units, units_from = _column_units(name, value)
            column = table.add_property(name, units=units)
        else:
            column, units_from = table.add_property(name), "column"
        self.namespace[name] = column
        entries = self.registry.entries
        for key in [k for k in entries if isinstance(k, Indexed) and k.base == name]:
            entry = entries.pop(key)
            if table_cell(column, key.index) is not None:
                cell = Cell(column, key.index)
                entry.name, entry.base, entry.index = cell, None, None
                entry.column, entry.state = column, cell.state
                entries[cell] = entry
        self.registry.columns[name] = AutoColumn(name, column, table, self.line, statement, units_from, created, match)
        if name not in self.columns:
            self.columns.append(name)
        logger.debug("column %s added to %s, units %s (%s)", name, _table_name(table, self.namespace), column.units, units_from)
        return column

    def added_before(self, name: str, statement: str) -> None:
        """Note column `name` again if `statement` added it on an earlier
        run: re-running a cell shows what it showed the first time"""
        auto = self.registry.columns.get(name)
        if auto is None or auto.statement != statement or self.namespace.get(name) is not auto.column:
            return
        auto.line = self.line
        if name not in self.columns:
            self.columns.append(name)

    # ---------------------------------------------------------- evaluation

    def run(self, function: Callable, code: types.CodeType | None = None) -> Any:
        """``function(locals)``, with an unknown in the namespace for each
        undefined name a nested scope (a generator, a lambda) looks up,
        for as long as it runs

        :param code: the code object `function` runs, if it's a piece of
            the statement: one that reads a comprehension's index on its
            own (``M[i]`` of ``sum(y[i]*M[i] for i in ...)``) reads it
            from the namespace, where it isn't the index, and a table
            entry it doesn't find there isn't an unknown
        """
        injected = {}
        out_of_scope = code is not None and not self.bound.isdisjoint(code.co_names)
        token = _ACTIVE.set(None if out_of_scope else self)
        try:
            while True:
                try:
                    return function(self._locals)
                except NameError as error:
                    name = getattr(error, "name", None)
                    if not name or name in injected or name in self.bound or self.defined(name):
                        raise
                    injected[name] = self.supply(name)
                    self.namespace[name] = injected[name]
        finally:
            _ACTIVE.reset(token)
            for name, value in injected.items():
                if self.namespace.get(name) is value:
                    del self.namespace[name]

    # ---------------------------------------------------------- summary

    def summary(self) -> str:
        """The Markdown list of this run's unknowns, and of the columns it
        added to ``states``; ``""`` if none"""
        blocks = []
        if self.used or self.made or self.skipped:
            # (empty if the solver gave them all values)
            blocks.append(self._unknowns_summary())
        if self.variables_used or self.functions_used:
            blocks.append(self._variables_summary())
        # (a column the solver added goes when its value is cleared)
        columns = [n for n in self.columns if n in self.registry.columns]
        if columns:
            blocks.append("**New columns**\n\n" + "\n".join(f"- {self._column_note(n)}" for n in columns))
        return "\n\n".join(b for b in blocks if b)

    def _column_note(self, name) -> str:
        from ..display import name_to_latex

        auto = self.registry.columns[name]
        column = auto.column
        where = f"line {auto.line}" if auto.line is not None else "a statement"
        table = _table_name(auto.table, self.registry.namespace)
        if auto.units_from == "column":
            text = f"`{name}` wasn't defined, so {where} uses the `{table}` column ${name_to_latex(name)}$"
        else:
            text = f"`{name}` wasn't defined, so {where} adds a column ${name_to_latex(name)}$ to `{table}`"
        shown = column.shown_units
        units = _unit_text(shown) if shown in ("degC", "degF") else (
            f"{_pint_units(shown):~P}" if shown else "")
        if not units:
            text += ", dimensionless" + (": its value has no units" if auto.units_from is None else "")
        else:
            text += f", in {units}" + {"value": " from its value", "name": " from its name"}.get(auto.units_from, "")
        if auto.match:
            text += f" (did you mean `{auto.match}`?)"
        if auto.units_from == "column":
            line = f"{name} = {table}.add_property('{name}')"
        else:
            written = shown if shown in ("degC", "degF") else (f"{_pint_units(shown):~C}" if shown else "")
            line = f"{name} = {table}.add_property('{name}', units='{written}')"
        return text + f". Plain Python needs `{line}` first."

    def _unknowns_summary(self) -> str:
        from .. import styles
        from ..display import matrix_symbol, name_to_latex

        def symbol(name):
            entry = entries.get(name)
            design = entry is not None and entry.declaration is not None and entry.declaration.design
            text = name_to_latex(name) if entry is None else matrix_symbol(name_to_latex(name), entry.value)
            return f"${styles.apply('design' if design else 'unknown', text)}$"

        def joined(items):
            items = list(items)
            return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

        def lines(numbers):
            numbers = sorted(numbers)
            return ("line " if len(numbers) == 1 else "lines ") + joined(str(n) for n in numbers)

        from . import solver

        if self.shown is None:
            names = set(self.used) | set(self.made)
            names |= {d for n in names if n in self.registry.entries for d in self.registry.entries[n].depends}
            self.shown = {n: self.registry.entries[n] for n in names if n in self.registry.entries}
        # less those a later cell's solve gave values
        entries = {n: e for n, e in self.shown.items()
                   if not solver.sourced(n, self.registry, self.namespace)}
        rows = []
        for name, used_on in self.used.items():
            entry = entries.get(name)
            if entry is None or name in self.made:
                continue
            from . import calculus

            if entry.kind == "undefined" and calculus.is_function(entry.value):
                # T(t), with no T: a call form made it
                text = (f"{symbol(name)} is an unknown function of {calculus.variables_text(entry.value)}; "
                        f"used on {lines(used_on)}; " + _units_note(entry))
            elif entry.kind == "undefined" and isinstance(name, Cell):
                text = f"{symbol(name)} isn't in the table; used on {lines(used_on)}; " + _units_note(entry)
            elif entry.kind == "undefined":
                text = f"{symbol(name)} isn't defined"
                match = self._close_match(name.base if isinstance(name, Indexed) else name)
                if match:
                    text += f" (did you mean `{match}`?)"
                text += f"; used on {lines(used_on)}"
                text += "; " + _units_note(entry)
                if isinstance(name, str) and name != "d" and _is_display_form(name) and not _is_vector_entry(entry):
                    # cancel(x) on a calculation: a #= line's display form
                    call = "tex.NAME(…)" if name == "tex" else f"{name}(…)"
                    where = ("an assignment or an equation, or use `kj.cancel`" if name == "cancel"
                             else "a `#=` line")
                    text += f"; if it's meant as `{call}`, a display form, write it on {where}"
            elif entry.kind == "placeholder":
                text = f"{symbol(name)} is still to do, in an earlier cell; used on {lines(used_on)}"
            else:
                text = f"{symbol(name)}, from an earlier cell"
                if entry.depends:
                    text += ", depends on " + joined(symbol(d) for d in entry.depends)
                text += f"; used on {lines(used_on)}"
            if name in self.registry.needs:
                text += "; " + self.registry.needs[name]
            rows.append(text)
        for name in self.made:
            entry = entries.get(name)
            if entry is None:
                continue
            if entry.kind == "placeholder":
                text = f"{symbol(name)} is still to do"
                if entry.line is not None:
                    text += f" (line {entry.line})"
                text += "; " + _units_note(entry)
            elif entry.kind == "declared":
                design = entry.declaration is not None and entry.declaration.design
                from . import calculus

                if calculus.is_function(entry.value):
                    text = f"{symbol(name)} is an unknown function of {calculus.variables_text(entry.value)}, declared"
                else:
                    text = f"{symbol(name)} is " + ("a design variable" if design else "declared unknown")
                if entry.line is not None:
                    text += f" on line {entry.line}"
                text += "; " + _units_note(entry)
                if entry.declaration is not None:
                    text += "; " + _declaration_note(entry.declaration)
                if name in self.explored:
                    text += f"; explored in the trade-off on line {self.explored[name]}, not fixed"
            else:
                text = f"{symbol(name)}"
                if entry.line is not None:
                    text += f" (line {entry.line})"
                if entry.depends:
                    text += " depends on " + joined(symbol(d) for d in entry.depends)
                else:
                    text += " isn't defined before the line"
                text += "; " + _units_note(entry)
            if name in self.registry.needs:
                text += "; " + self.registry.needs[name]
            if name in self.removed and isinstance(name, Cell):
                text += f". The table held {self.removed[name]} for it before this run; that's removed"
            elif name in self.removed:
                text += f". It held {self.removed[name]} before this run; that's removed"
            rows.append(text)
        for skipped in self.skipped:
            text = f"Line {skipped.line} wasn't run" if skipped.line is not None else "A statement wasn't run"
            if skipped.uses:
                text += ": it uses " + joined(symbol(n) for n in skipped.uses)
            rows.append(text)
        if not rows:
            return ""
        return "**Unknowns**\n\n" + "\n".join(f"- {row}" for row in rows)

    def _variables_summary(self) -> str:
        """The Markdown list of the independent variables call forms made
        that this run used"""
        from .. import params
        from ..display import name_to_latex
        from ..units import display_units

        from . import calculus

        def where(used_on):
            numbers = [str(n) for n in sorted(used_on)]
            return ("line " if len(numbers) == 1 else "lines ") + (
                numbers[0] if len(numbers) == 1 else ", ".join(numbers[:-1]) + " and " + numbers[-1])

        rows = []
        for name, used_on in self.functions_used.items():
            entry = self.registry.entries.get(name)
            solved = self.namespace.get(name)
            if entry is not None and calculus.is_function(entry.value):
                variables = calculus.variables_text(entry.value)
            elif isinstance(solved, calculus.SolvedFunction):
                variables = calculus.variables_text(solved)
            else:
                continue
            rows.append(f"${name_to_latex(name)}$ is a function of {variables}; used on "
                        f"{where(used_on)}. {name} was {self.registry.replaced[name]} before; it's the "
                        f"function now, so `{name}[...]` isn't the table's in this notebook")
        functions = bool(rows)
        for name, used_on in self.variables_used.items():
            auto = self.registry.variables.get(name)
            if auto is None:
                continue
            text = f"${name_to_latex(name)}$ is an independent variable; used on {where(used_on)}; "
            units = getattr(auto.value, "units", None)
            if units is None:
                text += (f"no units: give a point with them, as in T({name}={name}_0), or set "
                         f"`solver.variables` (`{name} = 'units'`)")
            else:
                shown = _unit_text(display_units(auto.value) or f"{units:~P}" or "dimensionless")
                if auto.units_from == "point":
                    text += f"units {shown} from `{auto.point}`"
                else:
                    text += f"units {shown}, its `solver.variables` setting"
            if name in self.registry.replaced:
                text += f". {name} is {self.registry.replaced[name]} too: `{name}[...]` is still the table's"
            if name in self.worked_out:
                given = [f"${name_to_latex(other)}$" for other in self.worked_out[name]]
                text += (f". {' and '.join([', '.join(given[:-1]), given[-1]] if given[1:] else given)}, from an "
                         f"earlier cell, {'are functions' if given[1:] else 'is a function'} of it")
            rows.append(text)
        if not rows:
            return ""
        heading = "**Functions and variables**" if functions else "**Variables**"
        return heading + "\n\n" + "\n".join(f"- {row}" for row in rows)

    def _close_match(self, name):
        """A defined name that `name` is likely a typo of: the same but for
        letters that look alike (``h_l`` for ``h_1``), case, or two
        letters swapped, or a long name that is nearly the same. ``T_2``
        isn't taken for a typo of ``T_1``."""
        candidates = [
            other
            for other, value in self.namespace.items()
            if not other.startswith("_") and other != name and type(value).__name__ != "module"
        ]
        for other in candidates:
            if _looks_alike(name, other):
                return other
        if len(name) >= 6:
            found = difflib.get_close_matches(name, candidates, n=1, cutoff=0.85)
            if found:
                return found[0]
        return None


_CONFUSABLE = [set("l1I|"), set("O0o"), set("S5"), set("Z2")]


def _looks_alike(a: str, b: str) -> bool:
    """Whether `a` and `b` differ only in letters that look alike, in
    case, or by two neighbors swapped"""
    if len(a) != len(b) or a == b:
        return False
    if a.lower() == b.lower():
        return True
    differ = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(differ) == 2 and differ[1] == differ[0] + 1 and a[differ[0]] == b[differ[1]] and a[differ[1]] == b[differ[0]]:
        return True
    return all(any(a[i] in group and b[i] in group for group in _CONFUSABLE) for i in differ)


def _nested_bindings(node) -> frozenset:
    """The names `node` binds in nested scopes: comprehension targets,
    lambda arguments"""
    names = set()
    for child in ast.walk(node):
        match child:
            case ast.comprehension(target=target):
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
            case ast.Lambda(args=arguments):
                names.update(a.arg for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs))
                if arguments.vararg:
                    names.add(arguments.vararg.arg)
                if arguments.kwarg:
                    names.add(arguments.kwarg.arg)
    return frozenset(names)


_MISSING = object()


def resolved(node: ast.expr, namespace: dict[str, Any]) -> Any:
    """The object a name or a dotted name (``kj.Quantity``) in `node`
    refers to in `namespace`, or ``None`` if it isn't one or isn't
    defined"""
    match node:
        case ast.Name(id=name):
            value = namespace.get(name, _MISSING)
            if value is _MISSING:
                value = getattr(builtins, name, _MISSING)
            return None if value is _MISSING else value
        case ast.Attribute(value=base, attr=attr):
            owner = resolved(base, namespace)
            if owner is None:
                return None
            try:
                return getattr(owner, attr)
            except Exception:  # a property that raises is no Quantity
                return None
    return None


def is_quantity_call(node: ast.expr, namespace: dict[str, Any]) -> bool:
    """Whether `node` calls kiloJoule's Quantity, by whatever name:
    ``Quantity(300, "K")``, ``qty("300 K")``, ``kj.Quantity(…)``"""
    from ..units import Quantity

    if not isinstance(node, ast.Call):
        return False
    if namespace is None:  # no namespace to look in: the name decides
        return isinstance(node.func, ast.Name) and node.func.id in ("Quantity", "qty")
    return resolved(node.func, namespace) is Quantity


# functions that only calculate, so a line that uses unknowns can call
# them to work out its result with the unknowns as symbols; Quantity, by
# any name, too (is_quantity_call)
_PURE_FUNCTIONS = frozenset({"sum", "min", "max", "abs", "round", "pow", "float", "int"})
_PURE_METHODS = frozenset({"to", "to_base_units", "to_reduced_units", "to_root_units", "to_compact", "plus_minus"})
_MATH_MODULES = frozenset({"np", "numpy", "math"})


def _converted(source) -> bool:
    """Whether `source`, a line's right side as written, ends in a unit
    conversion, ``(...).to('g')``: its units then win over its name's"""
    if not isinstance(source, str):
        return False
    try:
        node = ast.parse(source, mode="eval").body
    except SyntaxError:
        return False
    from .render import without_conversion

    return without_conversion(node) is not node


def only_calculates(node: ast.expr, namespace: dict[str, Any]) -> bool:
    """Whether every call in `node` is one that only calculates:
    builtins such as ``sum`` and ``abs``, ``Quantity``, numpy's, math's and
    kiloJoule's math functions, and unit conversions; and an unknown
    function's value at a point, ``T(t_0)``, its derivative,
    ``kj.d(T)/kj.d(t)``, ``kj.at`` and ``kj.Integral``"""
    import math

    from .. import _math
    from . import calculus

    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        if is_quantity_call(child, namespace):
            continue
        match child.func:
            case ast.Name(id=name) if name in _PURE_FUNCTIONS:
                continue
            case ast.Attribute(value=ast.Name(id=module), attr=attr) if (
                    (attr in ("d", "at", "Integral") or attr in _math.__all__)
                    and calculus.is_kilojoule(namespace.get(module))):
                continue
            case ast.Name(id=name) if calculus.is_callable(_function_value(name, namespace)):
                continue
            case ast.Name(id=name):
                function = namespace.get(name)
                module = getattr(function, "__module__", None) or ""
                if module.split(".")[0] in ("numpy", "math") or function in vars(math).values() or (
                        module == _math.__name__):
                    continue
                if getattr(function, "kilojoule_calculates", False):
                    continue  # a formula's math function taking unknowns (formulas.Expansion.bound)
                return False
            case ast.Attribute(attr=attr) if attr in _PURE_METHODS:
                continue
            case ast.Attribute(value=ast.Name(id=module)) if module in _MATH_MODULES:
                continue
            case ast.Attribute() if _matrix.function_name(child, namespace) is not None:
                continue
            case _:
                return False
    return True


def _function_value(name, namespace):
    """What `name` holds, or the unknown it is: an unknown function, or
    one the solver solved, is called as ``T(t_0)``"""
    if name in namespace:
        return namespace[name]
    entry = registry(namespace).entries.get(name)
    return entry.value if entry is not None else None


def _note_line(used, name, line):
    """Add `line` to `name`'s lines in `used`"""
    lines = used.setdefault(name, [])
    if line is not None and line not in lines:
        lines.append(line)


def _is_function_entry(entry) -> bool:
    """Whether registry entry `entry` is an unknown function"""
    if entry is None:
        return False
    from . import calculus

    return calculus.is_function(entry.value)


def _written(form) -> str:
    """Call form `form` as written"""
    import ast

    return ast.unparse(form.node) if form.node is not None else f"{form.function}(...)"


def _column_text(value, namespace) -> str:
    """What a call form's name held, as Markdown: ``the `states` column``"""
    table = getattr(value, "table", None)
    if table is not None:
        return f"the `{_table_name(table, namespace)}` column"
    return _held(value)


def _is_display_form(name) -> bool:
    """Whether `name` is a ``#=`` line's display form (``cancel``,
    ``Sum``, ``tex``, ...: :mod:`.forms`)"""
    from . import forms

    return name in forms.FORMS or name == "tex"


def _units_for(name):
    """``(units, display, units_from)`` for unknown `name`: a table
    entry's column's, else those its name gives (:func:`units_from_name`)"""
    if isinstance(name, Cell):
        column = name.column
        if column.units is None:
            return None, None, None
        return column.units, column.display_units, "column"
    units, display = units_from_name(name.base if isinstance(name, Indexed) else name)
    return units, display, "name"


def _column_units(name, value):
    """``(units, units_from)`` for a new column `name` that `value` goes
    in: the units its name gives, if `value` is a plain number or has
    their dimensions; else `value`'s; else dimensionless (``""``). A
    temperature is given in the unit it's shown in (``"degC"``), so the
    column holds absolute temperatures and shows them in that unit."""
    from ..units import display_units

    units, display = units_from_name(name)
    if units is not None and (not hasattr(value, "units") or _same_dimensions(value, units)):
        return display or units, "name"
    if hasattr(value, "units"):
        return display_units(value) or value.units, "value"
    return "", None


def _pint_units(units):
    """`units` (text or a pint unit) as a pint unit"""
    from ..units import Quantity

    return Quantity(1, units).units


def _cell_fields(name) -> dict:
    """:class:`Entry`'s table-entry fields for `name`"""
    if isinstance(name, Cell):
        return {"column": name.column, "state": name.state}
    if isinstance(name, Indexed):
        return {"base": name.base, "index": name.index}
    return {}


def _bare_zero(value) -> bool:
    """Whether `value` is a 0 with no units, which fits any units"""
    if hasattr(value, "units"):
        return False
    try:
        return bool(value == 0)
    except Exception:
        return False


def _same_units(a, b) -> bool:
    """Whether `a` and `b` have the same dimensions (a plain number has
    none)"""
    from ..units import Quantity

    def dimensions(value):
        if isinstance(value, Quantity):
            return value.dimensionality
        return Quantity(1, "").dimensionality

    try:
        return dimensions(a) == dimensions(b)
    except Exception:
        return False


def _same_dimensions(value, units) -> bool:
    try:
        return value.dimensionality == value._REGISTRY.Quantity(1, units).dimensionality
    except Exception:
        return False


def _held(old) -> str:
    """What a name held before it became unknown, as Markdown"""
    from ..units import Quantity

    if isinstance(old, Quantity | numbers.Number) and not isinstance(old, bool):
        from ..display import numeric_to_string

        try:
            return f"${numeric_to_string(old).strip()}$"
        except Exception:
            pass
    return f"a `{type(old).__name__}`"


def is_declaration(value: Any) -> bool:
    """Whether `value` is what ``Unknown(...)`` gave, not yet named"""
    return is_unknown(value) and _is_dummy(value)


def declaration_latex(value: Quantity | sympy.Basic) -> str:
    """``Unknown("degC")`` as LaTeX: a plain ``?`` with
    its units, as a value still to find (``? °C``, as a placeholder's is);
    ``Unknown("degC", of=t)``, ``f(t) °C``; ``Design(...)``, ``?? mm``: two marks for a
    value that's chosen, not found; ``kj.Variable("min")``,
    *variable*"""
    from ..display import name_to_latex
    from ..units import display_units
    from . import calculus

    if is_vector(value):
        return value_latex(value)
    if calculus.is_variable(value):
        word = "\\text{variable}"
    elif calculus.is_function(value):
        # T = Unknown("degC", of=t), or of=(t, x)
        names = ",\\ ".join(name_to_latex(str(_magnitude(v))) for v in calculus.function_variables(value))
        word = f"f\\left( {names} \\right)"
    else:
        return placeholder_latex(value)
    units = getattr(value, "units", None)
    if units is None:
        return word
    shown = display_units(value)
    unit_text = f"{value._REGISTRY.Unit(shown):~L}" if shown else f"{units:~L}"
    if not unit_text:
        return word
    if calculus.is_function(value):
        return f"{word}\\ {unit_text}"
    return f"{word}\\ \\left[ {unit_text} \\right]"


def _question(value) -> str:
    """The value of what has none yet: ``?`` for an unknown, still to
    find, and ``??`` for a design variable, still to choose. A group, so
    it's an ordinary symbol, spaced from the = as a value is"""
    return "{??}" if is_design(value) else "{?}"


def placeholder_latex(value: Quantity | sympy.Basic) -> str:
    """A placeholder's right side (``x = ...``) as LaTeX: a
    plain ?, with its units. The target's name carries the unknown's
    style; the ? is its value, still to find, and is written as one"""
    text = _question(value)
    units = getattr(value, "units", None)
    if units is None:
        return text
    from ..units import display_units

    shown = display_units(value)
    unit_text = f"{value._REGISTRY.Unit(shown):~L}" if shown else f"{units:~L}"
    return f"{text}\\ {unit_text}" if unit_text else text


def _is_dummy(value) -> bool:
    """Whether `value` is the symbol ``Unknown(...)`` gave, alone or with
    units, or its function, before it's assigned to a name"""
    from . import calculus

    if _holds_objects(_magnitude(value)):
        return any(isinstance(_magnitude(item), _classes()[1]) for _, item in _matrix.elements(_magnitude(value)))
    _, unnamed, _, named = _classes()
    return isinstance(_magnitude(value), (unnamed, named)) or calculus.is_unnamed_function(value)


def _units_note(entry) -> str:
    if _is_vector_entry(entry):
        return _vector_note(entry)
    units = getattr(entry.value, "units", None)
    if units is None and entry.declaration is not None and entry.declaration.design:
        # a ratio, a count or a refrigerant's name, as often as a slip
        return "no units"
    if units is None and entry.kind == "placeholder":
        return f"no units: give them in a comment, `{entry.name} = ...   # [kJ/kg]`"
    if units is None:
        return "no units: declare them with `name = Unknown('units')`".replace("name", entry.name)
    from ..units import display_units

    shown = display_units(entry.value) or f"{units:~P}" or "dimensionless"
    if entry.units_from == "name":
        return f"units {_unit_text(shown)} from its name"
    if entry.units_from == "column":
        return f"units {_unit_text(shown)} from its column"
    return f"units {_unit_text(shown)}"


def _vector_note(entry) -> str:
    """An unknown vector's size and units"""
    from ..units import display_units

    shape = _matrix.shape(entry.value)
    kind = f"a vector of {shape[0]}" if len(shape) == 1 else f"a {shape[0]} by {shape[1]} matrix"
    if isinstance(entry.value, _matrix.MixedArray):
        return kind + ", each element in its own units"
    units = display_units(entry.value) or f"{entry.value.units:~P}"
    if not units:
        if entry.units_from is None and entry.kind == "undefined":
            return f"{kind}, no units: declare them with `{entry.name} = Unknown('units', size={shape[0]})`"
        return f"{kind}, dimensionless"
    return f"{kind}, in {_unit_text(units)}" + (" from its name" if entry.units_from == "name" else "")


def _declaration_note(declared) -> str:
    """A :class:`Declaration` as Markdown: ``guess $25\\ °C$, at least $0\\ °C$``"""

    def shown(value):
        if not hasattr(value, "units"):
            return f"${value:g}$" if not _complex.is_complex(value) else f"${_complex.latex(value, '{:g}'.format)}$"
        return _held(value)

    parts = ["can be a complex number"] if declared.complex else []
    if declared.values is not None:
        values = [shown(v) if isinstance(v, numbers.Real) or hasattr(v, "units") else f"`{v}`"
                  for v in declared.values]
        if len(values) > 6:
            parts.append(f"one of {len(values)} values: " + ", ".join(values[:3] + ["…"] + values[-2:]))
        else:
            parts.append("one of " + ", ".join(values))
    if declared.guess is not None:
        parts.append(f"guess {shown(declared.guess)}")
    if declared.low is not None and declared.high is not None:
        parts.append(f"between {shown(declared.low)} and {shown(declared.high)}")
    elif declared.low is not None:
        parts.append(f"at least {shown(declared.low)}")
    elif declared.high is not None:
        parts.append(f"at most {shown(declared.high)}")
    return ", ".join(parts)


def _unit_text(units) -> str:
    return {"degC": "°C", "degF": "°F"}.get(str(units), str(units))


# ------------------------------------------------------------------ display

def known_role(namespace: dict[str, Any], value: Any) -> str:
    """The style role of a name or table entry with `value`:
    ``optimized`` for a design variable the optimizer gave it, ``solved`` if
    the solver gave it or the optimizer solved it on the way, else
    ``known``"""
    found = _REGISTRIES.get(id(namespace))
    if found is None or found.namespace is not namespace:
        return "known"
    for solved in found.solved.values():
        if solved.value is value:
            declared = getattr(solved.entry, "declaration", None)
            return "optimized" if declared is not None and declared.design else "solved"
    return "known"


def role(value: Quantity | MixedArray | sympy.Basic | None = None) -> str:
    """The style role of the unknown `value` (:mod:`kilojoule.styles`):
    ``design`` for a design variable, else ``unknown``"""
    return "design" if is_design(value) else "unknown"


def style(latex: str, value: Quantity | MixedArray | sympy.Basic | None = None) -> str:
    """`latex` styled as the unknown `value`: in ``params["styles.unknown"]``
    (gray, with an orange dot ahead of it, unless changed), or
    ``params["styles.design"]`` for a design variable (gray, with a blue
    diamond ahead of it; :mod:`kilojoule.styles`)"""
    from .. import styles

    return styles.apply(role(value), latex)


def styled(latex: str, value: Quantity | MixedArray | sympy.Basic | None = None) -> str:
    """`latex` styled as the unknown `value`, unless it already is"""
    from .. import styles

    return styles.applied(role(value), latex)


def element_latex(symbol: sympy.Basic) -> str:
    """The symbol of an unknown vector's element, ``d[1]``, as LaTeX"""
    from ..display import element_subscript, name_to_latex, subscript_base

    index = symbol.kilojoule_index
    return (f"{{{subscript_base(name_to_latex(symbol.kilojoule_base))}}}"
            f"_{{ {element_subscript(index if isinstance(index, tuple) else (index,))} }}")


def value_latex(value: Quantity | MixedArray | sympy.Basic, significant_figures: int = 5) -> str:
    """An unknown value as LaTeX: an unknown alone is its symbol, styled;
    an expression of unknowns is shown with its numbers rounded and its
    units"""
    from ..display import name_to_latex
    from . import calculus

    if isinstance(value, _index.Indexed):
        from . import indices

        return indices.value_latex(value)
    sympy = _sympy()
    magnitude = _magnitude(value)
    if _holds_objects(magnitude):
        from ..display import array_latex

        return array_latex(value)
    # an unnamed unknown, Unknown("kJ"), is shown as a ?: a value still to find
    unnamed = _classes()[1]
    names = {s: _question(value) if isinstance(s, unnamed) else style(
                 element_latex(s) if hasattr(s, "kilojoule_base") else name_to_latex(s.name), s)
             for s in _unknown_symbols(magnitude)}
    if isinstance(magnitude, _classes()[0]):
        return names[magnitude]
    rounded = magnitude.xreplace({f: _digits.sympy_float(f, significant_figures) for f in magnitude.atoms(sympy.Float)})
    if not names and calculus.of_variables(value):
        # a coefficient of 1.0 isn't written: x, not 1.0 x
        rounded = rounded.xreplace({f: sympy.Integer(int(f)) for f in rounded.atoms(sympy.Float) if abs(float(f)) == 1})
        names = {s: name_to_latex(s.name) for s in rounded.free_symbols}
    # parenthesize_super: a name with a raised mark ahead of it has a ^ in
    # its LaTeX, and is one symbol: {name}^{2}, not (name)^{2}
    text = _complex.expression_latex(rounded, symbol_names=names, parenthesize_super=False)
    units = getattr(value, "units", None)
    if units is None:
        return text
    from ..units import display_units

    shown = display_units(value)
    if shown and isinstance(magnitude, sympy.Symbol):
        # a lone unknown temperature (Unknown("degC")) is kept in K but
        # labeled in the unit it's shown in, as a known one is; it has no
        # number to convert. An expression of unknowns keeps K, which
        # can't be relabeled without the offset.
        units = type(value)(1, shown).units
    unit_text = f"{units:~L}"
    if not unit_text:
        return text
    if isinstance(magnitude, sympy.Add):
        text = f"\\left( {text} \\right)"
    return f"{text}\\ {unit_text}"
