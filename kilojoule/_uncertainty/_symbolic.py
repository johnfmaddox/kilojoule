"""The uncertainty of an expression: a value that's a function of a
variable (``kj.Variable``), or has an unknown in it

Such a value's magnitude is a sympy expression, with the numbers it was
made from already in it, so their uncertainties can't be found again by
raising and lowering them. Instead the expression keeps, beside it, how
it changes with each cause of uncertainty: for each cause, the change as
an expression of its own, in the value's units. The rules of arithmetic
give the changes of a sum, a product and a power, as they do for
numbers; a derivative's are the derivatives of the changes, an integral's
their integrals, and the value at a point has the changes there.

They're kept in the quantity's ``__dict__`` under :data:`ATTRIBUTE`, a
dictionary ``{Cause: expression}``. A number's own spread, with one
change for each cause, is read as one with constant changes.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from .. import _complex
from . import _check, _core
from ._core import Cause, Spread

logger = logging.getLogger(__name__)

#: the name the changes are kept under in a quantity's ``__dict__``
ATTRIBUTE = "_changes"


def has(*values: Any) -> bool:
    """Whether one of `values` is an expression that keeps its changes"""
    for value in values:
        holder = getattr(value, "__dict__", None)
        if holder is not None and ATTRIBUTE in holder:
            return True
    return False


def changes_of(value: Any) -> dict[Cause, Any] | None:
    """How `value` changes with each cause of its uncertainty: an
    expression's changes, or those of one number's spread; ``None`` for an
    exact value, an array of numbers, or anything that isn't a quantity"""
    holder = getattr(value, "__dict__", None)
    if holder is None:
        return None
    found = holder.get(ATTRIBUTE)
    if found is not None:
        return found
    spread = holder.get(_core.ATTRIBUTE)
    if spread is None or spread.own:
        return None
    if all(isinstance(change, float) for change in spread.shared.values()):
        return spread.shared
    return None


def is_expression(magnitude: Any) -> bool:
    """Whether `magnitude` is a sympy expression, or an array of them"""
    if hasattr(magnitude, "free_symbols"):
        return True
    return isinstance(magnitude, np.ndarray) and magnitude.dtype == object


def _is_zero(change) -> bool:
    if isinstance(change, np.ndarray):
        return all(_is_zero(item) for item in change.flat)
    try:
        return bool(change == 0)
    except Exception:
        return False


def attach(quantity: Any, changes: dict[Cause, Any] | None) -> Any:
    """Give `quantity`, one just calculated, its changes: kept as they are
    beside an expression, and as a spread beside a number"""
    holder = getattr(quantity, "__dict__", None)
    if holder is None:
        return quantity
    holder.pop(ATTRIBUTE, None)
    if not changes or not _core.tracking():
        return quantity
    changes = {cause: change for cause, change in changes.items() if not _is_zero(change)}
    if not changes:
        return quantity
    magnitude = getattr(quantity, "_magnitude", None)
    if _core.is_numeric(magnitude):
        return _core.attach(quantity, as_spread(changes))
    if is_expression(magnitude):
        holder[ATTRIBUTE] = changes
    elif _complex.is_complex(magnitude):
        _core.not_followed(quantity)
    return quantity


def as_spread(changes: dict[Cause, Any] | None) -> Spread | None:
    """`changes` that are all numbers by now, as a number's spread; one
    that isn't a number (it still has a symbol in it) is left out. An
    imaginary part that's only rounding isn't one: the change of
    ``abs(W)`` is worked out with complex numbers"""
    shared = {}
    for cause, change in (changes or {}).items():
        try:
            if isinstance(change, np.ndarray):
                number = _complex.settled(change if change.dtype.kind in "fiu" else change.astype(complex))
            else:
                number = _complex.number(change, _complex.NOISE)
        except (TypeError, ValueError):
            continue
        if _complex.is_complex(number):
            continue
        if np.all(np.isfinite(number)) and np.any(number):
            shared[cause] = number
    if not shared:
        return None
    _check.say_first_order()
    return Spread(shared, (), _core.UNKNOWN, linear=True)


def times(a: Any, b: Any) -> Any:
    """``a*b``, element by element if one is an array of expressions"""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.multiply(a, b)
    return a*b


def over(a: Any, b: Any) -> Any:
    """``a/b``, element by element if one is an array of expressions"""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.divide(a, b)
    return a/b


def plus(parts: list[tuple[Any, dict[Cause, Any] | None]]) -> dict[Cause, Any]:
    """The changes of a sum of values, each times a factor

    :param parts: ``(factor, changes)`` pairs
    """
    found = {}
    for factor, changes in parts:
        for cause, change in (changes or {}).items():
            term = change if isinstance(factor, (int, float)) and factor == 1 else times(change, factor)
            if cause in found:
                term = np.add(found[cause], term) if isinstance(term, np.ndarray) or isinstance(
                    found[cause], np.ndarray) else found[cause] + term
            found[cause] = term
    return found


def each(changes: dict[Cause, Any] | None, function: Callable) -> dict[Cause, Any]:
    """`changes` with `function` applied to each; one it fails for is
    left out"""
    found = {}
    for cause, change in (changes or {}).items():
        try:
            found[cause] = function(change)
        except Exception as error:
            logger.debug("the change with %s couldn't be followed: %s", cause, error)
    return found


def at(changes: dict[Cause, Any] | None, substitutions: dict) -> dict[Cause, Any]:
    """`changes` with values put in for symbols"""
    import sympy

    def put(change):
        if isinstance(change, np.ndarray):
            out = np.empty(change.shape, dtype=object)
            for index in np.ndindex(*change.shape):
                out[index] = put(change[index])
            return out
        found = sympy.sympify(change).subs(substitutions)
        return float(found) if found.is_number and found.is_real else found

    return each(changes, put)


def gathered(found: Any, items: np.ndarray) -> Any:
    """`found`, an array of expressions put together from `items`, with
    the changes of each of them"""
    if not _core.tracking():
        return found
    listed = [changes_of(item) for item in items.flat]
    causes = dict.fromkeys(cause for changes in listed if changes for cause in changes)
    if not causes:
        return found
    changes = {}
    for cause in causes:
        array = np.empty(items.shape, dtype=object)
        for index, item_changes in zip(np.ndindex(*items.shape), listed):
            array[index] = (item_changes or {}).get(cause, 0)
        changes[cause] = array
    return attach(found, changes)


@contextlib.contextmanager
def guarded(what: str) -> Iterator[None]:
    """An expression's changes never stop a calculation: an error in
    working them out is logged, and the value goes without them"""
    try:
        yield
    except Exception as error:
        logger.debug("the uncertainty of %s couldn't be followed: %s", what, error, exc_info=True)
