"""Array arguments for lookups that take one state at a time

A property lookup given an array for one argument and single values for
the others gives an array: the property at each element, the others held.
Arrays given together broadcast as NumPy's do (a 2 × 1 array of
temperatures and 3 pressures give 2 × 3 values), and a list of quantities,
``[qty(300, "K"), qty(350, "K")]``, is an array of them.
"""

from __future__ import annotations

import numbers

import numpy as np
from collections.abc import Callable
from typing import Any


def _magnitude(value):
    return getattr(value, "magnitude", value)


def _is_quantity(value):
    return hasattr(value, "magnitude") and hasattr(value, "units")


def as_array(value: Any) -> Any:
    """`value`, or a list or tuple of quantities as one array quantity in
    the first one's units, and of numbers as an array

    :raises TypeError: if the quantities' units don't convert
    """
    if not isinstance(value, (list, tuple)) or not value:
        return value
    if all(isinstance(v, numbers.Number) and not isinstance(v, bool) for v in value):
        return np.asarray(value, dtype=float)
    if any(_is_quantity(v) for v in value):
        first = next(v for v in value if _is_quantity(v))
        try:
            magnitudes = [v.to(first.units).magnitude if _is_quantity(v)
                          else type(first)(v, "").to(first.units).magnitude for v in value]
        except Exception as error:
            raise TypeError(f"a list of values must all convert to {first.units:~P}: {error}") from None
        result = type(first)(np.asarray(magnitudes, dtype=float), first.units)
        display = first.__dict__.get("display_units")
        if display is not None:
            result.display_units = display
        return result
    return value


def _arrays(kwargs):
    return {name: value for name, value in kwargs.items()
            if not isinstance(value, (str, bool)) and np.ndim(_magnitude(value)) > 0}


def _with_magnitude(value, magnitude):
    """`magnitude`, in the units of `value` if it has any"""
    if not _is_quantity(value):
        return magnitude
    result = type(value)(magnitude, value.units)
    display = value.__dict__.get("display_units")
    if display is not None:
        result.display_units = display
    return result


def _element(value, shape, index):
    return _with_magnitude(value, np.broadcast_to(np.asarray(_magnitude(value)), shape)[index].item())


def _flat(value, shape):
    return _with_magnitude(value, np.broadcast_to(np.asarray(_magnitude(value)), shape).ravel())


def _all_at_once(lookup, kwargs, arrays, shape):
    """The lookup's values from one call with one-dimensional arrays, or
    ``None`` where a state has none: looked up by itself, it says why"""
    try:
        result = lookup(**{**kwargs, **{name: _flat(value, shape) for name, value in arrays.items()}})
        magnitude = np.asarray(_magnitude(result), dtype=float)
    except Exception:
        return None
    if magnitude.shape != (int(np.prod(shape)),) or not np.isfinite(magnitude).all():
        return None
    return _with_magnitude(result, magnitude.reshape(shape))


def _stacked(results, shape):
    """The values of each element, `results` in the order of
    ``np.ndindex(shape)``, as one array of that shape"""
    first = results[0]
    if not _is_quantity(first):
        return np.asarray(results).reshape(shape)
    magnitudes = np.asarray([r.to(first.units).magnitude for r in results], dtype=float).reshape(shape)
    result = type(first)(magnitudes, first.units)
    display = first.__dict__.get("display_units")
    if display is not None:
        result.display_units = display
    return result


def elementwise(lookup: Callable, kwargs: dict[str, Any], vectorized: bool = False) -> Any:
    """``lookup(**kwargs)``, with the array values among `kwargs`
    broadcast: the lookup's value at each element, as an array

    :param vectorized: `lookup` takes one-dimensional arrays of the same
        length itself (CoolProp's PropsSI does), so those are passed to it
        whole, and arrays of other shapes as one-dimensional ones
    :raises ValueError: if the arrays' shapes don't broadcast together
    """
    kwargs = {name: as_array(value) for name, value in kwargs.items()}
    arrays = _arrays(kwargs)
    if not arrays:
        return lookup(**kwargs)
    shapes = {name: np.shape(_magnitude(value)) for name, value in arrays.items()}
    try:
        shape = np.broadcast_shapes(*shapes.values())
    except ValueError:
        shown = ", ".join(f"{name} {s}" for name, s in shapes.items())
        raise ValueError(f"arrays of shapes that don't broadcast together: {shown}") from None
    if vectorized and len(shape) == 1 and all(s == shape for s in shapes.values()):
        return lookup(**kwargs)
    if 0 in shape:
        raise ValueError("an empty array has no values to look up")
    if vectorized:
        result = _all_at_once(lookup, kwargs, arrays, shape)
        if result is not None:
            return result
    results = [lookup(**{**kwargs, **{name: _element(value, shape, index) for name, value in arrays.items()}})
               for index in np.ndindex(shape)]
    return _stacked(results, shape)
