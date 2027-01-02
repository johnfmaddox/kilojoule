"""What a calculation records of a value, saved with the notebook

A ``%%kilojoule`` cell saves the values its ``find`` answers and rubric
items assigned, in its output's metadata. The answer checks and the
grading tools (:mod:`kilojoule.rubric`) read them from there.
"""

from __future__ import annotations

from typing import Any, Optional


def value_record(value: Any) -> Optional[dict]:
    """A value as a rubric item records it: ``{"base": magnitude in base
    units (a list for an array), "base_units": ..., "units": its display
    units}``, or ``None`` for a value that isn't a number or a quantity
    (text, an object, a table) or isn't finite"""
    import numpy as np

    from ..units import Quantity

    if isinstance(value, bool):
        return None
    if isinstance(value, Quantity):
        from . import _units_text

        try:
            base = value.to_base_units()
        except Exception:  # an offset unit pint won't convert, a symbolic magnitude
            return None
        magnitude = _numbers(base.magnitude)
        if magnitude is None:
            return None
        return {"base": magnitude, "base_units": f"{base.units:~C}", "units": _units_text(value) or ""}
    if isinstance(value, (int, float, np.integer, np.floating, np.ndarray, list, tuple)):
        magnitude = _numbers(value)
        if magnitude is None:
            return None
        return {"base": magnitude, "base_units": "", "units": ""}
    return None


def _numbers(magnitude):
    """A magnitude as JSON numbers (a float, or a list of them), or
    ``None`` if it isn't real numbers or isn't finite. A complex number
    is left to be scored by hand."""
    import numpy as np

    from .. import _complex

    try:
        if _complex.is_complex(magnitude):
            magnitude = _complex.settled(magnitude)
            if _complex.is_complex(magnitude):
                return None
        array = np.asarray(magnitude, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    if array.ndim == 0:
        return float(array)
    return array.tolist()
