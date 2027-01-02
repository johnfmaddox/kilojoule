"""What kiloJoule's tools share: the formulas a tool names as its own, the
values it is given, and the uncertainty of what it finds

A tool such as :class:`kilojoule.compressible.Nozzle` works with plain
numbers: it chooses between cases, brackets roots and solves systems,
none of which a value with an uncertainty can go through one operation
at a time. Its results get their uncertainty afterwards, by sequential
perturbation (:func:`propagated`): the whole solution is worked out again
with each uncertain value raised and lowered by its uncertainty, and half
the difference is that value's part in each result. With Monte Carlo on,
it is worked out for each trial instead.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from typing import Any

import numpy as np

from . import _uncertainty as _package
from ._uncertainty import _core as _uncertainty
from .units import Quantity
from ._uncertainty import _digits


def used(*names: str) -> list:
    """The library's formulas by these names, each noted as used so that
    ``kj.Sources()`` lists its sources, as when a notebook evaluates it"""
    from . import formulas
    from .references import _sources

    found = []
    for name in names:
        formula = formulas.get(name)
        _sources.record_formula(formula)
        found.append(formula)
    return found


def quantity(value: Any, units: str, what: str) -> Any:
    """`value` as a quantity; a plain number is taken to be in `units`

    :raises ValueError: for a quantity whose units don't convert
    """
    if hasattr(value, "units"):
        try:
            value.to(units or "dimensionless")
        except Exception as error:
            raise ValueError(f"{what} must be in {units or 'no units'} or units that convert ({error})") from None
        return value
    return Quantity(float(value), units)


def with_units(value: Any, units: Any, what: str) -> Any:
    """`value`, an input that has units, as it is if it's a quantity; 0 is
    the same in any units, except a temperature's, so it may be a plain
    number

    :param units: units it converts to, an angle's too, and "K" for a
        temperature; empty for an input that has none, which a plain number
        gives
    :raises TypeError: for any other number, whose units aren't known
    :raises ValueError: for a quantity whose units don't convert
    """
    if not hasattr(value, "units"):
        if isinstance(value, numbers.Real) and value == 0 and units != "K":
            return Quantity(0.0, units)
        named = units if isinstance(units, str) else f"{units:~P}"
        if not named:
            return quantity(value, named, what)
        given = (f"the number {value!r}" if isinstance(value, numbers.Real) else "plain numbers" if np.ndim(value)
                 else f"{type(value).__name__} {value!r}")
        raise TypeError(f"{what} has units, so it's given as a quantity (in {named}, or anything that converts), "
                        f"not {given}")
    return quantity(value, units, what)


def number(value: Any, units: str | None = None) -> float:
    """A quantity's number in `units` (its own if none are given), or a
    plain number as it is"""
    if hasattr(value, "units"):
        value = value.to(units) if units is not None else value
        return float(value.magnitude)
    return float(value)


def propagated(function: Callable, *args: Any, what: str | None = None, **kwargs: Any) -> Any:
    """``function(*args, **kwargs)``, with the uncertainty that the
    uncertainties of its arguments give each of its results

    :param function: a function of quantities (or lists or dictionaries
        of them) that gives a quantity, or a tuple, list or dictionary of
        quantities and numbers; it works with their numbers
    :param what: its name in a warning
    :returns: its result, each value with its uncertainty
    """
    with _uncertainty.untracked():
        result = function(*args, **kwargs)
    if not _uncertainty.tracking() or not _uncertainty.tracked_in(*args, *kwargs.values()):
        return result
    return _settled(_uncertainty.through(function, args, kwargs, result, _package.dimensionless, what=what))


def _settled(result: Any) -> Any:
    """`result` with the changes that are only rounding left out: a
    solution found again with one value raised gives the results that
    don't depend on that value back to the last digit or two, not exactly"""
    values = result.values() if isinstance(result, dict) else result if isinstance(result, (list, tuple)) else [result]
    for value in values:
        spread = _uncertainty.spread_of(value)
        if spread is None or spread.own or spread.draws is not None:
            continue
        size = np.abs(np.asarray(value.magnitude, dtype=float))
        kept = {}
        for cause, change in spread.shared.items():
            change = _uncertainty.settled(change, size)
            if np.any(change):
                kept[cause] = change
        if len(kept) < len(spread.shared):
            _uncertainty.attach(value, _uncertainty.Spread(kept, (), spread.bend, spread.told, None, spread.linear)
                                if kept else None)
    return result


def results(rows: list) -> str:
    """A line of a tool's steps that shows results it doesn't work out
    line by line, as a table

    :param rows: ``(name, value)`` pairs, the value a quantity or text
    """
    body = "\n".join(f"| {name} | {value if isinstance(value, str) else said(value)} |" for name, value in rows)
    return f'"""\n| Result | |\n| --- | --- |\n{body}\n"""'


def shown(value: Any, units: str | None = None) -> str:
    """A result as a table writes it, in `units` if given: as it prints by
    itself, with its uncertainty where it has one"""
    if not hasattr(value, "units"):
        return said(value)
    return str(value.to(units) if units else value)


def said(value: Any, units: str | None = None) -> str:
    """A quantity as short text, in `units` if given: what names a tool,
    where an uncertainty would be in the way"""
    if not hasattr(value, "units"):
        return _digits.as_printed(float(value), 5)
    value = value.to(units) if units else value
    try:
        number = _digits.as_printed(float(value.magnitude), 5)
    except (TypeError, ValueError):
        number = str(value.magnitude)
    return f"{number} {value.units:~P}".strip()
