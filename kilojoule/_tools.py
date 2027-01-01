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

A tool that looks properties up on its way, at states it finds itself,
has their sources' uncertainties too. It takes each number it looks up
from :func:`number_found`, and :func:`followed` solves it again with each
source's values raised and lowered together.
"""

from __future__ import annotations

import contextlib
import contextvars
import numbers
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from . import _uncertainty as _package
from ._uncertainty import _check, _core as _uncertainty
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


def propagated(function: Callable, *args: Any, what: str | None = None, result: Any = None, **kwargs: Any) -> Any:
    """``function(*args, **kwargs)``, with the uncertainty that the
    uncertainties of its arguments give each of its results

    :param function: a function of quantities (or lists or dictionaries
        of them) that gives a quantity, or a tuple, list or dictionary of
        quantities and numbers; it works with their numbers
    :param what: its name in a warning
    :param result: what it gives for these arguments, if that has been
        found already
    :returns: its result, each value with its uncertainty
    """
    if result is None:
        with _uncertainty.untracked():
            result = function(*args, **kwargs)
    if not _uncertainty.tracking() or not _uncertainty.tracked_in(*args, *kwargs.values()):
        return result
    return _settled(_uncertainty.through(function, args, kwargs, result, _package.dimensionless, what=what))


def _settled(result: Any) -> Any:
    """`result` with the changes that are only rounding left out: a
    solution found again with one value raised gives the results that
    don't depend on that value back to the last digit or two, not exactly"""
    if isinstance(result, (dict, list, tuple)):
        for value in result.values() if isinstance(result, dict) else result:
            _settled(value)
    else:
        spread = _uncertainty.spread_of(result)
        if spread is None or spread.own or spread.draws is not None:
            return result
        size = np.abs(np.asarray(result.magnitude, dtype=float))
        kept = {}
        for cause, change in spread.shared.items():
            change = _uncertainty.settled(change, size)
            if np.any(change):
                kept[cause] = change
        if len(kept) < len(spread.shared):
            _uncertainty.attach(result, _uncertainty.Spread(kept, (), spread.bend, spread.told, None, spread.linear)
                                if kept else None)
    return result


#: an uncertainty up to this part of its value is too small for a warning that it's a poor estimate: it's about what a
#: solution followed along a table is good to
_SLIGHT = 1e-5


class _Following:
    """What :func:`number_found` notes, and what it takes into account,
    while a tool's uncertainty is followed"""

    def __init__(self) -> None:
        #: the causes of the uncertainties of what's been found
        self.causes: dict = {}
        #: the causes being tried now, and by how many times their uncertainty each is off
        self.moves: dict = {}
        #: what's been found, by its key: its number, and how that changes with each cause
        self.found: dict = {}


_following: contextvars.ContextVar[_Following | None] = contextvars.ContextVar("following", default=None)


def number_found(find: Callable[[], Any], units: str, key: Any = None) -> np.ndarray:
    """The number, in `units`, of a value a tool finds on its way to its
    solution: a property it looks up, a correlation it evaluates, or what
    a function it was given returns

    While the tool's uncertainty is followed (:func:`followed`), the
    causes of this value's own are noted, and the number is moved by the
    ones that are being tried.

    :param find: gives the value, a quantity or a number
    :param key: what the value depends on, hashable: one that was found
        before, with the same key, isn't looked up again while an
        uncertainty is followed
    """
    state = _following.get()
    if state is None:
        value = find()
        return np.asarray(value.to(units).magnitude if hasattr(value, "units") else value, dtype=float)
    if key is None or key not in state.found:
        with _uncertainty.tracked():
            value = find()
            value = value.to(units) if hasattr(value, "units") else value
        spread = _uncertainty.spread_of(value)
        found = (np.asarray(getattr(value, "magnitude", value), dtype=float), {} if spread is None else dict(spread.shared))
        for cause in found[1]:
            state.causes.setdefault(cause)
        if key is not None:
            state.found[key] = found
    else:
        found = state.found[key]
    number, changes = found
    for cause, times in state.moves.items():
        if cause in changes:
            number = number + times*np.asarray(changes[cause], dtype=float)
    return number


def moved() -> bool:
    """Whether the numbers a tool finds are moved now by the uncertainty
    of a source of theirs"""
    state = _following.get()
    return state is not None and bool(state.moves)


@contextlib.contextmanager
def unmoved() -> Iterator[None]:
    """Find numbers as their sources give them inside a ``with``, whatever
    uncertainty is being tried"""
    state = _following.get()
    if state is None:
        yield
        return
    moves, state.moves = state.moves, {}
    try:
        yield
    finally:
        state.moves = moves


def followed(solve: Callable[[dict], Any], given: dict, what: str) -> Any:
    """``solve(given)``, with the uncertainty that comes from what was given
    and from what is found on the way (:func:`number_found`)

    It is solved twice more for each uncertain value given and for each
    source of the properties it looks up. That is too long to do for
    every trial of Monte Carlo, so the uncertainty is to first order then
    too, as a differential equation's is.

    :param solve: a function of `given`, with the same numbers and arrays
        in its result each time
    :param given: everything the solution depends on, by name; the values
        can be quantities, or dictionaries of them
    :param what: what is solved, for a warning
    """
    state = _Following()
    token = _following.set(state)
    drawing = _uncertainty.drawing()
    try:
        with _uncertainty.following("first-order" if drawing else None):
            # its warnings were given when the tool itself was solved
            with _uncertainty.untracked(), _uncertainty.quietly(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = solve(given)
                sources = {cause: Quantity(0.0, "") for cause in state.causes}
            for cause, value in sources.items():
                _uncertainty.attach(value, _uncertainty.single(cause, 1.0))

            def again(given, sources):
                state.moves = {cause: times for cause, value in sources.items() if (times := float(value.magnitude))}
                return solve(given)

            result = propagated(again, given, sources, what=what, result=result)
    finally:
        _following.reset(token)
    for value in (uncertain := _uncertainty.tracked_in(result)):
        spread = _uncertainty.spread_of(value)
        slight = np.asarray(spread.size()) <= _SLIGHT*np.abs(np.asarray(value.magnitude, dtype=float))
        if np.all(slight):
            spread.bend = 0.0
        elif np.any(slight):
            spread.bend = np.where(slight, 0.0, spread.bend)
    if drawing and uncertain:
        for value in uncertain:
            _uncertainty.spread_of(value).linear = True
        _check.say_first_order(f"The results of {what} have their uncertainty to first order, and so does what's calculated "
                               "from them: Monte Carlo doesn't solve it again in every trial.")
    return result


def results(rows: list) -> str:
    """A line of a tool's steps that shows results it doesn't work out
    line by line, as a table

    :param rows: ``(name, value)`` pairs, the value a quantity or text
    """
    body = "\n".join(f"| {name} | {value if isinstance(value, str) else shown(value)} |" for name, value in rows)
    return f'"""\n| Result | |\n| --- | --- |\n{body}\n"""'


def shown(value: Any, units: str | None = None) -> str:
    """A result as a table writes it, in `units` if given: as it prints by
    itself, with its uncertainty where it has one"""
    if not hasattr(value, "units"):
        return said(value)
    return str(value.to(units) if units else value)


def shown_number(value: Any, units: str, digits: str = ".5g") -> str:
    """A result in a column whose heading has its units: the number in
    `units`, with its uncertainty where it has one and in the format
    `digits` where it doesn't"""
    value = value.to(units) if hasattr(value, "units") else value
    spread = _uncertainty.spread_of(value)
    if spread is None or not _uncertainty.tracking():
        return f"{float(getattr(value, 'magnitude', value)):{digits}}"
    with _uncertainty.untracked():
        alone = Quantity(float(value.magnitude), "")
    return str(_uncertainty.attach(alone, spread))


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
