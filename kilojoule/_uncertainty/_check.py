"""
    _check
    ~~~~~~
    Whether an uncertainty that's shown is a good estimate, and a warning
    where it isn't.

    An uncertainty is found to first order: a result is taken to change
    evenly over the uncertainties of what it's calculated from. Where it
    curves, or jumps (a friction factor at the transition to turbulence),
    the ± can be well off. :attr:`._core.Spread.bend` follows how far the
    result is from its average with those values raised and lowered by
    their uncertainties, and :data:`._core.DOUBTFUL` is the part of the
    uncertainty that's too far. Monte Carlo (:mod:`._monte_carlo`) doesn't
    take the result to change evenly, so nothing is said of one found so.

    The notebook is told where the uncertainty is shown, once: a result
    calculated from one it was told of says nothing more.
"""

from __future__ import annotations

import contextlib
import contextvars
import sys
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np

from . import _core, _digits, _infer
from ._core import UncertaintyWarning

#: what a warning says to do: for the notebook, since a line's own trials start from the values it uses,
#: and the one that curves may be before it
_REMEDY = 'Monte Carlo doesn\'t take that: kj.setup(..., uncertainty={"monte_carlo": True}).'

#: the run of a cell, and the places in it where :func:`say_first_order` has said so
_said: tuple = (None, set())

#: ``(filename, line)`` of the statement of a ``%%kilojoule`` cell being shown
_statement = contextvars.ContextVar("kilojoule_checked_statement", default=None)


@contextlib.contextmanager
def at_statement(line: int) -> Iterator[None]:
    """Say what's in doubt inside a ``with`` at line `line` of the
    ``%%kilojoule`` cell being run, as its statements count it"""
    token = _statement.set((_infer.cell_filename(), line))
    try:
        yield
    finally:
        _statement.reset(token)


def warn(value: Any, name: str | None = None, place: tuple[str, int] | None = None) -> bool:
    """Warn that the uncertainty of `value`, which is being shown, is in
    doubt, if it is and the notebook hasn't been told

    :param value: the quantity
    :param name: what the notebook calls it
    :param place: ``(filename, line)`` of the code to name (default: the
        notebook's line being run)
    :returns: whether it warned
    """
    spread = _core.spread_of(value)
    if spread is None or spread.told or not _core.checking() or _core.perturbing() or _core.trying():
        return False
    if _core.doubt(spread) < _core.DOUBTFUL:
        return False
    spread.told = True
    filename, line = place or _place()
    warnings.warn_explicit(_message(value, spread, name), UncertaintyWarning, filename, line)
    return True


def say_first_order() -> None:
    """Say that the value of a function, a derivative or an integral has
    its uncertainty to first order where Monte Carlo was asked for, once
    for each line of a cell each time it's run"""
    global _said
    if not _core.drawing() or _core.perturbing() or _core.trying():
        return
    run, place = _core.current_run(), _place()
    if _said[0] is not run:
        _said = run, set()
    if place in _said[1]:
        return
    _said[1].add(place)
    warnings.warn_explicit(
        "The value of a function, its derivative or its integral has its uncertainty to first order, and so does what's "
        "calculated from it: Monte Carlo doesn't work the function out again in every trial.", UncertaintyWarning, *place)


def _message(value, spread, name):
    it = name or "this value"
    if np.ndim(value._magnitude):
        return (f"The uncertainty of some elements of {it} is a poor estimate. It takes them to change evenly over "
                f"the uncertainties of what they're calculated from, and there they curve or jump. {_REMEDY}")
    middle, bend = float(value._magnitude), float(spread.bend)
    average, given = _apart(middle + bend, middle)
    units = f"{value.units:~P}"
    size = f"{_digits.as_text(float(spread.size()), 2)} {value.uncertainty.units:~P}".strip()
    return (f"The uncertainty of {it}, ± {size}, is a poor estimate. It takes {it} to change evenly over the "
            f"uncertainties of what it's calculated from, and there it curves or jumps: with those values raised and "
            f"lowered by their uncertainties, it averages about {average} {units}".rstrip() + f", not {given}. {_REMEDY}")


def _apart(first, second):
    """Two numbers written with as many digits as it takes to tell them
    apart, 2 at least"""
    for digits in range(2, 8):
        written = _digits.as_text(first, digits), _digits.as_text(second, digits)
        if written[0] != written[1]:
            break
    return written


def _place():
    """Where the notebook is showing a value: its own line that's running,
    or the ``%%kilojoule`` statement being shown"""
    frame, own = sys._getframe(2), None
    while frame is not None:
        name = frame.f_code.co_filename
        if _infer.source_lines(name) is not None:
            return name, frame.f_lineno
        if own is None and _infer._own(name):
            own = name, frame.f_lineno
        frame = frame.f_back
    return _statement.get() or own or ("<notebook>", 1)
