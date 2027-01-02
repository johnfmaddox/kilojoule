"""Calls that change what they're called on, run once for a line of a
``%%kilojoule`` cell

To show a line with its numbers, the cell evaluates the line's parts one
by one, and then runs the line. ``beam.load(w).force(F, x)`` is so
evaluated several times, which would put the load on the beam each time.
A method that builds up a tool is marked with :func:`builds`::

    @_once.builds
    def load(self, w, start=None, end=None): ...

While a line is shown (:func:`line`), such a call takes effect the first
time it's evaluated, and gives the same result after that. A call the line
itself makes several times, in a comprehension for example, takes effect
as many times as one evaluation makes it (:func:`again` starts the next).
Anywhere else the method is an ordinary one.
"""

from __future__ import annotations

import contextlib
import functools
import sys
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import ParamSpec, TypeVar

from ._uncertainty import _infer

__all__ = ["again", "builds", "line"]

P = ParamSpec("P")
R = TypeVar("R")


class _Line:
    """The calls a line has made so far"""

    def __init__(self) -> None:
        #: (the object, by id, and the call) -> what each run of it gave
        self.gave = {}
        #: the same -> how often this evaluation has come to it
        self.now = {}
        #: the objects, kept so that none of their ids is used again
        self.kept = []


_LINE: ContextVar[_Line | None] = ContextVar("line", default=None)


@contextlib.contextmanager
def line() -> Iterator[None]:
    """One line of a cell, evaluated as often as it takes to show it"""
    token = _LINE.set(_Line())
    try:
        yield
    finally:
        _LINE.reset(token)


def again() -> None:
    """Another evaluation of the line, or of a part of it, starts"""
    made = _LINE.get()
    if made is not None:
        made.now = {}


def _written(frame):
    """What tells the call `frame` is making from its others: its text, or
    its place in code whose text isn't at hand"""
    code = frame.f_code
    first, last, start, end = list(code.co_positions())[frame.f_lasti//2]
    lines = _infer.source_lines(code.co_filename)
    if lines is None or None in (first, last, start, end) or last > len(lines):
        return code, frame.f_lasti
    told = [text.encode() for text in lines[first - 1:last]]
    told[-1] = told[-1][:end]
    told[0] = told[0][start:]
    return b"\n".join(told)


def builds(method: Callable[P, R]) -> Callable[P, R]:
    """Mark a method that changes its object, so that a line of a
    ``%%kilojoule`` cell runs it once"""

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        made = _LINE.get()
        if made is None:
            return method(self, *args, **kwargs)
        call = id(self), method.__qualname__, _written(sys._getframe(1))
        count = made.now[call] = made.now.get(call, 0) + 1
        gave = made.gave.setdefault(call, [])
        if count > len(gave):
            # the calls the method makes of others are its own
            token = _LINE.set(None)
            try:
                gave.append(method(self, *args, **kwargs))
            finally:
                _LINE.reset(token)
            made.kept.append(self)
        return gave[count - 1]

    return run
