"""Debugging output for kilojoule

kilojoule's modules write their debugging messages with :mod:`logging`,
each to its own logger under ``kilojoule`` (``kilojoule.idealgas``,
``kilojoule._showcalc.render``, ...). Nothing is shown unless asked for:

- ``%%kilojoule -v`` shows kilojoule's debug messages for that cell;
- ``with debug_logging(): ...`` shows them for a block of code;
- ``verbose=True`` on a kilojoule function shows that module's messages
  for the call;
- or configure logging as usual, e.g.
  ``logging.basicConfig(); logging.getLogger("kilojoule.idealgas").setLevel(logging.DEBUG)``.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import sys
from typing import Iterator, TextIO
from collections.abc import Callable

__all__ = ["debug_logging", "verbose_logging"]


class _DebugHandler(logging.StreamHandler):
    """The handler :func:`debug_logging` adds. When two are active (say
    ``kilojoule.idealgas``'s inside ``kilojoule``'s), a message is written
    by the first one it reaches only."""

    def handle(self, record):
        if getattr(record, "_kilojoule_shown", False):
            return False
        record._kilojoule_shown = True
        return super().handle(record)


def _shown_already(logger):
    """Whether a :func:`debug_logging` block already shows `logger`'s
    debug messages"""
    if not logger.isEnabledFor(logging.DEBUG):
        return False
    while logger is not None:
        if any(isinstance(h, _DebugHandler) for h in logger.handlers):
            return True
        logger = logger.parent if logger.propagate else None
    return False


@contextlib.contextmanager
def debug_logging(enabled: bool = True, stream: TextIO | None = None, name: str = "kilojoule") -> Iterator[None]:
    """Show kiloJoule's debugging messages while a block of code runs::

        with kj.debug_logging():
            T_2 = air.T(p=p_2, s=s_1)

    Inside a block that already shows them, this does nothing, so each
    message is written once.

    :param enabled: ``False`` shows nothing, so the line can stay in a
        notebook
    :param stream: where to write the messages (default: under the cell)
    :param name: whose messages to show: a part of kiloJoule by its
        module's name, such as ``"kilojoule.idealgas"`` (default: all of
        kiloJoule's)
    """
    logger = logging.getLogger(name)
    if not enabled or _shown_already(logger):
        yield
        return
    handler = _DebugHandler(stream or sys.stdout)
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def verbose_logging(function: Callable) -> Callable:
    """Decorator: a call made with ``verbose=True`` shows the debug messages
    of the function's module while it runs (see :func:`debug_logging`)

    A method also shows them when its instance was created with
    ``verbose=True`` (its ``verbose`` attribute is true).
    """
    parameters = inspect.signature(function).parameters
    names = list(parameters)
    position = None
    default = False
    if "verbose" in parameters:
        default = parameters["verbose"].default
        if parameters["verbose"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
            position = names.index("verbose")
    is_method = bool(names) and names[0] == "self"
    module = function.__module__

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if "verbose" in kwargs:
            verbose = kwargs["verbose"]
        elif position is not None and len(args) > position:
            verbose = args[position]
        else:
            verbose = default
        if not verbose and is_method and args:
            # the instance's own attribute only: a DataFrame's getattr would
            # find a column named "verbose"
            verbose = getattr(args[0], "__dict__", {}).get("verbose", False)
        if not verbose:
            return function(*args, **kwargs)
        with debug_logging(name=module):
            return function(*args, **kwargs)

    return wrapper
