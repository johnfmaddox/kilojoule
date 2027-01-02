"""Warnings from calculations, each shown once, at a line of the notebook

A statement in a ``%%kilojoule`` cell is worked out more than once: to show
it, to run it, and again once the solver has found what it uses. What it
warns about would be shown each time, as from code that isn't in the
notebook (``<statement 4db19e297262>:1``). :func:`shown_once` shows it the
first time only, at its line: ``Cell In[5], line 3``. :func:`at_call` does
the same for ``kj.solve(...)`` and the optimizer's calls in plain Python.
"""

from __future__ import annotations

import contextlib
import contextvars
import linecache
import re
import types
import warnings
from collections.abc import Iterator
from typing import Any

from . import _errors
from ._uncertainty import _infer

#: Python's own way of writing a warning, unless something had replaced it by then
_PYTHONS = warnings.formatwarning

#: where the solver says an equation is that it worked out itself
_EQUATION = re.compile(r"Cell (In\[\d+\])")
#: and one that's on no line of a cell
_SOLVER = ("<solver>", "<optimizer>")

_running = contextvars.ContextVar("kilojoule_warnings", default=None)


def shown_once(shell: Any, source: str | None) -> contextlib.AbstractContextManager[None]:
    """Show each warning given in a ``with``, which runs a cell's or a
    line's calculations, once, at its line of the cell

    Python still decides which warnings there are: one the notebook
    filters out isn't shown, and a ``warnings.showwarning`` of its own is
    called for each one that is.

    :param shell: the IPython shell
    :param source: the cell's code, or ``None`` for a line magic
    """
    return _showing(_InCell(shell, source))


def at_call(frame: types.FrameType) -> contextlib.AbstractContextManager[None]:
    """Show each warning given in a ``with``, which solves the equations
    of a plain call, once, at the line of the notebook or script that
    makes the call

    :param frame: the frame that makes it
    """
    return _showing(_AtCall(frame.f_code.co_filename, frame.f_lineno))


def said(message: str) -> None:
    """Note that `message` is in the output of the cell being run, so a
    warning that says the same isn't needed. A plain call's warning is:
    what it gives back may not be shown."""
    running = _running.get()
    if isinstance(running, _InCell):
        running.said.add(message)


@contextlib.contextmanager
def _showing(shown: _Shown) -> Iterator[None]:
    before = shown.pass_on = warnings.showwarning
    warnings.showwarning = show = shown.show
    token = _running.set(shown)
    try:
        yield
    finally:
        _running.reset(token)
        if warnings.showwarning is show:
            warnings.showwarning = before
        shown.finish()


class _Shown:
    """The warnings shown so far

    :ivar pass_on: what shows a warning: Python's ``warnings.showwarning``
        or the notebook's own
    :ivar said: the text of each warning shown
    """

    def __init__(self):
        self.pass_on = None
        self.said = set()
        self._seen = set()
        self._solving = {}  # (text, category, place) from an equation the solver worked out -> the file to write to
        self._finished = False

    def show(self, message, category, filename, lineno, file=None, line=None):
        """Called by :mod:`warnings` for each warning"""
        if self._finished:  # the notebook kept it, in a function of its own
            self.pass_on(message, category, filename, lineno, file, line)
        elif filename in _SOLVER or _EQUATION.fullmatch(filename):
            self._solving.setdefault((str(message), category, filename, lineno), file)
        else:
            self._once(message, category, filename, lineno, file, line)

    def _once(self, message, category, filename, lineno, file, line):
        title, lineno, text = self._place(filename, lineno)
        key = (category, str(message), title or filename, lineno)
        if key in self._seen:
            return
        self._seen.add(key)
        self.said.add(str(message))
        if title is None:
            self.pass_on(message, category, filename, lineno, file, line)
        else:
            self._write(message, category, title, lineno, file, line or text)

    def finish(self):
        """Show what only the solver's equations warned about"""
        self._finished = True
        lines = set(self.said)
        for (text, *place), file in self._solving.items():
            if text not in lines:
                self._once(text, *place, file, None)

    def _place(self, filename, lineno):
        """``(title, line, its text)`` of line `lineno` of the code with
        `filename`; the title is ``None`` to leave the place as it is"""
        raise NotImplementedError

    def _write(self, message, category, title, lineno, file, line):
        """Pass on a warning from line `lineno` of a cell, or with no
        `lineno` from the cell"""
        place = title if lineno is None else f"{title}, line {lineno}"

        def written(message, category, filename, lineno, line=None):
            code = f"  {line.strip()}\n" if line and line.strip() else ""
            return f"{place}: {category.__name__}: {message}\n{code}"

        before = warnings.formatwarning
        if before is _PYTHONS:  # not the notebook's own
            warnings.formatwarning = written
        try:
            self.pass_on(message, category, title, lineno or 1, file, line or "")
        finally:
            warnings.formatwarning = before


class _InCell(_Shown):
    """The warnings of the cell, or the line, a magic is running"""

    def __init__(self, shell, source):
        super().__init__()
        self.shell = shell
        self.source = source
        self.label, self.line = _errors.running_cell(shell)
        if source is not None:
            self.line = _errors.magic_line(shell, source)

    def _place(self, filename, lineno):
        if filename in _SOLVER:
            return self._title(self.label), None, None
        equation = _EQUATION.fullmatch(filename)
        if equation is not None:
            return filename, lineno, _errors.cell_line(self.shell, equation[1], lineno)
        filename, lineno = _infer.in_cell(filename, lineno)
        lines = _infer.source_lines(filename)
        if lines is None:
            label = _errors.cell_label(self.shell, filename)
            if label is None:
                return None, lineno, None
            return self._title(label), lineno, linecache.getline(filename, lineno)
        text = lines[lineno - 1] if 0 < lineno <= len(lines) else None
        if self.source is None:
            return self._title(self.label), self.line + lineno - 1, text
        label, first = self.label, self.line + 1
        if "\n".join(lines).strip() != self.source.strip():
            # a function another cell defines, or another cell's line drawn again
            found, start = _errors.written_in(self.shell, lines)
            if found is not None:
                label, first = found, start
        return self._title(label), first + lineno - 1, text

    @staticmethod
    def _title(label):
        return "Cell" if label is None else f"Cell {label}"


class _AtCall(_Shown):
    """The warnings of ``kj.solve(...)``, or another call in plain Python,
    at `line` of the file `filename`"""

    def __init__(self, filename, line):
        super().__init__()
        self.filename = filename
        self.line = line

    def _once(self, message, category, filename, lineno, file, line):
        if filename in _SOLVER or _infer.source_lines(filename) is not None:
            if str(message) in self.said:
                return
            filename, lineno = self.filename, self.line
        super()._once(message, category, filename, lineno, file, line)

    def _place(self, filename, lineno):
        return filename if _EQUATION.fullmatch(filename) else None, lineno, None
