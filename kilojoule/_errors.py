"""Errors in a ``%%kilojoule`` cell, shown as the notebook's own lines

kiloJoule runs a cell's statements, and IPython runs kiloJoule, so Python's
traceback for a division by zero is about a hundred lines of both with one of the
notebook's in the middle. :func:`prepare` has IPython show that one instead:
the statement that failed, the notebook's own functions the error came
through, and the error with its notes. ``%%kilojoule --traceback``, or the
``display.traceback`` setting, leaves the traceback as it is.

The error itself isn't changed: it's raised as usual, so what runs the
notebook sees the cell fail, and ``%debug`` starts where it always does.
"""

from __future__ import annotations

import ast
import itertools
import linecache
import logging
import os
import sys
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ._uncertainty import _infer

if TYPE_CHECKING:
    import types

logger = logging.getLogger(__name__)

#: a statement longer than this is cut to the lines around the one that failed
_MAX_LINES = 6
_AROUND = 2
#: more calls than this (a function that calls itself) are cut to the first and last of them
_MAX_CALLS = 4

#: how the short form begins
HEADING = "Traceback, your own code only"

_RED, _GREEN, _CYAN = "31", "32", "36"


class SourceNote(str):
    """The note on an error that says which of a cell's lines raised it

    :ivar first: the line it starts on, the ``%%kilojoule`` line being line 1
    :ivar source: its text
    :ivar column: how far into its first line it starts, in bytes, as in :mod:`ast`
    """

    first: int
    source: str
    column: int


def source_note(what: str, first: int, source: str, column: int = 0) -> SourceNote:
    """The note for `what`, a ``"statement"`` or a ``"line"``, whose text
    `source` starts on line `first` of its cell"""
    numbered = "\n".join(f"{first + i}\t{line}" for i, line in enumerate(source.split("\n")))
    note = SourceNote(f"in this %%kilojoule {what}:\n{numbered}")
    note.first, note.source, note.column = first, source, column
    return note


def has_source(error: BaseException) -> bool:
    """Whether a note on `error` says which lines raised it"""
    return any(isinstance(note, SourceNote) for note in getattr(error, "__notes__", ()))


@dataclass
class _Place:
    """A place in the notebook's code that an error came through

    :ivar title: where it is, as IPython writes it: ``Cell In[2], line 3, in f``
    :ivar rows: line number -> text; the number is ``None`` if it isn't known
    :ivar line: the number of the line that failed
    :ivar span: the columns of that line to underline, or ``None``
    """

    title: str
    rows: dict[int | None, str]
    line: int | None
    span: tuple[int, int] | None = None


@dataclass
class _Cell:
    """The cell, or the line, a magic is running

    :ivar name: the name the magic was called by
    :ivar flags: what follows it on its line; for a line magic, the code
    :ivar source: the code, or ``None`` for a line magic
    :ivar label: IPython's name for the cell, ``In[5]``, or ``None``
    :ivar line: the line of it the magic is on: 1 for a cell magic, or
        more below another one (``%%time``)
    :ivar lines: its lines, the magic's own first
    """

    name: str
    flags: str
    source: str | None
    label: str | None
    line: int
    lines: list[str] = field(init=False)

    def __post_init__(self):
        if self.source is None:
            self.lines = [f"%{self.name} {self.flags}"]
        else:
            self.lines = [f"%%{self.name} {self.flags}".rstrip(), *self.source.split("\n")]

    def row(self, number: int) -> int:
        """The row in :attr:`lines` of line `number`, as a
        :class:`SourceNote` counts them: a line magic's code is on the
        magic's own line, not the one after it"""
        return number - (2 if self.source is None else 1)

    def columns(self, start: int, end: int) -> tuple[int, int]:
        """Columns of a line of the code as columns of :attr:`lines`"""
        before = len(f"%{self.name} ") if self.source is None else 0
        return start + before, end + before


def prepare(error: BaseException, shell: Any, name: str, flags: str, source: str | None,
            full: bool = False) -> BaseException:
    """Have `shell`, the IPython shell, show `error` without the calls
    inside kiloJoule and the libraries under it

    :param error: what a cell or line magic raised, caught in the magic
    :param name: the name the magic was called by, for what the first line says to write
    :param flags: what followed the name; for a line magic, its code
    :param source: the cell's code, or ``None`` for a line magic
    :param full: leave its traceback as it is
    :returns: the error to raise: `error`, or for a syntax error in the
        cell the same one with the cell's line numbers
    """
    label, line = running_cell(shell)
    if source is not None:
        line = magic_line(shell, source)
    cell = _Cell(name, flags or "", source, label, line)
    if isinstance(error, SyntaxError):
        error = _syntax_error(cell) or error
    _keep_sources(error)
    if full or shell is None:
        return error
    # the calls from here in: more are added as the error leaves the magic
    frames = list(_frames(error.__traceback__))

    def render() -> list[str]:
        here, _ = running_cell(shell)
        if here is None or here == cell.label:
            try:
                return _Report(error, frames, shell, cell).blocks()
            except Exception:
                logger.debug("the short form of an error failed", exc_info=True)
        # %tb in a later cell asks for the traceback
        return shell.InteractiveTB.structured_traceback(type(error), error, error.__traceback__)

    error._render_traceback_ = render
    if isinstance(error, SyntaxError):
        _show_syntax_errors(shell)
    return error


def _show_syntax_errors(shell):
    """Have the next syntax error `shell` shows ask the error how

    IPython asks every other error for its ``_render_traceback_``, but
    writes a syntax error itself, after each call on the way to it. It
    lets a handler show an error, and has one place for it, so this one
    is there for one error only, and never in place of the user's.
    """
    if shell.custom_exceptions:
        return

    def show(shell, kind, error, traceback, tb_offset=None):
        shell.set_custom_exc((), None)
        render = getattr(error, "_render_traceback_", None)
        if render is None:
            shell.showtraceback((kind, error, traceback), tb_offset=tb_offset, running_compiled_code=True)
        else:
            # as IPython does with an error it shows, for %tb and %debug
            sys.last_type, sys.last_value, sys.last_traceback = kind, error, traceback
            sys.last_exc = error
            shell._showtraceback(kind, error, render())

    shell.set_custom_exc((SyntaxError,), show)


def _syntax_error(cell) -> SyntaxError | None:
    """The syntax error in a cell's code, with the line numbers it has in
    the notebook, or ``None`` if there's none"""
    code, above = (cell.flags, cell.line - 1) if cell.source is None else (cell.source, cell.line)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # reading it the first time gave them
        try:
            ast.parse("\n"*above + code, "<kilojoule>")
        except SyntaxError as error:
            return error.with_traceback(None)
    return None


def _keep_sources(error):
    """Give Python the text of the cells' statements in `error`'s
    traceback, so that a full one, or ``%debug``, shows it"""
    for code, *_ in _frames(error.__traceback__):
        lines = _infer.source_lines(code.co_filename)
        if lines is not None:
            text = [f"{line}\n" for line in lines]
            # no time it was changed: linecache then never looks for a file
            linecache.cache[code.co_filename] = (sum(map(len, text)), None, text, code.co_filename)


def magic_line(shell: Any, source: str) -> int:
    """The line of its cell that a cell magic with the code `source` is on"""
    history = _history(shell) or [""]
    start = history[-1].rfind(source.rstrip("\n"))
    return max(history[-1].count("\n", 0, max(start, 0)), 1)


def running_cell(shell: Any) -> tuple[str | None, int]:
    """IPython's name (``In[5]``) for the cell being run and the line it's
    on, or ``None`` and 1"""
    frame = sys._getframe(1)
    while frame is not None:
        label = cell_label(shell, frame.f_code.co_filename)
        if label is not None:
            return label, frame.f_lineno
        frame = frame.f_back
    return None, 1


def cell_label(shell: Any, filename: str) -> str | None:
    """``In[2]`` for the file name IPython gave that cell's code, or
    ``None`` for any other file, or with no shell"""
    if shell is None:
        return None
    named = shell.compile.format_code_name(filename)
    return None if named is None else named[1]


def _history(shell):
    """The text of each cell run so far, by its number; empty with no shell"""
    return getattr(getattr(shell, "history_manager", None), "input_hist_raw", ())


def cell_line(shell: Any, label: str, line: int) -> str | None:
    """Line `line` of the cell `label` (``In[2]``), or ``None``"""
    history = _history(shell)
    index = int(label[3:-1])
    lines = history[index].split("\n") if index < len(history) else []
    return lines[line - 1] if 0 < line <= len(lines) else None


def written_in(shell: Any, lines: list[str]) -> tuple[str | None, int | None]:
    """The latest cell that has `lines`, ``In[2]``, and the number of the
    first of them there; ``(None, None)`` if none does"""
    wanted = "\n".join(lines).rstrip("\n")
    history = _history(shell)
    for index in range(len(history) - 1, 0, -1):
        start = history[index].find(wanted)
        if start >= 0:
            return f"In[{index}]", history[index].count("\n", 0, start) + 1
    return None, None


def _frames(traceback) -> Iterator[tuple[types.CodeType, dict, int, tuple[int, int, int, int] | None]]:
    """(code, globals, line, position) for each call in `traceback`, the
    position being (line, end line, column, end column) of what was being
    run, in bytes, or ``None``"""
    while traceback is not None:
        code = traceback.tb_frame.f_code
        found = next(itertools.islice(code.co_positions(), max(traceback.tb_lasti, 0) // 2, None), None)
        if found is None or None in found:
            found = None
        yield code, traceback.tb_frame.f_globals, traceback.tb_lineno, found
        traceback = traceback.tb_next


def _span(text, line, position) -> tuple[int, int] | None:
    """The columns of `text`, line `line`, that `position` covers, or
    ``None`` where underlining them would say nothing: all of it"""
    if position is None or position[0] != line:
        return None
    first, last, start, end = position
    encoded = text.encode()
    start = len(encoded[:start].decode(errors="replace"))
    end = len(encoded[:end].decode(errors="replace")) if last == first else len(text.rstrip())
    if end <= start or not text[:start].strip() and not text[end:].strip():
        return None
    return start, end


class _Report:
    """The short form of `error`, raised by `cell` through the calls `frames`"""

    def __init__(self, error, frames, shell, cell):
        self.error = error
        self.frames = frames
        self.shell = shell
        self.cell = cell
        self.colored = str(getattr(shell, "colors", "")).lower() != "nocolor"

    def blocks(self) -> list[str]:
        """What IPython shows, in the order it shows it: the error is last,
        as in any traceback, so it's read the same way"""
        places = [self._write(place) if isinstance(place, _Place) else place for place in self._places()]
        code = ["\n".join(places) + "\n"] if places else []
        return [self._hint() + "\n", *code, self._message()]

    # ------------------------------------------------------------ places

    def _places(self) -> list[_Place | str]:
        """The statement that failed, then each function of the notebook's
        own that it called on the way to the error"""
        error = self.error
        if isinstance(error, SyntaxError) and error.filename == "<kilojoule>":
            return [self._syntax_error()]
        note = next((note for note in getattr(error, "__notes__", ()) if isinstance(note, SourceNote)), None)
        places, after = [], 0
        if note is not None:
            statement, after = self._statement(note)
            places.append(statement)
        calls = [place for frame in self.frames[after:] if (place := self._call(*frame)) is not None]
        if len(calls) > _MAX_CALLS:
            keep = _MAX_CALLS // 2
            between = f"      ... {len(calls) - 2*keep} more calls ..."
            return [*places, *calls[:keep], between, *calls[-keep:]]
        return places + calls

    def _syntax_error(self):
        error = self.error
        row = min(max((error.lineno or 1) - self.cell.line, 0), len(self.cell.lines) - 1)
        span = None
        if error.offset:
            start = error.offset - 1
            same_line = error.end_lineno in (None, error.lineno)
            end = (error.end_offset or 0) - 1 if same_line else len(self.cell.lines[row])
            span = self.cell.columns(start, max(end, start + 1))
        return self._in_cell(row, row, row, span)

    def _in_cell(self, first, last, failed, span):
        """The rows `first` to `last` of the cell, the one that failed
        marked"""
        lines = self.cell.lines
        if last - first >= _MAX_LINES:
            first, last = max(first, failed - _AROUND), min(last, failed + _AROUND)
        top = self.cell.line
        rows = {top + row: lines[row] for row in range(first, last + 1)}
        return _Place(self._cell_title(self.cell.label, top + failed), rows, top + failed, span)

    def _statement(self, note):
        """The statement `note` is about, and the index of the first frame
        after its own"""
        length = note.source.count("\n") + 1
        failed, span, after = note.first, None, 0
        for index, (code, _, line, position) in enumerate(self.frames):
            text = _infer.source_lines(code.co_filename)
            if text is None:
                continue
            if not _infer.is_cell(code.co_filename):
                # run from its own text, which a term struck through isn't in
                if "\n".join(text) != note.source:
                    continue
                number, moved = note.first + line - 1, note.column if line == 1 else 0
            else:
                number, moved = line + 1, 0
                if not note.first <= number < note.first + length:
                    continue
            after = index + 1
            failed = number
            span = _span(text[line - 1], line, position) if line <= len(text) else None
            if span is not None:
                span = self.cell.columns(span[0] + moved, span[1] + moved)
        first = self.cell.row(note.first)
        last = min(first + length, len(self.cell.lines)) - 1
        return self._in_cell(first, last, self.cell.row(failed), span), after

    def _call(self, code, namespace, line, position):
        """The place in one of the notebook's own functions, or in a file
        of the user's; ``None`` for a library's"""
        filename = code.co_filename
        inside = "" if code.co_name == "<module>" else f", in {self._color(_CYAN, code.co_qualname)}"
        text = _infer.source_lines(filename)
        if text is not None:
            # a function written in a %%kilojoule cell
            if not inside or line > len(text):
                return None
            label, first = written_in(self.shell, text)
            number = None if first is None else first + line - 1
            title = "%%kilojoule cell" if label is None else self._cell_title(label, number)
            found = text[line - 1]
        else:
            label = cell_label(self.shell, filename)
            if label is None and (filename.startswith("<") or not _infer._own(filename)):
                return None
            number, found = line, linecache.getline(filename, line, namespace).rstrip("\n")
            if not found.strip():
                return None
            title = self._cell_title(label, line) if label is not None else self._file_title(filename, line)
        return _Place(title + inside, {number: found}, number, _span(found, line, position))

    # ----------------------------------------------------------- writing

    def _color(self, color, text):
        return f"\x1b[{color}m{text}\x1b[39m" if self.colored else text

    def _cell_title(self, label, line):
        # editors read this line, and the arrow's, to link them to the cell
        if label is None:
            return f"{self._color(_CYAN, 'Cell')} {self._color(_GREEN, f'line {line}')}"
        return f"{self._color(_CYAN, 'Cell')} {self._color(_GREEN, label)}{self._color(_GREEN, f', line {line}')}"

    def _file_title(self, filename, line):
        home = os.path.expanduser("~")
        if filename.startswith(home + os.sep):
            filename = "~" + filename[len(home):]
        return f"File {self._color(_GREEN, f'{filename}:{line}')}"

    def _write(self, place):
        out = [place.title]
        for number, text in place.rows.items():
            shown = "" if number is None else str(number)
            if number != place.line:
                out.append(f"{self._color(_GREEN, f'{shown:>7}')} {text}")
                continue
            arrow = "-" * (5 - len(shown)) + "> "
            out.append(f"{self._color(_GREEN, arrow)}{self._color(_GREEN, shown)} {text}")
            if place.span is not None:
                start, end = place.span
                before = "".join(c if c == "\t" else " " for c in text[:start].ljust(start))
                out.append(" " * 8 + before + self._color(_RED, "^" * (end - start)))
        return "\n".join(line.rstrip() for line in out)

    def _message(self):
        """The error as Python ends a traceback, with the notes that say
        more than which statement it was"""
        error = self.error
        text = error.msg if isinstance(error, SyntaxError) else str(error)
        name = self._color(_RED, type(error).__name__)
        lines = [f"{name}: {text}" if text else name]
        lines += [str(note) for note in getattr(error, "__notes__", ()) if not isinstance(note, SourceNote)]
        cause = error.__cause__
        if cause is not None and self._raised_here():
            lines.append(f"caused by {self._color(_RED, type(cause).__name__)}: {cause}")
        return "\n".join(lines)

    def _raised_here(self):
        """Whether the notebook's own code raised the error, rather than a
        library, whose reasons are in the full traceback"""
        return bool(self.frames) and _infer._own(self.frames[-1][0].co_filename)

    def _hint(self):
        if self.cell.source is None:
            return f"{HEADING}: %tb in the next cell shows all of it"
        magic = " ".join(word for word in self.cell.lines[0].split() if word != "--no-traceback")
        return f"{HEADING}: {magic} --traceback shows all of it"
