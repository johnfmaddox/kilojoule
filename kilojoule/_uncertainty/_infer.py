"""
    _infer
    ~~~~~~
    The uncertainty of a number as it was typed.

    ``Quantity(2.50, "m")`` and ``Quantity(2.5, "m")`` are the same call to
    Python, so the digits are read from the line that made the call: the
    caller's frame says where the call is written, and the text is found
    as a traceback finds it. Only a number written out in the notebook's
    own ``Quantity(...)`` counts: a name or an expression has no digits,
    and neither does a call from inside kiloJoule or another library.

    Where the text can't be found (code run from a string), the digits
    are those Python writes the number with, which has no zeros at the
    end: 2.50 is read as 2.5.
"""

from __future__ import annotations

import ast
import contextvars
import linecache
import os
import re
import sys
from functools import lru_cache

import numpy as np
from typing import TYPE_CHECKING

from .. import _uncertainty as _package

if TYPE_CHECKING:
    import types

_HERE = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + os.sep


def _installed():
    """The folders code that isn't a notebook's own is in: installed
    packages and the standard library"""
    import site
    import sysconfig

    found = [os.path.dirname(os.path.abspath(module.__file__))
             for module in (np, sys.modules["pint"]) if getattr(module, "__file__", None)]
    found += [path for key in ("stdlib", "platstdlib", "purelib", "platlib") if (path := sysconfig.get_paths().get(key))]
    try:
        found += [*site.getsitepackages(), site.getusersitepackages()]
    except Exception:  # a virtual environment without them
        pass
    # a browser's Python has no user packages folder: getusersitepackages() is None there
    return tuple(dict.fromkeys(os.path.normcase(os.path.abspath(path)) + os.sep for path in found if path))


_SITE = _installed()

#: filename -> whether a call from there is the notebook's own
_OWN = {}

#: the text of code kiloJoule compiled itself, by the filename it gave it
_SOURCES = {}
_MAX_SOURCES = 4096
#: a statement's filename -> the filename of the cell it was last run in, and the line it starts on there
_STARTS = {}

_positions = {}

_NUMBER = re.compile(r"[+-]?\s*(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?\Z")


#: the lines of the ``%%kilojoule`` cell being run, which its nodes' line numbers count in
cell_lines = contextvars.ContextVar("kilojoule_cell_lines", default=None)


def filename(source: str | list[str], kind: str = "kilojoule") -> str:
    """A name to compile `source` with, so that the digits of the numbers
    in it can be read: ``<kilojoule 3f2a>``

    :param source: the text, or its lines, that the code's line numbers
        count in
    :param kind: ``"kilojoule"`` for a cell's expressions, which count as
        the notebook reading a value (:func:`kilojoule.references._sources.from_notebook`),
        ``"statement"`` for a statement run from its text
    """
    lines = source.split("\n") if isinstance(source, str) else source
    key = hash(tuple(lines))
    name = f"<{kind} {key & 0xFFFFFFFFFFFF:x}>"
    if name not in _SOURCES:
        if len(_SOURCES) >= _MAX_SOURCES:
            for old in list(_SOURCES)[: _MAX_SOURCES // 2]:
                del _SOURCES[old]
                _STARTS.pop(old, None)
        _SOURCES[name] = lines
    return name


def cell_filename() -> str:
    """The name to compile a node of the cell being run with"""
    lines = cell_lines.get()
    return "<kilojoule>" if lines is None else filename(lines)


def compiled(source: str, mode: str = "exec", first: int | None = None) -> types.CodeType:
    """`source`, a statement's text, compiled so that the digits of its
    numbers can be read

    :param first: the line of the cell being run that the statement starts
        on, as its node counts it, for :func:`in_cell`
    """
    name = filename(source, "statement")
    if first is not None:
        _STARTS[name] = cell_filename(), first
    return compile(source, name, mode)


def in_cell(name: str, line: int) -> tuple[str, int]:
    """Line `line` of the code compiled with the filename `name`, as a
    cell's filename and the line there: a statement run from its own text
    counts from its own first line. Any other code's is as it was."""
    if name not in _STARTS:
        return name, line
    cell, first = _STARTS[name]
    return cell, first + line - 1


def is_cell(name: str) -> bool:
    """Whether a code's filename is one kiloJoule gave a ``%%kilojoule``
    cell's own statements"""
    return name.startswith("<kilojoule")


def source_lines(name: str) -> list[str] | None:
    """The lines of the code kiloJoule compiled with the filename `name`
    (:func:`filename`), or ``None``: for another filename, or once there
    have been many since"""
    return _SOURCES.get(name)


def _own(name):
    """Whether code in the file `name` is the notebook's: not kiloJoule's,
    pint's or numpy's"""
    found = _OWN.get(name)
    if found is None:
        if is_cell(name):
            found = True
        elif name.startswith("<"):
            found = not name.startswith("<frozen")
        else:
            normal = os.path.normcase(name)
            found = not normal.startswith(_HERE) and not normal.startswith(_SITE)
        _OWN[name] = found
    return found


def _lines(name):
    return _SOURCES.get(name) or linecache.getlines(name)


def _call_text(frame):
    """The text of the call `frame` is making, or ``None``"""
    code = frame.f_code
    entry = _positions.get(id(code))
    if entry is None or entry[0] is not code:
        if len(_positions) > 2048:
            _positions.clear()
        entry = _positions[id(code)] = (code, list(code.co_positions()))
    try:
        first, last, start, end = entry[1][frame.f_lasti // 2]
    except IndexError:
        return None
    if first is None or last is None or start is None or end is None:
        return None
    lines = _lines(code.co_filename)
    if not lines or last > len(lines):
        return None
    # columns count bytes of the line in UTF-8
    if first == last:
        return lines[first - 1].encode()[start:end].decode(errors="replace")
    parts = [lines[first - 1].encode()[start:].decode(errors="replace")]
    parts += [line for line in lines[first:last - 1]]
    parts.append(lines[last - 1].encode()[:end].decode(errors="replace"))
    return "\n".join(part.rstrip("\n") for part in parts)


def place(text: str) -> int | None:
    """The power of ten of the last digit of a number as typed: -2 for
    ``2.50``, 0 for ``300.``, 2 for ``1.5e3``; ``None`` for one with no
    decimal point"""
    text = text.replace("_", "").replace(" ", "").lower()
    if not _NUMBER.match(text):
        return None
    mantissa, _, exponent = text.partition("e")
    if "." not in mantissa:
        return None
    return int(exponent or 0) - len(mantissa.partition(".")[2])


def _first_argument(node):
    """The node of the value in a call ``Quantity(value, ...)``"""
    if node.args:
        return node.args[0]
    for keyword in node.keywords:
        if keyword.arg == "value":
            return keyword.value
    return None


def _places(node, text):
    """The place of each number in `node`, a number or (nested) lists of
    them, as nested lists; ``None`` if it's anything else"""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
        if not isinstance(node, ast.Constant):
            return None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return None
        found = place(ast.get_source_segment(text, node) or "")
        return "exact" if found is None else found
    if isinstance(node, (ast.List, ast.Tuple)):
        found = [_places(element, text) for element in node.elts]
        return None if any(item is None for item in found) else found
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        # np.array([...]) of numbers written out
        function = node.func
        name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
        if name in ("array", "asarray"):
            return _places(node.args[0], text)
    return None


@lru_cache(maxsize=4096)
def _parsed(text):
    """The places of the numbers of the value in the call written `text`"""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        try:  # a call over several lines, indented
            node = ast.parse(f"({text.strip()})", mode="eval").body
        except SyntaxError:
            return None
    if not isinstance(node, ast.Call):
        return None
    value = _first_argument(node)
    if value is None:
        return None
    # ast.parse saw the stripped text: get_source_segment needs the same
    places = _places(value, text.strip())
    if places is None:
        return None
    if isinstance(value, ast.Call):
        value = value.args[0]
    try:
        return places, ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError):
        return None


def _same(written, value):
    """Whether the numbers `written` in the text are the `value` given:
    the text read is then the call that was made"""
    try:
        return bool(np.array_equal(np.asarray(written, dtype=float), np.asarray(value, dtype=float)))
    except (TypeError, ValueError):
        return False


@lru_cache(maxsize=4096)
def _is_call(text):
    try:
        return isinstance(ast.parse(text.strip(), mode="eval").body, ast.Call)
    except SyntaxError:
        try:
            return isinstance(ast.parse(f"({text.strip()})", mode="eval").body, ast.Call)
        except SyntaxError:
            return False


def _from_repr(value):
    """The place of the last digit Python writes `value` with"""
    if isinstance(value, bool) or not isinstance(value, float):
        return "exact"
    found = place(repr(value))
    return "exact" if found is None else found


def _flat(places):
    if isinstance(places, list):
        return [item for part in places for item in _flat(part)]
    return [places]


def typed(value: str | float | list[list[float] | float] | np.ndarray, depth: int = 2) -> float | np.ndarray | None:
    """The uncertainty of `value` as the call `depth` frames up wrote it:
    a number, an array of them for an array, or ``None`` when the value is
    exact or wasn't typed there

    :param value: what the call was given: a number, or a list or an
        array of them
    """
    unit = _package.TYPED.get(_package.typed)
    if unit is None:
        return None
    try:
        frame = sys._getframe(depth)
    except ValueError:
        return None
    if not _own(frame.f_code.co_filename):
        return None
    text = _call_text(frame)
    places = None
    if text:
        found = _parsed(text)
        if found is None:
            if _is_call(text):
                return None  # the call was read, and its value isn't a number written out
            text = None
        elif _same(found[1], value):
            places = found[0]
        else:
            text = None  # some other text: the lines aren't those the code was compiled from
    if places is None:
        if text is not None or isinstance(value, bool) or not isinstance(value, (float, list, tuple)):
            return None
        # no text to read: the digits Python writes a number with
        if isinstance(value, float):
            places = _from_repr(value)
        else:
            try:
                flat = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                return None
            if not all(isinstance(item, (int, float)) for item in np.asarray(value, dtype=object).flat):
                return None
            places = [_from_repr(item) if isinstance(item, float) else "exact"
                      for item in np.asarray(value, dtype=object).flat]
            sizes = np.array([0.0 if p == "exact" else unit * 10.0**p for p in places]).reshape(flat.shape)
            return sizes if np.any(sizes) else None
    if not isinstance(places, list):
        return None if places == "exact" else unit * 10.0**places
    flat = _flat(places)
    sizes = np.array([0.0 if p == "exact" else unit * 10.0**p for p in flat])
    if not np.any(sizes):
        return None
    shape = np.shape(value)
    if int(np.prod(shape)) != sizes.size:
        return None
    return sizes.reshape(shape)


def of_text(number: str) -> float | None:
    """The uncertainty of a number written in a string, ``"2.50"``, or
    ``None`` for an exact one"""
    unit = _package.TYPED.get(_package.typed)
    found = place(number)
    if unit is None or found is None:
        return None
    return unit * 10.0**found


def called_by_notebook(depth: int = 2) -> bool:
    """Whether the call `depth` frames up is the notebook's own"""
    try:
        return _own(sys._getframe(depth).f_code.co_filename)
    except ValueError:
        return False
