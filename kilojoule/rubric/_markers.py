"""Rubric marker grammar, shared by ``%%showcalc`` (:mod:`kilojoule.display`)
and :func:`kilojoule.rubric.export_rubric`.

A marker is a bracket at the start of a comment -- ``#[3] label`` in code,
``<!--[3] label-->`` in Markdown. See ``docs/rubrics.md`` for the full
syntax; this module only knows how to read markers, not what to do with
them.
"""

from __future__ import annotations

import ast
import hashlib
import io
import re
import tokenize
from dataclasses import dataclass
from typing import List, Optional, Tuple

#: Letters accepted in a marker's (or ``%%showcalc --rubric``'s) display
#: option, in the order the stages appear in a calculation: s = symbolic,
#: n = numbers substituted, r = result.
DISPLAY_LETTERS = "snr"

#: Notebook-wide default for how marked calculations appear in the rubric,
#: set with :func:`kilojoule.rubric.set_rubric_display`. ``None`` means each
#: cell matches its own display.
default_display = None

#: Rubric data from every ``%%showcalc`` cell run in this kernel, keyed by
#: :func:`cell_hash` of the cell's source. Lets ``export_rubric()`` run in
#: the notebook use results the saved file doesn't have yet.
SESSION_RUNS = {}


def cell_hash(source):
    """Fingerprint of a ``%%showcalc`` cell body (without its magic line),
    ignoring trailing whitespace, used to match saved rubric data to the
    cell source it came from"""
    lines = [line.rstrip() for line in str(source).replace("\r\n", "\n").split("\n")]
    return hashlib.sha1("\n".join(lines).strip("\n").encode("utf-8")).hexdigest()

_MARKER_RE = re.compile(r"^\s*\[(?P<body>[^\[\]]*)\](?P<text>.*)$", re.S)
_NUMBER_RE = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)$")
_POINT_WORDS = {"pt", "pts", "point", "points"}
_PART_RE = re.compile(r"^@\(?([A-Za-z0-9]{1,4})\)?$")


@dataclass
class Marker:
    """One parsed rubric marker

    :ivar kind: ``"points"`` (``[3]``), ``"plain"`` (``[-]``, listed
        without points), or ``"append"`` (``[+]``, added to the previous item)
    :ivar points: point value for ``"points"`` markers, else ``None``
    :ivar display: rubric display letters for this line (e.g. ``"sr"``),
        or ``None`` to use the cell's default
    :ivar part: part label from an ``@c`` option, or ``None``
    :ivar text: text after the bracket (an item label or a note), stripped
    """

    kind: str
    points: Optional[float] = None
    display: Optional[str] = None
    part: Optional[str] = None
    text: str = ""


def normalize_display(letters):
    """Validate display letters and put them in stage order (``"rs"`` ->
    ``"sr"``)

    :param letters: any combination of ``s``, ``n``, ``r`` (case-insensitive)
    :returns: the letters in ``"snr"`` order
    :raises ValueError: if empty or containing any other character
    """
    low = str(letters).strip().lower()
    if not low or not set(low) <= set(DISPLAY_LETTERS):
        raise ValueError(
            f"rubric display {letters!r} must be a combination of the letters "
            "s (symbolic), n (numbers substituted), and r (result), e.g. 'sr'"
        )
    return "".join(c for c in DISPLAY_LETTERS if c in low)


def parse_marker(text):
    """Parse a comment's text as a rubric marker

    The grammar is deliberately strict so ordinary comments are never
    mistaken for markers -- in particular unit annotations such as
    ``# [kPa]``, ``# [1/s]``, or ``# []`` (dimensionless) are *not* markers.

    :param text: comment text without its ``#`` (or ``<!--``/``-->``)
    :returns: a :class:`Marker`, or ``None`` if `text` isn't a marker
    """
    m = _MARKER_RE.match(text)
    if not m:
        return None
    tokens = m.group("body").replace(",", " ").split()
    if not tokens:
        return None
    first, rest = tokens[0], tokens[1:]
    if first == "-":
        marker = Marker("plain")
    elif first == "+":
        marker = Marker("append")
    elif _NUMBER_RE.match(first):
        marker = Marker("points", points=float(first))
    else:
        return None
    for i, tok in enumerate(rest):
        low = tok.lower()
        if marker.kind == "points" and i == 0 and low in _POINT_WORDS:
            continue  # [3 pts]
        if marker.display is None and set(low) <= set(DISPLAY_LETTERS):
            marker.display = normalize_display(low)
            continue
        part = _PART_RE.match(tok)
        if part and marker.part is None:
            marker.part = part.group(1)
            continue
        return None
    marker.text = m.group("text").strip()
    return marker


def is_marker_comment_line(line):
    """Whether `line` is a Python comment line holding a rubric marker
    (used to keep marker lines out of ``%%showcalc --comments`` output)"""
    s = line.strip()
    return s.startswith("#") and parse_marker(s[1:]) is not None


@dataclass
class CodeMarker:
    """A marker found in a code cell

    :ivar marker: the parsed :class:`Marker`
    :ivar line: 1-based line of the marker's comment
    :ivar stmt: index into the cell's top-level statements of the statement
        the marker applies to, or ``None`` for a standalone marker
    :ivar trailing: whether the marker ends a line of code (vs. its own line)
    """

    marker: Marker
    line: int
    stmt: Optional[int]
    trailing: bool


def neutralize_magics(source):
    """Turn IPython magic/shell lines (``%pip ...``, ``!ls``) into comments so
    the rest of a cell can be parsed as Python, keeping line numbers"""
    lines = source.split("\n")
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("%", "!")):
            lines[i] = "#" + line
    return "\n".join(lines)


def find_comments(source):
    """Every comment in `source` as ``(row, text, own_line)``, found with
    :mod:`tokenize` so a ``#`` inside a string is never mistaken for one"""
    lines = source.split("\n")
    found = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                own_line = lines[row - 1][:col].strip() == ""
                found.append((row, tok.string[1:], own_line))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # unparseable cell: fall back to whole-line comments only
        found = [
            (i + 1, line.strip()[1:], True)
            for i, line in enumerate(lines)
            if line.strip().startswith("#")
        ]
    return found


def scan_code(source) -> Tuple[Optional[ast.Module], List[CodeMarker]]:
    """Find the rubric markers in a code cell and what each applies to

    * A marker ending a line of code applies to that statement.
    * A marker on its own line applies to the statement directly below it
      (plain comment lines in between are fine). It stands alone instead if
      a blank line or another marker line comes first, if that statement
      has its own marker, or if nothing follows it.
    * ``[+]`` on its own line never attaches forward: its text is added to
      the previous item.

    :param source: the cell's Python source (without a ``%%`` magic line)
    :returns: ``(tree, markers)`` -- the parsed module (``None`` if the
        source doesn't parse, in which case every marker is standalone) and
        the markers in source order
    """
    try:
        tree = ast.parse(source)
        spans = [(s.lineno, s.end_lineno) for s in tree.body]
    except SyntaxError:
        tree, spans = None, []
    lines = source.split("\n")

    def containing(row):
        for i, (start, end) in enumerate(spans):
            if start <= row <= end:
                return i
        return None

    trailing, own = [], []
    for row, text, own_line in find_comments(source):
        marker = parse_marker(text)
        if marker is None:
            continue
        if own_line:
            own.append((row, marker))
        else:
            trailing.append(CodeMarker(marker, row, containing(row), True))

    has_trailing = {cm.stmt for cm in trailing if cm.stmt is not None}
    marker_rows = {row for row, _ in own}
    result = list(trailing)
    for row, marker in own:
        target = None
        if marker.kind != "append" and containing(row) is None:
            nxt = next((i for i, (start, _) in enumerate(spans) if start > row), None)
            if nxt is not None and nxt not in has_trailing:
                between = range(row + 1, spans[nxt][0])
                if all(lines[r - 1].strip() and r not in marker_rows for r in between):
                    target = nxt
        result.append(CodeMarker(marker, row, target, False))
    result.sort(key=lambda cm: cm.line)
    return tree, result
