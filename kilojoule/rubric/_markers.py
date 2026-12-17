"""Marker grammar, shared by ``%%showcalc`` (:mod:`kilojoule.display`)
and :func:`kilojoule.rubric.export_rubric`.

A marker is a bracket at the start of a comment -- ``#[3] label`` in code,
``<!--[3] label-->`` in Markdown. It makes a rubric item, sets how a
``%%showcalc`` statement is displayed (``#[hide]``, ``#[box]``,
``#[show=sr]``), or both (``#[3 box]``). See ``docs/rubrics.md`` for the
full syntax; this module only knows how to read markers, not what to do
with them.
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

#: Display options a marker can set for a ``%%showcalc`` statement, by
#: themselves (``#[hide]``) or after a rubric item's tokens (``#[3 box]``).
#: None of these words is a pint unit, so a unit comment such as
#: ``# [kPa]`` is never read as one (tests/test_rubric.py checks this).
_FLAGS = ("hide", "box")
# show=sr: the stages a calculation shows, as the rubric's display letters
_SHOW_RE = re.compile(r"^show=(?P<letters>.*)$", re.I)
# passes=8, passes=all: how many passes of a loop are shown
_PASSES_RE = re.compile(r"^passes=(?P<count>.*)$", re.I)


def _is_option(token):
    low = token.lower()
    return low in _FLAGS or _SHOW_RE.match(low) is not None or _PASSES_RE.match(low) is not None


def normalize_passes(count):
    """A number of passes of a loop to show: a positive whole number, or
    ``"all"``

    :raises ValueError: for anything else
    """
    text = str(count).strip().lower()
    if text == "all":
        return "all"
    if text.isdigit() and int(text) > 0:
        return int(text)
    raise ValueError(f"{count!r} isn't a number of passes: give a whole number such as 8, or all")


@dataclass
class Marker:
    """One parsed rubric marker

    :ivar kind: ``"points"`` (``[3]``), ``"plain"`` (``[-]``, listed
        without points), ``"append"`` (``[+]``, added to the previous
        item), or ``None`` for a marker of display options only
        (``[hide]``), which makes no rubric item
    :ivar points: point value for ``"points"`` markers, else ``None``
    :ivar display: rubric display letters for this line (e.g. ``"sr"``),
        or ``None`` to use the cell's default
    :ivar part: part label from an ``@c`` option, or ``None``
    :ivar text: text after the bracket (an item label or a note), stripped
    :ivar hide: ``hide``: run the statement without displaying it
    :ivar box: ``box``: box the calculation's result
    :ivar show: ``show=sr``: the stages the calculation shows, as display
        letters, or ``None`` for the cell's
    :ivar passes: ``passes=8`` or ``passes=all``: how many passes of a
        loop are shown, or ``None`` for the cell's
    """

    kind: Optional[str]
    points: Optional[float] = None
    display: Optional[str] = None
    part: Optional[str] = None
    text: str = ""
    hide: bool = False
    box: bool = False
    show: Optional[str] = None
    passes: Optional[int | str] = None

    @property
    def has_options(self) -> bool:
        """Whether the marker sets any display option"""
        return self.hide or self.box or self.show is not None or self.passes is not None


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
    """Parse a comment's text as a marker

    The grammar is deliberately strict so ordinary comments are never
    mistaken for markers -- in particular unit annotations such as
    ``# [kPa]``, ``# [1/s]``, or ``# []`` (dimensionless) are *not* markers.
    A comment whose first token is a marker's but a later one isn't
    (``# [3 bxo]``) isn't one either; :func:`marker_problem` says why.

    :param text: comment text without its ``#`` (or ``<!--``/``-->``)
    :returns: a :class:`Marker`, or ``None`` if `text` isn't a marker
    """
    return _parse(text)[0]


def marker_problem(text):
    """Why a comment that starts like a marker isn't one (``# [3 bxo]``:
    ``bxo`` isn't a marker option), or ``None`` if it is one or doesn't
    start like one

    :param text: comment text without its ``#`` (or ``<!--``/``-->``)
    """
    return _parse(text)[1]


def _parse(text):
    """``(marker, problem)`` for a comment's text: the :class:`Marker`, or
    ``None`` and, if the first token was a marker's, why it isn't one"""
    m = _MARKER_RE.match(text)
    if not m:
        return None, None
    tokens = m.group("body").replace(",", " ").split()
    if not tokens:
        return None, None
    first, rest = tokens[0], tokens[1:]
    if first == "-":
        marker = Marker("plain")
    elif first == "+":
        marker = Marker("append")
    elif _NUMBER_RE.match(first):
        marker = Marker("points", points=float(first))
    elif _is_option(first):
        marker, rest = Marker(None), tokens
    else:
        return None, None
    for i, tok in enumerate(rest):
        low = tok.lower()
        if marker.kind == "points" and i == 0 and low in _POINT_WORDS:
            continue  # [3 pts]
        if low in _FLAGS:
            setattr(marker, low, True)
            continue
        show = _SHOW_RE.match(tok)
        if show:
            if marker.show is not None:
                return None, f"`{tok}` repeats `show=`, which can appear once"
            try:
                marker.show = normalize_display(show.group("letters"))
            except ValueError:
                return None, f"`{tok}` needs the letters s, n and r, as in `show=sr`"
            continue
        passes = _PASSES_RE.match(tok)
        if passes:
            if marker.passes is not None:
                return None, f"`{tok}` repeats `passes=`, which can appear once"
            try:
                marker.passes = normalize_passes(passes.group("count"))
            except ValueError:
                return None, f"`{tok}` needs a number of passes, as in `passes=8`, or `passes=all`"
            continue
        if marker.kind is not None:
            if marker.display is None and set(low) <= set(DISPLAY_LETTERS):
                marker.display = normalize_display(low)
                continue
            part = _PART_RE.match(tok)
            if part and marker.part is None:
                marker.part = part.group(1)
                continue
        elif _NUMBER_RE.match(low) or set(low) <= set(DISPLAY_LETTERS) or _PART_RE.match(tok):
            return None, (
                f"`{tok}` is a rubric item's option, so the marker starts with the "
                "item's points, `-` or `+`, as in `[3 box]`"
            )
        return None, f"`{tok}` isn't a marker option"
    marker.text = m.group("text").strip()
    return marker, None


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


def _statement_spans(source):
    """``(tree, spans)``: the parsed module (``None`` if `source` doesn't
    parse) and each top-level statement's ``(first, last)`` line"""
    try:
        tree = ast.parse(source)
        return tree, [(s.lineno, s.end_lineno) for s in tree.body]
    except SyntaxError:
        return None, []


def _containing(spans, row):
    """Index of the statement whose lines include `row`, or ``None``"""
    for i, (start, end) in enumerate(spans):
        if start <= row <= end:
            return i
    return None


def scan_code(source) -> Tuple[Optional[ast.Module], List[CodeMarker]]:
    """Find the rubric markers in a code cell and what each applies to

    * A marker ending a line of code applies to that statement.
    * A marker on its own line applies to the statement directly below it
      (plain comment lines in between are fine). It stands alone instead if
      a blank line or another marker line comes first, if that statement
      has its own marker, or if nothing follows it.
    * ``[+]`` on its own line never attaches forward: its text is added to
      the previous item.

    A marker of display options only (``#[hide]``) makes no rubric item, so
    it isn't listed and doesn't count as a marker line; see
    :func:`scan_options`.

    :param source: the cell's Python source (without a ``%%`` magic line)
    :returns: ``(tree, markers)`` -- the parsed module (``None`` if the
        source doesn't parse, in which case every marker is standalone) and
        the markers in source order
    """
    tree, spans = _statement_spans(source)
    lines = source.split("\n")

    trailing, own = [], []
    for row, text, own_line in find_comments(source):
        marker = parse_marker(text)
        if marker is None or marker.kind is None:
            continue
        if own_line:
            own.append((row, marker))
        else:
            trailing.append(CodeMarker(marker, row, _containing(spans, row), True))

    has_trailing = {cm.stmt for cm in trailing if cm.stmt is not None}
    marker_rows = {row for row, _ in own}
    result = list(trailing)
    for row, marker in own:
        target = None
        if marker.kind != "append" and _containing(spans, row) is None:
            nxt = next((i for i, (start, _) in enumerate(spans) if start > row), None)
            if nxt is not None and nxt not in has_trailing:
                between = range(row + 1, spans[nxt][0])
                if all(lines[r - 1].strip() and r not in marker_rows for r in between):
                    target = nxt
        result.append(CodeMarker(marker, row, target, False))
    result.sort(key=lambda cm: cm.line)
    return tree, result


@dataclass
class DisplayOptions:
    """How a ``%%showcalc`` statement is displayed, from its markers'
    options (``#[hide]``, ``#[box]``, ``#[show=sr]``, ``#[passes=8]``)"""

    hide: bool = False
    box: bool = False
    show: Optional[str] = None
    passes: Optional[int | str] = None


def comment_problems(source) -> List[Tuple[int, str]]:
    """``(row, message)`` for each comment in a code cell that starts like
    a marker but isn't one (``#[3 bxo]``), so it would silently be an
    ordinary comment"""
    problems = []
    for row, text, _ in find_comments(source):
        problem = marker_problem(text)
        if problem:
            problems.append((row, f"`#{text.strip()}` is read as an ordinary comment: {problem}"))
    return problems


def scan_options(source) -> Tuple[dict, List[Tuple[int, str]]]:
    """The display options each statement of a code cell gets from its
    markers

    A marker's options apply to the statement it is attached to. A rubric
    marker's (``#[3 box]``) follow :func:`scan_code`'s rules; a marker of
    options only applies to the statement it ends, or, on its own line, to
    the statement below (other comment lines, markers included, may come
    between, but not a blank line). Options from several markers on one
    statement combine.

    :returns: ``(options, problems)`` -- top-level statement index ->
        :class:`DisplayOptions`, and ``(row, message)`` for options that
        apply to no statement or contradict each other
    """
    _, spans = _statement_spans(source)
    lines = source.split("\n")
    rubric_stmt = {cm.line: cm.stmt for cm in scan_code(source)[1]}
    options, problems = {}, []
    for row, text, own_line in find_comments(source):
        marker = parse_marker(text)
        if marker is None or not marker.has_options:
            continue
        if marker.kind is not None:
            stmt = rubric_stmt.get(row)
        else:
            stmt = _containing(spans, row)
            if stmt is None and own_line:
                nxt = next((i for i, (start, _) in enumerate(spans) if start > row), None)
                if nxt is not None and all(lines[r - 1].strip() for r in range(row + 1, spans[nxt][0])):
                    stmt = nxt
        if stmt is None:
            problems.append((row, f"`#{text.strip()}`: its display options apply to no statement"))
            continue
        current = options.setdefault(stmt, DisplayOptions())
        current.hide = current.hide or marker.hide
        current.box = current.box or marker.box
        if marker.show is not None:
            if current.show is not None and current.show != marker.show:
                problems.append((row, f"`show={marker.show}` replaces `show={current.show}` from an earlier marker"))
            current.show = marker.show
        if marker.passes is not None:
            if current.passes is not None and current.passes != marker.passes:
                problems.append(
                    (row, f"`passes={marker.passes}` replaces `passes={current.passes}` from an earlier marker")
                )
            current.passes = marker.passes
    return options, problems
