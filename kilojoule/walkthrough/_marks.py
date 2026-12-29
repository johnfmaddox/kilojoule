"""Which step of a walkthrough each line of a notebook belongs to

A ``walkthrough=`` option in a marker (:mod:`kilojoule.rubric._markers`)
says it: ``#[walkthrough=3]`` in code, ``<!--[walkthrough=3]-->`` in
Markdown. :func:`read_code` and :func:`read_markdown` read a cell's, for
:mod:`kilojoule.walkthrough._notebook` to build the walkthrough from, and
:func:`strip_code` and :func:`strip_markdown` take them out, with the text
marked ``script``, for a notebook that's handed out.

What a marker marks:

- at the end of a line, the statement it ends (in Markdown the paragraph,
  the list's item or the heading);
- on a line of its own, everything under it in the cell, to the next one;
- on a line of its own with other options in it (``#[box walkthrough=3]``),
  the statement below, as those options do.

A place is a pair, ``(step, substep)``, so places sort in the order they're
shown: ``3`` is ``(3, 0)``, ``3.2`` and ``3.b`` are ``(3, 2)``.
"""

from __future__ import annotations

import ast
import inspect
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Optional

from ..rubric import _markers

#: the place of what no marker marks, there from the beginning
START = (0, 0)
#: the place of what is in no step
OFF = (float("inf"), 0)

_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.S)
_ITEM_RE = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+(?=\S)")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s")
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
#: a marker's options that are this module's, or a value in quotes, which is left alone
_OPTION_RE = re.compile(r"""([\w.]+=(?:"[^"]*"|'[^']*'))|walkthrough=[^\s,\[\]]*|(?<![\w=.])script(?![\w=.])""", re.I)
_TOKEN_RE = re.compile(r"""[\w.]+=(?:"[^"]*"|'[^']*')|[^\s\[\]]+""")


def place(text: str) -> tuple:
    """A ``walkthrough=`` option's value as a place: ``"3.b"`` -> ``(3, 2)``"""
    if text == "off":
        return OFF
    step, _, substep = text.partition(".")
    if int(step) == 0:
        return START
    return int(step), int(substep) if substep.isdigit() else ord(substep) - 96 if substep else 0


@dataclass(frozen=True)
class Text:
    """Text that belongs to a step

    :ivar place: where
    :ivar script: whether it's said, and not shown
    :ivar words: it, as Markdown; ``None`` if only running it can tell (a
        ``t"…"`` or an ``f"…"``, or one that refers to an equation)
    :ivar rows: the rows it's on, first and last, counting from 1; ``None``
        for a marker's own words
    :ivar statement: its index among the cell's statements, or ``None``
    """

    place: tuple
    script: bool
    words: Optional[str]
    rows: Optional[tuple] = None
    statement: Optional[int] = None


@dataclass
class Marks:
    """What a cell's markers say of its rows and its text

    :ivar places: each row's place. A Markdown row that isn't marked has ``None``
    :ivar texts: the text that belongs to a step, in order
    :ivar titles: ``{step: title}``, from the words after a marker's bracket
    :ivar names: ``{place: "3.b"}``, as the markers write them
    :ivar bare: the rows that hold nothing but a walkthrough's marker
    :ivar problems: ``(row, what's wrong)``
    """

    places: list
    texts: list = field(default_factory=list)
    titles: dict = field(default_factory=dict)
    names: dict = field(default_factory=dict)
    bare: set = field(default_factory=set)
    problems: list = field(default_factory=list)

    @property
    def marked(self) -> bool:
        """Whether the cell has any walkthrough's marker"""
        return bool(self.names or self.texts or self.bare)

    def _name(self, marker):
        if marker.walkthrough is not None:
            self.names[place(marker.walkthrough)] = marker.walkthrough


@dataclass(frozen=True)
class _State:
    """Where what comes next goes"""

    place: tuple = START
    script: bool = False
    marked: bool = False  # by a marker, not by having none

    def after(self, marker) -> "_State":
        """The state a marker puts what it marks in. ``script`` alone keeps the step"""
        at = self.place if marker.walkthrough is None else place(marker.walkthrough)
        return _State(at, marker.script, True)


def _ours(marker) -> bool:
    return marker is not None and (marker.walkthrough is not None or marker.script)


def _pure(marker) -> bool:
    """Whether a walkthrough's options are all a marker has"""
    return not (marker.kind or marker.has_options or marker.student or marker.find or marker.vary
                or marker.pages or marker.space)


#: a line that may have one of this module's markers
_ANY_RE = re.compile(r"\[[^\n]*?(?:walkthrough=|(?<![\w=.])script(?![\w=.]))", re.I)


# -------------------------------------------------------------------- code

_BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar,
           ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _suites(node) -> list:
    """The bodies of a compound statement, in order: ``[(its first line's row or None, statements)]``"""
    if not isinstance(node, _BLOCKS):
        return []
    found = [(None, node.body)]
    found += [(handler.lineno, handler.body) for handler in getattr(node, "handlers", [])]
    found += [(None, getattr(node, name)) for name in ("orelse", "finalbody") if getattr(node, name, None)]
    return found


def is_text(node: ast.AST) -> bool:
    """Whether a statement is text alone: a string, or a ``t"…"`` or ``f"…"``"""
    return isinstance(node, ast.Expr) and (
        isinstance(node.value, (ast.JoinedStr, ast.TemplateStr))
        or isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))


class _Code:
    """A code cell being read (:func:`read_code`)"""

    def __init__(self, source):
        self.lines = source.split("\n")
        plain = _markers.neutralize_magics(source)
        self.plain = plain.split("\n")
        self.marks = Marks([None] * len(self.lines))
        self.trailing, self.own = {}, {}
        for row, text, own_line in _markers._layout(plain)[1]:
            marker = _markers.parse_marker(text)
            if _ours(marker):
                (self.own if own_line else self.trailing)[row] = marker
                self.marks._name(marker)
        equations = {line.row: line.last_row for line in _markers.equation_lines(plain) if line.placed}
        self.equations = equations
        try:
            self.tree = ast.parse(_markers._with_placeholders(plain, equations))
        except SyntaxError:
            self.tree = None

    def read(self) -> Marks:
        last = len(self.lines)
        if self.tree is None:  # not Python kiloJoule can read: its rows go by the markers above them
            state = _State()
            for row in range(1, last + 1):
                if row in self.own:
                    state = self._opens(row, state)
                self.marks.places[row - 1] = state.place
            return self.marks
        self._suite(self.tree.body, 1, last, _State(), top=True)
        self._comments()
        return self.marks

    def _span(self, node):
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        return first, self.equations.get(node.lineno, node.end_lineno) if isinstance(node, ast.Pass) else node.end_lineno

    def _opens(self, row, state):
        """The state after a marker on a line of its own"""
        marker = self.own[row]
        self.marks.bare.add(row)
        after = state.after(marker)
        words = marker.text
        if marker.script and after.place in (START, OFF):
            self.marks.problems.append((row, "`script` needs the step it's said with, as in `[walkthrough=3 script]`"))
            return state
        if words and marker.script:  # what it says is all it marks
            self.marks.texts.append(Text(after.place, True, words))
            return state
        self._words(marker, after.place)
        return after

    def _words(self, marker, at):
        """The words after a marker's bracket: a step's title, or what a substep's item says"""
        if not marker.text or marker.kind is not None or at in (START, OFF):
            return
        if at[1]:
            self.marks.texts.append(Text(at, False, marker.text))
        else:
            self.marks.titles.setdefault(at[0], marker.text)

    def _put(self, first, last, at):
        for row in range(first, last + 1):
            self.marks.places[row - 1] = at

    def _suite(self, statements, first, last, state, top=False):
        """Give the statements of a body their places, and the rows between them"""
        spans = [self._span(node) for node in statements]
        inside = {row for a, b in spans for row in range(a, b + 1)}
        starts, numbers, count = {}, [], 0  # numbers: a statement's index as the cell is written, without `#=` lines
        for index, (a, _) in enumerate(spans):
            starts.setdefault(a, []).append(index)
            shown_only = isinstance(statements[index], ast.Pass) and a in self.equations
            numbers.append(None if shown_only else count)
            count += not shown_only
        ahead = None  # a marker above the next statement, which other options tie it to
        for row in range(first, last + 1):
            if row not in inside:
                if row in self.own:
                    if _pure(self.own[row]):
                        state, ahead = self._opens(row, state), None
                    else:
                        ahead = self.own[row]
                self.marks.places[row - 1] = state.place
                continue
            for index in starts.get(row, ()):
                self._statement(statements[index], spans[index], state, ahead,
                                numbers[index] if top else None)
                ahead = None

    def _statement(self, node, span, state, ahead, index):
        first, last = span
        suites = _suites(node)
        head = suites[0][1][0] if suites else None
        # a compound statement's own rows are those of its first line; a simple one's are all of its rows
        until = max(first, self._span(head)[0] - 1) if suites else last
        if suites and self._span(head)[0] == first:
            until = first  # if x: y = 1
        found = [ahead] if ahead is not None else []
        found += [self.trailing[row] for row in range(first, until + 1) if row in self.trailing]
        if not suites:
            found += [self.own[row] for row in range(first, until + 1) if row in self.own]
        for marker in found:
            state = state.after(marker)
            self._words(marker, state.place)
        if state.script and not (index is not None and is_text(node)):
            if any(marker.script for marker in found):
                self.marks.problems.append((first, "`script` marks text on a line of its own: a string, not a calculation"))
            state = _State(state.place, False, state.marked)
        self._put(first, until, state.place)
        if index is not None and is_text(node) and state.marked and state.place not in (START, OFF):
            value = node.value.value if isinstance(node.value, ast.Constant) else None
            words = inspect.cleandoc(value) if value is not None and "\\eqref" not in value else None
            self.marks.texts.append(Text(state.place, state.script, words, (first, last), index))
        elif state.script:
            self.marks.problems.append((first, "`script` needs the step it's said with, as in `[walkthrough=3 script]`"))
        def least(begins, ends):
            """The first place anything on these rows has"""
            return min(self.marks.places[a - 1] for a in range(begins, ends + 1) if self._code(a))

        row = until + 1
        for number, (line, statements) in enumerate(suites):
            begins, ends = self._span(statements[0])[0], self._span(statements[-1])[1]
            if begins == first:
                self._suite(statements, first, ends, state)
                return
            self._suite(statements, row, ends, state)
            if number:
                # `else:`, `except ...:` and the like come with the first of what's under them
                for r in range(line or row, begins):
                    if self._code(r):
                        self.marks.places[r - 1] = least(begins, ends)
            elif least(begins, ends) > state.place:  # nor is `for ...:` there before what's under it
                self._put(first, until, least(begins, ends))
            row = ends + 1

    def _code(self, row):
        text = self.lines[row - 1].strip()
        return bool(text) and not text.startswith("#")

    def _comments(self):
        """A comment right above a statement goes with it, and a blank line with what follows it"""
        places = self.marks.places
        for row in range(len(self.lines), 0, -1):
            text = self.lines[row - 1].strip()
            below = self.lines[row].strip() if row < len(self.lines) else ""
            if not text:
                places[row - 1] = places[row] if row < len(self.lines) else OFF
            elif text.startswith("#") and row not in self.marks.bare and below and row + 1 not in self.marks.bare:
                if not self.plain[row - 1].lstrip().startswith("#=") or row not in self.equations:
                    places[row - 1] = places[row]


def read_code(source: str) -> Marks:
    """The place of each row of a code cell, and its text that belongs to a step

    :param source: the cell's code, with its ``%%`` line or without
    """
    if not _ANY_RE.search(source):
        return Marks([START] * len(source.split("\n")))
    return _Code(source).read()


def _without_options(text: str) -> str:
    """A marker's comment without a walkthrough's options: ``[3 walkthrough=2] Label`` ->
    ``[3] Label``; ``""`` if there's no other option"""
    split = _markers._tokens(text)
    if split is None:
        return text
    rest = split[1]
    inside = text[:len(text) - len(rest)]
    kept = []
    for token in _TOKEN_RE.findall(inside):
        left = _OPTION_RE.sub(lambda m: m.group(1) or "", token)
        if left != token:
            left = re.sub(r",{2,}", ",", left).strip(",")
        if left.strip(","):
            kept.append(left)
    if not kept:
        return ""
    return f"[{' '.join(kept).rstrip(',')}]{rest}"


def _tidy(lines, gone) -> list:
    """`lines` without the rows in `gone`, or the blank line that would be left double"""
    out, cut = [], False
    for row, line in enumerate(lines, 1):
        if row in gone:
            cut = True
            continue
        if cut and not line.strip() and (not out or not out[-1].strip()):
            continue
        cut = False
        out.append(line)
    return out


def strip_code(source: str) -> str:
    """A code cell without a walkthrough's syntax: its markers, and the text that is ``script``

    :returns: the code, or ``""`` if nothing is left but the ``%%`` line
    """
    marks = read_code(source)
    if not marks.marked:
        return source
    out = _tidy(*unmarked(source, marks))
    if all(not line.strip() or line.startswith("%%") for line in out):
        return ""
    return "\n".join(out)


def unmarked(source: str, marks: Marks) -> tuple:
    """A code cell's lines without a walkthrough's markers, and the rows, from 1, that have nothing left to show:
    those that held a marker alone, and the text that is ``script``

    :param marks: what :func:`read_code` gives for it
    """
    lines = source.split("\n")
    gone = set(marks.bare)
    for text in marks.texts:
        if text.script and text.rows:
            gone |= set(range(text.rows[0], text.rows[1] + 1))
    for row, comment, own_line in _markers._layout(_markers.neutralize_magics(source))[1]:
        if not _ours(_markers.parse_marker(comment)):
            continue
        line = lines[row - 1]
        at = line.rfind("#" + comment)
        left = _without_options(comment)
        lines[row - 1] = line[:at] + "#" + left if left else line[:at].rstrip()
        if own_line and not left:
            gone.add(row)
    return lines, gone


# ---------------------------------------------------------------- Markdown


class _Markdown:
    """A Markdown cell being read (:func:`read_markdown`)"""

    def __init__(self, source):
        self.source, self.lines = source, source.split("\n")
        starts = [0]
        for line in self.lines:
            starts.append(starts[-1] + len(line) + 1)
        fenced, opened = set(), False
        for row, line in enumerate(self.lines, 1):
            if _FENCE_RE.match(line):
                opened = not opened
                fenced.add(row)
            elif opened:
                fenced.add(row)
        self.fenced = fenced
        self.found = []  # (first row, last row, whether it's alone there, the marker, the comment)
        for match in _COMMENT_RE.finditer(source):
            first, last = bisect_right(starts, match.start()), bisect_right(starts, match.end() - 1)
            marker = _markers.parse_marker(match.group(1).strip())
            if first in fenced or not _ours(marker):
                continue
            around = source[starts[first - 1]:match.start()] + source[match.end():starts[last] - 1]
            alone = not _COMMENT_RE.sub("", around).strip()
            self.found.append((first, last, alone, marker, match))

    def read(self) -> Marks:
        marks = Marks([None] * len(self.lines))
        state, begun, groups = _State(), 0, {}  # groups: what a row is a part of
        above = {}
        for first, last, alone, marker, _ in self.found:
            marks._name(marker)
            if alone:
                above[first] = (last, marker)
        row = 1
        while row <= len(self.lines):
            if row in above:
                last, marker = above[row]
                after = state.after(marker)
                if marker.script and after.place in (START, OFF):
                    marks.problems.append((row, "`script` needs the step it's said with, as in `[walkthrough=3 script]`"))
                elif marker.script and marker.text:
                    marks.texts.append(Text(after.place, True, marker.text, (row, last)))
                else:
                    if marker.text and marker.kind is None and after.place not in (START, OFF):
                        if after.place[1]:
                            marks.texts.append(Text(after.place, False, marker.text, (row, last)))
                        else:
                            marks.titles.setdefault(after.place[0], marker.text)
                    state, begun = after, row
                if _pure(marker):
                    marks.bare |= set(range(row, last + 1))
                row = last + 1
                continue
            if state.marked:
                groups[row] = (begun, state)
            row += 1
        for first, last, alone, marker, _ in self.found:
            if alone:
                continue
            outer = groups.get(last, (0, _State()))[1]
            for row in self._block(last):
                groups[row] = (-last, outer.after(marker))
        # each part, as it's written
        parts = {}
        for row in sorted(groups):
            parts.setdefault(groups[row], []).append(row)
        for (begun, state), rows in parts.items():
            for row in rows:
                marks.places[row - 1] = state.place
            words = self._words(rows, begun < 0)
            if words and state.place is not OFF:
                marks.texts.append(Text(state.place, state.script, words, (rows[0], rows[-1])))
        marks.texts.sort(key=lambda text: text.rows[0])
        return marks

    def _words(self, rows, single):
        """The Markdown on `rows`, without comments. `single`: one block, an item of a list without its bullet"""
        text = _COMMENT_RE.sub("", "\n".join(self.lines[row - 1] for row in rows)) if not any(
            row in self.fenced for row in rows) else "\n".join(self.lines[row - 1] for row in rows)
        text = "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
        if single:
            text = inspect.cleandoc(_ITEM_RE.sub(lambda m: " " * len(m.group(0)), text))
        return text.strip("\n")

    def _block(self, row):
        """The rows of the paragraph, item or heading that `row` is in"""
        lines = self.lines
        if _HEADING_RE.match(lines[row - 1]):
            return [row]

        def ends(at):
            line = lines[at - 1]
            return not line.strip() or _HEADING_RE.match(line) or at in self.fenced

        first = row
        while not _ITEM_RE.match(lines[first - 1]) and first > 1 and not ends(first - 1):
            first -= 1
        item = _ITEM_RE.match(lines[first - 1])
        last = row
        while last < len(lines) and not ends(last + 1):
            following = _ITEM_RE.match(lines[last])
            if following and (not item or len(following.group(1)) <= len(item.group(1))):
                break
            last += 1
        return list(range(first, last + 1))


def read_markdown(source: str) -> Marks:
    """The place of each row of a Markdown cell, and its text that belongs to a step

    A cell's text comes in the parts its markers make of it. Text at
    :data:`START` (``<!--[walkthrough=0]-->``) is the problem's statement."""
    if not _ANY_RE.search(source):
        return Marks([None] * len(source.split("\n")))
    return _Markdown(source).read()


def strip_markdown(source: str) -> str:
    """A Markdown cell without a walkthrough's syntax: its markers, and the text that is ``script``"""
    if not _ANY_RE.search(source):
        return source
    reader = _Markdown(source)
    marks = reader.read()
    if not reader.found:
        return source
    text, moved = source, 0
    for _, _, _, _, match in reader.found:
        # the comment without its options, or a mark where there was nothing else, on as many lines as it had
        left = _without_options(match.group(1).strip())
        new = (f"<!--{left}-->" if left else "\0") + "\n" * match.group(0).count("\n")
        text = text[:match.start() + moved] + new + text[match.end() + moved:]
        moved += len(new) - len(match.group(0))
    lines, gone = text.split("\n"), set(marks.bare)
    for part in marks.texts:
        if part.script and part.rows:
            gone |= {row for row in range(part.rows[0], part.rows[1] + 1) if marks.places[row - 1] in (part.place, None)}
    out = [re.sub(r"[ \t]*\0", "", line).rstrip() if "\0" in line else line for line in _tidy(lines, gone)]
    while out and not out[0].strip() and not source.startswith("\n"):
        out.pop(0)
    return "\n".join(out)


def strip_cell(cell_type: str, source: str) -> str:
    """A cell's text without a walkthrough's syntax, by the cell's type"""
    if cell_type == "code":
        return strip_code(source)
    return strip_markdown(source) if cell_type == "markdown" else source
