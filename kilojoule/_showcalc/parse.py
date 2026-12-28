"""Parse stage of ``%%kilojoule``: split a cell's source into statements,
with the comment text and ``#=`` equations around them and the cell's
rubric markers.

Nothing here runs the code. See :mod:`kilojoule._showcalc` for how the
stages fit together.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import cached_property

from ..rubric import _markers as _rubric_markers


def get_node_source(node: ast.AST, input_lines: list) -> str:
    """The source text a node was parsed from

    This is :func:`ast.get_source_segment`'s: the node's lines in full,
    except the first starts at the node and the last ends with it.

    :param node: a node with position information
    :param input_lines: the source the node was parsed from, split into lines
    """
    return ast.get_source_segment("\n".join(input_lines), node)


def _first_row(node: ast.stmt) -> int:
    """The row a statement starts on, counting a decorator above it"""
    return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])


def _has_body(node: ast.stmt) -> bool:
    """Whether a statement holds others (``for``, ``if``, ``def``, ``match``, ...)"""
    return hasattr(node, "body") or hasattr(node, "cases")


@dataclass(frozen=True)
class Statement:
    """One top-level statement of a cell

    :ivar trailing_comment: the comment ending the statement's last line,
        without the ``#``, or ``None``. A statement with another one after
        it on that line, or with a body (``for``, ``if``, ``def``, ...),
        has none.
    """

    index: int
    node: ast.stmt
    source: str
    trailing_comment: str | None

    @property
    def kind(self) -> str:
        """``"assign"`` for ``x = ...``, ``"expr"`` for a bare expression
        (a string is Markdown), ``"other"`` for anything else"""
        match self.node:
            case ast.Assign():
                return "assign"
            case ast.Expr():
                return "expr"
            case _:
                return "other"


@dataclass(frozen=True)
class CommentBlock:
    """Comment text that ``%%kilojoule --comments`` shows as Markdown

    :ivar text: the comment lines without their ``#``. A blank line in the
        code, or an empty ``#`` line, is a blank line here, so it separates
        paragraphs.
    """

    text: str


@dataclass(frozen=True)
class EquationPart:
    """A ``#=`` line: an equation shown, never run (see
    :mod:`kilojoule._showcalc.equations`)

    :ivar line: where it is and what it says, from the marker grammar
    """

    line: _rubric_markers.EquationLine

    @property
    def ref(self) -> _rubric_markers.EquationRef:
        """Its key in :attr:`Cell.display_options`"""
        return _rubric_markers.EquationRef(self.line.row)


@dataclass(frozen=True)
class Cell:
    """A parsed ``%%kilojoule`` cell

    :ivar tree: the cell's statements, with a ``pass`` statement in place
        of each ``#=`` line in a body (:attr:`body_equations`)
    """

    source: str
    lines: list
    tree: ast.Module

    @cached_property
    def _comments(self) -> dict:
        """Row -> ``(text, own_line)`` for every comment, found with
        :mod:`tokenize`, so a ``#`` in a string is never read as one"""
        return {row: (text, own_line) for row, text, own_line in _rubric_markers.find_comments(self.source)}

    @cached_property
    def equations(self) -> dict:
        """First row -> :class:`EquationPart`, for each ``#=`` line shown
        at the top level"""
        return {
            line.row: EquationPart(line)
            for line in _rubric_markers.equation_lines(self.source)
            if not line.problem and not line.body
        }

    @cached_property
    def body_equations(self) -> dict:
        """First row -> :class:`EquationPart`, for each ``#=`` line shown
        in the body of an ``if`` or a loop; :attr:`tree` has a ``pass``
        statement on that row, which
        :func:`~kilojoule._showcalc.flow.instrument` turns into a hook"""
        return {
            line.row: EquationPart(line)
            for line in _rubric_markers.equation_lines(self.source)
            if not line.problem and line.body
        }

    @cached_property
    def _equation_rows(self) -> dict:
        """Row -> the :class:`EquationPart` whose lines include it"""
        return {
            row: equation
            for equation in self.equations.values()
            for row in range(equation.line.row, equation.line.last_row + 1)
        }

    @cached_property
    def loop_rows(self) -> frozenset:
        """The rows of the statements in a ``for`` or ``while`` loop's body
        (at any depth), the ``#=`` lines' placeholders included"""
        rows = set()
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                for statement in node.body:
                    rows.update(child.lineno for child in ast.walk(statement) if isinstance(child, ast.stmt))
        return frozenset(rows)

    @cached_property
    def statements(self) -> list:
        """The cell's top-level statements, in order"""
        body = self.tree.body
        statements = []
        for index, node in enumerate(body):
            comment = None
            row = node.end_lineno
            later = body[index + 1] if index + 1 < len(body) else None
            if not _has_body(node) and (later is None or _first_row(later) > row):
                text, own_line = self._comments.get(row, (None, True))
                if not own_line:
                    comment = text.strip()
            statements.append(Statement(index, node, get_node_source(node, self.lines), comment))
        return statements

    @cached_property
    def parts(self) -> list:
        """The cell in order: each :class:`Statement` and ``#=``
        :class:`EquationPart`, and a :class:`CommentBlock` for the comment text
        before, between and after them

        A statement's trailing comment is a block of its own, right after
        it, except a placeholder's unit comment (``x = ...   # [MW]``),
        which gives its units. Comments inside a statement (one spanning lines, or a ``for``
        loop's body) aren't shown, and neither are markers (``#[3]
        label``, ``#[hide]``), which belong in the rubric or set how a
        statement is displayed.
        """
        parts = []
        row = 1
        for statement in self.statements:
            parts += self._between(row, _first_row(statement.node) - 1)
            parts.append(statement)
            comment = statement.trailing_comment
            if comment is not None and not _is_marker(comment) and not (
                    is_placeholder(statement.node) and unit_comment(comment) is not None):
                parts.append(CommentBlock(comment))
            row = statement.node.end_lineno + 1
        parts += self._between(row, len(self.lines))
        return [p for p in parts if not isinstance(p, CommentBlock) or p.text.strip()]

    def _between(self, first_row: int, last_row: int) -> list:
        """The comment text and ``#=`` equations in rows `first_row` to
        `last_row`, in order: a :class:`CommentBlock` for the comment
        lines before, between and after the equations"""
        parts, row = [], first_row
        while row <= last_row:
            equation = self._equation_rows.get(row)
            if equation is None:
                end = row
                while end + 1 <= last_row and (end + 1) not in self._equation_rows:
                    end += 1
                parts.append(CommentBlock(self._comment_text(row, end)))
                row = end + 1
            else:
                parts.append(equation)
                row = equation.line.last_row + 1
        return parts

    def _comment_text(self, first_row: int, last_row: int) -> str:
        """The comment lines in rows `first_row` to `last_row`, without
        their ``#``; a blank row is a blank line"""
        lines = []
        for row in range(first_row, last_row + 1):
            text, own_line = self._comments.get(row, (None, False))
            if own_line:
                if not _is_marker(text) and not _rubric_markers._is_equation_comment(text):
                    lines.append(text.rstrip())
            elif not self.lines[row - 1].strip():
                lines.append("")
        return "\n".join(lines)

    @cached_property
    def rubric_markers(self) -> list:
        """:class:`~kilojoule.rubric._markers.CodeMarker` list for the cell"""
        _, markers = _rubric_markers.scan_code(self.source)
        return markers

    @cached_property
    def _options(self) -> tuple:
        return _rubric_markers.scan_options(self.source)

    @property
    def display_options(self) -> dict:
        """Statement index, or :attr:`EquationPart.ref` for a ``#=`` line, ->
        :class:`~kilojoule.rubric._markers.DisplayOptions` for those with
        markers that set them (``#[hide]``, ``#[3 box]``)"""
        return self._options[0]

    @cached_property
    def marker_problems(self) -> list:
        """``(row, message)`` for each comment that starts like a marker but
        isn't one, each marker whose display options apply to no
        statement or contradict another's, and each ``#=`` line that isn't
        shown, in row order"""
        return sorted(
            _rubric_markers.comment_problems(self.source)
            + _rubric_markers.equation_problems(self.source)
            + self._options[1]
        )


_UNIT_COMMENT_RE = re.compile(r"\s*\[([^\[\]]*)\]\s*")


def is_placeholder(node: ast.Assign) -> bool:
    """Whether statement `node` is ``x = ...``, a placeholder (roadmap
    D85): an answer still to do"""
    return (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            and node.value.value is Ellipsis)


def unit_comment(comment_text: str) -> str | None:
    """The units a unit comment gives (``[MW]`` -> ``"MW"``, ``[]`` ->
    ``""``), or ``None`` if `comment_text` (without its ``#``) isn't one"""
    match = _UNIT_COMMENT_RE.fullmatch(comment_text)
    if match is None or _is_marker(comment_text):
        return None
    return match.group(1).strip()


def _is_marker(comment_text: str) -> bool:
    """Whether a comment (without its ``#``) is a marker"""
    return _rubric_markers.parse_marker(comment_text) is not None


def parse_cell(source: str) -> Cell:
    """Parse a cell's source (without the ``%%kilojoule`` line)

    :raises SyntaxError: if the source isn't valid Python
    """
    tree = ast.parse(source)
    return Cell(source=source, lines=source.split("\n"), tree=_rubric_markers.equation_tree(source) or tree)
