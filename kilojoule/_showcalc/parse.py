"""Parse stage of ``%%showcalc``: split a cell's source into statements,
with the comment text around them and the cell's rubric markers.

Nothing here runs the code. See :mod:`kilojoule._showcalc` for how the
stages fit together.
"""

import ast
from dataclasses import dataclass
from functools import cached_property

from ..rubric import _markers as _rubric_markers


def get_node_source(node: ast.AST, input_lines: list) -> tuple:
    """The source text a node was parsed from, and the comment after it

    Every line after the first is cut at the node's own starting column.

    :param node: a node with position information
    :param input_lines: the source the node was parsed from, split into lines
    :returns: ``(source, trailing_comment)``; `trailing_comment` is the text
        after the first ``#`` following the node on its last line, or ``None``
    """
    # lineno counts from 1, so subtract 1 to index input_lines
    if node.lineno == node.end_lineno:
        source = input_lines[node.lineno - 1][node.col_offset : node.end_col_offset]
    else:
        source = [input_lines[node.lineno - 1][node.col_offset :]]
        for line in range(node.lineno, node.end_lineno - 1):
            source.append(input_lines[line][node.col_offset :])
        source.append(input_lines[node.end_lineno - 1][node.col_offset : node.end_col_offset])
        source = "\n".join(source)
    final_line = input_lines[node.end_lineno - 1]
    if len(final_line) > node.end_col_offset:
        trailing_source = final_line[node.end_col_offset :]
        trailing_comment = "#".join(trailing_source.split("#")[1:]).strip()
    else:
        trailing_comment = None
    return source, trailing_comment


def source_between_nodes(node1: ast.AST, node2: ast.AST, input_lines: list) -> str:
    """The source text (comments included) between two statements; empty
    for two statements on the same line"""
    line_start = node1.end_lineno
    line_end = node2.lineno
    col_start = node1.end_col_offset
    col_end = node2.col_offset
    if line_start == line_end:
        return ""
    result = [input_lines[line_start - 1][col_start:]]
    for i in range(line_start, line_end - 1):
        result.append(input_lines[i])
    result.append(input_lines[line_end - 1][:col_end])
    return "\n".join(result)


def source_before_node(node: ast.AST, input_lines: list) -> str:
    """All source text before a node"""
    if node.lineno == 1:
        return input_lines[0][: node.col_offset]
    result = [input_lines[0]]
    for i in range(1, node.lineno - 1):
        result.append(input_lines[i])
    result.append(input_lines[node.lineno - 1][: node.col_offset])
    return "\n".join(result)


def source_after_node(node: ast.AST, input_lines: list) -> str:
    """Source text on the lines after a node (the rest of its own last line
    isn't included)

    The first line after the node is returned twice: once cut at the
    node's end column, then in full.
    """
    if node.end_lineno == len(input_lines):
        return ""
    result = [input_lines[node.end_lineno][node.end_col_offset :]]
    for i in range(node.end_lineno, len(input_lines)):
        result.append(input_lines[i])
    return "\n".join(result)


def strip_leading_hash(code: str) -> str:
    """Strip a leading ``#`` (and surrounding whitespace) from each line, so
    comment text can be re-displayed as Markdown"""
    stripped_lines = []
    for line in code.split("\n"):
        line = line.strip()
        if line.startswith("#"):
            line = line[1:]
        stripped_lines.append(line)
    return "\n".join(stripped_lines)


def drop_rubric_marker_lines(code: str) -> str:
    """Remove comment lines holding a rubric marker (``#[3] label``), which
    belong only in the rubric, so ``%%showcalc --comments`` never shows them"""
    return "\n".join(
        line for line in code.split("\n") if not _rubric_markers.is_marker_comment_line(line)
    )


def comment_markdown(text: str) -> str:
    """Comment text as the Markdown ``%%showcalc --comments`` shows"""
    return strip_leading_hash(drop_rubric_marker_lines(text))


@dataclass(frozen=True)
class Statement:
    """One top-level statement of a cell"""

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
class Cell:
    """A parsed ``%%showcalc`` cell"""

    source: str
    lines: list
    tree: ast.Module

    @cached_property
    def statements(self) -> list:
        """The cell's top-level statements, in order"""
        statements = []
        for index, node in enumerate(self.tree.body):
            source, trailing_comment = get_node_source(node, self.lines)
            statements.append(Statement(index, node, source, trailing_comment))
        return statements

    @cached_property
    def rubric_markers(self) -> list:
        """:class:`~kilojoule.rubric._markers.CodeMarker` list for the cell"""
        _, markers = _rubric_markers.scan_code(self.source)
        return markers

    def comments_before(self, index: int) -> str:
        """Markdown for the comment text before statement `index`"""
        body = self.tree.body
        if index == 0:
            text = source_before_node(body[0], self.lines)
        else:
            text = source_between_nodes(body[index - 1], body[index], self.lines)
        return comment_markdown(text)

    def comments_after(self) -> str:
        """Markdown for the comment text after the last statement"""
        if not self.tree.body:
            return ""
        return comment_markdown(source_after_node(self.tree.body[-1], self.lines))


def parse_cell(source: str) -> Cell:
    """Parse a cell's source (without the ``%%showcalc`` line)

    :raises SyntaxError: if the source isn't valid Python
    """
    return Cell(source=source, lines=source.split("\n"), tree=ast.parse(source))
