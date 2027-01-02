"""Equation labels and their numbers

A marker ``#[eq:first-law]`` on a calculation, a ``#=`` line, a
``lhs == rhs`` statement or an ``Equation(...)`` statement labels it, and
``Equation("…", label="eq:first-law")`` does the same from any cell. A
labeled equation is numbered: in the notebook kilojoule numbers labels
itself, in the order it first sees them, and puts ``\\tag{n}`` on the
equation's first line. Numbers last for the kernel session, so running a
cell again keeps its numbers; :func:`reset` (``setup()``) starts again
from 1, so running the notebook from the top numbers its labels in
order. Run out of order, they're numbered in the order they ran: the
numbering is best effort.

The tag carries its label in a LaTeX comment, ``\\tag{3}
%kilojoule-label{eq:first-law}``, so the PDF export
(:func:`kilojoule.export._pdf.restore_equation_labels`) can put back a
real ``\\label`` and let LaTeX number the equation by its place in the
document. (KaTeX, which draws a notebook's math in VS Code, knows
``\\tag`` but not ``\\label``, ``\\ref`` or ``\\eqref``.)

A reference, ``\\eqref{eq:first-law}`` (or ``\\ref{...}``), written outside
``$…$`` in text that ``%%kilojoule`` shows (a string, or a comment with
``--comments``) is replaced by the label's number, "(3)", in an HTML
comment the export turns back into the reference. The solver's and the
optimizer's reports name a labeled equation by its number too, and
:func:`linked` makes those references of the same kind.

These numbers count the labels only. In VS Code, kiloJoule's extension
(``vscode/media/equations.js``) reads the same comments and numbers a
labeled equation by its place in the notebook, among the others.

VS Code and LaTeX number every line of an ``align`` or ``gather`` block that
has no ``\\notag``. :func:`numbered` puts one on the lines the
``display.equation_numbers`` setting leaves without a number: by default
all but the first, so a calculation has one number, however many lines it's
shown on.
"""

from __future__ import annotations

import re
from typing import Any

#: the LaTeX comment after a tag that names its label
TAG_COMMENT = "%kilojoule-label"
#: the LaTeX comment on the line before a reference in math, that names its label
REFERENCE_COMMENT = "%kilojoule-eqref"


class Numbers:
    """The labels of one namespace (a notebook) and their numbers"""

    def __init__(self, namespace: dict[str, Any]) -> None:
        self.namespace = namespace
        self.numbers = {}

    def number(self, label: str) -> int:
        """`label`'s number, given the next one the first time it's seen"""
        if label not in self.numbers:
            self.numbers[label] = len(self.numbers) + 1
        return self.numbers[label]

    def get(self, label: str) -> int | None:
        """`label`'s number, or ``None`` if it hasn't one yet"""
        return self.numbers.get(label)


_REGISTRIES = {}


def registry(namespace: dict[str, Any]) -> Numbers:
    """The :class:`Numbers` of `namespace`"""
    found = _REGISTRIES.get(id(namespace))
    if found is None or found.namespace is not namespace:
        found = _REGISTRIES[id(namespace)] = Numbers(namespace)
    return found


def reset() -> None:
    """Forget every namespace's labels: numbering starts again from 1"""
    _REGISTRIES.clear()


# where a block's rows end, and what can hold a \\ of its own: a comment, an environment or a group
_BLOCK_RE = re.compile(r"\\begin\{(align|gather)\}(.*?)\\end\{\1\}", re.S)
_ROW_RE = re.compile(r"%[^\n]*|\\(?P<edge>begin|end)\{[^{}]*\}|(?P<row>\\\\)\*?(?:\[[^\[\]]*\])?|\\.|[{}]", re.S)
_UNNUMBERED_RE = re.compile(r"\\(?:notag|nonumber)(?![A-Za-z])")


def _in_comment(text: str) -> bool:
    """Whether what's put after `text` would be in a LaTeX comment"""
    return "%" in text.rpartition("\n")[2].replace("\\%", "")


def _row_spans(body: str) -> list[tuple[int, int, int]]:
    """The rows of an ``align`` or ``gather`` block's `body`, ``(start, end, start of the next)``"""
    spans, start, depth = [], 0, 0
    for match in _ROW_RE.finditer(body):
        if match["row"]:
            if depth == 0:
                spans.append((start, match.start(), match.end()))
                start = match.end()
        elif match["edge"] == "begin" or match[0] == "{":
            depth += 1
        elif match["edge"] == "end" or match[0] == "}":
            depth -= 1
    return [*spans, (start, len(body), len(body))]


def numbered(markdown: str) -> str:
    """`markdown`, equations kilojoule wrote, with ``\\notag`` on each line
    the ``display.equation_numbers`` setting gives no number: all but a
    block's first (``"calculation"``), none (``"line"``), or all, so that only
    a label numbers an equation (``"labeled"``). Lines that have one already
    are left as they are, so it can be done again when lines are added."""
    from .. import display

    if display.equation_numbers == "line":
        return markdown

    def block(match):
        environment, body = match.groups()
        spans = _row_spans(body)
        if len(spans) > 1 and not body[spans[-1][0]:].strip():
            spans.pop()  # nothing after the last \\: it isn't a line, but LaTeX would number it
            body = body[:spans[-1][1]].rstrip() + "\n"
        text, at = [], 0
        first = next((i for i, (start, end, _) in enumerate(spans) if body[start:end].strip()), None)
        for i, (start, end, following) in enumerate(spans):
            row = body[start:end]
            last = i == len(spans) - 1
            if (i == first and display.equation_numbers != "labeled") or _UNNUMBERED_RE.search(row) or not row.strip():
                continue
            shown = start + len(row.rstrip())
            # (what's just before a \\ isn't in a comment; the end of the block can be)
            comment = "\n " if last and _in_comment(body[start:shown]) else ""
            place = shown if last else end
            space = "" if body[place - 1:place].isspace() else " "
            text += [body[at:place], comment, space, "\\notag", "" if last else " "]
            at = place
        return f"\\begin{{{environment}}}" + "".join(text) + body[at:] + f"\\end{{{environment}}}"

    return _BLOCK_RE.sub(block, markdown)


def tag(markdown: str, number: int, label: str) -> str:
    """`markdown`, a math block, with ``\\tag{number}`` and the label's
    comment at the end of its first line"""
    end = markdown.rfind("\n\\end{")
    if end < 0:
        return markdown
    begin = markdown[end + len("\n\\end"):].partition("}")[0] + "}"
    start = markdown.rfind(f"\\begin{begin}", 0, end) + len(f"\\begin{begin}")
    body = markdown[start:end]
    first, last = next(((a, b) for a, b, _ in _row_spans(body) if body[a:b].strip()), (0, len(body)))
    # its label numbers it (a note's placeholder can come after the \\notag: notes.marked)
    row = re.sub(r"\s*\\notag(?=\s*(?:\x02\d+\x02)?\Z)", "", body[first:last].rstrip())
    row += "\n " if _in_comment(row) else ""
    # the label's comment ends with its line, so the \\ goes on the next
    following = "\n  " + body[last:] if last < len(body) else ""
    return (markdown[:start] + body[:first] + row + f" \\tag{{{number}}} {TAG_COMMENT}{{{label}}}"
            + following + markdown[end:])


_REFERENCE_RE = re.compile(r"\\(?P<kind>eqref|ref)\{(?P<label>eq:[^{}\s]+)\}")
# math in Markdown text: $$…$$, $…$, \[…\], \(…\) and environments
_MATH_RE = re.compile(
    r"\$\$.*?\$\$|(?<!\\)\$[^$]*?(?<!\\)\$|\\\[.*?\\\]|\\\(.*?\\\)"
    r"|\\begin\{(?P<env>[a-z]+\*?)\}.*?\\end\{(?P=env)\}",
    re.S,
)


def _marked(kind: str, label: str, number: int) -> str:
    """`label`'s `number` as text shows it, inside HTML comments that name the label"""
    shown = f"({number})" if kind == "eqref" else f"{number}"
    return f"<!--kilojoule-{kind}{{{label}}}-->{shown}<!--/kilojoule-{kind}-->"


def references(text: str, numbers: Numbers) -> str:
    """`text` with each reference to a numbered label outside math,
    ``\\eqref{eq:x}`` or ``\\ref{eq:x}``, replaced by its number, "(3)" or
    "3", inside HTML comments that name it for the PDF export; a label
    without a number yet is left as written"""

    def replace(match):
        number = numbers.get(match["label"])
        if number is None:
            return match.group(0)
        return _marked(match["kind"], match["label"], number)

    if "\\" not in text or "{eq:" not in text:
        return text
    pieces, start = [], 0
    for math in _MATH_RE.finditer(text):
        pieces.append(_REFERENCE_RE.sub(replace, text[start : math.start()]))
        pieces.append(math.group(0))
        start = math.end()
    pieces.append(_REFERENCE_RE.sub(replace, text[start:]))
    return "".join(pieces)


# in a report: an equation's number, "(3)", or what isn't its words, where a
# "(3)" is something else (math, code, pictures and links, HTML tags)
_REPORT_RE = re.compile(
    rf"(?P<other>{_MATH_RE.pattern}|`[^`]*`|!?\[[^\]]*\]\([^)]*\)|</?[a-zA-Z][^<>]*>)|(?<![\w)\]])\((?P<number>\d+)\)",
    re.S,
)
# and in the math of its steps, which end with the equation they came from
_STEP_RE = re.compile(r"\\text\{\((?P<number>\d+)\)\}")


def linked(text: str, numbers: Numbers) -> str:
    """A solver's or an optimizer's report, Markdown, with each labeled
    equation it names by its number made a reference to the label: "(3)"
    inside the HTML comments of :func:`references`, or, in the math of
    the steps, after a line with a LaTeX comment that names it

    The solver writes the plain number, because its messages use the same
    words; this is for a report on its way to a cell's output.
    """
    labels = {number: label for label, number in numbers.numbers.items()}

    def step(match):
        label = labels.get(int(match["number"]))
        return match[0] if label is None else f"{REFERENCE_COMMENT}{{{label}}}\n    {match[0]}"

    def replace(match):
        if match["number"] is None:
            return _STEP_RE.sub(step, match[0]) if match[0].startswith("\\begin") else match[0]
        label = labels.get(int(match["number"]))
        return match[0] if label is None else _marked("eqref", label, int(match["number"]))

    return _REPORT_RE.sub(replace, text) if labels else text
