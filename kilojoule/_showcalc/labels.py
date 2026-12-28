"""Equation labels and their numbers (roadmap features 1 and 2)

A marker ``#[eq:first-law]`` on a calculation, a ``#=`` line, a
``lhs == rhs`` statement or an ``Equation(...)`` statement labels it, and
``Equation("…", label="eq:first-law")`` does the same from any cell. A
labeled equation is numbered: in the notebook kilojoule numbers labels
itself, in the order it first sees them, and puts ``\\tag{n}`` on the
equation's last line. Numbers last for the kernel session, so running a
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
comment the export turns back into the reference.
"""

from __future__ import annotations

import re
from typing import Any

#: the LaTeX comment after a tag that names its label
TAG_COMMENT = "%kilojoule-label"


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


def tag(markdown: str, number: int, label: str) -> str:
    """`markdown`, a math block, with ``\\tag{number}`` and the label's
    comment at the end of its last line"""
    end = markdown.rfind("\n\\end{")
    if end < 0:
        return markdown
    return markdown[:end] + f" \\tag{{{number}}} {TAG_COMMENT}{{{label}}}" + markdown[end:]


_REFERENCE_RE = re.compile(r"\\(?P<kind>eqref|ref)\{(?P<label>eq:[^{}\s]+)\}")
# math in Markdown text: $$…$$, $…$, \[…\], \(…\) and environments
_MATH_RE = re.compile(
    r"\$\$.*?\$\$|(?<!\\)\$[^$]*?(?<!\\)\$|\\\[.*?\\\]|\\\(.*?\\\)"
    r"|\\begin\{(?P<env>[a-z]+\*?)\}.*?\\end\{(?P=env)\}",
    re.S,
)


def references(text: str, numbers: Numbers) -> str:
    """`text` with each reference to a numbered label outside math,
    ``\\eqref{eq:x}`` or ``\\ref{eq:x}``, replaced by its number, "(3)" or
    "3", inside HTML comments that name it for the PDF export; a label
    without a number yet is left as written"""

    def replace(match):
        number = numbers.get(match["label"])
        if number is None:
            return match.group(0)
        kind, label = match["kind"], match["label"]
        shown = f"({number})" if kind == "eqref" else f"{number}"
        return f"<!--kilojoule-{kind}{{{label}}}-->{shown}<!--/kilojoule-{kind}-->"

    if "\\" not in text or "{eq:" not in text:
        return text
    pieces, start = [], 0
    for math in _MATH_RE.finditer(text):
        pieces.append(_REFERENCE_RE.sub(replace, text[start : math.start()]))
        pieces.append(math.group(0))
        start = math.end()
    pieces.append(_REFERENCE_RE.sub(replace, text[start:]))
    return "".join(pieces)
