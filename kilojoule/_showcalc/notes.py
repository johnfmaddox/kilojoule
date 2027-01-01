"""Footnotes in a cell's output

Two things make a footnote in a ``%%kilojoule`` cell:

- ``#[note="Losses to the room are neglected."]`` on a calculation, an
  equation or a string: its mark goes at the end of the line it's on;
- ``[^name]`` in text the cell shows, with ``[^name]: the note`` on a line
  of its own in text of the same cell, as Markdown writes footnotes.

A ``[^name]`` with no note in the cell is left as it's written. Its note can
be in one of the notebook's Markdown cells, which a running cell can't see:
kiloJoule's extensions for VS Code and JupyterLab find it there, and so do
the exports (:func:`kilojoule.export._pdf.share_footnotes`).

In the notebook the notes are listed under a short rule at the end of the
cell's output, their marks in the order they appear there. Marks start
again in every cell, so running a cell again never changes them. They are
``display.note_marks``: symbols († ‡ § ¶ ‖, then doubled, then letters),
letters or numbers. The usual first symbol, an asterisk, is left out: it's
part of some quantities' names (:math:`A^*`, :math:`\\theta^*`).

What's shown also says what it is, so that the PDF export
(:func:`kilojoule.export._pdf.restore_footnotes`) can make LaTeX footnotes
of it, which go to the bottom of the page: a mark in text and a note in
the list by an attribute, ``data-kilojoule-note="1"``, and a mark in math
by a LaTeX comment at the end of its line, ``%kilojoule-note{1}``.

While a cell runs, a mark is a placeholder with the row of the marker that
gave the note (:func:`marked`): a line can be drawn again, or left out, so
the numbers wait until the whole output is known (:func:`write`).
"""

from __future__ import annotations

import contextlib
import contextvars
import re
import zlib
from collections.abc import Iterator

#: the LaTeX comment, at the end of a line of math, that names its mark's note
MARK_COMMENT = "%kilojoule-note"
#: the kinds of marks, as the ``display.note_marks`` setting names them
MARKS = ("symbols", "letters", "numbers")

# † ‡ § ¶ ‖ †† ‡‡ §§ ¶¶, as text and as LaTeX math; kilojoule.export._pdf has the same ones in its preamble
_SINGLE = (("†", "\\dagger"), ("‡", "\\ddagger"), ("§", "\\S"), ("¶", "\\P"), ("‖", "\\|"))
SYMBOLS = _SINGLE + tuple((text * 2, f"{latex} {latex}") for text, latex in _SINGLE[:4])

_PLACEHOLDER_RE = re.compile("\x02(\\d+)\x02")
_NAME = r"\[\^(?P<name>[^\]\[\s^]+)\]"
# a note's text runs to a blank line or the next note
_DEFINITION_RE = re.compile(
    rf"^ {{0,3}}{_NAME}:[ \t]*(?P<text>[^\n]*(?:\n(?![ \t]*(?:\n|\Z)| {{0,3}}\[\^[^\]\[\s^]+\]:)[^\n]+)*)\n?", re.M
)
_CODE = r"^[ ]{0,3}(?P<fence>```+|~~~+).*?(?:^[ ]{0,3}(?P=fence)|\Z)|(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)"
# as kilojoule._showcalc.labels has it, but math in a line of text doesn't run past its paragraph
_MATH = (
    r"\$\$.*?\$\$|(?<!\\)\$(?:(?!\n[ \t]*\n)[^$])*?(?<!\\)\$|\\\[.*?\\\]|\\\(.*?\\\)"
    r"|\\begin\{(?P<env>[a-z]+\*?)\}.*?\\end\{(?P=env)\}"
)
_LITERAL_RE = re.compile(f"{_CODE}|{_MATH}", re.S | re.M)
_SCAN_RE = re.compile(f"(?P<code>{_CODE})|(?P<math>{_MATH})|{_NAME}|\x02(?P<row>\\d+)\x02", re.S | re.M)
_ENDS_WITH_MATH_RE = re.compile(r"\n\\end\{[a-z]+\*?\}\s*\Z")


def letters(number: int) -> str:
    """`number` in letters: a, b, … z, aa, ab, …"""
    text = ""
    while number > 0:
        number, last = divmod(number - 1, 26)
        text = chr(ord("a") + last) + text
    return text


def mark(number: int, marks: str = "symbols") -> tuple[str, str]:
    """The mark of a cell's note `number` (from 1), as text and as LaTeX
    math

    :param marks: ``"symbols"``, ``"letters"`` or ``"numbers"``; past the
        symbols, the marks are letters
    """
    if marks == "numbers":
        return str(number), str(number)
    if marks == "symbols":
        if number <= len(SYMBOLS):
            return SYMBOLS[number - 1]
        number -= len(SYMBOLS)
    return letters(number), f"\\mathrm{{{letters(number)}}}"


def key(note: str) -> int:
    """The number a note that no marker gave is kept under, such as a
    formula's uncertainty: one for its text, so the same note given twice
    in a cell is listed once, and none that a row of the cell has"""
    return 10**9 + zlib.crc32(note.encode())


def placeholder(key: int) -> str:
    """What stands in text for the mark of the note kept under `key`,
    until the cell's whole output is known (:func:`write`)"""
    return f"\x02{key}\x02"


_KEPT = contextvars.ContextVar("kilojoule_kept_notes", default=None)


@contextlib.contextmanager
def kept() -> Iterator[dict[int, str]]:
    """A ``with`` in which lines shown inside a cell's line, such as a
    tool's steps, leave their notes' marks as placeholders and give the
    notes to the dictionary it yields, for the cell to list with its own"""
    notes = {}
    token = _KEPT.set(notes)
    try:
        yield notes
    finally:
        _KEPT.reset(token)


def keeping() -> dict[int, str] | None:
    """The dictionary a :func:`kept` block collects notes in, or ``None``
    outside one"""
    return _KEPT.get()


def marked(markdown: str, row: int, math: bool = True) -> str:
    """`markdown`, what a line shows, with the placeholder of the note
    given on row `row` at its end

    :param math: whether it's an equation, whose mark goes at the end of
        its last line (before its number, if that's also its first line and
        :func:`labels.tag` adds one after this), or else text
    """
    placeholder = f"\x02{row}\x02"
    end = markdown.rfind("\n\\end{") if math or _ENDS_WITH_MATH_RE.search(markdown) else -1
    if end >= 0:
        return markdown[:end].rstrip() + f" {placeholder}" + markdown[end:]
    return markdown.rstrip() + placeholder


def unmarked(markdown: str) -> str:
    """`markdown` without its placeholders: a line shown a second time, in
    the solver's report, has its note where it was first"""
    return re.sub(f" ?{_PLACEHOLDER_RE.pattern}", "", markdown)


def _definitions(text):
    """`text` without the notes it defines (``[^name]: the note``), and
    those notes, ``[(name, note), ...]``"""
    if "[^" not in text:
        return text, []
    literal = [match.span() for match in _LITERAL_RE.finditer(text)]
    found = []

    def take(match):
        if any(start <= match.start() < end for start, end in literal):
            return match.group(0)
        found.append((match["name"], " ".join(match["text"].split())))
        return "\x03"

    rest = _DEFINITION_RE.sub(take, text)
    # one blank line where the notes were
    return re.sub("\n*(?:\x03\n*)+", "\n\n", rest).lstrip("\n"), found


def without_notes(text: str) -> str:
    """`text` with no footnotes, neither marks nor notes, for a place that
    has no list of them (a rubric)"""
    rest, found = _definitions(text)
    if not found:
        return text
    names = {name for name, _ in found}
    return _SCAN_RE.sub(lambda m: "" if m["name"] in names else m.group(0), rest).strip()


def write(text: str, given: dict[int, str], marks: str = "symbols") -> tuple[str, list[str]]:
    """A cell's output with its notes: each placeholder and each
    ``[^name]`` a mark, and the notes listed at the end

    :param text: the output's Markdown
    :param given: the notes given by markers, by their row
    :param marks: the kind of marks (:func:`mark`)
    :returns: the Markdown, and what's wrong with the ``[^name]`` notes,
        such as one nothing refers to, which isn't shown
    """
    if "\x02" not in text and "[^" not in text:
        return text, []
    problems, named = [], {}
    text, found = _definitions(text)
    for name, note in found:
        if name in named:
            problems.append(f"the note `[^{name}]` is written twice, so the first is used")
        elif not note:
            problems.append(f"the note `[^{name}]:` has no text")
        named.setdefault(name, note)
    numbers, listed = {}, []

    def number(key, note):
        if key not in numbers:
            listed.append(note)
            numbers[key] = len(listed)
        return numbers[key]

    def math(block):
        lines = block.split("\n")
        for i, line in enumerate(lines):
            its = []

            def put(match):
                row = int(match[1])
                its.append(number(row, given[row]))
                return f"\\,{{}}^{{{mark(its[-1], marks)[1]}}}"

            line = _PLACEHOLDER_RE.sub(put, line)
            lines[i] = line + "".join(f" {MARK_COMMENT}{{{n}}}" for n in its)
        return "\n".join(lines)

    def replace(match):
        if match["code"] is not None:
            return match.group(0)
        if match["math"] is not None:
            return math(match.group(0)) if "\x02" in match.group(0) else match.group(0)
        if match["row"] is not None:
            n = number(int(match["row"]), given[int(match["row"])])
        else:
            name = match["name"]
            if not named.get(name):
                return match.group(0)
            n = number(name, named[name])
        return f'<sup data-kilojoule-note="{n}">{mark(n, marks)[0]}</sup>'

    text = _SCAN_RE.sub(replace, text)
    problems += [f"nothing in the cell's text refers to the note `[^{name}]`, so it isn't shown"
                 for name, note in named.items() if note and name not in numbers]
    if not listed:
        return text, problems
    notes = "<br>\n".join(
        f'<small data-kilojoule-note="{n}"><sup>{mark(n, marks)[0]}</sup> {note}</small>'
        for n, note in enumerate(listed, 1)
    )
    return f'{text.rstrip()}\n\n<hr data-kilojoule-notes width="25%" align="left">\n\n{notes}\n\n', problems
