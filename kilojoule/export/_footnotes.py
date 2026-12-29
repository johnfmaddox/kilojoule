"""Footnotes in the web page :func:`kilojoule.export.export_html` writes

nbconvert's HTML exporter has no footnotes: it shows ``[^name]`` as it's
written, and takes a note of one word for a link's address. Here each cell's
marks and notes are written out as a ``%%kilojoule`` cell's are
(:mod:`kilojoule._showcalc.notes`): the marks in the text, and the notes
listed at the end of the cell, whichever Markdown cell they're written in.
The PDF export has pandoc's footnotes instead
(:func:`kilojoule.export._pdf.share_footnotes`).
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .._showcalc.notes import mark
from ._pdf import _NOTE_MARK_RE, markdown_pieces, nearest_note, written_notes

RULE = '<hr width="25%" align="left">'
# a note that isn't a line of text: it has more than one paragraph, or a list, a table, code or an equation
_LONG_RE = re.compile(r"\n[ \t]*\n|^[ \t]*(?:[-*+>#]\s|\d+[.)]\s|\||```|~~~|\$\$|\\begin\{)", re.M)
_LISTED_RE = re.compile(r'<small data-kilojoule-note="(\d+)">')


def _small(before: str, note: str) -> tuple[str, bool]:
    """A note as Markdown, after its mark, and whether it's a line of text"""
    found = _LONG_RE.search(note)
    if not found:
        return f"<small>{before}{note}</small>", True
    return f"<small>\n\n{before}" + ("\n\n" if found.start() == 0 else "") + f"{note}\n\n</small>", False


def with_marks(text: str, note: Callable[[str], str | None], marks: str = "symbols") -> str:
    """`text`, a cell's Markdown, with its footnotes' marks written out and
    the notes listed at its end. A note with no mark in it is left out, and
    a mark with no note is left as it's written

    :param note: gives the note of a name that has none in `text`
    :param marks: the kind of marks
        (:func:`kilojoule._showcalc.notes.mark`)
    """
    if "[^" not in text:
        return text
    pieces = markdown_pieces(text)
    own = {name: written for kind, name, written in pieces if kind == "note"}
    # a %%kilojoule cell's output can have some listed already
    before = max((int(n) for n in _LISTED_RE.findall(text)), default=0)
    listed: dict[str, str] = {}

    def put(match):
        name = match.group("name")
        found = name and (own.get(name) or note(name))
        if not found:
            return match.group(0)
        listed.setdefault(name, found)
        return f"<sup>{mark(before + 1 + list(listed).index(name), marks)[0]}</sup>"

    shown = "\n".join(_NOTE_MARK_RE.sub(put, part) if kind == "text" else part
                      for kind, _, part in pieces if kind != "note").rstrip()
    if not listed:
        return shown if own else text
    line = before > 0  # whether a line of text is just above, in the list
    if not before:
        shown += f"\n\n{RULE}"
    for n, written in enumerate(listed.values(), before + 1):
        small, short = _small(f"<sup>{mark(n, marks)[0]}</sup> ", written)
        shown += ("<br>\n" if line and short else "\n\n") + small
        line = short
    return shown.lstrip("\n") + "\n"


def write_footnotes(nb: dict[str, Any], marks: str = "symbols") -> int:
    """Write out the footnotes of `nb`'s Markdown cells, and those in the
    Markdown its cells show (mutates `nb` in place). A cell that held only
    notes is taken out

    :returns: number of cells and outputs changed
    """
    written = written_notes(nb)
    count, empty = 0, []

    def change(src, cell):
        nonlocal count
        text = "".join(src)
        new = with_marks(text, lambda name: (nearest_note(written, cell, name) or (0, None))[1], marks)
        if new == text:
            return src
        count += 1
        return new.splitlines(keepends=True) if isinstance(src, list) else new

    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "markdown":
            cell["source"] = change(cell.get("source", ""), i)
            if written[i] and not "".join(cell["source"]).strip():
                empty.append(i)
        for out in cell.get("outputs", []) or []:
            data = out.get("data") or {}
            if data.get("text/markdown") is not None:
                data["text/markdown"] = change(data["text/markdown"], i)
    for i in reversed(empty):
        del nb["cells"][i]
    return count
