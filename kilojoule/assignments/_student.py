"""The student version of a solution notebook (roadmap feature 20, step 1)

Everything is removed unless it's part of the problem statement or marked
to be kept (D82):

* **The problem statement**, kept without a mark and locked: the cell with
  the notebook's first heading (the title), the Markdown cells of a
  "Given" or "Find" section (to the next heading at its level or above),
  and a Markdown cell that starts with a part heading (``### (a) …``) or
  a "Question 1" / "Problem 1" heading.
* **A marked cell**: ``#[student]`` alone on a code cell's first line
  (after a ``%%`` magic line), or ``<!--[student]-->`` on a Markdown
  cell's first line.
* **A marked statement**: ``#[student]`` at the end of a statement (or a
  ``#=`` line), or on its own line above one, keeps that statement, with
  the comment lines directly above it.

``locked`` (``#[student locked]``) makes the kept cell read-only. Kept
cells lose their rubric markers, ``student`` markers and Markdown
comments; outputs are cleared.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import tokenize
import warnings as _warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
from urllib.parse import unquote

from ..rubric._markers import (
    EquationRef,
    Marker,
    _layout,
    _statement_spans,
    _target_below,
    equation_lines,
    neutralize_magics,
    parse_marker,
)

#: ``metadata.kilojoule.generated_by`` of a student version this module
#: wrote, which it may later replace
GENERATED_BY = "kilojoule.export_student"

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*$")
_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.S)
_PART_RE = re.compile(r"^\((?P<label>[A-Za-z0-9]{1,4})\)")
#: section headings whose Markdown cells are the problem statement
_SECTION_RE = re.compile(r"^[*_\s]*(given|find|problem statement)\b", re.I)
#: headings whose cell is the problem statement
_QUESTION_RE = re.compile(r"^[*_\s]*(question|problem)\s*\d", re.I)
_LOCK = {"editable": False, "deletable": False}
#: Markdown images and links, and HTML src/href attributes, for the files
#: a kept cell shows
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_SRC_RE = re.compile(r"""\b(?:src|href)\s*=\s*["']([^"']+)["']""", re.I)
#: calls in kept code that read the answer hashes
_CHECK_RE = re.compile(r"\bcheck_solutions?\s*\(")
_STORE_RE = re.compile(r"\bstore_solutions?\s*\(")
_HASH_FILE = ".solution_hashes"


@dataclass
class CellReport:
    """What happened to one cell of the solution

    :ivar index: its index in the solution notebook
    :ivar cell_type: ``"code"``, ``"markdown"`` or ``"raw"``
    :ivar first_line: its first non-blank line, shortened
    :ivar kept: why it's in the student version (``"title"``, ``"Given
        section"``, ``"part (a)"``, ``"marked"``, ``"statements on lines
        3, 7"``), or ``""`` if it was removed
    :ivar locked: whether it's read-only there
    """

    index: int
    cell_type: str
    first_line: str
    kept: str = ""
    locked: bool = False


@dataclass
class StudentExport:
    """The result of :func:`export_student`

    :ivar path: the student version
    :ivar source: the solution notebook it came from
    :ivar cells: a :class:`CellReport` for each cell of the solution
    :ivar files: files copied beside it (figures, the answer hashes)
    :ivar warnings: problems to look at, such as an answer left in a
        kept cell
    :ivar notebook: the student version's JSON, as a dict
    :ivar written: whether the file was written (``False`` for a dry run)
    """

    path: Path
    source: Path
    cells: List[CellReport]
    files: List[Path]
    warnings: List[str]
    notebook: dict = field(repr=False, default_factory=dict)
    written: bool = False

    @property
    def kept(self) -> List[CellReport]:
        return [c for c in self.cells if c.kept]

    def report(self) -> str:
        """The cells kept and removed, the files copied and the warnings,
        as plain text"""
        verb = "wrote" if self.written else "would write"
        out = [f"{self.source.name} -> {verb} {self.path} "
               f"({len(self.kept)} of {len(self.cells)} cells kept)"]
        for c in self.cells:
            mark = "keep" if c.kept else "    "
            why = f"  [{c.kept}{', locked' if c.locked else ''}]" if c.kept else ""
            out.append(f"  {mark} {c.index:3d} {c.cell_type:<8} {c.first_line}{why}")
        for f in self.files:
            out.append(f"  copied {f}")
        for w in self.warnings:
            out.append(f"  warning: {w}")
        return "\n".join(out)

    def __str__(self) -> str:
        return self.report()


class NbgraderMetadataError(ValueError):
    """The solution still marks its cells with nbgrader metadata, which
    the student export doesn't read (D83): convert it first with
    ``python -m kilojoule.migrate --write``"""


class EditedByHandError(FileExistsError):
    """The student version at the output path wasn't written by
    :func:`export_student`, or was edited after it was"""


# ------------------------------------------------------------------ helpers


def _source(cell) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _set_source(cell, text, like):
    """Store `text` as `cell`'s source, as a list of lines if `like` (the
    solution's source) was one"""
    cell["source"] = text.splitlines(keepends=True) if isinstance(like, list) else text


def _first_line(text) -> str:
    """A cell's first line that says what it is: not a ``%%`` magic or a
    marker line, shortened"""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    def is_marker(ln):
        m = re.fullmatch(r"#(.*)|<!--(.*?)-->", ln)
        return m is not None and parse_marker((m.group(1) or m.group(2) or "").strip()) is not None
    line = next((ln for ln in lines if not ln.startswith("%%") and not is_marker(ln)), lines[0] if lines else "")
    return line if len(line) <= 60 else line[:57] + "..."


def _markdown_visible(source):
    """``(lines, comments)``: a Markdown cell's lines outside code fences
    with HTML comments removed, and the comments' texts (each with the
    index of the visible line it was on, or of the line it started on)"""
    lines, comments, in_fence = [], [], False
    text = source
    # comments may span lines: take them out first, keeping line count
    out, pos = [], 0
    for m in _COMMENT_RE.finditer(text):
        out.append(text[pos:m.start()])
        row = text.count("\n", 0, m.start())
        comments.append((row, m.group(1)))
        out.append("\n" * m.group(0).count("\n"))
        pos = m.end()
    out.append(text[pos:])
    for line in "".join(out).split("\n"):
        if line.strip().startswith(("```", "~~~")):
            in_fence = not in_fence
            lines.append("")
            continue
        lines.append("" if in_fence else line)
    return lines, comments


def _headings(source):
    """``(row, level, text)`` for each Markdown heading in a cell, outside
    code fences, comments removed"""
    lines, _ = _markdown_visible(source)
    found = []
    for row, line in enumerate(lines):
        m = _HEADING_RE.match(line)
        if m:
            found.append((row, len(m.group(1)), m.group(2).strip().rstrip("#").strip()))
    return found


def _first_row(lines) -> Optional[int]:
    return next((i for i, line in enumerate(lines) if line.strip()), None)


def _markdown_keep_marker(source) -> Optional[Marker]:
    """The ``<!--[student]-->`` marker on a Markdown cell's first
    non-blank line, or ``None``"""
    raw = source.split("\n")
    row = _first_row(raw)
    if row is None:
        return None
    for crow, text in _markdown_visible(source)[1]:
        if crow == row:
            mk = parse_marker(text.strip())
            if mk is not None and mk.student:
                return mk
    return None


def _clean_markdown(source) -> str:
    """A kept Markdown cell without its HTML comments (outside code
    fences); a line left blank by removing one is dropped"""
    out, in_fence = [], False
    pieces = re.split(r"(<!--.*?-->)", source, flags=re.S)
    text = ""
    for piece in pieces:
        if piece.startswith("<!--") and piece.endswith("-->"):
            # inside a fence a comment is code: keep it
            if text.count("```") % 2 or text.count("~~~") % 2:
                text += piece
            else:
                text += "\0"  # where a comment was
            continue
        text += piece
    for line in text.split("\n"):
        if line.strip().startswith(("```", "~~~")):
            in_fence = not in_fence
        if "\0" in line and not in_fence:
            line = line.replace("\0", "")
            if not line.strip():
                continue
            line = line.rstrip()
        out.append(line)
    while out and not out[0].strip():
        out.pop(0)
    return "\n".join(out).replace("\0", "")


def _options_text(mk: Marker) -> str:
    """A marker's display options alone, written as a marker's tokens
    (``box show=sr``), or ``""``"""
    tokens = [flag for flag in ("hide", "box", "emph", "plot", "table") if getattr(mk, flag)]
    if mk.show:
        tokens.append(f"show={mk.show}")
    if mk.passes is not None:
        tokens.append(f"passes={mk.passes}")
    if mk.factors is not None:
        tokens.append(f"factors={'on' if mk.factors else 'off'}")
    if mk.label:
        tokens.append(mk.label)
    for key, value in mk.tex.items():
        quote = "'" if '"' in value else '"'
        tokens.append(f"tex.{key}={quote}{value}{quote}")
    return " ".join(tokens)


def _comments(source):
    """``(row, col, text, own_line)`` for each comment, by :mod:`tokenize`"""
    lines = source.split("\n")
    found = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                found.append((row, col, tok.string[1:], lines[row - 1][:col].strip() == ""))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        for i, line in enumerate(lines):
            if line.strip().startswith("#"):
                found.append((i + 1, line.index("#"), line.strip()[1:], True))
    return found


def _clean_code(body, where, warnings) -> str:
    """Kept code without rubric items and ``student`` markers; a marker
    that also sets display options keeps them (``#[3 box]`` -> ``#[box]``)"""
    lines = body.split("\n")
    drop = set()

    def replace(row, col, own_line, mk, original):
        if mk.kind is not None:
            warnings.append(f"{where}, line {row}: a rubric item (`#{original.strip()}`) on a kept line; "
                            "removed from the student version")
        options = _options_text(mk)
        line = lines[row - 1]
        if own_line:
            if options:
                lines[row - 1] = line[:col] + f"#[{options}]"
            else:
                drop.add(row)
        else:
            lines[row - 1] = line[:col].rstrip() + (f"  #[{options}]" if options else "")

    equation_markers = {}
    for eq in equation_lines(body):
        if eq.marker is not None and eq.marker_row is not None:
            equation_markers[eq.marker_row] = eq.marker
    for row, col, text, own_line in _comments(body):
        if text.startswith("=") and not text.startswith("=="):
            inner = equation_markers.get(row)
            if inner is None:
                continue
            mk = parse_marker(inner)
            if mk is None or (mk.kind is None and not mk.student):
                continue
            line = lines[row - 1]
            at = line.rfind("#" + inner)
            if at < 0:
                continue
            replace(row, at, False, mk, inner)
            continue
        mk = parse_marker(text)
        if mk is None or (mk.kind is None and not mk.student):
            continue
        replace(row, col, own_line, mk, text)
    return "\n".join(line for i, line in enumerate(lines, 1) if i not in drop)


def _code_keep(source, where, warnings):
    """``(text, reason, locked)`` for a code cell, as :func:`_keep_code`
    gives it, without the SyntaxWarnings parsing old code can give
    (``"\\d"`` in a string)"""
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", SyntaxWarning)
        return _keep_code(source, where, warnings)


def _keep_code(source, where, warnings):
    """``(text, reason, locked)`` for a code cell: what the student version
    gets of it (``None`` if nothing), why, and whether it's locked"""
    lines = source.split("\n")
    first = _first_row(lines)
    if first is None:
        return None, "", False
    magic = lines[first] if lines[first].lstrip().startswith("%%") else None
    start = first + 1 if magic is not None else 0
    body = "\n".join(lines[start:])
    nbody = neutralize_magics(body)
    comments = _comments(nbody)
    body_lines = nbody.split("\n")
    body_first = _first_row(body_lines)

    # the whole cell: a student marker alone on its first line
    for row, _, text, own_line in comments:
        if own_line and row - 1 == body_first:
            mk = parse_marker(text)
            if mk is not None and mk.student:
                head = [] if magic is None else [lines[first]]
                text_out = "\n".join(head + [_clean_code(body, where, warnings)])
                return text_out.strip("\n"), "marked", mk.locked
            break

    # statements
    tree, spans = _statement_spans(nbody)
    targets, layout_comments = _layout(nbody)
    keep_rows, locked, marker_rows = set(), False, set()
    student = [(row, own, parse_marker(text)) for row, text, own in layout_comments]
    student = [(row, own, mk) for row, own, mk in student if mk is not None and mk.student]
    if not student:
        return None, "", False
    if tree is None:
        warnings.append(f"{where}: has `#[student]` markers but isn't valid Python, so nothing in it is kept")
        return None, "", False
    marker_rows = {row for row, own, _ in student if own}

    def rows_of(key):
        if isinstance(key, int):
            return spans[key]
        for s, e, k in targets:
            if k == key:
                return s, e
        return None

    def block_at(row):
        for s, e in spans:
            if s <= row <= e:
                return s, e
        for s, e, k in targets:
            if isinstance(k, EquationRef) and s <= row <= e:
                return s, e
        return None

    for row, own, mk in student:
        block = None
        if own:
            inside = block_at(row)
            if inside is not None:
                block = inside  # a marker line inside a statement keeps the statement
            else:
                key = _target_below(targets, row, body_lines, marker_rows)
                block = rows_of(key) if key is not None else None
                if block is not None:
                    outer = block_at(block[0])
                    block = outer or block
        else:
            block = block_at(row)
        if block is None:
            warnings.append(f"{where}, line {row + start}: `#[student]` keeps no statement")
            continue
        locked = locked or mk.locked
        keep_rows.update(range(block[0], block[1] + 1))
    if not keep_rows:
        return None, "", False

    # plain comment lines directly above a kept statement go with it
    comment_rows = {row for row, _, text, own_line in comments if own_line}
    for s in sorted(r for r in keep_rows if r - 1 not in keep_rows):
        r = s - 1
        while r >= 1 and r in comment_rows and r not in marker_rows:
            keep_rows.add(r)
            r -= 1

    out, previous = [], None
    for r in sorted(keep_rows):
        if previous is not None and r > previous + 1:
            if any(not body_lines[g - 1].strip() for g in range(previous + 1, r)):
                out.append("")
        out.append(body.split("\n")[r - 1])
        previous = r
    kept = _clean_code("\n".join(out), where, warnings)
    head = [] if magic is None else [lines[first]]
    shown = sorted({row + start for row, _, _ in student})
    return "\n".join(head + [kept]).strip("\n"), "statements marked on line" + (
        "s " if len(shown) > 1 else " ") + ", ".join(map(str, shown)), locked


def _files_shown(text):
    """Relative paths of the files a Markdown cell shows or links to"""
    found = []
    for m in list(_LINK_RE.finditer(text)) + list(_SRC_RE.finditer(text)):
        target = unquote(m.group(1).split("#")[0].split("?")[0])
        if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith("/"):
            continue  # a URL, attachment:, data:, or an absolute path
        found.append(target)
    return found


def _content_hash(nb) -> str:
    """A fingerprint of a notebook's cells (types and sources), to tell
    whether a student version was edited after it was written"""
    cells = [[c.get("cell_type"), _source(c)] for c in nb.get("cells", [])]
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode("utf-8")).hexdigest()


def _check_existing(path: Path):
    """Raise :class:`EditedByHandError` unless `path` is a student version
    this module wrote and nobody has edited since"""
    try:
        nb = json.loads(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise EditedByHandError(f"{path} exists and isn't a notebook; pass overwrite=True to replace it") from None
    info = nb.get("metadata", {}).get("kilojoule", {})
    if info.get("generated_by") != GENERATED_BY:
        raise EditedByHandError(
            f"{path} exists and wasn't written by export_student() (a CoCalc copy?); "
            "pass overwrite=True (--overwrite) to replace it")
    if info.get("cells_sha256") != _content_hash(nb):
        raise EditedByHandError(
            f"{path} was edited after export_student() wrote it; pass overwrite=True (--overwrite) to replace it")


# ------------------------------------------------------------------- export


def statement_cells(cells) -> dict:
    """Which Markdown cells are the problem statement, kept without a mark

    :param cells: a notebook's cells
    :returns: cell index -> why (``"title"``, ``"Given section"``,
        ``"part (a)"``, ``"question heading"``)
    """
    found = {}
    title_seen, section = False, None  # section: (level, name) of the Given/Find heading we're in
    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "markdown":
            continue
        source = _source(cell)
        heads = _headings(source)
        lines, _ = _markdown_visible(source)
        first = _first_row(lines)
        reason = ""
        if heads and heads[0][0] == first:
            level, head = heads[0][1], heads[0][2]
            if not title_seen:
                reason = "title"
            elif _PART_RE.match(head):
                reason = f"part {_PART_RE.match(head).group(0)}"
            elif _SECTION_RE.match(head):
                reason = f"{_SECTION_RE.match(head).group(1).capitalize()} section"
            elif _QUESTION_RE.match(head):
                reason = "question heading"
            elif section is not None and level > section[0]:
                reason = f"{section[1]} section"
        elif section is not None and first is not None:
            reason = f"{section[1]} section"
        for _, level, head in heads:
            if not title_seen:
                title_seen = True
                continue
            if section is not None and level > section[0]:
                continue
            m = _SECTION_RE.match(head)
            section = (level, m.group(1).capitalize()) if m else None
        if reason:
            found[index] = reason
    return found


def student_notebook(nb: dict, name="notebook"):
    """The student version of a solution notebook's JSON

    :param nb: the solution, as a dict (not changed)
    :param name: what messages call it
    :returns: ``(student, reports, warnings, shown)``: the student
        version's JSON, a :class:`CellReport` per cell, warnings, and the
        relative paths of files kept cells show
    :raises NbgraderMetadataError: if a cell has nbgrader metadata
    """
    graded = [i for i, c in enumerate(nb.get("cells", [])) if "nbgrader" in c.get("metadata", {})]
    if graded:
        raise NbgraderMetadataError(
            f"{name}: {len(graded)} cell(s) have nbgrader metadata (first: cell {graded[0]}), which marks what "
            "to remove; kiloJoule marks what to keep. Convert it first: python -m kilojoule.migrate --write "
            f"\"{name}\"")
    warnings, reports, cells, shown = [], [], [], []
    statement = statement_cells(nb.get("cells", []))
    for index, cell in enumerate(nb.get("cells", [])):
        kind = cell.get("cell_type")
        source = _source(cell)
        where = f"cell {index}"
        report = CellReport(index, kind, _first_line(source))
        reports.append(report)
        text, locked = None, False
        if kind == "markdown":
            reason = statement.get(index, "")
            locked = bool(reason)
            mk = _markdown_keep_marker(source)
            if mk is not None and not reason:
                reason, locked = "marked", mk.locked
            if reason:
                text = _clean_markdown(source)
                shown += _files_shown(text)
        elif kind == "code":
            text, reason, locked = _code_keep(source, where, warnings)
            if text is not None:
                if _STORE_RE.search(text):
                    warnings.append(f"{where}: a kept cell calls store_solutions(), which writes the answers")
        else:  # raw
            reason = ""
            line = next((ln.strip() for ln in source.split("\n") if ln.strip()), "")
            m = re.fullmatch(r"<!--(.*?)-->", line)
            mk = parse_marker(m.group(1).strip()) if m else None
            if mk is not None and mk.student:
                reason, locked = "marked", mk.locked
                text = _clean_markdown(source)
        if text is None:
            continue
        report.kept, report.locked = reason, locked
        new = {"cell_type": kind}
        if "id" in cell:
            new["id"] = cell["id"]
        metadata = {k: v for k, v in cell.get("metadata", {}).items() if k == "tags"}
        if locked:
            metadata.update(_LOCK)
        new["metadata"] = metadata
        _set_source(new, text, cell.get("source", ""))
        if kind == "markdown" and cell.get("attachments"):
            used = {k: v for k, v in cell["attachments"].items() if f"attachment:{k}" in text}
            if used:
                new["attachments"] = used
        if kind == "code":
            new["execution_count"] = None
            new["outputs"] = []
        cells.append(dict(sorted(new.items())))  # in the order Jupyter writes them
    if "title" not in statement.values():
        warnings.append("the notebook has no heading, so it has no title cell")
    metadata = {k: v for k, v in nb.get("metadata", {}).items() if k in ("kernelspec", "language_info")}
    student = {"cells": cells, "metadata": metadata,
               "nbformat": nb.get("nbformat", 4), "nbformat_minor": nb.get("nbformat_minor", 5)}
    return student, reports, warnings, list(dict.fromkeys(shown))


def export_student(notebook=None, output=None, overwrite=False, include=(), write=True) -> StudentExport:
    """Write the student version of a solution notebook

    Reads the notebook as saved on disk, so save it first.

    :param notebook: the solution notebook (default: the notebook this
        runs in)
    :param output: where to write it: a ``.ipynb`` path, or a folder
        (default: a ``student`` folder beside the notebook)
    :param overwrite: replace a file at the output path that this
        function didn't write, or that was edited since
    :param include: more files to copy beside it, relative to the
        notebook's folder (data files the kept code reads)
    :param write: ``False`` for a dry run, which only reports
    :returns: a :class:`StudentExport`
    """
    if notebook is None:
        from ..export import get_notebook_path

        notebook = get_notebook_path()
    source = Path(notebook).resolve()
    raw = source.read_bytes().decode("utf-8")
    text = raw.replace("\r\n", "\n")
    nb = json.loads(text)
    student, reports, warnings, shown = student_notebook(nb, source.name)

    if output is None:
        path = source.parent / "student" / source.name
    else:
        path = Path(output)
        if path.suffix.lower() != ".ipynb":
            path = path / source.name
    path = path.resolve()
    if path == source:
        raise ValueError(f"the student version would replace the solution, {source}")

    # files kept cells show, and the answer hashes if kept code checks them
    wanted = list(shown)
    if any(_CHECK_RE.search(_source(c)) for c in student["cells"] if c["cell_type"] == "code"):
        if (source.parent / _HASH_FILE).exists():
            wanted.append(_HASH_FILE)
        else:
            warnings.append(f"kept code calls check_solutions() but there's no {_HASH_FILE} beside the "
                            "solution: run the solution first")
    wanted += [str(f) for f in include]
    copies = []
    for rel in dict.fromkeys(wanted):
        src = (source.parent / rel).resolve()
        dest = (path.parent / rel).resolve()
        if not src.is_file():
            warnings.append(f"`{rel}`, shown in a kept cell, isn't a file beside the solution")
            continue
        if src == dest:
            continue
        if not src.is_relative_to(source.parent):
            warnings.append(f"`{rel}` is outside the solution's folder, so it isn't copied")
            continue
        copies.append((src, dest))

    student["metadata"]["kilojoule"] = {
        "generated_by": GENERATED_BY,
        "generated_from": {
            "notebook": Path(source).name,
            "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        },
        "cells_sha256": _content_hash(student),
    }
    result = StudentExport(path, source, reports, [d for _, d in copies], warnings, student)
    if not write:
        return result
    if path.exists() and not overwrite:
        _check_existing(path)
    from ..migrate import _dumps, _style

    split, step, trailing = _style(text)
    out = _dumps(student, split, step=step) + trailing
    if "\r\n" in raw:
        out = out.replace("\n", "\r\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out.encode("utf-8"))
    for src, dest in copies:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    result.written = True
    return result
