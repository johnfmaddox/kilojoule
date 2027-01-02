"""The student version of a solution notebook

Everything is removed unless it's part of the problem statement or marked
to be kept:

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
cells lose their rubric markers, ``student`` and ``find`` markers and
Markdown comments; outputs are cleared.

**Scaffolds**: a statement marked ``find`` (``#[5 find]``,
``#[find]``) calculates one of its part's answers. Each part with answers
gets a ``%%kilojoule`` cell in place of its first removed code cell, with
a placeholder for each answer (``Wdot_T = ...   # [MW]``),
in the units of the value the solution saved when it ran.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import json
import re
import shutil
import tokenize
import ast
import warnings as _warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, NamedTuple, Optional, Sequence
from urllib.parse import quote, unquote

from .. import _magic
from ..walkthrough._marks import strip_code, strip_markdown
from .._markers import (
    EquationRef,
    Marker,
    _layout,
    _statement_spans,
    _target_below,
    equation_lines,
    found_assignments,
    flat_targets as _flat_targets,
    neutralize_magics,
    parse_marker,
    scan_code,
    scan_options,
    strip_given,
    uncertainty_text,
    written_show,
)
from ._layout import in_layout, student_path, worksheet_folder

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
#: the warning for kept code that checks answers with no hashes to copy: a
#: build that writes the hashes itself takes it back
NO_HASHES = (f"kept code calls check_solutions() but there's no {_HASH_FILE} beside the solution: "
             "run the solution first")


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
class Scaffold:
    """A ``%%kilojoule`` cell the student version gets for a part's answers

    :ivar part: the part's label (``"b"``), or ``None`` for answers before
        any part heading
    :ivar targets: the answers, as the solution writes them (``Wdot_T``,
        ``T[2]``)
    :ivar index: the solution cell it replaces, or follows
    :ivar replaces: whether it takes that cell's place (a removed code
        cell), rather than following it
    :ivar source: the cell's code
    :ivar units: each target's units as its unit comment gives them
        (``"MW"``, ``""`` dimensionless), or ``None`` if none were saved
    :ivar question: the question the part is in (1 for the first; a
        title or a ``Question N`` heading starts one)
    """

    part: Optional[str]
    targets: List[str]
    index: int
    replaces: bool
    source: str
    units: List[Optional[str]] = field(default_factory=list)
    question: int = 1

    def describe(self) -> str:
        where = f"in place of cell {self.index}" if self.replaces else f"after cell {self.index}"
        part = f"part ({self.part})" if self.part else "the answers before any part"
        return f"scaffold for {part} {where}: {', '.join(self.targets)}"


@dataclass
class CheckCell:
    """A generated cell that checks a part's answers against the hash file
    (``kj.check_solutions([...])``), locked

    :ivar part: the part's label, or ``None`` for answers before any part
    :ivar targets: every answer of the part, as the solution writes it
    :ivar index: the solution cell it follows (its scaffold's place, or
        the part's last kept code cell)
    :ivar after_scaffold: whether it follows the part's scaffold
    :ivar source: the cell's code
    """

    part: Optional[str]
    targets: List[str]
    index: int
    after_scaffold: bool
    source: str
    question: int = 1

    def describe(self) -> str:
        part = f"part ({self.part})" if self.part else "the answers before any part"
        where = "after its scaffold" if self.after_scaffold else f"after cell {self.index}"
        return f"check for {part} {where}: {', '.join(self.targets)}"


class StudentVersion(NamedTuple):
    """What :func:`student_notebook` makes of a solution"""

    notebook: dict
    """the student version's JSON"""
    cells: List[CellReport]
    """a :class:`CellReport` for each cell of the solution"""
    warnings: List[str]
    shown: List[str]
    """relative paths of the files kept cells show"""
    scaffolds: List[Scaffold]
    checks: List[CheckCell] = []
    """the check cells added (``checks="find"``)"""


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
    :ivar scaffolds: the cells added for the parts' answers
    :ivar checks: the cells added to check them (``checks="find"``)
    """

    path: Path
    source: Path
    cells: List[CellReport]
    files: List[Path]
    warnings: List[str]
    notebook: dict = field(repr=False, default_factory=dict)
    written: bool = False
    scaffolds: List[Scaffold] = field(default_factory=list)
    checks: List[CheckCell] = field(default_factory=list)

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
        for scaffold in self.scaffolds:
            out.append(f"  add  {scaffold.describe()}")
        for check in self.checks:
            out.append(f"  add  {check.describe()}")
        for f in self.files:
            out.append(f"  copied {f}")
        for w in self.warnings:
            out.append(f"  warning: {w}")
        return "\n".join(out)

    def __str__(self) -> str:
        return self.report()


class NbgraderMetadataError(ValueError):
    """The solution still marks its cells with nbgrader metadata, which
    the student export doesn't read: convert it first with
    ``kilojoule migrate --write``"""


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
    fences) or what's said in a walkthrough; a line left blank by removing one is dropped"""
    source = strip_markdown(source)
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
    tokens = [flag for flag in ("hide", "box", "emph", "plot", "table", "expand", "fit") if getattr(mk, flag)]
    if mk.show:
        tokens.append(f"show={written_show(mk.show, mk.details, mk.uncertainty)}")
    tokens += [f"{stage}={word}" for stage, word in mk.words.items() if stage != "uncertainty"]
    # one uncertainty=: where it's shown, how it's written and whether it's calculated
    words = [uncertainty_text(mk.words["uncertainty"])] if "uncertainty" in mk.words else []
    words += [word for word in (mk.uncertainty_form, mk.uncertainty_level) if word is not None]
    if words:
        tokens.append(f"uncertainty={','.join(words)}")
    if mk.passes is not None:
        tokens.append(f"passes={mk.passes}")
    if mk.factors is not None:
        tokens.append(f"factors={'on' if mk.factors else 'off'}")
    if mk.sigfigs is not None:
        tokens.append(f"sigfigs={mk.sigfigs}")
    if mk.correlations is not None:
        tokens.append(f"correlations={mk.correlations}")
    if mk.check_uncertainty is not None:
        tokens.append(f"check_uncertainty={mk.check_uncertainty}")
    if mk.digit_style is not None:
        tokens.append(f"digit_style={mk.digit_style}")
    if mk.solve is not None:
        tokens.append(f"solve={mk.solve}")
    if mk.label:
        tokens.append(mk.label)
    quoted = {f"tex.{key}": value for key, value in mk.tex.items()}
    if mk.note is not None:
        quoted["note"] = mk.note
    if mk.condition is not None:
        quoted["condition"] = mk.condition
    for key, value in quoted.items():
        quote = "'" if '"' in value else '"'
        tokens.append(f"{key}={quote}{value}{quote}")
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
    """Kept code (without a walkthrough's syntax: `strip_code`) without rubric items, ``student`` markers and
    ``vary=``; a marker that also sets display options keeps them (``#[3 box]`` -> ``#[box]``)"""
    return "\n".join(line for _, line in clean_rows(body, where, warnings))


def clean_rows(body: str, where: str = "", warnings: list[str] | None = None) -> list[tuple[int, str]]:
    """The lines `_clean_code` leaves, each with the row it was on, from 1"""
    warnings = [] if warnings is None else warnings
    lines = body.split("\n")
    drop = set()

    def replace(row, col, own_line, mk, original):
        if mk.kind is not None:
            warnings.append(f"{where}, line {row}: a rubric item (`#{original.strip()}`) on a kept line; "
                            "removed from the student version")
        if mk.find:
            warnings.append(f"{where}, line {row}: `find` on a kept line, so its answer is in the student "
                            "version")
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
            if mk is None or (mk.kind is None and not mk.student and not mk.find):
                continue
            line = lines[row - 1]
            at = line.rfind("#" + inner)
            if at < 0:
                continue
            replace(row, at, False, mk, inner)
            continue
        mk = parse_marker(text)
        if mk is None or (mk.kind is None and not mk.student and not mk.find and mk.vary is None):
            continue
        replace(row, col, own_line, mk, text)
    return [(i, line) for i, line in enumerate(lines, 1) if i not in drop]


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
    source = strip_code(source)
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


# ---------------------------------------------------------------- scaffolds


@dataclass
class _Answer:
    """A target of a statement marked ``find``"""

    cell: int
    target: str
    units: Optional[str]
    part: Optional[str]
    """the part an ``@c`` option files it under, or ``None``"""


def _body(source):
    """``(magic, body)``: a code cell's ``%%`` magic line (or ``None``)
    and the rest, with line magics turned into comments"""
    lines = source.split("\n")
    first = _first_row(lines)
    if first is not None and lines[first].lstrip().startswith("%%"):
        return lines[first], neutralize_magics("\n".join(lines[first + 1:]))
    return None, neutralize_magics(source)


def _saved_units(cell) -> dict:
    """target -> units, from the ``find`` data ``%%kilojoule`` saved in a code
    cell's outputs when the solution ran"""
    found = {}
    for output in cell.get("outputs", []):
        saved = output.get("metadata", {}).get("kilojoule", {})
        if isinstance(saved, dict):
            for item in saved.get("find", []):
                if isinstance(item, dict) and "target" in item:
                    found[item["target"]] = item.get("units")
    return found


def _answers(cells, warnings) -> List[_Answer]:
    """The answers statements marked ``find`` calculate, in order"""
    answers = []
    declared = _declared_units(cells)
    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source = _source(cell)
        if "find" not in source:
            continue
        _, body = _body(source)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", SyntaxWarning)
            options, _ = scan_options(body)
            marked = [i for i, o in options.items() if isinstance(i, int) and o.find]
            if not marked:
                continue
            tree, markers = scan_code(body)
        if tree is None:
            warnings.append(f"cell {index}: has `find` markers but isn't valid Python")
            continue
        parts = {cm.stmt: cm.marker.part for cm in markers if cm.stmt is not None and cm.marker.part}
        saved = _saved_units(cell)
        for i in sorted(marked):
            node = tree.body[i]
            targets = [t for a in found_assignments(node, options[i].find_rows) for t in _flat_targets(a)]
            if not targets:
                warnings.append(f"cell {index}, line {node.lineno}: `find` marks a statement that assigns nothing")
            for target in targets:
                text = ast.unparse(target)
                # as the Find section declares them, else as the solution ran
                units = declared.get(text, saved.get(text))
                if text not in saved and text not in declared:
                    warnings.append(f"cell {index}: no units saved for `{text}`, so its scaffold has none: "
                                    "run the solution in a %%kilojoule cell and save it")
                answers.append(_Answer(index, text, units, parts.get(i)))
    return answers


def _declared_units(cells) -> dict:
    """name -> units, from the ``name = Unknown('units')`` declarations in
    a notebook's code cells (its Find section's): an answer's units as
    students see them asked for, and its only units when ``%%kilojoule`` saved
    none (a plain code cell calculates it)"""
    declared = {}
    for cell in cells:
        if cell.get("cell_type") != "code" or "Unknown" not in _source(cell):
            continue
        _, body = _body(_source(cell))
        try:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(body)
        except SyntaxError:
            continue
        for node in tree.body:
            if (_declares_unknown(node) and isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                args = node.value.args
                if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
                    declared[node.targets[0].id] = args[0].value
    return declared


def _assigned(text) -> set:
    """The targets a code cell's top-level statements assign, as written,
    less those it declares ``Unknown(...)``: the Find section names an
    answer that way, and the student still calculates it"""
    _, body = _body(text)
    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(body)
    except SyntaxError:
        return set()
    return {ast.unparse(t) for node in tree.body if not _declares_unknown(node) for t in _flat_targets(node)}


def _declares_unknown(node) -> bool:
    """Whether statement `node` is ``x = Unknown(...)`` (or ``kj.Unknown``)"""
    value = getattr(node, "value", None)
    if not isinstance(node, (ast.Assign, ast.AnnAssign)) or not isinstance(value, ast.Call):
        return False
    func = value.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    return name == "Unknown"


def _scaffold_source(answers) -> str:
    """A scaffold's code: ``%%kilojoule`` and a placeholder for each
    answer, its unit comments lined up"""
    width = max(len(a.target) for a in answers) + len(" = ...")
    lines = [_magic.CELL]
    for a in answers:
        line = f"{a.target} = ..."
        lines.append(line if a.units is None else f"{line:<{width}}   # [{a.units}]")
    return "\n".join(lines)


def _scaffolds(cells, statement, produced, warnings) -> List[Scaffold]:
    """Where each part's scaffold goes, and what it holds

    A part runs from its heading to the next part or question heading.
    Its answers are those of its ``find`` statements, or filed under it
    by ``@c``; answers before any part heading are a group of their own,
    from the last statement cell before them. The scaffold takes the
    place of the group's first removed code cell, or follows its last
    kept cell. An answer that kept code already assigns gets none.

    :param statement: :func:`statement_cells`'s result
    :param produced: solution cell index -> its student cell, for the
        kept ones
    """
    answers = _answers(cells, warnings)
    if not answers:
        return []
    kept_targets = set()
    for index, new in produced.items():
        if new["cell_type"] == "code":
            kept_targets |= _assigned(_source(new))
    groups, headings = _group_answers(cells, statement, answers, warnings)
    found = []
    for (q, label), group in groups.items():
        group = [a for a in group if a.target not in kept_targets]
        if not group:
            continue
        start, end = _part_range(cells, statement, headings, label, group, q)
        removed = [i for i in range(start + 1, end) if cells[i].get("cell_type") == "code" and i not in produced]
        if removed:
            index, replaces = removed[0], True
        else:
            index, replaces = max([i for i in range(start, end) if i in produced], default=max(start, 0)), False
        found.append(Scaffold(label, [a.target for a in group], index, replaces, _scaffold_source(group),
                              [a.units for a in group], q))
    return sorted(found, key=lambda scaffold: scaffold.index)


def _part_range(cells, statement, headings, label, group, question):
    """``(start, end)``: the cells of a group's part, from its heading (or
    the last statement cell before its first answer) to the next part or
    question heading"""
    if label is not None:
        start = headings[(question, label)]
    else:
        first = min(a.cell for a in group)
        start = max([i for i in statement if i < first], default=-1)
    end = next((i for i in range(start + 1, len(cells))
                if statement.get(i, "").startswith("part ") or statement.get(i) in ("question heading", "title")),
               len(cells))
    return start, end


#: what a generated check cell says above its call
CHECK_COMMENT = "# Check your answers: each is compared with the solution's, to 3 significant figures"
_ALIAS_RE = re.compile(r"^\s*import\s+kilojoule(?:\s+as\s+(\w+))?\s*$", re.M)


def _check_source(targets, alias) -> str:
    """A check cell's code: ``kj.check_solutions([...])`` with the
    notebook's own name for kiloJoule, or an import of its own"""
    names = "[" + ", ".join(json.dumps(t) for t in targets) + "]"
    if alias:
        return f"{CHECK_COMMENT}\n{alias}.check_solutions({names})"
    return f"{CHECK_COMMENT}\nfrom kilojoule import check_solutions\ncheck_solutions({names})"


def _check_cells(cells, statement, produced, scaffolds, warnings) -> List[CheckCell]:
    """A check cell for each part with answers: after the part's
    scaffold, or else after its last kept code cell; none if kept code
    checks answers itself"""
    kept_code = [_source(new) for new in produced.values() if new["cell_type"] == "code"]
    if any(_CHECK_RE.search(text) for text in kept_code):
        warnings.append("kept code calls check_solutions(), so no check cells were added: "
                        "the build can write them (checks: find), and the hand-written ones can go")
        return []
    answers = _answers(cells, [])
    if not answers:
        return []
    alias = None
    for text in kept_code:
        m = _ALIAS_RE.search(text)
        if m:
            alias = m.group(1) or "kilojoule"
            break
    groups, headings = _group_answers(cells, statement, answers, [])
    by_part = {(s.question, s.part): s for s in scaffolds}
    found = []
    for (q, label), group in groups.items():
        targets = [a.target for a in group]
        scaffold = by_part.get((q, label))
        if scaffold is not None:
            found.append(CheckCell(label, targets, scaffold.index, True, _check_source(targets, alias), q))
            continue
        start, end = _part_range(cells, statement, headings, label, group, q)
        kept = [i for i in range(start, end) if i in produced and produced[i]["cell_type"] == "code"]
        if not kept:
            where = f"part ({label})" if label else "the answers before any part"
            warnings.append(f"{where}: no scaffold or kept code cell to put its check after, so it has none")
            continue
        found.append(CheckCell(label, targets, kept[-1], False, _check_source(targets, alias), q))
    return found


def _check_cell(check, like, ids) -> dict:
    """A check as a locked notebook cell"""
    cell = {"cell_type": "code", "execution_count": None, "metadata": dict(_LOCK), "outputs": []}
    if ids is not None:
        base = "check-" + (check.part or "answers")
        new, n = base, 2
        while new in ids:
            new, n = f"{base}-{n}", n + 1
        ids.add(new)
        cell["id"] = new
    _set_source(cell, check.source, like)
    return dict(sorted(cell.items()))


def answer_groups(cells: list[dict[str, Any]], warnings: list[str] | None = None) -> list:
    """Every ``find`` answer, grouped by question and part, kept code's
    included (the worksheet's answer lines)

    :returns: ``[(question, part label or None, [(target, units)])]``,
        in the notebook's order
    """
    warnings = [] if warnings is None else warnings
    answers = _answers(cells, warnings)
    groups, _ = _group_answers(cells, statement_cells(cells), answers, warnings)
    ordered = sorted(groups.items(), key=lambda item: min(a.cell for a in item[1]))
    return [(q, label, [(a.target, a.units) for a in group]) for (q, label), group in ordered]


def _group_answers(cells, statement, answers, warnings):
    """``(groups, headings)``: answers by ``(question, part)``, and each
    part heading's cell"""
    # each cell's question and part
    question, part, place = 0, None, []
    headings = {}  # (question, label) -> heading cell
    for index in range(len(cells)):
        reason = statement.get(index, "")
        if reason in ("question heading", "title"):
            question, part = question + 1, None
        elif reason.startswith("part "):
            part = _PART_RE.match(reason[5:]).group("label")
            headings.setdefault((question, part), index)
        place.append((question, part))
    groups = {}
    for a in answers:
        q, label = place[a.cell]
        if a.part is not None and a.part != label:
            if (q, a.part) in headings:
                label = a.part
            else:
                warnings.append(f"cell {a.cell}: `@{a.part}` files `{a.target}` under a part with no heading, "
                                "so it stays with " + (f"part ({label})" if label else "the cell's place"))
        group = groups.setdefault((q, label), [])
        if all(g.target != a.target for g in group):
            group.append(a)
    return groups, headings


def _add_copy_cell(cells, ids: bool) -> None:
    """Add the cell for a numbered exam's copy number (``Copy = 0``,
    checked by ``check_copy``) after the cell that sets ``Name``, else
    before the first code cell"""
    from ._copies import COPY_CELL

    if any(c.get("cell_type") == "code" and re.search(r"^\s*Copy\s*=", _source(c), re.M) for c in cells):
        return  # the notebook asks for it already
    names = [i for i, c in enumerate(cells)
             if c.get("cell_type") == "code" and re.search(r"^\s*Name\s*=", _source(c), re.M)]
    codes = [i for i, c in enumerate(cells) if c.get("cell_type") == "code"]
    at = names[0] + 1 if names else (codes[0] if codes else len(cells))
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": COPY_CELL.splitlines(keepends=True)}
    if ids:
        used = {c.get("id") for c in cells}
        new, n = "copy-number", 2
        while new in used:
            new, n = f"copy-number-{n}", n + 1
        cell["id"] = new
    cells.insert(at, dict(sorted(cell.items())))


def _scaffold_cell(scaffold, like, ids) -> dict:
    """A scaffold as a notebook cell, its source written as `like` (a
    solution cell's source) is, with an id if the notebook's cells have
    them (`ids`: those in use)"""
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": []}
    if ids is not None:
        base = "find-" + (scaffold.part or "answers")
        new, n = base, 2
        while new in ids:
            new, n = f"{base}-{n}", n + 1
        ids.add(new)
        cell["id"] = new
    _set_source(cell, scaffold.source, like)
    return dict(sorted(cell.items()))


_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                ".svg": "image/svg+xml"}


def _embed(cells, rel, src: Path) -> bool:
    """Embed image `src`, shown as `rel` in Markdown cells of `cells`, as
    each such cell's attachment (``attachment:name``), so a student
    version handed out alone still shows it; whether it was"""
    mime = _IMAGE_TYPES.get(src.suffix.lower())
    if mime is None:
        return False
    data = base64.b64encode(src.read_bytes()).decode("ascii")
    embedded = False
    for cell in cells:
        if cell.get("cell_type") != "markdown":
            continue
        text = _source(cell)
        spellings = [w for w in dict.fromkeys((rel, quote(rel))) if w in text]
        if not spellings:
            continue
        for written in spellings:
            text = text.replace(f"({written})", f"(attachment:{src.name})")
            text = re.sub(r'(src\s*=\s*["\'])' + re.escape(written) + r'(["\'])', rf"\1attachment:{src.name}\2", text)
        cell["source"] = text.splitlines(keepends=True) if isinstance(cell["source"], list) else text
        cell.setdefault("attachments", {})[src.name] = {mime: data}
        embedded = True
    return embedded


def _files_shown(text):
    """Relative paths of the files a Markdown cell shows or links to"""
    found = []
    for m in list(_LINK_RE.finditer(text)) + list(_SRC_RE.finditer(text)):
        target = unquote(m.group(1).split("#")[0].split("?")[0])
        if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith("/"):
            continue  # a URL, attachment:, data:, or an absolute path
        found.append(target)
    return found


def worksheet_metadata(map_path: Path, problem: str | None = None) -> dict:
    """What a student version carries of its worksheet's page map
    (``{}`` if there's no map at `map_path`)"""
    if not map_path.exists():
        return {}
    data = json.loads(map_path.read_text(encoding="utf-8"))
    return {"file": map_path.with_suffix(".pdf").name, "problem": problem, "key": data.get("key"),
            "pages": data.get("pages", [])}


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


def statement_cells(cells: list[dict[str, Any]]) -> dict:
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


def student_notebook(nb: dict, name: str = "notebook", checks: str | None = None) -> StudentVersion:
    """The student version of a solution notebook's JSON

    :param nb: the solution, as a dict (not changed)
    :param name: what messages call it
    :param checks: ``"find"`` adds a locked cell checking each part's
        answers against the hash file after its scaffold; ``None``
        or ``"none"``, none
    :returns: a :class:`StudentVersion`: the student version's JSON, a
        :class:`CellReport` per cell, warnings, the relative paths of
        files kept cells show, and the :class:`Scaffold` cells added
    :raises NbgraderMetadataError: if a cell has nbgrader metadata
    """
    graded = [i for i, c in enumerate(nb.get("cells", [])) if "nbgrader" in c.get("metadata", {})]
    if graded:
        raise NbgraderMetadataError(
            f"{name}: {len(graded)} cell(s) have nbgrader metadata (first: cell {graded[0]}), which marks what "
            "to remove; kiloJoule marks what to keep. Convert it first: kilojoule migrate --write "
            f"\"{name}\"")
    warnings, reports, produced, shown = [], [], {}, []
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
            mk = _markdown_keep_marker(strip_markdown(source))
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
                text = strip_given(_clean_markdown(source))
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
        produced[index] = dict(sorted(new.items()))  # in the order Jupyter writes them

    # a footnote in a cell that's left out goes with its mark
    from ..export._pdf import share_footnotes

    share_footnotes({"cells": [produced.get(i, {**cell, "outputs": []}) for i, cell in enumerate(nb.get("cells", []))]},
                    kept=produced)

    # scaffolds for the parts' answers, in place of a removed cell or
    # after a kept one
    solution_cells = nb.get("cells", [])
    scaffolds = _scaffolds(solution_cells, statement, produced, warnings)
    ids = {c["id"] for c in solution_cells if "id" in c} if any("id" in c for c in solution_cells) else None
    like = next((c.get("source", "") for c in solution_cells if c.get("cell_type") == "code"), "")
    check_cells = _check_cells(solution_cells, statement, produced, scaffolds, warnings) if checks == "find" else []
    with_scaffold = {(c.question, c.part): c for c in check_cells if c.after_scaffold}
    alone = {}
    for c in check_cells:
        if not c.after_scaffold:
            alone.setdefault(c.index, []).append(c)

    def scaffold_cells(s):
        out = [_scaffold_cell(s, like, ids)]
        check = with_scaffold.get((s.question, s.part))
        return out + ([_check_cell(check, like, ids)] if check is not None else [])

    before = {s.index: s for s in scaffolds if s.replaces}
    after = {}
    for s in scaffolds:
        if not s.replaces:
            after.setdefault(s.index, []).append(s)
    cells = []
    for index in range(len(solution_cells)):
        if index in before:
            cells += scaffold_cells(before[index])
        if index in produced:
            cells.append(produced[index])
        cells += [_check_cell(c, like, ids) for c in alone.get(index, [])]
        for s in after.get(index, []):
            cells += scaffold_cells(s)
    if "title" not in statement.values():
        warnings.append("the notebook has no heading, so it has no title cell")
    metadata = {k: v for k, v in nb.get("metadata", {}).items() if k in ("kernelspec", "language_info")}
    student = {"cells": cells, "metadata": metadata,
               "nbformat": nb.get("nbformat", 4), "nbformat_minor": nb.get("nbformat_minor", 5)}
    return StudentVersion(student, reports, warnings, list(dict.fromkeys(shown)), scaffolds, check_cells)


def export_student(notebook: str | Path | None = None, output: str | Path | None = None, overwrite: bool = False,
                   include: Sequence[str] = (), write: bool = True, worksheet: str | Path | dict | None = None,
                   checks: str | None = None) -> StudentExport:
    """Write the student version of a solution notebook

    Reads the notebook as saved on disk, so save it first.

    For a homework problem's solution::

        from kilojoule.assignments import export_student
        made = export_student("HW 3.2 Cooling a plate.ipynb")
        print(made.report())    # each cell kept or removed and why, and the cell added for each part's answers
        made.path               # the student version: student/HW 3.2 Cooling a plate.ipynb, beside the solution

    :param notebook: the solution notebook (default: the notebook this runs
        in)
    :param output: where to write it: a ``.ipynb`` path, or a folder (default:
        ``Student/<name>.ipynb`` for a source in a problem folder's layout,
        else a ``student`` folder beside the notebook)
    :param overwrite: replace a file at the output path that this function
        didn't write, or that was edited since
    :param include: more files to copy beside it, relative to the notebook's
        folder (data files the kept code reads)
    :param write: ``False`` for a dry run, which only reports
    :param worksheet: the page map the student version carries, for placing
        hand work (``{"file", "problem", "key", "pages"}``; default: the one
        in ``<name>-Worksheet.json`` beside the solution, if there is one)
    :param checks: ``"find"`` adds a locked cell after each part's scaffold
        that checks its answers against ``.solution_hashes``
        (``kj.check_solutions``), as a build does unless its checks are
        ``none``; ``None`` (the default) or ``"none"``, none
    :returns: a :class:`StudentExport`
    """
    if notebook is None:
        from ..export import get_notebook_path

        notebook = get_notebook_path()
    source = Path(notebook).resolve()
    raw = source.read_bytes().decode("utf-8")
    text = raw.replace("\r\n", "\n")
    nb = json.loads(text)
    student, reports, warnings, shown, scaffolds, check_cells = student_notebook(nb, source.name, checks=checks)

    if output is None:
        # a problem folder's layout: <name>.ipynb -> Student/<name>.ipynb
        path = student_path(source) if in_layout(source) else source.parent / "student" / source.name
    else:
        path = Path(output)
        if path.suffix.lower() != ".ipynb":
            path = path / source.name
    path = path.resolve()
    if path == source:
        raise ValueError(f"the student version would replace the solution, {source}")

    # files kept cells show or name, and the answer hashes if kept code checks them
    from ._solution import needed_files

    layout = in_layout(source)
    wanted = list(shown) + needed_files(student, source.parent)
    if any(_CHECK_RE.search(_source(c)) for c in student["cells"] if c["cell_type"] == "code") and not layout:
        # (in the layout, build writes Student/.solution_hashes from the answers)
        if (source.parent / _HASH_FILE).exists():
            wanted.append(_HASH_FILE)
        else:
            warnings.append(NO_HASHES)
    wanted += [str(f) for f in include]
    if worksheet is None:
        worksheet = worksheet_metadata(worksheet_folder(source) / f"{source.stem}-Worksheet.json")
    # the worksheet students print, where its export put it
    sheet = None
    if worksheet:
        for folder in (worksheet_folder(source), source.parent):
            if (folder / worksheet["file"]).is_file():
                sheet = (folder / worksheet["file"]).resolve()
                break
    copies = []
    if sheet is not None and sheet != (path.parent / worksheet["file"]).resolve():
        copies.append((sheet, (path.parent / worksheet["file"]).resolve()))
    for rel in dict.fromkeys(wanted):
        src = (source.parent / rel).resolve()
        dest = (path.parent / rel).resolve()
        if not src.is_file():
            warnings.append(f"`{rel}`, shown in a kept cell, isn't a file beside the solution")
            continue
        if src == dest:
            continue
        if not src.is_relative_to(source.parent):
            if _embed(student["cells"], rel, src):
                continue  # an image the student version carries in its cells
            warnings.append(f"`{rel}` is outside the solution's folder, so it isn't copied")
            continue
        copies.append((src, dest))

    if path.parent != source.parent:
        # links written from the solution's folder, made to work from the student version's
        from ._markdown import relink

        kept = {Path(os.path.relpath(dest, path.parent)).as_posix() for _, dest in copies}
        for cell in student["cells"]:
            if cell["cell_type"] == "markdown":
                markdown = _source(cell)
                new = relink(markdown, source.parent, path.parent, keep=kept)
                if new != markdown:
                    _set_source(cell, new, cell["source"])
    if worksheet and worksheet.get("numbered"):
        _add_copy_cell(student["cells"], "id" in (student["cells"][0] if student["cells"] else {}))
    student["metadata"]["kilojoule"] = {
        "generated_by": GENERATED_BY,
        "generated_from": {
            "notebook": Path(source).name,
            "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        },
        "cells_sha256": _content_hash(student),
    }
    if worksheet:
        student["metadata"]["kilojoule"]["worksheet"] = worksheet
    result = StudentExport(path, source, reports, [d for _, d in copies], warnings, student, scaffolds=scaffolds,
                           checks=check_cells)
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
