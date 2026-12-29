"""The solution handed out

``build`` writes ``Solution/<name>-Solution.ipynb`` from a problem's
source: the same cells with their outputs, less what's only for grading.

- **Markers** come out of code: rubric items, ``find`` and ``student``
  (a marker that also sets display options keeps them, ``#[3 box]`` ->
  ``#[box]``), rubric-only lines such as ``#[+] Accept 600-605 K``, and a
  walkthrough's, with the text that is its script.
- **Markdown comments** come out of Markdown cells, which is where hidden
  points and grader notes are; marker comments come out of raw cells.
- **Instructor's cells** go: code that writes the answers or the
  rubric, or builds (``store_solutions()``, ``export_rubric()``,
  ``export_student()``, ...).
- **Outputs** keep what they show, less the rubric's record in their
  metadata.

The files the notebook needs go beside it, in their places: those its
Markdown shows, those its raw LaTeX includes and those its code names
(``"Tables/air.csv"``).
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List

from ..rubric._markers import parse_marker, strip_given
from ..walkthrough._marks import strip_code
from ._layout import GENERATED_FOLDERS
from ._student import _clean_code, _clean_markdown, _files_shown, _first_row, _source

GENERATED_BY = "kilojoule.assignments.solution"
#: code that only the instructor runs
_TOOL_RE = re.compile(r"\b(store_solutions?|export_rubric|write_rubric|export_student|export_worksheet|"
                      r"build_problem|build_assignment|write_answers)\s*\(")
#: a file a raw LaTeX cell includes
_TEX_RE = re.compile(r"\\(?:includegraphics|includepdf|input|include)\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")
#: a string in code that may name a file
_LITERAL_RE = re.compile(r"""(?<![A-Za-z0-9_])[rRbBuU]?(["'])([^"'\n]{1,200})\1""")


@dataclass
class SolutionExport:
    """What :func:`export_solution` wrote

    :ivar path: the solution handed out
    :ivar files: the files copied beside it
    :ivar removed: how many cells were left out (instructor's, or
        nothing but markers)
    :ivar warnings: anything to check
    """

    path: Path
    files: List[Path] = field(default_factory=list)
    removed: int = 0
    warnings: List[str] = field(default_factory=list)


def _set(cell, text):
    cell["source"] = text.splitlines(keepends=True) if isinstance(cell.get("source"), list) else text


def _clean_raw(text: str) -> str:
    """A raw cell without its marker comments (``<!--[student]-->``,
    ``%[given D]``)"""
    def drop(m):
        return "" if parse_marker(m.group(1).strip()) is not None else m.group(0)

    out = []
    for line in strip_given(text).split("\n"):
        new = re.sub(r"<!--(.*?)-->", drop, line)
        if new != line and not new.strip():
            continue  # a line that was only a marker
        out.append(new)
    return "\n".join(out)


def _clean_cell_code(source: str) -> str:
    """A code cell's source without its markers"""
    source = strip_code(source)
    lines = source.split("\n")
    first = _first_row(lines)
    if first is None:
        return source
    if lines[first].lstrip().startswith("%%"):
        head, body = "\n".join(lines[: first + 1]), "\n".join(lines[first + 1:])
        return (head + "\n" + _clean_code(body, "", [])).rstrip("\n") if body.strip() else head
    return _clean_code(source, "", []).strip("\n")


def solution_notebook(nb: dict) -> tuple[dict[str, Any], int]:
    """The solution handed out, from a source notebook's JSON

    :returns: ``(notebook, removed)``: its JSON, and how many cells were
        left out
    """
    cells, removed = [], 0
    for cell in nb.get("cells", []):
        kind = cell.get("cell_type")
        text = _source(cell)
        new = json.loads(json.dumps(cell))
        if kind == "markdown":
            cleaned = _clean_markdown(text)
        elif kind == "raw":
            cleaned = _clean_raw(text)
        elif kind == "code":
            if _TOOL_RE.search(text):
                removed += 1
                continue
            cleaned = _clean_cell_code(text)
            for out in new.get("outputs", []):
                saved = (out.get("metadata") or {}).get("kilojoule")
                if isinstance(saved, dict):
                    saved.pop("rubric", None)
                    if not saved:
                        out["metadata"].pop("kilojoule")
        else:
            cleaned = text
        if text.strip() and not cleaned.strip() and (not new.get("outputs") or kind == "code"):
            removed += 1  # nothing but markers, grader notes or what's said in a walkthrough
            continue
        if cleaned != text:
            _set(new, cleaned)
        cells.append(new)
    metadata = {k: v for k, v in nb.get("metadata", {}).items() if k != "kilojoule"}
    out = {"cells": cells, "metadata": metadata, "nbformat": nb.get("nbformat", 4),
           "nbformat_minor": nb.get("nbformat_minor", 5)}
    return out, removed


def needed_files(nb: dict, folder: Path) -> List[str]:
    """The files a notebook in `folder` needs, relative to it: those its
    Markdown shows, its raw LaTeX includes and its code names, that are
    files in `folder` outside the folders ``build`` writes"""
    folder = Path(folder).resolve()
    names = []
    for cell in nb.get("cells", []):
        text = _source(cell)
        kind = cell.get("cell_type")
        if kind == "markdown":
            names += _files_shown(text)
        elif kind == "raw":
            names += _TEX_RE.findall(text)
        elif kind == "code":
            names += [m.group(2) for m in _LITERAL_RE.finditer(text)]
    found = []
    generated = {f.lower() for f in GENERATED_FOLDERS}
    for name in names:
        if not name or name.strip() != name or name.startswith(("/", "\\")) or ":" in name:
            continue
        try:
            path = (folder / name).resolve()
        except (OSError, ValueError):
            continue
        if not path.is_file() or not path.is_relative_to(folder):
            continue
        rel = path.relative_to(folder)
        if rel.parts[0].lower() in generated or rel.suffix.lower() == ".ipynb":
            continue
        found.append(rel.as_posix())
    return list(dict.fromkeys(found))


def export_solution(notebook: str | Path, output: str | Path) -> SolutionExport:
    """Write the solution handed out (see the module's description)

    :param notebook: the source notebook
    :param output: the handed-out notebook's path
        (``Solution/<name>-Solution.ipynb``)
    :returns: a :class:`SolutionExport`
    """
    from ..migrate import _dumps, _style

    source = Path(notebook).resolve()
    path = Path(output).resolve()
    raw = source.read_bytes().decode("utf-8")
    text = raw.replace("\r\n", "\n")
    nb = json.loads(text)
    solution, removed = solution_notebook(nb)
    needed = needed_files(solution, source.parent)
    if path.parent != source.parent:
        # links written from the source's folder, made to work from Solution/
        from ._markdown import relink

        for cell in solution["cells"]:
            if cell.get("cell_type") == "markdown":
                markdown = _source(cell)
                new = relink(markdown, source.parent, path.parent, keep=needed)
                if new != markdown:
                    _set(cell, new)
    solution["metadata"]["kilojoule"] = {"generated_by": GENERATED_BY, "generated_from": {"notebook": source.name}}
    split, step, trailing = _style(text)
    out = _dumps(solution, split, step=step) + trailing
    if "\r\n" in raw:
        out = out.replace("\n", "\r\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out.encode("utf-8"))
    result = SolutionExport(path, removed=removed)
    for rel in needed:
        dest = path.parent / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source.parent / rel, dest)
        result.files.append(dest)
    return result
