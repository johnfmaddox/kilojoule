"""Moving a solution notebook into a problem folder's layout (roadmap
feature 21)

::

    python -m kilojoule.assignments layout "Ex7.3-Tube Bank/Jupyter/Ex7.3 Tube Bank.ipynb"

The problem's folder is the notebook's (its parent's, when the notebook
is in a ``Jupyter`` folder). Everything in it moves into ``Solution/``:
the notebook, renamed ``<name>-Solution.ipynb``, the files beside it, and
the folder's other files and folders (figures, a LaTeX handout), keeping
their places relative to the folder. What was generated from the
notebook (its ``student`` folder, worksheet, rubric and exports) is
removed, to be made again by ``build``. Links in the notebook's Markdown
and the files its raw LaTeX cells include are rewritten to where the
files went; a code cell that names a moved file is only reported.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote, unquote

from ._layout import SOLUTION_FOLDER, SOLUTION_SUFFIX, layout_name
from ._student import _LINK_RE, _SRC_RE, _source

#: folders a notebook sits in that aren't the problem's own
_NOTEBOOK_FOLDERS = {"Jupyter"}
#: never moved
_SKIP = {".ipynb_checkpoints", "__pycache__", ".DS_Store", "Thumbs.db"}
#: a file a raw LaTeX cell includes (a worksheet's hand layout)
_TEX_RE = re.compile(r"\\(?:includegraphics|includepdf|input|include)\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")


@dataclass
class Relayout:
    """What :func:`move_into_layout` did (or would do)

    :ivar folder: the problem's folder
    :ivar solution: where the solution notebook went
    :ivar moves: ``(from, to)`` for each file moved
    :ivar removed: what was generated from the notebook, removed
    :ivar links: how many Markdown links were rewritten
    :ivar warnings: anything to check by hand
    :ivar written: whether anything was changed (``False`` for a dry run)
    """

    folder: Path
    solution: Path
    moves: List[tuple] = field(default_factory=list)
    removed: List[Path] = field(default_factory=list)
    links: int = 0
    warnings: List[str] = field(default_factory=list)
    written: bool = False

    def report(self) -> str:
        rel = lambda p: Path(p).relative_to(self.folder).as_posix()  # noqa: E731
        verb = "Moved" if self.written else "Would move"
        lines = [f"{verb} {self.folder.name} into the problem layout: {rel(self.solution)}"]
        lines += [f"  {rel(a)} -> {rel(b)}" for a, b in self.moves]
        lines += [f"  removed (generated): {rel(p)}" for p in self.removed]
        if self.links:
            lines.append(f"  {self.links} link(s) in the notebook rewritten")
        if self.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.warnings]
        if self.written:
            try:
                shown = os.path.relpath(self.folder)
            except ValueError:  # another drive
                shown = str(self.folder)
            lines.append(f"Next: python -m kilojoule.assignments build \"{shown}\"")
        return "\n".join(lines)


def _generated(notebook: Path) -> List[Path]:
    """What kiloJoule made from `notebook`, beside it"""
    stem = notebook.stem
    names = [f"{stem}-Worksheet.tex", f"{stem}-Worksheet.pdf", f"{stem}-Worksheet.json", f"{stem}.html",
             f"{stem}.pdf", f"{stem}-Rubric.md", f"{stem}-Rubric.pdf"]
    found = [notebook.with_name(n) for n in names if notebook.with_name(n).exists()]
    files_dir = notebook.with_name(f"{stem}-Worksheet-files")
    student = notebook.with_name("student")
    return found + [p for p in (files_dir, student) if p.is_dir()]


def _rewrite(text: str, moved: Dict[Path, Path], old_dir: Path, new_dir: Path, patterns=(_LINK_RE, _SRC_RE)):
    """`text` with each relative link to a moved file (or any file, now
    seen from `new_dir`) rewritten; and how many were"""
    count = 0

    def fix(m):
        nonlocal count
        target = m.group(1)
        plain = unquote(target.split("#")[0].split("?")[0])
        if not plain or re.match(r"^[a-z][a-z0-9+.-]*:", plain, re.I) or plain.startswith(("/", "#")):
            return m.group(0)
        old = (old_dir / plain).resolve()
        new = moved.get(old, old)
        rel = Path(os.path.relpath(new, new_dir)).as_posix()
        if rel == plain:
            return m.group(0)
        written = quote(rel) if "%" in target else rel
        count += 1
        start, end = m.span(1)
        whole = m.group(0)
        offset = m.start(0)
        return whole[: start - offset] + written + whole[end - offset:]

    for pattern in patterns:
        text = pattern.sub(fix, text)
    return text, count


def move_into_layout(notebook, folder=None, name=None, write=True) -> Relayout:
    """Move a solution notebook, and its problem's folder, into the
    layout (see the module's description)

    :param notebook: the solution notebook
    :param folder: the problem's folder (default: the notebook's, or its
        parent's when the notebook is in a ``Jupyter`` folder)
    :param name: the problem's name (default: the notebook's)
    :param write: ``False`` for a dry run, which only reports
    :returns: a :class:`Relayout`
    :raises ValueError: if it's already in the layout, the folder holds
        other notebooks, or a ``Solution`` folder is there already
    """
    source = Path(notebook).resolve()
    if layout_name(source) is not None:
        raise ValueError(f"{source.name} is already in the layout")
    if folder is None:
        folder = source.parent.parent if source.parent.name in _NOTEBOOK_FOLDERS else source.parent
    folder = Path(folder).resolve()
    if not source.is_relative_to(folder):
        raise ValueError(f"{source} isn't in {folder}")
    name = name or source.stem
    target_dir = folder / SOLUTION_FOLDER
    if target_dir.exists():
        raise ValueError(f"{folder} already has a {SOLUTION_FOLDER} folder")
    generated = _generated(source)
    skipped = set(generated)

    def is_skipped(path: Path) -> bool:
        return (any(part in _SKIP for part in path.relative_to(folder).parts)
                or any(path == g or path.is_relative_to(g) for g in skipped))

    others = [p for p in folder.rglob("*.ipynb") if p != source and not is_skipped(p)]
    if others:
        raise ValueError(f"{folder} holds other notebooks too ({', '.join(p.name for p in others[:3])}): give "
                         "this problem a folder of its own and pass it as folder=")

    moved: Dict[Path, Path] = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or is_skipped(path):
            continue
        if path == source:
            dest = target_dir / f"{name}{SOLUTION_SUFFIX}.ipynb"
        elif path.is_relative_to(source.parent) and source.parent != folder:
            dest = target_dir / path.relative_to(source.parent)  # beside the notebook: stays beside it
        else:
            dest = target_dir / path.relative_to(folder)
        if dest in moved.values():
            raise ValueError(f"two files would both go to {dest.relative_to(folder)}: move one first")
        moved[path] = dest
    solution = moved[source]
    result = Relayout(folder, solution, sorted(moved.items()), sorted(generated))

    raw = source.read_bytes().decode("utf-8")
    nb = json.loads(raw)
    moved_names = {p.name for p in moved}
    for i, cell in enumerate(nb.get("cells", [])):
        text = _source(cell)
        if cell.get("cell_type") in ("markdown", "raw"):
            patterns = (_LINK_RE, _SRC_RE) if cell["cell_type"] == "markdown" else (_TEX_RE,)
            new, count = _rewrite(text, moved, source.parent, solution.parent, patterns)
            if count:
                result.links += count
                lines = new.splitlines(keepends=True)
                cell["source"] = lines if isinstance(cell.get("source"), list) else new
        elif cell.get("cell_type") == "code":
            for literal in re.findall(r"[\"']([^\"'\n]+)[\"']", text):
                if Path(literal).name in moved_names and ("/" in literal or "\\" in literal):
                    result.warnings.append(f"cell {i} names {literal!r}: check the path from {SOLUTION_FOLDER}/")
    if not write:
        return result

    from ..migrate import _dumps, _style

    for src, dest in moved.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
    text = raw.replace("\r\n", "\n")
    split, step, trailing = _style(text)
    out = _dumps(nb, split, step=step) + trailing
    if "\r\n" in raw:
        out = out.replace("\n", "\r\n")
    solution.write_bytes(out.encode("utf-8"))
    for path in generated:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    for path in sorted((p for p in folder.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not path.is_relative_to(target_dir) and not any(path.iterdir()):
            try:
                path.rmdir()
            except OSError as e:  # open in an editor, say
                result.warnings.append(f"the empty folder {path.relative_to(folder).as_posix()} wasn't removed: {e}")
    result.written = True
    return result
