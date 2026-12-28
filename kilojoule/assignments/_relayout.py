"""Moving a notebook into a problem folder's layout (roadmap feature 21,
D145)

::

    kilojoule assignments layout "Ex7.3-Tube Bank/Jupyter/Ex7.3 Tube Bank.ipynb"
    kilojoule assignments layout "Ex7.3-Tube Bank"      # one in the older layout

The problem's folder is the notebook's (its parent's, when the notebook
is in a ``Jupyter`` folder). The notebook goes to the folder's top, with
the files beside it; the folder's other files stay where they are. What
was generated from the notebook (its ``student`` folder, worksheet,
rubric and exports) is removed, to be made again by ``build``, and an
``Instructor`` folder marks the layout. Links in the notebook's Markdown
and the files its raw LaTeX cells include are rewritten to where the
files went; a code cell that names a moved file is only reported.

A folder in the older layout (D123: the source in
``Solution/<name>-Solution.ipynb``, the student version at the top)
moves the same way: the source and the files beside it go up to the
top, in place of the copies ``build`` put there, and the rest of what
was generated is removed.
"""

from __future__ import annotations

import filecmp
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote, unquote

from ._layout import GENERATED_FOLDERS, INSTRUCTOR_FOLDER, SOLUTION_FOLDER, SOLUTION_SUFFIX, in_layout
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
    :ivar notebook: where the source notebook went
    :ivar moves: ``(from, to)`` for each file moved
    :ivar removed: what was generated from the notebook, removed
    :ivar links: how many Markdown links were rewritten
    :ivar warnings: anything to check by hand
    :ivar written: whether anything was changed (``False`` for a dry run)
    """

    folder: Path
    notebook: Path
    moves: List[tuple] = field(default_factory=list)
    removed: List[Path] = field(default_factory=list)
    links: int = 0
    warnings: List[str] = field(default_factory=list)
    written: bool = False

    def report(self) -> str:
        rel = lambda p: Path(p).relative_to(self.folder).as_posix()  # noqa: E731
        verb = "Moved" if self.written else "Would move"
        lines = [f"{verb} {self.folder.name} into the problem layout: {rel(self.notebook)}"]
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
            lines.append(f"Next: kilojoule assignments build \"{shown}\"")
        return "\n".join(lines)


def _generated(notebook: Path, stem: Optional[str] = None) -> List[Path]:
    """What kiloJoule made from `notebook`, beside it"""
    stem = stem or notebook.stem
    names = [f"{stem}-Worksheet.tex", f"{stem}-Worksheet.pdf", f"{stem}-Worksheet.json", f"{notebook.stem}.html",
             f"{notebook.stem}.pdf", f"{stem}-Rubric.md", f"{stem}-Rubric.pdf", f"{stem}-Hashes.json",
             f"{stem}-Answers.toml"]
    found = [notebook.with_name(n) for n in names if notebook.with_name(n).exists()]
    found += [p for p in notebook.parent.glob(".*.sage-jupyter2")]  # CoCalc's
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


def _exists(folder: Path, name: str) -> bool:
    try:
        return (folder / name).exists()
    except (OSError, ValueError):  # not a path Windows allows
        return False


def _old_source(path: Path) -> Optional[Path]:
    """The source of a folder in the older layout (D123), named by the
    folder or the source itself, else ``None``"""
    if path.suffix.lower() == ".ipynb":
        ok = path.parent.name == SOLUTION_FOLDER and path.stem.endswith(SOLUTION_SUFFIX)
        return path if ok and path.stem != SOLUTION_SUFFIX else None
    found = sorted((path / SOLUTION_FOLDER).glob(f"*{SOLUTION_SUFFIX}.ipynb"))
    return found[0] if len(found) == 1 else None


def _is_student_version(path: Path) -> bool:
    try:
        meta = json.loads(path.read_bytes().decode("utf-8")).get("metadata", {}).get("kilojoule", {})
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return meta.get("generated_by") == "kilojoule.export_student"


def move_into_layout(notebook: str | Path, folder: str | Path | None = None, name: str | None = None,
                     write: bool = True) -> Relayout:
    """Move a notebook, and its problem's folder, into the layout (see
    the module's description)

    :param notebook: the notebook, or a problem folder in the older layout
    :param folder: the problem's folder (default: the notebook's, or its
        parent's when the notebook is in a ``Jupyter`` folder)
    :param name: the problem's name (default: the notebook's)
    :param write: ``False`` for a dry run, which only reports
    :returns: a :class:`Relayout`
    :raises ValueError: if it's already in the layout, or the folder holds
        other notebooks
    """
    given = Path(notebook).resolve()
    old = _old_source(given)
    if old is not None:
        return _from_old_layout(old, write)
    source = given
    if source.is_dir():
        raise ValueError(f"{source} isn't a notebook, or a folder in the older layout")
    if in_layout(source):
        raise ValueError(f"{source.name} is already in the layout")
    if folder is None:
        folder = source.parent.parent if source.parent.name in _NOTEBOOK_FOLDERS else source.parent
    folder = Path(folder).resolve()
    if not source.is_relative_to(folder):
        raise ValueError(f"{source} isn't in {folder}")
    name = name or source.stem
    there = [f for f in GENERATED_FOLDERS if (folder / f).exists() and f.lower() != "student"]
    if there:
        raise ValueError(f"{folder} already has a {there[0]} folder")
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
    if source.parent != folder:  # the notebook and the files beside it go up to the top
        for path in sorted(source.parent.rglob("*")):
            if path.is_file() and not is_skipped(path):
                dest = folder / (f"{name}.ipynb" if path == source else path.relative_to(source.parent))
                if dest.exists() and dest not in moved:
                    raise ValueError(f"{dest.relative_to(folder)} is there already: move one first")
                moved[path] = dest
    elif name != source.stem:
        moved[source] = folder / f"{name}.ipynb"
    target = moved.get(source, source)
    return _finish(folder, source, target, moved, generated, write, [])


def _from_old_layout(old: Path, write: bool) -> Relayout:
    """Move a folder in the older layout (D123) into this one"""
    folder = old.parent.parent
    solution_dir = old.parent
    name = old.stem[: -len(SOLUTION_SUFFIX)]
    warnings: List[str] = []
    generated = _generated(old, stem=name)
    top_student = folder / f"{name}.ipynb"
    if top_student.exists():
        if not _is_student_version(top_student):
            raise ValueError(f"{top_student.name} at the top of {folder.name} isn't a student version kiloJoule "
                             "wrote: move it out of the way first")
        generated.append(top_student)
    for extra in (folder / f"{name}-Worksheet.pdf", folder / ".solution_hashes"):
        if extra.exists():
            generated.append(extra)
    moved: Dict[Path, Path] = {}
    for path in sorted(solution_dir.rglob("*")):
        if not path.is_file() or any(path == g or path.is_relative_to(g) for g in generated) \
                or any(part in _SKIP for part in path.relative_to(solution_dir).parts):
            continue
        dest = folder / (f"{name}.ipynb" if path == old else path.relative_to(solution_dir))
        if dest.exists() and dest not in generated:
            if dest.is_file() and filecmp.cmp(path, dest, shallow=False):
                generated.append(dest)  # build's copy of it
            else:
                warnings.append(f"{dest.relative_to(folder).as_posix()} differed from {SOLUTION_FOLDER}/'s, "
                                "which replaces it")
                generated.append(dest)
        moved[path] = dest
    others = [p for p in folder.glob("*.ipynb") if p not in generated and p not in moved.values()]
    if others:
        raise ValueError(f"{folder} holds other notebooks at its top too ({', '.join(p.name for p in others[:3])})")
    return _finish(folder, old, moved[old], moved, generated, write, warnings)


def _finish(folder, source, target, moved, generated, write, warnings) -> Relayout:
    result = Relayout(folder, target, sorted(moved.items()), sorted(set(generated)), warnings=list(warnings))
    raw = source.read_bytes().decode("utf-8")
    nb = json.loads(raw)
    moved_names = {p.name for p in moved}
    for i, cell in enumerate(nb.get("cells", [])):
        text = _source(cell)
        if cell.get("cell_type") in ("markdown", "raw"):
            patterns = (_LINK_RE, _SRC_RE) if cell["cell_type"] == "markdown" else (_TEX_RE,)
            new, count = _rewrite(text, moved, source.parent, target.parent, patterns)
            if count:
                result.links += count
                lines = new.splitlines(keepends=True)
                cell["source"] = lines if isinstance(cell.get("source"), list) else new
        elif cell.get("cell_type") == "code" and source.parent != target.parent:
            for literal in re.findall(r"[\"']([^\"'\n]+)[\"']", text):
                names_file = Path(literal).name in moved_names or _exists(source.parent, literal)
                if names_file and ("/" in literal or "\\" in literal):
                    result.warnings.append(f"cell {i} names {literal!r}: check the path from the folder's top")
    if not write:
        return result

    from ..migrate import _dumps, _style

    for path in sorted(set(generated), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    for src, dest in moved.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
    text = raw.replace("\r\n", "\n")
    split, step, trailing = _style(text)
    out = _dumps(nb, split, step=step) + trailing
    if "\r\n" in raw:
        out = out.replace("\n", "\r\n")
    target.write_bytes(out.encode("utf-8"))
    (folder / INSTRUCTOR_FOLDER).mkdir(exist_ok=True)
    for path in sorted((p for p in folder.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if path.name != INSTRUCTOR_FOLDER and not any(path.iterdir()):
            try:
                path.rmdir()
            except OSError as e:  # open in an editor, say
                result.warnings.append(f"the empty folder {path.relative_to(folder).as_posix()} wasn't removed: {e}")
    result.written = True
    return result
