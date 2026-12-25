"""Building one problem folder (roadmap feature 21)

:func:`build_problem` makes everything in a problem folder's layout (see
:mod:`._layout`) from its solution notebook, whatever the problem is
for: a worked example, a homework problem, or an old exam problem used
again as an example::

    python -m kilojoule.assignments build "Cylinder in Crossflow"

writes, from ``Solution/Cylinder in Crossflow-Solution.ipynb``, the
worksheet (in ``Solution/``, its PDF copied to the top), the student
version ``Cylinder in Crossflow.ipynb`` with the files it needs, the
rubric if the notebook has rubric markers, and the solution's PDF and
HTML.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from ._layout import SOLUTION_FOLDER, SOLUTION_SUFFIX, layout_name
from ._run import RunError, run_notebook
from ._student import StudentExport, _files_shown, _source, export_student
from ._worksheet import WorksheetExport, export_worksheet

#: the solution's files students may get, besides those it shows
SOLUTION_EXPORTS = (".ipynb", ".pdf", ".html")


@dataclass
class ProblemFolder:
    """A problem folder in the layout

    :ivar folder: the problem's folder
    :ivar solution: its solution notebook,
        ``Solution/<name>-Solution.ipynb``
    :ivar name: the problem's name, which its files are named after
    """

    folder: Path
    solution: Path
    name: str

    @property
    def source(self) -> Path:
        """the ``Solution`` folder"""
        return self.solution.parent

    @property
    def student(self) -> Path:
        """the student version, ``<name>.ipynb``"""
        return self.folder / f"{self.name}.ipynb"

    @property
    def worksheet(self) -> Path:
        """the worksheet students print, ``<name>-Worksheet.pdf``"""
        return self.folder / f"{self.name}-Worksheet.pdf"

    @property
    def rubric(self) -> Path:
        """the rubric, ``Solution/<name>-Rubric.md``"""
        return self.source / f"{self.name}-Rubric.md"

    def solution_files(self) -> List[str]:
        """The files of ``Solution/`` that are handed out with the
        solution, relative to it: the solution notebook, its PDF and HTML,
        and the files its Markdown cells show (figures). Never the rubric,
        the worksheet's source or anything else kept there."""
        files = [self.solution.with_suffix(s).name for s in SOLUTION_EXPORTS
                 if self.solution.with_suffix(s).is_file()]
        try:
            nb = json.loads(self.solution.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return files
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "markdown":
                continue
            for rel in _files_shown(_source(cell)):
                path = (self.source / rel).resolve()
                if path.is_file() and path.is_relative_to(self.source.resolve()):
                    files.append(path.relative_to(self.source.resolve()).as_posix())
        return list(dict.fromkeys(files))


def find_problem(path) -> ProblemFolder:
    """The problem folder `path` names: the folder, its ``Solution``
    folder, or the solution notebook

    :raises ValueError: if it isn't in the layout, or has more than one
        solution notebook
    """
    path = Path(path).resolve()
    if path.suffix.lower() == ".ipynb":
        name = layout_name(path)
        if name is None:
            raise ValueError(f"{path.name} isn't a problem's solution: that is "
                             f"<problem>/{SOLUTION_FOLDER}/<name>{SOLUTION_SUFFIX}.ipynb")
        return ProblemFolder(path.parent.parent, path, name)
    if path.name == SOLUTION_FOLDER and not (path / SOLUTION_FOLDER).is_dir():
        path = path.parent
    found = sorted((path / SOLUTION_FOLDER).glob(f"*{SOLUTION_SUFFIX}.ipynb"))
    if not found:
        raise ValueError(f"{path} isn't a problem folder: it has no "
                         f"{SOLUTION_FOLDER}/<name>{SOLUTION_SUFFIX}.ipynb")
    if len(found) > 1:
        raise ValueError(f"{path} has more than one solution: " + ", ".join(p.name for p in found))
    return ProblemFolder(path, found[0], layout_name(found[0]))


def is_problem(path) -> bool:
    """Whether `path` is a problem folder in the layout"""
    try:
        find_problem(path)
    except ValueError:
        return False
    return Path(path).is_dir()


@dataclass
class ProblemBuild:
    """What :func:`build_problem` made

    :ivar problem: the problem folder
    :ivar worksheet: the worksheet's export, if made
    :ivar student: the student version's export
    :ivar rubric: the rubric written, if the notebook has rubric markers
    :ivar exports: the solution's PDF and HTML, as made
    :ivar run_errors: errors from running the student version (``run=True``)
    :ivar hashes: the two hash files written (roadmap feature 23, D137)
    :ivar warnings: anything to check
    """

    problem: ProblemFolder
    worksheet: Optional[WorksheetExport] = None
    student: Optional[StudentExport] = None
    rubric: Optional[Path] = None
    exports: List[Path] = field(default_factory=list)
    run_errors: List[RunError] = field(default_factory=list)
    hashes: Optional["HashesExport"] = None
    warnings: List[str] = field(default_factory=list)

    def report(self) -> str:
        """A short summary"""
        p = self.problem
        rel = lambda path: Path(path).resolve().relative_to(p.folder.resolve()).as_posix()  # noqa: E731
        lines = [f"Built {p.folder.name} from {SOLUTION_FOLDER}/{p.solution.name}"]
        if self.student is not None:
            lines.append(f"  student version: {rel(self.student.path)}")
            lines += [f"  copied: {rel(c)}" for c in self.student.files]
        if self.worksheet is not None:
            made = [self.worksheet.tex, self.worksheet.map] + ([self.worksheet.pdf] if self.worksheet.pdf else [])
            lines.append("  worksheet: " + ", ".join(rel(m) for m in made))
        if self.rubric is not None:
            lines.append(f"  rubric: {rel(self.rubric)}")
        if self.hashes is not None and self.hashes.instructor is not None:
            n = self.hashes.items
            lines.append(f"  hashes, the instructor's: {rel(self.hashes.instructor)} ({n} item{'s' * (n != 1)})")
        if self.hashes is not None and self.hashes.student is not None:
            n = self.hashes.answers
            lines.append(f"  hashes, the students': {rel(self.hashes.student)} ({n} answer{'s' * (n != 1)})")
        if self.exports:
            lines.append("  solution: " + ", ".join(rel(e) for e in self.exports))
        if self.run_errors:
            lines += [f"  run: {e}" for e in self.run_errors]
        if self.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)


def execute_in_place(notebook, kernel_name=None, timeout=600) -> List[str]:
    """Run a notebook from the top in its own folder and save it with
    its outputs, in the JSON style it had. The kernel gets the notebook's
    path in ``KILOJOULE_NOTEBOOK``, so its ``kj.export_html()`` cells work
    as they do in Jupyter.

    :returns: the errors its cells raised, as ``"cell N: Name: value"``
    """
    import nbformat
    from nbclient import NotebookClient

    from ..migrate import _dumps, _style

    path = Path(notebook).resolve()
    raw = path.read_bytes().decode("utf-8")
    nb = nbformat.reads(raw, as_version=4)
    kernel = kernel_name or nb.metadata.get("kernelspec", {}).get("name") or "python3"
    client = NotebookClient(nb, kernel_name=kernel, timeout=timeout, allow_errors=True,
                            resources={"metadata": {"path": str(path.parent)}})
    previous = os.environ.get("KILOJOULE_NOTEBOOK")
    os.environ["KILOJOULE_NOTEBOOK"] = str(path)
    try:
        client.execute()
    finally:
        if previous is None:
            os.environ.pop("KILOJOULE_NOTEBOOK", None)
        else:
            os.environ["KILOJOULE_NOTEBOOK"] = previous
    errors = [f"cell {i}: {o.get('ename')}: {o.get('evalue', '')}"
              for i, cell in enumerate(nb.cells) if cell.cell_type == "code"
              for o in cell.get("outputs", []) if o.get("output_type") == "error"]
    text = raw.replace("\r\n", "\n")
    split, step, trailing = _style(text)
    out = _dumps(json.loads(nbformat.writes(nb)), split, step=step) + trailing
    if "\r\n" in raw:
        out = out.replace("\n", "\r\n")
    path.write_bytes(out.encode("utf-8"))
    return errors


def build_problem(problem, pdf=True, exports=True, rubric=None, run=False, execute=False, overwrite=False,
                  profile=None, style=None, preamble=None, engine=None, codes=True, extra=0,
                  checks="find") -> ProblemBuild:
    """Make everything in a problem folder from its solution notebook

    Reads the solution as saved on disk, so run and save it first (or
    pass ``execute=True``): the worksheet's answer lines, the rubric and
    the exports come from its outputs.

    :param problem: the problem folder, its ``Solution`` folder, or the
        solution notebook
    :param pdf: compile the worksheet (needs a LaTeX engine and pandoc)
    :param exports: export the solution to PDF and HTML
        (``Solution/<name>-Solution.pdf`` and ``.html``)
    :param rubric: write ``Solution/<name>-Rubric.md`` (default: if the
        notebook has rubric markers)
    :param run: run the student version from the top and report its
        errors
    :param execute: run the solution first, in place, and save it
    :param overwrite: replace a student version edited by hand, and a
        rubric kiloJoule didn't write or with scores typed in
    :param profile: the profile whose ``worksheet`` table gives the
        worksheet's style and preamble (default: the one the notebook's
        ``setup()`` names)
    :param style: a LaTeX package loaded before the worksheet's layout
    :param preamble: LaTeX added to the worksheet's preamble
    :param engine: the LaTeX engine
    :param codes: print each worksheet page's QR code
    :param extra: how many extra-work sheets the worksheet ends with
    :param checks: ``find`` gives students the hashes of the answers they're
        asked for (``.solution_hashes``); ``none`` gives them none, for an
        exam (roadmap feature 23, D137). Every valued rubric item's hash
        goes into the instructor's ``Solution/<name>-Hashes.json`` either way.
    :returns: a :class:`ProblemBuild`
    """
    from ..rubric import write_rubric
    from ..rubric._answers import write_hashes
    from ..rubric._notebook import build_rubric

    found = find_problem(problem)
    result = ProblemBuild(found)
    if execute:
        result.warnings += [f"solution: {e}" for e in execute_in_place(found.solution)]

    result.worksheet = export_worksheet(found.solution, pdf=pdf, profile=profile, style=style,
                                        preamble=preamble, engine=engine, codes=codes, extra=extra)
    # the student version made next carries the new page map, so a warning that the old one doesn't is moot
    result.warnings += [f"worksheet: {w}" for w in result.worksheet.warnings
                        if "doesn't carry this page map" not in w]
    result.student = export_student(found.solution, output=found.student, overwrite=overwrite)
    result.warnings += [f"student version: {w}" for w in result.student.warnings]

    nb = json.loads(found.solution.read_bytes().decode("utf-8"))
    built = build_rubric(nb, found.solution.name)
    if rubric is None:
        rubric = built.total > 0
    if rubric:
        try:
            made = write_rubric(found.solution, output=found.rubric, overwrite=overwrite)
            result.rubric = made.markdown
            result.warnings += [f"rubric: {w}" for w in made.build.warnings]
        except FileExistsError as e:
            result.warnings.append(f"rubric kept as it is: {e}")
    # the two hash files: every valued item's for grading, the find answers' for students (D137)
    result.hashes = write_hashes(found.solution, rubric=found.rubric, student=found.folder, checks=checks,
                                 build=built)
    result.warnings += [f"hashes: {w}" for w in result.hashes.warnings]

    if exports:
        from ..export import export_html, export_pdf

        for kind, export in (("PDF", export_pdf), ("HTML", export_html)):
            target = found.solution.with_suffix(f".{kind.lower()}")
            try:
                export(filename=str(found.solution))
            except Exception as e:  # nbconvert and LaTeX fail in many ways
                result.warnings.append(f"solution {kind} not made: {e}")
                continue
            if target.is_file():
                result.exports.append(target)
    if run:
        result.run_errors = [e for e in run_notebook(found.student)]
    # a problem in a bank: the library formulas its solution calls, for search (feature 22, D128)
    from ..problems import refresh_formulas

    try:
        refresh_formulas(found.folder)
    except (OSError, ValueError) as e:
        result.warnings.append(f"problem.toml's formulas not written: {e}")
    return result
