"""Building one problem folder

:func:`build_problem` makes the three folders of a problem folder's
layout (see :mod:`._layout`) from its source notebook, whatever the
problem is for: a worked example, a homework problem, or an old exam
problem used again as an example::

    kilojoule assignments build "Cylinder in Crossflow"

writes, from ``Cylinder in Crossflow.ipynb``:

- ``Student/``: the student version, the worksheet's PDF, the ``find``
  answers' hashes and the files the student version shows or reads, and
  the student version as Markdown;
- ``Solution/``: the solution handed out (the source less its rubric and
  grading content), its Markdown, PDF and HTML, the worksheet's PDF, the
  hashes and the files the solution needs;
- ``Instructor/``: the source as Markdown, the answers of every rubric
  item (``<name>-Answers.toml``), and ``Rubric/`` with the rubric and the
  worksheet's source and page map.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from ._layout import (GENERATED_FOLDERS, INSTRUCTOR_FOLDER, SOLUTION_FOLDER, SOLUTION_SUFFIX, STUDENT_FOLDER,
                      answers_path, default_checks, in_layout, rubric_folder, rubric_path, solution_path, source_of, student_path)
from ._record import problem_record, sha256
from ._run import RunError, run_notebook
from ._student import StudentExport, export_student
from ._worksheet import WorksheetExport, export_worksheet

if TYPE_CHECKING:
    from ..rubric._answers import AnswersExport
    from ._solution import SolutionExport

#: never a problem's source
_NOT_SOURCES = {".ipynb_checkpoints"}


@dataclass
class ProblemFolder:
    """A problem folder in the layout

    :ivar folder: the problem's folder
    :ivar notebook: its source, ``<name>.ipynb`` at the folder's top
    :ivar name: the problem's name, which its files are named after
    """

    folder: Path
    notebook: Path
    name: str

    @property
    def student(self) -> Path:
        """the student version, ``Student/<name>.ipynb``"""
        return student_path(self.notebook)

    @property
    def solution(self) -> Path:
        """the solution handed out, ``Solution/<name>-Solution.ipynb``"""
        return solution_path(self.notebook)

    @property
    def instructor(self) -> Path:
        """the ``Instructor`` folder"""
        return self.folder / INSTRUCTOR_FOLDER

    @property
    def worksheet(self) -> Path:
        """the worksheet students print, ``Student/<name>-Worksheet.pdf``"""
        return self.folder / STUDENT_FOLDER / f"{self.name}-Worksheet.pdf"

    @property
    def rubric(self) -> Path:
        """the rubric, ``Instructor/Rubric/<name>-Rubric.md``"""
        return rubric_folder(self.notebook) / f"{self.name}-Rubric.md"

    @property
    def answers(self) -> Path:
        """every rubric item's answers, ``Instructor/<name>-Answers.toml``"""
        return answers_path(self.notebook)

    def solution_files(self) -> List[str]:
        """The files of ``Solution/``, which are handed out with the
        solution, relative to it"""
        folder = self.solution.parent
        if not folder.is_dir():
            return []
        return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                      if p.is_file() and ".ipynb_checkpoints" not in p.parts)


def _sources(folder: Path) -> List[Path]:
    return sorted(p for p in folder.glob("*.ipynb") if p.is_file())


def find_problem(path: str | Path) -> ProblemFolder:
    """The problem folder `path` names: the folder, one of the folders
    ``build`` writes in it, its source notebook, or a notebook ``build``
    wrote

    :raises ValueError: if it has no source notebook at its top, or more
        than one
    """
    path = Path(path).resolve()
    if path.suffix.lower() == ".ipynb":
        source = source_of(path) or path
        return ProblemFolder(source.parent, source, source.stem)
    if path.name.lower() in {f.lower() for f in GENERATED_FOLDERS} and _sources(path.parent):
        path = path.parent
    found = _sources(path)
    if not found:
        old = sorted((path / SOLUTION_FOLDER).glob(f"*{SOLUTION_SUFFIX}.ipynb"))
        if old:
            raise ValueError(f"{path} has its source in {SOLUTION_FOLDER}/, not at its top: move it with "
                             f"kilojoule assignments layout \"{path}\"")
        raise ValueError(f"{path} isn't a problem folder: it has no notebook at its top")
    if len(found) > 1:
        raise ValueError(f"{path} has more than one notebook at its top: " + ", ".join(p.name for p in found))
    return ProblemFolder(path, found[0], found[0].stem)


def is_problem(path: str | Path) -> bool:
    """Whether `path` is a problem folder in the layout: one notebook at
    its top, with an ``Instructor`` folder or a ``problem.toml`` beside it"""
    if not Path(path).is_dir():
        return False
    try:
        found = find_problem(path)
    except ValueError:
        return False
    return found.folder == Path(path).resolve() and in_layout(found.notebook)


@dataclass
class ProblemBuild:
    """What :func:`build_problem` made

    :ivar problem: the problem folder
    :ivar worksheet: the worksheet's export, if made
    :ivar student: the student version's export
    :ivar solution: the solution handed out (``Solution/``)
    :ivar rubric: the rubric written, if the notebook has rubric markers
    :ivar answers: the answers file and hash files written
    :ivar markdown: the Markdown exports
    :ivar exports: the solution's PDF and HTML, as made
    :ivar run_errors: errors from running the student version (``run=True``)
    :ivar version: the version built (``version="B"``), a
        :class:`~kilojoule.problems._vary.Version`
    :ivar unchecked: students can't check their answers, since it's only
        an exam problem
    :ivar warnings: anything to check
    """

    problem: ProblemFolder
    worksheet: Optional[WorksheetExport] = None
    student: Optional[StudentExport] = None
    solution: Optional["SolutionExport"] = None
    rubric: Optional[Path] = None
    answers: Optional["AnswersExport"] = None
    markdown: List[Path] = field(default_factory=list)
    exports: List[Path] = field(default_factory=list)
    run_errors: List[RunError] = field(default_factory=list)
    version: Optional[object] = None
    unchecked: bool = False
    warnings: List[str] = field(default_factory=list)

    def report(self) -> str:
        """A short summary"""
        p = self.problem
        rel = lambda path: Path(path).resolve().relative_to(p.folder.resolve()).as_posix()  # noqa: E731
        if self.version is not None:
            lines = [f"Built version {self.version.letter} of {p.folder.parent.parent.name} in "
                     f"{p.folder.parent.name}/{p.folder.name}: {self.version.describe().split(': ', 1)[1]}"]
        else:
            lines = [f"Built {p.folder.name} from {p.notebook.name}"]
        if self.student is not None:
            lines.append(f"  student version: {rel(self.student.path)}")
            lines += [f"  copied: {rel(c)}" for c in self.student.files]
        if self.unchecked:
            lines.append("  no answer checks for students: it's an exam problem (--checks find adds them)")
        if self.solution is not None:
            removed = f" ({self.solution.removed} cell{'s' * (self.solution.removed != 1)} left out)" \
                if self.solution.removed else ""
            lines.append(f"  solution: {rel(self.solution.path)}{removed}")
            lines += [f"  copied: {rel(c)}" for c in self.solution.files]
        if self.exports:
            lines.append("  solution's exports: " + ", ".join(rel(e) for e in self.exports))
        if self.worksheet is not None:
            made = [self.worksheet.tex, self.worksheet.map] + ([self.worksheet.pdf] if self.worksheet.pdf else [])
            lines.append("  worksheet: " + ", ".join(rel(m) for m in made))
        if self.rubric is not None:
            lines.append(f"  rubric: {rel(self.rubric)}")
        if self.answers is not None and self.answers.answers is not None:
            n = self.answers.items
            lines.append(f"  answers: {rel(self.answers.answers)} ({n} item{'s' * (n != 1)})")
        if self.answers is not None and self.answers.hashes:
            n = self.answers.finds
            lines.append(f"  find answers' hashes ({n}): " + ", ".join(rel(h) for h in self.answers.hashes))
        if self.markdown:
            lines.append("  Markdown: " + ", ".join(rel(m) for m in self.markdown))
        if self.run_errors:
            lines += [f"  run: {e}" for e in self.run_errors]
        if self.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)


def execute_in_place(notebook: str | Path, kernel_name: str | None = None, timeout: int = 600) -> List[str]:
    """Run a notebook from the top in its own folder and save it with
    its outputs, in the JSON style it had. The kernel gets the notebook's
    path in ``KILOJOULE_NOTEBOOK``, so its ``export_html()`` cells work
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


def build_problem(problem: str | Path, pdf: bool = True, exports: bool = True, rubric: bool | None = None,
                  run: bool = False, execute: bool = False, overwrite: bool = False, profile: str | None = None,
                  style: dict | None = None, preamble: str | None = None, engine: str | None = None,
                  codes: bool = True, extra: int = 0, checks: str | None = None,
                  version: str | None = None, export_style: str | None = None) -> ProblemBuild:
    """Make a problem folder's ``Student``, ``Solution`` and ``Instructor``
    folders from its source notebook (see the module's description)

    Reads the source as saved on disk, so run and save it first (or pass
    ``execute=True``): the worksheet's answer lines, the rubric, the
    answers and the exports come from its outputs.

    For the folder that has ``HW 3.2 Cooling a plate.ipynb`` at its top::

        from kilojoule.assignments import build_problem
        built = build_problem("HW 3.2 Cooling a plate")
        print(built.report())      # what it wrote in Student/, Solution/ and Instructor/, and what to check
        built.student.path.name    # 'HW 3.2 Cooling a plate.ipynb', the student version, in Student/

    :param problem: the problem folder, one of its generated folders, or its
        source notebook
    :param pdf: compile the worksheet (needs a LaTeX engine and pandoc)
    :param exports: export the solution handed out to PDF and HTML
        (``Solution/<name>-Solution.pdf`` and ``.html``)
    :param rubric: write ``Instructor/Rubric/<name>-Rubric.md`` (default: if
        the notebook has rubric markers)
    :param run: run the student version from the top and report its errors
    :param execute: run the source first, in place, and save it
    :param overwrite: replace a student version edited by hand, and a rubric
        kiloJoule didn't write or with scores typed in
    :param profile: the profile whose ``worksheet`` table gives the
        worksheet's style and preamble (default: the one the notebook's
        ``setup()`` names)
    :param style: a LaTeX package loaded before the worksheet's layout
    :param preamble: LaTeX added to the worksheet's preamble
    :param engine: the LaTeX engine
    :param codes: print each worksheet page's QR code
    :param extra: how many extra-work sheets the worksheet ends with
    :param checks: ``find`` gives students the hashes of the answers they're
        asked for (``Student/.solution_hashes``) and a locked cell after each
        part's scaffold that checks them; ``none`` gives them neither, for an
        exam. By default a problem whose ``problem.toml`` says only ``kind =
        ["exam"]`` gets ``none``, and any other ``find``. The answers of every
        rubric item go into ``Instructor/<name>-Answers.toml`` either way.
    :param version: build this version of the problem (``"B"``): its varied
        givens drawn, written into a copy in ``Versions/B/``, run and checked,
        and that copy built
    :param export_style: how the solution's PDF and HTML look: ``"current"``,
        ``"report"``, ``"publication"`` or another style
        :func:`~kilojoule.export.export_pdf` takes (default: what the
        notebook's ``display.export_style`` setting says)
    :returns: a :class:`ProblemBuild`
    :raises ValueError: if no draw of `version` passes its checks, `checks`
        isn't given and ``problem.toml`` can't be read, or `export_style`
        isn't a style
    """
    if export_style is not None:
        from ..export._style import export_style as checked

        export_style = checked(export_style)
    from ..rubric import write_rubric
    from ..rubric._answers import CHECKS, write_answers
    from ..rubric._notebook import build_rubric
    from ._markdown import MARKDOWN_FILES, export_markdown
    from ._solution import export_solution

    if checks is not None and checks not in CHECKS:
        raise ValueError(f"checks={checks!r}: it's one of {', '.join(CHECKS)}")
    made = None
    if version is not None:
        from ..problems._vary import CAUSES, make_version

        made = make_version(problem, version)
        if not made.ok:
            causes = {}
            for attempt in made.attempts:
                for cause, found_ in attempt.causes.items():
                    causes.setdefault(cause, found_[0])
            raise ValueError(made.describe() + ": " + "; ".join(
                f"{CAUSES.get(c, c)} ({first})" for c, first in causes.items()) +
                "; kilojoule problems check says which givens' ranges lead to them")
        problem, execute = made.notebook, False  # the version is run as it's drawn
    found = find_problem(problem)
    by_default = checks is None
    if by_default:
        checks = default_checks(found.notebook)
    result = ProblemBuild(found, version=made, unchecked=by_default and checks == "none")
    if made is not None:
        result.warnings += [f"version {made.letter}: {w}" for w in made.warnings]
    found.instructor.mkdir(parents=True, exist_ok=True)  # which puts the source in the layout
    if execute:
        result.warnings += [f"source: {e}" for e in execute_in_place(found.notebook)]
    read = {found.notebook: sha256(found.notebook)}  # as it is now: saving it while this runs puts the build out of date

    result.worksheet = export_worksheet(found.notebook, pdf=pdf, profile=profile, style=style,
                                        preamble=preamble, engine=engine, codes=codes, extra=extra)
    # the student version is made next, with the new page map: no need to warn that the one there doesn't have it
    result.warnings += [f"worksheet: {w}" for w in result.worksheet.warnings
                        if "doesn't carry this page map" not in w]
    result.student = export_student(found.notebook, output=found.student, overwrite=overwrite, checks=checks)
    result.warnings += [f"student version: {w}" for w in result.student.warnings]

    result.solution = export_solution(found.notebook, found.solution)
    if result.worksheet.pdf is not None and Path(result.worksheet.pdf).is_file():
        shutil.copy2(result.worksheet.pdf, found.solution.parent / Path(result.worksheet.pdf).name)

    nb = json.loads(found.notebook.read_bytes().decode("utf-8"))
    built = build_rubric(nb, found.notebook.name)
    if rubric is None:
        rubric = built.total > 0
    if rubric:
        try:
            made = write_rubric(found.notebook, output=found.rubric, overwrite=overwrite)
            result.rubric = made.markdown
            result.warnings += [f"rubric: {w}" for w in made.build.warnings]
        except FileExistsError as e:
            result.warnings.append(f"rubric kept as it is: {e}")
    # every item's answers for grading; the find answers' hashes beside the notebooks that check them
    student_folder, solution_folder = found.student.parent, found.solution.parent
    result.answers = write_answers(found.notebook, answers=found.answers, build=built, title=built.title,
                                   hashes=[solution_folder] + ([student_folder] if checks == "find" else []),
                                   remove=[student_folder] if checks == "none" else [])
    result.warnings += [f"answers: {w}" for w in result.answers.warnings]

    if exports:
        from ..export import export_html, export_pdf

        for kind, export in (("PDF", export_pdf), ("HTML", export_html)):
            target = found.solution.with_suffix(f".{kind.lower()}")
            try:
                export(filename=str(found.solution), style=export_style)
            except Exception as e:  # nbconvert and LaTeX fail in many ways
                result.warnings.append(f"solution {kind} not made: {e}")
                continue
            if target.is_file():
                result.exports.append(target)
    # each notebook as Markdown, to read without Jupyter
    for notebook, output, links in ((found.student, found.student.with_suffix(".md"), student_folder),
                                    (found.solution, found.solution.with_suffix(".md"), solution_folder),
                                    (found.notebook, found.instructor / f"{found.name}.md", found.folder)):
        if notebook.is_file():
            result.markdown.append(export_markdown(notebook, output, source_dir=links, files=MARKDOWN_FILES).path)
    if run:
        result.run_errors = [e for e in run_notebook(found.student)]
    # a problem in a bank: the library formulas its source calls, for search
    from ..problems import refresh_formulas

    try:
        refresh_formulas(found.folder)
    except (OSError, ValueError) as e:
        result.warnings.append(f"problem.toml's formulas not written: {e}")
    problem_record(found, read, result, [what for what, made_ in (("the worksheet's PDF", pdf),
                                                                  ("the solution's PDF and HTML", exports)) if not made_],
                   checks if by_default else "asked for")
    return result
