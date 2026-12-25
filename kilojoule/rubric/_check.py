"""Collecting each student's values for automatic scoring (roadmap
feature 23, step 2, D138)

:func:`check_submissions` runs each student's notebook for a problem from
the top, headless, in a kernel of its own and in a temporary copy of its
folder, going on past errors, with a time limit per cell. A last cell it
adds collects what the namespace then holds (:mod:`._collect`): the names
bound to quantities, numbers and arrays, and every entry of the quantity
tables. Each goes to ``Checks/<student>-<problem>.json`` with the errors
the cells raised, for matching against the problem's answers (step 3).

This runs students' code on the grader's computer, as nbgrader does, in
its own process.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from ._collect import MIME, SCHEMA

GENERATED_BY = "kilojoule.rubric.check"
#: the default pattern for a student's notebook for a problem
NOTEBOOK = "Submissions/{student}/{problem}.ipynb"
#: the cell added at the end to collect the values
COLLECT_CELL = "import kilojoule.rubric._collect as _kj_check\n_kj_check.collected(globals())"
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
#: a cell that exports the notebook, or writes the solution's files: not run in a check
_SKIP_RE = re.compile(r"\b(export_html|export_pdf|store_solutions?|export_rubric|write_rubric|export_student|"
                      r"export_worksheet|build_problem|build_assignment|write_answers)\s*\(")


@dataclass
class CellError:
    """An error a student's cell raised

    :ivar cell: the cell's index in the notebook
    :ivar name: the exception's name (``NameError``; ``Timeout`` for a
        cell stopped at the time limit)
    :ivar value: its message
    :ivar first_line: the cell's first line
    """

    cell: int
    name: str
    value: str
    first_line: str

    def __str__(self) -> str:
        return f"cell {self.cell} ({self.first_line}): {self.name}: {self.value}"


@dataclass
class Check:
    """One student's check of one problem, as its JSON file holds it"""

    student: str
    problem: str
    notebook: str
    path: Path
    values: Dict[str, dict] = field(default_factory=dict)
    tables: Dict[str, str] = field(default_factory=dict)
    errors: List[CellError] = field(default_factory=list)
    failed: str = ""
    skipped_cells: List[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed


@dataclass
class CheckResult:
    """What :func:`check_submissions` did

    :ivar written: the checks run and written
    :ivar current: checks left as they were: written before from the same
        notebook (``again=True`` runs them anyway)
    :ivar missing: ``(student, problem)`` with no notebook
    :ivar warnings: anything else to look at (several notebooks matching
        one student, a check that couldn't run)
    """

    written: List[Check] = field(default_factory=list)
    current: List[Path] = field(default_factory=list)
    missing: List[tuple] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def report(self) -> str:
        lines = [f"Checked {len(self.written)} notebook(s)"
                 + (f", {len(self.current)} already checked" if self.current else "")]
        for check in self.written:
            note = (f"FAILED: {check.failed}" if check.failed
                    else f"{len(check.values)} values" + (f", {len(check.errors)} error(s)" if check.errors else ""))
            lines.append(f"  {check.student}, {check.problem}: {note}")
        if self.missing:
            lines.append(f"No notebook ({len(self.missing)}):")
            lines += [f"  {student}, {problem}" for student, problem in self.missing]
        if self.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)


def _problem_name(problem) -> tuple:
    """``(name, Student folder or None)`` for a problem given by name, by
    its folder or by a notebook in it"""
    path = Path(str(problem))
    if path.exists():
        from ..assignments._problem import find_problem

        found = find_problem(path)
        return found.name, found.student.parent
    return str(problem), None


def check_path(output, student, problem) -> Path:
    """Where a student's check of a problem goes: ``<output>/<student>-<problem>.json``"""
    return Path(output) / _UNSAFE.sub("_", f"{student}-{problem}.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _current(path: Path, notebook: Path, sha: str) -> bool:
    """Whether a check written before is from this notebook as it is now"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return data.get("schema") == SCHEMA and data.get("notebook_sha256") == sha


def run_check(notebook, kernel_name: Optional[str] = None, timeout: int = 60,
              files: Iterable = ()) -> tuple:
    """Run a notebook from the top in a fresh kernel and collect its
    values: ``(collected data or None, [CellError], failure text, [cells
    skipped])``. A cell that exports the notebook (``export_html``,
    ``export_pdf``) or writes a solution's files isn't run: it would only
    take time.

    :param notebook: the notebook
    :param kernel_name: the kernel (default: the notebook's, else ``python3``)
    :param timeout: seconds a cell may take; a cell past it is stopped and
        the run goes on
    :param files: folders whose files are copied beside the notebook first
        (its own folder's go over them)
    """
    import warnings

    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import DeadKernelError

    warnings.filterwarnings("ignore", message="Proactor event loop", category=RuntimeWarning)
    path = Path(notebook).resolve()
    try:
        nb = nbformat.read(path, as_version=4)
    except Exception as err:
        return None, [], f"can't read the notebook: {type(err).__name__}: {err}", []
    kernel = kernel_name or nb.metadata.get("kernelspec", {}).get("name") or "python3"
    count = len(nb.cells)
    skipped = []
    for index, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and _SKIP_RE.search(cell.source):
            cell.source = "# not run in a check: it exports the notebook"
            skipped.append(index)
    nb.cells.append(nbformat.v4.new_code_cell(COLLECT_CELL))
    ignore = shutil.ignore_patterns("*.ipynb", ".ipynb_checkpoints")
    failure = ""
    with tempfile.TemporaryDirectory(prefix="kj-check-") as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir()
        for source in [*files, path.parent]:
            if source is not None and Path(source).is_dir():
                shutil.copytree(source, folder, ignore=ignore, dirs_exist_ok=True)
        copy = folder / path.name
        shutil.copy2(path, copy)  # for code that reads its own notebook
        client = NotebookClient(nb, kernel_name=kernel, timeout=timeout, allow_errors=True,
                                interrupt_on_timeout=True, resources={"metadata": {"path": str(folder)}})
        previous = os.environ.get("KILOJOULE_NOTEBOOK")
        os.environ["KILOJOULE_NOTEBOOK"] = str(copy)
        try:
            client.execute()
        except DeadKernelError as err:
            failure = f"the kernel died: {err}"
        except Exception as err:  # no such kernel, a kernel that won't start
            failure = f"{type(err).__name__}: {err}"
        finally:
            if previous is None:
                os.environ.pop("KILOJOULE_NOTEBOOK", None)
            else:
                os.environ["KILOJOULE_NOTEBOOK"] = previous
    errors = []
    for index, cell in enumerate(nb.cells[:count]):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                first = next((ln.strip() for ln in cell.source.split("\n") if ln.strip()), "")
                name = out.get("ename", "")
                value = out.get("evalue", "")
                if name == "KeyboardInterrupt":
                    name, value = "Timeout", f"stopped after {timeout} s"
                errors.append(CellError(index, name, value, first[:60]))
    data = None
    last = nb.cells[count]
    for out in last.get("outputs", []):
        if MIME in out.get("data", {}):
            data = out["data"][MIME]
            if isinstance(data, str):
                data = json.loads(data)
        elif out.get("output_type") == "error" and not failure:
            if out.get("ename") == "ModuleNotFoundError" and "kilojoule" in out.get("evalue", ""):
                failure = (f"the kernel ({kernel}) has no kiloJoule, or one older than these checks: run them "
                           "in a kernel with this kiloJoule (kernel_name=, --kernel)")
            else:
                failure = f"collecting the values failed: {out.get('ename')}: {out.get('evalue', '')}"
    if data is None and not failure:
        failure = "collecting the values gave nothing"
    if data is not None and data.get("error"):
        failure = f"collecting the values failed: {data['error']}"
    return data, errors, failure, skipped


def check_submissions(students, problems, notebook: str = NOTEBOOK, output="Checks",
                      kernel_name: Optional[str] = None, timeout: int = 60,
                      again: bool = False) -> CheckResult:
    """Run each student's notebook for each problem and collect its values
    (D138), into ``<output>/<student>-<problem>.json``

    A check written before from the same notebook is left as it is, so
    running again checks only new and changed notebooks (``again=True``
    runs them all).

    :param students: student names, or numbered copies' numbers
    :param problems: problem names (for ``{problem}``), or problem folders:
        a folder's name is used, and its ``Student/`` files (data files,
        ``.solution_hashes``) are copied in beside each notebook first
    :param notebook: pattern for a student's notebook for a problem, with
        ``{student}`` and ``{problem}``; glob wildcards allowed
        (Default value = ``"Submissions/{student}/{problem}.ipynb"``)
    :param output: folder for the checks (Default value = ``"Checks"``)
    :param kernel_name: the kernel to run them in (Default value = None:
        each notebook's own)
    :param timeout: seconds a cell may take before it's stopped (Default
        value = 60)
    :param again: run notebooks checked before, too (Default value = False)
    :returns: a :class:`CheckResult`
    """
    from ._packets import _matches

    result = CheckResult()
    output = Path(output)
    named = [_problem_name(p) for p in problems]
    own_folder = "{student}" in Path(notebook).parent.as_posix()
    for student in [str(s) for s in students]:
        for problem, student_files in named:
            found = [p for p in _matches(notebook, student=student, problem=problem) if p.suffix == ".ipynb"]
            if not found:
                result.missing.append((student, problem))
                continue
            if len(found) > 1:
                result.warnings.append(f"{student}, {problem}: {len(found)} notebooks match; checked "
                                       f"{found[0].name} ({', '.join(p.name for p in found[1:])} left out)")
            path = found[0]
            out = check_path(output, student, problem)
            sha = _sha(path)
            if not again and _current(out, path, sha):
                result.current.append(out)
                continue
            # the notebook's own folder's files go in only when it's the student's own
            files = [student_files] if student_files is not None else []
            data, errors, failure, skipped = run_check(path, kernel_name=kernel_name, timeout=timeout,
                                              files=files) if own_folder else \
                _run_alone(path, kernel_name, timeout, files)
            check = Check(student, problem, str(path), out, values=(data or {}).get("values", {}),
                          tables=(data or {}).get("tables", {}), errors=errors, failed=failure,
                          skipped_cells=skipped)
            _write(check, sha, timeout, (data or {}).get("skipped", []))
            result.written.append(check)
            if failure:
                result.warnings.append(f"{student}, {problem}: {failure}")
    return result


def _run_alone(path: Path, kernel_name, timeout, files):
    """Run a notebook that shares its folder with other students': in a
    folder of its own, without the others' files"""
    with tempfile.TemporaryDirectory(prefix="kj-check-alone-") as tmp:
        alone = Path(tmp) / path.name
        shutil.copy2(path, alone)
        return run_check(alone, kernel_name=kernel_name, timeout=timeout, files=files)


def _write(check: Check, sha: str, timeout: int, skipped: list):
    data = {
        "schema": SCHEMA,
        "generated_by": GENERATED_BY,
        "student": check.student,
        "problem": check.problem,
        "notebook": check.notebook,
        "notebook_sha256": sha,
        "checked": _dt.datetime.now().isoformat(timespec="seconds"),
        "timeout": timeout,
        "failed": check.failed,
        "errors": [vars(e) for e in check.errors],
        "skipped_cells": check.skipped_cells,
        "values": check.values,
        "tables": check.tables,
        "skipped": skipped,
    }
    check.path.parent.mkdir(parents=True, exist_ok=True)
    check.path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read_check(path) -> Check:
    """A check :func:`check_submissions` wrote"""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return Check(data.get("student", ""), data.get("problem", ""), data.get("notebook", ""), path,
                 values=data.get("values", {}), tables=data.get("tables", {}),
                 errors=[CellError(**e) for e in data.get("errors", [])], failed=data.get("failed", ""),
                 skipped_cells=data.get("skipped_cells", []))
