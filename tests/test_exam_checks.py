"""A problem that's only for exams gives students no answer checks unless
it's asked to (roadmap feature 24, D207)"""

import json
import shutil

import pytest

from kilojoule.assignments import assignment_status, build_assignment, build_problem, problem_status
from kilojoule.assignments.__main__ import main
from kilojoule.assignments._layout import default_checks
from kilojoule.assignments._record import RECORD
from test_problem_folder import code, md, notebook

needs_pandoc = pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc")
FAST = {"pdf": False, "exports": False}


def problem(where, name, kind=None):
    folder = where / name
    folder.mkdir()
    (folder / f"{name}.ipynb").write_text(json.dumps(notebook(
        md(f"# {name}\n\nFind the power."), md("## Solution"),
        code("%%kilojoule\nWdot = 12.5  #[2 find] The power", find=[("Wdot", "kW")]))), encoding="utf-8")
    if kind is not None:
        (folder / "problem.toml").write_text(f'schema = 1\nid = "HT-0001"\ntitle = "{name}"\nkind = {kind}\n', encoding="utf-8")
    return folder


def checked(folder):
    """Whether students can check their answers: the hashes and the cells, which go together"""
    (student,) = (folder / "Student").glob("*.ipynb")
    cells = "check_solutions" in student.read_text(encoding="utf-8")
    assert (folder / "Student" / ".solution_hashes").is_file() == cells
    return cells


def status(folder):
    """How it stands, less the PDFs the tests skip"""
    record = folder / "Instructor" / RECORD
    record.write_text(json.dumps({**json.loads(record.read_text(encoding="utf-8")), "skipped": []}), encoding="utf-8")
    return problem_status(folder)


@pytest.mark.parametrize("kind, default", [
    ('["exam"]', "none"), ('"exam"', "none"), ('["homework"]', "find"), ('["homework", "exam"]', "find"),
    ("[]", "find"), (None, "find")])
def test_only_an_exam_problem_has_no_checks(tmp_path, kind, default):
    folder = problem(tmp_path, "Turbine", kind)
    assert default_checks(folder / "Turbine.ipynb") == default
    version = folder / "Versions" / "B"  # a version's is its problem's
    version.mkdir(parents=True)
    assert default_checks(version / "Turbine.ipynb") == default


def test_a_build_goes_by_the_kind_unless_it_is_told(tmp_path):
    folder = problem(tmp_path, "Turbine", '["exam"]')
    result = build_problem(folder, **FAST)
    assert not checked(folder) and "no answer checks for students" in result.report()
    assert (folder / "Solution" / ".solution_hashes").is_file()
    assert "no answer checks" not in build_problem(folder, checks="find", **FAST).report()
    assert checked(folder) and status(folder).current  # it was asked for
    assert main(["build", str(folder), "--no-pdf", "--no-exports"]) == 0
    assert not checked(folder)


def test_a_file_that_cannot_be_read_stops_the_build(tmp_path, capsys):
    folder = problem(tmp_path, "Turbine", '["exam"')
    assert main(["build", str(folder), "--no-pdf", "--no-exports"]) == 1
    assert "whether it's an exam problem" in capsys.readouterr().out and not (folder / "Student").exists()


def test_a_changed_kind_puts_the_build_out_of_date(tmp_path):
    folder = problem(tmp_path, "Turbine", '["homework"]')
    build_problem(folder, **FAST)
    assert checked(folder) and status(folder).current
    file = folder / "problem.toml"
    file.write_text(file.read_text(encoding="utf-8").replace("homework", "exam"), encoding="utf-8")
    assert status(folder).state == "stale" and "students can check its answers" in status(folder).why
    # built before the record said what students can check
    record = folder / "Instructor" / RECORD
    old = json.loads(record.read_text(encoding="utf-8"))
    del old["checks"]
    record.write_text(json.dumps(old), encoding="utf-8")
    assert status(folder).state == "stale"
    build_problem(folder, **FAST)
    assert not checked(folder) and status(folder).current


@needs_pandoc
def test_an_assignment_goes_by_each_problem_unless_its_file_says(tmp_path):
    exam, homework = problem(tmp_path, "Turbine", '["exam"]'), problem(tmp_path, "Pump", '["homework"]')
    file = tmp_path / "Exam 1-Rubric.md"

    def build(problems, more=""):
        listed = "".join(f"  - {p.name}\n" for p in problems)
        file.write_text(f"---\ntitle: Exam 1\nproblems:\n{listed}{more}---\n", encoding="utf-8")
        return [w for w in build_assignment(file, pdf=False).warnings if "answer checks" in w]

    assert build([exam]) == [] and not checked(exam)
    (warning,) = build([exam, homework])
    assert "Turbine" in warning and "Pump" not in warning
    assert not checked(exam) and checked(homework)
    assert build([exam, homework], "checks: find\n") == [] and checked(exam) and checked(homework)
    assert build([exam, homework], "checks: none\n") == [] and not checked(exam) and not checked(homework)


@needs_pandoc
def test_a_changed_kind_puts_the_assignment_out_of_date(tmp_path):
    folder = problem(tmp_path, "Turbine", '["homework"]')
    file = tmp_path / "Exam 1-Rubric.md"
    file.write_text("---\ntitle: Exam 1\nproblems:\n  - Turbine\n---\n", encoding="utf-8")
    build_assignment(file, pdf=False)
    record = tmp_path / ".Exam 1-Build.json"
    record.write_text(json.dumps({**json.loads(record.read_text(encoding="utf-8")), "skipped": []}), encoding="utf-8")
    assert assignment_status(file).current, assignment_status(file)
    toml = folder / "problem.toml"
    toml.write_text(toml.read_text(encoding="utf-8").replace("homework", "exam"), encoding="utf-8")
    assert "Turbine: it's an exam problem" in assignment_status(file).why
