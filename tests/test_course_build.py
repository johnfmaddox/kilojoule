"""How builds stand, building what a course file publishes, and checking
course and assignment files as they're written (roadmap feature 24, step 5)"""

import datetime as dt
import json
import subprocess
import textwrap

import pytest

pytest.importorskip("yaml")

from kilojoule import editor, settings  # noqa: E402
from kilojoule._course_build import course_items, course_status, find_course_files  # noqa: E402
from kilojoule._course_publish import read_course_file  # noqa: E402
from kilojoule.assignments import build_assignment, build_problem, problem_status  # noqa: E402
from kilojoule.assignments._record import RECORD, assignment_status  # noqa: E402
from kilojoule.course import build, main, publish  # noqa: E402
from test_course_publish import course, course_file, needs_git, problem  # noqa: E402, F401

FAST = {"pdf": False, "exports": False}


@pytest.fixture
def made(tmp_path, monkeypatch):
    """A problem whose build left nothing out, as far as its record says"""
    folder = problem(tmp_path, "Wire")
    settle(folder)
    return folder


def settle(folder):
    """Tests skip the PDF and the exports, which its record says"""
    record = folder / "Instructor" / RECORD
    data = json.loads(record.read_text(encoding="utf-8"))
    data["skipped"] = []
    record.write_text(json.dumps(data), encoding="utf-8")


def ask(method, **params):
    return editor.METHODS[method](editor.Session(), **params)


# ---------------------------------------------------------------- how a build stands


def test_a_build_without_everything_says_what_it_left_out(tmp_path):
    folder = problem(tmp_path, "Wire")
    status = problem_status(folder)
    assert status.state == "stale" and "made without" in status.why
    assert set(status.files) >= {"source", "student version", "solution", "solution PDF"}


def test_a_built_problem_is_current_until_a_file_it_used_changes(made):
    status = problem_status(made)
    assert status.current and status.when and status.why == ""
    (made / "Figures" / "sketch.png").write_bytes(b"another")
    status = problem_status(made)
    assert status.state == "stale" and status.why == "sketch.png changed"
    (made / "Figures" / "sketch.png").write_bytes(b"png")
    assert problem_status(made).current  # by what's in it, not its time


def test_a_missing_output_and_a_changed_source_are_said(made):
    (made / "Solution" / "Wire-Solution.ipynb").unlink()
    assert problem_status(made).why == "Wire-Solution.ipynb is missing"
    source = made / "Wire.ipynb"
    source.write_text(source.read_text(encoding="utf-8").replace("q = 5", "q = 6"), encoding="utf-8")
    assert problem_status(made).why == "Wire.ipynb changed"


def test_a_problem_built_before_there_was_a_record(made):
    (made / "Instructor" / RECORD).unlink()
    assert problem_status(made).current
    source = made / "Wire.ipynb"
    source.write_text(source.read_text(encoding="utf-8").replace("q = 5", "q = 6"), encoding="utf-8")
    assert problem_status(made).state == "stale"


def test_a_problem_never_built(tmp_path):
    folder = tmp_path / "New"
    folder.mkdir()
    (folder / "New.ipynb").write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    status = problem_status(folder)
    assert (status.state, str(status)) == ("missing", "New: not built")


def test_an_assignment_is_out_of_date_when_a_problem_is_built_by_itself(tmp_path):
    folder = problem(tmp_path, "Wire")
    manifest = tmp_path / "HW1.md"
    manifest.write_text("---\ntitle: HW1\nproblems:\n  - Wire\n---\nHi\n", encoding="utf-8")
    assert assignment_status(manifest).state == "missing"
    build_assignment(manifest, pdf=False)
    record = tmp_path / ".HW1-Build.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    assert data["skipped"]
    data["skipped"] = []
    record.write_text(json.dumps(data), encoding="utf-8")
    status = assignment_status(manifest)
    assert status.current and [p.name for p in status.problems] == ["Wire"]
    student = folder / "Student" / "Wire.ipynb"
    student.write_text(student.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert assignment_status(manifest).why == "Wire built again since"
    manifest.write_text("---\ntitle: HW1\nproblems:\n  - Wore\n---\nHi\n", encoding="utf-8")
    assert assignment_status(manifest).state == "error"


# ---------------------------------------------------------------- course build


@needs_git
def test_course_build_builds_only_what_is_out_of_date(course, capsys):  # noqa: F811
    path, _ = course
    root = path.parent
    assert [i.name for i in course_items(read_course_file(path))] == ["Wire", "Fin"]
    settle(root / "Examples" / "Wire")
    assert main(["build", str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "1 of 2 to build" in out and "Fin: out of date (made without" in out and "Wire" not in out
    done = build(path, quiet=True, **FAST)
    assert [item.name for item, *_ in done] == ["Fin"]
    settle(root / "Homework" / "Fin")
    assert main(["build", str(path), "--no-pdf", "--no-exports"]) == 0
    assert "Everything is up to date." in capsys.readouterr().out
    assert [item.name for item, *_ in build(path, everything=True, quiet=True, **FAST)] == ["Wire", "Fin"]


@needs_git
def test_course_build_goes_on_past_one_that_fails(course, capsys):  # noqa: F811
    path, _ = course
    (path.parent / "Examples" / "Wire" / "Wire.ipynb").write_text("not a notebook", encoding="utf-8")
    assert main(["build", str(path), "--no-pdf", "--no-exports"]) == 1
    out = capsys.readouterr().out
    assert "not built: " in out and "1 built, 1 not: Wire" in out


@needs_git
def test_the_records_are_not_published(course):  # noqa: F811
    path, clone = course
    publish(path, on=dt.date(2027, 3, 1))
    assert not [p for p in clone.rglob("*") if "build.json" in p.name.lower()]


# ---------------------------------------------------------------- how a course stands


@needs_git
def test_course_status_gives_what_is_coming_and_how_the_clone_stands(course):  # noqa: F811
    path, clone = course
    status = course_status(path, on=dt.date(2027, 1, 15))
    assert [(d.isoformat(), what, e.title) for d, what, e in status["coming"]] == [
        ("2027-02-01", "files", "HW1 Fin"), ("2027-02-10", "solutions", "HW1 Fin")]
    assert status["publish"].added and not (clone / "Examples").exists()  # nothing written
    assert status["clone"].exists and status["clone"].remote == "" and status["clone"].ahead is None
    assert status["clone"].empty

    web = path.parent.parent / "web.git"
    subprocess.run(["git", "init", "--quiet", "--bare", str(web)], check=True)
    git = lambda *a: subprocess.run(["git", "-C", str(clone), *a], check=True, capture_output=True)  # noqa: E731
    git("remote", "add", "origin", str(web))
    publish(path, on=dt.date(2027, 1, 15), lock=False)
    git("push", "--set-upstream", "origin", "HEAD")
    now = course_status(path, on=dt.date(2027, 1, 15))["clone"]
    assert (now.ahead, now.behind, now.empty) == (0, 0, False) and now.remote
    publish(path, on=dt.date(2027, 2, 5), lock=False)
    assert course_status(path, on=dt.date(2027, 2, 5))["clone"].ahead == 1


def test_course_files_are_found_around_a_folder(tmp_path):
    top = tmp_path / "ME999"
    inner = top / "Homework" / "Fin"
    inner.mkdir(parents=True)
    for place in (top / "a.md", top / "Homework" / "b.md"):
        place.write_text("---\nclone: out\ncontents:\n  .: []\n---\n", encoding="utf-8")
    (top / "notes.md").write_text("contents: no\n", encoding="utf-8")
    names = lambda folder: [p.name for p in find_course_files(folder)]  # noqa: E731
    assert names(inner) == ["b.md", "a.md"]  # nearest first
    assert names(top) == ["a.md", "b.md"]


# ---------------------------------------------------------------- checking them


def found(path, text):
    return [(f.severity, f.start[0] + 1, f.message) for f in settings.check(path, textwrap.dedent(text).lstrip())]


def test_every_mistake_in_a_course_file_is_found_where_it_is(tmp_path):
    problem(tmp_path, "Wire")
    findings = found(tmp_path / "c.md", """
        ---
        title: Try
        clone: out
        solution: true
        contents:
          Examples:
            - Wire
            - Wore
            - path: Wire
              title: Again
              release: 2027-02-10
              solutions: 2027-02-01
            - path: Wire
              title: Third
              relase: 2027-02-01
        ---
        Hi
        """)
    assert [f[:2] for f in findings] == [("warning", 4), ("error", 8), ("warning", 12), ("error", 15)]
    assert "Did you mean solutions" in findings[0][2]
    assert "Wore doesn't exist" in findings[1][2]
    assert "before the release" in findings[2][2]
    assert "relase" in findings[3][2]


def test_every_mistake_in_an_assignment_file_is_found_where_it_is(tmp_path):
    problem(tmp_path, "Wire")
    findings = found(tmp_path / "e.md", """
        ---
        title: Exam
        copies: many
        apendix: x.pdf
        problems:
          - Wire
          - Wore
        ---
        """)
    assert [f[:2] for f in findings] == [("error", 3), ("warning", 4), ("error", 7)]
    assert found(tmp_path / "e.md", "---\nproblems:\n  - Wire\n---\n") == []


def test_yaml_that_can_not_be_read_and_other_markdown(tmp_path):
    [(severity, line, message)] = found(tmp_path / "c.md", "---\nclone: out\ncontents:\n  a: [b: c\n---\n")
    assert severity == "error" and line >= 4 and "valid YAML" in message
    for text in ("---\ntitle: Notes\n---\ncontents\n", "Just text\n"):
        with pytest.raises(ValueError, match="isn't a course file"):
            found(tmp_path / "n.md", text)


# ---------------------------------------------------------------- what the editor is told


def test_the_editor_is_told_how_a_notebook_and_its_assignment_stand(made, tmp_path):
    (tmp_path / "HW1.md").write_text("---\ntitle: HW1\nproblems:\n  - Wire\n---\n", encoding="utf-8")
    for file in (made / "Wire.ipynb", made / "Student" / "Wire.ipynb"):
        now = ask("build.show", path=str(file))
        assert now["problem"]["state"] == "built" and now["varied"] is False
        assert [a["name"] for a in now["assignments"]] == ["HW1"]
    now = ask("build.show", path=str(tmp_path / "HW1.md"))
    assert now["problem"] is None and now["assignments"][0]["problems"][0]["name"] == "Wire"
    loose = tmp_path / "other" / "x.ipynb"
    loose.parent.mkdir()
    for name in ("x.ipynb", "y.ipynb"):
        loose.with_name(name).write_text((made / "Wire.ipynb").read_text(encoding="utf-8"), encoding="utf-8")
    now = ask("build.show", path=str(loose))
    assert now["problem"] is None and now["folder"] is None
    loose.with_name("y.ipynb").unlink()
    assert ask("build.show", path=str(loose))["folder"] == str(loose.parent)  # alone: it can be built as one
    json.dumps(now)


@needs_git
def test_the_editor_is_told_how_a_course_stands(course):  # noqa: F811
    path, clone = course
    assert ask("course.files", folder=str(path.parent / "Homework"))["files"] == [str(path)]
    items = ask("course.builds", path=str(path))["items"]
    assert [(i["name"], i["folder"], i["assignment"]) for i in items] == [
        ("Wire", "Examples", False), ("Fin", "Homework", False)]
    now = ask("course.publishing", path=str(path), on="2027-01-15")
    json.dumps(now)
    assert now["clone"]["folder"] == str(clone) and now["added"]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [lines[c["line"]].strip() for c in now["coming"]] == ["release: 2027-02-01", "solutions: 2027-02-10"]
