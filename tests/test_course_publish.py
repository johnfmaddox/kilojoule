"""kilojoule.course publish: a course file lists what students get and
when, and publishing copies it into a clone of their repository
"""

import datetime as dt
import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from kilojoule.assignments import build_problem  # noqa: E402
from kilojoule.course import main, publish, read_course_file  # noqa: E402
from kilojoule.course._publish import MANIFEST, CourseFileError  # noqa: E402

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def code(source, find=()):
    cell = {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": source}
    if find:
        cell["outputs"].append({"output_type": "display_data", "data": {"text/markdown": "..."},
                                "metadata": {"kilojoule": {"find": [
                                    {"target": t, "units": u, "line": 2} for t, u in find]}}})
    return cell


def problem(root, name):
    """A built problem folder: <name>.ipynb and what's made from it"""
    folder = root / name
    (folder / "Figures").mkdir(parents=True)
    (folder / "Figures" / "sketch.png").write_bytes(b"png")
    nb = {"cells": [md(f"# {name}\n![sketch](Figures/sketch.png)"), md("## Find\n(a) q"), md("## Solution"),
                    md("### (a) Heat rate"), code("%%kilojoule\nq = 5  #[4 find]", find=[("q", "W")])],
          "metadata": {"kernelspec": {"name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    (folder / f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    build_problem(folder, pdf=False, exports=False)
    solution = folder / "Solution" / f"{name}-Solution.ipynb"
    for suffix in (".pdf", ".html"):  # as the exports would
        solution.with_suffix(suffix).write_text(suffix, encoding="utf-8")
    return folder


def course_file(tmp_path, front, body="Welcome to the course."):
    path = tmp_path / "course" / "ME999-2027sp.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{textwrap.dedent(front).strip()}\n---\n{body}\n", encoding="utf-8")
    return path


@pytest.fixture
def course(tmp_path):
    root = tmp_path / "course"
    root.mkdir()
    problem(root / "Examples", "Wire")
    problem(root / "Homework", "Fin")
    (root / "kilojoule.toml").write_text("[profiles.me999]\n", encoding="utf-8")
    (root / "Syllabus").mkdir()
    (root / "Syllabus" / "Syllabus.pdf").write_bytes(b"%PDF")
    (root / "Syllabus" / "notes.tex").write_text("x", encoding="utf-8")
    clone = tmp_path / "ME999-2027sp"
    if shutil.which("git"):
        clone.mkdir()
        subprocess.run(["git", "init", "--quiet"], cwd=clone, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=clone, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=clone, check=True)
    path = course_file(tmp_path, """
        title: ME 999, Spring 2027
        clone: ../ME999-2027sp
        solutions: true
        contents:
          .:
            - kilojoule.toml
          Syllabus:
            - path: Syllabus
              title: .
              exclude: ["*.tex"]
          Examples:
            - Examples/Wire
          Homework:
            - path: Homework/Fin
              title: HW1 Fin
              release: 2027-02-01
              solutions: 2027-02-10
        """)
    return path, clone


def files(clone):
    return sorted(p.relative_to(clone).as_posix() for p in clone.rglob("*")
                  if p.is_file() and ".git" not in p.relative_to(clone).parts)


# ---------------------------------------------------------------- the course file


def test_a_course_file_lists_entries_by_folder_with_their_options(tmp_path):
    root = tmp_path / "course"
    problem(root, "Wire")
    path = course_file(tmp_path, """
        title: ME 999
        repo: https://github.com/someone/ME999-2027sp.git
        release: 2027-01-11
        contents:
          Examples:
            - Wire
            - path: Wire
              title: Ex1 Wire
              release: 2027-01-20
              solutions: 2027-01-27
        """)
    course = read_course_file(path)
    assert course.title == "ME 999" and course.body == "Welcome to the course."
    assert course.clone == path.parent / "ME999-2027sp"  # named after the repository, beside the file
    first, second = course.entries
    assert (first.folder, first.title, first.release, first.solutions) == ("Examples", "Wire", dt.date(2027, 1, 11),
                                                                           False)
    assert (second.title, second.release, second.solutions) == ("Ex1 Wire", dt.date(2027, 1, 20),
                                                                dt.date(2027, 1, 27))
    assert not second.released(dt.date(2027, 1, 19)) and second.released(dt.date(2027, 1, 20))
    assert not second.solutions_released(dt.date(2027, 1, 26)) and second.solutions_released(dt.date(2027, 1, 27))


@pytest.mark.parametrize("front, message", [
    ("title: x\nclone: out", "contents"),
    ("contents:\n  Examples:\n    - Wire", "repo"),
    ("clone: out\ncontents:\n  Examples:\n    - Nowhere", "doesn't exist"),
    ("clone: out\ncontents:\n  Examples:\n    - path: Wire\n      when: 2027-01-01", "when"),
    ("clone: out\ncontents:\n  Examples:\n    - path: Wire\n      release: soon", "isn't a date"),
    ("clone: out\ncontents:\n  ../outside:\n    - Wire", "inside the repository"),
    ("clone: out\ncontents:\n  Examples:\n    - title: Wire", "no `path:`"),
])
def test_what_a_course_file_cant_say_is_an_error_that_says_where(tmp_path, front, message):
    problem(tmp_path / "course", "Wire")
    with pytest.raises(CourseFileError, match=message):
        read_course_file(course_file(tmp_path, front))


# ---------------------------------------------------------------- publishing


@needs_git
def test_publishing_copies_what_is_released_and_commits(course):
    path, clone = course
    result = publish(path, on=dt.date(2027, 1, 15))
    # Student/ and, once released, Solution/; never the source or Instructor/
    assert files(clone) == [
        ".kilojoule-published.json",
        "Examples/Wire/Solution/Figures/sketch.png",
        "Examples/Wire/Solution/Wire-Solution.html",
        "Examples/Wire/Solution/Wire-Solution.ipynb",
        "Examples/Wire/Solution/Wire-Solution.md",
        "Examples/Wire/Solution/Wire-Solution.pdf",
        "Examples/Wire/Student/Figures/sketch.png",
        "Examples/Wire/Student/Wire.ipynb",
        "Examples/Wire/Student/Wire.md",
        "README.md",
        "Syllabus/Syllabus.pdf",
        "kilojoule.toml",
    ]
    assert (clone / "README.md").read_text(encoding="utf-8") == "# ME 999, Spring 2027\n\nWelcome to the course.\n"
    assert result.waiting == ["Homework/HW1 Fin (2027-02-01)"]
    assert result.commit and "Push it when you're ready" in result.report()
    log = subprocess.run(["git", "log", "--format=%s"], cwd=clone, capture_output=True, text=True).stdout
    assert log.startswith("Publish 2027-01-15:")


@needs_git
def test_homework_comes_on_its_date_and_its_solutions_on_theirs(course):
    path, clone = course
    publish(path, on=dt.date(2027, 1, 15))
    result = publish(path, on=dt.date(2027, 2, 1))
    assert "Homework/HW1 Fin/Student/Fin.ipynb" in result.added
    assert not any(p.startswith("Homework/HW1 Fin/Solution/") for p in files(clone))
    assert result.solutions_waiting == ["Homework/HW1 Fin (2027-02-10)"]
    result = publish(path, on=dt.date(2027, 2, 10))
    assert "Homework/HW1 Fin/Solution/Fin-Solution.ipynb" in result.added
    assert not result.updated and not result.removed


@needs_git
def test_publishing_again_changes_nothing_when_nothing_changed(course):
    path, clone = course
    publish(path, on=dt.date(2027, 1, 15))
    again = publish(path, on=dt.date(2027, 1, 15))
    assert not again.changed and again.commit is None


@needs_git
def test_a_file_changed_in_the_clone_is_kept_unless_overwritten(course):
    path, clone = course
    publish(path, on=dt.date(2027, 1, 15))
    (clone / "kilojoule.toml").write_text("edited by hand\n", encoding="utf-8")
    (path.parent / "kilojoule.toml").write_text("[profiles.me999]\nnew = 1\n", encoding="utf-8")
    result = publish(path, on=dt.date(2027, 1, 15))
    assert result.kept == {"kilojoule.toml": "changed in the clone since it was published"}
    assert (clone / "kilojoule.toml").read_text(encoding="utf-8") == "edited by hand\n"
    result = publish(path, on=dt.date(2027, 1, 15), overwrite=True)
    assert result.updated == ["kilojoule.toml"]
    assert "new = 1" in (clone / "kilojoule.toml").read_text(encoding="utf-8")


@needs_git
def test_a_file_no_longer_listed_is_removed_and_one_publishing_didnt_write_is_left(course):
    path, clone = course
    (clone / "Notes.md").write_text("mine\n", encoding="utf-8")
    publish(path, on=dt.date(2027, 1, 15))
    text = path.read_text(encoding="utf-8").replace("  Examples:\n    - Examples/Wire\n", "")
    path.write_text(text, encoding="utf-8")
    result = publish(path, on=dt.date(2027, 1, 15))
    assert "Examples/Wire/Student/Wire.ipynb" in result.removed
    assert not (clone / "Examples").exists()
    assert (clone / "Notes.md").read_text(encoding="utf-8") == "mine\n"
    tracked = subprocess.run(["git", "ls-files"], cwd=clone, capture_output=True, text=True).stdout.split()
    assert "Notes.md" not in tracked  # never committed by publishing


@needs_git
def test_a_dry_run_writes_nothing(course):
    path, clone = course
    result = publish(path, on=dt.date(2027, 1, 15), write=False)
    assert result.added and not result.written
    assert files(clone) == []
    assert result.report().startswith("Would publish")


def test_a_file_that_names_the_home_folder_is_reported(course, monkeypatch, tmp_path):
    path, clone = course
    home = tmp_path / "home" / "teacher"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    html = path.parent / "Examples" / "Wire" / "Solution" / "Wire-Solution.html"
    html.write_text(json.dumps({"text": f"profile from {home / 'kilojoule.toml'}"}), encoding="utf-8")
    (path.parent / "Syllabus" / "Syllabus.pdf").write_bytes(str(home).encode())  # not read: a PDF
    result = publish(path, on=dt.date(2027, 1, 15), write=False)
    named = [w for w in result.warnings if "name your home folder" in w]
    assert len(named) == 1 and "Examples/Wire/Solution/Wire-Solution.html" in named[0]
    assert "Syllabus.pdf" not in named[0] and named[0].startswith("1 published file(s)")


@needs_git
def test_a_student_version_older_than_its_solution_is_reported(course):
    path, clone = course
    source = path.parent / "Examples" / "Wire" / "Wire.ipynb"
    nb = json.loads(source.read_text(encoding="utf-8"))
    nb["cells"].append(md("A new note."))
    source.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    result = publish(path, on=dt.date(2027, 1, 15))
    assert any("changed since its student version was made" in w for w in result.warnings)


@needs_git
def test_an_assignment_file_publishes_its_problems_in_a_folder(tmp_path):
    root = tmp_path / "course"
    problem(root / "Homework", "Fin")
    problem(root / "Homework", "Rod")
    (root / "Homework" / "HW2.md").write_text(
        "---\ntitle: HW2\nproblems:\n  - Fin/Fin.ipynb\n  - Rod/Rod.ipynb\n"
        "---\nTwo problems.\n", encoding="utf-8")
    (root / "Homework" / "HW2-Worksheet.pdf").write_bytes(b"%PDF")
    (root / "Homework" / "HW2-Worksheet.json").write_text("{}", encoding="utf-8")
    path = course_file(tmp_path, """
        clone: ../out
        contents:
          Homework:
            - Homework/HW2.md
        """)
    publish(path, commit=False, lock=False)
    got = files(tmp_path / "out")
    assert "Homework/HW2/HW2-Worksheet.pdf" in got
    assert "Homework/HW2/.HW2-Worksheet.json" in got  # so the assignment's hand work finds its parts
    assert "Homework/HW2/Fin/Student/Fin.ipynb" in got and "Homework/HW2/Rod/Student/Rod.ipynb" in got
    assert not any("/Solution/" in f for f in got)  # solutions: false by default


def test_an_assignment_file_not_released_is_named_as_the_course_file_writes_it(tmp_path):
    root = tmp_path / "course"
    problem(root / "Homework" / "HW 3", "Fin")
    (root / "Homework" / "HW 3" / "HW 3.md").write_text(
        "---\ntitle: HW 3\nproblems:\n  - Fin/Fin.ipynb\n---\nOne problem.\n", encoding="utf-8")
    front = """
        clone: ../out
        contents:
          Homework:
            - path: Homework/HW 3/HW 3.md
              release: 2027-02-01
              solutions: 2027-02-17{}
        """
    result = publish(course_file(tmp_path, front.format("")), on=dt.date(2027, 1, 15), write=False)
    assert result.waiting == ["Homework/HW 3/HW 3.md (2027-02-01)"]
    result = publish(course_file(tmp_path, front.format("")), on=dt.date(2027, 2, 10), write=False)
    assert "Homework/HW 3/Fin/Student/Fin.ipynb" in result.added
    assert result.solutions_waiting == ["Homework/HW 3/HW 3.md (2027-02-17)"]
    assert "Solutions not released yet:\n  Homework/HW 3/HW 3.md (2027-02-17)" in result.report()
    # with a title, its folder in the repository has that name
    titled = course_file(tmp_path, front.format("\n              title: Homework 3"))
    assert publish(titled, on=dt.date(2027, 1, 15), write=False).waiting == ["Homework/Homework 3 (2027-02-01)"]


@needs_git
def test_publish_on_the_command_line(course, capsys):
    path, clone = course
    assert main(["publish", str(path), "--on", "2027-01-15", "--dry-run"]) == 0
    assert capsys.readouterr().out.startswith("Would publish")
    assert main(["publish", str(path.with_name("missing.md"))]) == 1
    assert "not published" in capsys.readouterr().err


def test_the_manifest_names_what_publishing_wrote(course):
    path, clone = course
    publish(path, on=dt.date(2027, 1, 15), commit=False)
    manifest = json.loads((clone / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["generated_by"] == "kilojoule.course.publish"
    assert "Examples/Wire/Student/Wire.ipynb" in manifest["files"] and "README.md" in manifest["files"]


@needs_git
def test_problem_folders_inside_a_folder_publish_as_problems(tmp_path):
    root = tmp_path / "course"
    problem(root / "Examples" / "1-Intro" / "01-Modes", "Stove")
    problem(root / "Examples" / "1-Intro" / "02-Balance", "Roof")
    (root / "Examples" / "1-Intro" / "examples.py").write_text("# build source", encoding="utf-8")
    (root / "Examples" / "1-Intro" / "README.md").write_text("# Module 1", encoding="utf-8")
    path = course_file(tmp_path, """
        clone: ../out
        contents:
          Examples:
            - path: Examples/1-Intro
              title: Module 1
              exclude: [examples.py]
              solutions: 2027-01-20
        """)
    publish(path, on=dt.date(2027, 1, 15), commit=False, lock=False)
    got = files(tmp_path / "out")
    assert "Examples/Module 1/README.md" in got and "Examples/Module 1/examples.py" not in got
    assert "Examples/Module 1/01-Modes/Stove/Student/Stove.ipynb" in got
    assert not any(f.endswith(("Stove/Stove.ipynb", "Instructor")) or "/Instructor/" in f for f in got)
    assert not any("/Solution/" in f for f in got)  # not yet: the problem rules apply inside the folder
    publish(path, on=dt.date(2027, 1, 20), commit=False, lock=False)
    got = files(tmp_path / "out")
    assert "Examples/Module 1/02-Balance/Roof/Solution/Roof-Solution.ipynb" in got
    assert not any("Rubric" in f for f in got)


# ---------------------------------------------------------------- versions


def varied_problem(root, name, letters=()):
    """A built problem folder whose given varies (x = 5, vary=5,6,7), with
    `letters` versions drawn (not run) and built"""
    from kilojoule.problems import make_version

    folder = root / name
    folder.mkdir(parents=True)
    nb = {"cells": [md(f"# {name}\nThe rod is $5\\ \\mathrm{{m}}$<!--[given x]--> long."), md("## Find\n(a) q"),
                    code("x = 5  #[vary=5,6,7]"), md("## Solution"), md("### (a) Heat rate"),
                    code("%%kilojoule\nq = x  #[4 find]", find=[("q", "W")])],
          "metadata": {"kernelspec": {"name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    (folder / f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (folder / "problem.toml").write_text(f'schema = 1\nid = "HT-09{len(name):02d}"\ntitle = "{name}"\n',
                                         encoding="utf-8")
    build_problem(folder, pdf=False, exports=False)
    for letter in letters:
        version = make_version(folder, letter, check=False)
        build_problem(version.folder, pdf=False, exports=False)
    return folder


def test_offering_letters_come_from_the_repository_name():
    from kilojoule.course._publish import offering_letter

    seen = {offering_letter(f"ME325-20{year}sp") for year in range(20, 40)}
    assert seen <= set("BCDEFGHIJKLMNOPQRSTUVWXYZ") and len(seen) > 5
    assert offering_letter("ME325-2027sp") == offering_letter("me325-2027SP")


def test_a_course_file_names_versions(tmp_path):
    from kilojoule.course._publish import offering_letter

    root = tmp_path / "course"
    varied_problem(root, "Rod")
    problem(root, "Wire")
    path = course_file(tmp_path, """
        repo: https://github.com/someone/ME999-2027sp.git
        vary: offering
        contents:
          Homework:
            - Rod
            - path: Rod
              title: Rod C
              version: c
            - path: Wire
              vary: none
        """)
    course = read_course_file(path)
    assert course.offering == offering_letter("ME999-2027sp")
    first, second, third = course.entries
    assert (first.vary, first.version, first.explicit) == (True, None, False)
    assert (second.vary, second.version, second.explicit) == (False, "C", True)
    assert (third.vary, third.version) == (False, None)


@pytest.mark.parametrize("options, message", [
    ("version: B\n      vary: offering", "not both"),
    ("vary: sometimes", "offering"),
    ("version: b2", "named by letters"),
])
def test_what_versions_a_course_file_cant_say(tmp_path, options, message):
    varied_problem(tmp_path / "course", "Rod")
    path = course_file(tmp_path, f"clone: out\ncontents:\n  Homework:\n    - path: Rod\n      {options}")
    with pytest.raises(CourseFileError, match=message):
        read_course_file(path)


def test_an_assignment_file_takes_no_version_from_the_course_file(tmp_path):
    root = tmp_path / "course"
    varied_problem(root / "Homework", "Rod")
    (root / "Homework" / "HW2.md").write_text("---\ntitle: HW2\nproblems:\n  - Rod/Rod.ipynb\n---\n",
                                              encoding="utf-8")
    path = course_file(tmp_path, "clone: out\ncontents:\n  Homework:\n    - path: Homework/HW2.md\n"
                                 "      version: B")
    with pytest.raises(CourseFileError, match="an assignment file.s versions are its own"):
        read_course_file(path)


def test_publishing_hands_out_the_offerings_version(tmp_path):
    from kilojoule.course._publish import offering_letter

    letter = offering_letter("ME999-2027sp")
    root = tmp_path / "course"
    varied_problem(root / "Homework", "Rod", letters=[letter])
    problem(root / "Examples", "Wire")
    path = course_file(tmp_path, """
        clone: ../ME999-2027sp
        solutions: true
        vary: offering
        contents:
          Homework:
            - path: Homework/Rod
              title: HW1 Rod
          Examples:
            - Examples/Wire
        """)
    result = publish(path, commit=False, lock=False)
    clone = tmp_path / "ME999-2027sp"
    got = files(clone)
    assert "Homework/HW1 Rod/Student/Rod.ipynb" in got and "Homework/HW1 Rod/Solution/Rod-Solution.ipynb" in got
    assert not any("Versions" in f or "version.toml" in f for f in got)
    drawn = json.loads((root / "Homework" / "Rod" / "Versions" / letter / "Rod.ipynb").read_text(
        encoding="utf-8"))["cells"][2]["source"]
    value = drawn.split("=")[1].split()[0]
    student = json.loads((clone / "Homework" / "HW1 Rod" / "Student" / "Rod.ipynb").read_text(encoding="utf-8"))
    statement = "".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                        for c in student["cells"] if c["cell_type"] == "markdown")
    assert value != "5" and f"${value}\\ \\mathrm{{m}}$" in statement  # the version's value, not A's
    assert "Examples/Wire/Student/Wire.ipynb" in got  # no varied givens: as written, no warning
    assert result.versions == {"Rod": letter} and f"Rod: {letter}" in result.report()
    assert not any("version" in w or "varied" in w for w in result.warnings)


def test_a_version_not_built_isnt_published(tmp_path):
    root = tmp_path / "course"
    rod = varied_problem(root, "Rod", letters=["D"])
    path = course_file(tmp_path, """
        clone: ../out
        contents:
          Homework:
            - path: Rod
              version: C
            - path: Rod
              title: Rod D
              version: D
        """)
    result = publish(path, commit=False, lock=False)
    got = files(tmp_path / "out")
    assert not any(f.startswith("Homework/Rod/") for f in got)  # never version A in its place
    assert "Homework/Rod D/Student/Rod.ipynb" in got
    assert any("version C of Rod isn't built" in w for w in result.warnings)
    notebook = rod / "Rod.ipynb"
    notebook.write_text(notebook.read_text(encoding="utf-8").replace("long.", "long and thin."), encoding="utf-8")
    result = publish(path, commit=False, lock=False)
    assert any("Rod changed since its version D was drawn" in w for w in result.warnings)


def test_course_versions_lists_and_builds_them(tmp_path, monkeypatch, capsys):
    from kilojoule.problems import _vary

    root = tmp_path / "course"
    varied_problem(root, "Rod", letters=["C"])
    path = course_file(tmp_path, """
        clone: ../out
        contents:
          Homework:
            - path: Rod
              version: C
            - path: Rod
              title: Rod D
              version: D
        """)
    assert main(["versions", str(path)]) == 1
    out = capsys.readouterr().out
    assert "Rod: version C, built" in out and "Rod: version D, not built" in out and "--build" in out
    monkeypatch.setattr(_vary, "run_version", lambda notebook, plan, **kw: _vary.RunResult())
    assert main(["versions", str(path), "--build", "--no-pdf", "--no-exports"]) == 0
    assert "Built version D of Rod" in capsys.readouterr().out
    assert main(["versions", str(path)]) == 0
