"""Grading an assignment from one folder, step by step (roadmap feature
24, step 5): a made-up class of three, by name and by copy number. The
scans are made in Python as in ``test_scan.py``; LaTeX and pandoc aren't
run."""

import csv
import json
import random
from pathlib import Path

import pytest

pypdf = pytest.importorskip("pypdf")
openpyxl = pytest.importorskip("openpyxl")
nbformat = pytest.importorskip("nbformat")
pytest.importorskip("zxingcpp")

from kilojoule import editor, settings  # noqa: E402
from kilojoule.assignments import copy_numbers  # noqa: E402
from kilojoule.grading import GradingError, new_grading, read_grading, run, status  # noqa: E402
from kilojoule.grading.__main__ import main  # noqa: E402
from kilojoule.rubric import _scores, add_students, sheet_progress, write_score_sheet  # noqa: E402
from test_handwork import _entry  # noqa: E402
from test_rubric_score import ANSWERS, RUBRIC, _cells, _set, _values  # noqa: E402
from test_rubric_check import _notebook  # noqa: E402
from test_scan import KEY, _scan, _sheet  # noqa: E402

JANE, RICK, ANN = "Doe, Jane", "Roe, Rick", "Poe, Ann"
A, B = copy_numbers(2, rng=random.Random(5))
SKETCH = """\
---
title: Sketch
---

##### (a) ( / 5 ) The diagram

- [ / 5] Axes and states
"""
PAGES = [_entry(1, "Statement", "statement"), _entry(2, "P1 (a)", "work", "a", problem=1),
         _entry(3, "P2 (a)", "work", "a", problem=2)]
COVER = _entry(4, "Cover", "cover")


def _pdf(path, pages=1, title=""):
    writer = pypdf.PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(612, 792)
    writer.add_metadata({"/Title": title})
    writer.write(str(path))


@pytest.fixture
def exam(tmp_path, monkeypatch):
    """A built exam of two problems, Pipe with a notebook and Sketch by
    hand, and nothing run that needs LaTeX, pandoc or a kernel"""
    folder = tmp_path / "course" / "Exam"
    (folder / "Pipe" / "Instructor" / "Rubric").mkdir(parents=True)
    (folder / "Pipe" / "Student").mkdir()
    _notebook(folder / "Pipe" / "Pipe.ipynb", ["x = 1"])
    (folder / "Pipe" / "Instructor" / "Rubric" / "Pipe-Rubric.md").write_text(RUBRIC, encoding="utf-8")
    (folder / "Pipe" / "Instructor" / "Pipe-Answers.toml").write_text(ANSWERS, encoding="utf-8")
    (folder / "Sketch.md").write_text(SKETCH, encoding="utf-8")
    manifest = folder / "Exam.md"
    manifest.write_text("---\ntitle: Exam\nproblems:\n  - Pipe/Pipe.ipynb\n  - Sketch.md\n---\n", encoding="utf-8")
    _map(folder)

    exported = []

    def export_pdf(filename, output, engine=None, handwork=None):
        exported.append((filename, output, handwork))
        _pdf(output, 2, Path(filename).read_text(encoding="utf-8"))

    def render(path, output=None, **kw):
        output = output or path.with_suffix(".pdf")
        _pdf(output)
        return output, []

    def run_check(path, **options):
        nb = json.loads(path.read_text(encoding="utf-8"))
        x = "".join(nb["cells"][0]["source"])
        good = {"hbar_i": _q(7.28955, "W/m**2/K"), "Re": 13225.3, "hbar_o": _q(3805.93, "W/m**2/K")}
        return {"values": _values(**(good if "right" in x else {"Re": 1.0})), "tables": {}, "skipped": []}, [], "", []

    from kilojoule.rubric import _check

    monkeypatch.setattr("kilojoule.export.export_pdf", export_pdf)
    monkeypatch.setattr("kilojoule.rubric._exporting.default_jobs", lambda: 1)  # in this process, where it's replaced
    monkeypatch.setattr(_scores, "render_rubric", render)
    monkeypatch.setattr(_check, "run_check", run_check)
    return manifest, exported


def _q(value, units):
    from kilojoule import Quantity

    return Quantity(value, units)


def _map(folder, copies=()):
    pages = [dict(e, code=f"KJ1/{KEY}/{e['page']}") for e in PAGES + ([COVER] if copies else [])]
    (folder / "Exam-Worksheet.json").write_text(json.dumps(
        {"key": KEY, "pages": pages, **({"copies": list(copies)} if copies else {})}), encoding="utf-8")


def _page(n, copy=None):
    return _sheet(f"KJ1/{KEY}/{n}", copy=copy and f"KJ1C/{KEY}/{copy}")


@pytest.fixture
def by_name(exam, tmp_path):
    """A grading folder for the class, their work in it"""
    folder = tmp_path / "ferpa" / "Exam"
    folder.mkdir(parents=True)
    (folder.parent / "Roster.csv").write_text(f'name,id\n"{JANE}",1\n"{RICK}",2\n', encoding="utf-8")
    new_grading(exam[0], folder)
    (folder / "Scans").mkdir()
    _scan(folder / "Scans" / f"{JANE}.pdf", [_page(3), _page(1), _page(2)])
    _scan(folder / "Scans" / f"{RICK} (2).pdf", [_page(1), _page(2), _page(3)])
    _notebook(folder / "Submissions" / JANE / "Pipe-1234.ipynb", ["# right"])
    _notebook(folder / "Submissions" / RICK / "Pipe.ipynb", ["# wrong"])
    return folder, exam[1]


def states(folder):
    return {s.id: s.state for s in status(folder)}


def step(folder, name):
    return next(s for s in status(folder) if s.id == name)


def mark(path):
    """Mark a packet, as a tablet app would"""
    writer = pypdf.PdfWriter(clone_from=str(path))
    writer.add_metadata({"/Marked": "yes"})
    writer.write(str(path))


# ------------------------------------------------------------ the whole way


def test_a_class_is_graded_step_by_step(by_name):
    folder, exported = by_name
    assert set(states(folder).values()) == {"todo"}
    assert "names" not in states(folder) and "link" not in states(folder)

    assert run("sort", folder).said == "Sorted 2 scans into 2 worksheets in Sorted"
    assert step(folder, "check").note == "2 notebooks"
    assert run("check", folder).said == "Ran 2 notebooks"
    assert run("check", folder).said == "Ran 0 notebooks; 2 checked before"
    assert run("sheet", folder).said == "Made Scores.xlsx for 2 students"
    assert run("score", folder).said == "Scored 3 items in Scores.xlsx"
    assert _cells(folder / "Scores.xlsx")["P1.a.1", JANE].value == 3
    done = run("combine", folder)
    assert done.said == "Made 4 PDFs in Combined" and done.warnings == []
    assert sorted(p.name for p in (folder / "Combined").iterdir()) == [
        f"{JANE}-Pipe.pdf", f"{JANE}-Sketch.pdf", f"{RICK}-Pipe.pdf", f"{RICK}-Sketch.pdf"]
    # the notebook takes the whole scan and finds its pages; Sketch gets its own
    assert [h.endswith(f"{n}.pdf") for (_, _, h), n in zip(exported, (JANE, f"{RICK} (2)"))] == [True, True]
    assert len(pypdf.PdfReader(str(folder / "Combined" / f"{JANE}-Sketch.pdf")).pages) == 1
    run("packets", folder)
    assert sorted(p.name for p in (folder / "Packets").glob("*.pdf")) == ["Pipe-Grading.pdf", "Sketch-Grading.pdf"]
    ready = states(folder)
    assert {s: ready[s] for s in ("sort", "check", "sheet", "combine", "packets")} == dict.fromkeys(
        ("sort", "check", "sheet", "combine", "packets"), "done")

    # marking
    assert step(folder, "mark").note == "0 of 2 packets" and step(folder, "enter").note == "P1: 0 of 2, P2: 0 of 2"
    mark(folder / "Packets" / "Pipe-Grading.pdf")
    assert (step(folder, "mark").note, step(folder, "mark").state) == ("1 of 2 packets", "todo")
    _set(folder / "Scores.xlsx", {("P1", RICK): 10, ("P1.a.3", JANE): 4, ("P1.b.2", JANE): 2, ("P2", JANE): 5})
    enter = step(folder, "enter")
    assert (enter.note, enter.state) == ("P1: 2 of 2, P2: 1 of 2", "todo")
    done = run("fill", folder)
    assert f"Not graded yet: {RICK}" in done.warnings and step(folder, "fill").state == "look"
    _set(folder / "Scores.xlsx", {("P2", RICK): 4})
    assert states(folder)["fill"] == "stale" and states(folder)["enter"] == "done"
    assert run("fill", folder).warnings == []
    with open(folder / "Totals.csv", newline="", encoding="utf-8-sig") as f:
        assert {r["student"]: r["total"] for r in csv.DictReader(f)} == {"possible": "19", JANE: "19", RICK: "14"}

    done = run("return", folder)
    assert done.warnings == ["Sketch-Grading.pdf has no marks on it"]
    # the rubric, the notebook's two pages, the sketch: no Checks page
    assert len(pypdf.PdfReader(str(folder / "Return" / f"{JANE}.pdf")).pages) == 4


def test_the_command_line(by_name, capsys, monkeypatch):
    folder, _ = by_name
    monkeypatch.chdir(folder)
    assert main([]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Exam, in ") and "[ ] Sort the scans  (sort): 2 scans" in out and "Mark\n" in out
    assert main(["sort"]) == 0 and "Sorted 2 scans" in capsys.readouterr().out
    assert main(["score"]) == 1 and "make the score sheet first" in capsys.readouterr().err
    assert main(["link"]) == 1 and "aren't numbered copies" in capsys.readouterr().err
    assert main(["new", str(folder / "Exam.md"), "other"]) == 1 and "doesn't exist" in capsys.readouterr().err
    assert main(["status", str(folder / "Submissions")]) == 0  # the folder above has the file


# ------------------------------------------------------------ late work, and starting again


def test_work_that_comes_late_is_added_and_scores_are_kept(by_name):
    folder, _ = by_name
    for name in ("sort", "check", "sheet", "score", "combine", "packets"):
        run(name, folder)
    (folder.parent / "Roster.csv").write_text(f'name\n"{JANE}"\n"{RICK}"\n"{ANN}"\n', encoding="utf-8")
    _notebook(folder / "Submissions" / ANN / "Pipe.ipynb", ["# right"])
    now = states(folder)
    assert (now["check"], now["sheet"], now["combine"]) == ("stale", "stale", "stale")
    assert step(folder, "sheet").lines == [f"Not in it: {ANN}"]
    assert run("check", folder).said == "Ran 1 notebook; 2 checked before"
    assert run("sheet", folder).said == f"Added {ANN} to Scores.xlsx"
    assert states(folder)["score"] == "todo"
    assert run("score", folder).said == "Scored 3 items in Scores.xlsx (3 scored before)"
    assert "2 had not changed" not in run("combine", folder).said  # one PDF made, four kept
    assert states(folder)["packets"] == "stale"
    # Ann handed in no sketch
    assert any(w == f"Nothing handed in: {ANN}, Sketch" for w in step(folder, "combine").lines)


def test_marked_packets_are_never_built_again(by_name):
    folder, _ = by_name
    for name in ("sort", "combine", "packets"):
        run(name, folder)
    run("packets", folder)  # not marked: fine
    mark(folder / "Packets" / "Pipe-Grading.pdf")
    with pytest.raises(GradingError, match="Pipe-Grading.pdf has marks already"):
        run("packets", folder)
    _notebook(folder / "Submissions" / JANE / "Pipe-1234.ipynb", ["# right again"])
    run("combine", folder)
    packets = step(folder, "packets")
    assert (packets.state, packets.run) == ("look", False) and "marked, but" in packets.note


def test_packets_marked_on_a_tablet(by_name):
    folder, _ = by_name
    for name in ("sort", "sheet", "combine", "packets"):
        run(name, folder)
    _set(folder / "Scores.xlsx", {(p, s): 1 for p in ("P1", "P2") for s in (JANE, RICK)})
    run("fill", folder)
    (folder / "Packets_Marked").mkdir()
    assert step(folder, "mark").note == "0 of 2 packets"  # an empty folder is nothing yet
    copy = folder / "Packets_Marked" / "Pipe-Grading_annotated.pdf"
    copy.write_bytes((folder / "Packets" / "Pipe-Grading.pdf").read_bytes())
    assert step(folder, "mark").note == "1 of 2 packets"
    with pytest.raises(GradingError, match="Sketch-Grading.pdf is not in Packets_Marked"):
        run("return", folder)
    (folder / "Packets_Marked" / "Sketch-Grading.pdf").write_bytes(
        (folder / "Packets" / "Sketch-Grading.pdf").read_bytes())
    assert run("return", folder).warnings == []
    copy.with_name("Pipe-Grading (1).pdf").write_bytes(copy.read_bytes())
    assert step(folder, "mark").state == "problem" and "Keep one" in step(folder, "mark").lines[0]


def test_sorting_again_forgets_a_scan_taken_away(by_name):
    folder, _ = by_name
    _scan(folder / "Scans" / "Untitled.pdf", [_page(1), _page(2)])
    assert "Not a student's name, so nobody's: Untitled.pdf. Rename them in Sorted" in run("sort", folder).warnings
    (folder / "Scans" / "Untitled.pdf").unlink()
    assert states(folder)["sort"] == "stale"
    run("sort", folder)
    assert not (folder / "Sorted" / "Untitled.pdf").exists() and (folder / "Sorted" / f"{JANE}.pdf").exists()


def test_a_stacks_worksheets_keep_the_names_they_are_given(by_name):
    folder, _ = by_name
    for scan in (folder / "Scans").iterdir():
        scan.unlink()
    _scan(folder / "Scans" / "all.pdf", [_page(1), _page(2), _page(3), _page(1), _page(2), _page(3)])
    toml = folder / "grading.toml"
    toml.write_text(toml.read_text(encoding="utf-8") + "\nstack = true\n", encoding="utf-8")
    run("sort", folder)
    (folder / "Sorted" / "all-01.pdf").rename(folder / "Sorted" / f"{RICK}.pdf")
    run("sort", folder)
    assert sorted(p.name for p in (folder / "Sorted").glob("*.pdf")) == [f"{RICK}.pdf", "all-02.pdf"]


def test_what_students_exported_themselves_is_used(by_name):
    folder, exported = by_name
    (folder / "Scans" / f"{JANE}.pdf").unlink()
    _pdf(folder / "Submissions" / JANE / "Pipe-1234.pdf", 5)
    run("combine", folder)
    assert len(pypdf.PdfReader(str(folder / "Combined" / f"{JANE}-Pipe.pdf")).pages) == 5
    assert [f for f, *_ in exported if JANE in f] == []


# ------------------------------------------------------------ by number


@pytest.fixture
def by_number(exam, tmp_path):
    _map(exam[0].parent, copies=(A, B))
    folder = tmp_path / "ferpa" / "Exam"
    (folder / "Scans").mkdir(parents=True)
    (folder / "names.txt").write_text(f"{JANE}\n{RICK}\n", encoding="utf-8")
    new_grading(exam[0], folder)
    _scan(folder / "Scans" / "class.pdf", [_page(n, copy) for copy in (A, B) for n in (4, 1, 2, 3)])
    _notebook(folder / "Submissions" / JANE / "Pipe.ipynb", ["# right", f"Copy = {A}"])
    _notebook(folder / "Submissions" / RICK / "Pipe.ipynb", ["# wrong", f"Copy = {B}"])
    return folder


def _type(folder, names):
    with open(folder / "Sorted" / "covers.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("copy", "name"), *names.items()])


def test_numbered_copies_are_graded_without_names(by_number):
    folder = by_number
    done = run("sort", folder)
    assert done.said.endswith("Next, type the names in covers.csv, from covers.pdf")
    assert step(folder, "names").note == "0 of 2"
    _type(folder, {A: JANE, B: ""})
    assert step(folder, "names").note == "1 of 2"
    done = run("check", folder)  # the other by the number typed in it
    assert done.said == "Ran 2 notebooks" and any("found Pipe.ipynb by the copy number" in w for w in done.warnings)
    _type(folder, {A: JANE, B: "Rowe, Rick"})
    names = step(folder, "names")
    assert names.state == "look" and names.lines == [f"Copy {B}: that name isn't in the class list"]
    path = str(folder / "grading.toml")
    _type(folder, {A: "", B: ""})
    shown = ask("grading.show", path=path)
    assert (shown["unnamed"], shown["names"]) == ([A, B], [JANE, RICK])
    ask("grading.name", path=path, copy=A, name=JANE)
    assert ask("grading.show", path=path)["names"] == [RICK]
    with pytest.raises(GradingError, match=f"{JANE} has copy {A} already"):
        ask("grading.name", path=path, copy=B, name=JANE)
    covers = folder / "Sorted" / "covers.csv"
    covers.write_text(f"copy,name\n{A},{JANE}\n{B},{RICK}\n", encoding="utf-8")  # typed without quotes
    run("sort", folder)  # the names are kept
    assert step(folder, "names").state == "done"
    for name in ("check", "sheet", "score", "combine", "packets"):
        run(name, folder)
    text = "\n".join(p.extract_text() for p in pypdf.PdfReader(str(folder / "Packets" / "Pipe-Grading.pdf")).pages)
    assert A in text and "Doe" not in text and "Jane" not in text
    _set(folder / "Scores.xlsx", {("P1.a.3", A): 0, ("P1.b.2", A): 0, ("P2", A): 1, ("P1", B): 2, ("P2", B): 2})
    for name in ("fill", "return", "link"):
        run(name, folder)
    with open(folder / "Totals-Names.csv", newline="", encoding="utf-8-sig") as f:
        assert [(r["name"], r["total"]) for r in csv.DictReader(f)][1:] == [(JANE, "9"), (RICK, "4")]
    assert sorted(p.name for p in (folder / "Return_Named").iterdir()) == [f"{JANE}.pdf", f"{RICK}.pdf"]
    # with the cover first
    assert len(pypdf.PdfReader(str(folder / "Return_Named" / f"{JANE}.pdf")).pages) == \
        len(pypdf.PdfReader(str(folder / "Return" / f"{A}.pdf")).pages) + 1


# ------------------------------------------------------------ the file


def test_a_grading_file_is_checked(exam, tmp_path):
    folder = tmp_path / "g"
    folder.mkdir()
    with pytest.raises(GradingError, match="There's no grading.toml"):
        read_grading(folder)
    path = new_grading(exam[0], folder)
    assert read_grading(folder).name == "Exam" and "# students" in path.read_text(encoding="utf-8")
    with pytest.raises(GradingError, match="is there already"):
        new_grading(exam[0], folder)
    with pytest.raises(GradingError, match="no problems:"):
        new_grading(exam[0].parent / "Sketch.md", tmp_path / "h")
    path.write_text('assignment = "../nowhere.md"\nstudent = "x"\nnotebooks = "a.ipynb"\ntimeout = "a"\n',
                    encoding="utf-8")
    with pytest.raises(GradingError) as error:
        read_grading(folder)
    for said in ("doesn't exist", "Did you mean 'students'?", "needs {student}", "a number of seconds"):
        assert said in str(error.value)
    # and by the settings checks, where each mistake is
    assert [f.start[0] for f in settings.check(path)] == [0, 1, 2, 3]
    assert settings.check(path, f"assignment = '{exam[0].as_posix()}'\nstudents = 'none.csv'\n")[0].severity == "warning"
    assert {i["label"] for i in settings.complete(path, "", 0, 0)} >= {"assignment", "students", "notebooks"}


def test_a_problem_by_itself(exam, by_name):
    folder, _ = by_name
    toml = folder / "grading.toml"
    toml.write_text(toml.read_text(encoding="utf-8").replace("Exam/Exam.md", "Exam/Pipe"), encoding="utf-8")
    grading = read_grading(folder)
    assert (grading.name, grading.labels) == ("Pipe", ["Pipe"]) and grading.rubric.name == "Pipe-Rubric.md"
    for name in ("check", "sheet", "score"):
        run(name, folder)
    assert _cells(folder / "Scores.xlsx")["P1.a.1", JANE].value == 3


def test_an_assignment_not_built_yet(by_name, exam):
    folder, _ = by_name
    (exam[0].parent / "Pipe" / "Instructor" / "Rubric" / "Pipe-Rubric.md").unlink()
    sheet = step(folder, "sheet")
    assert sheet.state == "problem" and sheet.lines == ["Build it first. There's no rubric for Pipe"]
    with pytest.raises(GradingError, match="rubric"):
        run("sheet", folder)


def test_a_sheet_open_in_excel_is_left_alone(by_name):
    folder, _ = by_name
    run("sheet", folder)
    run("check", folder)
    (folder / "~$Scores.xlsx").write_bytes(b"")
    for name in ("sheet", "score"):
        with pytest.raises(GradingError, match="open in Excel"):
            run(name, folder)


def test_a_folder_in_a_repository_is_warned_about(by_name):
    from kilojoule.grading._status import status_text

    folder, _ = by_name
    assert "repository" not in status_text(folder).split("\n")[1]
    (folder.parent / ".git").mkdir()
    assert "Take care: this folder is in the repository" in status_text(folder)


def ask(method, **params):
    return editor.METHODS[method](editor.Session(), **params)


def test_the_editor_is_told_how_grading_stands(exam, by_name, tmp_path):
    folder, _ = by_name
    path = str(folder / "grading.toml")
    assert ask("grading.files", folder=str(folder / "Submissions"))["files"] == [path]
    assert ask("grading.files", folder=str(tmp_path))["files"] == [path]
    shown = ask("grading.show", path=path)
    assert (shown["name"], shown["numbered"], shown["repository"], shown["findings"]) == ("Exam", False, None, [])
    assert [g["label"] for g in shown["groups"]] == ["Get it ready", "Mark", "Give it back"]
    sort = shown["groups"][0]["steps"][0]
    assert (sort["id"], sort["state"], sort["note"], sort["covers"]) == ("sort", "todo", "2 scans", [str(folder / "Sorted")])
    json.dumps(shown)
    (folder / "grading.toml").write_text("assignment = 3\n", encoding="utf-8")
    shown = ask("grading.show", path=path)
    assert shown["groups"] == [] and len(shown["findings"]) == 1
    made = ask("grading.new", assignment=str(exam[0]), folder=str(tmp_path / "ferpa" / "Again"))["path"]
    assert 'students = "../Roster.csv"' in Path(made).read_text(encoding="utf-8")


# ------------------------------------------------------------ the parts


def test_students_are_added_to_a_sheet_and_progress_is_counted(tmp_path):
    rubric, sheet = tmp_path / "Pipe-Rubric.md", tmp_path / "Scores.xlsx"
    rubric.write_text(RUBRIC, encoding="utf-8")
    write_score_sheet(rubric, [JANE], sheet)
    _set(sheet, {("P1.a.1", JANE): 2})
    assert add_students(rubric, [JANE, RICK], sheet) == [RICK] and add_students(rubric, [RICK], sheet) == []
    cells = _cells(sheet)
    assert cells["P1.a.1", JANE].value == 2 and cells["P1.a.1", RICK].value is None
    assert cells["P1", RICK].fill.start_color.rgb == cells["P1", JANE].fill.start_color.rgb
    progress = sheet_progress(rubric, sheet)
    assert str(progress) == "P1: 0 of 2" and progress.started == {"P1": [JANE]} and not progress.complete
    _set(sheet, {("P1", RICK): 9, ("P1.a.2", JANE): 0, ("P1.a.3", JANE): 0, ("P1.b", JANE): 5})
    assert sheet_progress(rubric, sheet).complete
