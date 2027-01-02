"""kilojoule.homework: checking a notebook and making the files to turn in,
from a copy run in its own kernel"""

import json
import re

import nbformat
import pytest

from kilojoule import homework
from kilojoule import solution_hash as sh
from kilojoule.assignments._student import _content_hash
from kilojoule.units import Quantity

SETUP = "import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup('heat transfer', quiet=True)"
#: right, right to one figure, not right, a placeholder, never assigned
WORK = "Q = qty(5, 'W')\nT_1 = qty(301, 'K')\nm = qty(2, 'kg')\nh = ..."
PIXEL = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


def write(path, cells, handed_out=False, **metadata):
    """A notebook of code cells, and Markdown ones (starting with ``#`` or
    ``!``); `handed_out`: as kiloJoule hands one out, so not started"""
    path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbformat.v4.new_notebook()
    nb.cells = [(nbformat.v4.new_markdown_cell if c.startswith(("# ", "## ", "![")) else nbformat.v4.new_code_cell)(c)
                for c in cells]
    nb.metadata["kilojoule"] = metadata
    if handed_out:
        nb.metadata["kilojoule"]["cells_sha256"] = _content_hash(nb)
    nbformat.write(nb, path)
    return path


def answers(folder, monkeypatch):
    """The answers to check a notebook in `folder` against"""
    with monkeypatch.context() as m:
        m.chdir(folder)
        for name, value in {"Q": Quantity(5, "W"), "T_1": Quantity(304, "K"), "m": Quantity(3, "kg"),
                            "h": Quantity(4, "m"), "z": Quantity(1, "m")}.items():
            sh.store_solution(name, value=value, namespace={}, sigfigs=3)


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    """A notebook with its pictures and answers, partly done"""
    path = write(tmp_path / "HW1" / "Fin.ipynb", [
        "# Fin", "![pixel](pixel.png)", SETUP, WORK, "", "1/0", "kj.check_solutions(['Q', 'm'])",
        "from kilojoule.export import export_html\nexport_html()"])
    import base64

    (path.parent / "pixel.png").write_bytes(base64.b64decode(PIXEL))
    answers(path.parent, monkeypatch)
    return path


def test_check_says_what_stops_and_which_answers_are_right(notebook, capsys):
    before = notebook.read_bytes()
    assert homework.main(["check", str(notebook)]) == 0
    said = capsys.readouterr().out
    assert "1 cell stopped with an error:\n    cell [3] (1/0): ZeroDivisionError: division by zero" in said
    assert "Answers: 1 of 5 right" in said
    kinds = dict(re.findall(r"^    (\w+)  .*?  +(right|close|not right|still to do)", said, re.M))
    assert kinds == {"Q": "right", "T_1": "close", "m": "not right", "h": "still to do", "z": "still to do"}
    # the notebook is as it was, and its export cell didn't run
    assert notebook.read_bytes() == before
    assert not list(notebook.parent.glob("*.html")) and not list(notebook.parent.glob("*kj-export*"))


def test_status_follows_the_notebook(notebook):
    now = homework.status(notebook)
    assert (now["name"], now["started"], now["check"], now["export"]) == ("Fin", True, None, None)
    homework.check(notebook, quiet=True)
    check = homework.status(notebook)["check"]
    assert (check["errors"], check["right"], check["answers"], check["current"]) == (1, 1, 5, True)
    nb = nbformat.read(notebook, as_version=4)
    nb.cells[3].outputs = [nbformat.v4.new_output("stream", text="run in the editor")]
    nbformat.write(nb, notebook)
    assert homework.status(notebook)["check"]["current"]  # running it isn't changing it
    nb.cells[5].source = "1/1"
    nbformat.write(nb, notebook)
    assert not homework.status(notebook)["check"]["current"]


def test_export_makes_the_files_to_turn_in(notebook, capsys):
    result = homework.export(notebook)
    folder = notebook.parent / "Submission"
    assert result.folder == folder and [f.name for f in result.files] == ["Fin.ipynb", "Fin.html"]
    assert sorted(p.name for p in folder.iterdir()) == ["Fin.html", "Fin.ipynb"]
    assert "To turn in, in " in capsys.readouterr().out
    page = (folder / "Fin.html").read_text(encoding="utf-8")
    assert "<title>Fin</title>" in page
    assert "pixel.png" not in page and f"data:image/png;base64,{PIXEL}" in page.replace("\n", "")  # one file to send
    ran = nbformat.read(folder / "Fin.ipynb", as_version=4)
    assert len(ran.cells) == 8 and ran.cells[5].outputs[0].ename == "ZeroDivisionError"
    assert "tags" not in ran.cells[-1].metadata and not ran.cells[-1].outputs
    # what's left beside the notebook is only the folder
    assert {p.name for p in notebook.parent.iterdir()} == {
        "Fin.ipynb", "pixel.png", ".solution_hashes", ".ipynb_checkpoints", "Submission"}
    now = homework.status(notebook)
    assert now["check"]["current"] and now["export"]["current"]  # exporting checks it too
    assert not homework.status(notebook, format="both")["export"]["current"]
    (folder / "Fin.html").unlink()
    assert not homework.status(notebook)["export"]["current"]


def test_code_is_shown_when_asked_for(tmp_path):
    path = write(tmp_path / "A.ipynb", ["marker = 12345"])
    homework.export(path, quiet=True)
    assert "12345" not in (tmp_path / "Submission" / "A.html").read_text(encoding="utf-8")
    homework.export(path, show_code=True, quiet=True)
    assert "12345" in (tmp_path / "Submission" / "A.html").read_text(encoding="utf-8")


def test_the_page_has_the_style_the_notebook_sets_unless_another_is_asked_for(tmp_path):
    path = write(tmp_path / "A.ipynb", [
        SETUP.replace("quiet=True", "quiet=True, display={'export_style': 'publication'}"),
        "%%kilojoule\nL = qty('2.0 m') #[box]"])
    pages = {}
    for style in (None, "current"):
        homework.export(path, style=style, quiet=True)
        pages[style] = (tmp_path / "Submission" / "A.html").read_text(encoding="utf-8")
    assert r"2.0{\color{gray}{0}}" in pages["current"] and r"\boxed{" in pages["current"]
    assert r"\left(2.00 \pm 0.06\right)\ \mathrm{m}" in pages[None] and r"\boxed{" not in pages[None]


def test_a_cell_tagged_to_be_skipped_is(tmp_path):
    path = write(tmp_path / "A.ipynb", ["1/0"])
    nb = nbformat.read(path, as_version=4)
    nb.cells[0].metadata["tags"] = ["skip-execution"]
    nbformat.write(nb, path)
    checked, = homework.check(path, quiet=True)
    assert checked.errors == [] and checked._nb.cells[0].metadata["tags"] == ["skip-execution"]


def test_a_cell_that_never_ends_is_stopped(tmp_path):
    path = write(tmp_path / "A.ipynb", ["while True: pass", "x = 1"])
    checked, = homework.check(path, timeout=3, quiet=True)
    assert "stopped after 3 s" in str(checked.errors[0])


def test_a_cell_that_waits_too_long_is_stopped(tmp_path):
    """It can't be interrupted until the wait is over, and by then its
    error message has been given up on"""
    path = write(tmp_path / "A.ipynb", ["import time; time.sleep(12)", "x = 1"])
    checked, = homework.check(path, timeout=3, quiet=True)
    assert [str(error).endswith("stopped after 3 s") for error in checked.errors[:1]] == [True]


def test_an_assignment_goes_in_one_folder(tmp_path, capsys):
    folder = tmp_path / "HW2"
    write(folder / "Fin" / "Student" / "Fin.ipynb", ["x = 1"])
    write(folder / "Fin" / "Solution" / "Fin-Solution.ipynb", ["1/0"])
    write(folder / "Fin" / "Student" / "Fin (mine).ipynb", ["1/0"])
    rod = write(folder / "Rod" / "Student" / "Rod.ipynb", ["x = ..."], handed_out=True)
    assert homework.status(rod)["assignment"] is None
    (folder / "HW2-Worksheet.pdf").write_bytes(b"%PDF")
    assert homework.status(rod) == {"name": "Rod", "started": False, "check": None, "export": None,
                                    "assignment": str(folder), "format": "html", "trouble": None, "turn_in": None}
    result = homework.export(folder)
    assert sorted(p.name for p in (folder / "Submission").iterdir()) == ["Fin.html", "Fin.ipynb"]
    assert [p.name for p in result.left_out] == ["Rod.ipynb"]
    assert "you haven't started them:\n  Rod.ipynb" in capsys.readouterr().out
    # what was exported isn't an assignment's notebook the next time
    assert len(homework.check(folder, quiet=True)) == 1


def test_two_notebooks_of_one_name_arent_mixed(tmp_path):
    for version in "AB":
        write(tmp_path / f"Version {version}" / "Fin.ipynb", ["x = 1"])
    with pytest.raises(homework.HomeworkError, match="two notebooks named Fin.ipynb"):
        homework.export(tmp_path)


def test_hand_work_goes_in_by_its_page_map(tmp_path, monkeypatch):
    pytest.importorskip("pypdfium2")
    from test_handwork import _entry, _pdf

    own = [_entry(1, "Statement", "statement"), _entry(2, "(a)", "work", "a")]
    cells = ["# Rod", "## (a) Rate", "x = 1"]
    folder = tmp_path / "HW2"
    # saved, as students are told to, under a name of their own
    path = write(folder / "Rod" / "Student" / "Rod-Doe.ipynb", cells, worksheet={"problem": None, "pages": own},
                 generated_from={"notebook": "Rod.ipynb"})
    result = homework.export(path, handwork=_pdf(tmp_path / "rod.pdf", 2), quiet=True)
    assert result.messages == []
    page = result.files[1].read_text(encoding="utf-8")
    assert "Hand work (a)" in page
    assert homework.status(path, handwork=tmp_path / "rod.pdf")["export"]["current"]
    assert not homework.status(path)["export"]["current"]  # made with hand work, wanted without
    # the assignment's worksheet has every problem's pages: its map says which are this one's
    pages = [_entry(1, "Cover", "cover"), _entry(2, "P1 (a)", "work", "a", problem=1),
             _entry(3, "P2 Statement", "statement", problem=2), _entry(4, "P2 (a)", "work", "a", problem=2)]
    (folder / ".HW2-Worksheet.json").write_text(json.dumps({"pages": pages, "problems": [
        {"number": 1, "notebook": "Fin/Fin.ipynb"}, {"number": 2, "notebook": "Rod/Rod.ipynb"}]}))
    result = homework.export(path, handwork=_pdf(tmp_path / "all.pdf", 4), quiet=True)
    assert result.messages == []
    # and a PDF that's neither goes at the start, with a note
    result = homework.export(path, handwork=_pdf(tmp_path / "odd.pdf", 7), quiet=True)
    assert "Rod-Doe.ipynb: odd.pdf has 7 pages" in result.messages[0]


@pytest.mark.parametrize("args, says", [
    (["check", "nowhere.ipynb"], "There's no "),
    (["check", "notes.txt"], "isn't a notebook or a folder"),
    (["check", "."], "has no notebooks"),
    (["check", "bad.ipynb"], "can't be read as a notebook"),
    (["export", "good.ipynb", "--handwork", "nowhere.pdf"], "There's no hand work"),
    (["export", "good.ipynb", "--handwork", "notes.txt"], "can't be read as a PDF"),
])
def test_what_cant_be_done_is_said(tmp_path, monkeypatch, capsys, args, says):
    monkeypatch.chdir(tmp_path)
    if args[1] != ".":
        (tmp_path / "notes.txt").write_text("notes")
        (tmp_path / "bad.ipynb").write_text("{")
        write(tmp_path / "good.ipynb", ["x = 1"])
    assert homework.main(args) == 1
    assert says in capsys.readouterr().err


def test_a_pdf_without_latex_says_to_use_html(tmp_path, monkeypatch, capsys):
    from kilojoule.export import _pdf as _pdf_export

    def missing(*args):
        raise RuntimeError("no LaTeX here")

    monkeypatch.setattr(_pdf_export, "pick_latex_engine", missing)
    path = write(tmp_path / "A.ipynb", ["x = 1"])
    assert homework.main(["export", str(path), "--format", "pdf"]) == 1
    assert "LaTeX isn't installed" in (said := capsys.readouterr().err) and "--format html" in said
    assert not (tmp_path / "Submission").exists()
    # the course's choice says it's the course's
    (tmp_path / "kilojoule.toml").write_text('[homework]\nformat = "pdf"\n')
    assert homework.main(["export", str(path)]) == 1
    assert "Your course takes a PDF" in capsys.readouterr().err
    assert "LaTeX isn't installed" in homework.status(path)["trouble"]
    assert homework.main(["export", str(path), "--format", "html"]) == 0


def test_the_course_says_what_it_takes(tmp_path):
    inner = tmp_path / "HW1"
    inner.mkdir()
    assert homework.course_format(inner) == "html"
    (tmp_path / "kilojoule.toml").write_text('[homework]\nformat = "both"\n')
    (inner / "kilojoule.toml").write_text("[profiles.me325]\ntextbook = 'bergman7'\n")
    assert homework.course_format(inner / "Fin.ipynb") == "both"  # the nearest file that says
    (inner / "kilojoule.toml").write_text('[homework]\nformat = "docx"\n')
    with pytest.raises(homework.HomeworkError, match="format is one of html, pdf, both, not 'docx'"):
        homework.course_format(inner)


def test_pandoc_is_found_in_its_python_package(tmp_path, monkeypatch):
    import sys
    import types

    from kilojoule.export import _pdf as _pdf_export

    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    monkeypatch.setitem(sys.modules, "pypandoc", None)
    with pytest.raises(RuntimeError, match="pypandoc_binary"):
        _pdf_export.find_pandoc()
    program = tmp_path / "files" / ("pandoc.exe" if sys.platform == "win32" else "pandoc")
    program.parent.mkdir()
    program.write_bytes(b"")
    program.chmod(0o755)
    monkeypatch.setitem(sys.modules, "pypandoc", types.SimpleNamespace(get_pandoc_path=lambda: str(program)))
    assert _pdf_export.find_pandoc().casefold() == str(program).casefold()


# ---------------------------------------------------------------- turning it in

COURSE = """[homework]
turn_in = "https://canvas.example.edu/courses/1/assignments"

[homework.pages]
"Homework 3" = "https://canvas.example.edu/courses/1/assignments/3"
"""


@pytest.fixture
def opened(monkeypatch):
    """What would be opened"""
    seen = []
    monkeypatch.setattr(homework, "_open_folder", lambda folder: seen.append(folder))
    monkeypatch.setattr("webbrowser.open", seen.append)
    return seen


def test_an_assignment_has_a_page_of_its_own(tmp_path):
    fin = tmp_path / "Homework 3" / "Fin" / "Student" / "Fin.ipynb"
    other = tmp_path / "Homework 4" / "Rod.ipynb"
    for path in (fin, other):
        write(path, ["x = 1"])
    assert homework.turn_in_page(fin) is None
    (tmp_path / "kilojoule.toml").write_text(COURSE)
    own = {"url": "https://canvas.example.edu/courses/1/assignments/3", "own": True}
    assert homework.turn_in_page(fin) == homework.turn_in_page(tmp_path / "Homework 3") == own
    assert homework.turn_in_page(other) == {"url": "https://canvas.example.edu/courses/1/assignments", "own": False}
    assert homework.status(fin)["turn_in"] == own
    (tmp_path / "kilojoule.toml").write_text('[homework.pages]\nrod = "https://example.edu/rod"\n')
    assert homework.turn_in_page(other) == {"url": "https://example.edu/rod", "own": True}  # by the notebook's name
    assert homework.turn_in_page(fin) is None


@pytest.mark.parametrize("address", ["file:///C:/Windows/system32/calc.exe", "calc.exe", "javascript:alert(1)", "https://", "", 3,
                                     "https://a.edu/ b"])
def test_only_a_web_page_is_opened(tmp_path, address):
    path = write(tmp_path / "Fin.ipynb", ["x = 1"])
    (tmp_path / "kilojoule.toml").write_text(f"[homework.pages]\nFin = {address!r}\n")
    with pytest.raises(homework.HomeworkError, match="should be a web address"):
        homework.turn_in_page(path)


def test_turning_in_opens_the_files_and_the_page(tmp_path, opened, capsys):
    path = write(tmp_path / "Homework 3" / "Fin.ipynb", ["x = 1"])
    (tmp_path / "kilojoule.toml").write_text(COURSE)
    assert homework.main(["turn-in", str(path)]) == 1
    assert "haven't been made yet" in capsys.readouterr().err
    homework.export(path, quiet=True)
    assert homework.main(["turn-in", str(path)]) == 0
    said = capsys.readouterr().out
    assert "Upload these files:\n  Fin.html\n  Fin.ipynb\n" in said and "assignments/3" in said and "Running" not in said
    assert opened == [path.parent / "Submission", "https://canvas.example.edu/courses/1/assignments/3"]
    assert homework.main(["turn-in", str(path), "--no-open"]) == 0
    assert len(opened) == 2


def test_old_files_arent_turned_in(tmp_path, opened, capsys):
    folder = tmp_path / "Homework 3"
    fin = write(folder / "Fin.ipynb", ["x = 1"])
    write(folder / "Rod.ipynb", ["x = ..."], handed_out=True)
    (tmp_path / "kilojoule.toml").write_text(COURSE)
    homework.export(folder, quiet=True)
    files, page = homework.turn_in(folder, quiet=True)  # Rod isn't started, so it isn't missed
    assert [f.name for f in files] == ["Fin.html", "Fin.ipynb"]
    write(fin, ["x = 2"])
    homework.export(fin, quiet=True)  # by itself, in the same folder
    homework.turn_in(folder, quiet=True)
    write(fin, ["x = 3"])
    write(folder / "Rod.ipynb", ["x = 4"])
    opened.clear()
    assert homework.main(["turn-in", str(folder)]) == 1
    assert "older than your work in Fin.ipynb, Rod.ipynb" in capsys.readouterr().err
    assert opened == []


def test_a_course_that_doesnt_say_where(tmp_path, opened):
    path = write(tmp_path / "Fin.ipynb", ["x = 1"])
    homework.export(path, quiet=True)
    with pytest.raises(homework.HomeworkError, match="doesn't say where to turn this in. The files are in"):
        homework.turn_in(path)
    assert opened == []
