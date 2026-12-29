"""Walkthroughs made from a notebook (kilojoule/walkthrough): the markers that say which step each line belongs
to, what the notebooks handed out keep of them, and the page"""

import importlib.util
import json
import re
from pathlib import Path

import nbformat
import pytest

from kilojoule import params, walkthrough
from kilojoule._showcalc import unknowns
from kilojoule.assignments._markdown import notebook_markdown
from kilojoule.assignments._solution import solution_notebook
from kilojoule.assignments._student import student_notebook
from kilojoule.display import Calculations, _calculations
from kilojoule.rubric._markers import marker_problem, parse_marker, scan_options
from kilojoule.walkthrough import _marks, _notebook, _page
from kilojoule.walkthrough.__main__ import main

ROOT = Path(__file__).resolve().parent.parent
OFF = _marks.OFF


def _places(source):
    return _marks.read_code(source).places


def _notes(*cells, path, **more):
    """A notebook on disk: a cell that starts with ``md:`` is Markdown"""
    made = [nbformat.v4.new_markdown_cell(cell[3:]) if cell.startswith("md:") else nbformat.v4.new_code_cell(cell)
            for cell in cells]
    nbformat.write(nbformat.v4.new_notebook(cells=made, **more), path)
    return path


# ------------------------------------------------------------------ the markers


@pytest.mark.parametrize("text, place", [("3", (3, 0)), ("3.1", (3, 1)), ("3.12", (3, 12)), ("3.b", (3, 2)), ("0", (0, 0)),
                                         ("off", OFF)])
def test_a_markers_step(text, place):
    marker = parse_marker(f"[walkthrough={text}]")
    assert marker.walkthrough == text and _marks.place(text) == place and not marker.script


def test_a_marker_can_have_a_walkthrough_and_others():
    marker = parse_marker('[3 box walkthrough=2.a note="see page 4"] The heat rate')
    assert (marker.points, marker.box, marker.walkthrough, marker.note) == (3, True, "2.a", "see page 4")
    assert parse_marker("[walkthrough=3 script]").script and parse_marker("[script]").script
    assert parse_marker("[vary=1..9 step=2]").step == "2"  # a step= is a range's: a walkthrough's is walkthrough=


@pytest.mark.parametrize("text, says", [("[walkthrough=one]", "needs a step"), ("[walkthrough=3.]", "needs a step"),
                                        ("[walkthrough=3 walkthrough=4]", "can appear once"), ("[script script]", "appears twice")])
def test_a_marker_that_cant_be_read_says_why(text, says):
    assert parse_marker(text) is None and says in marker_problem(text)


# ------------------------------------------------------------------ which line is in which step


def test_a_marker_at_a_lines_end_is_its_statements():
    assert _places("a = 1  #[walkthrough=2]\nb = 2\nc = (1 +\n     2)  #[walkthrough=3.1]") == [(2, 0), (0, 0), (3, 1), (3, 1)]


def test_a_marker_on_its_own_line_is_for_what_is_under_it():
    source = "%%kilojoule\n#[walkthrough=2]\na = 1\nb = 2  #[walkthrough=2.1]\nc = 3\n#[walkthrough=3]\nd = 4"
    assert _places(source)[2:] == [(2, 0), (2, 1), (2, 0), (3, 0), (3, 0)]


def test_with_other_options_it_is_for_the_statement_below():
    assert _places("#[box walkthrough=2]\na = 1\nb = 2") == [(2, 0), (2, 0), (0, 0)]


def test_a_block_comes_with_the_first_of_its_lines():
    source = "for n in range(3):\n    a = n  #[walkthrough=2]\n    b = n  #[walkthrough=3]\nif a:\n    c = 1\nelse:\n    c = 2  #[walkthrough=4]"
    assert _places(source) == [(2, 0), (2, 0), (3, 0), (0, 0), (0, 0), (4, 0), (4, 0)]


def test_a_comment_goes_with_the_line_under_it():
    assert _places("a = 1\n# the next one\nb = 2  #[walkthrough=2]")[1] == (2, 0)


def test_code_with_no_marker_is_there_from_the_beginning():
    assert set(_places("a = 1\nb = 2")) == {(0, 0)} and not _marks.read_code("a = 1").marked


def test_strings_are_a_steps_text_its_list_and_its_script():
    marks = _marks.read_code('''#[walkthrough=2] Two resistances
"The path is in series."
"The film first."  #[walkthrough=2.1]
R = 1/h  #[walkthrough=2.1]
"""Say it slowly.
And twice."""  #[walkthrough=2.1 script]
t"It is {R=}."
"Not marked for a step, but under the marker."''')
    assert marks.titles == {2: "Two resistances"}
    assert [(text.place, text.script, text.words) for text in marks.texts] == [
        ((2, 0), False, "The path is in series."), ((2, 1), False, "The film first."),
        ((2, 1), True, "Say it slowly.\nAnd twice."), ((2, 0), False, None),  # it has to be run
        ((2, 0), False, "Not marked for a step, but under the marker.")]


def test_words_after_a_marker_are_a_title_a_list_item_or_script():
    marks = _marks.read_code("a = 1  #[walkthrough=2] The title\nb = 2  #[walkthrough=2.1] An item\n#[walkthrough=2 script] Said")
    assert marks.titles == {2: "The title"}
    assert [(text.place, text.script, text.words) for text in marks.texts] == [((2, 1), False, "An item"), ((2, 0), True, "Said")]


def test_script_alone_keeps_the_step_and_needs_one():
    marks = _marks.read_code('#[walkthrough=2]\n"Said." #[script]')
    assert marks.texts[0].script and marks.texts[0].place == (2, 0)
    assert "needs the step" in _marks.read_code('"Said." #[script]').problems[0][1]
    assert "not a calculation" in _marks.read_code("a = 1  #[walkthrough=2 script]").problems[0][1]


def test_markdown_has_the_same_markers_in_comments():
    marks = _marks.read_markdown("""<!--[walkthrough=2]-->
## Resistances

In series.

- the film <!--[walkthrough=2.1]-->
- the wall <!--[walkthrough=2.2]-->

<!--[walkthrough=2 script] Say this.

And this. -->""")
    assert [(text.place, text.script, text.words) for text in marks.texts] == [
        ((2, 0), False, "## Resistances\n\nIn series."), ((2, 1), False, "the film"), ((2, 2), False, "the wall"),
        ((2, 0), True, "Say this.\n\nAnd this.")]


# ------------------------------------------------------------------ what the other notebooks keep


CELLS = ("md:# A wall", "md:## Given\n\n<!--[walkthrough=0]-->\nIt's thick.", "#[student]\nh = 5  #[walkthrough=1]",
         '%%kilojoule\n#[walkthrough=2] Film\n"First the film." #[script]\n"The film."\n'
         "R = 1/h  #[3 box walkthrough=2.1] The film's resistance\nq = 2/R  #[find walkthrough=2.2]",
         "md:<!--[walkthrough=3]-->\nThe discussion.\n\n<!--[walkthrough=3 script] Only said. -->",
         '#[walkthrough=3 script]\n"""Nothing but script."""')


def _all(nb):
    return "\n".join("".join(cell["source"]) for cell in nb["cells"])


def test_the_notebooks_handed_out_have_none_of_it(tmp_path):
    nb = json.loads(_notes(*CELLS, path=tmp_path / "n.ipynb").read_text(encoding="utf-8"))
    solution, removed = solution_notebook(nb)
    student = student_notebook(nb).notebook
    instructor, _ = notebook_markdown(nb, "n")
    for text in (_all(solution), _all(student), instructor):
        assert not re.search(r"walkthrough|script|First the film|Only said|Film\b", text), text
    assert '"The film."\nR = 1/h  #[box]\nq = 2/R' in _all(solution) and removed == 1
    assert "h = 5" in _all(student) and "It's thick." in _all(student)
    assert "#[3 box] The film's resistance" in instructor and "#[find]" in instructor  # the rubric's stay
    assert "The discussion." in instructor and "The discussion." in _all(solution)


@pytest.mark.parametrize("source", ["a = 1\n\n\nb = 2  # [kPa]", '%%kilojoule\nx = "walkthrough"', "", "%%html\n<b>script</b>"])
def test_a_cell_with_no_marker_is_left_as_it_is(source):
    assert _marks.strip_code(source) == source and _marks.strip_markdown(source) == source


def test_script_isnt_shown_in_the_notebook(monkeypatch):
    source = '#[walkthrough=2]\n"Shown."\n"Said."  #[script]\na = 1\n'
    options, problems = scan_options(source)
    assert options[1].script and problems == []

    def shown():
        params.reset(user_file=False)
        unknowns.reset()
        return Calculations(namespace={}, input_string=source).cell_output

    assert "Shown." in shown() and "Said." not in shown() and "walkthrough" not in shown()
    monkeypatch.setattr(_calculations, "_line_marks", True)
    assert "Said." in shown()  # the walkthrough's builder reads it from there


# ------------------------------------------------------------------ the notebook as steps


def _lesson(tmp_path, *cells, **more):
    said = []
    lesson = _notebook.read(_notes(*cells, path=tmp_path / "lesson.ipynb", **more), said.append)
    return lesson, said


def test_a_step_has_a_stage_for_itself_and_for_each_substep(tmp_path):
    lesson, _ = _lesson(tmp_path, "md:# T", "a = 1  #[walkthrough=1]\nb = 2  #[walkthrough=1.1]\nc = 3  #[walkthrough=2.a] C\nd = 4  #[walkthrough=2.b]")
    assert [[(stage.place, stage.label) for stage in step.stages] for step in lesson.steps] == [
        [((1, 0), ""), ((1, 1), "1.1")], [((2, 1), "2.a"), ((2, 2), "2.b")]]
    grown = [["\n".join(row.text for row in rows) for _, rows in state] for step in _notebook.states(lesson) for state in step]
    assert grown == [["a = 1"], ["a = 1\nb = 2"], ["a = 1\nb = 2\nc = 3"], ["a = 1\nb = 2\nc = 3\nd = 4"]]


def test_steps_are_numbered_in_order_and_a_gap_is_said(tmp_path):
    lesson, said = _lesson(tmp_path, "a = 1  #[walkthrough=2]\nb = 2  #[walkthrough=5.3]")
    assert [stage.label for step in lesson.steps for stage in step.stages] == ["", "2.1"]
    assert "marked 2 and 5, and numbered 1 to 2" in said[0]


@pytest.mark.parametrize("cell, says", [("a = 1", "nothing in it is marked"), ("a = 1  #[walkthrough=1.1]\nb = 2  #[walkthrough=1.b]", "it can have either"),
                                        ("a = 1  #[walkthrough=x]", "cell 1, line 1: `walkthrough=x` needs a step")])
def test_a_notebook_that_cant_be_built_says_why(tmp_path, cell, says):
    with pytest.raises(_page.WalkthroughError, match=re.escape(says)):
        _lesson(tmp_path, cell)


def test_the_statement_is_the_one_a_student_gets(tmp_path):
    lesson, _ = _lesson(tmp_path, "md:# A wall\n\n*A. Teacher<br>\nHeat Transfer*", "md:## Problem Statement\n\nIt's thick.", "md:### Find\n\n- $q$",
                        "md:### (a) The heat rate", "a = 1  #[walkthrough=1]")
    assert lesson.title == "A wall" and lesson.statement == "It's thick.\n\n**Find**\n\n- $q$"


def test_the_statement_can_be_marked(tmp_path):
    lesson, _ = _lesson(tmp_path, "md:<!--[walkthrough=0]-->\n# A wall\n\nThis much of it.", "md:## Given\n\nNot this.", "a = 1  #[walkthrough=1]")
    assert lesson.title == "A wall" and lesson.statement == "This much of it."


def test_cells_for_the_answers_files_are_left_out(tmp_path):
    lesson, said = _lesson(tmp_path, "a = 1  #[walkthrough=1]", "kj.store_solutions()", "b = 2")
    assert [cell.number for cell in lesson.cells] == [1, 3]
    assert "cell 2 left out" in said[0] and "cell 3 has no marker" in said[1]


def test_the_code_is_as_the_solution_has_it(tmp_path):
    lesson, _ = _lesson(tmp_path, "%%kilojoule --solve\n#[walkthrough=1]\nR = 1  #[3 box] Right\n#[+] Accept 2\nq = 2  #[find walkthrough=2]\nz = 3  #[walkthrough=off]")
    (cell,), = _notebook.states(lesson)[-1]
    assert _notebook._source(*cell) == "%%kilojoule --solve\nR = 1  #[box]\nq = 2"


# ------------------------------------------------------------------ what's said


def test_script_is_cut_into_captions_at_its_sentences():
    cues = [cue for paragraph in _notebook.paragraphs("Look at $x. Y$ first, i.e. the film. See Eq. 3 for it. Then $k = 0.5$ W/m.\n\nNew one.") for cue, _ in paragraph]
    assert cues == ["Look at $x. Y$ first, i.e. the film.", "See Eq. 3 for it. Then $k = 0.5$ W/m.", "New one."]


def test_a_long_sentence_is_cut_at_a_comma():
    text = "The first part of this sentence goes on for quite a while before anything happens, and the second part, " * 2 + "ends."
    cues = [cue for cue, _ in _notebook.paragraphs(text)[0]]
    assert len(cues) > 1 and all(len(cue) <= _notebook.LONGEST for cue in cues) and " ".join(cues) == text


def test_a_stage_is_up_as_long_as_its_script_takes():
    said = _notebook.Stage((1, 0), script="word " * 100)
    assert said.seconds == 40 and _notebook.Stage((1, 1), "1.1", "Short.").seconds == 4


# ------------------------------------------------------------------ the page


def _md(*parts):
    """An output of kiloJoule's: (line, text) for a statement's part, or text that's nobody's"""
    text = "".join(f"<!--kilojoule-line{{{part[0]}}}-->\n\n{part[1]}\n\n<!--/kilojoule-line-->\n\n" if isinstance(part, tuple) else f"{part}\n\n"
                   for part in parts)
    return [nbformat.v4.new_output("display_data", data={"text/markdown": text})]


def _made(lesson, outputs):
    """The page with `outputs(cell's number, its code)` as what each cell shows"""
    shows = [[[_notebook.Shown(cell, rows, outputs(cell.number, _notebook._source(cell, rows))) for cell, rows in state] for state in step]
             for step in _notebook.states(lesson)]
    began = [_notebook.Shown(cell, rows, outputs(cell.number, _notebook._source(cell, rows))) for cell in lesson.cells if (rows := cell.at((0, 0), True))]
    _notebook.finish(lesson)
    return _notebook.page(lesson, shows, began, [], "lesson.ipynb")


def _views(page, step):
    """The panels of a step, by their stage: (data-stage, hidden, what's in them)"""
    section = page.split('<section class="kj-step"')[step].split("</section>")[0]
    return section, [(m.group(1), "hidden" in m.group(0), section[m.end():].split('<div class="kj-work')[0])
                     for m in re.finditer(r'<div class="kj-work[^"]*"(?: data-stage="(\d+)")?[^>]*>', section)]


def _lines(view, kind):
    return [re.sub(r"<[^>]+>|added: ", "", line) for line in re.findall(rf'<span class="ln{kind}">(.*?)</span>(?=<span class="ln|</pre>)', view)]


def test_what_a_step_added_stays_marked_through_its_substeps(tmp_path):
    lesson, _ = _lesson(tmp_path, "%%kilojoule\na = 1\n#[walkthrough=1] One\nb = 2\nc = 3  #[walkthrough=1.1] C\nd = 4  #[walkthrough=1.2] D\n#[walkthrough=2]\ne = 5")

    def outputs(number, source):
        return _md(*((n, f"$${line}$$") for n, line in enumerate(source.split("\n")[1:], 2)))

    page = _made(lesson, outputs)
    section, views = _views(page, 1)
    assert [(stage, hidden) for stage, hidden, _ in views] == [("0", True), ("1", True), ("2", False)]  # it reads whole
    assert 'data-times="5 4 4"' in section and 'data-seconds="13"' in section
    assert [(_lines(view, " new"), _lines(view, " new kept")) for _, _, view in views] == [
        (["b = 2"], []), (["c = 3"], ["b = 2"]), (["d = 4"], ["b = 2", "c = 3"])]
    parts = re.findall(r'<div class="kj-part (new(?: kept)?)">.*?</span>(.*?)</div>', views[-1][2], re.S)
    assert [kind for kind, _ in parts] == ["new kept", "new"] and "b = 2" in parts[0][1] and "d = 4" in parts[1][1]
    assert re.findall(r'<li data-stage="(\d)"><span class="kj-sub">([\d.]+)</span><div>(\w)</div></li>', section) == [("1", "1.1", "C"), ("2", "1.2", "D")]
    _, (last,) = _views(page, 2)
    assert _lines(last[2], " new") == ["e = 5"] and "kept" not in last[2] and last[0] is None


def test_what_changed_with_the_step_is_marked_in_the_rest(tmp_path):
    lesson, _ = _lesson(tmp_path, "%%kilojoule\nT = x\ny = T", "x = 5  #[walkthrough=2]", "z = 1  #[walkthrough=1]")

    def outputs(number, source):
        return _md((2, "$$T = 5$$"), (3, "$$y$$")) if number == 1 else []

    page = _made(lesson, outputs)
    assert "kj-given" in _views(page, 1)[0]  # its output is the same in both, so it's folded away
    lesson, _ = _lesson(tmp_path, "%%kilojoule\nT = x\ny = T", "x = 5  #[walkthrough=1]", "x = 6  #[walkthrough=2]")
    states = iter([4, 5, 6, 5])
    page = _made(lesson, lambda number, source: _md((2, f"$$T = {next(states)}$$"), (3, "$$y$$")) if number == 1 else [])
    section, (view,) = _views(page, 2)
    plain = re.sub(r"<[^>]+>", "", section)
    assert "T = x" in plain and "x = 6" in plain  # the cell it changed is shown with the one it adds
    assert "kj-part changed" in view[2] or "kj-chg" in view[2]


def test_a_blank_line_comes_with_the_code_after_it(tmp_path):
    lesson, _ = _lesson(tmp_path, '%%kilojoule\na = 1  #[walkthrough=1]\n\n#[walkthrough=2] Two\n"Only text."\n#[walkthrough=2.1]\nb = 2')
    page = _made(lesson, lambda *_: [])
    _, views = _views(page, 2)
    assert "ln new" not in views[0][2] and _lines(views[1][2], " new") == [" ", "b = 2"]


def test_script_is_in_the_notes_a_caption_at_a_time(tmp_path):
    lesson, _ = _lesson(tmp_path, '#[walkthrough=1] One\n"Read."\n"Said first. Then this one, which is longer." #[script]\na = 1  #[walkthrough=1.1]\n"At the end of it all." #[walkthrough=1.1 script]')
    section, _ = _views(_made(lesson, lambda *_: []), 1)
    notes = re.search(r'<details class="kj-notes"><summary>Notes</summary>(.*?)</details>', section, re.S).group(1)
    assert re.findall(r'<p data-stage="(\d)">', notes) == ["0", "1"] and notes.count('class="kj-cue"') == 2
    assert "Said first." in notes and "Said first." not in section.replace(notes, "") and "Read." not in notes


def test_a_picture_in_a_steps_markdown_is_beside_its_cells(tmp_path):
    from PIL import Image

    Image.new("RGB", (40, 80), "white").save(tmp_path / "work.png")
    lesson, _ = _lesson(tmp_path, "md:<!--[walkthrough=1]-->\n## By hand\n\n![Work](work.png#to-50)", "a = 1  #[walkthrough=2]")
    _notebook.finish(lesson)
    assert lesson.steps[0].title == "By hand" and lesson.steps[0].stages[0].picture == ("Work", "work.png", 50)
    held = _notebook.pictures(lesson)
    assert held["work.png"][2:] == (40, 80)


def test_the_pages_digest_is_of_the_cells_and_not_of_what_they_showed(tmp_path):
    path = _notes("a = 1  #[walkthrough=1]", path=tmp_path / "n.ipynb")
    nb = json.loads(path.read_text(encoding="utf-8"))
    before = _page.digest(_notebook.source_of(nb))
    nb["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "1"}]
    assert _page.digest(_notebook.source_of(nb)) == before


# ------------------------------------------------------------------ building one


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A notebook built for real, in a problem's folder"""
    folder = tmp_path_factory.mktemp("Wall")
    (folder / "Instructor").mkdir()
    (folder / "kilojoule.toml").write_text('[walkthrough]\ntheme = "forest"\ntyping = false\n', encoding="utf-8")
    _notes("md:# A wall", "import kilojoule as kj\nfrom kilojoule import Quantity\nh = Quantity(5, 'W/m^2/K')",
           '%%kilojoule\n#[walkthrough=1] The film\nR = (1/h).to(\'m^2*K/W\')  #[walkthrough=1.1]\nt"It comes to {R=}."\nt"So {R=} is said." #[walkthrough=1.1 script]',
           'n = 3  #[walkthrough=2]\nf"With {n} of them."  #[walkthrough=2]\nprint(n)  #[walkthrough=2]', "kj.store_solutions()", path=folder / "Wall.ipynb")
    said = []
    made = walkthrough.build(folder / "Wall.ipynb", pdf=False, log=said.append)
    return folder, made, said


def test_a_notebook_becomes_a_page_in_the_problems_solution_folder(built):
    folder, made, said = built
    assert made == [folder / "Solution" / "Wall-Walkthrough.html"]
    page = made[0].read_text(encoding="utf-8")
    assert "%%APP%%" not in page and "--accent: #1f5c3a" in page and 'data-typing="off"' in page  # the course's theme
    one, views = _views(page, 1)
    assert "<h2>1. The film</h2>" in one and len(views) == 2
    # the step's own text has the value too, though its line comes with a substep
    assert re.search(r"<p>It comes to \\\(R = .*0\.2.*\\\)\.</p>", one) and re.search(r"So \\\(R = .*0\.2.*\\\) is said\.", one)
    assert "\\frac" in views[1][2] and "kilojoule-line" not in page and "_kj_said" not in page
    two, _ = _views(page, 2)
    assert "<p>With 3 of them.</p>" in two and "<pre>3</pre>" in two and "What it shows" in two
    assert any("cell 5 left out" in note for note in said)


def test_a_cell_that_doesnt_run_says_which_and_what_to_do(tmp_path):
    path = _notes("md:# T", "print(late)", "late = 1  #[walkthrough=1]", path=tmp_path / "n.ipynb")
    with pytest.raises(_page.WalkthroughError) as error:
        walkthrough.build(path, pdf=False, log=lambda _: None)
    assert "cell 2, at step 1: NameError: name 'late' is not defined" in str(error.value) and "#[walkthrough=N]" in str(error.value)


def test_the_page_goes_beside_its_file_or_where_its_asked_to(tmp_path):
    assert walkthrough.output_path(tmp_path / "Ex 1.ipynb") == tmp_path / "Ex 1-Walkthrough.html"
    assert walkthrough.output_path(tmp_path / "lesson.md") == tmp_path / "lesson.html"
    assert walkthrough.output_path(tmp_path / "Ex 1.ipynb", tmp_path / "out") == tmp_path / "out" / "Ex 1-Walkthrough.html"
    assert walkthrough.output_path(tmp_path / "Ex 1.ipynb", tmp_path / "a.html") == tmp_path / "a.html"


def test_the_command(tmp_path, capsys):
    assert main(["--list-themes"]) == 0 and "forest" in capsys.readouterr().out
    assert main([str(tmp_path / "none.ipynb")]) == 1 and "no file" in capsys.readouterr().err
    lesson = tmp_path / "lesson.md"
    lesson.write_text("# T\n## One\nWords.\n", encoding="utf-8")
    assert main([str(lesson), "--no-pdf"]) == 0 and (tmp_path / "lesson.html").is_file()


def test_the_docs_tool_is_the_same_builder():
    spec = importlib.util.spec_from_file_location("build_walkthrough", ROOT / "tools" / "build_walkthrough.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert _page.SOURCES == ROOT / "docs" / "walkthroughs" and _page.BUILT.is_dir()


def test_recordings_are_named_for_the_steps_titles(tmp_path):
    lesson, _ = _lesson(tmp_path, "a = 1  #[walkthrough=1] (a) The film's $R$\nb = 1  #[walkthrough=2] Same\nc = 1  #[walkthrough=3] Same")
    _notebook.finish(lesson)
    assert _notebook.clip_names(lesson.steps) == ["a-the-films-r", "same", "same-2"]
    folder = _notebook.clips_folder(tmp_path / "lesson.ipynb")
    folder.mkdir()
    (folder / "same.mp3").write_bytes(b"clip")
    (folder / "old.mp3").write_bytes(b"clip")
    said = []
    assert _notebook.clips(lesson, tmp_path / "lesson.ipynb", said.append) == [None, ("audio/mpeg", b"clip"), None]
    assert "old.mp3" in said[0]
