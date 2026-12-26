# -*- coding: utf-8 -*-
"""Tests for kilojoule.rubric's score sheets (Excel workbooks) and mistake
codes: write_score_sheet and fill_rubrics."""

import csv
import shutil
import subprocess

import pytest

openpyxl = pytest.importorskip("openpyxl")

from kilojoule.rubric import fill_rubrics, score_rows, write_score_sheet  # noqa: E402
from kilojoule.rubric._frontmatter import front_matter_value, split_front_matter  # noqa: E402
from kilojoule.rubric._render import DEFAULTS_FILE  # noqa: E402
from kilojoule.rubric._scores import read_score_sheet  # noqa: E402
from test_grading import RUBRIC  # noqa: E402

STUDENTS = ["Doe, Jane", "Roe, Rick", "Poe, Ann"]
JANE = "Doe, Jane"
needs_pandoc = pytest.mark.skipif(not shutil.which("pandoc"), reason="needs pandoc")


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _rows(path):
    """The score sheet's cells, a list per row"""
    return [list(row) for row in openpyxl.load_workbook(path)["Scores"].iter_rows(values_only=True)]


def _set(path, entries):
    """Enter {(row id, student): value} in a score sheet, numbers as numbers
    the way Excel stores them"""
    wb = openpyxl.load_workbook(path)
    ws = wb["Scores"]
    header = [c.value for c in ws[1]]
    for (row_id, student), value in entries.items():
        (r,) = [c.row for c in ws["A"] if c.value == row_id]
        try:
            value = float(value)
        except ValueError:
            pass
        ws.cell(row=r, column=header.index(student) + 1, value=value)
    wb.save(path)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.reader(f))


def _codes(path, lines):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["code", "item", "points", "comment"], *lines])


@pytest.fixture
def sheet(tmp_path):
    """A blank score sheet for RUBRIC, and its rubric"""
    rubric = _write(tmp_path, "P1-Rubric.md", RUBRIC)
    write_score_sheet(rubric, STUDENTS, tmp_path / "Scores.xlsx")
    return rubric, tmp_path / "Scores.xlsx"


def _fill(rubric, sheet, entries, codes=None, student=JANE):
    """Enter `entries` ({row id: value}) for `student`, fill in the rubrics,
    and return (result, `student`'s filled rubric text)"""
    _set(sheet, {(row_id, student): value for row_id, value in entries.items()})
    result = fill_rubrics(rubric, sheet, sheet.parent / "Graded" / "{student}.md", codes=codes)
    return result, (sheet.parent / "Graded" / f"{student}.md").read_text(encoding="utf-8")


#: all of RUBRIC's items scored: 3.5 + 2 + 8 + 4
ITEMS = {"P1.a.1": 3.5, "P1.a.2": 2, "P1.b": 8, "P1.c.1": 4}


# ---------------------------------------------------------------- the sheet
def test_write_score_sheet_layout(tmp_path):
    rubric = _write(tmp_path, "P1-Rubric.md", RUBRIC)
    write_score_sheet(rubric, STUDENTS, tmp_path / "Scores.xlsx", codes=tmp_path / "Codes.csv")
    table = _rows(tmp_path / "Scores.xlsx")
    assert table[0] == ["id", "points", "item", *STUDENTS]
    assert [row[:3] for row in table[1:]] == [
        ["P1", 20, "Brayton cycle"],
        ["P1 codes", None, "Mistake codes"],
        ["P1.a", 6, "(a) Compressor exit state"],
        ["P1.a.1", 4, "State 2:"],
        [None, None, "Exit pressure: p₂ = 800 kPa"],  # the item's text in full, below it
        [None, None, "Exit temperature: T₂ = 600 K"],
        ["P1.a.2", 2, "Work: w_c = 300 kJ/kg"],
        ["P1.b", 10, "(b) Sketch the T-s diagram"],
        ["P1.c", 4, "(c) Turbine work"],
        ["P1.c.1", 4, "w_t = 500 kJ/kg"],
    ]
    assert all(cell is None for row in table[1:] for cell in row[3:])
    assert _read_csv(tmp_path / "Codes.csv") == [["code", "item", "points", "comment"]]


def test_write_score_sheet_formatting(sheet):
    ws = openpyxl.load_workbook(sheet[1])["Scores"]
    assert [c.alignment.text_rotation for c in ws[1][3:]] == [90, 90, 90]
    assert ws.freeze_panes == "D2"  # items and names stay in view
    at = {ws.cell(r, 1).value: r for r in range(2, ws.max_row + 1)}
    problem, codes, part, item = at["P1"], at["P1 codes"], at["P1.a"], at["P1.a.1"]
    detail = item + 1

    def text(r):
        return ws.cell(r, 3)

    assert text(problem).font.b and text(problem).font.sz == 12 and text(problem).fill.fgColor.rgb.endswith("1F4E79")
    assert text(codes).font.i and text(codes).fill.fill_type == "solid"
    assert text(part).font.b and text(part).fill.fill_type == "solid"
    assert not text(item).font.b and text(item).alignment.indent == 1
    assert text(detail).font.i and text(detail).alignment.indent == 2
    assert all(text(r).alignment.wrap_text for r in (problem, part, item, detail))
    # white cells take entries; shaded ones don't
    rows = (problem, codes, part, item, detail)
    assert [ws.cell(r, 4).fill.fill_type == "solid" for r in rows] == [False, False, False, False, True]
    # a problem's or part's score, which stands for everything under it, is bold
    assert [bool(ws.cell(r, 4).font.b) for r in rows] == [True, False, True, False, False]


def test_write_score_sheet_needs_xlsx(tmp_path):
    rubric = _write(tmp_path, "P1-Rubric.md", RUBRIC)
    with pytest.raises(ValueError, match=r"should end in \.xlsx"):
        write_score_sheet(rubric, STUDENTS, tmp_path / "Scores.csv")


def test_write_score_sheet_keeps_entered_scores(sheet):
    rubric, path = sheet
    write_score_sheet(rubric, STUDENTS, path)  # still blank: fine
    _set(path, {("P1.b", JANE): "8"})
    with pytest.raises(FileExistsError, match="already has scores"):
        write_score_sheet(rubric, STUDENTS, path)
    write_score_sheet(rubric, STUDENTS, path, overwrite=True)


def test_score_sheet_must_match_rubric(sheet):
    _, path = sheet
    changed = RUBRIC.replace("- [ / 2] Work", "- [ / 3] Work").replace("( / 6 )", "( / 7 )")
    with pytest.raises(ValueError, match=r"P1\.a\.2 is worth 2 in the sheet but 3 in the rubric"):
        read_score_sheet(path, score_rows(changed))
    added = RUBRIC.replace("- A note without points", "- [ / 1] New item")
    with pytest.raises(ValueError, match=r"rows in the rubric but not the sheet: P1\.a\.3"):
        read_score_sheet(path, score_rows(added))


def test_score_sheet_rejects_entries_on_lines_of_item_text(sheet):
    _, path = sheet
    wb = openpyxl.load_workbook(path)
    assert wb["Scores"]["C6"].value == "Exit pressure: p₂ = 800 kPa"
    wb["Scores"]["D6"] = 3  # Jane, on P1.a.1's second line of text
    wb.save(path)
    with pytest.raises(ValueError, match=r"entered for Doe, Jane on a line of P1\.a\.1's text"):
        read_score_sheet(path, score_rows(RUBRIC))


# ---------------------------------------------------------------- filling in
@pytest.fixture
def graded(sheet, tmp_path):
    """Jane graded item by item, with codes; Rick with one score for the
    problem; Ann not yet"""
    rubric, path = sheet
    _set(path, {
        ("P1 codes", JANE): "A, z",
        ("P1.a.1", JANE): "3.5",  # P1.a.2 and P1.c.1 left to the codes
        ("P1.b", JANE): "7",
        ("P1", "Roe, Rick"): "20",
    })
    _codes(tmp_path / "Codes.csv", [
        ["A", "P1.a.2", "-1", "Forgot the $\\dot{m}$ in the work"],
        ["A", "P1.a.1", "-2", ""],  # A also applies here, but 3.5 was entered
        ["Z", "P1.c", "all", "No turbine analysis"],
    ])
    return rubric, path, tmp_path / "Codes.csv"


def test_fill_rubrics_scores_and_totals(graded, tmp_path):
    rubric, sheet, codes = graded
    result = fill_rubrics(rubric, sheet, tmp_path / "Graded" / "{student}.md", codes=codes,
                          totals=tmp_path / "Totals.csv")
    jane, rick, ann = result.students
    # 3.5 entered + (2 - 1 for A) + 7 entered + 0 for Z (no credit on part c)
    assert jane.total == 3.5 + 1 + 7 + 0
    assert rick.total == 20 and rick.graded
    assert ann.total is None and not ann.graded  # nothing entered: not graded yet, no error
    assert _read_csv(tmp_path / "Totals.csv") == [
        ["student", "P1", "total"], ["possible", "20", "20"],
        ["Doe, Jane", "11.5", "11.5"], ["Roe, Rick", "20", "20"], ["Poe, Ann", "", ""],
    ]
    report = result.report()
    assert "Doe, Jane  11.5 / 20" in report and "Poe, Ann   not graded: P1" in report


def test_fill_rubrics_writes_scores_and_comments_into_rubric(graded, tmp_path):
    rubric, sheet, codes = graded
    fill_rubrics(rubric, sheet, tmp_path / "Graded" / "{student}.md", codes=codes)
    text = (tmp_path / "Graded" / "Doe, Jane.md").read_text(encoding="utf-8")
    front, body = split_front_matter(text)
    assert front_matter_value(front, "author") == "Doe, Jane"
    assert front_matter_value(front, "generated-by") == "kilojoule.fill_rubrics"
    lines = body.split("\n")
    work = lines.index("- [1 / 2] Work: $w_{c} = 300\\ \\mathrm{kJ/kg}$")
    # A lists -2 on P1.a.1 too, but a score was entered there: only the -1 is shown
    assert lines[work + 1] == "- *A:* Forgot the $\\dot{m}$ in the work ($-1$)"
    assert lines[work + 2] == "- A note without points"
    assert "- [3.5 / 4] State 2:" in lines
    # a part's score is written only when entered; rubric.lua adds up the rest
    assert "##### (a) ( / 6 ) Compressor exit state" in lines
    assert "##### (b) ( 7 / 10 ) Sketch the T-s diagram" in lines
    part_c = lines.index("##### (c) ( / 4 ) Turbine work")
    assert lines[part_c + 2] == "*Z:* No turbine analysis (no credit)"
    assert "- [0 / 4] $w_{t} = 500\\ \\mathrm{kJ/kg}$" in lines
    # the ungraded student's rubric stays blank
    ann = (tmp_path / "Graded" / "Poe, Ann.md").read_text(encoding="utf-8")
    assert "- [ / 4] State 2:" in ann and "( / 20 )" not in ann


def test_problem_score_stands_for_everything_under_it(graded, tmp_path):
    rubric, sheet, codes = graded
    fill_rubrics(rubric, sheet, tmp_path / "Graded" / "{student}.md", codes=codes)
    _, body = split_front_matter((tmp_path / "Graded" / "Roe, Rick.md").read_text(encoding="utf-8"))
    lines = body.split("\n")
    # no problem heading in a problem's own rubric: its score line goes at the top
    assert lines[:3] == ["", "( 20 / 20 )", ""]
    assert "##### (a) ( - / 6 ) Compressor exit state" in lines
    assert "- [- / 4] State 2:" in lines and "- [- / 2] Work: $w_{c} = 300\\ \\mathrm{kJ/kg}$" in lines
    assert "##### (b) ( - / 10 ) Sketch the T-s diagram" in lines
    assert "- [- / 4] $w_{t} = 500\\ \\mathrm{kJ/kg}$" in lines


@pytest.mark.parametrize("under", [{}, {"P1.a.1": "-", "P1.a.2": "-"}])
def test_part_score_stands_for_its_items(sheet, tmp_path, under):
    rubric, path = sheet
    _codes(tmp_path / "Codes.csv", [["A", "P1.a.2", "-1", "Forgot the mass flow"]])
    entries = {"P1 codes": "A", "P1.a": 5, "P1.b": 8, "P1.c.1": 4, **under}  # "-" entered, or left blank
    result, text = _fill(rubric, path, entries, codes=tmp_path / "Codes.csv")
    assert result.students[0].total == 17
    assert "##### (a) ( 5 / 6 ) Compressor exit state" in text
    assert "- [- / 4] State 2:" in text and "- [- / 2] Work" in text
    assert "- *A:* Forgot the mass flow\n" in text  # the comment, but 5 is (a)'s score: no points off
    assert "- [4 / 4] $w_{t}" in text


def test_scores_entered_with_scores_under_them_must_add_up(sheet):
    rubric, path = sheet
    result, text = _fill(rubric, path, {"P1": 17.5, "P1.a": 5.5, **ITEMS})  # 3.5 + 2 = 5.5; 5.5 + 8 + 4 = 17.5
    assert result.students[0].total == 17.5
    assert "##### (a) ( 5.5 / 6 )" in text and "- [3.5 / 4] State 2:" in text
    _set(path, {("P1.a", JANE): 5, ("P1", JANE): 18})
    with pytest.raises(ValueError) as err:
        fill_rubrics(rubric, path, path.parent / "{student}.md")
    message = str(err.value)
    assert "Doe, Jane, P1.a: 5 is entered, but its items add up to 5.5 (3.5 for P1.a.1 + 2 for P1.a.2)" in message
    # (a)'s score as entered counts toward the problem's
    assert "Doe, Jane, P1: 18 is entered, but its parts add up to 17 (5 for P1.a + 8 for P1.b + 4 for P1.c)" in message


def test_every_item_needs_a_score(sheet):
    rubric, path = sheet
    _set(path, {("P1.a.1", JANE): 3, ("P1.b", "Roe, Rick"): 8})
    with pytest.raises(ValueError, match="none were written") as err:
        fill_rubrics(rubric, path, path.parent / "Graded" / "{student}.md")
    message = str(err.value)
    # blanks aren't full credit; every student's are listed at once
    assert "Doe, Jane, P1: nothing entered for P1.a.2, P1.b, P1.c.1." in message
    assert "Roe, Rick, P1: nothing entered for P1.a.1, P1.a.2, P1.c.1." in message
    assert not (path.parent / "Graded").exists()


def test_a_score_with_scores_under_it_needs_them_all(sheet):
    rubric, path = sheet
    _set(path, {(row_id, JANE): value for row_id, value in
                {"P1.a": 5, "P1.a.1": 3, "P1.b": 8, "P1.c.1": 4}.items()})
    with pytest.raises(ValueError, match=r"Doe, Jane, P1\.a: 5 is entered, and so are scores under it, which "
                                         r"then have to add up to 5, with none left out\. Nothing entered for "
                                         r"P1\.a\.2\."):
        fill_rubrics(rubric, path, path.parent / "{student}.md")


def test_dash_needs_a_score_above_it(sheet):
    rubric, path = sheet
    _set(path, {(row_id, JANE): value for row_id, value in {**ITEMS, "P1.a.1": "-"}.items()})
    with pytest.raises(ValueError, match=r"Doe, Jane, P1: - entered for P1\.a\.1, but no part or problem above "
                                         r"it has a score to stand for it\."):
        fill_rubrics(rubric, path, path.parent / "{student}.md")


def test_unusable_entry_is_listed_with_the_rest(sheet):
    rubric, path = sheet
    _set(path, {(row_id, JANE): value for row_id, value in {**ITEMS, "P1.a": 5, "P1.c.1": "x"}.items()})
    with pytest.raises(ValueError) as err:
        fill_rubrics(rubric, path, path.parent / "{student}.md")
    assert str(err.value).splitlines()[1:] == [
        "  - Doe, Jane, P1.c.1: 'x' isn't a number or -",
        "  - Doe, Jane, P1.a: 5 is entered, but its items add up to 5.5 (3.5 for P1.a.1 + 2 for P1.a.2)",
    ]


def test_problem_not_graded_until_something_is_entered(tmp_path):
    _write(tmp_path, "P1/P1-Rubric.md", RUBRIC)
    _write(tmp_path, "P2/P2-Rubric.md", "---\ntitle: 'Mixing'\n---\n\n##### (a) ( / 5 ) Mix\n\n- [ / 5] x\n")
    manifest = _write(tmp_path, "Exam-Rubric.md", "---\ntitle: Final\nauthor: student_name\nproblems:\n"
                      "  - P1/P1-Rubric.md\n  - P2/P2-Rubric.md\n---\n")
    sheet = tmp_path / "Scores.xlsx"
    write_score_sheet(manifest, [JANE], sheet)
    assert [row[0] for row in _rows(sheet)[1:] if row[0]][-4:] == ["P2", "P2 codes", "P2.a", "P2.a.1"]
    result, text = _fill(manifest, sheet, {"P1": 18})
    (jane,) = result.students
    assert jane.problems == {1: (18, 20), 2: (None, 5)} and jane.total is None
    assert "## Problem 1: Brayton cycle\n\n( 18 / 20 )\n" in text  # under the problem's heading
    _, text = _fill(manifest, sheet, {"P2.a.1": 4})
    assert "## Problem 2: Mixing\n\n##### (a) ( / 5 ) Mix\n\n- [4 / 5] x" in text


@pytest.mark.parametrize(
    "entries, message",
    [
        ({**ITEMS, "P1 codes": "Q"}, "no code 'Q' for problem 1"),
        ({**ITEMS, "P1.a.2": "two"}, "'two' isn't a number or -"),
    ],
)
def test_fill_rubrics_rejects_unusable_entries(sheet, tmp_path, entries, message):
    rubric, path = sheet
    _codes(tmp_path / "Codes.csv", [])
    _set(path, {(row_id, JANE): value for row_id, value in entries.items()})
    with pytest.raises(ValueError, match=message):
        fill_rubrics(rubric, path, tmp_path / "{student}.md", codes=tmp_path / "Codes.csv")


@pytest.mark.parametrize(
    "line, message",
    [
        (["A", "P1.x.9", "-1", ""], "no item, part or problem 'P1.x.9'"),
        (["A", "P1.a", "-1", ""], "P1.a has 2 items to score"),
        (["A", "P1.a.1", "lots", ""], "points should be a number"),
    ],
)
def test_fill_rubrics_rejects_unusable_codes(sheet, tmp_path, line, message):
    rubric, path = sheet
    _codes(tmp_path / "Codes.csv", [line])
    with pytest.raises(ValueError, match=message):
        fill_rubrics(rubric, path, tmp_path / "{student}.md", codes=tmp_path / "Codes.csv")


def test_code_comment_shows_points_actually_taken(sheet, tmp_path):
    rubric, path = sheet
    _codes(tmp_path / "Codes.csv", [
        ["B", "P1.a.2", "-5", "Big mistake"],  # the item is only worth 2
        ["C", "P1.a.2", "0", "Note the units"],  # a comment, no points
    ])
    entries = {"P1 codes": "B C", "P1.a.1": 4, "P1.b": 10, "P1.c.1": 4}
    result, text = _fill(rubric, path, entries, codes=tmp_path / "Codes.csv")
    assert "- [0 / 2] Work" in text
    assert "- *B:* Big mistake ($-2$)\n- *C:* Note the units\n" in text
    assert result.students[0].total == 18


def test_fill_rubrics_warns_about_scores_over_the_points(sheet):
    rubric, path = sheet
    result, _ = _fill(rubric, path, {**ITEMS, "P1.a.2": 5})
    assert result.warnings == ["Doe, Jane, P1.a.2: 5 is more than the 2 possible"]


def test_fill_rubrics_replaces_only_its_own_rubrics(graded, tmp_path):
    rubric, sheet, codes = graded
    out = tmp_path / "Graded" / "{student}.md"
    fill_rubrics(rubric, sheet, out, codes=codes)
    fill_rubrics(rubric, sheet, out, codes=codes)  # its own: replaced
    (tmp_path / "Graded" / "Roe, Rick.md").write_text("# graded by hand\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="wasn't written by fill_rubrics"):
        fill_rubrics(rubric, sheet, out, codes=codes)
    with pytest.raises(ValueError, match=r"\{student\}"):
        fill_rubrics(rubric, sheet, tmp_path / "all.md")


def test_cli_sheet_and_fill(graded, tmp_path, capsys):
    from kilojoule.rubric.__main__ import main

    rubric, _, codes = graded
    names = tmp_path / "names.txt"
    names.write_text("Doe, Jane\nRoe, Rick\n\n", encoding="utf-8")
    assert main(["sheet", str(rubric), "--students", str(names), "-o", str(tmp_path / "S.xlsx")]) == 0
    assert "for 2 students" in capsys.readouterr().out
    _set(tmp_path / "S.xlsx", {("P1", "Roe, Rick"): "20"})
    assert main(["fill", str(rubric), str(tmp_path / "S.xlsx"), "-o", str(tmp_path / "G" / "{student}.md"),
                 "--codes", str(codes), "--totals", str(tmp_path / "T.csv")]) == 0
    out = capsys.readouterr().out
    assert "Roe, Rick  20 / 20" in out and "Doe, Jane  not graded: P1" in out
    assert main(["fill", str(rubric), str(tmp_path / "S.xlsx"), "-o", str(tmp_path / "one.md")]) == 1


# ---------------------------------------------------------------- rendering
def _latex(path):
    """`path` rendered through rubric.lua to LaTeX, and pandoc's warnings"""
    done = subprocess.run(
        ["pandoc", "-d", str(DEFAULTS_FILE), str(path), "-t", "latex", "-s", "-o", "-"],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    warnings = [w for w in done.stderr.splitlines() if "rubric:" in w and "outside any part" not in w]
    return done.stdout, warnings


@needs_pandoc
def test_filled_rubrics_render_dashes_and_totals(graded, tmp_path):
    rubric, sheet, codes = graded
    fill_rubrics(rubric, sheet, tmp_path / "G" / "{student}.md", codes=codes)
    latex, warnings = _latex(tmp_path / "G" / "Roe, Rick.md")
    assert warnings == []
    assert "\\rubricpart{a}{--}{6}" in latex and "\\pts{--}{4}" in latex
    assert "\\scorebox{20}{\\textbf{20}}" in latex  # the problem's score is the total
    latex, warnings = _latex(tmp_path / "G" / "Doe, Jane.md")
    assert warnings == [] and "\\scorebox{11.5}{\\textbf{20}}" in latex


@needs_pandoc
def test_dash_with_no_score_above_is_flagged_when_rendering(tmp_path):
    path = _write(tmp_path, "R.md", "##### (a) ( / 6 ) x\n\n- [- / 4] y\n- [2 / 2] z\n")
    _, warnings = _latex(path)
    assert len(warnings) == 1 and "has no part score to stand for it" in warnings[0]


@pytest.mark.skipif(
    not (shutil.which("pandoc") and shutil.which("pdflatex")), reason="needs pandoc and pdflatex"
)
def test_score_sheet_key_and_filled_pdf_render(graded, tmp_path):
    rubric, sheet, codes = graded
    write_score_sheet(rubric, STUDENTS, tmp_path / "New.xlsx", key=tmp_path / "Key.pdf")
    assert (tmp_path / "Key.pdf").stat().st_size > 1000
    assert not list(tmp_path.glob("tmp*.md"))  # the keyed copy is cleaned up
    result = fill_rubrics(rubric, sheet, tmp_path / "G" / "{student}.md", codes=codes, pdf=True)
    for student in result.students[:2]:
        assert student.pdf.exists()
        # only the test rubric's deliberate item outside any part is flagged
        assert [w for w in student.render_warnings if "outside any part" not in w] == []
