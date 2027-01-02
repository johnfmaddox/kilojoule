# -*- coding: utf-8 -*-
"""Tests for scoring correct answers automatically: matching a check's values with a problem's answers,
and score_checks filling the score sheet."""

import csv
import json

import numpy as np
import pytest

openpyxl = pytest.importorskip("openpyxl")

from kilojoule.rubric import fill_rubrics, match_items, score_checks, write_score_sheet  # noqa: E402
from kilojoule.display._records import value_record  # noqa: E402
from kilojoule.rubric._answers import read_answers  # noqa: E402
from kilojoule.rubric._autoscore import AUTHOR, FILL, canonical, close_setting, match_target  # noqa: E402
from kilojoule.rubric._check import check_path  # noqa: E402
from kilojoule.units import Quantity  # noqa: E402

JANE, RICK = "Doe, Jane", "Roe, Rick"


def _values(**named):
    return {name.replace("__", "."): value_record(v) for name, v in named.items()}


def _match(solution, student, name="x", student_name=None, **options):
    values = {student_name or name: value_record(student)} if student is not None else {}
    return match_target(name, value_record(solution), values, **options)


# ---------------------------------------------------------------- matching


@pytest.mark.parametrize("written, same", [
    ("T[2]", "T['2']"), ("T[2]", "T[ 2 ]"), ("q[2, 3]", "q['2-3']"), ("q[2,3]", "q[2, 3]"),
    ("T['2s']", "T[\"2s\"]"), ("Wdot_T", "Wdot_T"),
])
def test_names_are_compared_as_code_writes_them(written, same):
    assert canonical(written) == canonical(same)


def test_a_value_agrees_at_three_significant_figures_in_any_units():
    assert _match(Quantity(7.28955, "W/m^2/K"), Quantity(7.29, "W/m^2/K")).kind == "correct"
    assert _match(Quantity(7.28955, "W/m^2/K"), Quantity(0.00729, "kW/m^2/K")).kind == "correct"
    assert _match(Quantity(7.28955, "W/m^2/K"), Quantity(7.30, "W/m^2/K")).kind == "close"
    # the same number in other dimensions isn't correct
    assert _match(Quantity(7.29, "W/m^2/K"), Quantity(7.29, "W/m/K")).kind == "wrong"


def test_tol_widens_correct():
    assert _match(Quantity(100, "kPa"), Quantity(104, "kPa"), tol=0.05).kind == "correct"
    assert _match(Quantity(100, "kPa"), Quantity(106, "kPa"), tol=0.05).kind == "wrong"


def test_a_value_under_another_name_is_renamed():
    m = match_target("Rprime_tot", value_record(Quantity(0.4244, "K*m/W")),
                     _values(R_total=Quantity(0.4244, "K*m/W"), other=Quantity(1, "m")))
    assert (m.kind, m.found) == ("renamed", "R_total")
    assert "found as R_total" in m.text()


@pytest.mark.parametrize("student, slip", [
    (Quantity(3863, "W/m^2/K"), "1.5% off"),
    (Quantity(-381, "W"), "its sign"),
    (Quantity(0.381, "W"), "a factor of 1000"),
    (Quantity(381, "kW"), "a factor of 1000"),
])
def test_close_values_say_what_is_off(student, slip):
    solution = Quantity(3806, "W/m^2/K") if slip.endswith("off") else Quantity(381, "W")
    m = _match(solution, student)
    assert (m.kind, m.slip) == ("close", slip)


def test_celsius_for_kelvin_is_close():
    m = _match(Quantity(298.15, "K"), Quantity(25, "K"))
    assert (m.kind, m.slip) == ("close", "273.15 off (°C for K)")


def test_units_dropped_is_close_in_the_solutions_units_or_base_units():
    m = _match(Quantity(25.06, "m"), 25.06)
    assert (m.kind, m.slip) == ("close", "its units dropped")
    assert _match(Quantity(2.506, "km"), 2.506).slip == "its units dropped"
    assert _match(Quantity(2.506, "km"), 2506).slip == "its units dropped"
    assert _match(Quantity(2.506, "km"), 7.0).kind == "wrong"


def test_far_off_is_wrong_and_no_name_is_missing():
    assert _match(Quantity(381, "W"), Quantity(500, "W")).kind == "wrong"
    m = _match(Quantity(381, "W"), None)
    assert m.kind == "missing" and "not found" in m.text()


def test_arrays_agree_element_by_element():
    x = Quantity(np.array([1.0, 2.0, 3.0]), "m")
    assert _match(x, Quantity(np.array([1.0, 2.0, 3.0]), "m")).kind == "correct"
    assert _match(x, Quantity(np.array([1.0, 2.0, 3.01]), "m")).kind == "close"
    assert _match(x, Quantity(np.array([1.0, 2.0]), "m")).kind == "wrong"


def test_a_value_too_large_to_keep_is_wrong_not_an_error():
    m = match_target("x", value_record(Quantity(1, "m")), {"x": {"too_large": True, "shape": [20000]}})
    assert m.kind == "wrong" and "too large" in m.value


def test_items_are_correct_when_all_their_values_are(tmp_path):
    answers = tmp_path / "P-Answers.toml"
    answers.write_text(
        '["a.1"]\npoints = 2\nvalue.p_2 = "800 kPa"\nvalue.T_2 = "600 K"\n\n'
        '["a.2"]\npoints = 3\nmanual = true\nvalue.w = "300 kJ/kg"\n\n'
        '["b.1"]\npoints = 4\n', encoding="utf-8")
    items = read_answers(answers)
    both = match_items(items, _values(p_2=Quantity(800, "kPa"), T_2=Quantity(600, "K"), w=Quantity(300, "kJ/kg")))
    assert [(m.row, m.correct, m.scored) for m in both] == [("P1.a.1", True, True), ("P1.a.2", True, False)]
    one = match_items(items, _values(p_2=Quantity(800, "kPa"), T_2=Quantity(500, "K")), problem=2)
    assert (one[0].row, one[0].correct, one[0].kind) == ("P2.a.1", False, "wrong")


# ---------------------------------------------------------------- the sheet

RUBRIC = """\
---
title: Pipe
generated-by: kilojoule.export_rubric
---

##### (a) ( / 9 ) Inside

- [ / 3] $\\overline{h}_i$
- [ / 2] Reynolds number
- [ / 4] By hand

##### (b) ( / 5 ) Outside

- [ / 3] $\\overline{h}_o$
- [ / 2] Log-mean temperature difference
"""

ANSWERS = """\
schema = 1

["a.1"]
points = 3
find = ["hbar_i"]
value.hbar_i = "7.28955 W/m**2/K"

["a.2"]
points = 2
value.Re = 13225.3

["b.1"]
points = 3
find = ["hbar_o"]
value.hbar_o = "3805.93 W/m**2/K"

["b.2"]
points = 2
manual = true
value.Delta_T_lm = "6.5 delta_degC"
"""

RIGHT = dict(hbar_i=Quantity(7.29, "W/m^2/K"), Re=13225.0, hbar_o=Quantity(3806, "W/m^2/K"),
             Delta_T_lm=Quantity(6.5, "delta_degC"))


@pytest.fixture
def problem(tmp_path):
    """A problem folder with its rubric and answers, a score sheet, and checks for two students"""
    folder = tmp_path / "Pipe"
    (folder / "Instructor" / "Rubric").mkdir(parents=True)
    (folder / "Pipe.ipynb").write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4,
                                                   "nbformat_minor": 5}), encoding="utf-8")
    rubric = folder / "Instructor" / "Rubric" / "Pipe-Rubric.md"
    rubric.write_text(RUBRIC, encoding="utf-8")
    (folder / "Instructor" / "Pipe-Answers.toml").write_text(ANSWERS, encoding="utf-8")
    sheet = tmp_path / "Scores.xlsx"
    write_score_sheet(rubric, [JANE, RICK], sheet)
    _check(tmp_path, JANE, **RIGHT)
    _check(tmp_path, RICK, **{**RIGHT, "hbar_i": Quantity(7.0, "W/m^2/K")})
    return rubric, sheet


def _check(tmp_path, student, failed="", **values):
    path = check_path(tmp_path / "Checks", student, "Pipe")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"student": student, "problem": "Pipe", "notebook": "x.ipynb",
                                "values": _values(**values), "failed": failed}), encoding="utf-8")


def _cells(sheet):
    ws = openpyxl.load_workbook(sheet)["Scores"]
    header = [c.value for c in ws[1]]
    return {(ws.cell(r, 1).value, header[c - 1]): ws.cell(r, c)
            for r in range(2, ws.max_row + 1) for c in range(4, len(header) + 1) if ws.cell(r, 1).value}


def _set(sheet, entries):
    wb = openpyxl.load_workbook(sheet)
    ws = wb["Scores"]
    header = [c.value for c in ws[1]]
    for (row_id, student), value in entries.items():
        (r,) = [c.row for c in ws["A"] if c.value == row_id]
        ws.cell(row=r, column=header.index(student) + 1, value=value)
    wb.save(sheet)


def test_correct_items_get_their_points_green_with_a_comment(problem, tmp_path):
    rubric, sheet = problem
    result = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    cells = _cells(sheet)
    assert [cells[(i, JANE)].value for i in ("P1.a.1", "P1.a.2", "P1.a.3", "P1.b.1", "P1.b.2")] == [3, 2, None, 3, None]
    assert [cells[(i, RICK)].value for i in ("P1.a.1", "P1.a.2", "P1.b.1")] == [None, 2, 3]
    cell = cells[("P1.a.1", JANE)]
    assert cell.fill.fgColor.rgb.endswith(FILL)
    assert cell.comment.author == AUTHOR and "hbar_i = 7.29 W/K/m²" in cell.comment.text
    # parts and problems aren't filled; the manual item stays for the grader
    assert cells[("P1.a", JANE)].value is None and cells[("P1", JANE)].value is None
    assert result.filled == 5
    assert "Doe, Jane  P1: 3 of 4 scored, 1 manual" in result.report()
    assert "Roe, Rick  P1: 2 of 4 scored, 1 manual, 1 wrong" in result.report()


def test_a_graders_entry_is_never_overwritten(problem, tmp_path):
    rubric, sheet = problem
    _set(sheet, {("P1.a.1", JANE): 1, ("P1.b", RICK): 4})
    score_checks(rubric, sheet, checks=tmp_path / "Checks")
    cells = _cells(sheet)
    assert cells[("P1.a.1", JANE)].value == 1 and cells[("P1.a.1", JANE)].comment is None
    assert cells[("P1.a.2", JANE)].value == 2
    # a part scored by the grader stands for its items: none filled under it
    assert cells[("P1.b.1", RICK)].value is None


def test_checking_again_refreshes_its_own_cells(problem, tmp_path):
    rubric, sheet = problem
    score_checks(rubric, sheet, checks=tmp_path / "Checks")
    again = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    assert (again.filled, again.kept, again.cleared) == (0, 5, 0)
    # Jane's notebook changed: hbar_o now wrong, so its score is cleared
    _check(tmp_path, JANE, **{**RIGHT, "hbar_o": Quantity(3000, "W/m^2/K")})
    # the grader changed Jane's Reynolds number to 1, and scored Rick's part (b) as a whole
    _set(sheet, {("P1.a.2", JANE): 1, ("P1.b", RICK): 5})
    third = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    cells = _cells(sheet)
    assert cells[("P1.b.1", JANE)].value is None and "not scored" in cells[("P1.b.1", JANE)].comment.text
    assert not cells[("P1.b.1", JANE)].fill.fgColor.rgb.endswith(FILL)
    assert cells[("P1.a.2", JANE)].value == 1  # the grader's
    assert cells[("P1.b.1", RICK)].value is None  # under the grader's part score
    assert third.cleared == 2


def test_fill_rubrics_reads_the_automatic_scores(problem, tmp_path):
    rubric, sheet = problem
    score_checks(rubric, sheet, checks=tmp_path / "Checks")
    _set(sheet, {("P1.a.3", JANE): 4, ("P1.b.2", JANE): 2})
    # Rick's blanks are still to be scored: a blank isn't full credit
    with pytest.raises(ValueError, match=r"Roe, Rick, P1: nothing entered for P1.a.1, P1.a.3, P1.b.2"):
        fill_rubrics(rubric, sheet, tmp_path / "Graded" / "{student}.md")
    _set(sheet, {("P1.a.1", RICK): 2, ("P1.a.3", RICK): 4, ("P1.b.2", RICK): 2})
    result = fill_rubrics(rubric, sheet, tmp_path / "Graded" / "{student}.md")
    assert [(s.student, s.total) for s in result.students] == [(JANE, 14), (RICK, 13)]


def test_a_code_on_items_that_all_have_numbers_is_listed(problem, tmp_path):
    rubric, sheet = problem
    score_checks(rubric, sheet, checks=tmp_path / "Checks")
    codes = tmp_path / "Codes.csv"
    codes.write_text("code,item,points,comment\nU,P1.a.1,-1,Units\n", encoding="utf-8")
    _set(sheet, {("P1 codes", JANE): "U", ("P1.a.3", JANE): 4, ("P1.b.2", JANE): 2,
                 ("P1.a.1", RICK): 2, ("P1.a.3", RICK): 4, ("P1.b.2", RICK): 2})
    result = fill_rubrics(rubric, sheet, tmp_path / "Graded" / "{student}.md", codes=codes)
    assert any("code U takes nothing off" in w and "P1.a.1" in w for w in result.warnings)


def test_what_is_missing_is_listed(problem, tmp_path):
    rubric, sheet = problem
    (tmp_path / "Checks" / f"{RICK}-Pipe.json").unlink()
    _check(tmp_path, JANE, failed="the kernel died")
    result = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    assert result.filled == 0
    assert any("Roe, Rick, P1: no check" in w for w in result.warnings)
    assert any("Doe, Jane, P1: the check failed: the kernel died" in w for w in result.warnings)
    assert "no check" in result.report()


def test_answers_that_differ_from_the_rubric_are_left_out(problem, tmp_path):
    rubric, sheet = problem
    answers = rubric.parents[1] / "Pipe-Answers.toml"
    answers.write_text(ANSWERS.replace('["a.2"]\npoints = 2', '["a.2"]\npoints = 5'), encoding="utf-8")
    result = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    assert any("P1.a.2: the answers file and the rubric differ" in w for w in result.warnings)
    assert _cells(sheet)[("P1.a.2", JANE)].value is None
    answers.unlink()
    result = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    assert any("P1: no answers file" in w for w in result.warnings)


def test_problems_can_be_named_for_a_rubric_outside_the_layout(problem, tmp_path):
    rubric, sheet = problem
    loose = tmp_path / "Pipe-Rubric.md"
    loose.write_text(RUBRIC, encoding="utf-8")
    assert score_checks(loose, sheet, checks=tmp_path / "Checks").filled == 0
    result = score_checks(loose, sheet, checks=tmp_path / "Checks", problems=[tmp_path / "Pipe"])
    assert result.filled == 5


def test_close_comes_from_kilojoule_toml(tmp_path):
    assert close_setting(tmp_path) == 0.02
    (tmp_path / "kilojoule.toml").write_text('[grading]\nclose = "5%"\n', encoding="utf-8")
    assert close_setting(tmp_path) == pytest.approx(0.05)
    (tmp_path / "kilojoule.toml").write_text('[grading]\nclose = 2\n', encoding="utf-8")
    with pytest.raises(ValueError, match="close"):
        close_setting(tmp_path)


def test_close_widens_close_not_correct(problem, tmp_path):
    rubric, sheet = problem
    _check(tmp_path, RICK, **{**RIGHT, "hbar_i": Quantity(7.0, "W/m^2/K")})  # 4% off
    narrow = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    assert next(m for m in narrow.matches[RICK][1] if m.item == "a.1").kind == "wrong"
    wide = score_checks(rubric, sheet, checks=tmp_path / "Checks", close="5%")
    item = next(m for m in wide.matches[RICK][1] if m.item == "a.1")
    assert (item.kind, item.targets[0].slip) == ("close", "4.0% off")
    assert _cells(sheet)[("P1.a.1", RICK)].value is None


def test_cli_score(problem, tmp_path, capsys):
    from kilojoule.rubric.__main__ import main

    rubric, sheet = problem
    assert main(["score", str(rubric), str(sheet), "--checks", str(tmp_path / "Checks")]) == 0
    assert "Scored 5 items automatically in Scores.xlsx" in capsys.readouterr().out


# ---------------------------------------------------------------- the grader's note


def test_every_item_checked_gets_a_comment_and_errors_go_on_the_problem_row(problem, tmp_path):
    rubric, sheet = problem
    path = check_path(tmp_path / "Checks", RICK, "Pipe")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["errors"] = [{"cell": 7, "name": "NameError", "value": "name 'k' is not defined", "first_line": "%%kilojoule"}]
    path.write_text(json.dumps(data), encoding="utf-8")
    score_checks(rubric, sheet, checks=tmp_path / "Checks")
    cells = _cells(sheet)
    wrong = cells[("P1.a.1", RICK)]
    assert wrong.value is None and wrong.comment.author == AUTHOR
    assert "not scored" in wrong.comment.text and "hbar_i = 7 W/K/m²; solution 7.29 W/K/m²" in wrong.comment.text
    assert "score it by hand" in cells[("P1.b.2", JANE)].comment.text  # correct, but manual
    assert cells[("P1.a.3", JANE)].comment is None  # no values: graded by hand
    assert "Cell 7 (%%kilojoule): NameError: name 'k' is not defined" in cells[("P1", RICK)].comment.text
    assert cells[("P1", JANE)].comment is None


def test_a_graders_comment_on_a_blank_cell_is_kept(problem, tmp_path):
    from openpyxl.comments import Comment

    rubric, sheet = problem
    wb = openpyxl.load_workbook(sheet)
    ws = wb["Scores"]
    (r,) = [c.row for c in ws["A"] if c.value == "P1.a.1"]
    ws.cell(row=r, column=4).comment = Comment("look at the units", "Grader")
    wb.save(sheet)
    score_checks(rubric, sheet, checks=tmp_path / "Checks")
    cell = _cells(sheet)[("P1.a.1", JANE)]
    assert cell.value is None and cell.comment.text == "look at the units"


def test_a_comment_follows_the_item_when_it_becomes_correct(problem, tmp_path):
    rubric, sheet = problem
    score_checks(rubric, sheet, checks=tmp_path / "Checks")
    assert _cells(sheet)[("P1.a.1", RICK)].value is None
    _check(tmp_path, RICK, **RIGHT)
    result = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    cell = _cells(sheet)[("P1.a.1", RICK)]
    assert cell.value == 3 and "Scored automatically" in cell.comment.text
    assert result.filled == 1


def test_checks_pages_and_the_summary(problem, tmp_path):
    from kilojoule.rubric._notes import note_path

    pypdf = pytest.importorskip("pypdf")
    rubric, sheet = problem
    result = score_checks(rubric, sheet, checks=tmp_path / "Checks")
    assert result.notes == [note_path(tmp_path / "Checks", JANE, "Pipe"), note_path(tmp_path / "Checks", RICK, "Pipe")]
    text = " ".join(" ".join(p.extract_text().split()) for p in pypdf.PdfReader(result.notes[1]).pages)
    assert "Checks: Roe, Rick" in text
    assert "Scored automatically: 5 of the 10 points checked (2 of 4 items)" in text
    assert "Not matched" in text and "hbar_i = 7 W/K/m²; solution 7.29 W/K/m²" in text
    assert "Correct, scored by hand (manual)" in text
    with open(result.summary, newline="", encoding="utf-8-sig") as f:
        table = list(csv.reader(f))
    assert table[0] == ["id", "points", "item", "correct", JANE, RICK]
    assert [row[:2] + row[3:] for row in table[1:]] == [
        ["P1.a.1", "3", "1/2", "correct", "wrong"],
        ["P1.a.2", "2", "2/2", "correct", "correct"],
        ["P1.b.1", "3", "2/2", "correct", "correct"],
        ["P1.b.2", "2", "2/2", "manual", "manual"],
    ]
    assert "Wrote 2 Checks pages and summary.csv in Checks" in result.report()


def test_notes_false_writes_no_pages(problem, tmp_path):
    rubric, sheet = problem
    result = score_checks(rubric, sheet, checks=tmp_path / "Checks", notes=False)
    assert result.notes == [] and result.summary is None
    assert not list((tmp_path / "Checks").glob("*.pdf"))
