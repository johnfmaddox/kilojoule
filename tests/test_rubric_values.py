"""Rubric items' values and the two hash files (roadmap feature 23, step 1,
D136, D137): what a marked line records, `manual` and `tol=`, the items
numbered as the score sheet numbers them, the instructor's file with every
valued item and the students' file with the find answers only"""

import json

import pytest

import kilojoule.display as kd
from kilojoule import solution_hash
from kilojoule.rubric import _answers
from kilojoule.rubric._markers import parse_marker
from kilojoule.rubric._notebook import build_rubric
from kilojoule.rubric._scores import score_rows
from kilojoule.units import Quantity


def _run(source, monkeypatch, namespace=None):
    """Run a %%showcalc cell on `source`: (markdown, its saved metadata)"""
    shown = []
    monkeypatch.setattr(kd, "display", lambda obj, **kw: shown.append((obj, kw)))
    namespace = {"Quantity": Quantity, **(namespace or {})}
    kd.Calculations(namespace=namespace, input_string=source)
    obj, kw = shown[-1]
    return obj.data, kw.get("metadata", {}).get("kilojoule", {})


def _items(source, monkeypatch, namespace=None):
    return _run(source, monkeypatch, namespace)[1]["rubric"]["items"]


def _cell(source, monkeypatch, namespace=None):
    markdown, saved = _run(source, monkeypatch, namespace)
    output = {"output_type": "display_data", "data": {"text/markdown": markdown}, "metadata": {"kilojoule": saved}}
    return {"cell_type": "code", "metadata": {}, "outputs": [output], "source": f"%%showcalc\n{source}",
            "execution_count": None}


def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


# ---------------------------------------------------------------- markers


def test_manual_and_tol_go_on_rubric_items():
    assert parse_marker("[3 manual] Method").manual and parse_marker("[3 manual] Method").text == "Method"
    assert parse_marker("[3 tol=5%]").tol == pytest.approx(0.05)
    assert parse_marker("[5 find tol=2.5%]").tol == pytest.approx(0.025)
    assert parse_marker("[manual]") is None  # not on an item: an ordinary comment
    for text, says in (("[3 tol=5]", "needs a percentage"), ("[3 tol=0%]", "needs a percentage"),
                       ("[3 tol=1% tol=2%]", "repeats `tol=`"), ("[3 manual manual]", "appears twice")):
        assert parse_marker(text) is None
        from kilojoule.rubric._markers import marker_problem

        assert says in marker_problem(text), text


# --------------------------------------------------------- what's recorded


def test_a_marked_line_records_what_it_assigns(monkeypatch):
    items = _items(
        "#[3] Exit temperature\n"
        "T_2 = Quantity(300, 'K') + Quantity(25, 'delta_degC')\n"
        "W, Q = Quantity(2, 'kW'), Quantity(5, 'kW')  #[2 find]\n"
        "eta = W/Q  #[+]\n"
        "n = 4  #[1 manual tol=5%]\n"
        "s = 'text'  #[1]\n"
        "for i in range(2):  #[1]\n"
        "    x = i\n", monkeypatch)
    first, second, third, n, text, loop = items
    [value] = first["values"]
    assert value["target"] == "T_2" and not value["find"]
    assert (value["value"]["base"], value["value"]["base_units"]) == (325.0, "K")  # units: as the notebook shows it
    assert [(v["target"], v["find"], v["value"]["base"]) for v in second["values"]] == [
        ("W", True, 2000.0), ("Q", True, 5000.0)]
    assert third["kind"] == "append" and third["values"][0]["value"] == {"base": 0.4, "base_units": "", "units": ""}
    assert third.get("manual") is None and n["manual"] is True and n["tol"] == pytest.approx(0.05)
    assert text.get("values") is None and loop.get("values") is None  # text and loops: by hand
    assert n["values"][0]["value"]["base"] == 4.0


def test_an_if_records_its_branchs_assignments_and_a_summary_its_quantities(monkeypatch):
    items = _items(
        "Re = 1000  #[-]\n"
        "if Re < 2300:  #[2] Friction factor\n"
        "    f = 64/Re\n"
        "else:\n"
        "    g = 0.3164/Re**0.25\n"
        "kj_summary = None\n", monkeypatch)
    branch = items[1]
    assert [v["target"] for v in branch["values"]] == ["f"]  # the branch that ran, not g
    assert branch["values"][0]["value"]["base"] == pytest.approx(0.064)
    items = _items("a = Quantity(2, 'm')\nb = Quantity(3, 's')\nQuantities(['a', 'b'])  #[1] Givens\n", monkeypatch,
                   {"Quantities": kd.Quantities})
    assert [v["target"] for v in items[0]["values"]] == ["a", "b"]


def test_a_value_assigned_again_later_in_the_cell_is_the_one_the_line_made(monkeypatch):
    items = _items("x = Quantity(1, 'm')  #[1]\nx = Quantity(2, 'm')\n", monkeypatch)
    assert items[0]["values"][0]["value"]["base"] == 1.0


def test_value_records():
    record = _answers.value_record(Quantity(25, "degC"))
    assert record == {"base": 298.15, "base_units": "K", "units": "degC"}
    assert _answers.value_record(Quantity([1, 2], "kPa"))["base"] == [1000.0, 2000.0]
    assert _answers.value_record(3) == {"base": 3.0, "base_units": "", "units": ""}
    for value in (True, "text", None, float("nan"), object()):
        assert _answers.value_record(value) is None


# --------------------------------------------------------------- numbering


def _notebook(monkeypatch):
    return {"cells": [
        _md("# Turbine"),
        _md("## (a) [10 points] Find the power."),
        _cell("#[3] Mass flow\nmdot = Quantity(2, 'kg/s')\n"
              "Wdot = mdot*Quantity(500, 'kJ/kg')  #[4 find] Power\n"
              "\"a note\"  #[-]\n"
              "eta = Quantity(0.85, '')  #[3 manual]\n", monkeypatch),
        _md("## (b) [5 points] Explain."),
        _cell("T = Quantity(25, 'degC')  #[2 tol=5%] Read from the chart\n"
              "\"Why\"  #[3]\n", monkeypatch),
    ]}


def test_items_are_numbered_as_the_score_sheet_numbers_them(monkeypatch):
    nb = _notebook(monkeypatch)
    build = build_rubric(nb, "Turbine-Solution.ipynb")
    rows = {r.id: r for r in score_rows(build.markdown)}
    assert [v["item"] for v in build.values] == ["a.1", "a.2", "a.3", "b.1"]
    for value in build.values:
        assert rows[f"P1.{value['item']}"].points == value["points"]
    power = build.values[1]
    assert power["label"] == "Power" and power["values"][0]["find"] and power["values"][0]["target"] == "Wdot"
    assert build.values[2]["manual"] and build.values[3]["tol"] == pytest.approx(0.05)


# ------------------------------------------------------------- hash files


def test_the_two_hash_files(monkeypatch, tmp_path):
    solution = tmp_path / "Solution" / "Turbine-Solution.ipynb"
    solution.parent.mkdir()
    solution.write_text(json.dumps(_notebook(monkeypatch)))
    student = tmp_path
    made = _answers.write_hashes(solution, rubric=solution.with_name("Turbine-Rubric.md"), student=student)
    assert made.instructor == solution.with_name("Turbine-Hashes.json") and made.items == 4
    assert made.student == student / ".solution_hashes" and made.answers == 1
    mine = json.loads(made.instructor.read_text())
    assert [i["item"] for i in mine["items"]] == ["a.1", "a.2", "a.3", "b.1"]
    power = mine["items"][1]
    assert power["find"] and power["points"] == 4.0 and power["targets"]["Wdot"]["value"]["base"] == 1e6
    assert mine["items"][2]["manual"] and mine["items"][3]["tol"] == pytest.approx(0.05)
    theirs = json.loads(made.student.read_text())
    assert list(theirs) == ["Wdot"]  # the find answers only
    # the students' file checks as check_solution does: a hash of the quantity, in other units too
    assert theirs["Wdot"]["hashes"] == [solution_hash.hashq(Quantity(1000, "kW"), sigfigs=3, verbose=False)[0]]
    assert solution_hash.hashq(Quantity(1, "MW"), sigfigs=3, verbose=False)[0] in mine["items"][1]["targets"]["Wdot"]["hashes"]
    assert theirs["Wdot"]["units"] == "<Unit('kJ/s')>" and theirs["Wdot"]["sigfigs"] == 3
    shown = []
    monkeypatch.setattr(solution_hash, "display", lambda obj: shown.append(obj))
    body, kind = solution_hash.check_solution("Wdot", value=Quantity(1.0004, "MW"), filename=str(made.student),
                                              namespace={}, single_check=False)
    assert kind == "correct"
    # checks: none (an exam's) leaves the students' file out, and removes one written before
    made = _answers.write_hashes(solution, rubric=solution.with_name("Turbine-Rubric.md"), student=student,
                                 checks="none")
    assert made.student is None and not (student / ".solution_hashes").exists()
    assert "checks are none" in made.warnings[0]
    with pytest.raises(ValueError, match="checks='all'"):
        _answers.write_hashes(solution, student=student, checks="all")


def test_hand_written_hashes_are_kept_in_the_students_file(monkeypatch, tmp_path):
    solution = tmp_path / "Solution" / "Turbine-Solution.ipynb"
    solution.parent.mkdir()
    solution.write_text(json.dumps(_notebook(monkeypatch)))
    (solution.parent / ".solution_hashes").write_text(json.dumps({"x_old": {"hashes": ["abc"]}}))
    made = _answers.write_hashes(solution, student=tmp_path)
    assert set(json.loads(made.student.read_text())) == {"x_old", "Wdot"}


def test_a_problem_build_writes_both(monkeypatch, tmp_path):
    from kilojoule.assignments import build_problem

    folder = tmp_path / "Turbine"
    solution = folder / "Solution" / "Turbine-Solution.ipynb"
    solution.parent.mkdir(parents=True)
    solution.write_text(json.dumps({**_notebook(monkeypatch), "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    result = build_problem(folder, pdf=False, exports=False)
    assert (folder / "Solution" / "Turbine-Hashes.json").is_file()
    assert set(json.loads((folder / ".solution_hashes").read_text())) == {"Wdot"}
    assert "Turbine-Hashes.json (4 items)" in result.report() and ".solution_hashes (1 answer)" in result.report()
    result = build_problem(folder, pdf=False, exports=False, checks="none")
    assert not (folder / ".solution_hashes").exists()
