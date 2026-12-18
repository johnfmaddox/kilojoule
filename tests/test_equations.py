"""Tests for ``#=`` lines in %%showcalc (roadmap feature 2): equations a
cell shows and never runs."""

import logging

import pytest

import kilojoule.display as display
from kilojoule._showcalc import parse_cell, unknowns
from kilojoule._showcalc.parse import CommentBlock, Equation, Statement
from kilojoule.display import Calculations
from kilojoule.organization import PropertyDict
from kilojoule.rubric import _markers
from kilojoule.units import Quantity

UNKNOWN = r"{\color{red}\underline{"


@pytest.fixture(autouse=True)
def _fresh():
    unknowns.reset()
    yield
    unknowns.reset()


def _calc(source, namespace=None, **kwargs):
    namespace = {"Quantity": Quantity} if namespace is None else namespace
    return Calculations(namespace=namespace, input_string=source, **kwargs)


def _squeezed(text):
    return text.replace("\\ ", "").replace(" ", "")


# ------------------------------------------------------------ the grammar


@pytest.mark.parametrize(
    "text, sides",
    [
        (" Qdot - Wdot = mdot*(h[2] - h[1])", ("Qdot - Wdot", "mdot*(h[2] - h[1])")),
        (" a = b = c", ("a", "b", "c")),
        (" y = f(x=1, n=2)", ("y", "f(x=1, n=2)")),
        (" a == b", ("a == b",)),
        (" x <= y = z >= w", ("x <= y", "z >= w")),
        (" s = '=#' + t", ("s", "'=#' + t")),
    ],
)
def test_an_equation_is_split_at_its_top_level_equals_signs(text, sides):
    assert _markers.split_equation(text)[0] == sides


def test_a_marker_ends_an_equation():
    sides, marker, line = _markers.split_equation(" a = b   #[show=sn] note")
    assert sides == ("a", "b") and marker == "[show=sn] note" and line == 0


@pytest.mark.parametrize("text", [" a = = b", " = b", " a = b +", " a = 3x"])
def test_an_equation_that_doesnt_parse_is_a_syntax_error(text):
    with pytest.raises(SyntaxError):
        _markers.split_equation(text)


def test_an_equation_with_an_open_bracket_goes_on_to_the_next_line():
    lines = _markers.equation_lines("#= a = (b\n#=   + c)  #[3]\nx = 1\n")
    assert len(lines) == 1
    line = lines[0]
    assert (line.row, line.last_row, line.marker_row) == (1, 2, 2)
    assert line.sides == ("a", "(b\n   + c)")


def test_a_rule_of_equals_signs_is_an_ordinary_comment():
    assert _markers.equation_lines("#=====\nx = 1\n") == []


@pytest.mark.parametrize(
    "source",
    ["x = 1  #= x = 1\n", "for i in range(2):\n    #= y = i\n    y = i\n", "#= a = (b\n\nx = 1\n"],
)
def test_an_equation_that_isnt_shown_is_a_problem(source):
    problems = _markers.equation_problems(source)
    assert len(problems) == 1 and "isn't shown" in problems[0][1]


def test_a_bad_marker_ending_an_equation_is_a_problem():
    problems = _markers.equation_problems("#= a = b  #[3 bxo]\n")
    assert problems and "bxo" in problems[0][1]


# --------------------------------------------------------------- the cell


def test_equations_come_in_order_with_the_statements_and_comments():
    cell = parse_cell("# intro\n#= a = b\nx = 1\n# between\n#= c = d\n# after\n")
    kinds = [type(part).__name__ for part in cell.parts]
    assert kinds == ["CommentBlock", "Equation", "Statement", "CommentBlock", "Equation", "CommentBlock"]
    assert all("=" not in part.text for part in cell.parts if isinstance(part, CommentBlock))


def test_markers_apply_to_the_equation_they_end_or_stand_above():
    source = "#= a = b  #[box]\n#[show=sn]\n#= c = d\nx = 1  #[hide]\n"
    options = parse_cell(source).display_options
    assert options[_markers.EquationRef(1)].box
    assert options[_markers.EquationRef(3)].show == "sn"
    assert options[0].hide


def test_a_marker_above_an_equation_doesnt_reach_the_statement_below_it():
    _, markers = _markers.scan_code("#[3] energy\n#= a = b\nx = 1\n")
    assert markers[0].equation == 2 and markers[0].stmt is None


# --------------------------------------------------------------- display


def test_an_equation_shows_its_symbolic_form_and_runs_nothing():
    namespace = {"mdot": Quantity(2, "kg/s")}
    output = _calc("#= Qdot - Wdot = mdot*(h[2] - h[1])\n", namespace).cell_output
    assert r"\dot{Q} - \dot{W}" in output and r"\dot{m}" in output
    assert "2" not in output.replace("{ 2 }", "")  # no value substituted
    assert UNKNOWN not in output
    assert set(namespace) - {"__builtins__"} == {"mdot"}


def test_a_chain_of_equals_signs():
    output = _squeezed(_calc("#= a = b = c\n").cell_output)
    assert "a&=b=c" in output


def test_show_n_substitutes_the_known_values_and_highlights_the_rest():
    namespace = {"mdot": Quantity(2, "kg/s"), "Qdot": Quantity(50, "kW")}
    output = _calc("#= Qdot - Wdot = mdot*(h[2] - h[1])  #[show=sn]\n", namespace).cell_output
    rows = output.split("\\\\")
    assert len(rows) == 2
    assert "50" in rows[1] and UNKNOWN + r"\dot{W}}}" in rows[1]
    assert UNKNOWN not in rows[0]


def test_the_substituted_form_is_left_out_when_nothing_is_known():
    output = _calc("#= a = b*c  #[show=sn]\n").cell_output
    assert "\\\\" not in output and UNKNOWN not in output


def test_the_default_stages_are_a_setting(monkeypatch):
    monkeypatch.setattr(display, "equation_stages", "n")
    output = _calc("#= y = 2*x\n", {"x": 3}).cell_output
    assert "3" in output and "\\\\" not in output


def test_the_setting_is_in_params():
    from kilojoule import params
    from kilojoule._params import ParameterError

    assert params["display.equation_show"] == "s"
    with pytest.raises(ParameterError):
        params["display.equation_show"] = "sr"


def test_box_and_hide():
    output = _calc("#= a = b  #[box]\n#= c = d  #[hide]\n").cell_output
    assert r"\boxed{ a &= b }" not in output and r"\Aboxed{ a &= b }" in output
    assert "c" not in output.replace("\\begin", "").replace("\\end", "")


def test_r_in_show_is_dropped_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        output = _calc("#= y = 2*x  #[show=snr]\n", {"x": 3}).cell_output
    assert "no result" in caplog.text
    assert "3" in output


def test_a_call_that_might_do_more_than_calculate_isnt_run():
    calls = []

    def lookup(T):
        calls.append(T)
        return Quantity(1, "kJ/kg")

    namespace = {"lookup": lookup, "T_1": Quantity(300, "K"), "Quantity": Quantity}
    output = _calc("#= h_1 = lookup(T=T_1)  #[show=sn]\n", namespace).cell_output
    assert calls == []
    assert "300" in output


def test_a_table_entry_the_table_doesnt_have_is_a_symbol():
    T = PropertyDict("T", units="K")
    T["1"] = Quantity(310, "K")
    output = _calc("#= T[1] = T[5]  #[show=n]\n", {"T": T}).cell_output
    assert "310" in output and UNKNOWN in output
    assert "5" not in T.dict


def test_an_equation_doesnt_make_or_list_unknowns():
    namespace = {"Quantity": Quantity}
    output = _calc("#= a = b  #[show=sn]\nx = 1\n", namespace).cell_output
    assert "**Unknowns**" not in output
    assert unknowns.registry(namespace).entries == {}


def test_an_unknown_from_an_earlier_line_is_shown_as_one():
    namespace = {"Quantity": Quantity, "c": 2}
    output = _calc("a = b*c\n#= a = b*c  #[show=sn]\n", namespace).cell_output
    equation = output.split("\\begin")[-1]
    assert UNKNOWN in equation and "2" in equation


def test_strict_mode_still_shows_undefined_names_as_symbols():
    output = _calc("#= a = b\n", strict=True).cell_output
    assert "a" in output and "b" in output


def test_comments_dont_show_the_equation_text():
    output = _calc("# text\n#= a = b\n", comments=True).cell_output
    assert "text" in output and "= a = b" not in output


def test_a_marked_equation_is_a_rubric_item():
    namespace = {"Quantity": Quantity, "x": 3}
    _calc("#= y = 2*x   #[3] the energy balance\n", namespace)
    (run,) = list(_markers.SESSION_RUNS.values())[-1:]
    (item,) = run[0]["items"]
    assert item["label"] == "the energy balance" and item["points"] == 3
    assert _squeezed(item["math"]) == r"y&=2\cdotx"


def test_a_rubric_item_takes_its_markers_letters():
    namespace = {"Quantity": Quantity, "x": 3}
    _calc("#= y = 2*x   #[2 sn] y\n", namespace)
    (item,) = list(_markers.SESSION_RUNS.values())[-1][0]["items"]
    assert len(item["math"].split("\\\\")) == 2 and "3" in item["math"]


def test_export_rubric_warns_about_an_equation_that_isnt_shown():
    from kilojoule.rubric._notebook import build_rubric

    def code(source):
        return {"cell_type": "code", "source": source, "outputs": [], "metadata": {}}

    nb = {"cells": [code("%%showcalc\nx = 1  #= x = 1\n"), code("y = 2  #= y = 2\n")]}
    warnings = "\n".join(build_rubric(nb, "p.ipynb").warnings)
    assert "line 2: `#= x = 1` isn't shown" in warnings
    assert "y = 2" not in warnings  # only %%showcalc cells show #= lines
