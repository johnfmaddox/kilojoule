"""Tests for equations shown and never run: ``#=``
lines in %%kilojoule, and ``Equation("...")`` from any cell."""

import logging
import re

import pytest

import kilojoule.display as display
from kilojoule._params import params
from kilojoule._showcalc import labels, parse_cell, unknowns
from kilojoule._showcalc.unknowns import Unknown
from kilojoule._showcalc.parse import CommentBlock, EquationPart, Statement
from kilojoule.display import Calculations
from kilojoule.organization import Column
from kilojoule import _markers
from kilojoule.units import Quantity

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu "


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
    [
        "x = 1  #= x = 1\n",
        "#= a = (b\n\nx = 1\n",
        "def f():\n    #= y = 1\n    return 1\n",
        "with open(f) as g:\n    #= y = 1\n    y = 1\n",
        "if 1:\n    y = 1\n#= a = b\nelse:\n    y = 2\n",
    ],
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
    assert kinds == ["CommentBlock", "EquationPart", "Statement", "CommentBlock", "EquationPart", "CommentBlock"]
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
    assert "50" in rows[1] and UNKNOWN + r"\dot{W}}}}" in rows[1]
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
    assert r"& \boxed{ a = b }" in output and "Aboxed" not in output  # KaTeX has no \Aboxed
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
    T = Column("T", units="K")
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

    nb = {"cells": [code("%%kilojoule\nx = 1  #= x = 1\n"), code("y = 2  #= y = 2\n")]}
    warnings = "\n".join(build_rubric(nb, "p.ipynb").warnings)
    assert "line 2: `#= x = 1` isn't shown" in warnings
    assert "y = 2" not in warnings  # only %%kilojoule cells show #= lines


def test_a_columns_name_alone_is_a_symbol():
    m = Column("m", units="kg")
    Vol = Column("Vol", units="m^3")
    Vol["1"] = Quantity(3, "m^3")
    namespace = {"m": m, "Vol": Vol, "rho": Quantity(2, "kg/m^3"), "Quantity": Quantity}
    output = _calc("#= m = rho*Vol[1]  #[show=n]\n", namespace).cell_output
    assert "Column" not in output and UNKNOWN + "m}}}" in output and "3" in output


# ------------------------------------------------------ Equation("...")


@pytest.fixture
def shown(monkeypatch):
    """The Markdown each Equation displays, outside IPython"""
    blocks = []
    monkeypatch.setattr(display, "get_ipython", lambda: None)
    monkeypatch.setattr("builtins.print", blocks.append)
    return blocks


def test_equation_shows_where_its_created(shown):
    equation = display.Equation("Qdot - Wdot = mdot*(h[2] - h[1])", namespace={})
    (block,) = shown
    assert block == str(equation) and r"\dot{Q}" in block and "&=" in block
    assert repr(equation) == "Equation('Qdot - Wdot = mdot*(h[2] - h[1])')"


def test_equation_reads_the_values_where_its_created(shown):
    x = Quantity(3, "m")  # noqa: F841 (read by the equation)
    equation = display.Equation("y = 2*x", show="sn")
    assert len(equation.rows()) == 2 and "3" in equation.rows()[1] and UNKNOWN in equation.rows()[1]


def test_equation_options(shown):
    equation = display.Equation("a = b", box=True, hide=True, namespace={})
    assert shown == []
    assert r"& \boxed{ a = b }" in equation.markdown()
    assert r"\boxed" not in equation.markdown(box=False)
    equation.display()
    assert len(shown) == 1


@pytest.mark.parametrize(
    "text, error",
    [("a = ", SyntaxError), ("a = (b", SyntaxError), ("a = 3x", SyntaxError), ("a = b  # c", ValueError), (3, TypeError)],
)
def test_equation_text_that_isnt_an_equation_is_an_error(text, error):
    with pytest.raises(error):
        display.Equation(text, hide=True)


@pytest.mark.parametrize("show", ["r", "sr", "x", ""])
def test_equation_show_takes_s_and_n(show):
    with pytest.raises(ValueError, match="no result"):
        display.Equation("a = b", show=show, hide=True)


def test_equation_over_several_lines_inside_brackets(shown):
    equation = display.Equation(
        """
        Qdot - Wdot = mdot*(h[2] - h[1]
                            + (Vel[2]**2 - Vel[1]**2)/2)
        """,
        namespace={},
    )
    assert equation.sides == ("Qdot - Wdot", "mdot*(h[2] - h[1]\n                    + (Vel[2]**2 - Vel[1]**2)/2)")


def test_equation_in_an_ipython_cell_is_shown_once():
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()

    def run(code):
        with capture_output() as captured:
            shell.run_cell(code, store_history=True).raise_error()
        return [output.data["text/markdown"] for output in captured.outputs]

    try:
        run("from kilojoule.display import Equation")
        assert len(run("Equation('a = b')\nEquation('c = d')")) == 2
        assert run("eq = Equation('e = f', hide=True)") == []
        assert len(run("eq")) == 1
        assert len(run("display(eq)")) == 1
    finally:
        # get_ipython() would find it in every later test
        InteractiveShell.clear_instance()


def test_equation_statement_in_showcalc_takes_markers():
    namespace = {"Quantity": Quantity, "Equation": display.Equation, "x": 3}
    output = _calc('Equation("y = 2*x")  #[box show=sn]\nEquation("z = w", hide=True)\n', namespace).cell_output
    assert output.count(r"\begin") == 1
    assert r"\boxed{ " + UNKNOWN in output and "3" in output


def test_equation_assigned_in_showcalc_is_shown_as_the_equation():
    namespace = {"Quantity": Quantity, "Equation": display.Equation, "x": 3}
    output = _calc('e = Equation("a = b*x", show="n")\n', namespace).cell_output
    assert "Equation" not in output and output.count(r"\begin") == 1
    assert isinstance(namespace["e"], display.Equation)


def test_equation_in_showcalc_sees_the_cells_unknowns():
    namespace = {"Quantity": Quantity, "Equation": display.Equation, "c": 2}
    output = _calc('a = b*c\nEquation("a = b*c", show="sn")\n', namespace).cell_output
    equation = output.split("\\begin")[-1]
    assert UNKNOWN in equation and "2" in equation


def test_a_marked_equation_statement_is_a_rubric_item():
    namespace = {"Quantity": Quantity, "Equation": display.Equation, "x": 3}
    _calc('Equation("y = 2*x")   #[3 sn] the energy balance\n', namespace)
    (item,) = list(_markers.SESSION_RUNS.values())[-1][0]["items"]
    assert item["label"] == "the energy balance" and item["display"] == "sn"
    assert len(item["math"].split("\\\\")) == 2 and "3" in item["math"]


def test_box_on_an_expression_that_isnt_an_equation_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        _calc('"text"  #[box]\n')
    assert "line 2: `box`, `emph` and `show=` apply only to a calculation" in caplog.text


def test_equation_is_exported():
    import kilojoule

    # kj.Equation: an API name, not one of the bare names
    assert kilojoule.Equation is display.Equation and "Equation" not in kilojoule.__all__


def test_equation_in_a_branch_is_shown_as_the_equation():
    namespace = {"Quantity": Quantity, "Equation": display.Equation, "x": 3}
    source = 'if x > 2:\n    e = Equation("z = x")\n    Equation("w = 1", hide=True)\n'
    output = _calc(source, namespace).cell_output
    assert "Since" in output and "Equation" not in output and output.count(r"\begin") == 1


# ------------------------------------------------- #= lines in a body


def test_an_equation_in_a_body_is_placed_by_its_indentation():
    source = (
        "for i in range(2):\n"
        "    #= a = b\n"           # before the body's first statement
        "    y = i\n"
        "    #= c = d\n"           # after its last: still in the body
        "#= e = f\n"               # the top level again
        "x = 1\n"
        "   #= g = h\n"            # indented after a plain statement: the top level
    )
    lines = {line.row: line for line in _markers.equation_lines(source)}
    assert [lines[r].body for r in (2, 4, 5, 7)] == [True, True, False, False]
    assert not any(line.problem for line in lines.values())
    cell = parse_cell(source)
    assert set(cell.body_equations) == {2, 4} and set(cell.equations) == {5, 7}
    assert len(cell.statements) == 2  # the placeholders stay in the loop


def test_an_equation_in_a_branch_is_shown_when_the_branch_runs():
    source = "if x > 2:\n    #= y = 2*x\n    y = 2*x\nelse:\n    #= y = 0\n    y = 0\n"
    output = _squeezed(_calc(source, {"x": 3}).cell_output)
    assert "Since" in output and "y&=2\\cdotx" in output and "y&=0" not in output
    assert output.index("Since") < output.index("y&=2\\cdotx")


def test_an_equation_in_a_loop_is_shown_once_with_the_assignments():
    source = "for i in range(1, 4):\n    #= q[i] = h[i+1] - h[i]\n    q[i] = h[i+1] - h[i]\n"
    namespace = {"h": {1: 10, 2: 20, 3: 30, 4: 40}, "q": {}}
    output = _calc(source, namespace).cell_output
    assert output.count(r"\begin") == 1
    first = output.split("\\\\")[0]
    assert r"\qquadi=1" in _squeezed(first)  # the #= line first, with the range
    assert _squeezed(output).count("{h}_{i\\,+\\,1}-{h}_{i}") == 2  # the #= line and q[i]'s equation
    assert namespace["q"] == {1: 10, 2: 10, 3: 10}


def test_show_n_on_an_equation_in_a_loop_adds_a_line_to_each_pass():
    source = "for i in range(1, 3):\n    #= dh = h[i+1] - h[i]  #[show=sn]\n    q = 1\n"
    output = _calc(source, {"h": {1: 10, 2: 25, 3: 45}}).cell_output
    rows = [_squeezed(r) for r in output.split("\\\\")]
    assert any("25-10" in r for r in rows) and any("45-25" in r for r in rows)
    assert UNKNOWN + r"\mathrm{dh}" in output  # dh isn't known


def test_an_equation_in_an_if_in_a_loop_shows_the_passs_index_values():
    source = "for i in range(1, 3):\n    if h[i] > 0:\n        #= dh = h[i+1] - h[i]\n        pass\n"
    output = _squeezed(_calc(source, {"h": {1: 10, 2: 25, 3: 45}}).cell_output)
    assert "{h}_{2}-{h}_{1}" in output and "{h}_{3}-{h}_{2}" in output


def test_markers_apply_to_an_equation_in_a_body():
    source = "for i in range(2):\n    #[show=sn]\n    #= a = i\n    #= b = i  #[hide]\n    y = i  #[box]\n"
    options = parse_cell(source).display_options
    assert options[_markers.EquationRef(3)].show == "sn"
    assert options[_markers.EquationRef(4)].hide
    assert options[0].box  # a marker inside a body still applies to the loop


def test_a_hidden_equation_in_a_loop_shows_nothing():
    output = _calc("for i in range(2):\n    #= b = i  #[hide]\n    pass\n").cell_output
    assert output.strip() == ""


def test_a_marked_equation_in_a_body_is_a_rubric_item():
    _calc("x = 1\nif x:\n    y = 1\n    #= z = x   #[3] trailing\n", {"Quantity": Quantity})
    (item,) = list(_markers.SESSION_RUNS.values())[-1][0]["items"]
    assert item["label"] == "trailing" and _squeezed(item["math"]) == "z&=x"


def test_an_equation_in_a_body_doesnt_change_what_runs():
    namespace = {}
    _calc("total = 0\nfor i in range(3):\n    #= total = total + i\n    total += i\n", namespace)
    assert namespace["total"] == 3


# ------------------------------------------------ lhs == rhs statements


def _energy(**values):
    namespace = {"Quantity": Quantity}
    namespace.update({k: Quantity(v, "kJ/kg") for k, v in values.items()})
    return namespace


def test_an_equals_statement_is_checked_when_its_values_are_known():
    namespace = _energy(h_1=2700, h_2=2800, q_in=150, w_out=50)
    output = _calc("h_2 - h_1 == q_in - w_out\n", namespace).cell_output
    rows = output.split("\\\\")
    assert len(rows) == 3  # symbolic, values substituted, the check
    assert r"\checkmark" in rows[2] and "100" in rows[2]
    assert set(namespace) - {"__builtins__", "Quantity"} == {"h_1", "h_2", "q_in", "w_out"}  # nothing assigned


def test_an_equals_statement_that_doesnt_hold_shows_its_residual():
    namespace = _energy(h_1=2700, h_2=2800, q_in=150, w_out=52.5)
    output = _calc("h_2 - h_1 == q_in - w_out\n", namespace).cell_output
    assert r"\neq" in output and r"\checkmark" not in output
    assert "residual" in output and "2.5" in output and r"2.5\,\%" in output  # of the larger side


def test_a_balance_written_equal_to_zero_is_checked_against_its_terms():
    namespace = {"Quantity": Quantity, "Qdot": Quantity(10, "kW"), "Wdot": Quantity(10000.000001, "W")}
    output = _calc("Qdot - Wdot == 0\n", namespace).cell_output
    assert r"\checkmark" in output
    namespace["Wdot"] = Quantity(9990, "W")
    output = _calc("Qdot - Wdot == 0\n", namespace).cell_output
    assert r"\neq" in output and r"0.1\,\%" in output  # of the largest term


def test_the_tolerance_is_a_setting(monkeypatch):
    namespace = {"a": 1.0, "b": 1.001}
    assert r"\neq" in _calc("a == b\n", namespace).cell_output
    monkeypatch.setattr(display, "check_tolerance", 0.01)
    assert r"\checkmark" in _calc("a == b\n", namespace).cell_output
    from kilojoule import params
    from kilojoule._params import ParameterError

    with pytest.raises(ParameterError):
        params["display.check_tolerance"] = 2


def test_sides_with_different_dimensions_dont_check():
    namespace = {"Quantity": Quantity, "Qdot": Quantity(10, "kW"), "m": Quantity(3, "kg")}
    output = _calc("Qdot == m\n", namespace).cell_output
    assert "different dimensions" in output


def test_sides_in_different_units_are_shown_in_the_simpler_ones():
    # a solved function of x in mm gives W/(m·mm) on one side
    namespace = {"Quantity": Quantity, "q": Quantity(1.9286, "W/m/mm"), "q_s": Quantity(1928.6, "W/m^2")}
    last = _calc("q == q_s\n", namespace).cell_output.split("\\\\")[-1]
    assert r"\checkmark" in last and "mm" not in last
    assert _squeezed(last).count("1928.6") == 2


def test_a_limit_and_a_residual_are_shown_in_the_common_units():
    namespace = {"Quantity": Quantity, "P": Quantity(2, "kW"), "P_max": Quantity(1500, "W")}
    last = _calc("P <= P_max\n", namespace).cell_output.split("\\\\")[-1]
    assert "fails by" in last and "2000" in last and "500" in last and "kW" not in last
    last = _calc("P == P_max\n", namespace).cell_output.split("\\\\")[-1]
    assert "residual" in last and "500" in last and "kW" not in last


def test_a_chain_of_equals_signs_is_checked_pair_by_pair():
    output = _calc("a == b == c\n", {"a": 2, "b": 2, "c": 3}).cell_output
    last = output.split("\\\\")[-1]
    assert "2 &= 2" in last and r"\neq 3" in last


def test_a_repeated_stage_is_left_out():
    output = _calc("x == 5\n", {"x": 5}).cell_output
    rows = output.split("\\\\")
    assert len(rows) == 2 and r"\checkmark" in rows[1]  # 5 = 5 isn't shown twice


def test_an_equals_statement_with_unknowns_is_shown_symbolically():
    namespace = _energy(q_in=150)
    calc = _calc("h[2] - h[1] == q_in - w_out\n", namespace)
    output = calc.cell_output
    equation = output.split("**Unknowns**")[0]
    assert UNKNOWN + r"w_{\mathrm{out}}}}}" in equation and r"\checkmark" not in equation
    assert "\\\\" not in equation  # the symbolic form only, as for an unknown line
    assert "used on line 2" in output and "wasn't run" not in output  # the %%kilojoule line is 1
    assert "w_out" not in namespace and "h" not in namespace


def test_show_on_an_equals_statement_takes_every_stage():
    namespace = _energy(h_1=2700, h_2=2800, q_in=150, w_out=50)
    output = _calc("h_2 - h_1 == q_in - w_out  #[show=sr box]\n", namespace).cell_output
    rows = output.split("\\\\")
    assert len(rows) == 2 and r"\boxed" in rows[1] and r"} \quad \checkmark" in rows[1]  # the mark outside


def test_strict_mode_raises_for_an_undefined_name():
    with pytest.raises(NameError) as raised:
        _calc("a == 1\n", strict=True)
    assert any("%%kilojoule statement" in note for note in raised.value.__notes__)


def test_a_marked_equals_statement_is_a_rubric_item():
    namespace = _energy(h_1=2700, h_2=2800, q_in=150, w_out=50)
    _calc("h_2 - h_1 == q_in - w_out   #[3 sr] energy balance\n", namespace)
    (item,) = list(_markers.SESSION_RUNS.values())[-1][0]["items"]
    assert item["display"] == "sr" and r"\checkmark" in item["math"]
    assert len(item["math"].split("\\\\")) == 2


def test_an_equals_statement_in_a_loop_is_checked_in_each_pass():
    output = _calc("for i in range(2):\n    i*2 == i + i\n").cell_output
    assert output.count(r"\checkmark") == 2


def test_a_comparison_that_isnt_equality_is_a_limit():
    # checked, as == is; see tests/test_optimization_syntax.py
    output = _calc("x < 3\n", {"x": 1}).cell_output
    assert "True" not in output and r"1 &< 3 \quad \checkmark" in output


def test_a_comparison_that_isnt_a_limit_is_an_expression():
    output = _calc("x != 3\n", {"x": 1}).cell_output
    assert "True" in output and r"\checkmark" not in output


# ------------------------------------------------------- eq: labels


@pytest.fixture
def _labels_fresh():
    from kilojoule._showcalc import labels

    labels.reset()
    yield labels
    labels.reset()


def test_a_label_is_a_marker_option():
    marker = _markers.parse_marker("[3 eq:first-law box] Energy")
    assert marker.label == "eq:first-law" and marker.box and marker.points == 3
    assert _markers.parse_marker("[eq:energy]").label == "eq:energy"
    for text in ("[eq:a_b]", "[eq:]", "[eq:a eq:b]"):
        assert _markers.parse_marker(text) is None and _markers.marker_problem(text)


def test_labels_are_numbered_in_order_and_tagged(_labels_fresh):
    source = "#= a = b  #[eq:first]\nx = 2  #[eq:second]\nx == 2  #[eq:third]\n"
    output = _calc(source).cell_output
    for number, label in ((1, "eq:first"), (2, "eq:second"), (3, "eq:third")):
        assert rf"\tag{{{number}}} %kilojoule-label{{{label}}}" in output


def test_a_tag_ends_the_equations_last_line(_labels_fresh):
    output = _calc("x = 2  #[eq:x box]\n").cell_output
    assert output.rstrip().endswith("%kilojoule-label{eq:x}\n\\end{align}")


def test_rerunning_keeps_the_numbers_and_setup_starts_again(_labels_fresh):
    namespace = {}
    _calc("y = 1  #[eq:y]\n", namespace)
    output = _calc("x = 2  #[eq:x]\n", namespace).cell_output
    assert r"\tag{2}" in output
    assert r"\tag{2}" in _calc("x = 2  #[eq:x]\n", namespace).cell_output  # the same number again
    _labels_fresh.reset()  # what setup() does
    assert r"\tag{1}" in _calc("x = 2  #[eq:x]\n", namespace).cell_output


def test_a_reference_in_a_string_shows_the_number(_labels_fresh):
    source = '"Use \\\\eqref{eq:energy}, not \\\\ref{eq:other}."\n#= q = h[2] - h[1]  #[eq:energy]\n'
    output = _calc(source).cell_output
    assert "<!--kilojoule-eqref{eq:energy}-->(1)<!--/kilojoule-eqref-->" in output  # found further down
    assert r"\ref{eq:other}" in output  # no such label: as written


def test_a_reference_in_math_is_left_as_written(_labels_fresh):
    output = _calc('x = 1  #[eq:x]\n"In math: $\\\\eqref{eq:x}$"\n').cell_output
    assert r"$\eqref{eq:x}$" in output


def test_a_label_used_twice_numbers_only_the_first(_labels_fresh, caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        output = _calc("x = 1  #[eq:x]\ny = 2  #[eq:x]\n").cell_output
    assert output.count(r"\tag") == 1 and "labels an earlier equation" in caplog.text


@pytest.mark.parametrize(
    "source",
    [
        "for i in range(2):  #[eq:loop]\n    y = i\n",
        "for i in range(2):\n    #= y = i  #[eq:loop]\n    pass\n",
        '"text"  #[eq:loop]\n',
    ],
)
def test_a_label_on_anything_else_warns(_labels_fresh, caplog, source):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        output = _calc(source).cell_output
    assert r"\tag" not in output and "applies only to a calculation" in caplog.text


def test_equation_takes_a_label(_labels_fresh, shown):
    equation = display.Equation("a = b", label="eq:ab", namespace={})
    assert r"\tag{1} %kilojoule-label{eq:ab}" in equation.markdown()
    with pytest.raises(ValueError):
        display.Equation("a = b", label="energy", namespace={})


def test_a_label_in_an_if_body_is_numbered(_labels_fresh):
    output = _calc("if x:\n    #= y = 2*x  #[eq:y]\n    y = 2*x\n", {"x": 1}).cell_output
    assert r"\tag{1}" in output


def test_the_pdf_export_restores_labels_and_references(_labels_fresh):
    from kilojoule.export._pdf import restore_equation_labels

    output = _calc('"See \\\\eqref{eq:x}."\nx = 1  #[eq:x]\n').cell_output
    nb = {"cells": [{"cell_type": "code", "source": "", "outputs": [{"data": {"text/markdown": output}}]}]}
    assert restore_equation_labels(nb) == 2
    restored = nb["cells"][0]["outputs"][0]["data"]["text/markdown"]
    assert r"See \eqref{eq:x}." in restored and r"\label{eq:x}" in restored and r"\tag" not in restored


# ------------------------------------------------------ equation numbers

HEAT = "Q = m*c*(T_2 - T_1)\n"


def _heat(equation_numbers="calculation"):
    params["display.equation_numbers"] = equation_numbers
    return {"m": Quantity(2, "kg"), "c": Quantity(4, "kJ/kg/K"), "T_1": Quantity(20, "degC"),
            "T_2": Quantity(50, "degC"), "Quantity": Quantity, "Unknown": Unknown}


def _unnumbered(output):
    """For each block of equations, whether each of its rows is left without a number"""
    return [[bool(re.search(r"\\notag\s*\Z", row)) for row in re.split(r"\\\\(?:\[\w+\])?", block)]
            for block in re.findall(r"\\begin\{align\}(.*?)\\end\{align\}", output, re.S)]


def test_a_calculation_has_one_number_on_its_first_line():
    source = HEAT + "#= Q = m*c*(T_2 - T_1)  #[show=sn]\nfor i in [1, 2]:\n    a = i*m\n    b = a*2\n"
    assert _unnumbered(_calc(source, _heat()).cell_output) == [[False, True, True], [False, True], [False] + [True]*5]
    assert _unnumbered(_calc(source, _heat(equation_numbers="line")).cell_output) == [[False]*3, [False]*2, [False]*6]
    assert _unnumbered(_calc(source, _heat(equation_numbers="labeled")).cell_output) == [[True]*3, [True]*2, [True]*6]


def test_the_solvers_report_and_a_list_of_quantities_have_one_number():
    source = 'T_x = Unknown("degC")\nQ == m*c*(T_x - T_1)\n'
    output = _calc(source, _heat() | {"Q": Quantity(240, "kJ")}, solve=True).cell_output
    report = _unnumbered(output[output.index("**Solved**"):])[0]
    assert report == [False, True, True]
    listed = str(display.Quantities(["m", "T_1", "T_2"], namespace=_heat(), n_col=1, show=False))
    assert _unnumbered(listed) == [[False, True, True]]


@pytest.mark.parametrize("numbers", ["calculation", "line", "labeled"])
def test_a_label_numbers_its_equation_whatever_the_setting(numbers):
    output = _calc('Q = m*c*(T_2 - T_1)  #[eq:q note="a note"]\n', _heat(equation_numbers=numbers)).cell_output
    rows = output[:output.index("\\end{align}")].split("\\\\")
    assert len(rows) == 3 and "\\notag" not in rows[0]
    # the comment that names the label ends with its line, before the \\\\
    assert rows[0].rstrip(" ").endswith("\\tag{1} %kilojoule-label{eq:q}\n")
    assert "\\tag" not in rows[2] and "kilojoule-note{1}" in rows[2]  # a note is where the calculation ends
    assert ["\\notag" in row for row in rows[1:]] == [numbers != "line"]*2


def test_an_equation_in_text_is_numbered_as_its_written():
    text = "\\begin{align} x &= 1 \\\\ y &= 2 \\end{align}"
    output = _calc(f'r"""{text}"""\nQ = m*c*(T_2 - T_1)\n', _heat(equation_numbers="labeled")).cell_output
    assert text in output


def test_only_a_blocks_own_lines_are_numbered():
    matrix = "\\begin{pmatrix}1 & 2\\\\ 3 & 4\\end{pmatrix}"
    block = f"\\begin{{align}}\n  K &= {matrix} \\\\\n  y &= \\substack{{a \\\\ b}} % 5 \\\\ 6\n\\\\ z &= 2 \\nonumber\\\\[1ex]\n  w &= 3\n\\end{{align}}"
    params["display.equation_numbers"] = "calculation"
    once = labels.numbered(block)
    assert once.count("\\notag") == 2 and f"{matrix} \\\\" in once and "% 5 \\\\ 6\n\\notag \\\\" in once
    assert "w &= 3 \\notag\n" in once
    assert labels.numbered(once) == once
    # nothing after the last \\ isn't a line
    assert labels.numbered("\\begin{align} a \\\\ b \\\\ \\end{align}") == "\\begin{align} a \\\\ b \\notag\n\\end{align}"
    # a solution's steps too, where the rows lined up in one are a single line
    step = "\\begin{aligned} x &= 1 \\\\ &= 2 \\end{aligned}"
    assert labels.numbered(f"\\begin{{gather}} a = b \\\\ {step} \\\\ {step} \\end{{gather}}") == (
        f"\\begin{{gather}} a = b \\\\ {step} \\notag \\\\ {step} \\notag \\end{{gather}}")
    # a label's number goes on the first of them, past a \\\\ that's in it
    once = labels.numbered(f"\\begin{{align}}\n  K &= {matrix} \\\\\n    &= k % 5\n\\end{{align}}\n")
    assert labels.tag(once, 1, "eq:k") == (
        f"\\begin{{align}}\n  K &= {matrix} \\tag{{1}} %kilojoule-label{{eq:k}}\n  \\\\\n    &= k % 5\n  \\notag\n\\end{{align}}\n")
    assert labels.tag("\\begin{align}\n  k &= 1 % 5\n\\end{align}\n", 1, "eq:k") == (
        "\\begin{align}\n  k &= 1 % 5\n  \\tag{1} %kilojoule-label{eq:k}\n\\end{align}\n")
    with pytest.raises(ValueError):
        params["display.equation_numbers"] = "all"


# ------------------------------------------------------- tex. options


def _math_lines(output):
    """The lines of `output`'s math blocks, without the environment lines"""
    return [
        line.strip() for line in output.split("\n")
        if line.strip() and not line.strip().startswith(("\\begin{", "\\end{"))
    ]


def test_tex_on_a_calculation(_labels_fresh):
    source = (
        "m = 2\nc = 4\n"
        'Q = m*c  #[eq:q box tex.before="\\text{heat:}" tex.after="\\quad\\text{(a, [b])}" tex.symbolic="m\\,c"]\n'
    )
    output = _calc(source, progression=True).cell_output
    first, end, numbers, result = _math_lines(output)[-4:]
    # before starts the first line, symbolic replaces the right side's form, and the label's number ends it
    assert first == "\\text{heat:} Q &=  m\\,c \\tag{1} %kilojoule-label{eq:q}" and end == "\\\\"
    assert _squeezed(numbers) == r"&=2\cdot4\\"  # the numbers are as generated
    # after ends the last line, outside the box
    assert result == "&= \\boxed{ 8 } \\quad\\text{(a, [b])}"


def test_tex_symbolic_on_a_calculation_is_its_s_stage():
    output = _calc('x = 3\ny = 2*x  #[show=nr tex.symbolic="\\text{never}"]\n').cell_output
    assert "never" not in output  # show= leaves the symbolic form out
    output = _calc('x = 3\ny = 2*x  #[show=s tex.symbolic="\\tfrac{4x}{2}"]\n').cell_output
    assert "y &=  \\tfrac{4x}{2}" in output


def test_tex_on_an_unknown_calculation():
    output = _calc('y = 2*z  #[tex.symbolic="2\\zeta" tex.after="(u)"]\n').cell_output
    (line,) = [line for line in _math_lines(output) if "zeta" in line]
    assert line.endswith("&=  2\\zeta  (u)")


def test_tex_on_an_equation_line(_labels_fresh):
    output = _calc(
        '#= Qdot - Wdot = mdot*(h[2] - h[1])  #[box eq:e tex.symbolic="\\dot m\\,\\Delta h" tex.after="(s)"]\n'
    ).cell_output
    (line,) = _math_lines(output)
    assert line == r"& \boxed{ \dot{Q} - \dot{W}  = \dot m\,\Delta h } (s) \tag{1} %kilojoule-label{eq:e}"


def test_tex_symbolic_replaces_every_side_after_the_first():
    output = _calc('#= eta = W/Q = 1 - Q_L/Q  #[show=sn tex.symbolic="1 - \\frac{T_L}{T_H}" tex.before="B"]\n',
                   {"W": 1.0, "Q": 4.0, "Q_L": 3.0}).cell_output
    symbolic, numeric = _math_lines(output)
    assert symbolic.startswith("B ") and _squeezed(symbolic) == r"B\eta&=1-\frac{T_L}{T_H}\\"
    assert "0.25" not in symbolic and "4" in numeric and not numeric.startswith("B")


def test_tex_on_an_equals_statement():
    output = _calc('a = 2\nb = 2\na == b  #[box tex.before="\\text{c:}" tex.after="\\quad\\text{(check)}"]\n').cell_output
    lines = _math_lines(output)
    assert lines[-2] == "\\text{c:} a &= b \\\\"
    # the check's mark stays outside the box, and after ends the line
    assert lines[-1].endswith("} \\quad \\checkmark \\quad\\text{(check)}") and "\\boxed{ 2 = 2 }" in lines[-1]


def test_tex_symbolic_on_an_equals_statement():
    output = _calc('a = 2\na == 2  #[show=sr tex.symbolic="\\text{two}"]\n').cell_output
    assert "a &= \\text{two}" in output and r"\checkmark" in output


def test_equation_takes_tex_arguments(shown):
    equation = display.Equation(
        "a = b + c", tex_before="\\text{A}", tex_after="\\quad\\text{[B, C]}", tex_symbolic="\\beta", box=True,
        namespace={},
    )
    (line,) = _math_lines(shown[0])
    assert line == r"\text{A} & \boxed{ a = \beta } \quad\text{[B, C]}"
    assert equation.rows() == [r"\text{A} a &= \beta \quad\text{[B, C]}"]
    for wrong, error in (({"tex_after": ""}, ValueError), ({"tex_before": 3}, TypeError)):
        with pytest.raises(error):
            display.Equation("a = b", namespace={}, **wrong)


def test_a_marker_replaces_an_equations_tex_argument_of_the_same_key():
    source = 'x = 3\nEquation("y = 2*x", tex_after="(arg)", tex_before="A")  #[tex.after="(marker)"]\n'
    output = _calc(source, {"Equation": display.Equation}).cell_output
    (line,) = [line for line in _math_lines(output) if "y" in line]
    assert line.startswith("A y &=") and line.endswith("(marker)") and "(arg)" not in output


def test_tex_on_an_equation_in_an_if_body():
    output = _calc('if x:\n    #= y = 2*x  #[tex.after="(if)"]\n    y = 2*x\n', {"x": 1}).cell_output
    assert "y &=  2  \\cdot  x  (if)" in output


def test_tex_on_an_equation_in_a_loop_body_decorates_its_first_lines_form():
    source = 'for i in range(3):\n    #= y = 2*i  #[show=sn tex.symbolic="2i" tex.after="(L)"]\n    pass\n'
    lines = _math_lines(_calc(source).cell_output)
    assert lines[0].startswith("y &= 2i (L) \\qquad")
    assert all("(L)" not in line for line in lines[1:]) and len(lines) == 4
    # with no first-lines form, each pass's line is the equation's
    source = 'for i in range(2):\n    #= y = 2*i  #[show=n box tex.after="(P)"]\n    pass\n'
    lines = _math_lines(_calc(source).cell_output)
    assert len(lines) == 2 and all("\\boxed" in line and "} (P) &" in line for line in lines)


@pytest.mark.parametrize(
    "source",
    [
        'for i in range(2):  #[tex.after="x"]\n    y = i\n',
        'if True:  #[tex.after="x"]\n    y = 1\n',
        '"text"  #[tex.after="x"]\n',
        'import math  #[tex.after="x"]\n',
    ],
)
def test_tex_on_anything_else_warns(caplog, source):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        output = _calc(source).cell_output
    assert "`tex.` options apply only to a calculation" in caplog.text
    assert '="x"' not in output


def test_a_malformed_tex_marker_is_an_ordinary_comment_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        output = _calc('x = 1  #[tex.after="\\quad]\n#= a = b  #[tex.after=\\quad]\n').cell_output
    # shown as written, as an ordinary comment is, not in the math
    assert '[tex.after="\\quad]' in output
    assert all("quad" not in line for line in _math_lines(output) if "&" in line)
    assert 'line 2: `#[tex.after="\\quad]` is read as an ordinary comment' in caplog.text
    assert "line 3: `#[tex.after=\\quad]` is read as an ordinary comment" in caplog.text


def test_a_hidden_line_ignores_tex():
    assert "zz" not in _calc('x = 1  #[hide tex.after="zz"]\n').cell_output


def test_the_pdf_export_restores_a_label_after_tex_after(_labels_fresh):
    from kilojoule.export._pdf import restore_equation_labels

    output = _calc('x = 1  #[eq:x tex.after="\\quad\\text{(a)}"]\n').cell_output
    nb = {"cells": [{"cell_type": "code", "source": "", "outputs": [{"data": {"text/markdown": output}}]}]}
    assert restore_equation_labels(nb) == 1
    restored = nb["cells"][0]["outputs"][0]["data"]["text/markdown"]
    assert r"\quad\text{(a)}" in restored and r"\label{eq:x}" in restored and r"\tag" not in restored


# ---------------------------------------- richer #= lines


def _rows(source, namespace=None):
    """The math rows a cell shows, squeezed (:func:`_squeezed`), without
    their line breaks"""
    return [_squeezed(line).removesuffix("\\\\") for line in _math_lines(_calc(source, namespace).cell_output)]


def test_approximately_equal_splits_an_equation():
    sides, _, _ = _markers.split_equation(" W ~= m*c*dT = Q")
    assert sides == ("W", "m*c*dT", "Q") and sides.relations == ("~=", "=")
    assert _markers.equation_text(sides) == "W ~= m*c*dT = Q"


def test_a_tilde_that_isnt_part_of_approximately_equal_is_left_alone():
    sides, _, _ = _markers.split_equation(" a = ~b")
    assert sides == ("a", "~b") and sides.relations == ("=",)


def test_approximately_equal_is_shown_as_approx():
    assert _rows("#= W ~= m*c = Q\n") == [r"W&\approxm\cdotc=Q"]


def test_an_atoms_equals_sign_and_hash_are_part_of_it():
    sides, marker, _ = _markers.split_equation(r" q = $a = b \# c$  #[box]")
    assert sides == ("q", r"$a = b \# c$") and marker == "[box]"


def test_atoms_are_shown_as_written():
    assert _rows("#= q = k*$-\\nabla T$ + $x$\n") == [r"q&=k\cdot-\nablaT+x"]


def test_a_whole_line_of_latex_is_one_side_and_takes_markers():
    output = _calc("#= $\\oint \\frac{\\delta Q}{T} \\le 0$  #[box]\n").cell_output
    assert r"\boxed{ \oint \frac{\delta Q}{T} \le 0 }" in output


def test_show_n_on_a_whole_line_of_latex_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        output = _calc("#= $a \\ne b$  #[show=n]\n").cell_output
    assert r"a \ne b" in output and "no values to substitute" in caplog.text


def test_a_comparison_side_has_no_parentheses():
    assert _rows("#= a + b <= c\n") == [r"a+b\lec"]


def test_cancel():
    assert _rows("#= Q - cancel(W) = cancel(m, 0)*u + cancel(KE, 0, 'steady') + cancel(PE, 'small')\n") == [
        r"Q-\cancel{W}&=\overset{0}{\cancel{m}}\cdotu+\underset{\text{steady}}{\overset{0}{\cancel{\mathrm{KE}}}}"
        r"+\underset{\text{small}}{\cancel{\mathrm{PE}}}"
    ]


@pytest.mark.parametrize(
    "text",
    ["cancel()", "cancel(x, 0, 1)", "cancel(x, 'a', 'b')", "cancel(x, to=0)", "d(x, 2, 3)", "delta(x, 2)",
     "at(x)", "at(x, 3)", "Sum()", "Sum(f, (i, 1))", "Integral(f, closed=1)", "Integral(f, x, y, closed=True)",
     "Limit(f, x)", "Limit(f, x, 0, 'up')", "underbrace(x)", "tex.vec(x, n=1)", "tex.my_macro(x)"],
)
def test_a_display_form_written_otherwise_is_an_error(text):
    match = r"^cancel\(\.\.\.\) is written" if text.startswith("cancel") else "on a #= line"
    with pytest.raises(TypeError, match=match):
        _calc(f"#= y = {text}\n")


def test_canceled_terms_are_left_out_of_the_substituted_form():
    namespace = {"Quantity": Quantity, "m": Quantity(2, "kg"), "W": Quantity(5, "kJ")}
    rows = _rows("#= Q - cancel(W) = m*(cancel(KE) + h) + cancel(m)*x/(cancel(m)*y) + cancel(Z, 7)  #[show=sn]\n", namespace)
    assert rows == [
        r"Q-\cancel{W}&=m\cdot\left(\cancel{\mathrm{KE}}+h\right)+\frac{\cancel{m}\cdotx}{\cancel{m}\cdoty}"
        r"+\overset{7}{\cancel{Z}}",
        # W and KE left out, the m's of the fraction too, Z as the 7 it cancels to
        r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1muQ}}}&=2\mathrm{kg}\cdot{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1muh}}}"
        r"+\frac{{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mux}}}}{{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1muy}}}}+7",
    ]


@pytest.mark.parametrize(
    "side, substituted",
    [
        ("cancel(m)/V", r"=\frac{1}{2\mathrm{m}^{3}}"),  # a numerator canceled: 1
        ("x/cancel(m)", r"={\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mux}}}"),  # a denominator canceled: left out
        ("cancel(W) - x", r"=-\left({\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mux}}}\right)"),
        ("cancel(m) + cancel(W)", "=0"),  # canceled whole: 0
    ],
)
def test_where_a_canceled_term_is_left_out(side, substituted):
    # q is known, so there's a substituted form
    rows = _rows(f"#= y = q = {side}  #[show=sn]\n", {"Quantity": Quantity, "V": Quantity(2, "m^3"), "q": 1})
    assert rows[-1].replace("{\\color{gray}{{{}^{{\\color{#E07A2F}{\\bullet}}}\\mkern-1muy}}}", "y").endswith(substituted)


def test_differentials_and_derivatives():
    assert _rows("#= delta(W) = P*d(V)\n") == [r"\deltaW&=P\,\mathrm{d}V"]
    assert _rows("#= d(T, 2)/d(x)**2 = partial(T, 2)/(partial(x)*partial(y))\n") == [
        r"\frac{\mathrm{d}^{2}T}{{\mathrm{d}x}^{2}}&=\frac{\partial^{2}T}{\partialx\,\partialy}"
    ]
    assert _rows("#= d(E_cv)/d(t) = d(m*h)\n") == [
        r"\frac{\mathrm{d}E_{\mathrm{cv}}}{\mathrm{d}t}&=\mathrm{d}\left(m\cdoth\right)"
    ]


def test_a_derivative_of_an_operation_is_an_operator():
    assert _rows("#= 1/r*(partial(k*r*(partial(T)/partial(r)))/partial(r)) = d(m*h)/d(t)\n") == [
        r"\frac{1}{r}\,\frac{\partial}{\partialr}\left(k\cdotr\cdot\frac{\partialT}{\partialr}\right)"
        r"&=\frac{\mathrm{d}}{\mathrm{d}t}\left(m\cdoth\right)"
    ]
    assert _rows("#= y = partial(u + v, 2)/(partial(x)*partial(y))\n") == [
        r"y&=\frac{\partial^{2}}{\partialx\,\partialy}\left(u+v\right)"
    ]


def test_the_d_can_be_italic(monkeypatch):
    monkeypatch.setattr(display, "differential", "italic")
    assert _rows("#= Q = d(U)/d(t) + Integral(f, x)\n") == [r"Q&=\frac{dU}{dt}+\intf\,dx"]


def test_the_d_is_a_setting():
    from kilojoule import params
    from kilojoule._params import ParameterError

    assert params["display.differential"] == "upright"
    with pytest.raises(ParameterError):
        params["display.differential"] = "slanted"


def test_a_differentials_variable_isnt_substituted():
    rows = _rows("#= Q = m*c*d(T)/d(t)  #[show=sn]\n", {"Quantity": Quantity, "m": Quantity(2, "kg"), "T": 300, "t": 5})
    assert r"\mathrm{d}T" in rows[1] and r"\mathrm{d}t" in rows[1] and "300" not in rows[1]


def test_held_constant():
    assert _rows("#= h_fg = T*(partial(p)/partial(T))['sat'] = (partial(s)/partial(p))[T, n]\n") == [
        r"h_{fg}&=T\cdot{\left(\frac{\partialp}{\partialT}\right)}_{{\mathrm{sat}}}"
        r"={\left(\frac{\partials}{\partialp}\right)}_{T,n}"
    ]


def test_at():
    rows = _rows(
        "#= y = at(c*T, T=T_1) = at(c*log(T), (T, T_1, T_2)) = at(f, 'forward')  #[show=sn]\n",
        {"Quantity": Quantity, "T_1": Quantity(300, "K"), "T": Quantity(400, "K")},
    )
    assert rows[0] == (
        r"y&=\left.c\cdotT\right|_{T=T_{1}}=\left.c\cdot\mathrm{log}\left(T\right)\right|_{T_{1}}^{T_{2}}"
        r"=\left.f\right|_{\text{forward}}"
    )
    assert r"\right|_{T=300\mathrm{K}}" in rows[1] and "400" not in rows[1]  # T is the variable


def test_sums_and_products():
    rows = _rows(
        "#= S = Sum(mdot[i]*s[i], i) + Sum(x[k], (k, 1, n)) - Sum(mdot*s, 'out') = Product(a + b, j)  #[show=sn]\n",
        {"Quantity": Quantity, "n": 4},
    )
    assert rows[0] == (
        r"S&=\sum_{i}{\dot{m}}_{i}\cdot{s}_{i}+\sum_{k=1}^{n}{x}_{k}-\sum_{\text{out}}\dot{m}\cdots"
        r"=\prod_{j}\left(a+b\right)"
    )
    # the index stays a symbol, the bound is substituted
    assert r"\sum_{k=1}^{4}{x}_{k}" in rows[1] and r"\sum_{i}{\dot{m}}_{i}" in rows[1]


def test_integrals():
    rows = _rows(
        "#= s = Integral(c_p/T, (T, T_1, T_2)) + Integral(delta(Q)/T, closed=True) + Integral(f, x, (y, 0, oo))"
        "  #[show=sn]\n",
        {"Quantity": Quantity, "c_p": Quantity(1, "kJ/kg/K"), "T_1": Quantity(300, "K"), "T": Quantity(5, "K")},
    )
    assert rows[0] == (
        r"s&=\int_{T_{1}}^{T_{2}}\frac{c_{p}}{T}\,\mathrm{d}T+\oint\frac{\deltaQ}{T}"
        r"+\int_{0}^{\infty}\intf\,\mathrm{d}x\,\mathrm{d}y"
    )
    # the variable isn't substituted, the bound is; the closed integral has no variable, so T is a value there
    assert r"\int_{300\mathrm{K}}^{" in rows[1] and r"}{T}\,\mathrm{d}T" in rows[1]
    assert r"\oint\frac{\deltaQ}{5\mathrm{K}}" in rows[1]


def test_limits():
    assert _rows("#= L = Limit(sin(x)/x, x, 0, '+') = Limit(f + g, x, oo, dir='-') = Limit(f, x, a)\n") == [
        r"L&=\lim_{x\to{0}^{+}}\frac{\mathrm{sin}\left(x\right)}{x}=\lim_{x\to{\infty}^{-}}\left(f+g\right)"
        r"=\lim_{x\to{a}}f"
    ]


def test_braces():
    rows = _rows(
        "#= Q = underbrace(m*c*(T_2 - T_1), 'sensible') + overbrace(m*h_fg, Q_L)  #[show=sn]\n",
        {"Quantity": Quantity, "m": Quantity(2, "kg")},
    )
    assert rows[0] == (
        r"Q&=\underbrace{m\cdotc\cdot\left(T_{2}-T_{1}\right)}_{\text{sensible}}+\overbrace{m\cdoth_{fg}}^{Q_{L}}"
    )
    assert r"\overbrace{2\mathrm{kg}\cdot" in rows[1] and "}^{Q_{L}}" in rows[1]  # the label as written


def test_tex_commands():
    rows = _rows("#= F = m*tex.vec(a) + tex.textcolor($gray$, x) + tex.overset('net', W)  #[show=sn]\n",
                 {"Quantity": Quantity, "a": 3, "x": 4, "W": 5})
    assert rows[0] == r"F&=m\cdot\vec{a}+\textcolor{gray}{x}+\overset{\text{net}}{W}"
    # the arguments aren't substituted
    assert rows[1].endswith(r"\cdot\vec{a}+\textcolor{gray}{x}+\overset{\text{net}}{W}")


def test_display_forms_are_rendered_only_on_equation_lines():
    # (cancel is one in a calculation too: test_cancel.py)
    output = _calc("x = 2\ny = Sum(x)\n").cell_output
    assert r"\sum" not in output and r"\mathrm{ Sum }" in output
    assert "if it's meant as `Sum(…)`, a display form, write it on a `#=` line" in output


def test_a_display_forms_variables_outside_it_are_values():
    # T is Integral's variable inside it, and a value outside it
    rows = _rows("#= y = T + Integral(T, T)  #[show=sn]\n", {"Quantity": Quantity, "T": 7})
    assert rows[1].startswith("{\\color{gray}{{{}^{{\\color{#E07A2F}{\\bullet}}}\\mkern-1muy}}}&=7+\\intT\\,\\mathrm{d}T")


def test_equation_text_takes_the_same_grammar(shown):
    equation = display.Equation("Wdot ~= cancel(Qdot, 'adiabatic') + mdot*d(h)", namespace={})
    assert equation.relations == ("~=",)
    assert repr(equation) == "Equation(\"Wdot ~= cancel(Qdot, 'adiabatic') + mdot*d(h)\")"
    row = _squeezed(equation.rows()[0])
    assert row == r"\dot{W}&\approx\underset{\text{adiabatic}}{\cancel{\dot{Q}}}+\dot{m}\,\mathrm{d}h"


def test_a_rubric_item_has_the_display_forms():
    _calc("#= y = cancel(x) + z  #[2] simplified\n")
    (run,) = list(_markers.SESSION_RUNS.values())[-1:]
    (item,) = run[0]["items"]
    assert _squeezed(item["math"]) == r"y&=\cancel{x}+z"


def test_a_display_form_in_a_loop_body():
    rows = _rows("for i in range(1, 3):\n    #= y[i] = cancel(a[i]) + b  #[show=sn]\n    pass\n",
                 {"Quantity": Quantity, "b": 5})
    assert any(r"\cancel" in row for row in rows) and any(row.endswith("=5") or "&=5" in row for row in rows)


def test_a_report_refers_to_labels(_labels_fresh):
    numbers = _labels_fresh.registry({})
    for name in ("eq:a", "eq:b"):
        numbers.number(name)
    a, b = (f"<!--kilojoule-eqref{{eq:{name}}}-->({n})<!--/kilojoule-eqref-->" for name, n in (("a", 1), ("b", 2)))
    report = "**Solved** (1), (2) and (3) for $f(1)$: `f(2)`, f(2), [text](1), <small>(1)</small>.\n\n"
    steps = "\\begin{align}\n  C &= f(1) \\qquad \\text{(1)} \\\\\n  C &= 2 \\qquad \\text{(line 4)}\n\\end{align}\n"
    assert _labels_fresh.linked(report + steps, numbers) == (
        f"**Solved** {a}, {b} and (3) for $f(1)$: `f(2)`, f(2), [text](1), <small>{a}</small>.\n\n"
        + steps.replace("\\text{(1)}", "%kilojoule-eqref{eq:a}\n    \\text{(1)}"))
    assert _labels_fresh.linked("(1)", _labels_fresh.registry({"other": 1})) == "(1)"  # no labels: nothing to name
