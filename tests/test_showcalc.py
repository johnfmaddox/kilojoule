"""Tests for the %%showcalc pipeline (kilojoule._showcalc) and the
behavior kilojoule.display builds on it. The golden-output tests
(test_golden_outputs.py) check the LaTeX itself against course notebooks."""

import ast
import logging
import re

import pytest

import kilojoule.display as display
from kilojoule._showcalc import Evaluator, Renderer, debug_logging, parse_cell
from kilojoule.display import Calculations, Summary
from kilojoule.units import Quantity


def _calc(source, namespace, **kwargs):
    return Calculations(namespace=namespace, input_string=source, **kwargs)


# ------------------------------------------------------------------ parse


def test_parse_cell_lists_statements_with_kind_and_source():
    cell = parse_cell('"### Heading"\nx = 2*y  # note\nimport math\n')
    assert [s.kind for s in cell.statements] == ["expr", "assign", "other"]
    assert cell.statements[1].source == "x = 2*y"
    assert cell.statements[1].trailing_comment == "note"


def test_source_of_an_expression_spanning_lines_keeps_every_line():
    """Lines after the first used to be cut at the expression's starting
    column, which dropped the minus sign here"""
    from kilojoule._showcalc.parse import get_node_source

    cell = parse_cell("q = (h_3\n    - h_2)\n")
    difference = cell.statements[0].node.value
    assert get_node_source(difference, cell.lines)[0] == "h_3\n    - h_2"


def test_source_positions_count_characters_after_non_ascii_text():
    """The ast's column offsets count UTF-8 bytes; read as character
    positions, a statement after "Δp" lost its first letter and assigned p"""
    cell = parse_cell('label = "Δp"; dp = p_1 - p_2  # Δ again\n')
    assert cell.statements[1].source == "dp = p_1 - p_2"
    assert cell.statements[1].trailing_comment == "Δ again"
    namespace = {"p_1": 3, "p_2": 1}
    _calc('label = "Δp"; dp = p_1 - p_2  # Δ again\n', namespace)
    assert namespace["dp"] == 2 and "p" not in namespace


def test_a_statement_after_a_semicolon_can_span_lines():
    namespace = {}
    _calc("a = 1; b = (2 +\n     3)\n", namespace)
    assert namespace["b"] == 5


def test_comments_between_statements_become_markdown():
    cell = parse_cell("x = 1\n# Then the next one\ny = 2\n")
    assert cell.comments_before(1).strip() == "Then the next one"


# --------------------------------------------------------------- evaluate


def test_evaluator_reads_assignment_targets_after_the_statement_runs():
    namespace = {"T": {1: 300}}
    tree = ast.parse("T[2] = T[1] + 10")
    target = tree.body[0].targets[0]
    evaluator = Evaluator(namespace)
    assert not evaluator.outcome(target).ok  # T[2] doesn't exist yet
    assert evaluator.execute("T[2] = T[1] + 10") is None
    assert Evaluator(namespace).outcome(target).value == 310


def test_evaluator_evaluates_each_expression_once():
    calls = []

    def f():
        calls.append(1)
        return 5

    node = ast.parse("f()", mode="eval").body
    evaluator = Evaluator({"f": f})
    assert evaluator.outcome(node).value == 5
    assert evaluator.outcome(node).value == 5
    assert calls == [1]


def test_evaluator_captures_errors():
    node = ast.parse("undefined_name", mode="eval").body
    outcome = Evaluator({}).outcome(node)
    assert not outcome.ok and isinstance(outcome.error, NameError)


# ----------------------------------------------------------------- render


def test_substituted_value_is_the_expression_as_written():
    """The old renderer rebuilt `x.to('').magnitude` as `x.magnitude`,
    showing the magnitude before the conversion"""
    namespace = {"Quantity": Quantity, "ratio": Quantity(2, "kPa") / Quantity(1, "Pa")}
    calc = _calc("w = Quantity(ratio.to('').magnitude, 'm')\n", namespace)
    assert "2000" in calc.cell_output
    assert "2\\ " not in calc.cell_output.split("&=", 1)[1].split("=", 1)[0]


def test_renderer_shows_undefined_names_as_code():
    node = ast.parse("a_b_c + 1", mode="eval").body
    rendered = Renderer(Evaluator({}), ["a_b_c + 1"]).render(node)
    assert r"\mathtt{a\_b\_c}" in rendered.numeric


# ------------------------------------------------------- display behavior


def test_line_magic_with_one_statement_works():
    """`%showcalc x = 1` passes the code without a trailing newline, which
    used to raise IndexError"""
    namespace = {}
    calc = Calculations(namespace=namespace, input_string="x = 1", execute=True)
    assert namespace["x"] == 1
    assert "x &=" in calc.cell_output


def test_two_statements_on_one_line_work():
    """used to raise UnboundLocalError"""
    namespace = {}
    calc = _calc("a = 1; b = 2\n", namespace)
    assert namespace["a"] == 1 and namespace["b"] == 2
    assert calc.cell_output.count("\\begin{align}") == 2


def test_a_failing_statement_names_its_cell_line():
    with pytest.raises(ZeroDivisionError) as info:
        _calc("x = 1\ny = x/0\n", {})
    notes = "\n".join(getattr(info.value, "__notes__", []))
    assert "3\ty = x/0" in notes  # cell line 3: the %%showcalc line is line 1


def test_summary_displays_again_after_a_failing_cell():
    """Summary() inside a cell returns its LaTeX for the cell; a cell that
    raised used to leave that switched on for every later Summary()"""
    with pytest.raises(ZeroDivisionError):
        _calc("x = 1/0\n", {})
    assert not display._in_calculations.get()


def test_summary_inside_a_cell_is_not_displayed_separately(monkeypatch):
    shown = []
    monkeypatch.setattr(display, "display", lambda *a, **k: shown.append(a))
    namespace = {"Summary": Summary, "L": Quantity(2, "m")}
    _calc("s = Summary(['L'])\n", namespace)
    assert len(shown) == 1  # only the cell's own output


def test_verbose_shows_debug_messages_for_that_cell_only(capsys):
    _calc("x = 2*3\n", {}, verbose=True)
    out = capsys.readouterr().out
    assert "kilojoule._showcalc" in out and "render BinOp" in out
    _calc("x = 2*3\n", {})
    assert "render BinOp" not in capsys.readouterr().out
    assert not logging.getLogger("kilojoule._showcalc").isEnabledFor(logging.DEBUG)


def test_debug_logging_nests_without_repeating_messages(capsys):
    with debug_logging(), debug_logging():
        logging.getLogger("kilojoule._showcalc.render").debug("once")
    assert capsys.readouterr().out.count("once") == 1


# -------------------------------------------------------------- LaTeX names


def test_builtin_substitution_patterns_compile_with_re():
    import kilojoule.fluids  # noqa: F401  (adds its patterns)

    for table in (display.pre_sympy_latex_substitutions, display.post_sympy_latex_substitutions):
        for pattern in table:
            re.compile(pattern)


def test_a_bad_substitution_pattern_is_reported_once(monkeypatch, caplog):
    monkeypatch.setitem(display.post_sympy_latex_substitutions, "(?<!a|bc)x", "y")
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        display.name_to_latex("x_1")
        display.name_to_latex("x_2")
    messages = [r.getMessage() for r in caplog.records if "(?<!a|bc)x" in r.getMessage()]
    assert len(messages) == 1
