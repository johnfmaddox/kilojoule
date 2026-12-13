"""Tests for the %%showcalc pipeline (kilojoule._showcalc) and the
behavior kilojoule.display builds on it. The golden-output tests
(test_golden_outputs.py) check the LaTeX itself against course notebooks."""

import ast
import logging
import re

import pytest

import kilojoule.display as display
from kilojoule._showcalc import CommentBlock, Evaluator, Renderer, Statement, debug_logging, parse_cell
from kilojoule.display import Calculations, Summary
from kilojoule.units import Quantity, ureg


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
    assert get_node_source(difference, cell.lines) == "h_3\n    - h_2"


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


def _parts(source):
    return [
        p.text.strip() if isinstance(p, CommentBlock) else p.source
        for p in parse_cell(source).parts
    ]


def test_comments_and_statements_come_in_order():
    """A trailing comment is its own block, right after its statement"""
    source = "# Intro\nx = 1  # given\n# Then the next one\n\n# and more\ny = 2\n# After\n"
    assert _parts(source) == [
        "Intro",
        "x = 1",
        "given",
        "Then the next one\n\n and more",  # the blank line separates paragraphs
        "y = 2",
        "After",
    ]


def test_comments_are_found_by_tokenizing():
    """The text after a statement used to be split at its first #, so a #
    in a string on the same line became part of a comment"""
    cell = parse_cell('a = 1; b = "#2"  # note\n')
    assert [s.trailing_comment for s in cell.statements] == [None, "note"]


def test_comments_inside_a_statement_and_rubric_markers_are_not_shown():
    source = (
        "x = (1 +  # inside\n     2)\n"
        "for i in range(2):\n    # loop body\n    y = i  # last body line\n"
        "match x:\n    case _:\n        w = 0  # last case line\n"
        "z = 3  #[2] a marker\n"
    )
    assert _parts(source) == [
        "x = (1 +  # inside\n     2)",
        "for i in range(2):\n    # loop body\n    y = i",
        "match x:\n    case _:\n        w = 0",
        "z = 3",
    ]


def test_a_decorator_is_not_shown_as_a_comment():
    source = "def deco(f):\n    return f\n@deco\ndef g():\n    pass\n"
    assert not [p for p in parse_cell(source).parts if isinstance(p, CommentBlock)]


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


def _conversion_namespace():
    return {
        "T": {1: Quantity(70, "degF")},
        "T_2": Quantity(300, "degC"),
        "props": type("Props", (), {"rho": Quantity(1000, "kg/m^3")})(),
        "V": Quantity(2, "m^3"),
        "p_mmHg": Quantity(760, "mmHg"),
        "units": "kPa",
        "ureg": ureg,
    }


def _substituted(source):
    """The substituted form of an assignment: between the second and third
    `=` of its equation"""
    output = _calc(source + "\n", _conversion_namespace()).cell_output
    return output.split("=")[2]


@pytest.mark.parametrize(
    "source, shown, not_shown",
    [
        # converted inside an expression: the value the calculation uses
        ("T_2s = T[1].to('degR')*2", "529.67", "70"),
        ("m = props.rho.to('lb/ft^3')*V", "62.428", "1000"),
        # units in a variable used to show ??
        ("p = 2*p_mmHg.to(units)", "101.33", "??"),
        ("p = 2*p_mmHg.to(ureg.kPa)", "101.33", "??"),
    ],
)
def test_a_value_converted_inside_an_expression_is_shown_converted(source, shown, not_shown):
    """`.to()` used to convert the shown value only when it was called on
    a plain name, and took the units from the argument's code"""
    substituted = _substituted(source)
    assert shown in substituted and not_shown not in substituted


@pytest.mark.parametrize(
    "source",
    ["T_K = T_2.to('K')", "T_K = T_2.to_base_units()", "T_K = T_2.to('degF').to('K')"],
)
def test_a_conversion_ending_the_right_side_shows_the_value_before_it(source):
    """The result shows the conversion; a plain name used to skip the
    value before it, and to_base_units() was shown as a function"""
    output = _calc(source + "\n", _conversion_namespace()).cell_output
    assert "300\\ " in output and "573.15\\ " in output
    assert "to\\_" not in output


def _sequence_namespace():
    import math

    import numpy as np

    return {
        "math": math,
        "np": np,
        "comps": ["N2", "O2", "Ar"],
        "y": {"N2": 0.78, "O2": 0.21, "Ar": 0.01, 1: 0.5, 2: 0.3, 3: 0.2},
        "m": [Quantity(1, "kg"), Quantity(2, "kg"), Quantity(3, "kg")],
        "m_arr": Quantity(np.array([1.0, 2.0, 3.0]), "kg"),
        "z": {k: Quantity(i + 1, "kg") for i, k in enumerate("abcde")},
        "a": Quantity(1, "kg"),
        "b": Quantity(2, "kg"),
        "r": [2, 3, 4],
        "n": 3,
    }


def _rhs(source):
    """The symbolic and substituted forms of an assignment's right side"""
    tree = ast.parse(source)
    renderer = Renderer(Evaluator(_sequence_namespace()), source.split("\n"))
    rendered = renderer.render(tree.body[0].value)
    return " ".join(rendered.symbolic.split()), " ".join(rendered.numeric.split())


@pytest.mark.parametrize(
    "source, symbolic, numeric",
    [
        # these rendered empty: only sum([... for ...]) was handled
        ("s = sum(y[i] for i in comps)", r"\sum_{i \in \mathrm{comps}} {y}_{ i }", "0.78 + 0.21 + 0.01"),
        ("s = sum(m)", r"\sum m", r"1\ \mathrm{kg} + 2\ \mathrm{kg} + 3\ \mathrm{kg}"),
        ("s = sum([a, b])", "a + b", r"1\ \mathrm{kg} + 2\ \mathrm{kg}"),
        ("s = np.sum(m_arr)", r"\sum m_{\mathrm{arr}}", r"1.0\ \mathrm{kg} + 2.0\ \mathrm{kg} + 3.0\ \mathrm{kg}"),
        ("s = m_arr.sum()", r"\sum m_{\mathrm{arr}}", r"1.0\ \mathrm{kg} + 2.0\ \mathrm{kg} + 3.0\ \mathrm{kg}"),
        # more than three terms: the first and last, without brackets
        ("s = sum([z[k] for k in 'abcde'])", r"\sum_{k \in abcde} {z}_{ k }", r"1\ \mathrm{kg} + \ldots + 5\ \mathrm{kg}"),
        # a range is shown with its bounds
        ("s = sum(y[i] for i in range(1, n+1))", r"\sum_{i=1}^{n} {y}_{ i }", "0.5 + 0.3 + 0.2"),
        # products, shown as a function before
        ("p = math.prod(r)", r"\prod r", r"2 \cdot 3 \cdot 4"),
        ("p = np.prod([y[i] for i in comps])", r"\prod_{i \in \mathrm{comps}} {y}_{ i }", r"0.78 \cdot 0.21 \cdot 0.01"),
    ],
)
def test_sums_and_products_show_their_terms(source, symbolic, numeric):
    assert _rhs(source) == (symbolic, numeric)


def test_a_sum_inside_a_product_is_in_parentheses():
    """`2*sum(...)` showed 2 · 0.78 + 0.21 + 0.01"""
    symbolic, numeric = _rhs("s = 2*sum(y[i] for i in comps)")
    assert numeric == r"2 \cdot \left( 0.78 + 0.21 + 0.01 \right)"
    assert symbolic.endswith(r"\right)")


def test_list_comprehension_values_that_are_strings_are_not_run_as_code():
    """The values went through to_numeric, which evaluates a string, so
    ["a", "b"] showed the values of a and b"""
    _, numeric = _rhs("x = [k for k in ['a', 'b']]")
    assert numeric == r"\left[ \mathrm{a}, \mathrm{b} \right]"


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


def test_strings_and_equations_are_separate_markdown_blocks():
    """Without --comments, outputs used to be joined by a single newline,
    so two strings ran together into one paragraph"""
    calc = _calc('"First"\n"Second"\nx = 1\n"Third"\n', {}, comments=False)
    assert calc.cell_output.startswith("First\n\nSecond\n\n\\begin{align}")
    assert calc.cell_output.endswith("\\end{align}\n\nThird\n\n")


def test_a_heading_after_a_state_table_is_still_a_heading():
    """A state table is HTML, which Markdown continues until a blank line,
    so the heading after it used to need a leading \\n"""
    namespace = {"fix": lambda: "<table><tr><td>1</td></tr></table>\n<br />"}
    calc = _calc('fix()\n"#### State 2"\n', namespace, comments=False)
    assert "<br />\n\n#### State 2\n" in calc.cell_output


def test_newlines_around_a_string_are_not_needed_and_change_nothing():
    plain = _calc('"#### State 1"\nx = 1\n', {}).cell_output
    padded = _calc('"\\n#### State 1\\n"\n""\nx = 1\n', {}).cell_output
    assert padded == plain


def test_a_multi_line_string_is_indented_like_a_docstring():
    source = 'x = 1\n"""\n    ## Heading\n\n    Some text\n    over two lines\n    """\n'
    calc = _calc(source, {})
    assert calc.cell_output.endswith("\\end{align}\n\n## Heading\n\nSome text\nover two lines\n\n")


def test_a_call_that_returns_none_shows_nothing():
    """`T.ito('K')` and `store_solutions()` used to show a line saying None"""
    calc = _calc("f()\nx = 1\n", {"f": lambda: None})
    assert "None" not in calc.cell_output


def test_comments_after_the_last_statement_are_shown_once():
    """The first line after the last statement used to be shown twice,
    the first time cut at the statement's last column"""
    calc = _calc("x = 1\n# a longer comment here\n", {}, comments=True)
    assert calc.cell_output.split("\\end{align}")[-1].strip() == "a longer comment here"


def test_a_trailing_comment_on_the_last_line_is_shown():
    calc = _calc("x = 1  # given\n", {}, comments=True)
    assert calc.cell_output.endswith("\n\ngiven\n\n")


def test_a_comment_and_a_string_are_separate_paragraphs():
    calc = _calc('# A comment\n"A string"\n', {}, comments=True)
    assert calc.cell_output == " A comment\n\nA string\n\n"


def test_a_cell_of_only_comments_shows_them_with_comments_on():
    assert _calc("# Only a comment\n", {}, comments=True).cell_output.strip() == "Only a comment"
    assert _calc("# Only a comment\n", {}, comments=False).cell_output == ""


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
