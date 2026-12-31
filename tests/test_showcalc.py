"""Tests for the %%kilojoule pipeline (kilojoule._showcalc) and the
behavior kilojoule.display builds on it. The golden-output tests
(test_golden_outputs.py) compare the LaTeX itself with recorded output."""

import ast
import logging
import re

import pytest

import kilojoule.display as display
from kilojoule._params import params
from kilojoule._showcalc import CommentBlock, Evaluator, Renderer, Statement, debug_logging, parse_cell
from kilojoule.display import Calculations, Summary
from kilojoule.units import Quantity, mark_temperature, ureg

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")


def _calc(source, namespace, **kwargs):
    return Calculations(namespace=namespace, input_string=source, **kwargs)


# ------------------------------------------------------------------ parse


def test_parse_cell_lists_statements_with_kind_and_source():
    cell = parse_cell('"### Heading"\nx = 2*y  # note\nimport math\n')
    assert [s.kind for s in cell.statements] == ["expr", "assign", "other"]
    assert cell.statements[1].source == "x = 2*y"
    assert cell.statements[1].trailing_comment == "note"


def test_source_of_an_expression_spanning_lines_keeps_every_line():
    """Lines after the first are kept whole, not cut at the expression's
    starting column, which would drop the minus sign here"""
    from kilojoule._showcalc.parse import get_node_source

    cell = parse_cell("q = (h_3\n    - h_2)\n")
    difference = cell.statements[0].node.value
    assert get_node_source(difference, cell.lines) == "h_3\n    - h_2"


def test_source_positions_count_characters_after_non_ascii_text():
    """The ast's column offsets count UTF-8 bytes; read as character
    positions, a statement after "Δp" would lose its first letter and
    assign p"""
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
    """The text after a statement isn't just split at its first #: a # in a
    string on the same line isn't part of a comment"""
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
    """`x.to('').magnitude` shows the magnitude after the conversion, not
    `x.magnitude`"""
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
        # units in a variable
        ("p = 2*p_mmHg.to(units)", "101.33", "??"),
        ("p = 2*p_mmHg.to(ureg.kPa)", "101.33", "??"),
    ],
)
def test_a_value_converted_inside_an_expression_is_shown_converted(source, shown, not_shown, monkeypatch):
    """`.to()` converts the shown value whatever it's called on, and takes
    the units from the argument's value, not its code (with conversion
    factors off: with them on, it is shown with a factor)"""
    monkeypatch.setattr(display, "show_letters", "Snr")
    substituted = _substituted(source)
    assert shown in substituted and not_shown not in substituted


@pytest.mark.parametrize(
    "source",
    ["T_K = T_2.to('K')", "T_K = T_2.to_base_units()", "T_K = T_2.to('degF').to('K')"],
)
def test_a_conversion_ending_the_right_side_shows_the_value_before_it(source):
    """The result shows the conversion, so the substituted form shows the
    value before it, for a plain name and for to_base_units() too"""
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


def _rhs(source, namespace=None):
    """The symbolic and substituted forms of an assignment's right side"""
    tree = ast.parse(source)
    namespace = _sequence_namespace() if namespace is None else namespace
    renderer = Renderer(Evaluator(namespace), source.split("\n"))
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


@pytest.mark.parametrize(
    "source, symbolic, numeric",
    [
        # a · −b read as a minus sign between factors
        ("x = a*(-b)", r"a \cdot \left( -b \right)", r"1\ \mathrm{kg} \cdot \left( -\left( 2\ \mathrm{kg} \right) \right)"),
        ("x = a*(-2)", r"a \cdot \left( -2 \right)", r"1\ \mathrm{kg} \cdot \left( -2 \right)"),
        ("x = a*c", r"a \cdot c", r"1\ \mathrm{kg} \cdot \left( -3\ \mathrm{kg} \right)"),
        # a factor on the left needs no parentheses
        ("x = c*a", r"c \cdot a", r"-3\ \mathrm{kg} \cdot 1\ \mathrm{kg}"),
        # {-a}^{2} read as −a²
        ("x = (-a)**2", r"{\left( -a \right)}^{2}", r"{\left(-\left( 1\ \mathrm{kg} \right) \right)}^{2}"),
        ("x = n**2", r"{n}^{2}", r"{\left( -2 \right)}^{2}"),
        ("x = -a**2", r"-{a}^{2}", r"-\left( {\left(1\ \mathrm{kg} \right)}^{2} \right)"),
        # a + −b and a − −b
        ("x = a + (-b)", r"a + \left( -b \right)", r"1\ \mathrm{kg} + \left( -\left( 2\ \mathrm{kg} \right) \right)"),
        ("x = a + c", r"a + c", r"1\ \mathrm{kg} + \left( -3\ \mathrm{kg} \right)"),
        ("x = a - (-b)", r"a - \left( -b \right)", r"1\ \mathrm{kg} - \left( -\left( 2\ \mathrm{kg} \right) \right)"),
    ],
)
def test_a_negative_operand_after_an_operator_is_in_parentheses(source, symbolic, numeric):
    namespace = {**_sequence_namespace(), "c": Quantity(-3, "kg"), "n": -2}
    assert _rhs(source, namespace) == (symbolic, numeric)


@pytest.mark.parametrize(
    "source, symbolic",
    [
        ("x = (a + b).to('kg')**2", r"{\left(a + b\right)}^{2}"),
        ("x = (a*b).to('kg^2')**(1/2)", r"{\left( a \cdot b \right)}^{\frac{ 1 }{ 2 }}"),
        ("x = a*(a + b).to('kg')", r"a \cdot \left( a + b \right)"),
        ("x = a - (a - b).to('kg')", r"a - \left( a - b \right)"),
        ("x = a.to('kg')**2", r"{a}^{2}"),
        ("x = a*(a*b).to('kg^2')", r"a \cdot a \cdot b"),
    ],
)
def test_a_converted_operand_is_in_parentheses(source, symbolic):
    """The conversion isn't shown, so (a + b).to('kg')**2 read as a + b²"""
    shown, numeric = _rhs(source)
    assert shown == symbolic
    assert ("\\left" in shown) <= ("\\left" in numeric)


def test_list_comprehension_values_that_are_strings_are_not_run_as_code():
    """The values went through to_numeric, which evaluates a string, so
    ["a", "b"] showed the values of a and b"""
    _, numeric = _rhs("x = [k for k in ['a', 'b']]")
    assert numeric == r"\left[ \mathrm{a}, \mathrm{b} \right]"


def test_renderer_shows_undefined_names_as_code():
    node = ast.parse("a_b_c + 1", mode="eval").body
    rendered = Renderer(Evaluator({}), ["a_b_c + 1"]).render(node)
    assert r"\mathtt{a\_b\_c}" in rendered.numeric


def _syntax_namespace():
    import numpy as np

    return {
        "a": 3,
        "b": 4,
        "c": 5,
        "T": np.array([1.0, 2.0, 3.0, 4.0]),
        "Quantity": Quantity,
        "T_meas": Quantity(300.0, "K"),
        "u_T": Quantity(0.5, "K"),
        "u_r": 0.02,
    }


@pytest.mark.parametrize(
    "source, symbolic, numeric",
    [
        # operators that rendered as a blank space
        ("x = a // b", r"\left\lfloor \frac{ a }{ b } \right\rfloor", r"\left\lfloor \frac{ 3 }{ 4 } \right\rfloor"),
        ("x = a % b", r"a \bmod b", r"3 \bmod 4"),
        ("x = a*b % c", r"\left( a \cdot b \right) \bmod c", r"\left( 3 \cdot 4 \right) \bmod 5"),
        ("x = a @ b", r"a \, b", r"3 \, 4"),
        ("x = not a", r"\mathrm{not}\ a", r"\mathrm{not}\ 3"),
        ("x = +a", "+a", r"+\left( 3 \right)"),
        # syntax that was shown as its source, as written
        ("x = a < b", r"\left( a < b \right)", r"\left( 3 < 4 \right)"),
        ("x = a <= b < c", r"\left( a \le b < c \right)", r"\left( 3 \le 4 < 5 \right)"),
        ("x = a == b", r"\left( a \overset{?}{=} b \right)", r"\left( 3 \overset{?}{=} 4 \right)"),
        ("x = a is None", r"\left( a \ \mathrm{is}\ \mathrm{None} \right)", r"\left( 3 \ \mathrm{is}\ \mathrm{None} \right)"),
        (
            "x = a < b and b < c",
            r"\left( \left( a < b \right)\ \mathrm{and}\ \left( b < c \right) \right)",
            r"\left( \left( 3 < 4 \right)\ \mathrm{and}\ \left( 4 < 5 \right) \right)",
        ),
        ("x = (T > a) & (T < c)", r"\left( T > a \right) \mathbin{\&} \left( T < c \right)", None),
        (
            "x = a if a > b else b",
            r"\begin{cases} a & \mathrm{if}\ a > b \\ b & \mathrm{otherwise} \end{cases}",
            r"\begin{cases} 3 & \mathrm{if}\ 3 > 4 \\ 4 & \mathrm{otherwise} \end{cases}",
        ),
        ("x = (a, b)", r"\left( a, b \right)", r"\left( 3, 4 \right)"),
        ("x = (a,)", r"\left( a, \right)", r"\left( 3, \right)"),
        ("x = {a, b}", r"\left\{ a, b \right\}", r"\left\{ 3, 4 \right\}"),
        # a key that is a string is in quotes, so it isn't read as a variable
        ("x = {'N2': a}", r"\left\{ \mathtt{'N2'}: a \right\}", r"\left\{ \mathtt{'N2'}: 3 \right\}"),
        ("x = T[1:3]", r"{T}_{ 1{:}3 }", None),
        # what is still shown as written is LaTeX code text
        ("x = lambda t: t", r"\mathtt{lambda\ t:\ t}", None),
        # the minus of a sum lost its parentheses: -a + b
        ("x = -(a + b)", r"-\left( a + b \right)", r"-\left( 3 + 4 \right)"),
        # a number written in the code isn't put in parentheses
        ("x = -1", "-1", "-1"),
        ("x = T**-0.5", r"{T}^{-0.5}", None),
    ],
)
def test_every_kind_of_expression_is_rendered(source, symbolic, numeric):
    shown = _rhs(source, _syntax_namespace())
    assert shown[0] == symbolic
    if numeric is not None:
        assert shown[1] == numeric


def test_an_else_that_is_a_conditional_adds_its_cases():
    symbolic, _ = _rhs("x = 1 if a > b else 2 if a > c else 3", _syntax_namespace())
    assert symbolic == (
        r"\begin{cases} 1 & \mathrm{if}\ a > b \\ 2 & \mathrm{if}\ a > c \\ 3 & \mathrm{otherwise} \end{cases}"
    )


def test_a_conditional_expression_puts_each_form_on_its_own_line():
    output = _calc("x = a if a > b else b", _syntax_namespace()).cell_output
    assert output.count("&=") == 3


def test_a_tuple_target_and_tuple_indices_are_rendered():
    namespace = _syntax_namespace()
    output = _calc("p, q = a, b", namespace).cell_output
    assert r"\left( p, q \right) &=" in output
    import numpy as np

    namespace["A"] = np.zeros((2, 2))
    output = _calc("A[0, 1] = 2", namespace).cell_output
    # each index rendered, not the source text 0,1 as one group
    assert "{A}_{ 0,1 }" in output


def test_no_expression_logs_that_it_cant_be_shown(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule"):
        _calc("x = a // b\ny = a % b\nz = not a\nw = a ^ b", _syntax_namespace())
    assert "can't show" not in caplog.text


@pytest.mark.parametrize(
    "source, symbolic, numeric",
    [
        # the symbols showed numbers, and the uncertainty had to be a
        # number written in the code
        ("x = T_meas.plus_minus(u_T)", r"T_{\mathrm{meas}} \pm u_{T}", r"\left( 300.0 \pm 0.5 \right)\ \mathrm{K}"),
        ("x = T_meas.plus_minus(error=u_T)", r"T_{\mathrm{meas}} \pm u_{T}", r"\left( 300.0 \pm 0.5 \right)\ \mathrm{K}"),
        ("x = T_meas.plus_minus(0.5)", r"T_{\mathrm{meas}} \pm 0.5", r"\left( 300.0 \pm 0.5 \right)\ \mathrm{K}"),
        # an uncertainty in other units is in the units of the value, as pint takes it
        (
            "x = T_meas.plus_minus(Quantity(500, 'mK'))",
            r"T_{\mathrm{meas}} \pm 500\ \mathrm{mK}",
            r"\left( 300.0 \pm 0.5 \right)\ \mathrm{K}",
        ),
        # relative: a fraction of the value
        (
            "x = T_meas.plus_minus(u_r, relative=True)",
            r"T_{\mathrm{meas}} \left( 1 \pm u_{r} \right)",
            r"\left( 300.0 \pm 2.0\% \right)\ \mathrm{K}",
        ),
        (
            "x = T_meas.plus_minus(0.025, relative=True)",
            r"T_{\mathrm{meas}} \pm 2.5\%",
            r"\left( 300.0 \pm 2.5\% \right)\ \mathrm{K}",
        ),
        # written as values: the symbolic form is the measurement too
        (
            "x = Quantity(30.1, 'ft').plus_minus(0.025, relative=True)",
            r"\left( 30.1 \pm 2.5\% \right)\ \mathrm{ft}",
            r"\left( 30.1 \pm 2.5\% \right)\ \mathrm{ft}",
        ),
    ],
)
def test_plus_minus_shows_the_symbols_then_the_measurement(source, symbolic, numeric):
    assert _rhs(source, _syntax_namespace()) == (symbolic, numeric)


def test_a_value_with_an_uncertainty_is_shown_as_latex():
    """It was shown as text: (20.000 +/- 2.500) mile_per_hour"""
    namespace = _syntax_namespace()
    with params.context(display={"show": "SNr"}):
        output = _calc("V = Quantity(20.0, 'mph').plus_minus(2.5)\nW = 2*V", namespace).cell_output
    # as written, then as the value is shown from there on: to its last certain digit, without the
    # uncertainty where display.show says so
    assert "V &=  \\left( 20.0 \\pm 2.5 \\right)\\ \\mathrm{mph}  = 20.0\\ \\mathrm{mph} \n\\end{align}" in output
    assert r"&= 40\ \mathrm{mph}" in output
    assert "+/-" not in output and "mile_per_hour" not in output
    with params.context(display={"show": "SNru"}, styles={"uncertainty": None}):
        output = _calc("V = Quantity(20.0, 'mph').plus_minus(2.5)\nW = 2*V", _syntax_namespace()).cell_output
    # with it, the value is what was written: once
    assert "V &=  \\left(20.0 \\pm 2.5\\right)\\ \\mathrm{mph} \n\\end{align}" in output
    assert r"&= \left(40 \pm 5\right)\ \mathrm{mph}" in output


def _plus_minuses(source, **names):
    """Each of a cell's equations as its stages, with a ± written `±`"""
    with params.context(display={"show": "SNru"}, styles={"uncertainty": None}, uncertainty={"typed": "last digit"}):
        output = _calc(source, {**_syntax_namespace(), **names}).cell_output
    lines = re.findall(r"\\begin\{align\}(.*?)\\end\{align\}", output, re.S)
    return [[stage.replace("\\pm", "±").replace(" ", "") for stage in line.split("=")[1:]] for line in lines]


def test_the_values_a_line_uses_have_no_uncertainty():
    """Only its result does, by default: a sum's terms had theirs too"""
    masses = Quantity([1.0, 2.0, 3.0], "kg")
    (stages,) = _plus_minuses("s = masses.sum()", masses=masses)
    assert "±" not in stages[0] + stages[1] and stages[1].count("+") == 2 and "±" in stages[2]
    (stages,) = _plus_minuses("s = sum(m[i] for i in 'ab')", m={"a": Quantity(1.5, "kg"), "b": Quantity(0.5, "kg")})
    assert "±" not in stages[-2] and "±" in stages[-1]
    # in other units, the uncertainty is with the result
    for source, value in [("L = W.to('cm')", Quantity(2.5, "m")), ("T_C = W.to('degC')", Quantity(300.5, "K"))]:
        (stages,) = _plus_minuses(source, W=value)
        assert "±" not in "".join(stages[:-1]) and "±" in stages[-1], source
    # one that's shown in those units already isn't repeated
    T_1 = mark_temperature(Quantity(300.5, "K"), "degC")
    (stages,) = _plus_minuses("T_C = T_1.to('degC')", T_1=T_1)
    assert len(stages) == 2 and "±" in stages[1]


def test_a_line_with_nothing_to_calculate_shows_its_values_once():
    a, b = Quantity(2.5, "m"), Quantity(3.5, "s")
    for source in ["x = [a, b]", "x = (a, b)", "x = a", "x = a.plus_minus(0.2)", "x = {'a': a}"]:
        (stages,) = _plus_minuses(source, a=a, b=b)
        assert len(stages) == 2 and "±" in stages[1], source
    (stages,) = _plus_minuses("x = Quantity(2.5, 'm').plus_minus(0.2)")
    assert len(stages) == 1 and "2.5±0.2" in stages[0]


def test_a_string_result_is_shown_whole():
    """fuel = 'methane' showed fuel = methane = metha"""
    output = _calc("fuel = 'methane'", {}).cell_output
    assert "metha " not in output
    # the result is the same as the string written, so it isn't repeated
    assert output.count("methane") == 1


def test_a_function_of_ones_own_named_plus_minus_is_a_call():
    namespace = {**_syntax_namespace(), "plus_minus": lambda x, y: x + y}
    symbolic, numeric = _rhs("x = plus_minus(a, b)", namespace)
    assert symbolic == r"\mathrm{ plus\_minus }\left( a, b \right)"


@pytest.mark.usefixtures("no_plus_minus")
@pytest.mark.parametrize(
    "value, shown",
    [
        (True, r"\mathrm{True}"),
        (None, r"\mathrm{None}"),
        # a string was cut to its first 5 characters (methane as metha)
        ("methane", "methane"),
        ((1, 2), r"\left( 1, 2 \right)"),
        ({"a": 1}, r"\left\{ \mathtt{'a'}: 1 \right\}"),
        (Quantity(20.0, "mph").plus_minus(2.5), r"20.0\ \mathrm{mph}"),
    ],
)
def test_values_are_shown_as_latex(value, shown):
    assert display.numeric_to_string(value).strip() == shown


def test_a_named_tuple_keeps_its_field_names():
    from collections import namedtuple

    Point = namedtuple("Point", "x y")
    assert "x=1" in display.numeric_to_string(Point(1, 2))


# ------------------------------------------------- markers' display options


def _heat_namespace():
    return {"m": Quantity(2.0, "kg"), "c": Quantity(4.0, "kJ/kg/K"), "dT": Quantity(10.0, "K")}


def _equation(source, **kwargs):
    """The cell's output with spaces and thin spaces removed"""
    output = _calc(source, _heat_namespace(), **kwargs).cell_output
    return output.replace("\\ ", "").replace(" ", "")


def test_hide_runs_a_statement_without_showing_it():
    namespace = _heat_namespace()
    output = _calc("Q = m*c*dT  #[hide]\n'shown'\n'not shown'  #[hide]", namespace).cell_output
    assert "Q" in namespace
    assert output.strip() == "shown"


@pytest.mark.usefixtures("no_plus_minus")
def test_box_boxes_the_last_stage_shown():
    output = _equation("Q = m*c*dT  #[box]")
    assert r"&=\boxed{80.0\mathrm{kJ}}" in output
    assert output.count("boxed") == 1


@pytest.mark.parametrize(
    "letters, stages",
    [
        ("sr", ["symbolic", "result"]),
        ("r", ["result"]),
        ("n", ["numbers"]),
        ("nr", ["numbers", "result"]),
        ("snr", ["symbolic", "numbers", "result"]),
    ],
)
def test_show_chooses_the_stages(letters, stages):
    forms = {
        "symbolic": r"m\cdotc\cdot\mathrm{dT}",
        "numbers": r"2.0\mathrm{kg}\cdot4.0",
        "result": r"=80.0\mathrm{kJ}",
    }
    output = _equation(f"#[show={letters}]\nQ = m*c*dT", progression=False)
    for stage, text in forms.items():
        assert (text in output) == (stage in stages), stage


def test_show_and_box_combine_with_a_rubric_marker():
    output = _equation("Q = m*c*dT  #[3 show=r box] Heat")
    assert r"Q&=\boxed{80.0\mathrm{kJ}}" in output


def test_a_stage_the_same_as_the_one_before_is_skipped():
    """Without progression a constant showed x = 5 = 5"""
    output = _calc("x = 5", {}, progression=False).cell_output
    assert output.count("=") == 1


def test_marker_problems_are_logged_with_cell_lines(caplog):
    source = "x = 1  #[3 bxo]\n#[hide]\n\ny = 2\n'text'  #[box]"
    with caplog.at_level(logging.WARNING, logger="kilojoule"):
        _calc(source, {})
    assert "line 2: `#[3 bxo]` is read as an ordinary comment" in caplog.text
    assert "line 3: `#[hide]`: its display options apply to no statement" in caplog.text
    assert "line 6: `box`, `emph` and `show=` apply only to a calculation" in caplog.text


# ------------------------------------------------- augmented assignments


@pytest.mark.parametrize(
    "statement, symbolic, result",
    [
        ("x += y", "x+y", 9),
        ("x -= y", "x-y", 5),
        ("x *= y", r"x\cdoty", 14),
        ("x /= y", r"\frac{x}{y}", 3.5),
        ("x //= y", r"\left\lfloor\frac{x}{y}\right\rfloor", 3),
        ("x **= y", "{x}^{y}", 49),
        ("x %= y", r"x\bmody", 1),
    ],
)
def test_an_augmented_assignment_is_shown_as_an_assignment(statement, symbolic, result):
    namespace = {"x": 7, "y": 2}
    output = _calc(statement, namespace).cell_output.replace(" ", "")
    assert namespace["x"] == result
    assert f"x&={symbolic}" in output  # shown as x = x + y ...
    assert "7" in output  # ... with the value x had before the statement
    assert statement.split()[1] not in output  # no "+=" shown as code


def test_an_augmented_assignment_runs_as_written():
    """`L += [2]` extends the list in place, unlike `L = L + [2]`"""
    namespace = {"L": [1]}
    namespace["M"] = namespace["L"]
    output = _calc("L += [2]", namespace).cell_output.replace(" ", "")
    assert namespace["M"] == [1, 2]
    assert r"L&=L+\left[2\right]" in output and r"\left[1\right]+\left[2\right]" in output


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_an_augmented_subscript_shows_the_old_and_new_values():
    namespace = {"T": {2: Quantity(300.0, "K")}, "dT": Quantity(10.0, "delta_degC")}
    output = _calc("T[2] += dT", namespace).cell_output.replace("\\ ", "").replace(" ", "")
    assert r"{T}_{2}&={T}_{2}+\mathrm{dT}" in output
    assert r"=300.0\mathrm{K}+10.0" in output and r"=310.00\mathrm{K}" in output


def test_an_augmented_assignment_takes_markers(caplog):
    namespace = {"x": 7, "y": 2}
    with caplog.at_level(logging.WARNING, logger="kilojoule"):
        calc = _calc("x += y  #[2 box] Total", namespace)
    assert r"\boxed{9}" in calc.cell_output.replace(" ", "")
    assert "apply only to a calculation" not in caplog.text
    from kilojoule import _markers

    (run,) = _markers.SESSION_RUNS[_markers.cell_hash(calc.cell_string)]
    (item,) = run["items"]
    assert item["label"] == "Total" and item["latex"]["result"].strip() == "9"


@pytest.mark.parametrize(
    "source, namespace, shown, value",
    [
        # in an if's body
        ("if a > 0:\n    x += a\n", {"a": 1, "x": 5}, ["x&=x+a", "&=5+1", "&=6"], ("x", 6)),
        ("if a > 0:\n    T[2] -= a\n", {"a": 1, "T": {2: 5}}, ["{T}_{2}&={T}_{2}-a", "&=5-1"], ("T", {2: 4})),
        ("if a > 0:\n    pass\nelse:\n    x /= 2\n", {"a": 0, "x": 5}, [r"x&=\frac{x}{2}", "&=2.5"], ("x", 2.5)),
        # in an if in a loop: the pass's index values in the subscripts
        (
            "for k in range(3):\n    if k > 0:\n        x[k] += x[k-1]\n",
            {"x": [1, 2, 3]},
            ["{x}_{1}&={x}_{1}+{x}_{0}", "&=2+1", "{x}_{2}&={x}_{2}+{x}_{1}", "&=3+3"],
            ("x", [1, 3, 6]),
        ),
        # directly in a loop's body: the equation once, then a line per pass
        ("for k in range(2):\n    x *= k + 2\n", {"x": 1}, [r"x&=x\cdot\left(k+2\right)", r"x&=2\cdot\left(1+2\right)=6"], ("x", 6)),
        ("while n < 3:\n    n += 1\n", {"n": 0}, ["n&=n+1", r"n&=2+1=3\qquad\text{after3passes}"], ("n", 3)),
    ],
)
def test_an_augmented_assignment_in_a_body_is_shown_as_an_assignment(source, namespace, shown, value):
    output = _calc(source, namespace).cell_output.replace("\\ ", "").replace(" ", "")
    for text in shown:
        assert text in output
    assert "+=" not in output and "-=" not in output and "*=" not in output and "/=" not in output
    name, expected = value
    assert namespace[name] == expected  # run once, as written


def test_an_augmented_assignment_in_a_body_runs_as_written():
    """`L += [k]` in a loop extends the list in place, unlike `L = L + [k]`"""
    namespace = {"L": []}
    namespace["M"] = namespace["L"]
    output = _calc("for k in range(3):\n    L += [k]\n", namespace).cell_output.replace(" ", "")
    assert namespace["M"] == [0, 1, 2]
    assert r"L&=L+\left[k\right]" in output
    assert r"L&=\left[0,1\right]+\left[2\right]=\left[0,1,2\right]" in output


def test_an_augmented_assignment_that_fails_names_its_line():
    with pytest.raises(NameError) as raised:
        _calc("y = 1\nz += y", {}, strict=True)
    assert "3\tz += y" in "\n".join(raised.value.__notes__)


# ------------------------------------------------------------ if statements

FRICTION = """\
if Re < 2300:
    f = 64/Re
else:
    f = 0.316*Re**-0.25
"""


def _squeezed(calc):
    return calc.cell_output.replace("\\ ", "").replace(" ", "")


@pytest.mark.parametrize(
    "Re, since, shown, hidden",
    [
        (1000, "Since$Re=1000<2300$:", r"\frac{64}{Re}", "0.316"),
        (10000, "Since$Re=10000\\ge2300$:", "0.316", r"\frac{64}"),
    ],
)
def test_an_if_shows_the_branch_that_ran(Re, since, shown, hidden):
    namespace = {"Re": Re}
    output = _squeezed(_calc(FRICTION, namespace))
    assert output.startswith(since)  # the condition, with its values
    assert shown in output and hidden not in output  # only the branch that ran
    assert namespace["f"] == (64 / Re if Re < 2300 else 0.316 * Re**-0.25)
    assert "__kilojoule_showcalc__" not in namespace


@pytest.mark.parametrize(
    "x, since",
    [
        (-1, "x=-1<0"),
        (5, "x=5<10"),  # the elif's condition, which held
        (50, "x=50\\ge10"),  # the else reverses the last condition
    ],
)
def test_an_elif_chain_shows_the_condition_of_the_branch_that_ran(x, since):
    source = "if x < 0:\n    y = 1\nelif x < 10:\n    y = 2\nelse:\n    y = 3\n"
    output = _squeezed(_calc(source, {"x": x}))
    assert output.startswith(f"Since${since}$:")
    assert output.count("Since") == 1


@pytest.mark.parametrize(
    "condition, namespace, since",
    [
        ("a > 0 and b > 0", {"a": 3, "b": -1}, r"Since$\left(a=3>0\mathrm{and}b=-1>0\right)$isfalse:"),
        ("0 < a < 5", {"a": 7}, r"Since$\left(0<a=7<5\right)$isfalse:"),
        ("not done", {"done": True}, r"Since$\mathrm{done}=\mathrm{True}$:"),
        ("flag", {"flag": False}, r"Since$\mathrm{flag}=\mathrm{False}$:"),
        ("fuel == 'methane'", {"fuel": "propane"}, r"Since$\mathrm{fuel}=\text{propane}\ne\text{methane}$:"),
        ("x is None", {"x": 2}, r"Since$x=2\ne\mathrm{None}$:"),
        ("x in (1, 2)", {"x": 3}, r"Since$x=3\notin"),
    ],
)
def test_an_else_shows_why_the_condition_failed(condition, namespace, since):
    output = _squeezed(_calc(f"if {condition}:\n    y = 1\nelse:\n    y = 2\n", namespace))
    assert output.startswith(since)


@pytest.mark.parametrize(
    "condition, namespace, since",
    [
        ("n == 3", {"n": 3}, "Since$n=3$:"),  # not n = 3 = 3
        ("n == m", {"n": 3, "m": 3}, "Since$n=m=3$:"),
        ("a > 0 and b > 0", {"a": 3, "b": 2}, r"Since$a=3>0\mathrm{and}b=2>0$:"),
        ("n/2 > 1", {"n": 3}, r"Since$\frac{n}{2}=1.5>1$:"),  # an expression's value
    ],
)
def test_an_if_shows_the_condition_that_held(condition, namespace, since):
    output = _squeezed(_calc(f"if {condition}:\n    y = 1\n", namespace))
    assert output.startswith(since)


def test_an_if_runs_each_statement_once():
    namespace = {"log": [], "n": 0, "a": 1}
    _calc("if a > 0:\n    log.append(n)\n    n += 1\n", namespace)
    assert namespace["log"] == [0] and namespace["n"] == 1


def test_an_if_shows_strings_and_values_in_a_branch():
    output = _calc("if a > 0:\n    '### Positive'\n    a\n", {"a": 4}).cell_output
    assert "### Positive\n\n4\n\n" in output


def test_a_branch_that_shows_nothing_has_no_since_line():
    source = "if a > 0:\n    if b > 0:\n        import math\n    x = 1\n"
    output = _squeezed(_calc(source, {"a": 1, "b": 1}))
    assert output.startswith("Since$a=1>0$:") and "b=1" not in output
    assert _calc("if a > 0:\n    pass\n", {"a": 1}).cell_output == ""
    assert _calc("if a > 0:\n    x = 1\n", {"a": -1}).cell_output == ""  # no branch ran


def test_a_nested_if_shows_both_conditions():
    source = "if a > 0:\n    if b > 0:\n        x = 1\n"
    output = _squeezed(_calc(source, {"a": 1, "b": 2}))
    assert output.index("a=1>0") < output.index("b=2>0") < output.index("x&=")


def test_a_hidden_if_runs_without_showing():
    namespace = {"a": 1}
    calc = _calc("if a > 0:  #[hide]\n    x = 1\n'after'\n", namespace)
    assert namespace["x"] == 1 and calc.cell_output.strip() == "after"


def test_an_error_in_a_branch_shows_the_output_so_far(monkeypatch):
    shown = []
    monkeypatch.setattr(display, "display", lambda obj, **kw: shown.append(obj.data))
    with pytest.raises(NameError) as raised:
        _calc("if a > 0:\n    y = 2*a\n    z = y + w\n", {"a": 1}, strict=True)
    assert "4\t    z = y + w" not in "\n".join(raised.value.__notes__)  # the statement alone
    assert "4\tz = y + w" in "\n".join(raised.value.__notes__)
    (output,) = shown
    assert "Since $a = 1 > 0$:" in output and "y &=" in output and "z &=" in output


@pytest.mark.parametrize(
    "source, shown",
    [
        ("a = 1\n'text'\nb = w + 1\n", ["a &=", "text", "b &="]),  # a failing equation, so far
        ("a = 1\nimport not_a_module_anywhere\n", ["a &="]),
        ("a = 1\nw\n", ["a &="]),
    ],
)
def test_an_error_shows_the_cells_output_so_far(monkeypatch, source, shown):
    """A failing calculation showed only its own equation"""
    displayed = []
    monkeypatch.setattr(display, "display", lambda obj, **kw: displayed.append(obj.data))
    with pytest.raises(Exception) as raised:
        _calc(source, {}, strict=True)
    assert "in this %%kilojoule statement" in "\n".join(raised.value.__notes__)
    (output,) = displayed
    for text in shown:
        assert text in output


# ------------------------------------------------------------- for loops

STATES = "for state in range(1, 12):\n    psi[state] = 300*state - 2\n"


def _rows(output):
    """The loop's lines: the align block's rows, squeezed"""
    block = output[output.index("\\begin{align}") : output.index("\\end{align}")]
    squeezed = block.replace("\\ ", "").replace(" ", "").replace("\n", "")
    return [row.strip() for row in squeezed.split("\\\\")]


def test_a_for_loop_shows_the_equation_once_then_a_line_per_pass():
    namespace = {"psi": {}}
    output = _calc("for state in range(1, 4):\n    psi[state] = 300*state - 2\n", namespace).cell_output
    rows = _rows(output)
    assert rows[0].startswith(r"\begin{align}{\psi}_{\mathrm{state}}&=300\cdot\mathrm{state}-2\qquad\mathrm{state}=1,\ldots,3")
    assert rows[1:] == ["{\\psi}_{1}&=300\\cdot1-2=298", "{\\psi}_{2}&=300\\cdot2-2=598", "{\\psi}_{3}&=300\\cdot3-2=898"]
    assert namespace["psi"] == {1: 298, 2: 598, 3: 898}
    assert "__kilojoule_showcalc__" not in namespace


def test_a_long_loop_shows_the_first_passes_and_the_last():
    namespace = {"psi": {}}
    rows = _rows(_calc(STATES, namespace).cell_output)
    assert [row.split("&")[0] for row in rows[1:]] == [
        "{\\psi}_{1}", "{\\psi}_{2}", "{\\psi}_{3}", "{\\psi}_{4}", "\\vdots", "{\\psi}_{{11}}"
    ]
    assert len(namespace["psi"]) == 11  # every pass ran


@pytest.mark.parametrize(
    "source, kwargs, shown",
    [
        (STATES.replace(":\n", ":  #[passes=all]\n", 1), {}, 11),
        (STATES.replace(":\n", ":  #[passes=8]\n", 1), {}, 8),
        (STATES, {"passes": 2}, 2),
        (STATES, {"passes": "all"}, 11),
        (STATES.replace(":\n", ":  #[passes=3]\n", 1), {"passes": "all"}, 3),  # the marker wins
    ],
)
def test_the_passes_shown_can_be_changed(source, kwargs, shown):
    rows = _rows(_calc(source, {"psi": {}}, **kwargs).cell_output)[1:]
    assert len([row for row in rows if not row.startswith("\\vdots")]) == shown
    assert ("\\vdots&" in rows) == (shown < 11)


def test_a_loop_with_an_unknown_length_keeps_the_first_passes_and_the_last():
    source = "for k in iter(range(1, 8)):\n    x = x + k\n    if k == 6:\n        break\n"
    namespace = {"x": 0}
    rows = _rows(_calc(source, namespace).cell_output)
    assert rows[0].endswith(r"x&=x+k\qquadk\in\mathrm{iter}\left(\mathrm{range}\left(1,8\right)\right)") or "\\qquadk\\in" in rows[0]
    assert rows[-2:] == ["\\vdots&", "x&=15+6=21"]
    assert namespace["x"] == 21


def test_a_break_with_a_known_length_shows_the_passes_that_ran():
    source = "for k in range(10):\n    x = x + k\n    if k == 2:\n        break\n"
    rows = _rows(_calc(source, {"x": 0}).cell_output)
    assert rows[1:] == ["x&=0+0=0", "x&=0+1=1", "x&=1+2=3"]


def test_an_augmented_assignment_in_a_loop_shows_the_running_value():
    rows = _rows(_calc("for k in range(3):\n    total += k**2\n", {"total": 0}).cell_output)
    assert rows[0].endswith(r"\mathrm{total}&=\mathrm{total}+{k}^{2}\qquadk=0,\ldots,2")
    assert rows[-1] == "\\mathrm{total}&=1+{2}^{2}=5"


def test_a_loop_over_a_list_shows_the_index_values():
    namespace = {"comps": ["N2", "O2"], "y": {"N2": 0.8, "O2": 0.2}, "M": {"N2": 28, "O2": 32}, "m": {}}
    output = _squeezed(_calc("for i in comps:\n    m[i] = y[i]*M[i]\n", namespace))
    assert r"{m}_{i}&={y}_{i}\cdot{M}_{i}\qquadi\in\mathrm{comps}" in output
    assert r"{m}_{{N2}}&=0.8\cdot28=22.4" in output and r"{m}_{{O2}}&=0.2\cdot32=6.4" in output


def test_a_pair_of_indices_shows_both_values():
    namespace = {"A": {}}
    output = _squeezed(_calc("for n in range(2, 4):\n    A[n, n-1] = n\n", namespace))
    assert "{A}_{2,1}&=2" in output and "{A}_{3,2}&=3" in output
    rows = _rows(_calc("for n in range(2, 4):\n    B[n] = -1.0\n", {"B": {}}).cell_output)
    assert rows[1:] == ["{B}_{2}&=-1.0", "{B}_{3}&=-1.0"]  # not -1.0 = -1.0


def test_strings_and_ifs_in_a_loop_show_in_each_pass():
    source = "for i in comps:\n    m[i] = 2*y[i]\n    'checked'\n    if m[i] > 1:\n        big = m[i]\n"
    namespace = {"comps": ["a", "b"], "y": {"a": 1, "b": 0.25}, "m": {}}
    output = _squeezed(_calc(source, namespace))
    assert output.count("checked") == 2
    # the branch shows the pass's index values, and only in the pass it ran
    assert output.count("Since") == 1 and r"Since${m}_{a}=2>1$:" in output
    assert r"\mathrm{big}&={m}_{a}=2" in output
    assert output.index("{m}_{a}&=") < output.index("Since") < output.index("{m}_{b}&=")


def test_a_loop_runs_each_statement_once_a_pass():
    namespace = {"log": [], "n": 0}
    _calc("for k in range(12):\n    log.append(k)\n    n += 1\n", namespace)
    assert namespace["log"] == list(range(12)) and namespace["n"] == 12


def test_a_loops_else_runs_once_after_the_passes():
    source = "for i in range(2):\n    x = i\nelse:\n    'done'\n"
    output = _calc(source, {}).cell_output
    assert output.count("done") == 1 and output.index("x &=") < output.index("done")


# ------------------------------------------------------- loops inside loops

GRID = "for i in range(1, 4):\n    for j in range(1, 4):\n        A[i, j] = k*(i + j)\n"


def test_a_loop_in_a_loop_shows_its_equation_once_with_both_ranges_then_a_line_per_pass():
    namespace = {"A": {}, "k": 2}
    rows = _rows(_calc(GRID, namespace).cell_output)
    assert rows[0].endswith(
        r"{A}_{i,j}&=k\cdot\left(i+j\right)\qquadi=1,\ldots,3,\quadj=1,\ldots,3"
    )
    assert [row.removeprefix("[1ex]").split("&")[0] for row in rows[1:]] == [
        f"{{A}}_{{{i},{j}}}" for i in (1, 2, 3) for j in (1, 2, 3)
    ]
    assert rows[1] == r"[1ex]{A}_{1,1}&=2\cdot\left(1+1\right)=4"
    assert len(namespace["A"]) == 9


def test_a_loop_in_a_loop_has_a_little_space_after_each_outer_pass():
    output = _calc(GRID, {"A": {}, "k": 2}).cell_output
    assert output.count("\\\\[1ex]") == 3  # after the first line and after passes 1 and 2


def test_statements_around_a_loop_in_a_loop_show_in_their_place():
    source = "for i in comps:\n    s = 0\n    for j in comps:\n        s += x[j]*phi[i, j]\n    mu[i] = y[i]/s\n"
    namespace = {
        "comps": ["a", "b"],
        "x": {"a": 0.8, "b": 0.2},
        "phi": {("a", "a"): 1, ("a", "b"): 2, ("b", "a"): 0.5, ("b", "b"): 1},
        "y": {"a": 1, "b": 2},
        "mu": {},
    }
    rows = _rows(_calc(source, namespace).cell_output)
    # each equation once, each loop's values after its first line
    assert rows[0].endswith(r"s&=0\qquadi\in\mathrm{comps}")
    assert rows[1] == r"s&=s+{x}_{j}\cdot{\phi}_{i,j}\qquadj\in\mathrm{comps}"
    assert rows[2] == r"{\mu}_{i}&=\frac{{y}_{i}}{s}"
    assert rows[3:7] == [
        "[1ex]s&=0", "s&=0+0.8\\cdot1=0.8", "s&=0.8+0.2\\cdot2=1.2", r"{\mu}_{a}&=\frac{1}{1.2}=0.83333"
    ]
    assert namespace["mu"]["b"] == pytest.approx(2 / 0.6)


def test_each_loop_in_a_loop_is_shortened_on_its_own():
    source = "for i in range(1, 9):\n    for j in range(1, 9):\n        A[i, j] = i*j\n"
    rows = _rows(_calc(source, {"A": {}}).cell_output)[1:]
    lhs = [row.removeprefix("[1ex]").split("&")[0] for row in rows]
    shown = [(i, j) for i in (1, 2, 3, 4, 8) for j in (1, 2, 3, 4, 8)]
    assert [x for x in lhs if x != "\\vdots"] == [f"{{A}}_{{{i},{j}}}" for i, j in shown]
    assert lhs.count("\\vdots") == 5 + 1  # one in each outer pass shown, one between them


@pytest.mark.parametrize(
    "marker, inner",
    [
        ("  #[passes=2]", [1, 8]),  # on the inner loop's line: that loop's
        ("  #[passes=all]", list(range(1, 9))),
    ],
)
def test_passes_on_an_inner_loops_line_applies_to_that_loop(marker, inner):
    source = f"for i in range(1, 9):\n    for j in range(1, 9):{marker}\n        A[i, j] = i*j\n"
    rows = _rows(_calc(source, {"A": {}}).cell_output)[1:]
    lhs = [row.removeprefix("[1ex]").split("&")[0] for row in rows]
    outer = [1, 2, 3, 4, 8]  # the outer loop keeps the default
    assert [x for x in lhs if x != "\\vdots"] == [f"{{A}}_{{{i},{j}}}" for i in outer for j in inner]


def test_passes_on_the_outer_loop_or_the_cell_applies_to_every_loop_in_it():
    for source, kwargs in [
        ("for i in range(1, 9):  #[passes=2]\n    for j in range(1, 9):\n        A[i, j] = i*j\n", {}),
        ("for i in range(1, 9):\n    for j in range(1, 9):\n        A[i, j] = i*j\n", {"passes": 2}),
    ]:
        rows = _rows(_calc(source, {"A": {}}, **kwargs).cell_output)[1:]
        lhs = [row.removeprefix("[1ex]").split("&")[0] for row in rows if "vdots" not in row]
        assert lhs == [f"{{A}}_{{{i},{j}}}" for i in (1, 8) for j in (1, 8)]


def test_a_marker_on_its_own_line_above_an_inner_loop_applies_to_it():
    source = "for i in range(2):\n    #[passes=1]\n    for j in range(4):\n        x = i + j\n"
    rows = _rows(_calc(source, {}).cell_output)[1:]
    assert rows == ["[1ex]\\vdots&", "x&=0+3=3", "[1ex]\\vdots&", "x&=1+3=4"]


def test_a_hidden_inner_loop_runs_without_showing():
    source = "for i in range(3):\n    for j in range(3):  #[hide]\n        A[i, j] = i*j\n    B[i] = i\n"
    namespace = {"A": {}, "B": {}}
    output = _calc(source, namespace).cell_output
    assert len(namespace["A"]) == 9 and "{A}" not in output and "{B}_{ 2 }" in output


def test_a_marker_that_cant_apply_to_an_inner_loop_is_reported(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule"):
        _calc("for i in range(2):\n    for j in range(2):  #[box eq:x]\n        x = j\n", {})
    assert "line 3: `box`, `emph` and `show=` apply only to a calculation" in caplog.text
    assert "line 3: a label (`eq:...`) applies only to a calculation" in caplog.text


def test_a_rubric_marker_on_an_inner_loop_makes_an_item_of_the_whole_statement():
    from kilojoule import _markers

    for source in [
        "for i in range(2):\n    for j in range(2):  #[3 passes=1] Grid\n        x = i + j\n",
        "for i in range(2):\n    #[3 passes=1] Grid\n    for j in range(2):\n        x = i + j\n",
    ]:
        calc = _calc(source, {})
        (run,) = _markers.SESSION_RUNS[_markers.cell_hash(calc.cell_string)]
        (item,) = run["items"]
        assert item["label"] == "Grid" and item["points"] == 3
        (step,) = item["steps"]
        assert step["math"].startswith("x &= i + j")
        # the marker's options apply to the inner loop
        assert step["math"].count("x &= 0  +  1") == 1 and "x &= 0  +  0" not in step["math"]


def test_a_break_in_an_inner_loop_ends_only_that_loop():
    source = "for i in range(3):\n    for j in range(5):\n        x = i + j\n        if j == 1:\n            break\n"
    rows = _rows(_calc(source, {}).cell_output)[1:]
    assert [row.removeprefix("[1ex]") for row in rows] == [
        "x&=0+0=0", "x&=0+1=1", "x&=1+0=1", "x&=1+1=2", "x&=2+0=2", "x&=2+1=3"
    ]


def test_an_error_in_an_inner_loop_names_both_passes(monkeypatch):
    shown = []
    monkeypatch.setattr(display, "display", lambda obj, **kw: shown.append(obj.data))
    with pytest.raises(ZeroDivisionError) as raised:
        _calc("for i in range(2):\n    for j in range(3):\n        r = 1/v[i][j]\n", {"v": [[1, 2, 4], [1, 0, 2]]})
    notes = "\n".join(raised.value.__notes__)
    assert "in the pass where i = 1, j = 1" in notes and "4\tr = 1/v[i][j]" in notes
    (output,) = shown
    rows = [row.removeprefix("[1ex]") for row in _rows(output)]
    assert rows[-2:] == ["r&=\\frac{1}{1}=1.0", "r&=\\frac{1}{0}=??"]


def test_three_loops_deep_show_all_three_indices():
    source = "for i in range(2):\n    for j in range(2):\n        for k in range(2):\n            t[i, j, k] = i + j + k\n"
    output = _calc(source, {"t": {}}).cell_output
    rows = _rows(output)
    assert rows[0].endswith(r"\qquadi=0,\ldots,1,\quadj=0,\ldots,1,\quadk=0,\ldots,1")
    assert "{t}_{1,0,1}&=1+0+1=2" in [row.removeprefix("[1ex]").removeprefix("[2ex]") for row in rows]
    # more space between the outer passes than the middle loop's
    assert output.count("\\\\[2ex]") == 2 and output.count("\\\\[1ex]") == 2


def test_a_while_loop_in_a_for_loop_shows_its_last_pass_in_each():
    source = "for i in range(2):\n    n = 0\n    while n < i + 2:\n        n += 1\n"
    rows = [row.removeprefix("[1ex]") for row in _rows(_calc(source, {}).cell_output)]
    assert rows[:2] == [rows[0], "n&=n+1"] and rows[0].endswith(r"n&=0\qquadi=0,\ldots,1")
    assert rows[2:] == [
        "n&=0", "\\vdots&", r"n&=1+1=2\qquad\text{after2passes}",
        "n&=0", "\\vdots&", r"n&=2+1=3\qquad\text{after3passes}",
    ]


def test_a_loop_in_an_if_in_a_loop_is_shown_in_its_place_in_the_pass():
    source = "for i in range(3):\n    if i > 0:\n        for j in range(2):\n            A[i, j] = i*j\n"
    output = _squeezed(_calc(source, {"A": {}}))
    assert output.count("Since") == 2 and output.count("\\begin{align}") == 2
    # its first line has the outer pass's index value
    assert r"{A}_{1,j}&=i\cdotj\qquadj=0,\ldots,1" in output and "{A}_{2,1}&=2\\cdot1=2" in output


def test_an_equation_in_a_loop_in_a_loop_goes_on_the_first_lines():
    source = "for i in range(2):\n    for j in range(2):\n        #= y = i + j\n        x = i + j\n"
    rows = _rows(_calc(source, {}).cell_output)
    assert rows[0].endswith(r"y&=i+j\qquadi=0,\ldots,1,\quadj=0,\ldots,1") and rows[1] == "x&=i+j"


def test_a_loop_that_shows_nothing_adds_nothing():
    assert _calc("for k in range(3):\n    log.append(k)\n", {"log": []}).cell_output == ""
    assert _calc("for k in []:\n    x = k\n", {}).cell_output == ""


def test_a_loop_inside_an_if_shows_after_its_since_line():
    output = _squeezed(_calc("if a > 0:\n    for k in range(2):\n        x = k + a\n", {"a": 1}))
    assert output.startswith("Since$a=1>0$:") and "x&=0+1=1" in output


def test_a_hidden_loop_runs_without_showing():
    namespace = {}
    calc = _calc("for k in range(3):  #[hide]\n    x = k\n", namespace)
    assert namespace["x"] == 2 and calc.cell_output == ""


def test_passes_on_a_statement_that_isnt_a_loop_is_reported(caplog):
    _calc("x = 1  #[passes=3]\n", {})
    assert "`passes=` applies only to a loop (`for` or `while`)" in caplog.text


def test_an_error_in_a_loop_names_the_pass_and_shows_the_lines_so_far(monkeypatch):
    shown = []
    monkeypatch.setattr(display, "display", lambda obj, **kw: shown.append(obj.data))
    with pytest.raises(ZeroDivisionError) as raised:
        _calc("for k in range(3):\n    r = 1/v[k]\n", {"v": [1, 0, 2]})
    notes = "\n".join(raised.value.__notes__)
    assert "in the pass where k = 1" in notes and "3\tr = 1/v[k]" in notes
    (output,) = shown
    rows = _rows(output)
    assert rows[1:] == ["r&=\\frac{1}{1}=1.0", "r&=\\frac{1}{0}=??"]


NEWTON = "while abs(dx) > 1e-6:\n    dx = (x**2 - 2)/(2*x)\n    x -= dx\n"


def test_a_while_loop_shows_its_equations_then_the_last_pass_and_the_count():
    namespace = {"x": 1.0, "dx": 1.0}
    rows = _rows(_calc(NEWTON, namespace).cell_output)
    assert rows[0].endswith(r"\mathrm{dx}&=\frac{{x}^{2}-2}{2\cdotx}")
    assert rows[1] == r"x&=x-\mathrm{dx}"
    assert rows[2].startswith("[1ex]\\vdots&")  # the passes before the last
    assert rows[-1].endswith(r"=1.4142\qquad\text{after5passes}")
    assert abs(namespace["x"] - 2**0.5) < 1e-12 and "__kilojoule_showcalc__" not in namespace


@pytest.mark.parametrize(
    "source, kwargs, shown",
    [
        (NEWTON, {}, 1),
        (NEWTON.replace(":\n", ":  #[passes=3]\n", 1), {}, 3),
        (NEWTON, {"passes": 2}, 2),
        (NEWTON, {"passes": "all"}, 5),
    ],
)
def test_the_passes_of_a_while_loop_shown_can_be_changed(source, kwargs, shown):
    rows = _rows(_calc(source, {"x": 1.0, "dx": 1.0}, **kwargs).cell_output)
    assert sum(row.startswith(("x&=1", "[1ex]x&=1")) for row in rows) == shown
    assert any("\\vdots" in row for row in rows) == (shown < 5)


def test_a_while_loop_ended_by_break_counts_its_passes():
    source = "while n < 10:\n    n += 1\n    if n == 2:\n        break\nelse:\n    'never'\n"
    namespace = {"n": 0}
    output = _calc(source, namespace).cell_output
    assert namespace["n"] == 2 and "never" not in output
    assert _rows(output)[-1] == r"n&=1+1=2\qquad\text{after2passes}"


def test_a_while_loop_that_never_runs_shows_nothing_but_its_else():
    output = _calc("while n < 3:\n    n += 1\nelse:\n    'done'\n", {"n": 5}).cell_output
    assert output.strip() == "done"


def test_an_error_in_a_while_loop_names_the_pass(monkeypatch):
    shown = []
    monkeypatch.setattr(display, "display", lambda obj, **kw: shown.append(obj.data))
    with pytest.raises(ZeroDivisionError) as raised:
        _calc("while True:\n    r = 1/n\n    n -= 1\n", {"n": 3})
    assert "in pass 4" in raised.value.__notes__
    (output,) = shown
    assert _rows(output)[-2:] == ["\\vdots&", r"r&=\frac{1}{0}=??"]  # no count: it didn't finish


@pytest.mark.parametrize("flag, passes", [("", None), ("--passes 8", 8), ("--passes all", "all")])
def test_the_passes_flag(flag, passes):
    from IPython.core.magic_arguments import parse_argstring

    from kilojoule.magics import KilojouleMagics

    assert parse_argstring(KilojouleMagics.kilojoule, flag).passes == passes


def test_a_passes_flag_that_isnt_a_number_is_refused():
    from IPython.core.error import UsageError
    from IPython.core.magic_arguments import parse_argstring

    from kilojoule.magics import KilojouleMagics

    with pytest.raises(UsageError):
        parse_argstring(KilojouleMagics.kilojoule, "--passes 0")


# ------------------------------------------------------- display behavior


def test_line_magic_with_one_statement_works():
    """`%kilojoule x = 1` passes the code without a trailing newline"""
    namespace = {}
    calc = Calculations(namespace=namespace, input_string="x = 1", execute=True)
    assert namespace["x"] == 1
    assert "x &=" in calc.cell_output


def test_two_statements_on_one_line_work():
    namespace = {}
    calc = _calc("a = 1; b = 2\n", namespace)
    assert namespace["a"] == 1 and namespace["b"] == 2
    assert calc.cell_output.count("\\begin{align}") == 2


def test_strings_and_equations_are_separate_markdown_blocks():
    """Outputs are joined by an empty line, so two strings don't run together
    into one paragraph"""
    calc = _calc('"First"\n"Second"\nx = 1\n"Third"\n', {}, comments=False)
    assert calc.cell_output.startswith("First\n\nSecond\n\n\\begin{align}")
    assert calc.cell_output.endswith("\\end{align}\n\nThird\n\n")


def test_a_heading_after_a_state_table_is_still_a_heading():
    """A state table is HTML, which Markdown continues until a blank line, so
    there has to be one before the heading"""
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
    """Such as `T.ito('K')` and `store_solutions()`: no line saying None"""
    calc = _calc("f()\nx = 1\n", {"f": lambda: None})
    assert "None" not in calc.cell_output


def test_comments_after_the_last_statement_are_shown_once():
    """The first line after the last statement isn't also taken for the rest
    of the statement's own line"""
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
    assert "3\ty = x/0" in notes  # cell line 3: the %%kilojoule line is line 1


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
    from kilojoule._setup import PRESETS

    fluids = PRESETS["fluids"].settings["display.latex_post_rules"]
    for table in (display.pre_latex_substitutions, display.post_latex_substitutions, fluids):
        for pattern in table:
            re.compile(pattern)


def test_a_bad_substitution_pattern_is_reported_once(monkeypatch, caplog):
    monkeypatch.setitem(display.post_latex_substitutions, "(?<!a|bc)x", "y")
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        display.name_to_latex("x_1")
        display.name_to_latex("x_2")
    messages = [r.getMessage() for r in caplog.records if "(?<!a|bc)x" in r.getMessage()]
    assert len(messages) == 1


# ------------------------------------------------------- conversion factors


def _factor_namespace():
    import numpy as np
    from kilojoule.organization import Column

    return {
        "np": np,
        "Quantity": Quantity,
        "h": Column("h", units="kJ/kg"),
        "v": Quantity(0.001, "m^3/kg"),
        "m": Quantity(2, "kg"),
        "p_1": Quantity(100, "kPa"),
        "p_2": Quantity(5, "MPa"),
        "dh": Quantity(250, "kJ/kg"),
        "Vel": Quantity(30, "m/s"),
        "rho": Quantity(1000, "kg/m^3"),
        "g": Quantity(9.81, "m/s^2"),
        "z": Quantity(10, "m"),
        "P": Quantity(500, "W"),
        "t": Quantity(2, "hr"),
        "T_1": Quantity(300, "K"),
        "dT": Quantity(10, "delta_degC"),
    }


def _factored(source, namespace=None):
    """The substituted line of an assignment's equation"""
    output = _calc(source + "\n", namespace or _factor_namespace()).cell_output
    lines = [line for line in output.splitlines() if line.strip().startswith("&=")]
    return lines[0] if len(lines) > 1 else output


def _unit(text):
    return f"\\mathrm{{{text}}}"


@pytest.mark.parametrize(
    "from_units, to_units, top, bottom, to_text, from_text",
    [
        # cancelled: kg on both sides
        ("MPa*m^3/kg", "kJ/kg", 1000, 1, "kJ", "MPa*m^3"),
        ("kPa*m^3", "kJ", 1, 1, "kJ", "kPa*m^3"),
        # the side with the simpler number, at least 1
        ("m^2/s^2", "kJ/kg", 1, 1000, "kJ/kg", "m^2/s^2"),
        ("W*hr", "kJ", 3.6, 1, "kJ", "W*hr"),
        ("m", "ft", 1, 0.3048, "ft", "m"),
        ("kJ/s", "kW", 1, 1, "kW", "kJ/s"),
        # a side with nothing above its line: moved to the other side
        ("1/min", "1/s", 1, 60, "min", "s"),
        ("kPa*m^3/kJ", "", 1, 1, "kJ", "kPa*m^3"),
        ("mm^2/m^2", "", 1, 1e6, "m^2", "mm^2"),
        # units below a line on one side only: moved across (ideal gas),
        # unless the other side is already per them (a rename)
        ("kJ/(kg*kPa)", "m^3/kg", 1, 1, "kPa*m^3", "kJ"),
        ("m^3", "kJ/kPa", 1, 1, "kJ", "kPa*m^3"),
        ("N/m^2", "kPa", 1, 1000, "kPa", "N/m^2"),
        ("kg*m/s^2", "N", 1, 1, "N", "kg*m/s^2"),
        ("kW", "kJ/s", 1, 1, "kJ/s", "kW"),
        # substance labels don't change the number; Δ°C is a kelvin
        ("kJ/kg_air", "J/kg", 1000, 1, "J", "kJ"),
        ("1/(delta_degC*mm)", "1/(K*m)", 1000, 1, "mm", "m"),
        # through the molar mass: the labels stay
        ("kmol_water", "kg_water", 18.01528, 1, "kg_water", "kmol_water"),
    ],
)
def test_a_conversion_factor_equals_one_with_shared_units_cancelled(from_units, to_units, top, bottom, to_text, from_text):
    from kilojoule._showcalc.conversions import conversion

    factor = conversion(Quantity(1, from_units)._units, Quantity(1, to_units)._units)
    assert factor.top == pytest.approx(top) and factor.bottom == pytest.approx(bottom)
    assert factor.to_units == Quantity(1, to_text)._units
    assert factor.from_units == Quantity(1, from_text)._units


@pytest.mark.parametrize(
    "from_units, to_units",
    [
        ("kJ/kg", "kJ/kg"),
        ("delta_degC", "K"),  # the same size
        ("kJ/kg/delta_degC", "kJ/kg/K"),
        ("degC", "K"),  # an offset unit isn't multiplied
        ("kPa", "kJ"),  # doesn't convert
        ("kg", "kg_water"),  # a label
        ("kJ/kg_air", "kJ/kg"),
    ],
)
def test_no_conversion_factor_where_there_is_nothing_to_show(from_units, to_units):
    from kilojoule._showcalc.conversions import conversion

    assert conversion(Quantity(1, from_units)._units, Quantity(1, to_units)._units) is None


def test_a_conversion_constant_is_written_exactly():
    from kilojoule._showcalc.conversions import conversion

    factor = conversion(Quantity(1, "atm")._units, Quantity(1, "kPa")._units)
    assert factor.latex(significant_figures=3).startswith("\\left( \\frac{ 101.325\\ ")


@pytest.mark.parametrize(
    "from_units, to_units, first, then",
    [
        # a ratio unit gets a factor of its own: (1 kW·min / 60 kJ) (100 % / 1)
        ("kJ/(percent*kW)", "min", (1, "kW*min", 60, "kJ"), (100, "percent", 1, "")),
        ("percent*kW*min", "kJ", (60, "kJ", 1, "kW*min"), (1, "", 100, "percent")),
        ("ppm*kg", "g", (1000, "g", 1, "kg"), (1, "", 1e6, "ppm")),
        # alone, or the same on both sides, it's one factor
        ("percent*kJ", "kJ", (1, "", 100, "percent"), None),
        ("percent*kW", "percent*W", (1000, "W", 1, "kW"), None),
    ],
)
def test_a_ratio_unit_gets_a_factor_of_its_own(from_units, to_units, first, then):
    from kilojoule._showcalc.conversions import conversion

    factor = conversion(Quantity(1, from_units)._units, Quantity(1, to_units)._units)
    assert factor.scale == pytest.approx(Quantity(1, from_units).to(to_units).magnitude)
    for got, (top, to_text, bottom, from_text) in [(factor, first), (factor.then, then or (None,) * 4)]:
        if top is None:
            assert got is None
            continue
        assert got.top == pytest.approx(top) and got.bottom == pytest.approx(bottom)
        assert got.to_units == Quantity(1, to_text)._units and got.from_units == Quantity(1, from_text)._units


def test_a_ratio_units_factor_is_shown_after_the_rest():
    namespace = {"Quantity": Quantity, "Q": Quantity(668.8, "kJ"), "eta": Quantity(40, "percent"),
                 "Wdot": Quantity(1.8, "kW")}
    line = _factored("t = (Q/(eta*Wdot)).to('min')", namespace)
    assert line.rstrip("\\ ").endswith(
        f"\\left( \\frac{{ 1\\ {_unit('kW')} \\cdot {_unit('min')} }}{{ 60\\ {_unit('kJ')} }} \\right) "
        f"\\left( \\frac{{ 100\\ {_unit(r'\%')} }}{{ 1 }} \\right)")


def test_a_factors_units_are_written_inline():
    from kilojoule._showcalc.conversions import units_latex

    assert units_latex(Quantity(1, "kg/(m*s^2)")._units) == (
        "\\mathrm{kg}/\\left(\\mathrm{m} \\cdot \\mathrm{s}^{2}\\right)")
    assert units_latex(Quantity(1, "kJ/kg")._units) == "\\mathrm{kJ}/\\mathrm{kg}"
    assert units_latex(Quantity(1, "1/s")._units) == "\\mathrm{s}^{-1}"


def test_a_conversion_that_ends_the_right_side_is_shown_as_a_factor():
    line = _factored("E = (P*t).to('kJ')")
    assert line.rstrip("\\ ").endswith(
        f"\\left( \\frac{{ 3.6\\ {_unit('kJ')} }}{{ 1\\ {_unit('h')} \\cdot {_unit('W')} }} \\right)")


def test_a_sum_adds_in_the_units_that_make_the_last_factor_simplest():
    """v*(p_2 - p_1) in kJ/kg adds in kPa, since a kPa·m³ is a kJ"""
    line = _factored("w = (v*(p_2 - p_1)).to('kJ/kg')")
    assert f"5\\ {_unit('MPa')} \\cdot \\left( \\frac{{ 1000\\ {_unit('kPa')} }}{{ 1\\ {_unit('MPa')} }} \\right)" in line
    assert f"\\frac{{ 1\\ {_unit('kJ')} }}{{ 1\\ {_unit('kPa')} \\cdot \\mathrm{{m}}^{{3}} }}" in line


def test_a_sum_not_converted_after_adds_in_its_own_units():
    """m*v*(p_2 - p_1) stays in MPa·m³, so it adds in MPa (as pint does)
    and needs no factor at the end"""
    line = _factored("W = m*v*(p_2 - p_1)")
    assert f"100\\ {_unit('kPa')} \\cdot \\left( \\frac{{ 1\\ {_unit('MPa')} }}{{ 1000\\ {_unit('kPa')} }} \\right)" in line
    assert line.count("\\frac{ 1") == 1


def test_a_term_of_a_sum_in_other_units_gets_a_factor():
    line = _factored("h_2 = dh + Vel**2/2")
    assert line.rstrip("\\ ").endswith(
        f"\\left( \\frac{{ 1\\ {_unit('kJ')}/{_unit('kg')} }}{{ 1000\\ \\mathrm{{m}}^{{2}}/\\mathrm{{s}}^{{2}} }} \\right)")
    line = _factored("p_3 = p_1 + rho*g*z")
    assert f"\\frac{{ 1\\ {_unit('kPa')} }}{{ 1000\\ {_unit('kg')}/" in line


def test_a_table_columns_units_are_shown_as_a_factor():
    namespace = _factor_namespace()
    line = _factored("h[2] = v*(p_2 - p_1)", namespace)
    assert f"\\frac{{ 1\\ {_unit('kJ')} }}{{ 1\\ {_unit('kPa')} \\cdot \\mathrm{{m}}^{{3}} }}" in line
    assert namespace["h"][2].units == ureg.Unit("kJ/kg")


def test_a_conversion_inside_an_expression_shows_the_value_before_it():
    line = _factored("y = p_2.to('kPa') - p_1")
    assert f"5\\ {_unit('MPa')} \\cdot \\left( \\frac{{ 1000\\ {_unit('kPa')} }}" in line


def test_the_factor_of_a_square_root_goes_under_it():
    line = _factored("Vel_2 = np.sqrt(2*dh).to('m/s')")
    assert line.strip().startswith("&= \\sqrt{")
    assert line.rstrip("\\ ").endswith("\\right)}")


def test_a_ratio_that_has_to_be_a_number_converts_its_numerator():
    line = _factored("r = np.log(p_2/p_1)")
    assert f"\\frac{{ 5\\ {_unit('MPa')} \\cdot \\left( \\frac{{ 1000\\ {_unit('kPa')} }}{{ 1\\ {_unit('MPa')} }} \\right) }}{{ 100\\ {_unit('kPa')} }}" in line


def test_temperatures_get_no_factor():
    line = _factored("T_3 = T_1 + dT")
    assert "\\frac" not in line


def test_a_line_without_conversions_is_unchanged():
    line = _factored("Wdot = m*dh")
    assert "\\frac{ 1" not in line and "left( \\frac" not in line


def test_the_sides_of_a_check_show_their_conversions():
    output = _calc("dh == dh + Vel**2/2\n", _factor_namespace()).cell_output
    assert f"\\left( \\frac{{ 1\\ {_unit('kJ')}/{_unit('kg')} }}" in output


_KE_FACTOR = f"\\left( \\frac{{ 1\\ {_unit('kJ')}/{_unit('kg')} }}{{ 1000\\ {_unit('m')}^{{2}}/{_unit('s')}^{{2}} }} \\right)"


def test_an_equation_line_shows_its_conversions():
    output = _calc("#= h_2 = dh + Vel**2/2  #[show=sN]\n", _factor_namespace()).cell_output
    assert _KE_FACTOR in output


def test_an_equation_side_with_a_symbol_converts_toward_its_known_terms():
    # h_e has no value and no units: the sum is shown in dh's units
    output = _calc("#= q = h_e - dh + Vel**2/2  #[show=sN]\n", _factor_namespace()).cell_output
    assert _KE_FACTOR in output


def test_a_sum_that_fails_with_its_units_known_has_no_factors():
    # per kg of two substances don't add: no units to convert toward
    namespace = {**_factor_namespace(), "h_a": Quantity(300, "kJ/kg_air"), "h_v": Quantity(2.5e6, "J/kg_water")}
    output = _calc("#= q = h_a + h_v  #[show=sN]\n", namespace).cell_output
    assert "left( \\frac" not in output


def test_an_equation_line_takes_the_factors_marker_and_setting(monkeypatch):
    marked = _calc("#= h_2 = dh + Vel**2/2  #[show=sn, factors=off]\n", _factor_namespace()).cell_output
    assert "left( \\frac" not in marked
    equation = display.Equation("h_2 = dh + Vel**2/2", show="sn", hide=True, namespace=_factor_namespace())
    assert "left( \\frac" not in " ".join(equation.rows())
    equation = display.Equation("h_2 = dh + Vel**2/2", show="sN", hide=True, namespace=_factor_namespace())
    assert _KE_FACTOR in " ".join(equation.rows())
    monkeypatch.setattr(display, "show_letters", "Snr")
    equation = display.Equation("h_2 = dh + Vel**2/2", hide=True, namespace=_factor_namespace())
    assert "left( \\frac" not in " ".join(equation.rows("sn"))
    marked = _calc("#= h_2 = dh + Vel**2/2  #[show=sn, factors=on]\n", _factor_namespace()).cell_output
    assert _KE_FACTOR in marked


def test_a_line_with_an_unknown_shows_its_conversions():
    # the unknown h_x keeps its symbol; the known term and the product convert
    output = _calc("q_x = h_x + Vel**2/2  #[show=sNr]\n", _factor_namespace()).cell_output
    assert _KE_FACTOR in output
    output = _calc("w_x = v*(p_2 - p_x)  #[show=sNr]\n", _factor_namespace()).cell_output
    # p_x is in kPa by its name, shown in the sum's MPa
    assert f"\\left( \\frac{{ 1\\ {_unit('MPa')} }}{{ 1000\\ {_unit('kPa')} }} \\right)" in output


def test_a_line_with_an_unknown_shows_factors_only_with_its_substituted_form():
    output = _calc("q_x = h_x + Vel**2/2\n", _factor_namespace()).cell_output
    assert "left( \\frac" not in output


def test_a_check_with_an_unknown_shows_its_conversions():
    output = _calc("dh == h_x + Vel**2/2  #[show=sN]\n", _factor_namespace()).cell_output
    assert _KE_FACTOR in output


def test_factors_off_by_marker_or_setting(monkeypatch):
    marked = _calc("w = (v*(p_2 - p_1)).to('kJ/kg')  #[factors=off]\n", _factor_namespace()).cell_output
    assert "left( \\frac" not in marked
    monkeypatch.setattr(display, "show_letters", "Snr")
    assert "left( \\frac" not in _factored("w = (v*(p_2 - p_1)).to('kJ/kg')")
    marked = _calc("w = (v*(p_2 - p_1)).to('kJ/kg')  #[factors=on]\n", _factor_namespace()).cell_output
    assert "left( \\frac" in marked


def test_the_show_settings_n_sets_whether_conversions_are_factors():
    import kilojoule

    try:
        kilojoule.params["display.show"] = "Snr"
        assert display.shows_factors() is False
    finally:
        kilojoule.params.reset()
    assert display.shows_factors() is True


def test_factors_marker_option_is_parsed():
    from kilojoule._markers import parse_marker, marker_problem

    assert parse_marker("[factors=off]").factors is False
    assert parse_marker("[3 factors=on]").factors is True
    assert "on or off" in marker_problem("[factors=maybe]")


@pytest.mark.parametrize("call, shown, value", [
    ("adder(1)(k)", r"\mathrm{ adder }\left( 1 \right)\left( k \right)", 4),
    ("adder(1.5)(k)", r"\mathrm{ adder }\left( 1.5 \right)\left( k \right)", 4.5),
    ("functions[0](k)", r"\mathtt{functions[0]}\left( k \right)", 6),
    ("table['f_x'](k)", r"\mathtt{table['f\_x']}\left( k \right)", 9),
    ("(lambda t: t + 1)(k)", r"\mathtt{(lambda\ t:\ t\ +\ 1)}\left( k \right)", 4),
    ("total(a=k, **others)", r"\mathrm{ total }\left( \mathrm{ a } = k, \mathtt{**others} \right)", 10),
    ("total(**others)", r"\mathrm{ total }\left( \mathtt{**others} \right)", 7),
])
def test_a_call_of_something_other_than_a_name(call, shown, value):
    """What another call gives, an element of a list or a dict, a lambda;
    and a call that unpacks a dict of arguments"""
    namespace = dict(adder=lambda a: lambda b: a + b, functions=[lambda x: 2*x], table={"f_x": lambda x: 3*x}, k=3,
                     total=lambda **given: sum(given.values()), others={"b": 5, "c": 2})
    output = _calc(f"x = {call}\n", namespace).cell_output
    assert shown in output and namespace["x"] == value
    # inside another calculation, where its code names it
    assert shown in _calc(f"y = 2*{call}\n", namespace).cell_output
