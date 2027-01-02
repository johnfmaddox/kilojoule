"""Tests for text with live values: template strings
(t"...") in %%kilojoule, and ``Text(t"...")`` from any cell."""

import pytest

from kilojoule._showcalc import labels, text, unknowns
from kilojoule.display import Calculations, Text
from kilojoule import _markers, params
from kilojoule.units import Quantity

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits")

UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu "


@pytest.fixture(autouse=True)
def _fresh():
    unknowns.reset()
    labels.reset()
    yield
    unknowns.reset()
    labels.reset()


def _namespace(**extra):
    namespace = {
        "Quantity": Quantity,
        "Text": Text,
        "T": {2: Quantity(549.123, "K")},
        "T_max": Quantity(600, "K"),
        "p": Quantity(101325, "Pa"),
        "fluid": "R-134a",
    }
    namespace.update(extra)
    return namespace


def _calc(source, namespace=None, **kwargs):
    namespace = _namespace() if namespace is None else namespace
    return Calculations(namespace=namespace, input_string=source, **kwargs).cell_output


def test_a_value_is_shown_as_a_result_is():
    output = _calc('t"The limit is {T_max}."\n')
    assert output.strip() == r"The limit is $600\ \mathrm{K}$."


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_x_equals_shows_the_symbol_and_the_value():
    output = _calc('t"The exit temperature {T[2]=} is fine."\n')
    assert r"${T}_{ 2 } = 549.123\ \mathrm{K}$" in output and "T[2]=" not in output


def test_text_ending_with_the_expression_and_equals_reads_the_same():
    assert r"$p = " in _calc('t"p = {p}"\n') and "p = $" not in _calc('t"p = {p}"\n')


@pytest.mark.parametrize(
    "spec, expected",
    [(".3 kPa", r"1.01\times 10^{2}\ \mathrm{kPa}"), ("kPa", r"101.33\ \mathrm{kPa}"), (".2", r"1\times 10^{5}\ \mathrm{Pa}")],
)
def test_a_format_spec_gives_figures_and_units(spec, expected):
    assert f"${expected}$" in _calc(f't"{{p:{spec}}}"\n')


def test_an_uncertainty_is_no_finer_than_the_figures_asked_for():
    def shown(spec):
        with params.context(styles={"uncertainty": None}):
            return _calc(f't"{{t{spec}}}"\n', _namespace(t=Quantity(3.714, "min", uncertainty=0.213)))

    assert r"3.71 \pm 0.21" in shown("") and r"3.71 \pm 0.21" in shown(":.3") and r"3.714 \pm 0.21" in shown(":.4")
    assert r"3.7 \pm 0.2\right" in shown(":.2")
    assert r"\pm" not in shown(":.1") and r"$4\times 10^{0}\ \mathrm{min}$" in shown(":.1")  # 0.2 is nothing beside a 4


def test_a_format_spec_kilojoule_cant_read_is_an_error():
    with pytest.raises(ValueError, match="no units"):
        _calc('t"{n:kPa}"\n', _namespace(n=3))
    with pytest.raises(Exception):
        _calc('t"{p:furlongs}"\n')


def test_text_values_go_in_as_text():
    output = _calc('t"Fluid {fluid}, {fluid!r}, {fluid=}"\n')
    assert "Fluid R-134a, 'R-134a', $\\mathrm{fluid}$ = R-134a" in output


def test_a_temperature_is_shown_in_its_display_unit():
    namespace = _namespace(T_c=Quantity(300, "K").to("degC"))
    assert r"\circ}C" in _calc('t"{T_c}"\n', namespace)


def test_an_undefined_name_is_a_highlighted_unknown():
    output = _calc('t"Work: {w_out}."\n')
    assert "Work: $" + UNKNOWN in output and "isn't defined; used on line 2" in output


def test_strict_mode_raises_for_an_undefined_name():
    with pytest.raises(NameError):
        _calc('t"{w}"\n', strict=True)


def test_a_multi_line_template_is_indented_like_a_docstring():
    output = _calc('t"""\n    First {T_max}.\n    Second.\n    """\n')
    assert output.strip() == "First $600\\ \\mathrm{K}$.\nSecond."


def test_a_reference_shows_the_labels_number():
    output = _calc('x = 1  #[eq:x]\nrt"See \\eqref{{eq:x}}."\n')
    assert "See <!--kilojoule-eqref{eq:x}-->(1)<!--/kilojoule-eqref-->." in output


def test_a_template_labels_each_pass_of_a_loop():
    output = _calc('for c in ["N2", "O2"]:\n    t"Gas {c}:"\n    y = 1\n')
    assert "Gas N2:" in output and "Gas O2:" in output


def test_a_marked_template_is_a_rubric_item():
    _calc('t"The limit is {T_max}."   #[2] the limit\n')
    (item,) = list(_markers.SESSION_RUNS.values())[-1][0]["items"]
    assert item["text"] == r"The limit is $600\ \mathrm{K}$."


def test_a_template_held_in_a_name_is_rendered_too():
    output = _calc('msg = t"Limit {T_max}"\nmsg\n')
    assert r"Limit $600\ \mathrm{K}$" in output


# ------------------------------------------------------------- Text(...)


def test_text_renders_from_any_cell(capsys):
    shown = Text(t"Limit {600}", namespace={})
    assert capsys.readouterr().out.strip() == "Limit $600$"
    assert str(shown) == "Limit $600$"


def test_text_reads_symbols_where_its_created(capsys):
    T_1 = Quantity(300, "K")
    shown = Text(t"{T_1=}", hide=True)
    assert shown.markdown == r"$T_{1} = 300\ \mathrm{K}$" and capsys.readouterr().out == ""


def test_text_in_showcalc_is_part_of_the_output_once():
    output = _calc('Text(t"Limit {T_max}")\n')
    assert output.count("Limit") == 1


def test_text_takes_plain_markdown(capsys):
    assert Text("**bold**", namespace={}).markdown == "**bold**"


def test_render_takes_only_a_template():
    with pytest.raises(TypeError):
        text.render("plain", {})


def test_text_is_exported():
    import kilojoule

    assert kilojoule.Text is Text and "Text" not in kilojoule.__all__  # kj.Text


def test_the_class_examples_are_written_with_kj_as_a_notebook_writes_them():
    # the usual first lines define neither name by itself: kj.Equation, kj.Text
    import re

    from kilojoule.display import Equation

    for made in (Equation, Text):
        calls = re.findall(rf"(\S*){made.__name__}\(", made.__doc__)
        assert calls and all(before.endswith("kj.") for before in calls), calls
