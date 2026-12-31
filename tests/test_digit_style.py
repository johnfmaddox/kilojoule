"""Tests for how a value's uncertain digits and its ± are styled
(``display.digit_style``), and for what a correlation's own uncertainty adds
(``uncertainty.correlations``), each for a notebook, a cell and a line."""

import logging

import pytest

import kilojoule as kj
from kilojoule import Quantity, Style, params, styles
from kilojoule._params import ParameterError
from kilojoule.display import Calculations
from kilojoule.magics import KilojouleMagics
from kilojoule.migrate import MAGIC_LONG_FLAGS
from kilojoule import _markers
from kilojoule.styles import DEEP_ORANGE, DIGIT_ROLES, DIGIT_STYLES, for_latex

NUSSELT = 'Nubar_D = kj.formulas.dittus_boelter(Re_D=Re_D, Pr=Pr, process="heating")'
#: the digits of 114.86 ± 0.19 ± 29, as each style has them
MATCHED = r"1{\color{#CC5F14}{14}}{\color{gray}{.86}}"
DIGITS = {
    "matched": MATCHED,
    "correlation": r"1{\color{#CC5F14}{14}}.86",
    "plus-minus": "114.86",
    "fade": r"1{\color{#6E6E6E}{14}}{\color{#A6A6A6}{.86}}",
    "underline": r"1\underline{14}.86",
    "plain": "114.86",
}
GRAY_INPUTS = r"{\color{gray}{{\scriptstyle \pm\,0.19}}}"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    yield
    params.reset(user_file=False)


def _run(source, namespace=None, **kwargs):
    namespace = {} if namespace is None else namespace
    given = {"Quantity": Quantity, "kj": kj, "params": params, "Re_D": Quantity(5.00e4, ""), "Pr": Quantity(0.705, "")}
    for name, value in given.items():
        namespace.setdefault(name, value)
    return Calculations(namespace=namespace, input_string=source, **kwargs).cell_output


def _nusselt(marker="show=ru", **kwargs):
    return _run(f"{NUSSELT} #[{marker}]", **kwargs)


# ------------------------------------------------------------ the styles


@pytest.mark.usefixtures("whole_last_digit")
def test_each_digit_is_in_the_color_of_the_uncertainty_that_reaches_it():
    shown = _nusselt()
    assert params["display.digit_style"] == "matched"
    assert MATCHED in shown and GRAY_INPUTS in shown
    assert r"{\color{#CC5F14}{{\scriptstyle \pm\,29_{\mathrm{corr}}}}}" in shown


def test_the_digits_are_colored_with_the_uncertainty_hidden():
    shown = _nusselt("show=r")
    assert MATCHED in shown and r"\pm" not in shown


@pytest.mark.usefixtures("whole_last_digit")
def test_an_ordinary_result_has_gray_last_digits_and_an_exact_one_none():
    assert r"3{\color{gray}{.13}}" in _run("A = Quantity(2.5, 'm')*Quantity(1.25, 'm') #[show=r]")
    assert "color" not in _run("A = Quantity(2, 'm')*Quantity(3, 'm')")


@pytest.mark.usefixtures("whole_last_digit")
@pytest.mark.parametrize("name", DIGIT_STYLES)
def test_every_digit_style(name):
    params["display.digit_style"] = name
    shown = _nusselt()
    assert DIGITS[name] in shown and GRAY_INPUTS in shown
    orange = name in ("matched", "correlation", "plus-minus")
    color = DEEP_ORANGE if orange else "gray"
    assert rf"{{\color{{{color}}}{{{{\scriptstyle \pm\,29_{{\mathrm{{corr}}}}}}}}}}" in shown


@pytest.mark.parametrize("text, inputs, correlation", [
    ("matched,blue", "blue", DEEP_ORANGE), ("matched, blue, teal", "blue", "teal"), ("Matched,#123ABC,red", "#123ABC", "red")])
def test_colors_after_the_name_replace_its_own(text, inputs, correlation):
    params["display.digit_style"] = text
    assert [styles.style(role) for role in DIGIT_ROLES] == [
        Style(inputs, size="small"), Style(correlation, size="small"), Style(inputs), Style(correlation)]


@pytest.mark.parametrize("text, says", [
    ("mached", "Did you mean 'matched'"), ("matched,rouge", "isn't a color"), ("matched,red,blue,teal", "more than two"),
    (None, "must be a digit style"), ("", "isn't a digit style")])
def test_a_digit_style_that_isnt_one(text, says):
    with pytest.raises(ParameterError, match=says):
        params["display.digit_style"] = text


@pytest.mark.usefixtures("whole_last_digit")
def test_a_style_given_to_a_role_is_used_for_it_alone():
    params["styles.uncertain_digits"] = {"color": "red"}
    shown = _nusselt()
    assert r"1{\color{#CC5F14}{14}}{\color{red}{.86}}" in shown and GRAY_INPUTS in shown
    params["styles.uncertain_digits"] = None
    assert r"1{\color{#CC5F14}{14}}.86" in _nusselt()
    params["styles.uncertain_digits"] = "auto"
    assert MATCHED in _nusselt()


def test_only_the_digits_roles_can_be_auto():
    with pytest.raises(ParameterError):
        params["styles.unknown"] = "auto"


def test_a_pdf_can_read_the_colors():
    assert r"\color[HTML]{CC5F14}" in for_latex(_nusselt()) and "#" not in for_latex(MATCHED)


# --------------------------------------------- notebook, cell and line


def test_the_nearest_level_decides_the_digit_style():
    params["display.digit_style"] = "plain"
    assert DIGITS["plain"] in _nusselt()
    assert DIGITS["fade"] in _nusselt(digit_style="fade")
    assert DIGITS["underline"] in _nusselt("show=ru digit_style=underline", digit_style="fade")
    assert DIGITS["plain"] in _nusselt()  # nothing is left behind


def test_a_cell_and_a_line_win_over_a_roles_own_style():
    params["styles.uncertain_digits"] = {"color": "red"}
    assert MATCHED in _nusselt(digit_style="matched")
    assert MATCHED in _nusselt("show=ru digit_style=matched")


def test_a_line_says_nothing_of_the_next():
    shown = _run(f"{NUSSELT} #[show=r digit_style=plain]\ny = 1*Nubar_D #[show=r]")
    assert shown.index("114.86") < shown.index(MATCHED)


def test_a_markers_colors_go_with_its_digit_style():
    shown = _nusselt("digit_style=matched,blue,#CC5F14, box, show=ru")
    assert r"\boxed" in shown and r"1{\color{#CC5F14}{14}}{\color{blue}{.86}}" in shown
    marker = _markers.parse_marker("[digit_style=plain,box]")
    assert marker.digit_style == "plain" and marker.box


@pytest.mark.parametrize("marker, says", [
    ("digit_style=mached", "Did you mean 'matched'"),
    ("digit_style=plain digit_style=fade", "can appear once"),
    ("correlations=on", "needs separate, combined or off"),
    ("correlations=off correlations=off", "can appear once"),
])
def test_a_marker_that_cant_be_read_says_why(caplog, marker, says):
    with caplog.at_level(logging.WARNING):
        _run(f"x = Quantity(2.5, 'm') #[{marker}]")
    assert says in caplog.text


def test_a_later_marker_replaces_an_earlier_one(caplog):
    with caplog.at_level(logging.WARNING):
        shown = _run(f"#[digit_style=fade correlations=off]\n{NUSSELT} #[digit_style=plain correlations=separate show=ru]")
    assert DIGITS["plain"] in shown and "corr" in shown
    assert "`digit_style=plain` replaces `digit_style=fade`" in caplog.text
    assert "`correlations=separate` replaces `correlations=off`" in caplog.text


@pytest.mark.usefixtures("whole_last_digit")
def test_the_correlations_choice_at_each_level():
    combined, off = r"\pm\,29}}", r"114{\color{gray}{.86}}"
    params["uncertainty.correlations"] = "combined"
    assert combined in _nusselt()
    assert "corr" in _nusselt(correlations="separate")
    shown = _nusselt("show=ru correlations=off", correlations="separate")
    assert off in shown and "corr" not in shown and GRAY_INPUTS in shown
    assert combined in _nusselt()


@pytest.mark.usefixtures("whole_last_digit")
@pytest.mark.parametrize("how", ["cell", "line"])
def test_off_leaves_a_correlations_uncertainty_out_of_the_value(how):
    namespace = {}
    if how == "cell":
        _run(NUSSELT, namespace, correlations="off")
    else:
        _run(f"{NUSSELT} #[correlations=off]", namespace)
    assert namespace["Nubar_D"].correlation_uncertainty.magnitude == 0
    assert namespace["Nubar_D"].input_uncertainty.magnitude == pytest.approx(0.186, abs=0.01)
    _run("y = 2*Nubar_D", namespace)
    assert namespace["y"].correlation_uncertainty.magnitude == 0


def test_the_solver_leaves_it_out_too():
    source = f"{NUSSELT.replace('Nubar_D =', 'Nu_x =')}\nh_o = kj.Unknown('W/K/m^2')\nh_o*Quantity(2, 'm') == Nu_x*Quantity(3, 'W/K/m')"
    kept, dropped = {}, {}
    _run(source, kept, solve=True)
    _run(source, dropped, solve=True, correlations="off")
    assert kept["h_o"].correlation_uncertainty.magnitude > 40
    assert dropped["h_o"].correlation_uncertainty.magnitude == 0


@pytest.mark.usefixtures("whole_last_digit")
def test_a_solved_line_is_drawn_again_in_its_cells_digit_style():
    source = "L_o = kj.Unknown('m')\n2*L_o == Quantity(5.25, 'm')\ny_o = L_o*Quantity(2, 'm')"
    gray, plain = (_run(source, solve=True, digit_style=name) for name in ("matched", "plain"))
    assert r"{\color{gray}{.25}}" in gray or r"{\color{gray}{5}}" in gray
    assert "2.625" in plain and r"{\color{gray}{5}}" not in plain


@pytest.mark.parametrize("arguments", [{"correlations": "on"}, {"digit_style": "loud"}])
def test_calculations_refuses_a_choice_it_doesnt_have(arguments):
    with pytest.raises(TypeError):
        _nusselt(**arguments)


def test_the_cell_magics_flags():
    parser = KilojouleMagics.kilojoule.parser
    given = parser.parse_argstring("--digit-style matched,blue,#CC5F14 --correlations combined")
    assert given.digit_style == "matched,blue,#CC5F14" and given.correlations == "combined"
    assert {"--digit-style", "--correlations"} <= set(MAGIC_LONG_FLAGS)
    with pytest.raises(Exception, match="Did you mean 'matched'"):
        parser.parse_argstring("--digit-style mached")


def test_a_setting_changed_in_a_cell_stays_changed():
    _run("params['display.uncertainty_form'] = 'relative'\nparams['display.significant_figures'] = 4")
    assert params["display.uncertainty_form"] == "relative" and params["display.significant_figures"] == 4


def test_the_student_version_keeps_the_options():
    from kilojoule.assignments._student import _options_text

    text = "correlations=combined digit_style=matched,gray,#CC5F14"
    assert _options_text(_markers.parse_marker(f"[{text}]")) == text


@pytest.mark.usefixtures("whole_last_digit")
def test_a_states_table_has_the_digit_styles_colors():
    table = kj.organization.QuantityTable({"p": "kPa"})
    table.dict["p"][1] = Quantity(125.5, "kPa")
    assert '<span style="color: gray">' in table.display(show=False)
    params["display.digit_style"] = "matched,#CC5F14"
    from kilojoule.export._pdf import html_table_to_latex

    assert r"\color[HTML]{CC5F14}" in html_table_to_latex(table.display(show=False))
    params["display.digit_style"] = "plain"
    assert "<span" not in table.display(show=False)
