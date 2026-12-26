"""Tests for styles by role (kilojoule.styles, roadmap feature 2) and the
``#[emph]`` marker (feature 1)."""

import logging

import pytest

import kilojoule
from kilojoule import Style, display, params, setup, styles
from kilojoule._params import ParameterError, user_display_settings
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations, Equation
from kilojoule.rubric import _markers
from kilojoule.units import Quantity

EMPHASIS = r"{\color{blue}{\underline{\underline{"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _calc(source, namespace=None, **kwargs):
    namespace = {"Quantity": Quantity} if namespace is None else namespace
    return Calculations(namespace=namespace, input_string=source, **kwargs)


def _lines(output):
    return [line.strip() for line in output.split("\n")]


# ------------------------------------------------------------- the style


def test_a_style_is_a_color_and_a_decoration():
    assert Style("red", "underline").apply("x") == r"{\color{red}{\underline{x}}}"
    assert Style("blue").apply("x") == r"{\color{blue}{x}}"
    assert Style(decoration="boxed").apply("x") == r"\boxed{x}"
    assert Style(decoration="double underline").apply("x") == r"\underline{\underline{x}}"
    assert Style("teal", "bold").apply("x") == r"{\color{teal}{\boldsymbol{x}}}"
    assert Style().apply("x") == "x" and not Style()
    assert Style("red").apply("  ") == "  "  # nothing to style


def test_applied_doesnt_style_twice():
    style = Style("red", "underline")
    once = style.apply("x")
    assert style.applied(once) == once
    assert style.applied("y") == style.apply("y")


def _shade(color, latex):
    return r"\mathchoice" + "".join(
        rf"{{\colorbox{{{color}}}{{\({size} \color{{black}} {latex}\)}}}}"
        for size in (r"\displaystyle", r"\textstyle", r"\scriptstyle", r"\scriptscriptstyle"))


def test_shaded_is_a_background_in_each_math_size():
    # one box for each math style, since a text box wouldn't shrink in an
    # exponent; the symbol is black, to read on the shade in a dark theme
    assert Style("yellow", "shaded").apply("r_{p}") == _shade("yellow", "r_{p}")
    assert Style(decoration="shaded").apply("x") == _shade("lightgray", "x")
    # no $ inside: it would end the $...$ the symbol is in, in Markdown
    assert "$" not in Style("pink", "shaded").apply("x")


def test_shaded_takes_light_colors_only():
    for color in styles.SHADES:
        Style(color, "shaded")
    with pytest.raises(ValueError, match="'blue' is too dark to shade with.*'yellow'"):
        Style("blue", "shaded")
    assert Style.of({"color": "cyan", "decoration": "shaded"}) == Style("cyan", "shaded")


def test_shaded_isnt_applied_twice_and_keeps_a_rows_alignment():
    style = Style("yellow", "shaded")
    once = style.apply("x")
    assert style.applied(once) == once
    assert style.applied("{x}") == style.apply("{x}")
    params["styles.result"] = style
    assert styles.row("result", "&= 5") == "& " + _shade("yellow", "= 5")


def test_a_shaded_role_in_showcalc():
    params["styles.unknown"] = {"color": "yellow", "decoration": "shaded"}
    output = _calc("y = 2**n_s\n").cell_output
    assert _shade("yellow", "y") + " &=  {2}^{" + _shade("yellow", "n_{s}") + "}" in output
    assert "- $" + _shade("yellow", "n_{s}") + "$ isn't defined" in output


@pytest.mark.parametrize("kwargs, message", [
    ({"color": "bleu"}, "Did you mean 'blue'"),
    ({"color": "BrickRed"}, "isn't a color"),  # a dvipsnames color KaTeX doesn't know
    ({"decoration": "underlined"}, "Did you mean 'underline'"),
    ({"decoration": "italic"}, "isn't a decoration"),
])
def test_unknown_colors_and_decorations_are_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Style(**kwargs)


def test_a_style_from_a_dict_or_none():
    assert Style.of({"color": "green", "decoration": "boxed"}) == Style("green", "boxed")
    assert Style.of({"decoration": "boxed"}) == Style(decoration="boxed")
    assert Style.of(None) == Style()
    with pytest.raises(ValueError, match="'colour'"):
        Style.of({"colour": "red"})
    with pytest.raises(ValueError, match="must be a style"):
        Style.of("red")


def test_style_is_exported():
    assert kilojoule.Style is Style and "Style" not in kilojoule.__all__  # kj.Style (D56)


# ------------------------------------------------------------ the settings


def test_defaults_pair_color_with_a_second_cue():
    assert params["styles.unknown"] == Style("red", "underline")
    assert params["styles.emphasis"] == Style("blue", "double underline")
    assert params["styles.design"] == Style("purple", "boxed")
    assert params["styles.known"] == Style() and params["styles.result"] == Style()
    for role in styles.ROLES:
        default = params[f"styles.{role}"]
        assert default.color is None or default.decoration is not None, role


def test_defaults_differ_in_grayscale():
    # without its color, each highlighted role still reads differently
    decorations = [params[f"styles.{role}"].decoration for role in styles.ROLES if params[f"styles.{role}"]]
    assert len(decorations) == len(set(decorations))


def test_styles_are_set_checked_and_reset():
    params["styles.unknown"] = {"color": "orange", "decoration": "boxed"}
    assert params["styles.unknown"] == Style("orange", "boxed")
    assert params.changed() == {"styles.unknown": Style("orange", "boxed")}
    with pytest.raises(ParameterError, match="styles.unknown.*Did you mean 'blue'"):
        params["styles.unknown"] = {"color": "bleu"}
    with pytest.raises(ParameterError, match="Did you mean 'styles.unknown'"):
        params["styles.unknwn"] = None
    params["styles.known"] = None
    assert params["styles.known"] == Style()
    with params.context(styles={"result": {"color": "purple"}}):
        assert params["styles.result"] == Style("purple")
    assert params["styles.result"] == Style()
    params.reset(user_file=False)
    assert params["styles.unknown"] == Style("red", "underline")
    assert "highlighted" in params.describe("styles.emphasis")


def test_users_file_styles_apply_by_themselves(tmp_path):
    path = tmp_path / "config" / "kilojoule.toml"
    path.parent.mkdir(parents=True)
    path.write_text('[styles]\nunknown = { color = "magenta", decoration = "boxed" }\n', encoding="utf-8")
    assert user_display_settings(path) == {"styles.unknown": {"color": "magenta", "decoration": "boxed"}}
    params.reset()
    assert params["styles.unknown"] == Style("magenta", "boxed")
    path.write_text('[styles]\nunknown = { color = "mauve" }\n', encoding="utf-8")
    with pytest.raises(ParameterError, match="isn't a color"):
        params.reset()


def test_setup_and_profiles_set_styles(tmp_path, monkeypatch):
    (tmp_path / "kilojoule.toml").write_text(
        '[profiles.print]\npreset = "thermo"\nstyles = { unknown = { decoration = "boxed" } }\n',
        encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    setup(profile="print", quiet=True)
    assert params["styles.unknown"] == Style(decoration="boxed")
    setup(profile="print", styles={"unknown": {"color": "green", "decoration": "underline"}}, quiet=True)
    assert params["styles.unknown"] == Style("green", "underline")  # arguments win
    setup("thermo", quiet=True)
    assert params["styles.unknown"] == Style("red", "underline")  # back to the default
    with pytest.raises(ParameterError, match="Did you mean 'styles.unknown'"):
        setup("thermo", styles={"unknwn": None}, quiet=True)


# ------------------------------------------------------------------ roles


def test_the_unknown_role_follows_its_style():
    params["styles.unknown"] = Style("blue", "boxed")
    output = _calc("y = 2*x\n").cell_output
    assert r"{\color{blue}{\boxed{x}}}" in output and r"{\color{blue}{\boxed{y}}}" in output
    assert r"\color{red}" not in output


def test_known_has_no_style_by_default():
    output = _calc("a = 3\nb = 2*a\n").cell_output
    assert r"\color" not in output


def test_the_known_role_styles_values_but_not_targets_or_indices():
    params["styles.known"] = {"color": "teal"}
    namespace = {"Quantity": Quantity, "T": [1, 2, 3], "i": 7}
    output = _calc(
        "a = 3\nb = 2*a\nc = T[1]*a\nfor j in range(2):\n    d = a*T[j]\ne = sum(a*T[i] for i in range(2))\n",
        namespace,
    ).cell_output
    assert r"b &=   2  \cdot  {\color{teal}{a}}" in output  # the target isn't styled
    assert r"{\color{teal}{{T}_{ 1 }}}" in output  # an entry, whole; its index isn't styled
    assert r"j \in" in output or "j=0" in output and r"{\color{teal}{j}}" not in output
    # i is bound by the sum, whatever the namespace has under it
    assert r"{\color{teal}{i}}" not in output and r"\sum_{i=0}^{1}  {\color{teal}{a}}  \cdot  {T}_{ i }" in output


def test_a_loop_variable_isnt_known():
    params["styles.known"] = {"color": "teal"}
    output = _calc("a = 3\nfor i in range(2):\n    for j in range(2):\n        d = a*i*j\n").cell_output
    assert r"{\color{teal}{a}}" in output
    assert r"{\color{teal}{i}}" not in output and r"{\color{teal}{j}}" not in output


def test_the_known_role_isnt_in_shown_equations():
    params["styles.known"] = {"color": "teal"}
    output = _calc("#= y = 2*x  #[show=sn]\n", {"x": 3}).cell_output
    assert r"\color{teal}" not in output


def test_the_result_role_styles_the_r_stage():
    params["styles.result"] = Style("purple", "bold")
    output = _calc("a = 3\nb = 2*a\nc = 4*a  #[show=sn]\nfor i in range(2):\n    d = a*i\n").cell_output
    assert r"&= {\color{purple}{\boldsymbol{6}}}" in output
    assert r"\boldsymbol{12}" not in output  # c shows no result
    assert r"d &= 3   \cdot   1 = {\color{purple}{\boldsymbol{3}}}" in output  # a pass's line


# ---------------------------------------------------------- the emph marker


@pytest.mark.parametrize("text, emph, box, points", [
    ("[emph]", True, False, None),
    ("[3 emph] Heat", True, False, 3.0),
    ("[emph, box]", True, True, None),
    ("[3 pts sr emph]", True, False, 3.0),
])
def test_emph_in_the_marker_grammar(text, emph, box, points):
    marker = _markers.parse_marker(text)
    assert (marker.emph, marker.box, marker.points) == (emph, box, points)
    assert marker.has_options


def test_emph_attaches_and_combines():
    options, problems = _markers.scan_options("#[emph]\nx = 1  #[box]\n#= a = b  #[emph]\n")
    assert options[0].emph and options[0].box and not problems
    assert options[_markers.EquationRef(3)].emph


def test_emph_on_a_calculation_emphasizes_what_box_would_box():
    output = _calc("a = 3\nb = 2*a  #[emph]\nc = 2*a  #[emph box]\nd = 2*a  #[emph show=sn]\n").cell_output
    lines = _lines(output)
    assert "&= " + EMPHASIS + "6}}}}" in lines
    assert r"&= \boxed{ " + EMPHASIS + "6}}}} }" in lines  # inside the box
    assert "= " + EMPHASIS + r"2  \cdot   3}}}" in output  # the last stage shown
    assert "&=  6" in _lines(_calc("a = 3\nb = 2*a\n").cell_output)  # without, as it was


def test_emph_follows_the_emphasis_style():
    params["styles.emphasis"] = {"color": "violet", "decoration": "boxed"}
    output = _calc("b = 2  #[emph]\n").cell_output
    assert r"{\color{violet}{\boxed{2}}}" in output


def test_emph_on_shown_and_checked_equations():
    output = _calc("#= a = b  #[emph]\n").cell_output
    assert "& " + EMPHASIS + "a = b}}}" in output
    output = _calc("a = 2\nb = 2\na == b  #[emph box]\n").cell_output
    (last,) = [line for line in _lines(output) if "checkmark" in line]
    # the whole row, inside the box; the check's mark stays outside
    assert last == r"& \boxed{ " + EMPHASIS + r"2 = 2}}}} } \quad \checkmark", last


def test_equation_emph_argument():
    equation = Equation("a = b", emph=True, hide=True, namespace={})
    assert EMPHASIS in equation.markdown()
    assert EMPHASIS not in equation.markdown(emph=False)
    assert EMPHASIS not in Equation("a = b", hide=True, namespace={}).markdown()
    output = _calc('Equation("y = 2*x")  #[emph]\n', {"Equation": Equation}).cell_output
    assert EMPHASIS in output


def test_emph_in_a_loop_body():
    output = _calc("for i in range(2):\n    #= b = 2*i  #[emph]\n    y = i\n").cell_output
    assert "& " + EMPHASIS + r"b =  2  \cdot  i}}}} \qquad i=0" in output
    output = _calc("for i in range(2):\n    #= b = 2*i  #[emph show=n]\n    y = i\n").cell_output
    assert output.count(EMPHASIS) == 2  # each pass's line


def test_emph_on_a_statement_that_isnt_a_calculation_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule"):
        _calc('"text"  #[emph]\n')
    assert "`box`, `emph` and `show=` apply only to a calculation" in caplog.text


def test_emph_isnt_in_the_rubric():
    _calc("a = 3\nb = 2*a  #[3 emph] Doubled\n")
    (item,) = list(_markers.SESSION_RUNS.values())[-1][0]["items"]
    assert item["label"] == "Doubled" and r"\color" not in str(item)


def test_hidden_emph_shows_nothing():
    assert EMPHASIS not in _calc("a = 3\nb = 2*a  #[emph hide]\n").cell_output
