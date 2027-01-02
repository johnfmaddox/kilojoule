"""Tests for styles by role (kilojoule.styles) and the
``#[emph]`` marker."""

import logging

import pytest

import kilojoule
from kilojoule import Design, Style, Unknown, display, maximize, params, setup, styles
from kilojoule._params import ParameterError, user_display_settings
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations, Equation
from kilojoule import _markers
from kilojoule.units import Quantity

EMPHASIS = r"\underline{\underline{"
#: the defaults for what has no value yet: gray, with an orange dot or a blue diamond raised ahead
UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu %s}}}"
DESIGN = r"{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu %s}}}"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    unknowns.reset()
    tables = [kilojoule.states, kilojoule.processes]
    before = [(dict(t.dict), list(t._shown), set(t._removed)) for t in tables]
    yield
    unknowns.reset()
    params.reset(user_file=False)
    for table, (columns, shown, removed) in zip(tables, before):
        for name in set(table.dict) - set(columns):
            del table.dict[name]
        table._shown[:] = shown
        table._removed.clear()
        table._removed.update(removed)
        for column in table.dict.values():
            column.dict.clear()
    kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")
    kilojoule._setup.configure_processes(kilojoule.processes, "thermo", "kSI", "K")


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
    for style in (Style("red", "underline"), Style(mark="?"), Style("teal", "boxed", "check"),
                  Style("yellow", "shaded", "star")):
        once = style.apply("x")
        assert style.applied(once) == once
        assert style.applied("y") == style.apply("y")


def test_a_mark_goes_under_the_symbol():
    # one group, so an exponent goes on the pair and the spacing is a symbol's
    assert Style(mark="?").apply("T_{2}") == r"{\underset{?}{T_{2}}}"
    assert Style(mark="check").apply("x") == r"{\underset{\checkmark}{x}}"
    assert Style(mark="diamond").apply("x") == r"{\underset{\diamond}{x}}"
    assert Style(mark="filled diamond").apply("x") == r"{\underset{\blacklozenge}{x}}"
    assert Style(mark="?") and Style(mark="?").color is None


def test_a_mark_goes_ahead_of_the_symbol():
    # an empty symbol's exponent, then the symbol, in one group: no taller than an exponent
    assert Style(mark="?", mark_position="ahead").apply("T_{2}") == r"{{}^{?}\mkern-3mu T_{2}}"
    assert Style(mark="filled circle", mark_position="ahead").apply("x") == r"{{}^{\bullet}\mkern-1mu x}"
    # the diamond is heavy at an exponent's size, so it's one size smaller
    assert (Style(mark="filled diamond", mark_position="ahead").apply("x")
            == r"{{}^{\scriptscriptstyle \blacklozenge}\mkern-2mu x}")
    # the decoration is on the symbol, and the color on all of it
    assert (Style("red", "underline", "?", mark_position="ahead").apply("x")
            == r"{\color{red}{{{}^{?}\mkern-3mu \underline{x}}}}")
    assert Style(mark="?", mark_position="ahead").applied(r"{{}^{?}\mkern-3mu x}") == r"{{}^{?}\mkern-3mu x}"
    with pytest.raises(ValueError, match="Did you mean 'ahead'"):
        Style(mark="?", mark_position="aheed")
    with pytest.raises(ValueError, match="needs a mark"):
        Style(mark_position="ahead")


def test_a_mark_has_its_own_color():
    assert Style(mark="?", mark_color="red").apply("x") == r"{\underset{{\color{red}{?}}}{x}}"
    assert (Style("gray", mark="check", mark_color="teal").apply("x")
            == r"{\color{gray}{{\underset{{\color{teal}{\checkmark}}}{x}}}}")
    assert styles.DEFAULTS["unknown"].apply("T_{2}") == UNKNOWN % "T_{2}"
    assert styles.DEFAULTS["design"].apply("r_{p}") == DESIGN % "r_{p}"
    with pytest.raises(ValueError, match="needs a mark"):
        Style(mark_color="red")
    with pytest.raises(ValueError, match="isn't a mark color"):
        Style(mark="?", mark_color="mauve")


def test_a_color_can_be_any_hex_color():
    assert Style("#E07A2F").apply("x") == r"{\color{#E07A2F}{x}}"
    assert styles.ORANGE == "#E07A2F" and styles.BLUE == "#3B82C4"
    for wrong in ("#E07A2", "E07A2F", "#E07A2G", "#e07a2f0"):
        with pytest.raises(ValueError, match="'#RRGGBB'"):
            Style(wrong)
    with pytest.raises(ValueError, match="too dark"):
        Style("#E07A2F", "shaded")


def test_for_latex_spells_a_hex_color_as_latex_does():
    # MathJax and KaTeX read \color{#E07A2F}; in LaTeX a # is a macro's parameter
    shown = UNKNOWN % "T_{2}"
    assert styles.for_latex(shown) == shown.replace(r"\color{#E07A2F}", r"\color[HTML]{E07A2F}")
    assert styles.for_latex(r"{\color{#3b82c4}{x}} + {\color{red}{y}}") == r"{\color[HTML]{3B82C4}{x}} + {\color{red}{y}}"
    assert styles.for_latex("no colors, and a # that isn't one") == "no colors, and a # that isn't one"


def test_a_mark_with_a_color_and_a_decoration():
    # the decoration is on the symbol, the mark under both, and the color on all of it
    assert Style("red", mark="?").apply("x") == r"{\color{red}{{\underset{?}{x}}}}"
    assert Style(decoration="underline", mark="?").apply("x") == r"{\underset{?}{\underline{x}}}"
    assert Style("teal", "boxed", "check").apply("x") == r"{\color{teal}{{\underset{\checkmark}{\boxed{x}}}}}"
    assert Style("yellow", "shaded", "star").apply("x") == r"{\underset{\star}{" + _shade("yellow", "x") + "}}"


def test_the_marks_are_the_ones_every_renderer_draws():
    # a filled star and a filled triangle have no glyph in Latin Modern Math (XeLaTeX, LuaLaTeX)
    assert set(styles.MARKS) == {"?", "check", "circle", "filled circle", "diamond", "filled diamond", "square",
                                 "filled square", "triangle", "star"}
    assert "\\bigstar" not in styles.MARKS.values() and "\\blacktriangle" not in styles.MARKS.values()
    for mark in styles.MARKS:
        assert styles.MARKS[mark] in Style(mark=mark).apply("x")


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
    ({"mark": "chek"}, "Did you mean 'check'"),
    ({"mark": "tick"}, "isn't a mark"),
])
def test_unknown_colors_decorations_and_marks_are_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Style(**kwargs)


def test_a_style_from_a_dict_or_none():
    assert Style.of({"color": "green", "decoration": "boxed"}) == Style("green", "boxed")
    assert Style.of({"decoration": "boxed"}) == Style(decoration="boxed")
    assert Style.of({"mark": "?"}) == Style(mark="?")
    assert Style.of({"mark": "check", "color": "teal"}) == Style("teal", mark="check")
    assert (Style.of({"mark": "filled circle", "mark_color": "#E07A2F", "mark_position": "ahead", "color": "gray"})
            == styles.DEFAULTS["unknown"])
    assert Style.of(None) == Style()
    with pytest.raises(ValueError, match="'colour'"):
        Style.of({"colour": "red"})
    with pytest.raises(ValueError, match="must be a style"):
        Style.of("red")


def test_style_is_exported():
    assert kilojoule.Style is Style and "Style" not in kilojoule.__all__  # kj.Style


# ------------------------------------------------------------ the settings


def test_defaults_are_marks_ahead_and_rules():
    # what has no value yet is gray, with an orange dot (an unknown) or a blue diamond (a design
    # variable) raised ahead of it; an emphasized line has a double rule under it, and a value, found
    # or given, has no mark
    assert params["styles.unknown"] == Style("gray", mark="filled circle", mark_color="#E07A2F", mark_position="ahead")
    assert params["styles.design"] == Style("gray", mark="filled diamond", mark_color="#3B82C4", mark_position="ahead")
    assert params["styles.emphasis"] == Style(decoration="double underline")
    for role in ("known", "solved", "optimized", "result"):
        assert params[f"styles.{role}"] == Style(), role
    assert params["styles.mark_resolved"] is False
    for role in styles.ROLES:
        assert (params[f"styles.{role}"] == "auto") is (role in styles.DIGIT_ROLES), role
        assert styles.style(role).color in (None, "gray", styles.DEEP_ORANGE), role
        assert styles.style(role).decoration != "shaded", role  # MathJax 2 has no \\colorbox


def test_no_two_roles_look_alike():
    # with found values marked too, each highlighted role still reads differently, without a color
    params["styles.mark_resolved"] = True
    shown = [styles.style(role) for role in styles.ROLES if role not in styles.DIGIT_ROLES]
    cues = [(style.mark, style.mark_position, style.decoration) for style in shown if style]
    assert len(cues) == 5 and len(cues) == len(set(cues))
    # an uncertainty is set apart by its ± as well as its color and size, and a correlation's by its label; the
    # digits each reaches are the ones its size says, whatever their color
    assert styles.style("uncertainty") == Style(color="gray", size="small")
    assert styles.style("correlation_uncertainty") == Style(color=styles.DEEP_ORANGE, size="small")
    # a design variable and the optimum picked for it: the same shape, ahead in gray and below in black
    assert styles.style("design").mark == styles.style("optimized").mark == "filled diamond"
    assert styles.style("design").mark_position == "ahead" and styles.style("optimized").mark_position == "below"


def test_mark_resolved_marks_what_has_no_style_of_its_own():
    assert styles.style("solved") == Style() and styles.style("optimized") == Style()
    params["styles.mark_resolved"] = True
    assert styles.style("solved") == Style(mark="check")
    assert styles.style("optimized") == Style(mark="filled diamond")
    assert styles.style("known") == Style() and styles.style("unknown") == styles.DEFAULTS["unknown"]
    params["styles.solved"] = {"color": "teal"}
    assert styles.style("solved") == Style("teal")  # its own style, whatever the switch says
    params["styles.mark_resolved"] = False
    assert styles.style("solved") == Style("teal") and styles.style("optimized") == Style()
    with pytest.raises(ParameterError, match="styles.mark_resolved"):
        params["styles.mark_resolved"] = "yes"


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
    assert params["styles.unknown"] == styles.DEFAULTS["unknown"]
    params["styles.design"] = {"mark": "diamond", "mark_color": "#1F4E79", "mark_position": "ahead"}
    assert params["styles.design"] == Style(mark="diamond", mark_color="#1F4E79", mark_position="ahead")
    with pytest.raises(ParameterError, match="styles.design"):
        params["styles.design"] = {"mark": "diamond", "mark_position": "above"}
    assert "highlighted" in params.describe("styles.emphasis")


def test_users_file_styles_apply_by_themselves(tmp_path):
    path = tmp_path / "config" / "kilojoule.toml"
    path.parent.mkdir(parents=True)
    path.write_text('[styles]\nunknown = { color = "magenta", decoration = "boxed" }\n', encoding="utf-8")
    assert user_display_settings(path) == {"styles.unknown": {"color": "magenta", "decoration": "boxed"}}
    params.reset()
    assert params["styles.unknown"] == Style("magenta", "boxed")
    path.write_text('[styles]\nmark_resolved = true\nsolved = { mark = "filled circle" }\n', encoding="utf-8")
    params.reset()
    assert params["styles.mark_resolved"] is True
    assert styles.style("solved") == Style(mark="filled circle") and styles.style("optimized").mark == "filled diamond"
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
    setup("thermo", styles={"mark_resolved": True, "unknown": {"mark": "circle"}}, quiet=True)
    assert params["styles.mark_resolved"] is True and params["styles.unknown"] == Style(mark="circle")
    setup("thermo", quiet=True)
    assert params["styles.unknown"] == styles.DEFAULTS["unknown"]  # back to the default
    assert params["styles.mark_resolved"] is False
    with pytest.raises(ParameterError, match="Did you mean 'styles.unknown'"):
        setup("thermo", styles={"unknwn": None}, quiet=True)


# ------------------------------------------------------------------ roles


def test_the_unknown_role_follows_its_style():
    params["styles.unknown"] = Style("blue", "boxed")
    output = _calc("y = 2*x\n").cell_output
    assert r"{\color{blue}{\boxed{x}}}" in output and r"{\color{blue}{\boxed{y}}}" in output
    assert r"\underset" not in output


def test_an_unknown_is_gray_with_an_orange_dot_ahead_of_it():
    output = _calc("y = 2*x**3\n").cell_output
    assert UNKNOWN % "y" + r" &=   2  \cdot  {" + UNKNOWN % "x" + "}^{3}" in output
    assert "- $" + UNKNOWN % "x" + "$ isn't defined" in output
    assert r"\underset" not in output and r"\underline" not in output


def test_a_placeholder_is_a_plain_question_mark():
    # the name has the unknown's style; the ? is its value, still to find, whatever the style
    output = _calc("W = ...   # [kW]\n").cell_output
    assert UNKNOWN % "W" + r" &=  {?}\ \mathrm{kW}" in output
    params["styles.unknown"] = Style("red", "underline", "?")
    output = _calc("Q = ...   # [kW]\n").cell_output
    assert r"{\color{red}{{\underset{?}{\underline{Q}}}}} &=  {?}\ \mathrm{kW}" in output


def test_a_declared_unknown_is_its_marked_name_equal_to_a_question_mark():
    namespace = {"Quantity": Quantity, "Unknown": Unknown}
    output = _calc("T_s = Unknown('degC')\nx = Unknown()\n", namespace).cell_output
    assert UNKNOWN % "T_{s}" + r" &=  {?}\ \mathrm{{}^{\circ}C}" in output
    assert UNKNOWN % "x" + " &=  {?} \n" in output and "unknown}" not in output
    # an unnamed unknown where a value is listed: Q = ? kJ
    assert unknowns.value_latex(Unknown("kJ")) == r"{?}\ \mathrm{kJ}"
    params["styles.unknown"] = Style("red", "underline", "?")
    assert unknowns.value_latex(Unknown("kJ")) == r"{?}\ \mathrm{kJ}"


def test_a_design_variable_is_two_question_marks():
    from kilojoule.display import Quantities

    namespace = {"Quantity": Quantity, "Design": Design}
    output = _calc("D = Design('mm', bounds=(10, 50))\n", namespace, solve=True).cell_output
    assert DESIGN % "D" + r" &=  {??}\ \mathrm{mm}" in output and "design variable}" not in output
    listed = str(Quantities(["D"], namespace={"D": Design("mm", bounds=(10, 50))}))
    assert "{ " + DESIGN % "D" + r" }&={ {??}\ \mathrm{mm} }" in listed


def test_a_listed_unknown_has_the_mark_on_its_name():
    from kilojoule.display import Quantities

    listed = str(Quantities(["Q", "m"], namespace={"Q": Unknown("kJ"), "m": Quantity(2, "kg")}))
    assert "{ " + UNKNOWN % "Q" + r" }&={ {?}\ \mathrm{kJ} }" in listed
    assert r"{ m }&={ 2\ \mathrm{kg} }" in listed


def test_known_has_no_style_by_default():
    output = _calc("a = 3\nb = 2*a\n").cell_output
    assert r"\color" not in output and r"\underset" not in output


SOLVING = "h = c_p*(T_2 - T_1)\nq = h*2\nh = Quantity(100, 'kJ/kg')\ntau = T_2/T_1\n"


def _heating():
    return {"Quantity": Quantity, "Unknown": Unknown, "T_1": Quantity(300, "K"), "c_p": Quantity(1.005, "kJ/kg/K")}


@pytest.mark.usefixtures("no_plus_minus")
def test_a_solved_value_looks_like_any_other_by_default():
    params["solver.solved_lines"] = "in place"
    # a value that was found is an ordinary value
    output = _calc(SOLVING, _heating(), solve=True).cell_output
    assert "**Solved** lines 2 and 4 for $T_{2}$" in output and "  T_{2} &= 399.5" in output
    assert r"\tau &=  \frac{ T_{2} }{ T_{1} }" in output
    assert r"\underset" not in output and r"\colorbox" not in output and "**Unknowns**" not in output


@pytest.mark.usefixtures("no_plus_minus")
def test_mark_resolved_puts_a_check_under_a_solved_value():
    params["solver.solved_lines"] = "in place"
    params["styles.mark_resolved"] = True
    output = _calc(SOLVING, _heating(), solve=True).cell_output
    assert r"  {\underset{\checkmark}{T_{2}}} &= 399.5" in output  # the report
    assert r"\tau &=  \frac{ {\underset{\checkmark}{T_{2}}} }{ T_{1} }" in output  # a later line
    assert r"\bullet" not in output  # nothing is left unknown


@pytest.mark.usefixtures("no_plus_minus")
def test_a_solved_values_own_style_is_used():
    params["solver.solved_lines"] = "in place"
    params["styles.solved"] = Style("teal", mark="filled circle")
    output = _calc(SOLVING, _heating(), solve=True).cell_output
    assert r"{\color{teal}{{\underset{\bullet}{T_{2}}}}} &= 399.5" in output


PARABOLA = "r = Design(bounds=(0.5, 4))\ny = r*(3 - r)\nmaximize(y, method='numeric')\nz = 2*r\n"


def _designing():
    return {"Quantity": Quantity, "Design": Design, "maximize": maximize}


def test_a_design_variable_has_a_blue_diamond_ahead_until_its_optimized():
    output = _calc("r = Design(bounds=(0.5, 4))\ny = r*(3 - r)\n", _designing(), solve=True).cell_output
    design = DESIGN % "r"
    assert design + r" &=  {??}" in output
    assert UNKNOWN % "y" + " &=   " + design + r"  \cdot" in output
    assert "- $" + design + "$ is a design variable on line 2" in output


def test_an_optimized_value_looks_like_any_other_by_default():
    output = _calc(PARABOLA, _designing(), solve=True).cell_output
    design = DESIGN % "r"
    # its own line and the report's range are about the variable being chosen
    assert design + r" &=  {??}" in output
    assert "**Maximized** $y$ over $" + design + r" \in \left[ 0.5,\ 4.0 \right]$" in output
    # the optimum, and the lines that use it, are plain
    assert "  r &= 1.5" in output and r"z &=   2  \cdot  r" in output
    assert r"\underset" not in output and r"\checkmark" not in output


def test_mark_resolved_fills_the_diamond_of_an_optimized_value():
    params["styles.mark_resolved"] = True
    output = _calc(PARABOLA, _designing(), solve=True).cell_output
    optimized = r"{\underset{\blacklozenge}{r}}"
    assert "  " + optimized + " &= 1.5" in output  # the report's optimum
    assert r"z &=   2  \cdot  " + optimized in output  # a later line
    assert r"y &=   " + optimized + r"  \cdot" in output  # an earlier line, drawn again
    assert DESIGN % "r" + r" &=  {??}" in output  # still the variable chosen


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


@pytest.mark.usefixtures("every_line_numbered")
def test_emph_on_a_calculation_emphasizes_what_box_would_box():
    output = _calc("a = 3\nb = 2*a  #[emph]\nc = 2*a  #[emph box]\nd = 2*a  #[emph show=sn]\n").cell_output
    lines = _lines(output)
    assert "&= " + EMPHASIS + "6}}" in lines
    assert r"&= \boxed{ " + EMPHASIS + "6}} }" in lines  # inside the box
    assert "= " + EMPHASIS + r"2  \cdot   3}}" in output  # the last stage shown
    assert r"\color" not in output  # black, as the rest of the line
    assert "&=  6" in _lines(_calc("a = 3\nb = 2*a\n").cell_output)  # without, as it was


def test_emph_follows_the_emphasis_style():
    params["styles.emphasis"] = {"color": "violet", "decoration": "boxed"}
    output = _calc("b = 2  #[emph]\n").cell_output
    assert r"{\color{violet}{\boxed{2}}}" in output


@pytest.mark.usefixtures("every_line_numbered")
def test_emph_on_shown_and_checked_equations():
    output = _calc("#= a = b  #[emph]\n").cell_output
    assert "& " + EMPHASIS + "a = b}}" in output
    output = _calc("a = 2\nb = 2\na == b  #[emph box]\n").cell_output
    (last,) = [line for line in _lines(output) if "checkmark" in line]
    # the whole row, inside the box; the check's mark stays outside
    assert last == r"& \boxed{ " + EMPHASIS + r"2 = 2}} } \quad \checkmark", last


def test_equation_emph_argument():
    equation = Equation("a = b", emph=True, hide=True, namespace={})
    assert EMPHASIS in equation.markdown()
    assert EMPHASIS not in equation.markdown(emph=False)
    assert EMPHASIS not in Equation("a = b", hide=True, namespace={}).markdown()
    output = _calc('Equation("y = 2*x")  #[emph]\n', {"Equation": Equation}).cell_output
    assert EMPHASIS in output


def test_emph_in_a_loop_body():
    output = _calc("for i in range(2):\n    #= b = 2*i  #[emph]\n    y = i\n").cell_output
    assert "& " + EMPHASIS + r"b =  2  \cdot  i}} \qquad i=0" in output
    output = _calc("for i in range(2):\n    #= b = 2*i  #[emph show=n]\n    y = i\n").cell_output
    assert output.count(EMPHASIS) == 2  # each pass's line


def test_emph_on_a_statement_that_isnt_a_calculation_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule"):
        _calc('"text"  #[emph]\n')
    assert "`box`, `emph` and `show=` apply only to a calculation" in caplog.text


def test_emph_isnt_in_the_rubric():
    _calc("a = 3\nb = 2*a  #[3 emph] Doubled\n")
    (item,) = list(_markers.SESSION_RUNS.values())[-1][0]["items"]
    assert item["label"] == "Doubled" and "underline" not in str(item)


def test_hidden_emph_shows_nothing():
    assert EMPHASIS not in _calc("a = 3\nb = 2*a  #[emph hide]\n").cell_output


def test_a_mark_ahead_isnt_part_of_a_names_plain_text():
    from kilojoule.export._pdf import _hex_colors
    from kilojoule.rubric._plaintext import latex_to_text

    assert latex_to_text(UNKNOWN % "T_{2}" + " = 5") == "T₂ = 5"
    assert latex_to_text(DESIGN % "r_{p}") == "r_p"
    # the row-width measurement and the compile step write a color as LaTeX reads it
    assert _hex_colors(UNKNOWN % "x") == styles.for_latex(UNKNOWN % "x") and "#" not in _hex_colors(UNKNOWN % "x")
