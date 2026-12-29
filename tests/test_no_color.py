"""Tests for ``display.no_color``: what kiloJoule draws has no hue in it,
and what a color told apart is still told apart"""

import re

import matplotlib
import matplotlib.pyplot as plt
import pytest
from matplotlib.colors import to_rgb

import kilojoule as kj
from kilojoule import Quantity, Style, params, styles
from kilojoule.display import Calculations

NUSSELT = 'Nubar_D = kj.formulas.dittus_boelter(Re_D=Re_D, Pr=Pr, process="heating") #[show=ru]'
GRAYS = {"black", "gray", "white", "darkgray", "lightgray"}


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    yield
    params.reset(user_file=False)
    plt.close("all")


def _run(source, **kwargs):
    namespace = {"Quantity": Quantity, "kj": kj, "Re_D": Quantity(5.00e4, ""), "Pr": Quantity(0.705, "")}
    return Calculations(namespace=namespace, input_string=source, **kwargs).cell_output


def _is_gray(color):
    r, g, b = to_rgb(color)
    return r == g == b


def _hues(text):
    """The colors in LaTeX or HTML that aren't grays"""
    found = re.findall(r"\\color(?:box)?\{([^{}]*)\}|(?<![\w-])color: ([^;\"]*)", text)
    return [c for pair in found for c in pair if c and c not in GRAYS and not _is_gray(c)]


def test_it_is_off_until_asked_for():
    assert params["display.no_color"] is False
    assert _hues(_run(NUSSELT))


def test_setup_turns_it_on_and_running_setup_again_off():
    kj.setup("thermo", display={"no_color": True}, quiet=True)
    assert styles.no_color
    kj.setup("thermo", quiet=True)
    assert not styles.no_color


@pytest.mark.parametrize("name", styles.DIGIT_STYLES)
def test_no_digit_style_has_a_hue(name):
    with params.context(display={"no_color": True, "digit_style": name}):
        assert not _hues(_run(NUSSELT))


def test_a_correlations_digits_are_underlined_and_the_inputs_gray():
    with params.context(display={"no_color": True}):
        assert r"1\underline{14}{\color{gray}{.86}}" in _run(NUSSELT)
        # a cell's own colors too, and the two parts still differ
        assert r"1\underline{14}{\color{gray}{.86}}" in _run(NUSSELT, digit_style="matched,blue,red")


def test_an_unknown_and_a_design_variable_differ_by_their_marks():
    with params.context(display={"no_color": True}):
        unknown, design = styles.style("unknown"), styles.style("design")
    assert (unknown.mark, design.mark) == ("filled circle", "filled diamond")
    assert unknown.mark_color is design.mark_color is None


@pytest.mark.parametrize("given, shown", [
    (Style("red"), Style(decoration="underline")),
    (Style("#CC5F14"), Style(decoration="underline")),
    (Style("red", "boxed"), Style(decoration="boxed")),
    (Style("teal", mark="check"), Style(mark="check")),
    (Style("yellow", "shaded"), Style(decoration="shaded")),
    (Style("gray", size="small"), Style("gray", size="small")),
    (Style("#A6A6A6"), Style("#A6A6A6")),
    (Style(), Style()),
])
def test_a_style_without_its_color(given, shown):
    assert given.without_color() == shown


def test_your_own_style_loses_its_color_too():
    with params.context(display={"no_color": True}, styles={"known": {"color": "teal"}}):
        assert styles.apply("known", "x") == r"\underline{x}"
    assert params["styles.known"] == Style()


@pytest.mark.parametrize("setting", [{"digit_style": "underline"}, {"no_color": True}])
def test_a_table_underlines_the_digits_only_a_correlation_reaches(setting):
    table = kj.organization.QuantityTable({"T": "K"})
    table.dict["T"][1] = kj.formulas.dittus_boelter(
        Re_D=Quantity(5.00e4, ""), Pr=Quantity(0.705, ""), process="heating")*Quantity(1, "K")
    with params.context(display=setting):
        shown = table.display(show=False)
    assert re.search(r'<span style="text-decoration: underline">[\d.]+</span>', shown)
    assert not _hues(shown)


def test_plot_lines_are_gray_and_differ_by_their_dashes():
    before = matplotlib.rcParams["axes.prop_cycle"]
    with params.context(display={"no_color": True}):
        _, ax = plt.subplots()
        lines = [ax.plot([0, 1], [i, i])[0] for i in range(8)]
        assert all(_is_gray(line.get_color()) for line in lines)
        assert len({(line.get_color(), line.get_linestyle()) for line in lines}) == 8
        assert len({line.get_linestyle() for line in lines[:4]}) == 4
        bars = [ax.bar([i], [1])[0].get_facecolor() for i in range(4)]
        assert len(set(bars)) == 4
    assert matplotlib.rcParams["axes.prop_cycle"] == before


def test_your_own_matplotlib_settings_win():
    from cycler import cycler

    mine = cycler(color=["red"])
    with params.context(display={"no_color": True}, matplotlib={"axes.prop_cycle": mine}):
        assert matplotlib.rcParams["axes.prop_cycle"] == mine


def test_the_figure_style_has_grays_and_gets_its_colors_back():
    fs = kj.figures
    tokens = lambda: [*fs.ROLE.values(), *fs.SERIES, *(m["fill"] for m in fs.MATERIALS.values()),
                      *(c for c in fs.FLUID.values() if c != "none")]
    before = tokens()
    with params.context(display={"no_color": True}):
        assert all(_is_gray(c) for c in tokens())
        assert set(fs._NO_COLOR["MATERIALS"]) == set(fs.MATERIALS)
        assert fs.FLUID["hot"] != fs.FLUID["cold"]
    assert tokens() == before


def test_an_optimizers_plot_has_no_hue():
    import base64
    import io

    from PIL import Image

    source = ("x = kj.Design(bounds=(0, 4))\nn = kj.Design(values=[1, 2, 3])\n"
              "y = n*x*(4 - x)\nkj.maximize(y) #[plot]")
    shown = {}
    for off in (False, True):
        with params.context(display={"no_color": off}):
            shown[off] = _run(source)
    for off, output in shown.items():
        image = Image.open(io.BytesIO(base64.b64decode(re.search(r"base64,([^\"]+)", output)[1]))).convert("RGB")
        gray = all(r == g == b for _, (r, g, b) in image.getcolors(10**6))
        assert gray is off


def test_kilojoules_own_lines_stay_solid():
    """A line with a color of its own would still take the cycle's dashes"""
    fs = kj.figures
    with params.context(display={"no_color": True}):
        fs.use_style()
        _, ax = fs.canvas(6, 4)
        fs.sun(ax, (1, 1))
        fs.radiation_arrow(ax, (2, 1), (5, 1))
        fs.center_mark(ax, (3, 3), 0.5)
        plot = kj.realfluid.Properties("water").Ts_diagram()
        for i in range(5):
            plot._plot_straight_line(
                x1=Quantity(1 + i, plot.x_units), y1=Quantity(50, plot.y_units),
                x2=Quantity(2 + i, plot.x_units), y2=Quantity(90, plot.y_units), color="black")
        drawn = plot.ax.lines[-5:]
    assert {line.get_linestyle() for line in [*ax.lines, *drawn]} == {"-"}


def test_a_temperature_map_is_gray():
    grid = kj.conduction.Grid(width=Quantity(40, "mm"), height=Quantity(20, "mm"), dx=Quantity(10, "mm"),
                              k=Quantity(1, "W/m/K"))
    grid.fix(Quantity(400, "K"), "left")
    grid.fix(Quantity(300, "K"), "right")
    grid.solve()
    assert grid.plot().collections[0].get_cmap().name == "inferno"
    with params.context(display={"no_color": True}):
        assert grid.plot().collections[0].get_cmap().name == "gray"
        assert grid.plot(cmap="viridis").collections[0].get_cmap().name == "viridis"
