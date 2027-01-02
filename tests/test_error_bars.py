"""Error bars on plotted points, bands on plotted curves

The bars are checked against the covariance of the points' values: whichever pair is drawn, the sum of
the two bars' outer products is that covariance.
"""

import logging
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

import kilojoule as kj
from kilojoule import _error_bars, formulas
from kilojoule._params import ParameterError, params
from kilojoule._uncertainty import _core
from kilojoule.units import Quantity


@pytest.fixture(autouse=True)
def _defaults():
    params.reset(user_file=False)
    yield
    params.reset(user_file=False)
    plt.close("all")


@pytest.fixture(scope="module")
def water():
    return kj.realfluid.Properties("Water")


@pytest.fixture
def ax():
    return plt.subplots()[1]


def bars_of(ax):
    return [line for line in ax.lines if line.get_label() == "_error bars"]


def bands_of(ax):
    return [c for c in ax.collections if isinstance(c, PolyCollection) and c.get_label() == "_uncertainty"]


def drawn(ax):
    """Each bar drawn on `ax` as its two ends, ``((x, y), (x, y))``"""
    found = []
    for line in bars_of(ax):
        x, y = line.get_data(orig=False)
        gaps = np.flatnonzero(np.isnan(x))
        for start, stop in zip([0, *(gaps[:-1] + 1)], gaps):
            found.append(((x[start], y[start]), (x[stop - 1], y[stop - 1])))
    return found


def reach(ax):
    """Half of each bar drawn on `ax`: how far it reaches in x and y"""
    return [((b[0] - a[0])/2, (b[1] - a[1])/2) for a, b in drawn(ax)]


def covariance(x, y):
    a, b = _core.spread_of(x), _core.spread_of(y)
    return float(_error_bars._covariance(a, b, ()))


# ------------------------------------------------------------------ the bars


def test_values_with_nothing_in_common_get_a_cross(ax):
    ax.plot(Quantity(3, "m", uncertainty=0.2), Quantity(5, "s", uncertainty=0.4), "o")
    assert np.array(sorted(np.abs(reach(ax)).tolist())) == pytest.approx(np.array([[0, 0.4], [0.2, 0]]))


def test_a_value_that_only_follows_the_other_gets_one_bar(ax):
    x = Quantity(3, "m", uncertainty=0.2)
    ax.plot(x, 2*x, "o")
    (dx, dy), = reach(ax)
    assert (abs(dx), dy/dx) == pytest.approx((0.2, 2))


@pytest.mark.parametrize("how", ["leaning", "cross"])
def test_the_bars_add_up_to_the_points_uncertainty(ax, how):
    x = Quantity(3, "m", uncertainty=0.2)
    y = 2*x + Quantity(1, "m", uncertainty=0.3)
    ax.plot(x, y, "o", error_bars=how)
    bars = np.array(reach(ax))
    found = bars.T @ bars
    assert found[0, 0] == pytest.approx(0.2**2) and found[1, 1] == pytest.approx(0.4**2 + 0.3**2)
    assert found[0, 1] == pytest.approx(covariance(x, y) if how == "leaning" else 0)


def test_the_value_with_fewer_causes_is_the_one_followed(ax):
    x = Quantity(3, "m", uncertainty=0.2)
    y = 2*x + Quantity(1, "m", uncertainty=0.3)
    ax.plot(x, y, "o")
    # y follows x: a bar that leans, and an upright one for the rest of y
    assert np.abs(reach(ax)) == pytest.approx(np.array([[0.2, 0.4], [0, 0.3]]))
    other = plt.subplots()[1]
    other.plot(y, x, "o")
    assert np.abs(reach(other)) == pytest.approx(np.array([[0.4, 0.2], [0.3, 0]]))


def test_an_ellipse_touches_one_uncertainty_each_way(ax):
    x = Quantity(3, "m", uncertainty=0.2)
    y = 2*x + Quantity(1, "m", uncertainty=0.3)
    ax.plot(x, y, "o", error_bars="ellipse")
    line, = bars_of(ax)
    across, up = line.get_data(orig=False)
    assert np.nanmax(across) - 3 == pytest.approx(0.2, rel=2e-3)
    assert np.nanmax(up) - 7 == pytest.approx(0.5, rel=2e-3)


def test_each_point_of_an_array_has_its_own(ax):
    x = Quantity([1, 2, 3], "m", uncertainty=[0.1, 0.0, 0.3])
    ax.plot(x, Quantity([4, 5, 6], "s"), "o")
    assert sorted(abs(dx) for dx, _ in reach(ax)) == pytest.approx([0.1, 0.3])
    # one worked out from the elements leans at each of them
    other = plt.subplots()[1]
    other.plot(x, x**2, "o")
    assert sorted(dy/dx for dx, dy in reach(other)) == pytest.approx([2, 6])


def test_a_list_of_quantities_is_plotted_as_an_array(ax):
    a = Quantity(3, "m", uncertainty=0.2)
    line, = ax.plot([a, (2*a).to("cm")], [a, 3*a], "o")
    assert line.get_xdata(orig=False).tolist() == pytest.approx([3, 6])
    assert np.abs(reach(ax)) == pytest.approx(np.array([[0.2, 0.2], [0.4, 0.6]]))


# ------------------------------------------------------------- how they're drawn


def test_they_go_with_the_points(ax):
    line, = ax.plot(Quantity(3, "m", uncertainty=0.2), Quantity(5, "s"), "o", color="red", zorder=5, label="design")
    bar, = bars_of(ax)
    assert bar.get_color() == "gray" and bar.get_zorder() < 5
    ax.legend()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["design"]
    # the axes make room for them
    assert ax.get_xlim()[0] < 2.8 and ax.get_xlim()[1] > 3.2


def test_what_matplotlib_returns_and_its_colors_are_unchanged(ax):
    x = Quantity(np.linspace(1, 2, 5), "m")
    y = x*Quantity(2, "", uncertainty=0.1)
    first, second = ax.plot(x, y, "o", x, 2*y, "-")
    third, = ax.plot(x, 3*y)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    assert [first.get_color(), second.get_color(), third.get_color()] == cycle[:3]


def test_other_units_move_them_too(ax):
    ax.plot(Quantity(3, "m", uncertainty=0.2), Quantity(5, "s"), "o")
    ax.xaxis.set_units(Quantity(1, "cm").units)
    assert np.abs(reach(ax)) == pytest.approx(np.array([[20, 0]]))


def test_a_bar_on_a_logarithmic_axis_ends_at_its_values():
    fig, ax = plt.subplots()
    ax.loglog(Quantity(10, "m", uncertainty=5), Quantity(5, "s"), "o")
    (a, b), = drawn(ax)
    assert sorted([a[0], b[0]]) == pytest.approx([5, 15])
    fig.canvas.draw()


def test_scatter_and_pyplot(ax):
    x, y = Quantity([1, 2], "m", uncertainty=0.1), Quantity([3, 4], "s", uncertainty=0.2)
    ax.scatter(x, y, color="green")
    assert len(reach(ax)) == 4
    plt.figure()
    plt.plot(x, y, "s")
    assert len(reach(plt.gca())) == 4


@pytest.mark.parametrize("plot", [
    lambda ax: ax.plot([1, 2], [3, 4], "o"),
    lambda ax: ax.plot(Quantity([1, 2], "m"), Quantity([3, 4], "s"), "o-"),
    lambda ax: ax.plot(Quantity(np.linspace(0, 1, 5), "m"), np.arange(5)),
    lambda ax: ax.scatter([1, 2], [3, 4]),
    lambda ax: ax.plot("day", "height", data={"day": [1, 2], "height": [3, 4]}),
    lambda ax: ax.plot(["a", "b"], [3, 4], "o"),
    lambda ax: ax.plot([]),
])
def test_exact_values_and_plain_numbers_are_left_alone(ax, plot):
    plot(ax)
    assert not bars_of(ax) and not bands_of(ax)
    assert len(ax.lines) <= 1


def test_three_dimensions_are_left_alone():
    ax = plt.figure().add_subplot(projection="3d")
    x = Quantity(3, "m", uncertainty=0.2)
    ax.plot([1, 2], [1, 2], [1, 2], "o")
    ax.scatter([1], [2], [3])
    assert x.uncertainty.magnitude == 0.2 and len(ax.lines) == 1


def test_a_failure_leaves_the_plot(ax, monkeypatch, caplog):
    monkeypatch.setattr(_error_bars, "moves", lambda *args: 1/0)
    with caplog.at_level(logging.DEBUG, logger="kilojoule._error_bars"):
        line, = ax.plot(Quantity(3, "m", uncertainty=0.2), Quantity(5, "s"), "o")
    assert line in ax.lines and "couldn't be drawn" in caplog.text


# ------------------------------------------------------------------ curves


def test_a_curve_gets_a_band(ax):
    x = Quantity(np.linspace(1, 2, 11), "m")
    line, = ax.plot(x, x*Quantity(2, "", uncertainty=0.1))
    band, = bands_of(ax)
    points = band.get_paths()[0].vertices
    at_two = points[np.isclose(points[:, 0], 2)][:, 1]
    assert (at_two.min(), at_two.max()) == pytest.approx((3.8, 4.2))
    assert not bars_of(ax) and band.get_zorder() < line.get_zorder()


def test_an_error_along_the_curve_does_not_widen_it(ax):
    # one diameter for the whole curve's scale: the curve y = x² is the same whatever it is
    x = Quantity(np.linspace(1, 2, 201), "")*Quantity(3, "m", uncertainty=0.2)
    ax.plot(x, x**2)
    for band in bands_of(ax):
        points = band.get_paths()[0].vertices
        inside = (points[:, 0] > 3.2) & (points[:, 0] < 5.8)
        assert np.abs(points[inside, 1] - points[inside, 0]**2).max() < 0.01
    # the uncertainty of y alone is ± 2·x·u(x), over 4 at the end
    assert (x**2).uncertainty.magnitude[-1] > 4


def test_a_curve_that_goes_up_and_down_gets_a_level_band(ax):
    y = Quantity(np.linspace(0, 3, 21), "m")
    x = (y - Quantity(1.5, "m", exact=True))**2*Quantity(1, "", uncertainty=0.1)
    ax.plot(x, y)
    band, = bands_of(ax)
    points = band.get_paths()[0].vertices
    at_top = points[np.isclose(points[:, 1], 3)][:, 0]
    assert (at_top.min(), at_top.max()) == pytest.approx((2.25*0.9, 2.25*1.1))


def test_a_loop_gets_none(ax):
    angle = np.linspace(0, 2*np.pi, 50)
    r = Quantity(2, "m", uncertainty=0.1)
    ax.plot(r*np.cos(angle), r*np.sin(angle))
    assert not bands_of(ax) and not bars_of(ax)


def test_marks_on_some_of_a_curves_points_leave_it_a_curve(ax):
    x = Quantity(np.linspace(1, 2, 11), "m")
    y = x*Quantity(2, "", uncertainty=0.1)
    ax.plot(x, y, "o-", markevery=5)
    assert len(bands_of(ax)) == 1 and not bars_of(ax)
    ax.plot(x, y, "o-")
    assert len(bands_of(ax)) == 1 and len(bars_of(ax)) == 1


# ------------------------------------------------------------ choosing the style


def test_the_setting(ax):
    x, y = Quantity(3, "m", uncertainty=0.2), Quantity(5, "s", uncertainty=0.4)
    kj.params["display.error_bars"] = "ellipse"
    ax.plot(x, y, "o")
    assert len(bars_of(ax)[0].get_xdata()) > 60
    kj.setup("thermo", display={"error_bars": "hide"}, quiet=True)
    hidden = plt.subplots()[1]
    hidden.plot(x, y, "o")
    curve = Quantity(np.linspace(1, 2, 5), "m")*Quantity(2, "", uncertainty=0.1)
    hidden_curve = plt.subplots()[1]
    hidden_curve.plot(np.arange(5), curve)
    assert not bars_of(hidden) and not bands_of(hidden_curve)
    # one plot can still ask for them
    hidden.plot(x, y, "o", error_bars=True)
    assert len(reach(hidden)) == 2
    with pytest.raises(ParameterError):
        kj.params["display.error_bars"] = "wobbly"


def test_a_plots_own_style(ax):
    x, y = Quantity(3, "m", uncertainty=0.2), Quantity(5, "s", uncertainty=0.4)
    ax.plot(x, y, "o", error_bars=False)
    ax.scatter(x, y, error_bars="hide")
    assert not bars_of(ax)
    with pytest.raises(ValueError, match="'leaning', 'cross', 'ellipse' or 'hide'"):
        ax.plot(x, y, "o", error_bars="wobbly")
    assert len(ax.lines) == 1  # said before anything is drawn


def test_how_they_look(ax):
    x, y = Quantity([1, 2], "m", uncertainty=0.1), Quantity([3, 4], "s", uncertainty=0.2)

    def look(**style):
        ax.plot(x, y, "o", color="blue", error_bar_style=style)
        bar = bars_of(ax)[-1]
        return bar.get_color(), bar.get_linewidth(), bar.get_linestyle()

    assert look() == ("gray", 1.25, "-")
    assert look(color="red") == ("red", 1.25, "-")  # the rest as it was
    assert look(color="match", linewidth=2, linestyle=":") == ("blue", 2, ":")
    # the setting, and one plot's over it
    kj.params["display.error_bar_style"] = {"color": "match"}
    assert look() == ("blue", 1.25, "-")
    kj.setup("thermo", display={"error_bar_style": {"linewidth": 3}}, quiet=True)
    assert look() == ("gray", 3, "-") and look(color="red") == ("red", 3, "-")
    # a scatter's own color, and gray where each point has one
    ax.scatter(x, y, color="green", error_bar_style={"color": "match"})
    assert bars_of(ax)[-1].get_color() == pytest.approx(matplotlib.colors.to_rgb("green"))
    ax.scatter(x, y, c=[1, 2], error_bar_style={"color": "match"})
    assert bars_of(ax)[-1].get_color() == "gray"


def test_without_color_the_settings_is_gray_and_a_plots_own_is_kept(ax):
    x = Quantity([1, 2], "m", uncertainty=0.1)
    kj.params["display.no_color"] = True
    for color, drawn_in in (("red", "gray"), ((0, 0, 1), "gray"), ("0.3", "0.3"), ("black", "black")):
        kj.params["display.error_bar_style"] = {"color": color}
        ax.plot(x, 2*x, "o")
        assert bars_of(ax)[-1].get_color() == drawn_in
        assert kj.params["display.error_bar_style"]["color"] == color
    ax.plot(x, 2*x, "o", error_bar_style={"color": "red"})
    assert bars_of(ax)[-1].get_color() == "red"
    assert {bar.get_linestyle() for bar in bars_of(ax)} == {"-"}  # none of the dashes lines get in turn


def test_a_band_keeps_its_curves_color(ax):
    x = Quantity(np.linspace(1, 2, 5), "m")
    ax.plot(x, x*Quantity(2, "", uncertainty=0.1), color="blue", error_bar_style={"color": "red"})
    assert bands_of(ax)[0].get_facecolor()[0, :3] == pytest.approx(matplotlib.colors.to_rgb("blue"))


@pytest.mark.parametrize("style, message", [
    ({"color": "reddish"}, "reddish"),
    ({"width": 2}, "takes color, linewidth, linestyle, alpha, not width"),
    ({"linestyle": "wavy"}, "wavy"),
    ({"alpha": 3}, "alpha"),
    ("red", "is a dict of Matplotlib keywords"),
])
def test_a_look_that_cannot_be_used_is_said_so(ax, style, message):
    x = Quantity(3, "m", uncertainty=0.2)
    with pytest.raises((TypeError, ValueError), match=message):
        ax.plot(x, x, "o", error_bar_style=style)
    assert not ax.lines
    with pytest.raises(ParameterError, match=message):
        kj.params["display.error_bar_style"] = style
    assert kj.params["display.error_bar_style"] == {"color": "gray", "linewidth": 1.25}


@pytest.mark.parametrize("choice, part", [("separate", 0.25), ("combined", 0.25), ("off", 0)])
def test_a_correlations_own_uncertainty_is_in_bars_and_bands(ax, choice, part):
    params["uncertainty.correlations"] = choice
    Re = Quantity(np.linspace(2e4, 8e4, 7), "", exact=True)
    Nu = formulas.dittus_boelter(Re_D=Re, Pr=Quantity(0.7, "", exact=True), process="heating")  # good to 25 %
    ax.plot(Re, Nu, "o")
    assert [y for _, y in reach(ax)] == pytest.approx(list(part*Nu.magnitude) if part else [])
    ax.plot(Re, Nu)
    assert len(bands_of(ax)) == (1 if part else 0)


def test_nothing_is_drawn_while_uncertainty_is_off(ax):
    x = Quantity(3, "m", uncertainty=0.2)
    with _core.untracked():
        ax.plot(x, x, "o")
    assert not bars_of(ax)


# ------------------------------------------------------------- property diagrams


def saturated(water, quality=0):
    p = Quantity(100, "kPa", uncertainty=5)
    return water.s(p=p, x=quality), water.T(p=p, x=quality)


@pytest.mark.parametrize("quality", [0, 1])
def test_a_saturated_states_bar_lies_along_the_saturation_line(water, quality):
    diagram = water.Ts_diagram()
    diagram.plot_point(*saturated(water, quality))
    bars = reach(diagram.ax)
    dx, dy = max(bars, key=lambda bar: abs(bar[1]))
    low, high = (Quantity(p, "kPa") for p in (99, 101))
    slope = ((water.T(p=high, x=quality) - water.T(p=low, x=quality)).magnitude
             / (water.s(p=high, x=quality) - water.s(p=low, x=quality)).magnitude)
    assert dy/dx == pytest.approx(slope, rel=0.01)


def test_a_diagrams_style_and_a_points(water):
    point = saturated(water)
    crossed = water.Ts_diagram(error_bars="cross")
    crossed.plot_point(*point)
    assert all(0 in bar for bar in np.round(reach(crossed.ax), 12).tolist())
    crossed.plot_point(*point, error_bars="ellipse")
    assert len(bars_of(crossed.ax)[-1].get_xdata()) > 60
    crossed.plot_point(*point, error_bars=False)
    assert len(bars_of(crossed.ax)) == 2
    crossed.plot(*point, "o")
    assert all(0 in bar for bar in np.round(reach(crossed.ax)[-2:], 12).tolist())
    red = water.Ts_diagram(error_bar_style={"color": "red"})
    red.plot_point(*point)
    red.plot_point(*point, error_bar_style={"linewidth": 4})
    red.plot(*point, "o", error_bar_style={"color": "match"}, color="blue")
    assert [(bar.get_color(), bar.get_linewidth()) for bar in bars_of(red.ax)] == [
        ("red", 1.25), ("red", 4), ("blue", 1.25)]
    hidden = water.Ts_diagram(error_bars=False)
    hidden.plot_point(*point)
    assert not bars_of(hidden.ax)
    with pytest.raises(ValueError, match="error_bars="):
        water.Ts_diagram(error_bars="wobbly")


def test_states_and_a_psychrometric_chart(water):
    states = kj.QuantityTable()
    p = Quantity(100, "kPa", uncertainty=5)
    states[1, "s"], states[1, "T"] = water.s(p=p, x=0), water.T(p=p, x=0)
    diagram = water.Ts_diagram()
    diagram.plot_state(states[1])
    assert len(bars_of(diagram.ax)) == 1
    diagram.plot_state(states[1], error_bars="hide")
    assert len(bars_of(diagram.ax)) == 1
    air = kj.humidair.Properties()
    T, phi = Quantity(25, "degC", uncertainty=1), Quantity(0.5, "", uncertainty=0.05)
    chart = air.psychrometric_chart()
    chart.plot_point(T, air.omega(T=T, rel_hum=phi))
    assert air.psychrometric_chart(error_bar_style={"color": "red"}).error_bar_style
    # humidity ratio follows temperature along the line of constant relative humidity
    dx, dy = max(reach(chart.ax), key=lambda bar: abs(bar[0]))
    step = Quantity(1, "delta_degC")
    exact = Quantity(25, "degC")
    slope = (air.omega(T=exact + step, rel_hum=0.5) - air.omega(T=exact - step, rel_hum=0.5)).magnitude/2
    assert dy/dx == pytest.approx(slope, rel=0.02)
