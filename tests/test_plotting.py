# -*- coding: utf-8 -*-
"""Tests for PropertyPlot's captioned-figure support (kilojoule.plotting):
a caption option, a sensible default derived from the plotted properties,
and that caption showing up as both the <figcaption> and the image's alt
text in the HTML PropertyPlot.show() displays."""

import matplotlib

matplotlib.use("Agg")  # headless -- no display server needed for these tests

import pytest

from kilojoule.idealgas import Properties
from kilojoule.plotting import _property_name


@pytest.fixture(scope="module")
def air():
    return Properties("Air")


@pytest.fixture
def captured_html(monkeypatch):
    """Capture whatever kilojoule.plotting.mpldisplay() is called with,
    instead of actually displaying it."""
    import kilojoule.plotting as plotting_mod

    captured = []
    monkeypatch.setattr(plotting_mod, "mpldisplay", lambda obj: captured.append(obj))
    return captured


@pytest.mark.parametrize(
    "axis, units, sweep",
    [("x", "degC", (20, 200)), ("y", "degF", (70, 400))],
)
def test_plot_iso_line_sweeps_offset_temperature_axis(air, axis, units, sweep):
    """pint >= 0.26 refuses ``array * ureg("degC")``; the swept range has
    to be built as ``Quantity(array, units)`` or no line gets drawn (the
    psychrometric chart's °F axis failed this way)."""
    from kilojoule.units import Quantity

    if axis == "x":
        diagram = air.property_diagram(x="T", y="h", x_units=units)
    else:
        diagram = air.property_diagram(x="h", y="T", y_units=units)
    lo, hi = (Quantity(v, units) for v in sweep)
    (line,) = diagram.plot_iso_line(
        iso_symb="p",
        iso_value=Quantity(1, "atm"),
        **{f"{axis}_range": [lo, hi]},
        n_points=5,
    )
    temps = line.get_xdata() if axis == "x" else line.get_ydata()
    temps = getattr(temps, "magnitude", temps)
    assert len(temps) == 5
    assert temps[0] == pytest.approx(sweep[0])
    assert temps[-1] == pytest.approx(sweep[1])


def test_property_name_looks_up_known_symbols():
    assert _property_name("T") == "Temperature"


def test_property_name_falls_back_to_symbol_for_unknown():
    assert _property_name("not_a_real_symbol") == "not_a_real_symbol"


def test_default_caption_names_axes_and_fluid(air):
    pV = air.property_diagram(x="Vol", y="p")
    caption = pV.default_caption()
    assert "Pressure" in caption
    assert "Volume" in caption
    assert "Air" in caption


def test_show_uses_default_caption_in_figcaption_and_alt(air, captured_html):
    pV = air.property_diagram(x="Vol", y="p")
    pV.show()
    assert len(captured_html) == 1
    html = captured_html[0].data
    expected = pV.default_caption()
    assert f"<figcaption>{expected}</figcaption>" in html
    assert f'alt="{expected}"' in html
    assert "<figure" in html and "<img" in html


def test_show_uses_explicit_caption_from_init(air, captured_html):
    pV = air.property_diagram(x="Vol", y="p", caption="Custom Init Caption")
    pV.show()
    html = captured_html[0].data
    assert "<figcaption>Custom Init Caption</figcaption>" in html
    assert 'alt="Custom Init Caption"' in html


def test_show_argument_overrides_init_caption(air, captured_html):
    pV = air.property_diagram(x="Vol", y="p", caption="From Init")
    pV.show(caption="From Show Call")
    html = captured_html[0].data
    assert "From Show Call" in html
    assert "From Init" not in html


def test_show_escapes_caption_html_entities(air, captured_html):
    pV = air.property_diagram(x="Vol", y="p", caption="A & B")
    pV.show()
    html = captured_html[0].data
    assert "A &amp; B" in html
    assert "A & B" not in html  # raw ampersand must not appear unescaped


def test_show_closes_figure_to_avoid_duplicate_auto_display(air, captured_html):
    """matplotlib's inline backend auto-displays a still-open
    figure a second time at cell-end. show() must close its figure so only
    the captioned HTML version above is ever shown."""
    import matplotlib.pyplot as plt

    pV = air.property_diagram(x="Vol", y="p")
    pV.show()
    assert not plt.fignum_exists(pV.fig.number)


def test_figure_has_ipython_display_hook_wired_to_auto_display(air):
    """The figure's own _ipython_display_ is what IPython/matplotlib's
    inline backend checks *before* any registered type-based formatter
    (the one that would otherwise show a plain, uncaptioned image) --
    see matplotlib_inline.backend_inline.show(), which auto-displays
    every still-open figure at cell-end via IPython.display.display(),
    regardless of whether the user ever called .show() themselves."""
    pV = air.property_diagram(x="Vol", y="p")
    assert pV.fig._ipython_display_ == pV._auto_display


def test_figure_auto_display_shows_captioned_html_without_explicit_show(air, captured_html):
    """A cell that builds a PropertyPlot and never calls .show() relies on
    matplotlib's inline backend, which displays the still-open figure at the
    end of the cell without going through show(). _ipython_display_ must
    render the same captioned HTML show() does.

    Calls the hook directly rather than through IPython.display.display()
    -- display() only dispatches to _ipython_display_ when a live
    IPython kernel is running, which a plain pytest process isn't; the
    real dispatch path is exercised end-to-end by re-executing an actual
    notebook against a real kernel (see the manual verification for this
    fix)."""
    import matplotlib.pyplot as plt

    pV = air.property_diagram(x="Vol", y="p")
    pV.fig._ipython_display_()

    assert len(captured_html) == 1
    html = captured_html[0].data
    expected = pV.default_caption()
    assert f"<figcaption>{expected}</figcaption>" in html
    assert "<figure" in html and "<img" in html
    assert not plt.fignum_exists(pV.fig.number)  # closed, same as show()


def test_figure_auto_display_uses_explicit_caption(air, captured_html):
    pV = air.property_diagram(x="Vol", y="p", caption="Auto Display Caption")
    pV.fig._ipython_display_()
    html = captured_html[0].data
    assert "<figcaption>Auto Display Caption</figcaption>" in html


@pytest.mark.parametrize("reverse", [False, True])
def test_label_line_sits_on_the_line_and_follows_its_slope(air, reverse):
    """A line drawn right to left is labeled on the line too: swapping its
    endpoints has to swap both coordinates."""
    import numpy as np

    pT = air.property_diagram(x="s", y="T")
    pT.ax.set_xlim(0, 3)
    pT.ax.set_ylim(0, 10)
    x = np.linspace(1, 2, 50)
    if reverse:
        x = x[::-1]
    (line,) = pT.ax.plot(x, 3 * x)
    text = pT.label_line(line, "L", pos=0.5, labelprops={"va": "center", "ha": "center"})
    x_label, y_label = text.xy
    assert y_label == pytest.approx(3 * x_label)  # on the line
    start, end = pT.ax.transData.transform([(1, 3), (2, 6)])
    run, rise = end - start
    assert text.get_rotation() == pytest.approx(np.degrees(np.arctan2(rise, run)))


def _on_screen(ax, *points):
    import numpy as np

    return ax.transData.transform(np.array(points, dtype=float))


@pytest.mark.parametrize("xscale, yscale", [("linear", "log"), ("log", "linear"), ("log", "log")])
def test_arrow_on_a_two_point_line_sits_halfway_along_it_on_screen(air, xscale, yscale):
    """matplotlib draws a two-point line straight on screen, so on a log axis
    the arrow's place is halfway in the logarithm, for each axis by its own
    scale."""
    import numpy as np

    ph = air.property_diagram(x="s", y="T")
    ph.ax.set_xscale(xscale)
    ph.ax.set_yscale(yscale)
    ph.ax.set_xlim(0.5, 200)
    ph.ax.set_ylim(0.5, 2000)
    (line,) = ph.ax.plot([1, 100], [1000, 2])
    arrow = ph.add_arrow(line, pos=0.5)
    start, end, tail, head = _on_screen(ph.ax, (1, 1000), (100, 2), arrow.xyann, arrow.xy)
    along = end - start
    for point in (tail, head):  # both ends of the arrow are on the drawn line
        offset = point - start
        off_line = along[0] * offset[1] - along[1] * offset[0]
        assert abs(off_line) / np.hypot(*along) < 1e-6  # pixels
    assert np.dot(tail - start, along) / np.dot(along, along) == pytest.approx(0.5, abs=0.01)
    assert np.dot(head - tail, along) > 0  # pointing from the first point to the second


def test_pos_on_a_log_y_axis_counts_decades(air):
    """On a log y-axis, pos=0.5 along a line that mostly climbs falls halfway
    across its decades (not halfway between its y values)."""
    import numpy as np

    ph = air.property_diagram(x="s", y="T")
    ph.ax.set_yscale("log")
    ph.ax.set_xlim(0, 3)
    ph.ax.set_ylim(1, 1000)
    (line,) = ph.ax.plot(np.linspace(1, 2, 61), np.geomspace(1, 1000, 61))
    arrow = ph.add_arrow(line, pos=0.5)
    assert arrow.xyann[1] == pytest.approx(np.sqrt(1000), rel=0.1)


def test_xcoor_places_the_arrow_on_a_two_point_line(air):
    """xcoor works for a line of just two points, which has none between."""
    ts = air.property_diagram(x="s", y="T")
    ts.ax.set_xlim(0, 2)
    ts.ax.set_ylim(0, 4)
    (line,) = ts.ax.plot([0, 2], [0, 4])
    arrow = ts.add_arrow(line, xcoor=0.5)
    assert arrow.xyann == pytest.approx((0.5, 1.0))


def test_labeling_an_empty_line_says_what_went_wrong(air):
    """A line none of whose points could be calculated is an error that says
    so, not an IndexError from inside the arrow/label placement."""
    ts = air.property_diagram(x="s", y="T")
    (line,) = ts.ax.plot([], [])
    with pytest.raises(ValueError, match="has 0; .*verbose=True"):
        ts.label_line(line, "empty")


def test_labeling_a_line_outside_the_limits_says_so():
    """Limits set in other units than the diagram's (°C on a K axis) hide
    the line; the label error says so, instead of suggesting that no
    points could be calculated."""
    from kilojoule.realfluid import Properties as RealFluid
    from kilojoule.units import Quantity

    r134a = RealFluid("R134a", unit_system="kSI")
    ts = r134a.Ts_diagram()
    ts.ax.set_ylim(bottom=-30, top=80)  # meant as °C; the axis is in K
    with pytest.raises(ValueError, match=r"T = -12 °C line is outside the diagram .*T from -30 K to 80 K"):
        ts.plot_isotherm(Quantity(-12, "degC"), label="$T_L$")
    ts.ax.set_ylim(bottom=243.15, top=353.15)
    ts.plot_isotherm(Quantity(-12, "degC"), label="$T_L$")


@pytest.mark.parametrize("diagram, method, value", [
    ("Ts_diagram", "plot_isobar", (1, "MPa")),
    ("pv_diagram", "plot_isotherm", (200, "degC")),
])
def test_a_line_through_the_dome_is_drawn_once_without_doubling_back(diagram, method, value):
    """The pieces on either side of the phase change were joined twice, so
    the line jumped from its end back to the dome, and each piece was left
    on the diagram under the joined line."""
    import numpy as np
    from kilojoule.realfluid import Properties as RealFluid
    from kilojoule.units import Quantity

    plot = getattr(RealFluid("Water", unit_system="kSI_C"), diagram)()
    before = len(plot.ax.lines)
    line = getattr(plot, method)(Quantity(*value))
    assert plot.ax.lines[before:] == [line]
    assert np.all(np.diff(np.asarray(line.get_xdata(), float)) >= 0)
    # nothing left out between the first point and the last
    on_screen = plot.ax.transData.transform(line.get_xydata())
    width = plot.ax.get_window_extent().width
    assert np.max(np.diff(on_screen[:, 0])) < 0.1 * width


def test_trimming_keeps_a_line_that_leaves_the_limits_and_comes_back(air):
    ts = air.property_diagram(x="s", y="T")
    (line,) = ts.ax.plot([0, 1, 2, 3, 4, 5, 6], [9, 1, 5, 5, 5, 1, 9])
    ts._trim_line2D_data(line, [0, 6, 0, 2], extend=False)
    assert list(line.get_xdata()) == [1, 2, 3, 4, 5]


@pytest.fixture(autouse=True)
def figures_closed():
    """Each test's figures are closed after it, so they don't add up."""
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture(scope="module")
def water():
    from kilojoule.realfluid import Properties as RealFluid

    return RealFluid("Water", unit_system="kSI_C")


def test_plot_states_takes_a_slice_of_the_states_table(air):
    """``slice(1, 2)`` marks the states ``kj.states[1:2]`` gives."""
    import kilojoule as kj
    from kilojoule.units import Quantity

    try:
        for state, (T, s) in {"slice 1": (300, 1.0), "slice 2": (400, 2.0)}.items():
            kj.states[state, "T"], kj.states[state, "s"] = Quantity(T, "K"), Quantity(s, "kJ/kg/K")
        ts = air.property_diagram(x="s", y="T")
        ts.plot_states(slice("slice 1", "slice 2"))
        assert [text.get_text() for text in ts.ax.texts] == ["slice 1", "slice 2"]
    finally:
        for state in ("slice 1", "slice 2"):
            del kj.states[state]


@pytest.mark.parametrize("diagram", ["Ts_diagram", "pv_diagram", "Tv_diagram", "hs_diagram", "ph_diagram", "pT_diagram"])
def test_saturation_false_leaves_out_the_dome(water, diagram):
    assert len(getattr(water, diagram)(saturation=False).ax.lines) == 0
    assert len(getattr(water, diagram)().ax.lines) == 2


def test_an_isotherm_on_a_ph_diagram_is_swept_across_pressure(water):
    """No state is looked up by T and h, so the line is found from T and p:
    superheated vapor below the saturation pressure, level through the
    dome, and compressed liquid above."""
    import numpy as np
    from kilojoule.units import Quantity

    T = Quantity(200, "degC")
    ph = water.ph_diagram()
    h, p = ph.plot_isotherm(T).get_xydata().T
    assert len(h) > 100
    p_sat, h_f, h_g = (float(value.magnitude) for value in (water.p(T=T, x=0), water.h(T=T, x=0), water.h(T=T, x=1)))
    vapor, liquid = np.flatnonzero(p < p_sat)[-1], np.flatnonzero(p > p_sat)[0]
    assert liquid == vapor + 1
    assert (h[vapor], p[vapor]) == pytest.approx((h_g, p_sat), rel=1e-3)
    assert (h[liquid], p[liquid]) == pytest.approx((h_f, p_sat), rel=1e-3)


@pytest.mark.parametrize("diagram, method, value", [
    ("pv_diagram", "plot_isotherm", (200, "degC")),
    ("Ts_diagram", "plot_isochor", (0.1, "m^3/kg")),
    ("Tv_diagram", "plot_isobar", (1, "MPa")),
])
def test_a_line_past_the_end_of_the_data_does_not_warn(water, diagram, method, value):
    """A line is swept to the edge of the axes, past the fluid's highest
    pressure or temperature; a lookup of the user's own there still warns."""
    import warnings

    from kilojoule.common import OutOfRangeWarning
    from kilojoule.units import Quantity

    plot = getattr(water, diagram)()
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        getattr(plot, method)(Quantity(*value))
    assert not [w for w in found if issubclass(w.category, OutOfRangeWarning)]
    with pytest.warns(OutOfRangeWarning):
        water.h(T=Quantity(2500, "K"), p=Quantity(1, "MPa"))


def test_plot_saturation_lines_passes_its_keywords_on(water):
    ts = water.property_diagram(x="s", y="T", saturation=False)
    ts.plot_saturation_lines(linestyle=":")
    assert [line.get_linestyle() for line in ts.ax.lines] == [":", ":"]


@pytest.mark.parametrize("method, value, label", [
    ("plot_isobar", (1, "MPa"), "1 MPa"),
    ("plot_isochor", (0.1, "m^3/kg"), "0.1 m³/kg"),
    ("plot_isotherm", (-12, "degC"), "−12 °C"),
])
def test_the_default_label_of_a_line_is_its_value_with_upright_units(water, method, value, label):
    """Not math, which sets the unit in italics with no space before it,
    and not with the uncertainty a value written with a decimal point has."""
    from kilojoule.units import Quantity

    ts = water.Ts_diagram()
    ts.ax.set_ylim(-50, 400)  # in °C, as the fluid's unit system has it
    getattr(ts, method)(Quantity(*value))
    assert [text.get_text() for text in ts.ax.texts] == [label]


@pytest.mark.parametrize("method, what", [
    ("plot_critical_point", "critical point"),
    ("plot_triple_point", "triple point"),
    ("plot_saturation_lines", "saturation lines"),
])
def test_an_ideal_gas_diagram_says_it_has_no_phase_change(air, method, what):
    with pytest.raises(ValueError, match=f"has no {what}: only a real fluid's diagram"):
        getattr(air.Ts_diagram(), method)()


def test_a_line_with_no_phase_change_inside_reversed_limits_is_swept_once(water, caplog):
    """With the x axis reversed no piece of the line lies on either side
    of the dome, and the line is swept across the whole axis."""
    import logging

    from kilojoule.units import Quantity

    ts = water.Ts_diagram()
    ts.ax.invert_xaxis()
    with caplog.at_level(logging.DEBUG, logger="kilojoule.plotting"):
        line = ts.plot_isobar(Quantity(1, "MPa"), label=False, preserve_limits=False)
    assert len(line.get_xdata()) > 90  # of 100: the few left of the liquid's lowest entropy have no state
    assert "plotting across the x-axis instead" not in caplog.text
