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
    """Regression: matplotlib's inline backend auto-displays a still-open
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
    """Regression: a real course notebook cell that just builds a
    PropertyPlot and never calls .show() (relying on matplotlib's inline
    backend auto-displaying the still-open figure at cell-end) got a
    plain, uncaptioned image -- since that auto-display bypassed show()
    entirely. _ipython_display_ must render the same captioned HTML
    show() does.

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
    """A line drawn right to left used to be labeled at a point off the
    line (the endpoint swap assigned y1 twice and never set y2)."""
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
    """matplotlib draws a two-point line straight on screen; on a log axis the
    arrow used to be placed off that line (the y-scale check read the x-axis,
    and the log branch spaced both axes geometrically and dropped xA)."""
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
    """xcoor used to be ignored for a line of just two points."""
    ts = air.property_diagram(x="s", y="T")
    ts.ax.set_xlim(0, 2)
    ts.ax.set_ylim(0, 4)
    (line,) = ts.ax.plot([0, 2], [0, 4])
    arrow = ts.add_arrow(line, xcoor=0.5)
    assert arrow.xyann == pytest.approx((0.5, 1.0))


def test_labeling_an_empty_line_says_what_went_wrong(air):
    """A line none of whose points could be calculated used to fail with an
    IndexError from deep inside the arrow/label placement."""
    ts = air.property_diagram(x="s", y="T")
    (line,) = ts.ax.plot([], [])
    with pytest.raises(ValueError, match="has 0; .*verbose=True"):
        ts.label_line(line, "empty")


def test_labeling_a_line_outside_the_limits_says_so():
    """Limits set in other units than the diagram's (°C on a K axis) hide
    the line; the label error says so, instead of suggesting that no
    points could be calculated (ME321 refrigeration notebooks, 2026-12)."""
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
