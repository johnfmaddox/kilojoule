# -*- coding: utf-8 -*-
"""Tests for kilojoule.figures, the figure style"""

import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
import schemdraw
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch

import kilojoule as kj
from kilojoule import figures as fs
from kilojoule import fonts
from kilojoule.schemdraw import thermo
from kilojoule.units import Quantity


@pytest.fixture(autouse=True)
def style():
    with matplotlib.rc_context():
        fs.use_style()
        yield
        fs.use_style()
        plt.close("all")


def test_reached_as_kj_figures():
    assert kj.figures is fs


def test_importing_it_changes_nothing_in_matplotlib():
    code = (
        "import matplotlib, matplotlib.pyplot as plt, kilojoule\n"
        "before, backend = dict(plt.rcParams), matplotlib.get_backend()\n"
        "import kilojoule.figures\n"
        "assert dict(plt.rcParams) == before and matplotlib.get_backend() == backend\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_every_exported_name_exists():
    assert all(hasattr(fs, name) for name in fs.__all__)


def test_the_tokens_are_colors_and_patterns_matplotlib_knows():
    from matplotlib.colors import is_color_like

    colors = [fs.INK, fs.INK2, fs.RULE, fs.HATCH, *fs.ROLE.values(), *fs.FLUID.values(), *fs.SERIES]
    colors += [m["fill"] for m in fs.MATERIALS.values()]
    assert all(is_color_like(c) for c in colors)
    assert len(set(fs.FLUID.values())) == len(fs.FLUID)
    assert len(set(fs.SERIES)) == len(fs.SERIES)


def test_an_unknown_engine_is_an_error():
    with pytest.raises(ValueError, match="mathtext"):
        fs.use_style("tex")


@pytest.mark.parametrize("draw", [lambda: fs.canvas(2, 2), lambda: fs.plot_axes("half"), lambda: fs.drawing()])
def test_drawing_without_the_style_warns(draw):
    plt.rcParams["font.serif"] = ["DejaVu Serif"]
    with pytest.warns(UserWarning, match="use_style"):
        draw()


# text -----------------------------------------------------------------------


@pytest.mark.parametrize("q, digits, text", [
    (Quantity(20, "degC"), None, "20$\\,$°C"),
    (Quantity(-10, "degC"), None, "−10$\\,$°C"),
    (Quantity(18.64, "degC"), 1, "18.6$\\,$°C"),
    (Quantity(25, "W/m^2/K"), None, "25$\\,$W/(m$^{2}$·K)"),
    (Quantity(5.67e-8, "W/m^2/K^4"), None, "5.67×10$^{-8}$$\\,$W/(m$^{2}$·K$^{4}$)"),
    (Quantity(-2e7, "Pa"), None, "−2×10$^{7}$$\\,$Pa"),
    (Quantity(2, "L"), None, "2$\\,$L"),
    (Quantity(0.8, ""), None, "0.8"),
    (Quantity(3, "1/s"), None, "3$\\,$1/s"),
    (Quantity(5.67e-8, "W/m^2/K^4"), 2, "5.67×10$^{-8}$$\\,$W/(m$^{2}$·K$^{4}$)"),
    (Quantity(-0.004, "m"), 1, "−4.0×10$^{-3}$$\\,$m"),
    (Quantity(0.05, "m"), 1, "0.1$\\,$m"),
    (Quantity(0, "m"), 2, "0.00$\\,$m"),
])
def test_qty(q, digits, text):
    assert fs.qty(q, digits) == text


def test_units_are_a_quantitys_or_text():
    assert fs.unit_text("W/(m^2*K)") == fs.unit_text(Quantity(1, "W/(m^2*K)").units) == "W/(m$^{2}$·K)"
    assert fs.unit_text("degC") == "°C"


def test_labels():
    fig, ax = fs.canvas(4, 4)
    assert fs.label(ax, (1, 1), "T_s").get_text() == "$T_s$"
    assert fs.label(ax, (1, 1), "T_s", Quantity(20, "degC")).get_text() == "$T_s$ = 20$\\,$°C"
    assert fs.label(ax, (1, 1), "L", "2 m").get_text() == "$L$ = 2 m"
    assert fs.label(ax, (1, 1), text="indoor air").get_color() == fs.INK2


def test_an_unknown_is_black_with_a_question_mark():
    fig, ax = fs.canvas(4, 4)
    t = fs.label(ax, (1, 1), "T_s", role="unknown")
    assert t.get_text() == "$T_s$ = ?" and t.get_color() == fs.INK


def test_a_label_and_a_dimension_pass_a_gid_on():
    fig, ax = fs.canvas(4, 4)
    assert fs.label(ax, (1, 1), "b", gid="given-b").get_gid() == "given-b"
    fs.dimension(ax, (1, 1), (3, 1), 0.5, "L", Quantity(2, "m"), gid="given-L")
    assert ax.texts[-1].get_gid() == "given-L"


# shapes ---------------------------------------------------------------------


def test_a_canvas_is_its_size_in_drawing_units_and_trim_keeps_the_scale():
    fig, ax = fs.canvas(6, 4)
    assert tuple(fig.get_size_inches()) == (6 * fs.UNIT, 4 * fs.UNIT)
    fs.trim(fig, ax, left=1, top=0.5)
    assert tuple(fig.get_size_inches()) == (5 * fs.UNIT, 3.5 * fs.UNIT)
    assert ax.get_xlim() == (1, 6) and ax.get_ylim() == (0, 3.5)


@pytest.mark.parametrize("kind", fs.MATERIALS)
def test_each_material(kind):
    fig, ax = fs.canvas(6, 4)
    patch = fs.material(ax, 0, 0, 2, 1, kind)
    slope = fs.material_polygon(ax, [(3, 0), (5, 0), (5, 1)], kind)
    fs.tube(ax, (3, 3), 1, material_kind=kind)
    for p in (patch, slope):
        assert matplotlib.colors.to_hex(p.get_facecolor()) == fs.MATERIALS[kind]["fill"]


def test_a_material_there_isnt_lists_those_there_are():
    fig, ax = fs.canvas(4, 4)
    with pytest.raises(ValueError, match="steel.*metal"):
        fs.material(ax, 0, 0, 1, 1, "steel")


def test_a_dimension_line_is_offset_to_the_left_of_its_direction():
    fig, ax = fs.canvas(4, 4)
    q1, q2 = fs.dimension(ax, (1, 1), (3, 1), 0.5, "L")
    assert tuple(q1) == (1, 1.5) and tuple(q2) == (3, 1.5)


@pytest.mark.parametrize("p1, p2", [((2, 1), (2, 3)), ((2, 3), (2, 1)), ((1, 1), (2, 3)), ((1, 2), (4, 2))])
@pytest.mark.parametrize("offset, side", [(0.5, 1), (-0.5, 1), (0.5, -1)])
def test_a_dimensions_label_clears_its_line(p1, p2, offset, side):
    fig, ax = fs.canvas(6, 4)
    q1, q2 = fs.dimension(ax, p1, p2, offset, "t", Quantity(125, "mm"), label_side=side)
    corners = ax.transData.inverted().transform(ax.texts[-1].get_window_extent().corners())
    along = (q2 - q1)/np.hypot(*(q2 - q1))
    across = (corners - q1) @ np.array([-along[1], along[0]])
    assert across.min() > 0 or across.max() < 0


def test_a_dimensions_label_stays_where_it_was_put():
    fig, ax = fs.canvas(6, 4)
    fs.dimension(ax, (1, 1), (4, 1), 0.5, "L")                    # room enough
    fs.dimension(ax, (2, 1), (2, 3), -0.5, "t", ha="left")
    fs.dimension(ax, (2, 1), (2, 3), -0.5, "t", label_pad=0)      # on the line, as asked
    fs.dimension(ax, (1, 1), (3, 3), 0, "H", Quantity(1.2, "m"), rotation=45)     # along a slanted line
    places = [(2.5, 1.72), (2.72, 2), (2.5, 2), (2 - 0.22/2**0.5, 2 + 0.22/2**0.5)]
    assert [t.get_position() for t in ax.texts] == [pytest.approx(at) for at in places]
    assert ax.texts[-1].get_rotation() == 45


def heads(ax):
    return [p for p in ax.patches if isinstance(p, FancyArrowPatch)]


@pytest.mark.parametrize("length, arrows, count", [(3, "auto", 1), (0.3, "auto", 2), (3, "outside", 2), (0.3, "inside", 1)])
def test_a_short_dimension_has_its_arrows_outside(length, arrows, count):
    fig, ax = fs.canvas(6, 3)
    assert fs.dimension(ax, (1, 1), (1 + length, 1), 0.5, "t", arrows=arrows)[1][0] == pytest.approx(1 + length)
    assert len(heads(ax)) == count
    fig.canvas.draw()


def test_a_dimensions_arrows_are_one_of_three():
    fig, ax = fs.canvas(6, 3)
    with pytest.raises(ValueError, match="outside"):
        fs.dimension(ax, (1, 1), (2, 1), 0.5, "t", arrows="out")


@pytest.mark.parametrize("end, bend", [((3, 1), 0), ((3, 2), 0.4), ((1.05, 1), 0), ((1, 1), 0)])
def test_a_flow_arrows_point_is_where_it_ends(end, bend):
    fig, ax = fs.canvas(6, 3)
    arrow = fs.flow_arrow(ax, (1, 1), end, bend=bend)
    fig.canvas.draw()
    points = np.vstack([path.vertices for path in np.atleast_1d(arrow._get_path_in_displaycoord()[0])])
    assert np.hypot(*(points - ax.transData.transform(end)).T).min() < 1


@pytest.mark.parametrize("written, shown", [
    (r"T_{sat}", r"T_{\mathrm{sat}}"),
    (r"T_{\mathrm{sat}}", r"T_{\mathrm{sat}}"),
    (r"h_{e,s} - h_{fg}", r"h_{e,s} - h_{fg}"),
    (r"q_{s,max}", r"q_{s,\mathrm{max}}"),
    (r"1/hA + T_s", r"1/hA + T_s"),
    (r"T_{\infty}", r"T_{\infty}"),
    (r"q''_s", r"q_s''"),
    (r"R''_{t,c}/A", r"R_{t,c}''/A"),
    (r"q''_{x+\mathrm{d}x}", r"q_{x+\mathrm{d}x}''"),
    (r"q''_\mathrm{conv}", r"q_\mathrm{conv}''"),
    (r"q''_{max}", r"q_{\mathrm{max}}''"),
])
def test_words_in_subscripts_are_upright(written, shown):
    fig, ax = fs.canvas(6, 3)
    assert fs.label(ax, (1, 1), written).get_text() == f"${shown}$"


def test_tick_labels_that_are_not_text_are_left_alone(tmp_path):
    fig, ax = fs.plot_axes("half", 2)
    ax.set_xticks([0, 1], [b"a", b"b"])
    fs.save(fig, "ticks", tmp_path)
    assert (tmp_path / "ticks.svg").exists()


def test_a_capitalized_axis_label_stays_inside_the_figure(tmp_path):
    fig, ax = fs.plot_axes("half", 2)
    ax.set_xlabel("distance from the wall, m")
    ax.xaxis.label.set_x(0.95)   # as written it reaches the edge, or past it
    fs._finish_text(fig)
    fig.draw_without_rendering()
    box = ax.xaxis.label.get_window_extent()
    assert ax.xaxis.label.get_text() == "Distance from the Wall, m"
    assert box.x0 >= -0.5 and box.x1 <= fig.bbox.width + 0.5


def test_a_plots_labels_are_not_cut_off_when_it_is_saved(tmp_path):
    fig, ax = fs.plot_axes("half", 2)
    ax.set_xlabel("Distance from the base (cm)")
    ax.set_ylabel("Temperature (°C)")
    fs.save(fig, "plot", tmp_path)
    for axis in (ax.xaxis, ax.yaxis):
        box = axis.get_tightbbox()
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height


def test_a_plot_that_holds_its_labels_keeps_its_layout(tmp_path):
    fig, ax = fs.plot_axes("full", 3.4)
    fig.subplots_adjust(left=0.2, bottom=0.3)
    ax.set_xlabel("x")
    before = ax.get_position().bounds
    fs.save(fig, "plot", tmp_path)
    assert ax.get_position().bounds == before


def test_insulations_pattern_stays_in_its_rectangle():
    fig, ax = fs.canvas(6, 3)
    line = fs.batt(ax, 1, 0.7, 3, 1)
    box = line.get_clip_box()
    assert ax.transData.inverted().transform_bbox(box).bounds == pytest.approx((1, 0.7, 3, 1))


def _head_count(fig, arrow):
    """How many filled heads an arrow is drawn with"""
    fig.canvas.draw()
    paths, fillable = arrow._get_path_in_displaycoord()
    return sum(bool(filled) for filled in np.atleast_1d(fillable)) if np.ndim(fillable) else int(bool(fillable))


@pytest.mark.parametrize("draw, role, heads", [
    (fs.velocity_arrow, "velocity", 1), (fs.acceleration_arrow, "acceleration", 2)])
def test_a_velocity_has_one_head_and_an_acceleration_two(draw, role, heads):
    fig, ax = fs.canvas(6, 3)
    arrow = draw(ax, (1, 1), (4, 1.5))
    assert to_hex(arrow.get_edgecolor()) == to_hex(fs.ROLE[role])
    assert _head_count(fig, arrow) == heads
    assert fs.ROLE["velocity"] != fs.ROLE["acceleration"] not in (fs.ROLE["flow"], fs.ROLE["heat"])


@pytest.mark.parametrize("draw", [fs.velocity_arrow, fs.acceleration_arrow])
@pytest.mark.parametrize("end, bend", [((3, 1), 0), ((3, 2), 0.4), ((1.3, 1.1), 0), ((1.02, 1), 0)])
def test_a_motion_arrows_point_is_where_it_ends(draw, end, bend):
    fig, ax = fs.canvas(6, 3)
    arrow = draw(ax, (1, 1), end, bend=bend)
    fig.canvas.draw()
    points = np.vstack([path.vertices for path in np.atleast_1d(arrow._get_path_in_displaycoord()[0])])
    assert np.hypot(*(points - ax.transData.transform(end)).T).min() < 1


@pytest.mark.parametrize("start, end, kind, heads", [
    (20, 300, "velocity", 1), (300, 20, "velocity", 1), (0, 120, "acceleration", 2), (200, 90, "acceleration", 2)])
def test_a_rotation_arrow_points_to_its_end_angle(start, end, kind, heads):
    fig, ax = fs.canvas(6, 4)
    center, radius = (3, 2), 0.8
    arrow = fs.rotation_arrow(ax, center, radius, start, end, kind=kind)
    assert _head_count(fig, arrow) == heads
    tip = (center[0] + radius*np.cos(np.radians(end)), center[1] + radius*np.sin(np.radians(end)))
    points = np.vstack([path.vertices for path in np.atleast_1d(arrow._get_path_in_displaycoord()[0])])
    assert np.hypot(*(points - ax.transData.transform(tip)).T).min() < 1


def test_a_rotation_arrows_kind_is_one_of_two():
    fig, ax = fs.canvas(6, 4)
    with pytest.raises(ValueError, match="velocity"):
        fs.rotation_arrow(ax, (3, 2), 0.8, 0, 90, kind="jerk")


def test_a_coordinates_arrow_is_not_drawn_as_a_flow():
    fig, ax = fs.canvas(6, 3)
    arrow = fs.axis_arrow(ax, (1, 1), (2, 1))
    assert to_hex(arrow.get_edgecolor()) == to_hex(fs.INK) != to_hex(fs.ROLE["flow"])
    assert not isinstance(arrow.get_arrowstyle(), fs.Stealth)


@pytest.mark.parametrize("written, shown", [
    ("pressure (kPa)", "Pressure (kPa)"),
    ("distance from the wall, m", "Distance from the Wall, m"),
    ("wavelength $\\lambda$", "Wavelength $\\lambda$"),
    ("T (K)", "T (K)"),
    ("x/L", "x/L"),
    ("", ""),
])
def test_axis_labels_are_capitalized_when_a_figure_is_saved(written, shown, tmp_path):
    fig, ax = fs.plot_axes("half", 2)
    ax.set_xlabel(written)
    ax.set_xticks([0.5], ["$v_{min}$"])
    note = ax.text(0, 0, "wall $T_{max}$")
    fs.save(fig, "plot", tmp_path)
    assert ax.get_xlabel() == shown
    assert ax.get_xticklabels()[0].get_text() == r"$v_{\mathrm{min}}$"
    assert note.get_text() == r"wall $T_{\mathrm{max}}$"


def test_resistor_chain():
    fig, ax = fs.canvas(6, 2)
    assert fs.resistor_chain(ax, [1, 3, 5], 1) == [(2, 1), (4, 1)]
    assert {line.get_linewidth() for line in ax.lines} == {fs.LW["network"]}
    assert {line.get_color() for line in ax.lines} == {fs.INK}


def test_save_writes_three_files_and_closes_the_figure(tmp_path):
    fig, ax = fs.canvas(4, 2)
    fs.sun(ax, (1, 1))
    fs.radiation_arrow(ax, (1.5, 1), (3, 1))
    fs.save(fig, "sun", tmp_path / "attachments")
    assert sorted(p.name for p in (tmp_path / "attachments").iterdir()) == ["sun.pdf", "sun.png", "sun.svg"]
    assert not plt.fignum_exists(fig.number)


def test_a_pgf_file_is_an_option_of_the_latex_engine(tmp_path):
    fig, _ = fs.canvas(2, 2)
    with pytest.raises(ValueError, match="latex"):
        fs.save(fig, "x", tmp_path, pgf=True)


# the style's colors and fills -------------------------------------------


def lines_of(ax):
    return [c for c in ax.collections if isinstance(c, LineCollection)]


def test_metal_has_pairs_of_section_lines_and_masonry_single_ones():
    def gaps(kind):
        _, ax = fs.canvas(8, 4)
        fs.material(ax, 1, 1, 5, 2, kind)
        at = [segment[0][0] for segment in lines_of(ax)[0].get_segments()]
        return {round(b - a, 6) for a, b in zip(at, at[1:])}

    assert gaps("metal") == {0.07, 0.17}
    assert gaps("masonry") == {0.2}


def test_section_lines_cover_the_part_and_stay_inside_it():
    _, ax = fs.canvas(8, 4)
    patch = fs.material(ax, 1, 1, 5, 2, "masonry")
    lines = lines_of(ax)[0]
    # the first line passes above the top left corner, the last below the bottom right one
    first, last = lines.get_segments()[0], lines.get_segments()[-1]
    assert first[1][0] <= 1 and last[0][0] >= 6
    assert lines.get_clip_path() is not None or lines.get_clip_box() is not None
    assert patch.get_hatch() is None


def test_the_outline_is_drawn_over_the_pattern():
    _, ax = fs.canvas(8, 4)
    fs.material(ax, 1, 1, 5, 2, "metal")
    lines, outline = lines_of(ax)[0], ax.patches[-1]
    drawn = ax.get_children()
    assert outline.get_facecolor()[3] == 0 and outline.get_zorder() == lines.get_zorder()
    assert drawn.index(outline) > drawn.index(lines)


@pytest.mark.parametrize("kind", ["metal", "board", "insulation"])
def test_a_part_covers_the_outline_of_the_one_it_touches(kind):
    fig, ax = fs.canvas(4, 4)
    fs.material(ax, 1, 0.5, 1, 3, kind)
    fs.material(ax, 0.5, 0.5, 3, 1, "glass")
    fig.canvas.draw()
    x, y = ax.transData.transform((2, 1))  # on the first part's edge, inside the second
    red, green, blue, _ = np.asarray(fig.canvas.buffer_rgba())[int(fig.bbox.height - y), int(x)]
    assert min(red, green, blue) > 200


def test_section_lines_only_for_materials_that_have_them():
    _, ax = fs.canvas(4, 4)
    patch = fs.material(ax, 1, 1, 1, 1, "wood")
    with pytest.raises(ValueError, match="section lines"):
        fs.section_lines(ax, patch, "wood")


def test_a_labels_backing_is_see_through_gray_with_a_hairline_border():
    _, ax = fs.canvas(4, 4)
    box = fs.label(ax, (2, 2), "L", bbox=fs.caption_box()).get_bbox_patch()
    r, g, b, alpha = box.get_facecolor()
    assert r == g == b < 1 and 0 < alpha < 1
    assert box.get_edgecolor() == matplotlib.colors.to_rgba(fs.INK) and 0 < box.get_linewidth() < fs.LW["thin"]


def test_a_fluid_is_gray_unless_told_otherwise():
    _, ax = fs.canvas(4, 4)
    fs.fluid(ax, 0, 0, 1, 1)
    fs.tube(ax, (2, 2), 1)
    gray = matplotlib.colors.to_rgba(fs.FLUID["neutral"])
    assert [p.get_facecolor() for p in ax.patches[:2]] == [gray, gray]


def test_water_has_its_own_tint_and_air_is_empty():
    _, ax = fs.canvas(4, 4)
    fs.fluid(ax, 0, 0, 1, 1, "water")
    fs.fluid(ax, 1, 0, 1, 1, "air")
    water, air = ax.patches
    assert water.get_facecolor() == matplotlib.colors.to_rgba(fs.FLUID["water"])
    assert air.get_facecolor()[3] == 0


# schemdraw and the cycle components -------------------------------------------


@pytest.fixture
def own_look():
    """schemdraw as it is without kiloJoule"""
    style = schemdraw.schemdraw.schemdrawstyle
    before = dict(style)
    schemdraw.config()
    yield
    style.clear()
    style.update(before)


def cycle(d):
    d.add(thermo.Turbine().label("turbine"))
    return d.add(thermo.Pipe("E2").state_label("1"))


def test_a_drawing_has_the_styles_line_ink_and_type():
    d = fs.drawing(show=False)
    cycle(d)
    ax = d.draw(show=False).ax
    assert {t.get_fontsize() for t in ax.texts} == {fs.FONT["diagram"]}
    assert {t.get_fontfamily()[0] for t in ax.texts} == {fonts.FAMILY}
    assert {line.get_color() for line in ax.lines} == {fs.INK}
    assert fs.LW["outline"] in {line.get_linewidth() for line in ax.lines}
    circle = next(p for p in ax.patches if isinstance(p, plt.Circle))
    assert circle.get_linewidth() == fs.LW["outline"] / 2


def test_the_state_circle_fits_the_drawings_type(own_look):
    def radius(d):
        cycle(d)
        return next(p for p in d.draw(show=False).ax.patches if isinstance(p, plt.Circle)).radius

    assert radius(fs.drawing(show=False)) < radius(schemdraw.Drawing(show=False))


def test_a_plain_drawing_has_the_style_once_the_components_are_imported():
    d = schemdraw.Drawing(show=False)
    cycle(d)
    ax = d.draw(show=False).ax
    assert {t.get_fontsize() for t in ax.texts} == {fs.FONT["diagram"]}
    assert {line.get_color() for line in ax.lines} == {fs.INK}


def test_schemdraws_own_look_is_one_call_away(own_look):
    d = schemdraw.Drawing(show=False)
    cycle(d)
    ax = d.draw(show=False).ax
    assert {t.get_fontsize() for t in ax.texts} == {14}
    circle = next(p for p in ax.patches if isinstance(p, plt.Circle))
    assert circle.get_linewidth() == 1


@pytest.mark.parametrize("before, lw, size", [("", 1.2, 12), ("schemdraw.config(lw=3)", 3, 12)])
def test_importing_the_components_keeps_settings_already_made(before, lw, size):
    code = f"""import schemdraw
{before}
from kilojoule.schemdraw import thermo
style = schemdraw.schemdraw.schemdrawstyle
print(style["lw"], style["fontsize"])"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split() == [str(lw), str(size)]


def test_a_with_block_draws_on_the_canvas():
    fig, ax = fs.canvas(8, 4)
    with fs.drawing(ax) as d:
        d.add(thermo.Pump().at((1, 2)).label("pump"))
    assert {t.get_fontsize() for t in ax.texts} == {fs.FONT["size"]}
    assert ax.lines and tuple(fig.get_size_inches()) == (8 * fs.UNIT, 4 * fs.UNIT)
    n = len(ax.lines)
    assert fs._drawing_figure(d) is fig and len(ax.lines) == n  # not drawn twice


def test_save_takes_a_drawing(tmp_path):
    d = fs.drawing(show=False)
    cycle(d)
    fs.save(d, "cycle", tmp_path)
    svg = (tmp_path / "cycle.svg").read_text(encoding="utf-8")
    width = float(re.search(r'width="([\d.]+)pt"', svg)[1])
    box = d.get_bbox()
    assert width == pytest.approx((box.xmax - box.xmin + 0.26) * fs.UNIT * 72, rel=0.01)


@pytest.mark.parametrize("make", [lambda: fs.drawing(show=False), lambda: schemdraw.Drawing(show=False)])
@pytest.mark.parametrize("text", ["1", "12", "$5$"])
def test_the_state_circle_goes_around_its_number(make, text, own_look):
    d = make()
    d.add(thermo.Pipe("E2").state_label(text))
    ax = d.draw(show=False).ax
    ax.figure.canvas.draw()
    circle = next(p for p in ax.patches if isinstance(p, plt.Circle)).get_window_extent()
    number = ax.texts[0].get_window_extent()
    assert circle.x0 < number.x0 and number.x1 < circle.x1
    assert circle.y0 < number.y0 and number.y1 < circle.y1


def test_a_pipe_follows_the_drawings_line_weight():
    d = schemdraw.Drawing(show=False)
    d.config(lw=0.7, color="green")
    d.add(thermo.Pipe("E2").flow_arrow())
    lines = d.draw(show=False).ax.lines
    assert {(line.get_linewidth(), line.get_color()) for line in lines} == {(0.7, "green")}


def test_the_docs_examples_run_and_have_their_pictures(tmp_path, monkeypatch):
    docs = Path(__file__).resolve().parents[1] / "docs"
    page = (docs / "figures.md").read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    exec("\n".join(re.findall(r"```python\n(.*?)```", page, re.S)), {})
    assert (tmp_path / "attachments" / "plate.svg").is_file() and (tmp_path / "attachments" / "turbine.svg").is_file()
    for picture in re.findall(r"!\[.*?\]\((.*?)\)", page):
        assert (docs / picture).is_file(), picture
