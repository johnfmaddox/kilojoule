"""
    build_formula_figures
    ~~~~~~~~~~~~~~~~~~~~~
    Draw the formula library's figures that are made with
    :mod:`kilojoule.figures`, kiloJoule's figure style, each to
    ``kilojoule/formulas/<set>/figures/<name>.svg``::

        python tools/build_formula_figures.py                  # all of them
        python tools/build_formula_figures.py fluids           # one set
        python tools/build_formula_figures.py nozzle shocks    # some
        python tools/build_formula_figures.py --png DIR ...    # PNG previews too

    The SVG files are committed: run this after changing a drawing here. A
    figure is one function that draws on a canvas in drawing units (half an
    inch each); the formula files that show it name it in ``[[figures]]``.
    Each gets a small PNG copy too, ``figures/thumbnails/<name>.png``, which
    a table of search results shows in its place: lettering drawn as paths
    makes these files many times the size of a hand-written SVG.

    Colors are the style's: a liquid in the water tint, a gas or a fluid
    that could be either in gray, air empty, hot and cold tints where a
    figure has two temperatures. A surface at the higher of two
    temperatures, or surface i of a view factor, is outlined in the red of
    heat, and the colder one, or surface j, in the blue of flow; each is
    named beside it as well, so the colors are never the only way to tell.
"""

import argparse
import io
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from kilojoule import figures as fs  # noqa: E402
from kilojoule.formulas._figures import THUMBNAIL_HEIGHT, THUMBNAILS  # noqa: E402

FORMULAS = ROOT / "kilojoule" / "formulas"

#: name -> (sets, width, height, function); a plot has width "plot"
FIGURES = {}


def figure(where, width, height):
    """Register a schematic drawn on a ``width`` by ``height`` canvas for
    the set `where`, or for each of several (``"heat_transfer fluids"``): a
    figure's file is in the folder of the set whose formulas show it"""
    def register(function):
        FIGURES[function.__name__] = (tuple(where.split()), width, height, function)
        return function
    return register


def plot(where, width=4.2, height=2.8, panels=1):
    """Register a plot: the function gets axes ``width`` by ``height``
    inches, or a list of ``panels`` axes side by side"""
    def register(function):
        FIGURES[function.__name__] = (tuple(where.split()), "plot", (width, height, panels), function)
        return function
    return register


def plot_axes(width, height, panels=1):
    """Axes in the figure style, as :func:`kilojoule.figures.plot_axes` makes one"""
    fig, ax = fs.plot_axes(width, height)
    if panels == 1:
        return fig, ax
    plt.close(fig)
    fig, axes = plt.subplots(1, panels, figsize=(width, height))
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(fs.LW["thin"])
            ax.spines[side].set_color(fs.INK2)
        ax.tick_params(width=fs.LW["thin"], length=3, labelsize=fs.FONT["small"])
    return fig, list(axes)


# ------------------------------------------------------------------ helpers

LIQUID = fs.FLUID["water"]  # a liquid: the style's water tint; a gas or a fluid that could be either is gray, air is empty
SOLID = "#d9dcdf"   # a plain solid body (uncut)


def sym(ax, xy, s, **kw):
    """A symbol, LaTeX math without the dollars"""
    return fs.label(ax, xy, s, **kw)


def note(ax, xy, text, **kw):
    """A caption in gray"""
    return fs.label(ax, xy, text=text, size="small", **kw)


def line(ax, *points, color=None, lw=None, ls="-", z=3):
    xs, ys = zip(*points)
    return ax.plot(xs, ys, color=color or fs.INK, lw=lw or fs.LW["outline"], ls=ls, zorder=z,
                   solid_capstyle="round")[0]


def thin(ax, *points, ls="-", z=3):
    return line(ax, *points, color=fs.INK2, lw=fs.LW["thin"], ls=ls, z=z)


def dash(ax, *points, z=2):
    return line(ax, *points, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), z=z)


def poly(ax, points, fc=LIQUID, ec="none", lw=None, z=1):
    return ax.add_patch(Polygon(points, closed=True, facecolor=fc, edgecolor=ec, lw=lw or fs.LW["outline"], zorder=z))


def box(ax, x, y, w, h, fc=LIQUID, ec="none", z=1):
    return ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=fs.LW["outline"], zorder=z))


def solid(ax, x, y, w, h, kind="metal", z=2):
    """A cut solid in its material's tint, without section lines: these figures
    are shown small, and as thumbnails in tables, where the lines only add weight"""
    return ax.add_patch(Rectangle((x, y), w, h, facecolor=fs.MATERIALS[kind]["fill"], edgecolor=fs.INK,
                                  lw=fs.LW["outline"], zorder=z))


def disk(ax, c, r, fc=SOLID, ec=None, z=3, lw=None):
    return ax.add_patch(Circle(c, r, facecolor=fc, edgecolor=ec or fs.INK, lw=lw or fs.LW["outline"], zorder=z))


def vector(ax, start, end, color=None, lw=None, z=6, head=None):
    """A force or a velocity vector: a line with a filled head, swept back
    as a flow arrow's is where it has the color of flow, or the red of a hot
    stream. The head of a short one is smaller"""
    head = head or min(0.26, 0.45*math.dist(start, end))
    style = fs.Stealth(head) if color in (fs.ROLE["flow"], fs.ROLE["heat"]) else f"-|>,head_length={head},head_width={0.42*head}"
    return ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style,
                                        mutation_scale=72*fs.UNIT, color=color or fs.INK, lw=lw or fs.LW["flow"],
                                        zorder=z, shrinkA=0, shrinkB=0))


def flow(ax, start, end):
    return fs.flow_arrow(ax, start, end)


def arc(ax, c, r, a0, a1, color=None, z=4):
    """An angle's arc from a0 to a1 degrees, counterclockwise"""
    return ax.add_patch(Arc(c, 2*r, 2*r, theta1=a0, theta2=a1, color=color or fs.INK2, lw=fs.LW["thin"], zorder=z))


def surface_mark(ax, x, y, s=0.22):
    """The free-surface symbol: a small triangle on the surface with two lines under it"""
    ax.add_patch(Polygon([(x - s, y + 1.5*s), (x + s, y + 1.5*s), (x, y)], closed=True, facecolor="white",
                         edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=5))
    for k, w in ((1, 0.7), (2, 0.4)):
        thin(ax, (x - w*s, y - 0.32*k*s*1.4), (x + w*s, y - 0.32*k*s*1.4), z=5)


def ground(ax, x0, x1, y, down=True):
    """A fixed surface: a line with short hatch marks on its far side"""
    line(ax, (x0, y), (x1, y))
    d = -0.16 if down else 0.16
    for x in np.arange(x0 + 0.1, x1, 0.22):
        thin(ax, (x, y), (x - 0.14, y + d), z=2)


def dim(ax, p1, p2, offset, s=None, **kw):
    return fs.dimension(ax, p1, p2, offset, s, **kw)


def point(ax, xy, r=0.06):
    return ax.add_patch(Circle(xy, r, facecolor=fs.INK, edgecolor="none", zorder=7))


# ================================================================== fluids

@figure("fluids", 10.4, 4.8)
def hydrostatics(ax):
    """Pressure at a depth, and a U-tube manometer"""
    # an open tank
    box(ax, 0.8, 0.7, 3.6, 2.9)
    line(ax, (0.8, 4.2), (0.8, 0.7), (4.4, 0.7), (4.4, 4.2))
    thin(ax, (0.8, 3.6), (4.4, 3.6))
    surface_mark(ax, 1.5, 3.6)
    sym(ax, (3.4, 3.95), "p_0")
    point(ax, (2.9, 1.5))
    sym(ax, (2.65, 1.5), "p", ha="right")
    dim(ax, (2.9, 3.6), (2.9, 1.5), 0.75, "h")
    sym(ax, (1.5, 1.2), r"\rho")
    # a U-tube manometer
    x1, x2, w = 6.6, 8.6, 0.5
    poly(ax, [(x1, 0.9), (x1, 2.0), (x1 + w, 2.0), (x1 + w, 1.4), (x2, 1.4), (x2, 3.5), (x2 + w, 3.5), (x2 + w, 0.9)], fc="#b9c4cf")
    box(ax, x1, 2.0, w, 2.1)
    box(ax, x2, 3.5, w, 0.6)
    line(ax, (x1, 4.3), (x1, 0.9), (x2 + w, 0.9), (x2 + w, 4.3))
    line(ax, (x1 + w, 4.3), (x1 + w, 1.4), (x2, 1.4), (x2, 4.3))
    thin(ax, (x1, 2.0), (x1 + w, 2.0))
    thin(ax, (x2, 3.5), (x2 + w, 3.5))
    dash(ax, (x1 + w, 2.0), (x2 + w + 0.9, 2.0))
    dim(ax, (x2 + w, 2.0), (x2 + w, 3.5), -0.6, "h")
    sym(ax, (x1 + w/2, 4.55), "p_1")
    sym(ax, (x2 + w/2, 4.55), "p_2")
    sym(ax, (x1 - 0.3, 3.0), r"\rho", ha="right")
    sym(ax, ((x1 + x2 + w)/2, 0.55), r"\rho_m")


@figure("fluids", 9.0, 5.2)
def submerged_surface(ax):
    """The hydrostatic force on a tilted plane surface and its center of pressure"""
    box(ax, 0.5, 0.5, 8.0, 3.9)
    thin(ax, (0.5, 4.4), (8.5, 4.4))
    surface_mark(ax, 7.6, 4.4)
    th = math.radians(40)
    u = np.array([math.cos(th), -math.sin(th)])          # down the plane
    n = np.array([math.sin(th), math.cos(th)])           # out of the plane, toward the liquid above
    o = np.array([1.6, 4.4])                             # where the plane meets the surface
    a, b = o + 1.9*u, o + 5.3*u
    c, cp = o + 3.6*u, o + 3.95*u
    dash(ax, tuple(o), tuple(a))
    line(ax, tuple(a), tuple(b), lw=3)
    point(ax, tuple(c))
    point(ax, tuple(cp))
    vector(ax, tuple(cp + 1.5*n), tuple(cp + 0.06*n))
    sym(ax, tuple(cp + 1.75*n), "F")
    dim(ax, (c[0], 4.4), tuple(c), 0, "h_c", label_pad=0.3)
    dim(ax, tuple(o), tuple(c), -0.6, "y_c", label_side=-1)
    dim(ax, tuple(o), tuple(cp), -1.35, "y_p")
    arc(ax, tuple(o), 0.8, -40, 0)
    sym(ax, (2.75, 4.1), r"\theta")
    sym(ax, tuple(c + 0.32*n + 0.05*u), "c", size="small")
    sym(ax, (7.5, 1.0), r"\rho")
    sym(ax, (6.3, 4.75), "p_0")
    note(ax, tuple(b + np.array([0.15, -0.3])), "area $A$", ha="left")


@figure("fluids", 7.6, 4.8)
def floating_body(ax):
    """A floating body: buoyant force, center of buoyancy, metacenter"""
    box(ax, 0.4, 0.5, 6.8, 2.3)
    thin(ax, (0.4, 2.8), (2.0, 2.8))
    thin(ax, (5.6, 2.8), (7.2, 2.8))
    surface_mark(ax, 1.1, 2.8)
    box(ax, 2.0, 1.5, 3.6, 2.2, fc=SOLID, ec=fs.INK, z=2)
    box(ax, 2.0, 1.5, 3.6, 1.3, fc="#c3cad1", z=2.1)
    thin(ax, (2.0, 2.8), (5.6, 2.8), ls=(0, (4, 3)))
    x = 3.8
    dash(ax, (x, 1.2), (x, 4.5))
    yB, yG, yM = 2.0, 3.15, 4.1
    for y, name in ((yB, "B"), (yG, "G"), (yM, "M")):
        point(ax, (x, y))
        sym(ax, (x - 0.22, y), name, ha="right", size="small")
    vector(ax, (x, yB), (x, 2.75), color=fs.ROLE["flow"])
    sym(ax, (x + 0.2, 2.42), "F_B", ha="left")
    dim(ax, (x, yG), (x, yM), -2.3, r"\overline{GM}", label_pad=0.42, gap=0.2)
    dim(ax, (x, yB), (x, yG), -2.3, gap=0.2)
    sym(ax, (x + 2.72, 2.35), r"\overline{BG}", size="small")
    sym(ax, (2.55, 1.85), "V_d", size="small")
    sym(ax, (1.0, 1.0), r"\rho")


@figure("fluids", 10.4, 4.8)
def rigid_body_liquid(ax):
    """A liquid in an accelerating tank and in a rotating one"""
    th = math.atan(0.42)
    yl, yr = 2.5 + 0.42*1.7, 2.5 - 0.42*1.7
    poly(ax, [(0.8, 0.8), (4.2, 0.8), (4.2, yr), (0.8, yl)])
    line(ax, (0.8, 4.1), (0.8, 0.8), (4.2, 0.8), (4.2, 4.1))
    thin(ax, (0.8, yl), (4.2, yr))
    dash(ax, (0.8, yl), (2.9, yl))
    arc(ax, (0.8, yl), 1.3, -math.degrees(th), 0)
    sym(ax, (2.35, yl - 0.27), r"\theta")
    vector(ax, (1.6, 0.4), (3.4, 0.4))
    sym(ax, (3.65, 0.4), "a_x", ha="left")
    vector(ax, (4.75, 1.6), (4.75, 2.9))
    sym(ax, (4.75, 3.15), "a_z")
    # a rotating tank
    cx, R, y0, zr = 7.8, 1.5, 2.1, 1.5
    r = np.linspace(-R, R, 61)
    top = y0 + zr*(r/R)**2
    poly(ax, [(cx - R, 0.8), (cx + R, 0.8), *zip(cx + r[::-1], top[::-1])])
    line(ax, (cx - R, 4.3), (cx - R, 0.8), (cx + R, 0.8), (cx + R, 4.3))
    ax.plot(cx + r, top, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    line(ax, (cx, 0.3), (cx, 4.6), color=fs.INK2, lw=fs.LW["thin"], ls=(0, (8, 2, 1.5, 2)))
    rr = 1.05
    dim(ax, (cx, 1.3), (cx + rr, 1.3), 0, "r", label_pad=0.25)
    dash(ax, (cx, y0), (cx + rr + 0.9, y0))
    dim(ax, (cx + rr, y0), (cx + rr, y0 + zr*(rr/R)**2), -0.75, "z")
    ax.add_patch(FancyArrowPatch((cx - 0.5, 4.45), (cx + 0.5, 4.45), connectionstyle="arc3,rad=0.6",
                                 arrowstyle="-|>,head_length=0.22,head_width=0.09", mutation_scale=72*fs.UNIT,
                                 color=fs.INK, lw=fs.LW["flow"], zorder=6))
    sym(ax, (cx + 0.85, 4.5), r"\omega")


@figure("fluids", 8.8, 4.6)
def surface_tension(ax):
    """Capillary rise in a tube, and the pressure inside a drop"""
    box(ax, 0.5, 0.5, 4.0, 1.5)
    thin(ax, (0.5, 2.0), (2.2, 2.0))
    thin(ax, (2.9, 2.0), (4.5, 2.0))
    surface_mark(ax, 3.9, 2.0)
    box(ax, 2.2, 0.9, 0.7, 2.9)
    line(ax, (2.2, 0.9), (2.2, 4.3))
    line(ax, (2.9, 0.9), (2.9, 4.3))
    m = np.linspace(-0.35, 0.35, 21)
    poly(ax, [(2.2, 4.0), *zip(2.55 + m, 3.62 + 0.18*(m/0.35)**2), (2.9, 4.0)], fc="white", z=1.5)
    ax.plot(2.55 + m, 3.62 + 0.18*(m/0.35)**2, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    dim(ax, (2.9, 2.0), (2.9, 3.7), -0.7, "h")
    dim(ax, (2.2, 1.25), (2.9, 1.25), 0, text="$2r$", label_pad=0.24)
    sym(ax, (1.1, 1.2), r"\rho")
    sym(ax, (3.25, 4.05), r"\sigma")
    # the contact angle, magnified: from the wall below the contact line, through the liquid, to the surface
    lens = ax.add_patch(Circle((1.15, 3.3), 0.85, facecolor="white", edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=2))
    wall, contact = 0.9, 3.75
    s = np.linspace(0, 1.2, 40)
    surface = contact - 0.7*(1 - np.exp(-s/0.7))        # starts at 45 degrees from the wall
    parts = [poly(ax, [(wall, 2.4), *zip(wall + s, surface), (wall + 1.2, 2.4)], z=2.1),
             ax.plot(wall + s, surface, color=fs.INK2, lw=fs.LW["thin"], zorder=2.3)[0],
             line(ax, (wall, 2.4), (wall, 4.2), z=2.4),
             dash(ax, (wall, contact), (wall + 0.85, contact - 0.85), z=2.3)]
    for part in parts:
        part.set_clip_path(lens)
    ax.add_patch(Circle(lens.center, lens.radius, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=2.5))
    arc(ax, (wall, contact), 0.55, -90, -45)
    sym(ax, (wall + 0.3, contact - 0.76), r"\theta", size="small")
    ax.add_patch(Circle((2.2, 3.8), 0.14, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=6))
    thin(ax, (1.9, 3.7), (2.07, 3.76))
    # a drop
    c = (6.9, 2.4)
    disk(ax, c, 1.25, fc=LIQUID, ec=fs.INK2, lw=fs.LW["thin"])
    dim(ax, c, (c[0] + 1.25*math.cos(0.6), c[1] + 1.25*math.sin(0.6)), 0, "R", label_pad=0.24)
    sym(ax, (c[0] - 0.35, c[1] - 0.45), r"p + \Delta p")
    sym(ax, (c[0] + 1.45, c[1] - 1.3), "p")
    sym(ax, (c[0] - 1.3, c[1] + 1.25), r"\sigma")


@figure("fluids", 8.6, 4.4)
def streamline(ax):
    """Two points on a streamline, for Bernoulli's equation"""
    t = np.linspace(0, 1, 60)
    xs = 0.9 + 6.9*t
    mid = 1.7 + 1.9*(3*t**2 - 2*t**3)
    half = 0.75 - 0.4*(3*t**2 - 2*t**3)
    poly(ax, [*zip(xs, mid + half), *zip(xs[::-1], (mid - half)[::-1])], fc=fs.FLUID["neutral"])
    ax.plot(xs, mid + half, color=fs.INK, lw=fs.LW["outline"], zorder=3)
    ax.plot(xs, mid - half, color=fs.INK, lw=fs.LW["outline"], zorder=3)
    ax.plot(xs, mid, color=fs.ROLE["flow"], lw=fs.LW["thin"], ls=(0, (6, 3)), zorder=3)
    p1, p2 = (xs[6], mid[6]), (xs[53], mid[53])
    for p, n in ((p1, "1"), (p2, "2")):
        fs.marker(ax, p, n, r=0.2)
    flow(ax, (p1[0] + 0.35, p1[1] + 0.02), (p1[0] + 1.25, p1[1] + 0.12))
    flow(ax, (p2[0] - 1.7, p2[1] - 0.2), (p2[0] - 0.35, p2[1] - 0.02))
    sym(ax, (p1[0] + 0.6, p1[1] + 0.42), "V_1", size="small")
    sym(ax, (p2[0] - 0.7, p2[1] - 0.82), "V_2", size="small")
    sym(ax, (p1[0], p1[1] - 0.5), "p_1", size="small")
    sym(ax, (p2[0], p2[1] + 0.63), "p_2", size="small")
    thin(ax, (0.5, 0.45), (8.2, 0.45))
    note(ax, (4.4, 0.22), "datum")
    dim(ax, (p1[0], 0.45), p1, 0.55)
    sym(ax, (0.78, 0.72), "z_1", size="small")
    dim(ax, (p2[0], 0.45), p2, -0.55, "z_2")
    sym(ax, (4.3, 3.9), r"\rho")


@figure("fluids", 10.0, 4.4)
def pitot_and_tank(ax):
    """A Pitot-static tube in a stream, and a jet from an opening in a tank"""
    for y in (1.2, 2.0, 2.8):
        flow(ax, (0.35, y), (1.3, y))
    sym(ax, (0.8, 3.2), "V")
    # the probe: an L-shaped tube facing the flow
    poly(ax, [(2.2, 1.85), (4.3, 1.85), (4.3, 4.0), (4.0, 4.0), (4.0, 2.15), (2.2, 2.15)], fc="white", ec=fs.INK, z=3)
    thin(ax, (2.2, 2.0), (4.15, 2.0), (4.15, 4.0), ls=(0, (2, 2)))
    point(ax, (2.2, 2.0), r=0.05)
    sym(ax, (2.05, 2.5), "p_0", size="small")
    point(ax, (3.2, 1.85), r=0.05)
    sym(ax, (3.2, 1.5), "p", size="small")
    note(ax, (3.2, 1.12), "static port")
    sym(ax, (0.8, 0.6), r"\rho")
    # a tank with an opening
    box(ax, 5.9, 0.7, 2.5, 3.0)
    line(ax, (5.9, 4.1), (5.9, 0.7), (8.4, 0.7), (8.4, 1.15))
    line(ax, (8.4, 1.45), (8.4, 4.1))
    thin(ax, (5.9, 3.7), (8.4, 3.7))
    surface_mark(ax, 6.5, 3.7)
    t = np.linspace(0, 1, 30)
    ax.plot(8.4 + 1.3*t, 1.3 - 0.75*t**2, color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4)
    flow(ax, (8.45, 1.3), (9.15, 1.3))
    sym(ax, (9.35, 1.55), "V")
    dim(ax, (7.3, 3.7), (7.3, 1.3), 0, "h", label_pad=0.25, label_side=-1)
    dash(ax, (6.9, 1.3), (8.4, 1.3))


def _pipe_walls(ax, x0, x1, y, D):
    box(ax, x0, y - D/2, x1 - x0, D, fc=fs.FLUID["neutral"])
    line(ax, (x0, y + D/2), (x1, y + D/2))
    line(ax, (x0, y - D/2), (x1, y - D/2))


@figure("fluids", 12.0, 4.2)
def flow_meters(ax):
    """An orifice plate, a flow nozzle and a venturi in a pipe"""
    y, D, d = 1.7, 1.5, 0.75
    for k, (x0, name) in enumerate(((0.4, "orifice"), (4.3, "flow nozzle"), (8.2, "venturi"))):
        x1, xm = x0 + 3.4, x0 + 1.7
        if name == "venturi":
            top = [(x0, y + D/2), (xm - 0.75, y + D/2), (xm - 0.25, y + d/2), (xm + 0.1, y + d/2), (x1 - 0.35, y + D/2), (x1, y + D/2)]
            bot = [(a, 2*y - b) for a, b in top]
            poly(ax, top + bot[::-1], fc=fs.FLUID["neutral"])
            line(ax, *top)
            line(ax, *bot)
            taps = (xm - 1.1, xm - 0.08)
        else:
            _pipe_walls(ax, x0, x1, y, D)
            if name == "orifice":
                for s in (1, -1):
                    box(ax, xm - 0.06, y + s*d/2 if s > 0 else y - D/2, 0.12, (D - d)/2, fc=fs.INK, z=4)
            else:
                for s in (1, -1):
                    poly(ax, [(xm - 0.5, y + s*D/2), (xm - 0.5, y + s*(D/2 - 0.08)), (xm - 0.05, y + s*d/2), (xm + 0.25, y + s*d/2),
                              (xm + 0.25, y + s*D/2)], fc=fs.INK, z=4)
            taps = (xm - 0.9, xm + 0.45)
        for x in taps:
            thin(ax, (x, y + D/2), (x, y + D/2 + 0.75))
        thin(ax, (taps[0], y + D/2 + 0.75), (taps[1], y + D/2 + 0.75))
        sym(ax, ((taps[0] + taps[1])/2, y + D/2 + 1.0), r"\Delta p", size="small")
        flow(ax, (x0 + 0.1, y), (x0 + 0.7, y))
        note(ax, (xm, 0.3), name)
        if k == 0:
            dim(ax, (x0 + 1.05, y - D/2), (x0 + 1.05, y + D/2), 0, "D", label_pad=0.22, label_side=-1)
            dim(ax, (xm + 0.75, y - d/2), (xm + 0.75, y + d/2), 0, "d", label_pad=0.2)


@figure("fluids", 12.2, 4.8)
def orifice_taps(ax):
    """An orifice plate of bore d in a pipe of diameter D, with its corner taps, flange taps, and D and D/2 taps"""
    y, D, d, x0, x1, xp, t = 2.1, 2.0, 1.0, 2.2, 10.4, 5.6, 0.16
    _pipe_walls(ax, x0, x1, y, D)
    for s in (1, -1):
        box(ax, xp, y + d/2 if s > 0 else y - D/2, t, (D - d)/2, fc=fs.INK, z=4)
    flow(ax, (0.5, y), (1.9, y))
    top = y + D/2
    # each pair's lines rise to a height of their own, where it's named
    for up, down, h, name in ((0.0, t, 0.45, "corner"), (0.55, t + 0.55, 0.95, "flange"), (D, D/2, 1.45, "$D$ and $D/2$")):
        a, b = xp - up, xp + down
        for x in (a, b):
            thin(ax, (x, top), (x, top + h))
            point(ax, (x, top + h), 0.05)
        note(ax, (xp + D/2 + 0.3, top + h), name, ha="left")
        thin(ax, (b + 0.12, top + h), (xp + D/2 + 0.2, top + h), ls=(0, (1, 3)))
    dim(ax, (3.0, y - D/2), (3.0, y + D/2), 0, "D", label_pad=0.22, label_side=-1)
    dim(ax, (xp + 0.7, y - d/2), (xp + 0.7, y + d/2), 0, "d", label_pad=0.2)
    dim(ax, (xp - D, y - D/2), (xp, y - D/2), -0.45, "D")
    dim(ax, (xp, y - D/2), (xp + D/2, y - D/2), -0.45, "D/2")


@figure("fluids", 10.6, 6.0)
def pipe_system(ax):
    """A pump lifting liquid from one reservoir to another"""
    # reservoirs
    box(ax, 0.5, 0.9, 2.6, 1.3)
    line(ax, (0.5, 2.7), (0.5, 0.9), (3.1, 0.9), (3.1, 2.7))
    thin(ax, (0.5, 2.2), (3.1, 2.2))
    surface_mark(ax, 2.7, 2.2)
    box(ax, 7.4, 3.7, 2.6, 1.3)
    line(ax, (7.4, 5.5), (7.4, 3.7), (10.0, 3.7), (10.0, 5.5))
    thin(ax, (7.4, 5.0), (10.0, 5.0))
    surface_mark(ax, 9.4, 5.0)
    fs.marker(ax, (1.8, 2.2), "1", r=0.2)
    fs.marker(ax, (8.6, 5.0), "2", r=0.2)
    # the pipe and the pump
    line(ax, (2.6, 1.3), (4.1, 1.3), lw=2.2)
    line(ax, (4.9, 1.3), (6.3, 1.3), (6.3, 4.1), (7.4, 4.1), lw=2.2)
    disk(ax, (4.5, 1.3), 0.42, fc="white")
    poly(ax, [(4.25, 1.05), (4.25, 1.55), (4.82, 1.3)], fc=fs.INK, z=4)
    note(ax, (4.5, 0.6), "pump")
    sym(ax, (4.5, 2.05), "h_{pump}", size="small")
    flow(ax, (5.3, 1.6), (6.0, 1.6))
    sym(ax, (5.65, 1.95), r"\dot{V}", size="small")
    note(ax, (6.55, 2.9), "losses $h_L$", ha="left")
    # heights above a datum
    thin(ax, (0.3, 0.35), (10.2, 0.35))
    note(ax, (5.3, 0.14), "datum")
    dim(ax, (1.0, 0.35), (1.0, 2.2), 0, "z_1", label_pad=0.3)
    dim(ax, (9.0, 0.35), (9.0, 5.0), 0, "z_2", label_pad=0.3)
    sym(ax, (2.5, 2.95), "p_1", size="small")
    sym(ax, (8.0, 5.3), "p_2", size="small")


@figure("fluids", 10.0, 3.6)
def area_change(ax):
    """A sudden expansion and a sudden contraction of a pipe"""
    y, D, d = 1.8, 2.0, 0.9
    for x0, big_first in ((0.4, False), (5.4, True)):
        xm, x1 = x0 + 2.0, x0 + 4.2
        a, b = (D, d) if big_first else (d, D)
        top = [(x0, y + a/2), (xm, y + a/2), (xm, y + b/2), (x1, y + b/2)]
        bot = [(p, 2*y - q) for p, q in top]
        poly(ax, top + bot[::-1], fc=fs.FLUID["neutral"])
        line(ax, *top)
        line(ax, *bot)
        flow(ax, (x0 + 0.15, y), (x0 + 1.0, y))
        xs, xl = (x0 + 1.4, x1 - 0.9) if not big_first else (x1 - 0.9, x0 + 1.4)
        dim(ax, (xs, y - d/2), (xs, y + d/2), 0, "d", label_pad=0.2)
        dim(ax, (xl, y - D/2), (xl, y + D/2), 0, "D", label_pad=0.22)
        # the eddies in the corners
        for s in (1, -1):
            cx = xm + 0.45 if not big_first else xm + 0.32
            cy = y + s*(D/2 - 0.3) if not big_first else y + s*(d/2 - 0.13)
            w, h = (0.6, 0.36) if not big_first else (0.4, 0.14)
            ax.add_patch(Ellipse((cx, cy), w, h, facecolor="none", edgecolor=fs.ROLE["flow"], lw=fs.LW["thin"], zorder=4))
        note(ax, ((x0 + x1)/2, 0.28), "sudden contraction" if big_first else "sudden expansion")
    sym(ax, (1.05, 2.12), "V", size="small")
    sym(ax, (9.0, 2.12), "V", size="small")


def _profile(ax, x, y0, y1, u, n=7, linear=False, both=True):
    """Velocity arrows across a gap from y0 to y1, of largest length u"""
    ys = np.linspace(y0, y1, n + 2)[1:-1]
    for y in ys:
        s = (y - y0)/(y1 - y0)
        length = u*s if linear else u*4*s*(1 - s)
        fs.flow_arrow(ax, (x, y), (x + max(length, 0.12), y), head=min(0.15, 0.5*max(length, 0.12)))
    s = np.linspace(0, 1, 60)
    ax.plot(x + u*(s if linear else 4*s*(1 - s)), y0 + (y1 - y0)*s, color=fs.ROLE["flow"], lw=fs.LW["thin"], zorder=4)
    thin(ax, (x, y0), (x, y1))


@figure("fluids", 12.4, 4.2)
def laminar_flows(ax):
    """Laminar flow in a tube, between plates, with a sliding plate, and in an annulus"""
    # a tube, or two plates: the same picture in section
    for x0, name, s in ((0.4, "tube", "D"), (3.5, "parallel plates", "h")):
        box(ax, x0, 1.3, 2.7, 1.7, fc=fs.FLUID["neutral"])
        ground(ax, x0, x0 + 2.7, 1.3)
        ground(ax, x0, x0 + 2.7, 3.0, down=False)
        _profile(ax, x0 + 0.5, 1.3, 3.0, 1.1)
        dim(ax, (x0 + 2.25, 1.3), (x0 + 2.25, 3.0), 0, s, label_pad=0.22)
        note(ax, (x0 + 1.35, 0.35), name)
    sym(ax, (1.75, 3.7), r"\Delta p \;\mathrm{over}\; L", size="small")
    # Couette flow
    x0 = 6.6
    box(ax, x0, 1.3, 2.7, 1.3, fc=fs.FLUID["neutral"])
    ground(ax, x0, x0 + 2.7, 1.3)
    box(ax, x0, 2.6, 2.7, 0.3, fc=SOLID, ec=fs.INK, z=3)
    _profile(ax, x0 + 0.5, 1.3, 2.6, 1.2, n=5, linear=True)
    vector(ax, (x0 + 1.0, 3.25), (x0 + 2.2, 3.25))
    sym(ax, (x0 + 2.45, 3.3), "V", ha="left")
    dim(ax, (x0 + 2.35, 1.3), (x0 + 2.35, 2.6), 0, "h", label_pad=0.2)
    sym(ax, (x0 + 1.75, 1.75), r"\mu", size="small")
    note(ax, (x0 + 1.35, 0.35), "sliding plate")
    # an annulus, seen along the flow
    c = (11.0, 2.15)
    disk(ax, c, 1.25, fc=fs.FLUID["neutral"])
    disk(ax, c, 0.55, fc=SOLID)
    dim(ax, c, (c[0] + 1.25*math.cos(0.7), c[1] + 1.25*math.sin(0.7)), 0)
    sym(ax, (c[0] + 0.52, c[1] + 0.82), "r_o", size="small")
    dim(ax, c, (c[0] - 0.55, c[1]), 0, "r_i", label_pad=0.22)
    note(ax, (c[0], 0.35), "annulus")


@figure("fluids", 5.6, 5.0)
def falling_film(ax):
    """A liquid film falling down a wall"""
    solid(ax, 0.7, 0.5, 0.6, 3.6, "metal")
    d = 1.1
    box(ax, 1.3, 0.5, d, 3.6)
    thin(ax, (1.3 + d, 0.5), (1.3 + d, 4.1))
    for k, s in enumerate(np.linspace(0.2, 1.0, 5)):
        x = 1.3 + d*s
        length = 1.2*(2*s - s*s)
        flow(ax, (x, 3.3), (x, 3.3 - length))
    dim(ax, (1.3, 4.1), (1.3 + d, 4.1), 0.3, r"\delta")
    vector(ax, (3.6, 3.9), (3.6, 2.7))
    sym(ax, (3.85, 3.3), "g", ha="left")
    sym(ax, (3.3, 1.6), r"\Gamma", ha="left")
    note(ax, (3.3, 1.15), "mass flow per\nwidth of wall", ha="left")
    sym(ax, (1.85, 1.2), r"\rho,\,\mu", size="small")


@figure("fluids", 10.4, 3.8)
def water_hammer(ax):
    """A pressure wave travelling up a pipe from a valve that has just closed"""
    box(ax, 0.4, 1.0, 2.0, 2.3)
    line(ax, (0.4, 3.6), (0.4, 1.0), (2.4, 1.0), (2.4, 1.2))
    line(ax, (2.4, 1.9), (2.4, 3.6))
    thin(ax, (0.4, 3.3), (2.4, 3.3))
    surface_mark(ax, 1.0, 3.3)
    xw = 6.2
    box(ax, 2.4, 1.2, xw - 2.4, 0.7)
    box(ax, xw, 1.2, 9.0 - xw, 0.7, fc="#a8d6df")              # stopped and compressed: a shade deeper
    line(ax, (2.4, 1.9), (9.0, 1.9))
    line(ax, (2.4, 1.2), (9.0, 1.2))
    box(ax, 9.0, 0.95, 0.16, 1.2, fc=fs.INK, z=4)
    note(ax, (9.1, 0.6), "valve, closed")
    dash(ax, (xw, 0.9), (xw, 2.2))
    vector(ax, (xw, 2.45), (xw - 1.2, 2.45))
    sym(ax, (xw - 1.45, 2.5), "a", ha="right")
    flow(ax, (3.5, 1.55), (4.4, 1.55))
    sym(ax, (4.75, 1.55), "V", ha="left", size="small")
    sym(ax, (7.6, 1.55), r"p + \Delta p", size="small")
    note(ax, (7.6, 2.3), "at rest")
    dim(ax, (2.9, 1.2), (2.9, 1.9), 0, "D", label_pad=0.24, label_side=-1)


def _cup(ax, c, r, open_left, deep=False):
    a0, a1 = (-90, 90) if open_left else (90, 270)
    ax.add_patch(Arc(c, 2*r, 2*r, theta1=a0, theta2=a1, color=fs.INK, lw=2.2, zorder=3))
    if deep:
        ax.add_patch(Ellipse(c, 0.32*r, 2*r, facecolor="none", edgecolor=fs.INK, lw=fs.LW["thin"], zorder=3))


@figure("fluids", 13.2, 6.6)
def bluff_bodies(ax):
    """Ten bluff shapes with their drag coefficients, the flow from the left"""
    names = ["flat plate", "square cylinder,\nface forward", "square cylinder,\ncorner forward", "half tube,\nopen side upstream", "half tube,\nopen side downstream",
             "disk", "cube,\nface forward", "cube,\ncorner forward", "hollow hemisphere,\nopen side upstream", "hollow hemisphere,\nopen side downstream"]
    values = [2.0, 2.1, 1.6, 2.3, 1.2, 1.17, 1.05, 0.8, 1.42, 0.38]
    for k, (name, value) in enumerate(zip(names, values)):
        col, row = k % 5, k//5
        cx, cy = 1.75 + 2.5*col, 5.2 - 3.1*row
        flow(ax, (cx - 1.25, cy), (cx - 0.65, cy))
        r = 0.42
        if k == 0:
            line(ax, (cx, cy - r), (cx, cy + r), lw=3)
        elif k in (1, 6):
            box(ax, cx - r, cy - r, 2*r, 2*r, fc=SOLID, ec=fs.INK, z=3)
            if k == 6:
                line(ax, (cx - r, cy + r), (cx - r + 0.25, cy + r + 0.22), (cx + r + 0.25, cy + r + 0.22), (cx + r + 0.25, cy - r + 0.22), (cx + r, cy - r))
                line(ax, (cx + r, cy + r), (cx + r + 0.25, cy + r + 0.22))
        elif k in (2, 7):
            poly(ax, [(cx - 1.3*r, cy), (cx, cy + 1.3*r), (cx + 1.3*r, cy), (cx, cy - 1.3*r)], fc=SOLID, ec=fs.INK, z=3)
            if k == 7:
                line(ax, (cx, cy + 1.3*r), (cx, cy - 1.3*r), lw=fs.LW["thin"])
        elif k in (3, 8):
            _cup(ax, (cx - 0.1, cy), r, True, deep=k == 8)
        elif k in (4, 9):
            _cup(ax, (cx + 0.1, cy), r, False, deep=k == 9)
        else:
            ax.add_patch(Ellipse((cx, cy), 0.3*r, 2*r, facecolor=SOLID, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))
        sym(ax, (cx, cy - 0.95), f"C_D = {value:g}", size="small")
        note(ax, (cx, cy - 1.55), name, va="center")
    note(ax, (0.25, 6.25), "long across the flow (two-dimensional)", ha="left")
    note(ax, (0.25, 3.15), "three-dimensional", ha="left")


@plot("fluids", 4.4, 3.0)
def drag_curves(ax):
    """Drag coefficients of a smooth sphere and a smooth cylinder against the Reynolds number"""
    Re = np.logspace(-1, np.log10(2e5), 300)
    sphere = 24/Re*(1 + 0.15*Re**0.687) + 0.42/(1 + 4.25e4*Re**-1.16)
    ax.loglog(Re, sphere, color=fs.SERIES[0], lw=fs.LW["data"])
    Rc = Re[Re >= 1]
    ax.loglog(Rc, 1 + 10/Rc**(2/3), color=fs.SERIES[1], lw=fs.LW["data"])
    Rs = Re[Re <= 3]
    ax.loglog(Rs, 24/Rs, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    ax.set_xlim(0.1, 2e5)
    ax.set_ylim(0.2, 400)
    ax.set_xlabel(r"Reynolds number, $\mathrm{Re}_D$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"drag coefficient, $C_D$", fontsize=fs.FONT["small"])
    ax.text(3e3, 0.24, "sphere", color=fs.SERIES[0], fontsize=fs.FONT["small"])
    ax.text(3e2, 1.45, "cylinder", color=fs.SERIES[1], fontsize=fs.FONT["small"])
    at = 0.5
    below = 0.85
    slope = math.degrees(math.atan(-below*24/at**2))   # of a line parallel to the dashed one, in the axes' own values
    ax.text(at, below*24/at, "Stokes, $24/\\mathrm{Re}_D$", color=fs.INK2, fontsize=fs.FONT["small"], ha="center", va="top",
            rotation=slope, rotation_mode="anchor", transform_rotates_text=True)


@figure("fluids", 5.0, 4.8)
def falling_sphere(ax):
    """The forces on a sphere falling at its terminal velocity"""
    c, r = (2.4, 2.5), 0.9
    box(ax, 0.3, 0.3, 4.4, 4.2, fc=fs.FLUID["neutral"])
    disk(ax, c, r)
    vector(ax, c, (c[0], c[1] - 1.75))
    sym(ax, (c[0] + 0.22, c[1] - 1.7), "W", ha="left")
    vector(ax, (c[0] - 0.3, c[1]), (c[0] - 0.3, c[1] + 1.55))
    sym(ax, (c[0] - 0.5, c[1] + 1.6), "F_D", ha="right")
    vector(ax, (c[0] + 0.3, c[1]), (c[0] + 0.3, c[1] + 1.3))
    sym(ax, (c[0] + 0.5, c[1] + 1.35), "F_B", ha="left")
    flow(ax, (4.0, 3.4), (4.0, 2.2))
    sym(ax, (4.0, 3.7), "V_t")
    dim(ax, (c[0] - r, c[1] - r), (c[0] - r, c[1] + r), 0.5, "D")
    sym(ax, (c[0] + 0.35, c[1] - 0.4), r"\rho_p", size="small")
    sym(ax, (0.8, 0.75), r"\rho,\,\mu", size="small")


def _airfoil(ax, x0, y0, chord, angle):
    t = 0.5 - 0.5*np.cos(np.linspace(0, np.pi, 60))   # closest together at the rounded leading edge
    half = 0.6*(0.2969*np.sqrt(t) - 0.1260*t - 0.3516*t**2 + 0.2843*t**3 - 0.1015*t**4)   # a 12% thick section
    camber = 0.08*4*t*(1 - t)
    xs = np.concatenate([t, t[::-1]])
    ys = np.concatenate([camber + half, (camber - half)[::-1]])
    a = math.radians(-angle)
    X = x0 + chord*(xs*math.cos(a) - ys*math.sin(a))
    Y = y0 + chord*(xs*math.sin(a) + ys*math.cos(a))
    poly(ax, list(zip(X, Y)), fc=SOLID, ec=fs.INK, z=3)
    return (x0 + chord*math.cos(a), y0 + chord*math.sin(a))


@figure("fluids", 11.6, 4.6)
def wing(ax):
    """An airfoil at an angle of attack, and a wing's planform"""
    for y in (1.2, 2.3, 3.4):
        flow(ax, (0.3, y), (1.3, y))
    sym(ax, (0.8, 3.8), "V")
    x0, y0 = 2.2, 2.55
    _airfoil(ax, x0, y0, 3.0, 12)
    # the angle of attack, between the stream's direction and the chord, both carried on past the trailing edge
    a = math.radians(12)
    dash(ax, (x0, y0), (x0 + 4.5, y0), z=3.5)
    dash(ax, (x0, y0), (x0 + 4.5*math.cos(a), y0 - 4.5*math.sin(a)), z=3.5)
    arc(ax, (x0, y0), 3.75, -12, 0)
    sym(ax, (x0 + 4.0, y0 - 0.42), r"\alpha", size="small")
    q = (x0 + 0.9, y0)
    vector(ax, q, (q[0], q[1] + 1.7))
    sym(ax, (q[0] - 0.2, q[1] + 1.7), "F_L", ha="right")
    vector(ax, q, (q[0] + 1.3, q[1]))
    sym(ax, (q[0] + 1.35, q[1] + 0.28), "F_D", ha="left", size="small")
    note(ax, (3.7, 0.4), "section")
    # the planform
    px, py, b, cw = 7.7, 1.5, 3.4, 1.0
    poly(ax, [(px, py), (px + b, py + 0.25), (px + b, py + 0.25 + 0.6*cw), (px, py + cw*1.25)], fc=SOLID, ec=fs.INK, z=3)
    poly(ax, [(px, py), (px - 0.0, py + cw*1.25), (px - 0.25, py + cw*1.25), (px - 0.25, py)], fc="#c3cad1", ec=fs.INK, z=3)
    dim(ax, (px, py + cw*1.25), (px + b, py + cw*1.25), 0.75, text="half the span", label_pad=0.25)
    sym(ax, (px + 1.7, py + 0.65), "A_p/2", size="small")
    note(ax, (px + 1.6, 0.4), r"planform: $\mathit{AR}$ = span$^2$/$A_p$")


@figure("fluids", 9.6, 3.6)
def vortex_street(ax):
    """Vortices shed in turn from the two sides of a cylinder"""
    for y in (1.0, 1.8, 2.6):
        flow(ax, (0.3, y), (1.2, y))
    sym(ax, (0.75, 3.05), "V")
    c = (2.8, 1.8)
    disk(ax, c, 0.5)
    dim(ax, (c[0], c[1] - 0.5), (c[0], c[1] + 0.5), 0.8, "D")
    for k in range(6):
        x = 4.05 + 0.95*k
        up = k % 2 == 0
        y = 1.8 + (0.48 if up else -0.48)
        r = 0.3
        a0, a1 = (40, 330) if up else (30, 320)
        ax.add_patch(Arc((x, y), 2*r, 2*r, theta1=a0, theta2=a1, color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4))
        tip = math.radians(a0 if up else a1)
        d = -1 if up else 1
        px, py = x + r*math.cos(tip), y + r*math.sin(tip)
        tx, ty = -math.sin(tip)*d, math.cos(tip)*d
        ax.add_patch(FancyArrowPatch((px - 0.02*tx, py - 0.02*ty), (px + 0.16*tx, py + 0.16*ty), arrowstyle=fs.Stealth(0.2),
                                     mutation_scale=72*fs.UNIT, color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4, shrinkA=0, shrinkB=0))
    note(ax, (6.4, 0.4), "$f$ vortices a second from each side")


@figure("fluids", 6.8, 4.6)
def jet_vane(ax):
    """A jet turned through an angle by a fixed vane"""
    th = math.radians(60)
    R, w = 1.8, 0.5
    cx, cy = 3.2, 1.2 + R
    a = np.linspace(-90, -90 + 60, 30)
    outer = [(cx + R*math.cos(math.radians(t)), cy + R*math.sin(math.radians(t))) for t in a]
    inner = [(cx + (R - w)*math.cos(math.radians(t)), cy + (R - w)*math.sin(math.radians(t))) for t in a]
    poly(ax, [(0.5, 1.2), *outer, *inner[::-1], (0.5, 1.2 + w)], fc=fs.FLUID["neutral"])
    end_o, end_i = outer[-1], inner[-1]
    u = (math.cos(th), math.sin(th))
    poly(ax, [end_o, (end_o[0] + 1.3*u[0], end_o[1] + 1.3*u[1]), (end_i[0] + 1.3*u[0], end_i[1] + 1.3*u[1]), end_i], fc=fs.FLUID["neutral"])
    ax.plot(*zip(*outer), color=fs.INK, lw=3, zorder=4)
    flow(ax, (0.7, 1.45), (2.0, 1.45))
    mid = ((end_o[0] + end_i[0])/2, (end_o[1] + end_i[1])/2)
    flow(ax, (mid[0] + 0.15*u[0], mid[1] + 0.15*u[1]), (mid[0] + 1.2*u[0], mid[1] + 1.2*u[1]))
    sym(ax, (1.3, 2.05), "V,\\ A", size="small")
    dash(ax, end_o, (end_o[0] + 1.6, end_o[1]))
    arc(ax, end_o, 1.0, 0, 60)
    sym(ax, (end_o[0] + 1.2, end_o[1] + 0.5), r"\theta")
    vector(ax, (3.3, 0.95), (4.9, 0.95))
    sym(ax, (5.1, 0.95), "F", ha="left")
    note(ax, (3.9, 0.45), "on the vane, along the jet")


@figure("fluids", 10.2, 4.2)
def open_channel(ax):
    """Uniform flow in an open channel: along the channel, and its cross-section"""
    s = 0.09
    bed = lambda x: 1.6 - s*(x - 0.5)
    poly(ax, [(0.5, bed(0.5)), (5.3, bed(5.3)), (5.3, bed(5.3) + 1.3), (0.5, bed(0.5) + 1.3)])
    poly(ax, [(0.5, bed(0.5)), (5.3, bed(5.3)), (5.3, bed(5.3) - 0.25), (0.5, bed(0.5) - 0.25)], fc=SOLID, ec="none")
    line(ax, (0.5, bed(0.5)), (5.3, bed(5.3)))
    thin(ax, (0.5, bed(0.5) + 1.3), (5.3, bed(5.3) + 1.3))
    surface_mark(ax, 1.2, bed(1.2) + 1.3)
    flow(ax, (2.0, bed(2.0) + 0.7), (3.4, bed(3.4) + 0.7))
    sym(ax, (2.7, bed(2.7) + 1.0), "V", size="small")
    dim(ax, (4.5, bed(4.5)), (4.5, bed(4.5) + 1.3), 0, "y", label_pad=0.2)
    dash(ax, (3.4, bed(3.4) - 0.6), (5.3, bed(3.4) - 0.6))
    thin(ax, (3.4, bed(3.4) - 0.6), (5.3, bed(3.4) - 0.6 - s*1.9))
    sym(ax, (5.5, bed(3.4) - 0.72), "S_0", ha="left", size="small")
    note(ax, (2.9, 0.3), "along the channel")
    # the cross-section, a trapezoid
    pts = [(6.6, 2.9), (7.2, 1.3), (9.0, 1.3), (9.6, 2.9)]
    poly(ax, pts)
    ax.plot(*zip(*pts), color=fs.INK, lw=2.4, zorder=3)
    thin(ax, (6.6, 2.9), (9.6, 2.9))
    surface_mark(ax, 9.0, 2.9)
    sym(ax, (8.1, 2.1), "A")
    sym(ax, (6.0, 2.1), "P")
    note(ax, (6.0, 1.65), "wetted\nperimeter")
    note(ax, (8.1, 0.3), "cross-section: $R_h = A/P$")


@plot("fluids", 3.8, 3.0)
def specific_energy(ax):
    """Depth against specific energy for one flow rate per width"""
    yc = 1.0
    y = np.linspace(0.36, 3.2, 300)
    E = y + yc**3/(2*y**2)
    ax.plot(E, y, color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot([0, 3.4], [0, 3.4], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    ax.plot([1.5], [1.0], "o", color=fs.INK, ms=4)
    ax.plot([0, 1.5], [1, 1], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    ax.plot([1.5, 1.5], [0, 1], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    ax.set_xlim(0, 3.4)
    ax.set_ylim(0, 3.2)
    ax.set_xticks([1.5])
    ax.set_xticklabels(["$1.5\\,y_c$"])
    ax.set_yticks([1.0])
    ax.set_yticklabels(["$y_c$"])
    ax.set_xlabel("specific energy, $E_s$", fontsize=fs.FONT["small"])
    ax.set_ylabel("depth, $y$", fontsize=fs.FONT["small"])
    ax.text(2.75, 1.7, "subcritical,\n$\\mathrm{Fr} < 1$", fontsize=fs.FONT["small"], ha="center")
    ax.text(2.75, 0.85, "supercritical,\n$\\mathrm{Fr} > 1$", fontsize=fs.FONT["small"], ha="center")
    ax.text(2.6, 2.95, "$y = E_s$", fontsize=fs.FONT["small"], color=fs.INK2, rotation=40)
    ax.grid(False)


@figure("fluids", 9.6, 3.8)
def hydraulic_jump(ax):
    """A hydraulic jump from a shallow fast flow to a deep slow one"""
    y1, y2 = 0.55, 2.0
    x = np.linspace(3.6, 5.6, 40)
    s = (x - 3.6)/2.0
    top = 0.9 + y1 + (y2 - y1)*(3*s**2 - 2*s**3) + 0.08*np.sin(9*s)*(1 - s)
    poly(ax, [(0.5, 0.9), (9.1, 0.9), (9.1, 0.9 + y2), *zip(x[::-1], top[::-1]), (0.5, 0.9 + y1)])
    ground(ax, 0.5, 9.1, 0.9)
    thin(ax, (0.5, 0.9 + y1), (3.6, 0.9 + y1))
    ax.plot(x, top, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    thin(ax, (5.6, 0.9 + y2), (9.1, 0.9 + y2))
    surface_mark(ax, 8.3, 0.9 + y2)
    flow(ax, (0.9, 1.2), (2.6, 1.2))
    sym(ax, (1.7, 1.75), "V_1", size="small")
    flow(ax, (6.9, 1.8), (7.6, 1.8))
    sym(ax, (7.25, 2.2), "V_2", size="small")
    dim(ax, (3.1, 0.9), (3.1, 0.9 + y1), 0, "y_1", label_pad=0.28)
    dim(ax, (6.2, 0.9), (6.2, 0.9 + y2), 0, "y_2", label_pad=0.28)
    ax.add_patch(Arc((4.6, 2.05), 0.8, 0.5, theta1=20, theta2=320, color=fs.ROLE["flow"], lw=fs.LW["thin"], zorder=4))
    note(ax, (4.6, 3.3), "roller")


@figure("fluids", 11.0, 4.4)
def channel_sections(ax):
    """A trapezoidal channel, with its bed width, side slope and surface width, and a pipe flowing partly full, with the angle its surface subtends"""
    # the trapezoid: bed from x = 1.8 to 3.8, sides that go out 0.4 for each unit they rise
    out, depth, wall = 0.4, 1.5, 2.1
    left, right, bed = 1.8, 3.8, 1.0
    poly(ax, [(left - out*depth, bed + depth), (left, bed), (right, bed), (right + out*depth, bed + depth)])
    line(ax, (left - out*wall, bed + wall), (left, bed), (right, bed), (right + out*wall, bed + wall), lw=2.2)
    thin(ax, (left - out*depth, bed + depth), (right + out*depth, bed + depth))
    surface_mark(ax, 3.2, bed + depth)
    dim(ax, (left, bed - 0.3), (right, bed - 0.3), 0, "b", label_pad=0.26, label_side=-1)
    dim(ax, (left - out*depth, bed + depth + 0.85), (right + out*depth, bed + depth + 0.85), 0, "B", label_pad=0.28)
    dim(ax, (2.5, bed), (2.5, bed + depth), 0, "y", label_pad=0.22)
    # the side slope, as a small triangle on the right bank
    x0, y0 = right + out*0.45, bed + 0.45
    thin(ax, (x0, y0), (x0 + out*0.8, y0), (x0 + out*0.8, y0 + 0.8))
    sym(ax, (x0 + out*0.4, y0 - 0.22), "z", size="small")
    sym(ax, (x0 + out*0.8 + 0.2, y0 + 0.4), "1", size="small")
    sym(ax, (3.3, bed + 0.55), "A")
    note(ax, (2.8, 0.1), "a trapezoid; $z = 0$ is a rectangle, $b = 0$ a triangle")
    # the pipe
    cx, cy, r, y = 8.3, 2.35, 1.45, 1.05
    half = math.acos(1 - y/r)
    angles = np.linspace(-math.pi/2 - half, -math.pi/2 + half, 80)
    poly(ax, list(zip(cx + r*np.cos(angles), cy + r*np.sin(angles))))
    disk(ax, (cx, cy), r, fc="none", lw=2.2)
    ends = [(cx + r*math.cos(a), cy + r*math.sin(a)) for a in (-math.pi/2 - half, -math.pi/2 + half)]
    thin(ax, ends[0], ends[1])
    thin(ax, ends[0], (cx, cy), ends[1])
    arc(ax, (cx, cy), 0.42, math.degrees(-math.pi/2 - half), math.degrees(-math.pi/2 + half))
    sym(ax, (cx, cy - 0.68), r"\theta", size="small")
    point(ax, (cx, cy), r=0.045)
    dim(ax, (cx + r + 0.45, cy - r), (cx + r + 0.45, cy + r), 0, "D", label_pad=0.28)
    dim(ax, (cx - r - 0.4, cy - r), (cx - r - 0.4, cy - r + y), 0, "y", label_pad=0.25, label_side=-1)
    note(ax, (cx, 0.18), "a pipe that flows partly full")


def _zone_curves(normal, critical):
    """The three surfaces of a slope, each as depths at 60 places along it: above both depths, between them, below both"""
    s = np.linspace(0, 1, 60)
    high, low = max(normal, critical), min(normal, critical)
    mild = normal > critical
    if mild:
        above = high + 0.95*s**2.2                              # M1: from the normal depth, level at the dam
        between = high - 0.06 - (high - low - 0.06)*s**5        # M2: from the normal depth down to the critical depth
        below = 0.22 + (low - 0.3)*s**0.8                       # M3: up toward the critical depth
    else:
        above = high + 0.05 + 1.0*s**0.7                        # S1: up from the critical depth
        between = high - 0.04 - (high - low - 0.12)*(1 - (1 - s)**4)   # S2: down toward the normal depth
        below = 0.16 + (low - 0.24)*(1 - (1 - s)**2.4)          # S3: up toward the normal depth
    return s, above, between, below


@figure("fluids", 12.4, 5.0)
def gvf_profiles(ax):
    """Water surface profiles on a mild slope and on a steep one: the surface stays in the zone between the normal and critical depths that it starts in"""
    for x0, fall, normal, critical, letter, name in ((0.5, 0.35, 1.55, 0.85, "M", "mild slope: $y_n > y_c$"),
                                                     (6.7, 1.1, 0.7, 1.35, "S", "steep slope: $y_n < y_c$")):
        width, base = 5.2, 1.45
        bed = lambda x: base - fall*(x - x0)/width + (0.55 if letter == "S" else 0.0)      # noqa: E731
        xs = x0 + width*np.linspace(0, 1, 60)
        floor = np.array([bed(x) for x in xs])
        line(ax, (xs[0], floor[0]), (xs[-1], floor[-1]))
        poly(ax, [(xs[0], floor[0]), (xs[-1], floor[-1]), (xs[-1], floor[-1] - 0.18), (xs[0], floor[0] - 0.18)], fc=SOLID)
        for level, label, style in ((normal, "y_n", (0, (5, 3))), (critical, "y_c", (0, (1, 2)))):
            ax.plot(xs, floor + level, color=fs.INK2, lw=fs.LW["thin"], ls=style, zorder=2)
            sym(ax, (xs[-1] + 0.28, floor[-1] + level), label, size="small")
        _, above, between, below = _zone_curves(normal, critical)
        for number, depths in enumerate((above, between, below), start=1):
            ax.plot(xs, floor + depths, color=fs.ROLE["flow"], lw=fs.LW["data"], zorder=4)
            at, up = {"M": {1: (38, True), 2: (24, False), 3: (14, True)},
                      "S": {1: (38, True), 2: (16, True), 3: (16, False)}}[letter][number]
            note(ax, (xs[at], floor[at] + depths[at] + (0.24 if up else -0.26)), f"{letter}{number}")
        flow(ax, (x0 + 2.0, 4.55), (x0 + 3.2, 4.55))
        note(ax, (x0 + width/2, 0.22), name)


@figure("fluids", 11.4, 4.8)
def direct_step(ax):
    """Two sections a step apart: the energy line falls by the friction slope, the bed by its own, and the specific energy changes by the difference"""
    x1, x2 = 2.0, 7.6
    bed = lambda x: 1.55 - 0.1*(x - x1)          # noqa: E731
    depth = lambda x: 1.35 + 0.55*((x - x1)/(x2 - x1))**1.6        # noqa: E731
    head = lambda x: 0.55 - 0.3*(x - x1)/(x2 - x1)                 # noqa: E731  (the velocity head falls as the flow deepens)
    xs = np.linspace(x1 - 1.1, x2 + 0.9, 60)
    clipped = np.clip(xs, x1, x2)
    floor = np.array([bed(x) for x in xs])
    surface = floor + np.array([depth(x) for x in clipped])
    poly(ax, [*zip(xs, floor), *zip(xs[::-1], surface[::-1])])
    line(ax, (xs[0], floor[0]), (xs[-1], floor[-1]))
    ax.plot(xs, surface, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    energy = surface + np.array([head(x) for x in clipped])
    ax.plot(xs, energy, color=fs.SERIES[1], lw=fs.LW["data"], ls=(0, (5, 2)), zorder=4)
    note(ax, (x2 + 1.05, energy[-1] - 0.05), "energy line,\nslope $S_f$", ha="left")
    note(ax, (x2 + 1.05, floor[-1] + 0.05), "bed,\nslope $S_0$", ha="left")
    for x, name in ((x1, "1"), (x2, "2")):
        top = bed(x) + depth(x) + head(x)
        thin(ax, (x, bed(x)), (x, top))
        fs.marker(ax, (x, bed(x) - 0.38), name, r=0.18)
        dim(ax, (x + (0.55 if name == "1" else -0.55), bed(x)), (x + (0.55 if name == "1" else -0.55), top), 0, f"E_{name}",
            label_pad=0.3, label_side=1 if name == "1" else -1)
    # what the energy line and the bed fall by over the step
    level = bed(x1) + depth(x1) + head(x1)
    dash(ax, (x1, level), (x2 + 0.6, level))
    dim(ax, (x2 + 0.35, bed(x2) + depth(x2) + head(x2)), (x2 + 0.35, level), 0)
    note(ax, (x2 + 0.55, level + 0.25), r"$\bar{S}_f\,\Delta x$", ha="left")
    dash(ax, (x1, bed(x1)), (x2 + 0.6, bed(x1)))
    dim(ax, (x2 + 0.35, bed(x2)), (x2 + 0.35, bed(x1)), 0)
    note(ax, (x2 + 0.55, bed(x1) + 0.25), r"$S_0\,\Delta x$", ha="left")
    dim(ax, (x1, 0.3), (x2, 0.3), 0, r"\Delta x", label_pad=0.26)
    flow(ax, (4.1, bed(4.5) + 0.75), (5.3, bed(5.3) + 0.75))


@figure("fluids", 13.2, 4.6)
def weirs_and_gate(ax):
    """A sharp-crested weir, a V-notch, a broad-crested weir and a sluice gate"""
    # sharp-crested weir, from the side
    x0 = 0.4
    xs = np.linspace(0, 1, 20)
    upper = list(zip(x0 + 1.8 + 1.0*xs, 2.75 - 0.35*xs - 1.5*xs**2))
    lower = list(zip(x0 + 1.8 + 0.75*xs, 2.3 - 1.4*xs**2))
    poly(ax, upper + lower[::-1])
    ax.plot(*zip(*upper), color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    ax.plot(*zip(*lower), color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    s = np.linspace(0, 1, 30)
    surface = [(x0, 3.05), *zip(x0 + 0.7 + 1.1*s, 3.05 - 0.3*s**1.28)]   # level, then falling to meet the sheet's top at its slope
    poly(ax, [(x0, 0.9), (x0 + 1.8, 0.9), *surface[::-1]])
    ground(ax, x0, x0 + 3.0, 0.9)
    line(ax, (x0 + 1.8, 0.9), (x0 + 1.8, 2.3), lw=2.6)
    thin(ax, *surface)
    surface_mark(ax, x0 + 0.45, 3.05)
    dash(ax, (x0 + 0.8, 2.3), (x0 + 1.8, 2.3))
    dim(ax, (x0 + 0.95, 2.3), (x0 + 0.95, 3.03), 0, "H", label_side=-1, label_pad=0.2)
    dim(ax, (x0 + 1.4, 0.9), (x0 + 1.4, 2.3), 0, "P_w", label_pad=0.3)
    note(ax, (x0 + 1.5, 0.3), "sharp-crested")
    # V-notch, seen along the flow
    x0 = 4.0
    box(ax, x0, 0.9, 2.4, 2.6, fc=SOLID, ec=fs.INK, z=2)
    poly(ax, [(x0 + 1.2, 1.5), (x0 + 2.05, 3.5), (x0 + 0.35, 3.5)], fc="white", ec=fs.INK, z=3)
    poly(ax, [(x0 + 1.2, 1.5), (x0 + 1.84, 3.0), (x0 + 0.56, 3.0)], fc=LIQUID, z=3.1)
    thin(ax, (x0 + 0.56, 3.0), (x0 + 1.84, 3.0), z=4)
    arc(ax, (x0 + 1.2, 1.5), 0.75, 67, 113)
    sym(ax, (x0 + 1.2, 2.5), r"\theta", size="small")
    dim(ax, (x0 + 2.4, 1.5), (x0 + 2.4, 3.0), -0.35, "H")
    dash(ax, (x0 + 1.2, 1.5), (x0 + 2.75, 1.5))
    dash(ax, (x0 + 1.84, 3.0), (x0 + 2.75, 3.0))
    note(ax, (x0 + 1.2, 0.3), "V-notch")
    # broad-crested weir
    x0 = 7.3
    s = np.linspace(0, 2.6, 80)
    drop = np.clip((s - 0.3)/1.1, 0, 1)
    top = 2.8 - 0.4*drop**2*(3 - 2*drop) - 1.2*(np.clip(s - 1.6, 0, None))**2    # down onto the crest, level, then over its end
    surface = list(zip(x0 + s, top))
    poly(ax, [(x0, 0.9), (x0 + 2.6, 0.9), *surface[::-1]])
    box(ax, x0 + 0.7, 0.9, 1.3, 1.0, fc=SOLID, ec=fs.INK, z=3)
    ground(ax, x0, x0 + 2.6, 0.9)
    thin(ax, *surface)
    surface_mark(ax, x0 + 0.22, 2.8)
    dash(ax, (x0, 1.9), (x0 + 0.7, 1.9))
    dim(ax, (x0 + 0.52, 1.9), (x0 + 0.52, 2.75), 0, "H", label_pad=0.24)
    sym(ax, (x0 + 1.5, 2.15), "y_c", size="small")
    note(ax, (x0 + 1.3, 0.3), "broad-crested")
    # sluice gate
    x0 = 10.3
    s = np.linspace(0, 0.88, 40)
    jet = list(zip(x0 + 1.12 + s, 1.15 + 0.15*np.exp(-s/0.18)))
    poly(ax, [(x0, 0.9), (x0 + 2.0, 0.9), *jet[::-1], (x0 + 1.0, 1.3), (x0 + 1.0, 3.1), (x0, 3.1)])
    ground(ax, x0, x0 + 2.0, 0.9)
    box(ax, x0 + 1.0, 1.3, 0.12, 2.6, fc=fs.INK, z=4)
    thin(ax, (x0, 3.1), (x0 + 1.0, 3.1))
    thin(ax, *jet)
    surface_mark(ax, x0 + 0.35, 3.1)
    dim(ax, (x0 + 0.7, 0.9), (x0 + 0.7, 3.1), 0, "y_1", label_pad=0.28)
    dim(ax, (x0 + 2.0, 0.9), (x0 + 2.0, 1.3), -0.3, "a")
    thin(ax, (x0 + 1.2, 1.3), (x0 + 2.1, 1.3))
    note(ax, (x0 + 1.0, 0.3), "sluice gate")


def _nozzle_wall(x):
    """Half-height of a converging-diverging nozzle, x from 0 to 1"""
    return np.where(x < 0.38, 0.55 + 0.75*np.cos(np.pi*x/0.76)**2, 0.55 + 0.6*(np.clip(x - 0.38, 0, None)/0.62)**1.3)


@figure("fluids", 9.6, 4.2)
def nozzle(ax):
    """A converging-diverging nozzle, sonic at its throat"""
    t = np.linspace(0, 1, 80)
    x, hgt = 1.4 + 6.6*t, _nozzle_wall(t)
    yc = 2.1
    poly(ax, [*zip(x, yc + hgt), *zip(x[::-1], (yc - hgt)[::-1])], fc=fs.FLUID["neutral"])
    ax.plot(x, yc + hgt, color=fs.INK, lw=fs.LW["outline"], zorder=3)
    ax.plot(x, yc - hgt, color=fs.INK, lw=fs.LW["outline"], zorder=3)
    line(ax, (0.5, yc), (8.9, yc), color=fs.INK2, lw=fs.LW["thin"], ls=(0, (8, 2, 1.5, 2)))
    xt = 1.4 + 6.6*0.38
    dim(ax, (xt, yc - 0.55), (xt, yc + 0.55), 0)
    sym(ax, (xt - 0.12, yc - 0.24), "A^*", ha="right", size="small")
    xa = 1.4 + 6.6*0.8
    ha = float(_nozzle_wall(np.array([0.8]))[0])
    dim(ax, (xa, yc - ha), (xa, yc + ha), 0)
    sym(ax, (xa - 0.12, yc - 0.24), "A", ha="right", size="small")
    sym(ax, (0.7, 2.75), "p_0,\\ T_0", size="small")
    for xx, text in ((2.6, r"\mathrm{Ma} < 1"), (xt, r"\mathrm{Ma} = 1"), (6.6, r"\mathrm{Ma} > 1")):
        sym(ax, (xx, 0.45), text, size="small")
    flow(ax, (1.6, yc + 0.3), (2.6, yc + 0.3))
    flow(ax, (7.0, yc + 0.3), (8.2, yc + 0.3))
    note(ax, (xt, 3.7), "throat")


@figure("fluids", 12.4, 4.2)
def shocks(ax):
    """A normal shock, an oblique shock on a wedge, and an expansion fan around a corner"""
    # normal shock
    box(ax, 0.4, 1.1, 3.0, 2.0, fc=fs.FLUID["neutral"])
    line(ax, (0.4, 3.1), (3.4, 3.1))
    line(ax, (0.4, 1.1), (3.4, 1.1))
    line(ax, (1.9, 1.1), (1.9, 3.1), color=fs.ROLE["heat"], lw=2)
    flow(ax, (0.6, 2.1), (1.6, 2.1))
    flow(ax, (2.3, 2.1), (2.9, 2.1))
    sym(ax, (1.1, 2.6), r"\mathrm{Ma}_1 > 1", size="small")
    sym(ax, (2.65, 2.6), r"\mathrm{Ma}_2 < 1", size="small")
    fs.marker(ax, (1.1, 1.5), "1", r=0.18)
    fs.marker(ax, (2.65, 1.5), "2", r=0.18)
    note(ax, (1.9, 0.45), "normal shock")
    # oblique shock on a wedge
    x0, y0 = 4.4, 1.1
    th, be = math.radians(14), math.radians(42)
    poly(ax, [(x0 + 1.0, y0), (x0 + 3.6, y0), (x0 + 3.6, y0 + 2.6*math.tan(th))], fc=SOLID, ec=fs.INK, z=3)
    line(ax, (x0, y0), (x0 + 1.0, y0))
    line(ax, (x0 + 1.0, y0), (x0 + 1.0 + 2.3*math.cos(be), y0 + 2.3*math.sin(be)), color=fs.ROLE["heat"], lw=2)
    flow(ax, (x0 + 0.1, 2.3), (x0 + 1.3, 2.3))
    flow(ax, (x0 + 2.4, 1.95), (x0 + 2.4 + 0.9*math.cos(th), 1.95 + 0.9*math.sin(th)))
    sym(ax, (x0 + 0.7, 2.75), r"\mathrm{Ma}_1", size="small")
    arc(ax, (x0 + 1.0, y0), 0.9, 0, 42)
    sym(ax, (x0 + 2.12, y0 + 0.62), r"\beta", size="small")
    arc(ax, (x0 + 1.0, y0), 1.9, 0, 14)
    sym(ax, (x0 + 2.72, y0 - 0.34), r"\theta", size="small")
    thin(ax, (x0 + 2.68, y0 - 0.19), (x0 + 2.55, y0 + 0.2), z=5)
    note(ax, (x0 + 1.8, 0.45), "oblique shock")
    # expansion fan
    x0, y0 = 8.9, 2.3
    th = math.radians(18)
    poly(ax, [(x0, y0), (x0 + 1.2, y0), (x0 + 1.2 + 2.2*math.cos(th), y0 - 2.2*math.sin(th)), (x0 + 3.3, 0.9), (x0, 0.9)], fc=SOLID, ec="none", z=2)
    line(ax, (x0, y0), (x0 + 1.2, y0), (x0 + 1.2 + 2.2*math.cos(th), y0 - 2.2*math.sin(th)))
    for a in (70, 58, 46, 34):
        thin(ax, (x0 + 1.2, y0), (x0 + 1.2 + 1.7*math.cos(math.radians(a)), y0 + 1.7*math.sin(math.radians(a))))
    flow(ax, (x0 + 0.1, 3.2), (x0 + 1.1, 3.2))
    flow(ax, (x0 + 2.35, 2.8), (x0 + 2.35 + 0.9*math.cos(th), 2.8 - 0.9*math.sin(th)))
    sym(ax, (x0 + 0.55, 3.65), r"\mathrm{Ma}_1", size="small")
    sym(ax, (x0 + 3.05, 3.0), r"\mathrm{Ma}_2", size="small")
    dash(ax, (x0 + 1.2, y0), (x0 + 3.2, y0))
    arc(ax, (x0 + 1.2, y0), 1.6, -18, 0)
    sym(ax, (x0 + 3.15, y0 - 0.28), r"\theta", size="small")
    note(ax, (x0 + 1.7, 0.45), "expansion fan")
    sym(ax, (4.4 + 3.35, 2.55), r"\mathrm{Ma}_2", size="small")


@figure("fluids", 10.0, 3.8)
def duct_flow(ax):
    """Flow in a duct of constant area with friction (Fanno) and with heating (Rayleigh)"""
    for x0, name in ((0.4, "friction"), (5.4, "heating")):
        box(ax, x0, 1.4, 4.2, 1.2, fc=fs.FLUID["neutral"])
        line(ax, (x0, 2.6), (x0 + 4.2, 2.6))
        line(ax, (x0, 1.4), (x0 + 4.2, 1.4))
        flow(ax, (x0 + 0.2, 2.0), (x0 + 1.1, 2.0))
        sym(ax, (x0 + 0.65, 2.3), r"\mathrm{Ma}", size="small")
        sym(ax, (x0 + 3.65, 2.0), r"\mathrm{Ma} = 1", size="small")
    dim(ax, (0.4, 1.4), (4.6, 1.4), -0.55, "L^*")
    dim(ax, (2.3, 1.4), (2.3, 2.6), 0, "D", label_pad=0.22)
    note(ax, (2.5, 3.1), "wall friction, $f$")
    for x in (6.6, 7.5, 8.4):
        fs.heat_arrow(ax, (x, 3.4), (x, 2.7), width=0.14)
    note(ax, (7.5, 3.6), "heat added")
    sym(ax, (6.3, 0.75), "T_0", size="small")
    sym(ax, (9.0, 0.75), "T_0^*", size="small")
    thin(ax, (6.3, 1.0), (6.3, 1.35))
    thin(ax, (9.0, 1.0), (9.0, 1.35))


@figure("fluids", 5.6, 5.6)
def packed_bed_flow(ax):
    """Flow up through a packed bed of particles"""
    box(ax, 1.4, 1.2, 2.6, 3.2, fc=fs.FLUID["neutral"])
    line(ax, (1.4, 0.5), (1.4, 5.1))
    line(ax, (4.0, 0.5), (4.0, 5.1))
    rng = np.random.default_rng(3)
    r = 0.2
    for j, y in enumerate(np.arange(1.2 + r, 4.4, 2*r*0.9)):
        for x in np.arange(1.4 + r + (0.2 if j % 2 else 0), 4.0 - r + 0.01, 2*r + 0.03):
            disk(ax, (x + rng.uniform(-0.02, 0.02), y), r, fc=SOLID, lw=fs.LW["thin"], z=2)
    for x in (2.0, 2.7, 3.4):
        flow(ax, (x, 0.45), (x, 1.05))
    sym(ax, (2.7, 0.2), "V")
    dim(ax, (4.0, 1.2), (4.0, 4.4), -0.5, "L")
    sym(ax, (0.75, 2.8), r"\Delta p")
    thin(ax, (1.0, 1.2), (1.35, 1.2))
    thin(ax, (1.0, 4.4), (1.35, 4.4))
    thin(ax, (1.0, 1.2), (1.0, 2.5))
    thin(ax, (1.0, 3.1), (1.0, 4.4))
    sym(ax, (4.75, 4.85), r"d_p,\ \varepsilon", size="small")
    thin(ax, (4.3, 4.7), (3.75, 4.25))


@figure("fluids", 10.6, 5.2)
def turbomachines(ax):
    """A centrifugal impeller with its outlet velocities, and the stream tube through a wind turbine"""
    c, r1, r2 = (2.6, 2.15), 0.6, 1.55
    disk(ax, c, r2, fc=fs.FLUID["neutral"])
    disk(ax, c, r1, fc="white")
    for a0 in range(0, 360, 60):
        t = np.linspace(0, 1, 20)
        rr = r1 + (r2 - r1)*t
        ang = np.radians(a0) - 0.9*t
        ax.plot(c[0] + rr*np.cos(ang), c[1] + rr*np.sin(ang), color=fs.INK, lw=fs.LW["outline"], zorder=3)
    ax.add_patch(FancyArrowPatch((c[0] + 0.38, c[1] + 0.1), (c[0] - 0.31, c[1] + 0.24), connectionstyle="arc3,rad=0.5",
                                 arrowstyle="-|>,head_length=0.2,head_width=0.08", mutation_scale=72*fs.UNIT, color=fs.INK, lw=fs.LW["flow"], zorder=6))
    sym(ax, (c[0] - 0.15, c[1] - 0.25), r"\omega", size="small")
    p = (c[0], c[1] + r2)
    vector(ax, p, (p[0] - 1.7, p[1]))
    sym(ax, (p[0] - 1.8, p[1]), "U_2", ha="right", size="small")
    flow(ax, p, (p[0] - 1.1, p[1] + 0.7))
    sym(ax, (p[0] - 0.4, p[1] + 0.55), "V_2", size="small")
    dash(ax, (p[0] - 1.1, p[1] + 0.7), (p[0] - 1.1, p[1]))
    # the tangential component is dimensioned above the velocities, clear of the vanes
    dim(ax, (p[0] - 1.1, p[1] + 0.7), (p[0], p[1] + 0.7), 0.35, "V_{t2}", label_pad=0.24)
    thin(ax, p, (p[0], p[1] + 0.8))
    dim(ax, c, (c[0] + r2*math.cos(-0.26), c[1] + r2*math.sin(-0.26)), 0)
    sym(ax, (c[0] + 1.22, c[1] - 0.02), "r_2", size="small")
    note(ax, (2.6, 0.25), "Impeller")
    # wind turbine stream tube
    x = np.linspace(5.4, 10.2, 50)
    s = (x - 5.4)/4.8
    half = 0.75 + 0.75*(3*s**2 - 2*s**3)
    poly(ax, [*zip(x, 2.5 + half), *zip(x[::-1], (2.5 - half)[::-1])], fc=fs.FLUID["neutral"])
    ax.plot(x, 2.5 + half, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=3)
    ax.plot(x, 2.5 - half, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=3)
    xr = 7.8
    hr = 0.75 + 0.75*0.5
    line(ax, (xr, 2.5 - hr), (xr, 2.5 + hr), lw=3)
    flow(ax, (5.5, 2.5), (6.9, 2.5))
    sym(ax, (6.2, 2.85), "V", size="small")
    flow(ax, (9.2, 2.5), (9.8, 2.5))
    sym(ax, (8.15, 3.95), "A", size="small")
    note(ax, (7.8, 0.25), "Rotor, swept area $A$")


@plot("fluids", 4.4, 3.2)
def standard_atmosphere(ax):
    """Temperature and pressure of the standard atmosphere against altitude"""
    G = 9.80665*0.0289644/8.31432
    h = np.linspace(0, 47, 471)
    T = np.where(h <= 11, 288.15 - 6.5*h, np.where(h <= 20, 216.65, np.where(h <= 32, 216.65 + (h - 20), 228.65 + 2.8*(h - 32))))
    p11 = 101.325*(216.65/288.15)**(G/0.0065)
    p20 = p11*np.exp(-G*9000/216.65)
    p32 = p20*(228.65/216.65)**(-G/0.001)
    p = np.where(h <= 11, 101.325*(T/288.15)**(G/0.0065), np.where(h <= 20, p11*np.exp(-G*1000*(h - 11)/216.65),
                 np.where(h <= 32, p20*(T/216.65)**(-G/0.001), p32*(T/228.65)**(-G/0.0028))))
    ax.plot(T, h, color=fs.SERIES[1], lw=fs.LW["data"])
    ax.set_xlim(200, 300)
    ax.set_ylim(0, 47)
    ax.set_xlabel("temperature, K", fontsize=fs.FONT["small"], color=fs.SERIES[1])
    ax.set_ylabel("altitude, km", fontsize=fs.FONT["small"])
    top = ax.twiny()
    top.semilogx(p, h, color=fs.SERIES[0], lw=fs.LW["data"])
    top.set_xlim(0.1, 200)
    top.set_xlabel("pressure, kPa", fontsize=fs.FONT["small"], color=fs.SERIES[0])
    top.tick_params(width=fs.LW["thin"], length=3, labelsize=fs.FONT["small"])
    for side in ("right",):
        top.spines[side].set_visible(False)
    for hh in (11, 20, 32):
        ax.axhline(hh, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    ax.set_yticks([0, 11, 20, 32, 47])


@figure("fluids", 8.6, 3.8)
def two_phase_tube(ax):
    """Annular two-phase flow in a tube: along it and across it"""
    box(ax, 0.4, 1.2, 4.6, 1.8, fc="white")
    box(ax, 0.4, 1.2, 4.6, 0.32)
    box(ax, 0.4, 2.68, 4.6, 0.32)
    line(ax, (0.4, 3.0), (5.0, 3.0))
    line(ax, (0.4, 1.2), (5.0, 1.2))
    flow(ax, (1.0, 2.1), (2.6, 2.1))
    note(ax, (3.6, 2.1), "vapor")
    flow(ax, (1.0, 1.36), (1.6, 1.36))
    note(ax, (5.2, 1.36), "liquid", ha="left")
    sym(ax, (2.7, 3.45), "m'',\\ X", size="small")
    c = (7.1, 2.1)
    disk(ax, c, 0.95, fc=LIQUID)
    disk(ax, c, 0.66, fc="white", lw=fs.LW["thin"])
    sym(ax, c, r"\alpha", size="small")
    dim(ax, (c[0] - 0.95, c[1] - 1.2), (c[0] + 0.95, c[1] - 1.2), -0.25, "D")
    note(ax, (7.1, 3.4), "the vapor's share\nof the cross-section")


@plot("fluids", 3.8, 2.9)
def pump_curves(ax):
    """A pump's head against flow rate at two speeds, with the points that correspond"""
    Q = np.linspace(0, 1.3, 100)
    for speed, color, name in ((1.0, fs.SERIES[0], "$N_1$"), (0.75, fs.SERIES[1], "$N_2 = 0.75\\,N_1$")):
        H = speed**2 - 0.55*Q**2
        keep = H >= 0
        ax.plot(Q[keep], H[keep], color=color, lw=fs.LW["data"])
        ax.text(0.015, speed**2 + 0.045, name, fontsize=fs.FONT["small"], color=color, va="bottom")
    for Q1 in (0.45, 0.85):
        H1 = 1 - 0.55*Q1**2
        q = np.linspace(0, Q1*1.08, 30)
        ax.plot(q, H1/Q1**2*q**2, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
        ax.plot([Q1, 0.75*Q1], [H1, 0.5625*H1], "o", color=fs.INK, ms=3.5, zorder=5)
    ax.text(0.9, 0.86, "corresponding points:\nflow as $N$, head as $N^2$", fontsize=fs.FONT["small"], color=fs.INK2, ha="left")
    _bare(ax, r"flow rate, $\dot{V}$", r"head, $h_{pump}$")
    ax.set_xlim(0, 1.75)
    ax.set_ylim(0, 1.2)


def _pump_curve(Q, shutoff=1.0, fall=0.55):
    return shutoff - fall*Q**2


@plot("fluids", 4.2, 3.0)
def pump_system_curves(ax):
    """A pump runs where its curve meets the system's: the static head and the head lost"""
    Q = np.linspace(0, 1.3, 120)
    static, rise = 0.3, 0.62
    pump, system = _pump_curve(Q), static + rise*Q**2
    ax.plot(Q[pump >= 0], pump[pump >= 0], color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot(Q[system <= 1.15], system[system <= 1.15], color=fs.SERIES[1], lw=fs.LW["data"])
    Q_op = ((1.0 - static)/(0.55 + rise))**0.5
    h_op = _pump_curve(Q_op)
    ax.plot([Q_op, Q_op], [0, h_op], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    ax.plot([0, Q_op], [h_op, h_op], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    ax.plot([0, 1.3], [static, static], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    ax.plot([Q_op], [h_op], "o", color=fs.INK, ms=4.5, zorder=6)
    ax.annotate("operating point", (Q_op, h_op), xytext=(14, 12), textcoords="offset points", fontsize=fs.FONT["small"],
                color=fs.INK, ha="left", arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW["thin"]))
    ax.text(0.04, 1.03, "pump, $h_{pump}$", fontsize=fs.FONT["small"], color=fs.SERIES[0], va="bottom")
    ax.text(1.1, 0.3 + rise*1.1**2 + 0.04, "system, $h_{sys}$", fontsize=fs.FONT["small"], color=fs.SERIES[1], ha="right", va="bottom")
    ax.text(1.32, static, "static head", fontsize=fs.FONT["small"], color=fs.INK2, va="center", ha="left")
    ax.annotate("", (1.05, static + rise*1.05**2 - 0.015), (1.05, static + 0.015),
                arrowprops=dict(arrowstyle="<->", color=fs.INK2, lw=fs.LW["thin"], shrinkA=0, shrinkB=0))
    ax.text(1.08, static + 0.33, "$h_L$", fontsize=fs.FONT["small"], color=fs.INK2, va="center", ha="left")
    _bare(ax, r"flow rate, $\dot{V}$", "head")
    ax.set_xlim(0, 1.75)
    ax.set_ylim(0, 1.25)


@plot("fluids", 4.2, 3.0)
def pumps_combined(ax):
    """Two like pumps in series give twice the head at each flow rate, and in parallel twice the flow at each head"""
    Q = np.linspace(0, 2.8, 240)
    one, series, parallel = _pump_curve(Q), 2*_pump_curve(Q), _pump_curve(Q/2)
    system = 0.35 + 0.34*Q**2
    for curve, color, name, at in ((one, fs.SERIES[0], "one pump", (0.05, 1.04)), (series, fs.SERIES[2], "two in series", (0.05, 2.04)),
                                   (parallel, fs.SERIES[3], "two in parallel", (2.02, 0.5))):
        keep = curve >= 0
        ax.plot(Q[keep], curve[keep], color=color, lw=fs.LW["data"])
        ax.text(*at, name, fontsize=fs.FONT["small"], color=color, va="bottom", ha="left")
        cross = np.argmin(np.abs(curve - system) + 10*(~keep))
        ax.plot([Q[cross]], [curve[cross]], "o", color=fs.INK, ms=3.5, zorder=6)
    keep = system <= 2.1
    ax.plot(Q[keep], system[keep], color=fs.SERIES[1], lw=fs.LW["data"])
    ax.text(Q[keep][-1] + 0.04, 2.1, "system", fontsize=fs.FONT["small"], color=fs.SERIES[1], va="center", ha="left")
    _bare(ax, r"flow rate, $\dot{V}$", "head")
    ax.set_xlim(0, 3.1)
    ax.set_ylim(0, 2.3)


def _pipe(ax, *points, lw=2.2):
    return line(ax, *points, lw=lw)


def _pump_symbol(ax, c, r=0.42):
    """A pump: a circle with a filled triangle pointing the way of the flow"""
    disk(ax, c, r, fc="white", z=4)
    poly(ax, [(c[0] - 0.6*r, c[1] - 0.6*r), (c[0] - 0.6*r, c[1] + 0.6*r), (c[0] + 0.76*r, c[1])], fc=fs.INK, z=5)


@figure("fluids", 11.0, 3.6)
def pipes_series_parallel(ax):
    """In series the flow is the same and the head losses add; in parallel the head loss is the same and the flows add"""
    # in series
    y = 1.8
    _pipe(ax, (0.5, y), (2.6, y), lw=3.4)
    _pipe(ax, (2.6, y), (4.8, y), lw=1.8)
    for x in (0.5, 2.6, 4.8):
        point(ax, (x, y), r=0.07)
    flow(ax, (0.7, y + 0.35), (1.5, y + 0.35))
    sym(ax, (1.1, y + 0.72), r"\dot{V}", size="small")
    flow(ax, (3.1, y + 0.35), (3.9, y + 0.35))
    sym(ax, (3.5, y + 0.72), r"\dot{V}", size="small")
    note(ax, (1.55, y - 0.42), "pipe a, loses $h_{L,a}$")
    note(ax, (3.7, y - 0.42), "pipe b, loses $h_{L,b}$")
    note(ax, (2.65, 0.45), "in series: $h_L = h_{L,a} + h_{L,b}$")
    # in parallel
    x0, x1 = 6.3, 10.5
    _pipe(ax, (x0 - 0.5, y), (x0, y))
    _pipe(ax, (x1, y), (x1 + 0.4, y))
    _pipe(ax, (x0, y), (x0 + 0.6, y + 0.75), (x1 - 0.6, y + 0.75), (x1, y), lw=3.0)
    _pipe(ax, (x0, y), (x0 + 0.6, y - 0.75), (x1 - 0.6, y - 0.75), (x1, y), lw=1.8)
    for x in (x0, x1):
        point(ax, (x, y), r=0.07)
    flow(ax, (7.9, y + 1.0), (8.8, y + 1.0))
    sym(ax, (8.35, y + 1.32), r"\dot{V}_a", size="small")
    flow(ax, (7.9, y - 0.5), (8.8, y - 0.5))
    sym(ax, (8.35, y - 0.2), r"\dot{V}_b", size="small")
    sym(ax, (x0 - 0.45, y + 0.35), r"\dot{V}", size="small")
    note(ax, (8.4, 0.45), r"in parallel: $\dot{V} = \dot{V}_a + \dot{V}_b$, one $h_L$")


@figure("fluids", 8.6, 5.4)
def suction_line(ax):
    """A pump drawing from a tank below it: the lift and the suction line's losses take from the head at its inlet"""
    box(ax, 0.6, 0.6, 3.4, 1.6)
    line(ax, (0.6, 2.9), (0.6, 0.6), (4.0, 0.6), (4.0, 2.9))
    thin(ax, (0.6, 2.2), (4.0, 2.2))
    surface_mark(ax, 1.3, 2.2)
    sym(ax, (2.2, 2.75), "p_{source}", size="small")
    # the suction line up to the pump, and the discharge
    _pipe(ax, (3.2, 1.1), (3.2, 4.3), (5.4, 4.3))
    _pump_symbol(ax, (5.82, 4.3))
    _pipe(ax, (6.24, 4.3), (8.0, 4.3))
    flow(ax, (6.7, 4.62), (7.6, 4.62))
    note(ax, (5.82, 3.55), "pump")
    note(ax, (4.3, 4.68), "suction line, $h_{L,s}$")
    thin(ax, (4.0, 2.2), (7.6, 2.2), ls=(0, (4, 3)))
    dim(ax, (7.2, 2.2), (7.2, 4.3), 0, "z_{pump}", label_pad=0.42)
    note(ax, (5.6, 1.25), "the liquid boils at the inlet\nwhere its pressure falls to $p_v$", ha="left")


@figure("fluids", 11.0, 6.2)
def grade_lines(ax):
    """The energy grade line falls along a pipe by the head lost; the hydraulic grade line is a velocity head below it"""
    # reservoirs
    box(ax, 0.4, 1.0, 2.0, 1.4)
    line(ax, (0.4, 2.9), (0.4, 1.0), (2.4, 1.0), (2.4, 2.9))
    thin(ax, (0.4, 2.4), (2.4, 2.4))
    surface_mark(ax, 0.9, 2.4)
    box(ax, 8.6, 3.6, 2.0, 1.4)
    line(ax, (8.6, 5.5), (8.6, 3.6), (10.6, 3.6), (10.6, 5.5))
    thin(ax, (8.6, 5.0), (10.6, 5.0))
    surface_mark(ax, 10.1, 5.0)
    # the pipe and the pump
    _pipe(ax, (2.4, 1.4), (4.0, 1.4))
    _pump_symbol(ax, (4.4, 1.4), r=0.4)
    _pipe(ax, (4.8, 1.4), (7.4, 1.4), (7.4, 4.0), (8.6, 4.0))
    note(ax, (4.4, 0.7), "pump")
    # the grade lines against distance along the pipe, drawn over the run
    egl = [(2.4, 2.4), (2.4, 2.3), (4.4, 2.05), (4.4, 5.75), (7.4, 5.38), (8.6, 5.18), (8.6, 5.0)]
    velocity_head = 0.3
    hgl = [(2.4, 2.3 - velocity_head), (4.4, 2.05 - velocity_head), (4.4, 5.75 - velocity_head), (7.4, 5.38 - velocity_head),
           (8.6, 5.18 - velocity_head)]
    line(ax, *egl, color=fs.SERIES[1], lw=fs.LW["data"], z=6)
    line(ax, *hgl, color=fs.SERIES[0], lw=fs.LW["data"], ls=(0, (5, 2)), z=6)
    ax.text(4.55, 5.86, "energy grade line", fontsize=fs.FONT["small"], color=fs.SERIES[1], va="bottom", ha="left")
    ax.text(4.55, 5.2, "hydraulic grade line", fontsize=fs.FONT["small"], color=fs.SERIES[0], va="top", ha="left")
    dim(ax, (3.7, 2.05), (3.7, 5.75), 0)
    thin(ax, (3.6, 5.75), (4.4, 5.75))
    sym(ax, (3.15, 4.2), "h_{pump}", size="small")
    dim(ax, (7.0, 5.43 - velocity_head), (7.0, 5.43), 0)
    note(ax, (7.15, 4.72), r"$V^2/2g$", ha="left")
    thin(ax, (0.2, 0.35), (10.8, 0.35))
    note(ax, (5.5, 0.14), "datum")
    note(ax, (2.2, 3.3), "falls by\nthe head lost", ha="center")


@figure("fluids", 9.6, 5.8)
def pipe_network(ax):
    """A network of pipes: the flows balance at each junction, and the head losses around each loop add up to nothing"""
    nodes = {"A": (2.6, 4.4), "B": (5.6, 4.4), "C": (8.4, 4.4), "D": (2.6, 1.6), "E": (5.6, 1.6), "F": (8.4, 1.6)}
    pipes = [("A", "B"), ("B", "C"), ("A", "D"), ("B", "E"), ("C", "F"), ("D", "E"), ("E", "F")]
    # the reservoir
    box(ax, 0.3, 4.0, 1.3, 0.9)
    line(ax, (0.3, 5.25), (0.3, 4.0), (1.6, 4.0), (1.6, 5.25))
    thin(ax, (0.3, 4.9), (1.6, 4.9))
    surface_mark(ax, 0.75, 4.9, s=0.16)
    _pipe(ax, (1.6, 4.4), nodes["A"])
    for a, b in pipes:
        _pipe(ax, nodes[a], nodes[b])
        (xa, ya), (xb, yb) = nodes[a], nodes[b]
        xm, ym, dx, dy = (xa + xb)/2, (ya + yb)/2, (xb - xa), (yb - ya)
        size = (dx*dx + dy*dy)**0.5
        ox, oy = (0.0, 0.28) if dy == 0 else (0.28, 0.0)
        flow(ax, (xm - 0.4*dx/size + ox, ym - 0.4*dy/size + oy), (xm + 0.4*dx/size + ox, ym + 0.4*dy/size + oy))
    for name, xy in nodes.items():
        disk(ax, xy, 0.13, fc="white", z=6)
    # the demands
    for name, (dx, dy) in (("C", (0.75, 0.0)), ("E", (0.0, -0.8)), ("F", (0.75, 0.0))):
        x, y = nodes[name]
        vector(ax, (x + 0.16*(dx != 0), y - 0.16*(dy != 0)), (x + dx, y + dy), color=fs.ROLE["flow"])
    sym(ax, (5.6 + 0.2, 1.6 - 0.62), r"\dot{V}_{demand}", size="small", ha="left")
    # the loops
    for cx in (4.1, 7.0):
        arc(ax, (cx, 3.0), 0.55, 40, 320)
        head_at = (cx + 0.55*math.cos(math.radians(40)), 3.0 + 0.55*math.sin(math.radians(40)))
        poly(ax, [(head_at[0] - 0.02, head_at[1] + 0.2), (head_at[0] + 0.17, head_at[1] - 0.02), (head_at[0] - 0.12, head_at[1] - 0.06)],
             fc=fs.INK2, z=5)
        sym(ax, (cx, 3.0), r"\Sigma h_L = 0", size="small")
    note(ax, (5.5, 5.25), r"at each junction $\Sigma\dot{V}_{in} = \Sigma\dot{V}_{out} + \dot{V}_{demand}$")


@figure("fluids", 10.8, 6.2)
def pipe_bend_forces(ax):
    """The fluid in a bend as a control volume: the pressure on its two ends, the momentum the flow brings in and carries out, and the force on the bend"""
    # a reducing bend that turns the flow a quarter turn, from along x to along y
    cx, cy, r_out, r_in, x0 = 5.6, 4.3, 2.6, 1.3, 2.6
    quarter = np.linspace(-math.pi/2, 0, 40)
    outer = [(x0, cy - r_out), *zip(cx + r_out*np.cos(quarter), cy + r_out*np.sin(quarter)), (cx + r_out, 5.6)]
    taper = r_in + 0.45*(3*np.linspace(0, 1, 40)**2 - 2*np.linspace(0, 1, 40)**3)
    inner = [(x0, cy - r_in), *zip(cx + taper*np.cos(quarter), cy + taper*np.sin(quarter)), (cx + r_in + 0.45, 5.6)]
    poly(ax, [*outer, *inner[::-1]], fc=fs.FLUID["neutral"])
    line(ax, *outer, lw=2.2)
    line(ax, *inner, lw=2.2)
    # the control volume's two ends
    dash(ax, (x0, cy - r_out - 0.25), (x0, cy - r_in + 0.25))
    dash(ax, (cx + r_in + 0.2, 5.6), (cx + r_out + 0.25, 5.6))
    fs.marker(ax, (x0, cy - r_out - 0.55), "1", r=0.2)
    fs.marker(ax, (cx + r_out + 0.6, 5.6), "2", r=0.2)
    y_in, x_out = cy - (r_out + r_in)/2, cx + (r_out + r_in + 0.45)/2
    flow(ax, (x0 - 1.1, y_in), (x0 - 0.1, y_in))
    sym(ax, (x0 - 0.15, y_in + 0.34), r"\rho\dot{V}V_1 + p_1A_1", size="small", ha="right")
    flow(ax, (x_out, 5.7), (x_out, 6.1))
    sym(ax, (x_out + 0.2, 5.95), r"\rho\dot{V}V_2", size="small", ha="left")
    vector(ax, (x_out - 0.45, 6.1), (x_out - 0.45, 5.65))
    sym(ax, (x_out - 0.62, 5.95), "p_2A_2", size="small", ha="right")
    # the force of the fluid on the bend, at the outside of the turn
    origin = (cx + r_out*math.cos(-math.pi/4), cy + r_out*math.sin(-math.pi/4))
    vector(ax, origin, (origin[0] + 1.5, origin[1]), lw=1.6)
    vector(ax, origin, (origin[0], origin[1] - 1.1), lw=1.6)
    sym(ax, (origin[0] + 1.75, origin[1]), "F_x", ha="left")
    sym(ax, (origin[0], origin[1] - 1.35), "F_y")
    thin(ax, (cx - 0.3, cy), (cx + 0.9, cy))
    thin(ax, (cx, cy - 0.3), (cx, cy + 0.9))
    arc(ax, (cx, cy), 0.6, 0, 90)
    sym(ax, (cx + 0.62, cy + 0.62), r"\theta", size="small")
    note(ax, (5.4, 0.3), "the force of the fluid on the bend; its supports hold it with the opposite")


@plot("fluids", 4.0, 3.0)
def flow_curves(ax):
    """Shear stress against shear rate: a Newtonian fluid, a shear-thinning and a shear-thickening power-law fluid, and a Bingham plastic with its yield stress"""
    rate = np.linspace(0, 1, 120)
    curves = ((rate, "Newtonian", fs.INK, "-", (0.98, 0.98, "left")),
              (0.95*rate**0.45, "shear thinning, $n < 1$", fs.SERIES[0], "-", (0.05, 0.8, "left")),
              (0.9*rate**1.9, "shear thickening, $n > 1$", fs.SERIES[1], "-", (0.56, 0.2, "left")),
              (0.32 + 0.5*rate, "Bingham plastic", fs.SERIES[2], "-", (1.02, 0.77, "left")))
    for stress, name, color, style, (x, y, ha) in curves:
        ax.plot(rate, stress, color=color, lw=fs.LW["data"], ls=style)
        ax.text(x, y, name, fontsize=fs.FONT["small"], color=color, ha=ha, va="bottom")
    ax.plot([0], [0.32], "o", color=fs.SERIES[2], ms=3.5)
    ax.text(-0.03, 0.32, r"$\tau_y$", fontsize=fs.FONT["small"], color=fs.SERIES[2], ha="right", va="center")
    _bare(ax, r"shear rate, $\dot{\gamma}$", r"shear stress, $\tau$")
    ax.set_xlim(0, 1.45)
    ax.set_ylim(0, 1.15)


@plot("fluids", 4.0, 3.0)
def non_newtonian_profiles(ax):
    """Velocity across a pipe in laminar flow at one flow rate: a Newtonian fluid's parabola, a shear-thinning fluid's flatter profile, and a Bingham plastic's plug"""
    r = np.linspace(-1, 1, 201)
    away = np.abs(r)
    n = 0.35
    thinning = (3*n + 1)/(n + 1)*(1 - away**((n + 1)/n))
    xi = 0.45                                                   # the plug's radius over the pipe's
    outside = np.maximum(away, xi)
    plastic = (1 - outside**2)/2 - xi*(1 - outside)
    plastic /= 2*np.trapezoid(plastic[100:]*away[100:], away[100:])     # to the same mean velocity, 1
    for u, name, color, at in ((2*(1 - r**2), "Newtonian", fs.INK, (1.72, 0.42)), (thinning, "shear thinning", fs.SERIES[0], (1.0, -0.86)),
                               (plastic, "Bingham plastic", fs.SERIES[2], (0.5, 0.0))):
        ax.plot(u, r, color=color, lw=fs.LW["data"])
        ax.text(at[0], at[1], name, fontsize=fs.FONT["small"], color=color, ha="left" if name != "Bingham plastic" else "center",
                va="center")
    for edge in (xi, -xi):
        ax.plot([0, plastic.max()], [edge, edge], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    ax.text(plastic.max() + 0.05, xi + 0.07, "plug", fontsize=fs.FONT["small"], color=fs.INK2, ha="left")
    for wall in (1, -1):
        ax.plot([0, 2.6], [wall, wall], color=fs.INK, lw=fs.LW["outline"])
    _bare(ax, "velocity over its mean, $u/V$", "across the pipe, $r/R$")
    ax.set_xlim(0, 2.6)
    ax.set_ylim(-1.05, 1.05)


@plot("fluids", 4.4, 3.1)
def law_of_the_wall(ax):
    """The law of the wall: velocity against distance from a smooth wall, both in wall units, through the viscous sublayer, the buffer layer and the logarithmic layer"""
    kappa, B = 0.41, 5.0
    u = np.linspace(0, 24, 400)
    y = u + math.exp(-kappa*B)*(np.exp(kappa*u) - 1 - kappa*u - (kappa*u)**2/2 - (kappa*u)**3/6)
    keep = (y >= 0.6) & (y <= 1500)
    ax.semilogx(y[keep], u[keep], color=fs.SERIES[0], lw=fs.LW["data"])
    near = np.geomspace(0.6, 13, 30)
    ax.semilogx(near, near, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    far = np.geomspace(5, 1500, 30)
    ax.semilogx(far, np.log(far)/kappa + B, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    for edge in (5, 30):
        ax.plot([edge, edge], [0, 25], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    for place, name in ((1.7, "viscous\nsublayer"), (12.2, "buffer\nlayer"), (210, "logarithmic layer")):
        ax.text(place, 24.2, name, fontsize=fs.FONT["small"], color=fs.INK2, ha="center", va="top")
    ax.text(2.6, 1.3, "$u^+ = y^+$", fontsize=fs.FONT["small"], color=fs.INK2, ha="left")
    ax.text(140, 14.3, r"$u^+ = \ln y^+/\kappa + B$", fontsize=fs.FONT["small"], color=fs.INK2, ha="left", va="top")
    ax.set_xlim(0.6, 1500)
    ax.set_ylim(0, 25)
    ax.set_xticks([1, 5, 30, 100, 1000])
    ax.set_xticklabels(["1", "5", "30", "100", "1000"])
    ax.set_xlabel("distance from the wall, $y^+ = y\\,u_\\tau/\\nu$", fontsize=fs.FONT["small"])
    ax.set_ylabel("velocity, $u^+ = u/u_\\tau$", fontsize=fs.FONT["small"])
    ax.grid(False)


@plot("fluids", 4.0, 3.0)
def turbulent_pipe_profile(ax):
    """Velocity across a pipe at one flow rate: a laminar flow's parabola and a turbulent flow's blunt profile"""
    r = np.linspace(-1, 1, 401)
    n = 7
    peak = (n + 1)*(2*n + 1)/(2*n*n)
    ax.plot(2*(1 - r**2), r, color=fs.INK2, lw=fs.LW["data"], ls=(0, (5, 3)))
    ax.plot(peak*(1 - np.abs(r))**(1/n), r, color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot([1, 1], [-1, 1], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    ax.text(1.03, -0.92, "mean, $V$", fontsize=fs.FONT["small"], color=fs.INK2, ha="left")
    ax.text(1.62, 0.5, "laminar", fontsize=fs.FONT["small"], color=fs.INK2, ha="left")
    ax.text(0.55, 0.1, "turbulent,\n$u = U_{max}(1 - r/R)^{1/n}$", fontsize=fs.FONT["small"], color=fs.SERIES[0], ha="center", va="center")
    for wall in (1, -1):
        ax.plot([0, 2.3], [wall, wall], color=fs.INK, lw=fs.LW["outline"])
    _bare(ax, "velocity over its mean, $u/V$", "across the pipe, $r/R$")
    ax.set_xlim(0, 2.3)
    ax.set_ylim(-1.05, 1.05)


@figure("fluids", 11.4, 4.4)
def model_and_prototype(ax):
    """A prototype and its model: geometrically alike, they behave alike where their dimensionless groups are equal"""
    for cx, cy, size, name, tag in ((3.5, 2.5, 0.8, "prototype", "p"), (9.0, 2.5, 0.36, "model", "m")):
        wide, tall = 2.6*size, 0.9*size
        body = [(cx - wide, cy), (cx - 0.55*wide, cy + tall), (cx + 0.5*wide, cy + 0.8*tall), (cx + wide, cy),
                (cx + 0.5*wide, cy - 0.8*tall), (cx - 0.55*wide, cy - tall)]
        poly(ax, body, fc=SOLID, ec=fs.INK)
        line(ax, *body, body[0])
        flow(ax, (cx - wide - 1.0, cy), (cx - wide - 0.15, cy))
        sym(ax, (cx - wide - 0.6, cy + 0.32), f"V_{tag}", size="small")
        dim(ax, (cx - wide, cy - tall - 0.35), (cx + wide, cy - tall - 0.35), 0, f"L_{tag}", label_pad=0.28, label_side=-1)
        vector(ax, (cx + wide + 0.1, cy), (cx + wide + 0.75, cy), lw=1.5)
        sym(ax, (cx + wide + 0.45, cy + 0.32), f"F_{tag}", size="small")
        note(ax, (cx, cy + tall + 0.45), name)
    note(ax, (5.7, 0.3), r"alike where $\left(\rho V L/\mu\right)_m = \left(\rho V L/\mu\right)_p$: "
         r"then $\left(F/\rho V^2 L^2\right)_m = \left(F/\rho V^2 L^2\right)_p$")


# ================================================================== thermo

def _bare(ax, xlabel, ylabel):
    """A qualitative diagram: axes with arrows' worth of labels and no numbers"""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel(xlabel, fontsize=fs.FONT["small"])
    ax.set_ylabel(ylabel, fontsize=fs.FONT["small"])


def _state(ax, x, y, name, dx=0.0, dy=0.0):
    ax.plot([x], [y], "o", color=fs.INK, ms=3.5, zorder=5)
    ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fs.FONT["small"], ha="center", va="center")


def _cycle_states(r, r_p, r_c, k=1.4):
    """(v, p) at the corners of an air-standard dual cycle, with v_1 = p_1 = 1"""
    v1, p1 = 1.0, 1.0
    v2, p2 = v1/r, p1*r**k
    v3, p3 = v2, p2*r_p
    v4, p4 = v3*r_c, p3
    v5, p5 = v1, p4*(v4/v1)**k
    return [(v1, p1), (v2, p2), (v3, p3), (v4, p4), (v5, p5)]


@plot("thermo", 6.5, 2.6, panels=3)
def reciprocating_cycles(axes):
    """Pressure against volume for the air-standard Otto, Diesel and dual cycles"""
    k = 1.4
    for ax, (name, r, r_p, r_c) in zip(axes, (("Otto", 8, 2.2, 1.0), ("Diesel", 14, 1.0, 2.2), ("dual", 12, 1.5, 1.6))):
        pts = _cycle_states(r, r_p, r_c, k)
        (v1, p1), (v2, p2), (v3, p3), (v4, p4), (v5, p5) = pts
        v = np.linspace(v2, v1, 80)
        ax.plot(v, p1*(v1/v)**k, color=fs.SERIES[0], lw=fs.LW["data"])
        ve = np.linspace(v4, v1, 80)
        ax.plot(ve, p4*(v4/ve)**k, color=fs.SERIES[0], lw=fs.LW["data"])
        ax.plot([v2, v3, v4], [p2, p3, p4], color=fs.ROLE["heat"], lw=fs.LW["data"])
        ax.plot([v5, v1], [p5, p1], color=fs.SERIES[0], lw=fs.LW["data"])
        corners = [pts[0], pts[1]] + ([pts[2]] if r_p > 1 else []) + ([pts[3]] if r_c > 1 else []) + [pts[4]]
        offsets = {0: (8, -3), 1: (-7, -2), 2: (-7, 3), 3: (7, 6), 4: (8, 6)}
        for n, (vv, pp) in enumerate(corners, 1):
            index = [0, 1, 2, 3, 4][pts.index((vv, pp))]
            _state(ax, vv, pp, str(n), *offsets[index])
        _bare(ax, "volume", "pressure")
        ax.set_title(name, fontsize=fs.FONT["small"], color=fs.INK2)
        ax.set_xlim(-0.07, 1.14)             # the axes stand clear of the states' numbers
        ax.set_ylim(-0.08*p3, p3*1.15)
        ax.set_xticks([v2, v1])
        ax.set_xticklabels([r"$v_{\mathrm{min}}$", r"$v_{\mathrm{max}}$"], fontsize=fs.FONT["small"])
        ax.text(v4 + 0.16, p3*0.9, "heat in", fontsize=fs.FONT["small"], color=fs.ROLE["heat"], ha="left", va="center")


@plot("thermo", 3.6, 3.0)
def brayton_cycle(ax):
    """Temperature against entropy for the air-standard Brayton cycle"""
    k, r_p, T1, T3 = 1.4, 8.0, 300.0, 1300.0
    x = r_p**((k - 1)/k)
    T2, T4 = T1*x, T3/x
    s_hi = np.log(T3/T2)
    T = np.linspace(T2, T3, 50)
    ax.plot(np.log(T/T2), T, color=fs.ROLE["heat"], lw=fs.LW["data"])
    Tl = np.linspace(T1, T4, 50)
    ax.plot(np.log(Tl/T1), Tl, color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot([0, 0], [T1, T2], color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot([s_hi, s_hi], [T4, T3], color=fs.SERIES[0], lw=fs.LW["data"])
    for (s, T_), name, d in (((0, T1), "1", (-7, -4)), ((0, T2), "2", (-7, 3)), ((s_hi, T3), "3", (7, 4)), ((s_hi, T4), "4", (8, -3))):
        _state(ax, s, T_, name, *d)
    _bare(ax, "entropy", "temperature")
    ax.set_xlim(-0.25, s_hi + 0.3)
    ax.set_ylim(150, 1450)
    ax.text(s_hi*0.42, T2 + 0.62*(T3 - T2), "heat in,\nconstant pressure", fontsize=fs.FONT["small"], color=fs.ROLE["heat"], ha="right", va="bottom")
    ax.text(s_hi*0.6, T1 + 0.15*(T4 - T1), "heat out", fontsize=fs.FONT["small"], color=fs.INK2, ha="left", va="top")
    ax.text(-0.13, (T1 + T2)/2, "compressor", fontsize=fs.FONT["small"], color=fs.INK2, rotation=90, ha="right", va="center")
    ax.text(s_hi + 0.05, (T3 + T4)/2, "turbine", fontsize=fs.FONT["small"], color=fs.INK2, rotation=90, ha="left", va="center")
    ax.set_yticks([T1, T3])
    ax.set_yticklabels(["$T_1$", "$T_3$"], fontsize=fs.FONT["small"])


@plot("thermo", 3.6, 3.0)
def compression_paths(ax):
    """Pressure against volume for isothermal, polytropic and isentropic compression between two pressures"""
    p = np.linspace(1, 6, 100)
    for n, name, color, dy in ((1.0, "isothermal", fs.SERIES[2], -1), (1.25, "polytropic", fs.SERIES[3], 0), (1.4, "isentropic", fs.SERIES[1], 1)):
        v = p**(-1/n)
        ax.plot(v, p, color=color, lw=fs.LW["data"])
    ax.fill_betweenx(p, 0, p**(-1/1.0), color=fs.FLUID["neutral"], zorder=0)
    ax.text(0.04, 6.15, "isothermal", fontsize=fs.FONT["small"], color=fs.SERIES[2], ha="left", va="bottom")
    ax.text(0.33, 5.3, "polytropic", fontsize=fs.FONT["small"], color=fs.SERIES[3], ha="left", va="bottom")
    ax.text(0.42, 4.2, "isentropic", fontsize=fs.FONT["small"], color=fs.SERIES[1], ha="left", va="bottom")
    ax.plot([0, 1], [1, 1], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    ax.plot([0, 0.28], [6, 6], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    _state(ax, 1, 1, "1", 7, 4)
    ax.text(0.04, 1.2, "work in: the area\nto the left of the path", fontsize=fs.FONT["small"], color=fs.INK2, ha="left", va="bottom")
    _bare(ax, "specific volume", "pressure")
    ax.set_xlim(0, 1.12)
    ax.set_ylim(0, 6.9)
    ax.set_yticks([1, 6])
    ax.set_yticklabels(["$p_1$", "$p_2$"], fontsize=fs.FONT["small"])


def _reservoir(ax, x, y, w, name, hot):
    box(ax, x, y, w, 0.7, fc=fs.FLUID["hot" if hot else "cold"], ec=fs.INK, z=2)
    sym(ax, (x + w/2, y + 0.35), name)


@figure("thermo", 9.6, 5.0)
def heat_engine_and_refrigerator(ax):
    """A heat engine and a refrigerator or heat pump between two reservoirs"""
    for x0, engine in ((0.6, True), (5.4, False)):
        _reservoir(ax, x0, 4.0, 3.0, "T_H", True)
        _reservoir(ax, x0, 0.55, 3.0, "T_L", False)
        c = (x0 + 1.5, 2.55)
        disk(ax, c, 0.55, fc="white")
        if engine:
            fs.heat_arrow(ax, (c[0], 3.95), (c[0], 3.15), width=0.2)
            fs.heat_arrow(ax, (c[0], 1.95), (c[0], 1.3), width=0.13)
            sym(ax, (c[0] - 0.4, 3.55), "Q_{in}", ha="right", size="small")
            sym(ax, (c[0] - 0.4, 1.55), "Q_{out}", ha="right", size="small")
            vector(ax, (c[0] + 0.6, c[1]), (c[0] + 1.7, c[1]))
            sym(ax, (c[0] + 1.2, c[1] + 0.3), "W_{net}", size="small")
            note(ax, (c[0], 0.25), "heat engine")
        else:
            fs.heat_arrow(ax, (c[0], 1.3), (c[0], 1.95), width=0.13)
            fs.heat_arrow(ax, (c[0], 3.15), (c[0], 3.95), width=0.2)
            sym(ax, (c[0] - 0.4, 1.55), "Q_L", ha="right", size="small")
            sym(ax, (c[0] - 0.4, 3.55), "Q_H", ha="right", size="small")
            vector(ax, (c[0] + 1.7, c[1]), (c[0] + 0.6, c[1]))
            sym(ax, (c[0] + 1.2, c[1] + 0.3), "W_{in}", size="small")
            note(ax, (c[0], 0.25), "refrigerator or heat pump")


@figure("thermo", 9.8, 3.8)
def jet_engine(ax):
    """A jet engine: air in at the flight speed, exhaust out faster"""
    yc = 2.0
    # the nacelle in section: a rounded lip at the intake, a thin trailing edge at the nozzle
    t = 0.5 - 0.5*np.cos(np.linspace(0, np.pi, 50))
    half = 1.05*(0.2969*np.sqrt(t) - 0.1260*t - 0.3516*t**2 + 0.2843*t**3 - 0.1015*t**4)
    x, mean = 2.5 + 3.7*t, 0.84 - 0.16*t**2
    inner, outer = mean - 0.6*half, mean + 1.4*half
    poly(ax, [*zip(x, yc + inner), *zip(x[::-1], (yc - inner)[::-1])], fc=fs.FLUID["neutral"])
    for side in (1, -1):
        poly(ax, [*zip(x, yc + side*outer), *zip(x[::-1], (yc + side*inner)[::-1])], fc=SOLID, ec=fs.INK, z=3)
    # the fan and its spinner, and the core behind it: a rounded front, an open nozzle and a tail cone
    s = np.linspace(-np.pi/2, np.pi/2, 40)
    fan = float(np.interp(3.36, x, inner))
    for side in (1, -1):
        poly(ax, [(3.3, yc), (3.44, yc), (3.44, yc + side*(fan - 0.03)), (3.3, yc + side*(fan - 0.03))], fc="#c3cad1", ec=fs.INK, z=3)
    poly(ax, [(3.5, yc - 0.2), *zip(3.3 - 0.42*np.cos(s), yc + 0.2*np.sin(s)), (3.5, yc + 0.2)], fc=SOLID, ec=fs.INK, z=4)
    box(ax, 3.5, yc - 0.1, 0.5, 0.2, fc=SOLID, ec=fs.INK, z=2)
    poly(ax, [(6.6, yc - 0.14), (7.2, yc), (6.6, yc + 0.14)], fc=SOLID, ec=fs.INK, z=2)
    c = np.linspace(0, 1, 40)
    cowl = 0.4 - 0.16*c**2*(3 - 2*c)
    poly(ax, [*zip(4.15 - 0.25*np.cos(s), yc + 0.4*np.sin(s)), *zip(4.15 + 2.5*c, yc + cowl), *zip(4.15 + 2.5*c[::-1], (yc - cowl)[::-1])],
         fc=SOLID, ec=fs.INK, z=3)
    for y in (1.6, 2.0, 2.4):
        flow(ax, (0.5, y), (2.2, y))
    sym(ax, (1.35, 2.85), "V_0")
    for y in (1.6, 2.0, 2.4):
        flow(ax, (7.3, y), (9.5, y))
    sym(ax, (8.4, 2.85), "V_e")
    sym(ax, (5.1, 2.0), r"\dot{m}")
    vector(ax, (5.6, 3.4), (4.0, 3.4))
    sym(ax, (3.75, 3.4), "F", ha="right")
    note(ax, (4.8, 0.6), "thrust $F$ on the engine, forward")


@figure("thermo", 6.4, 3.4)
def adiabatic_nozzle(ax):
    """An adiabatic nozzle: enthalpy turned into kinetic energy"""
    poly(ax, [(1.2, 2.7), (5.0, 2.05), (5.0, 1.35), (1.2, 0.7)], fc=fs.FLUID["neutral"])
    line(ax, (1.2, 2.7), (5.0, 2.05))
    line(ax, (1.2, 0.7), (5.0, 1.35))
    flow(ax, (0.3, 1.7), (1.5, 1.7))
    flow(ax, (4.6, 1.7), (6.2, 1.7))
    sym(ax, (0.9, 3.05), r"h_i,\ \mathrm{Vel}_i", size="small")
    sym(ax, (5.4, 2.5), r"h_e,\ \mathrm{Vel}_e", size="small")
    note(ax, (3.1, 0.3), "no heat, no work")


@figure("thermo", 6.6, 3.6)
def adiabatic_diffuser(ax):
    """An adiabatic diffuser: the fluid slows down, and its kinetic energy becomes enthalpy and a higher pressure"""
    poly(ax, [(1.2, 2.05), (5.0, 2.7), (5.0, 0.7), (1.2, 1.35)], fc=fs.FLUID["neutral"])
    line(ax, (1.2, 2.05), (5.0, 2.7))
    line(ax, (1.2, 1.35), (5.0, 0.7))
    flow(ax, (0.1, 1.7), (1.7, 1.7))
    flow(ax, (4.6, 1.7), (5.5, 1.7))
    sym(ax, (1.0, 2.6), r"h_i,\ p_i,\ \mathrm{Vel}_i", size="small")
    sym(ax, (5.5, 3.1), r"h_e,\ p_e,\ \mathrm{Vel}_e", size="small")
    note(ax, (3.1, 0.25), "no heat, no work")


@figure("thermo", 9.4, 4.2)
def exergy_stream(ax):
    """A stream brought reversibly to the state of its environment: the work is its flow exergy"""
    box(ax, 3.4, 1.5, 2.6, 1.6, fc="white", ec=fs.INK, z=3)
    note(ax, (4.7, 2.3), "reversible\ndevice", color=fs.INK)
    flow(ax, (0.5, 2.3), (3.3, 2.3))
    flow(ax, (6.1, 2.3), (8.9, 2.3))
    sym(ax, (1.9, 2.75), r"T,\ p,\ h,\ s", size="small")
    sym(ax, (7.5, 2.75), r"T_0,\ p_0,\ h_0,\ s_0", size="small")
    note(ax, (1.9, 1.85), "the stream")
    note(ax, (7.5, 1.85), "at the dead state")
    vector(ax, (4.7, 3.15), (4.7, 3.95))
    sym(ax, (4.95, 3.7), r"w_{rev} = \psi", ha="left", size="small")
    fs.heat_arrow(ax, (4.2, 1.45), (4.2, 0.85), width=0.13)
    fs.heat_arrow(ax, (5.2, 0.85), (5.2, 1.45), width=0.13) if False else None
    box(ax, 2.6, 0.2, 4.2, 0.6, fc=fs.FLUID["neutral"], ec=fs.INK2, z=2)
    note(ax, (4.7, 0.5), "environment at $T_0$, $p_0$")
    note(ax, (5.9, 1.15), "heat exchanged at $T_0$ only", ha="left")


@plot("thermo", 3.8, 3.0)
def cubic_isotherms(ax):
    """Isotherms of a cubic equation of state near the critical point"""
    v = np.linspace(0.5, 4.0, 400)
    for T_r, color, up in ((0.9, fs.SERIES[0], -0.02), (1.0, fs.INK, 0.02), (1.2, fs.SERIES[1], 0)):
        p = 8*T_r/(3*v - 1) - 3/v**2
        ax.plot(v, p, color=color, lw=fs.LW["data"] if T_r != 1.0 else fs.LW["outline"])
        ax.text(4.08, p[-1] + up, f"{T_r:g}", fontsize=fs.FONT["small"], color=color, ha="left", va="center")
    ax.text(4.05, 0.84, "$T/T_c$", fontsize=fs.FONT["small"], color=fs.INK2, ha="left")
    ax.plot([1], [1], "o", color=fs.INK, ms=4, zorder=5)
    ax.text(0.92, 1.16, "critical point", fontsize=fs.FONT["small"], color=fs.INK2, ha="left", va="bottom")
    ax.plot([1.02, 1.1], [1.03, 1.14], color=fs.INK2, lw=fs.LW["thin"])
    ax.set_xlim(0.4, 4.6)
    ax.set_ylim(0, 1.8)
    ax.set_xlabel("reduced volume, $v/v_c$", fontsize=fs.FONT["small"])
    ax.set_ylabel("reduced pressure, $p/p_c$", fontsize=fs.FONT["small"])
    ax.text(0.62, 0.12, "van der Waals's equation", fontsize=fs.FONT["small"], color=fs.INK2)


def _peng_robinson_Z(T_r, p_r):
    """The gas root of Peng and Robinson's equation for a simple fluid (acentric factor 0)"""
    alpha = (1 + 0.37464*(1 - np.sqrt(T_r)))**2
    A = 0.45724*alpha*p_r/T_r**2
    B = 0.07780*p_r/T_r
    roots = np.roots([1, -(1 - B), A - 3*B*B - 2*B, -(A*B - B*B - B**3)])
    real = roots[abs(roots.imag) < 1e-9].real
    return real.max()


@plot("thermo", 4.0, 3.0)
def compressibility_chart(ax):
    """The compressibility factor against reduced pressure at several reduced temperatures"""
    p_r = np.linspace(0.01, 6, 240)
    for T_r, color in ((1.1, fs.SERIES[0]), (1.3, fs.SERIES[1]), (1.6, fs.SERIES[2]), (2.0, fs.SERIES[3])):
        Z = [_peng_robinson_Z(T_r, p) for p in p_r]
        ax.plot(p_r, Z, color=color, lw=fs.LW["data"])
        ax.text(6.08, Z[-1], f"{T_r:g}", fontsize=fs.FONT["small"], color=color, va="center")
        low = p_r[p_r <= 1.6]
        ax.plot(low, 1 + (0.083 - 0.422/T_r**1.6)*low/T_r, color=color, lw=fs.LW["thin"], ls=(0, (4, 3)))
    ax.text(6.05, 1.19, "$T_r$", fontsize=fs.FONT["small"], color=fs.INK2)
    ax.axhline(1, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))
    ax.set_xlim(0, 6.6)
    ax.set_ylim(0.3, 1.25)
    ax.set_xlabel("reduced pressure, $p_r$", fontsize=fs.FONT["small"])
    ax.set_ylabel("compressibility factor, $Z$", fontsize=fs.FONT["small"])
    ax.text(0.9, 1.08, "solid: Peng-Robinson, $\\omega = 0$\ndashed: second virial coefficient", fontsize=fs.FONT["small"], color=fs.INK2)


@plot("thermo", 3.6, 2.8)
def phase_diagram(ax):
    """Pressure against temperature for a pure substance, with its three phases"""
    Tt, pt = 0.5, 0.12
    T = np.linspace(Tt, 1.0, 60)
    vap = pt + (1 - pt)*((T - Tt)/(1 - Tt))**2.2          # liquid-vapor, to the critical point at (1, 1)
    ax.plot(T, vap, color=fs.SERIES[0], lw=fs.LW["data"])
    Ts = np.linspace(0.25, Tt, 30)
    ax.plot(Ts, pt*((Ts - 0.25)/(Tt - 0.25))**2, color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot([Tt, Tt + 0.03], [pt, 1.25], color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot([Tt], [pt], "o", color=fs.INK, ms=3.5, zorder=5)
    ax.plot([1], [1], "o", color=fs.INK, ms=3.5, zorder=5)
    ax.text(0.36, 0.7, "solid", fontsize=fs.FONT["small"], color=fs.INK2, ha="center")
    ax.text(0.7, 0.85, "liquid", fontsize=fs.FONT["small"], color=fs.INK2, ha="center")
    ax.text(0.85, 0.12, "vapor", fontsize=fs.FONT["small"], color=fs.INK2, ha="center")
    ax.text(Tt - 0.03, pt + 0.05, "triple point", fontsize=fs.FONT["small"], color=fs.INK2, ha="right")
    ax.text(1.0, 1.07, "critical point", fontsize=fs.FONT["small"], color=fs.INK2, ha="right")
    k = 36
    slope = (1 - pt)*2.2*((T[k] - Tt)/(1 - Tt))**1.2/(1 - Tt)
    ax.plot([T[k] - 0.07, T[k] + 0.07], [vap[k] - 0.07*slope, vap[k] + 0.07*slope], color=fs.ROLE["heat"], lw=fs.LW["outline"])
    ax.text(T[k] + 0.09, vap[k] - 0.02, "slope $\\mathrm{d}P/\\mathrm{d}T$", fontsize=fs.FONT["small"], color=fs.ROLE["heat"], va="top", ha="left")
    _bare(ax, "temperature", "pressure")
    ax.set_xlim(0.2, 1.12)
    ax.set_ylim(0, 1.3)


@plot("thermo", 4.4, 3.0)
def psychrometric_chart(ax):
    """Humidity ratio against temperature at several relative humidities, at one atmosphere"""
    t = np.linspace(0, 45, 181)
    p_g = 0.61094*np.exp(17.625*t/(t + 243.04))            # saturation pressure of water, kPa (Magnus form)
    for phi, color in ((1.0, fs.INK), (0.8, fs.SERIES[0]), (0.6, fs.SERIES[0]), (0.4, fs.SERIES[0]), (0.2, fs.SERIES[0])):
        w = 622*phi*p_g/(101.325 - phi*p_g)                # g of vapor per kg of dry air
        keep = w <= 30
        ax.plot(t[keep], w[keep], color=color, lw=fs.LW["data"] if phi == 1 else fs.LW["flow"])
        if w.max() > 30:     # a curve that leaves at the top is named there, one that ends at the right beside its end
            ax.text(np.interp(30, w, t), 30.4, f"{phi:.0%}", fontsize=fs.FONT["small"], color=color, ha="center", va="bottom")
        else:
            ax.text(t[-1] - 0.6, w[-1] + 0.3, f"{phi:.0%}", fontsize=fs.FONT["small"], color=color, ha="right", va="bottom")
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 30)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.spines["right"].set_visible(True)
    ax.spines["right"].set_linewidth(fs.LW["thin"])
    ax.spines["right"].set_color(fs.INK2)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("dry-bulb temperature, °C", fontsize=fs.FONT["small"])
    ax.set_ylabel("humidity ratio, g/kg of dry air", fontsize=fs.FONT["small"])
    ax.text(2, 26, "relative humidity", fontsize=fs.FONT["small"], color=fs.INK2)


@figure("thermo", 9.6, 4.0)
def adiabatic_saturator(ax):
    """An adiabatic saturator: air passes over water until it is saturated"""
    box(ax, 1.6, 1.0, 6.2, 2.0, fc=fs.FLUID["air"])
    box(ax, 1.6, 1.0, 6.2, 0.6)
    line(ax, (1.6, 3.0), (7.8, 3.0))
    line(ax, (1.6, 1.0), (7.8, 1.0))
    thin(ax, (1.6, 1.6), (7.8, 1.6))
    surface_mark(ax, 6.9, 1.6, s=0.16)
    flow(ax, (0.3, 2.3), (1.9, 2.3))
    flow(ax, (7.5, 2.3), (9.2, 2.3))
    sym(ax, (1.0, 2.75), r"T_1,\ \omega_1", size="small")
    sym(ax, (8.4, 2.75), r"T_2,\ \omega_2", size="small")
    note(ax, (8.4, 1.85), "saturated")
    note(ax, (4.7, 1.3), "liquid water at $T_2$", color=fs.INK)
    for x in (3.2, 4.7, 6.2):
        flow(ax, (x, 1.65), (x, 2.15))
    flow(ax, (4.7, 0.25), (4.7, 0.95))
    note(ax, (5.0, 0.5), "make-up water at $T_2$", ha="left")
    note(ax, (4.7, 3.4), "insulated duct")


@figure("thermo", 7.6, 4.0)
def mixing_streams(ax):
    """Two streams mixing into one without heat transfer"""
    x = np.linspace(0.5, 3.5, 80)
    spread = 0.5 + 0.5*np.cos(np.pi*(x - 0.5)/3.0)      # 1 at the inlets, 0 where the streams run level
    splitter = 0.9*(1 - ((x - 0.5)/2.7).clip(0, 1)**2)**0.5*spread**0.5    # tapers to a rounded nose
    keep = x <= 3.2
    for side in (1, -1):
        line(ax, *zip(x, 2.0 + side*(0.6 + 0.8*spread)), (7.1, 2.0 + side*0.6))
        middle = 2.0 + side*(0.6 + 0.8*spread + splitter)/2
        stream(ax, x[8:55:2], middle[8:55:2])
    nose = list(zip(x[keep], splitter[keep]))
    line(ax, *((a, 2.0 + b) for a, b in nose), (3.2, 2.0), *((a, 2.0 - b) for a, b in nose[::-1]))
    flow(ax, (5.0, 2.0), (6.8, 2.0))
    sym(ax, (1.2, 3.65), r"\dot{m}_1,\ x_1", size="small")
    sym(ax, (1.2, 0.35), r"\dot{m}_2,\ x_2", size="small")
    sym(ax, (5.9, 2.95), r"\dot{m}_1 + \dot{m}_2,\ x_3", size="small")


@figure("thermo", 7.0, 5.6)
def cooling_tower(ax):
    """A counterflow cooling tower: water falls through air that rises"""
    poly(ax, [(1.8, 0.9), (5.2, 0.9), (4.8, 4.6), (2.2, 4.6)], fc=fs.FLUID["air"])
    line(ax, (1.8, 0.9), (2.2, 4.6))
    line(ax, (5.2, 0.9), (4.8, 4.6))
    box(ax, 1.8, 0.5, 3.4, 0.4)
    line(ax, (1.8, 0.9), (1.8, 0.5), (5.2, 0.5), (5.2, 0.9))
    box(ax, 2.4, 2.2, 2.2, 1.2, fc="white", ec=fs.INK2, z=2)
    for x in np.arange(2.6, 4.6, 0.25):
        thin(ax, (x, 2.2), (x, 3.4), z=2.5)
    note(ax, (3.5, 1.95), "fill")
    line(ax, (2.5, 3.9), (4.5, 3.9), lw=2)
    for x in (2.8, 3.5, 4.2):
        thin(ax, (x, 3.9), (x - 0.12, 3.6), ls=(0, (1, 2)))
        thin(ax, (x, 3.9), (x + 0.12, 3.6), ls=(0, (1, 2)))
    line(ax, (0.6, 3.9), (2.5, 3.9), lw=2)
    sym(ax, (0.3, 4.3), r"\dot{m}_w,\ T_{w,i}", ha="left", size="small")
    note(ax, (0.3, 3.55), "warm water in", ha="left")
    line(ax, (5.2, 0.7), (6.5, 0.7), lw=2)
    note(ax, (6.9, 1.05), "cooled\nwater out", ha="right")
    flow(ax, (0.6, 1.3), (1.9, 1.3))
    sym(ax, (0.3, 1.75), r"\dot{m}_a,\ h_{a,i}", ha="left", size="small")
    note(ax, (0.3, 0.95), "air in", ha="left")
    flow(ax, (3.5, 4.7), (3.5, 5.4))
    note(ax, (3.8, 5.15), "moist air out", ha="left")


@figure("thermo", 9.4, 6.4)
def evaporative_cooler(ax):
    """An evaporative cooler: water sprayed over a coil of tubes falls to a sump and is pumped back, while air rises through the coil and carries off the heat of the fluid in the tubes"""
    x0, x1, y0, y1 = 3.0, 6.4, 0.6, 5.2
    box(ax, x0, y0, x1 - x0, 0.6)                                  # the sump
    line(ax, (x0, y1), (x0, 1.9))
    line(ax, (x0, 1.5), (x0, y0), (x1, y0), (x1, 1.5))
    line(ax, (x1, 1.9), (x1, y1))
    # the coil: rows of tubes, joined at the ends into one path
    rows = [4.0, 3.5, 3.0, 2.5]
    for k, y in enumerate(rows):
        line(ax, (x0 + 0.55, y), (x1 - 0.55, y), color=fs.ROLE["heat"], lw=2.2)
        if k < len(rows) - 1:
            side = x1 - 0.55 if k % 2 == 0 else x0 + 0.55
            ax.add_patch(Arc((side, y - 0.25), 0.5, 0.5, theta1=-90 if k % 2 == 0 else 90, theta2=90 if k % 2 == 0 else 270,
                             color=fs.ROLE["heat"], lw=2.2, zorder=3))
    line(ax, (x0 - 1.3, rows[0]), (x0 + 0.55, rows[0]), color=fs.ROLE["heat"], lw=2.2)
    line(ax, (x0 - 1.3, rows[-1]), (x0 + 0.55, rows[-1]), color=fs.ROLE["heat"], lw=2.2)
    vector(ax, (x0 - 1.3, rows[0]), (x0 - 0.5, rows[0]), color=fs.ROLE["heat"])
    vector(ax, (x0 - 0.5, rows[-1]), (x0 - 1.3, rows[-1]), color=fs.ROLE["heat"])
    sym(ax, (x0 - 1.4, rows[0] + 0.3), "T_{p,i}", ha="right", size="small")
    sym(ax, (x0 - 1.4, rows[-1] - 0.3), "T_{p,o}", ha="right", size="small")
    note(ax, (x0 - 1.4, (rows[0] + rows[-1])/2), "fluid in\nthe tubes", ha="right")
    # the sprays, and the pump that feeds them from the sump
    line(ax, (x0 + 0.4, 4.7), (x1 + 0.9, 4.7), lw=2)
    for x in (3.6, 4.7, 5.8):
        thin(ax, (x, 4.7), (x - 0.14, 4.35), ls=(0, (1, 2)))
        thin(ax, (x, 4.7), (x + 0.14, 4.35), ls=(0, (1, 2)))
    line(ax, (x1, 0.9), (x1 + 0.9, 0.9), (x1 + 0.9, 4.7), lw=2)
    disk(ax, (x1 + 0.9, 1.6), 0.22, fc="white")
    note(ax, (x1 + 1.25, 1.6), "pump", ha="left")
    sym(ax, (x1 + 1.1, 3.3), r"\dot{m}_w,\ T_w", ha="left", size="small")
    note(ax, (x1 + 1.1, 2.85), "water", ha="left")
    # air in below the coil, out at the top
    flow(ax, (x0 - 1.2, 1.7), (x0 + 0.5, 1.7))
    sym(ax, (x0 - 1.3, 1.7), r"\dot{m}_a,\ h_{a,i}", ha="right", size="small")
    flow(ax, ((x0 + x1)/2, y1 + 0.05), ((x0 + x1)/2, y1 + 0.85))
    note(ax, ((x0 + x1)/2 + 0.3, y1 + 0.55), "moist air out", ha="left")


@figure("thermo", 11.6, 5.0)
def energy_wheel(ax):
    """An energy recovery wheel between the supply air and the exhaust air, with the stations numbered as the rating standard numbers them"""
    x0, x1, xw, w = 2.9, 8.7, 5.55, 0.5
    upper, lower, h = 2.9, 1.1, 1.3
    box(ax, x0, upper, x1 - x0, h, fc=fs.FLUID["hot"])
    box(ax, x0, lower, x1 - x0, h, fc=fs.FLUID["cold"])
    for y in (upper, upper + h, lower, lower + h):
        line(ax, (x0, y), (x1, y))
    # the wheel, seen edge on, through both ducts
    box(ax, xw, lower - 0.25, w, upper + h - lower + 0.5, fc=SOLID, ec=fs.INK, z=4)
    for y in np.arange(lower - 0.1, upper + h + 0.25, 0.2):
        thin(ax, (xw, y), (xw + w, y), z=5)
    centerline(ax, (xw - 0.5, (upper + lower + h)/2), (xw + w + 0.5, (upper + lower + h)/2))
    for a, b, y in ((x0 - 1.1, x0 + 1.5, upper + h/2), (xw + w + 0.6, x1 + 1.1, upper + h/2)):
        flow(ax, (a, y), (b, y))
    for a, b, y in ((x1 + 1.1, xw + w + 0.6, lower + h/2), (x0 + 1.5, x0 - 1.1, lower + h/2)):
        flow(ax, (a, y), (b, y))
    for x, y, number, name, ha in ((x0 - 1.25, upper + h/2, "1", "outdoor air", "right"), (x1 + 1.25, upper + h/2, "2", "supply air", "left"),
                                   (x1 + 1.25, lower + h/2, "3", "return air", "left"), (x0 - 1.25, lower + h/2, "4", "exhaust air", "right")):
        note(ax, (x, y), f"{number}  {name}", ha=ha)
    vector(ax, (xw + w/2, upper + 0.35), (xw + w/2, lower + h - 0.35), color=fs.INK, lw=fs.LW["flow"], z=7)
    note(ax, (xw + w/2, upper + h + 0.5), "the wheel turns through both streams")
    note(ax, (xw + w/2, lower - 0.6), "heat and moisture go from one stream to the other")


@figure("thermo", 9.6, 5.0)
def wet_surface(ax):
    """A cold surface in humid air, with coolant behind it: the air gives the surface heat by convection, vapor condenses on it, and both pass through to the coolant"""
    y0, h = 0.7, 3.6
    box(ax, 0.6, y0, 2.4, h, fc=LIQUID)                       # the coolant
    solid(ax, 3.0, y0, 0.45, h)                               # the wall
    box(ax, 3.45, y0, 0.14, h, fc=LIQUID, z=3)                # the film of condensate
    thin(ax, (3.59, y0), (3.59, y0 + h), z=4)
    note(ax, (1.8, y0 + h + 0.3), "coolant")
    note(ax, (6.6, y0 + h + 0.3), "humid air")
    sym(ax, (1.8, 3.6), "T_c")
    sym(ax, (7.9, 3.75), r"T_a,\ \omega")
    # the surface, saturated at its own temperature
    thin(ax, (3.59, 0.95), (4.3, 0.55))
    sym(ax, (4.4, 0.42), r"T_s,\ \omega_s", ha="left", size="small")
    heat(ax, (6.3, 3.0), (3.75, 3.0))
    sym(ax, (6.45, 3.0), r"(hA)_a\,(T_a - T_s)", ha="left", size="small")
    flow(ax, (6.3, 1.9), (3.75, 1.9))
    sym(ax, (6.45, 1.9), r"\dot{m}_w", ha="left", size="small")
    note(ax, (7.2, 1.9), "vapor that condenses", ha="left")
    heat(ax, (2.85, 2.45), (1.2, 2.45))
    sym(ax, (1.9, 1.75), r"(hA)_c\,(T_s - T_c)", size="small")


# =========================================================== heat transfer

HT = "heat_transfer"


@figure(HT, 8.6, 4.8)
def bioheat_layer(ax):
    """A layer of perfused tissue between two surfaces of known temperature"""
    box(ax, 1.6, 0.9, 4.6, 2.2, fc=fs.FLUID["hot"])
    line(ax, (1.6, 0.9), (1.6, 3.1))
    line(ax, (6.2, 0.9), (6.2, 3.1))
    for x, y in ((1.95, 2.8), (2.6, 1.15), (3.3, 2.85), (4.4, 1.2), (5.0, 2.8), (5.8, 1.5), (5.85, 2.55), (3.7, 1.15), (2.0, 1.75)):
        ax.add_patch(Circle((x, y), 0.09, facecolor="white", edgecolor=fs.ROLE["heat"], lw=fs.LW["thin"], zorder=2))
    note(ax, (3.9, 2.0), "blood at $T_a$, perfusion $\\omega$\nmetabolic heat $\\dot{q}_m$", color=fs.INK)
    sym(ax, (1.25, 2.3), "T_1", ha="right")
    sym(ax, (6.55, 2.0), "T_2", ha="left")
    dim(ax, (1.6, 0.9), (6.2, 0.9), -0.45, "L")
    fs.heat_arrow(ax, (0.3, 1.3), (1.5, 1.3), width=0.15)
    sym(ax, (0.9, 0.9), "q''_1", size="small")
    note(ax, (1.6, 0.12), "$x$ = 0", ha="center")
    note(ax, (6.2, 0.12), "$x$ = $L$", ha="center")
    # the temperature across the layer
    t = np.linspace(0, 1, 50)
    T = 0.25*np.cosh(3*(1 - t))/np.cosh(3) - 1.0*np.cosh(3*t)/np.cosh(3)
    ax.plot(1.6 + 4.6*t, 4.3 + 0.55*T + 0.0, color=fs.SERIES[1], lw=fs.LW["data"], zorder=4)
    dash(ax, (1.6, 4.3), (6.2, 4.3))
    sym(ax, (6.55, 4.3), "T_{eq}", ha="left", size="small")
    sym(ax, (3.9, 4.55), "T(x)", size="small")
    thin(ax, (1.6, 3.2), (1.6, 4.6))
    thin(ax, (6.2, 3.2), (6.2, 4.6))


@figure(HT, 10.6, 5.2)
def thermoelectric_module(ax):
    """A thermoelectric pair between a hot and a cold plate, wired to a load"""
    box(ax, 1.6, 3.9, 4.0, 0.4, fc=fs.FLUID["hot"], ec=fs.INK, z=2)
    box(ax, 1.6, 1.0, 1.7, 0.4, fc=fs.FLUID["cold"], ec=fs.INK, z=2)
    box(ax, 3.9, 1.0, 1.7, 0.4, fc=fs.FLUID["cold"], ec=fs.INK, z=2)
    box(ax, 1.9, 1.4, 1.1, 2.5, fc="#e8e0f3", ec=fs.INK, z=2)
    box(ax, 4.2, 1.4, 1.1, 2.5, fc="#dff0e6", ec=fs.INK, z=2)
    note(ax, (2.45, 2.65), "p", color=fs.INK)
    note(ax, (4.75, 2.65), "n", color=fs.INK)
    sym(ax, (1.25, 4.1), "T_h", ha="right")
    sym(ax, (2.45, 0.68), "T_c", size="small")
    fs.heat_arrow(ax, (3.6, 5.05), (3.6, 4.4), width=0.18)
    sym(ax, (3.95, 4.8), "q_h", ha="left", size="small")
    fs.heat_arrow(ax, (3.6, 0.95), (3.6, 0.4), width=0.13)
    sym(ax, (3.3, 0.68), "q_c", ha="right", size="small")
    # the circuit: from one cold plate through the load to the other
    line(ax, (5.6, 1.2), (6.2, 1.2), lw=fs.LW["network"])
    box(ax, 6.2, 1.0, 0.8, 0.4, fc="white", ec=fs.INK, z=3)
    line(ax, (7.0, 1.2), (7.6, 1.2), (7.6, 0.22), (0.8, 0.22), (0.8, 1.2), (1.6, 1.2), lw=fs.LW["network"])
    sym(ax, (6.6, 1.75), "R_L", size="small")
    vector(ax, (5.0, 0.22), (4.2, 0.22))
    sym(ax, (5.25, 0.5), "I", size="small")
    note(ax, (7.75, 2.6), "a load (generator)\nor a supply (cooler)", ha="left")


@figure(HT, 11.4, 3.8)
def composite_media(ax):
    """Four arrangements of two materials: layers along the heat flow, layers across it, spheres in a matrix, mixed grains"""
    A, B = "#cfd6dd", "#f3ead8"
    for k, name in enumerate(("parallel", "series", "spheres in a matrix\n(Maxwell)", "mixed grains\n(Bruggeman)")):
        x0, y0, w = 0.9 + 2.75*k, 1.2, 1.8
        box(ax, x0, y0, w, w, fc=B, ec="none", z=1)
        if k == 0:
            for j in (0, 2, 4):
                box(ax, x0 + j*w/5, y0, w/5, w, fc=A, z=2)
        elif k == 1:
            for j in (0, 2, 4):
                box(ax, x0, y0 + j*w/5, w, w/5, fc=A, z=2)
        elif k == 2:
            rng = np.random.default_rng(2)
            for cx, cy in ((0.35, 0.4), (1.2, 0.35), (0.8, 0.95), (1.45, 1.15), (0.35, 1.4), (1.05, 1.5)):
                ax.add_patch(Circle((x0 + cx, y0 + cy), 0.2, facecolor=A, edgecolor="none", zorder=2))
        else:
            rng = np.random.default_rng(4)
            n = 6
            for i in range(n):
                for j in range(n):
                    if rng.random() < 0.5:
                        box(ax, x0 + i*w/n, y0 + j*w/n, w/n, w/n, fc=A, z=2)
        box(ax, x0, y0, w, w, fc="none", ec=fs.INK, z=3)
        fs.heat_arrow(ax, (x0 + w/2, y0 + w + 0.75), (x0 + w/2, y0 + w + 0.1), width=0.13)
        note(ax, (x0 + w/2, 0.55), name, va="center")
    note(ax, (0.35, 3.45), "heat", ha="left")


@figure(HT, 7.4, 3.6)
def thin_film(ax):
    """A thin film: heat conducted across it and along it"""
    solid(ax, 0.8, 0.5, 5.4, 0.8, "board")
    box(ax, 0.8, 1.3, 5.4, 0.9, fc="#cfd6dd", ec=fs.INK, z=2)
    note(ax, (3.5, 0.9), "substrate", color=fs.INK)
    dim(ax, (6.2, 1.3), (6.2, 2.2), -0.4, "L")
    fs.heat_arrow(ax, (2.0, 2.95), (2.0, 2.3), width=0.13)
    note(ax, (2.0, 3.25), "across")
    fs.heat_arrow(ax, (3.6, 1.75), (5.4, 1.75), width=0.13)
    note(ax, (4.5, 2.5), "along")
    # a carrier's path between the surfaces
    path = [(1.0, 1.45), (1.5, 2.15), (1.95, 1.4), (2.5, 2.1), (2.9, 1.5)]
    ax.plot(*zip(*path), color=fs.SERIES[0], lw=fs.LW["thin"], zorder=4)
    sym(ax, (1.15, 2.5), r"\lambda_{mfp}", size="small")


@figure(HT, 10.4, 4.9)
def wicks(ax):
    """Two wicks: a wire screen and sintered spheres"""
    x0, y0, pitch, d = 1.4, 1.2, 0.8, 0.22
    box(ax, x0 - 0.1, y0 - 0.1, 3.5, 2.7, fc=LIQUID)
    for k in range(4):
        box(ax, x0 + k*pitch + 0.2, y0 - 0.1, d, 2.7, fc=SOLID, ec=fs.INK, z=3)
    for k in range(3):
        box(ax, x0 - 0.1, y0 + k*pitch + 0.25, 3.5, d, fc=SOLID, ec=fs.INK, z=2.5)
    dim(ax, (x0 + 0.2 + d/2, y0 + 2.6), (x0 + 0.2 + d/2 + pitch, y0 + 2.6), 0.3, text="$1/N$")
    dim(ax, (x0 - 0.1, y0 + 0.25), (x0 - 0.1, y0 + 0.25 + d), 0.4, "d")
    note(ax, (x0 + 1.65, 0.45), "wire screen, seen from the vapor")
    cx0, r = 6.4, 0.27
    box(ax, cx0, 1.1, 3.4, 2.7, fc=LIQUID)
    for j, y in enumerate(np.arange(1.1 + r, 3.8 - r + 0.01, 2*r*0.9)):
        for x in np.arange(cx0 + r + (0.27 if j % 2 else 0), cx0 + 3.4 - r + 0.01, 2*r + 0.02):
            disk(ax, (x, y), r, fc=SOLID, lw=fs.LW["thin"], z=2)
    dim(ax, (cx0 + r - r, 3.8), (cx0 + r + r, 3.8), 0.3, "d")
    note(ax, (cx0 + 1.7, 0.45), "sintered spheres")
    sym(ax, (5.6, 2.7), r"\varepsilon")
    note(ax, (5.6, 2.2), "share of\nthe pores")


@figure(HT, 11.8, 4.8)
def louvered_fin(ax):
    """A louvered fin between flat tubes: seen from the front, and a section through the louvers"""
    # front view: two flat tubes with a corrugated fin between
    for y in (0.9, 3.5):
        box(ax, 1.2, y, 4.2, 0.35, fc=SOLID, ec=fs.INK, z=3)
    xs = np.arange(1.2, 5.41, 0.35)
    zig = [(x, 1.25 if k % 2 == 0 else 3.5) for k, x in enumerate(xs)]
    ax.plot(*zip(*zig), color=fs.INK, lw=fs.LW["outline"], zorder=2)
    dim(ax, (xs[2], 3.85), (xs[4], 3.85), 0.3, "F_p")
    dim(ax, (5.4, 1.25), (5.4, 3.5), -0.35, "F_l")
    dim(ax, (1.2, 0.9), (1.2, 3.5), 0.45, "T_p")
    note(ax, (3.3, 0.35), "from the front: tubes and fin")
    # section along the flow: louvers
    x0, y0 = 7.3, 2.4
    th = math.radians(28)
    for k in range(6):
        cx = x0 + 0.62*k + 0.3
        line(ax, (cx - 0.26*math.cos(th), y0 + 0.26*math.sin(th)), (cx + 0.26*math.cos(th), y0 - 0.26*math.sin(th)), lw=2)
    line(ax, (x0 - 0.35, y0), (x0 + 0.02, y0), lw=2)
    line(ax, (x0 + 3.7, y0), (x0 + 4.05, y0), lw=2)
    dim(ax, (x0 + 0.3 + 0.62, y0 + 0.55), (x0 + 0.3 + 1.24, y0 + 0.55), 0.25, "L_p")
    # the louvers' angle, marked below them: one louver's line runs on to meet a line along the fin
    cx, depth = x0 + 0.3 + 0.62*3, 0.55
    corner = (cx + depth/math.tan(th), y0 - depth)
    dash(ax, (cx + 0.3*math.cos(th), y0 - 0.3*math.sin(th)), corner)
    dash(ax, (corner[0] - 1.35, corner[1]), corner)
    arc(ax, corner, 0.72, 152, 180)
    sym(ax, (corner[0] - 0.95, corner[1] + 0.22), r"\theta", size="small")
    dim(ax, (x0 - 0.35, y0 - 0.9), (x0 + 4.05, y0 - 0.9), -0.3, "T_d")
    flow(ax, (6.45, y0 + 1.1), (7.4, y0 + 1.1))
    note(ax, (x0 + 1.85, 0.35), "section through the louvers")
    note(ax, (x0 + 1.85, 4.2), "$L_l$: the louvers' length across the fin")


@figure(HT, 11.3, 4.6)
def finned_tubes(ax):
    """A tube with circular fins, and a plate fin shared by tubes in line and staggered"""
    # a finned tube from the side
    box(ax, 0.9, 1.9, 3.2, 0.9, fc=SOLID, ec=fs.INK, z=2)
    for k in range(6):
        box(ax, 1.15 + 0.5*k, 1.0, 0.12, 2.7, fc="#b9c0c7", ec=fs.INK, z=3)
    dim(ax, (1.15 + 0.5 + 0.12, 3.7), (1.15 + 1.0, 3.7), 0.3, "s")
    dim(ax, (3.77, 2.8), (3.77, 3.7), -0.45, "l")
    dim(ax, (0.9, 1.9), (0.9, 2.8), 0.35, "D")
    note(ax, (2.5, 0.15), "circular fins, thickness $t$")
    # plate fin pieces
    for x0, staggered in ((5.3, False), (8.3, True)):
        plate = box(ax, x0, 1.0, 2.6, 2.8, fc="#eef0f2", ec=fs.INK, z=1)
        if not staggered:
            centers = [(x0 + 0.65, 1.7), (x0 + 1.95, 1.7), (x0 + 0.65, 3.1), (x0 + 1.95, 3.1)]
            piece = [(x0, 1.0), (x0 + 1.3, 1.0), (x0 + 1.3, 2.4), (x0, 2.4)]
        else:
            centers = [(x0 + 0.65, 1.5), (x0 + 1.95, 1.5), (x0 + 1.3, 2.4), (x0 + 0.65, 3.3), (x0 + 1.95, 3.3), (x0, 2.4), (x0 + 2.6, 2.4)]
            c = (x0 + 1.3, 2.4)
            piece = [(c[0] - 0.65, c[1] - 0.3), (c[0], c[1] - 0.75), (c[0] + 0.65, c[1] - 0.3), (c[0] + 0.65, c[1] + 0.3), (c[0], c[1] + 0.75), (c[0] - 0.65, c[1] + 0.3)]
        poly(ax, piece, fc=fs.FLUID["hot"], ec=fs.ROLE["heat"], lw=fs.LW["thin"], z=1.5)
        for c in centers:
            tube = ax.add_patch(Circle(c, 0.28, facecolor="white", edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))
            tube.set_clip_path(plate)
        note(ax, (x0 + 1.3, 0.15), "tubes staggered" if staggered else "tubes in line")
    dim(ax, (5.3, 1.0), (6.6, 1.0), -0.3, text="$2M$")
    dim(ax, (5.3, 1.0), (5.3, 2.4), 0.3, text="$2L$")
    note(ax, (8.1, 4.2), "the piece of fin that belongs to one tube", ha="center")


@figure("heat_transfer mass_transfer", 8.6, 6.0)
def wetted_tubes(ax):
    """Water falling as a film over a bank of horizontal tubes, with air rising between them"""
    r, film, pitch = 0.5, 0.11, 2.0
    centers = [(2.6 + pitch*i, 4.0) for i in range(3)] + [(2.6 + pitch*(i + 0.5), 4.0 - 0.866*pitch) for i in range(2)]
    for c in centers:
        disk(ax, c, r + film, fc=fs.FLUID["water"], ec=fs.ROLE["flow"], lw=fs.LW["thin"])
        disk(ax, c, r)
    # the film leaves each tube of the upper row and falls to the row below
    for x, y in centers[:3]:
        for dx in (-0.12, 0.12):
            thin(ax, (x + dx, y - r - film), (x + dx, y - r - 0.75), ls=(0, (2, 2)))
    for x, y in centers[:3]:
        thin(ax, (x, y + r + 0.75), (x, y + r + film), ls=(0, (2, 2)))
    x, y = centers[0]
    for side in (-1, 1):
        ax.add_patch(FancyArrowPatch((x + side*0.25, y + r + 0.42), (x + side*(r + 0.42), y - 0.05), connectionstyle=f"arc3,rad={-0.45*side}",
                                     arrowstyle="-|>,head_length=0.2,head_width=0.08", mutation_scale=72*fs.UNIT,
                                     color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=6))
    sym(ax, (x - r - 0.55, y + 0.55), r"\Gamma", ha="right", size="small")
    sym(ax, (x + r + 0.55, y + 0.55), r"\Gamma", ha="left", size="small")
    note(ax, (centers[1][0], 5.55), "water from the sprays")
    dim(ax, (centers[2][0] - r, centers[2][1]), (centers[2][0] + r, centers[2][1]), 0)
    sym(ax, (centers[2][0], centers[2][1] + 0.22), "d_o", size="small")
    for x in (centers[3][0] - pitch/2 - 0.05, centers[4][0] + pitch/2 + 0.05):
        flow(ax, (x, 0.5), (x, 1.5))
    note(ax, (centers[1][0], 0.55), "air")
    sym(ax, (centers[3][0], centers[3][1]), "T_p", size="small")
    at = (centers[3][0] + 0.707*(r + film/2), centers[3][1] - 0.707*(r + film/2))
    thin(ax, at, (at[0] + 0.5, at[1] - 0.5), z=6)
    sym(ax, (at[0] + 0.58, at[1] - 0.62), "T_w", ha="left", size="small")


@figure(HT, 8.6, 4.8)
def regenerator_wheel(ax):
    """A rotary regenerator: a matrix wheel turning between a hot and a cold stream"""
    c, R = (4.6, 2.4), 1.6
    ax.add_patch(matplotlib.patches.Wedge(c, R, 0, 180, facecolor=fs.FLUID["hot"], edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    ax.add_patch(matplotlib.patches.Wedge(c, R, 180, 360, facecolor=fs.FLUID["cold"], edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    for a in range(0, 360, 30):
        thin(ax, c, (c[0] + R*math.cos(math.radians(a)), c[1] + R*math.sin(math.radians(a))))
    disk(ax, c, 0.2, fc="white")
    line(ax, (c[0] - R - 0.5, c[1]), (c[0] + R + 0.5, c[1]), lw=2)
    # beside the wheel, clear of the spokes
    note(ax, (c[0] - R - 0.1, c[1] + 1.1), "hot stream\nthrough this half", ha="right")
    note(ax, (c[0] - R - 0.1, c[1] - 1.1), "cold stream\nthrough this half", ha="right")
    ax.add_patch(FancyArrowPatch((c[0] + R + 0.25, c[1] + 0.9), (c[0] + R + 0.25, c[1] - 0.9), connectionstyle="arc3,rad=-0.45",
                                 arrowstyle="-|>,head_length=0.22,head_width=0.09", mutation_scale=72*fs.UNIT, color=fs.INK, lw=fs.LW["flow"], zorder=6))
    note(ax, (c[0] + R + 0.95, c[1] + 1.3), "the matrix\nturns")
    note(ax, (c[0], 0.3), "seal between the streams along the diameter")


@figure(HT, 9.6, 4.4)
def heat_sink(ax):
    """A plate-fin heat sink: from the front and from the side"""
    solid(ax, 0.6, 0.8, 3.6, 0.5, "metal")
    for k in range(7):
        solid(ax, 0.6 + 0.55*k, 1.3, 0.3, 2.2, "metal")
    dim(ax, (0.6 + 0.3 + 0.55, 3.5), (0.6 + 1.1, 3.5), 0.3, "b")
    note(ax, (2.4, 0.3), "from the front, the air toward you")
    solid(ax, 5.4, 0.8, 3.4, 0.5, "metal")
    box(ax, 5.4, 1.3, 3.4, 2.2, fc="#e3e6ea", ec=fs.INK, z=2)
    for y in (1.7, 2.4, 3.1):
        flow(ax, (4.3, y), (5.3, y))
    sym(ax, (4.8, 3.55), "V", size="small")
    dim(ax, (5.4, 3.5), (8.8, 3.5), 0.3, "L")
    note(ax, (7.1, 0.3), "from the side: one fin")


@figure(HT, 8.6, 4.2)
def contact_joint(ax):
    """Two rough surfaces pressed together: solid spots and gaps"""
    x = np.linspace(0.8, 6.6, 300)
    rough1 = 2.15 + 0.17*np.sin(7.1*x) + 0.1*np.sin(17*x + 1) + 0.05*np.sin(31*x)
    rough2 = 2.15 + 0.15*np.sin(5.3*x + 2) + 0.11*np.sin(13*x) - 0.04*np.sin(29*x + 1)
    lower = np.minimum(rough1, rough2)          # the bodies touch where the curves cross
    upper = np.maximum(rough1, rough2)
    box(ax, 0.8, 1.6, 5.8, 1.1, fc="white", z=1)
    poly(ax, [(0.8, 0.7), *zip(x, lower), (6.6, 0.7)], fc="#dcdfe3", ec="none", z=2)
    poly(ax, [(0.8, 3.6), *zip(x, upper), (6.6, 3.6)], fc="#c3cad2", ec="none", z=2)
    ax.plot(x, lower, color=fs.INK, lw=fs.LW["thin"], zorder=3)
    ax.plot(x, upper, color=fs.INK, lw=fs.LW["thin"], zorder=3)
    for xx in (1.8, 3.7, 5.6):
        vector(ax, (xx, 4.1), (xx, 3.65))
    sym(ax, (2.75, 3.95), "P")
    sym(ax, (1.4, 3.1), "k_1", size="small")
    sym(ax, (1.4, 1.2), "k_2", size="small")
    fs.heat_arrow(ax, (5.0, 3.3), (5.0, 1.0), width=0.13)
    note(ax, (6.95, 2.15), "gaps, $k_g$", ha="left")
    thin(ax, (6.9, 2.15), (6.45, 2.15))
    note(ax, (3.7, 0.3), "roughness $\\sigma_s$, slope $m_s$")


@figure(HT, 9.6, 3.8)
def flow_boiling_tube(ax):
    """Flow boiling in a heated tube: bubbles, then an annular film around a vapor core"""
    box(ax, 0.8, 1.3, 8.0, 1.4, fc="white")
    x = np.linspace(0.8, 8.8, 80)
    film = 0.7 - 0.5*np.clip((x - 2.6)/4.5, 0, 1)
    poly(ax, [*zip(x, 1.3 + film), *zip(x[::-1], np.full(80, 1.3))])
    poly(ax, [*zip(x, 2.7 - film), *zip(x[::-1], np.full(80, 2.7))])
    solid(ax, 0.8, 2.7, 8.0, 0.22, "metal")
    solid(ax, 0.8, 1.08, 8.0, 0.22, "metal")
    rng = np.random.default_rng(3)
    for xx, yy, rr in zip(rng.uniform(1.2, 3.2, 12), rng.uniform(1.42, 2.58, 12), rng.uniform(0.05, 0.13, 12)):
        ax.add_patch(Circle((xx, yy), rr, facecolor="white", edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=3))
    flow(ax, (0.1, 2.0), (0.75, 2.0))
    flow(ax, (6.3, 2.0), (7.6, 2.0))
    sym(ax, (0.45, 2.45), "m''", size="small")
    for xx in (2.2, 4.8, 7.4):
        fs.heat_arrow(ax, (xx, 3.6), (xx, 3.0), width=0.13)
    sym(ax, (5.2, 3.45), "q''_s", ha="left", size="small")
    note(ax, (2.0, 0.6), "bubbles in liquid")
    note(ax, (6.6, 0.6), "liquid film, vapor core")
    sym(ax, (4.4, 0.6), "X", size="small")
    vector(ax, (3.6, 0.3), (5.2, 0.3), color=fs.INK2)
    dim(ax, (8.8, 1.3), (8.8, 2.7), -0.35, "D")


def _vapor_jet(ax, x, y, height, r=0.105, z=2.5, flared=True):
    """A column of vapor that rises from y, wide where it leaves the surface
    if `flared`, with waves on its sides and a rounded head that is about to
    break off"""
    from scipy.interpolate import splev, splprep
    side = [*([(1.9, 0), (1.05, 0.09), (0.8, 0.21)] if flared else [(1.05, 0), (1.05, 0.1), (0.95, 0.21)]), (1.1, 0.35), (0.75, 0.49), (1.1, 0.62), (0.72, 0.74), (1.55, 0.87), (1.1, 0.97)]
    outline = np.array(side + [(0, 1.0)] + [(-w, s) for w, s in side[::-1]])
    spline, _ = splprep([x + r*outline[:, 0], y + height*outline[:, 1]], s=0)
    xs, ys = splev(np.linspace(0, 1, 200), spline)
    poly(ax, list(zip(xs, ys)), fc="white", z=z)
    ax.plot(xs, ys, color=fs.INK2, lw=fs.LW["thin"], zorder=z)


@figure(HT, 9.2, 3.8)
def boiling_bodies(ax):
    """Three heaters in a pool at the peak heat flux: a flat plate, a horizontal cylinder and a sphere"""
    box(ax, 0.3, 0.6, 8.6, 2.9, fc=fs.FLUID["neutral"])
    solid(ax, 0.8, 1.0, 2.0, 0.3, "metal")
    for xx in (1.2, 1.8, 2.4):
        _vapor_jet(ax, xx, 1.33, 1.3)
    note(ax, (1.8, 0.3), "large flat plate")
    for cx, name in ((5.0, "horizontal cylinder"), (7.6, "sphere")):
        for dx in (-0.28, 0.28):
            _vapor_jet(ax, cx + dx, 1.8, 1.15, flared=False)
        # the vapor around the body: one region with the jets, so its outline is open where they leave it
        ax.add_patch(Circle((cx, 1.5), 0.52, facecolor="white", edgecolor="none", zorder=2.6))
        arc(ax, (cx, 1.5), 0.52, 71, 109, z=2.7)
        arc(ax, (cx, 1.5), 0.52, 138.5, 401.5, z=2.7)
        disk(ax, (cx, 1.5), 0.45)
        thin(ax, (cx, 1.5), (cx + 0.45, 1.5))
        sym(ax, (cx + 0.2, 1.33), "R", size="small")
        note(ax, (cx, 0.3), name)
    note(ax, (4.6, 3.2), "vapor leaves in jets", color=fs.INK)


@figure(HT, 10.4, 5.0)
def sun_angles(ax):
    """The sun's zenith angle, and its angle of incidence on a tilted surface"""
    ground(ax, 0.5, 4.9, 1.0)
    fs.sun(ax, (4.0, 4.3), r=0.28)
    o = (1.6, 1.0)
    dash(ax, o, (1.6, 4.5))
    fs.radiation_arrow(ax, (3.66, 3.83), (1.72, 1.17))
    arc(ax, o, 1.5, 54, 90)
    sym(ax, (2.15, 2.75), r"\theta_z")
    note(ax, (1.6, 4.75), "zenith")
    note(ax, (2.7, 0.4), "a horizontal surface")
    # a tilted surface
    ground(ax, 5.8, 10.0, 1.0)
    b = math.radians(35)
    p0 = np.array([6.6, 1.0])
    p1 = p0 + 2.6*np.array([math.cos(b), math.sin(b)])
    line(ax, tuple(p0), tuple(p1), lw=3)
    mid = (p0 + p1)/2
    n = np.array([-math.sin(b), math.cos(b)])
    dash(ax, tuple(mid), tuple(mid + 2.2*n))
    note(ax, tuple(mid + 2.45*n), "normal")
    fs.sun(ax, (9.3, 4.4), r=0.28)
    s = np.array([9.3, 4.4]) - mid
    far = np.hypot(*s)
    s = s/far
    fs.radiation_arrow(ax, tuple(mid + (far - 0.57)*s), tuple(mid + 0.26*s))   # from beyond the sun's rays
    a_n, a_s = math.degrees(math.atan2(n[1], n[0])), math.degrees(math.atan2(s[1], s[0]))
    arc(ax, tuple(mid), 1.3, a_s, a_n)
    sym(ax, tuple(mid + 1.6*(n + s)/np.hypot(*(n + s))), r"\theta")
    arc(ax, tuple(p0), 0.9, 0, 35)
    sym(ax, (p0[0] + 1.2, p0[1] + 0.33), r"\beta")
    note(ax, (7.9, 0.4), "a surface tilted by $\\beta$, facing $\\gamma$ from south")


@plot(HT, 4.4, 3.0)
def sun_through_the_year(ax):
    """The sun's declination and the equation of time through the year"""
    n = np.arange(1, 366)
    decl = 23.45*np.sin(2*np.pi*(284 + n)/365)
    B = 2*np.pi*(n - 1)/365
    eot = 229.2*(0.000075 + 0.001868*np.cos(B) - 0.032077*np.sin(B) - 0.014615*np.cos(2*B) - 0.04089*np.sin(2*B))
    ax.plot(n, decl, color=fs.SERIES[1], lw=fs.LW["data"])
    ax.set_ylabel("declination, degrees", fontsize=fs.FONT["small"], color=fs.SERIES[1])
    ax.set_xlabel("day of the year", fontsize=fs.FONT["small"])
    ax.set_xlim(1, 365)
    ax.set_ylim(-26, 26)
    ax.set_xticks([1, 91, 182, 274, 365])
    right = ax.twinx()
    right.plot(n, eot, color=fs.SERIES[0], lw=fs.LW["data"])
    right.set_ylim(-18, 18)
    right.set_ylabel("equation of time, minutes", fontsize=fs.FONT["small"], color=fs.SERIES[0])
    right.tick_params(width=fs.LW["thin"], length=3, labelsize=fs.FONT["small"])
    right.spines["top"].set_visible(False)
    ax.axhline(0, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)))


@figure(HT, 11.2, 4.6)
def flat_plate_collector(ax):
    """A flat-plate solar collector in section"""
    solid(ax, 1.0, 0.7, 7.0, 0.7, "insulation")
    box(ax, 1.0, 1.4, 7.0, 0.14, fc=fs.INK, z=3)
    for x in (2.2, 4.5, 6.8):
        fs.tube(ax, (x, 1.2), 0.5, inside="cold")
    box(ax, 1.0, 2.5, 7.0, 0.12, fc=fs.MATERIALS["glass"]["fill"], ec=fs.INK, z=3)
    line(ax, (1.0, 0.7), (1.0, 2.62))
    line(ax, (8.0, 0.7), (8.0, 2.62))
    fs.radiation_arrow(ax, (3.0, 4.3), (4.0, 2.75))
    sym(ax, (3.1, 3.4), "G_T", ha="right", size="small")
    note(ax, (8.3, 2.56), "cover", ha="left")
    note(ax, (8.3, 1.47), "absorber plate", ha="left")
    note(ax, (8.3, 1.0), "insulation", ha="left")
    fs.heat_arrow(ax, (6.3, 2.75), (6.3, 3.65), width=0.13)
    sym(ax, (6.6, 3.3), r"U_L\,(T_p - T_a)", ha="left", size="small")
    sym(ax, (0.75, 1.2), "T_i", ha="right", size="small")
    note(ax, (4.5, 0.3), "fluid in the tubes carries away the useful gain")
    sym(ax, (4.5, 1.95), "S", size="small")


# ============================================== heat transfer: conduction, fins, convection and exchangers

def resistor(ax, x0, x1, y, n=5, h=0.16):
    """A resistor between two nodes on a horizontal line, with the nodes' dots"""
    a, b = x0 + 0.28*(x1 - x0), x1 - 0.28*(x1 - x0)
    xs = np.linspace(a, b, 2*n + 1)
    ys = [y] + [y + h*(-1)**k for k in range(2*n - 1)] + [y]
    line(ax, (x0, y), *zip(xs, ys), (x1, y), lw=fs.LW["network"])
    for x in (x0, x1):
        point(ax, (x, y), r=0.07)


def swirl(ax, c, rx, ry, clockwise=True, a0=25, a1=335):
    """A closed circulation: most of an ellipse, with an arrowhead where it ends"""
    t = np.radians(np.linspace(a0, a1, 60))
    if clockwise:
        t = -t
    xs, ys = c[0] + rx*np.cos(t), c[1] + ry*np.sin(t)
    ax.plot(xs[:-3], ys[:-3], color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((xs[-6], ys[-6]), (xs[-1], ys[-1]), arrowstyle=fs.Stealth(0.24),
                                 mutation_scale=72*fs.UNIT, color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4,
                                 shrinkA=0, shrinkB=0))


def heat(ax, start, end, width=0.13):
    return fs.heat_arrow(ax, start, end, width=width)


def wave(ax, start, end, **kw):
    return fs.radiation_arrow(ax, start, end, **kw)


@figure("heat_transfer", 9.4, 4.6)
def annulus(ax):
    """Flow in the annulus between two concentric tubes, with a heat flux at the inner surface and at the outer"""
    x0, x1, yc, ro, ri, t = 1.5, 7.0, 2.3, 1.45, 0.6, 0.14
    box(ax, x0, yc - ro, x1 - x0, 2*ro, fc=fs.FLUID["neutral"])
    solid(ax, x0, yc + ro, x1 - x0, t)
    solid(ax, x0, yc - ro - t, x1 - x0, t)
    solid(ax, x0, yc - ri, x1 - x0, 2*ri)
    dash(ax, (x0 - 0.4, yc), (x1 + 0.4, yc), z=5)
    for y in (yc + (ro + ri)/2, yc - (ro + ri)/2):
        flow(ax, (x0 - 1.2, y), (x0 - 0.15, y))
        flow(ax, (x0 + 0.5, y), (x0 + 1.5, y))
    dim(ax, (x1, yc - ri), (x1, yc + ri), -0.45, "D_i")
    dim(ax, (x1, yc - ro), (x1, yc + ro), -1.35, "D_o")
    heat(ax, (4.3, yc + ri + 0.06), (4.3, yc + ri + 0.62))
    sym(ax, (4.6, yc + ri + 0.4), "q_i''", ha="left", size="small")
    heat(ax, (5.9, yc + ro - 0.06), (5.9, yc + ro - 0.62))
    sym(ax, (5.6, yc + ro - 0.4), "q_o''", ha="right", size="small")
    note(ax, (4.25, 0.25), "an insulated surface has no flux; a surface can be at one temperature instead")


@figure("heat_transfer", 9.6, 4.6)
def concentric_gap(ax):
    """Free convection in the gap between concentric cylinders, or spheres, at two temperatures"""
    c, ro, ri = (2.6, 2.4), 1.9, 0.85
    disk(ax, c, ro, fc=fs.FLUID["neutral"])
    disk(ax, c, ri, fc=SOLID)
    for side in (1, -1):
        swirl(ax, (c[0] + side*1.36, c[1] + 0.15), 0.3, 0.95, clockwise=side > 0, a0=-60, a1=240)
    thin(ax, c, (c[0] + ri*math.cos(math.radians(-35)), c[1] + ri*math.sin(math.radians(-35))))
    sym(ax, (c[0] + 0.2, c[1] - 0.42), "r_i", size="small")
    thin(ax, c, (c[0] + ro*math.cos(math.radians(215)), c[1] + ro*math.sin(math.radians(215))), z=5)
    sym(ax, (c[0] - 1.05, c[1] - 1.05), "r_o", size="small")
    sym(ax, (c[0], c[1] + 0.35), "T_i")
    sym(ax, (c[0] + 1.75, c[1] + 1.55), "T_o", ha="left")
    note(ax, (7.2, 3.3), "the gap's fluid acts as a solid\nof conductivity $k_{eff}$")
    line(ax, (5.9, 2.2), (6.3, 2.2), lw=fs.LW["network"])
    resistor(ax, 6.3, 8.1, 2.2)
    line(ax, (8.1, 2.2), (8.5, 2.2), lw=fs.LW["network"])
    sym(ax, (5.9, 2.55), "T_i", size="small")
    sym(ax, (8.5, 2.55), "T_o", size="small")
    sym(ax, (7.2, 1.5), r"\dfrac{\ln(r_o/r_i)}{2\pi L\,k_{eff}}", size="small")
    note(ax, (7.2, 0.7), "(long cylinders of length $L$)")


@figure("heat_transfer", 9.0, 6.0)
def plate_channel(ax):
    """Free convection between parallel plates: a vertical channel and a tilted one"""
    # vertical
    x, S, y0, L, t = 1.5, 1.0, 1.2, 3.2, 0.16
    box(ax, x, y0, S, L, fc=fs.FLUID["neutral"])
    solid(ax, x - t, y0, t, L)
    solid(ax, x + S, y0, t, L)
    for dx in (0.3, 0.7):
        flow(ax, (x + dx, y0 - 0.75), (x + dx, y0 + 0.35))
        flow(ax, (x + dx, y0 + L - 0.3), (x + dx, y0 + L + 0.7))
    dim(ax, (x, y0 + L), (x + S, y0 + L), 1.0, "S")
    dim(ax, (x - t, y0), (x - t, y0 + L), 0.45, "L")
    sym(ax, (x + S + t + 0.2, y0 + L/2), "T_s", ha="left")
    sym(ax, (x + S + 0.75, y0 - 0.45), r"T_\infty", ha="left")
    # tilted
    th = math.radians(32)
    u = np.array([math.sin(th), math.cos(th)])       # along the plates, upward
    n = np.array([math.cos(th), -math.sin(th)])      # across the channel
    o = np.array([5.3, 1.5])
    for k in (0, 1):
        a = o + k*S*n
        poly(ax, [tuple(a + (k - 0.5)*0*n), tuple(a + L*u), tuple(a + L*u + (2*k - 1)*t*n), tuple(a + (2*k - 1)*t*n)],
             fc=fs.MATERIALS["metal"]["fill"], ec=fs.INK, z=2)
    poly(ax, [tuple(o), tuple(o + L*u), tuple(o + L*u + S*n), tuple(o + S*n)], fc=fs.FLUID["neutral"], z=1)
    for f in (0.3, 0.7):
        p = o + f*S*n
        flow(ax, tuple(p - 0.75*u), tuple(p + 0.35*u))
        flow(ax, tuple(p + (L - 0.3)*u), tuple(p + (L + 0.7)*u))
    dash(ax, tuple(o), (o[0], o[1] + 2.0))
    arc(ax, tuple(o), 1.4, 90 - 32, 90)
    sym(ax, (o[0] + 0.42, o[1] + 1.7), r"\theta", size="small")


@figure("heat_transfer", 11.0, 4.6)
def enclosures(ax):
    """Free convection in a cavity between a hot wall and a cold one: heated from below, vertical, and tilted"""
    hot, cold = fs.FLUID["hot"], fs.FLUID["cold"]
    # horizontal layer heated from below
    x, y, w, L, t = 0.5, 1.6, 3.2, 1.2, 0.18
    box(ax, x, y, w, L, fc=fs.FLUID["neutral"])
    box(ax, x, y - t, w, t, fc=hot, ec=fs.INK, z=2)
    box(ax, x, y + L, w, t, fc=cold, ec=fs.INK, z=2)
    for k in range(3):
        swirl(ax, (x + 0.55 + 1.05*k, y + L/2), 0.36, 0.36, clockwise=k % 2 == 0)
    dim(ax, (x + w, y), (x + w, y + L), -0.35, "L")
    sym(ax, (x + w/2, y - t - 0.35), "T_1")
    sym(ax, (x + w/2, y + L + t + 0.35), "T_2")
    note(ax, (x + w/2, 0.25), r"heated from below, $\tau = 0$")
    # vertical cavity
    x, y, L, H = 5.3, 1.0, 1.3, 2.8
    box(ax, x, y, L, H, fc=fs.FLUID["neutral"], ec=fs.INK, z=1)
    box(ax, x - t, y, t, H, fc=hot, ec=fs.INK, z=2)
    box(ax, x + L, y, t, H, fc=cold, ec=fs.INK, z=2)
    swirl(ax, (x + L/2, y + H/2), 0.42, 1.1, clockwise=True, a0=110, a1=420)
    dim(ax, (x, y + H), (x + L, y + H), 0.35, "L")
    dim(ax, (x - t, y), (x - t, y + H), 0.4, "H")
    sym(ax, (x - t/2, y - 0.3), "T_1", size="small")
    sym(ax, (x + L + t/2, y - 0.3), "T_2", size="small")
    note(ax, (x + L/2, 0.25), r"vertical, $\tau = 90^\circ$")
    # tilted
    tau = math.radians(35)
    u = np.array([math.cos(tau), math.sin(tau)])
    n = np.array([-math.sin(tau), math.cos(tau)])
    o, H, L = np.array([8.2, 1.15]), 2.5, 0.9
    poly(ax, [tuple(o), tuple(o + H*u), tuple(o + H*u + L*n), tuple(o + L*n)], fc=fs.FLUID["neutral"], ec=fs.INK, z=1)
    poly(ax, [tuple(o), tuple(o + H*u), tuple(o + H*u - t*n), tuple(o - t*n)], fc=hot, ec=fs.INK, z=2)
    poly(ax, [tuple(o + L*n), tuple(o + H*u + L*n), tuple(o + H*u + (L + t)*n), tuple(o + (L + t)*n)], fc=cold, ec=fs.INK, z=2)
    dash(ax, tuple(o - t*n), (o[0] + 2.2, (o - t*n)[1]))
    arc(ax, tuple(o - t*n), 1.5, 0, 35)
    sym(ax, (o[0] + 1.75, o[1] + 0.3), r"\tau", size="small")
    dim(ax, tuple(o + H*u), tuple(o + H*u + L*n), -0.3, "L")
    dim(ax, tuple(o + L*n + t*n), tuple(o + H*u + L*n + t*n), 0.4, "H")
    note(ax, (9.3, 0.25), "tilted, hot side below")


@figure("heat_transfer", 9.6, 4.4)
def gas_layer(ax):
    """Radiation through a layer of absorbing gas, and from a gas volume to its enclosure"""
    x, y, L, h = 1.7, 1.2, 2.2, 2.4
    box(ax, x, y, L, h, fc="#ece6d6")
    dash(ax, (x, y - 0.2), (x, y + h + 0.2))
    dash(ax, (x + L, y - 0.2), (x + L, y + h + 0.2))
    wave(ax, (0.3, y + h/2), (x - 0.05, y + h/2), amp=0.16)
    wave(ax, (x + L + 0.05, y + h/2), (x + L + 1.3, y + h/2), amp=0.06)
    sym(ax, (0.9, y + h/2 + 0.5), "I_0", size="small")
    sym(ax, (x + L + 0.75, y + h/2 + 0.45), r"\tau I_0", size="small")
    dim(ax, (x, y), (x + L, y), -0.4, "L")
    sym(ax, (x + L/2, y + h - 0.4), r"\kappa", size="small")
    note(ax, (x + L/2, y + 0.4), "gas")
    # a gas volume in an enclosure
    c = (7.2, 2.6)
    ax.add_patch(Ellipse(c, 3.4, 2.6, facecolor="#ece6d6", edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    sym(ax, c, "T_g")
    sym(ax, (c[0], c[1] - 0.55), r"\varepsilon_g,\ \alpha_g", size="small")
    sym(ax, (c[0] + 1.75, c[1] + 0.95), "T_s", ha="left")
    for a in (40, 140, 200, 340):
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        wave(ax, (c[0] + 0.75*d[0], c[1] + 0.6*d[1]), (c[0] + 1.6*d[0], c[1] + 1.22*d[1]), waves=2, amp=0.07)
    note(ax, (c[0], 0.6), "one length for the whole volume:\nthe mean beam length $L_e$")


@plot("heat_transfer", 4.4, 3.1)
def blackbody_spectrum(ax):
    """The spectral emissive power of a blackbody at four temperatures, with the line of the peaks and a band of wavelengths"""
    lam = np.logspace(-1.4, 2, 500)                     # micrometers
    C1, C2 = 3.742e8, 1.439e4                           # W um^4/m^2, um K
    for T, color in ((5800, fs.SERIES[1]), (2000, fs.SERIES[3]), (800, fs.SERIES[2]), (300, fs.SERIES[0])):
        E = C1/(lam**5*np.expm1(C2/(lam*T)))
        ax.plot(lam, E, color=color, lw=fs.LW["data"])
        at = {5800: 3e6, 2000: 1e3, 800: 1e1, 300: 2e-1}[T]
        rising = lam < 2898/T
        edge = np.interp(math.log10(at), np.log10(E[rising]), lam[rising])
        ax.text(edge*0.85, at, f"{T} K", fontsize=fs.FONT["small"], color=color, ha="right", va="center")
    peaks = np.logspace(-0.45, 1.1, 30)
    ax.plot(peaks, C1/(peaks**5*np.expm1(C2/2898)), color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    ax.text(0.98, 0.93, r"peaks: $\lambda_{max}T = 2898\ \mu$m K", fontsize=fs.FONT["small"], color=fs.INK2, ha="right",
            transform=ax.transAxes)
    band = (lam >= 2) & (lam <= 5)
    ax.fill_between(lam[band], 1e-2, C1/(lam[band]**5*np.expm1(C2/(lam[band]*2000))), color=fs.SERIES[3], alpha=0.25, lw=0)
    ax.text(5.6, 0.03, r"band $\lambda_1$ to $\lambda_2$", fontsize=fs.FONT["small"], color=fs.INK2, ha="left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.04, 100)
    ax.set_ylim(1e-2, 1e9)
    ax.set_xlabel(r"wavelength $\lambda$, $\mu$m", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"$E_{\lambda,b}$, W/m$^2$ $\mu$m", fontsize=fs.FONT["small"])


@figure("heat_transfer", 10.4, 4.2)
def surface_radiation(ax):
    """Radiation at a surface: what becomes of the irradiation G, and the radiosity J that leaves an opaque surface"""
    # a semitransparent layer
    x, y, w, t = 0.6, 1.5, 3.8, 0.55
    box(ax, x, y, w, t, fc="#e9f1f3", ec=fs.INK, z=2)
    wave(ax, (1.2, 3.9), (2.2, y + t + 0.05))
    sym(ax, (1.25, 3.3), "G", ha="right", size="small")
    wave(ax, (2.45, y + t + 0.05), (3.45, 3.9))
    sym(ax, (3.6, 3.3), r"\rho G", ha="left", size="small")
    wave(ax, (2.5, y - 0.05), (3.3, 0.45), amp=0.07)
    sym(ax, (3.35, 0.95), r"\tau G", ha="left", size="small")
    sym(ax, (1.5, y + t/2), r"\alpha G", size="small")
    note(ax, (2.5, 0.15), r"$\rho + \alpha + \tau = 1$")
    # an opaque surface
    x, w = 5.6, 4.4
    solid(ax, x, y - 0.3, w, t + 0.3)
    wave(ax, (6.0, 3.9), (6.9, y + t + 0.05))
    sym(ax, (6.05, 3.3), "G", ha="right", size="small")
    wave(ax, (7.2, y + t + 0.05), (8.0, 3.9), amp=0.07)
    sym(ax, (7.25, 3.4), r"\rho G", ha="right", size="small")
    wave(ax, (8.3, y + t + 0.05), (9.1, 3.9))
    sym(ax, (9.2, 3.3), r"E = \varepsilon E_b", ha="left", size="small")
    sym(ax, (x + w/2, y + 0.1), r"T,\ \varepsilon,\ \alpha", size="small")
    note(ax, (x + w/2, 0.6), r"$J = E + \rho G$")
    note(ax, (x + w/2, 0.15), r"net flux leaving: $J - G$")


@figure("heat_transfer", 10.6, 4.6)
def radiation_networks(ax):
    """Two surfaces that form an enclosure and the network between them, with a reradiating surface as a third node"""
    c = (1.9, 2.3)
    t = np.linspace(0, 2*np.pi, 200)
    # neither surface is round, and 1 is well off the middle of 2
    R = 1.55*(1 + 0.13*np.cos(2*(t - 0.7)) + 0.09*np.cos(3*(t - 0.5)))
    poly(ax, list(zip(c[0] + R*np.cos(t), c[1] + R*np.sin(t))), fc="white", ec=fs.INK, z=1)
    b = (c[0] - 0.5, c[1] - 0.35)
    r = 0.56*(1 + 0.24*np.cos(2*(t - 2.2)) + 0.07*np.cos(3*(t - 2.2)))
    poly(ax, list(zip(b[0] + r*np.cos(t), b[1] + r*np.sin(t))), fc=SOLID, ec=fs.INK, z=2)
    sym(ax, b, "1")
    sym(ax, (c[0] + 0.85, c[1] + 0.85), "2")
    sym(ax, (c[0] - 0.1, 0.25), r"A_1,\ T_1,\ \varepsilon_1", size="small")
    sym(ax, (c[0] + 0.9, 4.35), r"A_2,\ T_2,\ \varepsilon_2", size="small")
    xs, y = [4.3, 5.9, 8.3, 9.9], 1.7
    for a, b in zip(xs[:-1], xs[1:]):
        resistor(ax, a, b, y)
    for x, s in zip(xs, ("E_{b1}", "J_1", "J_2", "E_{b2}")):
        sym(ax, (x, y - 0.4), s, size="small")
    sym(ax, (5.1, y + 0.75), r"\dfrac{1-\varepsilon_1}{\varepsilon_1 A_1}", size="small")
    sym(ax, (7.1, y - 0.75), r"\dfrac{1}{A_1 F_{12}}", size="small")
    sym(ax, (9.1, y + 0.75), r"\dfrac{1-\varepsilon_2}{\varepsilon_2 A_2}", size="small")
    top = (7.1, 3.75)
    for x in (5.9, 8.3):
        thin(ax, (x, y), top, ls=(0, (4, 3)))
    point(ax, top, r=0.07)
    sym(ax, (top[0], top[1] + 0.35), r"J_R = E_{b\,\!R}", size="small")
    sym(ax, (5.6, 3.2), r"\dfrac{1}{A_1 F_{1R}}", size="small")
    sym(ax, (8.65, 3.2), r"\dfrac{1}{A_2 F_{2R}}", size="small")
    note(ax, (7.1, 0.3), "dashed: through a reradiating (insulated) surface R")


@figure("heat_transfer", 10.0, 4.4)
def radiation_shield(ax):
    """A radiation shield between two large planes, and a small surface in large surroundings"""
    y, h, t = 0.9, 2.9, 0.2
    solid(ax, 0.6, y, t, h)
    solid(ax, 4.4, y, t, h)
    box(ax, 2.55, y, 0.1, h, fc=fs.INK2, z=2)
    sym(ax, (0.7, y + h + 0.35), "T_1")
    sym(ax, (4.5, y + h + 0.35), "T_2")
    sym(ax, (1.1, y + 0.3), r"\varepsilon_1", ha="left", size="small")
    sym(ax, (4.15, y + 0.3), r"\varepsilon_2", ha="right", size="small")
    sym(ax, (2.4, y + 0.3), r"\varepsilon_{3,1}", ha="right", size="small")
    sym(ax, (2.8, y + 0.3), r"\varepsilon_{3,2}", ha="left", size="small")
    wave(ax, (0.95, y + 2.0), (2.4, y + 2.0))
    wave(ax, (2.8, y + 2.0), (4.3, y + 2.0), amp=0.06)
    note(ax, (2.6, 0.35), "shield")
    # a small surface in large surroundings
    box(ax, 6.0, 0.6, 3.7, 3.4, fc="white", ec=fs.INK2, z=1)
    ax.add_patch(Ellipse((7.7, 2.2), 1.3, 0.95, facecolor=SOLID, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    sym(ax, (7.7, 2.2), r"T_s", size="small")
    sym(ax, (7.7, 1.35), r"A_s,\ \varepsilon", size="small")
    sym(ax, (9.45, 3.7), r"T_{sur}", ha="right", size="small")
    wave(ax, (8.3, 2.6), (9.3, 3.2), waves=2, amp=0.07)
    wave(ax, (7.1, 2.6), (6.3, 3.3), waves=2, amp=0.07)


@plot("heat_transfer", 4.4, 3.1)
def boiling_curve(ax):
    """The boiling curve of a heated surface in a pool: heat flux against excess temperature, with the peak and the minimum flux"""
    from scipy.interpolate import PchipInterpolator
    pts = np.array([(1, 1.0e3), (5, 7.5e3), (10, 1.0e5), (20, 7e5), (30, 1.25e6), (50, 7e5), (80, 1.2e5), (120, 2.6e4),
                    (200, 5e4), (500, 2.5e5), (1200, 1.4e6)])
    f = PchipInterpolator(np.log10(pts[:, 0]), np.log10(pts[:, 1]))
    for lo, hi, ls in ((1, 30, "-"), (30, 120, (0, (4, 3))), (120, 1200, "-")):
        x = np.logspace(math.log10(lo), math.log10(hi), 80)
        ax.plot(x, 10**f(np.log10(x)), color=fs.SERIES[0], lw=fs.LW["data"], ls=ls)
    for x, name, dx, dy in ((30, r"$q''_{max}$", 0.9, 1.25), (120, r"$q''_{min}$", 1.12, 0.75)):
        ax.plot([x], [10**f(math.log10(x))], "o", color=fs.INK, ms=3.5, zorder=5)
        ax.text(x*dx, 10**f(math.log10(x))*dy, name, fontsize=fs.FONT["small"], ha="left" if dx > 1 else "right",
                va="bottom" if dy > 1 else "top")
    # the regions' names, above the curve
    for x, name in ((math.sqrt(5), "free\nconvection"), (math.sqrt(150), "nucleate"), (60, "transition"), (380, "film")):
        ax.text(x, 9e6, name, fontsize=fs.FONT["small"], color=fs.INK2, ha="center", va="top")
    for x in (5, 30, 120):
        ax.axvline(x, color=fs.RULE, lw=fs.LW["thin"], zorder=0)
    ax.text(120*1.08, 1.25e3, r"$\Delta T_{min}$", fontsize=fs.FONT["small"], ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1200)
    ax.set_ylim(1e3, 1e7)
    ax.grid(False)
    ax.set_xlabel(r"excess temperature $\Delta T_e = T_s - T_{sat}$, K", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"heat flux $q''_s$, W/m$^2$", fontsize=fs.FONT["small"])


@figure("heat_transfer", 7.4, 5.4)
def film_condensation(ax):
    """Film condensation on a vertical plate: the condensate film thickens as it runs down"""
    x, y0, L, t = 1.7, 0.9, 3.7, 0.3
    solid(ax, x - t, y0, t, L)
    s = np.linspace(0, 1, 80)       # delta/delta(L): even steps in it keep the steep start smooth
    ys, delta = y0 + L*(1 - s**4), 0.95*s
    poly(ax, [(x, y0 + L)] + list(zip(x + delta, ys)) + [(x, y0)], fc=LIQUID, ec="none", z=1)
    ax.plot(x + delta, ys, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    sym(ax, (x - t/2, y0 + L + 0.32), "T_s")
    sym(ax, (4.6, y0 + L - 0.5), r"T_{sat}", ha="left")
    note(ax, (4.6, y0 + L - 1.0), "vapor", ha="left")
    dim(ax, (x, y0 + 0.9), (x + 0.95*((L - 0.9)/L)**0.25, y0 + 0.9), 0, r"\delta(x)", label_pad=0.3)
    dim(ax, (x - t, y0), (x - t, y0 + L), 0.6, "L")
    vector(ax, (x + 0.35, y0 + 0.45), (x + 0.35, y0 - 0.5), color=fs.ROLE["flow"])
    sym(ax, (x + 0.6, y0 - 0.35), r"\dot{m}", ha="left", size="small")
    vector(ax, (5.6, 2.6), (5.6, 1.5))
    sym(ax, (5.85, 2.05), "g", ha="left", size="small")
    vector(ax, (x + 1.6, y0 + L - 0.2), (x + 1.6, y0 + L - 1.2), lw=fs.LW["thin"])
    sym(ax, (x + 1.85, y0 + L - 0.7), "x", ha="left", size="small")
    for yy in (2.3, 3.3):
        heat(ax, (x + 0.05, yy), (x - t - 0.05, yy), width=0.1)
    note(ax, (4.9, 0.6), "plate of width $b$")


@figure("heat_transfer", 11.4, 4.8)
def condensation_tubes(ax):
    """Film condensation on a horizontal tube, on a tier of tubes, and on a tube with fins"""
    def tube(c, r=0.5, film=0.12):
        ax.add_patch(Ellipse((c[0], c[1] - film*0.9), 2*(r + film), 2*(r + 1.6*film), facecolor=LIQUID, edgecolor=fs.INK2,
                             lw=fs.LW["thin"], zorder=2))
        disk(ax, c, r, fc=SOLID)
    # one tube
    tube((1.5, 2.9))
    poly(ax, [(1.42, 2.2), (1.58, 2.2), (1.53, 1.5), (1.47, 1.5)], fc=LIQUID, ec="none", z=1)
    dim(ax, (1.0, 2.9), (2.0, 2.9), 1.0, "D")
    sym(ax, (2.45, 3.3), r"T_{sat}", ha="left", size="small")
    sym(ax, (1.5, 2.9), "T_s", size="small")
    note(ax, (1.5, 0.5), "one tube\n(or a sphere)")
    # a tier
    for k in range(3):
        tube((5.0, 3.75 - 1.25*k), r=0.42)
        if k < 2:
            poly(ax, [(4.93, 3.15 - 1.25*k), (5.07, 3.15 - 1.25*k), (5.03, 2.68 - 1.25*k), (4.97, 2.68 - 1.25*k)], fc=LIQUID, ec="none", z=1)
    sym(ax, (5.9, 3.75), "1", ha="left", size="small")
    sym(ax, (5.9, 2.5), "2", ha="left", size="small")
    sym(ax, (5.9, 1.25), "N", ha="left", size="small")
    note(ax, (5.0, 0.3), "a tier of $N$ tubes")
    # a finned tube, cut along its axis
    x0, yc, r1, r2, t, S = 7.6, 2.3, 0.55, 1.15, 0.22, 0.4
    solid(ax, x0, yc - r1, 2.9, 2*r1)
    for k in range(5):
        x = x0 + 0.1 + k*(t + S)
        solid(ax, x, yc + r1, t, r2 - r1)
        solid(ax, x, yc - r2, t, r2 - r1)
    dash(ax, (x0 - 0.3, yc), (x0 + 3.6, yc), z=5)
    dim(ax, (x0 + 0.1, yc + r2), (x0 + 0.1 + t, yc + r2), 0.3, "t")
    dim(ax, (x0 + 0.1 + t, yc + r2), (x0 + 0.1 + t + S, yc + r2), 0.75, "S")
    dim(ax, (x0 + 2.9, yc), (x0 + 2.9, yc + r1), -0.4, "r_1")
    dim(ax, (x0 + 2.9, yc), (x0 + 2.9, yc - r2), 0.4, "r_2")
    note(ax, (x0 + 1.45, 0.3), "fins hold condensate between them")


@figure("heat_transfer fluids", 10.6, 5.4)
def film_boiling_plate(ax):
    """Film boiling above a horizontal plate: bubbles of diameter D_b leave the vapor film a wavelength apart"""
    x0, x1, y0, t, film, lam, r = 1.0, 9.0, 1.3, 0.4, 0.36, 3.2, 0.72
    box(ax, x0, y0, x1 - x0, 3.5, fc=LIQUID)
    solid(ax, x0, y0 - t, x1 - x0, t)
    centers = (x0 + 0.8, x0 + 0.8 + lam, x0 + 0.8 + 2*lam)
    # the film's surface: thin between the bubbles, drawn up into a dome at each of them
    x = np.linspace(x0, x1, 500)
    rise = sum(np.exp(-((x - c)/0.42)**2) for c in centers)
    y = y0 + film + 0.85*rise
    poly(ax, [(x0, y0)] + list(zip(x, y)) + [(x1, y0)], fc="white", z=1.5)
    ax.plot(x, y, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    yb = y0 + 2.35
    for c in centers:
        disk(ax, (c, yb), r, fc="white", ec=fs.INK2, lw=fs.LW["thin"])
        vector(ax, (c, yb + r + 0.08), (c, yb + r + 0.62), color=fs.ROLE["flow"])
    dim(ax, (centers[1] - r, yb), (centers[1] + r, yb), 0, "D_b", label_pad=0.24)
    dim(ax, (centers[1], y0 + film + 0.85), (centers[2], y0 + film + 0.85), 0, r"\lambda", label_pad=0.24)
    note(ax, ((centers[0] + centers[1])/2, yb + 0.55), "saturated\nliquid")
    sym(ax, ((centers[1] + centers[2])/2, yb + 0.55), r"T_{sat}", size="small")
    note(ax, ((centers[0] + centers[1])/2, y0 + film/2), "vapor film")
    sym(ax, ((x0 + x1)/2, y0 - t/2), "T_s", size="small")
    for xh in np.arange(x0 + 0.8, x1 - 0.2, 1.6):
        heat(ax, (xh, y0 - t - 0.62), (xh, y0 - t - 0.06), width=0.1)
    vector(ax, (9.75, 3.7), (9.75, 2.6))
    sym(ax, (9.98, 3.15), "g", ha="left", size="small")


@figure("heat_transfer", 11.2, 5.6)
def nucleation_cavity(ax):
    """A bubble of radius r_b growing from a cavity whose mouth has radius r_c, in a superheated layer of thickness delta on a heated wall"""
    x0, x1, y0, c, rb, th, delta = 0.7, 6.3, 2.0, 3.5, 0.95, math.radians(62), 1.95
    rc, yc = rb*math.sin(th), y0 + rb*math.cos(th)
    box(ax, x0, y0, x1 - x0, 3.1)
    poly(ax, [(x0, y0), (c - rc, y0), (c, y0 - 1.05), (c + rc, y0), (x1, y0), (x1, 0.75), (x0, 0.75)], fc=SOLID, z=2)
    a = np.linspace(-math.pi/2 + th, 3*math.pi/2 - th, 120)
    bubble = [(c + rb*math.cos(v), yc + rb*math.sin(v)) for v in a]
    poly(ax, [(c, y0 - 1.05), *bubble], fc="white", z=2.5)
    line(ax, *bubble, color=fs.INK2, lw=fs.LW["thin"])
    line(ax, (x0, y0), (c - rc, y0), (c, y0 - 1.05), (c + rc, y0), (x1, y0))
    # its two radii, and the angle that the liquid makes with the wall at its edge
    point(ax, (c, yc), r=0.045)
    b = math.radians(38)
    vector(ax, (c, yc), (c + rb*math.cos(b), yc + rb*math.sin(b)), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (c + 0.2, yc + 0.42), "r_b", size="small")
    dim(ax, (c, y0), (c + rc, y0), -1.25, "r_c", label_pad=0.22)
    edge = (c - rc, y0)
    thin(ax, edge, (edge[0] - 1.0*math.cos(th), y0 + 1.0*math.sin(th)))
    arc(ax, edge, 0.5, 180 - math.degrees(th), 180)
    sym(ax, (edge[0] - 0.66, y0 + 0.36), r"\theta", size="small")
    # the layer on the wall that is above the saturation temperature
    dash(ax, (x0, y0 + delta), (10.4, y0 + delta))
    dim(ax, (x0, y0), (x0, y0 + delta), 0.35, r"\delta", label_pad=0.24)
    note(ax, (1.55, y0 + delta + 0.6), "liquid")
    for xh in (1.5, 5.5):
        heat(ax, (xh, 0.05), (xh, 0.68), width=0.1)
    sym(ax, (5.95, 0.34), "q''", size="small")
    # the liquid's temperature: a straight line from the wall's to saturation at the layer's edge
    left, right = 7.3, 9.7
    vector(ax, (left, y0), (left, y0 + 3.2), color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, (left, y0), (10.5, y0), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (10.72, y0), "T", size="small")
    dash(ax, (left + 0.85, y0), (left + 0.85, y0 + delta))
    line(ax, (right, y0), (left + 0.85, y0 + delta), (left + 0.45, y0 + 3.0), color=fs.SERIES[1], lw=fs.LW["data"])
    sym(ax, (left + 0.78, y0 - 0.3), r"T_{sat}", ha="right", size="small")
    sym(ax, (right + 0.08, y0 - 0.3), "T_w", ha="left", size="small")
    dim(ax, (left + 0.85, y0), (right, y0), -0.72, r"\Delta T", label_pad=0.24)


@figure("heat_transfer", 13.4, 4.8)
def condensation_under_plate(ax):
    """Condensation under a cold plate: drops hang and fall from a level one, and ridges run down a tilted one"""
    # a level plate, with drops at every stage of their growth
    x0, x1, y0, t, film = 0.7, 5.9, 3.2, 0.36, 0.08
    solid(ax, x0, y0, x1 - x0, t)
    x = np.linspace(x0, x1, 500)
    drops = ((1.4, 0.3), (2.7, 0.85), (4.0, 0.5), (5.2, 0.16))
    y = y0 - film - sum(a*np.exp(-((x - c)/0.3)**2) for c, a in drops)
    poly(ax, [(x0, y0)] + list(zip(x, y)) + [(x1, y0)], fc=LIQUID, z=1.5)
    ax.plot(x, y, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    disk(ax, (4.0, 1.75), 0.24, fc=LIQUID, ec=fs.INK2, lw=fs.LW["thin"])
    vector(ax, (4.0, 1.42), (4.0, 0.85), color=fs.ROLE["flow"])
    sym(ax, ((x0 + x1)/2, y0 + t/2), "T_s", size="small")
    sym(ax, (1.5, 1.9), r"T_{sat}", size="small")
    note(ax, (1.5, 1.45), "vapor")
    note(ax, ((x0 + x1)/2, 0.35), "level: drops")
    # a tilted one, seen from the side: a ridge runs down it
    th, L, c, s = math.radians(14), 5.2, math.cos(math.radians(14)), math.sin(math.radians(14))
    a = (7.4, 3.75)
    def at(u, v):                                       # u down the slope, v away from the plate, below it
        return a[0] + u*c - v*s, a[1] - u*s - v*c
    poly(ax, [at(0, 0), at(L, 0), at(L, -t), at(0, -t)], fc=fs.MATERIALS["metal"]["fill"], ec=fs.INK, z=2)
    u = np.linspace(0, L, 200)
    v = 0.42*(1 - np.exp(-u/0.7)) + 0.05*np.sin(7*u)*(1 - np.exp(-u/0.7))
    poly(ax, [at(0, 0)] + [at(*p) for p in zip(u, v)] + [at(L, 0)], fc=LIQUID, z=1.5)
    ax.plot(*zip(*(at(*p) for p in zip(u, v))), color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    line(ax, at(L, 0), at(L, v[-1]), color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, at(2.2, 0.85), at(3.5, 0.85), color=fs.ROLE["flow"])
    sym(ax, at(L/2, -t/2), "T_s", size="small")
    sym(ax, (8.2, 2.0), r"T_{sat}", size="small")
    note(ax, (8.2, 1.55), "vapor")
    top = at(0, -t)
    dash(ax, top, (top[0] + 3.4, top[1]), z=1.2)
    arc(ax, top, 2.7, -14, 0)
    sym(ax, (top[0] + 2.98, top[1] - 0.32), r"\theta", size="small")
    note(ax, (a[0] + L*c/2, 0.35), "tilted: ridges")
    vector(ax, (6.65, 2.6), (6.65, 1.5))
    sym(ax, (6.45, 2.05), "g", ha="right", size="small")


@figure("heat_transfer", 8.6, 4.6)
def in_tube_condensation(ax):
    """Condensation inside a horizontal tube: an annular film at a high mass flux, a pool along the bottom at a low one"""
    for c, name in (((2.2, 2.3), "annular"), ((6.2, 2.3), "stratified")):
        disk(ax, c, 1.35, fc=fs.MATERIALS["metal"]["fill"])
        disk(ax, c, 1.2, fc=LIQUID, ec=fs.INK2, lw=fs.LW["thin"])
        note(ax, (c[0], 0.4), name)
    disk(ax, (2.2, 2.3), 0.95, fc="white", ec=fs.INK2, lw=fs.LW["thin"])
    # stratified: the vapor's outline is the thin film's surface above and the pool's below
    c = (6.2, 2.3)
    t = np.radians(np.linspace(-37, 217, 120))
    poly(ax, list(zip(c[0] + 1.12*np.cos(t), c[1] + 1.12*np.sin(t))), fc="white", ec=fs.INK2, lw=fs.LW["thin"], z=3)
    note(ax, (2.2, 2.3), "vapor")
    note(ax, (6.2, 2.6), "vapor")
    dim(ax, (1.0, 2.3), (3.4, 2.3), 1.6, "D")
    note(ax, (4.2, 2.3), "falling\nmass flux")
    flow(ax, (3.8, 1.5), (4.6, 1.5))


def _u_tube(ax, x0, x1, y0, y1, d, fc):
    """A tube of width d that runs from x0 to x1 at height y0, turns
    around in a half circle, and comes back at height y1"""
    a, mid = np.radians(np.linspace(-90, 90, 60)), (y0 + y1)/2
    outer, inner = (y1 - y0 + d)/2, (y1 - y0 - d)/2
    bend = [[(x1 + r*math.cos(s), mid + r*math.sin(s)) for s in a] for r in (outer, inner)]
    poly(ax, [(x0, y0 - d/2)] + bend[0] + [(x0, y1 + d/2), (x0, y1 - d/2)] + bend[1][::-1] + [(x0, y0 + d/2)],
         fc=fc, ec=fs.INK, z=2)


@figure("heat_transfer", 10.8, 5.4)
def heat_exchangers(ax):
    """Flow arrangements of heat exchangers: parallel flow, counterflow, cross-flow, and a shell with two tube passes"""
    hot, cold = fs.FLUID["hot"], fs.FLUID["cold"]
    red, blue = fs.ROLE["heat"], fs.ROLE["flow"]

    def stream(start, end, color):
        vector(ax, start, end, color=color, lw=fs.LW["flow"])

    for x0, counter, name in ((0.6, False, "parallel flow"), (5.9, True, "counterflow")):
        y, w = 4.4, 4.0
        box(ax, x0, y - 0.55, w, 1.1, fc=cold, ec=fs.INK, z=1)
        box(ax, x0 - 0.3, y - 0.22, w + 0.6, 0.44, fc=hot, ec=fs.INK, z=2)
        stream((x0 + 0.5, y), (x0 + w - 0.5, y), red)
        a, b = (x0 + 0.5, y + 0.39), (x0 + w - 0.5, y + 0.39)
        stream(*((b, a) if counter else (a, b)), blue)
        note(ax, (x0 + w/2, y - 0.95), name)
    # cross-flow
    x0, y0, w, h = 1.0, 0.75, 2.6, 1.5
    box(ax, x0, y0, w, h, fc="white", ec=fs.INK, z=1)
    for k in range(5):
        thin(ax, (x0 + 0.3 + 0.5*k, y0), (x0 + 0.3 + 0.5*k, y0 + h))
    for k in range(3):
        stream((x0 - 0.75, y0 + 0.3 + 0.45*k), (x0 - 0.05, y0 + 0.3 + 0.45*k), red)
    for k in range(3):
        stream((x0 + 0.55 + 0.75*k, y0 - 0.65), (x0 + 0.55 + 0.75*k, y0 - 0.05), blue)
    note(ax, (x0 + w/2, y0 + h + 0.35), "cross-flow")
    # shell and tube: one shell pass, two tube passes
    x0, y0, w, h = 6.3, 0.75, 3.6, 1.5
    box(ax, x0, y0, w, h, fc=cold, ec=fs.INK, z=1)
    _u_tube(ax, x0 - 0.35, x0 + w - 0.7, y0 + 0.45, y0 + 1.05, 0.24, hot)
    stream((x0 - 1.0, y0 + 1.05), (x0 - 0.4, y0 + 1.05), red)
    stream((x0 - 0.4, y0 + 0.45), (x0 - 1.0, y0 + 0.45), red)
    stream((x0 + 0.5, y0 + h + 0.65), (x0 + 0.5, y0 + h + 0.05), blue)
    stream((x0 + w - 0.4, y0 - 0.05), (x0 + w - 0.4, y0 - 0.65), blue)
    note(ax, (x0 + 1.35, y0 - 0.4), "one shell pass, two tube passes")


@figure("heat_transfer", 11.6, 6.6)
def shell_types(ax):
    """Shells of a shell-and-tube heat exchanger, with the path of the shell fluid: one pass (TEMA E), split flow (G), double split flow (H) and divided flow (J)"""
    blue = fs.ROLE["flow"]
    w, h = 4.4, 1.3

    def stream(start, end):
        vector(ax, start, end, color=blue, lw=fs.LW["flow"])

    def shell(x0, y0, inlets, outlets, name):
        box(ax, x0, y0, w, h, fc=fs.FLUID["cold"], ec=fs.INK, z=1)
        for x in inlets:
            stream((x0 + x, y0 + h + 0.6), (x0 + x, y0 + h + 0.04))
        for x in outlets:
            stream((x0 + x, y0 - 0.04), (x0 + x, y0 - 0.6))
        note(ax, (x0 + w/2, y0 - 0.85), name)

    def split(x0, y0, a, b):
        """A long baffle from a to b and the fluid's path around it: out
        above it from the middle, back below it"""
        m, up, low = (a + b)/2, y0 + 0.75*h, y0 + 0.25*h
        line(ax, (x0 + a + 0.3, y0 + h/2), (x0 + b - 0.3, y0 + h/2))
        for end, sign in ((a, -1), (b, 1)):
            stream((x0 + m + 0.15*sign, up), (x0 + end - 0.05*sign, up))
            stream((x0 + end - 0.05*sign, low), (x0 + m + 0.15*sign, low))
            ax.add_patch(Arc((x0 + end - 0.05*sign, y0 + h/2), 0.3, h/2, theta1=-90 if sign > 0 else 90,
                             theta2=90 if sign > 0 else 270, color=blue, lw=fs.LW["flow"], zorder=5))

    top, bottom, left, right = 4.45, 1.05, 0.9, 6.3
    shell(left, top, [0.5], [w - 0.5], "one pass (E)")
    stream((left + 0.7, top + h/2), (left + w - 0.7, top + h/2))

    shell(right, top, [w/2], [w/2], "split flow (G)")
    split(right, top, 0.25, w - 0.25)

    shell(left, bottom, [w/4, 3*w/4], [w/4, 3*w/4], "double split flow (H)")
    split(left, bottom, 0.2, w/2 - 0.14)
    split(left, bottom, w/2 + 0.14, w - 0.2)

    shell(right, bottom, [w/2], [0.45, w - 0.45], "divided flow (J)")
    for sign in (-1, 1):
        stream((right + w/2 + 0.2*sign, bottom + h/2), (right + w/2 + (w/2 - 0.5)*sign, bottom + h/2))


@figure("heat_transfer", 12.6, 4.0)
def cross_flow_mixing(ax):
    """Cross flow with neither fluid mixed (tubes with fins), with the fluid outside the tubes mixed (bare tubes), and with both mixed"""
    hot, red, blue = fs.FLUID["hot"], fs.ROLE["heat"], fs.ROLE["flow"]
    w, h, y0 = 2.5, 1.9, 1.5

    def stream(start, end, color):
        vector(ax, start, end, color=color, lw=fs.LW["flow"])

    for x0, tubes, fins, name in ((1.3, True, True, "neither mixed"), (5.5, True, False, "one mixed"),
                                  (9.7, False, False, "both mixed")):
        box(ax, x0, y0, w, h, fc="white", ec=fs.INK, z=1)
        if fins:
            for x in np.arange(x0 + 0.25, x0 + w - 0.1, 0.25):
                thin(ax, (x, y0), (x, y0 + h), z=1.5)
        for k in range(3):
            y = y0 + 0.35 + 0.6*k
            if tubes:
                box(ax, x0 - 0.3, y - 0.12, w + 0.6, 0.24, fc=hot, ec=fs.INK, z=2)
            stream((x0 - 1.0, y), (x0 - (0.35 if tubes else 0.05), y), red)
            stream((x0 + 0.5 + 0.75*k, y0 - 0.7), (x0 + 0.5 + 0.75*k, y0 - 0.05), blue)
        note(ax, (x0 + w/2, y0 + h + 0.35), name)


@figure("heat_transfer", 9.4, 6.2)
def shells_in_series(ax):
    """Two shells in series, each with two tube passes: the tube fluid goes through one shell and then the other, and the shell fluid the other way"""
    cold, hot, red, blue = fs.FLUID["cold"], fs.FLUID["hot"], fs.ROLE["heat"], fs.ROLE["flow"]
    x0, w, h, upper, lower = 3.0, 3.8, 1.4, 3.7, 1.0

    def stream(start, end, color):
        vector(ax, start, end, color=color, lw=fs.LW["flow"])

    for y0 in (upper, lower):
        box(ax, x0, y0, w, h, fc=cold, ec=fs.INK, z=1)
        _u_tube(ax, x0 - 0.35, x0 + w - 0.7, y0 + 0.4, y0 + 1.0, 0.24, hot)
    # the tube fluid: through the upper shell, then the lower
    stream((x0 - 1.5, upper + 1.0), (x0 - 0.4, upper + 1.0), red)
    line(ax, (x0 - 0.4, upper + 0.4), (x0 - 1.0, upper + 0.4), (x0 - 1.0, lower + 1.0), color=red, lw=fs.LW["flow"], z=6)
    stream((x0 - 1.0, lower + 1.0), (x0 - 0.4, lower + 1.0), red)
    stream((x0 - 0.4, lower + 0.4), (x0 - 1.5, lower + 0.4), red)
    note(ax, (x0 - 1.6, upper + 1.0), "tube fluid", ha="right")
    # the shell fluid: through the lower shell, then the upper
    stream((x0 + w - 0.6, lower - 0.7), (x0 + w - 0.6, lower - 0.05), blue)
    stream((x0 + 0.6, lower + h + 0.05), (x0 + 0.6, upper - 0.05), blue)
    stream((x0 + w - 0.6, upper + h + 0.05), (x0 + w - 0.6, upper + h + 0.7), blue)
    note(ax, (x0 + w - 0.35, lower - 0.4), "shell fluid", ha="left")


@figure("heat_transfer", 9.0, 4.6)
def two_fluid_exchanger(ax):
    """A heat exchanger's two fluids, with the inlet and outlet temperatures and the heat capacity rate of each"""
    red, blue = fs.ROLE["heat"], fs.ROLE["flow"]
    x0, y0, w, h = 3.0, 1.4, 3.0, 1.8
    box(ax, x0, y0, w, h, fc="white", ec=fs.INK, z=1)
    sym(ax, (x0 + w/2, y0 + h/2), "U A")
    vector(ax, (x0 - 1.5, y0 + h/2), (x0 - 0.05, y0 + h/2), color=red, lw=fs.LW["flow"])
    vector(ax, (x0 + w + 0.05, y0 + h/2), (x0 + w + 1.5, y0 + h/2), color=red, lw=fs.LW["flow"])
    sym(ax, (x0 - 1.6, y0 + h/2 + 0.4), r"T_{1,i},\ C_1", ha="right", size="small")
    sym(ax, (x0 + w + 1.6, y0 + h/2 + 0.4), "T_{1,o}", ha="left", size="small")
    note(ax, (x0 - 1.6, y0 + h/2 - 0.05), "fluid 1", ha="right")
    vector(ax, (x0 + w/2, y0 - 1.1), (x0 + w/2, y0 - 0.05), color=blue, lw=fs.LW["flow"])
    vector(ax, (x0 + w/2, y0 + h + 0.05), (x0 + w/2, y0 + h + 1.1), color=blue, lw=fs.LW["flow"])
    sym(ax, (x0 + w/2 + 0.25, y0 - 0.75), r"T_{2,i},\ C_2", ha="left", size="small")
    sym(ax, (x0 + w/2 + 0.25, y0 + h + 0.75), "T_{2,o}", ha="left", size="small")
    note(ax, (x0 + w/2 - 0.25, y0 - 0.75), "fluid 2", ha="right")


@plot("heat_transfer", 4.2, 2.8)
def single_stream_exchanger(ax):
    """The temperatures along a heat exchanger in which one fluid stays at one temperature, as it does while it condenses or boils"""
    x = np.linspace(0, 1, 60)
    other = 1.0 - 0.72*np.exp(-2.6*x)
    ax.plot(x, np.full_like(x, 1.0), color=fs.ROLE["heat"], lw=fs.LW["data"])
    ax.plot(x, other, color=fs.ROLE["flow"], lw=fs.LW["data"])
    ax.text(0.5, 1.04, "one fluid at one temperature", fontsize=fs.FONT["small"], color=fs.INK2, ha="center", va="bottom")
    ax.text(0.03, other[0] - 0.05, r"$T_i$", fontsize=fs.FONT["small"], va="top")
    ax.text(0.97, other[-1] - 0.05, r"$T_o$", fontsize=fs.FONT["small"], va="top", ha="right")
    ax.text(0.45, 0.6, "the other fluid", fontsize=fs.FONT["small"], color=fs.INK2, ha="left", va="top")
    _bare(ax, "position along the exchanger", "temperature")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0, 1.25)


@figure("heat_transfer", 10.0, 4.6)
def conducting_wall(ax):
    """A counterflow heat exchanger whose wall conducts heat along its length, from its hot end to its cold end"""
    red, blue = fs.ROLE["heat"], fs.ROLE["flow"]
    x0, w, y = 2.0, 6.0, 2.3
    box(ax, x0, y + 0.3, w, 0.8, fc=fs.FLUID["hot"])
    box(ax, x0, y - 1.1, w, 0.8, fc=fs.FLUID["cold"])
    solid(ax, x0, y - 0.3, w, 0.6)
    line(ax, (x0, y + 1.1), (x0 + w, y + 1.1))
    line(ax, (x0, y - 1.1), (x0 + w, y - 1.1))
    vector(ax, (x0 - 1.3, y + 0.7), (x0 + 1.2, y + 0.7), color=red, lw=fs.LW["flow"])
    vector(ax, (x0 + w + 1.3, y - 0.7), (x0 + w - 1.2, y - 0.7), color=blue, lw=fs.LW["flow"])
    note(ax, (x0 - 1.4, y + 1.05), "hot fluid in", ha="left")
    note(ax, (x0 + w + 1.4, y - 1.05), "cold fluid in", ha="right")
    heat(ax, (x0 + 1.8, y), (x0 + w - 1.8, y), width=0.1)
    sym(ax, (x0 + w + 0.2, y), r"k,\ A_w", ha="left", size="small")
    note(ax, (x0 + w/2, y + 1.45), "heat conducted along the wall")
    thin(ax, (x0 + w/2, y + 1.25), (x0 + w/2, y + 0.12), z=6)
    dim(ax, (x0, y - 1.1), (x0 + w, y - 1.1), -0.5, "L")


@figure("heat_transfer fluids", 9.4, 4.4)
def screen_matrix(ax):
    """A matrix of woven wire screens: one screen from the front, and the stack from the side with the gas passing through it"""
    # one screen, from the front
    x0, y0, side, d = 0.8, 0.9, 2.8, 0.14
    for k in range(6):
        at = 0.25 + 0.46*k
        box(ax, x0 + at - d/2, y0, d, side, fc=SOLID, ec=fs.INK2, z=2)
        box(ax, x0, y0 + at - d/2, side, d, fc=SOLID, ec=fs.INK2, z=3)
    dim(ax, (x0 + 0.25 - d/2, y0 + side), (x0 + 0.25 + d/2, y0 + side), 0.3, "d_w")
    note(ax, (x0 + side/2, 0.4), "a screen, from the front")
    # the stack, from the side: the wires cut across
    x1, r = 5.2, 0.09
    box(ax, x1, y0, 2.4, side, fc=fs.FLUID["neutral"])
    line(ax, (x1 - 0.9, y0), (x1 + 3.3, y0))
    line(ax, (x1 - 0.9, y0 + side), (x1 + 3.3, y0 + side))
    for j, x in enumerate(np.arange(x1 + 0.2, x1 + 2.3, 0.3)):
        for y in np.arange(y0 + 0.2 + (0.2 if j % 2 else 0), y0 + side - 0.05, 0.4):
            disk(ax, (x, y), r, fc=SOLID, lw=fs.LW["thin"], z=3)
    for y in (y0 + 0.7, y0 + 1.4, y0 + 2.1):
        flow(ax, (x1 - 0.85, y), (x1 - 0.1, y))
    sym(ax, (x1 + 2.9, y0 + side/2), r"\phi,\ d_h", size="small")
    note(ax, (x1 + 1.2, 0.4), "screens stacked, from the side")


@figure("heat_transfer", 9.6, 4.6)
def fouled_tube(ax):
    """A tube when clean and after a time in service, with deposits on its inner and outer surfaces"""
    deposit = "#cfc6b0"
    metal = fs.MATERIALS["metal"]["fill"]
    y, r_o, r_i, t = 2.5, 1.25, 1.0, 0.17
    # clean
    disk(ax, (2.3, y), r_o, fc=metal)
    disk(ax, (2.3, y), r_i, fc=fs.FLUID["neutral"])
    note(ax, (2.3, 0.55), "clean")
    sym(ax, (2.3, y), "U_c")
    # in service
    x = 6.6
    disk(ax, (x, y), r_o + t, fc=deposit, ec=fs.INK2, lw=fs.LW["thin"])
    disk(ax, (x, y), r_o, fc=metal)
    disk(ax, (x, y), r_i, fc=deposit)
    disk(ax, (x, y), r_i - t, fc=fs.FLUID["neutral"], ec=fs.INK2, lw=fs.LW["thin"])
    note(ax, (x, 0.55), "in service")
    sym(ax, (x, y), "U_f")
    for angle, radius, label in ((35, r_o + t/2, "R''_{f,o}"), (-30, r_i - t/2, "R''_{f,i}")):
        a = math.radians(angle)
        at = (x + radius*math.cos(a), y + radius*math.sin(a))
        end = (x + 2.0, y + (1.0 if angle > 0 else -1.0))
        thin(ax, at, end, z=6)
        point(ax, at, r=0.04)
        sym(ax, (end[0] + 0.1, end[1]), label, ha="left", size="small")
    vector(ax, (3.85, y), (4.85, y), color=fs.INK2, lw=fs.LW["thin"])


@plot("heat_transfer", 4.2, 2.8)
def fouling_cleanliness(ax):
    """The cleanliness factor and the extra area that fouling calls for, against the clean coefficient times the fouling resistance"""
    x = np.linspace(0, 1.5, 80)
    plain = fs.ROLE["flow"]
    ax.plot(x, 1/(1 + x), color=plain, lw=fs.LW["data"])
    ax.plot(x, x, color=fs.INK, lw=fs.LW["data"], ls="--")
    ax.text(1.02, 0.36, r"cleanliness factor, $U_f/U_c$", fontsize=fs.FONT["small"], color=plain, ha="center", va="top")
    ax.text(0.86, 1.02, r"extra area, $A_f/A_c - 1$", fontsize=fs.FONT["small"], color=fs.INK, ha="right", va="bottom")
    ax.set_xlabel(r"$U_c R''_f$", fontsize=fs.FONT["small"])
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 1.5)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.grid(True, color="#e6e6e6", lw=fs.LW["grid"], zorder=0)


@plot("heat_transfer", 4.2, 2.8)
def coefficient_flow_factor(ax):
    """A convection coefficient over its design value against the flow rate over its design value, for three exponents"""
    x = np.linspace(0.25, 2.0, 80)
    for n, label, ls, at in ((0.8, "$n = 0.8$", "-", 1.02), (0.6, "0.6", "--", 0.0), (1/3, "1/3", ":", -0.02)):
        ax.plot(x, x**n, color=fs.ROLE["flow"], lw=fs.LW["data"], ls=ls)
        ax.text(2.03, 2.0**n, label, fontsize=fs.FONT["small"], color=fs.INK, ha="left", va="center")
    ax.plot([1], [1], marker="o", ms=5, mfc="white", mec=fs.INK, mew=fs.LW["thin"], zorder=5)
    ax.text(1.04, 0.93, "design", fontsize=fs.FONT["small"], color=fs.INK, ha="left", va="top")
    ax.set_xlabel(r"$\dot{m}/\dot{m}_d$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"$h/h_d$", fontsize=fs.FONT["small"])
    ax.set_xlim(0.25, 2.4)
    ax.set_ylim(0.25, 1.8)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0])
    ax.set_yticks([0.5, 1.0, 1.5])
    ax.grid(True, color="#e6e6e6", lw=fs.LW["grid"], zorder=0)


@plot("heat_transfer", 4.2, 2.8)
def off_design_conductance(ax):
    """The overall conductance over its design value against one stream's flow rate over its design value, for four shares of the design resistance on that stream's side, with an exponent of 0.8"""
    x = np.linspace(0.25, 2.0, 80)
    for s, label, ls in ((1.0, "$s = 1$", "-"), (0.8, "0.8", "--"), (0.5, "0.5", "-."), (0.2, "0.2", ":")):
        ax.plot(x, 1/(s*x**-0.8 + 1 - s), color=fs.ROLE["flow"], lw=fs.LW["data"], ls=ls)
        ax.text(2.03, 1/(s*2.0**-0.8 + 1 - s), label, fontsize=fs.FONT["small"], color=fs.INK, ha="left", va="center")
    ax.plot([1], [1], marker="o", ms=5, mfc="white", mec=fs.INK, mew=fs.LW["thin"], zorder=5)
    ax.text(1.04, 0.93, "design", fontsize=fs.FONT["small"], color=fs.INK, ha="left", va="top")
    ax.set_xlabel(r"$\dot{m}/\dot{m}_d$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"$UA/UA_d$", fontsize=fs.FONT["small"])
    ax.set_xlim(0.25, 2.4)
    ax.set_ylim(0.25, 1.8)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0])
    ax.set_yticks([0.5, 1.0, 1.5])
    ax.grid(True, color="#e6e6e6", lw=fs.LW["grid"], zorder=0)


@figure("heat_transfer", 8.4, 4.8)
def semi_infinite_fluxes(ax):
    """A semi-infinite solid with a heat flux on its surface that swings back and forth, and one that starts with a temperature that rises steadily with depth and then gets a steady flux"""
    for k, name in enumerate(("periodic heat flux", "a gradient to start with")):
        x0, ys = 0.5 + 4.0*k, 2.9
        note(ax, (x0 + 1.6, 4.45), name, color=fs.INK)
        box(ax, x0, 0.4, 3.2, ys - 0.4, fc=MEDIUM)
        edge(ax, (x0, ys), (x0 + 3.2, ys))
        vector(ax, (x0 + 0.4, ys), (x0 + 0.4, ys - 1.2), lw=fs.LW["thin"])
        sym(ax, (x0 + 0.62, ys - 1.1), "x", size="small")
        for j in range(2):
            heat(ax, (x0 + 1.0 + 0.6*j, ys + 0.75), (x0 + 1.0 + 0.6*j, ys + 0.1), width=0.1)
        depth = np.linspace(0, ys - 0.55, 80)
        if k == 0:
            sym(ax, (x0 + 1.95, ys + 0.5), r"q''_a \sin \omega t", ha="left", size="small")
            # the temperature swing, which dies away with depth
            swing = 0.55*np.exp(-1.5*depth)*np.cos(5.2*depth)
            ax.plot(x0 + 2.2 + swing, ys - depth, color=fs.ROLE["heat"], lw=fs.LW["thin"], zorder=4)
            dash(ax, (x0 + 2.2, ys), (x0 + 2.2, 0.55), z=3)
            sym(ax, (x0 + 1.95, 0.75), "T_i", size="small", ha="right")
        else:
            sym(ax, (x0 + 1.95, ys + 0.5), "q''_o", ha="left", size="small")
            # the temperature it starts with, a straight line in depth
            ax.plot(x0 + 1.5 + 0.5*depth, ys - depth, color=fs.ROLE["heat"], lw=fs.LW["thin"], zorder=4)
            dash(ax, (x0 + 1.5, ys), (x0 + 1.5, 0.55), z=3)
            sym(ax, (x0 + 1.42, ys - 0.25), "T_{i,s}", size="small", ha="right")
            sym(ax, (x0 + 2.45, 1.35), "T_{i,s} + b\\,x", size="small", ha="left")


@plot("heat_transfer", 5.8, 2.7, panels=2)
def exchanger_temperatures(axes):
    """The two fluids' temperatures along a parallel-flow and a counterflow heat exchanger"""
    x = np.linspace(0, 1, 60)
    for ax, counter, name in zip(axes, (False, True), ("parallel flow", "counterflow")):
        hot = (0.62 + 0.43*np.exp(-2.2*x)) if not counter else (1.05 - 0.45*x**0.9)
        cold = (0.58 - 0.4*np.exp(-2.2*x)) if not counter else (0.7 - 0.5*x**0.9)
        ax.plot(x, hot, color=fs.ROLE["heat"], lw=fs.LW["data"])
        ax.plot(x, cold, color=fs.ROLE["flow"], lw=fs.LW["data"])
        ax.text(0.02, hot[0] + 0.03, r"$T_{h,i}$", fontsize=fs.FONT["small"], va="bottom")
        # in counterflow both lines fall to the right, so a label above the one's low end or below the other's
        # high end stands off by the fall over its own width
        fall = 0.07 if counter else 0
        ax.text(1.0 if counter else 0.98, hot[-1] + 0.03 + fall, r"$T_{h,o}$", fontsize=fs.FONT["small"], va="bottom", ha="right")
        i, o = (0, -1) if not counter else (-1, 0)
        ax.text(x[i] + (0.02 if i == 0 else -0.02), cold[i] - 0.04, r"$T_{c,i}$", fontsize=fs.FONT["small"], va="top",
                ha="left" if i == 0 else "right")
        ax.text(x[o] + (0.0 if o == 0 else -0.02), cold[o] - 0.04 - fall, r"$T_{c,o}$", fontsize=fs.FONT["small"], va="top",
                ha="left" if o == 0 else "right")
        for k, xx in ((1, 0.0), (2, 1.0)):
            ax.annotate("", (xx, hot[0 if xx == 0 else -1]), (xx, cold[0 if xx == 0 else -1]),
                        arrowprops=dict(arrowstyle="<->", color=fs.INK2, lw=fs.LW["thin"], shrinkA=0, shrinkB=0))
        ax.text(0.06, (hot[0] + cold[0])/2, r"$\Delta T_1$", fontsize=fs.FONT["small"], color=fs.INK2, va="center")
        ax.text(0.94, (hot[-1] + cold[-1])/2, r"$\Delta T_2$", fontsize=fs.FONT["small"], color=fs.INK2, va="center", ha="right")
        _bare(ax, "position along the exchanger", "temperature")
        ax.set_title(name, fontsize=fs.FONT["small"], color=fs.INK2)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(0, 1.2)


@figure("heat_transfer", 10.0, 5.2)
def overall_coefficient(ax):
    """The resistances in series between a hot and a cold fluid, across a wall with fouling on both sides"""
    y0, h = 2.6, 1.9
    box(ax, 1.0, y0, 2.6, h, fc=fs.FLUID["hot"])
    box(ax, 6.4, y0, 2.6, h, fc=fs.FLUID["cold"])
    box(ax, 3.6, y0, 0.5, h, fc="#cfc6b0", ec=fs.INK2, z=2)
    solid(ax, 4.1, y0, 1.8, h)
    box(ax, 5.9, y0, 0.5, h, fc="#cfc6b0", ec=fs.INK2, z=2)
    sym(ax, (2.3, y0 + h - 0.45), "T_h")
    sym(ax, (2.3, y0 + 0.45), r"h_h,\ A_h", size="small")
    sym(ax, (7.7, y0 + h - 0.45), "T_c")
    sym(ax, (7.7, y0 + 0.45), r"h_c,\ A_c", size="small")
    note(ax, (3.85, y0 + h + 0.3), "fouling")
    note(ax, (5.0, y0 + h + 0.3), "wall")
    note(ax, (6.15, y0 + h + 0.3), "fouling")
    xs, y = [1.4, 3.1, 4.4, 5.6, 6.9, 8.6], 1.6
    for a, b in zip(xs[:-1], xs[1:]):
        resistor(ax, a, b, y)
    for x, s in zip([(a + b)/2 for a, b in zip(xs[:-1], xs[1:])],
                    (r"\dfrac{1}{h_h A_h}", r"\dfrac{R''_{f,h}}{A_h}", "R_w", r"\dfrac{R''_{f,c}}{A_c}", r"\dfrac{1}{h_c A_c}")):
        sym(ax, (x, y - 0.8), s, size="small")
    sym(ax, (xs[0], y + 0.4), "T_h", size="small")
    sym(ax, (xs[-1], y + 0.4), "T_c", size="small")


@figure("heat_transfer fluids", 11.0, 4.8)
def tube_bank(ax):
    """A bank of tubes in cross flow, with the rows aligned and staggered, and the pitches between the tubes' centers"""
    r = 0.36
    for i in range(3):
        for j in range(3):
            disk(ax, (2.0 + 1.2*i, 1.3 + 1.2*j), r)
    for y in (1.9, 3.1):
        flow(ax, (0.2, y), (1.2, y))
    sym(ax, (0.2, 4.1), r"V,\ T_i", ha="left", size="small")
    dim(ax, (2.0, 3.7), (3.2, 3.7), 0.65, "S_L")
    dim(ax, (4.4, 1.3), (4.4, 2.5), -0.7, "S_T")
    dim(ax, (2.0 - r, 1.3), (2.0 + r, 1.3), -0.6, "D")
    note(ax, (3.2, 0.25), "aligned")
    x0, sl = 7.3, 1.04
    for i in range(3):
        for j in range(3 if i % 2 == 0 else 2):
            disk(ax, (x0 + sl*i, 1.3 + 1.2*j + (0.6 if i % 2 else 0)), r)
    for y in (1.9, 3.1):
        flow(ax, (5.7, y), (6.7, y))
    dim(ax, (x0, 3.7), (x0 + sl, 3.7), 0.65, "S_L")
    dim(ax, (x0 + 2*sl, 1.3), (x0 + 2*sl, 2.5), -0.7, "S_T")
    dim(ax, (x0 + sl, 1.9), (x0 + 2*sl, 1.3), 0, "S_D", label_pad=0.28)
    note(ax, (x0 + sl, 0.25), "staggered")


@figure("heat_transfer", 11.2, 5.0)
def jet_arrays(ax):
    """An array of round jets striking a plate, from the side, where the spent fluid leaves as a cross flow, and the nozzles' pattern from above"""
    x0, x1, yp, H, D = 1.1, 5.9, 1.0, 1.7, 0.3
    yn = yp + H
    holes = [1.8, 3.0, 4.2, 5.4]
    box(ax, x0, yp, x1 - x0, H, fc=fs.FLUID["neutral"], z=0)
    solid(ax, x0, yp - 0.25, x1 - x0, 0.25)
    edges = [x0] + [e for c in holes for e in (c - D/2, c + D/2)] + [x1]
    for a, b in zip(edges[::2], edges[1::2]):
        solid(ax, a, yn, b - a, 0.3)
    line(ax, (x0, yp), (x0, yn))
    for c in holes:
        flow(ax, (c, yn + 0.95), (c, yn - 0.6))
    flow(ax, (x1 - 0.5, yp + 0.45), (x1 + 0.6, yp + 0.45))
    sym(ax, (x1 + 0.35, yp + 0.85), "G_c", size="small")
    sym(ax, (holes[0] - 0.25, yn + 0.8), "G_j", ha="right", size="small")
    dim(ax, (x0, yp), (x0, yn), 0.45, "H")
    dim(ax, (holes[1], yn + 0.95), (holes[2], yn + 0.95), 0.35, "S_x")
    note(ax, (3.5, 0.3), "from the side")
    px, py, s = 7.6, 1.2, 0.95
    box(ax, px, py, 3*s, 3*s, fc="white", ec=fs.INK2, z=1)
    for i in range(3):
        for j in range(3):
            disk(ax, (px + (i + 0.5)*s, py + (j + 0.5)*s), 0.15, fc="white")
    dim(ax, (px + 0.5*s, py + 2.5*s), (px + 1.5*s, py + 2.5*s), 0.8, "S_x")
    dim(ax, (px + 2.5*s, py + 0.5*s), (px + 2.5*s, py + 1.5*s), -0.8, "S_y")
    dim(ax, (px + 0.5*s - 0.15, py + 0.5*s), (px + 0.5*s + 0.15, py + 0.5*s), -0.75, "D")
    flow(ax, (px + 0.75*s, py + 2.0*s), (px + 2.2*s, py + 2.0*s))
    note(ax, (px + 1.9*s, 0.3), "from above")


@figure("heat_transfer fluids", 10.4, 4.0)
def duct_sections(ax):
    """Ducts that are not round: the hydraulic diameter is four times the flow area over the wetted perimeter"""
    box(ax, 0.9, 1.1, 2.6, 1.3, fc=fs.FLUID["neutral"], ec=fs.INK, z=2)
    dim(ax, (0.9, 1.1), (3.5, 1.1), -0.4, "b")
    dim(ax, (3.5, 1.1), (3.5, 2.4), -0.4, "a")
    poly(ax, [(5.0, 1.1), (7.0, 1.1), (6.0, 2.83)], fc=fs.FLUID["neutral"], ec=fs.INK, z=2)
    sym(ax, (6.0, 1.6), "A_c", size="small")
    ax.add_patch(Ellipse((8.8, 1.75), 2.2, 1.3, facecolor=fs.FLUID["neutral"], edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    thin(ax, (9.35, 2.32), (9.75, 2.75))
    sym(ax, (9.85, 2.9), "P", size="small")
    sym(ax, (5.2, 3.45), r"D_h = 4A_c/P")
    note(ax, (2.2, 0.2), "rectangle")
    note(ax, (6.0, 0.2), "triangle")
    note(ax, (8.8, 0.2), "ellipse")


@figure("heat_transfer fluids", 8.6, 4.8)
def helical_coil(ax):
    """A tube wound into a helical coil: the tube's diameter D, the coil's diameter C between tube centers, and the secondary flow that the bend drives"""
    xc, C, pitch, n, y0, lw, tilt = 2.3, 2.6, 0.62, 5, 1.1, 9, 0.27
    # a helix seen from a little above: the turn's front half (sin > 0) hangs below its back half
    helix = lambda a: (xc + C/2*np.cos(a), y0 + pitch*a/(2*np.pi) - tilt*np.sin(a))
    end = xc + C/2 + 0.6     # both ends run straight out to the right

    def half_turn(a0, a1, z):
        """The tube from a0 to a1, in half turns: its outline, and its fill run on a little into the next
        half turn, so that no seam shows where the two meet"""
        for color, width, more in ((fs.INK, lw + 2.4, 0.01), (SOLID, lw, 0.2)):
            xs, ys = helix(np.linspace(max(a0 - more, 0.5), min(a1 + more, 2*n - 0.5), 600)*np.pi)
            if a0 == 0.5:
                xs, ys = [end, *xs], [ys[0], *ys]
            if a1 == 2*n - 0.5:
                xs, ys = [*xs, end], [*ys, ys[-1]]
            ax.plot(xs, ys, color=color, lw=width, solid_capstyle="butt", solid_joinstyle="round", zorder=z)

    for k in range(n):
        half_turn(2*k + 1, min(2*k + 2, 2*n - 0.5), 1)
    for k in range(n):
        half_turn(max(2*k, 0.5), 2*k + 1, 2)
    low, high = float(helix(0.5*np.pi)[1]), float(helix((2*n - 0.5)*np.pi)[1])
    r = lw/72/fs.UNIT/2
    for y in (low, high):
        line(ax, (end, y - r), (end, y + r))
    ax.plot([xc, xc], [low - 0.4, high + 0.45], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (8, 3, 2, 3)), zorder=4)
    dim(ax, (xc - C/2, low - r), (xc + C/2, low - r), -0.4, "C", label_pad=0.2)
    flow(ax, (end + 1.05, low), (end + 0.12, low))
    flow(ax, (end + 0.12, high), (end + 1.05, high))
    c = (6.9, 2.5)
    disk(ax, c, 0.75, fc=fs.FLUID["neutral"])
    swirl(ax, (c[0], c[1] + 0.34), 0.42, 0.22, clockwise=True, a0=200, a1=520)
    swirl(ax, (c[0], c[1] - 0.34), 0.42, 0.22, clockwise=False, a0=200, a1=520)
    dim(ax, (c[0] - 0.75, c[1]), (c[0] + 0.75, c[1]), 1.1, "D")
    note(ax, (c[0], 1.2), "across the tube:\ntwo vortices")


@figure("heat_transfer", 9.4, 4.2)
def slip_flow(ax):
    """A gas at a wall when its mean free path is not small beside the passage: the velocity slips and the temperature jumps"""
    for x0, name, what, jump in ((0.9, "velocity slip", "u(y)", "u_s"), (5.5, "temperature jump", "T(y)", r"T_g - T_s")):
        ground(ax, x0, x0 + 3.3, 1.2)
        thin(ax, (x0 + 0.5, 1.2), (x0 + 0.5, 3.8))
        ys = np.linspace(1.2, 3.7, 30)
        xs = x0 + 1.3 + 1.6*(1 - (1 - (ys - 1.2)/2.5)**2)
        ax.plot(xs, ys, color=fs.SERIES[0], lw=fs.LW["data"], zorder=4)
        for y in (1.7, 2.3, 2.9, 3.5):
            vector(ax, (x0 + 0.5, y), (float(np.interp(y, ys, xs)), y), color=fs.INK2, lw=fs.LW["thin"])
        dim(ax, (x0 + 0.5, 1.2), (x0 + 1.3, 1.2), -0.3, jump, label_pad=0.34)
        sym(ax, (x0 + 2.95, 3.9), what, size="small")
        note(ax, (x0 + 1.9, 0.2), name)
    sym(ax, (4.7, 2.5), r"\lambda_{mfp}", size="small")
    note(ax, (4.7, 2.05), "sets both")


@figure("heat_transfer", 9.8, 5.0)
def fin_array(ax):
    """An array of fins on a base: the area of the fins, the exposed base between them, and the contact at each fin's root"""
    x0, w, yb, tb, N, t, Lf = 1.0, 6.5, 1.1, 0.6, 5, 0.36, 2.3
    gap = (w - N*t)/N
    solid(ax, x0, yb, w, tb)
    xs = [x0 + gap/2 + k*(t + gap) for k in range(N)]
    for x in xs:
        solid(ax, x, yb + tb, t, Lf)
        line(ax, (x, yb + tb), (x + t, yb + tb), color=fs.ROLE["heat"], lw=2.2, z=5)
    sym(ax, (x0 + 0.35, yb + tb/2), "T_b", size="small")
    sym(ax, (x0 + w + 0.4, yb + tb + 1.5), r"T_\infty,\ h", ha="left")
    sym(ax, (xs[1] + t/2, yb + tb + Lf + 0.3), "A_f", size="small")
    thin(ax, (xs[2] + t + gap/2, yb + tb + 0.03), (xs[2] + t + gap/2, yb + tb + 0.6))
    sym(ax, (xs[2] + t + gap/2, yb + tb + 0.8), "A_b", size="small")
    thin(ax, (xs[4] + t/2, yb + tb), (x0 + w + 0.5, yb + tb - 0.1))
    sym(ax, (x0 + w + 0.6, yb + tb - 0.12), "R''_{t,c}", ha="left", size="small")
    note(ax, (x0 + w/2, 0.45), r"$N$ fins: $A_t = N A_f + A_b$")


@figure("heat_transfer", 8.8, 4.4)
def lumped_body(ax):
    """A body small or conductive enough to be at one temperature, exchanging heat with a fluid and with its surroundings"""
    c = (3.0, 2.4)
    ax.add_patch(Ellipse(c, 2.9, 2.1, facecolor=SOLID, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    sym(ax, (c[0], c[1] + 0.2), "T(t)")
    sym(ax, (c[0], c[1] - 0.4), r"\rho,\ V,\ c_p", size="small")
    sym(ax, (c[0] - 1.2, c[1] + 1.05), "A_s", ha="right", size="small")
    heat(ax, (c[0] + 1.5, c[1]), (c[0] + 2.5, c[1]))
    sym(ax, (c[0] + 2.7, c[1]), r"h,\ T_\infty", ha="left")
    wave(ax, (c[0] + 0.95, c[1] + 0.85), (c[0] + 2.1, c[1] + 1.55))
    sym(ax, (c[0] + 2.3, c[1] + 1.6), r"\varepsilon,\ T_{sur}", ha="left", size="small")
    for y in (1.6, 2.4, 3.2):
        flow(ax, (0.2, y), (1.1, y))
    note(ax, (4.4, 0.5), r"one temperature when $Bi = hL_c/k < 0.1$")


@plot("heat_transfer", 4.0, 2.7)
def lumped_response(ax):
    """The temperature of a lumped body after the fluid's temperature steps: an exponential approach, 63 percent of the way in one time constant"""
    t = np.linspace(0, 4.2, 100)
    ax.plot(t, np.exp(-t), color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot([1, 1, 0], [0, math.exp(-1), math.exp(-1)], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    ax.set_xticks([0, 1, 2, 3, 4], ["0", r"$\tau_t$", r"$2\tau_t$", r"$3\tau_t$", r"$4\tau_t$"])
    ax.set_yticks([0, math.exp(-1), 1], ["0", "0.368", "1"])
    ax.set_xlim(0, 4.2)
    ax.set_ylim(0, 1.05)
    ax.grid(False)
    ax.set_xlabel("time $t$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"$(T - T_\infty)/(T_i - T_\infty)$", fontsize=fs.FONT["small"])


@figure("heat_transfer", 9.0, 4.4)
def two_solids_contact(ax):
    """Two solids at different temperatures brought into contact: the interface takes one temperature at once and keeps it"""
    from scipy.special import erf
    y0, h, xi = 1.0, 2.8, 4.5
    box(ax, 0.7, y0, 3.8, h, fc=fs.FLUID["hot"], ec=fs.INK, z=1)
    box(ax, xi, y0, 3.8, h, fc=fs.FLUID["cold"], ec=fs.INK, z=1)
    TA, Ts, TB = y0 + 2.35, y0 + 1.55, y0 + 0.5
    xa = np.linspace(0.7, xi, 50)
    xb = np.linspace(xi, 8.3, 50)
    ax.plot(xa, Ts + (TA - Ts)*erf((xi - xa)/1.0), color=fs.ROLE["heat"], lw=fs.LW["data"], zorder=4)
    ax.plot(xb, Ts + (TB - Ts)*erf((xb - xi)/1.4), color=fs.ROLE["heat"], lw=fs.LW["data"], zorder=4)
    point(ax, (xi, Ts))
    sym(ax, (1.0, TA + 0.28), "T_{A,i}", ha="left", size="small")
    sym(ax, (8.0, TB + 0.3), "T_{B,i}", ha="right", size="small")
    sym(ax, (xi + 0.18, Ts + 0.3), "T_s", ha="left", size="small")
    sym(ax, (1.1, y0 + 0.3), "A", ha="left")
    sym(ax, (7.9, y0 + h - 0.35), "B", ha="right")
    note(ax, (4.5, 0.4), r"$T_s$ lies nearer the solid of larger effusivity $e = \sqrt{k\rho c_p}$")


@figure("heat_transfer", 11.0, 4.4)
def rate_laws(ax):
    """The three rate laws: conduction through a solid, convection from a surface to a fluid, radiation between a surface and its surroundings"""
    solid(ax, 1.2, 1.4, 1.6, 2.4)
    line(ax, (1.2, 3.4), (2.8, 1.9), color=fs.ROLE["heat"], lw=fs.LW["data"], z=4)
    sym(ax, (1.0, 3.4), "T_1", ha="right", size="small")
    sym(ax, (3.0, 1.9), "T_2", ha="left", size="small")
    heat(ax, (0.3, 2.3), (1.1, 2.3))
    vector(ax, (1.2, 1.05), (2.2, 1.05), lw=fs.LW["thin"])
    sym(ax, (2.4, 1.05), "x", ha="left", size="small")
    sym(ax, (2.0, 0.45), r"q''_x = -k\,\mathrm{d}T/\mathrm{d}x", size="small")
    solid(ax, 4.4, 1.4, 2.6, 0.5)
    sym(ax, (5.7, 1.65), "T_s", size="small")
    for y, d in ((2.4, 0.5), (2.9, 0.8), (3.4, 1.0)):
        flow(ax, (4.4, y), (4.4 + d + 0.3, y))
    sym(ax, (6.4, 3.55), r"T_\infty,\ h", size="small")
    heat(ax, (6.4, 1.95), (6.4, 2.85))
    sym(ax, (5.7, 0.45), r"q'' = h\,(T_s - T_\infty)", size="small")
    solid(ax, 8.0, 1.4, 2.4, 0.5)
    sym(ax, (9.2, 1.65), r"T_s,\ \varepsilon", size="small")
    wave(ax, (8.6, 1.95), (8.3, 3.3))
    wave(ax, (10.0, 3.3), (9.7, 1.95), amp=0.06)
    sym(ax, (9.2, 3.75), r"T_{sur}", size="small")
    sym(ax, (9.2, 0.45), r"q'' = \varepsilon\sigma\,(T_s^4 - T_{sur}^4)", size="small")


@plot("heat_transfer", 4.1, 2.8)
def critical_insulation(ax):
    """The resistance of an insulated tube or wire against the insulation's outer radius: least at the critical radius"""
    r = np.linspace(1, 5, 200)
    cond, conv = np.log(r), 2/r
    for y, color, name in ((cond, fs.SERIES[1], "conduction"), (conv, fs.SERIES[2], "convection"), (cond + conv, fs.SERIES[0], "total")):
        ax.plot(r, y, color=color, lw=fs.LW["data"])
        ax.text(5.08, y[-1], name, fontsize=fs.FONT["small"], color=color, va="center")
    ax.plot([2, 2], [0, math.log(2) + 1], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
    ax.set_xticks([1, 2], [r"$r_i$", r"$r_{cr} = k/h$"])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlim(1, 6.4)
    ax.set_ylim(0, 2.3)
    ax.set_xlabel("outer radius of the insulation", fontsize=fs.FONT["small"])
    ax.set_ylabel("resistance", fontsize=fs.FONT["small"])


@figure("heat_transfer", 10.4, 4.6)
def unheated_start(ax):
    """A flat plate with an unheated starting length: the thermal boundary layer starts where the heating does"""
    x0, x1, y, xi = 1.3, 9.0, 1.7, 2.8
    solid(ax, x0, y - 0.3, xi, 0.3)
    box(ax, x0 + xi, y - 0.3, x1 - x0 - xi, 0.3, fc=fs.FLUID["hot"], ec=fs.INK, z=2)
    s = np.linspace(0, 1, 120)      # the points crowd together at each layer's start, where it's steep
    xs = x0 + (x1 - x0)*s**2
    ax.plot(xs, y + 0.62*np.sqrt(xs - x0), color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    xt = x0 + xi + (x1 - x0 - xi)*s**3
    dt = 0.62*np.sqrt(xt - x0)*np.maximum(0, 1 - (xi/(xt - x0))**0.75)**(1/3)
    ax.plot(xt, y + dt, color=fs.ROLE["heat"], lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=3)
    for yy in (2.2, 2.8, 3.4):
        flow(ax, (0.15, yy), (1.05, yy))
    sym(ax, (0.15, 3.95), r"u_\infty,\ T_\infty", ha="left", size="small")
    dim(ax, (x0, y - 0.3), (x0 + xi, y - 0.3), -0.35, r"\xi")
    dim(ax, (x0, y - 0.3), (7.2, y - 0.3), -0.95, "x")
    sym(ax, (x1 + 0.2, y + 0.62*math.sqrt(x1 - x0)), r"\delta", ha="left", size="small")
    sym(ax, (x1 + 0.2, y + float(dt[-1])), r"\delta_t", ha="left", size="small")
    sym(ax, (8.2, y - 0.62), "T_s", size="small")


@figure("heat_transfer", 10.0, 4.6)
def mixed_convection(ax):
    """Forced flow together with free convection at a hot surface: assisting, opposing and transverse"""
    red, blue = fs.ROLE["heat"], fs.ROLE["flow"]
    for x, down, name in ((1.4, False, "assisting"), (4.6, True, "opposing")):
        box(ax, x, 1.2, 0.22, 2.6, fc=fs.FLUID["hot"], ec=fs.INK, z=2)
        vector(ax, (x + 0.6, 1.7), (x + 0.6, 3.3), color=red)
        a, b = (x + 1.2, 1.4), (x + 1.2, 3.6)
        vector(ax, *((b, a) if down else (a, b)), color=blue)
        note(ax, (x + 0.6, 0.4), name)
    note(ax, (2.0, 4.15), "buoyant", color=red)
    note(ax, (3.3, 2.5), "forced", color=blue)
    c = (8.0, 2.4)
    disk(ax, c, 0.5, fc=fs.FLUID["hot"])
    vector(ax, (c[0], c[1] + 0.65), (c[0], c[1] + 1.6), color=red)
    for y in (c[1] - 0.45, c[1] + 0.45):
        vector(ax, (c[0] - 2.0, y), (c[0] - 0.85, y), color=blue)
    note(ax, (c[0], 0.4), "transverse")


@figure("heat_transfer", 12.4, 3.8)
def noncircular_cylinders(ax):
    """Cylinders that are not round in a cross flow: the Reynolds and Nusselt numbers use the height D across the flow"""
    yc = 2.2
    for y in (yc - 0.4, yc + 0.4):
        flow(ax, (0.15, y), (1.0, y))

    def height(x, D, name):
        dim(ax, (x, yc - D/2), (x, yc + D/2), -0.3, "D")
        note(ax, (x - 0.7, 0.55), name)

    h = 0.62
    poly(ax, [(2.1 - h, yc), (2.1, yc + h), (2.1 + h, yc), (2.1, yc - h)], fc=SOLID, ec=fs.INK, z=2)
    height(2.1 + h + 0.1, 2*h, "square,\ncorner first")
    box(ax, 4.0, yc - 0.5, 1.0, 1.0, fc=SOLID, ec=fs.INK, z=2)
    height(5.1, 1.0, "square,\nface first")
    R = 0.62
    for x, turn, name in ((6.9, 30, "hexagon,\nface first"), (9.1, 0, "hexagon,\ncorner first")):
        t = np.radians(turn + 60*np.arange(6))
        poly(ax, list(zip(x + R*np.cos(t), yc + R*np.sin(t))), fc=SOLID, ec=fs.INK, z=2)
        height(x + R + 0.15, 2*R if turn else math.sqrt(3)*R, name)
    box(ax, 11.25, yc - 0.6, 0.1, 1.2, fc=fs.INK, z=2)
    dim(ax, (11.45, yc - 0.6), (11.45, yc + 0.6), -0.25, "D")
    note(ax, (11.3, 0.55), "thin plate,\nfront or back")


@figure("heat_transfer mass_transfer", 7.6, 5.2)
def packed_bed(ax):
    """A fluid flowing through a packed bed of particles, which it cools or heats, or takes a species from"""
    x0, y0, w, h, r = 1.6, 1.3, 2.6, 2.6, 0.2
    box(ax, x0, y0, w, h, fc=fs.FLUID["neutral"])
    line(ax, (x0, y0 - 0.5), (x0, y0 + h + 0.5))
    line(ax, (x0 + w, y0 - 0.5), (x0 + w, y0 + h + 0.5))
    for j in range(7):
        for i in range(6):
            c = (x0 + 0.24 + 0.43*i + (0.215 if j % 2 else 0), y0 + 0.22 + 0.375*j)
            if c[0] + r < x0 + w and c[1] + r < y0 + h + 0.05:
                disk(ax, c, r, lw=fs.LW["thin"])
    for x in (x0 + 0.8, x0 + 1.8):
        flow(ax, (x, 0.15), (x, 1.05))
        flow(ax, (x, y0 + h + 0.2), (x, y0 + h + 1.1))
    sym(ax, (x0 + w + 0.25, 0.6), r"V,\ T_i", ha="left", size="small")
    sym(ax, (x0 + w + 0.25, y0 + h + 0.7), "T_o", ha="left", size="small")
    sym(ax, (x0 - 0.25, y0 + h/2), r"\varepsilon", ha="right", size="small")
    c = (6.2, 2.9)
    disk(ax, c, 0.5)
    sym(ax, c, "T_s", size="small")
    dim(ax, (c[0] - 0.5, c[1]), (c[0] + 0.5, c[1]), -0.9, "D")
    note(ax, (c[0], 3.75), "one particle")

# ============================================================ mass transfer

@figure("mass_transfer", 6.8, 5.4)
def stefan_tube(ax):
    """Evaporation into a column of still gas: the vapor diffuses up the tube to a stream that carries it away"""
    x0, w, y0, hl, L = 2.2, 1.4, 0.6, 0.9, 2.9
    top = y0 + hl + L
    box(ax, x0, y0, w, hl, fc=LIQUID)
    box(ax, x0, y0 + hl, w, L, fc=fs.FLUID["neutral"])
    line(ax, (x0, top), (x0, y0), (x0 + w, y0), (x0 + w, top))
    thin(ax, (x0, y0 + hl), (x0 + w, y0 + hl))
    note(ax, (x0 + w/2, y0 + hl/2), "liquid A")
    flow(ax, (x0 - 1.6, top + 0.4), (x0 - 0.3, top + 0.4))
    flow(ax, (x0 + w + 0.3, top + 0.4), (x0 + w + 1.6, top + 0.4))
    note(ax, (x0 + w/2, top + 0.4), "gas B")
    vector(ax, (x0 + w/2, y0 + hl + 0.6), (x0 + w/2, y0 + hl + 1.8), color=fs.ROLE["flow"])
    sym(ax, (x0 + w/2, y0 + hl + 2.15), "N''_A", size="small")
    dim(ax, (x0, y0 + hl), (x0, top), 0.5, "L")
    sym(ax, (x0 + w + 0.25, y0 + hl), "x_{A,0}", ha="left", size="small")
    sym(ax, (x0 + w + 0.25, top - 0.3), "x_{A,L}", ha="left", size="small")


@figure("mass_transfer", 11.0, 4.6)
def diffusion_wall(ax):
    """Steady diffusion of a species through a wall, and the three laws for its concentration where a gas meets a solid or a liquid"""
    x0, L, y0, h = 2.3, 2.0, 1.1, 2.8
    box(ax, x0, y0, L, h, fc="#e6e0d2", ec=fs.INK, z=1)
    line(ax, (x0, y0 + 2.1), (x0 + L, y0 + 0.7), color=fs.SERIES[0], lw=fs.LW["data"], z=4)
    point(ax, (x0, y0 + 2.1))
    point(ax, (x0 + L, y0 + 0.7))
    sym(ax, (x0 + 0.2, y0 + 2.45), "C_{A,1}", ha="left", size="small")
    sym(ax, (x0 + L - 0.2, y0 + 0.35), "C_{A,2}", ha="right", size="small")
    vector(ax, (x0 + 0.35, y0 + 0.8), (x0 + 1.15, y0 + 0.8), color=fs.ROLE["flow"])
    sym(ax, (x0 + 0.75, y0 + 1.2), "N''_A", size="small")
    dim(ax, (x0, y0), (x0 + L, y0), -0.4, "L")
    note(ax, (1.2, y0 + h - 0.4), "gas at\n$p_{A,1}$")
    note(ax, (x0 + L + 1.0, y0 + 0.5), "gas at\n$p_{A,2}$")
    x = 6.6
    note(ax, (x, 4.15), "at an interface:", ha="left")
    for y, law, where in ((3.3, r"C_A = S\,p_A", "a gas dissolved in a solid"), (2.2, r"x_A = p_A/H", "a gas dissolved in a liquid (Henry)"),
                          (1.1, r"p_A = x_A\,p_{A,sat}", "a vapor over its liquid (Raoult)")):
        sym(ax, (x, y), law, ha="left")
        note(ax, (x, y - 0.42), where, ha="left")


@figure("mass_transfer", 10.4, 4.8)
def reacting_layers(ax):
    """Diffusion with a first-order reaction: at a catalytic surface under a still layer, and throughout a layer"""
    y0, L, w = 1.3, 2.3, 3.2
    for x0, catalytic in ((1.5, True), (6.3, False)):
        box(ax, x0, y0, w, L, fc=fs.FLUID["neutral"] if catalytic else LIQUID)
        ground(ax, x0, x0 + w, y0)
        dash(ax, (x0, y0 + L), (x0 + w, y0 + L))
        ys = np.linspace(y0, y0 + L, 40)
        f = (ys - y0)/L
        xs = x0 + 0.5 + (0.7 + 1.6*f if catalytic else 2.3*np.cosh(2.2*f)/math.cosh(2.2))
        ax.plot(xs, ys, color=fs.SERIES[0], lw=fs.LW["data"], zorder=4)
        thin(ax, (x0 + 0.5, y0), (x0 + 0.5, y0 + L))
        dim(ax, (x0, y0), (x0, y0 + L), 0.45, "L")
        vector(ax, (x0 + w - 0.35, y0 + L - 0.3), (x0 + w - 0.35, y0 + L - 1.3), color=fs.ROLE["flow"])
        sym(ax, (x0 + w + 0.15, y0 + L - 0.8), "N''_A", ha="left", size="small")
        sym(ax, (x0 + 2.8, y0 + L + 0.32), "x_{A,L}" if catalytic else "C_{A,0}", size="small")
        note(ax, (x0 + w/2, y0 - 0.5), "the surface reacts: $k''_1$" if catalytic else "no flux through the base")
        note(ax, (x0 + w/2, 0.25), "catalytic surface" if catalytic else "reaction throughout: $k_1$")
    note(ax, (5.55, 4.4), "curves: the concentration of A across each layer")


@figure("mass_transfer", 10.0, 4.6)
def wet_plate(ax):
    """A gas stream over a wet surface: the vapor's boundary layer, the evaporation, and the heat it draws to the surface"""
    x0, x1, y = 1.5, 8.6, 1.75
    solid(ax, x0, y - 0.35, x1 - x0, 0.35)
    box(ax, x0, y, x1 - x0, 0.1, z=3)
    xs = x0 + (x1 - x0)*np.linspace(0, 1, 120)**2      # closest together at the leading edge, where the layer is steepest
    ax.plot(xs, y + 0.1 + 0.52*np.sqrt(xs - x0), color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    for yy in (2.3, 2.9, 3.5):
        flow(ax, (0.2, yy), (1.2, yy))
    sym(ax, (0.2, 4.1), r"u_\infty,\ T_\infty,\ \rho_{A,\infty}", ha="left", size="small")
    vector(ax, (5.3, y + 0.15), (5.3, y + 1.05), color=fs.ROLE["flow"])
    sym(ax, (5.5, y + 0.75), "n_A''", ha="left", size="small")
    heat(ax, (7.1, y + 1.05), (7.1, y + 0.15))
    sym(ax, (7.35, y + 0.75), "q''", ha="left", size="small")
    sym(ax, (x1 + 0.2, y + 0.1 + 0.52*math.sqrt(x1 - x0)), r"\delta_c", ha="left", size="small")
    dim(ax, (x0, y - 0.35), (x1, y - 0.35), -0.35, "L")
    sym(ax, (5.0, 0.35), r"T_s,\quad \rho_{A,s} = \rho_{A,sat}(T_s)", size="small")


@figure("mass_transfer", 9.8, 4.2)
def wet_tube(ax):
    """Flow through a tube with a wet or subliming wall: the mean vapor density rises along it toward the density at the wall"""
    x0, x1, yc, r, t = 1.8, 7.8, 2.1, 0.85, 0.14
    box(ax, x0, yc - r, x1 - x0, 2*r, fc=fs.FLUID["neutral"])
    solid(ax, x0, yc + r, x1 - x0, t)
    solid(ax, x0, yc - r - t, x1 - x0, t)
    for y in (yc + r - 0.09, yc - r):
        box(ax, x0, y, x1 - x0, 0.09, z=3)
    flow(ax, (0.3, yc), (1.6, yc))
    flow(ax, (x1 + 0.2, yc), (x1 + 1.5, yc))
    sym(ax, (0.95, yc + 0.42), r"\rho_{A,m,i}", size="small")
    sym(ax, (x1 + 0.95, yc + 0.42), r"\rho_{A,m}(x)", size="small")
    sym(ax, ((x0 + x1)/2, yc + r + t + 0.35), r"\rho_{A,s}", size="small")
    for x in (3.6, 4.8, 6.0):
        vector(ax, (x, yc + r - 0.15), (x, yc + r - 0.6), color=fs.ROLE["flow"], lw=fs.LW["thin"])
        vector(ax, (x, yc - r + 0.15), (x, yc - r + 0.6), color=fs.ROLE["flow"], lw=fs.LW["thin"])
    dim(ax, (x0, yc - r - t), (x1, yc - r - t), -0.4, "x")
    dim(ax, (x0 + 0.7, yc - r), (x0 + 0.7, yc + r), 0, "D", label_pad=0.25)


@figure("mass_transfer", 7.0, 4.0)
def droplet(ax):
    """A drop or a wet sphere evaporating into a gas stream"""
    c = (3.9, 2.2)
    disk(ax, c, 0.8, fc=LIQUID)
    sym(ax, c, r"\rho_{A,s}", size="small")
    for y in (1.6, 2.2, 2.8):
        flow(ax, (0.2, y), (1.3, y))
    sym(ax, (0.2, 3.4), r"V,\ \rho_{A,\infty}", ha="left", size="small")
    for a in (60, 0, -60, 120, -120):
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        vector(ax, tuple(np.array(c) + 0.92*d), tuple(np.array(c) + 1.5*d), color=fs.ROLE["flow"], lw=fs.LW["thin"])
    dim(ax, (c[0] - 0.8, c[1]), (c[0] + 0.8, c[1]), -1.65, "D")


# ================================================= fluids and thermo: cores, ducts and devices

@figure("fluids", 10.0, 4.4)
def compact_core(ax):
    """Flow through a heat exchanger's core: it contracts into the passages, rubs along them, and expands on leaving"""
    y0, y1, xa, xb = 1.1, 3.5, 3.4, 6.6
    box(ax, 0.6, y0, 8.8, y1 - y0, fc=fs.FLUID["neutral"])
    line(ax, (0.6, y0), (9.4, y0))
    line(ax, (0.6, y1), (9.4, y1))
    for k in range(5):
        solid(ax, xa, y0 + 0.3 + 0.44*k, xb - xa, 0.2)
    for y in (1.9, 2.7):
        flow(ax, (0.9, y), (2.0, y))
        flow(ax, (7.9, y), (9.0, y))
    sym(ax, (1.45, 3.85), "v_i", size="small")
    sym(ax, (8.45, 3.85), "v_o", size="small")
    sym(ax, (5.0, 3.85), r"G = \dot{m}/A_{ff}", size="small")
    note(ax, (5.0, 0.6), r"free-flow area $A_{ff}$ = $\sigma$ times the frontal area")
    note(ax, (5.0, 0.2), "friction acts on the passages' whole surface $A$")


@figure("thermo", 10.8, 4.8)
def energy_balances(ax):
    """A closed system and a control volume in steady flow: the heat, work and mass that cross each boundary"""
    c = (2.5, 2.6)
    ax.add_patch(Ellipse(c, 2.8, 2.2, facecolor=fs.FLUID["neutral"], edgecolor=fs.INK2, lw=fs.LW["outline"], ls=(0, (4, 3)), zorder=1))
    sym(ax, c, r"m,\ 1 \rightarrow 2", size="small")
    heat(ax, (0.2, 2.6), (1.0, 2.6))
    sym(ax, (0.6, 3.05), "Q", size="small")
    sym(ax, (1.25, 3.6), "T_b", size="small")
    vector(ax, (4.0, 2.6), (4.8, 2.6))
    sym(ax, (4.4, 3.0), "W", size="small")
    note(ax, (2.5, 0.6), "closed system")
    ax.add_patch(Rectangle((6.8, 1.6), 2.6, 2.0, facecolor=fs.FLUID["neutral"], edgecolor=fs.INK2, lw=fs.LW["outline"],
                           ls=(0, (4, 3)), zorder=1))
    sym(ax, (8.1, 2.6), r"\dot{S}_{gen}", size="small")
    flow(ax, (5.6, 2.6), (6.7, 2.6))
    sym(ax, (6.1, 3.0), r"\dot{m},\ i", size="small")
    flow(ax, (9.5, 2.6), (10.6, 2.6))
    sym(ax, (10.05, 3.0), "e", size="small")
    heat(ax, (7.5, 4.5), (7.5, 3.7))
    sym(ax, (7.8, 4.2), r"\dot{Q}", ha="left", size="small")
    vector(ax, (8.7, 1.5), (8.7, 0.75))
    sym(ax, (8.95, 1.1), r"\dot{W}", ha="left", size="small")
    note(ax, (7.4, 0.6), "control volume,\nsteady flow")


def _ports(ax, inlet, outlet, y_in, y_out=None):
    """The streams into and out of a machine, with their states named above them"""
    y_out = y_in if y_out is None else y_out
    flow(ax, (inlet - 1.9, y_in), (inlet - 0.1, y_in))
    flow(ax, (outlet + 0.1, y_out), (outlet + 1.9, y_out))
    sym(ax, (inlet - 1.05, y_in + 0.42), "h_i,\\ p_i")
    sym(ax, (outlet + 1.05, y_out + 0.42), "h_e,\\ p_e")


@figure("thermo", 8.0, 4.4)
def adiabatic_compressor(ax):
    """An adiabatic compressor: the work it takes raises the fluid's pressure and its enthalpy"""
    x0, x1, ym = 2.8, 5.2, 2.5
    # the cycle diagrams' own shape: the stream enters the wide end
    poly(ax, [(x0, ym - 1.3), (x0, ym + 1.3), (x1, ym + 0.55), (x1, ym - 0.55)], fc=SOLID, ec=fs.INK, z=3)
    _ports(ax, x0, x1, ym)
    vector(ax, (4.0, 0.35), (4.0, ym - 0.95))
    sym(ax, (4.25, 0.75), "\\dot{W}_{in}", ha="left", size="small")
    note(ax, (4.0, ym + 1.6), "no heat transfer")
    sym(ax, (4.0, ym), "p_e > p_i", size="small")


@figure("thermo", 8.0, 4.4)
def adiabatic_turbine(ax):
    """An adiabatic turbine: the fluid's pressure and its enthalpy drop, and the difference leaves as work"""
    x0, x1, ym = 2.8, 5.2, 2.5
    # the cycle diagrams' own shape: the stream enters the narrow end
    poly(ax, [(x0, ym - 0.55), (x0, ym + 0.55), (x1, ym + 1.3), (x1, ym - 1.3)], fc=SOLID, ec=fs.INK, z=3)
    _ports(ax, x0, x1, ym)
    vector(ax, (4.0, ym - 0.95), (4.0, 0.35))
    sym(ax, (4.25, 0.75), "\\dot{W}_{out}", ha="left", size="small")
    note(ax, (4.0, ym + 1.6), "no heat transfer")
    sym(ax, (4.0, ym), "p_e < p_i", size="small")


@figure("thermo", 8.0, 4.4)
def liquid_pump(ax):
    """A pump: the work it takes raises a liquid's pressure, and its enthalpy a little"""
    c, r = (3.6, 2.1), 1.0
    # the cycle diagrams' own shape: a round casing with its discharge off the top
    poly(ax, [(c[0], c[1] + r), (c[0] + 2*r, c[1] + r), (c[0] + 2*r, c[1]), (c[0], c[1])], fc=SOLID, z=2)
    disk(ax, c, r, ec=SOLID, z=2)
    ax.add_patch(Arc(c, 2*r, 2*r, theta1=90, theta2=360, color=fs.INK, lw=fs.LW["outline"], zorder=4))
    line(ax, (c[0] + r, c[1]), (c[0] + 2*r, c[1]), (c[0] + 2*r, c[1] + r), (c[0], c[1] + r), z=4)
    _ports(ax, c[0] - r, c[0] + 2*r, c[1], c[1] + r/2)
    vector(ax, (c[0], 0.2), (c[0], c[1] - r))
    sym(ax, (c[0] + 0.25, 0.55), "\\dot{W}_{in}", ha="left", size="small")
    sym(ax, (c[0], c[1]), "p_e > p_i", size="small")
    note(ax, (c[0] + 0.3, c[1] + r + 0.45), "a liquid: its volume hardly changes")


@figure("thermo", 8.0, 3.4)
def throttling_valve(ax):
    """A throttling valve in a pipe: the pressure drops across it, and the enthalpy at the exit is the enthalpy at the inlet"""
    y0, y1, xv = 1.3, 2.1, 4.0
    # the pipe and the fluid in it stop at the valve's two faces
    for x0, x1 in ((0.5, xv - 0.6), (xv + 0.6, 7.5)):
        box(ax, x0, y0, x1 - x0, y1 - y0)
        line(ax, (x0, y1), (x1, y1))
        line(ax, (x0, y0), (x1, y0))
    # the valve: two triangles that meet at a point, and its stem
    ym = (y0 + y1)/2
    poly(ax, [(xv - 0.6, y0 - 0.25), (xv - 0.6, y1 + 0.25), (xv, ym)], fc=SOLID, ec=fs.INK, z=4)
    poly(ax, [(xv + 0.6, y0 - 0.25), (xv + 0.6, y1 + 0.25), (xv, ym)], fc=SOLID, ec=fs.INK, z=4)
    line(ax, (xv, ym), (xv, y1 + 0.75), z=5)
    line(ax, (xv - 0.35, y1 + 0.75), (xv + 0.35, y1 + 0.75), z=5)
    flow(ax, (0.9, ym), (1.9, ym))
    flow(ax, (6.0, ym), (7.0, ym))
    for x in (2.4, 5.6):
        dash(ax, (x, y0 - 0.3), (x, y1 + 0.3))
    sym(ax, (2.4, y1 + 0.55), "h_i,\\ p_i")
    sym(ax, (5.6, y1 + 0.55), "h_e,\\ p_e")
    note(ax, (2.4, y0 - 0.6), "inlet")
    note(ax, (5.6, y0 - 0.6), "exit")
    sym(ax, (xv, y0 - 0.75), "h_e = h_i,\\quad p_e < p_i", size="small")


@figure("thermo", 8.0, 3.6)
def fan_in_duct(ax):
    """A fan in a duct: it raises the air's pressure, and the power it takes warms the air"""
    y0, y1, xf = 1.2, 2.6, 4.0
    box(ax, 0.5, y0, 7.0, y1 - y0, fc="none")
    line(ax, (0.5, y1), (7.5, y1))
    line(ax, (0.5, y0), (7.5, y0))
    ym = (y0 + y1)/2
    # the rotor: a hub and two blades, seen from the side
    for sign in (1, -1):
        ax.add_patch(Polygon([(xf - 0.1, ym), (xf - 0.24, ym + sign*0.62), (xf + 0.24, ym + sign*0.62), (xf + 0.1, ym)],
                             closed=True, facecolor=SOLID, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=4))
    disk(ax, (xf, ym), 0.16, z=5)
    centerline(ax, (xf - 0.9, ym), (xf + 0.9, ym))
    flow(ax, (0.9, ym), (1.9, ym))
    flow(ax, (6.0, ym), (7.0, ym))
    for x in (2.4, 5.6):
        dash(ax, (x, y0 - 0.25), (x, y1 + 0.25))
    sym(ax, (2.4, y1 + 0.5), "p,\\ T")
    sym(ax, (5.6, y1 + 0.5), "p + \\Delta p,\\ T + \\Delta T")
    sym(ax, (1.4, ym + 0.38), "\\dot{V}", size="small")
    vector(ax, (xf, y0 - 0.85), (xf, y0 - 0.1))
    sym(ax, (xf + 0.25, y0 - 0.6), "\\dot{W}_{in}", ha="left", size="small")


@plot("thermo", 5.8, 2.8, panels=2)
def isentropic_efficiencies(axes):
    """Actual and isentropic paths between two pressures on enthalpy-entropy axes: an expansion and a compression"""
    s = np.linspace(0.08, 1.0, 60)
    high, low = 0.42 + 0.6*s**1.4, 0.08 + 0.42*s**1.4
    at = lambda curve, x: float(np.interp(x, s, curve))
    # each state's name is above the upper curve or below the lower one, clear of both paths
    for ax, name, start, end, s1, s2, offsets in (
            (axes[0], "turbine, nozzle", high, low, 0.4, 0.72, ((-4, 9), (5, -9), (5, -8))),
            (axes[1], "compressor, pump", low, high, 0.3, 0.62, ((4, -9), (-5, 9), (-4, 9)))):
        for curve, label in ((high, "higher pressure"), (low, "lower pressure")):
            ax.plot(s, curve, color=fs.INK2, lw=fs.LW["thin"])
            ax.text(1.0, at(curve, 1.0) + 0.03, label, fontsize=fs.FONT["small"], color=fs.INK2, ha="right", va="bottom")
        p1, p2s, p2 = (s1, at(start, s1)), (s1, at(end, s1)), (s2, at(end, s2))
        ax.plot(*zip(p1, p2s), color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)))
        ax.plot(*zip(p1, p2), color=fs.SERIES[0], lw=fs.LW["data"])
        for p, label, d in zip((p1, p2s, p2), ("$i$", "$e,s$", "$e$"), offsets):
            _state(ax, p[0], p[1], label, *d)
        _bare(ax, "entropy $s$", "enthalpy $h$")
        ax.set_title(name, fontsize=fs.FONT["small"], color=fs.INK2)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.15)


@plot("thermo", 4.0, 2.8)
def boundary_work(ax):
    """Boundary work is the area under a process on pressure-volume axes: here a polytropic expansion, beside an isothermal one"""
    V = np.linspace(1, 3, 80)
    ax.fill_between(V, 0, V**-1.4, color=fs.SERIES[0], alpha=0.16, lw=0)
    ax.plot(V, V**-1.4, color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot(V, 1/V, color=fs.SERIES[1], lw=fs.LW["data"])
    ax.text(3.06, 3**-1.4, r"$pv^n$ = const.", fontsize=fs.FONT["small"], color=fs.SERIES[0], va="center")
    ax.text(3.06, 1/3 + 0.04, r"$pv$ = const.", fontsize=fs.FONT["small"], color=fs.SERIES[1], va="center")
    ax.text(1.75, 0.16, r"$w_b = \int\;\,p\,\mathrm{d}v$", fontsize=fs.FONT["small"], ha="center")
    _state(ax, 1, 1, "1", dx=9)
    ax.set_xticks([1, 3], ["$v_1$", "$v_2$"])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlim(0.6, 4.3)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("specific volume", fontsize=fs.FONT["small"])
    ax.set_ylabel("pressure", fontsize=fs.FONT["small"])


# ================================================ the figures first drawn by hand

HOT, COLD = fs.ROLE["heat"], fs.ROLE["flow"]   # the line of a surface at the higher and at the lower of two temperatures, or of surface i and surface j: each is named beside it too
MEDIUM = fs.MATERIALS["masonry"]["fill"]       # a solid that conducts between two boundaries


def centerline(ax, p1, p2):
    """An axis of symmetry: a chain line"""
    return ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=fs.INK2, lw=fs.LW["thin"], ls=(0, (9, 3, 2, 3)), zorder=4)[0]


def stream(ax, xs, ys):
    """A streamline: a curve in the color of a flow, with an arrowhead where it ends"""
    ax.plot(xs[:-7], ys[:-7], color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4, solid_capstyle="round")
    return flow(ax, (xs[-8], ys[-8]), (xs[-1], ys[-1]))


def panel(ax, x, y, w, h, title=None):
    """One case of a figure that pictures several: a hairline frame with the case's name at its top"""
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=fs.RULE, lw=fs.LW["thin"], zorder=0))
    if title:
        note(ax, (x + w/2, y + h - 0.16), title, color=fs.INK, va="top")


def edge(ax, *points, color=None, lw=2.4, z=5):
    """A surface seen edge-on, or an isothermal boundary: a heavy line"""
    return line(ax, *points, color=color or fs.INK, lw=lw, z=z)


@figure("heat_transfer fluids", 10.6, 4.8)
def tube_flow(ax):
    """Flow through a circular tube of diameter D and length L, at mean velocity u_m and mean temperature T_m; the wall is at T_s or has a heat flux q_s''"""
    x0, x1, yc, r, t = 2.3, 8.3, 2.7, 1.0, 0.16
    box(ax, x0, yc - r, x1 - x0, 2*r, fc=fs.FLUID["neutral"])
    solid(ax, x0, yc + r, x1 - x0, t)
    solid(ax, x0, yc - r - t, x1 - x0, t)
    centerline(ax, (x0 - 0.3, yc), (x1 + 0.3, yc))
    for y in (yc - 0.55, yc, yc + 0.55):
        flow(ax, (0.4, y), (1.9, y))
        flow(ax, (x1 + 0.4, y), (x1 + 1.9, y))
    sym(ax, (1.15, yc + 1.05), r"u_m,\ T_{m,i}", size="small")
    sym(ax, (x1 + 1.15, yc + 1.05), "T_{m,o}", size="small")
    dim(ax, (7.2, yc - r), (7.2, yc + r), 0)
    sym(ax, (6.95, yc + 0.5), "D", size="small")
    dim(ax, (x0, yc - r - t), (x1, yc - r - t), -0.45, "L")
    note(ax, ((x0 + x1)/2, yc + r + t + 0.38), "Wall at $T_s$, or with a heat flux $q_s''$")


def _ribs(ax, x0, x1, y, t, e, p, up=True, first=0.7):
    """A plate cut along the flow, with square ribs of height e and pitch p on
    its side toward the fluid; returns the ribs' left edges"""
    s = 1 if up else -1
    solid(ax, x0, y - t if up else y, x1 - x0, t)
    edges = np.arange(x0 + first, x1 - e, p)
    for x in edges:
        solid(ax, x, y if up else y - e, e, e, z=3)
        # the rib and its plate are one piece: no line between them
        line(ax, (x + 0.03, y), (x + e - 0.03, y), color=fs.MATERIALS["metal"]["fill"], lw=1.6*fs.LW["outline"], z=4)
    return edges, s


@figure("heat_transfer fluids", 10.6, 4.6)
def ribbed_tube(ax):
    """A tube with ribs of height e, a pitch p apart, around its inside wall of diameter D"""
    x0, x1, yc, r, t, e, p = 2.2, 8.4, 2.5, 1.2, 0.18, 0.26, 1.7
    box(ax, x0, yc - r, x1 - x0, 2*r, fc=fs.FLUID["neutral"])
    lower, _ = _ribs(ax, x0, x1, yc - r, t, e, p)
    _ribs(ax, x0, x1, yc + r, t, e, p, up=False)
    centerline(ax, (x0 - 0.3, yc), (x1 + 0.3, yc))
    for x in lower:                                  # the ribs go around the wall, seen beyond the cut
        for a in (x, x + e):
            thin(ax, (a, yc - r + e), (a, yc + r - e), z=1.5)
    for y in (yc - 0.55, yc + 0.55):
        flow(ax, (0.5, y), (1.9, y))
    dim(ax, (lower[1], yc - r - t), (lower[2], yc - r - t), -0.45, "p")
    dim(ax, (x1, yc - r), (x1, yc + r), -0.5, "D")
    fs.dimension(ax, (lower[0], yc - r), (lower[0], yc - r + e), 0.35, "e", arrows="outside")


@figure("heat_transfer fluids", 13.0, 5.2)
def ribbed_channel(ax):
    """A channel between two ribbed plates H apart: ribs of height e and pitch p, whose sides rise at angle phi and which lie at angle alpha to the flow"""
    # cut along the flow
    x0, x1, y0, H, t, e, p, phi = 1.7, 6.9, 1.5, 2.4, 0.18, 0.6, 1.85, math.radians(60)
    box(ax, x0, y0, x1 - x0, H, fc=fs.FLUID["neutral"])
    solid(ax, x0, y0 - t, x1 - x0, t)
    solid(ax, x0, y0 + H, x1 - x0, t)
    metal, slant, w = fs.MATERIALS["metal"]["fill"], e/math.tan(phi), 1.05
    feet = [x0 + 0.2 + k*p for k in range(3)]
    for x in feet:
        for y, s in ((y0, 1), (y0 + H, -1)):
            rib = [(x, y), (x + slant, y + s*e), (x + w - slant, y + s*e), (x + w, y)]
            poly(ax, rib, fc=metal, z=3)
            line(ax, *rib, z=4)
            line(ax, (x + 0.03, y), (x + w - 0.03, y), color=metal, lw=1.6*fs.LW["outline"], z=4)
    for y in (y0 + 0.95, y0 + H - 0.95):
        flow(ax, (0.3, y), (1.45, y))
    dim(ax, (feet[0], y0 - t), (feet[1], y0 - t), -0.42, "p")
    dim(ax, (x1, y0), (x1, y0 + H), -0.4, "H")
    dim(ax, (feet[1] + w - slant, y0), (feet[1] + w - slant, y0 + e), -0.65, "e", arrows="outside")
    arc(ax, (feet[2], y0), 0.34, 0, 60)
    # a plate seen from above
    a0, a1, b0, b1, al = 9.4, 12.7, 1.4, 4.0, math.radians(50)
    ax.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, facecolor=fs.FLUID["neutral"], edgecolor=fs.INK, lw=fs.LW["outline"], zorder=1))
    clip = Rectangle((a0, b0), a1 - a0, b1 - b0, transform=ax.transData)
    run, width = (b1 - b0)/math.tan(al), 0.3
    for x in (a0 - 1.35, a0 + 0.05, a0 + 1.45, a0 + 2.85):
        strip = poly(ax, [(x, b0), (x + width, b0), (x + width + run, b1), (x + run, b1)], fc=metal, ec=fs.INK, z=2)
        strip.set_clip_path(clip)
    flow(ax, (8.05, (b0 + b1)/2), (9.2, (b0 + b1)/2))
    c = (a0 + 1.45 + width, b0)
    arc(ax, c, 0.75, 0, 50)
    sym(ax, (c[0] + 1.02*math.cos(al/2), c[1] + 1.02*math.sin(al/2)), r"\alpha", size="small")
    sym(ax, (feet[2] + 0.54, y0 + 0.26), r"\phi", size="small")
    note(ax, ((x0 + x1)/2, 4.55), "Cut along the flow")
    note(ax, ((a0 + a1)/2, 4.55), "A plate from above")


@figure("heat_transfer", 10.6, 4.4)
def ribbed_wall(ax):
    """A channel with square ribs of height e, a pitch p apart, on its heated wall; the other wall is smooth"""
    x0, x1, y0, H, t, e, p = 2.2, 8.8, 1.5, 1.9, 0.18, 0.32, 2.0
    box(ax, x0, y0, x1 - x0, H, fc=fs.FLUID["neutral"])
    edges, _ = _ribs(ax, x0, x1, y0, t, e, p)
    solid(ax, x0, y0 + H, x1 - x0, t)
    for y in (y0 + 0.6, y0 + 1.3):
        flow(ax, (0.5, y), (1.9, y))
    dim(ax, (edges[1], y0 - t), (edges[2], y0 - t), -0.45, "p")
    fs.dimension(ax, (edges[0], y0), (edges[0], y0 + e), 0.35, "e", arrows="outside")
    note(ax, ((x0 + x1)/2, y0 + H + t + 0.35), "Smooth wall")
    for x in np.arange(edges[2] + 0.3, x1 - 0.1, 0.45):
        vector(ax, (x, y0 - t - 0.6), (x, y0 - t - 0.08), color=fs.ROLE["heat"])
    sym(ax, (x1 + 0.05, y0 - t - 0.4), "q_s''", size="small", ha="left")


@figure("fluids", 10.6, 6.2)
def tube_passes(ax):
    """A stream's path through the tubes of an exchanger with two passes: in at one header, along half the tubes, around in the far header and back along the rest"""
    fluid = fs.FLUID["neutral"]
    x0, x1, y0, y1, w, d = 2.6, 8.0, 1.2, 5.0, 1.1, 0.3
    middle = (y0 + y1)/2
    # the headers, and the plate that parts the first one into two
    for x in (x0 - w, x1):
        box(ax, x, y0, w, y1 - y0, fc=fluid)
        line(ax, (x, y0), (x + w, y0))
        line(ax, (x, y1), (x + w, y1))
    line(ax, (x0 - w, y0), (x0 - w, y1))
    line(ax, (x1 + w, y0), (x1 + w, y1))
    line(ax, (x0 - w, middle), (x0, middle))
    # the tubes, between the two tube sheets
    centers = (y1 - 0.45, y1 - 1.2, y0 + 1.2, y0 + 0.45)
    edges = [y0] + [y + s*d/2 for y in reversed(centers) for s in (-1, 1)] + [y1]
    for x in (x0, x1):
        for a, b in zip(edges[::2], edges[1::2]):
            line(ax, (x, a), (x, b))
    for y in centers:
        box(ax, x0, y - d/2, x1 - x0, d, fc=fluid)
        line(ax, (x0, y - d/2), (x1, y - d/2))
        line(ax, (x0, y + d/2), (x1, y + d/2))
    for y in centers[:2]:
        flow(ax, (4.3, y), (5.5, y))
    for y in centers[2:]:
        flow(ax, (6.3, y), (5.1, y))
    # in, around and out
    flow(ax, (x0 - w/2, y1 + 0.85), (x0 - w/2, y1 + 0.1))
    flow(ax, (x0 - w/2, y0 - 0.1), (x0 - w/2, y0 - 0.85))
    sym(ax, (x0 - w/2 - 0.2, y1 + 0.5), r"\dot{m}", ha="right", size="small")
    flow(ax, (x1 + w/2 + 0.1, middle + 0.75), (x1 + w/2 + 0.1, middle - 0.75))
    sym(ax, (5.9, centers[0] - 0.38), "V", size="small")
    dim(ax, (x0, y0), (x1, y0), -0.45, "L")
    dim(ax, (7.2, centers[1] - d/2), (7.2, centers[1] + d/2), 0)
    sym(ax, (7.5, centers[1]), "D", ha="left", size="small")
    note(ax, ((x0 + x1)/2, middle), "$N_t$ tubes in $N_p$ passes")
    note(ax, (x1 + w + 0.15, middle + 0.25), "in, out and", ha="left")
    note(ax, (x1 + w + 0.15, middle - 0.2), "around: $K_p$", ha="left")


@figure("fluids", 10.8, 4.6)
def tube_roughness(ax):
    """A circular tube of diameter D with flow at mean velocity V (Re_D = V D/nu); the wall's roughness height is epsilon (ε)"""
    x0, x1, yc, r, t = 0.6, 6.0, 2.4, 1.0, 0.16
    box(ax, x0, yc - r, x1 - x0, 2*r, fc=fs.FLUID["neutral"])
    solid(ax, x0, yc + r, x1 - x0, t)
    solid(ax, x0, yc - r - t, x1 - x0, t)
    centerline(ax, (x0 - 0.3, yc), (x1 + 0.3, yc))
    for y, d in ((yc - 0.7, 1.5), (yc - 0.35, 1.9), (yc, 2.1), (yc + 0.35, 1.9), (yc + 0.7, 1.5)):
        flow(ax, (1.1, y), (1.1 + d, y))
    sym(ax, (3.45, yc + 0.3), "V", ha="left")
    dim(ax, (5.2, yc - r), (5.2, yc + r), 0)
    sym(ax, (4.95, yc + 0.5), "D", size="small")
    c = (4.3, yc - r)
    ax.add_patch(Circle(c, 0.3, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=6))
    bx, by, bw, bh = 7.3, 0.9, 3.0, 2.9
    dash(ax, (c[0] + 0.1, c[1] + 0.28), (bx, by + bh))
    dash(ax, (c[0] + 0.1, c[1] - 0.28), (bx, by))
    xs = np.linspace(bx, bx + bw, 15)
    ys = by + 1.25 + np.array([0.0, 0.42, 0.05, 0.3, 0.0, 0.45, 0.12, 0.36, 0.02, 0.45, 0.1, 0.33, 0.0, 0.4, 0.15])
    poly(ax, [(bx, by), *zip(xs, ys), (bx + bw, by)], fc=fs.MATERIALS["metal"]["fill"], z=1)
    ax.plot(xs, ys, color=fs.INK, lw=fs.LW["outline"], zorder=3)
    ax.add_patch(Rectangle((bx, by), bw, bh, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=4))
    dash(ax, (bx, by + 1.7), (bx + bw, by + 1.7))
    dash(ax, (bx, by + 1.25), (bx + bw, by + 1.25))
    dim(ax, (bx + bw - 0.45, by + 1.25), (bx + bw - 0.45, by + 1.7), 0)
    sym(ax, (bx + bw - 0.7, by + 1.95), r"\varepsilon", size="small")
    note(ax, (bx + bw/2, by + bh - 0.35), "wall, magnified")


@figure("heat_transfer fluids", 10.6, 5.6)
def flat_plate(ax):
    """Parallel flow over a flat plate of length L at T_s, free stream u_inf and T_inf: x is measured from the leading edge, and the boundary layer turns turbulent at x_c"""
    x0, x1, y, xc = 1.7, 9.5, 2.5, 3.0
    solid(ax, x0, y - 0.22, x1 - x0, 0.22)
    lam = np.linspace(x0, x0 + xc, 40)
    tur = np.linspace(x0 + xc, x1, 60)
    top = 0.42*math.sqrt(xc)
    ax.plot(lam, y + 0.42*np.sqrt(lam - x0), color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    ax.plot(tur, y + top + 0.5*(tur - x0 - xc)**0.62, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    dash(ax, (x0 + xc, y), (x0 + xc, y + 1.5))
    note(ax, (x0 + 1.5, y + 1.05), "laminar")
    note(ax, (x0 + 5.3, y + 2.35), "turbulent")
    for yy in (y + 0.5, y + 1.1, y + 1.7):
        flow(ax, (0.2, yy), (1.25, yy))
    sym(ax, (0.2, y + 2.25), r"u_\infty,\ T_\infty", ha="left", size="small")
    sym(ax, (x1 + 0.2, y - 0.11), "T_s", ha="left", size="small")
    dim(ax, (x0, y - 0.22), (x0 + xc, y - 0.22), -0.4, "x_c")
    dim(ax, (x0, y - 0.22), (x0 + 5.3, y - 0.22), -0.95, "x")
    dim(ax, (x0, y - 0.22), (x1, y - 0.22), -1.5, "L")


def _body_in_stream(ax, sphere):
    c, r = (5.2, 2.4), 1.05
    x = np.linspace(0.5, 8.7, 120)
    for y0, bump in ((0.5, -0.2), (1.3, -0.6), (3.5, 0.6), (4.3, 0.2)):
        stream(ax, x, y0 + bump*np.exp(-((x - c[0])/1.55)**2))
    flow(ax, (0.5, c[1]), (3.7, c[1]))
    disk(ax, c, r, fc=fs.FLUID["hot"])
    if sphere:
        ax.add_patch(Ellipse(c, 2*r, 0.5, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=4))
    dim(ax, (c[0] - r, c[1]), (c[0] + r, c[1]), 0, "D", label_pad=0.45 if sphere else 0.28)     # clear of the sphere's equator
    sym(ax, (0.5, c[1] + 0.38), r"V,\ T_\infty", ha="left")
    sym(ax, (c[0], c[1] - 0.6), "T_s", size="small")


@figure("heat_transfer", 9.2, 4.8)
def cylinder_crossflow(ax):
    """A circular cylinder of diameter D at surface temperature T_s in a cross flow of velocity V and temperature T_inf (Re_D = V D/nu)"""
    _body_in_stream(ax, sphere=False)


@figure("heat_transfer", 9.2, 4.8)
def sphere_crossflow(ax):
    """A sphere of diameter D at surface temperature T_s in a flow of velocity V and temperature T_inf (Re_D = V D/nu)"""
    _body_in_stream(ax, sphere=True)


@figure("heat_transfer fluids", 9.4, 4.6)
def elliptical_cylinder(ax):
    """A cylinder of elliptical cross section, half-axes a along the flow and b across it, in a free stream of velocity V and temperature T_inf"""
    c, a, b = (5.8, 2.4), 2.3, 1.15
    ax.add_patch(Ellipse(c, 2*a, 2*b, facecolor=fs.FLUID["hot"], edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))
    for y in (1.3, 2.05, 2.75, 3.5):
        flow(ax, (0.4, y), (1.9, y))
    sym(ax, (0.4, 0.6), r"V,\ T_\infty", ha="left")
    dim(ax, c, (c[0] + a, c[1]), 0, "a", label_pad=0.25)
    dim(ax, (c[0], c[1] + b), c, 0, "b", label_pad=0.25)
    point(ax, c)
    sym(ax, (c[0] - 1.1, c[1] - 0.5), "T_s", size="small")


@figure("heat_transfer fluids", 11.2, 5.0)
def chevron_plate(ax):
    """A chevron plate: corrugations at the angle phi to the main flow, and their section, of amplitude a_hat and wavelength Lambda"""
    x0, y0, w, h = 0.8, 0.5, 2.9, 4.0
    xc = x0 + w/2
    box(ax, x0, y0, w, h, fc=fs.MATERIALS["metal"]["fill"], ec=fs.INK, z=1)
    for px in (x0 + 0.42, x0 + w - 0.42):
        for py in (y0 + 0.42, y0 + h - 0.42):
            disk(ax, (px, py), 0.22, fc="white", lw=fs.LW["thin"])
    for k in range(7):
        yb = y0 + 0.62 + 0.34*k
        thin(ax, (x0 + 0.2, yb), (xc, yb + 0.75), (x0 + w - 0.2, yb), z=2)
    vector(ax, (xc, y0 + 0.25), (xc, y0 + h - 0.55), color=fs.ROLE["flow"])
    sym(ax, (xc, y0 + h - 0.32), "u", size="small")
    apex, slope = (xc, y0 + 0.62 + 0.75), math.degrees(math.atan2(-0.75, w/2 - 0.2))
    arc(ax, apex, 0.6, -90, slope)
    sym(ax, (apex[0] + 0.3, apex[1] - 0.82), r"\varphi", size="small")
    xs = np.linspace(4.9, 10.6, 240)
    ax.plot(xs, 2.9 + 0.42*np.cos(2*np.pi*(xs - 5.5)/1.9), color=fs.INK, lw=1.6, zorder=3)
    dash(ax, (4.9, 2.9), (10.6, 2.9))
    dim(ax, (5.5, 3.32), (7.4, 3.32), 0.45, r"\Lambda")
    dim(ax, (9.3, 2.9), (9.3, 3.32), 0)
    sym(ax, (9.57, 3.6), r"\hat{a}", size="small")
    note(ax, (7.75, 4.55), "section across the corrugations")
    note(ax, (7.75, 1.35), "a channel lies between two plates\nwith crossing corrugations")


@figure("heat_transfer fluids", 10.6, 5.4)
def offset_strip_fin(ax):
    """Offset strip fins between two plates: passages of width s and height b, fins of thickness t, in strips of length l that are offset by half a fin spacing"""
    x0, w, yb, b, tp, t, pitch = 0.9, 3.4, 1.7, 2.0, 0.14, 0.14, 0.85
    solid(ax, x0, yb - tp, w, tp)
    solid(ax, x0, yb + b, w, tp)
    fins = [x0 + 0.36 + k*pitch for k in range(4)]
    for x in fins:
        solid(ax, x, yb, t, b)
    dim(ax, (fins[1] + t, yb + b/2), (fins[2], yb + b/2), 0, "s", label_pad=0.25)
    dim(ax, (x0 + w, yb), (x0 + w, yb + b), -0.4, "b")
    dim(ax, (fins[0], yb - tp), (fins[0] + t, yb - tp), -0.5, "t", label_pad=0.34)
    note(ax, (x0 + w/2, 4.95), "along the flow")
    px, l = 6.2, 0.95
    for row, off in ((0, 0.0), (1, pitch/2), (2, 0.0)):
        for k in range(5 if not off else 4):
            box(ax, px + off + k*pitch, 1.25 + row*1.1, t, l, fc=fs.MATERIALS["metal"]["fill"], ec=fs.INK, z=2)
    dim(ax, (px + 4*pitch + t, 1.25 + 2*1.1), (px + 4*pitch + t, 1.25 + 2*1.1 + l), -0.4, "l")
    dim(ax, (px + pitch/2 + pitch + t, 1.25 + 1.1 + l/2), (px + pitch/2 + 2*pitch, 1.25 + 1.1 + l/2), 0, "s", label_pad=0.25)
    for x in (px + 0.9, px + 2.6):
        flow(ax, (x, 0.25), (x, 1.05))
    note(ax, (px + 1.75, 0.6), "flow")
    note(ax, (px + 2*pitch, 4.95), "from above")


def _bend(p0, p1, p2, p3, n=50):
    """Points along a cubic Bezier curve from p0 to p3, which leaves p0
    toward p1 and reaches p3 from p2: a smooth join between two lines"""
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    return (1 - t)**3*p0 + 3*t*(1 - t)**2*p1 + 3*t**2*(1 - t)*p2 + t**3*p3


@figure("heat_transfer", 12.9, 5.6)
def impinging_jets(ax):
    """Impinging jets: a round nozzle and a slot over a plate, and a slot over a cylinder"""
    def nozzle(xc, y_exit, width, size, top=4.8):
        for s in (-1, 1):
            edge(ax, (xc + s*width/2, y_exit), (xc + s*width/2, top))
        flow(ax, (xc, top - 0.1), (xc, y_exit + 0.2))
        sym(ax, (xc + width/2 + 0.2, top - 0.25), "V_e", ha="left", size="small")
        y = y_exit + 0.4        # the width, clear of the line at the exit
        dim(ax, (xc - width/2, y), (xc + width/2, y), 0, arrows="outside")
        sym(ax, (xc + width/2 + 0.55, y), size, ha="left", size="small")

    for xc, name, size in ((2.7, "round nozzle", "D"), (7.1, "slot", "W")):
        yp, ye, wd = 1.3, 3.4, 0.5
        box(ax, xc - 1.7, yp - 0.22, 3.4, 0.22, fc=fs.FLUID["hot"], ec=fs.INK, z=2)
        nozzle(xc, ye, wd, size)
        for s in (-1, 1):
            turn = _bend((0.16, yp + 1.15), (0.16, yp + 0.5), (0.45, yp + 0.15), (1.05, yp + 0.15))
            xs = xc + s*np.concatenate([np.full(12, 0.16), turn[1:, 0], np.linspace(1.08, 1.6, 9)])
            ys = np.concatenate([np.linspace(ye - 0.15, yp + 1.18, 12), turn[1:, 1], np.full(9, yp + 0.15)])
            stream(ax, xs, ys)
        dim(ax, (xc - 1.7, yp), (xc - 1.7, ye), 0.45, "H")
        dash(ax, (xc - 2.3, ye), (xc - wd/2, ye))
        note(ax, (xc, 5.25), name, color=fs.INK)
    dim(ax, (2.7, 1.08), (4.0, 1.08), -0.4, "r")
    dim(ax, (7.1, 1.08), (8.4, 1.08), -0.4, "x")
    dim(ax, (5.8, 1.08), (7.1, 1.08), -0.4, "x")
    c, R, ye = (11.4, 1.6), 0.95, 3.7
    disk(ax, c, R, fc=fs.FLUID["hot"])
    nozzle(c[0], ye, 0.4, "W")
    for s in (-1, 1):
        # down the jet, then around the cylinder a constant distance from it
        a, off = np.radians(np.linspace(48, -28, 24)), R + 0.2
        on = off*np.array([math.cos(a[0]), math.sin(a[0])])
        along = np.array([math.sin(a[0]), -math.cos(a[0])])
        turn = _bend((0.13, R + 0.85), (0.13, R + 0.4), on - 0.5*along, on)
        xs = c[0] + s*np.concatenate([np.full(8, 0.13), turn[1:, 0], off*np.cos(a[1:])])
        ys = np.concatenate([np.linspace(ye - 0.15, c[1] + R + 0.87, 8), c[1] + turn[1:, 1], c[1] + off*np.sin(a[1:])])
        ax.plot(xs[:-7], ys[:-7], color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4, solid_capstyle="round")
        fs.flow_arrow(ax, (xs[-8], ys[-8]), (xs[-1], ys[-1]), bend=-0.1*s)     # its head follows the surface
    dim(ax, (c[0] - 1.6, c[1] + R), (c[0] - 1.6, ye), 0.3, "H")
    dash(ax, (c[0] - 1.75, ye), (c[0] - 0.2, ye))
    dash(ax, (c[0] - 1.75, c[1] + R), (c[0], c[1] + R))
    dim(ax, (c[0] - R, c[1] - 0.2), (c[0] + R, c[1] - 0.2), 0, "D", label_pad=0.25, label_side=-1)
    arc(ax, c, R - 0.2, 50, 90)
    sym(ax, (c[0] + 0.32, c[1] + 0.38), "s", size="small")
    note(ax, (c[0], 5.25), "slot over a cylinder", color=fs.INK)


@figure("heat_transfer", 11.6, 6.0)
def heat_pipe(ax):
    """A heat pipe in section: the evaporator, adiabatic section and condenser, the wick of inner radius r_v against the wall of inner radius r_i, vapor flowing along the core and liquid returning in the wick"""
    x0, x1, yc, ri, rv = 1.0, 9.6, 3.0, 1.0, 0.62
    xe, xa = x0 + 2.4, x0 + 5.8
    box(ax, x0, yc - ri, x1 - x0, 2*ri, fc="white", ec=fs.INK, z=1)
    for y in (yc + rv, yc - ri):
        box(ax, x0, y, x1 - x0, ri - rv, z=2)
    for y in (yc + rv, yc - rv):
        thin(ax, (x0, y), (x1, y))
    centerline(ax, (x0 - 0.3, yc), (x1 + 0.3, yc))
    for x in (xe, xa):
        dash(ax, (x, yc - ri - 0.75), (x, yc + ri + 0.15), z=5)
    for k in range(3):
        heat(ax, (x0 + 0.6 + 0.6*k, yc + ri + 1.0), (x0 + 0.6 + 0.6*k, yc + ri + 0.12), width=0.1)
        heat(ax, (xa + 1.3 + 0.6*k, yc + ri + 0.12), (xa + 1.3 + 0.6*k, yc + ri + 1.0), width=0.1)
    note(ax, (x0 + 1.2, yc + ri + 1.4), "evaporator, heat in")
    note(ax, ((xe + xa)/2, yc + ri + 1.4), "adiabatic section")
    note(ax, (xa + 1.9, yc + ri + 1.4), "condenser, heat out")
    flow(ax, (x0 + 1.7, yc + 0.28), (x1 - 2.2, yc + 0.28))
    note(ax, ((x0 + x1)/2, yc + 0.5), "vapor")
    flow(ax, (x1 - 2.2, yc - (ri + rv)/2), (x0 + 1.7, yc - (ri + rv)/2))
    note(ax, ((x0 + x1)/2, yc - 0.35), "liquid returns in the wick")
    dim(ax, (x1, yc), (x1, yc + rv), -0.4, "r_v")
    dim(ax, (x1, yc), (x1, yc + ri), -1.0, "r_i")
    dim(ax, (x0, yc - ri), (xe, yc - ri), -0.5, "L_e")
    dim(ax, (xe, yc - ri), (xa, yc - ri), -0.5, "L_a")
    dim(ax, (xa, yc - ri), (x1, yc - ri), -0.5, "L_c")
    dim(ax, (x0, yc - ri), (x1, yc - ri), -1.15, "L_t")


@figure("heat_transfer", 9.8, 6.4)
def phase_change_front(ax):
    """A layer of thickness X that has frozen (or melted) on a surface, with the front at the melting temperature T_m: the surface is held at T_s or exchanges heat with a fluid at T_inf, and the rest of the body is at T_m or on its way from T_i"""
    from scipy.special import erf
    xs0, X, x1, yb, h = 2.0, 2.9, 8.8, 1.0, 1.9
    box(ax, xs0, yb, X, h, fc=fs.FLUID["cold"])
    box(ax, xs0 + X, yb, x1 - xs0 - X, h, fc=fs.FLUID["neutral"])
    edge(ax, (xs0, yb - 0.1), (xs0, yb + h + 0.1))
    thin(ax, (xs0, yb), (x1, yb))
    thin(ax, (xs0, yb + h), (x1, yb + h))
    note(ax, (xs0 + X/2, yb + h/2), "new phase")
    note(ax, (xs0 + X + 1.6, yb + h/2), "first phase")
    heat(ax, (xs0 - 0.15, yb + h/2 + 0.3), (xs0 - 1.1, yb + h/2 + 0.3))
    sym(ax, (xs0 - 0.65, yb + 0.35), r"h,\ T_\infty", size="small")
    dim(ax, (xs0, yb), (xs0 + X, yb), -0.4, "X")
    y0 = yb + h + 0.7
    Ts, Tm, Ti = y0 + 0.45, y0 + 1.15, y0 + 1.9
    vector(ax, (xs0, y0), (x1 + 0.4, y0), lw=fs.LW["thin"])
    vector(ax, (xs0, y0), (xs0, y0 + 2.45), lw=fs.LW["thin"])
    sym(ax, (x1 + 0.6, y0), "x", ha="left", size="small")
    sym(ax, (xs0 - 0.25, y0 + 2.4), "T", ha="right", size="small")
    xa = np.linspace(xs0, xs0 + X, 30)
    xb = np.linspace(xs0 + X, x1, 50)
    ax.plot(xa, Ts + (Tm - Ts)*erf(0.9*(xa - xs0)/X)/erf(0.9), color=fs.ROLE["heat"], lw=fs.LW["data"], zorder=4)
    ax.plot(xb, Tm + (Ti - Tm)*erf((xb - xs0 - X)/2.4), color=fs.ROLE["heat"], lw=fs.LW["data"], zorder=4)
    point(ax, (xs0 + X, Tm))
    dash(ax, (xs0, Tm), (xs0 + X, Tm))
    dash(ax, (xs0, Ti), (x1, Ti))
    dash(ax, (xs0 + X, yb), (xs0 + X, Tm), z=5)
    for y, s in ((Ts, "T_s"), (Tm, "T_m"), (Ti, "T_i")):
        sym(ax, (xs0 - 0.25, y), s, ha="right", size="small")
    note(ax, (xs0 + X + 0.2, Tm - 0.3), "front", ha="left")

def _radial_wall(ax, c, r1=0.55, r2=1.25):
    disk(ax, c, r2, fc=MEDIUM, ec=COLD, lw=2.4)
    disk(ax, c, r1, fc="white", ec=HOT, lw=2.4)
    p1 = (c[0] + r1*math.cos(math.radians(50)), c[1] + r1*math.sin(math.radians(50)))
    p2 = (c[0] + r2*math.cos(math.radians(215)), c[1] + r2*math.sin(math.radians(215)))
    vector(ax, c, p1, color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, c, p2, color=fs.INK2, lw=fs.LW["thin"])
    point(ax, c, r=0.04)
    sym(ax, (c[0] - 0.02, c[1] + 0.3), "r_1", ha="right", size="small")
    sym(ax, (c[0] - 0.75, c[1] - 0.2), "r_2", size="small")
    sym(ax, (c[0] + 0.25, c[1] - 0.28), "T_1", size="small")
    sym(ax, (c[0] + 1.2, c[1] + 1.0), "T_2", ha="left", size="small")


@figure("heat_transfer", 11.8, 4.4)
def conduction_walls(ax):
    """A plane wall of thickness L and area A, and cylindrical (length L) and spherical walls between radii r_1 and r_2, their surfaces at T_1 and T_2"""
    for k, name in enumerate(("plane wall", "cylindrical wall", "spherical wall")):
        panel(ax, 0.2 + 3.85*k, 0.2, 3.7, 4.0, name)
    x, y, L, h = 1.55, 1.05, 1.0, 2.3
    box(ax, x, y, L, h, fc=MEDIUM)
    edge(ax, (x, y), (x, y + h), color=HOT)
    edge(ax, (x + L, y), (x + L, y + h), color=COLD)
    sym(ax, (x - 0.3, y + h/2), "T_1", ha="right")
    sym(ax, (x + L + 0.3, y + h/2), "T_2", ha="left")
    vector(ax, (x, y + h - 0.4), (x + 0.6, y + h - 0.4), lw=fs.LW["thin"])
    sym(ax, (x + 0.78, y + h - 0.4), "x", size="small")
    sym(ax, (x + L/2, y + 0.55), "A", size="small")
    dim(ax, (x, y), (x + L, y), -0.3, "L")
    _radial_wall(ax, (5.9, 2.25))
    note(ax, (5.9, 0.5), "length $L$ into the page")
    _radial_wall(ax, (9.75, 2.25))


@figure("heat_transfer", 12.4, 5.0)
def fin_profiles(ax):
    """Fin profiles: a straight fin of thickness t at its base, length L and width w (rectangular, triangular or parabolic profile); an annular fin of thickness t from radius r_1 to r_2 on a tube; a pin fin of diameter D and length L"""
    metal = fs.MATERIALS["metal"]["fill"]
    # a straight fin, in profile
    x, yc, L, t = 1.0, 2.7, 2.6, 0.8
    solid(ax, x - 0.4, 1.3, 0.4, 2.8)
    box(ax, x, yc - t/2, L, t, fc=metal, ec=fs.INK, z=2)
    for s in (1, -1):
        thin(ax, (x, yc + s*t/2), (x + L, yc), ls=(0, (4, 3)), z=4)
        u = np.linspace(0, 1, 30)
        ax.plot(x + L*u, yc + s*t/2*(1 - u)**2, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (1, 2)), zorder=4)
    dim(ax, (x + L, yc - t/2), (x + L, yc + t/2), -0.3, "t")
    dim(ax, (x, yc - t/2), (x + L, yc - t/2), -0.55, "L")
    note(ax, (2.3, 4.5), "straight fin, in profile", color=fs.INK)
    note(ax, (2.5, 1.0), "rectangular, triangular (dashed)\nor parabolic (dotted)")
    note(ax, (2.5, 0.35), "width $w$ into the page")
    # an annular fin, cut along the tube's axis
    xa, r1, r2, ta = 5.3, 0.75, 2.5, 0.42
    centerline(ax, (xa, 1.0), (xa, 4.0))
    solid(ax, xa + r1 - 0.22, 1.3, 0.22, 2.6)
    box(ax, xa + r1, yc - ta/2, r2 - r1, ta, fc=metal, ec=fs.INK, z=2)
    dim(ax, (xa + r2, yc - ta/2), (xa + r2, yc + ta/2), -0.3, "t")
    dim(ax, (xa, yc - ta/2), (xa + r1, yc - ta/2), -0.75, "r_1")
    dim(ax, (xa, yc - ta/2), (xa + r2, yc - ta/2), -1.35, "r_2")
    note(ax, (xa + 1.4, 4.5), "annular fin, cut along the tube", color=fs.INK)
    note(ax, (xa, 0.7), "tube axis")
    # a pin fin
    xp, D, Lp = 9.6, 0.55, 2.0
    solid(ax, xp - 0.4, 1.3, 0.4, 2.8)
    box(ax, xp, yc - D/2, Lp, D, fc=metal, ec=fs.INK, z=2)
    ax.add_patch(Ellipse((xp + Lp, yc), 0.22, D, facecolor=metal, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))
    dim(ax, (xp + Lp + 0.11, yc - D/2), (xp + Lp + 0.11, yc + D/2), -0.3, "D")
    dim(ax, (xp, yc - D/2), (xp + Lp, yc - D/2), -0.55, "L")
    note(ax, (xp + 1.0, 4.5), "pin fin", color=fs.INK)


@figure("heat_transfer", 10.0, 5.2)
def fin_uniform(ax):
    """A fin of uniform cross section, area A_c and perimeter P, length L, its base at T_b, in a fluid at T_inf with convection coefficient h; x is measured from the base"""
    metal = fs.MATERIALS["metal"]["fill"]
    x, yc, L, D = 1.5, 2.6, 6.2, 0.75
    solid(ax, x - 0.6, 0.9, 0.6, 3.4)
    box(ax, x, yc - D/2, L, D, fc=metal, ec=fs.INK, z=2)
    ax.add_patch(Ellipse((x + L, yc), 0.3, D, facecolor=metal, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))
    vector(ax, (x, yc), (x + 1.7, yc), lw=fs.LW["thin"])
    sym(ax, (x + 1.9, yc), "x", size="small")
    sym(ax, (x + 0.1, yc + D/2 + 0.3), "T_b", ha="left")
    sym(ax, (x + L + 0.4, yc + 0.25), r"A_c,\ P", ha="left")
    note(ax, (x + L + 0.4, yc - 0.3), "tip", ha="left")
    for xx in (x + 2.6, x + 4.6):
        heat(ax, (xx, yc + D/2 + 0.1), (xx, yc + D/2 + 1.0))
        heat(ax, (xx, yc - D/2 - 0.1), (xx, yc - D/2 - 1.0))
    sym(ax, (x + 3.6, yc + D/2 + 1.3), r"T_\infty,\ h")
    dim(ax, (x, yc - D/2), (x + L, yc - D/2), -1.4, "L")


@figure("heat_transfer", 14.2, 4.8)
def finite_difference_nodes(ax):
    """The five nodes: each node's neighbors, its control volume (shaded), and the surface it's on"""
    d, half, cv = 0.95, 1.2, "#d9cdbf"
    names = ("interior", "internal corner, convection", "plane surface, convection", "external corner, convection", "plane surface, heat flux")
    # the quadrants of solid around each node (upper left, upper right, lower left, lower right), and where the node is in its panel
    solids = ((1, 1, 1, 1), (1, 1, 1, 0), (1, 0, 1, 0), (0, 0, 1, 0), (1, 0, 1, 0))
    centers = ((1.35, 1.75), (1.3, 1.75), (1.45, 1.75), (1.5, 2.1), (1.45, 1.75))
    offsets = {"below": (0, -0.27, "center"), "right": (0.14, 0, "left"), "left": (-0.14, 0, "right"),
               "above right": (0.14, 0.24, "left"), "below right": (0.14, -0.26, "left")}

    def name_at(p, text, where):
        dx, dy, ha = offsets[where]
        sym(ax, (p[0] + dx, p[1] + dy), text, ha=ha, size="small")

    for k, (name, quads, (cx, cy)) in enumerate(zip(names, solids, centers)):
        x0 = 0.15 + 2.8*k
        panel(ax, x0, 0.2, 2.7, 4.4, name.replace(", ", ",\n"))
        c = (x0 + cx, cy)
        for (sx, sy), on in zip(((-1, 1), (1, 1), (-1, -1), (1, -1)), quads):
            if on:
                box(ax, min(c[0], c[0] + sx*half), min(c[1], c[1] + sy*half), half, half, fc=MEDIUM)
                box(ax, min(c[0], c[0] + sx*d/2), min(c[1], c[1] + sy*d/2), d/2, d/2, fc=cv, z=1.5)
        surface = HOT if k == 4 else COLD
        if k == 1:
            edge(ax, (c[0] + half, c[1]), c, (c[0], c[1] - half), color=surface, lw=1.8)
        elif k in (2, 4):
            edge(ax, (c[0], c[1] + half), (c[0], c[1] - half), color=surface, lw=1.8)
        elif k == 3:
            edge(ax, (c[0] - half, c[1]), c, (c[0], c[1] - half), color=surface, lw=1.8)
        neighbors = [((-1, 0), "m{-}1,n", "below"), ((0, -1), "m,n{-}1", "left" if k in (1, 3) else "right")]
        if k in (0, 1):
            neighbors.append(((1, 0), "m{+}1,n", "below"))
        if k != 3:
            neighbors.append(((0, 1), "m,n{+}1", "right"))
        for (dx, dy), text, where in neighbors:
            p = (c[0] + dx*d, c[1] + dy*d)
            point(ax, p)
            name_at(p, text, where)
        point(ax, c, r=0.075)
        name_at(c, "m,n", "below right" if k in (2, 4) else "above right")
        if k in (1, 2, 3):
            sym(ax, {1: (c[0] + 0.75, c[1] - 0.85), 2: (c[0] + 0.75, c[1] + 0.5), 3: (c[0] + 0.55, c[1] + 0.9)}[k], r"T_\infty,\ h", size="small")
        if k == 4:
            heat(ax, (c[0] + 0.9, c[1]), (c[0] + 0.09, c[1]), width=0.1)
            sym(ax, (c[0] + 0.65, c[1] + 0.42), "q''_s", size="small")
        if k == 0:
            dim(ax, (c[0] - d, c[1] - half), (c[0], c[1] - half), -0.22, r"\Delta x")


@figure("heat_transfer", 10.8, 8.6)
def heat_spreaders(ax):
    """Heat spreaders with adiabatic edges and a convection coefficient h on the far side. Left, a plate a by b with a source c by d centered at (x_c, y_c); right, a disk of radius r_o with a source of radius r_s; below, the section, of one or two layers"""
    metal = fs.MATERIALS["metal"]["fill"]
    x0, y0, a, b = 1.3, 4.3, 3.8, 2.9
    box(ax, x0, y0, a, b, fc=metal, ec=fs.INK, z=1)
    sx, sy, c, d = x0 + 1.7, y0 + 1.15, 1.1, 0.8
    box(ax, sx, sy, c, d, fc=fs.FLUID["hot"], ec=fs.INK, z=2)
    cx, cy = sx + c/2, sy + d/2
    point(ax, (cx, cy), r=0.045)
    dim(ax, (sx, sy + d), (sx + c, sy + d), 0.25, "c")
    dim(ax, (sx + c, sy), (sx + c, sy + d), -0.25, "d")
    dash(ax, (cx, cy), (cx, y0))
    dash(ax, (cx, cy), (x0, cy))
    dim(ax, (x0, y0), (cx, y0), -0.35, "x_c")
    dim(ax, (x0, y0), (x0, cy), 0.35, "y_c")
    dim(ax, (x0, y0), (x0 + a, y0), -0.95, "a")
    dim(ax, (x0 + a, y0), (x0 + a, y0 + b), -0.5, "b")
    sym(ax, (x0 - 0.2, y0 - 0.2), "0", size="small")
    note(ax, (x0 + a/2, y0 + b + 0.5), "rectangular plate", color=fs.INK)
    cd, ro, rs = (8.6, y0 + b/2), 1.45, 0.5
    disk(ax, cd, ro, fc=metal)
    disk(ax, cd, rs, fc=fs.FLUID["hot"])
    dim(ax, cd, (cd[0] + rs, cd[1]), 0, "r_s", label_pad=0.22, arrows="inside")
    p = (cd[0] + ro*math.cos(math.radians(225)), cd[1] + ro*math.sin(math.radians(225)))
    dim(ax, cd, p, 0, "r_o", label_pad=0.25)
    note(ax, (cd[0], y0 + b + 0.5), "disk", color=fs.INK)
    # the section
    xs, w, yb, t2, t1 = 3.2, 5.2, 1.5, 0.45, 0.65
    box(ax, xs, yb, w, t2, fc="#cfd3d8", ec=fs.INK, z=2)
    box(ax, xs, yb + t2, w, t1, fc=metal, ec=fs.INK, z=2)
    box(ax, xs + 1.7, yb + t2 + t1, 1.2, 0.16, fc=fs.FLUID["hot"], ec=fs.INK, z=2)
    heat(ax, (xs + 2.3, yb + t2 + t1 + 1.05), (xs + 2.3, yb + t2 + t1 + 0.22))
    sym(ax, (xs + 2.6, yb + t2 + t1 + 0.7), "q", ha="left", size="small")
    sym(ax, (xs + w - 0.8, yb + t2 + t1/2), "k_1", size="small")
    sym(ax, (xs + w - 0.8, yb + t2/2), "k_2", size="small")
    dim(ax, (xs + w, yb + t2), (xs + w, yb + t2 + t1), -0.35, "t_1")
    dim(ax, (xs + w, yb), (xs + w, yb + t2), -0.35, "t_2")
    for k in range(7):
        heat(ax, (xs + 0.4 + 0.73*k, yb - 0.08), (xs + 0.4 + 0.73*k, yb - 0.7), width=0.08)
    sym(ax, (xs + w + 0.6, yb - 0.4), r"h,\ T_\infty", ha="left", size="small")
    note(ax, (xs - 0.3, yb + t2 + t1 - 0.2), "section", ha="right", color=fs.INK)
    note(ax, (xs - 0.3, yb + 0.2), "adiabatic edges", ha="right")


@figure("heat_transfer", 11.6, 4.8)
def semi_infinite_solid(ax):
    """A semi-infinite solid initially at T_i; from t = 0 its surface (x = 0) is held at T_s, receives a flux q''_o, or is exposed to a fluid at T_inf with coefficient h"""
    for k, name in enumerate(("constant temperature", "constant heat flux", "convection")):
        x0, ys = 0.4 + 3.8*k, 2.9
        box(ax, x0, 0.4, 3.2, ys - 0.4, fc=MEDIUM)
        edge(ax, (x0, ys), (x0 + 3.2, ys))
        vector(ax, (x0 + 0.5, ys), (x0 + 0.5, ys - 1.2), lw=fs.LW["thin"])
        sym(ax, (x0 + 0.72, ys - 1.1), "x", size="small")
        sym(ax, (x0 + 2.2, 1.0), "T_i")
        note(ax, (x0 + 1.6, 4.45), name, color=fs.INK)
        if k == 0:
            sym(ax, (x0 + 1.6, ys + 0.35), "T_s")
            note(ax, (x0 + 3.1, ys - 0.25), "$x = 0$", ha="right")
        elif k == 1:
            for j in range(3):
                heat(ax, (x0 + 1.0 + 0.6*j, ys + 0.95), (x0 + 1.0 + 0.6*j, ys + 0.1), width=0.1)
            sym(ax, (x0 + 2.55, ys + 0.6), "q''_o", ha="left")
        else:
            flow(ax, (x0 + 0.5, ys + 0.45), (x0 + 2.7, ys + 0.45))
            sym(ax, (x0 + 1.6, ys + 0.85), r"T_\infty,\ h")


@figure("heat_transfer", 15.4, 4.8)
def semi_infinite_more(ax):
    """More starts for a semi-infinite solid: an energy pulse at its surface, a surface temperature that rises steadily, a layer at the surface that starts warmer than the rest, and the solid outside a spherical cavity"""
    names = ("energy pulse", "rising surface temperature", "a warmer layer", "spherical cavity")
    for k, name in enumerate(names):
        x0, ys = 0.4 + 3.8*k, 2.9
        note(ax, (x0 + 1.6, 4.45), name, color=fs.INK)
        if k == 3:
            box(ax, x0, 0.4, 3.2, 3.6, fc=MEDIUM)
            c, ro = (x0 + 1.6, 2.2), 0.7
            disk(ax, c, ro, fc="white")
            vector(ax, c, (c[0] + 1.35, c[1] + 0.55), lw=fs.LW["thin"])
            sym(ax, (c[0] + 1.3, c[1] + 0.85), "r", size="small")
            dim(ax, c, (c[0], c[1] - ro), 0, "r_o", label_pad=0.22)
            sym(ax, (x0 + 0.5, 0.8), "T_i")
            continue
        box(ax, x0, 0.4, 3.2, ys - 0.4, fc=MEDIUM)
        if k == 2:
            a = 0.8
            box(ax, x0, ys - a, 3.2, a, fc=fs.FLUID["hot"], z=2)
            dash(ax, (x0, ys - a), (x0 + 3.2, ys - a), z=3)
            dim(ax, (x0 + 2.9, ys), (x0 + 2.9, ys - a), 0, "a", label_pad=-0.2)
            sym(ax, (x0 + 1.75, ys - a/2), r"T_i + \Delta T", size="small")
            note(ax, (x0 + 1.6, ys + 0.3), "insulated")
        edge(ax, (x0, ys), (x0 + 3.2, ys))
        vector(ax, (x0 + 0.5, ys), (x0 + 0.5, ys - 1.2), lw=fs.LW["thin"])
        sym(ax, (x0 + 0.72, ys - 1.1), "x", size="small")
        sym(ax, (x0 + 2.2, 1.0), "T_i")
        if k == 0:
            for j in range(3):
                heat(ax, (x0 + 1.0 + 0.6*j, ys + 0.75), (x0 + 1.0 + 0.6*j, ys + 0.1), width=0.1)
            sym(ax, (x0 + 2.55, ys + 0.5), "E''_s", ha="left")
        elif k == 1:
            sym(ax, (x0 + 1.6, ys + 0.38), r"T_i + b\,t")


@figure("heat_transfer", 12.6, 3.9)
def half_space_sources(ax):
    """Heat sources on the surface of a body much larger than they are, the rest of the surface insulated: a disk, an ellipse, a rectangle and a regular polygon"""
    hot, y = fs.FLUID["hot"], 2.15
    box(ax, 0.2, 0.75, 12.2, 2.9, fc=MEDIUM)
    # a disk of radius a
    c = (1.7, y)
    disk(ax, c, 1.0, fc=hot)
    point(ax, c, r=0.04)
    dim(ax, c, (c[0] + 1.0, c[1]), 0, "a", label_pad=0.2)
    note(ax, (c[0], 0.4), "disk")
    # an ellipse of semi-axes a and b
    c = (4.75, y)
    ax.add_patch(Ellipse(c, 2.7, 1.5, facecolor=hot, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))
    point(ax, c, r=0.04)
    dim(ax, c, (c[0] + 1.35, c[1]), 0, "a", label_pad=0.2)
    dim(ax, c, (c[0], c[1] + 0.75), 0, "b", label_pad=0.2)
    note(ax, (c[0], 0.4), "ellipse")
    # a rectangle 2a by 2b
    c, a, b = (8.0, y), 1.25, 0.7
    box(ax, c[0] - a, c[1] - b, 2*a, 2*b, fc=hot, ec=fs.INK, z=3)
    dim(ax, (c[0] - a, c[1] - b), (c[0] + a, c[1] - b), -0.3, "2a")
    dim(ax, (c[0] + a, c[1] - b), (c[0] + a, c[1] + b), -0.3, "2b")
    note(ax, (c[0], 0.4), "rectangle")
    # a regular polygon, here with six sides
    c, ri, n = (11.1, y), 0.9, 6
    ro = ri/math.cos(math.pi/n)
    corners = [(c[0] + ro*math.cos(2*math.pi*j/n), c[1] + ro*math.sin(2*math.pi*j/n)) for j in range(n)]
    poly(ax, corners, fc=hot, ec=fs.INK, z=3)
    point(ax, c, r=0.04)
    middle = (c[0] + ri*math.cos(math.pi/n), c[1] + ri*math.sin(math.pi/n))
    dim(ax, c, middle, 0, "r_i", label_pad=0.22)
    note(ax, (c[0], 0.4), "polygon of N sides")


@figure("heat_transfer", 11.8, 4.6)
def symmetric_solids(ax):
    """A plane wall of thickness 2L, x measured from its midplane, and a long cylinder and a sphere of radius r_o, r measured from the center, in a fluid at T_inf with coefficient h"""
    for k, name in enumerate(("plane wall", "long cylinder", "sphere")):
        x0 = 0.2 + 3.85*k
        panel(ax, x0, 0.2, 3.7, 4.2, name)
        sym(ax, (x0 + 0.3, 3.45), r"T_\infty", ha="left", size="small")
        sym(ax, (x0 + 3.4, 3.45), "h", ha="right", size="small")
        c = (x0 + 1.85, 1.95)
        if k == 0:
            L = 0.65
            box(ax, c[0] - L, 0.6, 2*L, 2.7, fc=MEDIUM, ec=fs.INK, z=2)
            centerline(ax, (c[0], 0.45), (c[0], 3.45))
            vector(ax, (c[0], 2.5), (c[0] + 0.42, 2.5), lw=fs.LW["thin"])
            sym(ax, (c[0] + 0.3, 2.75), "x", size="small")
            dim(ax, (c[0], 1.0), (c[0] + L, 1.0), 0, "L", label_pad=0.22)
            sym(ax, (c[0] - 0.33, 1.9), "T_i", size="small")
        else:
            ro = 1.2
            disk(ax, c, ro, fc=MEDIUM)
            if k == 2:
                ax.add_patch(Ellipse(c, 2*ro, 0.55, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=4))
            point(ax, c, r=0.045)
            a = math.radians(-45)
            dim(ax, c, (c[0] + ro*math.cos(a), c[1] + ro*math.sin(a)), 0, "r_o", label_pad=0.24, label_side=-1)
            b = math.radians(75)
            vector(ax, c, (c[0] + 0.7*math.cos(b), c[1] + 0.7*math.sin(b)), color=fs.INK2, lw=fs.LW["thin"])
            sym(ax, (c[0] + 0.38, c[1] + 0.58), "r", size="small")
            sym(ax, (c[0] - 0.6, c[1] - 0.45), "T_i", size="small")


@figure("heat_transfer", 8.0, 6.2)
def horizontal_cylinder_free_convection(ax):
    """Free convection from a long horizontal cylinder of diameter D at T_s in still fluid at T_inf, in cross section (a hot cylinder shown): the boundary layer leaves the top as a plume, and Ra_D uses the diameter D"""
    c, r = (3.4, 2.2), 0.95
    disk(ax, c, r, fc=fs.FLUID["hot"])
    # the layer thickens from the bottom, smoothly on both sides of it, and turns into the plume above
    a = np.linspace(0, np.radians(125), 90)
    R = r + 0.14 + 0.05*a**2
    layer = np.column_stack([R*np.sin(a), -R*np.cos(a)])
    leaving = (layer[-1] - layer[-2])/np.hypot(*(layer[-1] - layer[-2]))
    top = np.array([0.34, 2.25])
    neck = _bend(layer[-1], layer[-1] + 0.7*leaving, top - (0, 0.85), top, 60)
    u = np.linspace(0, 1, 30)
    plume = np.column_stack([top[0] + 0.06*u**2, top[1] + 1.35*u])
    side = np.concatenate([layer, neck[1:], plume[1:]])
    for s in (1, -1):
        ax.plot(c[0] + s*side[:, 0], c[1] + side[:, 1], color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    flow(ax, (c[0], c[1] + 1.5), (c[0], c[1] + 3.4))
    for s in (1, -1):
        flow(ax, (c[0] + s*2.6, c[1] - 0.9), (c[0] + s*1.45, c[1] - 0.35))
    dim(ax, (c[0] - r, c[1]), (c[0] + r, c[1]), 0, "D", label_pad=0.28)
    sym(ax, (c[0], c[1] - 0.5), "T_s", size="small")
    note(ax, (6.0, 3.9), r"$T_\infty$, still", color=fs.INK)
    vector(ax, (6.6, 5.6), (6.6, 4.6))
    sym(ax, (6.85, 5.1), "g", ha="left", size="small")


@figure("heat_transfer", 11.4, 5.2)
def horizontal_plate_free_convection(ax):
    """Free convection from a horizontal plate at T_s in still fluid at T_inf: a hot surface facing up (or a cold one facing down) sends a plume up from the middle; a hot surface facing down (or a cold one facing up) sends the fluid out under the plate and up past its edges"""
    t = np.linspace(0, 1, 30)
    # hot surface facing up
    x0, w, y = 0.6, 4.0, 2.0
    solid(ax, x0, y - 0.25, w, 0.25)
    edge(ax, (x0, y), (x0 + w, y), color=HOT)
    xm = x0 + w/2
    for s in (1, -1):
        # in along the plate, then a smooth turn up into the plume
        turn = _bend((1.7, y + 0.4), (0.75, y + 0.4), (0.22, y + 0.75), (0.22, y + 1.75))
        stream(ax, xm + s*np.concatenate([np.linspace(2.3, 1.72, 12), turn[:, 0], np.full(12, 0.22)]),
               np.concatenate([np.full(12, y + 0.4), turn[:, 1], np.linspace(y + 1.78, y + 2.6, 12)]))
    sym(ax, (x0 + w + 0.2, y - 0.05), "T_s", ha="left", size="small")
    note(ax, (xm, 0.95), "hot surface facing up", color=fs.INK)
    note(ax, (xm, 0.5), "(or cold facing down)")
    # hot surface facing down
    x0, y = 6.8, 3.4
    solid(ax, x0, y, w, 0.25)
    edge(ax, (x0, y), (x0 + w, y), color=HOT)
    xm = x0 + w/2
    for s in (1, -1):
        xs = np.concatenate([np.full(10, xm + s*0.25), xm + s*(0.25 + 0.5*(1 - np.cos(t*np.pi/2))), np.linspace(xm + s*0.75, xm + s*1.9, 10),
                             xm + s*(1.9 + 0.4*np.sin(t*np.pi/2)), np.full(10, xm + s*2.3)])
        ys = np.concatenate([np.linspace(1.5, y - 0.9, 10), y - 0.9 + 0.6*np.sin(t*np.pi/2), np.full(10, y - 0.3),
                             y - 0.3 + 0.4*(1 - np.cos(t*np.pi/2)), np.linspace(y + 0.1, y + 1.4, 10)])
        stream(ax, xs, ys)
    sym(ax, (x0 + w + 0.25, y - 0.35), "T_s", ha="left", size="small")
    note(ax, (xm, 0.95), "hot surface facing down", color=fs.INK)
    note(ax, (xm, 0.5), "(or cold facing up)")
    note(ax, (5.7, 4.85), r"$T_\infty$, still", color=fs.INK)
    vector(ax, (5.7, 4.45), (5.7, 3.45))
    sym(ax, (5.95, 3.95), "g", ha="left", size="small")


@figure("heat_transfer", 10.0, 4.8)
def horizontal_plate_length(ax):
    """The length in Ra_L is L = A_s/P, the surface area over the perimeter: a*b/(2*(a + b)) for an a by b rectangle, D/4 for a disk"""
    note(ax, (5.0, 4.35), "$L = A_s/P$: the surface's area over its perimeter, seen from above", color=fs.INK)
    box(ax, 1.0, 1.9, 3.4, 1.7, fc=fs.FLUID["hot"], ec=fs.INK, z=2)
    dim(ax, (1.0, 1.9), (4.4, 1.9), -0.35, "a")
    dim(ax, (4.4, 1.9), (4.4, 3.6), -0.4, "b")
    sym(ax, (2.7, 0.55), r"L = \dfrac{ab}{2(a + b)}", size="small")
    c = (7.6, 2.75)
    disk(ax, c, 1.0, fc=fs.FLUID["hot"])
    dim(ax, (c[0] - 1.0, c[1]), (c[0] + 1.0, c[1]), 0, "D", label_pad=0.28)
    sym(ax, (c[0], 0.55), r"L = D/4", size="small")


@figure("heat_transfer", 7.4, 6.4)
def vertical_plate_free_convection(ax):
    """Free convection from a vertical plate of height L at T_s in still fluid at T_inf (a hot plate shown): the boundary layer thickens as it rises, and Ra_L uses the height L"""
    x, y0, L = 2.6, 0.8, 4.6
    solid(ax, x - 0.25, y0, 0.25, L)
    edge(ax, (x, y0), (x, y0 + L), color=HOT)
    s = np.linspace(0, 1, 80)       # even steps across the layer keep its start smooth
    ax.plot(x + 1.45*s, y0 + L*s**2, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    for yy, d in ((y0 + 1.2, 0.3), (y0 + 3.1, 0.45)):
        flow(ax, (x + d, yy), (x + d, yy + 0.9))
    for yy in (y0 + 0.9, y0 + 2.3, y0 + 3.7):
        flow(ax, (x + 3.2, yy), (x + 1.45*((yy - y0)/L)**0.5 + 0.25, yy))
    dim(ax, (x - 0.25, y0), (x - 0.25, y0 + L), 0.5, "L")
    sym(ax, (x - 0.12, y0 + L + 0.35), "T_s")
    note(ax, (5.5, 0.6), r"$T_\infty$, still", color=fs.INK)
    vector(ax, (6.6, 5.6), (6.6, 4.6))
    sym(ax, (6.85, 5.1), "g", ha="left", size="small")


@figure("heat_transfer", 8.4, 6.6)
def inclined_plate_free_convection(ax):
    """Free convection from a hot plate tilted by theta from the vertical: the boundary layer on its lower surface stays attached, the one on its upper surface breaks away as the tilt grows, and the component of gravity along the plate, g cos theta, drives both"""
    tilt = math.radians(35)
    foot, L, t = np.array([2.8, 1.6]), 4.6, 0.22
    along = np.array([math.sin(tilt), math.cos(tilt)])          # up the plate
    out = np.array([-math.cos(tilt), math.sin(tilt)])           # normal, on the upper side
    top = foot + L*along
    slope = 90 - math.degrees(tilt)
    poly(ax, [foot, top, top - t*out, foot - t*out], fc=fs.MATERIALS["metal"]["fill"], ec=fs.INK, z=2)
    edge(ax, tuple(foot), tuple(top), color=HOT)
    edge(ax, tuple(foot - t*out), tuple(top - t*out), color=HOT)
    s = np.linspace(0, 1, 50)
    # the lower surface: an attached boundary layer that thickens up the plate
    under = foot - t*out + np.outer(s*L, along) - np.outer(0.75*s**0.5, out)
    ax.plot(under[:, 0], under[:, 1], color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    for at in (0.3, 0.65):
        a = foot - (t + 0.3)*out + at*L*along
        flow(ax, tuple(a), tuple(a + 0.8*along))
    note(ax, tuple(foot + 0.5*L*along - (t + 1.2)*out), "stays attached", color=fs.INK, rotation=slope)
    # the upper surface: the layer leaves the plate part of the way up
    over = foot + np.outer(s[:26]*L, along) + np.outer(0.55*s[:26]**0.5, out)
    ax.plot(over[:, 0], over[:, 1], color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    a = foot + 0.28*out + 0.2*L*along
    flow(ax, tuple(a), tuple(a + 0.8*along))
    for at in (0.58, 0.86):
        a = foot + 0.35*out + at*L*along
        flow(ax, tuple(a), tuple(a + np.array([-0.2, 0.95])))
    note(ax, tuple(top + np.array([-2.3, 0.45])), "breaks away", color=fs.INK)
    # the tilt, from the vertical: shown below the plate's foot, clear of the flow
    dash(ax, tuple(foot), (foot[0], foot[1] - 1.15))
    dash(ax, tuple(foot), tuple(foot - 1.25*along))
    ax.add_patch(Arc(tuple(foot), 1.8, 1.8, theta1=270 - math.degrees(tilt), theta2=270, color=fs.INK2,
                     lw=fs.LW["thin"], zorder=4))
    mid = math.radians(270 - math.degrees(tilt)/2)
    sym(ax, (foot[0] + 1.18*math.cos(mid), foot[1] + 1.18*math.sin(mid)), r"\theta", size="small")
    dim(ax, tuple(foot - t*out), tuple(top - t*out), -1.75, "L")
    sym(ax, tuple(top + np.array([0.3, 0.1])), "T_s", ha="left")
    note(ax, (7.3, 6.0), r"$T_\infty$, still", color=fs.INK)
    # gravity, and its component along the plate
    g0 = np.array([1.7, 6.0])
    part = g0 - 1.5*math.cos(tilt)*along
    vector(ax, tuple(g0), tuple(g0 + np.array([0, -1.5])))
    sym(ax, (g0[0] + 0.22, g0[1] - 0.85), "g", ha="left", size="small")
    vector(ax, tuple(g0), tuple(part), color=fs.INK2)
    dash(ax, tuple(g0 + np.array([0, -1.5])), tuple(part))
    sym(ax, (part[0] - 0.1, part[1] - 0.32), r"g\cos\theta", size="small")


@figure("heat_transfer", 7.0, 4.8)
def cavity(ax):
    """A cavity of inside area A_i and emissivity epsilon behind a flat opening of area A_o"""
    x0, w, ytop = 0.6, 5.8, 3.9
    box(ax, x0, 0.5, w, ytop - 0.5, fc=SOLID)
    r = 1.65
    c = (3.5, ytop - math.sqrt(r**2 - 0.72**2))      # the wall ends at the opening's edges
    half = math.degrees(math.asin(0.72/r))
    t = np.radians(np.linspace(90 + half, 450 - half, 160))
    poly(ax, list(zip(c[0] + r*np.cos(t), c[1] + r*np.sin(t))), fc="white", z=2)
    ax.plot(c[0] + r*np.cos(t), c[1] + r*np.sin(t), color=HOT, lw=2.4, zorder=5, solid_capstyle="round")
    line(ax, (x0, ytop), (c[0] - 0.72, ytop))
    line(ax, (c[0] + 0.72, ytop), (x0 + w, ytop))
    sym(ax, (c[0], ytop + 0.4), "A_o")
    sym(ax, (c[0], c[1]), r"A_i,\ \varepsilon")


@figure("heat_transfer", 8.0, 6.6)
def circle_arcs(ax):
    """A long cylinder with two isothermal arcs of its surface, of central angles alpha and beta, a gap gamma apart; the rest is adiabatic"""
    c, r = (4.0, 3.5), 2.2
    disk(ax, c, r, fc=MEDIUM, lw=fs.LW["thin"])
    arcs = ((110, 190, HOT), (-20, 42, COLD))
    for a0, a1, color in arcs:
        t = np.radians(np.linspace(a0, a1, 40))
        ax.plot(c[0] + r*np.cos(t), c[1] + r*np.sin(t), color=color, lw=3.2, zorder=5, solid_capstyle="butt")
        for a in (a0, a1):
            dash(ax, c, (c[0] + r*math.cos(math.radians(a)), c[1] + r*math.sin(math.radians(a))), z=4)
    arc(ax, c, 0.95, 110, 190)
    arc(ax, c, 0.75, 42, 110)
    arc(ax, c, 0.95, -20, 42)
    sym(ax, (c[0] - 1.15, c[1] + 0.6), r"\alpha", size="small")
    sym(ax, (c[0] + 0.25, c[1] + 1.0), r"\gamma", size="small")
    sym(ax, (c[0] + 1.25, c[1] + 0.2), r"\beta", size="small")
    sym(ax, (c[0] - 2.35, c[1] + 1.2), "T_1", ha="right")
    sym(ax, (c[0] + 2.45, c[1] + 0.45), "T_2", ha="left")
    sym(ax, (c[0], c[1] - 1.2), "k")
    note(ax, (c[0], 0.6), "adiabatic elsewhere")


@figure("heat_transfer", 8.0, 5.2)
def crossed_strings(ax):
    """Two long surfaces in cross-section, with the crossed strings c_1 and c_2 and the uncrossed strings u_1 and u_2 between their ends"""
    i1, i2, j1, j2 = (1.4, 1.3), (4.6, 1.3), (2.5, 4.3), (6.6, 3.5)
    thin(ax, i1, j1)
    thin(ax, i2, j2)
    dash(ax, i1, j2)
    dash(ax, i2, j1)
    edge(ax, i1, i2, color=HOT)
    edge(ax, j1, j2, color=COLD)
    sym(ax, (4.85, 1.3), "i", ha="left")
    sym(ax, (6.85, 3.5), "j", ha="left")
    sym(ax, (1.65, 2.85), "u_1", ha="right", size="small")
    sym(ax, (5.85, 2.35), "u_2", ha="left", size="small")
    sym(ax, (3.35, 1.85), "c_1", size="small")
    sym(ax, (3.2, 3.6), "c_2", size="small")
    dim(ax, i1, i2, -0.45, "w_i")

def _hot(ax, c, r, name=None):
    """A round boundary at the higher temperature, with what's written in it"""
    disk(ax, c, r, fc=fs.FLUID["hot"], ec=HOT, lw=1.8)
    if name:
        sym(ax, c, name, size="small")


def _cold(ax, c, r, name=None):
    disk(ax, c, r, fc=fs.FLUID["cold"], ec=COLD, lw=1.8)
    if name:
        sym(ax, c, name, size="small")


def _ground(ax, x, y, w, depth, insulated=False):
    """A medium under a flat surface, which is at the lower temperature or insulated"""
    box(ax, x, y - depth, w, depth, fc=MEDIUM)
    if insulated:
        line(ax, (x, y), (x + w, y))
        for xx in np.arange(x + 0.12, x + w, 0.24):
            thin(ax, (xx, y), (xx + 0.14, y + 0.16), z=2)
    else:
        edge(ax, (x, y), (x + w, y), color=COLD, lw=1.8)
        sym(ax, (x + 0.08, y + 0.22), "T_2", ha="left", size="small")


@figure("heat_transfer", 12.6, 9.6)
def shape_factors(ax):
    """The systems of the shape factors: each boundary at T_1 (red) or T_2 (blue), in a medium of conductivity k"""
    names = ("buried sphere", "buried horizontal cylinder", "vertical cylinder", "two cylinders", "cylinder between planes",
             "cylinder in a square", "eccentric cylinder", "edge of two walls", "corner of three walls", "disk on a surface",
             "square channel", "row of buried cylinders")
    W, H = 3.0, 3.0
    at = {}
    for k, name in enumerate(names):
        x, y = 0.2 + 3.1*(k % 4), 9.4 - 3.1*(k//4 + 1) + 0.1
        panel(ax, x, y, W, H, name)
        at[name] = (x, y)
    # buried sphere, buried horizontal cylinder
    for name in names[:2]:
        x, y = at[name]
        _ground(ax, x + 0.2, y + 2.1, 2.6, 1.9)
        c = (x + 1.3, y + 1.0)
        _hot(ax, c, 0.34, "D")
        sym(ax, (c[0] - 0.5, c[1] + 0.3), "T_1", ha="right", size="small")
        dash(ax, c, (c[0] + 1.0, c[1]))
        dim(ax, (c[0] + 0.85, c[1]), (c[0] + 0.85, y + 2.1), 0, "z", label_pad=0.22, label_side=-1)
    note(ax, (at[names[1]][0] + 1.5, at[names[1]][1] + 0.36), "length $L$ into the page")
    # vertical cylinder
    x, y = at["vertical cylinder"]
    _ground(ax, x + 0.2, y + 2.1, 2.6, 1.9)
    box(ax, x + 1.2, y + 0.9, 0.36, 1.2, fc=fs.FLUID["hot"], ec=HOT, z=3)
    sym(ax, (x + 0.95, y + 1.5), "T_1", ha="right", size="small")
    dim(ax, (x + 1.56, y + 0.9), (x + 1.56, y + 2.1), -0.35, "L")
    dim(ax, (x + 1.2, y + 0.9), (x + 1.56, y + 0.9), -0.25, "D")
    # two cylinders
    x, y = at["two cylinders"]
    box(ax, x + 0.2, y + 0.2, 2.6, 1.9, fc=MEDIUM)
    _hot(ax, (x + 0.95, y + 1.35), 0.38, "D_1")
    _cold(ax, (x + 2.2, y + 1.35), 0.26, "D_2")
    dim(ax, (x + 0.95, y + 1.25), (x + 2.2, y + 1.25), -0.52, "w")
    note(ax, (x + 1.5, y + 2.25), "infinite medium, length $L$")
    # cylinder between planes
    x, y = at["cylinder between planes"]
    box(ax, x + 0.2, y + 0.3, 2.6, 1.9, fc=MEDIUM)
    for yy in (y + 0.3, y + 2.2):
        edge(ax, (x + 0.2, yy), (x + 2.8, yy), color=COLD, lw=1.8)
    c = (x + 1.3, y + 1.25)
    _hot(ax, c, 0.3, "D")
    dash(ax, c, (c[0] + 1.0, c[1]))
    dim(ax, (c[0] + 0.85, c[1]), (c[0] + 0.85, y + 2.2), 0, "z", label_pad=0.22, label_side=-1)
    dim(ax, (c[0] + 0.85, y + 0.3), (c[0] + 0.85, c[1]), 0, "z", label_pad=0.22, label_side=-1)
    # cylinder in a square
    x, y = at["cylinder in a square"]
    box(ax, x + 0.65, y + 0.65, 1.7, 1.7, fc=MEDIUM, ec=COLD, z=1)
    _hot(ax, (x + 1.5, y + 1.5), 0.36, "D")
    dim(ax, (x + 0.65, y + 0.65), (x + 2.35, y + 0.65), -0.25, "w")
    # eccentric cylinder
    x, y = at["eccentric cylinder"]
    c = (x + 1.5, y + 1.3)
    disk(ax, c, 1.0, fc=MEDIUM, ec=COLD, lw=1.8)
    _hot(ax, (c[0] + 0.38, c[1]), 0.24, "d")
    point(ax, c, r=0.04)
    dim(ax, (c[0], c[1] - 0.24), (c[0] + 0.38, c[1] - 0.24), -0.2, "z")
    thin(ax, (c[0], c[1] - 0.08), (c[0], c[1] - 0.32))
    sym(ax, (c[0] - 0.95, c[1] + 0.85), "D", size="small")
    # edge of two walls, corner of three walls
    for name, words in (("edge of two walls", "edge length $D$\ninto the page"), ("corner of three walls", "and a third wall\nin the page, all\nof thickness $L$")):
        x, y = at[name]
        o, t = (x + 0.45, y + 2.2), 0.5
        poly(ax, [o, (o[0] + 2.2, o[1]), (o[0] + 2.2, o[1] - t), (o[0] + t, o[1] - t), (o[0] + t, o[1] - 1.9), (o[0], o[1] - 1.9)], fc=MEDIUM)
        edge(ax, (o[0], o[1] - 1.9), o, (o[0] + 2.2, o[1]), color=COLD, lw=1.8)
        edge(ax, (o[0] + t, o[1] - 1.9), (o[0] + t, o[1] - t), (o[0] + 2.2, o[1] - t), color=HOT, lw=1.8)
        dim(ax, (o[0] + 0.95, o[1] - t), (o[0] + 0.95, o[1]), 0, "L", label_pad=0.2, label_side=-1, arrows="inside")
        note(ax, (o[0] + 1.6, o[1] - 1.3), words)
    # disk on a surface
    x, y = at["disk on a surface"]
    box(ax, x + 0.2, y + 0.2, 2.6, 1.6, fc=MEDIUM)
    thin(ax, (x + 0.2, y + 1.8), (x + 2.8, y + 1.8))
    edge(ax, (x + 1.0, y + 1.8), (x + 2.0, y + 1.8), color=HOT, lw=3)
    dim(ax, (x + 1.0, y + 1.8), (x + 2.0, y + 1.8), 0.25, "D")
    sym(ax, (x + 2.2, y + 1.55), "T_1", ha="left", size="small")
    note(ax, (x + 0.3, y + 1.55), "insulated", ha="left")
    sym(ax, (x + 1.5, y + 0.55), "T_2", size="small")
    # square channel
    x, y = at["square channel"]
    box(ax, x + 0.65, y + 0.75, 1.7, 1.7, fc=MEDIUM, ec=COLD, z=1)
    box(ax, x + 1.1, y + 1.2, 0.8, 0.8, fc="white", ec=HOT, z=2)
    dim(ax, (x + 1.1, y + 1.5), (x + 1.9, y + 1.5), 0, "w", label_pad=0.2)
    dim(ax, (x + 2.35, y + 0.75), (x + 2.35, y + 2.45), -0.25, "W")
    note(ax, (x + 1.5, y + 0.4), "length $L$ into the page")
    # row of buried cylinders
    x, y = at["row of buried cylinders"]
    _ground(ax, x + 0.2, y + 2.1, 2.6, 1.9)
    for k in range(3):
        _hot(ax, (x + 0.6 + 0.95*k, y + 1.2), 0.18)
    sym(ax, (x + 0.6, y + 0.8), "D", size="small")
    dim(ax, (x + 1.55, y + 1.2), (x + 1.55, y + 2.1), 0, "z", label_pad=0.2, label_side=-1)
    dim(ax, (x + 1.55, y + 1.2), (x + 2.5, y + 1.2), -0.5, "w")
    note(ax, (x + 0.3, y + 0.4), "infinite row", ha="left")


@figure("heat_transfer", 15.7, 6.5)
def shape_factors_more(ax):
    """More systems: spheres and disks near a surface, two spheres, a cylinder off center between planes and in triangular and hexagonal solids, confocal ellipses, and spheroids"""
    names = ("sphere near an insulated surface", "two spheres", "buried disk", "disk near an insulated surface",
             "cylinder off center between planes", "cylinder in a triangle", "cylinder in a hexagon", "confocal ellipses",
             "prolate spheroid", "oblate spheroid")
    at = {}
    for k, name in enumerate(names):
        x, y = 0.2 + 3.1*(k % 5), 6.3 - 3.1*(k//5 + 1) + 0.1
        words = name.split(" ")
        cut = len(words)//2 + 1 if len(name) > 22 else len(words)
        panel(ax, x, y, 3.0, 3.0, " ".join(words[:cut]) + ("\n" + " ".join(words[cut:]) if cut < len(words) else ""))
        at[name] = (x, y)
    far = "$T_2$ far away"
    # a sphere and a disk near an insulated surface
    for name in (names[0], names[3]):
        x, y = at[name]
        _ground(ax, x + 0.2, y + 2.0, 2.6, 1.8, insulated=True)
        c = (x + 1.3, y + 1.2)
        if "sphere" in name:
            _hot(ax, c, 0.32, "D")
        else:
            edge(ax, (c[0] - 0.5, c[1]), (c[0] + 0.5, c[1]), color=HOT, lw=3)
            dim(ax, (c[0] - 0.5, c[1]), (c[0] + 0.5, c[1]), -0.3, "D")
        sym(ax, (c[0] - 0.55, c[1] + 0.3), "T_1", ha="right", size="small")
        dash(ax, c, (c[0] + 1.0, c[1]))
        dim(ax, (c[0] + 0.85, c[1]), (c[0] + 0.85, y + 2.0), 0, "z", label_pad=0.2, label_side=-1)
        note(ax, (x + 0.3, y + 0.38), far, ha="left", color=fs.INK)
    # two spheres
    x, y = at["two spheres"]
    box(ax, x + 0.2, y + 0.2, 2.6, 2.1, fc=MEDIUM)
    _hot(ax, (x + 0.95, y + 1.4), 0.4, "D_1")
    _cold(ax, (x + 2.25, y + 1.4), 0.25, "D_2")
    sym(ax, (x + 0.45, y + 1.95), "T_1", size="small")
    sym(ax, (x + 2.55, y + 1.85), "T_2", size="small")
    dim(ax, (x + 0.95, y + 1.3), (x + 2.25, y + 1.3), -0.62, "w")
    # buried disk
    x, y = at["buried disk"]
    _ground(ax, x + 0.2, y + 2.3, 2.6, 2.1)
    c = (x + 1.3, y + 1.2)
    edge(ax, (c[0] - 0.5, c[1]), (c[0] + 0.5, c[1]), color=HOT, lw=3)
    dim(ax, (c[0] - 0.5, c[1]), (c[0] + 0.5, c[1]), -0.3, "D")
    sym(ax, (c[0] - 0.55, c[1] + 0.28), "T_1", ha="right", size="small")
    dash(ax, c, (c[0] + 1.0, c[1]))
    dim(ax, (c[0] + 0.85, c[1]), (c[0] + 0.85, y + 2.3), 0, "z", label_pad=0.2, label_side=-1)
    # cylinder off center between planes
    x, y = at["cylinder off center between planes"]
    box(ax, x + 0.2, y + 0.3, 2.2, 1.75, fc=MEDIUM)
    for yy in (y + 0.3, y + 2.05):
        edge(ax, (x + 0.2, yy), (x + 2.4, yy), color=COLD, lw=1.8)
    c = (x + 1.35, y + 1.4)
    _hot(ax, c, 0.24, "D")
    sym(ax, (c[0], c[1] - 0.5), "T_1", size="small")
    sym(ax, (x + 0.35, y + 0.52), "T_2", ha="left", size="small")
    dash(ax, c, (c[0] - 0.9, c[1]))
    dim(ax, (c[0] - 0.75, c[1]), (c[0] - 0.75, y + 2.05), 0, "z", label_pad=0.2)
    dim(ax, (x + 2.4, y + 0.3), (x + 2.4, y + 2.05), -0.22, "s")
    # cylinder in a triangle
    x, y = at["cylinder in a triangle"]
    s3 = 2.1
    tri = [(x + 1.6 - s3/2, y + 0.35), (x + 1.6 + s3/2, y + 0.35), (x + 1.6, y + 0.35 + s3*math.sqrt(3)/2)]
    poly(ax, tri, fc=MEDIUM, ec=COLD, z=1)
    _hot(ax, (x + 1.6, y + 0.35 + s3*math.sqrt(3)/6), 0.24, "D")
    dim(ax, tri[0], tri[2], 0.25, "w")
    sym(ax, (x + 2.55, y + 1.5), "T_2", size="small")
    sym(ax, (x + 1.15, y + 0.62), "T_1", size="small")
    # cylinder in a hexagon
    x, y = at["cylinder in a hexagon"]
    c, R = (x + 1.35, y + 1.25), 0.98
    t = np.radians(60*np.arange(6))
    poly(ax, list(zip(c[0] + R*np.cos(t), c[1] + R*np.sin(t))), fc=MEDIUM, ec=COLD, z=1)
    _hot(ax, c, 0.24, "D")
    dim(ax, (c[0] + R, c[1] - R*math.sqrt(3)/2), (c[0] + R, c[1] + R*math.sqrt(3)/2), -0.3, "w")
    sym(ax, (c[0] - 0.85, c[1] + 0.95), "T_2", size="small")
    sym(ax, (c[0] - 0.4, c[1] - 0.45), "T_1", size="small")
    # confocal ellipses
    x, y = at["confocal ellipses"]
    c, a2, b2, a1, b1 = (x + 1.5, y + 1.5), 1.25, 0.88, 0.95, 0.34      # a^2 - b^2 is the same for both
    ax.add_patch(Ellipse(c, 2*a2, 2*b2, facecolor=MEDIUM, edgecolor=COLD, lw=1.8, zorder=2))
    ax.add_patch(Ellipse(c, 2*a1, 2*b1, facecolor=fs.FLUID["hot"], edgecolor=HOT, lw=1.8, zorder=3))
    dim(ax, c, (c[0] + a1, c[1]), 0, "a_1", label_pad=0.18)
    dim(ax, c, (c[0], c[1] + b1), 0, "b_1", label_pad=0.22)
    dim(ax, (c[0] - a2, c[1] - b2), (c[0], c[1] - b2), -0.22, "a_2")
    sym(ax, (c[0] - 0.6, c[1] - 0.03), "T_1", size="small")
    sym(ax, (c[0] + 1.25, c[1] + 0.75), "T_2", size="small")
    # spheroids
    for name, a, b, across, along in (("prolate spheroid", 0.9, 0.36, "D", "L"), ("oblate spheroid", 0.9, 0.32, "L", "D")):
        x, y = at[name]
        box(ax, x + 0.2, y + 0.2, 2.6, 2.15, fc=MEDIUM)
        c = (x + 1.3, y + 1.2)
        ax.add_patch(Ellipse(c, 2*a, 2*b, facecolor=fs.FLUID["hot"], edgecolor=HOT, lw=1.8, zorder=3))
        centerline(ax, (c[0] - a - 0.15, c[1]), (c[0] + a + 0.15, c[1])) if name.startswith("prolate") else centerline(ax, (c[0], c[1] - b - 0.3), (c[0], c[1] + b + 0.3))
        dim(ax, (c[0] + a, c[1] - b), (c[0] + a, c[1] + b), -0.25, across)
        dim(ax, (c[0] - a, c[1] - b), (c[0] + a, c[1] - b), -0.3, along)
        sym(ax, (c[0] + 0.75, c[1] + 0.48), "T_1", size="small")
        note(ax, (x + 0.3, y + 2.1), far, ha="left", color=fs.INK)

def _P(o, x=0.0, y=0.0, z=0.0):
    """A point in space on the page: x to the right, z up, and y into the page, drawn up and to the right"""
    return (o[0] + x + 0.5*y, o[1] + z + 0.32*y)


def _surface(ax, points, hot, name=None):
    """Surface i (hot) or surface j: a tinted polygon outlined in its color, named at its middle"""
    poly(ax, points, fc=fs.FLUID["hot" if hot else "cold"], ec=HOT if hot else COLD, lw=1.6, z=3)
    if name:
        sym(ax, tuple(np.mean(np.array(points), axis=0)), name, size="small")


def _oval(ax, c, w, h, hot, name=None, dx=0.0):
    ax.add_patch(Ellipse(c, w, h, facecolor=fs.FLUID["hot" if hot else "cold"], edgecolor=HOT if hot else COLD, lw=1.6, zorder=3))
    if name:
        sym(ax, (c[0] + dx, c[1]), name, size="small")


def _radius(ax, c, r, angle, name, back=0.3):
    """A radius of a small circle: a thin line from its center, named beside it"""
    a = math.radians(angle)
    thin(ax, c, (c[0] + r*math.cos(a), c[1] + r*math.sin(a)), z=6)
    point(ax, c, r=0.035)
    sym(ax, (c[0] + (r - back)*math.cos(a) - 0.2*math.sin(a), c[1] + (r - back)*math.sin(a) + 0.2*math.cos(a)), name, size="small")


@figure("heat_transfer", 13.9, 6.9)
def view_factors_2d(ax):
    """The two-dimensional geometries, surface i to surface j, each infinitely long normal to the page"""
    names = ("parallel plates", "inclined plates", "perpendicular plates", "three-sided enclosure", "parallel cylinders",
             "cylinder and parallel strip", "plane and row of cylinders", None)
    at = []
    for k, name in enumerate(names):
        at.append((0.2 + 3.4*(k % 4), 6.8 - 3.35*(k//4 + 1)))
        panel(ax, *at[k], 3.3, 3.25, name)
    x, y = at[0]
    edge(ax, (x + 0.6, y + 0.7), (x + 2.6, y + 0.7), color=HOT)
    edge(ax, (x + 1.0, y + 2.1), (x + 2.2, y + 2.1), color=COLD)
    sym(ax, (x + 2.85, y + 0.7), "i", size="small")
    sym(ax, (x + 2.45, y + 2.1), "j", size="small")
    dash(ax, (x + 1.6, y + 0.7), (x + 1.6, y + 2.1))
    dim(ax, (x + 1.95, y + 0.7), (x + 1.95, y + 2.1), 0, "L", label_pad=0.2, label_side=-1)
    dim(ax, (x + 0.6, y + 0.7), (x + 2.6, y + 0.7), -0.28, "w_i")
    dim(ax, (x + 1.0, y + 2.1), (x + 2.2, y + 2.1), 0.22, "w_j")
    x, y = at[1]
    o, a = (x + 0.55, y + 0.8), math.radians(50)
    tip = (o[0] + 2.0*math.cos(a), o[1] + 2.0*math.sin(a))
    edge(ax, o, (o[0] + 2.0, o[1]), color=HOT)
    edge(ax, o, tip, color=COLD)
    sym(ax, (o[0] + 2.2, o[1]), "i", size="small")
    sym(ax, (tip[0] + 0.18, tip[1] + 0.1), "j", size="small")
    arc(ax, o, 0.7, 0, 50)
    sym(ax, (o[0] + 0.95, o[1] + 0.38), r"\alpha", size="small")
    sym(ax, (o[0] + 1.0, o[1] - 0.3), "w", size="small")
    sym(ax, (o[0] + 0.45, o[1] + 1.05), "w", size="small")
    note(ax, (x + 2.55, y + 1.55), "equal\nwidths")
    x, y = at[2]
    o = (x + 0.95, y + 0.8)
    edge(ax, o, (o[0] + 1.9, o[1]), color=HOT)
    edge(ax, o, (o[0], o[1] + 1.6), color=COLD)
    sym(ax, (o[0] + 2.1, o[1]), "i", size="small")
    sym(ax, (o[0], o[1] + 1.82), "j", size="small")
    dim(ax, o, (o[0] + 1.9, o[1]), -0.28, "w_i")
    dim(ax, o, (o[0], o[1] + 1.6), 0.3, "w_j")
    x, y = at[3]
    A, B, C = (x + 0.75, y + 0.75), (x + 2.85, y + 0.75), (x + 1.45, y + 2.45)
    edge(ax, C, A, color=fs.INK2)
    edge(ax, A, B, color=HOT)
    edge(ax, B, C, color=COLD)
    sym(ax, (x + 1.8, y + 0.42), r"i,\ w_i", size="small")
    sym(ax, (x + 2.62, y + 1.8), r"j,\ w_j", size="small")
    sym(ax, (x + 0.62, y + 1.75), r"k,\ w_k", size="small")
    x, y = at[4]
    ci, cj = (x + 0.83, y + 1.45), (x + 2.63, y + 1.45)
    _hot(ax, ci, 0.6)
    _cold(ax, cj, 0.42)
    _radius(ax, ci, 0.6, 135, "r_i")
    _radius(ax, cj, 0.42, 45, "r_j", back=0.2)
    dim(ax, (ci[0] + 0.6, ci[1]), (cj[0] - 0.42, cj[1]), 0, "s", label_pad=0.2)
    sym(ax, (ci[0], ci[1] - 0.85), "i", size="small")
    sym(ax, (cj[0], cj[1] - 0.68), "j", size="small")
    x, y = at[5]
    foot, c = (x + 1.15, y + 0.85), (x + 1.15, y + 2.2)
    thin(ax, (x + 0.3, foot[1]), (x + 3.1, foot[1]))
    _cold(ax, c, 0.3)
    edge(ax, (x + 1.78, foot[1]), (x + 2.95, foot[1]), color=HOT)
    dash(ax, c, foot)
    dim(ax, foot, c, 0.58, "L")
    dim(ax, foot, (x + 1.78, foot[1]), 0.25, "s_2")
    dim(ax, foot, (x + 2.95, foot[1]), -0.28, "s_1")
    _radius(ax, c, 0.3, 40, "r", back=-0.25)
    sym(ax, (c[0] + 0.55, c[1] - 0.25), "j", size="small")
    sym(ax, (x + 2.95, foot[1] + 0.25), "i", size="small")
    x, y = at[6]
    for k in range(4):
        _cold(ax, (x + 0.5 + 0.77*k, y + 1.95), 0.26)
    dim(ax, (x + 1.27, y + 1.95), (x + 2.04, y + 1.95), 0.45, "s")
    dim(ax, (x + 1.01, y + 1.95), (x + 1.53, y + 1.95), -0.45, "D")
    sym(ax, (x + 2.81, y + 1.5), "j", size="small")
    edge(ax, (x + 0.3, y + 0.75), (x + 3.0, y + 0.75), color=HOT)
    sym(ax, (x + 1.65, y + 0.45), "i", size="small")
    x, y = at[7]
    note(ax, (x + 1.65, y + 2.05), "surface $i$: red\nsurface $j$: blue", color=fs.INK)
    note(ax, (x + 1.65, y + 1.05), "each infinitely long\nnormal to the page")


@figure("heat_transfer", 7.7, 3.7)
def view_factors_2d_more(ax):
    """Plates of any widths with a common edge at the angle alpha, and parallel plates with plate j offset by a"""
    for k, name in enumerate(("plates with a common edge", "offset parallel plates")):
        panel(ax, 0.2 + 3.7*k, 0.15, 3.6, 3.4, name)
    x, y = 0.2, 0.15
    o, a = (x + 0.7, y + 0.85), math.radians(52)
    tip = (o[0] + 1.6*math.cos(a), o[1] + 1.6*math.sin(a))
    edge(ax, o, (o[0] + 2.3, o[1]), color=HOT)
    edge(ax, o, tip, color=COLD)
    dim(ax, o, (o[0] + 2.3, o[1]), -0.28, "w_i")
    dim(ax, o, tip, 0.3, "w_j")
    arc(ax, o, 0.65, 0, 52)
    sym(ax, (o[0] + 0.9, o[1] + 0.36), r"\alpha", size="small")
    sym(ax, (o[0] + 2.5, o[1]), "i", size="small")
    sym(ax, (tip[0] + 0.18, tip[1] + 0.1), "j", size="small")
    x = 3.9
    edge(ax, (x + 0.4, y + 0.85), (x + 2.0, y + 0.85), color=HOT)
    edge(ax, (x + 1.2, y + 2.1), (x + 3.0, y + 2.1), color=COLD)
    sym(ax, (x + 2.2, y + 0.85), "i", size="small")
    sym(ax, (x + 3.2, y + 2.1), "j", size="small")
    dim(ax, (x + 0.4, y + 0.85), (x + 2.0, y + 0.85), -0.28, "w_i")
    dim(ax, (x + 1.2, y + 2.1), (x + 3.0, y + 2.1), 0.22, "w_j")
    dash(ax, (x + 2.35, y + 0.85), (x + 3.0, y + 0.85))
    dim(ax, (x + 2.8, y + 0.85), (x + 2.8, y + 2.1), 0, "L", label_pad=0.2, label_side=-1)
    dash(ax, (x + 0.4, y + 0.85), (x + 0.4, y + 1.6))
    dash(ax, (x + 1.2, y + 2.1), (x + 1.2, y + 1.3))
    dim(ax, (x + 0.4, y + 1.45), (x + 1.2, y + 1.45), 0, "a", label_pad=0.2)


@figure("heat_transfer", 12.8, 4.5)
def view_factors_3d(ax):
    """Aligned parallel rectangles, coaxial parallel disks, and perpendicular rectangles with a common edge, surface i to surface j"""
    for k, name in enumerate(("aligned parallel rectangles", "coaxial parallel disks", "perpendicular rectangles")):
        panel(ax, 0.2 + 4.2*k, 0.15, 4.1, 4.2, name)
    o, X, Y, L = (1.0, 0.8), 1.9, 1.3, 1.75
    _surface(ax, [_P(o), _P(o, X), _P(o, X, Y), _P(o, 0, Y)], True, "i")
    _surface(ax, [_P(o, z=L), _P(o, X, z=L), _P(o, X, Y, L), _P(o, 0, Y, L)], False, "j")
    dash(ax, _P(o), _P(o, z=L))
    dim(ax, _P(o), _P(o, z=L), 0.3, "L")
    sym(ax, (o[0] + X/2, o[1] - 0.27), "X", size="small")
    sym(ax, (_P(o, X, Y/2)[0] + 0.25, _P(o, X, Y/2)[1] - 0.05), "Y", size="small")
    ci, cj = (6.3, 1.1), (6.3, 2.95)
    _oval(ax, ci, 2.5, 1.15, True, "i", dx=-0.7)
    _oval(ax, cj, 1.8, 0.83, False, "j", dx=-0.5)
    dash(ax, ci, cj, z=4)
    dim(ax, ci, (ci[0] + 1.25, ci[1]), 0, "r_i", label_pad=0.2, zorder=6)
    dim(ax, cj, (cj[0] + 0.9, cj[1]), 0, "r_j", label_pad=0.18, zorder=6)
    dash(ax, (cj[0] + 0.9, cj[1]), (ci[0] + 1.75, cj[1]))
    dash(ax, (ci[0] + 1.25, ci[1]), (ci[0] + 1.75, ci[1]))
    dim(ax, (ci[0] + 1.6, ci[1]), (ci[0] + 1.6, cj[1]), 0, "L", label_pad=0.2, label_side=-1)
    o, X, Y, Z = (10.1, 1.85), 1.9, 1.5, 1.6
    _surface(ax, [o, (o[0] + X, o[1]), (o[0] + X, o[1] + Z), (o[0], o[1] + Z)], False, "j")
    _surface(ax, [o, (o[0] + X, o[1]), _P((o[0] + X, o[1]), y=-Y), _P(o, y=-Y)], True, "i")
    front = _P(o, y=-Y)
    sym(ax, (front[0] + X/2, front[1] - 0.27), "X", size="small")
    sym(ax, (_P((o[0] + X, o[1]), y=-Y/2)[0] + 0.27, _P(o, y=-Y/2)[1] - 0.08), "Y", size="small")
    dim(ax, (o[0] + X, o[1]), (o[0] + X, o[1] + Z), -0.3, "Z")
    note(ax, (10.45, 0.5), "$X$: the common edge")


@figure("heat_transfer", 10.3, 4.9)
def view_factors_cylinders(ax):
    """The inside of a cylinder (its side and two ends), and two concentric cylinders of the same length with the annular ends between them"""
    panel(ax, 0.2, 0.15, 4.4, 4.6, "inside of a cylinder")
    panel(ax, 4.7, 0.15, 5.4, 4.6, "concentric cylinders")
    pale, e = "#f4f4f4", 0.34

    def can(c, r, L, color):
        box(ax, c[0] - r, c[1], 2*r, L, fc=pale, z=1)
        ax.add_patch(Ellipse(c, 2*r, 2*r*e, facecolor=pale, edgecolor="none", zorder=1))
        ax.add_patch(Arc(c, 2*r, 2*r*e, theta1=180, theta2=360, color=color, lw=fs.LW["outline"], zorder=2))
        ax.add_patch(Arc(c, 2*r, 2*r*e, theta1=0, theta2=180, color=color, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=2))
        ax.add_patch(Ellipse((c[0], c[1] + L), 2*r, 2*r*e, facecolor="white", edgecolor=color, lw=fs.LW["outline"], zorder=2))
        for s in (-1, 1):
            line(ax, (c[0] + s*r, c[1]), (c[0] + s*r, c[1] + L), color=color, z=2)

    c, r, L = (2.1, 1.2), 1.15, 2.1
    can(c, r, L, fs.INK)
    note(ax, (c[0], c[1] + L), "end", color=fs.INK)
    note(ax, (c[0], c[1] + L/2 + 0.1), "side", color=fs.INK)
    note(ax, (c[0] - 0.55, c[1] - 0.02), "end", color=fs.INK)
    dim(ax, c, (c[0] + r, c[1]), 0, "r", label_pad=0.17, zorder=6)
    dim(ax, (c[0] + r, c[1]), (c[0] + r, c[1] + L), -0.35, "L")
    c, r1, r2, L = (7.1, 1.8), 0.45, 1.3, 1.8
    can(c, r2, L, COLD)
    ax.add_patch(Ellipse((c[0], c[1] + L), 2*r1, 2*r1*e, facecolor=fs.FLUID["hot"], edgecolor=HOT, lw=fs.LW["outline"], zorder=5))
    ax.add_patch(Ellipse(c, 2*r1, 2*r1*e, facecolor="none", edgecolor=HOT, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=5))
    for s in (-1, 1):
        line(ax, (c[0] + s*r1, c[1]), (c[0] + s*r1, c[1] + L), color=HOT, lw=fs.LW["thin"], ls=(0, (4, 3)), z=5)
    note(ax, (c[0], c[1] + L/2), "inner", color=fs.INK)
    note(ax, (c[0] + 0.9, c[1] + L/2 + 0.3), "outer", color=fs.INK)
    thin(ax, (c[0] + 0.8, c[1] + L + 0.05), (c[0] + 1.7, c[1] + L + 0.55))
    note(ax, (c[0] + 1.95, c[1] + L + 0.62), "end", color=fs.INK)
    dim(ax, (c[0], c[1] - r2*e), (c[0] + r1, c[1] - r2*e), -0.28, "r_1")
    dim(ax, (c[0], c[1] - r2*e), (c[0] + r2, c[1] - r2*e), -0.8, "r_2")
    dim(ax, (c[0] + r2, c[1]), (c[0] + r2, c[1] + L), -0.35, "L")


def _element(ax, p, name_at=(0.45, -0.22)):
    """The small surface di: a little tile seen at a slant"""
    _surface(ax, [_P(p, -0.2, -0.2), _P(p, 0.2, -0.2), _P(p, 0.2, 0.2), _P(p, -0.2, 0.2)], True)
    sym(ax, (p[0] + name_at[0], p[1] + name_at[1]), "di", size="small")


@figure("heat_transfer", 10.5, 6.9)
def view_factors_element(ax):
    """A small surface di and the surface j it sees: a rectangle in a parallel plane, one in a perpendicular plane, a disk on its normal, a disk off it, a disk in a perpendicular plane, and a sphere"""
    names = ("parallel rectangle", "perpendicular rectangle", "coaxial disk", "offset disk", "perpendicular disk", "sphere")
    at = []
    for k, name in enumerate(names):
        at.append((0.2 + 3.4*(k % 3), 6.8 - 3.35*(k//3 + 1)))
        panel(ax, *at[k], 3.3, 3.25, name)
    x, y = at[0]
    p, h, a, b = (x + 0.85, y + 0.6), 1.55, 1.5, 0.9
    q = (p[0], p[1] + h)
    _element(ax, p)
    _surface(ax, [q, _P(q, a), _P(q, a, b), _P(q, 0, b)], False, "j")
    dash(ax, p, q)
    dim(ax, p, q, 0.42, "h", label_pad=0.2)
    sym(ax, (q[0] + a/2, q[1] - 0.25), "a", size="small")
    sym(ax, (_P(q, a, b/2)[0] + 0.22, _P(q, a, b/2)[1] - 0.05), "b", size="small")
    x, y = at[1]
    f, s, a, b = (x + 0.75, y + 0.75), 1.75, 1.5, 1.25
    _element(ax, (f[0] + s, f[1]))
    _surface(ax, [f, _P(f, y=a), _P(f, y=a, z=b), _P(f, z=b)], False, "j")
    dim(ax, f, (f[0] + s, f[1]), -0.3, "s")
    sym(ax, (f[0] - 0.22, f[1] + b/2), "b", size="small")
    sym(ax, (_P(f, y=a/2)[0] + 0.22, _P(f, y=a/2)[1] - 0.12), "a", size="small")
    x, y = at[2]
    p = (x + 1.75, y + 0.6)
    cd = (p[0], p[1] + 1.65)
    _element(ax, p)
    _oval(ax, cd, 2.2, 0.9, False, "j", dx=-0.6)
    dash(ax, p, cd, z=4)
    left = cd[0] - 1.1
    dim(ax, (left, p[1]), (left, cd[1]), 0.18, "h", label_pad=0.2)
    thin(ax, (p[0] - 0.4, p[1]), (left - 0.08, p[1]))
    dim(ax, cd, (cd[0] + 1.1, cd[1]), 0, "r", label_pad=0.17, zorder=6)
    x, y = at[3]
    p, foot = (x + 0.5, y + 0.7), (x + 1.7, y + 0.7)
    cd = (foot[0], foot[1] + 1.5)
    _element(ax, p, name_at=(-0.05, 0.36))
    _oval(ax, cd, 1.8, 0.8, False, "j", dx=-0.5)
    dash(ax, foot, cd, z=4)
    dim(ax, p, foot, -0.3, "s")
    right = foot[0] + 0.9
    dim(ax, (right, foot[1]), (right, cd[1]), -0.22, "h", label_pad=0.2)
    thin(ax, (foot[0] + 0.08, foot[1]), (right + 0.08, foot[1]))
    dim(ax, cd, (cd[0] + 0.9, cd[1]), 0, "r", label_pad=0.17, zorder=6)
    x, y = at[4]
    p, s, h = (x + 2.5, y + 0.6), 1.55, 1.35
    foot, cd = (p[0] - s, p[1]), (p[0] - s, p[1] + h)
    _element(ax, p, name_at=(0.35, 0.34))
    _oval(ax, cd, 0.72, 1.6, False, "j", dx=-0.17)
    dash(ax, foot, cd, z=4)
    dim(ax, foot, p, -0.3, "s")
    dim(ax, (foot[0] + 0.75, foot[1]), (foot[0] + 0.75, cd[1]), 0, "h", label_pad=0.2, label_side=-1)
    thin(ax, (cd[0] + 0.05, cd[1]), (foot[0] + 0.83, cd[1]), z=6)
    thin(ax, (foot[0], foot[1]), (foot[0] + 0.83, foot[1]))
    dim(ax, cd, (cd[0], cd[1] + 0.8), 0, "r", label_pad=0.17, zorder=6)
    x, y = at[5]
    p, h, t = (x + 0.85, y + 0.6), 2.05, math.radians(42)
    c = (p[0] + h*math.sin(t), p[1] + h*math.cos(t))
    _element(ax, p)
    dash(ax, p, (p[0], p[1] + 1.9))
    _cold(ax, c, 0.4)
    vector(ax, p, c, color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (p[0] + 0.95, p[1] + 0.72), "h", size="small")
    arc(ax, p, 0.75, 90 - 42, 90)
    sym(ax, (p[0] + 0.3, p[1] + 0.98), r"\theta", size="small")
    _radius(ax, c, 0.4, 0, "r", back=0.2)
    sym(ax, (c[0] + 0.6, c[1] + 0.3), "j", size="small")


@figure("heat_transfer", 12.0, 5.5)
def view_factors_rectangles(ax):
    """Rectangles i and j in parallel planes a distance z apart, and in perpendicular planes: x and xi from the line where the planes meet, y and eta along it"""
    panel(ax, 0.2, 0.15, 5.75, 5.2, "parallel")
    panel(ax, 6.05, 0.15, 5.75, 5.2, "perpendicular")
    # parallel planes
    o = (0.95, 0.95)
    x1, x2, y1, y2, e1, e2, n1, n2, z = 0.6, 1.6, 0.4, 1.2, 2.1, 3.2, 1.9, 2.9, 1.9
    vector(ax, o, _P(o, 3.9), lw=fs.LW["thin"])
    vector(ax, o, _P(o, 0, 3.6), lw=fs.LW["thin"])
    sym(ax, (_P(o, 3.9)[0] + 0.1, o[1] - 0.25), r"x,\ \xi", ha="left", size="small")
    sym(ax, (_P(o, 0, 3.6)[0] - 0.1, _P(o, 0, 3.6)[1] + 0.22), r"y,\ \eta", size="small")
    _surface(ax, [_P(o, x1, y1), _P(o, x2, y1), _P(o, x2, y2), _P(o, x1, y2)], True, "i")
    _surface(ax, [_P(o, e1, n1, z), _P(o, e2, n1, z), _P(o, e2, n2, z), _P(o, e1, n2, z)], False, "j")
    foot = [_P(o, e1, n1), _P(o, e2, n1), _P(o, e2, n2), _P(o, e1, n2)]
    ax.add_patch(Polygon(foot, closed=True, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=2))
    for q, top in zip(foot[:2], (_P(o, e1, n1, z), _P(o, e2, n1, z))):
        dash(ax, q, top)
    dim(ax, foot[1], _P(o, e2, n1, z), -0.3, "z")
    for v, s, y_at, row in ((x1, "x_1", y1, 0), (x2, "x_2", y1, 0), (e1, r"\xi_1", n1, 1), (e2, r"\xi_2", n1, 1)):
        fs.guide(ax, _P(o, v), _P(o, v, y_at))
        sym(ax, (o[0] + v, o[1] - 0.25 - 0.3*row), s, size="small")
    for v, s, x_at, row in ((y1, "y_1", x1, 0), (y2, "y_2", x1, 0), (n1, r"\eta_1", e1, 1), (n2, r"\eta_2", e1, 1)):
        fs.guide(ax, _P(o, 0, v), _P(o, x_at, v))
        sym(ax, (_P(o, 0, v)[0] - 0.2 - 0.05*row, _P(o, 0, v)[1] + 0.08), s, ha="right", size="small")
    # perpendicular planes: the line where they meet runs to the right
    o = (7.9, 2.15)
    x1, x2, y1, y2, e1, e2, n1, n2 = 0.7, 1.9, 0.3, 1.3, 0.9, 2.3, 1.9, 3.1
    Q = lambda xx, yy: (o[0] + yy - 0.5*xx, o[1] - 0.32*xx)          # a point of the horizontal plane
    vector(ax, o, (o[0] + 3.6, o[1]), lw=fs.LW["thin"])
    vector(ax, o, (o[0], o[1] + 2.75), lw=fs.LW["thin"])
    vector(ax, o, Q(2.6, 0), lw=fs.LW["thin"])
    sym(ax, (o[0] + 3.45, o[1] - 0.28), r"y,\ \eta", size="small")
    sym(ax, (o[0] - 0.25, o[1] + 2.65), r"\xi", size="small")
    sym(ax, (Q(2.6, 0)[0] + 0.28, Q(2.6, 0)[1] - 0.05), "x", size="small")
    _surface(ax, [Q(x1, y1), Q(x1, y2), Q(x2, y2), Q(x2, y1)], True, "i")
    _surface(ax, [(o[0] + n1, o[1] + e1), (o[0] + n2, o[1] + e1), (o[0] + n2, o[1] + e2), (o[0] + n1, o[1] + e2)], False, "j")
    for v, s in ((x1, "x_1"), (x2, "x_2")):
        fs.guide(ax, Q(v, 0), Q(v, y1))
        sym(ax, (Q(v, 0)[0] - 0.22, Q(v, 0)[1] + 0.05), s, ha="right", size="small")
    for v, s in ((y1, "y_1"), (y2, "y_2")):
        fs.guide(ax, Q(0, v), Q(x1, v))
        sym(ax, (o[0] + v, o[1] + 0.22), s, size="small")
    for v, s in ((e1, r"\xi_1"), (e2, r"\xi_2")):
        fs.guide(ax, (o[0], o[1] + v), (o[0] + n1, o[1] + v))
        sym(ax, (o[0] - 0.2, o[1] + v), s, ha="right", size="small")
    for v, s in ((n1, r"\eta_1"), (n2, r"\eta_2")):
        fs.guide(ax, (o[0] + v, o[1]), (o[0] + v, o[1] + e1))
        sym(ax, (o[0] + v, o[1] + 0.22), s, size="small")


@figure("heat_transfer", 9.5, 4.9)
def view_factors_sphere(ax):
    """A sphere, i, over a coaxial disk and over a rectangle that has one corner at the foot of the perpendicular from the sphere's center"""
    panel(ax, 0.2, 0.15, 4.5, 4.6, "coaxial disk")
    panel(ax, 4.8, 0.15, 4.5, 4.6, "rectangle with a corner on the axis")
    c, cd = (2.6, 3.4), (2.6, 1.0)
    _hot(ax, c, 0.42)
    sym(ax, (c[0] + 0.65, c[1] + 0.15), "i", size="small")
    _oval(ax, cd, 3.1, 1.1, False, "j", dx=-0.85)
    dash(ax, c, cd, z=4)
    left = cd[0] - 1.55
    dim(ax, (left, cd[1]), (left, c[1]), 0.25, "h")
    thin(ax, (c[0] - 0.5, c[1]), (left - 0.08, c[1]))
    dim(ax, cd, (cd[0] + 1.55, cd[1]), 0, "r_j", label_pad=0.18, zorder=6)
    c, f, a, b = (6.2, 3.4), (6.2, 0.85), 1.7, 1.5
    _hot(ax, c, 0.42)
    sym(ax, (c[0] + 0.65, c[1] + 0.15), "i", size="small")
    _surface(ax, [f, _P(f, a), _P(f, a, b), _P(f, 0, b)], False, "j")
    dash(ax, c, f, z=4)
    dim(ax, f, c, 0.75, "h")
    sym(ax, (f[0] + a/2, f[1] - 0.25), "a", size="small")
    sym(ax, (_P(f, a, b/2)[0] + 0.22, _P(f, a, b/2)[1] - 0.05), "b", size="small")


def _can(ax, c, r, L, color, e=0.34, fc="#f4f4f4", front="full"):
    """An upright cylinder seen from a little above, its bottom's center at c"""
    box(ax, c[0] - r, c[1], 2*r, L, fc=fc, z=1)
    ax.add_patch(Ellipse(c, 2*r, 2*r*e, facecolor=fc, edgecolor="none", zorder=1))
    ax.add_patch(Arc(c, 2*r, 2*r*e, theta1=180, theta2=360, color=color, lw=fs.LW["outline"], zorder=2))
    ax.add_patch(Arc(c, 2*r, 2*r*e, theta1=0, theta2=180, color=color, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=2))
    ax.add_patch(Ellipse((c[0], c[1] + L), 2*r, 2*r*e, facecolor="white", edgecolor=color, lw=fs.LW["outline"], zorder=2))
    for s in (-1, 1):
        line(ax, (c[0] + s*r, c[1]), (c[0] + s*r, c[1] + L), color=color, z=2)


@figure("heat_transfer", 11.0, 5.0)
def view_factors_element_curved(ax):
    """A small surface di and a sphere partly below its plane, and a small surface at the level of a cylinder's end, facing the cylinder or facing along its axis"""
    panel(ax, 0.2, 0.15, 4.9, 4.7, "a sphere at any tilt")
    panel(ax, 5.2, 0.15, 5.6, 4.7, "a cylinder")
    p, h, tilt, r = (1.15, 1.5), 2.55, math.radians(74), 1.05
    c = (p[0] + h*math.sin(tilt), p[1] + h*math.cos(tilt))
    _cold(ax, c, r)
    dash(ax, (0.45, p[1]), (4.95, p[1]), z=6)
    note(ax, (1.55, p[1] - 0.95), "plane of di")
    thin(ax, (1.35, p[1] - 0.75), (0.85, p[1] - 0.05))
    line(ax, (p[0] - 0.26, p[1]), (p[0] + 0.26, p[1]), color=HOT, lw=3.2, z=7)
    sym(ax, (p[0] - 0.42, p[1] + 0.25), "di", size="small")
    dash(ax, p, (p[0], p[1] + 2.0))
    vector(ax, p, c, color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (p[0] + 1.05, p[1] + 0.52), "h", size="small")
    arc(ax, p, 0.85, 90 - math.degrees(tilt), 90)
    sym(ax, (p[0] + 0.72, p[1] + 0.98), r"\theta", size="small")
    _radius(ax, c, r, 50, "r", back=0.45)
    sym(ax, (c[0] - 0.45, c[1] + 0.5), "j", size="small")
    c, r, L = (6.75, 1.35), 0.8, 2.4
    _can(ax, c, r, L, COLD, fc=fs.FLUID["cold"])
    sym(ax, (c[0], c[1] + 1.35), "j", size="small")
    q = (9.35, 1.35)
    dash(ax, c, (10.5, c[1]), z=4)
    dim(ax, (c[0] - r, c[1]), (c[0] - r, c[1] + L), 0.3, "L")
    dim(ax, (c[0], c[1] - 0.28), (q[0], c[1] - 0.28), -0.42, "s")
    top = (c[0], c[1] + L)
    thin(ax, top, (top[0] + r, top[1]), z=6)
    point(ax, top, r=0.035)
    thin(ax, (top[0] + 0.45, top[1]), (top[0] + 1.05, top[1] + 0.32), z=6)
    sym(ax, (top[0] + 1.2, top[1] + 0.36), "r", size="small")
    line(ax, (q[0], q[1] - 0.24), (q[0], q[1] + 0.24), color=HOT, lw=3.2, z=7)
    vector(ax, q, (q[0] - 0.85, q[1]), color=HOT, lw=fs.LW["thin"])
    note(ax, (q[0] - 0.62, q[1] + 0.62), "facing the\ncylinder", color=fs.INK)
    a = (10.25, 1.35)
    line(ax, (a[0] - 0.24, a[1]), (a[0] + 0.24, a[1]), color=HOT, lw=3.2, z=7)
    vector(ax, a, (a[0], a[1] + 0.85), color=HOT, lw=fs.LW["thin"])
    note(ax, (a[0] - 0.15, a[1] + 1.35), "along\nthe axis", color=fs.INK)
    sym(ax, (q[0] + 0.24, q[1] + 0.2), "di", size="small")
    sym(ax, (a[0], a[1] - 0.3), "di", size="small")


@figure("heat_transfer", 10.4, 4.6)
def view_factor_angles(ax):
    """A long strip and a long surface of any shape seen between two angles from the strip's normal, and a sphere and a surface around its axis seen between two angles from the axis"""
    panel(ax, 0.2, 0.15, 4.9, 4.3, "long strip")
    panel(ax, 5.2, 0.15, 5.0, 4.3, "sphere")
    p, a1, a2 = (2.3, 0.7), math.radians(-24), math.radians(47)
    at = lambda a, d: (p[0] + d*math.sin(a), p[1] + d*math.cos(a))
    s = np.linspace(0, 1, 60)
    d = 2.75 + 0.32*np.sin(2.3*math.pi*s) - 0.35*s
    curve = [at(a1 + (a2 - a1)*u, w) for u, w in zip(s, d)]
    ax.plot(*zip(*curve), color=COLD, lw=2.4, zorder=5)
    dash(ax, p, curve[0])
    dash(ax, p, curve[-1])
    thin(ax, p, at(0, 2.3))
    line(ax, (p[0] - 0.24, p[1]), (p[0] + 0.24, p[1]), color=HOT, lw=3.2, z=7)
    sym(ax, (p[0] - 0.42, p[1] - 0.05), "i", size="small")
    sym(ax, (at(0.32, 3.2)[0], at(0.32, 3.2)[1] + 0.02), "j", size="small")
    arc(ax, p, 1.15, 90, 90 - math.degrees(a1))
    arc(ax, p, 0.85, 90 - math.degrees(a2), 90)
    sym(ax, (at(a1/2, 1.45)[0], at(a1/2, 1.45)[1]), r"\phi_1", size="small")
    sym(ax, (at(a2/2, 1.13)[0], at(a2/2, 1.13)[1]), r"\phi_2", size="small")
    note(ax, (p[0] + 1.35, p[1] - 0.12), r"$\phi_1 < 0$ here")
    c, a1, a2 = (6.5, 2.0), math.radians(17), math.radians(48)
    centerline(ax, (5.45, c[1]), (10.0, c[1]))
    _hot(ax, c, 0.4)
    sym(ax, (c[0] - 0.62, c[1] + 0.25), "i", size="small")
    for side in (1, -1):
        near, far = (c[0] + 1.62*math.cos(a2)/math.cos(0.28), c[1] + side*1.62*math.sin(a2)/math.cos(0.28)), \
            (c[0] + 3.1*math.cos(a1), c[1] + side*3.1*math.sin(a1))
        edge(ax, near, far, color=COLD)
        dash(ax, c, near)
        dash(ax, c, far)
    e = 0.16
    for q in (near, far):
        w = abs(q[1] - c[1])
        ax.add_patch(Ellipse((q[0], c[1]), 2*w*e, 2*w, facecolor="none", edgecolor=COLD, lw=fs.LW["thin"], zorder=3))
    sym(ax, (8.75, 3.42), "j", size="small")
    arc(ax, c, 1.75, 0, math.degrees(a1))
    arc(ax, c, 0.8, 0, math.degrees(a2))
    sym(ax, (c[0] + 2.05, c[1] + 0.27), r"\phi_1", size="small")
    sym(ax, (c[0] + 0.36, c[1] + 0.95), r"\phi_2", size="small")


@figure("heat_transfer", 11.4, 4.2)
def view_factors_cylinder_sections(ax):
    """The inside of a cylinder: a section i and a section j a distance d from it, and a narrow ring di at a distance x from an end or from another ring dj"""
    panel(ax, 0.2, 0.15, 5.9, 3.9, "sections")
    panel(ax, 6.2, 0.15, 5.0, 3.9, "rings")
    r, e = 0.85, 0.3

    def tube(x0, x1, yc):
        box(ax, x0, yc - r, x1 - x0, 2*r, fc="#f4f4f4", z=1)
        for s in (-1, 1):
            line(ax, (x0, yc + s*r), (x1, yc + s*r), z=2)
        ax.add_patch(Arc((x0, yc), 2*r*e, 2*r, theta1=90, theta2=270, color=fs.INK, lw=fs.LW["outline"], zorder=2))
        ax.add_patch(Ellipse((x0, yc), 2*r*e, 2*r, facecolor="#f4f4f4", edgecolor="none", zorder=1))
        ax.add_patch(Ellipse((x1, yc), 2*r*e, 2*r, facecolor="white", edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))

    def band(xa, xb, yc, hot):
        """A length of the wall, drawn as the part of the side that faces the reader"""
        s = np.linspace(-math.pi/2, math.pi/2, 40)
        left = [(xa - r*e*math.cos(u), yc + r*math.sin(u)) for u in s]
        right = [(xb - r*e*math.cos(u), yc + r*math.sin(u)) for u in s[::-1]]
        poly(ax, left + right, fc=fs.FLUID["hot" if hot else "cold"], ec=HOT if hot else COLD, lw=1.6, z=3)

    yc = 2.15

    def end(x):
        """The open end: its name above the tube, and its radius"""
        point(ax, (x, yc), r=0.035)
        thin(ax, (x, yc), (x, yc - r), z=6)
        sym(ax, (x + 0.11, yc - 0.4), "r", size="small")
        note(ax, (x, yc + r + 0.2), "end", color=fs.INK)

    tube(0.8, 5.5, yc)
    band(1.45, 2.75, yc, True)
    band(3.65, 4.55, yc, False)
    sym(ax, (1.88, yc), "i", size="small")
    sym(ax, (3.85, yc), "j", size="small")
    for x in (1.45, 2.75, 3.65, 4.55):
        fs.guide(ax, (x, yc - r), (x, yc - r - 0.6))
    for a, b, s in ((1.45, 2.75, "l_i"), (2.75, 3.65, "d"), (3.65, 4.55, "l_j")):
        dim(ax, (a, yc - r - 0.45), (b, yc - r - 0.45), 0, s, label_pad=-0.24)
    end(5.5)
    tube(6.9, 10.45, yc)
    band(7.95, 8.08, yc, True)
    band(9.1, 9.23, yc, False)
    sym(ax, (7.48, yc + 0.1), "di", size="small")
    sym(ax, (8.64, yc + 0.1), "dj", size="small")
    end(10.45)
    for x, y in ((8.0, 0.95), (9.17, 0.35), (10.45, 0.95)):
        fs.guide(ax, (x, yc - r), (x, yc - r - y))
    dim(ax, (8.0, yc - r - 0.28), (9.17, yc - r - 0.28), 0, "x", label_pad=-0.2)
    dim(ax, (8.0, yc - r - 0.82), (10.45, yc - r - 0.82), 0, "x", label_pad=0.18)


@figure("heat_transfer", 10.2, 5.0)
def view_factors_coaxial(ax):
    """Two coaxial rings in parallel planes, and the inside of a cone's frustum with its two ends"""
    panel(ax, 0.2, 0.15, 4.9, 4.7, "coaxial rings")
    panel(ax, 5.2, 0.15, 4.8, 4.7, "inside of a frustum")
    e, ci, cj = 0.4, (2.35, 1.5), (2.35, 3.25)
    for c, a, b, hot, name in ((ci, 0.6, 1.5, True, "i"), (cj, 0.45, 1.1, False, "j")):
        _oval(ax, c, 2*b, 2*b*e, hot)
        ax.add_patch(Ellipse(c, 2*a, 2*a*e, facecolor="white", edgecolor=HOT if hot else COLD, lw=1.6, zorder=3.5))
        sym(ax, (c[0] - (a + b)/2, c[1]), name, size="small")
    centerline(ax, (ci[0], ci[1] - 0.93), (cj[0], cj[1] + 0.7))
    dim(ax, (ci[0] + 1.5, ci[1]), (ci[0] + 1.5, cj[1]), -0.45, "L")
    dash(ax, (cj[0] + 1.1, cj[1]), (ci[0] + 1.95, cj[1]))
    dim(ax, (ci[0], ci[1] - 0.85), (ci[0] - 0.6, ci[1] - 0.85), 0, "r_{i1}", label_pad=0.24)
    dim(ax, (ci[0], ci[1] - 0.85), (ci[0] + 1.5, ci[1] - 0.85), 0, "r_{i2}", label_pad=-0.22)
    fs.guide(ax, (ci[0] - 0.6, ci[1]), (ci[0] - 0.6, ci[1] - 0.93))
    fs.guide(ax, (ci[0] + 1.5, ci[1]), (ci[0] + 1.5, ci[1] - 0.93))
    dim(ax, (cj[0], cj[1] + 0.62), (cj[0] - 0.45, cj[1] + 0.62), 0, "r_{j1}", label_pad=0.24, label_side=-1)
    dim(ax, (cj[0], cj[1] + 0.62), (cj[0] + 1.1, cj[1] + 0.62), 0, "r_{j2}", label_pad=0.22)
    fs.guide(ax, (cj[0] - 0.45, cj[1]), (cj[0] - 0.45, cj[1] + 0.7))
    fs.guide(ax, (cj[0] + 1.1, cj[1]), (cj[0] + 1.1, cj[1] + 0.7))
    c, r1, r2, L, e = (7.45, 1.3), 1.5, 0.75, 2.2, 0.34
    poly(ax, [(c[0] - r1, c[1]), (c[0] + r1, c[1]), (c[0] + r2, c[1] + L), (c[0] - r2, c[1] + L)], fc="#f4f4f4", z=1)
    ax.add_patch(Ellipse(c, 2*r1, 2*r1*e, facecolor="#f4f4f4", edgecolor="none", zorder=1))
    ax.add_patch(Arc(c, 2*r1, 2*r1*e, theta1=180, theta2=360, color=fs.INK, lw=fs.LW["outline"], zorder=2))
    ax.add_patch(Arc(c, 2*r1, 2*r1*e, theta1=0, theta2=180, color=fs.INK, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=2))
    ax.add_patch(Ellipse((c[0], c[1] + L), 2*r2, 2*r2*e, facecolor="white", edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    for s in (-1, 1):
        line(ax, (c[0] + s*r1, c[1]), (c[0] + s*r2, c[1] + L), z=2)
    note(ax, (c[0] - 0.6, c[1] - 0.08), "base", color=fs.INK)
    note(ax, (c[0] - 0.36, c[1] + L), "top", color=fs.INK)
    note(ax, (c[0], c[1] + 1.15), "side", color=fs.INK)
    dim(ax, c, (c[0] + r1, c[1]), 0, "r_1", label_pad=0.18, zorder=6)
    dim(ax, (c[0], c[1] + L), (c[0] + r2, c[1] + L), 0, "r_2", label_pad=0.42, zorder=6)
    dim(ax, (c[0] + r1, c[1]), (c[0] + r1, c[1] + L), -0.35, "L")
    dash(ax, (c[0] + r2, c[1] + L), (c[0] + r1 + 0.4, c[1] + L))


@figure("heat_transfer", 12.6, 4.4)
def view_factors_spheres(ax):
    """A convex surface inside another, two parts of the inside of a sphere, and two separate spheres"""
    panel(ax, 0.2, 0.15, 3.9, 4.1, "one inside the other")
    panel(ax, 4.2, 0.15, 3.9, 4.1, "inside of a sphere")
    panel(ax, 8.2, 0.15, 4.2, 4.1, "separate spheres")
    c = (2.15, 1.95)
    ax.add_patch(Ellipse(c, 3.1, 2.7, facecolor=fs.FLUID["cold"], edgecolor=COLD, lw=1.8, zorder=2))
    ax.add_patch(Ellipse((c[0] - 0.25, c[1] - 0.15), 1.25, 0.9, angle=25, facecolor=fs.FLUID["hot"], edgecolor=HOT, lw=1.8, zorder=3))
    sym(ax, (c[0] - 0.25, c[1] - 0.15), "A_1", size="small")
    sym(ax, (c[0] + 0.95, c[1] + 0.45), "A_2", size="small")
    c, r = (6.15, 1.95), 1.35
    ax.add_patch(Circle(c, r, facecolor="#f4f4f4", edgecolor=fs.INK, lw=fs.LW["thin"], zorder=2))
    for a0, a1, color in ((195, 265, HOT), (20, 95, COLD)):
        ax.add_patch(Arc(c, 2*r, 2*r, theta1=a0, theta2=a1, color=color, lw=3.0, zorder=4))
    sym(ax, (c[0] - 0.72, c[1] - 0.78), "i", size="small")
    sym(ax, (c[0] + 0.55, c[1] + 0.82), "A_j", size="small")
    _radius(ax, c, r, -20, "r", back=0.65)
    ci, cj, ri, rj = (9.15, 1.75), (11.25, 1.75), 0.55, 0.9
    _hot(ax, ci, ri)
    _cold(ax, cj, rj)
    dash(ax, ci, cj, z=6)
    _radius(ax, ci, ri, 90, "r_i", back=0.2)
    _radius(ax, cj, rj, 90, "r_j", back=0.4)
    sym(ax, (ci[0] - 0.25, ci[1] - 0.22), "i", size="small")
    sym(ax, (cj[0] + 0.45, cj[1] - 0.3), "j", size="small")
    for q in (ci, cj):
        fs.guide(ax, q, (q[0], 0.62))
    dim(ax, (ci[0], 0.7), (cj[0], 0.7), 0, "s", label_pad=-0.2)


@figure("heat_transfer", 10.8, 5.0)
def view_factor_tube_rows(ax):
    """A plane and the rows of long tubes in front of it, aligned and staggered"""
    for k, name in enumerate(("aligned", "staggered")):
        x = 0.2 + 5.25*k
        panel(ax, x, 0.15, 5.15, 4.7, name)
        y0, S_T, S_L, D = 0.65, 1.15, 1.0, 0.56
        edge(ax, (x + 0.35, y0), (x + 4.75, y0), color=HOT)
        sym(ax, (x + 0.55, y0 + 0.22), "i", size="small")
        for row in range(3):
            shift = 0.5*S_T*(row % 2)*k
            for j in range(4 - (1 if shift else 0)):
                q = (x + 0.75 + shift + j*S_T, y0 + 0.75 + row*S_L)
                _cold(ax, q, D/2)
        first = (x + 0.75, y0 + 0.75)
        for j in (2, 3):
            fs.guide(ax, (first[0] + j*S_T, first[1]), (first[0] + j*S_T, first[1] - 0.5))
        dim(ax, (first[0] + 2*S_T, first[1] - 0.45), (first[0] + 3*S_T, first[1] - 0.45), 0, "S_T", label_pad=0.17)
        right = first[0] + 3*S_T
        for row in (1, 2):
            fs.guide(ax, (right - (0.5*S_T if k and row == 1 else 0), first[1] + row*S_L), (right + 0.62, first[1] + row*S_L))
        dim(ax, (right + 0.52, first[1] + S_L), (right + 0.52, first[1] + 2*S_L), 0, "S_L", label_pad=0.2, label_side=1)
        q = (first[0] + S_T, first[1] + 2*S_L)
        dim(ax, (q[0] - D/2, q[1]), (q[0] + D/2, q[1]), 0.48, "D")
        sym(ax, first, "j", size="small")


# ==================================================================== main


# ============================================== flow fields and potential flow

def stream_lines(ax, psi, levels, region, mask=None, heads=True, n=321):
    """Streamlines as the contours of the stream function `psi(x, y)` at `levels`,
    in the region ``(x0, x1, y0, y1)``, each with an arrowhead the way the flow goes"""
    x0, x1, y0, y1 = region
    X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    with np.errstate(all="ignore"):
        P = psi(X, Y)
    if mask is not None:
        P = np.where(mask(X, Y), np.nan, P)
    drawn = ax.contour(X, Y, P, levels=sorted(levels), colors=[fs.ROLE["flow"]], linewidths=fs.LW["flow"],
                       linestyles="solid", zorder=2)
    if heads:
        step, count = 1e-4, 0
        for segments in drawn.allsegs:
            for segment in segments:
                if len(segment) < 14:
                    continue
                i = int(len(segment)*(0.3, 0.5, 0.7)[count % 3])
                count += 1
                x, y = segment[i]
                with np.errstate(all="ignore"):
                    u, v = psi(x, y + step) - psi(x, y - step), -(psi(x + step, y) - psi(x - step, y))
                way = segment[min(i + 1, len(segment) - 1)] - segment[i - 1]
                if not np.all(np.isfinite([u, v])) or not np.any(way):
                    continue
                if way[0]*u + way[1]*v < 0:
                    way = -way
                way = way/np.hypot(*way)*0.3
                flow(ax, (x - way[0], y - way[1]), (x, y))
    return drawn


def potential_lines(ax, phi, levels, region, mask=None, n=321):
    """Lines of constant potential `phi(x, y)`: thin and dashed"""
    x0, x1, y0, y1 = region
    X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    with np.errstate(all="ignore"):
        P = phi(X, Y)
    if mask is not None:
        P = np.where(mask(X, Y), np.nan, P)
    return ax.contour(X, Y, P, levels=sorted(levels), colors=[fs.INK2], linewidths=fs.LW["thin"],
                      linestyles=[(0, (4, 3))], zorder=1.5)


def head(ax, xy, angle):
    """An arrowhead of a flow at `xy`, pointing at `angle` degrees"""
    a = math.radians(angle)
    return flow(ax, (xy[0] - 0.3*math.cos(a), xy[1] - 0.3*math.sin(a)), xy)


def turning(ax, c, r, a0, a1, clockwise=False, color=None):
    """A curved arrow around `c` from the angle a0 to a1, in degrees: the sense of a circulation"""
    angles = np.radians(np.linspace(a0, a1, 48))
    xs, ys = c[0] + r*np.cos(angles), c[1] + r*np.sin(angles)
    ax.plot(xs[:-4], ys[:-4], color=color or fs.INK, lw=fs.LW["flow"], zorder=6, solid_capstyle="round")
    return ax.add_patch(FancyArrowPatch((xs[-5], ys[-5]), (xs[-1], ys[-1]), arrowstyle="-|>,head_length=0.22,head_width=0.09",
                                        mutation_scale=72*fs.UNIT, color=color or fs.INK, lw=fs.LW["flow"], zorder=6,
                                        shrinkA=0, shrinkB=0))


def inside_of(outline):
    """A mask for stream_lines: True at the points inside the closed `outline`"""
    from matplotlib.path import Path

    path = Path(np.asarray(outline))
    return lambda X, Y: path.contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)


@figure("fluids", 8.4, 4.6)
def velocity_field(ax):
    """The velocity at a point of a streamline, with its components u and v"""
    t = np.linspace(0, 1, 80)
    for lift in (-1.1, 0.0, 1.1):
        xs, ys = 0.6 + 7.2*t, 1.55 + lift + 1.5*np.sin(1.15*t*math.pi/2 + 0.1)**2
        stream(ax, xs, ys)
    xs, ys = 0.6 + 7.2*t, 1.55 + 1.5*np.sin(1.15*t*math.pi/2 + 0.1)**2
    k = 30
    p = np.array([xs[k], ys[k]])
    slope = np.array([xs[k + 1] - xs[k - 1], ys[k + 1] - ys[k - 1]])
    slope = slope/np.hypot(*slope)
    tip = p + 2.2*slope
    point(ax, tuple(p))
    vector(ax, tuple(p), tuple(tip))
    vector(ax, tuple(p), (tip[0], p[1]), color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, (tip[0], p[1]), tuple(tip), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, tuple(p + 1.25*slope + np.array([-0.28, 0.3])), "V")
    sym(ax, ((p[0] + tip[0])/2, p[1] - 0.28), "u")
    sym(ax, (tip[0] + 0.25, (p[1] + tip[1])/2), "v")
    note(ax, (6.7, 4.25), "streamlines")
    o = (6.6, 0.45)
    fs.axis_arrow(ax, o, (o[0] + 0.9, o[1]))
    fs.axis_arrow(ax, o, (o[0], o[1] + 0.9))
    sym(ax, (o[0] + 1.1, o[1]), "x", size="small")
    sym(ax, (o[0], o[1] + 1.1), "y", size="small")


@figure("fluids", 7.0, 4.8)
def polar_velocity(ax):
    """The velocity at a point in polar coordinates, with its components along r and around the origin"""
    o = (1.2, 0.9)
    fs.axis_arrow(ax, o, (o[0] + 5.2, o[1]))
    fs.axis_arrow(ax, o, (o[0], o[1] + 3.5))
    sym(ax, (o[0] + 5.4, o[1]), "x", size="small")
    sym(ax, (o[0], o[1] + 3.7), "y", size="small")
    a = math.radians(33)
    r = 3.5
    p = np.array([o[0] + r*math.cos(a), o[1] + r*math.sin(a)])
    e_r, e_t = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    line(ax, o, tuple(p), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, tuple(o + 0.5*r*e_r + 0.26*e_t), "r")
    arc(ax, o, 1.1, 0, 33)
    sym(ax, (o[0] + 1.35, o[1] + 0.36), r"\theta", size="small")
    point(ax, tuple(p))
    tip = p + 1.5*e_r + 1.1*e_t
    vector(ax, tuple(p), tuple(tip))
    vector(ax, tuple(p), tuple(p + 1.5*e_r), color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, tuple(p), tuple(p + 1.1*e_t), color=fs.INK2, lw=fs.LW["thin"])
    dash(ax, tuple(p + 1.5*e_r), tuple(tip))
    dash(ax, tuple(p + 1.1*e_t), tuple(tip))
    sym(ax, tuple(tip + np.array([0.28, 0.12])), "V")
    sym(ax, tuple(p + 1.5*e_r + np.array([0.32, -0.18])), "V_r")
    sym(ax, tuple(p + 1.1*e_t + np.array([-0.32, 0.18])), r"V_\theta")


@figure("fluids", 11.2, 3.6)
def fluid_element(ax):
    """What a fluid element does in a short time: it moves, stretches, shears and turns"""
    def square(cx, cy, s=0.75):
        return np.array([(cx - s, cy - s), (cx + s, cy - s), (cx + s, cy + s), (cx - s, cy + s)])

    def before(points):
        ax.add_patch(Polygon(points, closed=True, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=2))

    def after(points):
        ax.add_patch(Polygon(points, closed=True, facecolor=fs.FLUID["neutral"], edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))

    y = 2.0
    # moves
    before(square(1.1, y - 0.2))
    after(square(1.75, y + 0.25))
    flow(ax, (1.1, y - 0.2), (1.75, y + 0.25))
    note(ax, (1.45, 0.45), "moves")
    # stretches
    c = (4.4, y)
    before(square(*c))
    after(np.array([(c[0] - 1.05, c[1] - 0.54), (c[0] + 1.05, c[1] - 0.54), (c[0] + 1.05, c[1] + 0.54), (c[0] - 1.05, c[1] + 0.54)]))
    note(ax, (4.4, 0.45), "stretches")
    sym(ax, (4.4, 3.2), r"\partial u/\partial x,\ \partial v/\partial y", size="small")
    # shears
    c = (7.2, y)
    before(square(*c))
    k = 0.3
    after(np.array([(c[0] - 0.75 - k*0.75, c[1] - 0.75 - k*0.75), (c[0] + 0.75 - k*0.75, c[1] - 0.75 + k*0.75),
                    (c[0] + 0.75 + k*0.75, c[1] + 0.75 + k*0.75), (c[0] - 0.75 + k*0.75, c[1] + 0.75 - k*0.75)]))
    note(ax, (7.2, 0.45), "shears")
    sym(ax, (7.2, 3.2), r"\dot{\gamma}_{xy}", size="small")
    # turns
    c = (9.9, y)
    before(square(*c))
    a = math.radians(20)
    turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    after((square(0, 0) @ turn.T) + np.array(c))
    turning(ax, c, 1.25, 8, 52)
    note(ax, (9.9, 0.45), "turns")
    sym(ax, (10.75, 3.2), r"\omega_z/2", size="small")


@figure("fluids", 8.4, 4.4)
def stream_function_flow(ax):
    """Streamlines are lines of constant stream function, and the flow between two of them is the difference of their values"""
    t = np.linspace(0, 1, 80)
    lower = 1.0 + 0.5*np.sin(t*math.pi*0.9)
    upper = 3.4 - 0.75*np.sin(t*math.pi*0.9)
    xs = 0.6 + 7.0*t
    poly(ax, [*zip(xs, lower), *zip(xs[::-1], upper[::-1])], fc=fs.FLUID["neutral"])
    stream(ax, xs, lower)
    stream(ax, xs, upper)
    sym(ax, (7.95, lower[-1] - 0.05), r"\psi_1", ha="left")
    sym(ax, (7.95, upper[-1] + 0.05), r"\psi_2", ha="left")
    k = 22
    a, b = (xs[k], lower[k]), (xs[k], upper[k])
    dash(ax, a, b)
    point(ax, a)
    point(ax, b)
    for f in (0.25, 0.5, 0.75):
        y = a[1] + f*(b[1] - a[1])
        flow(ax, (a[0] - 0.45, y), (a[0] + 0.55, y))
    sym(ax, (a[0] - 1.25, (a[1] + b[1])/2), r"q = \psi_2 - \psi_1", size="small")
    note(ax, (xs[52], (lower[52] + upper[52])/2), "closer together: faster")


@figure("fluids", 7.6, 4.6)
def equipotentials(ax):
    """Streamlines and lines of constant velocity potential cross at right angles"""
    cx, y0 = 3.8, 0.7
    region = (0.5, 7.1, y0, 4.3)
    stream_lines(ax, lambda X, Y: (X - cx)*(Y - y0), [-4.2, -2.6, -1.4, -0.5, 0.5, 1.4, 2.6, 4.2], region)
    potential_lines(ax, lambda X, Y: ((X - cx)**2 - (Y - y0)**2)/2, [-4, -2.2, -0.9, 0, 0.9, 2.2, 4], region)
    ground(ax, 0.5, 7.1, y0)
    point(ax, (cx, y0))
    sym(ax, (7.3, 1.2), r"\psi", size="small")
    sym(ax, (7.3, 3.9), r"\phi", size="small")
    note(ax, (cx, 0.22), "stagnation point")


@figure("fluids", 7.4, 4.6)
def circulation_curve(ax):
    """The circulation around a closed curve adds up the velocity along it, and equals the vorticity inside"""
    a = np.linspace(0, 2*math.pi, 121)
    r = 1.55 + 0.25*np.cos(2*a + 0.6) + 0.12*np.sin(3*a)
    xs, ys = 3.5 + 1.35*r*np.cos(a), 2.3 + 0.95*r*np.sin(a)
    poly(ax, list(zip(xs, ys)), fc=fs.FLUID["neutral"], ec=fs.INK, z=2)
    for k in (8, 48, 88):
        way = math.degrees(math.atan2(ys[k + 1] - ys[k - 1], xs[k + 1] - xs[k - 1]))
        ax.add_patch(FancyArrowPatch((xs[k - 1], ys[k - 1]), (xs[k + 1], ys[k + 1]), arrowstyle="-|>,head_length=0.22,head_width=0.09",
                                     mutation_scale=72*fs.UNIT, color=fs.INK, lw=fs.LW["outline"], zorder=4))
    k = 22
    p = np.array([xs[k], ys[k]])
    tangent = np.array([xs[k + 1] - xs[k - 1], ys[k + 1] - ys[k - 1]])
    tangent = tangent/np.hypot(*tangent)
    vector(ax, tuple(p), tuple(p + 1.6*np.array([math.cos(math.radians(160)), math.sin(math.radians(160))])), color=fs.ROLE["flow"])
    vector(ax, tuple(p), tuple(p + 0.8*tangent))
    point(ax, tuple(p))
    sym(ax, tuple(p + np.array([-1.5, 0.95])), "V")
    sym(ax, tuple(p + 0.8*tangent + np.array([-0.05, 0.32])), r"\mathrm{d}s", size="small")
    turning(ax, (3.5, 2.3), 0.5, 20, 300)
    sym(ax, (3.5, 2.3), r"\omega_z", size="small")
    sym(ax, (6.3, 3.6), r"\Gamma")
    thin(ax, (6.05, 3.45), (5.45, 3.0))


@figure("fluids", 9.0, 4.8)
def control_volume_force(ax):
    """The pressure on a control surface and the momentum the flow carries through it balance the force on what is inside"""
    for y in (1.2, 2.4, 3.6):
        flow(ax, (0.2, y), (1.2, y))
    c, r = (4.7, 2.3), 1.65
    ax.add_patch(Circle(c, r, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (5, 3)), zorder=3))
    _airfoil(ax, 3.6, 2.4, 2.1, 8)
    for a in (150, 210, 30, -30):
        e = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        vector(ax, tuple(np.array(c) + (r + 0.75)*e), tuple(np.array(c) + (r + 0.05)*e), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (c[0] - 2.35, c[1] + 1.55), "p", size="small")
    e = np.array([math.cos(math.radians(55)), math.sin(math.radians(55))])
    vector(ax, tuple(np.array(c) + r*e), tuple(np.array(c) + (r + 0.7)*e))
    sym(ax, tuple(np.array(c) + (r + 0.92)*e), "n", size="small")
    q = np.array(c) + r*np.array([math.cos(math.radians(-12)), math.sin(math.radians(-12))])
    flow(ax, tuple(q - np.array([0.5, -0.12])), tuple(q + np.array([0.9, -0.3])))
    sym(ax, tuple(q + np.array([1.2, -0.38])), "V", size="small")
    vector(ax, (4.3, 2.5), (4.5, 3.55))
    sym(ax, (4.78, 3.45), "F")
    note(ax, (c[0], 0.18), "control surface")


@figure("fluids", 7.0, 4.4)
def uniform_flow(ax):
    """A uniform stream at an angle: its streamlines, and dashed its lines of constant potential"""
    a = math.radians(22)
    region = (0.5, 6.5, 0.5, 3.9)
    stream_lines(ax, lambda X, Y: Y*math.cos(a) - X*math.sin(a), np.arange(-2.2, 3.6, 0.6), region)
    potential_lines(ax, lambda X, Y: X*math.cos(a) + Y*math.sin(a), np.arange(1.0, 8.0, 0.9), region)
    o = (1.0, 0.9)
    dash(ax, o, (3.4, 0.9))
    arc(ax, o, 1.7, 0, 22)
    sym(ax, (3.0, 1.25), r"\alpha", size="small")
    sym(ax, (5.6, 3.6), "U")
    sym(ax, (6.75, 2.6), r"\psi", size="small", ha="left")
    sym(ax, (6.75, 0.8), r"\phi", size="small", ha="left")


@figure("fluids", 6.0, 5.0)
def line_source(ax):
    """A line source: streamlines leave it along rays, and the lines of constant potential are circles"""
    c = (3.0, 2.5)
    for k in range(12):
        a = math.radians(30*k)
        e = np.array([math.cos(a), math.sin(a)])
        line(ax, tuple(np.array(c) + 0.12*e), tuple(np.array(c) + 2.2*e), color=fs.ROLE["flow"], lw=fs.LW["flow"], z=2)
        head(ax, tuple(np.array(c) + (1.3 if k % 2 else 1.75)*e), 30*k)
    for r in (0.6, 1.15, 1.7):
        ax.add_patch(Circle(c, r, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=1.5))
    disk(ax, c, 0.09, fc=fs.INK)
    a = math.radians(30)
    arc(ax, c, 0.85, 0, 30)
    sym(ax, (c[0] + 1.02, c[1] + 0.22), r"\theta", size="small")
    sym(ax, (c[0] + 1.45*math.cos(a) - 0.22, c[1] + 1.45*math.sin(a) + 0.26), "r", size="small")
    sym(ax, (c[0] - 0.55, c[1] - 0.15), "m", size="small")
    sym(ax, (5.6, 3.6), r"\psi", size="small")
    sym(ax, (4.3, 4.45), r"\phi", size="small")


@figure("fluids", 6.0, 5.0)
def line_vortex(ax):
    """A free vortex: the streamlines are circles, and the lines of constant potential are rays"""
    c = (3.0, 2.5)
    for k in range(12):
        a = math.radians(30*k)
        e = np.array([math.cos(a), math.sin(a)])
        line(ax, tuple(np.array(c) + 0.12*e), tuple(np.array(c) + 2.2*e), color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), z=1.5)
    for index, r in enumerate((0.45, 0.8, 1.25, 1.85)):         # even steps of ln r: closer near the vortex, where it is fast
        ax.add_patch(Circle(c, r, facecolor="none", edgecolor=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=2))
        a = 40 + 95*index
        head(ax, (c[0] + r*math.cos(math.radians(a)), c[1] + r*math.sin(math.radians(a))), a + 90)
    disk(ax, c, 0.09, fc=fs.INK)
    sym(ax, (c[0] + 0.2, c[1] + 0.2), r"\Gamma", size="small")
    line(ax, c, (c[0] + 1.85*math.cos(math.radians(-15)), c[1] + 1.85*math.sin(math.radians(-15))), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (c[0] + 1.5, c[1] - 0.6), "r", size="small")
    sym(ax, (5.2, 4.2), r"\psi", size="small")
    sym(ax, (5.55, 3.2), r"\phi", size="small")


@figure("fluids", 6.4, 5.0)
def doublet(ax):
    """A doublet: its streamlines are circles through it that touch its axis"""
    c = (3.2, 2.5)
    region = (0.5, 5.9, 0.4, 4.6)

    def psi(X, Y):
        x, y = X - c[0], Y - c[1]
        return -y/(x**2 + y**2)

    stream_lines(ax, psi, [-1.6, -0.9, -0.55, 0.55, 0.9, 1.6], region, n=401)
    potential_lines(ax, lambda X, Y: (X - c[0])/((X - c[0])**2 + (Y - c[1])**2), [-1.6, -0.9, -0.55, 0.55, 0.9, 1.6], region, n=401)
    dash(ax, (0.5, c[1]), (5.9, c[1]))
    disk(ax, c, 0.09, fc=fs.INK)
    sym(ax, (c[0] + 0.3, c[1] - 0.25), "K", size="small")
    note(ax, (5.2, c[1] + 0.22), "axis")


@figure("fluids", 9.6, 4.4)
def corner_flow(ax):
    """Flow in a corner of angle pi/n: inside a right angle (n = 2), which is also half of the flow toward a wall at a stagnation point, and around the outside of one (n = 2/3)"""
    # n = 2
    o = (0.9, 0.8)
    stream_lines(ax, lambda X, Y: (X - o[0])*(Y - o[1]), [0.35, 1.0, 2.0, 3.3, 5.0], (o[0], o[0] + 3.3, o[1], o[1] + 3.3))
    line(ax, (o[0], o[1] + 3.3), o, (o[0] + 3.3, o[1]), lw=2)
    for k in np.arange(0.15, 3.3, 0.3):
        thin(ax, (o[0] + k, o[1]), (o[0] + k - 0.16, o[1] - 0.16), z=2)
        thin(ax, (o[0], o[1] + k), (o[0] - 0.16, o[1] + k - 0.16), z=2)
    note(ax, (o[0] + 1.7, 0.22), "$n = 2$")
    arc(ax, o, 0.55, 0, 90)
    sym(ax, (o[0] + 0.72, o[1] + 0.72), r"\pi/n", size="small")
    # n = 2/3: around the outside of a right angle, the walls along +x and -y
    q = (6.7, 2.4)

    def outside(X, Y):
        x, y = X - q[0], Y - q[1]
        angle = np.mod(np.arctan2(y, x), 2*math.pi)
        return np.where(angle <= 1.5*math.pi, (x**2 + y**2)**(1/3)*np.sin(2*angle/3), np.nan)

    stream_lines(ax, outside, [0.35, 0.75, 1.15, 1.55], (q[0] - 2.4, q[0] + 2.4, q[1] - 2.0, q[1] + 1.9), n=401)
    poly(ax, [q, (q[0] + 2.4, q[1]), (q[0] + 2.4, q[1] - 2.0), (q[0], q[1] - 2.0)], fc=SOLID, ec="none", z=2.5)
    line(ax, (q[0] + 2.4, q[1]), q, (q[0], q[1] - 2.0), lw=2, z=3)
    note(ax, (q[0], 0.22), "$n = 2/3$")
    sym(ax, (q[0] + 0.4, q[1] + 0.5), "r", size="small")
    thin(ax, q, (q[0] + 0.75, q[1] + 0.75))
    arc(ax, q, 0.5, 0, 45)
    sym(ax, (q[0] + 0.72, q[1] + 0.2), r"\theta", size="small")


def _half_body_psi(X, Y, b=0.55, c=(3.0, 2.4)):
    x, y = X - c[0], Y - c[1]
    return y + b*np.mod(np.arctan2(y, x), 2*math.pi) - b*math.pi      # zero on the body, the step along the body's axis


@figure("fluids", 9.4, 4.8)
def half_body(ax):
    """A uniform stream and a source make the flow around a half body, which begins at the stagnation point a distance b ahead of the source"""
    b, c = 0.55, (3.0, 2.4)
    region = (0.4, 9.0, 0.3, 4.5)
    angles = np.linspace(0.02, 2*math.pi - 0.02, 240)
    radius = b*(math.pi - angles)/np.sin(angles)
    outline = [(c[0] + r*math.cos(a), c[1] + r*math.sin(a)) for r, a in zip(radius, angles) if c[0] + r*math.cos(a) <= region[1]]
    poly(ax, [(region[1], c[1] + b*math.pi*0.94), *outline, (region[1], c[1] - b*math.pi*0.94)], fc=SOLID, ec="none", z=2.5)
    ax.plot(*zip(*outline), color=fs.INK, lw=fs.LW["outline"], zorder=3)
    body = [(region[1] + 0.5, c[1] + b*math.pi), *outline, (region[1] + 0.5, c[1] - b*math.pi)]
    stream_lines(ax, lambda X, Y: _half_body_psi(X, Y, b, c), [-1.75, -1.25, -0.8, -0.4, 0.4, 0.8, 1.25, 1.75], region,
                 mask=inside_of(body), n=401)
    disk(ax, c, 0.08, fc=fs.INK, z=4)
    point(ax, (c[0] - b, c[1]))
    dim(ax, (c[0] - b, c[1]), c, -0.75, "b")
    a = math.radians(55)
    r = b*(math.pi - a)/math.sin(a)
    p = (c[0] + r*math.cos(a), c[1] + r*math.sin(a))
    line(ax, c, p, color=fs.INK2, lw=fs.LW["thin"], z=4)
    sym(ax, (c[0] + 0.5*r*math.cos(a) + 0.24, c[1] + 0.5*r*math.sin(a) - 0.05), "r", size="small")
    dash(ax, c, (c[0] + 1.5, c[1]), z=4)
    arc(ax, c, 0.6, 0, 55, z=4)
    sym(ax, (c[0] + 0.82, c[1] + 0.3), r"\theta", size="small")
    dim(ax, (8.3, c[1] - b*math.pi*0.92), (8.3, c[1] + b*math.pi*0.92), 0, text="$m/U$", label_pad=0.5)
    sym(ax, (c[0] + 0.05, c[1] - 0.32), "m", size="small")
    sym(ax, (0.75, 4.4), "U", size="small")


@figure("fluids", 9.0, 4.6)
def rankine_oval(ax):
    """A uniform stream, a source and a sink of the same strength make the flow around an oval"""
    c, a, strength = (4.5, 2.3), 1.25, 0.6
    region = (0.4, 8.6, 0.3, 4.3)

    def psi(X, Y):
        x, y = X - c[0], Y - c[1]
        return y - strength*(np.arctan2(y, x - a) - np.arctan2(y, x + a))

    half_length = math.sqrt(a*a + 2*strength*a)
    grid_x, grid_y = np.meshgrid(np.linspace(c[0] - half_length - 0.1, c[0] + half_length + 0.1, 241), np.linspace(c[1], c[1] + 2, 121))
    upper = ax.contour(grid_x, grid_y, psi(grid_x, grid_y), levels=[0.0], colors="none")
    top = max(upper.allsegs[0], key=len)
    top = top[np.argsort(top[:, 0])]
    outline = np.vstack([top, np.column_stack([top[::-1, 0], 2*c[1] - top[::-1, 1]])])
    poly(ax, list(map(tuple, outline)), fc=SOLID, ec=fs.INK, z=2.5)
    stream_lines(ax, psi, [-1.6, -1.1, -0.65, -0.28, 0.28, 0.65, 1.1, 1.6], region, mask=inside_of(outline), n=401)
    for x, name in ((-a, "source"), (a, "sink")):
        disk(ax, (c[0] + x, c[1]), 0.08, fc=fs.INK, z=4)
    half_width = float(top[:, 1].max() - c[1])
    dim(ax, c, (c[0] + a, c[1]), -0.3, "a")
    dim(ax, (c[0] - half_length, c[1]), c, 0.35, "l")
    dim(ax, c, (c[0], c[1] + half_width), 0, "h", label_pad=0.22)
    point(ax, (c[0] - half_length, c[1]))
    point(ax, (c[0] + half_length, c[1]))
    sym(ax, (0.7, 4.25), "U", size="small")
    sym(ax, (c[0] - a, c[1] - 0.3), "m", size="small")
    sym(ax, (c[0] + a + 0.12, c[1] + 0.3), "-m", size="small")


@figure("fluids", 11.4, 4.8)
def cylinder_flow(ax):
    """Potential flow around a cylinder: without circulation, and with a clockwise circulation, which moves the stagnation points down and lifts the cylinder"""
    R = 0.95
    for c, turn, title in (((2.9, 2.4), 0.0, "no circulation"), ((8.5, 2.4), 1.25, "clockwise circulation")):
        region = (c[0] - 2.6, c[0] + 2.6, 0.55, 4.25)

        def psi(X, Y, c=c, turn=turn):
            x, y = X - c[0], Y - c[1]
            square = x**2 + y**2
            return y*(1 - R**2/square) + turn*np.log(np.sqrt(square)/R)

        levels = np.array([-1.6, -1.15, -0.75, -0.4, -0.12, 0.12, 0.4, 0.75, 1.15, 1.6]) + (0.45 if turn else 0.0)
        stream_lines(ax, psi, levels, region, mask=lambda X, Y, c=c: (X - c[0])**2 + (Y - c[1])**2 < R**2, n=361)
        disk(ax, c, R, z=3)
        offset = -math.degrees(math.asin(turn/(2*R))) if turn else 0.0
        for a in (180 - offset, offset):
            point(ax, (c[0] + R*math.cos(math.radians(a)), c[1] + R*math.sin(math.radians(a))))
        note(ax, (c[0], 0.22), title)
        if turn:
            turning(ax, c, 0.5, 200, -20, clockwise=True)
            sym(ax, (c[0], c[1] - 0.05), r"\Gamma", size="small")
            vector(ax, (c[0], c[1] + R), (c[0], c[1] + R + 1.0))
            sym(ax, (c[0] + 0.3, c[1] + R + 0.9), "F_L", size="small")
        else:
            dim(ax, c, (c[0] + R*math.cos(math.radians(-40)), c[1] + R*math.sin(math.radians(-40))), 0, "R", label_pad=0.2)
            line(ax, c, (c[0] + R*math.cos(math.radians(50)), c[1] + R*math.sin(math.radians(50))), color=fs.INK2, lw=fs.LW["thin"], z=4)
            dash(ax, c, (c[0] + R, c[1]), z=4)
            arc(ax, c, 0.45, 0, 50, z=4)
            sym(ax, (c[0] + 0.62, c[1] + 0.25), r"\theta", size="small")
    sym(ax, (0.6, 4.5), "U", size="small")


@figure("fluids", 7.6, 4.6)
def vortex_wall(ax):
    """A vortex beside a wall moves along it as if carried by its image, a vortex of the opposite turn behind the wall"""
    wall, h, cx = 2.2, 1.15, 3.8
    region = (0.5, 7.1, wall, 4.4)

    def psi(X, Y):
        x = X - cx
        return -np.log((x**2 + (Y - wall - h)**2)/(x**2 + (Y - wall + h)**2))

    stream_lines(ax, psi, [0.35, 0.8, 1.4, 2.3, 3.6], region, n=401)
    ground(ax, 0.5, 7.1, wall)
    p, image = (cx, wall + h), (cx, wall - h)
    disk(ax, p, 0.08, fc=fs.INK, z=4)
    ax.add_patch(Circle(image, 0.08, facecolor="white", edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=4))
    turning(ax, image, 0.42, 200, -20, clockwise=True, color=fs.INK2)
    turning(ax, p, 0.2, 20, 250)
    sym(ax, (p[0] - 0.05, p[1] + 0.62), r"\Gamma", size="small")
    sym(ax, (image[0] + 0.85, image[1] - 0.25), r"-\Gamma", size="small")
    dim(ax, (cx, wall), p, 1.5, "h")
    dim(ax, image, (cx, wall), 1.5, "h")
    vector(ax, (p[0] + 0.2, p[1]), (p[0] + 1.3, p[1]))
    sym(ax, (p[0] + 1.5, p[1] + 0.05), "V", ha="left")
    note(ax, (image[0] - 0.9, image[1] + 0.3), "image")


@figure("fluids", 7.6, 4.6)
def sphere_flow(ax):
    """Potential flow around a sphere, with the angle measured from the direction the stream comes from or goes to"""
    c, R = (3.8, 2.3), 1.0
    region = (0.5, 7.1, 0.4, 4.2)

    def psi(X, Y):
        x, y = X - c[0], Y - c[1]
        r = np.sqrt(x**2 + y**2)
        return np.sign(y)*0.5*y**2*(1 - R**3/r**3)                       # Stokes's stream function, in a plane through the axis

    levels = [-1.25, -0.72, -0.34, -0.1, 0.1, 0.34, 0.72, 1.25]          # even steps of the flow through rings: r squared
    stream_lines(ax, psi, levels, region, mask=lambda X, Y: (X - c[0])**2 + (Y - c[1])**2 < R**2, n=361)
    disk(ax, c, R, z=3)
    centerline(ax, (0.5, c[1]), (7.1, c[1]))
    line(ax, c, (c[0] + R*math.cos(math.radians(125)), c[1] + R*math.sin(math.radians(125))), color=fs.INK2, lw=fs.LW["thin"], z=4)
    arc(ax, c, 0.45, 125, 180, z=4)
    sym(ax, (c[0] - 0.62, c[1] + 0.28), r"\theta", size="small")
    sym(ax, (0.75, 4.3), "U", size="small")
    sym(ax, (c[0] + 0.35, c[1] - 0.4), "r", size="small")
    thin(ax, c, (c[0] + 0.7, c[1] - 0.7), z=4)


@figure("fluids", 10.4, 4.6)
def panel_method(ax):
    """A body's outline as straight panels, and the distances and the angle that give the velocity one panel's source or vortex puts at a point"""
    t = (1 - np.cos(np.linspace(0, math.pi, 9)))/2
    half = 0.9*(0.2969*np.sqrt(t) - 0.1260*t - 0.3516*t**2 + 0.2843*t**3 - 0.1036*t**4)
    camber = 0.04*4*t*(1 - t)
    xs = np.concatenate([t[::-1], t[1:]])
    ys = np.concatenate([(camber + half)[::-1], (camber - half)[1:]])
    X, Y = 0.5 + 4.4*xs, 2.1 + 4.4*ys
    poly(ax, list(zip(X, Y)), fc=SOLID, ec=fs.INK, z=3)
    for x, y in zip(X, Y):
        ax.add_patch(Circle((x, y), 0.055, facecolor="white", edgecolor=fs.INK, lw=fs.LW["thin"], zorder=4))
    for x, y in zip((X[:-1] + X[1:])/2, (Y[:-1] + Y[1:])/2):
        ax.plot([x], [y], marker="x", ms=3.5, color=fs.INK2, mew=fs.LW["thin"], zorder=4)
    note(ax, (2.7, 0.6), "corners, and the middle of each panel")
    for y in (3.9, 1.0):
        flow(ax, (0.3, y), (1.3, y + 0.18))
    sym(ax, (0.8, 4.35), "U", size="small")
    # one panel and a point
    a, b, p = np.array([6.4, 1.3]), np.array([9.0, 1.9]), np.array([7.9, 3.9])
    line(ax, tuple(a), tuple(b), lw=2.4, z=3)
    for end in (a, b):
        ax.add_patch(Circle(tuple(end), 0.07, facecolor="white", edgecolor=fs.INK, lw=fs.LW["thin"], zorder=4))
    thin(ax, tuple(a), tuple(p))
    thin(ax, tuple(b), tuple(p))
    point(ax, tuple(p))
    sym(ax, tuple((a + p)/2 + np.array([-0.3, 0.1])), "r_1", size="small")
    sym(ax, tuple((b + p)/2 + np.array([0.32, 0.1])), "r_2", size="small")
    first, second = (math.degrees(math.atan2(*(end - p)[::-1])) for end in (a, b))
    arc(ax, tuple(p), 0.7, first, second)
    sym(ax, (p[0] + 0.08, p[1] - 0.95), r"\beta", size="small")
    way = (b - a)/np.hypot(*(b - a))
    vector(ax, tuple((a + b)/2 - 0.5*way + np.array([0.1, -0.42])), tuple((a + b)/2 + 0.5*way + np.array([0.1, -0.42])), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, tuple((a + b)/2 + np.array([0.35, -0.75])), r"\sigma,\ \gamma", size="small")


# ========================================================= compressible flow

def _gas_dynamics():
    """The relations of compressible flow, in plain numbers"""
    from kilojoule.formulas import _compressible

    return _compressible


@figure("fluids", 8.6, 4.4)
def mach_cone(ax):
    """A source of sound that moves faster than sound: the waves it has sent out lie inside a cone of half-angle mu, the Mach angle"""
    tip, mach = np.array([7.6, 2.2]), 2.0
    mu = math.asin(1/mach)
    for back in (1.0, 2.0, 3.0, 4.0):
        ax.add_patch(Circle((tip[0] - back, tip[1]), back/mach, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], zorder=2))
        point(ax, (tip[0] - back, tip[1]), r=0.04)
    for sign in (1, -1):
        line(ax, tuple(tip), (tip[0] - 4.4*math.cos(mu), tip[1] + sign*4.4*math.sin(mu)), lw=fs.LW["outline"])
    dash(ax, (0.6, tip[1]), tuple(tip))
    point(ax, tuple(tip))
    vector(ax, tuple(tip), (tip[0] + 0.8, tip[1]))
    sym(ax, (tip[0] + 0.5, tip[1] + 0.3), "V", size="small")
    arc(ax, tuple(tip), 1.6, 180 - math.degrees(mu), 180)
    middle = tip + 1.6*np.array([-math.cos(mu/2), math.sin(mu/2)])   # of the arc: the label is outside, clear of the waves
    thin(ax, tuple(middle), (tip[0] - 0.95, tip[1] + 0.95))
    sym(ax, (tip[0] - 0.8, tip[1] + 1.08), r"\mu", size="small")
    back = 4.0
    center = np.array([tip[0] - back, tip[1]])
    touch = center + back/mach*np.array([math.sin(mu), math.cos(mu)])
    thin(ax, tuple(center), tuple(touch))
    sym(ax, tuple((center + touch)/2 + np.array([-0.32, 0.05])), "c\\,t", size="small")
    dim(ax, tuple(center), tuple(tip), -1.55, text="$V\\,t$")
    note(ax, (tip[0] - 0.65, tip[1] + 1.8), "no sound outside the cone")


@figure("fluids", 10.4, 4.2)
def stagnation_state(ax):
    """A flow brought to rest at the nose of a body, where it has its stagnation temperature and pressure; a supersonic flow passes through a shock first"""
    # subsonic: a blunt nose
    c = (3.6, 2.1)
    poly(ax, [(c[0], c[1] + 0.9), (4.9, c[1] + 0.9), (4.9, c[1] - 0.9), (c[0], c[1] - 0.9),
              *[(c[0] + 0.9*math.cos(a), c[1] + 0.9*math.sin(a)) for a in np.linspace(-math.pi/2, -3*math.pi/2, 40)]], fc=SOLID, ec=fs.INK, z=3)
    t = np.linspace(0, 1, 50)
    for lift in (0.5, 1.1):
        for sign in (1, -1):
            xs = 0.4 + 4.4*t
            ys = c[1] + sign*(lift + (0.65 if lift < 1 else 0.35)*np.clip((t - 0.25)/0.45, 0, 1)**2*(3 - 2*np.clip((t - 0.25)/0.45, 0, 1)))
            stream(ax, xs, ys)
    flow(ax, (0.4, c[1]), (c[0] - 0.95, c[1]))
    point(ax, (c[0] - 0.9, c[1]))
    sym(ax, (1.0, c[1] + 0.3), "T,\\ V", size="small")
    sym(ax, (c[0] - 0.25, c[1]), "T_0,\\ p_0", size="small")
    note(ax, (2.6, 0.3), "subsonic")
    # supersonic: a Pitot tube behind its own shock
    q = (8.5, 2.1)
    poly(ax, [(q[0], q[1] + 0.22), (10.0, q[1] + 0.22), (10.0, q[1] - 0.22), (q[0], q[1] - 0.22)], fc=SOLID, ec=fs.INK, z=3)
    poly(ax, [(q[0], q[1] + 0.08), (10.0, q[1] + 0.08), (10.0, q[1] - 0.08), (q[0], q[1] - 0.08)], fc="white", ec=fs.INK2, lw=fs.LW["thin"], z=3.5)
    bow = np.linspace(-1.5, 1.5, 60)
    ax.plot(q[0] - 0.45 + 0.42*bow**2, q[1] + bow, color=fs.ROLE["heat"], lw=2, zorder=4)
    for y in (-1.0, 0.0, 1.0):
        flow(ax, (5.9, q[1] + y), (7.0, q[1] + y))
    sym(ax, (6.45, q[1] + 1.45), r"\mathrm{Ma}_1,\ p_1", size="small")
    sym(ax, (q[0] + 0.75, q[1] + 0.55), "p_{02}", size="small")
    note(ax, (q[0] - 0.9, 0.3), "supersonic: a shock ahead of the tube")


@figure("fluids", 8.4, 3.8)
def shock_control_volume(ax):
    """A control volume around a normal shock: what enters at 1 leaves at 2"""
    box(ax, 0.5, 1.0, 7.4, 1.9, fc=fs.FLUID["neutral"])
    line(ax, (0.5, 2.9), (7.9, 2.9))
    line(ax, (0.5, 1.0), (7.9, 1.0))
    line(ax, (4.2, 1.0), (4.2, 2.9), color=fs.ROLE["heat"], lw=2.2, z=4)
    ax.add_patch(Rectangle((3.3, 0.75), 1.8, 2.4, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (5, 3)), zorder=5))
    flow(ax, (1.3, 1.95), (3.0, 1.95))
    flow(ax, (5.4, 1.95), (6.3, 1.95))
    fs.marker(ax, (3.3, 3.42), "1", r=0.2)
    fs.marker(ax, (5.1, 3.42), "2", r=0.2)
    sym(ax, (1.9, 2.5), r"\rho_1,\ V_1,\ p_1,\ h_1", size="small")
    sym(ax, (6.5, 2.5), r"\rho_2,\ V_2,\ p_2,\ h_2", size="small")
    note(ax, (4.2, 0.35), "shock")


@figure("fluids", 8.8, 5.0)
def oblique_shock_geometry(ax):
    """The velocity ahead of an oblique shock and behind it, each in its parts along the shock and normal to it"""
    beta, theta = math.radians(48), math.radians(17)
    foot = np.array([2.6, 0.7])
    along = np.array([math.cos(beta), math.sin(beta)])
    normal = np.array([math.sin(beta), -math.cos(beta)])
    line(ax, tuple(foot), tuple(foot + 5.4*along), color=fs.ROLE["heat"], lw=2.2, z=3)
    poly(ax, [tuple(foot), (8.4, foot[1]), (8.4, foot[1] + 5.8*math.tan(theta))], fc=SOLID, ec=fs.INK, z=2)
    line(ax, (0.4, foot[1]), tuple(foot))
    p = foot + 3.2*along
    V1 = 2.3
    start = p - np.array([V1, 0.0])
    vector(ax, tuple(start), tuple(p))
    n1, t1 = V1*math.sin(beta), V1*math.cos(beta)
    vector(ax, tuple(start), tuple(start + t1*along), color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, tuple(start + t1*along), tuple(p), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, tuple(start + np.array([0.9, -0.28])), "V_1", size="small")
    sym(ax, tuple(start + 0.5*t1*along + np.array([-0.38, 0.12])), "V_t", size="small")
    sym(ax, tuple(start + t1*along + 0.5*n1*normal + np.array([0.2, 0.3])), "V_{n1}", size="small")
    n2 = 0.45*n1
    V2 = np.array([t1, 0])[0]*along + n2*normal
    vector(ax, tuple(p), tuple(p + V2))
    vector(ax, tuple(p), tuple(p + t1*along), color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, tuple(p + t1*along), tuple(p + V2), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, tuple(p + V2 + np.array([0.3, -0.1])), "V_2", size="small")
    sym(ax, tuple(p + t1*along + 0.5*n2*normal + np.array([0.32, 0.22])), "V_{n2}", size="small")
    sym(ax, tuple(p + 0.55*t1*along + np.array([-0.35, 0.1])), "V_t", size="small")
    arc(ax, tuple(foot), 1.1, 0, 48)
    sym(ax, (foot[0] + 1.35, foot[1] + 0.5), r"\beta", size="small")
    arc(ax, tuple(foot), 2.6, 0, 17)
    sym(ax, (foot[0] + 2.85, foot[1] + 0.36), r"\theta", size="small")
    sym(ax, (1.1, 3.9), r"\mathrm{Ma}_1", size="small")
    sym(ax, (7.6, 4.2), r"\mathrm{Ma}_2", size="small")


@plot("fluids", 4.4, 3.0)
def deflection_curve(ax):
    """The deflection of the flow against the shock's angle, at four Mach numbers, with the largest deflection of each marked"""
    c = _gas_dynamics()
    for index, mach in enumerate((1.5, 2.0, 3.0, 5.0)):
        angles = np.linspace(c.mach_angle(mach), math.pi/2, 200)
        ax.plot(np.degrees(angles), [math.degrees(c.deflection(mach, a, 1.4)) for a in angles], color=fs.SERIES[index], lw=fs.LW["data"])
        at = c.strongest_turn_angle(mach, 1.4)
        ax.plot([math.degrees(at)], [math.degrees(c.max_deflection(mach, 1.4))], marker="o", ms=3.5, color=fs.INK, ls="none")
        ax.text(math.degrees(at), math.degrees(c.max_deflection(mach, 1.4)) + 1.2, f"{mach:g}", ha="center", color=fs.SERIES[index], fontsize=fs.FONT["small"])
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 48)
    ax.set_xlabel(r"shock angle, $\beta$ (deg)", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"deflection, $\theta$ (deg)", fontsize=fs.FONT["small"])
    ax.text(12, 42, r"$\mathrm{Ma}_1$ on each curve, $\gamma = 1.4$", color=fs.INK2, fontsize=fs.FONT["small"])


def _duct_line(ax, ratios, entropy, places):
    for machs, color, style, label, at in ((np.geomspace(0.12, 1, 120), fs.SERIES[0], "-", "subsonic", places[0]),
                                           (np.geomspace(1, 4, 120), fs.SERIES[1], "--", "supersonic", places[1])):
        ax.plot([entropy(m) for m in machs], [ratios(m)["T"] for m in machs], color=color, ls=style, lw=fs.LW["data"])
        ax.text(*at, label, color=color, fontsize=fs.FONT["small"], ha="center")
    ax.plot([0], [1], marker="o", ms=4, color=fs.INK, ls="none")
    ax.text(0.06, 1.0, "Mach 1", fontsize=fs.FONT["small"], color=fs.INK, va="center")
    ax.set_xlabel("entropy above the sonic state, $(s - s^*)/R$", fontsize=fs.FONT["small"])
    ax.set_ylabel("temperature, $T/T^*$", fontsize=fs.FONT["small"])


@plot("fluids", 4.4, 3.0)
def fanno_line(ax):
    """The Fanno line: the states of an adiabatic flow with friction in a duct of constant area, on temperature-entropy axes"""
    c = _gas_dynamics()
    _duct_line(ax, lambda m: c.fanno_ratios(m, 1.4), lambda m: -math.log(c.fanno_ratios(m, 1.4)["p_0"]), ((-1.0, 1.24), (-1.6, 0.62)))
    ax.set_xlim(-2.4, 0.6)
    ax.set_ylim(0.2, 1.3)
    ax.annotate("", xy=(-0.25, 1.125), xytext=(-1.2, 1.18), arrowprops={"arrowstyle": "->", "color": fs.INK2, "lw": fs.LW["thin"]})
    ax.annotate("", xy=(-0.25, 0.72), xytext=(-1.0, 0.47), arrowprops={"arrowstyle": "->", "color": fs.INK2, "lw": fs.LW["thin"]})
    ax.text(-0.85, 0.27, "friction: toward Mach 1", color=fs.INK2, fontsize=fs.FONT["small"])


@plot("fluids", 4.4, 3.0)
def rayleigh_line(ax):
    """The Rayleigh line: the states of a frictionless flow with heating in a duct of constant area, on temperature-entropy axes"""
    c = _gas_dynamics()

    def entropy(m):
        return 1.4/0.4*math.log(m**2*(2.4/(1 + 1.4*m**2))**(2.4/1.4))

    _duct_line(ax, lambda m: c.rayleigh_ratios(m, 1.4), entropy, ((-4.3, 0.6), (-1.3, 0.2)))
    ax.set_xlim(-6.5, 0.9)
    ax.set_ylim(0, 1.25)
    ax.annotate("", xy=(-1.0, 0.82), xytext=(-3.0, 0.36), arrowprops={"arrowstyle": "->", "color": fs.INK2, "lw": fs.LW["thin"]})
    ax.text(-6.3, 1.12, "heating moves the flow toward Mach 1", color=fs.INK2, fontsize=fs.FONT["small"])


@plot("fluids", 4.6, 3.2)
def nozzle_regimes(ax):
    """The pressure along a converging-diverging nozzle as the back pressure is lowered: subsonic, a shock in the nozzle, and supersonic to the exit"""
    c = _gas_dynamics()
    g, exit_area, throat = 1.4, 2.5, 0.35
    x = np.linspace(0, 1, 301)
    s = np.clip((x - throat)/(1 - throat), 0, 1)
    area = np.where(x <= throat, 1 + 1.4*np.cos(math.pi/2*np.clip(x/throat, 0, 1))**2, 1 + (exit_area - 1)*(1.5*s**2 - 0.5*s**3))
    after = x > throat

    def pressure(sonic=1.0, fast=False, stagnation=1.0):
        return np.array([stagnation/c.pressure_ratio(c.mach_from_area(max(a/sonic, 1.0), g, bool(fast and far)), g)
                         for a, far in zip(area, after)])

    sub, sup = pressure(), pressure(fast=True)
    ax.plot(x, pressure(sonic=0.8), color=fs.INK2, lw=fs.LW["thin"])                    # not choked
    ax.plot(x, sub, color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot(x, sup, color=fs.SERIES[0], lw=fs.LW["data"])
    for at, color in ((1.5, fs.SERIES[1]), (2.1, fs.SERIES[2])):
        ahead = c.mach_from_area(at, g, True)
        loss = c.shock_stagnation_pressure(ahead, g)
        behind = pressure(sonic=1/loss, stagnation=loss)
        k = int(np.argmax(after & (area >= at)))
        ax.plot([x[k], x[k]], [sup[k], behind[k]], color=color, lw=fs.LW["data"])
        ax.plot(x[k:], behind[k:], color=color, lw=fs.LW["data"])
    ax.axvline(throat, color=fs.RULE, lw=fs.LW["thin"], ls=":")
    ax.text(throat, 1.03, "throat", ha="center", color=fs.INK2, fontsize=fs.FONT["small"])
    ax.text(1.02, sub[-1] - 0.09, "choked,\nsubsonic", va="center", color=fs.SERIES[0], fontsize=fs.FONT["small"])
    ax.text(1.02, sup[-1], "design", va="center", color=fs.SERIES[0], fontsize=fs.FONT["small"])
    ax.text(1.02, 0.55, "shock\ninside", va="center", color=fs.SERIES[1], fontsize=fs.FONT["small"])
    ax.text(1.02, 1.04, "not choked", va="center", color=fs.INK2, fontsize=fs.FONT["small"])
    ax.set_xlim(0, 1.32)
    ax.set_ylim(0, 1.1)
    ax.set_xticks([])
    ax.set_xlabel("distance along the nozzle", fontsize=fs.FONT["small"])
    ax.set_ylabel("pressure, $p/p_0$", fontsize=fs.FONT["small"])


@figure("fluids", 9.0, 4.4)
def nozzle_thrust(ax):
    """A nozzle's thrust: the momentum of its jet, and its exit's pressure above the surroundings' on the exit's area"""
    t = np.linspace(0, 1, 80)
    x, yc = 1.6 + 4.4*t, 2.2
    hgt = np.where(t < 0.3, 0.5 + 0.7*np.cos(np.pi*t/0.6)**2, 0.5 + 0.75*np.clip((t - 0.3)/0.7, 0, None)**0.7)
    poly(ax, [(1.0, yc + 1.2), (1.6, yc + 1.2), *zip(x, yc + hgt), *zip(x[::-1], (yc - hgt)[::-1]), (1.6, yc - 1.2), (1.0, yc - 1.2)], fc=fs.FLUID["neutral"])
    ax.plot([1.0, 1.0, 1.6, *x], [yc - 1.2, yc + 1.2, yc + 1.2, *(yc + hgt)], color=fs.INK, lw=fs.LW["outline"], zorder=3)
    ax.plot([1.0, 1.6, *x], [yc - 1.2, yc - 1.2, *(yc - hgt)], color=fs.INK, lw=fs.LW["outline"], zorder=3)
    for y in (-0.6, 0.0, 0.6):
        flow(ax, (6.2, yc + y), (7.7, yc + y))
    sym(ax, (7.2, yc + 1.05), r"\dot{m},\ V_e", size="small")
    dim(ax, (6.0, yc - hgt[-1]), (6.0, yc + hgt[-1]), -0.0, "A_e", label_pad=0.3)
    sym(ax, (5.45, yc - 0.55), "p_e", size="small")
    sym(ax, (7.6, 0.55), r"p_{\mathrm{amb}}", size="small")
    vector(ax, (1.0, yc), (0.1, yc))
    sym(ax, (0.45, yc + 0.32), "F", size="small")
    note(ax, (2.3, yc), "$p_0,\\ T_0$")


@figure("fluids", 8.8, 4.8)
def cone_shock(ax):
    """A cone in a supersonic flow: the shock is a cone too, and the flow goes on turning between the shock and the surface"""
    tip, cone, shock = np.array([3.0, 2.4]), math.radians(20), math.radians(37.8)
    poly(ax, [tuple(tip), (8.4, tip[1] + 5.4*math.tan(cone)), (8.4, tip[1] - 5.4*math.tan(cone))], fc=SOLID, ec=fs.INK, z=3)
    for sign in (1, -1):
        line(ax, tuple(tip), (tip[0] + 2.75, tip[1] + sign*2.75*math.tan(shock)), color=fs.ROLE["heat"], lw=2.2, z=4)
    centerline(ax, (0.4, tip[1]), (8.6, tip[1]))
    for height in (0.6, 1.15):
        cross = tip[0] + height/math.tan(shock)
        s = np.linspace(0, 1, 30)
        run = 8.2 - cross
        xs = cross + run*s
        turn = math.radians(13) + (cone - math.radians(13))*s            # past the shock the flow turns on toward the cone's angle
        ys = tip[1] + height + np.concatenate([[0], np.cumsum(np.tan(turn[:-1])*np.diff(xs))])
        ax.plot([0.5, cross], [tip[1] + height, tip[1] + height], color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=2)
        stream(ax, xs, ys)
        flow(ax, (0.8, tip[1] + height), (1.8, tip[1] + height))
    arc(ax, tuple(tip), 1.5, 0, 20)
    sym(ax, (tip[0] + 1.85, tip[1] + 0.3), r"\theta_c", size="small")
    arc(ax, tuple(tip), 0.9, 0, 37.8, z=5)
    sym(ax, (tip[0] + 0.55, tip[1] + 0.62), r"\beta", size="small")
    sym(ax, (1.2, 4.4), r"\mathrm{Ma}_1", size="small")
    sym(ax, (6.2, tip[1] + 2.15), r"\mathrm{Ma}_s", size="small")
    thin(ax, (6.3, tip[1] + 1.95), (6.6, tip[1] + 1.4))


@figure("fluids", 9.0, 4.8)
def supersonic_plate(ax):
    """A flat plate at an angle of attack in a supersonic flow: an expansion fan and a shock at each edge, and an even pressure on each side"""
    lead, alpha, chord = np.array([3.0, 2.9]), math.radians(12), 3.4
    trail = lead + chord*np.array([math.cos(alpha), -math.sin(alpha)])
    line(ax, tuple(lead), tuple(trail), lw=3, z=4)
    for y in (4.0, 2.9, 1.3):
        flow(ax, (0.4, y), (1.6, y))
    sym(ax, (1.0, 4.4), r"\mathrm{Ma}", size="small")
    for a in (62, 52, 42):                                             # fans: above the leading edge, below the trailing edge
        thin(ax, tuple(lead), tuple(lead + 1.7*np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])))
        thin(ax, tuple(trail), tuple(trail + 1.5*np.array([math.cos(math.radians(a + 6)), -math.sin(math.radians(a + 6))])))
    line(ax, tuple(lead), tuple(lead + 2.1*np.array([math.cos(math.radians(46)), -math.sin(math.radians(46))])), color=fs.ROLE["heat"], lw=2, z=3)
    line(ax, tuple(trail), tuple(trail + 1.7*np.array([math.cos(math.radians(40)), math.sin(math.radians(40))])), color=fs.ROLE["heat"], lw=2, z=3)
    dash(ax, tuple(lead), (lead[0] + 3.9, lead[1]))
    arc(ax, tuple(lead), 2.6, -12, 0)
    sym(ax, (lead[0] + 2.95, lead[1] - 0.3), r"\alpha", size="small")
    middle = (lead + trail)/2
    note(ax, tuple(middle + np.array([0.5, 0.75])), "lower pressure")
    note(ax, tuple(middle + np.array([-0.35, -0.85])), "higher pressure")
    vector(ax, tuple(middle), tuple(middle + 1.5*np.array([math.sin(alpha), math.cos(alpha)])))
    sym(ax, tuple(middle + 1.75*np.array([math.sin(alpha), math.cos(alpha)]) + np.array([0.25, 0])), "F", size="small")
    note(ax, (lead[0] + 0.9, 4.45), "fan")
    note(ax, (lead[0] + 1.6, 0.75), "shock")


@plot("fluids", 4.0, 2.8)
def compressibility_correction(ax):
    """How the pressure coefficient of a thin body grows with the Mach number of a subsonic flow"""
    mach = np.linspace(0, 0.9, 120)
    ax.plot(mach, 1/np.sqrt(1 - mach**2), color=fs.SERIES[0], lw=fs.LW["data"])
    ax.axvspan(0.7, 0.9, color=fs.RULE, alpha=0.35, lw=0)
    ax.text(0.8, 1.08, "shocks\nappear", ha="center", color=fs.INK2, fontsize=fs.FONT["small"])
    ax.set_xlim(0, 0.9)
    ax.set_ylim(1, 2.4)
    ax.set_xlabel("Mach number of the stream", fontsize=fs.FONT["small"])
    ax.set_ylabel("$C_p/C_{p,0}$", fontsize=fs.FONT["small"])


# ================================================================== solids

DARK = "#b9bec4"    # a second solid beside a plain one: a pin, a stiffer material


def body(ax, x, y, w, h, fc=SOLID, z=2):
    """An uncut solid: a rectangle in a plain tint, with its outline"""
    return ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=z))


def cut(ax, x, y, w, h, z=2):
    """A cut section, in the tint of metal"""
    return solid(ax, x, y, w, h, "metal", z=z)


def wall(ax, x, y0, y1, left=True):
    """A built-in support: a line with hatch marks on the side away from the member"""
    line(ax, (x, y0), (x, y1))
    d = -0.16 if left else 0.16
    for y in np.arange(y0 + 0.1, y1 + 0.01, 0.2):
        thin(ax, (x, y), (x + d, y - 0.14), z=2)


def pin(ax, x, y, s=0.24):
    """A pin support under the point (x, y): a triangle on the ground"""
    ax.add_patch(Polygon([(x, y), (x - s, y - 1.5*s), (x + s, y - 1.5*s)], closed=True, facecolor="white", edgecolor=fs.INK,
                         lw=fs.LW["outline"], zorder=4))
    ground(ax, x - 1.6*s, x + 1.6*s, y - 1.5*s)


def roller(ax, x, y, s=0.24):
    """A roller support under the point (x, y): a triangle on two wheels"""
    ax.add_patch(Polygon([(x, y), (x - s, y - 1.1*s), (x + s, y - 1.1*s)], closed=True, facecolor="white", edgecolor=fs.INK,
                         lw=fs.LW["outline"], zorder=4))
    for dx in (-0.5*s, 0.5*s):
        ax.add_patch(Circle((x + dx, y - 1.4*s), 0.28*s, facecolor="white", edgecolor=fs.INK, lw=fs.LW["thin"], zorder=4))
    ground(ax, x - 1.6*s, x + 1.6*s, y - 1.7*s)


def spread(ax, x0, x1, y, h=0.5, n=7, h1=None, up=False):
    """A distributed load on the line y from x0 to x1: a row of arrows under a line, h high at x0 and h1 at x1"""
    h1 = h if h1 is None else h1
    sign = -1 if up else 1
    for x in np.linspace(x0, x1, n):
        high = h + (h1 - h)*(x - x0)/(x1 - x0)
        if high > 0.14:
            vector(ax, (x, y + sign*high), (x, y), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    thin(ax, (x0, y + sign*h), (x1, y + sign*h1))


def sag(ax, xs, ys):
    """A deflected shape: a dashed curve"""
    return ax.plot(xs, ys, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=3)[0]


def twist(ax, c, rx, ry, a0, a1):
    """A torque about an axis seen from the side: part of an ellipse around the axis, with a head where it ends"""
    t = np.radians(np.linspace(a0, a1, 60))
    xs, ys = c[0] + rx*np.cos(t), c[1] + ry*np.sin(t)
    ax.plot(xs[:-4], ys[:-4], color=fs.INK, lw=fs.LW["flow"], zorder=6, solid_capstyle="round")
    return ax.add_patch(FancyArrowPatch((xs[-6], ys[-6]), (xs[-1], ys[-1]), arrowstyle="-|>,head_length=0.22,head_width=0.09",
                                        mutation_scale=72*fs.UNIT, color=fs.INK, lw=fs.LW["flow"], zorder=6, shrinkA=0, shrinkB=0))


def plane_element(ax, c, s, angle=0.0, names=(r"\sigma_x", r"\sigma_y", r"\tau_{xy}"), a=0.7, fc=SOLID, size="small"):
    """A square element of side s at c, turned by an angle in degrees, with a normal stress on each face and the
    shear stresses along them in their positive senses; a name left out leaves its arrows out"""
    t = math.radians(angle)
    ex, ey = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    c, h = np.asarray(c, float), s/2
    poly(ax, [tuple(c + h*(i*ex + j*ey)) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], fc=fc, ec=fs.INK, z=2)
    for n, along, k in ((ex, ey, 0), (ey, ex, 1), (-ex, -ey, 0), (-ey, -ex, 1)):
        face = c + h*n
        if names[k]:
            vector(ax, tuple(face + 0.3*n), tuple(face + (0.3 + a)*n))
        if names[2]:
            p = face + 0.15*n
            vector(ax, tuple(p - 0.36*s*along), tuple(p + 0.36*s*along), color=fs.INK2, lw=fs.LW["thin"], head=0.17)
    if names[0]:
        sym(ax, tuple(c + (h + 0.3 + a + 0.3)*ex), names[0], size=size)
    if names[1]:
        sym(ax, tuple(c + (h + 0.3 + a + 0.26)*ey), names[1], size=size)
    if names[2]:
        sym(ax, tuple(c + (h + 0.5)*ex + (0.36*s + 0.24)*ey), names[2], size=size)


def both_ways(ax, p1, p2, s=None, at=None, size="small"):
    """A length marked inside a body: a thin line with a head at each end"""
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="<|-|>,head_length=0.16,head_width=0.06", mutation_scale=72*fs.UNIT,
                                 color=fs.INK2, lw=fs.LW["thin"], zorder=6, shrinkA=0, shrinkB=0))
    if s:
        sym(ax, at, s, size=size)


def radius_line(ax, c, r, angle, s, out=0.24, size="small", start=0.0):
    """A radius drawn from c at an angle in degrees, with a head at the circle and its name beside its middle"""
    e = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    c = np.asarray(c, float)
    vector(ax, tuple(c + start*e), tuple(c + r*e), color=fs.INK2, lw=fs.LW["thin"], head=0.16)
    sym(ax, tuple(c + (start + r)/2*e + out*np.array([-e[1], e[0]])), s, size=size)


@figure("solids", 9.4, 3.6)
def axial_bar(ax):
    """A bar in tension: the force over the section's area is the stress, and the stretch over the length is the strain; the bar narrows as it stretches"""
    wall(ax, 1.0, 0.9, 2.9)
    body(ax, 1.0, 1.5, 5.2, 0.8)
    ax.add_patch(Rectangle((1.0, 1.56), 6.0, 0.68, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=3))
    vector(ax, (7.0, 1.9), (8.3, 1.9))
    sym(ax, (8.6, 1.9), "P")
    dim(ax, (1.0, 1.5), (6.2, 1.5), -0.6, "L")
    dim(ax, (6.2, 2.3), (7.0, 2.3), 0.45, r"\delta")
    dash(ax, (3.4, 1.25), (3.4, 2.55), z=4)
    sym(ax, (3.4, 2.82), "A", size="small")
    for y in (1.66, 1.82, 1.98, 2.14):
        vector(ax, (3.4, y), (4.05, y), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    sym(ax, (4.35, 2.62), r"\sigma", size="small")


@figure("solids", 12.6, 4.2)
def pin_shear(ax):
    """A pin in single shear and in double shear, and the bearing stress where it presses on a plate"""
    body(ax, 0.9, 2.5, 1.9, 0.4)
    body(ax, 1.9, 2.1, 1.9, 0.4)
    body(ax, 2.1, 1.85, 0.5, 1.3, fc=DARK, z=3)
    vector(ax, (0.9, 2.7), (0.25, 2.7))
    vector(ax, (3.8, 2.3), (4.45, 2.3))
    sym(ax, (0.45, 3.0), "F", size="small")
    sym(ax, (4.25, 2.0), "F", size="small")
    line(ax, (1.8, 2.5), (2.9, 2.5), color=fs.ROLE["heat"], ls=(0, (3, 2)), z=6)
    note(ax, (2.35, 1.1), "single shear")
    sym(ax, (2.35, 0.62), "V = F", size="small")
    body(ax, 5.6, 2.8, 1.9, 0.3)
    body(ax, 5.6, 1.9, 1.9, 0.3)
    body(ax, 6.5, 2.2, 2.1, 0.6)
    body(ax, 6.7, 1.65, 0.5, 1.7, fc=DARK, z=3)
    for y in (2.95, 2.05):
        vector(ax, (5.6, y), (5.0, y))
    sym(ax, (5.15, 2.5), "F/2", size="small")
    vector(ax, (8.6, 2.5), (9.25, 2.5))
    sym(ax, (9.1, 2.85), "F", size="small")
    for y in (2.8, 2.2):
        line(ax, (6.4, y), (7.5, y), color=fs.ROLE["heat"], ls=(0, (3, 2)), z=6)
    note(ax, (6.95, 1.1), "double shear")
    sym(ax, (6.95, 0.62), "V = F/2", size="small")
    body(ax, 10.0, 2.1, 1.5, 0.7)
    body(ax, 10.5, 1.5, 0.5, 1.9, fc=DARK, z=3)
    dim(ax, (10.5, 3.4), (11.0, 3.4), 0.3, "d")
    dim(ax, (11.5, 2.1), (11.5, 2.8), -0.3, "t")
    note(ax, (10.75, 1.1), "bearing")
    sym(ax, (10.75, 0.62), r"\sigma_b = F/(t\,d)", size="small")


@figure("solids", 7.0, 4.0)
def shear_element(ax):
    """A block sheared by a stress on its faces: the shear strain is the angle its sides turn by"""
    ground(ax, 1.4, 5.2, 0.9)
    ax.add_patch(Rectangle((1.9, 0.9), 2.6, 2.0, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=3))
    poly(ax, [(1.9, 0.9), (4.5, 0.9), (5.1, 2.9), (2.5, 2.9)], fc=SOLID, ec=fs.INK, z=2)
    vector(ax, (2.7, 3.15), (4.1, 3.15))
    sym(ax, (3.4, 3.45), r"\tau")
    dim(ax, (4.5, 2.9), (5.1, 2.9), 0.5, r"\delta_s")
    dim(ax, (1.9, 0.9), (1.9, 2.9), 0.55, "h")
    arc(ax, (1.9, 0.9), 1.3, 73.3, 90)
    sym(ax, (2.13, 2.45), r"\gamma", size="small")


@plot("solids", 4.6, 3.1)
def stress_strain_curve(ax):
    """A stress-strain curve of a ductile metal: the elastic slope, the yield strength by the 0.2 % offset, the ultimate strength, and the true stress above the engineering stress"""
    E, S_y, offset, n = 6000.0, 300.0, 0.01, 10
    stress = np.linspace(0, 400, 200)
    strain = stress/E + offset*(stress/S_y)**n
    neck = np.linspace(strain[-1], 0.32, 40)
    fall = 400 - 55*((neck - strain[-1])/(0.32 - strain[-1]))**2
    ax.plot(np.r_[strain, neck], np.r_[stress, fall], color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot(strain, stress*(1 + strain), color=fs.SERIES[1], lw=fs.LW["data"], ls="--")
    ax.plot([offset, offset + S_y/E], [0, S_y], color=fs.INK2, lw=fs.LW["thin"], ls=":")
    ax.plot([offset + S_y/E], [S_y], "o", color=fs.INK, ms=3.5)
    ax.plot([strain[-1]], [400], "o", color=fs.INK, ms=3.5)
    ax.text(0.075, S_y - 18, "$S_y$", fontsize=fs.FONT["small"], va="top")
    ax.text(strain[-1], 418, "$S_{ut}$", fontsize=fs.FONT["small"], ha="center")
    ax.plot([0.012, 0.03, 0.03], [72, 72, 180], color=fs.INK2, lw=fs.LW["thin"])
    ax.text(0.034, 120, "$E$", fontsize=fs.FONT["small"], va="center")
    ax.text(0.2, 500, "true", color=fs.SERIES[1], fontsize=fs.FONT["small"], ha="right")
    ax.text(0.29, 330, "engineering", color=fs.SERIES[0], fontsize=fs.FONT["small"], ha="center", va="top")
    ax.set_xlim(0, 0.34)
    ax.set_ylim(0, 540)
    _bare(ax, r"strain, $\varepsilon$", r"stress, $\sigma$")


@figure("solids", 9.6, 4.8)
def stress_element(ax):
    """The stresses on a small cube of material: a normal stress on each face, and the shear stresses in the x-y plane"""
    f, d = np.array([1.5, 1.2]), np.array([0.75, 0.55])
    s = 2.0
    front = [f, f + (s, 0), f + (s, s), f + (0, s)]
    poly(ax, [tuple(p) for p in front], fc=SOLID, ec=fs.INK, z=3)
    poly(ax, [tuple(front[3]), tuple(front[2]), tuple(front[2] + d), tuple(front[3] + d)], fc="#e6e8ea", ec=fs.INK, z=2)
    poly(ax, [tuple(front[1]), tuple(front[1] + d), tuple(front[2] + d), tuple(front[2])], fc="#cdd1d5", ec=fs.INK, z=2)
    right = f + (s, s/2) + d/2
    top = f + (s/2, s) + d/2
    vector(ax, tuple(right + (0.1, 0)), tuple(right + (1.2, 0)))
    sym(ax, tuple(right + (1.5, 0.0)), r"\sigma_x", size="small")
    vector(ax, tuple(top + (0, 0.1)), tuple(top + (0, 1.1)))
    sym(ax, tuple(top + (0.38, 0.95)), r"\sigma_y", size="small")
    center = f + (s/2, s/2)
    vector(ax, tuple(center), tuple(center - 1.5*d))
    sym(ax, tuple(center - 1.5*d + (-0.1, -0.28)), r"\sigma_z", size="small")
    o = np.array([0.95, 3.7])
    for e, name in (((0.7, 0), "x"), ((0, 0.7), "y"), (tuple(-0.55*d), "z")):
        fs.axis_arrow(ax, tuple(o), tuple(o + e))
        sym(ax, tuple(o + 1.3*np.array(e)), name, size="small")
    plane_element(ax, (7.3, 2.4), 1.5, a=0.6)
    note(ax, (7.3, 0.3), "plane stress")


@figure("solids", 10.2, 4.2)
def thermal_bar(ax):
    """A bar that warms: free at one end it lengthens, and held between walls it is compressed"""
    wall(ax, 1.0, 2.5, 3.8)
    body(ax, 1.0, 2.85, 4.4, 0.6)
    ax.add_patch(Rectangle((5.4, 2.85), 0.6, 0.6, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=3))
    dim(ax, (5.4, 3.45), (6.0, 3.45), 0.35, r"\delta_T")
    sym(ax, (3.2, 3.15), r"\alpha,\ \Delta T", size="small")
    sym(ax, (8.3, 3.15), r"\delta_T = \alpha\,\Delta T\,L", size="small")
    wall(ax, 1.0, 0.75, 2.05)
    wall(ax, 5.4, 0.75, 2.05, left=False)
    body(ax, 1.0, 1.1, 4.4, 0.6)
    vector(ax, (1.1, 1.4), (1.9, 1.4), color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, (5.3, 1.4), (4.5, 1.4), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (3.2, 1.4), r"\sigma", size="small")
    sym(ax, (8.3, 1.4), r"\sigma = -E\,\alpha\,\Delta T", size="small")
    dim(ax, (1.0, 1.1), (5.4, 1.1), -0.45, "L")


@figure("solids", 8.6, 4.2)
def inclined_plane(ax):
    """The normal and the shear stress on a plane cut at an angle through a bar in tension"""
    t = math.radians(35)
    c = np.array([4.4, 2.1])
    run = 0.6*math.tan(t)
    poly(ax, [(1.2, 1.5), (c[0] + run, 1.5), (c[0] - run, 2.7), (1.2, 2.7)], fc=SOLID, ec=fs.INK, z=2)
    vector(ax, (1.2, 2.1), (0.3, 2.1))
    sym(ax, (0.5, 2.45), "P")
    n, along = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    dash(ax, tuple(c), (7.6, 2.1))
    vector(ax, tuple(c), tuple(c + 1.7*n))
    sym(ax, tuple(c + 1.95*n + (0.2, 0.05)), r"\sigma_\theta", size="small")
    vector(ax, tuple(c), tuple(c - 1.15*along), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, tuple(c - 1.25*along + (0.38, -0.05)), r"\tau_\theta", size="small")
    arc(ax, tuple(c), 1.0, 0, 35)
    sym(ax, tuple(c + (1.25, 0.32)), r"\theta", size="small")
    sym(ax, (7.8, 2.1), "x", size="small")


@figure("solids", 10.0, 4.4)
def bar_cases(ax):
    """A tapered round bar under an axial force, and a bar that hangs under its own weight"""
    wall(ax, 0.9, 0.9, 3.5)
    poly(ax, [(0.9, 1.3), (0.9, 3.1), (4.9, 2.6), (4.9, 1.8)], fc=SOLID, ec=fs.INK, z=2)
    vector(ax, (4.9, 2.2), (5.9, 2.2))
    sym(ax, (6.15, 2.2), "P")
    both_ways(ax, (1.5, 1.4), (1.5, 3.0), "d_2", (1.85, 2.2))
    both_ways(ax, (4.5, 1.86), (4.5, 2.54), "d_1", (4.15, 2.2))
    dim(ax, (0.9, 1.25), (4.9, 1.25), -0.4, "L")
    ground(ax, 7.2, 9.2, 3.9, down=False)
    body(ax, 7.9, 1.0, 0.6, 2.9)
    dim(ax, (8.5, 1.0), (8.5, 3.9), -0.5, "L")
    sym(ax, (8.2, 2.45), r"\rho", size="small")
    vector(ax, (6.9, 3.3), (6.9, 2.3), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (6.62, 2.8), "g", size="small")


@figure("solids", 10.6, 4.4)
def indeterminate_bars(ax):
    """Two members side by side that share a load, and a bar held at both ends with a force along it"""
    ground(ax, 0.8, 4.0, 0.8)
    body(ax, 1.2, 0.8, 0.7, 2.3, fc=DARK)
    body(ax, 2.3, 0.8, 1.3, 2.3)
    body(ax, 0.95, 3.1, 2.9, 0.28, fc="#8f959b", z=3)
    vector(ax, (2.4, 4.25), (2.4, 3.4))
    sym(ax, (2.75, 4.0), "P")
    sym(ax, (1.55, 1.95), "A_1", size="small")
    sym(ax, (2.95, 1.95), "A_2", size="small")
    wall(ax, 5.6, 1.3, 3.1)
    wall(ax, 9.8, 1.3, 3.1, left=False)
    body(ax, 5.6, 1.9, 4.2, 0.6)
    point(ax, (7.0, 2.2))
    vector(ax, (7.0, 2.2), (8.2, 2.2))
    sym(ax, (8.45, 2.2), "P", size="small")
    dim(ax, (5.6, 1.9), (7.0, 1.9), -0.4, "a")
    dim(ax, (5.6, 1.9), (9.8, 1.9), -0.95, "L")
    note(ax, (5.85, 2.8), "A")
    note(ax, (9.55, 2.8), "B")


@figure("solids", 10.8, 4.4)
def shaft_torsion(ax):
    """A round shaft twisted by a torque: the angle of twist, and the shear stress that grows from zero at the axis to its largest at the surface"""
    wall(ax, 0.9, 1.1, 3.3)
    body(ax, 0.9, 1.6, 4.6, 1.2)
    dash(ax, (0.9, 2.2), (5.5, 2.2), z=4)
    thin(ax, (0.9, 2.2), (5.5, 2.68), z=4)
    arc(ax, (0.9, 2.2), 4.0, 0, 6)
    sym(ax, (5.15, 2.42), r"\phi", size="small")
    twist(ax, (5.5, 2.2), 0.35, 0.95, -80, 80)
    sym(ax, (6.25, 2.2), "T")
    dim(ax, (0.9, 1.6), (5.5, 1.6), -0.5, "L")
    c = np.array([8.8, 2.2])
    disk(ax, tuple(c), 1.3, fc=fs.MATERIALS["metal"]["fill"], z=2)
    thin(ax, tuple(c), tuple(c + (1.3, 0)), z=4)
    for r in (0.33, 0.65, 0.98, 1.3):
        vector(ax, tuple(c + (r, 0)), tuple(c + (r, 0.72*r)), color=fs.INK2, lw=fs.LW["thin"], head=0.14)
    thin(ax, tuple(c), tuple(c + (1.3, 0.72*1.3)), z=4)
    sym(ax, tuple(c + (0.55, -0.22)), "r", size="small")
    sym(ax, tuple(c + (1.62, 1.12)), r"\tau_{max}", size="small")
    sym(ax, tuple(c + (0.62, 0.72)), r"\tau", size="small")
    point(ax, tuple(c), r=0.045)


@figure("solids", 7.8, 4.6)
def thin_walled_tube(ax):
    """A closed thin-walled tube in torsion: the shear flow around the wall, and the area its median line encloses"""
    c = (3.6, 2.3)
    ax.add_patch(Ellipse(c, 4.5, 3.1, facecolor=fs.MATERIALS["metal"]["fill"], edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    ax.add_patch(Ellipse(c, 3.9, 2.5, facecolor="#f4f4f4", edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))
    ax.add_patch(Ellipse(c, 4.2, 2.8, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=4))
    for a in (60, 150, 240, 330):
        t = math.radians(a)
        p = np.array([c[0] + 2.1*math.cos(t), c[1] + 1.4*math.sin(t)])
        e = np.array([-2.1*math.sin(t), 1.4*math.cos(t)])
        e = e/np.hypot(*e)
        vector(ax, tuple(p - 0.32*e), tuple(p + 0.32*e), head=0.18)
    sym(ax, (4.95, 3.85), "q", size="small")
    sym(ax, (3.6, 2.75), "A_m")
    turning(ax, (3.6, 1.9), 0.45, 200, 520)
    sym(ax, (4.35, 1.75), "T", size="small")
    thin(ax, (5.62, 2.0), (6.35, 1.45))
    sym(ax, (6.5, 1.32), "t", size="small")
    thin(ax, (1.72, 1.55), (1.2, 0.85))
    sym(ax, (1.05, 0.62), "s", size="small")


@figure("solids", 9.6, 4.4)
def noncircular_torsion(ax):
    """A rectangular bar and a thin open section in torsion, each with the place of its largest shear stress"""
    cut(ax, 1.3, 1.6, 2.8, 1.2)
    dim(ax, (1.3, 1.6), (4.1, 1.6), -0.45, "a")
    dim(ax, (1.3, 1.6), (1.3, 2.8), 0.45, "b")
    for y in (1.6, 2.8):
        point(ax, (2.7, y), r=0.07)
    sym(ax, (2.7, 3.12), r"\tau_{max}", size="small")
    turning(ax, (2.7, 2.2), 0.32, 200, 520)
    sym(ax, (3.3, 2.2), "T", size="small")
    cut(ax, 6.2, 0.9, 0.2, 2.9)
    cut(ax, 6.2, 3.6, 1.9, 0.2)
    cut(ax, 6.2, 0.9, 1.9, 0.2)
    dash(ax, (8.1, 3.7), (6.3, 3.7), (6.3, 1.0), (8.1, 1.0), z=5)
    dim(ax, (8.1, 3.6), (8.1, 3.8), -0.35, "t")
    point(ax, (6.2, 2.35), r=0.07)
    sym(ax, (5.62, 2.35), r"\tau_{max}", size="small")
    note(ax, (7.4, 2.35), "b: the length\nof the median line", ha="center")


@figure("solids", 10.4, 4.6)
def beam_bending_stress(ax):
    """A beam's section under a bending moment: the stress grows in proportion to the distance from the neutral axis"""
    body(ax, 1.7, 1.2, 2.2, 2.2)
    centerline(ax, (1.2, 2.3), (5.2, 2.3))
    turning(ax, (1.35, 2.3), 0.62, 240, 120)
    sym(ax, (0.42, 2.3), "M")
    for y in (3.4, 3.03, 2.67):
        vector(ax, (3.9 + 0.82*(y - 2.3), y), (3.9, y), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    for y in (1.93, 1.57, 1.2):
        vector(ax, (3.9, y), (3.9 + 0.82*(2.3 - y), y), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    thin(ax, (4.8, 3.4), (3.9, 2.3), (4.8, 1.2))
    turning(ax, (5.45, 2.3), 0.62, -60, 60)
    sym(ax, (6.4, 2.3), "M")
    both_ways(ax, (2.3, 2.3), (2.3, 3.4), "c", (2.08, 2.85))
    both_ways(ax, (3.1, 2.3), (3.1, 2.95), "y", (3.32, 2.62))
    sym(ax, (4.7, 3.72), r"\sigma", size="small")
    sym(ax, (4.75, 0.88), r"\sigma_{max}", size="small")
    cut(ax, 8.0, 1.2, 1.3, 2.2)
    centerline(ax, (7.6, 2.3), (9.7, 2.3))
    point(ax, (8.65, 2.3), r=0.05)
    note(ax, (8.65, 0.75), "neutral axis:\nthrough the centroid")


@figure("solids", 8.4, 5.0)
def beam_curvature(ax):
    """A length of a bent beam: its neutral axis curves to a radius, the fibers above shorten and those below lengthen"""
    o, rho = np.array([4.2, 4.55]), 3.2
    angles = np.radians(np.linspace(246, 294, 60))
    inner = [tuple(o + 2.8*np.array([math.cos(a), math.sin(a)])) for a in angles]
    outer = [tuple(o + 3.6*np.array([math.cos(a), math.sin(a)])) for a in angles[::-1]]
    poly(ax, inner + outer, fc=SOLID, ec=fs.INK, z=2)
    xs, ys = o[0] + rho*np.cos(angles), o[1] + rho*np.sin(angles)
    ax.plot(xs, ys, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (9, 3, 2, 3)), zorder=4)
    for a in (angles[0], angles[-1]):
        thin(ax, tuple(o), tuple(o + 2.8*np.array([math.cos(a), math.sin(a)])))
    point(ax, tuple(o), r=0.05)
    sym(ax, (3.28, 3.0), r"\rho", size="small")
    both_ways(ax, (4.2, 1.35), (4.2, 1.75), "y", (4.45, 1.55))
    left = o + 3.2*np.array([math.cos(angles[0]), math.sin(angles[0])])
    right = o + 3.2*np.array([math.cos(angles[-1]), math.sin(angles[-1])])
    turning(ax, tuple(left + (-0.35, -0.1)), 0.55, 250, 130)
    turning(ax, tuple(right + (0.35, -0.1)), 0.55, -70, 50)
    sym(ax, tuple(left + (-1.25, -0.05)), "M")
    sym(ax, tuple(right + (1.25, -0.05)), "M")
    sym(ax, (6.9, 4.1), r"\kappa = 1/\rho", size="small")


@figure("solids", 10.2, 4.8)
def beam_shear_stress(ax):
    """The shear stress across a rectangular section, largest at the neutral axis, and the area beyond the cut that its first moment is taken of"""
    cut(ax, 2.2, 1.0, 1.8, 3.0)
    body(ax, 2.2, 3.3, 1.8, 0.7, fc=DARK, z=3)
    centerline(ax, (1.9, 2.5), (4.3, 2.5))
    sym(ax, (3.1, 3.65), r"A^\prime", size="small")
    dim(ax, (4.0, 2.5), (4.0, 3.65), -0.45, r"\bar{y}^\prime")
    dim(ax, (2.2, 4.0), (4.0, 4.0), 0.35, "t")
    dim(ax, (2.2, 2.5), (2.2, 3.3), 0.45, "y")
    vector(ax, (0.7, 3.7), (0.7, 1.5))
    sym(ax, (0.42, 2.6), "V")
    ys = np.linspace(1.0, 4.0, 60)
    xs = 6.6 + 1.7*(1 - ((ys - 2.5)/1.5)**2)
    poly(ax, [(6.6, 1.0)] + list(zip(xs, ys)) + [(6.6, 4.0)], fc="#f0f0f0", ec="none", z=1)
    ax.plot(xs, ys, color=fs.INK, lw=fs.LW["outline"], zorder=3)
    line(ax, (6.6, 1.0), (6.6, 4.0))
    for y in (1.45, 1.975, 2.5, 3.025, 3.55):
        vector(ax, (6.6, y), (6.6 + 1.7*(1 - ((y - 2.5)/1.5)**2), y), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    dash(ax, (4.0, 3.3), (6.6, 3.3))
    sym(ax, (8.75, 2.5), r"\tau_{max}", size="small")
    sym(ax, (8.1, 3.3), r"\tau", size="small")
    sym(ax, (3.1, 0.45), r"Q = A^\prime\,\bar{y}^\prime", size="small")


@figure("solids", 9.8, 4.8)
def built_up_beam(ax):
    """A beam built of boards: the shear flow along a joint is what its fasteners carry"""
    solid(ax, 1.0, 3.1, 2.6, 0.6, "wood")
    solid(ax, 2.0, 0.9, 0.6, 2.2, "wood")
    line(ax, (2.3, 3.82), (2.3, 2.45), lw=1.6, z=5)
    line(ax, (2.15, 3.82), (2.45, 3.82), lw=1.6, z=5)
    vector(ax, (0.55, 3.6), (0.55, 1.6))
    sym(ax, (0.3, 2.6), "V")
    note(ax, (2.3, 0.45), "section")
    solid(ax, 5.0, 3.1, 4.2, 0.6, "wood")
    solid(ax, 5.0, 0.9, 4.2, 2.2, "wood")
    for x in (5.6, 6.6, 7.6, 8.6):
        line(ax, (x, 3.82), (x, 2.45), lw=1.6, z=5)
        line(ax, (x - 0.15, 3.82), (x + 0.15, 3.82), lw=1.6, z=5)
    dim(ax, (6.6, 3.82), (7.6, 3.82), 0.4, "s")
    for x in (5.1, 6.1, 7.1, 8.1):
        vector(ax, (x, 3.2), (x + 0.45, 3.2), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
        vector(ax, (x + 0.45, 3.0), (x, 3.0), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    sym(ax, (9.5, 3.1), "q", size="small")
    note(ax, (7.1, 0.45), "side")


@figure("solids", 8.6, 5.2)
def unsymmetric_bending(ax):
    """A section bent by a moment that is not about a principal axis: the neutral axis is not along the moment"""
    c = np.array([4.5, 2.6])
    cut(ax, c[0] - 0.8, c[1] - 1.5, 1.6, 3.0)
    fs.axis_arrow(ax, tuple(c), tuple(c + (0, 2.35)))
    sym(ax, tuple(c + (0.25, 2.3)), "y", size="small")
    fs.axis_arrow(ax, tuple(c), tuple(c + (-2.9, 0)))
    sym(ax, tuple(c + (-3.1, 0.22)), "z", size="small")
    t, a = math.radians(30), math.radians(66.6)
    m = np.array([-math.cos(t), math.sin(t)])
    vector(ax, tuple(c), tuple(c + 2.3*m))
    vector(ax, tuple(c), tuple(c + 2.05*m))
    sym(ax, tuple(c + 2.55*m + (-0.1, 0.18)), "M")
    n = np.array([-math.cos(a), math.sin(a)])
    dash(ax, tuple(c - 2.2*n), tuple(c + 2.45*n), z=5)
    note(ax, tuple(c - 2.2*n + (1.05, 0.0)), "neutral axis")
    arc(ax, tuple(c), 1.25, 150, 180)
    sym(ax, tuple(c + (-1.5, 0.38)), r"\theta", size="small")
    arc(ax, tuple(c), 0.7, 113.4, 180)
    sym(ax, tuple(c + (-0.62, 0.72)), r"\alpha", size="small")
    vector(ax, tuple(c), tuple(c + (2.3*m[0], 0)), color=fs.INK2, lw=fs.LW["thin"])
    vector(ax, tuple(c), tuple(c + (0, 2.3*m[1])), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, tuple(c + (2.3*m[0], -0.28)), "M_z", size="small")
    sym(ax, tuple(c + (0.42, 2.3*m[1] - 0.1)), "M_y", size="small")


@figure("solids", 10.0, 4.6)
def composite_beam(ax):
    """A beam of two materials and its transformed section, the stiffer material widened by the ratio of the moduli"""
    solid(ax, 1.3, 1.5, 1.8, 2.3, "wood")
    body(ax, 1.3, 1.2, 1.8, 0.3, fc=DARK)
    sym(ax, (2.2, 2.65), "E_1", size="small")
    thin(ax, (3.1, 1.35), (3.6, 1.1))
    sym(ax, (3.85, 1.0), "E_2", size="small")
    dim(ax, (1.3, 3.8), (3.1, 3.8), 0.35, "b")
    vector(ax, (4.0, 2.5), (4.8, 2.5), color=fs.INK2, lw=fs.LW["thin"])
    solid(ax, 6.5, 1.5, 1.8, 2.3, "wood")
    solid(ax, 5.3, 1.2, 4.2, 0.3, "wood")
    dim(ax, (5.3, 1.2), (9.5, 1.2), -0.4, r"n\,b")
    centerline(ax, (5.0, 2.15), (9.8, 2.15))
    both_ways(ax, (7.4, 2.15), (7.4, 3.4), "y", (7.65, 2.8))
    note(ax, (2.2, 0.35), "the beam")
    note(ax, (7.4, 0.35), "transformed: all of material 1")
    sym(ax, (9.2, 3.55), r"n = E_2/E_1", size="small")


@figure("solids", 9.8, 6.0)
def curved_beam(ax):
    """A curved beam in bending: the neutral axis lies inside the centroid, and the stress is largest at the inner fiber"""
    o = np.array([4.9, 1.6])
    r_i, r_n, r_c, r_o = 2.1, 2.72, 2.85, 3.6
    angles = np.radians(np.linspace(0, 90, 60))

    def at(r, a):
        return o + r*np.array([math.cos(a), math.sin(a)])

    poly(ax, [tuple(at(r_i, a)) for a in angles] + [tuple(at(r_o, a)) for a in angles[::-1]], fc=SOLID, ec=fs.INK, z=2)
    for r, style in ((r_c, (0, (9, 3, 2, 3))), (r_n, (0, (4, 3)))):
        ax.plot(*zip(*[at(r, a) for a in angles]), color=fs.INK2, lw=fs.LW["thin"], ls=style, zorder=4)
    point(ax, tuple(o), r=0.05)
    for r, a, name in ((r_i, 15, "r_i"), (r_n, 33, "r_n"), (r_c, 52, "r_c"), (r_o, 72, "r_o")):
        radius_line(ax, o, r, a, name, out=-0.22)
    for r in np.linspace(r_i, r_o, 7):                       # the stress on the face at the top, which faces left
        length = 4.2*(r_n - r)/r
        if abs(length) > 0.14:
            start, end = ((o[0], o[1] + r), (o[0] - length, o[1] + r)) if length > 0 else ((o[0] + length, o[1] + r), (o[0], o[1] + r))
            vector(ax, start, end, color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    radii = np.linspace(r_i, r_o, 30)
    ax.plot(o[0] - np.abs(4.2*(r_n - radii)/radii), o[1] + radii, color=fs.INK2, lw=fs.LW["thin"], zorder=4)
    sym(ax, (o[0] - 1.35, o[1] + r_i + 0.02), r"\sigma", size="small")
    turning(ax, (o[0] - 2.1, o[1] + r_c), 0.6, 240, 120)
    sym(ax, (o[0] - 3.05, o[1] + r_c), "M")
    turning(ax, (o[0] + r_c, o[1] - 0.2), 0.6, 215, 325)
    sym(ax, (o[0] + r_c + 1.0, o[1] - 0.65), "M")
    note(ax, (2.1, 1.6), "dashed: the neutral axis\nchain line: the centroid", ha="center")


@figure("solids", 10.4, 4.2)
def plastic_bending(ax):
    """The stress across a rectangular section as the moment grows: elastic, partly yielded, and fully plastic"""
    cut(ax, 0.8, 1.2, 1.1, 2.2)
    centerline(ax, (0.5, 2.3), (2.2, 2.3))
    dim(ax, (0.8, 1.2), (1.9, 1.2), -0.35, "b")
    dim(ax, (0.8, 1.2), (0.8, 3.4), 0.35, "h")
    for x, core, name in ((3.6, 1.1, "elastic"), (6.1, 0.5, "partly yielded"), (8.6, 0.0, "fully plastic")):
        line(ax, (x, 1.2), (x, 3.4))
        top = [(x, 2.3), (x + 0.9, 2.3 + core), (x + 0.9, 3.4), (x, 3.4)] if core else [(x, 2.3), (x + 0.9, 2.3), (x + 0.9, 3.4), (x, 3.4)]
        bottom = [(x, 2.3), (x - 0.9, 2.3 - core), (x - 0.9, 1.2), (x, 1.2)] if core else [(x, 2.3), (x - 0.9, 2.3), (x - 0.9, 1.2), (x, 1.2)]
        poly(ax, top, fc="#f0f0f0", ec=fs.INK2, lw=fs.LW["thin"], z=1)
        poly(ax, bottom, fc="#f0f0f0", ec=fs.INK2, lw=fs.LW["thin"], z=1)
        note(ax, (x, 0.55), name)
    sym(ax, (4.5, 3.72), "S_y", size="small")
    sym(ax, (9.5, 3.72), "S_y", size="small")
    note(ax, (4.25, 2.95), "compression", ha="left")
    note(ax, (2.95, 1.65), "tension", ha="right")
    sym(ax, (9.75, 2.3), "M_p", size="small")


@figure("solids", 8.6, 4.4)
def beam_sign_convention(ax):
    """A beam's distributed load, shear force and bending moment in their positive senses"""
    body(ax, 2.8, 1.7, 3.0, 0.9)
    spread(ax, 2.8, 5.8, 2.6, h=0.55, n=7)
    sym(ax, (4.3, 3.45), "w", size="small")
    vector(ax, (2.55, 1.55), (2.55, 2.75))
    vector(ax, (6.05, 2.75), (6.05, 1.55))
    sym(ax, (2.28, 2.95), "V", size="small")
    sym(ax, (6.32, 1.35), "V", size="small")
    turning(ax, (2.3, 2.15), 0.75, 235, 125)
    turning(ax, (6.3, 2.15), 0.75, -55, 55)
    sym(ax, (1.2, 2.15), "M")
    sym(ax, (7.4, 2.15), "M")
    fs.axis_arrow(ax, (2.8, 0.75), (6.1, 0.75))
    sym(ax, (6.35, 0.75), "x", size="small")


def _beam(ax, x0, y, L, left=None, right=None, t=0.16):
    """A beam as a thin bar from x0 to x0 + L at the height y, on the supports named: "fixed", "pin" or "roller" """
    body(ax, x0, y - t/2, L, t, z=3)
    for x, kind, is_left in ((x0, left, True), (x0 + L, right, False)):
        if kind == "fixed":
            wall(ax, x, y - 0.5, y + 0.5, left=is_left)
        elif kind == "pin":
            pin(ax, x, y - t/2)
        elif kind == "roller":
            roller(ax, x, y - t/2)


def _sag(ax, x0, y, L, shape, depth=0.42, t=0.16):
    """The deflected shape of a beam: `shape` of the position along it, from 0 to 1, scaled to `depth` at its lowest"""
    s = np.linspace(0, 1, 80)
    d = np.array([shape(v) for v in s], float)
    d = d/np.abs(d).max()
    sag(ax, x0 + L*s, y - t/2 - depth*d)
    return lambda v: y - t/2 - depth*shape(v)/np.abs(np.array([shape(u) for u in s])).max()


@figure("solids", 11.2, 5.4)
def cantilever_beams(ax):
    """A cantilever with a force at its end, a uniform load, a moment at its end, and a load that falls to zero at its end"""
    L = 3.6
    for (x0, y), load in (((0.9, 4.1), "end force"), ((6.3, 4.1), "uniform load"), ((0.9, 1.6), "end moment"), ((6.3, 1.6), "triangular load")):
        _beam(ax, x0, y, L, left="fixed")
        if load == "end force":
            _sag(ax, x0, y, L, lambda s: s**2*(3 - s))
            vector(ax, (x0 + L, y + 0.95), (x0 + L, y + 0.1))
            sym(ax, (x0 + L + 0.28, y + 0.75), "P", size="small")
            dim(ax, (x0, y - 0.6), (x0 + L, y - 0.6), -0.3, "L")
            dim(ax, (x0, y + 0.55), (x0 + 2.2, y + 0.55), 0.25, "x")
            both_ways(ax, (x0 + L + 0.45, y - 0.08), (x0 + L + 0.45, y - 0.5), r"\delta", (x0 + L + 0.72, y - 0.3))
        elif load == "uniform load":
            _sag(ax, x0, y, L, lambda s: s**2*(6 - 4*s + s**2))
            spread(ax, x0, x0 + L, y + 0.08, h=0.5, n=8)
            sym(ax, (x0 + L/2, y + 0.85), "w", size="small")
        elif load == "end moment":
            _sag(ax, x0, y, L, lambda s: s**2)
            turning(ax, (x0 + L, y), 0.5, 80, -80)
            sym(ax, (x0 + L + 0.8, y + 0.3), "M_0", size="small")
        else:
            _sag(ax, x0, y, L, lambda s: s**2*(10 - 10*s + 5*s**2 - s**3))
            spread(ax, x0, x0 + L, y + 0.08, h=0.7, h1=0.0, n=8)
            sym(ax, (x0 + 0.35, y + 1.02), "w", size="small")


@figure("solids", 11.2, 5.8)
def simply_supported_beams(ax):
    """A simply supported beam with a force at its middle, a force anywhere, a uniform load, and a moment at one end"""
    L = 3.8

    def off_center(s, a=0.3):
        b = 1 - a
        return b*s*(1 - b**2 - s**2) + max(s - a, 0.0)**3

    def center(s):
        xi = 0.5 - abs(s - 0.5)
        return xi*(3 - 4*xi**2)

    for (x0, y), load in (((0.8, 4.0), "center force"), ((6.3, 4.0), "force at a"), ((0.8, 1.5), "uniform load"), ((6.3, 1.5), "end moment")):
        _beam(ax, x0, y, L, left="pin", right="roller")
        if load == "center force":
            _sag(ax, x0, y, L, center)
            vector(ax, (x0 + L/2, y + 0.95), (x0 + L/2, y + 0.1))
            sym(ax, (x0 + L/2 + 0.28, y + 0.75), "P", size="small")
            dim(ax, (x0, y + 0.3), (x0 + L, y + 0.3), 0.85, "L")
        elif load == "force at a":
            _sag(ax, x0, y, L, off_center)
            vector(ax, (x0 + 0.3*L, y + 0.95), (x0 + 0.3*L, y + 0.1))
            sym(ax, (x0 + 0.3*L + 0.28, y + 0.75), "P", size="small")
            dim(ax, (x0, y + 0.3), (x0 + 0.3*L, y + 0.3), 0.85, "a")
            dim(ax, (x0, y - 0.75), (x0 + 0.62*L, y - 0.75), -0.25, "x")
        elif load == "uniform load":
            _sag(ax, x0, y, L, lambda s: s*(1 - 2*s**2 + s**3))
            spread(ax, x0, x0 + L, y + 0.08, h=0.5, n=8)
            sym(ax, (x0 + L/2, y + 0.85), "w", size="small")
        else:
            _sag(ax, x0, y, L, lambda s: s*(1 - s**2))
            turning(ax, (x0 + L, y), 0.55, -30, 150)
            sym(ax, (x0 + L + 0.8, y + 0.5), "M_0", size="small")


@figure("solids", 11.6, 3.4)
def fixed_beams(ax):
    """A beam built in at both ends, and one built in at one end and propped at the other"""
    L, y = 3.0, 1.7

    def center(s):
        xi = 0.5 - abs(s - 0.5)
        return xi**2*(3 - 4*xi)

    x0 = 0.8
    _beam(ax, x0, y, L, left="fixed", right="fixed")
    _sag(ax, x0, y, L, center, depth=0.32)
    vector(ax, (x0 + L/2, y + 0.95), (x0 + L/2, y + 0.1))
    sym(ax, (x0 + L/2 + 0.28, y + 0.75), "P", size="small")
    dim(ax, (x0, y - 0.55), (x0 + L, y - 0.55), -0.3, "L")
    x0 = 4.6
    _beam(ax, x0, y, L, left="fixed", right="fixed")
    _sag(ax, x0, y, L, lambda s: s**2*(1 - s)**2, depth=0.32)
    spread(ax, x0, x0 + L, y + 0.08, h=0.5, n=7)
    sym(ax, (x0 + L/2, y + 0.85), "w", size="small")
    x0 = 8.4
    _beam(ax, x0, y, L, left="fixed", right="roller")
    _sag(ax, x0, y, L, lambda s: s**2*(3 - 5*s + 2*s**2), depth=0.32)
    spread(ax, x0, x0 + L, y + 0.08, h=0.5, n=7)
    sym(ax, (x0 + L/2, y + 0.85), "w", size="small")
    dim(ax, (x0, y - 0.55), (x0 + 1.9, y - 0.55), -0.3, "x")


@figure("solids", 11.8, 6.2)
def section_shapes(ax):
    """Sections and the dimensions their second moments of area are written with, each about the centroidal axis drawn"""
    metal = fs.MATERIALS["metal"]["fill"]

    def axis(x, y, half):
        centerline(ax, (x - half, y), (x + half, y))

    y = 4.6
    cut(ax, 0.9, y - 0.8, 1.1, 1.6)                                           # rectangle
    axis(1.45, y, 0.95)
    dim(ax, (0.9, y - 0.8), (2.0, y - 0.8), -0.3, "b")
    dim(ax, (0.9, y - 0.8), (0.9, y + 0.8), 0.3, "h")
    disk(ax, (4.2, y), 0.8, fc=metal, z=2)                                    # circle
    axis(4.2, y, 1.15)
    dim(ax, (3.4, y - 0.8), (5.0, y - 0.8), -0.3, "d")
    disk(ax, (7.2, y), 0.85, fc=metal, z=2)                                   # hollow circle
    disk(ax, (7.2, y), 0.5, fc="white", z=3)
    axis(7.2, y, 1.2)
    dim(ax, (6.35, y - 0.85), (8.05, y - 0.85), -0.3, "d_o")
    both_ways(ax, (6.7, y + 0.18), (7.7, y + 0.18), "d_i", (7.2, y + 0.38))
    poly(ax, [(9.5, y - 0.75), (11.1, y - 0.75), (10.3, y + 0.9)], fc=metal, ec=fs.INK, z=2)   # triangle
    axis(10.3, y - 0.2, 1.15)
    dim(ax, (9.5, y - 0.75), (11.1, y - 0.75), -0.3, "b")
    dim(ax, (9.5, y - 0.75), (9.5, y + 0.9), 0.3, "h")
    y = 1.85
    t = np.radians(np.linspace(0, 180, 40))
    poly(ax, list(zip(1.45 + 0.9*np.cos(t), y - 0.45 + 0.9*np.sin(t))), fc=metal, ec=fs.INK, z=2)      # semicircle
    axis(1.45, y - 0.45 + 0.382, 1.2)
    radius_line(ax, (1.45, y - 0.45), 0.9, 55, "r", out=0.2)
    disk(ax, (4.2, y), 0.85, fc=metal, z=2)                                   # thin ring
    disk(ax, (4.2, y), 0.72, fc="white", z=3)
    axis(4.2, y, 1.2)
    radius_line(ax, (4.2, y), 0.785, 50, "r_m", out=0.24)
    thin(ax, (4.2 + 0.785*math.cos(math.radians(-35)), y + 0.785*math.sin(math.radians(-35))), (5.3, y - 0.85))
    sym(ax, (5.45, y - 0.95), "t", size="small")
    x = 7.2                                                                   # I-section
    poly(ax, [(x - 0.7, y - 0.95), (x + 0.7, y - 0.95), (x + 0.7, y - 0.7), (x + 0.09, y - 0.7), (x + 0.09, y + 0.7),
              (x + 0.7, y + 0.7), (x + 0.7, y + 0.95), (x - 0.7, y + 0.95), (x - 0.7, y + 0.7), (x - 0.09, y + 0.7),
              (x - 0.09, y - 0.7), (x - 0.7, y - 0.7)], fc=metal, ec=fs.INK, z=2)
    axis(x, y, 1.15)
    dim(ax, (x - 0.7, y - 0.95), (x + 0.7, y - 0.95), -0.28, "b")
    dim(ax, (x - 0.7, y - 0.95), (x - 0.7, y + 0.95), 0.3, "h")
    sym(ax, (x + 0.42, y + 0.28), "t_w", size="small")
    sym(ax, (x + 1.0, y + 0.82), "t_f", size="small")
    x = 10.3                                                                  # rectangular tube
    cut(ax, x - 0.6, y - 0.9, 1.2, 1.8)
    box(ax, x - 0.45, y - 0.75, 0.9, 1.5, fc="white", ec=fs.INK, z=3)
    axis(x, y, 1.05)
    dim(ax, (x - 0.6, y - 0.9), (x + 0.6, y - 0.9), -0.28, "b")
    dim(ax, (x - 0.6, y - 0.9), (x - 0.6, y + 0.9), 0.3, "h")
    sym(ax, (x + 0.85, y + 0.55), "t", size="small")


@figure("solids", 7.4, 4.4)
def parallel_axis(ax):
    """A section's centroidal axis and a parallel axis a distance away"""
    t = np.radians(np.linspace(0, 360, 80))
    r = 1.25 + 0.25*np.cos(3*t) + 0.18*np.sin(2*t)
    poly(ax, list(zip(3.4 + 1.25*r*np.cos(t), 2.75 + 0.85*r*np.sin(t))), fc=fs.MATERIALS["metal"]["fill"], ec=fs.INK, z=2)
    point(ax, (3.4, 2.75))
    note(ax, (3.62, 2.98), "C", color=fs.INK)
    centerline(ax, (0.9, 2.75), (6.3, 2.75))
    line(ax, (0.9, 0.8), (6.3, 0.8), color=fs.INK2, lw=fs.LW["thin"])
    dim(ax, (5.9, 0.8), (5.9, 2.75), 0.0, "d", label_pad=0.28)
    sym(ax, (2.55, 3.3), "A", size="small")
    sym(ax, (6.65, 2.75), "I_c", size="small")
    sym(ax, (6.65, 0.8), "I", size="small")


@figure("solids", 7.2, 5.2)
def principal_axes(ax):
    """An angle section with its centroidal x and y axes and its principal axes, turned from them"""
    poly(ax, [(2.2, 1.0), (4.9, 1.0), (4.9, 1.45), (2.65, 1.45), (2.65, 4.2), (2.2, 4.2)], fc=fs.MATERIALS["metal"]["fill"], ec=fs.INK, z=2)
    c = np.array([3.05, 2.1])
    point(ax, tuple(c))
    fs.axis_arrow(ax, tuple(c - (1.9, 0)), tuple(c + (2.9, 0)))
    fs.axis_arrow(ax, tuple(c - (0, 1.6)), tuple(c + (0, 2.6)))
    sym(ax, tuple(c + (3.1, 0.0)), "x", size="small")
    sym(ax, tuple(c + (0.0, 2.8)), "y", size="small")
    a = math.radians(-32)
    e1, e2 = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    dash(ax, tuple(c - 1.9*e1), tuple(c + 2.7*e1), z=5)
    dash(ax, tuple(c - 1.5*e2), tuple(c + 2.5*e2), z=5)
    note(ax, tuple(c + 2.95*e1), "1", color=fs.INK)
    note(ax, tuple(c + 2.75*e2), "2", color=fs.INK)
    arc(ax, tuple(c), 1.5, -32, 0)
    sym(ax, tuple(c + (1.85, -0.5)), r"\theta_p", size="small")


@figure("solids", 10.2, 4.8)
def stress_transformation(ax):
    """A plane stress element, and the same point's stresses on an element turned through an angle"""
    plane_element(ax, (2.4, 2.4), 1.5, a=0.6)
    c = np.array([7.2, 2.4])
    plane_element(ax, tuple(c), 1.5, angle=30, names=(r"\sigma_{x^\prime}", r"\sigma_{y^\prime}", r"\tau_{x^\prime y^\prime}"), a=0.6)
    dash(ax, tuple(c), tuple(c + (2.55, 0)), z=1)
    arc(ax, tuple(c), 2.25, 0, 30)
    sym(ax, tuple(c + (2.5, 0.55)), r"\theta", size="small")
    sym(ax, tuple(c + (2.75, 0.0)), "x", size="small")
    vector(ax, (4.7, 2.4), (5.2, 2.4), color=fs.INK2, lw=fs.LW["thin"])


@figure("solids", 9.0, 5.6)
def mohr_circle(ax):
    """Mohr's circle for plane stress: its center is the average normal stress, its radius the largest in-plane shear stress, and its ends on the axis the principal stresses"""
    c, r = np.array([4.9, 2.9]), 1.9
    fs.axis_arrow(ax, (1.0, 2.9), (8.3, 2.9))
    sym(ax, (8.55, 2.9), r"\sigma", size="small")
    fs.axis_arrow(ax, (1.9, 5.25), (1.9, 0.45))
    sym(ax, (1.9, 0.22), r"\tau", size="small")
    ax.add_patch(Circle(tuple(c), r, facecolor="#f4f4f4", edgecolor=fs.INK, lw=fs.LW["outline"], zorder=2))
    a = math.radians(-40)
    x_pt, y_pt = c + r*np.array([math.cos(a), math.sin(a)]), c - r*np.array([math.cos(a), math.sin(a)])
    thin(ax, tuple(x_pt), tuple(y_pt), z=4)
    for p, name, off in ((x_pt, r"X\,(\sigma_x,\ \tau_{xy})", (0.95, -0.28)), (y_pt, r"Y\,(\sigma_y,\ -\tau_{xy})", (-0.6, 0.35))):
        point(ax, tuple(p))
        sym(ax, tuple(p + off), name, size="small")
    point(ax, tuple(c), r=0.05)
    for x, name in ((c[0] + r, r"\sigma_1"), (c[0] - r, r"\sigma_2")):
        point(ax, (x, c[1]))
        sym(ax, (x + (0.32 if x > c[0] else -0.32), c[1] + 0.27), name, size="small")
    point(ax, (c[0], c[1] - r))
    sym(ax, (c[0], c[1] - r - 0.32), r"\tau_{max}", size="small")
    arc(ax, tuple(c), 0.75, -40, 0)
    sym(ax, tuple(c + (1.15, -0.32)), r"2\theta_p", size="small")
    sym(ax, tuple(c + (-0.1, 0.32)), r"\sigma_{avg}", size="small")


@figure("solids", 8.4, 4.4)
def mohr_circles_3d(ax):
    """The three Mohr's circles of a state of stress: the largest shear stress of all is the radius of the outer one"""
    y, s3, s2, s1 = 0.95, 1.7, 3.9, 6.5
    t = np.radians(np.linspace(0, 180, 80))
    outer = list(zip((s1 + s3)/2 + (s1 - s3)/2*np.cos(t), y + (s1 - s3)/2*np.sin(t)))
    poly(ax, outer, fc="#e9ebed", ec="none", z=1)
    for a, b in ((s3, s2), (s2, s1)):
        poly(ax, list(zip((a + b)/2 + (b - a)/2*np.cos(t), y + (b - a)/2*np.sin(t))), fc="white", ec="none", z=2)
    for a, b in ((s3, s1), (s3, s2), (s2, s1)):
        ax.plot((a + b)/2 + (b - a)/2*np.cos(t), y + (b - a)/2*np.sin(t), color=fs.INK, lw=fs.LW["outline"], zorder=3)
    fs.axis_arrow(ax, (0.6, y), (7.7, y))
    sym(ax, (7.95, y), r"\sigma", size="small")
    fs.axis_arrow(ax, (1.0, y), (1.0, 4.0))
    sym(ax, (1.0, 4.2), r"\tau", size="small")
    for x, name in ((s3, r"\sigma_3"), (s2, r"\sigma_2"), (s1, r"\sigma_1")):
        point(ax, (x, y))
        sym(ax, (x, y - 0.35), name, size="small")
    top = ((s1 + s3)/2, y + (s1 - s3)/2)
    point(ax, top)
    dash(ax, ((s1 + s3)/2, y), top, z=4)
    sym(ax, (top[0] + 0.5, top[1] + 0.2), r"\tau_{abs}", size="small")


@figure("solids", 9.6, 3.8)
def strain_element(ax):
    """A small element stretched along x and y and sheared: the strains of plane strain"""
    s = 1.5
    for x0, kind, name in ((0.9, "x", r"\varepsilon_x"), (4.0, "y", r"\varepsilon_y"), (6.9, "shear", r"\gamma_{xy}")):
        ax.add_patch(Rectangle((x0, 1.1), s, s, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=3))
        if kind == "x":
            body(ax, x0, 1.1, s + 0.45, s)
            dim(ax, (x0 + s, 1.1 + s), (x0 + s + 0.45, 1.1 + s), 0.3, r"\varepsilon_x\,dx")
            dim(ax, (x0, 1.1), (x0 + s, 1.1), -0.3, "dx")
        elif kind == "y":
            body(ax, x0, 1.1, s, s + 0.45)
            dim(ax, (x0 + s, 1.1 + s), (x0 + s, 1.1 + s + 0.45), -0.3, r"\varepsilon_y\,dy")
            dim(ax, (x0, 1.1), (x0, 1.1 + s), 0.3, "dy")
        else:
            poly(ax, [(x0, 1.1), (x0 + s, 1.1 + 0.22), (x0 + s + 0.3, 1.1 + s + 0.22), (x0 + 0.3, 1.1 + s)], fc=SOLID, ec=fs.INK, z=2)
            arc(ax, (x0, 1.1), 1.05, 0, 8.3)
            arc(ax, (x0, 1.1), 1.05, 78.7, 90)
            note(ax, (x0 + 1.0, 0.55), "the two angles add to")
            sym(ax, (x0 + 2.3, 0.55), name, size="small")
    fs.axis_arrow(ax, (0.3, 0.45), (0.95, 0.45))
    fs.axis_arrow(ax, (0.3, 0.45), (0.3, 1.1))
    sym(ax, (1.12, 0.45), "x", size="small")
    sym(ax, (0.3, 1.28), "y", size="small")


def _gauge(ax, c, angle, name, start=0.55, length=1.5, width=0.3):
    """A strain gauge along a direction from c: a narrow grid with its name past its end"""
    t = math.radians(angle)
    e, n = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    c = np.asarray(c, float)
    corners = [c + start*e - width/2*n, c + (start + length)*e - width/2*n, c + (start + length)*e + width/2*n, c + start*e + width/2*n]
    poly(ax, [tuple(p) for p in corners], fc="#f4e9d6", ec=fs.INK, lw=fs.LW["thin"], z=3)
    for k in (-0.25, 0.0, 0.25):
        thin(ax, tuple(c + (start + 0.1)*e + k*width*n), tuple(c + (start + length - 0.1)*e + k*width*n), z=4)
    sym(ax, tuple(c + (start + length + 0.28)*e), name, size="small")


@figure("solids", 9.4, 4.4)
def strain_rosette(ax):
    """Strain rosettes: three gauges at 0, 45 and 90 degrees, and at 0, 60 and 120 degrees"""
    for c, angles, title in (((1.3, 1.0), (0, 45, 90), "rectangular"), ((5.6, 1.0), (0, 60, 120), "delta")):
        for angle, name in zip(angles, ("a", "b", "c")):
            _gauge(ax, c, angle, name)
        arc(ax, c, 0.45, 0, angles[1])
        sym(ax, (c[0] + 0.78, c[1] + 0.26), rf"{angles[1]}^\circ", size="small")
        fs.axis_arrow(ax, (c[0] + 2.65, c[1]), (c[0] + 3.3, c[1]))
        sym(ax, (c[0] + 3.5, c[1]), "x", size="small")
        note(ax, (c[0] + 1.0, 0.3), title)


@plot("solids", 6.6, 3.2, panels=2)
def yield_surfaces(axes):
    """Failure criteria in the plane of two principal stresses: the distortion energy ellipse around the maximum shear stress hexagon for a ductile material, and the Coulomb-Mohr lines for a brittle one"""
    ax = axes[0]
    t = np.linspace(0, 2*math.pi, 200)
    u, v = math.sqrt(2)*np.cos(t), math.sqrt(2/3)*np.sin(t)
    ax.plot((u - v)/math.sqrt(2), (u + v)/math.sqrt(2), color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot([1, 1, 0, -1, -1, 0, 1], [0, 1, 1, 0, -1, -1, 0], color=fs.SERIES[1], lw=fs.LW["data"], ls="--")
    ax.text(-0.78, 1.1, "distortion\nenergy", color=fs.SERIES[0], fontsize=fs.FONT["small"], ha="center", va="center")
    ax.text(-0.05, -0.42, "maximum\nshear stress", color=fs.SERIES[1], fontsize=fs.FONT["small"], ha="center", va="center")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r"$\sigma_1/S_y$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"$\sigma_2/S_y$", fontsize=fs.FONT["small"])
    ax = axes[1]
    ax.plot([1, 1, 0, -3, -3, 0, 1], [0, 1, 1, 0, -3, -3, 0], color=fs.SERIES[2], lw=fs.LW["data"])
    ax.text(-1.5, -1.5, "Coulomb-Mohr", color=fs.SERIES[2], fontsize=fs.FONT["small"], ha="center", va="center")
    ax.text(-3.0, 0.25, "$-S_{uc}$", fontsize=fs.FONT["small"], ha="center")
    ax.set_xlim(-3.6, 1.7)
    ax.set_ylim(-3.6, 1.7)
    ax.set_xticks([-3, -2, -1, 0, 1])
    ax.set_yticks([-3, -2, -1, 0, 1])
    ax.set_xlabel(r"$\sigma_1/S_{ut}$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"$\sigma_2/S_{ut}$", fontsize=fs.FONT["small"])
    for one in axes:
        one.axhline(0, color=fs.INK2, lw=fs.LW["thin"])
        one.axvline(0, color=fs.INK2, lw=fs.LW["thin"])
        one.set_aspect("equal")


@figure("solids", 11.2, 4.4)
def shaft_bending_torsion(ax):
    """A round shaft under a bending moment and a torque, and the stresses on an element at its surface"""
    body(ax, 1.6, 1.7, 4.4, 1.0)
    centerline(ax, (1.1, 2.2), (6.9, 2.2))
    turning(ax, (1.45, 2.2), 0.8, 240, 120)
    turning(ax, (6.15, 2.2), 0.8, -60, 60)
    sym(ax, (0.38, 2.2), "M")
    sym(ax, (7.3, 2.2), "M")
    twist(ax, (5.2, 2.2), 0.24, 0.78, -80, 80)
    twist(ax, (2.4, 2.2), 0.24, 0.78, 80, -80)
    sym(ax, (5.2, 3.25), "T", size="small")
    sym(ax, (2.4, 3.25), "T", size="small")
    dim(ax, (3.8, 1.7), (3.8, 2.7), 0.0, "d", label_pad=0.25)
    ax.add_patch(Rectangle((4.25, 2.52), 0.18, 0.18, facecolor=DARK, edgecolor=fs.INK, lw=fs.LW["thin"], zorder=5))
    thin(ax, (4.43, 2.7), (8.7, 2.78))
    plane_element(ax, (9.2, 2.3), 0.9, names=(r"\sigma", None, r"\tau"), a=0.45)


@figure("solids", 11.4, 4.6)
def thin_vessels(ax):
    """A thin-walled cylinder and sphere under pressure: the hoop stress around the cylinder is twice the stress along it"""
    neutral = fs.FLUID["neutral"]
    ax.add_patch(Ellipse((1.5, 2.3), 0.9, 2.0, facecolor=neutral, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=1))
    ax.add_patch(Ellipse((5.1, 2.3), 0.9, 2.0, facecolor=neutral, edgecolor=fs.INK, lw=fs.LW["outline"], zorder=1))
    box(ax, 1.5, 1.3, 3.6, 2.0, fc=neutral, z=2)
    line(ax, (1.5, 3.3), (5.1, 3.3))
    line(ax, (1.5, 1.3), (5.1, 1.3))
    sym(ax, (2.1, 2.3), "p")
    plane_element(ax, (3.7, 2.3), 0.55, names=(r"\sigma_a", r"\sigma_h", None), a=0.45, fc=DARK)
    c = np.array([7.3, 2.3])
    disk(ax, tuple(c), 1.15, fc=fs.MATERIALS["metal"]["fill"], z=2)
    disk(ax, tuple(c), 1.0, fc=neutral, z=3)
    radius_line(ax, c, 1.0, 35, "r", out=0.2)
    thin(ax, tuple(c + (1.075*math.cos(math.radians(-40)), 1.075*math.sin(math.radians(-40)))), tuple(c + (1.35, -1.25)))
    sym(ax, tuple(c + (1.5, -1.35)), "t", size="small")
    sym(ax, tuple(c + (-0.35, -0.3)), "p")
    note(ax, (3.3, 0.5), "cylinder")
    note(ax, tuple(c + (0, -1.8)), "section")
    c = np.array([10.1, 2.3])
    disk(ax, tuple(c), 1.0, fc=fs.MATERIALS["metal"]["fill"], z=2)
    disk(ax, tuple(c), 0.87, fc=neutral, z=3)
    sym(ax, tuple(c), "p")
    note(ax, tuple(c + (0, -1.8)), "sphere")


@figure("solids", 10.2, 5.0)
def thick_cylinder(ax):
    """A thick-walled cylinder under pressure inside and outside, with the radial and hoop stresses through its wall"""
    c, r_i, r_o = np.array([2.7, 2.5]), 0.85, 1.75
    disk(ax, tuple(c), r_o, fc=fs.MATERIALS["metal"]["fill"], z=2)
    disk(ax, tuple(c), r_i, fc=fs.FLUID["neutral"], z=3)
    for a in range(0, 360, 60):
        e = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        vector(ax, tuple(c + 0.3*e), tuple(c + (r_i - 0.04)*e), color=fs.INK2, lw=fs.LW["thin"], head=0.15, z=5)
    for a in range(30, 390, 45):
        e = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        vector(ax, tuple(c + (r_o + 0.5)*e), tuple(c + (r_o + 0.04)*e), color=fs.INK2, lw=fs.LW["thin"], head=0.15, z=5)
    sym(ax, tuple(c), "p_i", size="small")
    sym(ax, tuple(c + (-2.1, 1.6)), "p_o", size="small")
    radius_line(ax, c, r_o, 100, "r_o", out=-0.26, start=r_i)
    radius_line(ax, c, r_i, 215, "r_i", out=-0.22, start=0.25)
    o = np.array([6.2, 2.2])
    fs.axis_arrow(ax, tuple(o), tuple(o + (3.5, 0)))
    sym(ax, tuple(o + (3.7, 0)), "r", size="small")
    thin(ax, tuple(o + (0, -1.6)), tuple(o + (0, 2.4)))
    radii = np.linspace(1.0, 2.1, 40)
    A, B = 1/(2.1**2 - 1), 2.1**2/(2.1**2 - 1)
    xs = o[0] + 0.5 + (radii - 1)*2.3
    ax.plot(xs, o[1] + 1.25*(A + B/radii**2), color=fs.SERIES[0], lw=fs.LW["data"], zorder=4)
    ax.plot(xs, o[1] + 1.25*(A - B/radii**2), color=fs.SERIES[1], lw=fs.LW["data"], ls="--", zorder=4)
    for x, name in ((xs[0], "r_i"), (xs[-1], "r_o")):
        dash(ax, (x, o[1] - 1.45), (x, o[1] + 2.2))
        sym(ax, (x, o[1] - 1.7), name, size="small")
    sym(ax, (xs[12], o[1] + 1.95), r"\sigma_\theta", size="small")
    sym(ax, (xs[14], o[1] - 0.95), r"\sigma_r", size="small")
    sym(ax, (o[0] - 0.42, o[1] - 1.25), "-p_i", size="small")


@figure("solids", 9.8, 4.8)
def press_fit(ax):
    """A hub shrunk onto a shaft: the interference before assembly and the pressure it leaves between them"""
    c = np.array([2.5, 2.5])
    disk(ax, tuple(c), 1.8, fc=fs.MATERIALS["metal"]["fill"], z=2)
    disk(ax, tuple(c), 0.95, fc=DARK, z=3)
    disk(ax, tuple(c), 0.3, fc="white", z=4)
    for a in range(20, 380, 60):
        e = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        both_ways(ax, tuple(c + 0.72*e), tuple(c + 1.18*e))
    sym(ax, tuple(c + (1.32, 0.62)), "p", size="small")
    radius_line(ax, c, 1.8, 140, "r_o", out=0.24, start=0.95)
    radius_line(ax, c, 0.95, 250, "R", out=-0.2, start=0.3)
    thin(ax, tuple(c + (0.2, -0.1)), tuple(c + (1.0, -2.0)))
    sym(ax, tuple(c + (1.25, -2.15)), "r_i", size="small")
    body(ax, 5.9, 0.9, 1.5, 1.6, fc=DARK)
    cut(ax, 7.7, 2.3, 1.5, 1.7)
    dash(ax, (5.6, 2.5), (9.4, 2.5))
    dash(ax, (5.6, 2.3), (9.4, 2.3))
    dim(ax, (9.4, 2.3), (9.4, 2.5), 0.0, r"\delta", label_pad=0.3)
    note(ax, (6.65, 1.7), "shaft", color=fs.INK)
    note(ax, (8.45, 3.15), "hub", color=fs.INK)
    note(ax, (7.5, 0.45), "before assembly")
    centerline(ax, (5.6, 0.9), (9.4, 0.9))


@figure("solids", 9.4, 5.0)
def rotating_disk(ax):
    """A spinning disk with a bore, and a thin spinning ring"""
    c = np.array([2.5, 2.3])
    disk(ax, tuple(c), 1.7, fc=fs.MATERIALS["metal"]["fill"], z=2)
    disk(ax, tuple(c), 0.42, fc="white", z=3)
    radius_line(ax, c, 1.7, 30, "r_o", out=0.22, start=0.42)
    radius_line(ax, c, 0.42, 200, "r_i", out=0.24)
    turning(ax, tuple(c), 1.95, 60, 115)
    sym(ax, tuple(c + (0.35, 2.3)), r"\omega", size="small")
    c = np.array([7.0, 2.3])
    disk(ax, tuple(c), 1.42, fc=fs.MATERIALS["metal"]["fill"], z=2)
    disk(ax, tuple(c), 1.24, fc="white", z=3)
    radius_line(ax, c, 1.33, 30, "r", out=0.22)
    turning(ax, tuple(c), 1.7, 60, 115)
    sym(ax, tuple(c + (0.35, 2.05)), r"\omega", size="small")
    point(ax, tuple(c), r=0.045)


def _column(ax, x0, shape, bottom, top, name, k, y0=1.15, L=3.0, bow=0.42):
    """A column from y0 to y0 + L with its buckled shape, its ends drawn as named ("fixed", "pinned" or "free")"""
    s = np.linspace(0, 1, 80)
    d = np.array([shape(v) for v in s])
    d = d/np.abs(d).max()
    dash(ax, (x0, y0), (x0, y0 + L), z=2)
    ax.plot(x0 + bow*d, y0 + L*s, color=fs.INK, lw=1.8, zorder=4, solid_capstyle="round")
    for y, kind, at_top in ((y0, bottom, False), (y0 + L, top, True)):
        x = x0 + bow*(d[-1] if at_top else d[0])
        if kind == "fixed":
            ground(ax, x0 - 0.5, x0 + 0.5, y, down=not at_top)
        elif kind == "pinned":
            ax.add_patch(Circle((x, y), 0.09, facecolor="white", edgecolor=fs.INK, lw=fs.LW["outline"], zorder=6))
            ground(ax, x0 - 0.5, x0 + 0.5, y + (0.12 if at_top else -0.12), down=not at_top)
    top_x = x0 + bow*d[-1]
    vector(ax, (top_x, y0 + L + 0.95), (top_x, y0 + L + 0.2))
    note(ax, (x0, 0.62), name)
    sym(ax, (x0, 0.25), f"K = {k}", size="small")


@figure("solids", 10.8, 5.4)
def column_end_conditions(ax):
    """Columns with four kinds of ends and their buckled shapes, each with its effective length factor"""
    k = 4.4934
    _column(ax, 1.5, lambda s: math.sin(math.pi*s), "pinned", "pinned", "pinned-pinned", "1")
    _column(ax, 4.2, lambda s: 1 - math.cos(2*math.pi*s), "fixed", "fixed", "fixed-fixed", "0.5")
    _column(ax, 6.9, lambda s: math.sin(k*(1 - s)) - (1 - s)*math.sin(k), "fixed", "pinned", "fixed-pinned", "0.7")
    _column(ax, 9.3, lambda s: 1 - math.cos(math.pi*s/2), "fixed", "free", "fixed-free", "2")
    dim(ax, (1.5, 1.15), (1.5, 4.15), 0.9, "L")
    sym(ax, (1.85, 4.95), "P", size="small")


@plot("solids", 4.6, 3.1)
def column_curve(ax):
    """Critical stress of a column against its slenderness ratio: Euler's curve for long columns, and Johnson's parabola down from the yield strength for shorter ones"""
    E, S_y = 200e3, 250.0
    transition = math.sqrt(2*math.pi**2*E/S_y)
    long = np.linspace(transition, 220, 80)
    short = np.linspace(0, transition, 80)
    above = np.linspace(82, transition, 40)
    ax.plot(long, math.pi**2*E/long**2/S_y, color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot(above, math.pi**2*E/above**2/S_y, color=fs.SERIES[0], lw=fs.LW["thin"], ls=":")
    ax.plot(short, 1 - (S_y*short/(2*math.pi))**2/E/S_y, color=fs.SERIES[1], lw=fs.LW["data"], ls="--")
    ax.plot([transition], [0.5], "o", color=fs.INK, ms=3.5)
    ax.axhline(1, color=fs.RULE, lw=fs.LW["thin"], ls=":")
    ax.text(170, 0.36, "Euler", color=fs.SERIES[0], fontsize=fs.FONT["small"], ha="center")
    ax.text(45, 0.72, "Johnson", color=fs.SERIES[1], fontsize=fs.FONT["small"], ha="center")
    ax.text(transition + 6, 0.55, r"$\lambda_t$", fontsize=fs.FONT["small"])
    ax.set_xlim(0, 220)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("slenderness ratio, $K L/r$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"$\sigma_{cr}/S_y$", fontsize=fs.FONT["small"])


@figure("solids", 6.6, 5.4)
def eccentric_column(ax):
    """A column loaded off its axis, which bends from the start"""
    y0, L, x0, e = 1.1, 2.9, 3.0, 0.5
    s = np.linspace(0, 1, 60)
    centerline(ax, (x0, y0 - 0.3), (x0, y0 + L + 0.3))
    ax.plot(x0 - 0.45*np.sin(math.pi*s), y0 + L*s, color=fs.INK, lw=2.0, zorder=4)
    line(ax, (x0 - 0.1, y0 + L), (x0 + e + 0.25, y0 + L), lw=2.0, z=4)
    line(ax, (x0 - 0.1, y0), (x0 + e + 0.25, y0), lw=2.0, z=4)
    vector(ax, (x0 + e, y0 + L + 0.95), (x0 + e, y0 + L + 0.05))
    vector(ax, (x0 + e, y0 - 0.95), (x0 + e, y0 - 0.05))
    sym(ax, (x0 + e + 0.3, y0 + L + 0.75), "P", size="small")
    sym(ax, (x0 + e + 0.3, y0 - 0.75), "P", size="small")
    dim(ax, (x0, y0 + L + 0.35), (x0 + e, y0 + L + 0.35), 0.75, "e")
    dim(ax, (x0 - 0.1, y0), (x0 - 0.1, y0 + L), 1.1, "L")


@figure("solids", 8.4, 3.8)
def castigliano(ax):
    """A beam under a force: the deflection at the force, along it, is the rate at which the strain energy grows with the force"""
    x0, y, L = 1.0, 2.5, 5.2

    def shape(s, a=0.6):
        b = 1 - a
        return b*s*(1 - b**2 - s**2) + max(s - a, 0.0)**3

    _beam(ax, x0, y, L, left="pin", right="roller")
    low = _sag(ax, x0, y, L, shape, depth=0.55)
    vector(ax, (x0 + 0.6*L, y + 1.0), (x0 + 0.6*L, y + 0.1))
    sym(ax, (x0 + 0.6*L + 0.28, y + 0.8), "P", size="small")
    both_ways(ax, (x0 + 0.6*L, y - 0.08), (x0 + 0.6*L, low(0.6)), r"\delta", (x0 + 0.6*L + 0.25, y - 0.38))
    sym(ax, (x0 + L + 1.1, y + 0.75), r"\delta = \partial U/\partial P", size="small")


@figure("solids", 7.8, 4.6)
def impact(ax):
    """A weight dropped onto a beam from a height"""
    x0, y, L = 1.0, 1.7, 5.2

    def center(s):
        xi = 0.5 - abs(s - 0.5)
        return xi*(3 - 4*xi**2)

    _beam(ax, x0, y, L, left="pin", right="roller")
    low = _sag(ax, x0, y, L, center, depth=0.5)
    body(ax, x0 + L/2 - 0.4, 3.3, 0.8, 0.7, fc=DARK)
    note(ax, (x0 + L/2, 3.65), "W", color=fs.INK)
    dim(ax, (x0 + L/2 + 0.4, y + 0.08), (x0 + L/2 + 0.4, 3.3), -0.35, "h")
    vector(ax, (x0 + L/2 - 0.85, 3.5), (x0 + L/2 - 0.85, 2.5), color=fs.INK2, lw=fs.LW["thin"])
    both_ways(ax, (x0 + L/2, y - 0.08), (x0 + L/2, low(0.5)), r"n_i\,\delta_{st}", (x0 + L/2 + 0.75, y - 0.98))


@plot("solids", 4.4, 2.8)
def stress_cycle(ax):
    """A stress that cycles between a largest and a smallest value: its amplitude and its mean"""
    t = np.linspace(0, 3.2, 300)
    ax.plot(t, 60 + 120*np.sin(2*math.pi*t), color=fs.SERIES[0], lw=fs.LW["data"])
    for y, name in ((180, r"$\sigma_{max}$"), (60, r"$\sigma_m$"), (-60, r"$\sigma_{min}$")):
        ax.axhline(y, color=fs.RULE, lw=fs.LW["thin"], ls=":")
        ax.text(3.28, y, name, fontsize=fs.FONT["small"], va="center")
    ax.axhline(0, color=fs.INK2, lw=fs.LW["thin"])
    ax.annotate("", xy=(1.25, 180), xytext=(1.25, 60), arrowprops={"arrowstyle": "<->", "color": fs.INK2, "lw": fs.LW["thin"]})
    ax.text(1.32, 105, r"$\sigma_a$", fontsize=fs.FONT["small"], va="center")
    ax.set_xlim(0, 3.75)
    ax.set_ylim(-95, 215)
    _bare(ax, "time", r"stress, $\sigma$")


@plot("solids", 4.4, 2.9)
def sn_curve(ax):
    """A stress-life curve: the stress amplitude a part survives falls along a straight line on logarithmic axes as the number of cycles grows"""
    cycles = np.geomspace(1e3, 1e6, 50)
    ax.loglog(cycles, 900*(2*cycles)**-0.09, color=fs.SERIES[0], lw=fs.LW["data"])
    limit = 900*(2e6)**-0.09
    ax.loglog([1e6, 1e8], [limit, limit], color=fs.SERIES[0], lw=fs.LW["data"], ls="--")
    ax.loglog(np.geomspace(1e6, 1e8, 20), 900*(2*np.geomspace(1e6, 1e8, 20))**-0.09, color=fs.SERIES[0], lw=fs.LW["thin"], ls=":")
    ax.text(3e4, 395, "slope $b$", fontsize=fs.FONT["small"], color=fs.INK2)
    ax.text(1e7, limit*1.05, "endurance limit\n(steels)", fontsize=fs.FONT["small"], color=fs.INK2, ha="center", va="bottom")
    ax.set_xlim(1e3, 1e8)
    ax.set_ylim(150, 520)
    ax.set_yticks([200, 300, 400, 500])
    ax.set_yticklabels(["200", "300", "400", "500"])
    ax.minorticks_off()
    ax.set_xlabel("cycles to failure, $N_f$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"stress amplitude, $\sigma_a$ (MPa)", fontsize=fs.FONT["small"])


@plot("solids", 5.0, 3.1)
def fatigue_diagram(ax):
    """Stress amplitude against mean stress: the Goodman line, the Gerber parabola, the Soderberg line and the ASME ellipse, each from the endurance limit to a strength"""
    x = np.linspace(0, 1, 120)
    y_ratio = 0.8
    ax.plot(x, 1 - x, color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot(x, 1 - x**2, color=fs.SERIES[1], lw=fs.LW["data"], ls="--")
    short = x[x <= y_ratio]
    ax.plot(short, 1 - short/y_ratio, color=fs.SERIES[2], lw=fs.LW["data"], ls="-.")
    ax.plot(short, np.sqrt(1 - (short/y_ratio)**2), color=fs.SERIES[3], lw=fs.LW["data"], ls=":")
    for one, name in zip(ax.get_lines(), ("Goodman", "Gerber", "Soderberg", "ASME elliptic")):
        one.set_label(name)
    ax.legend(loc="upper right", fontsize=fs.FONT["small"], frameon=False, handlelength=2.4)
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 1.12)
    ax.set_xticks([0, y_ratio, 1])
    ax.set_xticklabels(["0", "$S_y$", "$S_{ut}$"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "$S_e$"])
    ax.set_xlabel(r"mean stress, $\sigma_m$", fontsize=fs.FONT["small"])
    ax.set_ylabel(r"stress amplitude, $\sigma_a$", fontsize=fs.FONT["small"])


@plot("solids", 4.4, 2.8)
def miner_blocks(ax):
    """Blocks of cycles at several stress amplitudes, each using up its share of the life at that amplitude"""
    edges, heights = [0, 3, 4.5, 8], [0.55, 1.0, 0.35]
    for k, (left, right, high) in enumerate(zip(edges, edges[1:], heights)):
        ax.fill_between([left, right], 0, high, color=fs.SERIES[k], alpha=0.35, lw=0)
        ax.plot([left, left, right, right], [0, high, high, 0], color=fs.SERIES[k], lw=fs.LW["data"])
        ax.text((left + right)/2, high + 0.05, f"$n_{k + 1}$ of $N_{k + 1}$", fontsize=fs.FONT["small"], ha="center")
    ax.set_xlim(0, 8.4)
    ax.set_ylim(0, 1.25)
    _bare(ax, "cycles", r"stress amplitude, $\sigma_a$")


@figure("solids", 9.2, 4.2)
def notch(ax):
    """A notch in a bar: the stress at its root rises above the nominal stress, the more the sharper the notch"""
    x0, x1, y0, y1, r, xc = 1.6, 6.6, 1.2, 3.2, 0.38, 4.1
    t = np.radians(np.linspace(180, 360, 30))
    top = list(zip(xc + r*np.cos(t), y1 + r*np.sin(t)))
    bottom = list(zip(xc + r*np.cos(t), y0 - r*np.sin(t)))
    poly(ax, [(x0, y0)] + bottom + [(x1, y0), (x1, y1)] + top[::-1] + [(x0, y1)], fc=SOLID, ec=fs.INK, z=2)
    for y in (1.5, 2.2, 2.9):
        vector(ax, (x0, y), (x0 - 0.8, y), color=fs.INK2, lw=fs.LW["thin"])
        vector(ax, (x1, y), (x1 + 0.8, y), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (x1 + 1.25, 2.2), r"\sigma_{nom}", size="small")
    ys = np.linspace(y0 + r, y1 - r, 40)
    u = (ys - (y0 + y1)/2)/((y1 - y0)/2 - r)
    xs = xc + 0.45 + 0.75*u**6
    dash(ax, (xc, y0 + r), (xc, y1 - r), z=4)
    ax.plot(xs, ys, color=fs.INK, lw=fs.LW["outline"], zorder=5)
    for y in np.linspace(y0 + r, y1 - r, 5):
        v = (y - (y0 + y1)/2)/((y1 - y0)/2 - r)
        vector(ax, (xc, y), (xc + 0.45 + 0.75*v**6, y), color=fs.INK2, lw=fs.LW["thin"], head=0.14)
    sym(ax, (xc + 1.75, y1 - r - 0.05), r"\sigma_{max}", size="small")
    thin(ax, (xc - 0.27, y1 - 0.27), (xc - 0.9, y1 + 0.5))
    sym(ax, (xc - 1.05, y1 + 0.68), "r", size="small")
    sym(ax, (4.1, 0.35), r"\sigma_{max} = K_t\,\sigma_{nom}", size="small")


@figure("solids", 9.4, 5.0)
def plate_with_hole(ax):
    """A plate with a round hole in tension: the stress at the hole's edge, across the load, is three times the stress far from it"""
    body(ax, 1.5, 0.9, 6.2, 3.4)
    c, a = np.array([4.6, 2.6]), 0.5
    disk(ax, tuple(c), a, fc="white", z=3)
    for y in (1.25, 1.95, 2.6, 3.25, 3.95):
        vector(ax, (1.5, y), (0.7, y), color=fs.INK2, lw=fs.LW["thin"])
        vector(ax, (7.7, y), (8.5, y), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (8.85, 2.6), r"\sigma", size="small")
    ys = np.linspace(c[1] + a, 4.3, 40)
    ratio = 0.5*(2 + (a/(ys - c[1]))**2 + 3*(a/(ys - c[1]))**4)
    ax.plot(c[0] + 0.42*ratio, ys, color=fs.INK, lw=fs.LW["outline"], zorder=5)
    dash(ax, (c[0], c[1] + a), (c[0], 4.3), z=4)
    for y in np.linspace(c[1] + a, 4.25, 4):
        k = 0.5*(2 + (a/(y - c[1]))**2 + 3*(a/(y - c[1]))**4)
        vector(ax, (c[0], y), (c[0] + 0.42*k, y), color=fs.INK2, lw=fs.LW["thin"], head=0.14, z=6)
    sym(ax, (c[0] + 1.62, c[1] + a + 0.02), r"3\sigma", size="small")
    e = np.array([math.cos(math.radians(-50)), math.sin(math.radians(-50))])
    thin(ax, tuple(c), tuple(c + 1.5*e), z=5)
    point(ax, tuple(c + 1.5*e))
    sym(ax, tuple(c + 0.95*e + (0.22, 0.12)), "r", size="small")
    dash(ax, tuple(c), tuple(c + (1.7, 0)), z=4)
    arc(ax, tuple(c), 1.05, -50, 0)
    sym(ax, tuple(c + (1.3, -0.42)), r"\theta", size="small")
    both_ways(ax, tuple(c + (-a, 0)), tuple(c + (a, 0)), "d", tuple(c + (0, 0.2)))
    both_ways(ax, (2.1, 0.9), (2.1, 4.3), "w", (2.35, 2.6))
    thin(ax, tuple(c + (-0.2, -0.3)), (3.4, 1.45))
    sym(ax, (3.1, 1.4), "a = d/2", size="small")


@figure("solids", 7.2, 5.0)
def elliptical_hole(ax):
    """An elliptical hole in a plate in tension, with its semi-axes and the radius of its tip"""
    body(ax, 1.2, 1.1, 4.8, 2.8)
    c = (3.6, 2.5)
    ax.add_patch(Ellipse(c, 2.6, 0.8, facecolor="white", edgecolor=fs.INK, lw=fs.LW["outline"], zorder=3))
    for x in (1.7, 2.65, 3.6, 4.55, 5.5):
        vector(ax, (x, 3.9), (x, 4.65), color=fs.INK2, lw=fs.LW["thin"])
        vector(ax, (x, 1.1), (x, 0.35), color=fs.INK2, lw=fs.LW["thin"])
    sym(ax, (6.25, 4.4), r"\sigma", size="small")
    both_ways(ax, c, (c[0] + 1.3, c[1]), "a", (c[0] + 0.65, c[1] + 0.2))
    both_ways(ax, c, (c[0], c[1] + 0.4), "b", (c[0] - 0.2, c[1] + 0.2))
    ax.add_patch(Circle((c[0] - 1.3 + 0.123, c[1]), 0.123, facecolor="none", edgecolor=fs.ROLE["heat"], lw=fs.LW["thin"], zorder=5))
    thin(ax, (c[0] - 1.25, c[1] - 0.12), (c[0] - 1.75, c[1] - 0.75))
    sym(ax, (c[0] - 1.55, c[1] - 0.98), r"\rho_t = b^2/a", size="small")


def _cracked(ax, x0, w, crack, edge=False, y0=1.0, h=2.7):
    """A plate in tension along its height with a crack across it: through its middle, or from its left edge"""
    body(ax, x0, y0, w, h)
    for x in np.linspace(x0 + 0.3, x0 + w - 0.3, 4):
        vector(ax, (x, y0 + h), (x, y0 + h + 0.6), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
        vector(ax, (x, y0), (x, y0 - 0.6), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    y = y0 + h/2
    left = x0 if edge else x0 + w/2 - crack/2
    t = np.linspace(0, 1, 30)
    gap = 0.06*np.sqrt(np.clip(1 - t**2, 0, 1)) if edge else 0.06*np.sqrt(np.clip(1 - (2*t - 1)**2, 0, 1))
    poly(ax, list(zip(left + crack*t, y + gap)) + list(zip(left + crack*t[::-1], y - gap[::-1])), fc="white", ec=fs.INK, lw=fs.LW["thin"], z=4)
    return left, y


@figure("solids", 11.0, 4.8)
def crack_geometries(ax):
    """A crack through a plate in tension: in the middle of a wide plate, at an edge, and in the middle of a plate of finite width"""
    left, y = _cracked(ax, 0.8, 2.9, 1.1)
    dim(ax, (left, y), (left + 1.1, y), 0.4, "2a")
    sym(ax, (2.25, 0.18), "Y = 1", size="small")
    left, y = _cracked(ax, 4.5, 2.6, 0.8, edge=True)
    dim(ax, (left, y), (left + 0.8, y), 0.4, "a")
    sym(ax, (5.8, 0.18), "Y = 1.12", size="small")
    left, y = _cracked(ax, 8.0, 2.2, 0.9)
    dim(ax, (left, y), (left + 0.9, y), 0.4, "2a")
    dim(ax, (8.0, 1.0), (10.2, 1.0), 0.45, "w")
    sym(ax, (9.1, 0.18), r"Y = \sqrt{\sec(\pi a/w)}", size="small")
    sym(ax, (3.95, 4.15), r"\sigma", size="small")


@plot("solids", 4.4, 2.9)
def crack_tip(ax):
    """The stress ahead of a crack tip, which a plastic zone cuts off at the yield strength"""
    r = np.linspace(0.02, 3, 300)
    elastic = 1/np.sqrt(r)
    r_y = 1/1.6**2
    ax.plot(r[elastic <= 1.6], elastic[elastic <= 1.6], color=fs.SERIES[0], lw=fs.LW["data"])
    ax.plot(r[elastic > 1.6], elastic[elastic > 1.6], color=fs.SERIES[0], lw=fs.LW["thin"], ls=":")
    ax.axvspan(0, 2*r_y, color=fs.RULE, alpha=0.4, lw=0)
    ax.plot([0, r_y], [1.6, 1.6], color=fs.SERIES[1], lw=fs.LW["data"], ls="--")
    ax.text(2.1, 1.66, "$S_y$", fontsize=fs.FONT["small"], color=fs.SERIES[1])
    ax.axhline(1.6, color=fs.RULE, lw=fs.LW["thin"], ls=":")
    ax.plot([r_y, r_y], [0, 1.6], color=fs.INK2, lw=fs.LW["thin"], ls=":")
    ax.text(r_y, -0.16, "$r_y$", fontsize=fs.FONT["small"], ha="center", va="top")
    ax.text(r_y, 2.55, "plastic\nzone", fontsize=fs.FONT["small"], color=fs.INK2, ha="center")
    ax.text(1.7, 0.95, r"$K_I/\sqrt{2\pi r}$", fontsize=fs.FONT["small"], color=fs.SERIES[0])
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3.2)
    _bare(ax, "distance ahead of the crack tip, $r$", "stress across the crack")


@plot("solids", 4.4, 3.0)
def crack_growth(ax):
    """Growth of a fatigue crack for each cycle against the range of the stress intensity factor, on logarithmic axes: the straight middle part is the Paris law"""
    k = np.geomspace(5.15, 58, 300)
    rate = 1e-11*k**3*(1 - (5/k)**3)/(1 - k/60)
    ax.loglog(k, rate, color=fs.SERIES[0], lw=fs.LW["data"])
    mid = np.geomspace(9, 32, 10)
    ax.loglog(mid, 1e-11*mid**3, color=fs.SERIES[1], lw=fs.LW["data"], ls="--")
    ax.text(12.5, 6e-9, "slope $m$", fontsize=fs.FONT["small"], color=fs.SERIES[1])
    for x, name in ((5, "threshold"), (60, "toughness")):
        ax.axvline(x, color=fs.RULE, lw=fs.LW["thin"], ls=":")
    ax.text(5.3, 2.5e-6, "threshold", fontsize=fs.FONT["small"], color=fs.INK2)
    ax.text(56, 3e-10, "fracture\ntoughness", fontsize=fs.FONT["small"], color=fs.INK2, ha="right")
    ax.set_xlim(4, 80)
    ax.set_ylim(1e-10, 1e-5)
    ax.set_xticks([5, 10, 20, 50])
    ax.set_xticklabels(["5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel(r"range of the stress intensity factor, $\Delta K$ (MPa m$^{1/2}$)", fontsize=fs.FONT["small"])
    ax.set_ylabel("growth in a cycle (m)", fontsize=fs.FONT["small"])


@figure("solids", 10.0, 4.8)
def hertz_contact(ax):
    """Two spheres, and two parallel cylinders, pressed together: the contact patch and the pressure over it"""
    y = 2.4
    for cy, start, end in ((y + 1.9, 205, 335), (y - 1.9, 25, 155)):
        t = np.radians(np.linspace(start, end, 60))
        arc_points = list(zip(2.6 + 1.9*np.cos(t), cy + 1.9*np.sin(t)))
        poly(ax, arc_points, fc=SOLID, ec="none", z=1)
        ax.plot(*zip(*arc_points), color=fs.INK, lw=fs.LW["outline"], zorder=3)
    radius_line(ax, (2.6, y + 1.9), 1.9, -58, "R_1", out=0.24, start=1.0)
    radius_line(ax, (2.6, y - 1.9), 1.9, 58, "R_2", out=-0.24, start=1.0)
    vector(ax, (2.6, 4.65), (2.6, 3.75))
    vector(ax, (2.6, 0.15), (2.6, 1.05))
    sym(ax, (2.9, 4.45), "F", size="small")
    line(ax, (2.2, y), (3.0, y), color=fs.ROLE["heat"], lw=2.2, z=5)
    base, half, high = 1.5, 1.3, 1.7
    xs = np.linspace(-half, half, 80)
    p = high*np.sqrt(1 - (xs/half)**2)
    poly(ax, list(zip(7.2 + xs, base + p)), fc="#f0f0f0", ec="none", z=1)
    ax.plot(7.2 + xs, base + p, color=fs.INK, lw=fs.LW["outline"], zorder=3)
    line(ax, (7.2 - half - 0.5, base), (7.2 + half + 0.5, base))
    for x in (-0.9, -0.45, 0, 0.45, 0.9):
        vector(ax, (7.2 + x, base + high*math.sqrt(1 - (x/half)**2)), (7.2 + x, base), color=fs.INK2, lw=fs.LW["thin"], head=0.15)
    sym(ax, (7.2, base + high + 0.25), "p_0", size="small")
    dim(ax, (7.2, base), (7.2 + half, base), -0.4, r"a\ \mathrm{or}\ b")
    thin(ax, (3.0, y), (5.9, base), z=2)
    note(ax, (7.2, 0.35), "the pressure over the patch")


@figure("solids", 8.8, 4.8)
def helical_spring(ax):
    """A helical compression spring of round wire under a force, and the wire's section"""
    y0, y1, xc, half = 1.3, 3.8, 2.6, 0.9
    s = np.linspace(0, 1, 400)
    ax.plot(xc + half*np.cos(2*math.pi*5.5*s), y0 + (y1 - y0)*s, color=fs.INK, lw=2.6, zorder=3, solid_capstyle="round")
    body(ax, xc - 1.3, y1, 2.6, 0.16, fc=DARK)
    ground(ax, xc - 1.5, xc + 1.5, y0)
    vector(ax, (xc, y1 + 0.95), (xc, y1 + 0.2))
    sym(ax, (xc + 0.3, y1 + 0.75), "F", size="small")
    dim(ax, (xc - half, y0 - 0.2), (xc + half, y0 - 0.2), -0.3, "D")
    c = np.array([6.6, 2.4])
    disk(ax, tuple(c), 0.85, fc=fs.MATERIALS["metal"]["fill"], z=2)
    dim(ax, tuple(c + (-0.85, -0.85)), tuple(c + (0.85, -0.85)), -0.3, "d")
    point(ax, tuple(c + (-0.85, 0)), r=0.07)
    sym(ax, tuple(c + (-1.35, 0.25)), r"\tau_{max}", size="small")
    note(ax, tuple(c + (0, 1.45)), "the wire, cut across:\nthe coil's axis is to the left")
    centerline(ax, tuple(c + (-2.1, -1.2)), tuple(c + (-2.1, 1.2)))


def _plate(ax, x0, clamped, y=2.1, a=1.7, t=0.22):
    """A round plate seen from the side, its middle at x0 + a, under a uniform pressure"""
    cut(ax, x0, y, 2*a, t)
    spread(ax, x0, x0 + 2*a, y + t + 0.05, h=0.5, n=8)
    s = np.linspace(-1, 1, 60)
    shape = (1 - s**2)**2 if clamped else (1 - s**2)*(5.3/1.3 - s**2)/(5.3/1.3)
    sag(ax, x0 + a + a*s, y - 0.1 - 0.42*shape)
    if clamped:
        for x, left in ((x0, True), (x0 + 2*a, False)):
            wall(ax, x, y - 0.45, y + t + 0.45, left=left)
    else:
        pin(ax, x0, y)
        pin(ax, x0 + 2*a, y)
    centerline(ax, (x0 + a, y - 1.1), (x0 + a, y + 1.2))
    sym(ax, (x0 + a + 0.4, y + t + 0.85), "p", size="small")
    dim(ax, (x0 + a, y - 0.75), (x0 + 2*a, y - 0.75), -0.3, "a")


@figure("solids", 10.4, 4.6)
def circular_plate(ax):
    """A round plate under uniform pressure with its edge clamped, and with its edge simply supported"""
    _plate(ax, 1.0, True)
    _plate(ax, 6.0, False)
    dim(ax, (1.0, 2.1), (1.0, 2.32), 0.45, "t")
    note(ax, (2.7, 0.35), "clamped")
    note(ax, (7.7, 0.35), "simply supported")


# ================================================================ dynamics

def particle(ax, xy, r=0.13):
    """A particle: a small filled circle"""
    return ax.add_patch(Circle(xy, r, facecolor=fs.INK, edgecolor="none", zorder=7))


@figure("dynamics", 9.6, 2.9)
def rectilinear_motion(ax):
    """A particle on a line: its position s from the origin O, its velocity and its acceleration"""
    y, origin, at = 1.25, 1.3, 5.2
    thin(ax, (0.5, y), (8.2, y))
    fs.axis_arrow(ax, (8.2, y), (9.1, y))
    sym(ax, (9.3, y), "s", size="small", ha="left")
    thin(ax, (origin, y - 0.22), (origin, y + 0.22))
    sym(ax, (origin, y - 0.5), "O", size="small")
    particle(ax, (at, y))
    dim(ax, (at, y), (origin, y), 0.75, "s")
    fs.velocity_arrow(ax, (at, y + 0.55), (at + 1.9, y + 0.55))
    sym(ax, (at + 2.15, y + 0.55), "v", size="small", ha="left")
    fs.acceleration_arrow(ax, (at, y + 1.15), (at + 1.5, y + 1.15))
    sym(ax, (at + 1.75, y + 1.15), "a", size="small", ha="left")


@figure("dynamics", 9.6, 3.4)
def displacement_and_distance(ax):
    """A particle that turns back: its displacement is the change in its position, and the distance it travels is the length of its path"""
    y, start, turn, end = 1.55, 2.2, 8.0, 5.0
    thin(ax, (0.5, y), (8.6, y))
    fs.axis_arrow(ax, (8.6, y), (9.3, y))
    sym(ax, (9.45, y), "s", size="small", ha="left")
    # the path out and back, drawn a little above the line so both legs show
    out, back = y + 0.55, y + 0.95
    dash(ax, (start, out), (turn, out))
    ax.add_patch(Arc((turn, (out + back)/2), back - out, back - out, theta1=-90, theta2=90, color=fs.INK2,
                     lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=2))
    dash(ax, (turn, back), (end + 0.25, back))
    vector(ax, (end + 0.3, back), (end, back), color=fs.INK2, lw=fs.LW["thin"], head=0.18)
    note(ax, ((start + turn)/2, back + 0.45), "distance travelled, $s_T$")
    particle(ax, (start, y))
    particle(ax, (end, y))
    sym(ax, (start, y - 0.45), "1", size="small")
    sym(ax, (end, y - 0.45), "2", size="small")
    dim(ax, (start, y), (end, y), -0.95, r"\Delta s")


def path_curve(ax, points):
    """A particle's path: a thin dashed curve through `points`"""
    xs, ys = zip(*points)
    return ax.plot(xs, ys, color=fs.INK2, lw=fs.LW["thin"], ls=(0, (4, 3)), zorder=2)[0]


def _arc_points(c, r, a0, a1, n=60):
    angles = np.radians(np.linspace(a0, a1, n))
    return [(c[0] + r*math.cos(a), c[1] + r*math.sin(a)) for a in angles]


@figure("dynamics", 7.2, 4.6)
def velocity_components(ax):
    """The velocity of a particle on a curved path, tangent to the path, with its x and y components"""
    fs.axis_arrow(ax, (0.6, 0.6), (2.0, 0.6))
    fs.axis_arrow(ax, (0.6, 0.6), (0.6, 2.0))
    sym(ax, (2.2, 0.6), "x", size="small", ha="left")
    sym(ax, (0.6, 2.25), "y", size="small")
    # the path: an arc whose tangent at the particle rises at 35 degrees
    c, r, at = (5.4, -0.2), 3.6, 125.0
    path_curve(ax, _arc_points(c, r, 165, 104))
    p = (c[0] + r*math.cos(math.radians(at)), c[1] + r*math.sin(math.radians(at)))
    angle = math.radians(at - 90)
    length = 2.5
    tip = (p[0] + length*math.cos(angle), p[1] + length*math.sin(angle))
    particle(ax, p)
    thin(ax, p, (tip[0], p[1]), ls=(0, (1, 2)))
    thin(ax, (tip[0], p[1]), tip, ls=(0, (1, 2)))
    fs.velocity_arrow(ax, p, (tip[0], p[1]), head=0.16)
    fs.velocity_arrow(ax, (tip[0], p[1]), tip, head=0.16)
    fs.velocity_arrow(ax, p, tip)
    sym(ax, ((p[0] + tip[0])/2 - 0.2, (p[1] + tip[1])/2 + 0.35), "v")
    sym(ax, ((p[0] + tip[0])/2, p[1] - 0.32), "v_x", size="small")
    sym(ax, (tip[0] + 0.42, (p[1] + tip[1])/2), "v_y", size="small")
    arc(ax, p, 0.85, 0, math.degrees(angle))
    sym(ax, (p[0] + 1.12, p[1] + 0.3), r"\theta", size="small")


@figure("dynamics", 7.2, 4.8)
def path_normal_tangential(ax):
    """A particle on a curved path: its velocity along the tangent, and its acceleration in parts along the tangent and toward the center of curvature"""
    c, r, at = (3.5, 0.55), 2.9, 118.0
    path_curve(ax, _arc_points(c, r, 168, 38))
    a = math.radians(at)
    p = (c[0] + r*math.cos(a), c[1] + r*math.sin(a))
    t = (math.sin(a), -math.cos(a))          # along the path, the way the particle moves (clockwise here)
    n = (-math.cos(a), -math.sin(a))         # toward the center
    fs.center_mark(ax, c, 0.12)
    sym(ax, (c[0] + 0.3, c[1] - 0.28), "C", size="small")
    dash(ax, c, p)
    sym(ax, ((c[0] + p[0])/2 + 0.3, (c[1] + p[1])/2), r"\rho", size="small")
    particle(ax, p)
    fs.velocity_arrow(ax, p, (p[0] + 2.3*t[0], p[1] + 2.3*t[1]))
    sym(ax, (p[0] + 2.55*t[0], p[1] + 2.55*t[1]), "v", ha="left")
    fs.acceleration_arrow(ax, (p[0] + 0.28*n[0], p[1] + 0.28*n[1]),
                          (p[0] + 0.28*n[0] + 1.5*t[0], p[1] + 0.28*n[1] + 1.5*t[1]), head=0.16)
    sym(ax, (p[0] + 0.62*n[0] + 1.55*t[0], p[1] + 0.62*n[1] + 1.55*t[1]), "a_t", size="small", ha="left")
    fs.acceleration_arrow(ax, (p[0] - 0.22*t[0], p[1] - 0.22*t[1]),
                          (p[0] - 0.22*t[0] + 1.3*n[0], p[1] - 0.22*t[1] + 1.3*n[1]), head=0.16)
    sym(ax, (p[0] - 0.55*t[0] + 0.9*n[0], p[1] - 0.55*t[1] + 0.9*n[1]), "a_n", size="small", ha="right")


@figure("dynamics", 7.2, 4.8)
def path_polar_components(ax):
    """A particle located by its distance r from a fixed point and the angle of that line: the velocity's parts along the line and across it"""
    o, angle, r = (1.1, 0.7), math.radians(33), 4.0
    p = (o[0] + r*math.cos(angle), o[1] + r*math.sin(angle))
    u_r = (math.cos(angle), math.sin(angle))
    u_t = (-math.sin(angle), math.cos(angle))
    thin(ax, o, (o[0] + 5.2, o[1]))
    point(ax, o)
    sym(ax, (o[0] - 0.3, o[1] - 0.25), "O", size="small")
    line(ax, o, p)
    sym(ax, (o[0] + 0.5*r*u_r[0] - 0.28*u_r[1], o[1] + 0.5*r*u_r[1] + 0.28*u_r[0]), "r")
    arc(ax, o, 1.3, 0, math.degrees(angle))
    sym(ax, (o[0] + 1.62, o[1] + 0.48), r"\theta", size="small")
    # the path through the particle
    c = (p[0] + 0.5, p[1] - 3.1)
    start = math.degrees(math.atan2(p[1] - c[1], p[0] - c[0]))
    path_curve(ax, _arc_points(c, math.dist(c, p), start - 42, start + 38))
    particle(ax, p)
    fs.velocity_arrow(ax, p, (p[0] + 1.3*u_r[0], p[1] + 1.3*u_r[1]), head=0.16)
    sym(ax, (p[0] + 1.6*u_r[0], p[1] + 1.6*u_r[1]), "v_r", size="small", ha="left")
    fs.velocity_arrow(ax, p, (p[0] + 1.35*u_t[0], p[1] + 1.35*u_t[1]), head=0.16)
    sym(ax, (p[0] + 1.65*u_t[0] - 0.1, p[1] + 1.65*u_t[1]), r"v_\theta", size="small")


@figure("dynamics", 9.2, 4.6)
def projectile_path(ax):
    """A projectile: its launch speed and angle, the height of its peak and its range over level ground"""
    x0, y0, span, peak = 1.2, 0.9, 6.6, 2.5
    ground(ax, 0.4, 8.8, y0)
    xs = np.linspace(0, span, 80)
    path_curve(ax, [(x0 + x, y0 + 4*peak*x*(span - x)/span**2) for x in xs])
    slope = math.atan(4*peak/span)
    particle(ax, (x0, y0))
    fs.velocity_arrow(ax, (x0, y0), (x0 + 1.9*math.cos(slope), y0 + 1.9*math.sin(slope)))
    sym(ax, (x0 + 2.05*math.cos(slope) - 0.45, y0 + 2.05*math.sin(slope) + 0.1), "v_0")
    arc(ax, (x0, y0), 0.95, 0, math.degrees(slope))
    sym(ax, (x0 + 1.25, y0 + 0.38), r"\theta", size="small")
    top = (x0 + span/2, y0 + peak)
    dim(ax, (top[0], y0), top, -0.0, "h")
    dim(ax, (x0, y0), (x0 + span, y0), -0.55, "R")
    fs.acceleration_arrow(ax, (7.9, 3.7), (7.9, 2.7), head=0.16)
    sym(ax, (8.2, 3.2), "g", size="small", ha="left")


@figure("dynamics", 7.2, 4.6)
def relative_motion(ax):
    """Two particles: the position of each from a fixed origin, and the position of B as seen from A"""
    o, a, b = (0.9, 0.7), (2.6, 3.4), (6.0, 2.3)
    fs.axis_arrow(ax, o, (o[0] + 1.3, o[1]))
    fs.axis_arrow(ax, o, (o[0], o[1] + 1.3))
    sym(ax, (o[0] + 1.5, o[1]), "x", size="small", ha="left")
    sym(ax, (o[0], o[1] + 1.55), "y", size="small")
    sym(ax, (o[0] - 0.28, o[1] - 0.25), "O", size="small")
    vector(ax, o, a)
    vector(ax, o, b)
    vector(ax, a, b)
    particle(ax, a)
    particle(ax, b)
    sym(ax, (a[0] - 0.3, a[1] + 0.32), "A", size="small")
    sym(ax, (b[0] + 0.32, b[1] + 0.25), "B", size="small")
    sym(ax, ((o[0] + a[0])/2 - 0.38, (o[1] + a[1])/2 + 0.1), "r_A")
    sym(ax, ((o[0] + b[0])/2 + 0.25, (o[1] + b[1])/2 - 0.32), "r_B")
    sym(ax, ((a[0] + b[0])/2 + 0.15, (a[1] + b[1])/2 + 0.38), "r_{B/A}")


@figure("dynamics", 9.6, 3.9)
def relative_velocity_triangle(ax):
    """The velocity of B is the velocity of A plus the velocity of B as seen from A: the three arrows close a triangle"""
    # the two particles, each with its velocity
    a, b = (1.0, 0.9), (1.5, 2.0)
    va, vb = (2.3, 0.35), (3.0, 1.6)
    particle(ax, a)
    particle(ax, b)
    sym(ax, (a[0] - 0.3, a[1] - 0.28), "A", size="small")
    sym(ax, (b[0] - 0.3, b[1] + 0.28), "B", size="small")
    fs.velocity_arrow(ax, a, (a[0] + va[0], a[1] + va[1]))
    fs.velocity_arrow(ax, b, (b[0] + vb[0], b[1] + vb[1]))
    sym(ax, (a[0] + va[0]/2 + 0.1, a[1] + va[1]/2 - 0.36), "v_A")
    sym(ax, (b[0] + vb[0]/2 - 0.35, b[1] + vb[1]/2 + 0.3), "v_B")
    # the same arrows, tip to tail
    p = (5.9, 0.8)
    q = (p[0] + va[0], p[1] + va[1])
    r = (p[0] + vb[0], p[1] + vb[1])
    fs.velocity_arrow(ax, p, q)
    fs.velocity_arrow(ax, q, r)
    fs.velocity_arrow(ax, p, r)
    point(ax, p)
    sym(ax, ((p[0] + q[0])/2 + 0.1, (p[1] + q[1])/2 - 0.36), "v_A")
    sym(ax, ((q[0] + r[0])/2 + 0.6, (q[1] + r[1])/2), "v_{B/A}")
    sym(ax, ((p[0] + r[0])/2 - 0.35, (p[1] + r[1])/2 + 0.32), "v_B")
    note(ax, (5.15, 1.9), "so")


@figure("dynamics", 6.8, 5.0)
def rope_and_pulleys(ax):
    """Two blocks joined by a rope over pulleys, each located from a fixed line along its own direction of motion"""
    top, radius = 4.4, 0.45
    ground(ax, 0.6, 6.2, top, down=False)
    # A hangs from a moving pulley; the rope's rising side meets a fixed pulley straight above it
    moving = (2.5, 2.2)
    fixed = (moving[0] + 2*radius, 3.6)
    thin(ax, (fixed[0], top), fixed)
    disk(ax, fixed, radius, fc="white")
    point(ax, fixed)
    disk(ax, moving, radius, fc="white")
    point(ax, moving)
    # the rope: from the ceiling, under the moving pulley, over the fixed one, down to B
    block_b = 1.7
    line(ax, (moving[0] - radius, top), (moving[0] - radius, moving[1]))
    line(ax, (moving[0] + radius, moving[1]), (moving[0] + radius, fixed[1]))
    line(ax, (fixed[0] + radius, fixed[1]), (fixed[0] + radius, block_b))
    # the blocks
    thin(ax, moving, (moving[0], 1.5))
    box(ax, moving[0] - 0.5, 0.7, 1.0, 0.8, fc=SOLID, ec=fs.INK)
    sym(ax, (moving[0], 1.1), "A", size="small")
    box(ax, fixed[0] + radius - 0.45, block_b - 0.8, 0.9, 0.8, fc=SOLID, ec=fs.INK)
    sym(ax, (fixed[0] + radius, block_b - 0.4), "B", size="small")
    # each located from the fixed line above
    dim(ax, (1.2, top), (1.2, moving[1]), 0.0, "s_A")
    thin(ax, (1.2, moving[1]), (moving[0] - radius - 0.05, moving[1]), ls=(0, (1, 2)))
    dim(ax, (5.4, top), (5.4, block_b), 0.0, "s_B")
    thin(ax, (fixed[0] + radius + 0.45, block_b), (5.4, block_b), ls=(0, (1, 2)))


@plot("dynamics", 5.6, 2.5, panels=2)
def constant_acceleration_graphs(axes):
    """Constant acceleration: the velocity is a straight line against time, and the position a parabola"""
    t = np.linspace(0, 4, 100)
    v0, a, s0 = 1.0, 0.5, 0.6
    left, right = axes
    left.plot(t, v0 + a*t, color=fs.ROLE["velocity"], lw=fs.LW["data"])
    left.fill_between(t, 0, v0 + a*t, color=fs.RULE, alpha=0.35, lw=0)
    left.text(2.0, 0.55, r"area $= \Delta s$", ha="center", color=fs.INK2, fontsize=fs.FONT["small"])
    left.plot([1.6, 2.8, 2.8], [v0 + a*1.6, v0 + a*1.6, v0 + a*2.8], color=fs.INK2, lw=fs.LW["thin"])
    left.text(2.95, v0 + a*2.1, "slope $a_c$", color=fs.INK2, fontsize=fs.FONT["small"], va="center")
    left.set_xlim(0, 4)
    left.set_ylim(0, 3.6)
    left.set_xticks([0, 4])
    left.set_xticklabels(["0", "$t$"])
    left.set_yticks([v0, v0 + a*4])
    left.set_yticklabels(["$v_0$", "$v$"])
    left.set_xlabel("time", fontsize=fs.FONT["small"])
    left.set_ylabel("velocity", fontsize=fs.FONT["small"])
    right.plot(t, s0 + v0*t + a*t**2/2, color=fs.SERIES[0], lw=fs.LW["data"])
    right.set_xlim(0, 4)
    right.set_ylim(0, 9.4)
    right.set_xticks([0, 4])
    right.set_xticklabels(["0", "$t$"])
    right.set_yticks([s0, s0 + v0*4 + a*8])
    right.set_yticklabels(["$s_0$", "$s$"])
    right.set_xlabel("time", fontsize=fs.FONT["small"])
    right.set_ylabel("position", fontsize=fs.FONT["small"])
    for ax in axes:
        ax.grid(False)


def own_ids(svg, name):
    """`svg` with each ``id`` that something refers to renamed
    ``kj-<name>-<n>`` and the others dropped: a notebook page holds every
    figure shown, so two figures can't share an ``id``"""
    used = []
    for found in re.finditer(r'(?:href="#|url\(#)([^")]+)', svg):
        if found.group(1) not in used:
            used.append(found.group(1))
    new = {old: f"kj-{name}-{n}" for n, old in enumerate(used, 1)}
    svg = re.sub(r'(href="#|url\(#)([^")]+)', lambda m: m.group(1) + new[m.group(2)], svg)
    return re.sub(r' id="([^"]+)"', lambda m: f' id="{new[m.group(1)]}"' if m.group(1) in new else "", svg)


def small_copy(fig):
    """`fig` as the bytes of a small PNG, twice as tall as a search table
    shows it so that it stays sharp on a dense screen, in a few colors"""
    drawn = io.BytesIO()
    fig.savefig(drawn, format="png", dpi=2 * THUMBNAIL_HEIGHT / fig.get_size_inches()[1],
                facecolor="white", transparent=False)
    image = Image.open(drawn).convert("RGB")
    image = image.quantize(colors=32, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()


def build(names, png=None, folder=None):
    """Draw the figures named, each with its small copy, to its set's
    ``figures`` folder (or all to `folder`), with PNG previews in `png` if
    given"""
    fs.use_style()
    for name in names:
        where, width, height, function = FIGURES[name]
        if width == "plot":
            fig, ax = plot_axes(*height)
            function(ax)
            fig.tight_layout(pad=0.5)
        else:
            fig, ax = fs.canvas(width, height)
            function(ax)
        fs._finish_text(fig)
        text = io.StringIO()
        with plt.rc_context({"svg.hashsalt": name}):     # the same file each time
            fig.savefig(text, format="svg", facecolor="white", transparent=False,
                        metadata={"Date": None, "Creator": "kiloJoule, tools/build_formula_figures.py"})
        drawing, small = own_ids(text.getvalue(), name), small_copy(fig)
        for out in [Path(folder)] if folder else [FORMULAS / one / "figures" for one in where]:
            (out / THUMBNAILS).mkdir(parents=True, exist_ok=True)
            (out / f"{name}.svg").write_text(drawing, encoding="utf-8", newline="\n")
            (out / THUMBNAILS / f"{name}.png").write_bytes(small)
        if png:
            Path(png).mkdir(parents=True, exist_ok=True)
            fig.savefig(Path(png) / f"{name}.png", format="png", facecolor="white", transparent=False, dpi=110)
        plt.close(fig)
        if not folder:
            print("\n".join(f"{one}/figures/{name}.svg" for one in where))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="figures or sets to draw (default: all)")
    parser.add_argument("--png", metavar="DIR", help="write PNG previews there too")
    parser.add_argument("--list", action="store_true", help="list the figures and stop")
    args = parser.parse_args(argv)
    sets = {one for where, *_ in FIGURES.values() for one in where}
    chosen = []
    for name in args.names or sorted(FIGURES):
        if name in sets:
            chosen += [n for n, (where, *_) in sorted(FIGURES.items()) if name in where and n not in chosen]
        elif name in FIGURES:
            chosen.append(name)
        else:
            parser.error(f"no figure or set {name!r}; figures: {', '.join(sorted(FIGURES))}")
    if args.list:
        print("\n".join(f"{one}/{n}" for n in chosen for one in FIGURES[n][0]))
        return 0
    build(chosen, args.png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
