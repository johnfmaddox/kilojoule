"""
    figures
    ~~~~~~~
    One style for course schematics and plots: colors, line weights, type
    sizes and material patterns as named tokens, and the parts drawn with
    them (cut solids, fluids, arrows, dimensions, labels, networks, plot
    axes). A figure drawn with these parts never needs a literal color or
    width::

        import kilojoule as kj

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 4)
        fs.material(ax, 2, 0.8, 1.5, 2.4, "metal")
        fs.heat_arrow(ax, (0.4, 2), (1.8, 2))
        fs.label(ax, (4.4, 2), r"T_\\infty", kj.Quantity(25, "degC"))
        fs.save(fig, "wall", "attachments")

    Schematics are drawn in drawing units, 1 u = :data:`UNIT` inches at the
    figure's printed size. That's schemdraw's own default, so a schemdraw
    element and a hand-drawn shape share one scale. :func:`drawing` gives a
    schemdraw drawing in the same style, for networks and for the cycle
    components of :mod:`kilojoule.schemdraw.thermo`.

    Nothing changes until you ask: :func:`use_style` sets matplotlib's
    defaults for the session, and importing this module doesn't. (Importing
    the cycle components does set schemdraw's: :func:`schemdraw_style`.)
    See ``docs/figures.md``.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, PathPatch, Polygon
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.path import Path as MPath
import schemdraw
import schemdraw.elements as elm

from kilojoule import fonts

__all__ = [
    "UNIT", "WIDTHS", "FONT", "LW", "INK", "INK2", "RULE", "HATCH", "LABEL_BOX", "ROLE", "FLUID", "SERIES", "MATERIALS",
    "use_style", "canvas", "trim", "save", "unit_text", "qty", "label", "caption_box",
    "material", "material_polygon", "section_lines", "stipple", "batt", "fluid", "tube",
    "heat_arrow", "flow_arrow", "radiation_arrow",
    "dimension", "center_mark", "marker", "sun", "guide",
    "schemdraw_style", "drawing", "resistor_chain", "plot_axes",
]

# --------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------

UNIT = 0.5  # inches per drawing unit (schemdraw's default)
WIDTHS = {"full": 6.5, "two-thirds": 4.33, "half": 3.15}  # inches, final size

FONT = {"size": 10, "small": 8.5, "diagram": 12}  # points, final size; "diagram": cycle diagrams and circuits

LW = {  # points
    "outline": 1.2,  # cut solids, tube walls, boundaries
    "network": 1.0,  # resistance networks (schemdraw)
    "flow": 1.0,  # fluid-motion arrows
    "radiation": 1.0,  # radiation arrows (wavy)
    "thin": 0.6,  # dimension lines, leaders, center marks
    "hatch": 0.5,  # material hatching
    "guide": 0.5,  # alignment guides (dotted)
    "data": 1.5,  # plotted data lines (= 2 px at 96 dpi)
    "grid": 0.5,  # plot gridlines
    "box": 0.3,  # border of a label's backing
}

INK = "#1a1a1a"  # outlines, primary text
INK2 = "#5f5f5f"  # dimensions, captions, secondary text
RULE = "#c4c4c4"  # guides, gridlines
HATCH = "#7a7a7a"  # hatching ink
LABEL_BOX = "#e9e9e9"  # behind a label over a pattern, drawn see-through

ROLE = {  # what a mark means; each also differs by shape (docs/figures.md)
    "heat": "#c8362d",  # filled broad arrow
    "flow": "#2a6fbd",  # thin line arrow, open head
    "radiation": "#d98a00",  # wavy arrow, always labeled
}

# by fluid: water, air (empty) and neutral for any other; hot and cold are
# for the same fluid at two temperatures
FLUID = {"water": "#c8e8ee", "air": "none", "neutral": "#f2f2f2", "hot": "#fbe4df", "cold": "#e1ecf8"}

# categorical plot series, fixed order (checked for color blindness)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

MATERIALS = {
    # fill + pattern; the pattern, not the tint, identifies the material.
    # Metal and masonry have the ANSI Y14.2 section lines for steel (pairs)
    # and brick (single), which matplotlib's hatches can't draw as they are:
    # "lines" are drawn by section_lines(), and "hatch" is the nearest one.
    # A line's offsets and the pitch are horizontal, in drawing units.
    "metal": {"fill": "#e3e6ea", "hatch": "////", "symbol": "lines", "pitch": 0.24, "offsets": (0, 0.07)},
    "masonry": {"fill": "#efe3d9", "hatch": "//", "symbol": "lines", "pitch": 0.2, "offsets": (0,)},
    "board": {"fill": "#f0f0f0", "hatch": None, "symbol": "stipple"},
    "wood": {"fill": "#f4e9d6", "hatch": "--"},
    "insulation": {"fill": "#fdf6de", "hatch": None, "symbol": "batt"},
    "glass": {"fill": "#edf6f6", "hatch": None},
}

# --------------------------------------------------------------------------
# Setup and output
# --------------------------------------------------------------------------


ENGINES = ("mathtext", "latex")
ENGINE = "mathtext"  # set by use_style(); "latex" is matplotlib's PGF backend

PGF_PREAMBLE = "\n".join([
    r"\usepackage{amsmath}",
    r"\usepackage{lmodern}",  # scalable CM-design math at any size
    r"\usepackage{fontspec}",
    r"\setmainfont{Latin Modern Roman}",
])


def use_style(engine="mathtext"):
    """Fonts and matplotlib defaults for every figure.

    ``engine="mathtext"``: matplotlib sets the text (works anywhere).
    ``engine="latex"``: LuaLaTeX sets the text through matplotlib's PGF
    backend, for figures bound for LaTeX documents (needs a TeX install).
    The same label strings work with both."""
    global ENGINE
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(map(repr, ENGINES))}, not {engine!r}")
    ENGINE = engine
    family = fonts.register()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [family, "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": FONT["size"],
        "axes.unicode_minus": True,
        "axes.formatter.use_mathtext": False,
        "text.color": INK,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "hatch.linewidth": LW["hatch"],
        "hatch.color": HATCH,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "svg.fonttype": "path",  # SVG renders identically without the fonts
        "pdf.fonttype": 42,
        "savefig.transparent": True,  # sits on engineering paper / notebook bg
        "savefig.dpi": 200,
        "pgf.texsystem": "lualatex",
        "pgf.rcfonts": False,
        "pgf.preamble": PGF_PREAMBLE,
    })


def _check_style():
    """Warn if :func:`use_style` hasn't been called: the figure would be
    drawn in matplotlib's fonts, which is easy to miss."""
    if plt.rcParams["font.serif"][:1] != [fonts.FAMILY]:
        warnings.warn("call kilojoule.figures.use_style() before drawing; without it a figure "
                      "has matplotlib's fonts, not the figure style's", stacklevel=3)


def canvas(width_u, height_u):
    """A figure exactly ``width_u x height_u`` drawing units at final size.

    :returns: ``(fig, ax)``, with ``ax`` in drawing units and no axes shown
    """
    _check_style()
    fig = plt.figure(figsize=(width_u * UNIT, height_u * UNIT))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_u)
    ax.set_ylim(0, height_u)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def trim(fig, ax, left=0, bottom=0, right=0, top=0):
    """Cut empty margins (drawing units) off a canvas, keeping its scale."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0 + left, x1 - right)
    ax.set_ylim(y0 + bottom, y1 - top)
    fig.set_size_inches((x1 - x0 - left - right) * UNIT, (y1 - y0 - bottom - top) * UNIT)


def save(fig, stem, outdir, pgf=False):
    """Write ``stem`` to ``outdir`` as SVG (notebooks, Obsidian), PDF
    (LaTeX) and PNG (fallback, preview), and close the figure. ``fig`` is a
    matplotlib figure or a schemdraw drawing (:func:`drawing`).

    With the latex engine the PDF comes from the PGF backend (one LuaLaTeX
    run), and the SVG and PNG from the PDF (pdftocairo). ``pgf=True`` writes
    a .pgf file too, for ``\\input`` into a LaTeX document, so the labels
    use the document's own fonts."""
    if pgf and ENGINE != "latex":
        raise ValueError('pgf=True needs the latex engine: call use_style("latex") before drawing')
    if isinstance(fig, schemdraw.Drawing):
        fig = _drawing_figure(fig)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if ENGINE == "latex":
        import shutil
        import subprocess

        if shutil.which("pdftocairo") is None:
            raise RuntimeError("the latex engine needs pdftocairo (part of poppler) to make the SVG and PNG; "
                               "it isn't on the PATH")
        pdf = str(outdir / f"{stem}.pdf")
        fig.savefig(pdf, backend="pgf")  # one LaTeX run
        if pgf:
            fig.savefig(outdir / f"{stem}.pgf", backend="pgf")  # no LaTeX run
        subprocess.run(["pdftocairo", "-svg", pdf, str(outdir / f"{stem}.svg")], check=True)
        subprocess.run(["pdftocairo", "-png", "-r", str(plt.rcParams["savefig.dpi"]),
                        "-singlefile", "-transp", pdf, str(outdir / stem)], check=True)
    else:
        for ext in ("svg", "pdf", "png"):
            fig.savefig(outdir / f"{stem}.{ext}")
    plt.close(fig)


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

# order of units within a product: W/(m²·K), not W/(K·m²)
_UNIT_ORDER = ["gram", "meter", "second", "kelvin", "degree_Celsius", "delta_degree_Celsius"]


def _drawing_figure(d):
    """A schemdraw drawing's matplotlib figure, sized to the drawing"""
    if not hasattr(d.fig, "getfig"):  # not drawn yet, or drawn as SVG
        d.draw(show=False, canvas=d.canvas if hasattr(d.canvas, "plot") else "matplotlib")
    return d.fig.getfig()


def _unit_rank(name):
    for n, base in enumerate(_UNIT_ORDER):
        if name.endswith(base):  # millimeter, kilogram, ...
            return n
    return -1  # derived units (W, J, Pa) first


def unit_text(units):
    """Units as a label string, valid for both engines: middle-dot products,
    a solidus with parentheses for more than one denominator unit, and real
    (math) superscripts: W/(m$^{2}$·K)."""
    reg = units._REGISTRY
    items = sorted(units._units.items(), key=lambda kv: _unit_rank(kv[0]))

    def term(name, e):
        sym = reg.get_symbol(name)
        if name.endswith("liter"):  # L, mL (SI allows l, which reads as 1)
            sym = sym[:-1] + "L"
        e = abs(e)
        return sym if e == 1 else f"{sym}$^{{{e:g}}}$"

    num = [term(n, e) for n, e in items if e > 0]
    den = [term(n, e) for n, e in items if e < 0]
    s = "·".join(num) if num else "1"
    if den:
        d = "·".join(den)
        s += "/" + (f"({d})" if len(den) > 1 else d)
    return s


def qty(q, digits=None):
    """A Quantity as label text: as given (``digits=None``) or rounded, a
    true minus sign, and a thin space before the units."""
    m = q.magnitude
    num = f"{m:g}" if digits is None else f"{m:.{digits}f}"
    num, _, exponent = num.partition("e")  # 5.67e-08 is 5.67×10^{-8}
    num = num.replace("-", "−")
    if exponent:
        num += f"×10$^{{{int(exponent)}}}$"
    if q.dimensionless and str(q.units) in ("", "dimensionless"):
        return num
    return f"{num}$\\,${unit_text(q.units)}"


def label(ax, xy, sym=None, value=None, role="given", size="size",
          text=None, **kw):
    """A quantity label: ``sym`` (LaTeX math, no $) and optional ``value``
    (text with units, e.g. "20 °C"). ``role="unknown"``, a quantity to
    find, adds "= ?"; several at once, as in "q, T = ?", take one. ``text``
    is a plain caption instead of a quantity. Other keywords go to
    matplotlib's ``ax.text`` (``ha``, ``va``, ``color``, ``gid`` ...)."""
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    fontsize = FONT[size] if isinstance(size, str) else size
    if text is not None:
        kw.setdefault("color", INK2)
        return ax.text(*xy, text, fontsize=fontsize, **kw)
    if hasattr(value, "magnitude"):
        value = qty(value)
    if value is None and role == "unknown":
        value = "?"
    s = f"${sym}$" if value is None else f"${sym}$ = {value}"
    return ax.text(*xy, s, fontsize=fontsize, color=INK, **kw)


def caption_box():
    """Backing for a label set over a pattern: see-through gray, with round
    corners and a hairline border."""
    return dict(boxstyle="round,pad=0.25,rounding_size=0.3", fc=(*to_rgb(LABEL_BOX), 0.8), ec=INK, lw=LW["box"])


# --------------------------------------------------------------------------
# Regions and materials
# --------------------------------------------------------------------------


def _material(kind):
    if kind not in MATERIALS:
        raise ValueError(f"{kind!r} isn't one of the figure style's materials: {', '.join(MATERIALS)}")
    return MATERIALS[kind]


def _pattern(ax, patch, kind, zorder):
    """A material's pattern over a patch that's on the axes"""
    m = MATERIALS[kind]
    symbol = m.get("symbol")
    if symbol == "lines":
        section_lines(ax, patch, kind, zorder=zorder)
    elif symbol:
        box = _extents(patch)
        draw = {"batt": batt, "stipple": stipple}[symbol]
        draw(ax, box.x0, box.y0, box.width, box.height, clip=patch, zorder=zorder)
    elif m["hatch"]:
        patch.set(hatch=m["hatch"], hatchcolor=HATCH)


def _outline(ax, patch, zorder):
    """The patch's outline again, over its pattern's ends"""
    ax.add_patch(PathPatch(patch.get_path().transformed(patch.get_patch_transform()), facecolor="none",
                           edgecolor=patch.get_edgecolor(), lw=patch.get_linewidth(),
                           joinstyle="miter", zorder=zorder))


def _extents(patch):
    return patch.get_path().transformed(patch.get_patch_transform()).get_extents()


def section_lines(ax, patch, kind="metal", zorder=None):
    """The ANSI section lines of ``"metal"`` or ``"masonry"`` over any
    patch already on the axes, such as a ring. Lines have the same place on
    the canvas whatever the patch, so they run on through touching parts."""
    m = _material(kind)
    if m.get("symbol") != "lines":
        raise ValueError(f"{kind!r} has no section lines")
    box = _extents(patch)
    first, last = (math.floor(c / m["pitch"]) for c in (box.x0 - box.y1, box.x1 - box.y0))
    cs = [n * m["pitch"] + off for n in range(first - 1, last + 2) for off in m["offsets"]]
    lines = LineCollection([[(c + box.y0, box.y0), (c + box.y1, box.y1)] for c in cs], colors=HATCH,
                           linewidths=LW["hatch"], zorder=patch.get_zorder() + 0.05 if zorder is None else zorder)
    ax.add_collection(lines, autolim=False)
    lines.set_clip_path(patch)
    return lines


def material(ax, x, y, w, h, kind, outline=True, zorder=1):
    """A cut solid: material fill + pattern, outlined. ``kind`` is a key of
    :data:`MATERIALS`."""
    m = _material(kind)
    patch = Rectangle((x, y), w, h, facecolor=m["fill"],
                      edgecolor=INK if outline else "none", lw=LW["outline"], zorder=zorder)
    ax.add_patch(patch)
    # pattern and outline at the part's own zorder: a part drawn after this
    # one covers them where the two touch
    _pattern(ax, patch, kind, zorder)
    if outline and m.get("symbol"):
        _outline(ax, patch, zorder)
    return patch


def material_polygon(ax, verts, kind, outline=True, zorder=1):
    """A cut solid of any outline (sloped roofs, tapered parts)."""
    m = _material(kind)
    patch = Polygon(verts, closed=True, facecolor=m["fill"],
                    edgecolor=INK if outline else "none", lw=LW["outline"], zorder=zorder)
    ax.add_patch(patch)
    # pattern and outline at the part's own zorder: a part drawn after this
    # one covers them where the two touch
    _pattern(ax, patch, kind, zorder)
    if outline and m.get("symbol"):
        _outline(ax, patch, zorder)
    return patch


def stipple(ax, x, y, w, h, pitch=0.14, clip=None, zorder=1.1):
    """Board symbol: a staggered grid of dots. Drawn as real dots rather than
    a matplotlib hatch, whose dot tiles take LaTeX ~45 s to typeset (PGF)."""
    xs, ys = [], []
    for j, yy in enumerate(np.arange(y + pitch / 2, y + h, pitch * 0.866)):
        off = pitch / 2 if j % 2 else 0
        for xx in np.arange(x + pitch / 2 + off - pitch, x + w + pitch, pitch):
            xs.append(xx)
            ys.append(yy)
    (dots,) = ax.plot(xs, ys, ls="none", marker="o", ms=1.1, mew=0, mfc=HATCH, zorder=zorder)
    if clip is not None:
        dots.set_clip_path(clip)
    return dots


def batt(ax, x, y, w, h, clip=None, zorder=1.1):
    """Insulation symbol: a looped curve (prolate trochoid) along the layer's
    long direction."""
    across, along = (w, h) if h >= w else (h, w)
    d = 0.40 * across  # loop half-width
    b = 0.10 * across  # advance per radian (loop pitch = 2*pi*b)
    t = np.linspace(0, (along + 2 * d) / b, max(800, int(80 * along / across)))
    u = across / 2 + d * np.cos(t)  # across the layer
    v = -d + b * t - d * np.sin(t)  # along it
    xs, ys = (x + u, y + v) if h >= w else (x + v, y + u)
    (line,) = ax.plot(xs, ys, color=HATCH, lw=LW["hatch"] * 1.4, zorder=zorder)
    if clip is not None:
        line.set_clip_path(clip)
    return line


def fluid(ax, x, y, w, h, kind="neutral", zorder=0):
    """A fluid region: pale tint, no outline. ``kind`` is ``"water"``,
    ``"air"`` (nothing is filled in) or ``"neutral"``, gray, for any other
    fluid. Where a figure has the same fluid at two temperatures, use
    ``"hot"`` and ``"cold"`` instead."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=FLUID[kind], edgecolor="none", zorder=zorder))


# --------------------------------------------------------------------------
# Arrows
# --------------------------------------------------------------------------


def heat_arrow(ax, start, end, width=0.22, zorder=5):
    """Heat transfer: a filled broad arrow (reads as heat in grayscale
    too). Draw one large arrow for a heat transfer, not several small ones;
    a row of them only to show a uniform flux."""
    s = 72 * UNIT  # arrowstyle sizes are in points x mutation_scale: 1 u
    style = f"simple,head_width={2.2 * width},head_length={1.8 * width},tail_width={width}"
    a = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=s,
                        color=ROLE["heat"], lw=0, zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def flow_arrow(ax, start, end, zorder=5):
    """Fluid motion: thin line arrow with an open (line) head."""
    a = FancyArrowPatch(start, end, arrowstyle="->,head_length=0.28,head_width=0.16",
                        mutation_scale=72 * UNIT, color=ROLE["flow"],
                        lw=LW["flow"], zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def radiation_arrow(ax, start, end, waves=3.0, amp=0.1, zorder=5):
    """Radiation: wavy shaft, filled head; always paired with a label."""
    p0, p1 = np.asarray(start, float), np.asarray(end, float)
    v = p1 - p0
    L = np.hypot(*v)
    u = v / L
    n = np.array([-u[1], u[0]])
    head = 0.28
    s = np.linspace(0, L - head, 300)
    taper = np.minimum(1, np.minimum(s, L - head - s) / 0.15)
    pts = p0 + np.outer(s, u) + np.outer(amp * taper * np.sin(2 * np.pi * waves * s / (L - head)), n)
    ax.plot(pts[:, 0], pts[:, 1], color=ROLE["radiation"], lw=LW["radiation"], zorder=zorder)
    a = FancyArrowPatch(tuple(p1 - head * 1.01 * u), tuple(p1), arrowstyle="-|>,head_length=0.28,head_width=0.16",
                        mutation_scale=72 * UNIT, color=ROLE["radiation"], lw=LW["radiation"],
                        zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


# --------------------------------------------------------------------------
# Dimensions and marks
# --------------------------------------------------------------------------


def dimension(ax, p1, p2, offset, sym=None, value=None, text=None, gap=0.08,
              label_side=1, label_pad=0.22, size="small", role="given", extend=0.12,
              **label_kw):
    """Dimension between points p1, p2, drawn ``offset`` units to the left of
    the direction p1->p2 (negative: right), with extension lines. Other
    keywords go to the :func:`label` it draws.

    :returns: the ends of the dimension line"""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    u = (p2 - p1) / np.hypot(*(p2 - p1))
    n = np.array([-u[1], u[0]])
    q1, q2 = p1 + offset * n, p2 + offset * n
    sgn = math.copysign(1, offset) if offset else 1
    for p, q in ((p1, q1), (p2, q2)):
        if abs(offset) > gap:
            a, b = p + gap * sgn * n, q + extend * sgn * n
            ax.plot([a[0], b[0]], [a[1], b[1]], color=INK2, lw=LW["thin"], zorder=6)
    ax.add_patch(FancyArrowPatch(tuple(q1), tuple(q2), arrowstyle="<|-|>,head_length=0.2,head_width=0.07",
                                 mutation_scale=72 * UNIT, color=INK2, lw=LW["thin"],
                                 shrinkA=0, shrinkB=0, zorder=6))
    mid = (q1 + q2) / 2 + label_side * sgn * label_pad * n
    if text is not None or sym is not None:
        if text is not None:
            label_kw.setdefault("color", INK)
        label(ax, mid, sym, value, role=role, size=size, text=text, **label_kw)
    return q1, q2


def center_mark(ax, c, r, zorder=6):
    """Drafting center mark: short crossed lines through a circle's center."""
    x, y = c
    k = 0.45 * r
    ax.plot([x - k, x + k], [y, y], color=INK2, lw=LW["thin"] * 0.8, zorder=zorder)
    ax.plot([x, x], [y - k, y + k], color=INK2, lw=LW["thin"] * 0.8, zorder=zorder)


def marker(ax, xy, text, r=0.24, zorder=8):
    """A numbered callout: the number in a white circle (problem figures
    that ask about locations)."""
    ax.add_patch(Circle(xy, r, facecolor="white", edgecolor=INK, lw=LW["thin"] * 1.4, zorder=zorder))
    ax.text(*xy, str(text), ha="center", va="center", fontsize=FONT["small"], color=INK, zorder=zorder + 0.1)


def sun(ax, c, r=0.35, rays=12, zorder=4):
    """The sun as a source of radiation: a disk with short rays."""
    ax.add_patch(Circle(c, r, facecolor="#fde8b3", edgecolor=ROLE["radiation"], lw=LW["radiation"], zorder=zorder))
    for a in np.linspace(0, 2 * np.pi, rays, endpoint=False):
        u = np.array([np.cos(a), np.sin(a)])
        p, q = np.asarray(c) + 1.35 * r * u, np.asarray(c) + 1.8 * r * u
        ax.plot([p[0], q[0]], [p[1], q[1]], color=ROLE["radiation"], lw=LW["radiation"], zorder=zorder)


def guide(ax, p1, p2):
    """Dotted alignment guide."""
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=RULE, lw=LW["guide"], ls=(0, (1, 2)), zorder=0.5)


def tube(ax, c, D, wall=0.11, inside="neutral", material_kind="metal", zorder=3):
    """A tube in cross-section: hatched annulus (cut solid), fluid inside.
    ``inside`` is a kind of :func:`fluid`."""
    x, y = c
    R = D / 2
    ax.add_patch(Circle(c, R - wall, facecolor=FLUID[inside], edgecolor="none", zorder=zorder))
    m = _material(material_kind)
    ring = MPath.make_compound_path(
        MPath.circle(c, R), MPath(MPath.circle(c, R - wall).vertices[::-1], MPath.circle(c, R - wall).codes))
    ring = ax.add_patch(PathPatch(ring, facecolor=m["fill"], edgecolor="none", zorder=zorder))
    _pattern(ax, ring, material_kind, zorder + 0.05)
    ax.add_patch(Circle(c, R, facecolor="none", edgecolor=INK, lw=LW["outline"], zorder=zorder + 0.1))
    ax.add_patch(Circle(c, R - wall, facecolor="none", edgecolor=INK, lw=LW["thin"], zorder=zorder + 0.1))


# --------------------------------------------------------------------------
# Networks (schemdraw on the same axes)
# --------------------------------------------------------------------------


def schemdraw_style(line="outline", size="diagram"):
    """schemdraw's settings in the figure style, for ``schemdraw.config()``
    or a drawing's ``config()``. Importing
    :mod:`kilojoule.schemdraw.thermo` makes them schemdraw's defaults;
    ``schemdraw.config()``, called after that, goes back to schemdraw's own.

    :param line: a key of :data:`LW`, the weight of the lines
    :param size: a key of :data:`FONT`, the size of the labels
    """
    return dict(lw=LW[line], color=INK, fontsize=FONT[size], font=fonts.register(), mathfont="cm",
                inches_per_unit=UNIT)


def drawing(ax=None, line="outline", **options):
    """A schemdraw drawing in the figure style: its line weight, ink, type
    and scale. The cycle components of :mod:`kilojoule.schemdraw.thermo`
    follow it, state labels included::

        with kj.figures.drawing() as d:
            turbine = d.add(thermo.Turbine().label("turbine"))

    :param ax: the axes to draw on, from :func:`canvas`; without them the
        drawing makes its own figure, sized to what's in it, with larger
        labels (``FONT["diagram"]``)
    :param line: a key of :data:`LW`, the weight of its lines
    :param options: passed to ``schemdraw.Drawing`` (``file``, ``unit``
        ...). In a script, ``show=False`` keeps a ``with`` block from opening
        a window; pass the drawing to :func:`save`
    """
    _check_style()
    d = schemdraw.Drawing(canvas=ax, **options)
    d.config(**schemdraw_style(line, "diagram" if ax is None else "size"))
    return d


def resistor_chain(ax, xs, y):
    """Resistors between successive nodes at ``xs`` (drawing units), with a
    node dot at every x. Returns the resistor midpoints."""
    d = drawing(ax, line="network")
    for a, b in zip(xs[:-1], xs[1:]):
        d.add(elm.Resistor().at((a, y)).to((b, y)))
    for x in xs:
        d.add(elm.Dot(radius=0.07).at((x, y)))
    d.draw(show=False)
    return [((a + b) / 2, y) for a, b in zip(xs[:-1], xs[1:])]


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def plot_axes(width="full", height=3.4):
    """A data plot at final size: recessive axes and grid.

    :param width: a key of :data:`WIDTHS`, or inches
    :param height: inches
    :returns: ``(fig, ax)``
    """
    _check_style()
    fig, ax = plt.subplots(figsize=(WIDTHS[width] if isinstance(width, str) else width, height))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(LW["thin"])
        ax.spines[side].set_color(INK2)
    ax.tick_params(width=LW["thin"], length=3, labelsize=FONT["small"])
    ax.grid(True, color="#e6e6e6", lw=LW["grid"], zorder=0)
    ax.set_axisbelow(True)
    return fig, ax
