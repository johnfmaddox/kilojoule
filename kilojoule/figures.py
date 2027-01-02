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
import re
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.bezier import NonIntersectingPathException, inside_circle, split_path_inout
from matplotlib.patches import ArrowStyle, Rectangle, Circle, FancyArrowPatch, PathPatch, Polygon
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.path import Path as MPath
from matplotlib.text import Text
import schemdraw
import schemdraw.elements as elm

from kilojoule import fonts, styles
from kilojoule.display._latex import adjust_italics
from kilojoule._uncertainty import _digits
from kilojoule.references import _sources
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from kilojoule.units import Quantity

__all__ = [
    "UNIT", "WIDTHS", "FONT", "LW", "INK", "INK2", "RULE", "HATCH", "LABEL_BOX", "ROLE", "FLUID", "SERIES", "MATERIALS",
    "use_style", "canvas", "trim", "save", "unit_text", "qty", "label", "caption_box",
    "material", "material_polygon", "section_lines", "stipple", "batt", "fluid", "tube",
    "heat_arrow", "flow_arrow", "axis_arrow", "radiation_arrow", "Stealth",
    "velocity_arrow", "acceleration_arrow", "rotation_arrow", "Heads",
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
    "flow": "#2a6fbd",  # thin line arrow, swept-back head
    "radiation": "#d98a00",  # wavy arrow, always labeled
    "velocity": "#1f8a4c",  # thin arrow with one filled head
    "acceleration": "#7a3fb5",  # thin arrow with two filled heads
}

# by fluid: water, air (empty) and neutral for any other; hot and cold are
# for the same fluid at two temperatures
FLUID = {"water": "#c8e8ee", "air": "none", "neutral": "#f2f2f2", "hot": "#fbe4df", "cold": "#e1ecf8"}

# categorical plot series, fixed order. The first four stay apart for a
# reader who is color blind; with more, give the lines different dashes too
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

# the same tokens for the display.no_color setting: an arrow is told by its
# shape, a material by its pattern, and hot from cold by the darker gray
_NO_COLOR = {
    "ROLE": {"heat": "#4d4d4d", "flow": INK, "radiation": INK, "velocity": INK, "acceleration": "#4d4d4d"},
    "FLUID": {"water": "#e4e4e4", "air": "none", "neutral": "#f2f2f2", "hot": "#d6d6d6", "cold": "#f0f0f0"},
    "SERIES": ["#000000", "#8c8c8c", "#4d4d4d", "#b3b3b3"] * 2,
    "MATERIALS": {"metal": "#e6e6e6", "masonry": "#e5e5e5", "board": "#f0f0f0", "wood": "#eaeaea",
                  "insulation": "#f6f6f6", "glass": "#f4f4f4"},
}
_IN_COLOR = {"ROLE": dict(ROLE), "FLUID": dict(FLUID), "SERIES": list(SERIES),
             "MATERIALS": {name: m["fill"] for name, m in MATERIALS.items()}}


def _recolor(no_color: bool) -> None:
    """Give the tokens their grays, or their colors back. They're changed in
    place, so a figure's code that reads them needs nothing new"""
    tokens = _NO_COLOR if no_color else _IN_COLOR
    ROLE.update(tokens["ROLE"])
    FLUID.update(tokens["FLUID"])
    SERIES[:] = tokens["SERIES"]
    for name, fill in tokens["MATERIALS"].items():
        MATERIALS[name]["fill"] = fill


if styles.no_color:
    _recolor(True)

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


def use_style(engine: str = "mathtext") -> None:
    """Set the fonts and Matplotlib's defaults for every figure

    The same label text works with both engines. Call it once, before
    the first figure::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 3)
        fs.label(ax, (3, 1.5), "T_{sat}", Quantity(100, "degC"))    # in the style's own type

    :param engine: what sets the text: ``"mathtext"``, Matplotlib's own,
        which works anywhere; or ``"latex"``, for figures that go into a
        LaTeX document, which needs a LaTeX installation
    """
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


def canvas(width_u: float, height_u: float) -> tuple[Figure, Axes]:
    """Start a figure of an exact size, measured in drawing units::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(8, 4)               # 8 units wide and 4 high
        fs.material(ax, 3, 1, 2, 2, "metal")    # a block 2 units wide, its corner at (3, 1)
        fig.get_size_inches()                   # 4 by 2, in inches

    :param width_u: the width, in drawing units (half an inch each)
    :param height_u: the height
    :returns: the figure and its axes, ``(fig, ax)``. The axes are in
        drawing units and aren't shown
    """
    _check_style()
    fig = plt.figure(figsize=(width_u * UNIT, height_u * UNIT))
    _sources.record_software("Matplotlib", "figures")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_u)
    ax.set_ylim(0, height_u)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def trim(fig: Figure, ax: Axes, left: float = 0, bottom: float = 0, right: float = 0, top: float = 0) -> None:
    """Cut empty margins off a canvas, keeping its scale::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(8, 4)
        fs.material(ax, 3, 1, 2, 2, "metal")
        fs.trim(fig, ax, left=2, right=2)       # leaves it 4 units wide, the block the same size
        fig.get_size_inches()                   # 2 by 2, in inches

    :param fig: the figure, from :func:`canvas`
    :param ax: the axes to draw on, from :func:`canvas`
    :param left: how much to cut off the left, in drawing units
    :param bottom: how much to cut off the bottom
    :param right: how much to cut off the right
    :param top: how much to cut off the top
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0 + left, x1 - right)
    ax.set_ylim(y0 + bottom, y1 - top)
    fig.set_size_inches((x1 - x0 - left - right) * UNIT, (y1 - y0 - bottom - top) * UNIT)


def save(fig: Any, stem: str, outdir: str | Path, pgf: bool = False) -> None:
    r"""Write a figure as SVG, PDF and PNG, and close it

    The SVG is for notebooks and Markdown, the PDF for LaTeX, and the PNG
    for a preview. A plot from :func:`plot_axes` whose labels would be cut
    off at the figure's edge is made smaller, to fit them. With the LaTeX engine, the SVG and the PNG are made from
    the PDF, which needs ``pdftocairo`` (part of Poppler).

    A wall, written to the folder ``attachments``, which is made if
    there's none::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 4)
        fs.material(ax, 2, 0.8, 1.5, 2.4, "metal")
        fs.save(fig, "wall", "attachments")     # wall.svg, wall.pdf and wall.png

    :param fig: a Matplotlib figure, or a drawing from :func:`drawing`
    :param stem: the files' name, without an ending
    :param outdir: the folder to write them in
    :param pgf: ``True`` writes a ``.pgf`` file too, to ``\input`` into a
        LaTeX document, so the labels are set in the document's own fonts
    """
    if pgf and ENGINE != "latex":
        raise ValueError('pgf=True needs the latex engine: call use_style("latex") before drawing')
    if isinstance(fig, schemdraw.Drawing):
        fig = _drawing_figure(fig)
    _finish_text(fig)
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


def unit_text(units: Any) -> str:
    """Units as text for a label: products with a middle dot, a solidus
    with parentheses when more than one unit is below it, and real
    superscripts, as in W/(m²·K)::

        h = Quantity(25, "W/(m^2*K)")       # a convection coefficient
        kj.figures.unit_text(h.units)       # 'W/(m$^{2}$·K)', which a figure shows as W/(m²·K)

    :param units: the units, as a quantity has them, ``h.units``, or as
        text, ``"W/(m^2*K)"``
    :returns: the text
    """
    if isinstance(units, str):
        from kilojoule.units import Quantity

        units = Quantity(1, units).units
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


def qty(q: Quantity, digits: int | None = None) -> str:
    """A quantity as text for a label, with a true minus sign and a thin
    space before its units::

        fs = kj.figures
        fs.use_style()
        q = Quantity(1500, "W")/Quantity(7, "m^2")      # a heat flux, 214.2857... W/m²
        fs.qty(q, 1)                                    # text that a figure shows as 214.3 W/m²
        fig, ax = fs.canvas(6, 2)
        fs.label(ax, (3, 1), "q''", fs.qty(q, 1))       # the flux's label, with its value rounded

    :param q: the quantity
    :param digits: how many decimal places to round it to (default: as it
        is, to at most six significant figures). A number that would round
        to zero is written with a power of ten instead, with as many
        decimal places: 5.67×10⁻⁸
    :returns: the text
    """
    m = q.magnitude
    num = _digits.as_text(m, 6) if digits is None else _digits.to_places(m, digits)
    if digits is not None and m != 0 and float(num) == 0:
        num = f"{_digits.half_up(m, digits + 1):.{digits}e}"
    num, _, exponent = num.partition("e")  # 5.67e-08 is 5.67×10^{-8}
    num = num.replace("-", "−")
    if exponent:
        num += f"×10$^{{{int(exponent)}}}$"
    if q.dimensionless and str(q.units) in ("", "dimensionless"):
        return num
    return f"{num}$\\,${unit_text(q.units)}"


_PRIMES_RE = re.compile(r"('+)(_(?:[^\W_]|\\mathrm\{[^{}]*\}|\{(?:[^{}]|\{[^{}]*\})*\}))")   # the primes and the subscript of q''_s
_MATH_RE = re.compile(r"(?<!\\)\$(.+?)(?<!\\)\$", re.S)  # $...$, whose dollars aren't written \$


def _upright_subscripts(math: str) -> str:
    """LaTeX math with the words in its subscripts upright, as calculations
    show them: ``T_{sat}`` as ``T_{\\mathrm{sat}}``. Single letters stay
    italic, and so does what isn't a subscript: ``hA`` is h times A. A
    subscript written after primes goes before them, ``q''_s`` as ``q_s''``,
    which matplotlib sets one above the other"""
    math = _PRIMES_RE.sub(r"\2\1", math)
    out, at = [], 0
    while (start := math.find("_{", at)) >= 0:
        depth, end = 1, start + 2
        while end < len(math) and depth:
            depth += {"{": 1, "}": -1}.get(math[end], 0)
            end += 1
        if depth:
            break
        out += [math[at:start + 2], adjust_italics(math[start + 2:end - 1], in_subscript=True), "}"]
        at = end
    return "".join(out) + math[at:]


_SMALL_WORDS = {"a", "an", "and", "at", "by", "for", "from", "in", "into", "of", "on", "or", "over", "per", "the", "to", "with"}


def _capitalized(text: str) -> str:
    """An axis label with its words capitalized: ``pressure (kPa)`` as
    ``Pressure (kPa)``. Symbols, units and small words stay as written"""
    end = min((i for i in map(text.find, "$(,[/") if i >= 0), default=len(text))
    words = re.sub(r"(?<![\w'’])[a-z]{2,}(?![\w])", lambda m: m[0] if m.start() and m[0] in _SMALL_WORDS else m[0].capitalize(),
                   text[:end])
    return words + text[end:]


def _finish_text(fig: Figure) -> None:
    """Set the words in the subscripts of all of a figure's math upright, and
    capitalize its axis labels"""
    def style(text):
        if not isinstance(text, str):   # a tick label can be anything a formatter gives
            return text
        return _MATH_RE.sub(lambda m: f"${_upright_subscripts(m[1])}$", text)

    wider = []
    _keep_inside_plot(fig)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            written = axis.label.get_text()
            axis.label.set_text(_capitalized(written))
            if axis.label.get_text() != written:
                wider.append((ax, axis))
            # matplotlib writes the tick labels again each time it draws, from their formatter
            for ticks in (axis.get_major_formatter(), axis.get_minor_formatter()):
                ticks.format_ticks = lambda values, plain=ticks.format_ticks: [style(text) for text in plain(values)]
    for text in fig.findobj(Text):
        written = text.get_text()
        styled = style(written)
        if styled != written:
            text.set_text(styled)
    if wider:
        _keep_inside(fig, wider)


def _keep_inside_plot(fig: Figure) -> None:
    """Make room for the labels of a figure from :func:`plot_axes`, when its
    edge cuts one off. A plot that already holds them keeps its layout"""
    if not getattr(fig, "_kj_plot", False) or fig.get_layout_engine() is not None:
        return
    fig.draw_without_rendering()
    edge = 0.5  # a pixel's rounding
    for ax in fig.axes:
        for part in (ax.xaxis, ax.yaxis, ax.title):
            if not (ax.get_visible() and part.get_visible()):
                continue
            box = part.get_window_extent() if part is ax.title else part.get_tightbbox()
            if box is None or not (box.width and box.height):
                continue
            if (box.x0 < -edge or box.y0 < -edge or box.x1 > fig.bbox.width + edge or box.y1 > fig.bbox.height + edge):
                fig.tight_layout(pad=0.5)
                return


def _keep_inside(fig: Figure, labels: list) -> None:
    """Move an axis label that its capital letters have pushed past the
    figure's edge back inside, when the figure has room for it"""
    fig.draw_without_rendering()
    for ax, axis in labels:
        box, along = axis.label.get_window_extent(), 0 if axis is ax.xaxis else 1
        low, high = (box.x0, box.x1) if along == 0 else (box.y0, box.y1)
        room, span = (fig.bbox.width, ax.bbox.width) if along == 0 else (fig.bbox.height, ax.bbox.height)
        if high - low > room or (low >= 0 and high <= room):
            continue
        at = list(axis.label.get_position())  # along its axis, a part of the axes' length
        at[along] += (room - high if high > room else -low) / span
        axis.label.set_position(at)


def label(ax: Axes, xy: tuple[float, float] | np.ndarray, sym: str | None = None, value: Quantity | str | None = None,
          role: str = "given", size: str | float = "size", text: str | None = None, **kw: Any) -> Text:
    """Put a label on a figure: a symbol, with its value if you give one

    A quantity to find is labeled with ``role="unknown"``, which adds
    "= ?". Several at once, as in "q, T = ?", take one label.

    The three kinds of label, one above the other::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 3)
        fs.label(ax, (3, 2.3), r"T_\\infty", Quantity(25, "degC"))   # a given value, with its units
        fs.label(ax, (3, 1.5), "T_s", role="unknown")               # a quantity to find, with "= ?"
        fs.label(ax, (3, 0.7), text="indoor air", size="small")     # a caption, in gray

    :param ax: the axes to draw on, from :func:`canvas`
    :param xy: where its center goes, ``(x, y)``, in drawing units
    :param sym: the symbol, as LaTeX math without the ``$`` signs. A word
        in a subscript is set upright, as calculations show it
    :param value: its value: a quantity, or text with units ("20 °C")
    :param role: ``"given"``, or ``"unknown"`` for a quantity to find
    :param size: the size of the type: ``"size"``, ``"small"`` or
        ``"diagram"``, or a number of points
    :param text: a plain caption, in place of a symbol and a value
    :param **kw: passed on to Matplotlib's ``ax.text``: ``ha``, ``va``,
        ``color``
    :returns: the text Matplotlib made
    """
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
    sym = _upright_subscripts(sym)
    s = f"${sym}$" if value is None else f"${sym}$ = {value}"
    return ax.text(*xy, s, fontsize=fontsize, color=INK, **kw)


def caption_box() -> dict:
    """The backing for a label that sits over a pattern: see-through gray,
    with round corners and a hairline border::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(4, 2.4)
        fs.material(ax, 0.5, 0.4, 3, 1.6, "metal")      # a metal block, with its section lines
        fs.label(ax, (2, 1.2), "T_s", Quantity(65, "degC"), bbox=fs.caption_box())  # a label to read over them

    :returns: keywords for a label's ``bbox=``
    """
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


def section_lines(ax: Axes, patch: Any, kind: str = "metal", zorder: float | None = None) -> Any:
    """Draw the section lines of metal or masonry over a shape that's
    already on the axes, such as a ring

    The lines keep the same place on the canvas whatever the shape, so
    they run on through parts that touch.

    A round rod, cut across, drawn as a Matplotlib circle::

        from matplotlib.patches import Circle

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(3, 3)
        rod = Circle((1.5, 1.5), 1.1, facecolor=fs.MATERIALS["metal"]["fill"],
                     edgecolor=fs.INK, lw=fs.LW["outline"])
        ax.add_patch(rod)
        fs.section_lines(ax, rod, "metal")      # the metal's lines, kept inside the circle

    :param ax: the axes to draw on, from :func:`canvas`
    :param patch: the shape, a Matplotlib patch
    :param kind: ``"metal"`` or ``"masonry"``
    :param zorder: its place in the drawing order: a higher number is drawn on top (default: just above the shape)
    :returns: the lines
    """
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


def material(ax: Axes, x: float, y: float, w: float, h: float, kind: str, outline: bool = True,
             zorder: float = 1) -> Any:
    """Draw a cut solid as a rectangle: its material's fill and pattern,
    with an outline::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 4)
        fs.material(ax, 1, 0.5, 1.5, 3, "masonry")          # a brick wall, 1.5 units thick and 3 high
        fs.material(ax, 2.5, 0.5, 1.2, 3, "insulation")     # insulation against it
        fs.material(ax, 3.7, 0.5, 0.4, 3, "board")          # and drywall

    :param ax: the axes to draw on, from :func:`canvas`
    :param x: the left edge, in drawing units
    :param y: the bottom edge
    :param w: the width
    :param h: the height
    :param kind: the material: ``"metal"``, ``"masonry"``, ``"board"``,
        ``"wood"``, ``"insulation"`` or ``"glass"``
    :param outline: ``False`` leaves the outline off
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :returns: the rectangle
    """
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


def material_polygon(ax: Axes, verts: Sequence[tuple[float, float]], kind: str, outline: bool = True,
                     zorder: float = 1) -> Any:
    """Draw a cut solid of any outline, for a sloped roof or a tapered
    part::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(4, 2.4)
        fin = [(0.5, 0.4), (3.6, 1), (3.6, 1.4), (0.5, 2)]
        fs.material_polygon(ax, fin, "metal")       # a tapered fin, thick at its base

    :param ax: the axes to draw on, from :func:`canvas`
    :param verts: its corners in order, each ``(x, y)``, in drawing units
    :param kind: the material, as :func:`material` takes it
    :param outline: ``False`` leaves the outline off
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :returns: the shape
    """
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


def stipple(ax: Axes, x: float, y: float, w: float, h: float, pitch: float = 0.14, clip: Any = None,
            zorder: float = 1.1) -> Any:
    """Draw the pattern for board: a staggered grid of dots

    Over a shape of your own, such as a disk, with `clip` to keep the
    dots inside it::

        from matplotlib.patches import Circle

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(3, 3)
        disk = Circle((1.5, 1.5), 1.1, facecolor=fs.MATERIALS["board"]["fill"],
                      edgecolor=fs.INK, lw=fs.LW["outline"])
        ax.add_patch(disk)
        fs.stipple(ax, 0.4, 0.4, 2.2, 2.2, clip=disk)   # over the square around the disk

    :param ax: the axes to draw on, from :func:`canvas`
    :param x: the left edge, in drawing units
    :param y: the bottom edge
    :param w: the width
    :param h: the height
    :param pitch: the spacing of the dots, in drawing units
    :param clip: a shape to keep the dots inside
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :returns: the dots
    """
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


def batt(ax: Axes, x: float, y: float, w: float, h: float, clip: Any = None, zorder: float = 1.1) -> Any:
    """Draw the pattern for insulation: a looped curve along the layer's
    long direction

    Over a shape of your own, such as a pad with round corners, with
    `clip` to keep the loops inside it::

        from matplotlib.patches import FancyBboxPatch

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(4, 2.4)
        pad = FancyBboxPatch((0.5, 0.7), 3, 1, boxstyle="round,pad=0,rounding_size=0.3",
                             facecolor=fs.MATERIALS["insulation"]["fill"],
                             edgecolor=fs.INK, lw=fs.LW["outline"])
        ax.add_patch(pad)
        fs.batt(ax, 0.5, 0.7, 3, 1, clip=pad)       # along the pad, 3 units long and 1 thick

    :param ax: the axes to draw on, from :func:`canvas`
    :param x: the left edge, in drawing units
    :param y: the bottom edge
    :param w: the width
    :param h: the height
    :param clip: a shape to keep the curve inside (default: the rectangle)
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :returns: the curve
    """
    across, along = (w, h) if h >= w else (h, w)
    d = 0.40 * across  # loop half-width
    b = 0.10 * across  # advance per radian (loop pitch = 2*pi*b)
    t = np.linspace(0, (along + 2 * d) / b, max(800, int(80 * along / across)))
    u = across / 2 + d * np.cos(t)  # across the layer
    v = -d + b * t - d * np.sin(t)  # along it
    xs, ys = (x + u, y + v) if h >= w else (x + v, y + u)
    (line,) = ax.plot(xs, ys, ls="-", color=HATCH, lw=LW["hatch"] * 1.4, zorder=zorder)
    line.set_clip_path(Rectangle((x, y), w, h, transform=ax.transData) if clip is None else clip)
    return line


def fluid(ax: Axes, x: float, y: float, w: float, h: float, kind: str = "neutral", zorder: float = 0) -> None:
    """Draw a region of fluid: a pale tint with no outline::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 3)
        fs.fluid(ax, 0.5, 0.4, 2.5, 2.2, "water")       # water on one side of a plate, in pale blue
        fs.material(ax, 3, 0.4, 0.5, 2.2, "metal")
        fs.fluid(ax, 3.5, 0.4, 2, 2.2)                  # oil on the other: any other fluid is gray

    :param ax: the axes to draw on, from :func:`canvas`
    :param x: the left edge, in drawing units
    :param y: the bottom edge
    :param w: the width
    :param h: the height
    :param kind: the fluid: ``"water"``; ``"air"``, which is left empty;
        or ``"neutral"``, gray, for any other fluid. Where a figure has
        one fluid at two temperatures, use ``"hot"`` and ``"cold"``
    :param zorder: its place in the drawing order: a higher number is drawn on top
    """
    ax.add_patch(Rectangle((x, y), w, h, facecolor=FLUID[kind], edgecolor="none", zorder=zorder))


# --------------------------------------------------------------------------
# Arrows
# --------------------------------------------------------------------------


def heat_arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], width: float = 0.22,
               zorder: float = 5) -> Any:
    """Draw heat transfer: a broad filled arrow, which reads as heat in
    gray too

    Draw one large arrow for a heat transfer, not several small ones. A
    row of them is for a uniform flux.

    Heat passing through a plane wall::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 3)
        fs.material(ax, 2, 0.4, 1.5, 2.2, "masonry")    # the wall
        fs.heat_arrow(ax, (0.6, 1.5), (4.8, 1.5))       # from its left to its right
        fs.label(ax, (5, 1.5), "q", role="unknown", ha="left")

    :param ax: the axes to draw on, from :func:`canvas`
    :param start: where it starts, ``(x, y)``, in drawing units
    :param end: where it points
    :param width: the width of its shaft, in drawing units
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :returns: the arrow
    """
    s = 72 * UNIT  # arrowstyle sizes are in points x mutation_scale: 1 u
    style = f"simple,head_width={2.2 * width},head_length={1.8 * width},tail_width={width}"
    a = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=s,
                        color=ROLE["heat"], lw=0, zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


class Stealth(ArrowStyle._Base):
    """An arrow with a filled, swept-back head, the ``Stealth`` arrow tip of
    TikZ, for a Matplotlib ``arrowstyle=``

    :param length: from the head's point to its back corners, in the arrow's
        ``mutation_scale``
    :param width: between the back corners; the default is TikZ's, 0.75 of
        the length
    """

    INSET = 0.325  # how far the notch at the back goes in, as a part of the length: TikZ's

    def __init__(self, length: float = 0.28, width: float | None = None) -> None:
        self.length, self.width = length, 0.75 * length if width is None else width

    def transmute(self, path: MPath, mutation_size: float, linewidth: float) -> tuple[MPath, bool]:
        """The arrow's line, ending in the head's notch, and its head"""
        tip = path.vertices[-1]
        reach = self.length * mutation_size
        try:  # where the arrow crosses the head's back: along a curve, the head follows it
            line, _ = split_path_inout(path, inside_circle(*tip, reach * (1 - 0.6 * self.INSET)), tolerance=0.01)
            back = line.vertices[-1]
        except (NonIntersectingPathException, ValueError):  # an arrow shorter than its head
            line, back = None, path.vertices[0]
        u = (tip - back) / (np.hypot(*(tip - back)) or 1)
        n = np.array([-u[1], u[0]]) * self.width * mutation_size / 2
        head = MPath([tip, tip - reach * u + n, tip - reach * (1 - self.INSET) * u, tip - reach * u - n, tip],
                     [MPath.MOVETO, *[MPath.LINETO] * 3, MPath.CLOSEPOLY])
        return (head, True) if line is None else ([line, head], [False, True])


def flow_arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], zorder: float = 5, bend: float = 0,
               head: float | None = None) -> Any:
    """Draw the motion of a fluid: a thin arrow with a swept-back head::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 2.4)
        fs.material(ax, 0.5, 1.8, 5, 0.2, "metal")      # a pipe cut along its length: the top wall,
        fs.material(ax, 0.5, 0.4, 5, 0.2, "metal")      # the bottom wall
        fs.fluid(ax, 0.5, 0.6, 5, 1.2, "water")         # and the water in it,
        fs.flow_arrow(ax, (1, 1.2), (3, 1.2))           # which flows to the right
        fs.label(ax, (3.2, 1.2), "V", Quantity(2, "m/s"), ha="left")

    :param ax: the axes to draw on, from :func:`canvas`
    :param start: where it starts, ``(x, y)``, in drawing units
    :param end: where it points
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :param bend: how far it curves, as a part of its length: positive to
        the right of its direction, negative to the left
    :param head: the length of its head, in drawing units (default: 0.28,
        or less for an arrow too short for that)
    :returns: the arrow
    """
    if head is None:
        head = min(0.28, 0.5 * math.dist(start, end))
    a = FancyArrowPatch(start, end, arrowstyle=Stealth(head), connectionstyle=f"arc3,rad={bend}",
                        mutation_scale=72 * UNIT, color=ROLE["flow"], joinstyle="miter",
                        lw=LW["flow"], zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def axis_arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], zorder: float = 5) -> Any:
    """Draw the direction of a coordinate, such as x along a fin: a thin
    black arrow with a filled head, which can't be read as a flow. Give it a
    label

    :param ax: the axes to draw on, from :func:`canvas`
    :param start: where the coordinate is zero, ``(x, y)``, in drawing units
    :param end: where it points
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :returns: the arrow
    """
    a = FancyArrowPatch(start, end, arrowstyle="-|>,head_width=0.08,head_length=0.2", mutation_scale=72 * UNIT,
                        color=INK, lw=LW["thin"], zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


class Heads(ArrowStyle._Base):
    """An arrow with filled triangular heads in a row at its tip, for a
    Matplotlib ``arrowstyle=``: one head for a velocity, two for an
    acceleration, so the two differ by more than their color

    :param count: how many heads
    :param length: of one head, in the arrow's ``mutation_scale``
    :param width: of a head at its back; the default is 0.7 of its length
    """

    def __init__(self, count: int = 1, length: float = 0.22, width: float | None = None) -> None:
        self.count, self.length = count, length
        self.width = 0.7 * length if width is None else width

    def transmute(self, path: MPath, mutation_size: float, linewidth: float) -> tuple[list, list]:
        """The arrow's line, ending at the back of its last head, and the
        heads, each along the line where it sits"""
        tip = path.vertices[-1]
        reach = self.length * mutation_size
        heads, line, front = [], None, tip
        for k in range(1, self.count + 1):
            try:  # where the line crosses this head's back: on a curve, the head follows it
                line, _ = split_path_inout(path, inside_circle(*tip, k * reach), tolerance=0.01)
                back = line.vertices[-1]
            except (NonIntersectingPathException, ValueError):  # an arrow shorter than its heads
                if k == 1:
                    back, line = path.vertices[0], None
                else:
                    break
            u = (front - back) / (np.hypot(*(front - back)) or 1)
            n = np.array([-u[1], u[0]]) * self.width * mutation_size / 2
            heads.append(MPath([front, back + n, back - n, front], [MPath.MOVETO, MPath.LINETO, MPath.LINETO,
                                                                    MPath.CLOSEPOLY]))
            front = back
            if line is None:
                break
        if line is None:
            return heads, [True] * len(heads)
        return [line, *heads], [False, *[True] * len(heads)]


def _motion_arrow(ax, start, end, role, count, zorder, bend, head):
    if head is None:
        head = min(0.22, 0.8 * math.dist(start, end) / (count + 0.5))
    a = FancyArrowPatch(start, end, arrowstyle=Heads(count, head), connectionstyle=f"arc3,rad={bend}",
                        mutation_scale=72 * UNIT, color=ROLE[role], joinstyle="miter",
                        lw=LW["flow"], zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def velocity_arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], zorder: float = 6,
                   bend: float = 0, head: float | None = None) -> Any:
    """Draw a velocity: a thin arrow with one filled head

    :param ax: the axes to draw on, from :func:`canvas`
    :param start: the point that has the velocity, ``(x, y)``, in drawing units
    :param end: where it points, its length to the scale you choose
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :param bend: how far it curves, as a part of its length: positive to
        the right of its direction, negative to the left
    :param head: the length of its head, in drawing units (default: 0.22,
        or less for an arrow too short for that)
    :returns: the arrow
    """
    return _motion_arrow(ax, start, end, "velocity", 1, zorder, bend, head)


def acceleration_arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], zorder: float = 6,
                       bend: float = 0, head: float | None = None) -> Any:
    """Draw an acceleration: a thin arrow with two filled heads, one
    behind the other, so it isn't read as a velocity in gray either

    :param ax: the axes to draw on, from :func:`canvas`
    :param start: the point that has the acceleration, ``(x, y)``, in drawing units
    :param end: where it points, its length to the scale you choose
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :param bend: how far it curves, as a part of its length: positive to
        the right of its direction, negative to the left
    :param head: the length of one head, in drawing units (default: 0.22,
        or less for an arrow too short for two of that)
    :returns: the arrow
    """
    return _motion_arrow(ax, start, end, "acceleration", 2, zorder, bend, head)


def rotation_arrow(ax: Axes, center: tuple[float, float], radius: float, start: float, end: float,
                   kind: str = "velocity", zorder: float = 6, head: float | None = None) -> Any:
    """Draw an angular velocity or an angular acceleration: an arrow
    along an arc about a point, with one head or two

    :param ax: the axes to draw on, from :func:`canvas`
    :param center: the point it turns about, ``(x, y)``, in drawing units
    :param radius: the arc's radius, in drawing units
    :param start: the angle it starts at, in degrees from the x axis
    :param end: the angle it points to: greater than `start` for
        counterclockwise, less for clockwise
    :param kind: ``"velocity"`` (one head) or ``"acceleration"`` (two)
    :param zorder: its place in the drawing order: a higher number is drawn on top
    :param head: the length of one head, in drawing units (default: 0.18,
        or less on a short arc)
    :returns: the arrow
    :raises ValueError: for a `kind` that is neither
    """
    if kind not in ("velocity", "acceleration"):
        raise ValueError(f"rotation_arrow(kind=...) is 'velocity' or 'acceleration', not {kind!r}")
    count = 1 if kind == "velocity" else 2
    low, high = min(start, end), max(start, end)
    arc = MPath.arc(low, high)
    vertices = np.asarray(arc.vertices) * radius + np.asarray(center, dtype=float)
    codes = arc.codes
    if end < start:  # clockwise: the same arc, drawn the other way
        vertices = vertices[::-1]
    if head is None:
        head = min(0.18, 0.6 * math.radians(high - low) * radius / (count + 0.5))
    a = FancyArrowPatch(path=MPath(vertices, codes), arrowstyle=Heads(count, head), mutation_scale=72 * UNIT,
                        color=ROLE[kind], joinstyle="miter", lw=LW["flow"], zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def radiation_arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], waves: float = 3.0,
                    amp: float = 0.1, zorder: float = 5) -> None:
    """Draw radiation: an arrow with a wavy shaft and a filled head.
    Give it a label::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6, 3)
        fs.material(ax, 0.5, 0.3, 5, 0.6, "metal")      # a plate
        fs.radiation_arrow(ax, (1.5, 2.6), (3, 1))      # radiation arriving at it
        fs.label(ax, (3.2, 2), "G", Quantity(800, "W/m^2"), ha="left")

    :param ax: the axes to draw on, from :func:`canvas`
    :param start: where it starts, ``(x, y)``, in drawing units
    :param end: where it points
    :param waves: how many waves the shaft has
    :param amp: how high the waves are, in drawing units
    :param zorder: its place in the drawing order: a higher number is drawn on top
    """
    p0, p1 = np.asarray(start, float), np.asarray(end, float)
    v = p1 - p0
    L = np.hypot(*v)
    u = v / L
    n = np.array([-u[1], u[0]])
    head = 0.28
    s = np.linspace(0, L - head, 300)
    taper = np.minimum(1, np.minimum(s, L - head - s) / 0.15)
    pts = p0 + np.outer(s, u) + np.outer(amp * taper * np.sin(2 * np.pi * waves * s / (L - head)), n)
    ax.plot(pts[:, 0], pts[:, 1], ls="-", color=ROLE["radiation"], lw=LW["radiation"], zorder=zorder)
    a = FancyArrowPatch(tuple(p1 - head * 1.01 * u), tuple(p1), arrowstyle="-|>,head_length=0.28,head_width=0.16",
                        mutation_scale=72 * UNIT, color=ROLE["radiation"], lw=LW["radiation"],
                        zorder=zorder, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


# --------------------------------------------------------------------------
# Dimensions and marks
# --------------------------------------------------------------------------


_DIMENSION_HEAD = 0.2  # the length of a dimension line's head, in drawing units


def dimension(ax: Axes, p1: tuple[float, float], p2: tuple[float, float], offset: float, sym: str | None = None,
              value: Quantity | str | None = None, text: str | None = None, gap: float = 0.08,
              label_side: int = 1, label_pad: float = 0.22, size: str | float = "small", role: str = "given",
              extend: float = 0.12, arrows: str = "auto", **label_kw: Any) -> tuple:
    """Draw a dimension between two points, with its extension lines and
    its label::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6.5, 3.4)
        fs.material(ax, 1.5, 1.2, 3, 1.6, "metal")      # a plate
        fs.dimension(ax, (1.5, 1.2), (4.5, 1.2), -0.5, "L", Quantity(12, "mm"))             # under it
        fs.dimension(ax, (4.5, 1.2), (4.5, 2.8), -0.5, "t", role="unknown")                 # beside it

    :param ax: the axes to draw on, from :func:`canvas`
    :param p1: one point, ``(x, y)``, in drawing units
    :param p2: the other
    :param offset: how far from the points the dimension line is drawn, to
        the left of the direction from `p1` to `p2`; negative for the
        right
    :param sym: the label's symbol, as :func:`label` takes it
    :param value: the label's value
    :param text: a plain caption, in place of a symbol and a value
    :param gap: the space between each point and its extension line
    :param label_side: which side of the dimension line the label is on:
        1 for away from the points, -1 for toward them
    :param label_pad: how far the label's center is from the dimension
        line. A label too wide for that, as beside a vertical line, is
        moved out until it clears the line, unless you give its ``ha``,
        ``va`` or ``bbox``, or a `label_pad` of 0
    :param size: the size of the label's type
    :param role: ``"given"``, or ``"unknown"`` for a length to find
    :param extend: how far the extension lines go past the dimension line
    :param arrows: ``"inside"`` for a line with a head at each end,
        ``"outside"`` for two arrows that point in at the ends, or
        ``"auto"`` for outside when the heads would take up most of the line
    :param **label_kw: passed on to :func:`label`
    :returns: the two ends of the dimension line
    """
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    u = (p2 - p1) / np.hypot(*(p2 - p1))
    n = np.array([-u[1], u[0]])
    q1, q2 = p1 + offset * n, p2 + offset * n
    sgn = math.copysign(1, offset) if offset else 1
    for p, q in ((p1, q1), (p2, q2)):
        if abs(offset) > gap:
            a, b = p + gap * sgn * n, q + extend * sgn * n
            ax.plot([a[0], b[0]], [a[1], b[1]], ls="-", color=INK2, lw=LW["thin"], zorder=6)
    if arrows not in ("auto", "inside", "outside"):
        raise ValueError(f'arrows is "auto", "inside" or "outside", not {arrows!r}')
    if arrows == "auto":
        arrows = "outside" if np.hypot(*(q2 - q1)) < 2.75 * _DIMENSION_HEAD else "inside"
    tail = 2.25 * _DIMENSION_HEAD * u
    lines = [(q1, q2, "<|-|>")] if arrows == "inside" else [(q1 - tail, q1, "-|>"), (q2 + tail, q2, "-|>")]
    for a, b, style in lines:
        ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle=f"{style},head_length={_DIMENSION_HEAD},head_width=0.07",
                                     mutation_scale=72 * UNIT, color=INK2, lw=LW["thin"],
                                     shrinkA=0, shrinkB=0, zorder=6))
    mid = (q1 + q2) / 2 + label_side * sgn * label_pad * n
    if text is not None or sym is not None:
        if text is not None:
            label_kw.setdefault("color", INK)
        written = label(ax, mid, sym, value, role=role, size=size, text=text, **label_kw)
        if label_pad > 0 and not {"ha", "va", "bbox"} & label_kw.keys():
            _clear_of_line(ax, written, q1, label_side * sgn * n)
    return q1, q2


def _turned_corners(box: Any, degrees: float) -> np.ndarray:
    """The corners of a box turned about its center"""
    corners = box.corners()
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    center = corners.mean(axis=0)
    return (corners - center) @ np.array([[c, s], [-s, c]]) + center


def _clear_of_line(ax: Axes, text: Text, point: np.ndarray, away: np.ndarray, space: float = 0.1) -> None:
    """Move a label that reaches over a line through `point` off it, in the
    direction `away`, a unit vector at right angles to the line"""
    turned = text.get_rotation()
    text.set_rotation(0)  # the box of slanted text is larger than the text
    try:
        box = text.get_window_extent()
    except ValueError:  # LaTeX that only LaTeX can set, so its size isn't known
        return
    finally:
        text.set_rotation(turned)
    corners = ax.transData.inverted().transform(_turned_corners(box, turned))
    nearest = ((corners - point) @ away).min()
    if nearest < 0:
        text.set_position(np.asarray(text.get_position()) + (space - nearest) * away)


def center_mark(ax: Axes, c: tuple[float, float], r: float, zorder: float = 6) -> None:
    """Draw a center mark: short crossed lines through a circle's center::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(3, 3)
        fs.tube(ax, (1.5, 1.5), 2.2, wall=0.2)      # a tube 2.2 units across
        fs.center_mark(ax, (1.5, 1.5), 1.1)         # the mark at its center

    :param ax: the axes to draw on, from :func:`canvas`
    :param c: the center, ``(x, y)``, in drawing units
    :param r: the circle's radius
    :param zorder: its place in the drawing order: a higher number is drawn on top
    """
    x, y = c
    k = 0.45 * r
    ax.plot([x - k, x + k], [y, y], ls="-", color=INK2, lw=LW["thin"] * 0.8, zorder=zorder)
    ax.plot([x, x], [y - k, y + k], ls="-", color=INK2, lw=LW["thin"] * 0.8, zorder=zorder)


def marker(ax: Axes, xy: tuple[float, float], text: str | int, r: float = 0.24, zorder: float = 8) -> None:
    """Draw a numbered callout: a number in a white circle, for a figure
    that asks about places on it::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(4, 2.4)
        fs.material(ax, 0.5, 0.4, 3, 1.6, "metal")      # a wall
        fs.marker(ax, (0.5, 1.2), 1)                    # location 1, on its left face
        fs.marker(ax, (3.5, 1.2), 2)                    # location 2, on its right face

    :param ax: the axes to draw on, from :func:`canvas`
    :param xy: where it goes, ``(x, y)``, in drawing units
    :param text: the number, or a letter
    :param r: the circle's radius
    :param zorder: its place in the drawing order: a higher number is drawn on top
    """
    ax.add_patch(Circle(xy, r, facecolor="white", edgecolor=INK, lw=LW["thin"] * 1.4, zorder=zorder))
    ax.text(*xy, str(text), ha="center", va="center", fontsize=FONT["small"], color=INK, zorder=zorder + 0.1)


def sun(ax: Axes, c: tuple[float, float], r: float = 0.35, rays: int = 12, zorder: float = 4) -> None:
    """Draw the sun, as a source of radiation: a disk with short rays::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(6.5, 3)
        fs.sun(ax, (1, 2.2))
        fs.radiation_arrow(ax, (1.7, 1.8), (3.3, 0.8))      # its radiation, toward the ground
        fs.label(ax, (3.5, 0.8), "G_S", Quantity(900, "W/m^2"), ha="left")

    :param ax: the axes to draw on, from :func:`canvas`
    :param c: its center, ``(x, y)``, in drawing units
    :param r: the disk's radius
    :param rays: how many rays
    :param zorder: its place in the drawing order: a higher number is drawn on top
    """
    ax.add_patch(Circle(c, r, facecolor="#ededed" if styles.no_color else "#fde8b3", edgecolor=ROLE["radiation"], lw=LW["radiation"], zorder=zorder))
    for a in np.linspace(0, 2 * np.pi, rays, endpoint=False):
        u = np.array([np.cos(a), np.sin(a)])
        p, q = np.asarray(c) + 1.35 * r * u, np.asarray(c) + 1.8 * r * u
        ax.plot([p[0], q[0]], [p[1], q[1]], ls="-", color=ROLE["radiation"], lw=LW["radiation"], zorder=zorder)


def guide(ax: Axes, p1: tuple[float, float], p2: tuple[float, float]) -> None:
    """Draw a dotted guide line, to show that two things line up::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(4, 2.6)
        fs.material(ax, 0.5, 1.2, 1.5, 1.1, "metal")    # a part that ends at x = L
        fs.guide(ax, (2, 1.2), (2, 0.6))                # a dotted line down from its end
        fs.label(ax, (2, 0.3), "x = L")                 # to the label that says so

    :param ax: the axes to draw on, from :func:`canvas`
    :param p1: one end, ``(x, y)``, in drawing units
    :param p2: the other end
    """
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=RULE, lw=LW["guide"], ls=(0, (1, 2)), zorder=0.5)


def tube(ax: Axes, c: tuple[float, float], D: float, wall: float = 0.11, inside: str = "neutral",
         material_kind: str = "metal", zorder: float = 3) -> None:
    """Draw a tube in cross-section: a ring of cut solid, with fluid
    inside::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(3, 3)
        fs.tube(ax, (1.5, 1.5), 2.2, wall=0.2, inside="water")      # a metal tube with water in it

    :param ax: the axes to draw on, from :func:`canvas`
    :param c: its center, ``(x, y)``, in drawing units
    :param D: its outside diameter
    :param wall: the thickness of its wall
    :param inside: the fluid inside, as :func:`fluid` takes it
    :param material_kind: the wall's material, as :func:`material` takes
        it
    :param zorder: its place in the drawing order: a higher number is drawn on top
    """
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


def schemdraw_style(line: str = "outline", size: str = "diagram") -> dict:
    """schemdraw's settings in the figure style, to give to
    ``schemdraw.config()`` or to a drawing's ``config()``

    Importing ``kilojoule.schemdraw.thermo`` makes them schemdraw's
    defaults. ``schemdraw.config()``, called after that, goes back to
    schemdraw's own.

    One drawing in the style, with a network's lines and 10 pt labels::

        import schemdraw
        import schemdraw.elements as elm

        with schemdraw.Drawing() as d:
            d.config(**kj.figures.schemdraw_style("network", "size"))
            d.add(elm.Resistor().label("$R_1$"))
            d.add(elm.Resistor().label("$R_2$"))

    :param line: the weight of the lines, by name: ``"outline"``,
        ``"network"``, ``"flow"``, ``"thin"``
    :param size: the size of the labels, by name: ``"size"``, ``"small"``
        or ``"diagram"``
    :returns: the settings
    """
    return dict(lw=LW[line], color=INK, fontsize=FONT[size], font=fonts.register(), mathfont="cm",
                inches_per_unit=UNIT)


def drawing(ax: Axes | None = None, line: str = "outline", **options: Any) -> schemdraw.Drawing:
    """Start a schemdraw drawing in the figure style: its line weight, its
    ink, its type and its scale::

        with kj.figures.drawing() as d:
            turbine = d.add(thermo.Turbine().label("turbine"))

    The cycle components of ``kilojoule.schemdraw.thermo`` follow the
    style, their state labels included.

    :param ax: the axes to draw on, from :func:`canvas` (default: a
        figure of its own, sized to what's in it, with larger labels)
    :param line: the weight of its lines, by name, as
        :func:`schemdraw_style` takes it
    :param **options: passed on to ``schemdraw.Drawing``: ``file``,
        ``unit``. In a script, ``show=False`` keeps a ``with`` block from
        opening a window; give the drawing to :func:`save`
    :returns: the drawing
    """
    _check_style()
    d = schemdraw.Drawing(canvas=ax, **options)
    _sources.record_software("Schemdraw", "figures")
    _sources.record_software("Matplotlib", "figures")  # it draws with it
    d.config(**schemdraw_style(line, "diagram" if ax is None else "size"))
    return d


def resistor_chain(ax: Axes, xs: Sequence[float], y: float) -> list[tuple[float, float]]:
    """Draw resistors in a row, for a thermal circuit: one between each
    node and the next, with a dot at every node

    The circuit of a wall with convection on both sides::

        fs = kj.figures
        fs.use_style()
        fig, ax = fs.canvas(9, 2.4)
        middles = fs.resistor_chain(ax, [1, 3.3, 5.6, 7.9], 1.2)    # three resistors between four nodes
        for (x_mid, y_mid), name in zip(middles, ["R_{conv,1}", "R_{wall}", "R_{conv,2}"]):
            fs.label(ax, (x_mid, y_mid + 0.55), name)               # each one's name, above its middle

    :param ax: the axes to draw on, from :func:`canvas`
    :param xs: where the nodes are along x, in drawing units
    :param y: the height the row is at
    :returns: the middle of each resistor, ``(x, y)``, in drawing units, to put labels at
    """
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


def plot_axes(width: str | float = "full", height: float = 3.4) -> tuple[Figure, Axes]:
    """Start a plot of data at its final size, with quiet axes and grid,
    in the figure style::

        fs = kj.figures
        fs.use_style()
        x = Quantity([0, 10, 20, 30, 40], "mm")             # along a fin
        T_fin = Quantity([100, 70, 53, 42, 35], "degC")     # its temperature there
        fig, ax = fs.plot_axes("two-thirds", 2.8)           # 4.33 in wide and 2.8 in high
        ax.plot(x.to("mm"), T_fin.to("degC"), "o-", color=fs.SERIES[0], lw=fs.LW["data"])
        ax.set_xlabel("Distance from the base (mm)")
        ax.set_ylabel("Temperature (°C)")

    :param width: ``"full"`` (6.5 in), ``"two-thirds"`` or ``"half"``, or
        a number of inches
    :param height: the height, in inches
    :returns: the figure and its axes, ``(fig, ax)``
    """
    _check_style()
    fig, ax = plt.subplots(figsize=(WIDTHS[width] if isinstance(width, str) else width, height))
    fig._kj_plot = True  # save() makes room for its labels
    _sources.record_software("Matplotlib", "plots")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(LW["thin"])
        ax.spines[side].set_color(INK2)
    ax.tick_params(width=LW["thin"], length=3, labelsize=FONT["small"])
    ax.grid(True, color="#e6e6e6", lw=LW["grid"], zorder=0)
    ax.set_axisbelow(True)
    return fig, ax
