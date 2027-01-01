"""The pictures of a :class:`kilojoule.beams.Beam`: the beam with its
supports and loads, and under it the diagrams of the shear force, the
bending moment and the deflection
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _tools, styles
from .units import Quantity


def _rounded(value, digits=4):
    number = float(value.magnitude)
    if number == 0 or not math.isfinite(number):
        return Quantity(0.0 if number == 0 else number, value.units)
    return Quantity(round(number, digits - 1 - int(math.floor(math.log10(abs(number))))), value.units)


def _said(value, digits=4):
    from . import figures

    return figures.qty(_rounded(value, digits))


def _loading(ax, beam, model, x_scale):
    """The beam as a bar with its supports and its loads, each with its
    value"""
    from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

    from . import figures

    L = model.L/x_scale
    small = {"fontsize": figures.FONT["small"], "color": figures.INK, "zorder": 8}
    ax.set_ylim(-1.15, 1.75)
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(bottom=False)
    ax.add_patch(Rectangle((0, -0.08), L, 0.16, facecolor="#d9dcdf", edgecolor=figures.INK, lw=figures.LW["outline"], zorder=4))
    reactions = beam.reactions
    for (kind, x), reaction in zip(beam._supports, reactions):
        at = _tools.number(x, "m")/x_scale
        if kind == "fixed":
            side = -1 if at <= L/2 else 1
            ax.plot([at, at], [-0.6, 0.6], color=figures.INK, lw=2.2, zorder=5, solid_capstyle="butt")
            for y in np.arange(-0.5, 0.61, 0.22):
                ax.plot([at, at + side*0.02*L], [y, y - 0.16], color=figures.INK2, lw=figures.LW["thin"], zorder=3)
            text = f"{_said(reaction)}, {_said(beam.fixing_moment(x))}"
        else:
            ax.plot([at], [-0.3], marker="^" if kind == "pin" else "o", ms=11 if kind == "pin" else 9, mfc="white",
                    mec=figures.INK, mew=figures.LW["outline"], ls="none", zorder=5, clip_on=False)
            text = _said(reaction)
        ax.text(at, -0.72, text, ha="center" if 0.08*L < at < 0.92*L else "left" if at <= 0.08*L else "right", va="top", **small)
    arrow = {"arrowstyle": "-|>,head_length=0.5,head_width=0.2", "mutation_scale": 10, "shrinkA": 0, "shrinkB": 0, "zorder": 6}
    largest = max([abs(_tools.number(v, "N/m")) for w, w_end, _a, _b in beam._loads for v in (w, w_end)] or [1.0]) or 1.0
    for w, w_end, start, end in beam._loads:
        a, b = _tools.number(start, "m")/x_scale, _tools.number(end, "m")/x_scale
        h1, h2 = (0.62*_tools.number(v, "N/m")/largest for v in (w, w_end))
        ax.add_patch(Polygon([(a, 0.1), (a, 0.1 + abs(h1)), (b, 0.1 + abs(h2)), (b, 0.1)], closed=True, facecolor="#f0f0f0",
                             edgecolor=figures.INK2, lw=figures.LW["thin"], zorder=2))
        for x in np.linspace(a, b, max(3, int(round(9*(b - a)/L)) + 1)):
            h = h1 + (h2 - h1)*(x - a)/(b - a)
            if abs(h) > 0.12:
                ends = ((x, 0.1 + abs(h)), (x, 0.1)) if h > 0 else ((x, 0.1), (x, 0.1 + abs(h)))
                ax.add_patch(FancyArrowPatch(*ends, color=figures.INK2, lw=figures.LW["thin"], **arrow))
        same = _tools.number(w, "N/m") == _tools.number(w_end, "N/m")
        ax.text((a + b)/2, 0.16 + max(abs(h1), abs(h2)), _said(w) if same else f"{_said(w)} to {_said(w_end)}", ha="center",
                va="bottom", **small)
    for F, x in beam._forces:
        at, down = _tools.number(x, "m")/x_scale, _tools.number(F, "N") >= 0
        ends = ((at, 1.25), (at, 0.1)) if down else ((at, 0.1), (at, 1.25))
        ax.add_patch(FancyArrowPatch(*ends, color=figures.INK, lw=figures.LW["flow"], **arrow))
        ax.text(at, 1.3, _said(abs(F)), ha="center", va="bottom", **small)
    for M, x in beam._couples:
        at, counterclockwise = _tools.number(x, "m")/x_scale, _tools.number(M, "N*m") >= 0
        t = np.radians(np.linspace(-60, 240, 40) if counterclockwise else np.linspace(240, -60, 40))
        xs, ys = at + 0.035*L*np.cos(t), 0.42*np.sin(t)
        ax.plot(xs[:-2], ys[:-2], color=figures.INK, lw=figures.LW["flow"], zorder=6)
        ax.add_patch(FancyArrowPatch((xs[-4], ys[-4]), (xs[-1], ys[-1]), color=figures.INK, lw=figures.LW["flow"], **arrow))
        ax.text(at, 0.5, _said(abs(M)), ha="center", va="bottom", **small)


def _diagram(ax, x, y, label, color, mark):
    from . import figures

    ax.axhline(0, color=figures.INK2, lw=figures.LW["thin"], zorder=1)
    ax.fill_between(x, 0, y, color=color, alpha=0.16, lw=0, zorder=2)
    ax.plot(x, y, color=color, lw=figures.LW["data"], zorder=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(figures.LW["thin"])
        ax.spines[side].set_color(figures.INK2)
    ax.tick_params(width=figures.LW["thin"], length=3)
    ax.grid(True, color="#e6e6e6", lw=figures.LW["grid"], zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel(label, fontsize=figures.FONT["small"])
    if mark is not None:
        at, value, text = mark
        ax.plot([at], [value], marker="o", ms=4, color=figures.INK, ls="none", zorder=5)
        right = at > x.min() + 0.75*(x.max() - x.min())
        ax.annotate(text, (at, value), xytext=(-6 if right else 6, 5 if value >= 0 else -5), textcoords="offset points",
                    fontsize=figures.FONT["small"], color=figures.INK, va="bottom" if value >= 0 else "top",
                    ha="right" if right else "left", zorder=6)
    low, high = min(y.min(), 0.0), max(y.max(), 0.0)
    pad = 0.32*(high - low) or 1.0
    ax.set_ylim(low - pad, high + pad)


def diagrams(beam: Any, ax: Any = None) -> Any:
    """A beam with its loads, and the diagrams of its shear force, its
    bending moment and, when its stiffness is known, its deflection

    :param beam: the :class:`kilojoule.beams.Beam`
    :param ax: the Matplotlib axes to draw on, one for the beam and one
        for each diagram (default: a new figure)
    :returns: the axes
    """
    import matplotlib.pyplot as plt

    from . import figures

    stiff = beam._E is not None and beam._I is not None
    count = 4 if stiff else 3
    if ax is None:
        _, ax = plt.subplots(count, 1, figsize=(6.4, 1.8 + 1.7*(count - 1)), sharex=True,
                             gridspec_kw={"height_ratios": [1.15] + [1]*(count - 1)})
        ax[0].figure.subplots_adjust(hspace=0.16)
    axes = list(ax)
    if len(axes) != count:
        raise ValueError(f"the beam's pictures take {count} axes: the beam, the shear force, the bending moment"
                         + (" and the deflection" if stiff else ""))
    model = beam._model(beam._given)
    units = beam._units
    x_scale = float(Quantity(1.0, beam._length_units).to("m").magnitude)
    blue = figures.INK if styles.no_color else figures.SERIES[0]
    orange = figures.INK2 if styles.no_color else figures.SERIES[1]
    green = figures.INK if styles.no_color else figures.SERIES[2]
    _loading(axes[0], beam, model, x_scale)
    unit = lambda name: figures.unit_text(Quantity(1, units[name]).units)  # noqa: E731
    for panel, name, level, label, color in ((axes[1], "V", -1, "Shear Force\n$V$", blue), (axes[2], "M", 0, "Bending Moment\n$M$", orange)):
        x, y = model.curve(level)
        scale = float(Quantity(1.0, units[name]).to(beam._SI[name]).magnitude)
        at, value = model.largest(level)
        mark = (at/x_scale, value/scale, _said(Quantity(value/scale, units[name]))) if value else None
        _diagram(panel, x/x_scale, y/scale, f"{label} ({unit(name)})", color, mark)
    if stiff:
        x, y = model.curve(2)
        scale = float(Quantity(1.0, units["deflection"]).to("m").magnitude)
        at, value = model.largest(2)
        mark = (at/x_scale, value/scale, _said(Quantity(value/scale, units["deflection"]))) if value else None
        _diagram(axes[3], x/x_scale, y/scale, f"Deflection\n({unit('deflection')})", green, mark)
    length = figures.unit_text(Quantity(1, beam._length_units).units)
    axes[-1].set_xlabel(f"Position, $x$ ({length})")
    pad = 0.04*model.L/x_scale
    axes[-1].set_xlim(-pad, model.L/x_scale + pad)
    return axes
