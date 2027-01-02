"""The pictures of a :class:`kilojoule.columns.Column`: the column with
its ends, straight and buckled, and the critical stress against the
slenderness ratio with the column's own place on the curve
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


def _shape(ends: str, z: np.ndarray) -> np.ndarray:
    """The buckled shape of a column with these ends, how far to the side
    at each height from 0 to 1, with 1 the most"""
    if ends == "pinned-pinned":
        side = np.sin(math.pi*z)
    elif ends == "fixed-fixed":
        side = (1 - np.cos(2*math.pi*z))/2
    elif ends == "fixed-free":
        side = 1 - np.cos(math.pi*z/2)
    else:                                                  # built in at the base, pinned at the top
        k = 4.493409457909064                              # where tan k = k
        side = np.sin(k*z) - k*z + k*(1 - np.cos(k*z))
    return side/np.abs(side).max()


def _ends(ax, ends, blue):
    """The column standing between its ends, straight and buckled, with
    the load on top"""
    from matplotlib.patches import FancyArrowPatch

    from . import figures

    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    z = np.linspace(0, 1, 121)
    side = 0.16*_shape(ends, z)
    ax.plot([0, 0], [0, 1], color=figures.INK2, lw=figures.LW["thin"], ls=(0, (5, 4)), zorder=3)
    ax.plot(side, z, color=blue, lw=3, solid_capstyle="butt", zorder=4)

    def wall(height, out):
        ax.plot([-0.13, 0.13], [height, height], color=figures.INK, lw=figures.LW["outline"], zorder=5)
        for x in np.linspace(-0.11, 0.13, 7):
            ax.plot([x, x - 0.03], [height, height + 0.035*out], color=figures.INK2, lw=figures.LW["thin"], zorder=3)

    bottom, top = ends.split("-")
    if bottom == "fixed":
        wall(0, -1)
    else:
        ax.plot([0], [0], marker="o", ms=7, mfc="white", mec=figures.INK, mew=figures.LW["outline"], zorder=6)
        wall(-0.035, -1)
    tip = side[-1]
    if top == "pinned":
        ax.plot([0], [1], marker="o", ms=7, mfc="white", mec=figures.INK, mew=figures.LW["outline"], zorder=6)
    elif top == "fixed":
        ax.plot([-0.13, 0.13], [1, 1], color=figures.INK, lw=2.2, zorder=5)
    for x in (-0.09, 0.09) if top in ("pinned", "fixed") else ():          # guides that hold the top from moving sideways
        ax.plot([1.7*x, 1.7*x], [0.95, 1.05], color=figures.INK2, lw=figures.LW["outline"], zorder=3)
    ax.add_patch(FancyArrowPatch((tip, 1.24), (tip, 1.03), arrowstyle="-|>,head_length=0.5,head_width=0.2", mutation_scale=12,
                                 color=figures.INK, lw=figures.LW["outline"], shrinkA=0, shrinkB=0, zorder=7))
    ax.text(tip + 0.03, 1.18, "$P$", fontsize=figures.FONT["size"], color=figures.INK, va="center", ha="left")
    ax.set_xlim(-0.34, 0.34)
    ax.set_ylim(-0.3, 1.3)


def column(column: Any, ax: Any = None) -> Any:
    """A column's buckled shape, and its place on the curve of critical
    stress

    :param column: the :class:`kilojoule.columns.Column`
    :param ax: two Matplotlib axes to draw on (default: a new figure)
    :returns: the axes
    """
    import matplotlib.pyplot as plt

    from . import figures

    if ax is None:
        figure, ax = plt.subplots(1, 2, figsize=(7.6, 3.9), gridspec_kw={"width_ratios": [0.42, 1]})
        figure.subplots_adjust(wspace=0.28)
    axes = list(ax)
    if len(axes) != 2:
        raise ValueError("the column's pictures take 2 axes: the column, and its critical stress against its slenderness ratio")
    blue = figures.INK if styles.no_color else figures.SERIES[0]
    orange = figures.INK2 if styles.no_color else figures.SERIES[1]
    _, ends, _ = column._cases[column._governing]
    _ends(axes[0], ends, blue)
    small = {"fontsize": figures.FONT["small"], "color": figures.INK}
    factor = f"$K$ = {_tools.number(column.K, ''):.3g}"
    axes[0].text(0, -0.13, f"{ends}\n{factor}", ha="center", va="top", **small)
    panel, unit = axes[1], column._units["stress"]
    E = _tools.number(column._E, unit)
    here, stress = _tools.number(column.slenderness, ""), _tools.number(column.sigma_cr, unit)
    euler = lambda ratio: math.pi**2*E/ratio**2  # noqa: E731
    if column._S_y is not None:
        S_y, turn = _tools.number(column._S_y, unit), _tools.number(column.transition_slenderness, "")
        right, high = 1.5*max(here, turn), 1.18*S_y
        short, above = np.linspace(0, turn, 80), np.linspace(math.sqrt(math.pi**2*E/high), turn, 60)
        long = np.linspace(turn, right, 160)
        panel.plot(short, S_y - (S_y*short/(2*math.pi))**2/E, color=orange, lw=figures.LW["data"], zorder=3)
        panel.plot(above, euler(above), color=blue, lw=figures.LW["thin"], ls=(0, (5, 4)), zorder=2)
        panel.plot(long, euler(long), color=blue, lw=figures.LW["data"], zorder=3)
        panel.plot([turn, turn], [0, S_y/2], color=figures.INK2, lw=figures.LW["thin"], ls=(0, (2, 3)), zorder=2)
        panel.annotate(rf"$\lambda_t$ = {turn:.4g}", (turn, 0), xytext=(4, 5), textcoords="offset points", ha="left", va="bottom", **small)
        if column._long or here < 0.5*turn:                 # the name goes under the middle of the curve, or left of the column's label
            place, across, ha = 0.8*turn, -6, "right"
        else:
            place, across, ha = 0.0, 5, "left"
        panel.annotate("Johnson", (place, S_y - (S_y*place/(2*math.pi))**2/E), xytext=(across, -8), textcoords="offset points", ha=ha,
                       va="top", **small)
        panel.annotate("Euler", (above[0], high), xytext=(8, -4), textcoords="offset points", ha="left", va="top", **small)
    else:
        right, high = 1.6*here, 4*stress
        ratios = np.linspace(math.sqrt(math.pi**2*E/high), right, 200)
        panel.plot(ratios, euler(ratios), color=blue, lw=figures.LW["data"], zorder=3)
        panel.annotate("Euler", (1.35*here, euler(1.35*here)), xytext=(5, 4), textcoords="offset points", ha="left", va="bottom", **small)
    across, up, ha, va = 8, 7, "left", "bottom"             # above Euler's curve, and below Johnson's, beside the dashed one
    if column._S_y is not None and not column._long:
        across, up, ha, va = (-7, -7, "right", "top") if here >= 0.5*turn else (4, -9, "left", "top")
    panel.plot([here], [stress], marker="o", ms=5.5, color=figures.INK, ls="none", zorder=6)
    panel.annotate(rf"$\lambda$ = {here:.4g}" + "\n" + rf"$\sigma_{{cr}}$ = {figures.qty(_rounded(column.sigma_cr))}", (here, stress),
                   xytext=(across, up), textcoords="offset points", ha=ha, va=va, zorder=7, **small)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_linewidth(figures.LW["thin"])
        panel.spines[side].set_color(figures.INK2)
    panel.tick_params(width=figures.LW["thin"], length=3)
    panel.grid(True, color="#e6e6e6", lw=figures.LW["grid"], zorder=0)
    panel.set_axisbelow(True)
    panel.set_xlim(0, right)
    panel.set_ylim(0, high)
    panel.set_xlabel(r"Slenderness Ratio, $\lambda = KL/r$")
    panel.set_ylabel(rf"Critical Stress, $\sigma_{{cr}}$ ({figures.unit_text(Quantity(1, unit).units)})")
    return axes
