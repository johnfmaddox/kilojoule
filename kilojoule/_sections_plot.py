"""The picture of a :class:`kilojoule.sections.Section`: its parts to
scale, its centroid, and the axes through it
"""

from __future__ import annotations

import math
from typing import Any

from . import _tools
from .units import Quantity


def _rounded(value, digits=4):
    number = float(value.magnitude)
    if number == 0 or not math.isfinite(number):
        return Quantity(0.0 if number == 0 else number, value.units)
    return Quantity(round(number, digits - 1 - int(math.floor(math.log10(abs(number))))), value.units)


def section(tool: Any, ax: Any = None) -> Any:
    """A section drawn to scale, with its centroid, the centroidal axes,
    and the principal axes where they are turned from them

    :param tool: the :class:`kilojoule.sections.Section`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    from . import figures

    units = tool._units
    scale = float(Quantity(1.0, "m").to(units).magnitude)
    pieces = tool._layout(tool._numbers(tool._given))
    if ax is None:
        _, ax = plt.subplots(figsize=(4.4, 4.2))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(figures.LW["thin"])
        ax.spines[side].set_color(figures.INK2)
    ax.tick_params(width=figures.LW["thin"], length=3)
    for piece in pieces:
        ax.add_patch(Polygon(scale*piece.outline(), closed=True, zorder=2 if piece.sign > 0 else 3, lw=figures.LW["outline"],
                             facecolor=figures.MATERIALS["metal"]["fill"] if piece.sign > 0 else "white", edgecolor=figures.INK))
    xbar, ybar = (_tools.number(value, units) for value in tool.centroid)
    x_min, y_min = _tools.number(tool._solution["x_left"], units), _tools.number(tool._solution["y_bottom"], units)
    wide, high = _tools.number(tool.width, units), _tools.number(tool.height, units)
    margin = 0.18*max(wide, high)
    chain = {"color": figures.INK2, "lw": figures.LW["thin"], "ls": (0, (9, 3, 2, 3)), "zorder": 5}
    ax.plot([x_min - margin, x_min + wide + margin], [ybar, ybar], **chain)
    ax.plot([xbar, xbar], [y_min - margin, y_min + high + margin], **chain)
    angle = _tools.number(tool.theta_p, "deg")
    distinct = _tools.number(tool.I_1, "m^4") - _tools.number(tool.I_2, "m^4") > 1e-9*_tools.number(tool.I_1, "m^4")
    if distinct and abs(angle) > 0.5 and abs(abs(angle) - 90) > 0.5:
        reach = 0.62*max(wide, high)
        for turn, name in ((angle, "1"), (angle + 90, "2")):
            e = (math.cos(math.radians(turn)), math.sin(math.radians(turn)))
            ax.plot([xbar - reach*e[0], xbar + reach*e[0]], [ybar - reach*e[1], ybar + reach*e[1]], color=figures.INK2,
                    lw=figures.LW["thin"], ls=(0, (4, 3)), zorder=5)
            ax.text(xbar + 1.1*reach*e[0], ybar + 1.1*reach*e[1], name, fontsize=figures.FONT["small"], color=figures.INK,
                    ha="center", va="center")
    ax.plot([xbar], [ybar], marker="o", ms=4, color=figures.INK, ls="none", zorder=6)
    ax.annotate("C", (xbar, ybar), xytext=(6, 6), textcoords="offset points", fontsize=figures.FONT["small"],
                color=figures.INK, zorder=7)
    beside = x_min + wide + 0.55*margin                  # the distances to the top and bottom fibers, beside the section
    for lower, upper, value in ((ybar, y_min + high, tool.c_top), (y_min, ybar, tool.c_bottom)):
        ax.annotate("", xy=(beside, upper), xytext=(beside, lower),
                    arrowprops={"arrowstyle": "<|-|>", "color": figures.INK2, "lw": figures.LW["thin"], "shrinkA": 0, "shrinkB": 0})
        ax.text(beside + 0.2*margin, (lower + upper)/2, figures.qty(_rounded(value)), fontsize=figures.FONT["small"],
                color=figures.INK, va="center", zorder=7)
    ax.set_xlim(x_min - 1.6*margin, x_min + wide + 3.4*margin)
    ax.set_ylim(y_min - 1.6*margin, y_min + high + 1.6*margin)
    ax.set_aspect("equal", adjustable="box")
    unit = figures.unit_text(Quantity(1, units).units)
    ax.set_xlabel(f"$x$ ({unit})")
    ax.set_ylabel(f"$y$ ({unit})")
    return ax
