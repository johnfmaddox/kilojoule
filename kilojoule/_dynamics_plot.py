"""The pictures of :mod:`kilojoule.dynamics`'s tools: a projectile's path
with its peak, its range and its velocity along the way
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _tools, styles


def _axes(ax, width=5.6, height=3.4):
    """Axes in the figure style's lines and colors"""
    import matplotlib.pyplot as plt

    from . import figures

    if ax is not None:
        return ax
    _, ax = plt.subplots(figsize=(width, height))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(figures.LW["thin"])
        ax.spines[side].set_color(figures.INK2)
    ax.tick_params(width=figures.LW["thin"], length=3, labelsize=figures.FONT["small"])
    return ax


def _arrow(ax, start, step, role):
    """A velocity or an acceleration from `start`, drawn in the axes'
    own units with the figure style's head for it"""
    from matplotlib.patches import FancyArrowPatch

    from . import figures

    color = figures.INK if styles.no_color else figures.ROLE[role]
    heads = figures.Heads(1 if role == "velocity" else 2, 0.16)
    arrow = FancyArrowPatch(start, (start[0] + step[0], start[1] + step[1]), arrowstyle=heads,
                            mutation_scale=72*figures.UNIT, color=color, lw=figures.LW["flow"], zorder=5,
                            shrinkA=0, shrinkB=0)
    ax.add_patch(arrow)
    return arrow


def projectile(tool: Any, ax: Any = None, vectors: bool = True) -> Any:
    """A projectile's path from its launch to the ground

    :param tool: the :class:`kilojoule.dynamics.Projectile`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :param vectors: whether to draw the velocity at the launch, the peak
        and the landing
    :returns: the axes
    """
    from . import figures

    solution = tool._solution
    v_x, v_y0, g, y_0, t_f, R, h, t_peak = (
        _tools.number(solution[name], units) for name, units in (
            ("v_x", "m/s"), ("v_y0", "m/s"), ("g", "m/s^2"), ("y_0", "m"), ("t_f", "s"), ("R", "m"), ("h", "m"),
            ("t_peak", "s")))
    ax = _axes(ax)
    t = np.linspace(0.0, t_f, 200)
    x, y = v_x*t, y_0 + v_y0*t - g*t**2/2
    color = figures.INK if styles.no_color else figures.SERIES[0]
    ax.plot(x, y, color=color, lw=figures.LW["data"], zorder=3)
    ax.axhline(0.0, color=figures.INK2, lw=figures.LW["thin"], zorder=1)
    marks = [(0.0, y_0), (R, 0.0)]
    note = {"fontsize": figures.FONT["small"], "color": figures.INK2, "textcoords": "offset points"}
    if t_peak > 0:
        marks.append((v_x*t_peak, h))
        ax.plot([v_x*t_peak, v_x*t_peak], [0.0, h], color=figures.INK2, lw=figures.LW["thin"], ls=(0, (1, 2)), zorder=2)
        ax.annotate(_tools.said(solution["h"]), (v_x*t_peak, h), xytext=(0, 7), ha="center", **note)
    ax.plot(*zip(*marks), "o", color=figures.INK, ms=4, zorder=4)
    ax.annotate(_tools.said(solution["R"]), (R, 0.0), xytext=(-6, -5), ha="right", va="top", **note)
    span = max(R, h, 1e-9)
    low, high, right = 0.0, h, R
    if vectors:
        fastest = max(float(np.hypot(v_x, v_y0)), float(np.hypot(v_x, v_y0 - g*t_f)), 1e-12)
        scale = 0.25*span/fastest
        for when in dict.fromkeys((0.0, t_peak, t_f)):
            here = (v_x*when, y_0 + v_y0*when - g*when**2/2)
            step = (scale*v_x, scale*(v_y0 - g*when))
            _arrow(ax, here, step, "velocity")
            low, high, right = min(low, here[1] + step[1]), max(high, here[1] + step[1]), max(right, here[0] + step[0])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.06*span, right + 0.06*span)
    ax.set_ylim(low - 0.1*span, high + 0.14*span)
    ax.set_xlabel("distance, m", fontsize=figures.FONT["small"])
    ax.set_ylabel("height, m", fontsize=figures.FONT["small"])
    return ax
