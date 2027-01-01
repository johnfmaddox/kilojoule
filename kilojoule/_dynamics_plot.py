"""The pictures of :mod:`kilojoule.dynamics`'s tools: a projectile's path
with its peak, its range and its velocity along the way, the
position, velocity and acceleration of a motion along a line against
time, and a curved path with its velocity and acceleration drawn on it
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


def motion(tool: Any, until: Any, axes: Any = None) -> Any:
    """The position, the velocity and the acceleration of a motion along
    a line against time, one above another

    :param tool: the :class:`kilojoule.dynamics.Motion`
    :param until: the time to draw to, from the motion's start
    :param axes: three Matplotlib axes, top to bottom (default: a new
        figure)
    :returns: the three axes
    """
    import matplotlib.pyplot as plt

    from . import dynamics, figures
    from .units import Quantity

    units = tool.t_0.units
    start, end = _tools.number(tool.t_0), _tools.number(until, f"{units:~}")
    if not end > start:
        raise ValueError("until= is a time after the motion's start")
    if axes is None:
        _, axes = plt.subplots(3, 1, figsize=(5.6, 5.2), sharex=True)
        for ax in axes:
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(figures.LW["thin"])
                ax.spines[side].set_color(figures.INK2)
            ax.tick_params(width=figures.LW["thin"], length=3, labelsize=figures.FONT["small"])
    times = np.linspace(start, end, 300)
    if tool.of == "graph":  # its corners, and each step drawn upright
        corners = tool._pieces.starts[(tool._pieces.starts > start) & (tool._pieces.starts < end)]
        times = np.unique(np.concatenate([times, corners, corners - 1e-9*(end - start)]))
    at = Quantity(times, units)
    stops = [_tools.number(t) for t in tool.stops(until=until)]
    plain = styles.no_color
    rows = (("position", tool.s, figures.SERIES[0], "-"), ("velocity", tool.v, figures.ROLE["velocity"], "--"),
            ("acceleration", tool.a, figures.ROLE["acceleration"], ":"))
    for ax, (word, expression, color, dashes) in zip(axes, rows):
        values = dynamics._at(expression, tool.time, tool._name, at)
        numbers = np.asarray(values.magnitude, dtype=float)*np.ones_like(times)
        ax.plot(times, numbers, color=figures.INK if plain else color, lw=figures.LW["data"],
                ls=dashes if plain else "-", zorder=3)
        ax.axhline(0.0, color=figures.RULE, lw=figures.LW["thin"], zorder=1)
        for stop in stops:
            ax.axvline(stop, color=figures.INK2, lw=figures.LW["thin"], ls=(0, (1, 2)), zorder=2)
        ax.set_ylabel(f"{word}, {values.units:~P}", fontsize=figures.FONT["small"])
    axes[-1].set_xlabel(f"time, {units:~P}", fontsize=figures.FONT["small"])
    axes[0].set_xlim(start, end)
    axes[0].figure.align_ylabels(list(axes))
    return axes


def path(tool: Any, start: Any, until: Any, ax: Any = None, at: Any = None) -> Any:
    """A curved path in its plane, with the velocity (one arrowhead) and
    the acceleration (two) at some instants

    :param tool: the :class:`kilojoule.dynamics.Path`
    :param start: the time to draw from
    :param until: the time to draw to
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :param at: the times to draw the vectors at (default: three, evenly
        spaced); an empty list for none
    :returns: the axes
    """
    from . import dynamics, figures
    from .units import Quantity

    units = tool._units
    first, last = _tools.number(start, f"{units:~}"), _tools.number(until, f"{units:~}")
    if not last > first:
        raise ValueError("until= is a time after the start")
    ax = _axes(ax, 5.0, 4.2)
    times = np.linspace(first, last, 400)

    def numbers(expression, when):
        values = dynamics._at(expression, tool.time, tool._name, Quantity(when, units))
        return np.asarray(values.to_base_units().magnitude, dtype=float)*np.ones_like(when), values

    (x, x_values), (y, _) = numbers(tool._x[0], times), numbers(tool._x[1], times)
    color = figures.INK if styles.no_color else figures.SERIES[0]
    ax.plot(x, y, color=color, lw=figures.LW["data"], zorder=3)
    ax.plot([x[0]], [y[0]], "o", color=figures.INK, ms=4, zorder=4)
    span = max(float(np.ptp(x)), float(np.ptp(y)), 1e-9)
    if at is None:
        marks = np.linspace(first, last, 5)[1:-1]
    else:
        marks = np.array([_tools.number(tool._time(t), f"{units:~}") for t in at], dtype=float)
    if len(marks):
        here = [numbers(c, marks)[0] for c in tool._x[:2]]
        v = [numbers(c, marks)[0] for c in tool._v[:2]]
        a = [numbers(c, marks)[0] for c in tool._a[:2]]
        for vectors, role in ((v, "velocity"), (a, "acceleration")):
            largest = float(np.max(np.hypot(*vectors)))
            if largest == 0:
                continue
            scale = 0.22*span/largest
            for i in range(len(marks)):
                _arrow(ax, (here[0][i], here[1][i]), (scale*vectors[0][i], scale*vectors[1][i]), role)
        ax.plot(here[0], here[1], "o", color=figures.INK, ms=3.5, zorder=6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.18)
    length = f"{x_values.to_base_units().units:~P}"
    ax.set_xlabel(f"x, {length}", fontsize=figures.FONT["small"])
    ax.set_ylabel(f"y, {length}", fontsize=figures.FONT["small"])
    return ax


def curve(tool: Any, x_1: Any, x_2: Any, points: list, ax: Any = None) -> Any:
    """A curve y(x), with the velocity (one arrowhead) and the
    acceleration (two) of a particle at places on it

    :param tool: the :class:`kilojoule.dynamics.Curve`
    :param x_1: the x to draw from
    :param x_2: the x to draw to
    :param points: the places, each a
        :class:`kilojoule.dynamics.CurvePoint`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the axes
    """
    from . import dynamics, figures
    from .units import Quantity

    units = tool._units
    first, last = _tools.number(x_1, f"{units:~}"), _tools.number(x_2, f"{units:~}")
    if not last > first:
        raise ValueError("x_2 is greater than x_1")
    ax = _axes(ax, 5.6, 3.4)
    x = np.linspace(first, last, 400)
    y = np.asarray(dynamics._at(tool.y, tool.x, tool._name, Quantity(x, units)).magnitude, dtype=float)*np.ones_like(x)
    ax.plot(x, y, color=figures.INK if styles.no_color else figures.SERIES[0], lw=figures.LW["data"], zorder=3)
    span = max(float(np.ptp(x)), float(np.ptp(y)))
    for name, kind, role in (("v", "m/s", "velocity"), ("a", "m/s^2", "acceleration")):
        vectors = [np.asarray(getattr(point, name).to(kind).magnitude, dtype=float) for point in points]
        largest = max((float(np.hypot(*vector)) for vector in vectors), default=0.0)
        for point, vector in zip(points, vectors):
            place = _tools.number(point.x, f"{units:~}"), _tools.number(point.y, f"{units:~}")
            if largest:
                _arrow(ax, place, tuple(0.22*span/largest*vector), role)
            ax.plot(*place, "o", color=figures.INK, ms=3.5, zorder=6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.12)
    ax.set_xlabel(f"x, {units:~P}", fontsize=figures.FONT["small"])
    ax.set_ylabel(f"y, {units:~P}", fontsize=figures.FONT["small"])
    return ax
