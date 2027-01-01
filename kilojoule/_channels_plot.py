"""The pictures of :mod:`kilojoule.channels`'s tools: the water surface
of a gradually varied flow over its bed, the specific energy against
depth with the depths of interest on it, and a cross-section with the
water in it

A value with an uncertainty is drawn with it: the end of a profile and
the depths marked on the energy curve have error bars.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _tools, styles
from ._compressible_plot import _half
from ._flow_plot import _axes

G = 9.80665


def _colors():
    """``(water's line, its fill, a second line)``: the figure style's,
    or ink alone where color is off"""
    from . import figures

    if styles.no_color:
        return figures.INK, "#ececec", figures.INK2
    return figures.SERIES[0], figures.FLUID["water"], figures.SERIES[1]


def profile(found: Any, ax: Any = None) -> Any:
    """A water surface over its bed, with the normal and critical depths

    :param found: the :class:`kilojoule.channels.Profile`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from . import figures
    from .references import _sources

    ax = _axes(ax, 6.0, 3.6)
    line, fill, _ = _colors()
    channel = found.channel
    slope = _tools.number(channel.slope, "")
    xs = np.asarray(found.x.to("m").magnitude, dtype=float)
    ys = np.asarray(found.y.to("m").magnitude, dtype=float)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    bed = -slope*xs
    ax.fill_between(xs, bed, bed + ys, color=fill, lw=0, zorder=1)
    ax.plot(xs, bed + ys, color=line, lw=figures.LW["data"], zorder=4)
    ax.plot(xs, bed, color=figures.INK, lw=figures.LW["outline"], zorder=3)
    levels = channel._found()
    span = xs[-1] - xs[0]
    for name, label, style in (("y_n", "normal depth", (0, (5, 3))), ("y_c", "critical depth", (0, (1, 2)))):
        level = _tools.number(levels[name], "m")
        if not math.isfinite(level):
            continue
        ax.plot(xs, bed + level, color=figures.INK2, lw=figures.LW["thin"], ls=style, zorder=3)
        ax.annotate(label, (xs[-1], bed[-1] + level), xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=figures.FONT["small"], color=figures.INK2, annotation_clip=False)
    # where the depth was given, and the end the profile runs to
    start = 0.0
    given = float(np.interp(start, xs, ys))
    ax.plot([start], [-slope*start + given], marker="o", ms=4.5, color=figures.INK, zorder=6)
    end = _tools.number(found.length, "m")
    half = _half(found.length)
    ax.errorbar([end], [-slope*end + _tools.number(found.y_end, "m")], xerr=half or None, marker="o", ms=4.5,
                mfc="white", color=figures.INK, ecolor="gray", capsize=2.5, ls="none", zorder=6)
    top = float(np.max(bed + ys))
    low = float(np.min(bed))
    ax.annotate("", (xs[0] + 0.62*span, top + 0.16*(top - low)), (xs[0] + 0.48*span, top + 0.16*(top - low)),
                arrowprops=dict(arrowstyle="-|>", color=line, lw=figures.LW["flow"]), annotation_clip=False)
    ax.set_title(f"{found.kind} profile: {_tools.said(abs(found.length))} {found.direction} from where the depth is "
                 f"{_tools.said(found.y_start)}", fontsize=figures.FONT["small"], loc="left")
    ax.set_xlabel("Distance Along the Channel (m)")
    ax.set_ylabel("Height (m)")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(low - 0.05*(top - low), top + 0.28*(top - low))
    _sources.record_software("Matplotlib", "plots")
    return ax


def specific_energy(channel: Any, depths: list, ax: Any = None, jump: bool = False) -> Any:
    """A channel's specific energy against depth, with depths marked

    :param channel: the :class:`kilojoule.channels.Channel`
    :param depths: the depths to mark on the curve
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :param jump: whether the two depths are a hydraulic jump's, whose
        head loss is drawn between them
    :returns: the Matplotlib axes
    """
    from . import figures
    from .channels import _flow
    from .references import _sources

    ax = _axes(ax, 4.6, 4.0, grid=True)
    line, _, second = _colors()
    Q, n, _, geometry, numbers = channel._numbers(channel._given())
    levels = channel._found()
    y_c = _tools.number(levels["y_c"], "m")
    y_n = _tools.number(levels["y_n"], "m")
    marks = [_tools.number(depth, "m") for depth in depths]
    interest = [y_c, *marks, *([y_n] if math.isfinite(y_n) else [])]
    top = min(1.6*max(interest), channel.section._deepest*0.999)
    low = min(0.45*min(interest), 0.6*y_c)
    ys = np.geomspace(low, top, 240)
    energy = np.array([_flow(y, Q, n, geometry, numbers)["E"] for y in ys])
    ax.plot(energy, ys, color=line, lw=figures.LW["data"], zorder=3)
    ax.plot([0, top], [0, top], color=figures.INK2, lw=figures.LW["thin"], ls=(0, (4, 3)), zorder=2)
    # above the line, where no flow can be, so the label is clear of the curve
    ax.annotate("$E = y$", (0.55*top, 0.55*top), xytext=(-6, 4), textcoords="offset points", ha="right", va="bottom",
                fontsize=figures.FONT["small"], color=figures.INK2)
    critical = _flow(y_c, Q, n, geometry, numbers)["E"]
    ax.plot([critical], [y_c], marker="s", ms=4.5, color=figures.INK2, zorder=5)
    ax.annotate("critical", (critical, y_c), xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                fontsize=figures.FONT["small"], color=figures.INK2)
    if math.isfinite(y_n) and not jump:
        normal = _flow(y_n, Q, n, geometry, numbers)["E"]
        ax.plot([normal], [y_n], marker="D", ms=4, color=second, zorder=5)
        ax.annotate("normal", (normal, y_n), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=figures.FONT["small"], color=second)
    found = []
    for number, (depth, value) in enumerate(zip(depths, marks), start=1):
        E = _flow(value, Q, n, geometry, numbers)["E"]
        found.append(E)
        ax.errorbar([E], [value], yerr=_half(depth) or None, marker="o", ms=5, color=figures.INK, ecolor="gray", capsize=2.5,
                    ls="none", zorder=6)
        ax.annotate(f"{number}", (E, value), xytext=(7, 5), textcoords="offset points", fontsize=figures.FONT["small"],
                    color=figures.INK)
    if jump and len(found) == 2:
        level = marks[1]
        ax.annotate("", (found[0], level), (found[1], level), arrowprops=dict(arrowstyle="<->", color=figures.INK2,
                                                                              lw=figures.LW["thin"], shrinkA=0, shrinkB=0))
        ax.plot([found[0], found[0]], [marks[0], level], color=figures.INK2, lw=figures.LW["thin"], ls=(0, (1, 2)))
        ax.annotate(f"head lost\n{found[0] - found[1]:.3g} m", ((found[0] + found[1])/2, level), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=figures.FONT["small"], color=figures.INK2)
    ax.set_xlabel("Specific Energy (m)")
    ax.set_ylabel("Depth (m)")
    ax.set_xlim(0, max(float(np.max(energy[ys >= 0.8*min(interest)])), top)*1.02)
    ax.set_ylim(0, top)
    _sources.record_software("Matplotlib", "plots")
    return ax


def _outline(section: Any, height: float) -> tuple[np.ndarray, np.ndarray]:
    """The wall of a section up to `height`, as points from its left
    bank to its right"""
    from .channels import Circle

    if isinstance(section, Circle):
        D = _tools.number(section.D, "m")
        half = math.acos(max(-1.0, min(1.0, 1 - 2*height/D)))
        angles = np.linspace(-math.pi/2 - half, -math.pi/2 + half, 161)
        return D/2*np.cos(angles), D/2 + D/2*np.sin(angles)
    numbers = section._numbers()
    b, z = numbers if len(numbers) == 2 else (0.0, numbers[0])
    return np.array([-b/2 - z*height, -b/2, b/2, b/2 + z*height]), np.array([height, 0.0, 0.0, height])


def section(channel: Any, y: Any = None, ax: Any = None) -> Any:
    """A channel's cross-section with the water in it

    :param channel: the :class:`kilojoule.channels.Channel`
    :param y: the depth to draw (default: the normal depth, or the
        critical depth of a channel without one)
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    import matplotlib.pyplot as plt

    from . import figures
    from .channels import Circle
    from .references import _sources

    if y is None:
        levels = channel._found()
        y = levels["y_n"] if math.isfinite(_tools.number(levels["y_n"], "m")) else levels["y_c"]
    depth = _tools.number(_tools.with_units(y, "m", "the depth"), "m")
    area, perimeter, top, _ = channel.section._at(y)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.set_aspect("equal")
    ax.axis("off")
    line, fill, _ = _colors()
    tall = _tools.number(channel.section.D, "m") if isinstance(channel.section, Circle) else 1.3*depth
    wall_x, wall_y = _outline(channel.section, tall)
    water_x, water_y = _outline(channel.section, depth)
    ax.fill(water_x, water_y, color=fill, lw=0, zorder=1)
    ax.plot([water_x[0], water_x[-1]], [depth, depth], color=line, lw=figures.LW["data"], zorder=3)
    if isinstance(channel.section, Circle):
        around = np.linspace(0, 2*math.pi, 241)
        ax.plot(tall/2*np.cos(around), tall/2 + tall/2*np.sin(around), color=figures.INK, lw=figures.LW["outline"], zorder=4)
    else:
        ax.plot(wall_x, wall_y, color=figures.INK, lw=figures.LW["outline"], zorder=4)
    width = max(wall_x) - min(wall_x)
    ax.annotate("", (water_x[0], depth + 0.08*tall), (water_x[-1], depth + 0.08*tall),
                arrowprops=dict(arrowstyle="<->", color=figures.INK2, lw=figures.LW["thin"], shrinkA=0, shrinkB=0))
    ax.text(0, depth + 0.11*tall, f"top width {top:.4g} m", ha="center", va="bottom", fontsize=figures.FONT["small"],
            color=figures.INK2)
    ax.annotate("", (0, 0), (0, depth), arrowprops=dict(arrowstyle="<->", color=figures.INK2, lw=figures.LW["thin"],
                                                       shrinkA=0, shrinkB=0))
    ax.text(0.02*width, depth/2, f"depth {depth:.4g} m", ha="left", va="center", fontsize=figures.FONT["small"],
            color=figures.INK)
    ax.set_title(f"Flow area {area:.4g} m², wetted perimeter {perimeter:.4g} m, hydraulic radius {area/perimeter:.4g} m",
                 fontsize=figures.FONT["small"], loc="left")
    ax.set_xlim(min(wall_x) - 0.06*width, max(wall_x) + 0.06*width)
    ax.set_ylim(-0.06*tall, max(tall, depth + 0.3*tall))
    _sources.record_software("Matplotlib", "plots")
    return ax
