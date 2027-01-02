"""The pictures of :mod:`kilojoule.pipes`'s tools: a system's curve with
a pump's and the point where they meet, the energy and hydraulic grade
lines along a line of pipes, a network with the flow in each pipe, and a
bend with the force the flow puts on it

A value with an uncertainty is drawn with it: the operating point has
error bars.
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
    """The curves' colors: the figure style's first three, or ink alone
    where color is off"""
    from . import figures

    if styles.no_color:
        return figures.INK, figures.INK, figures.INK2
    return figures.SERIES[0], figures.SERIES[1], figures.SERIES[2]


def _point(value, units):
    return _tools.number(value, units)


def system_curves(system: Any, ax: Any = None) -> Any:
    """A system's curve, with its pump's and the operating point

    :param system: the solved :class:`kilojoule.pipes.System`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from . import figures
    from .references import _sources
    from .units import Quantity

    ax = _axes(ax, 5.2, 3.8, grid=True)
    pump_color, system_color, _ = _colors()
    Q_op, h_op = _point(system.Q, "L/s"), _point(system.head, "m")
    pump = system.pump
    top = 1.45*Q_op
    curves = pump._curves() if pump is not None else None
    if curves is not None:
        # as far as the pump gives a head, and no farther than twice the operating flow
        flows = np.linspace(0, 2.0*Q_op, 400)
        heads = curves[0](flows/1000)
        last = flows[heads >= 0][-1]
        top = min(max(top, 1.05*last), 2.0*Q_op)
    flows = np.linspace(0, top, 80)
    needed = np.asarray(system.curve(Quantity(flows, "L/s")).magnitude, dtype=float)
    ax.plot(flows, needed, color=system_color, lw=figures.LW["data"], ls="--")
    ax.annotate("system", (flows[-1], needed[-1]), xytext=(-4, -4), textcoords="offset points", ha="right", va="top",
                fontsize=figures.FONT["small"], color=system_color)
    if curves is not None:
        heads = curves[0](flows/1000)
        keep = heads >= 0
        ax.plot(flows[keep], heads[keep], color=pump_color, lw=figures.LW["data"])
        ax.annotate(pump.name or "pump", (flows[keep][len(flows[keep])//6], heads[keep][len(flows[keep])//6]), xytext=(4, 5),
                    textcoords="offset points", ha="left", va="bottom", fontsize=figures.FONT["small"], color=pump_color)
        if "Q" in pump._given:
            # the points the pump's curve was fitted through
            sq, sh = pump._sq, pump._sh
            ax.plot(pump._given["Q"].to("L/s").magnitude*sq, pump._given["H"].to("m").magnitude*sh, marker="s", ms=3.5,
                    ls="none", color=pump_color, mfc="white", zorder=4)
    static = _point(system._solution["static"], "m")
    if static:
        ax.axhline(static, color=figures.INK2, lw=figures.LW["thin"], ls=":")
        ax.annotate("static head", (0, static), xytext=(4, -3), textcoords="offset points", ha="left", va="top",
                    fontsize=figures.FONT["small"], color=figures.INK2)
    ax.errorbar([Q_op], [h_op], xerr=_half(system.Q) or None, yerr=_half(system.head) or None, marker="o", ms=5.5,
                color=figures.INK, ecolor="gray", capsize=2.5, ls="none", zorder=6)
    said = ("operating point\n" if pump is not None else "") + f"{Q_op:.4g} L/s, {h_op:.4g} m"
    if system._has("efficiency"):
        said += f"\nefficiency {100*_point(system.efficiency, ''):.3g} %"
    ax.annotate(said, (Q_op, h_op), xytext=(9, 9), textcoords="offset points", fontsize=figures.FONT["small"],
                color=figures.INK, va="bottom")
    ax.set_xlabel("Flow Rate (L/s)")
    ax.set_ylabel("Head (m)")
    ax.set_xlim(0, top)
    ax.set_ylim(0, None)
    _sources.record_software("Matplotlib", "plots")
    return ax


def grade_lines(system: Any, ax: Any = None) -> Any:
    """The energy and hydraulic grade lines along a solved system,
    against the distance along its pipes

    Heads are above the surface the liquid is taken from, with the
    pressure there counted. A pipe's friction takes its head steadily
    along it, and its fittings' loss is drawn as one step at its end.
    Pipes in parallel are drawn by their first branch.

    :param system: the solved :class:`kilojoule.pipes.System`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from . import figures
    from .pipes import Pipe
    from .references import _sources

    ax = _axes(ax, 5.6, 3.8, grid=True)
    pump_color, energy_color, _ = _colors()
    solution = system._solution
    index_of = {id(pipe): index for index, (pipe, _, _) in enumerate(system._pipes)}
    rise = _point(system.head, "m")
    x, level = 0.0, 0.0
    egl, hgl = [(0.0, 0.0)], []
    pump_at = None

    def along(pipe):
        nonlocal x, level
        index = index_of[id(pipe)]
        length, diameter, _, fittings = pipe._numbers()
        velocity = float(solution["V"].magnitude[index])
        lost = float(solution["h_pipes"].magnitude[index])
        velocity_head = velocity**2/(2*G)
        in_fittings = fittings*velocity_head
        friction = lost - in_fittings
        hgl.append((x, level - velocity_head))
        x += length
        level -= friction
        egl.append((x, level))
        hgl.append((x, level - velocity_head))
        if in_fittings:
            level -= in_fittings
            egl.append((x, level))
        hgl.append((x, np.nan))

    for place, element in enumerate(system.elements):
        if place == system.pump_after:
            pump_at = (x, level)
            level += rise
            egl.append((x, level))
        for pipe in ([element] if isinstance(element, Pipe) else element.branches[0]):
            along(pipe)
    if system.pump_after == len(system.elements):
        pump_at = (x, level)
        level += rise
        egl.append((x, level))
    xs, ys = zip(*egl)
    ax.plot(xs, ys, color=energy_color, lw=figures.LW["data"], label="energy grade line")
    xs_h, ys_h = zip(*hgl)
    ax.plot(xs_h, ys_h, color=pump_color, lw=figures.LW["data"], ls="--", label="hydraulic grade line")
    ax.plot([0, x], [0, level], marker="v", ms=6, ls="none", color=figures.INK, mfc="white", zorder=5)
    ax.annotate("source", (0, 0), xytext=(2, -9), textcoords="offset points", va="top", fontsize=figures.FONT["small"],
                color=figures.INK2)
    ax.annotate("delivery", (x, level), xytext=(-6, -5), textcoords="offset points", va="top", ha="right",
                fontsize=figures.FONT["small"], color=figures.INK2)
    if pump_at is not None and rise:
        name = "pump" if system.pump is not None else "head supplied"
        ax.annotate(f"{name}\n+{rise:.4g} m", (pump_at[0], pump_at[1] + rise/2), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=figures.FONT["small"], color=figures.INK)
    ax.set_xlabel("Distance Along the Pipes (m)")
    ax.set_ylabel("Head Above the Source (m)")
    ax.margins(x=0.04, y=0.12)
    ax.legend(frameon=False, fontsize="small", loc="best")
    _sources.record_software("Matplotlib", "plots")
    return ax


def _places(net) -> dict:
    """Where each place of a network is drawn: where it was put, or
    around a circle in the order the places were added"""
    names = list(net._nodes)
    given = {name: node["at"] for name, node in net._nodes.items() if node["at"] is not None}
    if len(given) == len(names):
        return {name: (float(at[0]), float(at[1])) for name, at in given.items()}
    count = len(names)
    return {name: (math.cos(math.pi - 2*math.pi*k/count), math.sin(math.pi - 2*math.pi*k/count))
            for k, name in enumerate(names)}


def network(net: Any, ax: Any = None) -> Any:
    """A network's pipes and places, with an arrow on each pipe the way
    its flow goes and the flow rate beside it

    :param net: the solved :class:`kilojoule.pipes.Network`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    import matplotlib.pyplot as plt

    from . import figures
    from .references import _sources

    flows, heads = net.flows, net.heads
    where = _places(net)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.8, 4.4))
    ax.set_aspect("equal")
    ax.axis("off")
    xs, ys = zip(*where.values())
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
    middle = (sum(xs)/len(xs), sum(ys)/len(ys))
    flow_color = figures.INK if styles.no_color else figures.ROLE["flow"]
    widest = max(_tools.number(link[3].D, "m") for link in net._links)
    reach_x, reach_y = [min(xs), max(xs)], [min(ys), max(ys)]
    for name, start, end, pipe in net._links:
        (x0, y0), (x1, y1) = where[start], where[end]
        ax.plot([x0, x1], [y0, y1], color=figures.INK, lw=1.2 + 2.2*_tools.number(pipe.D, "m")/widest, zorder=2,
                solid_capstyle="round")
        flow = _tools.number(flows[name], "L/s")
        if flow < 0:
            (x0, y0), (x1, y1) = (x1, y1), (x0, y0)
        length = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0)/length, (y1 - y0)/length
        # beside the pipe, on its side away from the middle of the network
        nx, ny = -uy, ux
        xm, ym = (x0 + x1)/2, (y0 + y1)/2
        if (xm - middle[0])*nx + (ym - middle[1])*ny < 0:
            nx, ny = -nx, -ny
        reach = min(0.09*span, 0.3*length)
        xa, ya = xm + 0.05*span*nx, ym + 0.05*span*ny
        ax.annotate("", (xa + reach*ux, ya + reach*uy), (xa - reach*ux, ya - reach*uy), annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=flow_color, lw=figures.LW["flow"], shrinkA=0, shrinkB=0), zorder=4)
        half = _half(flows[name])
        said = f"{abs(flow):.3g}" + (f" ± {half:.2g}" if half else "") + " L/s"
        xt, yt = xm + 0.11*span*nx, ym + 0.11*span*ny
        ax.text(xt, yt, said, ha="left" if nx > 0.3 else "right" if nx < -0.3 else "center",
                va="bottom" if ny > 0.3 else "top" if ny < -0.3 else "center", fontsize=figures.FONT["small"],
                color=flow_color, zorder=5)
        reach_x += [xt - 0.3*span*(nx < -0.3), xt + 0.3*span*(nx > 0.3)]
        reach_y += [yt]
    for name, (x, y) in where.items():
        reservoir = "head" in net._nodes[name]
        ax.plot([x], [y], marker="s" if reservoir else "o", ms=11 if reservoir else 9, color=figures.INK,
                mfc=figures.FLUID["water"] if reservoir and not styles.no_color else "white", zorder=6)
        label = f"{name}: {_tools.number(heads[name], 'm'):.4g} m"
        demand = net._nodes[name].get("demand")
        if demand is not None and _tools.number(demand, "L/s"):
            label += f"\n{_tools.number(demand, 'L/s'):.3g} L/s out"
        # away from the middle of the network, above or below the place
        up = y >= middle[1]
        ax.annotate(label, (x, y), xytext=(0, 10 if up else -10), textcoords="offset points", ha="center",
                    va="bottom" if up else "top", fontsize=figures.FONT["small"], color=figures.INK, zorder=7,
                    annotation_clip=False)
        reach_y += [y + (0.16 if up else -0.16)*span]
    ax.set_xlim(min(reach_x) - 0.08*span, max(reach_x) + 0.08*span)
    ax.set_ylim(min(reach_y) - 0.06*span, max(reach_y) + 0.06*span)
    ax.set_title("Flow in each pipe, and the head at each place", fontsize=figures.FONT["small"], loc="left")
    _sources.record_software("Matplotlib", "plots")
    return ax


def bend(tool: Any, ax: Any = None) -> Any:
    """A bend with the flow through it and the force of the fluid on it

    :param tool: the :class:`kilojoule.pipes.Bend`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    import matplotlib.pyplot as plt

    from . import figures
    from .references import _sources

    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.set_aspect("equal")
    ax.axis("off")
    flow_color = figures.INK if styles.no_color else figures.ROLE["flow"]
    theta = _tools.number(tool._given["theta"], "rad")
    D_1, D_2 = (_tools.number(tool._given[name], "m") for name in ("D_1", "D_2"))
    # drawn to a fixed size: the wider end 1 wide, the other in proportion
    wide = max(D_1, D_2)
    w_1, w_2 = 0.9*D_1/wide, 0.9*D_2/wide
    reach, radius = 1.5, 1.3
    way_out = np.array([math.cos(theta), math.sin(theta)])
    side = np.array([-math.sin(theta), math.cos(theta)])
    # the centerline: in along x to the origin, around an arc, and out along the turned direction
    if abs(theta) > 1e-6:
        center = np.array([0.0, math.copysign(radius, theta)])
        start = -math.pi/2 if theta > 0 else math.pi/2
        angles = start + np.linspace(0, theta, 40)
        arc = center + radius*np.column_stack([np.cos(angles), np.sin(angles)])
    else:
        arc = np.column_stack([np.linspace(0, radius, 40), np.zeros(40)])
    end = arc[-1]
    middle = np.vstack([[-reach, 0.0], arc, end + reach*way_out])
    tangent = np.gradient(middle, axis=0)
    tangent /= np.hypot(tangent[:, 0], tangent[:, 1])[:, None]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    along = np.linspace(0, 1, len(middle))
    half = (w_1 + (w_2 - w_1)*np.clip((along - along[1])/(along[-2] - along[1]), 0, 1))/2
    upper, lower = middle + half[:, None]*normal, middle - half[:, None]*normal
    outline = np.vstack([upper, lower[::-1]])
    ax.fill(outline[:, 0], outline[:, 1], color=figures.FLUID["neutral"], lw=0, zorder=1)
    for wall in (upper, lower):
        ax.plot(wall[:, 0], wall[:, 1], color=figures.INK, lw=figures.LW["outline"], zorder=3)
    arrow = dict(arrowstyle="-|>", color=flow_color, lw=figures.LW["flow"], shrinkA=0, shrinkB=0)
    ax.annotate("", (-reach + 0.9, 0), (-reach + 0.15, 0), arrowprops=arrow, zorder=4)
    tip = end + (reach - 0.15)*way_out
    ax.annotate("", tuple(tip), tuple(tip - 0.75*way_out), arrowprops=arrow, zorder=4)
    ax.annotate(f"in: {_tools.said(tool.V_in)}\n{_tools.said(tool._given['p_1'], 'kPa')}", (-reach, -w_1/2), xytext=(0, -6),
                textcoords="offset points", ha="left", va="top", fontsize=figures.FONT["small"], color=figures.INK2)
    label_at = end + reach*way_out + (w_2/2 + 0.12)*(side if side[1] >= 0 else -side)
    ax.annotate(f"out: {_tools.said(tool.V_out)}\n{_tools.said(tool.p_out)}", tuple(label_at), ha="center", va="bottom",
                fontsize=figures.FONT["small"], color=figures.INK2)
    # the force of the fluid on the bend, from the middle of the turn
    F_x, F_y = _tools.number(tool.F_x, "kN"), _tools.number(tool.F_y, "kN")
    size = math.hypot(F_x, F_y)
    origin = arc[len(arc)//2]
    if size > 0:
        head = origin + 1.25*np.array([F_x, F_y])/size
        ax.annotate("", tuple(head), tuple(origin), arrowprops=dict(arrowstyle="-|>", color=figures.INK, lw=1.8, shrinkA=0,
                                                                   shrinkB=0), zorder=6)
        uncertain = _half(tool.force)
        said = f"{size:.4g}" + (f" ± {uncertain:.2g}" if uncertain else "") + " kN"
        ax.annotate(f"force on the bend\n{said}", tuple(head), xytext=(6*np.sign(F_x or 1), 6*np.sign(F_y or -1)),
                    textcoords="offset points", ha="left" if F_x >= 0 else "right", va="bottom" if F_y > 0 else "top",
                    fontsize=figures.FONT["small"], color=figures.INK, zorder=7)
        points = np.vstack([outline, head])
    else:
        points = outline
    ax.plot([origin[0]], [origin[1]], marker="o", ms=3.5, color=figures.INK, zorder=6)
    low, high = points.min(axis=0), points.max(axis=0)
    ax.set_xlim(low[0] - 0.9, high[0] + 0.9)
    ax.set_ylim(low[1] - 0.7, high[1] + 0.7)
    _sources.record_software("Matplotlib", "plots")
    return ax
