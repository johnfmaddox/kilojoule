"""The picture of :mod:`kilojoule.rheology`'s pipe flow: the velocity
across the pipe, beside a Newtonian fluid's parabola at the same flow
rate
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _tools, styles
from ._flow_plot import _axes


def profile(flow: Any, ax: Any = None) -> Any:
    """The velocity across a pipe in laminar flow

    :param flow: the solved :class:`kilojoule.rheology.PipeFlow`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from . import figures
    from .references import _sources
    from .rheology import Bingham
    from .units import Quantity

    R = _tools.number(flow.D, "mm")/2
    radius = np.linspace(-R, R, 241)
    velocity = np.asarray(flow.velocity(Quantity(np.abs(radius), "mm")).magnitude, dtype=float)      # (raises if turbulent)
    ax = _axes(ax, 4.8, 3.8, grid=True)
    line = figures.INK if styles.no_color else figures.SERIES[0]
    other = figures.INK2
    mean = _tools.number(flow.V, "m/s")
    ax.plot(2*mean*(1 - (radius/R)**2), radius, color=other, lw=figures.LW["thin"], ls=(0, (5, 3)), zorder=3)
    ax.plot(velocity, radius, color=line, lw=figures.LW["data"], zorder=4)
    ax.fill_betweenx(radius, 0, velocity, color=figures.FLUID["neutral"] if styles.no_color else figures.FLUID["cold"], lw=0,
                     zorder=1)
    ax.axvline(mean, color=other, lw=figures.LW["thin"], ls=(0, (1, 2)), zorder=2)
    ax.annotate("mean", (mean, -R), xytext=(3, 3), textcoords="offset points", fontsize=figures.FONT["small"], color=other)
    ax.annotate("a Newtonian fluid's\nparabola", (2*mean*(1 - 0.55**2), 0.55*R), xytext=(6, 4), textcoords="offset points",
                fontsize=figures.FONT["small"], color=other, va="bottom")
    if isinstance(flow.fluid, Bingham):
        plug = _tools.number(flow.plug_radius, "mm")
        for edge in (plug, -plug):
            ax.axhline(edge, color=other, lw=figures.LW["thin"], ls=(0, (1, 2)), zorder=2)
        ax.annotate("plug", (0.45*velocity.max(), 0), ha="center", va="center", fontsize=figures.FONT["small"],
                    color=figures.INK)
    for wall in (R, -R):
        ax.axhline(wall, color=figures.INK, lw=figures.LW["outline"], zorder=5)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Distance from the Axis (mm)")
    ax.set_xlim(0, max(2*mean, float(velocity.max()))*1.08)
    ax.set_ylim(-1.04*R, 1.04*R)
    ax.set_title(f"{flow.fluid.model[0].upper()}{flow.fluid.model[1:]}: {_tools.said(flow.Q)}, "
                 f"{_tools.said(flow.pressure_drop)} over {_tools.said(flow.L)}", fontsize=figures.FONT["small"], loc="left")
    _sources.record_software("Matplotlib", "plots")
    return ax
