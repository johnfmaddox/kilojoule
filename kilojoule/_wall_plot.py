"""The pictures of :mod:`kilojoule.wall`: the law of the wall, with its
layers and the distances of interest on it, and the velocity across a
pipe in turbulent flow
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _tools, styles
from ._compressible_plot import _half
from ._flow_plot import _axes


def law(wall: Any, y: Any = None, ax: Any = None) -> Any:
    """The law of the wall, u⁺ against y⁺ on a logarithmic axis

    :param wall: the :class:`kilojoule.wall.Wall`
    :param y: distances from the wall to mark, a quantity or an array
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from . import figures
    from .references import _sources
    from .wall import B, KAPPA, LOG_LAYER, SUBLAYER, _spalding_y

    ax = _axes(ax, 5.6, 4.0, grid=True)
    line = figures.INK if styles.no_color else figures.SERIES[0]
    other = figures.INK2
    marks = [] if y is None else np.atleast_1d(np.asarray(_tools.with_units(y, "m", "the distance").to("m").magnitude, dtype=float))
    length = _tools.number(wall.viscous_length, "m")
    far = max([1000.0, *(3*mark/length for mark in marks)])
    u_plus = np.linspace(0, math.log(far)/KAPPA + B + 1, 600)
    y_plus = _spalding_y(u_plus)
    keep = (y_plus >= 0.5) & (y_plus <= far)
    ax.semilogx(y_plus[keep], u_plus[keep], color=line, lw=figures.LW["data"], zorder=4)
    near = np.geomspace(0.5, 12, 40)
    ax.semilogx(near, near, color=other, lw=figures.LW["thin"], ls=(0, (5, 3)), zorder=3)
    away = np.geomspace(6, far, 40)
    ax.semilogx(away, np.log(away)/KAPPA + B, color=other, lw=figures.LW["thin"], ls=(0, (5, 3)), zorder=3)
    ax.annotate("$u^+ = y^+$", (2.0, 2.0), xytext=(8, -4), textcoords="offset points", ha="left", va="top",
                fontsize=figures.FONT["small"], color=other)
    ax.annotate(r"$u^+ = \ln y^+/\kappa + B$", (8, math.log(8)/KAPPA + B), xytext=(-6, 8), textcoords="offset points",
                ha="right", va="bottom", fontsize=figures.FONT["small"], color=other)
    top = math.log(far)/KAPPA + B + 2
    for edge in (SUBLAYER, LOG_LAYER):
        ax.axvline(edge, color=other, lw=figures.LW["thin"], ls=(0, (1, 2)), zorder=2)
    for place, name in ((1.6, "viscous\nsublayer"), (12.2, "buffer\nlayer"), (math.sqrt(LOG_LAYER*far), "logarithmic layer")):
        ax.text(place, 0.96*top, name, ha="center", va="top", fontsize=figures.FONT["small"], color=other)
    for mark in marks:
        at = mark/length
        value = wall.u(_tools.quantity(mark, "m", "the distance"))
        speed = _tools.number(value, "m/s")
        height = speed/_tools.number(wall.u_tau, "m/s")
        ax.errorbar([at], [height], yerr=(_half(value)/_tools.number(wall.u_tau, "m/s")) or None, marker="o", ms=5,
                    color=figures.INK, ecolor="gray", capsize=2.5, ls="none", zorder=6)
        ax.annotate(f"{mark*1000:.3g} mm: {speed:.3g} m/s", (at, height), xytext=(7, -9), textcoords="offset points",
                    fontsize=figures.FONT["small"], color=figures.INK, va="top")
    ax.set_xlim(0.5, far)
    ax.set_ylim(0, top)
    ax.set_xlabel("Distance from the Wall in Wall Units, $y^+$")
    ax.set_ylabel("Velocity in Wall Units, $u^+$")
    scale = length*1000
    above = ax.secondary_xaxis("top", functions=(lambda value: value*scale, lambda value: value/scale))
    above.set_xlabel("Distance from the Wall (mm)", fontsize=figures.FONT["small"])
    above.tick_params(labelsize=figures.FONT["small"], width=figures.LW["thin"], length=3)
    _sources.record_software("Matplotlib", "plots")
    return ax


def pipe(profile: Any, ax: Any = None) -> Any:
    """The velocity across a pipe in turbulent flow, by the law of the
    wall and by the power law, beside a laminar flow's parabola

    :param profile: the :class:`kilojoule.wall.PipeProfile`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from . import figures
    from .references import _sources
    from .units import Quantity

    ax = _axes(ax, 4.8, 3.8, grid=True)
    line = figures.INK if styles.no_color else figures.SERIES[0]
    second = figures.INK2 if styles.no_color else figures.SERIES[1]
    other = figures.INK2
    R = _tools.number(profile.D, "mm")/2
    radius = np.linspace(-R, R, 401)
    inside = Quantity(np.abs(radius), "mm")
    mean = _tools.number(profile.V, "m/s")
    ax.plot(2*mean*(1 - (radius/R)**2), radius, color=other, lw=figures.LW["thin"], ls=(0, (5, 3)), zorder=2)
    ax.plot(np.asarray(profile.u(inside).magnitude, dtype=float), radius, color=line, lw=figures.LW["data"], zorder=4)
    ax.plot(np.asarray(profile.u(inside, law="power").magnitude, dtype=float), radius, color=second, lw=figures.LW["data"],
            ls=(0, (4, 2)), zorder=3)
    ax.axvline(mean, color=other, lw=figures.LW["thin"], ls=(0, (1, 2)), zorder=2)
    ax.annotate("mean", (mean, -R), xytext=(3, 3), textcoords="offset points", fontsize=figures.FONT["small"], color=other)
    ax.annotate("laminar flow's\nparabola", (2*mean*(1 - 0.5**2), 0.5*R), xytext=(6, 2), textcoords="offset points",
                fontsize=figures.FONT["small"], color=other, va="bottom")
    peak = _tools.number(profile.U_max, "m/s")
    ax.annotate("law of the wall", (0.5*peak, 0.12*R), fontsize=figures.FONT["small"], color=line, ha="center")
    ax.annotate(f"power law, n = {_tools.number(profile.n, ''):.3g}", (0.5*peak, -0.14*R), fontsize=figures.FONT["small"],
                color=second, ha="center", va="top")
    for wall in (R, -R):
        ax.axhline(wall, color=figures.INK, lw=figures.LW["outline"], zorder=5)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Distance from the Axis (mm)")
    ax.set_xlim(0, 2.1*mean)
    ax.set_ylim(-1.04*R, 1.04*R)
    ax.set_title(f"Reynolds number {_tools.number(profile.Re, ''):.3g}", fontsize=figures.FONT["small"], loc="left")
    _sources.record_software("Matplotlib", "plots")
    return ax
