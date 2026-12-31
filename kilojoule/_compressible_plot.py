"""The pictures of :mod:`kilojoule.compressible`'s tools: a shock and a
fan drawn at their own angles with the values on each side, a nozzle
with the Mach number and the pressure along it, and a duct's states on
its Fanno or Rayleigh line

A value with an uncertainty is drawn with it: error bars on a duct's
states, and a band where a nozzle's shock may stand.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _error_bars, _tools, styles
from ._uncertainty import _core as _uncertainty
from .formulas import _compressible as _c
from .units import Quantity


def _rounded(value, digits=4):
    """A quantity with its number rounded to `digits` significant
    figures, for a label"""
    number = float(value.magnitude)
    if number == 0 or not math.isfinite(number):
        return Quantity(number, value.units)
    return Quantity(round(number, digits - 1 - int(math.floor(math.log10(abs(number))))), value.units)


def _half(value) -> float:
    """Half the width of a value's uncertainty interval, as a plot's
    error bars have it; 0 for an exact value"""
    spread = _uncertainty.spread_of(value)
    if spread is None:
        return 0.0
    return float(np.ravel(_error_bars._size(spread, ()))[0])


def _canvas(ax, width, height):
    from . import figures

    if ax is not None:
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        return ax
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(width*figures.UNIT, height*figures.UNIT))
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def _values(ax, x, y, tool, side, names, step=0.42):
    """The values of one side of a shock or a fan, one under another"""
    from . import figures

    symbols = {"Ma": r"\mathrm{Ma}", "p": "p", "T": "T", "V": "V"}
    for name in names:
        key = f"{name}_{side}"
        if not tool._has(key):
            continue
        figures.label(ax, (x, y), f"{symbols[name]}_{side}", value=_rounded(tool._solution[key]), size="small", ha="left")
        y -= step
    return y


def _shock_color():
    from . import figures

    return figures.INK if styles.no_color else figures.ROLE["heat"]


def normal_shock(tool: Any, ax: Any = None) -> Any:
    """A normal shock in a duct, with the values on each side

    :param tool: the solved :class:`kilojoule.compressible.NormalShock`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from matplotlib.patches import Rectangle

    from . import figures

    ax = _canvas(ax, 9.0, 3.6)
    ax.add_patch(Rectangle((0.4, 1.0), 8.2, 2.0, facecolor=figures.FLUID["neutral"], edgecolor="none", zorder=1))
    for y in (1.0, 3.0):
        ax.plot([0.4, 8.6], [y, y], color=figures.INK, lw=figures.LW["outline"], zorder=3)
    ax.plot([4.5, 4.5], [1.0, 3.0], color=_shock_color(), lw=2.2, zorder=4)
    figures.flow_arrow(ax, (3.0, 2.0), (4.2, 2.0))
    figures.flow_arrow(ax, (4.8, 2.0), (5.5, 2.0))
    _values(ax, 0.7, 2.7, tool, 1, ("Ma", "p", "T", "V"))
    _values(ax, 6.0, 2.7, tool, 2, ("Ma", "p", "T", "V"))
    figures.label(ax, (4.5, 0.55), text="normal shock", size="small")
    figures.label(ax, (4.5, 3.35), r"p_{02}/p_{01}", value=_rounded(tool.p_0_ratio), size="small")
    return ax


def oblique_shock(tool: Any, ax: Any = None) -> Any:
    """An oblique shock on its wedge, drawn at its own angles

    :param tool: the solved :class:`kilojoule.compressible.ObliqueShock`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from matplotlib.patches import Arc, Polygon

    from . import figures

    beta, theta = (_tools.number(value, "rad") for value in (tool.beta, tool.theta))
    width, height = 9.6, 5.9
    ax = _canvas(ax, width, height)
    tip = np.array([3.0, 0.7])
    reach = width - 0.4 - tip[0]
    top = 4.0                                             # the flow is drawn up to here, and the values above it
    steep = beta > math.pi/2 - 1e-6
    ax.add_patch(Polygon([tip, (tip[0] + reach, tip[1]), (tip[0] + reach, tip[1] + reach*math.tan(theta))], closed=True,
                         facecolor="#d9dcdf", edgecolor=figures.INK, lw=figures.LW["outline"], zorder=3))
    ax.plot([0.4, tip[0]], [tip[1], tip[1]], color=figures.INK, lw=figures.LW["outline"], zorder=3)
    far = 0.0 if steep else min((top - tip[1])/math.tan(beta), reach)
    end = tip + np.array([far, top - tip[1] if steep else far*math.tan(beta)])
    ax.plot([tip[0], end[0]], [tip[1], end[1]], color=_shock_color(), lw=2.2, zorder=4)
    for share in (0.3, 0.55, 0.8):
        y = tip[1] + share*(end[1] - tip[1])
        cross = tip[0] if steep else tip[0] + (y - tip[1])/math.tan(beta)
        ax.plot([0.4, cross], [y, y], color=figures.ROLE["flow"], lw=figures.LW["flow"], zorder=2)
        leave = min(1.6, tip[0] + reach - cross)
        figures.flow_arrow(ax, (cross, y), (cross + leave*math.cos(theta), y + leave*math.sin(theta)))
        figures.flow_arrow(ax, (0.9, y), (1.9, y))
    radius = 1.2
    ax.add_patch(Arc(tip, 2*radius, 2*radius, theta1=0, theta2=math.degrees(beta), color=figures.INK2,
                     lw=figures.LW["thin"], zorder=5))
    low = _values(ax, 0.5, height - 0.35, tool, 1, ("Ma", "p", "T"))
    figures.label(ax, (0.5, low), r"\beta", value=_rounded(tool.beta), size="small", ha="left")
    low = _values(ax, width - 3.0, height - 0.35, tool, 2, ("Ma", "p", "T"))
    figures.label(ax, (width - 3.0, low), r"\theta", value=_rounded(tool.theta), size="small", ha="left")
    figures.label(ax, (4.3, height - 0.35), r"p_2/p_1", value=_rounded(tool.p_ratio), size="small", ha="left")
    place = math.radians(math.degrees(beta)/2 + math.degrees(theta)/2)
    figures.label(ax, tuple(tip + (radius + 0.3)*np.array([math.cos(place), math.sin(place)])), r"\beta", size="small")
    figures.label(ax, (tip[0] + reach - 0.9, tip[1] + 0.3*reach*math.tan(theta) + 0.05), r"\theta", size="small")
    return ax


def oblique_chart(tool: Any, ax: Any = None) -> Any:
    """The deflection of the flow against the shock's angle at the tool's
    Mach number, with its shock marked

    :param tool: the solved :class:`kilojoule.compressible.ObliqueShock`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from . import figures

    if ax is None:
        from ._flow_plot import _axes

        ax = _axes(None, 4.8, 3.4, grid=True)
    g, M = _tools.number(tool.gamma, ""), _tools.number(tool.Ma_1, "")
    angles = np.linspace(_c.mach_angle(M), math.pi/2, 241)
    turns = np.array([math.degrees(_c.deflection(M, angle, g)) for angle in angles])
    at = _c.strongest_turn_angle(M, g)
    weak = angles <= at
    plain = styles.no_color
    ax.plot(np.degrees(angles[weak]), turns[weak], color=figures.INK if plain else figures.SERIES[0],
            lw=figures.LW["data"], label="weak shock")
    ax.plot(np.degrees(angles[~weak]), turns[~weak], color=figures.INK if plain else figures.SERIES[1],
            lw=figures.LW["data"], ls="--", label="strong shock")
    ax.plot([math.degrees(at)], [_tools.number(tool.theta_max, "deg")], marker="^", ms=5, color=figures.INK2, ls="none",
            label="largest deflection")
    beta, theta = _tools.number(tool.beta, "deg"), _tools.number(tool.theta, "deg")
    ax.errorbar([beta], [theta], xerr=_half(tool.beta) or None, yerr=_half(tool.theta) or None, marker="o", ms=5,
                color=figures.INK, ecolor="gray", ls="none", label="this shock", zorder=5)
    ax.set_xlabel(r"Shock Angle, $\beta$ (deg)")
    ax.set_ylabel(r"Deflection, $\theta$ (deg)")
    ax.set_title(f"Mach {M:.4g}", fontsize=figures.FONT["small"])
    ax.legend(frameon=False, fontsize="small")
    return ax


def expansion(tool: Any, ax: Any = None) -> Any:
    """An expansion fan around its corner, drawn at its own angles

    :param tool: the solved :class:`kilojoule.compressible.Expansion`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from matplotlib.patches import Polygon

    from . import figures

    theta = _tools.number(tool.theta, "rad")
    first, last = _tools.number(tool.mu_1, "rad"), _tools.number(tool.mu_2, "rad") - theta
    width, height = 9.6, 6.2
    ax = _canvas(ax, width, height)
    corner = np.array([3.2, 2.2])
    reach = width - 0.4 - corner[0]
    drop = min(reach*math.tan(theta), corner[1] - 0.3)
    run = drop/math.tan(theta) if theta > 1e-9 else reach
    end = corner + np.array([run, -drop])
    ax.add_patch(Polygon([(0.4, corner[1]), corner, end, (end[0], 0.3), (0.4, 0.3)], closed=True, facecolor="#d9dcdf",
                         edgecolor="none", zorder=2))
    ax.plot([0.4, corner[0], end[0]], [corner[1], corner[1], end[1]], color=figures.INK, lw=figures.LW["outline"], zorder=3)
    top = 4.3                                             # the flow is drawn up to here, and the values above it
    right = width - 0.4
    for angle in np.linspace(first, last, 6):
        far = min((top - corner[1])/math.sin(angle) if angle > 0.02 else 1e9,
                  (right - corner[0])/math.cos(angle) if math.cos(angle) > 1e-6 else 1e9)
        if angle < 0:
            far = min(far, (right - corner[0])/math.cos(angle))
        ax.plot([corner[0], corner[0] + far*math.cos(angle)], [corner[1], corner[1] + far*math.sin(angle)],
                color=figures.INK2, lw=figures.LW["thin"], zorder=2)
    for share in (0.3, 0.62):
        y = corner[1] + share*(top - corner[1])
        point = np.array([corner[0] + (y - corner[1])/math.tan(first), y])
        xs, ys = [0.4, point[0]], [y, y]
        # through the fan the flow turns as the waves do, from the first wave's direction to the last's
        for _ in range(4000):
            ray = math.atan2(point[1] - corner[1], point[0] - corner[0])
            if ray <= last or point[0] >= right - 0.2:
                break
            turned = theta*(first - ray)/(first - last) if first > last else theta
            point = point + 0.01*np.array([math.cos(turned), -math.sin(turned)])
            xs.append(point[0])
            ys.append(point[1])
        ax.plot(xs, ys, color=figures.ROLE["flow"], lw=figures.LW["flow"], zorder=2, solid_capstyle="round")
        figures.flow_arrow(ax, (0.9, y), (1.9, y))
        tail = min(1.4, (right - point[0])/max(math.cos(theta), 1e-6))
        if tail > 0.3:
            figures.flow_arrow(ax, tuple(point), (point[0] + tail*math.cos(theta), point[1] - tail*math.sin(theta)))
    low = _values(ax, 0.5, height - 0.35, tool, 1, ("Ma", "p", "T"))
    figures.label(ax, (0.5, low), r"\theta", value=_rounded(tool.theta), size="small", ha="left")
    _values(ax, width - 3.0, height - 0.35, tool, 2, ("Ma", "p", "T"))
    figures.label(ax, (4.3, height - 0.35), r"p_2/p_1", value=_rounded(tool.p_ratio), size="small", ha="left")
    figures.label(ax, (0.6, 0.75), text="expansion fan", size="small", ha="left")
    return ax


# ------------------------------------------------------------------- nozzle


def _shape(tool, x, A):
    """The nozzle's area along it as given, over the throat's: ``(x,
    A/A_t, the throat's index)``; ``None`` if no shape is given"""
    if x is None and A is None:
        return None
    if x is None or A is None:
        raise TypeError("give the nozzle's shape as positions and the area at each: x= and A=")
    area = _tools.number(tool._given["A_e"], "m^2")/_tools.number(tool._given["A_t"], "m^2")
    xs = np.asarray(getattr(x, "magnitude", x), dtype=float)
    areas = np.asarray(A.to("m^2").magnitude if hasattr(A, "to") else A, dtype=float)
    if xs.shape != areas.shape or xs.ndim != 1 or len(xs) < 3 or np.any(np.diff(xs) <= 0):
        raise ValueError("x and A are two arrays of the same length, with x increasing")
    throat = int(np.argmin(areas))
    areas = areas/areas[throat]
    if abs(areas[-1] - area) > 0.02*area:
        raise ValueError(f"the shape's exit is {areas[-1]:.4g} times its throat, and the nozzle's {area:.4g} times")
    return xs, areas, throat


def _default_shape(area, converging):
    """A smooth nozzle: ``(x, A/A_t)`` from its inlet to its exit, and the
    index of its throat"""
    throat_at = 1.0 if converging else 0.32
    x = np.linspace(0.0, 1.0, 401)
    before = 1 + 1.6*np.cos(math.pi/2*np.clip(x/throat_at, 0, 1))**2
    if converging:
        return x, before, len(x) - 1
    along = np.clip((x - throat_at)/(1 - throat_at), 0, 1)
    after = 1 + (area - 1)*(1.5*along**2 - 0.5*along**3)          # level at the throat, as a smooth throat is
    throat = int(np.searchsorted(x, throat_at))
    return x, np.where(np.arange(len(x)) <= throat, before, after), throat


def nozzle(tool: Any, ax: Any = None, x: Any = None, A: Any = None) -> Any:
    """A nozzle, with the Mach number and the pressure along it

    :param tool: the solved :class:`kilojoule.compressible.Nozzle`
    :param ax: three Matplotlib axes to draw on (default: a new figure)
    :param x: positions along the nozzle at which its area is given
    :param A: the area at each
    :returns: the three Matplotlib axes
    """
    import matplotlib.pyplot as plt

    from . import figures
    from .references import _sources

    g = _tools.number(tool.gamma, "")
    area = _tools.number(tool._given["A_e"], "m^2")/_tools.number(tool._given["A_t"], "m^2")
    given = _shape(tool, x, A)
    if given is None:
        xs, areas, throat = _default_shape(area, tool.converging)
        label = "Distance along the Nozzle"
    else:
        raw_x, raw_area, raw_throat = given
        xs = np.linspace(raw_x[0], raw_x[-1], 401)
        areas = np.interp(xs, raw_x, raw_area)
        throat = int(np.argmin(np.abs(xs - raw_x[raw_throat])))
        areas[throat] = 1.0
        units = f" ({x.units:~P})" if hasattr(x, "units") else ""
        label = f"Distance along the Nozzle{units}"
    regime = tool.regime
    M_e = _tools.number(tool.Ma_exit, "")
    p_0 = _tools.number(tool._given["p_0"], "kPa")
    back = _tools.number(tool._given["p_b"], "kPa")/p_0
    index = np.arange(len(xs))

    def along(sonic_area, supersonic_after, start=0):
        """The Mach number where the area over the sonic one is A/A*"""
        ratios = np.maximum(areas/sonic_area, 1.0)
        return np.array([_c.mach_from_area(ratio, g, bool(supersonic_after and k > throat)) if k >= start else np.nan
                         for k, ratio in zip(index, ratios)])

    stagnation = np.ones(len(xs))
    shock_at = None
    if regime == "subsonic":
        mach = along(area/_c.area_ratio(M_e, g), False)
    elif regime == "shock in the nozzle":
        mach = along(1.0, True)
        shock_area = _tools.number(tool.A_shock, "m^2")/_tools.number(tool._given["A_t"], "m^2")
        behind = index[(index > throat) & (areas >= shock_area)]
        first = int(behind[0]) if len(behind) else len(xs) - 1
        loss = _tools.number(tool.p_0_exit_ratio, "")
        after = along(area/_c.area_ratio(M_e, g), False, first)
        mach[first:] = after[first:]
        stagnation[first:] = loss
        shock_at = float(np.interp(shock_area, areas[throat:], xs[throat:]))
    else:
        mach = along(1.0, not tool.converging)
    pressure = stagnation/_c.pressure_ratio(mach, g)

    if ax is None:
        fig, ax = plt.subplots(3, 1, figsize=(5.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [0.9, 1, 1]})
        for one in ax[1:]:
            for side in ("top", "right"):
                one.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                one.spines[side].set_linewidth(figures.LW["thin"])
                one.spines[side].set_color(figures.INK2)
            one.tick_params(width=figures.LW["thin"], length=3)
            one.grid(True, color="#e6e6e6", lw=figures.LW["grid"], zorder=0)
            one.set_axisbelow(True)
        fig.subplots_adjust(hspace=0.12)
    shape, mach_axes, pressure_axes = ax
    plain = styles.no_color
    blue = figures.INK if plain else figures.SERIES[0]

    # the nozzle itself: a channel whose height is its area
    half = areas/2
    shape.fill_between(xs, -half, half, color=figures.FLUID["neutral"], zorder=1)
    for sign in (1, -1):
        shape.plot(xs, sign*half, color=figures.INK, lw=figures.LW["outline"], zorder=3)
    shape.axis("off")
    shape.set_ylim(-1.15*half.max(), 1.15*half.max())
    shape.annotate("", xy=(xs[0] + 0.14*(xs[-1] - xs[0]), 0), xytext=(xs[0] + 0.02*(xs[-1] - xs[0]), 0),
                   arrowprops={"arrowstyle": "->", "color": figures.ROLE["flow"], "lw": figures.LW["flow"]})
    shape.text(xs[throat], 1.1*half.max(), "throat" if not tool.converging else "", ha="center", va="top",
               fontsize=figures.FONT["small"], color=figures.INK2)
    shape.set_title(f"{regime}: back pressure {back:.3g} of the reservoir's", fontsize=figures.FONT["small"], loc="left")

    # the two flows without a shock that the shape allows
    if not tool.converging:
        for supersonic in (False, True):
            design = along(1.0, supersonic)
            mach_axes.plot(xs, design, color=figures.INK2, lw=figures.LW["thin"], ls=(0, (4, 3)), zorder=2)
            pressure_axes.plot(xs, 1/_c.pressure_ratio(design, g), color=figures.INK2, lw=figures.LW["thin"],
                               ls=(0, (4, 3)), zorder=2)
    mach_axes.plot(xs, mach, color=blue, lw=figures.LW["data"], zorder=3)
    pressure_axes.plot(xs, pressure, color=blue, lw=figures.LW["data"], zorder=3)
    mach_axes.axhline(1.0, color=figures.INK2, lw=figures.LW["thin"], ls=":", zorder=1)
    if shock_at is not None:
        width = _half(tool.A_shock)/max(abs(np.gradient(areas, xs)[np.searchsorted(xs, shock_at) - 1])
                                        * _tools.number(tool._given["A_t"], "cm^2"), 1e-12)
        for one in ax:
            one.axvline(shock_at, color=_shock_color(), lw=1.6, zorder=4)
            if width:
                one.axvspan(shock_at - width, shock_at + width, color=_shock_color(), lw=0, alpha=0.2, zorder=1)
        shape.text(shock_at, -1.1*half.max(), "shock", ha="center", va="bottom", fontsize=figures.FONT["small"],
                   color=figures.INK2)
    # the back pressure, which the jet comes to outside a supersonic exit
    pressure_axes.plot([xs[-1]], [back], marker="o", ms=5, color=figures.INK, ls="none", zorder=5, clip_on=False)
    if regime in ("overexpanded", "underexpanded", "choked"):
        pressure_axes.plot([xs[-1], xs[-1]], [pressure[-1], back], color=figures.INK2, lw=figures.LW["thin"], ls=":",
                           zorder=4, clip_on=False)
    pressure_axes.annotate("back pressure", xy=(xs[-1], back), xytext=(-6, 8 if back < 0.8 else -12),
                           textcoords="offset points", ha="right", fontsize=figures.FONT["small"], color=figures.INK2)
    mach_axes.set_ylabel("Mach Number")
    pressure_axes.set_ylabel("Pressure, $p/p_0$")
    pressure_axes.set_xlabel(label)
    pressure_axes.set_ylim(0, 1.05)
    mach_axes.set_ylim(0, max(1.2, 1.08*np.nanmax(mach), 1.08*(_c.mach_from_area(area, g, True) if area > 1 else 1)))
    if given is None:
        pressure_axes.set_xticks([])
    _sources.record_software("Matplotlib", "plots")
    return ax


# ------------------------------------------------------- Fanno and Rayleigh


def _line(kind, g, machs):
    """T/T* and (s - s*)/R along a Fanno or a Rayleigh line"""
    if kind == "Fanno":
        ratios = [_c.fanno_ratios(M, g) for M in machs]
        return np.array([r["T"] for r in ratios]), np.array([-math.log(r["p_0"]) for r in ratios])
    ratios = [_c.rayleigh_ratios(M, g) for M in machs]
    entropy = [g/(g - 1)*math.log(M**2*((g + 1)/(1 + g*M**2))**((g + 1)/g)) for M in machs]
    return np.array([r["T"] for r in ratios]), np.array(entropy)


def duct_line(tool: Any, ax: Any = None, kind: str = "Fanno") -> Any:
    """A duct's states on its Fanno or Rayleigh line, on
    temperature-entropy axes

    :param tool: the solved :class:`kilojoule.compressible.Fanno` or
        :class:`kilojoule.compressible.Rayleigh`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :param kind: ``"Fanno"`` or ``"Rayleigh"``
    :returns: the Matplotlib axes
    """
    from . import figures
    from .references import _sources

    if ax is None:
        from ._flow_plot import _axes

        ax = _axes(None, 4.8, 3.6, grid=True)
    g = _tools.number(tool.gamma, "")
    M_1, M_2 = _tools.number(tool.Ma_1, ""), _tools.number(tool.Ma_2, "")
    known = tool._has("T_1")
    first = (_c.fanno_ratios if kind == "Fanno" else _c.rayleigh_ratios)(M_1, g)["T"]
    scale = _tools.number(tool.T_1, "K")/first if known else 1.0          # the sonic temperature
    stops = [M_1, M_2]
    if tool._has("x_shock"):
        stops += [_tools.number(tool.Ma_shock_1, ""), _tools.number(tool.Ma_shock_2, "")]
    low, high = min(0.15, 0.7*min(stops)), max(3.0, 1.3*max(stops))
    plain = styles.no_color
    for machs, label, color, style in ((np.geomspace(low, 1.0, 160), "subsonic", figures.SERIES[0], "-"),
                                       (np.geomspace(1.0, high, 160), "supersonic", figures.SERIES[1], "--")):
        T, s = _line(kind, g, machs)
        ax.plot(s, T*scale, color=figures.INK if plain else color, ls=style, lw=figures.LW["data"], label=label)
    T, s = _line(kind, g, [1.0])
    ax.plot(s, T*scale, marker="s", ms=4.5, color=figures.INK2, ls="none", label="Mach 1")

    def mark(M, name, value=None):
        T, s = _line(kind, g, [M])
        ax.errorbar(s, T*scale, yerr=(_half(value) if value is not None else 0.0) or None, marker="o", ms=5,
                    color=figures.INK, ecolor="gray", ls="none", zorder=5)
        ax.annotate(name, xy=(s[0], T[0]*scale), xytext=(-9, 6), textcoords="offset points",
                    fontsize=figures.FONT["small"], color=figures.INK)
        return s[0], T[0]*scale

    start = mark(M_1, "1", tool.T_1 if known else None)
    end = mark(M_2, "2", tool.T_2 if known else None)
    if tool._has("x_shock"):
        before = _line(kind, g, [_tools.number(tool.Ma_shock_1, "")])
        after = _line(kind, g, [_tools.number(tool.Ma_shock_2, "")])
        ax.plot([before[1][0], after[1][0]], [before[0][0]*scale, after[0][0]*scale], color=_shock_color(), lw=1.6,
                ls=":", marker="o", ms=3.5, zorder=4, label="shock")
    ax.set_xlabel("Entropy above the Sonic State, $(s - s^*)/R$")
    ax.set_ylabel("Temperature (K)" if known else "Temperature, $T/T^*$")
    ax.set_title(f"{kind} line", fontsize=figures.FONT["small"], loc="left")
    left = min(start[0], end[0], -2.2 if kind == "Fanno" else -3.0)
    ax.set_xlim(left*1.05, 0.25)
    ax.legend(frameon=False, fontsize="small", loc="best")
    _sources.record_software("Matplotlib", "plots")
    return ax
