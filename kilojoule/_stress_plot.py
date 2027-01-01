"""The pictures of :mod:`kilojoule.stress`: Mohr's circle of a state of
stress or of strain, and the element the stresses act on, as it is given
and turned to its principal directions
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _tools, styles
from .units import Quantity


def _rounded(value, digits=4):
    """A quantity with its number rounded to `digits` significant
    figures, for a label"""
    number = float(value.magnitude)
    if number == 0 or not math.isfinite(number):
        return Quantity(0.0 if number == 0 else number, value.units)
    return Quantity(round(number, digits - 1 - int(math.floor(math.log10(abs(number))))), value.units)


def _data_axes(ax, width=4.6, height=4.2):
    """Axes for a circle in the figure style's lines: equal scales, a
    light grid, and the shear axis pointing down"""
    import matplotlib.pyplot as plt

    from . import figures

    if ax is None:
        _, ax = plt.subplots(figsize=(width, height))
    ax.grid(True, color="#e6e6e6", lw=figures.LW["grid"], zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(figures.LW["thin"])
        ax.spines[side].set_color(figures.INK2)
    ax.tick_params(width=figures.LW["thin"], length=3)
    ax.set_aspect("equal", adjustable="box")
    return ax


def _circle(ax, center, radius, **style):
    t = np.linspace(0, 2*math.pi, 240)
    return ax.plot(center + radius*np.cos(t), radius*np.sin(t), **style)[0]


def _dot(ax, x, y, text=None, dx=0.0, dy=0.0, **kw):
    from . import figures

    ax.plot([x], [y], marker="o", ms=4, color=figures.INK, ls="none", zorder=6)
    if text:
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=figures.FONT["small"],
                    color=figures.INK, ha=kw.get("ha", "center"), va=kw.get("va", "center"), zorder=7)


def _ends(ax, center, radius, x, y, shear, large, small):
    """Mark the faces X and Y on a circle, and the two ends of the circle
    with the texts `large` and `small`, each where no other label is

    :param shear: the shear at X, positive down the plot; Y has the opposite
    """
    for name, at, down in (("X", x, shear), ("Y", y, -shear)):
        along, below = ((at - center)/radius, down/radius) if radius > 0 else (0.0, -1.0)
        _dot(ax, at, down, name, 11*along, -11*below)
    for at, text, side, ha in ((center + radius, large, 1, "left"), (center - radius, small, -1, "right")):
        near = shear if (x - center)*side >= 0 else -shear               # of the two faces, the one on this side
        _dot(ax, at, 0, text, 6*side, 11 if 0 < near < 0.6*radius else -11, ha=ha)


def _said(symbol, value, digits=4):
    """``$symbol$ = value`` with the value's units, as a label"""
    from . import figures

    return f"${symbol}$ = {figures.qty(_rounded(value, digits))}"


def _arrow(ax, start, end, color, lw, head=0.2):
    from matplotlib.patches import FancyArrowPatch

    from . import figures

    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=f"-|>,head_length={head},head_width={0.42*head}",
                                 mutation_scale=72*figures.UNIT, color=color, lw=lw, zorder=6, shrinkA=0, shrinkB=0))


def _element(ax, c, side, angle, normal, shear, labels):
    """A square element at `c` turned by an angle in degrees, with the
    stresses on its faces drawn in the senses their signs give: `normal`
    is the pair along the element's own x and y, `shear` the shear stress
    between them, each a number; `labels` the text beside the two normal
    stresses and the shear stress (None leaves one out)"""
    from matplotlib.patches import Polygon

    from . import figures

    t = math.radians(angle)
    ex, ey = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    c, h = np.asarray(c, float), side/2
    ax.add_patch(Polygon([tuple(c + h*(i*ex + j*ey)) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], closed=True,
                         facecolor="#d9dcdf", edgecolor=figures.INK, lw=figures.LW["outline"], zorder=2))
    reach = 0.32 + 0.62
    for n, along, value in ((ex, ey, normal[0]), (ey, ex, normal[1]), (-ex, -ey, normal[0]), (-ey, -ex, normal[1])):
        face = c + h*n
        if value > 0:
            _arrow(ax, tuple(face + 0.32*n), tuple(face + reach*n), figures.INK, figures.LW["flow"])
        elif value < 0:
            _arrow(ax, tuple(face + reach*n), tuple(face + 0.32*n), figures.INK, figures.LW["flow"])
        if shear:
            p, sense = face + 0.16*n, along*math.copysign(1.0, shear)
            _arrow(ax, tuple(p - 0.36*side*sense), tuple(p + 0.36*side*sense), figures.INK2, figures.LW["thin"], head=0.16)
    small = {"fontsize": figures.FONT["small"], "color": figures.INK, "zorder": 7}
    if labels[0]:
        ax.text(*(c + (h + reach + 0.12)*ex), labels[0], ha="left" if ex[0] > 0.3 else "center", va="center", **small)
    if labels[1]:
        ax.text(*(c + (h + reach + 0.22)*ey), labels[1], ha="center", va="bottom" if ey[1] > 0.3 else "center", **small)
    if labels[2]:
        ax.text(*(c + (h + 0.3)*ex + (0.36*side + 0.3)*ey), labels[2], ha="left", va="center", **small)


def _elements(ax, state):
    """The element as given, and turned to its principal directions"""
    from matplotlib.patches import Arc

    from . import figures

    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 10.4)
    ax.set_aspect("equal")
    ax.axis("off")
    number = lambda name: _tools.number(getattr(state, name), "Pa")  # noqa: E731
    _element(ax, (2.5, 7.9), 1.3, 0.0, (number("sigma_x"), number("sigma_y")), number("tau_xy"),
             (_said(r"\sigma_x", state.sigma_x), _said(r"\sigma_y", state.sigma_y),
              _said(r"\tau_{xy}", state.tau_xy) if number("tau_xy") else None))
    ax.text(2.5, 5.55, "the element", fontsize=figures.FONT["small"], color=figures.INK2, ha="center", va="center")
    large, small = state.principal
    angle = _tools.number(state.theta_p, "deg")
    c = (2.5, 2.9)
    _element(ax, c, 1.3, angle, (_tools.number(large, "Pa"), _tools.number(small, "Pa")), 0.0,
             (_said(r"\sigma", large), _said(r"\sigma", small), None))
    ax.text(2.5, 0.35, "turned to its principal directions", fontsize=figures.FONT["small"], color=figures.INK2, ha="center",
            va="center")
    if abs(angle) > 0.5:
        ax.plot([c[0], c[0] + 1.75], [c[1], c[1]], color=figures.INK2, lw=figures.LW["thin"], ls=(0, (4, 3)), zorder=1)
        ax.add_patch(Arc(c, 2.9, 2.9, theta1=min(0, angle), theta2=max(0, angle), color=figures.INK2, lw=figures.LW["thin"], zorder=4))
        middle = math.radians(angle/2)
        ax.text(c[0] + 1.9, c[1] - (0.3 if angle > 0 else -0.3), _said(r"\theta_p", state.theta_p, 3),
                fontsize=figures.FONT["small"], color=figures.INK, ha="left", va="center")
    return ax


def mohr(state: Any, ax: Any = None) -> Any:
    """Mohr's circle of a state of stress, with the element as given and
    turned to its principal directions beside it

    The shear axis points down, so that turning the element
    counterclockwise by an angle turns the circle's diameter
    counterclockwise by twice that angle.

    :param state: the :class:`kilojoule.stress.State`
    :param ax: Matplotlib axes: a pair, for the elements and for the
        circle, or one, for the circle alone (default: a new figure)
    :returns: the axes drawn on
    """
    import matplotlib.pyplot as plt

    from . import figures

    blue = figures.INK if styles.no_color else figures.SERIES[0]
    units = state._units
    pair = None
    if ax is None and state.in_plane:
        figure, pair = plt.subplots(1, 2, figsize=(9.0, 4.6), gridspec_kw={"width_ratios": [0.7, 1]})
        figure.subplots_adjust(wspace=0.3)
        circle_axes = _data_axes(pair[1])
    elif ax is not None and not hasattr(ax, "plot"):
        pair = list(ax)
        circle_axes = _data_axes(pair[1])
    else:
        circle_axes = _data_axes(ax)
    if pair is not None and state.in_plane:
        _elements(pair[0], state)
    value = lambda quantity: _tools.number(quantity, units)  # noqa: E731
    s1, s2, s3 = (value(getattr(state, name)) for name in ("sigma_1", "sigma_2", "sigma_3"))
    span = max(s1 - s3, 1e-9*max(abs(s1), abs(s3), 1.0))
    thin = {"color": figures.INK2, "lw": figures.LW["thin"], "zorder": 2}
    circle_axes.axhline(0, color=figures.INK2, lw=figures.LW["thin"], zorder=1)
    if state.in_plane:
        large, small = (value(one) for one in state.principal)
        center, radius = (large + small)/2, (large - small)/2
        out = value(state.sigma_z)
        for a, b in ((large, out), (small, out)):
            if abs(a - b) > 1e-9*span:
                _circle(circle_axes, (a + b)/2, abs(a - b)/2, **thin)
        _circle(circle_axes, center, radius, color=blue, lw=figures.LW["data"], zorder=3)
        sx, sy, txy = value(state.sigma_x), value(state.sigma_y), value(state.tau_xy)
        circle_axes.plot([sx, sy], [txy, -txy], color=figures.INK2, lw=figures.LW["thin"], zorder=4)
        _dot(circle_axes, center, 0)
        _ends(circle_axes, center, radius, sx, sy, txy, *(_said(r"\sigma", one) for one in state.principal))
        if radius > 1e-9*span:
            _dot(circle_axes, center, radius, _said(r"\tau_{max}", state.tau_max), 0, -11)
        extent = max(radius, (s1 - s3)/2)
    else:
        for a, b, style in ((s3, s2, thin), (s2, s1, thin), (s3, s1, {"color": blue, "lw": figures.LW["data"], "zorder": 3})):
            _circle(circle_axes, (a + b)/2, (b - a)/2, **style)
        for x, name in ((s1, r"\sigma_1"), (s2, r"\sigma_2"), (s3, r"\sigma_3")):
            _dot(circle_axes, x, 0, _said(name, Quantity(x, units)), 0, -11)
        center, extent = (s1 + s3)/2, (s1 - s3)/2
    if not state.in_plane or abs(extent - radius) > 1e-9*span:
        _dot(circle_axes, (s1 + s3)/2, (s1 - s3)/2, _said(r"\tau_{abs}", state.tau_abs), 0, -11)
    pad = 0.28*max(extent, 1e-9*max(abs(s1), 1.0)) + 1e-12
    circle_axes.set_xlim(min(s3, 0) - 3*pad, max(s1, 0) + 3*pad)            # room for the labels of the two ends
    circle_axes.set_ylim(extent + pad, -(extent + pad))
    circle_axes.set_xlabel(rf"Normal Stress, $\sigma$ ({figures.unit_text(Quantity(1, units).units)})")
    circle_axes.set_ylabel(rf"Shear Stress, $\tau$ ({figures.unit_text(Quantity(1, units).units)})")
    return pair if pair is not None else circle_axes


def mohr_strain(strain: Any, ax: Any = None) -> Any:
    """Mohr's circle of the strain at a point: normal strain across, and
    half the shear strain down

    :param strain: the :class:`kilojoule.stress.Strain`
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the axes
    """
    from . import figures

    blue = figures.INK if styles.no_color else figures.SERIES[0]
    ax = _data_axes(ax)
    scale = 1e6
    ex, ey, gxy = (scale*_tools.number(getattr(strain, name), "") for name in ("epsilon_x", "epsilon_y", "gamma_xy"))
    e1, e2 = scale*_tools.number(strain.epsilon_1, ""), scale*_tools.number(strain.epsilon_2, "")
    center, radius = (e1 + e2)/2, (e1 - e2)/2
    ax.axhline(0, color=figures.INK2, lw=figures.LW["thin"], zorder=1)
    _circle(ax, center, radius, color=blue, lw=figures.LW["data"], zorder=3)
    ax.plot([ex, ey], [gxy/2, -gxy/2], color=figures.INK2, lw=figures.LW["thin"], zorder=4)
    _dot(ax, center, 0)
    _ends(ax, center, radius, ex, ey, gxy/2, rf"$\varepsilon_1$ = {e1:.4g}", rf"$\varepsilon_2$ = {e2:.4g}")
    if radius > 0:
        _dot(ax, center, radius, rf"$\gamma_{{max}}/2$ = {radius:.4g}", 0, -11)
    pad = 0.28*max(radius, 1e-9) + 1e-12
    ax.set_xlim(min(e2, 0) - 3*pad, max(e1, 0) + 3*pad)            # room for the labels of the two ends
    ax.set_ylim(radius + pad, -(radius + pad))
    ax.set_xlabel(r"Normal Strain, $\varepsilon$ ($10^{-6}$)")
    ax.set_ylabel(r"Half the Shear Strain, $\gamma/2$ ($10^{-6}$)")
    return ax
