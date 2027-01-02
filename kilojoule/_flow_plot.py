"""The picture of a plane flow: what :meth:`kilojoule.flow.Field.plot`
draws

**Streamlines.** Where the flow has a stream function with one value at
each point, its streamlines are that function's contours at even steps,
so the flow between any two neighbors is the same and crowded lines mean
a fast flow. A source's stream function steps by its strength along a
line from it, and a flow with a divergence has none, so for those the
streamlines are followed from where they start instead: from points of
the window's edge that the same flow enters between, and from around each
source.

**The body.** A streamline that ends at a stagnation point divides the
flow. The two that leave the point ahead of a source or a doublet enclose
its fluid, and what they enclose is shaded as a body.

**Uncertainty.** A stagnation point has error bars, and a dividing
streamline a band, where the values the flow was made from have an
uncertainty.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _error_bars, styles
from ._showcalc import unknowns as _unknowns
from ._uncertainty import _core as _uncertainty
from .units import Quantity

if TYPE_CHECKING:
    from .flow import Field

#: the gray of a body in a flow
_BODY = "#d9dcdf"

#: how far along a streamline its arrowhead is, in turn, so that those of neighbors don't line up
_PLACES = (0.32, 0.5, 0.68)


def _axes(ax, width=5.6, height=4.2, grid=False):
    """Axes in the figure style's lines and colors; in its fonts too
    after ``kj.figures.use_style()``"""
    import matplotlib.pyplot as plt

    from . import figures

    if ax is not None:
        return ax
    # the layout keeps the axis labels inside the figure, so that a figure saved as it is has them whole
    _, ax = plt.subplots(figsize=(width, height), layout="constrained")
    if grid:
        ax.grid(True, color="#e6e6e6", lw=figures.LW["grid"], zorder=0)
        ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(figures.LW["thin"])
        ax.spines[side].set_color(figures.INK2)
    ax.tick_params(width=figures.LW["thin"], length=3)
    return ax


def _edge(window, count=240):
    """Points around the window's edge, counterclockwise from its lower
    left corner, with the outward normal at each and the length each
    stands for"""
    (x_low, x_high), (y_low, y_high) = window
    sides = [((x_low, y_low), (x_high, y_low), (0.0, -1.0)), ((x_high, y_low), (x_high, y_high), (1.0, 0.0)),
             ((x_high, y_high), (x_low, y_high), (0.0, 1.0)), ((x_low, y_high), (x_low, y_low), (-1.0, 0.0))]
    points, normals, lengths = [], [], []
    for start, end, normal in sides:
        along = (np.arange(count) + 0.5)/count
        points.append(np.column_stack([start[0] + (end[0] - start[0])*along, start[1] + (end[1] - start[1])*along]))
        normals.append(np.tile(normal, (count, 1)))
        lengths.append(np.full(count, math.hypot(end[0] - start[0], end[1] - start[1])/count))
    return np.vstack(points), np.vstack(normals), np.concatenate(lengths)


def _seeds(velocity, window, count):
    """Points just inside the window's edge that the same flow enters
    between: `count` of them, and the flow that enters in all"""
    points, normals, lengths = _edge(window)
    u, v = velocity(points[:, 0], points[:, 1])
    entering = np.where(np.isfinite(u) & np.isfinite(v), -(u*normals[:, 0] + v*normals[:, 1]), 0.0)
    entering = np.maximum(entering, 0.0)*lengths
    total = float(entering.sum())
    if total <= 0:
        return [], 0.0
    running = np.cumsum(entering)
    size = max(window[0][1] - window[0][0], window[1][1] - window[1][0])
    found = []
    for share in (np.arange(count) + 0.5)/count*total:
        index = min(int(np.searchsorted(running, share)), len(points) - 1)
        found.append(tuple(points[index] - 1e-6*size*normals[index]))
    return found, total


def _saddle_branches(field, point, window, t, avoid):
    """The four streamlines that end at stagnation point `point`: the two
    that leave it, then the two that arrive, each as ``(xs, ys)`` going
    away from the point. ``None`` for a point that isn't a saddle (the
    center of a swirl)"""
    from .flow import _followed

    gradient = field._jacobian(point[0], point[1], t)
    values, vectors = np.linalg.eig(gradient)
    if np.iscomplexobj(values) and np.any(np.abs(values.imag) > 1e-9*np.abs(values).max()):
        return None
    values, vectors = values.real, vectors.real
    if not values.max() > 0 > values.min():
        return None
    size = max(window[0][1] - window[0][0], window[1][1] - window[1][0])
    velocity = field._cartesian_velocity(t)
    branches = []
    for index, direction in ((int(np.argmax(values)), 1), (int(np.argmin(values)), -1)):
        along = vectors[:, index]/np.linalg.norm(vectors[:, index])
        for sign in (1.0, -1.0):
            start = (point[0] + sign*2e-4*size*along[0], point[1] + sign*2e-4*size*along[1])
            xs, ys = _followed(velocity, start, window, direction, closes=False, avoid=avoid)
            branches.append((np.concatenate([[point[0]], xs]), np.concatenate([[point[1]], ys])))
    return branches


def _on_edge(point, window, size):
    (x_low, x_high), (y_low, y_high) = window
    return min(point[0] - x_low, x_high - point[0], point[1] - y_low, y_high - point[1]) < 5e-3*size


def _bodies(field, saddles, branches, window):
    """The outlines the dividing streamlines close around a source, a
    doublet or a vortex: for each stagnation point, its two leaving
    streamlines where they meet again, end at the same other stagnation
    point, or both run off the window"""
    from matplotlib.path import Path

    size = max(window[0][1] - window[0][0], window[1][1] - window[1][0])
    inside = [field._xy_of(element.at) for element in field._elements if element.at is not None]
    found = []
    for point, four in zip(saddles, branches):
        if four is None:
            continue
        (ax_, ay), (bx, by) = four[0], four[1]
        if len(ax_) < 4 or len(bx) < 4:
            continue
        end_a, end_b = (ax_[-1], ay[-1]), (bx[-1], by[-1])
        together = math.hypot(end_a[0] - end_b[0], end_a[1] - end_b[1]) < 3e-2*size
        if not (together or (_on_edge(end_a, window, size) and _on_edge(end_b, window, size))):
            continue
        outline = np.column_stack([np.concatenate([ax_, bx[::-1]]), np.concatenate([ay, by[::-1]])])
        path = Path(outline)
        if any(path.contains_point(position) for position in inside):
            found.append(outline)
    return found


def _arrow(ax, xs, ys, velocity, color, where=0.5):
    """An arrowhead on a streamline, pointing the way the flow goes"""
    from . import figures

    if len(xs) < 3:
        return
    lengths = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
    if not lengths[-1] > 0:
        return
    k = int(np.clip(np.searchsorted(lengths, where*lengths[-1]), 1, len(xs) - 1))
    step = np.array([xs[k] - xs[k - 1], ys[k] - ys[k - 1]])
    u, v = velocity(xs[k], ys[k])
    if not np.isfinite(u) or not np.isfinite(v) or not np.any(step):
        return
    if step[0]*float(u) + step[1]*float(v) < 0:
        step = -step
    tip = np.array([xs[k], ys[k]])
    ax.annotate("", xy=tip, xytext=tip - step/np.linalg.norm(step)*1e-6*max(1.0, lengths[-1]),
                arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.22", "color": color,
                            "lw": figures.LW["flow"], "shrinkA": 0, "shrinkB": 0}, zorder=4)


def _band(ax, X, Y, color):
    """The band of a streamline whose points carry how far it moves
    across the flow"""
    spread_x, spread_y = _uncertainty.spread_of(X), _uncertainty.spread_of(Y)
    if spread_x is None and spread_y is None:
        return
    xs, ys = np.asarray(X.magnitude, dtype=float), np.asarray(Y.magnitude, dtype=float)
    shape = xs.shape
    half = np.hypot(*(np.zeros(shape) if spread is None else np.broadcast_to(_error_bars._size(spread, shape), shape)
                      for spread in (spread_x, spread_y)))
    tangent = np.gradient(np.column_stack([xs, ys]), axis=0)
    length = np.hypot(tangent[:, 0], tangent[:, 1])
    good = (length > 0) & np.isfinite(half)
    if np.count_nonzero(good) < 3 or not np.any(half[good] > 0):
        return
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])[good]/length[good, None]
    middle, half = np.column_stack([xs, ys])[good], half[good, None]
    outline = np.vstack([middle + half*normal, (middle - half*normal)[::-1]])
    ax.fill(outline[:, 0], outline[:, 1], facecolor=color, edgecolor="none", zorder=2.4, label="_uncertainty",
            **_error_bars.BAND)


def _single_valued(field):
    """Whether the flow's stream function has one value at each point,
    so its contours are the streamlines: not with an angle in it, which
    steps along a line from a source"""
    import sympy

    try:
        psi = field.psi
    except ValueError:
        return False
    magnitude = sympy.sympify(_unknowns._magnitude(psi))
    if magnitude.has(sympy.atan2, sympy.atan, sympy.arg, sympy.acos, sympy.asin):
        return False
    if field.kind == "polar":
        # an angle outside a sine or a cosine steps where it starts over
        angle = field._symbols[1]
        marked = magnitude.replace(lambda part: isinstance(part, (sympy.sin, sympy.cos, sympy.tan)), lambda part: 1)
        return angle not in marked.free_symbols
    return True


def _field_numbers(field, color, t):
    """What ``color=`` names: its numbers on a grid, and its label"""
    if isinstance(color, str):
        named = {"speed": (lambda: field.speed, "Speed"), "vorticity": (lambda: field.vorticity, "Vorticity"),
                 "psi": (lambda: field.psi, "Stream Function"), "phi": (lambda: field.phi, "Velocity Potential")}
        if color not in named:
            raise ValueError(f"color= is one of {', '.join(named)}, or a field such as flow.pressure(...); "
                             f"not {color!r}")
        value, label = named[color][0](), named[color][1]
    else:
        value, label = color, None
    if not hasattr(value, "units"):
        raise TypeError("color= takes a field with its units, such as flow.speed or flow.pressure(rho, V_ref=U)")
    units = f"{value.units:~P}"
    return field._numbers_in_plane(value, t), label, units


def plot(field: Field, x: tuple | None = None, y: tuple | None = None, *, streamlines: int = 21,
         vectors: bool | int = False, color: Any = None, color_label: str | None = None, through: Any = (),
         body: bool = True, stagnation: bool = True, t: Any = None, ax: Any = None) -> Any:
    """Draw a flow field in a window

    :param field: the flow
    :param x: the window's range of x, ``(low, high)``, in the lengths'
        units or as quantities
    :param y: the window's range of y
    :param streamlines: how many streamlines, with the same flow between
        each two; 0 for none
    :param vectors: ``True`` for velocity vectors on a grid, or how many
        across the window
    :param color: a field to show as filled contours behind the
        streamlines: ``"speed"``, ``"vorticity"``, ``"psi"``, ``"phi"``,
        or a field of the flow's coordinates such as
        ``flow.pressure(rho, V_ref=U)``
    :param color_label: the color bar's label, for a field of your own
    :param through: points to draw the streamline through, each a value
        of each coordinate by name; one point, or a list of them
    :param body: ``False`` leaves what the dividing streamlines enclose
        unshaded
    :param stagnation: ``False`` leaves out the stagnation points and
        the streamlines through them
    :param t: the time, for a flow that changes with it
    :param ax: Matplotlib axes to draw on (default: a new figure)
    :returns: the Matplotlib axes
    """
    from matplotlib.patches import Polygon

    from . import figures
    from .flow import _followed, _with_band
    from .references import _sources

    if x is None or y is None:
        raise TypeError("give the window to draw: plot(x=(low, high), y=(low, high))")
    window = field._window({"x": x, "y": y})
    t = field._instant(t)
    (x_low, x_high), (y_low, y_high) = window
    size = max(x_high - x_low, y_high - y_low)
    ax = _axes(ax, 5.6, max(2.6, min(6.5, 5.6*(y_high - y_low)/(x_high - x_low) + 0.6)))
    velocity = field._cartesian_velocity(t)
    plain = styles.no_color
    line_color = figures.INK if plain else figures.ROLE["flow"]
    singular = [field._xy_of(element.at) for element in field._elements if element.at is not None]

    # a field behind the streamlines
    if color is not None:
        numbers, label, units = _field_numbers(field, color, t)
        grid_x, grid_y = np.meshgrid(np.linspace(x_low, x_high, 241), np.linspace(y_low, y_high, 241))
        values = numbers(grid_x, grid_y)
        finite = values[np.isfinite(values)]
        if finite.size:
            low, high = np.percentile(finite, [2, 98])
            if high > low:
                filled = ax.contourf(grid_x, grid_y, np.clip(values, low, high), levels=np.linspace(low, high, 17),
                                     cmap="gray_r" if plain else "viridis", alpha=0.85, zorder=0)
                ax.figure.colorbar(filled, ax=ax, label=f"{color_label or label or 'Value'} ({units})", shrink=0.85)

    # the stagnation points, and the streamlines that end at them
    saddles, branches, outlines = [], [], []
    points = []
    if stagnation:
        try:
            points = field.stagnation_points(within={"x": x, "y": y}, t=t)
        except Exception:
            points = []
        for point in points:
            place = field._xy(point)
            saddles.append(place)
            branches.append(_saddle_branches(field, place, window, t, singular))
        if body and field._elements:
            outlines = _bodies(field, saddles, branches, window)
    inside = []
    if outlines:
        from matplotlib.path import Path

        inside = [Path(outline) for outline in outlines]

    def in_a_body(px, py):
        return any(path.contains_point((px, py)) for path in inside)

    # the streamlines
    if streamlines:
        drawn = False
        if _single_valued(field):
            grid_x, grid_y = np.meshgrid(np.linspace(x_low, x_high, 321), np.linspace(y_low, y_high, 321))
            psi = field._numbers_in_plane(field.psi, t)(grid_x, grid_y)
            finite = psi[np.isfinite(psi)]
            if finite.size:
                low, high = np.percentile(finite, [1.5, 98.5])
                if high > low:
                    levels = low + (np.arange(int(streamlines)) + 0.5)/int(streamlines)*(high - low)
                    contours = ax.contour(grid_x, grid_y, psi, levels=levels, colors=[line_color],
                                          linewidths=figures.LW["flow"], linestyles="solid", zorder=2)
                    count = 0
                    for segments in contours.allsegs:
                        for segment in segments:
                            if len(segment) > 8 and not in_a_body(*segment[len(segment)//2]):
                                _arrow(ax, segment[:, 0], segment[:, 1], velocity, line_color, _PLACES[count % 3])
                                count += 1
                    drawn = True
        if not drawn:
            seeds, entering = _seeds(velocity, window, int(streamlines))
            lines = [(_followed(velocity, seed, window, 1, closes=False, avoid=singular), _PLACES[index % 3])
                     for index, seed in enumerate(seeds)]
            for element in field._elements:
                if element.kind != "source" or float(element.strength.to("m^2/s").magnitude) <= 0:
                    continue
                place = field._xy_of(element.at)
                if not (x_low < place[0] < x_high and y_low < place[1] < y_high) or in_a_body(*place):
                    continue
                strength = float(element.strength.to("m^2/s").magnitude)
                per_line = entering/int(streamlines) if entering > 0 else abs(strength)/12
                rays = int(np.clip(round(abs(strength)*_flow_scale(field)/max(per_line, 1e-300)), 6, 36))
                for angle in (np.arange(rays) + 0.5)/rays*2*math.pi:
                    start = (place[0] + 6e-3*size*math.cos(angle), place[1] + 6e-3*size*math.sin(angle))
                    lines.append((_followed(velocity, start, window, 1 if strength > 0 else -1, closes=False,
                                            avoid=singular), 0.35))
            for (xs, ys), where in lines:
                if len(xs) < 3 or in_a_body(xs[len(xs)//2], ys[len(ys)//2]):
                    continue
                ax.plot(xs, ys, color=line_color, lw=figures.LW["flow"], zorder=2, solid_capstyle="round")
                _arrow(ax, xs, ys, velocity, line_color, where)
            _sources.record_software("SciPy", "solving differential equations")

    # velocity vectors
    if vectors:
        across = 17 if vectors is True else int(vectors)
        up = max(3, round(across*(y_high - y_low)/(x_high - x_low)))
        grid_x, grid_y = np.meshgrid(np.linspace(x_low, x_high, across + 2)[1:-1],
                                     np.linspace(y_low, y_high, up + 2)[1:-1])
        u, v = velocity(grid_x, grid_y)
        speed = np.hypot(u, v)
        keep = np.isfinite(speed) & np.array([[not in_a_body(px, py) for px, py in zip(row_x, row_y)]
                                              for row_x, row_y in zip(grid_x, grid_y)])
        if np.any(keep):
            longest = np.percentile(speed[keep], 95)
            keep &= speed <= 3*longest
            ax.quiver(grid_x[keep], grid_y[keep], u[keep], v[keep], color=figures.INK2, zorder=3, width=0.004,
                      scale=longest*across*1.15, scale_units="width")

    # what the dividing streamlines enclose
    for outline in outlines:
        ax.add_patch(Polygon(outline, closed=True, facecolor=_BODY, edgecolor="none", zorder=2.5))
    for place, four in zip(saddles, branches):
        for xs, ys in (four or ()):
            if len(xs) < 3 or in_a_body(xs[len(xs)//2], ys[len(ys)//2]):
                continue
            X, Y = _with_band(field, xs, ys, place, t)
            _band(ax, X, Y, figures.INK)
            ax.plot(xs, ys, color=figures.INK, lw=figures.LW["outline"], zorder=3, solid_capstyle="round")

    # streamlines asked for by a point
    marks = [through] if isinstance(through, dict) else list(through)
    for index, point in enumerate(marks):
        line = field.streamline(t=t, **point)
        X, Y = line.points(x=x, y=y)
        shade = figures.INK if plain else figures.SERIES[(index + 1) % len(figures.SERIES)]
        _band(ax, X, Y, shade)
        xs, ys = X.magnitude, Y.magnitude
        ax.plot(xs, ys, color=shade, lw=figures.LW["data"], zorder=3.2, ls="--" if plain else "-")
        _arrow(ax, xs, ys, velocity, shade, 0.6)
        ax.plot([line._start[0]], [line._start[1]], marker="o", ms=4, color=shade, zorder=3.3, ls="none")

    # the potential flows' own places, where no body covers them
    for element in field._elements:
        if element.at is None:
            continue
        place = field._xy_of(element.at)
        if x_low <= place[0] <= x_high and y_low <= place[1] <= y_high and not in_a_body(*place):
            ax.plot([place[0]], [place[1]], marker="o", ms=4.5, mfc="white", mec=figures.INK2, mew=figures.LW["thin"]*1.5,
                    ls="none", zorder=3.4)
    if points:
        _stagnation_marks(ax, field, points, figures.INK)

    ax.set_xlim(x_low, x_high)
    ax.set_ylim(y_low, y_high)
    ax.set_aspect("equal")
    units = f"{field._length_units:~P}"
    ax.set_xlabel(f"$x$ ({units})")
    ax.set_ylabel(f"$y$ ({units})")
    _sources.record_software("Matplotlib", "plots")
    return ax


def _flow_scale(field):
    """A source's strength in m²/s as the flow the window's edge is
    measured in: the velocity's units times the lengths'"""
    return (Quantity(1.0, "m^2/s")/(Quantity(1.0, field._velocity_units)*Quantity(1.0, field._length_units))).to(
        "").magnitude


def _stagnation_marks(ax, field, points, color):
    """A dot at each stagnation point, with error bars where it carries
    an uncertainty"""
    places = [field._xy(point) for point in points]
    xs, ys = np.array([place[0] for place in places]), np.array([place[1] for place in places])
    line, = ax.plot(xs, ys, marker="o", ms=4.5, color=color, ls="none", zorder=5)
    if field.kind != "cartesian" or not _uncertainty.tracking():
        return
    names = [str(symbol) for symbol in field._symbols]
    values = [_error_bars._gathered([point[name] for point in points]) for name in names]
    if all(_uncertainty.spread_of(value) is None for value in values):
        return
    held = [_error_bars._Values(value, numbers) for value, numbers in zip(values, (xs, ys))]
    for each in held:
        each.quantity = None    # the axes have plain numbers, in the lengths' units
    _error_bars._quietly(lambda: _error_bars.draw(ax, *held, _error_bars.asked(None), _error_bars.styled(None),
                                                  color=color, zorder=line.get_zorder()))
