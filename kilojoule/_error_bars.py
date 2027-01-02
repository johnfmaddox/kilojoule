"""
    _error_bars
    ~~~~~~~~~~~
    Error bars on plotted points, and bands on plotted curves, for values
    that carry an uncertainty.

    :func:`install` wraps Matplotlib's ``Axes.plot`` and ``Axes.scatter``
    when Matplotlib is first imported, beside Pint's unit support. A
    plotted quantity still has its uncertainty there, so every way of
    plotting one is covered (``plt.plot``, ``ax.loglog``, ...). Plain
    numbers, and exact quantities, are drawn as Matplotlib draws them.
    Property diagrams call :func:`draw` themselves
    (:meth:`~kilojoule.plotting.PropertyPlot.plot_point`), since they plot
    plain numbers.

    **What is drawn.** A line with markers is a set of points, and each
    gets error bars. A line without them is a curve: its points are
    uncertain together, not each on its own, and it gets a band.

    **Leaning bars.** The two values of a point are often uncertain in the
    same things: the temperature and entropy of saturated steam both
    follow from its pressure, so an error in the pressure moves the point
    along the saturation line, never off it. Upright and level bars would
    say otherwise. What a point's two values share is known from the
    causes of their uncertainties (:class:`~._uncertainty._core.Spread`),
    which give the covariance of the two::

        [ u_x²   c   ]
        [ c      u_y² ]

    The ellipse of one uncertainty has many pairs of bars that describe it
    as well (its conjugate diameters). The pair drawn is the one that
    reads as "one value changes, and the other follows": for a point whose
    y follows from x, a bar ``(u_x, c/u_x)``, which leans by as much as y
    follows x, and an upright one, ``√(u_y² - (c/u_x)²)``, for what is
    left in y at a fixed x. With nothing shared they are the usual cross;
    with everything shared the second has no length, and one bar is left.

    Which value follows the other is read from the causes too: the one
    with more of them depends on the one with fewer (:func:`_x_leads`).

    An interval found by Monte Carlo needn't be even about the value. The
    bars are then moved to reach its two ends, and a leaning pair or an
    ellipse is drawn about its middle.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from ._uncertainty import _core, _monte_carlo

if TYPE_CHECKING:
    from types import ModuleType

    from matplotlib.axes import Axes
    from matplotlib.collections import PathCollection
    from matplotlib.lines import Line2D

    from ._uncertainty._core import Spread

logger = logging.getLogger(__name__)

#: the ways a point's uncertainty is drawn, and none
STYLES = ("leaning", "cross", "ellipse", "hide")

#: the way they're drawn where a plot doesn't say (``display.error_bars``)
style = "leaning"

#: how error bars look as kiloJoule comes, as Matplotlib keywords: gray, so that the points stand out
BAR_STYLE = {"color": "gray", "linewidth": 1.25}

#: the keywords a style of error bars can have
BAR_KEYWORDS = ("color", "linewidth", "linestyle", "alpha")

#: the color that says to use the points' own
MATCH = "match"

#: how they look where a plot doesn't say (``display.error_bar_style``)
bar_style = dict(BAR_STYLE)

#: how a band looks; its color is the curve's, which says whose it is
BAND = {"alpha": 0.2, "linewidth": 0}

#: points around an ellipse
_AROUND = np.linspace(0.0, 2.0*np.pi, 73)

#: points along a bar: a straight one is a curve on logarithmic axes
_ALONG = np.linspace(-1.0, 1.0, 9)

#: a part of a bar shorter than this fraction of the whole is rounding
_ROUNDING = 1e-6

#: a line's drawstyle -> fill_between's step
_STEPS = {"steps": "pre", "steps-pre": "pre", "steps-mid": "mid", "steps-post": "post"}


def asked(value: str | bool | None) -> str:
    """The style an ``error_bars=`` argument asks for

    :param value: one of :data:`STYLES`; ``None`` for the setting's;
        ``False`` for none; ``True`` for the setting's, or leaning bars
        where the setting hides them
    """
    if value is None:
        return style
    if value is True:
        return "leaning" if style == "hide" else style
    if value is False:
        return "hide"
    if value not in STYLES:
        raise ValueError(f"error_bars= is 'leaning', 'cross', 'ellipse' or 'hide', or True or False, not {value!r}")
    return value


def _setting() -> dict[str, Any]:
    """The look ``display.error_bar_style`` gives, gray in place of a color
    with a hue where ``display.no_color`` is on"""
    from . import styles

    color = bar_style.get("color")
    if styles.no_color and color not in (None, MATCH):
        from matplotlib.colors import to_rgb

        if len(set(to_rgb(color))) > 1:
            return {**bar_style, "color": BAR_STYLE["color"]}
    return dict(bar_style)


def styled(value: Any, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """The look an ``error_bar_style=`` argument asks for: its keywords,
    checked, over those of `base`

    :param value: a dict of :data:`BAR_KEYWORDS`, or ``None``; its color
        is any Matplotlib takes, or ``"match"`` for the points' own
    :param base: the style it changes; ``None`` for the setting's
    :raises TypeError: if it isn't a dict
    :raises ValueError: if it has another keyword, or a value Matplotlib
        doesn't take
    """
    base = _setting() if base is None else base
    if not value:
        return dict(base)
    try:
        given = dict(value)
    except (TypeError, ValueError):
        raise TypeError("error_bar_style is a dict of Matplotlib keywords, such as "
                        f"{{'color': 'red', 'linewidth': 2}}, not {value!r}") from None
    if wrong := [key for key in given if key not in BAR_KEYWORDS]:
        raise ValueError(f"error_bar_style takes {', '.join(BAR_KEYWORDS)}, not {', '.join(map(str, wrong))}")
    if given != BAR_STYLE:
        from matplotlib.lines import Line2D

        try:
            Line2D([], [], **{key: v for key, v in given.items() if (key, v) != ("color", MATCH)})
        except (TypeError, ValueError) as error:
            raise ValueError(f"error_bar_style: {error}") from None
    return {**base, **given}


# ----------------------------------------------------- what a point's values share


def _covariance(a: Spread | None, b: Spread | None, shape: tuple) -> np.ndarray:
    """The covariance of two arrays of `shape`, element by element, from
    the causes their uncertainties share"""
    total = np.zeros(shape)
    if a is None or b is None:
        return total
    for cause, change in a.shared.items():
        if cause in b.shared:
            total = total + change*b.shared[cause]
    for cause, index, change in a.own:
        for other, there, its in b.own:
            if other == cause:
                total = total + change*its*((index == there) & (index >= 0))
    for one, other in ((a, b), (b, a)):
        # an array whose elements each have an uncertainty of their own, against values worked
        # out from those elements one at a time
        for cause, index, change in one.own:
            for shared, its in other.shared.items():
                key = shared.key
                if isinstance(key, tuple) and len(key) == 2 and key[0] == cause.key:
                    total = total + np.where(index == key[1], change*its, 0.0)
    return total


def _number_of_causes(spread: Spread | None) -> int:
    return 0 if spread is None else len(spread.causes())


def _x_leads(x: Spread | None, y: Spread | None) -> bool:
    """Whether y is taken to follow x, and not x to follow y

    A value has the causes of the values it's worked out from, and its
    own: the entropy found from a pressure is uncertain in the pressure
    and in the equation of state. So the value with fewer causes is the
    one the other follows. With as many each, x follows y, as entropy
    follows temperature on a T-s diagram.
    """
    return 0 < _number_of_causes(x) < _number_of_causes(y)


def _size(spread: Spread | None, shape: tuple) -> np.ndarray:
    return np.zeros(shape) if spread is None else np.broadcast_to(spread.size(), shape).astype(float)


def moves(x: Spread | None, y: Spread | None, shape: tuple, how: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """The two bars of each point, as how far each reaches from the point
    in x and in y: ``[(dx, dy), (dx, dy)]``, arrays of `shape`

    :param x: the spread of the points' x values, ``None`` if they're exact
    :param y: the spread of their y values
    :param shape: the shape of both
    :param how: ``"cross"`` for a level and an upright bar; otherwise the
        pair described in the module's text, the leaning one first
    """
    u_x, u_y, none = _size(x, shape), _size(y, shape), np.zeros(shape)
    if how == "cross":
        return [(u_x, none), (none, u_y)]
    shared = _covariance(x, y, shape)

    def split(leader, follower):
        """How far the follower goes with the leader, and what's left in it"""
        along = np.divide(shared, leader, out=np.zeros(shape), where=leader > 0)
        left = np.sqrt(np.maximum(np.square(follower) - np.square(along), 0.0))
        return along, np.where(left < _ROUNDING*follower, 0.0, left)

    if _x_leads(x, y):
        along, left = split(u_x, u_y)
        return [(u_x, along), (none, left)]
    along, left = split(u_y, u_x)
    return [(along, u_y), (left, none)]


def _middle(draws: np.ndarray | None, shape: tuple) -> np.ndarray:
    """How far the middle of each value's interval is from the value: 0
    unless it was found by Monte Carlo, from these `draws`, and isn't even
    about it"""
    found = np.zeros(shape)
    if draws is not None:
        for index, ends in np.ndenumerate(_monte_carlo.uneven(draws, shape)):
            if ends is not None:
                found[index] = (ends[0] + ends[1])/2
    return found


def _outlines(x, y, bars, how, middles) -> tuple[np.ndarray, np.ndarray]:
    """The points of one line that draws every bar, or every ellipse, with
    a gap (nan) after each

    :param middles: how far the middle of each point's interval is from
        the point, in x and in y
    """
    gap = np.full(x.shape, np.nan)
    if how == "cross":  # each bar goes through the point
        none = np.zeros(x.shape)
        centers = [(x + middles[0], y + none), (x + none, y + middles[1])]
    else:
        x, y = x + middles[0], y + middles[1]
        centers = [(x, y), (x, y)]
    if how == "ellipse":
        (dx, dy), (ex, ey) = bars
        some = (dx != 0) | (dy != 0) | (ex != 0) | (ey != 0)
        x, y, gap = x[some], y[some], gap[some]
        sin, cos = np.sin(_AROUND), np.cos(_AROUND)
        across = x[:, None] + dx[some, None]*sin + ex[some, None]*cos
        up = y[:, None] + dy[some, None]*sin + ey[some, None]*cos
        return (np.column_stack([across, gap]).ravel(), np.column_stack([up, gap]).ravel())
    parts = []
    for (dx, dy), center in zip(bars, centers):
        some = (dx != 0) | (dy != 0)
        parts.append([np.column_stack([at[some, None] + d[some, None]*_ALONG, gap[some]]).ravel()
                      for at, d in zip(center, (dx, dy))])
    return tuple(np.concatenate([part[i] for part in parts]) for i in (0, 1))


# ------------------------------------------------------------------ drawing


class _Values:
    """The x or the y values of what was plotted: the numbers, their
    spread, and how to give numbers like them back to Matplotlib"""

    def __init__(self, plotted: Any, converted: Any) -> None:
        """
        :param plotted: the values as they were given to Matplotlib
        :param converted: the same as Matplotlib's own numbers, for
            values that aren't quantities: dates, names, plain numbers
        """
        self.quantity = None
        self.spread = None
        if _core.is_quantity(plotted) and _core.is_numeric(plotted._magnitude):
            self.quantity = plotted
            self.spread = _core.spread_of(plotted)
            converted = plotted._magnitude
        self.numbers = np.ma.filled(np.ma.asarray(converted, dtype=float), np.nan)
        if self.numbers.ndim != 1:
            if self.spread is not None:
                self.spread = self.spread.rearranged(np.ravel, (self.numbers.size,))
            self.numbers = self.numbers.ravel()

    def like(self, numbers: np.ndarray) -> Any:
        """`numbers` as quantities, where these are: Matplotlib converts
        them again if the axis is given other units"""
        if self.quantity is None:
            return numbers
        return self.quantity.__class__(numbers, self.quantity._units)


def draw(ax: Axes, x: _Values, y: _Values, how: str, look: dict[str, Any], *, color: Any, zorder: float,
         curve: bool = False, step: str | None = None, transform: Any = None) -> None:
    """Draw the error bars of points, or the band of a curve

    :param how: one of :data:`STYLES`
    :param look: how the bars look, from :func:`styled`
    :param color: the points' or the curve's color
    :param zorder: theirs; what's drawn here goes behind it, so a bar
        shorter than its marker doesn't show
    :param curve: ``True`` for a band
    :param step: how a curve drawn in steps goes, as ``fill_between``
        takes it
    :param transform: the line's own, where it isn't in the axes' data
    """
    if how == "hide" or (x.spread is None and y.spread is None) or x.numbers.shape != y.numbers.shape:
        return
    if curve:
        _band(ax, x, y, color=color, zorder=zorder - 0.1, step=step)
        return
    from matplotlib.lines import Line2D

    shape = x.numbers.shape
    middles = [_middle(None if each.spread is None else _monte_carlo.shown(each.spread, shape), shape)
               for each in (x, y)]
    across, up = _outlines(x.numbers, y.numbers, moves(x.spread, y.spread, shape, how), how, middles)
    if not np.any(np.isfinite(across) & np.isfinite(up)):
        return
    if look.get("color") == MATCH:
        look = {**look, "color": color}
    bars = Line2D([], [], zorder=zorder - 0.1, label="_error bars", solid_capstyle="butt", marker="None",
                  **{"linestyle": "-", **look})
    bars.set_data(x.like(across), y.like(up))
    if transform is not None:
        bars.set_transform(transform)
    ax.add_line(bars)


def _band(ax, x, y, *, color, zorder, step):
    """The band of a curve: how far the curve itself may be off

    An error that moves a point along the curve leaves the curve where it
    is, so what counts is each point's change across it: in y at a fixed
    x, or in x at a fixed y for a curve that goes up and down but not back
    across. A curve that doubles back both ways has no such band.
    """
    good = np.isfinite(x.numbers) & np.isfinite(y.numbers)
    if np.count_nonzero(good) < 2:
        return

    def goes_one_way(numbers):
        steps = np.diff(numbers[good])
        return np.any(steps) and (np.all(steps >= 0) or np.all(steps <= 0))

    if goes_one_way(x.numbers):
        along, across, fill = x, y, ax.fill_between
    elif goes_one_way(y.numbers):
        along, across, fill = y, x, ax.fill_betweenx
    else:
        return
    shape = x.numbers.shape
    slope, middle = np.zeros(shape), across.numbers
    if along.spread is not None:
        with np.errstate(all="ignore"):
            slope = np.full(shape, np.nan)
            slope[good] = np.gradient(across.numbers[good], along.numbers[good])
        slope = np.where(np.isfinite(slope), slope, 0.0)
    if any(map(_monte_carlo.has_draws, (along.spread, across.spread))):
        # how far each trial's point is off the curve
        off = _monte_carlo.draws_of(across.spread, shape) - slope*_monte_carlo.draws_of(along.spread, shape)
        half, middle = np.broadcast_to(_monte_carlo.size(off), shape), middle + _middle(off, shape)
    else:
        variance = (np.square(_size(across.spread, shape)) - 2.0*slope*_covariance(along.spread, across.spread, shape)
                    + np.square(slope*_size(along.spread, shape)))
        half = np.sqrt(np.maximum(variance, 0.0))
    if not np.any(half[good] > _ROUNDING*np.max(np.abs(across.numbers[good]))):
        return
    fill(along.like(along.numbers), across.like(middle - half), across.like(middle + half),
         facecolor=color, edgecolor="none", zorder=zorder, step=step, label="_uncertainty", **BAND)


def _of_line(ax, line, how, look):
    """The error bars or the band of a line ``Axes.plot`` just drew"""
    plotted = line.get_data(orig=True)
    if _core.spread_of(plotted[0]) is None and _core.spread_of(plotted[1]) is None:
        return
    marked = line.get_marker() not in (None, "None", "none", " ", "", ",")
    lined = line.get_linestyle() not in (None, "None", "none", " ", "")
    if not (marked or lined):
        return
    x, y = (_Values(values, numbers) for values, numbers in zip(plotted, line.get_data(orig=False)))
    draw(ax, x, y, how, look, color=line.get_color(), zorder=line.get_zorder(),
         # markers on some of the points only (markevery=) mark a curve
         curve=lined and not (marked and line.get_markevery() is None),
         step=_STEPS.get(line.get_drawstyle()), transform=line.get_transform())


def _of_scatter(ax, x, y, points, how, look):
    """The error bars of the points ``Axes.scatter`` just drew"""
    if _core.spread_of(x) is None and _core.spread_of(y) is None:
        return
    converted = points.get_offsets()
    colors = points.get_facecolor() if len(points.get_facecolor()) else points.get_edgecolor()
    one_color = points.get_array() is None and len(colors) == 1
    draw(ax, _Values(x, converted[:, 0]), _Values(y, converted[:, 1]), how, look,
         color=tuple(colors[0][:3]) if one_color else "gray", zorder=points.get_zorder())


def of_point(ax: Axes, x: Any, y: Any, mark: Line2D, how: str, look: dict[str, Any]) -> None:
    """Draw the error bars of one point of a property diagram, whose axes
    have plain numbers in the units of `x` and `y`

    :param x: its x value, a quantity
    :param y: its y value, a quantity
    :param mark: the line that marks it
    :param how: one of :data:`STYLES`
    :param look: how the bars look, from :func:`styled`
    """
    if how != "hide" and _core.tracking():
        _quietly(_point, ax, x, y, mark, how, look)


def _point(ax, x, y, mark, how, look):
    values = [_Values(np.atleast_1d(value), None) for value in (x, y)]
    for value in values:
        value.quantity = None  # its numbers are already the axis's
    draw(ax, *values, how, look, color=mark.get_color(), zorder=mark.get_zorder())


# ----------------------------------------------------------------- Matplotlib


def _gathered(value: Any) -> Any:
    """A list of quantities as one quantity, an array of them, which
    Matplotlib can plot; anything else as it is"""
    if type(value) in (list, tuple) and value and all(_core.is_quantity(v) for v in value):
        from ._broadcast import as_array

        together = as_array(value)
        spreads = [_core.spread_of(v.to(together.units)) for v in value]
        return _core.attach(together, _core.gathered(spreads, (len(value),)))
    return value


def _quietly(function, *args):
    """Draw what goes with a plot: an uncertainty never stops one"""
    try:
        function(*args)
    except Exception as error:
        logger.debug("the error bars of a plot couldn't be drawn: %s", error, exc_info=True)


def install(axes: ModuleType) -> None:
    """Have ``Axes.plot`` and ``Axes.scatter`` draw the uncertainty of the
    quantities they plot, and take ``error_bars=`` and
    ``error_bar_style=``

    :param axes: the module ``matplotlib.axes``
    """
    Axes = axes.Axes
    if getattr(Axes.plot, "_kj_error_bars", False):
        return
    original_plot, original_scatter = Axes.plot, Axes.scatter

    def drawn(ax, how):
        return how != "hide" and _core.tracking() and ax.name != "3d"

    @functools.wraps(original_plot)
    def plot(self, *args: Any, error_bars: str | bool | None = None, error_bar_style: dict[str, Any] | None = None,
             **kwargs: Any) -> list[Line2D]:
        how, look = asked(error_bars), styled(error_bar_style)
        lines = original_plot(self, *map(_gathered, args), **kwargs)
        if drawn(self, how):
            for line in lines:
                _quietly(_of_line, self, line, how, look)
        return lines

    @functools.wraps(original_scatter)
    def scatter(self, x: Any, y: Any, *args: Any, error_bars: str | bool | None = None,
                error_bar_style: dict[str, Any] | None = None, **kwargs: Any) -> PathCollection:
        how, look = asked(error_bars), styled(error_bar_style)
        x, y = _gathered(x), _gathered(y)
        points = original_scatter(self, x, y, *args, **kwargs)
        if drawn(self, how):
            _quietly(_of_scatter, self, x, y, points, how, look)
        return points

    plot._kj_error_bars = scatter._kj_error_bars = True
    Axes.plot, Axes.scatter = plot, scatter
