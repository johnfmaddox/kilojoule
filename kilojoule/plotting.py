"""
    plotting
    ~~~~~~~~
    Property-diagram plotting for thermodynamic states and processes.
    See :class:`PropertyPlot` for the main entry point.
"""

from __future__ import annotations

from .common import (
    preferred_units_from_type,
    preferred_units_from_symbol,
    input_units_from_type,
    invert_dict,
    predefined_unit_types,
    OutOfRangeWarning,
)
from .units import ureg, Quantity, units_text, substance_subscripts_text
from ._lazy import pyplot as plt, call_after_import
from . import _error_bars
from ._uncertainty import _digits
from ._logging import verbose_logging
from .references import _sources
from IPython.display import display as mpldisplay
from IPython.display import clear_output, HTML
import numpy as np
import base64
import io
import html as _html
import logging
import warnings
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.text import Annotation, Text

logger = logging.getLogger(__name__)


def _configure_matplotlib(matplotlib):
    """kilojoule's matplotlib defaults, plus pint's unit support for plotting
    Quantities. Runs once, when matplotlib is first imported (by kilojoule's
    lazy `plt` or by the user's own import), so importing kilojoule doesn't
    load matplotlib.

    :param matplotlib: the just-imported `matplotlib` package
    """
    rc = matplotlib.rcParams
    rc["figure.figsize"] = [6 * 2, 4 * 2]
    rc["figure.dpi"] = 100  # 200 e.g. is really fine, but slower
    # matplotlib's own default (10pt) reads small on a figure this large once
    # it's shrunk to fit a PDF page -- axis labels, tick labels, legends, and
    # titles all scale off this (via the 'medium'/'large'/etc. relative sizes
    # their own rcParams default to), so bumping it here raises all of them
    # consistently rather than needing a fontsize= kwarg at every call site.
    rc["font.size"] = 14
    import matplotlib.style

    matplotlib.style.use("seaborn-v0_8-white")
    ureg.setup_matplotlib(True)
    # then the notebook's own settings, kilojoule.params["matplotlib"]
    from kilojoule._params import _apply_matplotlib

    _apply_matplotlib(matplotlib)


call_after_import("matplotlib", _configure_matplotlib)
# plotted quantities with an uncertainty get error bars
call_after_import("matplotlib.axes", _error_bars.install)

n_points_default = 100


def _solid(kwargs):
    """`kwargs` for a line, solid if they give it a color and no line
    style: Matplotlib would take its dashes, but not its color, from the
    cycle of line styles that ``display.no_color`` sets"""
    if {"color", "c"} & set(kwargs) and not {"linestyle", "ls"} & set(kwargs):
        return {**kwargs, "linestyle": "-"}
    return kwargs


def _property_name(symb):
    """Human-readable name for a property symbol, e.g. ``"T"`` ->
    ``"Temperature"``, ``"s"`` -> ``"Specific Entropy"`` -- looked up from
    the same symbol -> type mapping :func:`~kilojoule.common.preferred_units_from_symbol`
    uses; falls back to `symb` itself, unchanged, if it's not in that mapping.

    :param symb: property symbol, e.g. `"T"`
    :returns: title-cased type name, or `symb` unchanged if not recognized
    """
    name = predefined_unit_types.get(symb)
    return name.title() if name else symb

labelprops_default = dict(
    rotation_mode="anchor",
    horizontalalignment="center",
    verticalalignment="bottom",
    size="12",  # state-point labels (e.g. "1", "2") -- set explicitly
    # rather than inheriting plt.rcParams["font.size"], so scaled to match
)

gridlineprops_default = dict(linewidth=0.25, color="gray", linestyle=(0, (5, 10)))

arrowprops_default = dict(
    arrowstyle="fancy",
)

pointprops_default = dict(markersize=4)

# Class Plot:
#     """ """
#     def __init__(
#         self,
#         x=None,
#         y=None,
#         x_units=None,
#         y_units=None,
#         unit_system=None,
#         subplot=None,
#         log_x=False,
#         log_y=False,
#         fig=None,
#         **kwargs
#     )
#         if fig is None:
#             self.fig = plt.figure()
#         else:
#             self.fig = fig
    
    


def _same(begin_state, end_state, symbol):
    """Whether two states both have `symbol` and it's the same"""
    try:
        return symbol in begin_state and symbol in end_state and begin_state[symbol] == end_state[symbol]
    except Exception:  # values that can't be compared
        return False


def _without_uncertainty(method):
    """`method`, run with no uncertainty followed: a
    diagram evaluates hundreds of states for its lines, and what it draws
    needs none"""
    import functools

    from ._uncertainty._core import untracked

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with untracked():
            return method(*args, **kwargs)

    return wrapper


def _without_range_warnings(method):
    """`method`, run with no :class:`~kilojoule.common.OutOfRangeWarning`:
    a line runs to the edge of the axes, which can be past the end of the
    fluid's data, and each of its points there would warn"""
    import functools

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OutOfRangeWarning)
            return method(*args, **kwargs)

    return wrapper


class PropertyPlot:
    """A property diagram of a fluid, such as T-s or p-v

    A fluid's ``property_diagram()`` makes one, and so do its short forms.
    States, processes and lines of constant property go on it::

        Ts = water.Ts_diagram()
        Ts.plot_state(kj.states[1])
        Ts.plot_process(kj.states[1], kj.states[2], path="isentropic")
        Ts.show()

    It's a Matplotlib figure: ``Ts.ax`` and ``Ts.fig`` are its axes and
    its figure, for anything these methods don't do.

    :param x: the property across the bottom, by name: ``"s"``
    :param y: the property up the side, by name: ``"T"``
    :param x_units: the units of `x` (default: the unit system's)
    :param y_units: the units of `y` (default: the unit system's)
    :param property_table: the property object that looks up the values,
        such as ``water``
    :param saturation: ``True`` draws the saturation lines right away
    :param unit_system: the unit system that gives the axes their units,
        by name: ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (default: the property object's)
    :param fig: a Matplotlib figure to draw in (default: a new one)
    :param subplot: where in `fig` to draw, as ``(rows, columns, index)``
        (default: the whole figure)
    :param log_x: ``True`` for a logarithmic x axis
    :param log_y: ``True`` for a logarithmic y axis
    :param caption: the caption :meth:`show` puts under the figure, which
        is also the picture's description for a screen reader (default:
        the two properties and the fluid, such as "Temperature-Specific
        Entropy Diagram for Water")
    :param error_bars: how the uncertainty of the points on it is drawn:
        ``"leaning"``, ``"cross"``, ``"ellipse"`` or ``"hide"``, or
        ``False`` for none (default: the setting ``display.error_bars``)
    :param error_bar_style: how the bars look, as Matplotlib keywords:
        ``{"color": "red", "linewidth": 2}``, with the color ``"match"``
        for the points' own (default: the setting
        ``display.error_bar_style``, gray)
    :param **kwargs: not used
    """

    def __init__(
        self,
        x: str | None = None,
        y: str | None = None,
        x_units: str | None = None,
        y_units: str | None = None,
        property_table: Any = None,
        saturation: bool = False,
        unit_system: str | None = None,
        fig: Figure | None = None,
        subplot: tuple[int, int, int] | None = None,
        log_x: bool = False,
        log_y: bool = False,
        caption: str | None = None,
        error_bars: str | bool | None = None,
        error_bar_style: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        # says so now if one of them can't be used
        _error_bars.asked(error_bars), _error_bars.styled(error_bar_style)
        self.error_bars = error_bars
        self.error_bar_style = error_bar_style
        self.props = property_table
        self.fluid = self.props.fluid
        self.unit_system = unit_system or self.props.unit_system
        self.props.unit_system = self.unit_system
        self.x_symb = x
        self.y_symb = y
        self.caption = caption
        # a temperature axis is in the unit temperatures are shown in
        self.x_units = x_units or input_units_from_type(
            predefined_unit_types[self.x_symb], self.unit_system
        )
        self.y_units = y_units or input_units_from_type(
            predefined_unit_types[self.y_symb], self.unit_system
        )
        if x == "T" and y == "omega":
            self.psychrometric = True
        else:
            self.psychrometric = False
        # matplotlib (and pint's unit support for it) is set up by
        # _configure_matplotlib when it is first imported, by plt.figure() here
        if fig is None:
            self.fig = plt.figure()
        else:
            self.fig = fig
        _sources.record_software("Matplotlib", "plots")
        # Take over how this figure displays itself -- IPython/matplotlib's
        # inline backend checks an object's own `_ipython_display_` before
        # any registered type-based formatter (the one that shows a plain
        # Figure as an uncaptioned image), so this applies the exact same
        # captioned rendering as an explicit show() call even when the
        # user never calls it -- e.g. just leaving the figure open at the
        # end of a cell, which the inline backend auto-displays on its
        # own. See :meth:`_auto_display`.
        self.fig._ipython_display_ = self._auto_display
        if subplot is None:
            self.ax = self.fig.add_subplot(1, 1, 1)
        else:
            self.ax = self.fig.add_subplot(*subplot)
        self.ax.set_ylabel(
            f"${self.y_symb}$ [$\\mathrm{{{Quantity(1,self.y_units).units:~L}}}$]"
        )
        self.ax.set_xlabel(f"${self.x_symb}$ [{units_text(self.x_units)}]")
        if log_x:
            self.ax.set_xscale("log")
        if log_y:
            self.ax.set_yscale("log")
        self.ax.spines["right"].set_visible(False)
        self.ax.spines["top"].set_visible(False)
        # if the fluid is a real-fluid, define triple point and critical point
        if hasattr(self.props, "T_triple"):
            self._real_fluid_config()
        # plot saturation lines if specified
        if saturation:
            self.plot_saturation_lines()

    def _real_fluid_config(self):
        """Copy triple/critical point properties from `self.props` for use by
        :meth:`plot_saturation_lines`, :meth:`plot_triple_point`, and
        :meth:`plot_critical_point`"""
        self.T_triple = self.props.T_triple
        self.p_triple = self.props.p_triple
        self.T_critical = self.props.T_critical
        self.p_critical = self.props.p_critical

    def _real_fluid_only(self, what):
        """Raise ``ValueError`` for `what` ("critical point") on the diagram
        of a fluid that has none: an ideal gas, or humid air"""
        if not hasattr(self, "T_triple"):
            raise ValueError(
                f"this diagram of {self.fluid} has no {what}: only a real fluid's diagram, from "
                f"kj.realfluid.Properties(), does (an ideal gas doesn't change phase)"
            )

    def _merge_line2D_list(self, line_list):
        """Concatenate a list of `Line2D` objects' data into the first one

        :param line_list: a `Line2D`, or a list of `Line2D` objects to merge (e.g.
            the multi-segment result of :meth:`_plot_iso_wrapper` when a line
            crosses the saturation dome)
        :returns: a single `Line2D` with the concatenated data (or `line_list`
            unchanged if it was not a list)
        """
        if isinstance(line_list, list):
            xdata = np.array([])
            ydata = np.array([])
            for l in line_list:
                xdata = np.append(xdata, l.get_xdata())
                ydata = np.append(ydata, l.get_ydata())
            line = line_list[0]
            line.set_xdata(xdata)
            line.set_ydata(ydata)
            return line
        else:
            return line_list

    def _trim_line2D_data(self, line, axis_lim, extend=True):
        """Drop the points at a line's ends that fall outside the given axis limits

        :param line: a `Line2D` (or list of `Line2D`, merged via :meth:`_merge_line2D_list`)
        :param axis_lim: `[xmin, xmax, ymin, ymax]` (magnitudes or Quantities)
        :param extend: keep one extra point at each end, so the trimmed
            line still reaches the axis edges (Default value = True)
        :returns: the same `Line2D`, mutated in place with the trimmed data
        """
        line = self._merge_line2D_list(line)
        xdata = line.get_xdata()
        ydata = line.get_ydata()
        for i, val in enumerate(axis_lim):
            if isinstance(val, Quantity):
                axis_lim[i] = val.magnitude
        if isinstance(xdata, Quantity):
            xdata = xdata.magnitude
        if isinstance(ydata, Quantity):
            ydata = ydata.magnitude
        ind = np.where(
            np.logical_and(
                np.logical_and(
                    np.logical_and(xdata >= axis_lim[0], xdata <= axis_lim[1]),
                    ydata >= axis_lim[2],
                ),
                ydata <= axis_lim[3],
            )
        )
        if extend:
            maxind = len(xdata) - 2
            ind2 = np.array([])
            for i in ind[0]:
                if i > 0:
                    ind2 = np.append(ind2, i - 1)
                ind2 = np.append(ind2, i)
                if i < maxind:
                    ind2 = np.append(ind2, i + 1)
            ind = np.unique(ind2.astype(int))
        else:
            ind = ind[0]
        if len(ind):
            # a line that leaves the limits and comes back keeps the points
            # between, or it would be drawn straight across the gap
            ind = np.arange(ind[0], ind[-1] + 1)
        line.set_xdata(xdata[ind])
        line.set_ydata(ydata[ind])
        return line

    def _line_pos(self, line, pos=None, xcoor=None, ycoor=None, **kwargs):
        """Locate a point (and its immediate neighbor) along a line, used to
        anchor and orient arrows/labels

        Positions are measured as the line appears on screen, so on a log
        axis `pos` = 0.5 falls halfway across the decades the line spans, and
        a two-point line (which matplotlib draws straight on screen, whatever
        the axis scales) is located along that straight segment.

        :param line: a `Line2D` (or list of `Line2D`, merged via :meth:`_merge_line2D_list`)
        :param pos: fractional position (0-1) across the axis the line spans
            more of on screen; used when `xcoor`/`ycoor` are not given
            (Default value = None, treated as 0.5)
        :param xcoor: locate the nearest point to this x data coordinate instead of `pos` (Default value = None)
        :param ycoor: locate the nearest point to this y data coordinate instead of `pos` (Default value = None)
        :param **kwargs:
        :returns: `(ax, x1, y1, x2, y2)` -- the line's Axes and two adjacent
            data points bracketing the located position
        """
        line = self._merge_line2D_list(line)
        if pos is None:
            pos = 0.5
        ax = line.axes
        xdata = line.get_xdata()
        if isinstance(xdata, Quantity):
            xdata = xdata.magnitude
        ydata = line.get_ydata()
        if isinstance(ydata, Quantity):
            ydata = ydata.magnitude
        points = np.column_stack([xdata, ydata]).astype(float)
        if len(points) < 2:
            raise ValueError(
                f"an arrow or label needs a line of at least two points, and this "
                f"one has {len(points)}; if no points along it could be calculated, "
                f"plot it again with verbose=True to see why"
            )
        # data -> fraction of the way across each axis (0 to 1), through the
        # axis scales, so a log axis counts decades
        ax.get_xlim()  # applies any autoscaling matplotlib has put off, on both axes
        to_axes = ax.transScale + ax.transLimits
        if len(points) == 2:
            # fill in the straight segment matplotlib draws between the two points
            ends = to_axes.transform(points)
            points = to_axes.inverted().transform(np.linspace(ends[0], ends[1], 101))
        xdata, ydata = points.T
        if xcoor is not None:
            start_ind = np.argmin(np.absolute(xdata - xcoor))
        elif ycoor is not None:
            start_ind = np.argmin(np.absolute(ydata - ycoor))
        else:
            across_x, across_y = to_axes.transform(points).T
            if abs(across_x[-1] - across_x[0]) > abs(across_y[-1] - across_y[0]):
                across = across_x
            else:
                across = across_y
            target = across[0] + pos * (across[-1] - across[0])
            start_ind = np.argmin(np.absolute(across - target))
        end_ind = start_ind + 1
        if end_ind >= len(xdata):
            start_ind, end_ind = -2, -1
        return ax, xdata[start_ind], ydata[start_ind], xdata[end_ind], ydata[end_ind]

    def _plot_straight_line(self, **kwargs):
        """Plot a straight line between two points given as Quantities

        :param x1: x-coordinate of the first point (Quantity, required keyword)
        :param y1: y-coordinate of the first point (Quantity, required keyword)
        :param x2: x-coordinate of the second point (Quantity, required keyword)
        :param y2: y-coordinate of the second point (Quantity, required keyword)
        :param **kwargs: passed through to `Axes.plot`
        :returns: the list of `Line2D` returned by `Axes.plot`
        """
        x1 = kwargs.pop("x1")
        x2 = kwargs.pop("x2")
        y1 = kwargs.pop("y1")
        y2 = kwargs.pop("y2")
        return self.ax.plot(
            [x1.to(self.x_units).magnitude, x2.to(self.x_units).magnitude],
            [y1.to(self.y_units).magnitude, y2.to(self.y_units).magnitude],
            **_solid(kwargs),
        )

    def text(self, x: float, y: float, s: str, axcoor: bool = False, **kwargs: Any) -> Text:
        """Put text on the diagram::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.text(4, 500, "liquid and vapor")        # at s = 4, T = 500, in the axes' units
            Ts.text(0.05, 0.9, "water", axcoor=True)   # near the top left corner

        :param x: where it goes across, in the x axis's units
        :param y: where it goes up, in the y axis's units
        :param s: the text
        :param axcoor: ``True`` reads `x` and `y` as fractions of the
            axes, from 0 to 1, not as values
        :param **kwargs: passed on to Matplotlib's ``Axes.text``
        :returns: the text Matplotlib made
        """
        if axcoor:
            trans = self.ax.transAxes
        else:
            trans = self.ax.transData
        return self.ax.text(x, y, s, transform=trans, **kwargs)

    def plot(self, *args: Any, **kwargs: Any) -> list[Line2D]:
        """Draw a line of your own on the diagram, as Matplotlib's
        ``Axes.plot`` does::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot([2, 7], [450, 450], "r--")   # dashed, in red: T = 450 from s = 2 to
                                                 # s = 7, in the axes' units

        :param *args: the x values, the y values and a format, as
            ``Axes.plot`` takes them
        :param **kwargs: passed on to ``Axes.plot``; ``error_bars=`` and
            ``error_bar_style=`` as :meth:`plot_point` takes them
        :returns: the lines Matplotlib drew
        """
        kwargs.setdefault("error_bars", self.error_bars)
        kwargs["error_bar_style"] = self._bars_look(kwargs.get("error_bar_style"))
        return self.ax.plot(*args, **kwargs)

    def annotate(self, *args: Any, **kwargs: Any) -> Annotation:
        """Put a note on the diagram, with an arrow if you ask for one, as
        Matplotlib's ``Axes.annotate`` does::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.annotate("critical point", xy=(4.41, 647), xytext=(6, 660),
                        arrowprops={"arrowstyle": "->"})
            # the note at s = 6, T = 660 K, with an arrow to the top of the dome

        :param *args: the text and where it points, as ``Axes.annotate``
            takes them
        :param **kwargs: passed on to ``Axes.annotate``
        :returns: the note Matplotlib made
        """
        return self.ax.annotate(*args, **kwargs)

    @property
    def xlim(self) -> tuple[float, float]:
        """Current x-axis limits, as returned by `Axes.get_xlim`"""
        return self.ax.get_xlim()

    @property
    def ylim(self) -> tuple[float, float]:
        """Current y-axis limits, as returned by `Axes.get_ylim`"""
        return self.ax.get_ylim()

    def _bars_look(self, error_bar_style):
        """How the error bars of one plot look: its own style, over the
        diagram's, over the setting's"""
        return _error_bars.styled(error_bar_style, _error_bars.styled(self.error_bar_style))

    def plot_point(
        self,
        x: Quantity,
        y: Quantity,
        *args: Any,
        marker: str = "o",
        color: str = "black",
        label: str | None = None,
        label_loc: str = "north",
        offset: float = 5,
        pointprops: dict = {},
        labelprops: dict = {},
        gridlines: bool = False,
        xgridline: bool = False,
        ygridline: bool = False,
        gridlineprops: dict = {},
        error_bars: str | bool | None = None,
        error_bar_style: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Annotation:
        """Mark a point on the diagram, with a label and with lines to the
        axes if you ask for them::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            p_1 = Quantity(1, "MPa")
            s_g = water.specific_entropy(pressure=p_1, quality=1)   # 6.585 kJ/(kg K)
            T_sat = water.temperature(pressure=p_1, quality=1)      # 453.03 K
            Ts.plot_point(s_g, T_sat, label="saturated vapor at 1 MPa", label_loc="east",
                          gridlines=True)

        A point whose values have an uncertainty gets error bars. They
        lean where one value follows the other: a saturated state's lie
        along the saturation line.

        :param x: where it goes across, as a quantity
        :param y: where it goes up, as a quantity
        :param *args: passed on to Matplotlib's ``Axes.plot``
        :param marker: the mark, as Matplotlib names it
        :param color: the mark's color
        :param label: the label (default: none)
        :param label_loc: which side of the point the label goes, as a
            compass direction: ``"north"``, ``"south east"``
        :param offset: how far the label is from the point, in points
        :param pointprops: how the mark is drawn, as Matplotlib keywords
        :param labelprops: how the label is drawn, as keywords of
            Matplotlib's ``Axes.annotate``, such as ``ha`` and ``va``
        :param gridlines: ``True`` draws a line from the point to each
            axis
        :param xgridline: ``True`` draws a line from the point down to the
            x axis
        :param ygridline: ``True`` draws a line from the point across to
            the y axis
        :param gridlineprops: how those lines are drawn, as Matplotlib
            keywords
        :param error_bars: how the point's uncertainty is drawn:
            ``"leaning"`` for bars along the ways the point can move,
            ``"cross"`` for a level and an upright bar, ``"ellipse"``, or
            ``"hide"`` or ``False`` for none (default: the diagram's)
        :param error_bar_style: how the bars look, as Matplotlib keywords:
            ``color``, ``linewidth``, ``linestyle`` and ``alpha``; the
            color ``"match"`` is the point's own (default: the diagram's)
        :param **kwargs: passed on to ``Axes.plot``, for the mark
        :returns: the label Matplotlib made
        """
        how = _error_bars.asked(self.error_bars if error_bars is None else error_bars)
        look = self._bars_look(error_bar_style)
        pointprops = {**pointprops_default, **pointprops}
        labelprops = {**labelprops_default, **labelprops}
        gridlineprops = {**gridlineprops_default, **gridlineprops}
        x_value, y_value = x.to(self.x_units), y.to(self.y_units)
        x, y = x_value.magnitude, y_value.magnitude
        mark, *_ = self.ax.plot(x, y, *args, marker=marker, color=color, **kwargs)
        _error_bars.of_point(self.ax, x_value, y_value, mark, how, look)
        ha = "center"
        va = "center"
        xytext = [0, 0]
        if label is not None:
            if "north" in label_loc:
                xytext[1] = offset
                va = "bottom"
            elif "south" in label_loc:
                xytext[1] = -offset
                va = "top"
            if "east" in label_loc:
                xytext[0] = offset
                ha = "left"
            elif "west" in label_loc:
                xytext[0] = -offset
                ha = "right"
        ha = labelprops.pop("ha", ha)
        va = labelprops.pop("va", va)
        point = self.ax.annotate(
            label,  # this is the text
            (x, y),  # this is the point to label
            **labelprops,
            textcoords="offset points",  # how to position the text
            xytext=xytext,  # distance from text to points (x,y)
            ha=ha,  # horizontal alignment can be left, right or center
            va=va,  # vertical alignment can be top, bottom, or middle
        )
        if gridlines:
            xgridline = ygridline = True
        if xgridline:
            self.ax.plot([x, x], [y, self.ax.get_ylim()[0]], **gridlineprops)
        if ygridline:
            self.ax.plot([x, self.ax.get_xlim()[0]], [y, y], **gridlineprops)
        return point

    def plot_state(self, state_dict: Mapping[str, Any], *args: Any, pointprops: dict = {}, **kwargs: Any) -> None:
        """Mark a state on the diagram, labeled with its name::

            Ts.plot_state(kj.states[3])
            Ts.plot_state(kj.states[3], label="turbine inlet", label_loc="north east")

        :param state_dict: the state, as the states table gives it:
            ``kj.states[3]``
        :param *args: passed on to :meth:`plot_point`
        :param pointprops: how the mark is drawn, as Matplotlib keywords
        :param **kwargs: passed on to :meth:`plot_point`: ``label=`` for
            another label, ``label_loc=`` for where it goes,
            ``error_bars=`` and ``error_bar_style=`` for how its
            uncertainty is drawn
        """
        pointprops = {**pointprops, **pointprops_default}
        x = state_dict[self.x_symb]
        y = state_dict[self.y_symb]
        _sources.used_all((x, y))  # drawn on a diagram: used
        if "label" not in kwargs.keys():
            kwargs["label"] = state_dict["ID"]
        self.plot_point(x, y, *args, **kwargs, **pointprops)

    def plot_states(self, key: slice | Iterable[Mapping[str, Any]], *args: Any, **kwargs: Any) -> None:
        """Mark several states on the diagram::

            water = kj.realfluid.Properties("water")
            pressure[1], quality[1] = Quantity(10, "kPa"), 0                          # saturated liquid
            pressure[2], temperature[2] = Quantity(3, "MPa"), Quantity(400, "degC")   # superheated steam
            kj.states.fix(1, water)
            kj.states.fix(2, water)
            Ts = water.Ts_diagram()
            Ts.plot_states(kj.states[1:2])   # states 1 to 2, each labeled with its name

        :param key: the states, as the states table gives them:
            ``kj.states[1:2]``, or a list of them. ``slice(1, 2)`` is
            read as ``kj.states[1:2]``
        :param *args: passed on to :meth:`plot_state` for each state
        :param **kwargs: passed on to :meth:`plot_state` for each state
        """
        if isinstance(key, slice):
            import kilojoule

            key = kilojoule.states[key]  # the notebook's states table
        for i in key:
            self.plot_state(i, *args, **kwargs)

    @verbose_logging
    @_without_uncertainty
    @_without_range_warnings
    def plot_iso_line(
        self,
        iso_symb: str | None = None,
        iso_value: Quantity | float | None = None,
        x_range: Sequence[Quantity] | None = None,
        y_range: Sequence[Quantity] | None = None,
        alt_symb: str | None = None,
        alt_range: Sequence[Quantity] | None = None,
        n_points: int = n_points_default,
        verbose: bool = False,
        pos: float | None = None,
        xcoor: float | None = None,
        ycoor: float | None = None,
        arrow: bool = False,
        arrowprops: dict = {},
        label: str | None = None,
        labelprops: dict = {},
        **kwargs: Any,
    ) -> list[Line2D]:
        """Draw a line along which one property is constant::

            Ts.plot_iso_line("x", 0.9, y_range=[T[1], T[2]], label="x = 0.9")

        Give one range to say where the line runs: `x_range` or `y_range`
        for a stretch of an axis, or `alt_range` for a stretch of a third
        property, which a line needs when it doubles back along both
        axes.

        :param iso_symb: the property held constant, by name: ``"p"``
        :param iso_value: its value
        :param x_range: the two x values the line runs between
        :param y_range: the two y values the line runs between
        :param alt_symb: a third property to run the line along, by name
        :param alt_range: the two values of `alt_symb` the line runs
            between
        :param n_points: how many points the line is drawn through
        :param verbose: ``True`` shows debugging messages, with the points
            that couldn't be looked up and were left out
        :param pos: where along the line the arrow and the label go, as a
            fraction of its length from 0 to 1
        :param xcoor: the x value to put them at, in place of `pos`
        :param ycoor: the y value to put them at, in place of `pos`
        :param arrow: ``True`` puts an arrowhead on the line
        :param arrowprops: how the arrow is drawn, as :meth:`add_arrow`
            takes it
        :param label: text to write along the line (default: none)
        :param labelprops: how the label is drawn, as :meth:`label_line`
            takes it
        :param **kwargs: passed on to Matplotlib's ``Axes.plot``
        :returns: the lines Matplotlib drew
        """
        if x_range is not None:
            if len(x_range) == 2:
                x1 = x_range[0].to(self.x_units).magnitude
                x2 = x_range[1].to(self.x_units).magnitude
                if self.ax.get_xscale() == "log":
                    x_try = Quantity(np.geomspace(x1, x2, num=n_points), self.x_units)
                else:
                    x_try = Quantity(np.linspace(x1, x2, n_points), self.x_units)
                x = np.array([])
                y = np.array([])
                for i in x_try:
                    try:
                        prop_lookup_dict = {iso_symb: iso_value, self.x_symb: i}
                        y = np.append(
                            y,
                            getattr(self.props, self.y_symb)(**prop_lookup_dict)
                            .to(self.y_units)
                            .magnitude,
                        )
                        x = np.append(x, i)
                    except Exception as e:
                        logger.debug("skipped point %s: %s", prop_lookup_dict, e)
            else:
                raise ValueError(f"x_range must have two values, not {len(x_range)}")
        elif y_range is not None:
            if len(y_range) == 2:
                y1 = y_range[0].to(self.y_units).magnitude
                y2 = y_range[1].to(self.y_units).magnitude
                if self.ax.get_yscale() == "log":
                    y_try = Quantity(np.geomspace(y1, y2, num=n_points), self.y_units)
                else:
                    y_try = Quantity(np.linspace(y1, y2, n_points), self.y_units)
                x = np.array([])
                y = np.array([])
                for i in y_try:
                    try:
                        prop_lookup_dict = {iso_symb: iso_value, self.y_symb: i}
                        x = np.append(
                            x,
                            getattr(self.props, self.x_symb)(**prop_lookup_dict)
                            .to(self.x_units)
                            .magnitude,
                        )
                        y = np.append(y, i)
                    except Exception as e:
                        logger.debug("skipped point %s: %s", prop_lookup_dict, e)
            else:
                raise ValueError(f"y_range must have two values, not {len(y_range)}")
        elif alt_range is not None:
            if len(alt_range) == 2:
                alt_units = alt_range[0].units
                alt1 = alt_range[0].to(alt_units).magnitude
                alt2 = alt_range[1].to(alt_units).magnitude
                alt = Quantity(np.linspace(alt1, alt2, n_points), alt_units)
                x = np.array([])
                y = np.array([])
                for i in alt:
                    prop_lookup_dict = {iso_symb: iso_value, alt_symb: i}
                    x = np.append(
                        x,
                        getattr(self.props, self.x_symb)(**prop_lookup_dict)
                        .to(self.x_units)
                        .magnitude,
                    )
                    y = np.append(
                        y,
                        getattr(self.props, self.y_symb)(**prop_lookup_dict)
                        .to(self.y_units)
                        .magnitude,
                    )
            else:
                raise ValueError(f"alt_range must have two values, not {len(alt_range)}")
        isoline = self.ax.plot(x, y, **_solid(kwargs))
        if arrow:
            self.add_arrow(
                line=isoline,
                pos=pos,
                xcoor=xcoor,
                ycoor=ycoor,
                arrowprops=arrowprops,
                **kwargs,
            )
        if label is not None:
            self.label_line(
                line=isoline,
                label=label,
                pos=pos,
                xcoor=xcoor,
                ycoor=ycoor,
                labelprops=labelprops,
                **kwargs,
            )
        return isoline

    @verbose_logging
    @_without_uncertainty
    def plot_isentropic_efficiency(
        self,
        begin_state: Mapping[str, Any] | None = None,
        end_state: Mapping[str, Any] | None = None,
        color: str = "black",
        n_points: int = n_points_default,
        show_reference: bool = True,
        verbose: bool = False,
        **kwargs: Any,
    ) -> list[Line2D]:
        """Draw the path of a real compression or expansion between two
        states::

            water = kj.realfluid.Properties("water")
            pressure[3], temperature[3] = Quantity(3, "MPa"), Quantity(400, "degC")   # into a turbine
            pressure[4], quality[4] = Quantity(10, "kPa"), 0.90                       # out of it
            kj.states.fix(3, water)
            kj.states.fix(4, water)
            Ts = water.Ts_diagram()
            Ts.plot_isentropic_efficiency(kj.states[3], kj.states[4])
            # the turbine's path, 85% efficient: a curve from 3 toward higher entropy at 4

        The isentropic efficiency is worked out from the two states: the
        actual change in enthalpy against the change an isentropic process
        to the same pressure would have. The path keeps that efficiency at
        each pressure between them.

        :param begin_state: the first state, as the states table gives
            it: ``kj.states[3]``
        :param end_state: the last state
        :param color: the line's color
        :param n_points: how many points the path is drawn through
        :param show_reference: not used
        :param verbose: ``True`` shows debugging messages
        :param **kwargs: passed on to Matplotlib's ``Axes.plot``
        :returns: the lines Matplotlib drew
        """
        x1 = begin_state[self.x_symb].to(self.x_units).magnitude
        x2 = end_state[self.x_symb].to(self.x_units).magnitude
        y1 = begin_state[self.y_symb].to(self.y_units).magnitude
        y2 = end_state[self.y_symb].to(self.y_units).magnitude

        si = begin_state["s"]
        pi = begin_state["p"]
        hi = begin_state["h"]
        ho = end_state["h"]
        po = end_state["p"]
        hs = getattr(self.props, "h")(p=po, s=si)
        wact = hi - ho
        logger.debug("isentropic efficiency: p_o=%s, s_i=%s", po, si)
        ws = hi - hs
        eta_s = wact / ws
        h_p = lambda p: hi - eta_s * (hi - self.props.h(p=p, s=si))

        p_array = np.linspace(pi, po, n_points)
        x = np.array([])
        y = np.array([])
        for p in p_array:
            h = h_p(p)
            prop_lookup_dict = {"h": h, "p": p}
            x = np.append(
                x,
                getattr(self.props, self.x_symb)(**prop_lookup_dict)
                .to(self.x_units)
                .magnitude,
            )
            y = np.append(
                y,
                getattr(self.props, self.y_symb)(**prop_lookup_dict)
                .to(self.y_units)
                .magnitude,
            )
        processline = self.ax.plot(x, y, **_solid({"color": color, **kwargs}))
        return processline

    @_without_uncertainty
    def plot_process(
        self,
        begin_state: Mapping[str, Any] | None = None,
        end_state: Mapping[str, Any] | None = None,
        path: str | None = None,
        iso_symb: str | None = None,
        color: str = "black",
        pos: float | None = None,
        xcoor: float | None = None,
        ycoor: float | None = None,
        arrow: bool = True,
        arrowprops: dict = {},
        label: str | None = None,
        labelprops: dict = {},
        **kwargs: Any,
    ) -> Line2D | list[Line2D]:
        """Draw the path of a process between two states::

            Ts.plot_process(kj.states[1], kj.states[2], path="isentropic")
            Ts.plot_process(kj.processes[2, 3])

        Without `path`, the path is worked out from the states: a property
        that's the same in both is held constant along it, and if none is,
        a dashed straight line joins them. A process from the processes
        table is drawn from its own states, along its own path if it has
        one.

        :param begin_state: the first state, as the states table gives
            it; or a process from the processes table
        :param end_state: the last state; left out with a process
        :param path: how the process goes: ``"isobaric"``,
            ``"isothermal"``, ``"isochoric"``, ``"isenthalpic"``,
            ``"isentropic"``; ``"nonideal"`` for a real compression or
            expansion (:meth:`plot_isentropic_efficiency`); and on a
            psychrometric chart, ``"simple heating"`` or ``"simple
            cooling"`` (default: worked out from the states)
        :param iso_symb: the property held constant along the path, by
            name, in place of `path`
        :param color: the line's color
        :param pos: where along the line the arrow and the label go, as a
            fraction of its length from 0 to 1
        :param xcoor: the x value to put them at, in place of `pos`
        :param ycoor: the y value to put them at, in place of `pos`
        :param arrow: ``False`` leaves the arrowhead off
        :param arrowprops: how the arrow is drawn, as :meth:`add_arrow`
            takes it
        :param label: text to write along the line (default: none)
        :param labelprops: how the label is drawn, as :meth:`label_line`
            takes it
        :param **kwargs: passed on to Matplotlib
        :returns: the line, or lines, Matplotlib drew
        """
        from .organization import ProcessRow

        if isinstance(begin_state, ProcessRow):
            if end_state is not None:
                raise TypeError("plot_process() takes a process, or its first and last states: "
                                "plot_process(processes[2, 3]) or plot_process(states[2], states[3])")
            process = begin_state
            if path is None and iso_symb is None:
                path = process.get("path")
            begin_state, end_state = process.begin, process.end

        x1 = begin_state[self.x_symb]
        x2 = end_state[self.x_symb]
        y1 = begin_state[self.y_symb]
        y2 = end_state[self.y_symb]
        _sources.used_all((x1, x2, y1, y2))  # drawn on a diagram

        if iso_symb is None:
            if path is None:
                property_keys = [
                    "T",
                    "p",
                    "v",
                    "d",
                    "u",
                    "h",
                    "x",
                    "rho",
                    "u_molar",
                    "h_molar",
                    "s_molar",
                    "d_molar",
                ]
                iso_dict = {}
                for k in property_keys:
                    if k in begin_state and k in end_state:
                        if begin_state[k] == end_state[k]:
                            iso_dict[k] = begin_state[k]
                if self.x_symb in iso_dict.keys() or self.y_symb in iso_dict.keys():
                    path = "straight"
                elif not iso_dict and _same(begin_state, end_state, "s"):
                    path = "isentropic"  # s[2] = s[1]
                elif not iso_dict:
                    path = "unknown"
                else:
                    path = "iso_symb"
                    iso_symb = list(iso_dict.keys())[0]
        else:
            path = "iso_symb"
        if path.lower() == "unknown":
            process_line = self._plot_straight_line(
                x1=x1, x2=x2, y1=y1, y2=y2, color=color, **kwargs, linestyle="--"
            )  # if none of the parameters matched between the states, draw a straight dashed line between the point
        elif path.lower() == "straight":
            process_line = self._plot_straight_line(
                x1=x1, x2=x2, y1=y1, y2=y2, color=color, **kwargs
            )  # if one of the primary variable is constant, just draw a straight line between the points
        elif path.lower() == "iso_symb":
            # process_line = self.plot_iso_line(iso_symb, iso_value=begin_state[iso_symb], x_range=[x1,x2], **kwargs)
            process_line = self.plot_iso_line(
                iso_symb,
                iso_value=begin_state[iso_symb],
                alt_symb="p",
                alt_range=[begin_state["p"], end_state["p"]],
                color=color,
                **kwargs,
            )
        elif path.lower() in ["isotherm", "isothermal", "constant temperature"]:
            if self.x_symb == "T" or self.y_symb == "T":
                process_line = self._plot_straight_line(
                    x1=x1, x2=x2, y1=y1, y2=y2, color=color, **kwargs
                )
            else:
                process_line = self.plot_iso_line(
                    "T", begin_state["T"], color=color, x_range=[x1, x2], **kwargs
                )
        elif path.lower() in ["isobar", "isobaric", "constant pressure"]:
            if self.x_symb == "p" or self.y_symb == "p":
                process_line = self._plot_straight_line(
                    x1=x1, x2=x2, y1=y1, y2=y2, color=color, **kwargs
                )
            else:
                process_line = self.plot_iso_line(
                    "p", begin_state["p"], color=color, x_range=[x1, x2], **kwargs
                )
        elif path.lower() in [
            "isochor",
            "isochoric",
            "isomet",
            "isometric",
            "constant volume",
        ]:
            if self.x_symb == "v" or self.y_symb == "v":
                process_line = self._plot_straight_line(
                    x1=x1, x2=x2, y1=y1, y2=y2, color=color, **kwargs
                )
            else:
                process_line = self.plot_iso_line(
                    "v", begin_state["v"], color=color, x_range=[x1, x2], **kwargs
                )
        elif path.lower() in ["isenthalp", "isenthalpic", "constant enthalpy"]:
            if self.x_symb == "h" or self.y_symb == "h":
                process_line = self._plot_straight_line(
                    x1=x1, x2=x2, y1=y1, y2=y2, color=color, **kwargs
                )
            else:
                process_line = self.plot_iso_line(
                    "h", begin_state["h"], color=color, x_range=[x1, x2], **kwargs
                )
        elif path.lower() in ["isentropic", "isentrop", "constant entropy"]:
            if self.x_symb == "s" or self.y_symb == "s":
                process_line = self._plot_straight_line(
                    x1=x1, x2=x2, y1=y1, y2=y2, color=color, **kwargs
                )
            else:
                process_line = self.plot_iso_line(
                    "s", begin_state["s"], color=color, x_range=[x1, x2], **kwargs
                )
        elif path.lower() in [
            "isentropic efficiency",
            "nonideal",
            "non-ideal",
            "isen-eff",
        ]:
            process_line = self.plot_isentropic_efficiency(
                begin_state, end_state, **kwargs
            )
        elif path.lower() in [
            "simple",
            "heating",
            "cooling",
            "simple heating",
            "simple cooling",
            "constant w",
            "constant humidity",
            "constant omega",
        ]:
            if self.psychrometric:
                xsat = max(
                    self.props.T(w=y1, rel_hum=1).to(self.x_units).magnitude,
                    self.ax.get_xlim()[0],
                )
                xsat = Quantity(xsat, self.x_units)
                if xsat <= x2.to(self.x_units):
                    process_line = self._plot_straight_line(
                        x1=x1, x2=x2, y1=y1, y2=y2, color=color, **kwargs
                    )
                else:
                    L1 = self._plot_straight_line(
                        x1=x1.to(self.x_units),
                        x2=xsat.to(self.x_units),
                        y1=y1,
                        y2=y1,
                        color=color,
                        **kwargs,
                    )
                    L2 = self.plot_iso_line(
                        "rel_hum",
                        1,
                        x_range=[xsat.to(self.x_units), x2.to(self.x_units)],
                        color=color,
                        **kwargs,
                    )
                    process_line = L1 if x1 - xsat > xsat - x2 else L2
            else:
                process_line = self.plot_process(
                    begin_state,
                    end_state,
                    "isobaric",
                    iso_symb,
                    color,
                    pos,
                    xcoor,
                    ycoor,
                    arrow,
                    arrowprops,
                    label,
                    labelprops,
                    **kwargs,
                )

        else:
            process_line = self._plot_straight_line(
                x1=x1, x2=x2, y1=y1, y2=y2, color=color, linestyle="--", **kwargs
            )
        if arrow:
            self.add_arrow(
                line=process_line,
                pos=pos,
                xcoor=xcoor,
                ycoor=ycoor,
                arrowprops=arrowprops,
                **kwargs,
            )
        if label is not None:
            self.label_line(
                line=process_line,
                label=label,
                pos=pos,
                xcoor=xcoor,
                ycoor=ycoor,
                labelprops=labelprops,
                **kwargs,
            )
        return process_line

    def add_arrow(
        self, line: Line2D | list[Line2D], pos: float | None = None, xcoor: float | None = None,
        ycoor: float | None = None, arrowprops: dict = {}, **kwargs: Any,
    ) -> Annotation:
        """Put an arrowhead on a line, to show which way a process goes::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            line = Ts.plot_isobar(Quantity(1, "MPa"))
            Ts.add_arrow(line, pos=0.3)   # 30% of the way along the 1 MPa line

        :param line: the line, as a ``plot_`` method returns it
        :param pos: where along the line it goes, as a fraction of its
            length from 0 to 1 (default: halfway)
        :param xcoor: the x value to put it at, in place of `pos`
        :param ycoor: the y value to put it at, in place of `pos`
        :param arrowprops: how the arrow is drawn, as Matplotlib keywords;
            a ``pos`` here replaces `pos`
        :param **kwargs: not used
        :returns: the arrow Matplotlib made
        """
        pos = pos or 0.5
        arrowprops = {**arrowprops_default, **arrowprops}
        if "pos" in arrowprops.keys():
            pos = arrowprops["pos"]
            del arrowprops["pos"]
        ax, x1, y1, x2, y2 = self._line_pos(
            line=line, pos=pos, xcoor=xcoor, ycoor=ycoor
        )
        arrow = ax.annotate(
            "",
            xytext=(x1, y1),
            xy=(x2, y2),
            arrowprops=arrowprops,
        )
        return arrow

    @verbose_logging
    def label_line(
        self,
        line: Line2D | list[Line2D],
        label: str,
        pos: float | None = None,
        xcoor: float | None = None,
        ycoor: float | None = None,
        offset: float = 5,
        rotate: bool = True,
        labelprops: dict = {},
        verbose: bool = False,
        **kwargs: Any,
    ) -> Text:
        """Write a label along a line::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            line = Ts.plot([2, 7], [450, 450], "r--")   # a line of your own, at T = 450
            Ts.label_line(line, "450 K", pos=0.25)      # a quarter of the way along it

        :param line: the line, as a ``plot_`` method returns it
        :param label: the text
        :param pos: where along the line it goes, as a fraction of its
            length from 0 to 1 (default: halfway)
        :param xcoor: the x value to put it at, in place of `pos`
        :param ycoor: the y value to put it at, in place of `pos`
        :param offset: how far the text is from the line, in points
        :param rotate: ``False`` keeps the text level; by default it
            follows the line's slope
        :param labelprops: how the text is drawn, as Matplotlib keywords
        :param verbose: ``True`` shows debugging messages
        :param **kwargs: passed on to Matplotlib
        :returns: the text Matplotlib made
        """
        if "pos" in labelprops.keys():
            pos = labelprops["pos"]
            del labelprops["pos"]
        if pos is None:
            pos = 0.5
        labelprops = {**labelprops_default, **labelprops}
        if "rotate" in labelprops.keys():
            rotate = labelprops["rotate"]
            del labelprops["rotate"]
        ax, x1, y1, x2, y2 = self._line_pos(line, pos=pos, xcoor=xcoor, ycoor=ycoor)
        if isinstance(x1, Quantity):
            x1 = x1.magnitude
        if isinstance(y1, Quantity):
            y1 = y1.magnitude
        if isinstance(x2, Quantity):
            x2 = x2.magnitude
        if isinstance(y2, Quantity):
            y2 = y2.magnitude
        # the line's direction on screen, from the labeled point to the next
        run, rise = ax.transData.transform_point((x2, y2)) - ax.transData.transform_point(
            (x1, y1)
        )
        if run < 0:  # point it rightward, so the text reads left to right
            run, rise = -run, -rise
        slope_degrees = np.degrees(np.arctan2(rise, run))
        if "offset" in labelprops.keys():
            offset = labelprops["offset"]
            del labelprops["offset"]
        xytext = [0, 0]
        if "va" in labelprops.keys():
            labelprops["verticalalignment"] = labelprops["va"]
        if "ha" in labelprops.keys():
            labelprops["horizontalalignment"] = labelprops["ha"]
        va = labelprops["verticalalignment"]
        ha = labelprops["horizontalalignment"]
        if va == "top":
            offset_angle = slope_degrees - 90
        elif va == "bottom":
            offset_angle = slope_degrees + 90
        elif ha == "right":
            offset_angle = slope_degrees + 180
        else:
            offset_angle = slope_degrees
        xytext[0] = offset * np.cos(np.deg2rad(offset_angle))
        xytext[1] = offset * np.sin(np.deg2rad(offset_angle))
        logger.debug(
            "label %r at (%s, %s)-(%s, %s): angle %s, offset angle %s, offset %s",
            label, x1, y1, x2, y2, slope_degrees, offset_angle, xytext,
        )
        if not rotate:
            slope_degrees = 0
        text = ax.annotate(
            label,
            xy=(x1, y1),
            textcoords="offset points",
            xytext=xytext,
            rotation=slope_degrees,
            **labelprops,
        )
        return text

    @verbose_logging
    @_without_uncertainty
    def plot_saturation_lines(
        self,
        color: Any = [0.4, 0.4, 0.4, 0.4],
        linewidth: float = 0.5,
        n_points: int = 500,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        """Draw the saturated liquid and saturated vapor lines of a real
        fluid, from its triple point to its critical point::

            water = kj.realfluid.Properties("water")
            Ts = water.property_diagram(x="s", y="T", saturation=False)   # the axes alone
            Ts.plot_saturation_lines(color="blue", linewidth=1)           # the dome, in blue

        With specific volume across the bottom, the x axis is made
        logarithmic.

        :param color: the lines' color
        :param linewidth: the lines' width
        :param n_points: how many points each line is drawn through
        :param verbose: ``True`` shows debugging messages
        :param **kwargs: passed on to :meth:`plot_iso_line`
        :raises ValueError: on the diagram of an ideal gas, which has none
        """
        self._real_fluid_only("saturation lines")
        if self.y_symb in ["p", "P"]:
            # saturated liquid p y-axis
            self.plot_iso_line(
                "x",
                0,
                y_range=[self.p_critical, self.p_triple],
                n_points=n_points,
                color=color,
                linewidth=linewidth,
                verbose=verbose,
                **kwargs,
            )
            # saturated vapor p y-axis
            self.plot_iso_line(
                "x",
                1,
                y_range=[self.p_critical, self.p_triple],
                n_points=n_points,
                color=color,
                linewidth=linewidth,
                verbose=verbose,
                **kwargs,
            )
        elif self.y_symb == "T":
            # saturated liquid for T y-axis
            self.plot_iso_line(
                "x",
                0,
                y_range=[self.T_critical, self.T_triple],
                n_points=n_points,
                color=color,
                linewidth=linewidth,
                verbose=verbose,
                **kwargs,
            )
            # saturated vapor for T y-axis
            self.plot_iso_line(
                "x",
                1,
                y_range=[self.T_critical, self.T_triple],
                n_points=n_points,
                color=color,
                linewidth=linewidth,
                verbose=verbose,
                **kwargs,
            )
        else:
            # saturated liquid for y-axis not T or p
            self.plot_iso_line(
                "x",
                0,
                alt_symb="T",
                alt_range=[self.T_triple.to("K"), self.T_critical.to("K")],
                n_points=n_points,
                color=color,
                linewidth=linewidth,
                verbose=verbose,
                **kwargs,
            )
            # saturated vapor for y-axis not T or p
            self.plot_iso_line(
                "x",
                1,
                alt_symb="T",
                alt_range=[self.T_critical.to("K"), self.T_triple.to("K")],
                n_points=n_points,
                color=color,
                linewidth=linewidth,
                verbose=verbose,
                **kwargs,
            )
        # Set x-axis to log scale if it is specific volume
        if self.x_symb in ["V", "v"]:
            self.ax.set_xscale("log")

    @verbose_logging
    @_without_uncertainty
    def _plot_iso_wrapper(
        self,
        iso_symb=None,
        iso_value=None,
        x_range=None,
        y_range=None,
        preserve_limits=True,
        n_points=n_points_default,
        linewidth=0.5,
        linestyle=(0, (5, 5)),
        color="gray",
        verbose=False,
        pos=0.9,
        xcoor=None,
        ycoor=None,
        arrow=False,
        arrowprops={},
        label=None,
        labelprops={},
        **kwargs,
    ):
        """Plot a full-extent constant-property line, used by :meth:`plot_isobar`
        and friends

        Unlike :meth:`plot_iso_line`, this draws the line across the plot's
        *current* view limits rather than an explicit range: a straight
        line if `iso_symb` is one of the plot's own axes, otherwise a
        property-swept line across the x-axis limits -- split into up to
        three segments around the saturation dome if the line crosses a
        phase change, or falling back to sweeping across the y-axis limits
        if the x-axis sweep fails. Restores the original axis limits
        afterward if `preserve_limits` is set, trimming the drawn data to
        match.

        :param iso_symb: symbol of the property held constant, e.g. 'p' (Default value = None)
        :param iso_value: value of the constant property (Quantity) (Default value = None)
        :param x_range: unused; extent is taken from the current axis limits (Default value = None)
        :param y_range: unused; extent is taken from the current axis limits (Default value = None)
        :param preserve_limits: restore the axes' original view limits after plotting (Default value = True)
        :param n_points: number of points to sample along the swept range (Default value = 100)
        :param linewidth: line width (Default value = 0.5)
        :param linestyle: line style (Default value = dashed)
        :param color: line color (Default value = "gray")
        :param verbose: show debug messages for this call, including the
            fallbacks tried (Default value = False)
        :param pos: fractional position along the line to place `arrow`/`label` (Default value = 0.9)
        :param xcoor: x data coordinate to place `arrow`/`label` at instead of `pos` (Default value = None)
        :param ycoor: y data coordinate to place `arrow`/`label` at instead of `pos` (Default value = None)
        :param arrow: add a direction arrow via :meth:`add_arrow` (Default value = False)
        :param arrowprops: extra kwargs passed to :meth:`add_arrow` (Default value = {})
        :param label: text to label the line with; defaults to the value with its units, "1 MPa" (Default value = None)
        :param labelprops: extra kwargs passed to :meth:`label_line` (Default value = {})
        :param **kwargs: passed through to the underlying plotting call
        :returns: the constant-property line, one `Line2D`
        """
        if label is None:
            # the value as it was given, with its units upright: 1 MPa
            label = f"{iso_value}"
            if isinstance(iso_value, Quantity):
                label = substance_subscripts_text(_digits.quantity_text(iso_value, 6)).replace("-", "−")
        kwargs = dict(linestyle=linestyle, linewidth=linewidth, color=color, **kwargs)
        orig_xlim = self.ax.get_xlim()
        orig_ylim = self.ax.get_ylim()
        xmin = Quantity(orig_xlim[0], self.x_units)
        xmax = Quantity(orig_xlim[1], self.x_units)
        ymin = Quantity(orig_ylim[0], self.y_units)
        ymax = Quantity(orig_ylim[1], self.y_units)
        if self.x_symb == iso_symb:
            isoline = self._plot_straight_line(
                x1=iso_value,
                x2=iso_value,
                y1=ymin,
                y2=ymax,
                **kwargs,
            )
        elif self.y_symb == iso_symb:
            isoline = self._plot_straight_line(
                y1=iso_value,
                y2=iso_value,
                x1=xmin,
                x2=xmax,
                **kwargs,
            )
        else:
            try:
                logger.debug("checking for a phase change along the %s line", iso_symb)
                prop_dict = {iso_symb: iso_value}
                x_f = getattr(self.props, self.x_symb)(**prop_dict, x=0).to(
                    self.x_units
                )
                x_g = getattr(self.props, self.x_symb)(**prop_dict, x=1).to(
                    self.x_units
                )
                isoline = []
                if x_f > xmin:
                    isoline.append(
                        self.plot_iso_line(
                            iso_symb,
                            iso_value,
                            x_range=[xmin, x_f],
                            **kwargs,
                        )[0]
                    )
                if x_g > xmin:
                    isoline.append(
                        self.plot_iso_line(
                            iso_symb,
                            iso_value,
                            x_range=[x_f, x_g],
                            **kwargs,
                        )[0]
                    )
                if x_g < xmax:
                    isoline.append(
                        self.plot_iso_line(
                            iso_symb, iso_value, x_range=[x_g, xmax], **kwargs
                        )[0]
                    )
                if len(isoline) == 0:
                    isoline.append(
                        self.plot_iso_line(
                            iso_symb, iso_value, x_range=[xmin, xmax], **kwargs
                        )[0]
                    )
            except Exception as e:
                logger.debug("%s; plotting across the x-axis instead", e)
                try:
                    isoline = self.plot_iso_line(
                        iso_symb,
                        iso_value,
                        x_range=[Quantity(i, self.x_units) for i in orig_xlim],
                        **kwargs,
                    )
                except Exception as e:
                    logger.debug("%s; plotting across the y-axis instead", e)
                    isoline = self.plot_iso_line(
                        iso_symb,
                        iso_value,
                        y_range=[Quantity(i, self.y_units) for i in orig_ylim],
                        **kwargs,
                    )
            if not any(len(piece.get_xdata()) for piece in isoline):
                # the fluid has no lookup by this pair of properties (CoolProp
                # takes no T with h), so the sweep across x found no point:
                # sweep across y
                for piece in isoline:
                    piece.remove()
                y_ranges = [[ymin, ymax]]
                try:
                    y_f, y_g = (
                        getattr(self.props, self.y_symb)(**{iso_symb: iso_value}, x=quality).to(self.y_units).magnitude
                        for quality in (0, 1)
                    )
                    if ymin.magnitude < y_f < ymax.magnitude and abs(y_g - y_f) <= 1e-6 * abs(y_f):
                        # y is the same through the phase change (an isotherm
                        # against pressure), where T and p fix no state: a
                        # piece on either side, each just clear of saturation
                        y_ranges = [[ymin, Quantity(y_f * (1 - 1e-5), self.y_units)],
                                    [Quantity(y_f * (1 + 1e-5), self.y_units), ymax]]
                except Exception as e:
                    logger.debug("%s; no phase change along the %s line", e, iso_symb)
                isoline = [self.plot_iso_line(iso_symb, iso_value, y_range=r, **kwargs)[0] for r in y_ranges]
        # one line from the pieces on either side of a phase change, joined
        # once: joining them again would run the line back to where they start
        pieces, isoline = isoline, self._merge_line2D_list(isoline)
        for piece in pieces[1:]:
            piece.remove()
        if preserve_limits:
            self.ax.set_xlim(orig_xlim)
            self.ax.set_ylim(orig_ylim)
            computed = len(isoline.get_xdata())
            isoline = self._trim_line2D_data(isoline, [xmin, xmax, ymin, ymax])
            if (arrow or label) and computed >= 2 and len(isoline.get_xdata()) < 2:
                def show(q):
                    return _digits.quantity_text(q, 5) if isinstance(q, Quantity) else f"{q}"
                raise ValueError(
                    f"the {iso_symb} = {show(iso_value)} line is outside the diagram "
                    f"({self.x_symb} from {show(xmin)} to {show(xmax)}, {self.y_symb} from "
                    f"{show(ymin)} to {show(ymax)}), so its {'arrow' if arrow else 'label'} "
                    f"has nowhere to go; limits set with ax.set_xlim or ax.set_ylim "
                    f"are in the diagram's units"
                )
        if arrow:
            self.add_arrow(
                isoline,
                pos=pos,
                xcoor=xcoor,
                ycoor=ycoor,
                arrowprops=arrowprops,
                **kwargs,
            )
        if label:
            self.label_line(
                isoline,
                label=label,
                pos=pos,
                xcoor=xcoor,
                ycoor=ycoor,
                labelprops=labelprops,
                **kwargs,
            )
        return isoline

    def plot_isobar(self, p: Quantity | None = None, **kwargs: Any) -> Line2D:
        """Draw a line of constant pressure across the diagram::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot_isobar(Quantity(1, "MPa"))                     # dashed, labeled with its value
            Ts.plot_isobar(Quantity(100, "kPa"), label="1 bar")    # with a label of your own

        :param p: the pressure to hold constant
        :param **kwargs: ``label=`` for text along the line, and what
            :meth:`plot_iso_line` takes to place it
        :returns: the line Matplotlib drew
        """
        return self._plot_iso_wrapper(iso_symb="p", iso_value=p, **kwargs)

    def plot_isotherm(self, T: Quantity | None = None, **kwargs: Any) -> Line2D:
        """Draw a line of constant temperature across the diagram::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot_isotherm(Quantity(100, "degC"), label="100 °C")   # level, on a T-s diagram

        :param T: the temperature to hold constant
        :param **kwargs: ``label=`` for text along the line, and what
            :meth:`plot_iso_line` takes to place it
        :returns: the line Matplotlib drew
        """
        return self._plot_iso_wrapper(iso_symb="T", iso_value=T, **kwargs)

    def plot_isochor(self, v: Quantity | None = None, **kwargs: Any) -> Line2D:
        """Draw a line of constant specific volume across the diagram::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot_isochor(Quantity(1, "m^3/kg"), label="1 m³/kg")

        :param v: the specific volume to hold constant
        :param **kwargs: ``label=`` for text along the line, and what
            :meth:`plot_iso_line` takes to place it
        :returns: the line Matplotlib drew
        """
        return self._plot_iso_wrapper(iso_symb="v", iso_value=v, **kwargs)

    def plot_isenthalp(self, h: Quantity | None = None, **kwargs: Any) -> Line2D:
        """Draw a line of constant specific enthalpy across the diagram::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot_isenthalp(Quantity(2800, "kJ/kg"), label="2800 kJ/kg")   # the path steam
                                                                            # takes through a valve

        :param h: the specific enthalpy to hold constant
        :param **kwargs: ``label=`` for text along the line, and what
            :meth:`plot_iso_line` takes to place it
        :returns: the line Matplotlib drew
        """
        return self._plot_iso_wrapper(iso_symb="h", iso_value=h, **kwargs)

    def plot_isentrop(self, s: Quantity | None = None, **kwargs: Any) -> Line2D:
        """Draw a line of constant specific entropy across the diagram::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot_isentrop(Quantity(6.5, "kJ/kg/K"), label="6.5 kJ/(kg K)")   # upright, on a
                                                                               # T-s diagram

        :param s: the specific entropy to hold constant
        :param **kwargs: ``label=`` for text along the line, and what
            :meth:`plot_iso_line` takes to place it
        :returns: the line Matplotlib drew
        """
        return self._plot_iso_wrapper(iso_symb="s", iso_value=s, **kwargs)

    def plot_triple_point(self, label: str = "TP", label_loc: str = "east", **kwargs: Any) -> None:
        """Mark and label the fluid's triple point, on a real fluid's
        diagram::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot_triple_point()   # a dot at the dome's lower left end, labeled TP

        :param label: the label
        :param label_loc: which side of the point the label goes, as a
            compass direction: ``"east"``, ``"north west"``
        :param **kwargs: passed on to :meth:`plot_point`
        :raises ValueError: on the diagram of an ideal gas, which has none
        """
        self._real_fluid_only("triple point")
        if self.x_symb == "T":
            x = self.T_triple
        elif self.x_symb == "p":
            x = self.p_triple
        else:
            x = getattr(self.props, self.x_symb)(T=self.T_triple, x=0)
        if self.y_symb == "T":
            y = self.T_triple
        elif self.y_symb == "p":
            y = self.p_triple
        else:
            y = getattr(self.props, self.y_symb)(T=self.T_triple, x=0)
        self.plot_point(x, y, label=label, label_loc=label_loc, **kwargs)

    def plot_critical_point(self, label: str = "CP", label_loc: str = "northwest", **kwargs: Any) -> None:
        """Mark and label the fluid's critical point, on a real fluid's
        diagram::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot_critical_point(label="critical point", label_loc="north")   # at the dome's top

        :param label: the label
        :param label_loc: which side of the point the label goes, as a
            compass direction: ``"east"``, ``"north west"``
        :param **kwargs: passed on to :meth:`plot_point`
        :raises ValueError: on the diagram of an ideal gas, which has none
        """
        self._real_fluid_only("critical point")
        if self.x_symb == "T":
            x = self.T_critical
        elif self.x_symb == "p":
            x = self.p_critical
        else:
            x = getattr(self.props, self.x_symb)(T=self.T_critical, x=0)
        if self.y_symb == "T":
            y = self.T_critical
        elif self.y_symb == "p":
            y = self.p_critical
        else:
            y = getattr(self.props, self.y_symb)(T=self.T_critical, x=0)
        self.plot_point(x, y, label=label, label_loc=label_loc, **kwargs)

    def default_caption(self) -> str:
        """The caption :meth:`show` uses when `caption` wasn't given (to
        `__init__` or to :meth:`show` itself): the axis property names and
        fluid, e.g. ``"Temperature-Specific Entropy Diagram for Water"``.

        :returns: the default caption string
        """
        return f"{_property_name(self.y_symb)}-{_property_name(self.x_symb)} Diagram for {self.fluid}"

    def _render_captioned_html(self, caption=None):
        """Build and display the ``<figure>``/``<figcaption>`` HTML for
        the current state of `self.fig` (shared by :meth:`show` and
        :meth:`_auto_display`), without deciding whether the figure stays
        open afterward.

        :param caption: caption text to show below the figure, and as its
            alt text (Default value = None, uses `self.caption` from
            `__init__`, or :meth:`default_caption` if that's also `None`)
        """
        clear_output()
        if caption is None:
            caption = self.caption if self.caption is not None else self.default_caption()
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", bbox_inches="tight")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        escaped_caption = _html.escape(caption)
        mpldisplay(
            HTML(
                f'<figure style="text-align:center">'
                f'<img src="data:image/png;base64,{b64}" alt="{escaped_caption}" style="max-width:100%">'
                f"<figcaption>{escaped_caption}</figcaption>"
                f"</figure>"
            )
        )

    def show(self, caption: str | None = None) -> None:
        """Show the diagram, with a caption under it, in place of what the
        cell showed before::

            water = kj.realfluid.Properties("water")
            Ts = water.Ts_diagram()
            Ts.plot_isobar(Quantity(1, "MPa"))
            Ts.show(caption="The 1 MPa isobar of water")   # the picture, with this under it

        Call it again after adding to the diagram and the picture is
        drawn again. An exported PDF keeps the caption, and a screen
        reader reads it as the picture's description.

        :param caption: the caption (default: the one the diagram was
            made with, or the two properties and the fluid)
        """
        self._render_captioned_html(caption)
        # Without this, matplotlib's inline backend still auto-displays
        # this same (still-open) figure a second time at the end of cell
        # execution, alongside the captioned HTML version just shown --
        # closing it here is what tells that backend there's nothing left
        # for it to display.
        plt.close(self.fig)

    def _auto_display(self):
        """`self.fig`'s own ``_ipython_display_`` (see `__init__`) --
        invoked by IPython/matplotlib's inline backend in place of its
        default, uncaptioned Figure formatter whenever this plot is
        displayed without an explicit :meth:`show` call, e.g. just left
        open at the end of a cell. Renders the same captioned HTML
        :meth:`show` does, and likewise closes the figure afterward
        (matplotlib's inline backend does this itself by default anyway,
        via its own `close_figures` setting, once the cell it auto-
        displayed from finishes)."""
        self._render_captioned_html()
        plt.close(self.fig)
