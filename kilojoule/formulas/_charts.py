"""Charts of a formula, worked out from its equation

A textbook gives some results as charts: the efficiency of fins against
L_c^{3/2}(h/kA_p)^{1/2}, a curve for each profile. A formula's chart is
drawn from its equation the same way, so it can't disagree with it, and
a notebook can draw it for its own values (:meth:`Formula.plot`).

A chart in a formula file is a ``[[charts]]`` table::

    [[charts]]
    caption = "Efficiency of straight fins"
    y = "eta_f"                                 # default: the output
    x = "L_c*sqrt(h/(k*t))"                     # the axis: an expression of
                                                # symbols and intermediates
    sweep = { h = ["0.1 W/m^2/K", "1e5 W/m^2/K"] }   # the symbol varied
    given = { k = "200 W/m/K", t = "1 mm", L = "10 mm" }
    xlabel = "$L_c^{3/2}(h/kA_p)^{1/2}$"       # default: the axis' LaTeX
    ylabel = "$\\eta_f$ (%)"                   # default: the y symbol's
    xlim = [0, 2.5]
    ylim = [0, 100]
    percent = true                              # y times 100
    curves = [
        { label = "rectangular", profile = "straight rectangular" },
        { label = "triangular", profile = "straight triangular", x = "L*sqrt(2*h/(k*t))" },
    ]

Each curve's values (symbols and options) are added to ``given``, and a
curve's ``x`` replaces the chart's. The swept symbol is varied over
``points`` values (default 400), log-spaced when its range spans a
factor of 100 or more (``scale`` says otherwise), and the axis is worked
out at each: a chart of the efficiency against a dimensionless group
sweeps a quantity in it and plots the group.
"""

from __future__ import annotations

import ast
import numbers
import re
import textwrap
import warnings
from dataclasses import dataclass
from dataclasses import field as _field

import numpy as np
from collections.abc import Collection
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from ._formula import Formula

_FIELDS = ("caption", "x", "y", "sweep", "given", "curves", "xlabel", "ylabel", "xlim", "ylim",
           "percent", "scale", "points")


class ChartError(ValueError):
    """A chart that isn't valid"""


@dataclass(frozen=True)
class Chart:
    """One chart of a formula: see the module's description"""

    caption: str
    x: str
    sweep: tuple  # (symbol, low, high), low and high as written
    y: str | None = None
    given: dict = _field(default_factory=dict)
    curves: tuple = ()
    xlabel: str = ""
    ylabel: str = ""
    xlim: tuple = None
    ylim: tuple = None
    percent: bool = False
    scale: str | None = None
    points: int = 400


def parse(entries: Collection[dict[str, Any]], formula: Formula, where: str) -> tuple[Chart, ...]:
    """A formula's ``charts`` field as :class:`Chart` objects

    :raises ChartError: for a field that isn't valid
    """
    from ._formula import FormulaError, _names, _parse

    if isinstance(entries, dict):
        entries = [entries]
    if not isinstance(entries, (list, tuple)):
        raise ChartError(f"{where}: charts is a list of tables")
    known = set(formula.symbols) | set(formula.options)
    found = []
    for number, entry in enumerate(entries, 1):
        place = f"{where}, chart {number}"
        if not isinstance(entry, dict):
            raise ChartError(f"{place}: a chart is a table")
        extra = set(entry) - set(_FIELDS)
        if extra:
            raise ChartError(f"{place}: it has {', '.join(sorted(extra))}; a chart takes {', '.join(_FIELDS)}")
        for required in ("caption", "x", "sweep"):
            if required not in entry:
                raise ChartError(f"{place}: it needs {required}")
        y = entry.get("y", formula.output)
        if y is None or y not in formula.symbols:
            raise ChartError(f"{place}: y is one of its symbols, not {y!r}")
        sweep = entry["sweep"]
        if not (isinstance(sweep, dict) and len(sweep) == 1):
            raise ChartError(f"{place}: sweep is one symbol and its range, {{h = [low, high]}}")
        (name, limits), = sweep.items()
        if name not in formula.symbols or not (isinstance(limits, (list, tuple)) and len(limits) == 2):
            raise ChartError(f"{place}: sweep is one of its symbols and [low, high], not {name} = {limits!r}")
        curves = entry.get("curves", [{}])
        if not isinstance(curves, (list, tuple)) or not all(isinstance(c, dict) for c in curves):
            raise ChartError(f"{place}: curves is a list of tables")
        given = entry.get("given", {})
        if not isinstance(given, dict):
            raise ChartError(f"{place}: given is a table, symbol = value")
        texts = [entry["x"]] + [c["x"] for c in curves if "x" in c]
        for text in texts:
            try:
                node = _parse(text, "the chart's x", place)
            except FormulaError as error:
                raise ChartError(str(error)) from None
            unknown = sorted(_names(node) - set(formula.symbols) - set(formula.constants) - {"pi"})
            if unknown:
                raise ChartError(f"{place}: x {text!r} uses {', '.join(unknown)}, which isn't one of its symbols")
        for table in [given, *curves]:
            unknown = sorted(set(table) - known - {"label", "x"})
            if unknown:
                raise ChartError(f"{place}: {', '.join(unknown)} isn't one of its symbols or options")
        for limits_name in ("xlim", "ylim"):
            value = entry.get(limits_name)
            if value is not None and not (isinstance(value, (list, tuple)) and len(value) == 2
                                          and all(isinstance(v, numbers.Number) for v in value)):
                raise ChartError(f"{place}: {limits_name} is [low, high]")
        scale = entry.get("scale")
        if scale not in (None, "linear", "log"):
            raise ChartError(f"{place}: scale is 'linear' or 'log', not {scale!r}")
        found.append(Chart(
            caption=str(entry["caption"]).strip(), x=entry["x"], sweep=(name, *limits), y=y,
            given=dict(given), curves=tuple(dict(c) for c in curves),
            xlabel=entry.get("xlabel", ""), ylabel=entry.get("ylabel", ""),
            xlim=tuple(entry["xlim"]) if entry.get("xlim") else None,
            ylim=tuple(entry["ylim"]) if entry.get("ylim") else None,
            percent=bool(entry.get("percent", False)), scale=scale, points=int(entry.get("points", 400))))
    return tuple(found)


def field(chart: Chart) -> dict[str, Any]:
    """A chart as a formula file writes it"""
    entry = {"caption": chart.caption, "x": chart.x, "y": chart.y,
             "sweep": {chart.sweep[0]: list(chart.sweep[1:])}, "given": dict(chart.given),
             "curves": [dict(c) for c in chart.curves], "percent": chart.percent, "points": chart.points}
    for name in ("xlabel", "ylabel"):
        if getattr(chart, name):
            entry[name] = getattr(chart, name)
    for name in ("xlim", "ylim"):
        if getattr(chart, name) is not None:
            entry[name] = list(getattr(chart, name))
    if chart.scale:
        entry["scale"] = chart.scale
    return entry


def _value(formula, name, value):
    """A chart's value for `name`: an option's choice, or a quantity"""
    from ._formula import _quantity

    if name in formula.options:
        return value
    if isinstance(value, str):
        return _quantity(value)
    return _quantity(value, formula.symbols[name].units)


def data(formula: Formula, chart: Chart, points: int | None = None) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Each curve of `chart` as ``(label, x, y)``, numbers (y in percent
    if the chart says so); the range warning is left out, as a chart
    goes past where the formula holds on purpose only if its author says"""
    from ._formula import FormulaRangeWarning, _is_quantity

    name, low, high = chart.sweep
    low, high = (_value(formula, name, v) for v in (low, high))
    units = formula.symbols[name].units
    low, high = low.to(units).magnitude, high.to(units).magnitude
    count = points or chart.points
    log = chart.scale == "log" or (chart.scale is None and low > 0 and high / low >= 100)
    swept = np.geomspace(low, high, count) if log else np.linspace(low, high, count)
    curves = []
    for curve in chart.curves:
        values = {k: _value(formula, k, v) for k, v in {**chart.given, **curve}.items()
                  if k not in ("label", "x")}
        values[name] = _value(formula, name, swept)
        given = {k: v for k, v in values.items() if k != chart.y}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FormulaRangeWarning)
            with np.errstate(all="ignore"):
                y = formula.evaluate(chart.y, **given)
                symbols, options = formula._split(given, chart.y)
                case = formula._candidates(symbols, options)[0]
                namespace = formula._namespace({**symbols, chart.y: y}, case)
                text = curve.get("x", chart.x)
                x = eval(compile(ast.Expression(ast.parse(text, mode="eval").body), "<chart>", "eval"),
                         {"__builtins__": {}}, namespace)
        if _is_quantity(x):
            x = x.to("").magnitude if x.dimensionless else x.magnitude
        y = y.to(formula.symbols[chart.y].units).magnitude
        if chart.percent:
            y = 100 * y
        x = np.broadcast_to(np.asarray(x, dtype=float), swept.shape)
        curves.append((curve.get("label", ""), x, np.broadcast_to(np.asarray(y, dtype=float), swept.shape)))
    return curves


def draw(formula: Formula, chart: Chart, ax: Axes | None = None) -> Figure:
    """`chart` drawn on `ax` (default: a new figure's); returns the figure"""
    import matplotlib.pyplot as plt

    from ._formula import _render_latex

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure
    latex = formula._latex_names()
    labelled = False
    for label, x, y in data(formula, chart):
        order = np.argsort(x)
        x, y = x[order], y[order]
        if chart.xlim is not None:
            inside = np.flatnonzero((x >= chart.xlim[0]) & (x <= chart.xlim[1]))
            if inside.size:
                # a point past each edge too, so the curve reaches the axis
                first, last = max(inside[0] - 1, 0), min(inside[-1] + 1, x.size - 1)
                x, y = x[first:last + 1], y[first:last + 1]
            else:
                x, y = x[:0], y[:0]
        ax.plot(x, y, label=label or None)
        labelled = labelled or bool(label)
    ax.set_xlabel(chart.xlabel or f"${_mathtext(_render_latex(chart.x, latex))}$")
    symbol = formula.symbols[chart.y]
    default = f"${_mathtext(_render_latex(chart.y, latex))}$" + (" (%)" if chart.percent else "")
    if not chart.ylabel and symbol.units and not chart.percent:
        default += f" ({symbol.units})"
    ax.set_ylabel(chart.ylabel or default)
    if chart.xlim is not None:
        ax.set_xlim(*chart.xlim)
    if chart.ylim is not None:
        ax.set_ylim(*chart.ylim)
    ax.grid(True, alpha=0.3)
    if labelled:
        ax.legend()
    ax.set_title(_title(formula._text_markdown(chart.caption)), fontsize="medium")
    fig.tight_layout()
    return fig


def _title(markdown, width=60):
    """A caption's Markdown as matplotlib's text, in lines of about `width`
    characters: its math as mathtext, whole on a line, and the rest plain"""
    parts = re.split(r"(\$[^$]*\$)", markdown)
    text = "".join(_mathtext(part).replace(" ", "\0") if part.startswith("$") else re.sub(r"\\([_*])|`", r"\1", part)
                   for part in parts)
    return textwrap.fill(text, width, break_long_words=False, break_on_hyphens=False).replace("\0", " ")


def _mathtext(latex):
    """LaTeX as matplotlib's mathtext takes it: no ``\\operatorname``"""
    return latex.replace("\\operatorname", "\\mathrm").replace("\\,", " ")


class Charts(list):
    """A formula's charts: as a cell's last line, each is drawn"""

    def __init__(self, formula: Formula, charts: tuple[Chart, ...]) -> None:
        super().__init__(charts)
        self.formula = formula

    def figure(self, number: int = 1) -> Figure:
        """Chart `number` (from 1) as a matplotlib figure"""
        return draw(self.formula, self[number - 1])

    def _ipython_display_(self):
        import matplotlib.pyplot as plt
        from IPython.display import display

        for chart in self:
            fig = draw(self.formula, chart)
            display(fig)
            plt.close(fig)

    def __repr__(self):
        return "\n".join(f"Chart {i}: {c.caption}" for i, c in enumerate(self, 1)) or "no charts"


def svg(formula: Formula, chart: Chart) -> str:
    """`chart` as SVG text, the same each time for the same chart (for
    the docs pages)"""
    import io

    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    with matplotlib.rc_context({"svg.hashsalt": "kilojoule", "svg.fonttype": "path"}):
        fig = draw(formula, chart)
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)
    return buffer.getvalue()


def plot(formula: Formula, y: str | None = None, ax: Axes | None = None, **given: Any) -> Figure:
    """A chart of `y` (default: the output) against the one symbol given
    as a range, ``(low, high)``; a symbol or option given as a list gives
    a curve for each value. Returns the matplotlib figure."""
    swept = [n for n, v in given.items() if isinstance(v, tuple)]
    if len(swept) != 1:
        raise TypeError(f"{formula.name}: plot(...) varies one symbol, given as (low, high), not "
                        f"{len(swept)}")
    listed = [n for n, v in given.items() if isinstance(v, list)]
    if len(listed) > 1:
        raise TypeError(f"{formula.name}: plot(...) gives a curve for each value of one symbol or option "
                        f"in a list, not {len(listed)}")
    name = swept[0]
    if name not in formula.symbols:
        raise TypeError(f"{formula.name} has no symbol {name!r}")
    low, high = given.pop(name)
    curves = [{}]
    if listed:
        key = listed[0]
        values = given.pop(key)
        curves = [{key: v, "label": f"{key} = {_label(v)}"} for v in values]
    y = y or formula.output
    chart = Chart(caption=formula.name, x=name, sweep=(name, low, high), y=y, given=given,
                  curves=tuple(curves))
    fig = draw(formula, chart, ax=ax)
    from ..references import _sources

    _sources.record_software("Matplotlib", "plots")
    return fig


def _label(value):
    from ._formula import _format_value

    return _format_value(value)
