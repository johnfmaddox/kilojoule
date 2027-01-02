"""What ``#[plot]`` and ``#[table]`` on an optimizer's call show

Both go into the cell's Markdown output, after the report, in forms that
every notebook front end shows and the PDF export converts: a
``<figure>`` with the plot as a PNG and a caption (as
:meth:`kilojoule.plotting.PropertyPlot.show` draws one), and a Markdown
table with ``$symbol$ [units]`` headers under an italic caption (as the
formula library's tables are).

- **The plot** draws the objective against one design variable: the one
  over a range, or with no range the first one listed. Each combination of
  the other design variables' listed values is a curve of its own. The
  curve goes through every point the search evaluated, the grid's points
  are marked, and the optimum is a star. With one curve, stretches where
  the points miss a limit or couldn't be evaluated are shaded. A search
  over two ranges or more has no such plot: a note says so.
- **The table** lists the points evaluated, ordered by the design
  variables' values: every listed value or combination, the grid's
  points and the optimum (the local search's other points are counted
  in the caption). Its columns are the design variables, the objective,
  and what came of the point (the optimum, a limit missed, or why it
  couldn't be evaluated).
"""

from __future__ import annotations

import base64
import html as _html
import io
import itertools
import logging
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from . import labels as _labels
from . import solver as _solver
from .. import _complex
from ..references import _sources
from .._uncertainty import _digits

if TYPE_CHECKING:
    from .optimizer import FrontResult, Point, Result, Search, _Design
    from .solver import CellRef

logger = logging.getLogger(__name__)

#: the most curves a plot draws, one per combination of listed values
max_curves = 10


def _shown_units(value):
    """The units `value` is shown in: a temperature's display units
    (``degC``), else its own; ``None`` for a number"""
    if not hasattr(value, "units"):
        return None
    from ..units import display_units

    return display_units(value) or value.units


def _units_text(units):
    """`units` (from :func:`_shown_units`) as header text, ``None`` for
    none"""
    if units is None:
        return None
    from ..units import units_text

    return units_text(units) or None


def _magnitude(value, units):
    """`value` as a float in `units` (``None`` for none), or ``None`` if it
    isn't a number"""
    try:
        if hasattr(value, "magnitude"):
            if units is not None:
                value = value.to(units)
            return float(value.magnitude)
        if isinstance(value, bool):
            return None
        return float(value)
    except Exception:
        return None


def _header(latex, units) -> str:
    return f"${latex}$" + (f" [{units}]" if units else "")


def _plain(name) -> str:
    return str(name)


def _points(search) -> list:
    """Every point the search evaluated, ordered by the design variables'
    values: the listed ones in their lists' order, then the ranges'"""
    position = {d.name: {_solver_key(v): i for i, v in enumerate(d.values)} for d in search.lists}

    def order(point):
        listed = tuple(position[d.name].get(_solver_key(point.designs.get(d.name)), 0) for d in search.lists)
        ranged = tuple(point.u) if point.u else tuple(0.0 for _ in search.ranges)
        return listed + ranged

    return sorted(search._cache.values(), key=order)


def _solver_key(value):
    from .optimizer import _key

    return _key(value)


def _best_word(search, best) -> str:
    """What the best point is called: ``optimum``, or for a target
    ``met`` or ``closest``"""
    if search.kind != "target":
        return "optimum"
    return "met" if search.met(best) else "closest"


def _status(point, search, best, cell=None) -> str:
    if search.kind == "tradeoff":
        if any(point is b for b in best):
            return "on the front"
    elif point is best:
        return _best_word(search, best)
    if point.score is None:
        return "not evaluated: " + (point.error or "it failed")
    if not point.feasible(search.tolerance):
        missed = [rel for rel, (m, s) in zip(search.limits, point.margins)
                  if m < -search.tolerance * max(s, 1e-300) and m < -1e-12]
        if not missed:
            return "outside the limits"
        return ("misses the limit" + ("s" if len(missed) > 1 else "") + " on " + _solver.references(missed, cell))
    return "dominated" if search.kind == "tradeoff" else ""


# ---------------------------------------------------------------- the table


def _columns(search, points, latexes) -> list:
    """The table's columns for `points`, ``(header, cells, raw values,
    name)``: each design variable, then each goal's value, and a
    target's miss"""
    columns = []
    for d in search.designs:
        values = [p.designs.get(d.name) for p in points]
        sample = d.at(0.0) if d.variable is not None else next((v for v in values if v is not None), None)
        units = _shown_units(sample)
        columns.append((_header(_solver.name_latex(d.name), _units_text(units)), _numbers(values, units, gaps=True),
                        values, str(d.name)))
    for i, (goal, latex) in enumerate(zip(search.goals, latexes)):
        values = [p.values[i] if p.values else None for p in points]
        sample = next((v for v in values if v is not None), None)
        units = _shown_units(sample)
        columns.append((_header(latex, _units_text(units)), _numbers(values, units, spread=True), values, goal.text))
        if goal.kind != "target":
            continue
        # the miss, the objective less the target, in its units; a miss
        # that's rounding (Brent's method's last digits, or a trade-off's
        # constrained searches') shows as 0
        if search.kind == "target":
            noise = 1e-9 * max(abs(goal.target), search._largest, 1e-300)
        else:
            seen = [abs(p.misses[i]) for p in points if p.misses and p.misses[i] is not None]
            noise = 1e-6 * max([abs(goal.target), *seen, 1e-300])
        misses = [None if not p.misses or p.misses[i] is None else _miss(goal, p.misses[i], noise) for p in points]
        sample = next((m for m in misses if m is not None), None)
        units = getattr(sample, "units", None)
        header = "miss" if len(search.goals) == 1 else f"${latex}$ miss"
        columns.append((header + (f" [{_units_text(units)}]" if _units_text(units) else ""),
                        _numbers(misses, units, spread=True), misses, f"{goal.text} miss"))
    return columns


def _miss(goal, miss, noise):
    """A target goal's miss as a quantity in the target's units (a
    temperature as a difference), 0 if it's rounding"""
    from ..units import Quantity
    from .optimizer import _difference_units

    miss = miss if abs(miss) > noise else 0.0
    return miss if goal.units is None else Quantity(miss, _difference_units(goal.units))


def _render(caption, columns, points, bold=()) -> str:
    """A Markdown table under an italic caption; the rows of `bold` in
    bold"""
    lines = [f"*{_markdown_text(caption)}*", "",
             "| " + " | ".join(c[0] for c in columns) + " |",
             "|" + "".join("---|" if i else ":---|" for i in range(len(columns)))]
    for i, point in enumerate(points):
        cells = [_markdown_text(str(c[1][i])) for c in columns]
        if any(point is b for b in bold):
            cells = [f"**{c}**" if c else c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_markdown(search: Search, result: FrontResult | Result, latexes: str | list[str], caption: str,
                   cell: CellRef | None = None) -> str:
    """The points `search` evaluated, as a Markdown table under an
    italic caption: every listed value or combination, the grid's points
    over ranges, and the optimum, in bold (a trade-off's front points).
    The local search's other points, which crowd round the optimum, are
    counted in the caption.

    A pipe table, as the formula library's tables are, so that the
    headers' math is typeset in every notebook front end (an HTML table's
    isn't in VS Code's), and pandoc makes it a LaTeX table in the PDF
    export.

    :param latexes: the objectives as LaTeX, for their headers (one, or
        a list for a trade-off)
    :param caption: the table's caption, plain text
    :param cell: the call's cell, which a limit in another cell is
        named with
    """
    latexes = [latexes] if isinstance(latexes, str) else list(latexes)
    if search.kind == "tradeoff":
        best = list(result.front)
        bests = best
    else:
        best = result.best
        bests = [best] if best is not None else []
    evaluated = _points(search)
    points = [p for p in evaluated if p.grid or not search.ranges or any(p is b for b in bests)]
    left = len(evaluated) - len(points)
    if left:
        if search.kind == "tradeoff":
            best_text = "the front's"
        else:
            best_text = {"optimum": "the optimum", "met": "the design that meets the target",
                         "closest": "the closest design"}[_best_word(search, best)] if best is not None else "the best"
        caption += (f" (the grid's points and {best_text}" + (" points" if search.kind == "tradeoff" else "")
                    + f"; {left} more " + ("point of the local search isn't" if left == 1
                                           else "points of the local search aren't") + " listed)")
    columns = _columns(search, points, latexes)
    statuses = [_status(p, search, best, cell) for p in points]
    if any(statuses):
        columns.append(("", statuses, statuses, ""))
    return _render(caption, columns, points, bests)


def front_table(search: Search, result: FrontResult, latexes: list[str],
                caption: str) -> tuple[str, list[str], list[tuple]]:
    """A trade-off's front: ``(markdown, names, rows)``, the table the
    cell shows, and the :class:`~kilojoule._optimize.Front`'s column
    names and rows"""
    columns = _columns(search, result.front, latexes)
    names = [c[3] for c in columns]
    rows = [tuple(c[2][i] for c in columns) for i in range(len(result.front))]
    return _render(caption, columns, result.front), names, rows


def _markdown_text(text) -> str:
    """Plain `text` that Markdown shows as written: its ``|``, ``*``,
    ``_``, ``$`` and backslashes escaped"""
    for char in "\\|*_$`":
        text = text.replace(char, "\\" + char)
    return text


def _numbers(values, units, spread=False, gaps=False) -> list:
    """`values`' cells: numbers to the decimals the column needs, in
    `units`; anything else as text

    :param spread: also enough decimals to show the spread of the values
        to 3 significant figures, as an objective near its optimum needs
        (999.843 to 999.975 kg/m³ rather than 999.8 to 1000.0)
    :param gaps: instead, enough decimals to show the smallest gap
        between two of the values to 2 significant figures, as a design
        variable's column needs (0.010, 0.510, … 3.978, 4.006 °C, the
        grid's points and the optimum between two of them)

    Whole numbers have no decimals.
    """
    from ..organization import column_decimals, _format_number, table_sig_figs, table_max_decimals

    # to 12 figures: 0.01 °C from 273.16 K isn't 0.009999999999
    magnitudes = [None if v is None else _magnitude(v, units) for v in values]
    magnitudes = [m if m is None or not math.isfinite(m) else float(f"{m:.12g}") for m in magnitudes]
    numbers = [m for m in magnitudes if m is not None]
    decimals = column_decimals(numbers)
    if spread and decimals is not None and len(numbers) > 1 and max(numbers) > min(numbers):
        needed = 2 - math.floor(math.log10(max(numbers) - min(numbers)))
        decimals = max(decimals, min(needed, table_max_decimals))
    distinct = sorted(set(numbers))
    if distinct and all(float(n).is_integer() for n in distinct):
        decimals = 0
    elif gaps and len(distinct) > 1:
        gap = min(b - a for a, b in zip(distinct, distinct[1:]))
        decimals = min(max(1 - math.floor(math.log10(gap)), 0), table_max_decimals)
    cells = []
    for value, magnitude in zip(values, magnitudes):
        if value is None:
            cells.append("-")
        elif magnitude is None:
            cells.append(str(value))
        else:
            cells.append(_format_number(magnitude, decimals, table_sig_figs))
    return cells


# ---------------------------------------------------------------- the plot


def plot_axis(search: Search) -> tuple[_Design | None, str | None]:
    """The design variable a plot draws the objective against, or a note
    saying why there's no plot"""
    if len(search.ranges) > 1:
        names = _solver._join([f"${_solver.name_latex(d.name)}$" for d in search.ranges])
        return None, (f"`plot` draws the objective against one design variable, and this search is over "
                      f"{len(search.ranges)} ranges ({names}): `#[table]` lists the points evaluated")
    axis = search.ranges[0] if search.ranges else search.lists[0]
    others = [d for d in search.lists if d is not axis]
    curves = 1
    for d in others:
        curves *= len(d.values)
    if curves > max_curves:
        return None, (f"`plot` draws a curve for each combination of the other design variables' values, and "
                      f"there are {curves}, more than {max_curves}: `#[table]` lists the points evaluated")
    return axis, None


def figure_html(search: Search, result: Result, axis: _Design, objective_latex: str, caption: str) -> str:
    """The objective against design variable `axis`, as an HTML
    ``<figure>`` holding a PNG

    :param objective_latex: the objective as LaTeX, for the axis label
    :param caption: the figure's caption and alt text, plain text
    """
    png = _png(search, result, axis, objective_latex)
    _sources.record_software("Matplotlib", "plots")
    b64 = base64.b64encode(png).decode("ascii")
    alt = _html.escape(caption)
    return ('<figure style="text-align:center">'
            f'<img src="data:image/png;base64,{b64}" alt="{alt}" style="max-width:100%">'
            f"<figcaption>{alt}</figcaption></figure>")


def _png(search, result, axis, objective_latex) -> bytes:
    """The plot, as PNG bytes. A label matplotlib's mathtext can't draw
    is drawn as plain text instead."""
    try:
        return _draw(search, result, axis, objective_latex, math=True)
    except Exception as error:  # mathtext's parser: ValueError, ParseFatalException
        logger.debug("optimizer plot: drawing the labels as plain text (%s)", error)
        return _draw(search, result, axis, objective_latex, math=False)


def _draw(search, result, axis, objective_latex, math) -> bytes:
    import matplotlib  # kilojoule's defaults, through its import hook
    from matplotlib.figure import Figure

    from .. import styles
    from .._params import NO_COLOR_LINES

    del matplotlib
    points = _points(search)
    best = result.best
    others = [d for d in search.lists if d is not axis]

    def label(latex, plain, units):
        text = f"${latex}$" if math else plain
        return text + (f" [{units}]" if units else "")

    # the axis: numbers in one units, or categories
    if axis.variable is not None:
        sample = axis.at(0.0)
        categories = None
    else:
        sample = axis.values[0]
        numbers = [_magnitude(v, _shown_units(sample)) for v in axis.values]
        categories = None if all(n is not None for n in numbers) else list(axis.values)
    x_units = _shown_units(sample) if categories is None else None

    def x_of(point):
        value = point.designs[axis.name]
        if categories is not None:
            return float(next(i for i, v in enumerate(categories) if _solver_key(v) == _solver_key(value)))
        return _magnitude(value, x_units)

    valued = [p for p in points if p.value is not None]
    y_sample = best.value if best is not None and best.value is not None else (valued[0].value if valued else None)
    y_units = _shown_units(y_sample)

    def y_of(point):
        return None if point.value is None else _magnitude(point.value, y_units)

    figure = Figure(figsize=(8, 5))
    ax = figure.add_subplot()
    combinations = list(itertools.product(*(d.values for d in others))) or [()]
    colors = [f"C{i}" for i in range(len(combinations))]
    single = len(combinations) == 1
    continuous = axis.variable is not None
    shaded = set()
    for n, (combination, color) in enumerate(zip(combinations, colors)):
        # without color, a curve is told by its dashes, and listed points by their shape
        dashes, dot = "-", "o"
        if styles.no_color:
            dashes = NO_COLOR_LINES[n % len(NO_COLOR_LINES)][1]
            dot = "osD^vPX<"[n % 8]
        fixed = {d.name: _solver_key(v) for d, v in zip(others, combination)}
        curve = [p for p in points if all(_solver_key(p.designs.get(n)) == k for n, k in fixed.items())]
        curve.sort(key=lambda p: x_of(p))
        xs = [x_of(p) for p in curve]
        ys = [y_of(p) for p in curve]
        name = None
        if combination:
            parts = [(f"${_solver.name_latex(d.name)}$" if math else _plain(d.name)) + f" = {_value_text(v)}"
                     for d, v in zip(others, combination)]
            name = ", ".join(parts)
        if continuous:
            ax.plot(xs, [float("nan") if y is None else y for y in ys], linestyle=dashes, color=color, label=name)
        good = [(x, y) for p, x, y in zip(curve, xs, ys)
                if y is not None and p.feasible(search.tolerance) and (p.grid or not continuous)]
        missed = [(x, y) for p, x, y in zip(curve, xs, ys)
                  if y is not None and not p.feasible(search.tolerance) and (p.grid or not continuous)]
        failed = [x for p, x in zip(curve, xs) if p.score is None]
        marker_label = ("grid points" if continuous else "points") if single else (None if continuous else name)
        if good:
            ax.plot(*zip(*good), dot, color=color, markersize=5, label=marker_label)
        if missed:
            ax.plot(*zip(*missed), dot, markerfacecolor="white", markeredgecolor=color, markersize=6,
                    label="outside the limits" if single and not continuous else None)
        if failed and not (single and continuous):
            ax.plot(failed, [0.0] * len(failed), "x", color=color, markersize=8, clip_on=False,
                    transform=ax.get_xaxis_transform(), label="not evaluated" if single else None)
        if single and continuous:
            # stretches of points outside the limits, or not evaluated
            for i, p in enumerate(curve):
                kind = ("failed" if p.score is None else
                        "missed" if not p.feasible(search.tolerance) else None)
                if kind is None:
                    continue
                low = xs[i] if i == 0 else (xs[i - 1] + xs[i]) / 2
                high = xs[i] if i == len(xs) - 1 else (xs[i] + xs[i + 1]) / 2
                text = {"failed": "not evaluated", "missed": "outside the limits"}[kind]
                look = {"color": "0.5" if kind == "failed" else "C3", "alpha": 0.15}
                if styles.no_color and kind == "missed":
                    look = {"facecolor": "none", "edgecolor": "0.6", "hatch": "//"}
                ax.axvspan(low, high, **look, linewidth=0,
                           label=None if kind in shaded else text)
                shaded.add(kind)
    if not single and any(p.score is not None and not p.feasible(search.tolerance) for p in points):
        ax.plot([], [], "o", markerfacecolor="white", markeredgecolor="0.3", markersize=6,
                label="outside the limits")
    if search.kind == "target":
        target = _magnitude(search.value, y_units)
        if target is not None:
            ax.axhline(target, color="black", linestyle="--", linewidth=1,
                       label=f"target, {_value_text(search.value)}")
    if best is not None and best.value is not None:
        name = _best_word(search, best) + ", " + ", ".join(
            (f"${_solver.name_latex(d.name)}$" if math else _plain(d.name)) + f" = {_value_text(best.designs[d.name])}"
            for d in [axis] + others)
        ax.plot([x_of(best)], [y_of(best)], "*", color="black", markersize=16, zorder=5, label=name)
    if categories is not None:
        ax.set_xticks(range(len(categories)), [str(v) for v in categories])
        ax.set_xlim(-0.5, len(categories) - 0.5)
    ax.set_xlabel(label(_solver.name_latex(axis.name), _plain(axis.name),
                        _units_text(x_units)))
    ax.set_ylabel(label(objective_latex, search.text, _units_text(y_units)))
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize="small")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100)
    return buffer.getvalue()


# ---------------------------------------------------------------- a trade-off's plot


#: the most pairs of objectives a trade-off's plot draws
max_pairs = 6


def front_plot_note(search: Search) -> None:
    """Why a trade-off has no plot, or ``None``"""
    k = len(search.goals)
    pairs = k * (k - 1) // 2
    if pairs > max_pairs:
        return (f"`plot` draws each pair of objectives, and {k} objectives make {pairs} pairs, more than "
                f"{max_pairs}: the table lists the front")
    return None


def front_figure_html(search: Search, result: FrontResult, latexes: list[str], caption: str) -> str:
    """A trade-off's front, objective against objective (each pair, for
    more than two), as an HTML ``<figure>`` holding a PNG"""
    try:
        png = _draw_front(search, result, latexes, math=True)
    except Exception as error:  # mathtext's parser
        logger.debug("trade-off plot: drawing the labels as plain text (%s)", error)
        png = _draw_front(search, result, latexes, math=False)
    _sources.record_software("Matplotlib", "plots")
    b64 = base64.b64encode(png).decode("ascii")
    alt = _html.escape(caption)
    return ('<figure style="text-align:center">'
            f'<img src="data:image/png;base64,{b64}" alt="{alt}" style="max-width:100%">'
            f"<figcaption>{alt}</figcaption></figure>")


def _draw_front(search, result, latexes, math) -> bytes:
    import matplotlib  # kilojoule's defaults, through its import hook
    from matplotlib.figure import Figure

    del matplotlib
    goals = search.goals
    k = len(goals)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    columns = min(3, len(pairs))
    rows = -(-len(pairs) // columns)
    figure = Figure(figsize=(8 if len(pairs) == 1 else 4.2 * columns, 5 if len(pairs) == 1 else 3.8 * rows))
    front = list(result.front)
    others = [p for p in search._cache.values()
              if p.values and p.feasible(search.tolerance) and not any(p is f for f in front)]
    units = []
    for i in range(k):
        sample = next((p.values[i] for p in front + others if p.values), None)
        units.append(_shown_units(sample))

    def numbers(points, i):
        return [_magnitude(p.values[i], units[i]) for p in points]

    def label(i):
        text = f"${latexes[i]}$" if math else goals[i].text
        unit = _units_text(units[i])
        direction = {"maximize": "maximized", "minimize": "minimized", "target": "closest to"}[goals[i].kind]
        if goals[i].kind == "target":
            direction += f" {_value_text(goals[i].value)}"
        return text + (f" [{unit}]" if unit else "") + f" ({direction})"

    markers = ["*", "D", "^", "s", "v", "P"]
    for n, (i, j) in enumerate(pairs):
        ax = figure.add_subplot(rows, columns, n + 1)
        if others:
            ax.plot(numbers(others, i), numbers(others, j), ".", color="0.6", alpha=0.5, markersize=4,
                    label="other designs evaluated")
        if front:
            order = sorted(range(len(front)), key=lambda m: (numbers(front, i)[m] or 0.0))
            xs = [numbers(front, i)[m] for m in order]
            ys = [numbers(front, j)[m] for m in order]
            # a line only where the front is one curve: two objectives
            # over ranges alone; listed values or a third objective make
            # pieces a line would zigzag between
            curve = search.ranges and not search.lists and len(goals) == 2
            ax.plot(xs, ys, "o-" if curve else "o", color="C0", markersize=6, label="front")
        for g, anchor in enumerate(result.anchors[:len(markers)]):
            name = f"${latexes[g]}$" if math else goals[g].text
            ax.plot(numbers([anchor], i), numbers([anchor], j), markers[g], color="black",
                    markersize=12 if g == 0 else 8, zorder=5, label=f"best {name} alone")
        target_lines = []
        for g, axis_line in ((i, ax.axvline), (j, ax.axhline)):
            if goals[g].kind == "target":
                target = _magnitude(goals[g].value, units[g])
                if target is not None:
                    name = f"${latexes[g]}$" if math else goals[g].text
                    target_lines.append(axis_line(target, color="black", linestyle="--", linewidth=1,
                                                  label=f"target for {name}, {_value_text(goals[g].value)}"))
        ax.set_xlabel(label(i))
        ax.set_ylabel(label(j))
        ax.grid(True, alpha=0.3)
        if n == 0:
            ax.legend(fontsize="small")
        elif target_lines:
            ax.legend(handles=target_lines, fontsize="small")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100)
    return buffer.getvalue()


def _value_text(value) -> str:
    """A design value as plain text, for a legend: ``14.2 kPa``"""
    if hasattr(value, "magnitude"):
        units = _units_text(_shown_units(value))
        if units is not None and units != str(value.units) and hasattr(value, "to"):
            value = value.to(_shown_units(value))
        return _digits.as_text(float(value.magnitude), 4) + (f" {units}" if units else "")
    if isinstance(value, float):
        return _digits.as_text(value, 4)
    return str(value)


# ---------------------------------------------------------------- the derivation


def derivation_markdown(search: Search, best: Point, objective: str, numeric_to_string: Callable,
                        role: Callable) -> str:
    """How a symbolic search found `best`, as Markdown for the report: the
    objective as a formula in the design variables, its derivative (or
    gradient) set to zero, or the formula set to the target, where that
    holds, and the candidates it was compared with; ``""`` if `best` wasn't
    found symbolically

    :param objective: the objective's LaTeX
    :param role: styles a design variable's LaTeX
    """
    import ast

    import sympy

    from .optimizer import _fixed_key, _signed

    fixed = {d.name: best.designs[d.name] for d in search.lists}
    derivation = search.derivations.get(_fixed_key(fixed))
    if derivation is None:
        return ""
    ranges = search.ranges
    # in symbols that know their sign, (1/p)**0.2857 is p**(-0.2857)
    signed = _signed(ranges)
    formula = sympy.expand_power_base(sympy.powdenest(derivation.formula.subs(signed), force=True), force=True)
    names = {d.variable.symbol: role(_solver.name_latex(d.name)) for d in ranges}
    names.update({signed[x]: name for x, name in list(names.items())})

    def tex(expression):
        # 2.502 \times 10^{9}, as kiloJoule writes numbers elsewhere
        # parenthesize_super: a name with a raised mark ahead of it has a
        # ^ in its LaTeX, and is one symbol: {name}^{2}, not (name)^{2}
        return _complex.expression_latex(_rounded(expression), symbol_names=names, parenthesize_super=False).replace(
            r" \cdot 10^{", r" \times 10^{")

    simple = isinstance(search.node, (ast.Name, ast.Subscript, ast.Attribute))
    rows = []
    if derivation.kind == "target":
        goal = search.goals[0]
        value = goal.value if goal.formula_units == goal.units else goal.value.to(goal.formula_units)
        target = numeric_to_string(value).strip()
        rows.append(f"  {objective} &= {tex(formula)} = {target}")
    else:
        rows.append(f"  {objective} &= {tex(formula)}")
        d_ = "d" if len(ranges) == 1 else "\\partial"
        for d in ranges:
            x = signed[d.variable.symbol]
            of = (f"\\frac{{{d_} {objective}}}{{{d_} {names[x]}}}" if simple
                  else f"\\frac{{{d_}}}{{{d_} {names[x]}}}\\left( {objective} \\right)")
            rows.append(f"  {of} &= {tex(sympy.diff(formula, x))} = 0")
    text = _labels.numbered("\\begin{align}\n" + " \\\\\n".join(rows) + "\n\\end{align}")

    def at(values):
        return ", ".join(f"{names[d.variable.symbol]} = {numeric_to_string(d.variable.quantity(values[d.variable.symbol])).strip()}"
                         for d in ranges if d.variable.symbol in values)

    inside = [r for r in derivation.roots if all(d.variable.low <= r.get(d.variable.symbol, d.variable.low)
                                                 <= d.variable.high for d in ranges)]
    outside = [r for r in derivation.roots if r not in inside]
    holds = "It holds" if derivation.kind == "target" else (
        "It's zero" if len(ranges) == 1 else "They're all zero")
    if inside:
        sentence = f"{holds} at " + _solver._join([f"${at(r)}$" for r in inside])
    else:
        sentence = f"{holds} nowhere in the range" + ("s" if len(ranges) > 1 else "")
    if outside:
        beyond = ", outside the range" + ("s" if len(ranges) > 1 else "")
        listed = _solver._join([f"${at(r)}$" for r in outside])
        sentence += f" (and at {listed}{beyond})" if inside else f": only at {listed}{beyond}"
    sentence += "."
    units = []
    shown = search.goals[0].formula_units if derivation.kind == "target" else getattr(search.objective, "units", None)
    if _units_text(shown):
        units.append(f"${objective}$ in {_units_text(shown)}")
    units += [f"${names[d.variable.symbol]}$ in {_units_text(d.variable.units)}" for d in ranges
              if _units_text(d.variable.units)]
    if units:
        sentence += " The formula has " + _solver._join(units) + "."
    if derivation.kind == "optimum":
        others = [p for p in derivation.points if p is not best and p.score is not None]
        word = "largest" if search.kind == "maximize" else "smallest"
        if others and len(others) <= 4:
            for p in others:
                search.follow(p)
            listed = _solver._join([f"${objective} = {numeric_to_string(p.value).strip()}$ at "
                                    f"${_point_at(p, ranges, names, numeric_to_string)}$" for p in others])
            where = "the ends of the range" if len(ranges) == 1 else "the boundary of the ranges"
            sentence += f" Compared with {where}, where {listed}, it's the {word}."
        elif others:
            sentence += (f" Compared with the {len(others)} other candidates on the boundary of the ranges, it's "
                         f"the {word}.")
    if search.lists:
        given = ", ".join(f"{_solver.name_latex(d.name)} = {numeric_to_string(fixed[d.name]).strip()}"
                          for d in search.lists)
        text = f"With ${given}$:\n\n" + text
    return text + "\n\n" + sentence


def _point_at(point, ranges, names, numeric_to_string) -> str:
    return ", ".join(f"{names[d.variable.symbol]} = {numeric_to_string(point.designs[d.name]).strip()}"
                     for d in ranges)


def _rounded(expression, figures=4):
    """`expression` with its floats to `figures` significant figures, and
    those that are whole numbers as integers (``3.0 - 2.0 r`` as ``3 - 2
    r``)"""
    import sympy

    # an exponent keeps the figures it was given (k = 0.2857: p**1.2857)
    exponents = {p.exp for p in expression.atoms(sympy.Pow) if isinstance(p.exp, sympy.Float)}
    replaced = {}
    for number in expression.atoms(sympy.Float):
        kept = figures + 2 if number in exponents else figures
        value = float(_digits.as_text(float(number), kept))
        if value.is_integer() and abs(value) < 1e6:  # 2.502e9 isn't 2502000000
            replaced[number] = sympy.Integer(int(value))
        else:
            replaced[number] = _digits.sympy_float(number, kept)
    return expression.xreplace(replaced)
