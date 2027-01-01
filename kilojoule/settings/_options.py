"""The settings an editor's Settings view offers, in words

Everything :data:`kilojoule.params` holds can be set in a settings file or
in ``setup()``. These are the ones a notebook changes most: what a
calculation shows, how the solver works and how uncertainty is followed,
each with the choices to pick from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Choice:
    """A value an option can have

    :ivar value: the value, as ``setup()`` takes it
    :ivar label: it in words, short enough to go beside the option's name
    :ivar detail: more of what it does, if the label doesn't say it all
    """

    value: Any
    label: str
    detail: str = ""


@dataclass(frozen=True)
class Option:
    """A setting the view offers

    :ivar key: its name in :data:`kilojoule.params`
    :ivar label: what it's called in the view
    :ivar choices: the values to pick from. A setting that takes a number
        can have another, from a settings file
    :ivar units: what follows a number that isn't one of the choices
    """

    key: str
    label: str
    choices: tuple[Choice, ...]
    units: str = ""

    def text(self, value: Any) -> str:
        """A value in words

        :param value: the setting's value
        :returns: its choice's label, or the value itself
        """
        from . import toml_text

        found = next((c.label for c in self.choices if type(c.value) is type(value) and c.value == value), None)
        if found is not None:
            return found
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return f"{value:g}{self.units}"
        return toml_text(value)


def _numbers(*values, units=""):
    return tuple(Choice(v, f"{v:g}{units}") for v in values)


_METHODS = (Choice("auto", "symbolic, then numeric", "Numerically only where there's no symbolic solution"),
            Choice("symbolic", "symbolic only"), Choice("numeric", "numeric only"))

#: the view's groups: an id, a heading, and the options under it
GROUPS = (
    ("show", "What calculations show", (
        Option("display.symbolic", "Symbolic equation", (
            Choice("steps", "with its steps", "As written, with the steps of an integral or of a differential equation's solution"),
            Choice("line", "as written"),
            Choice("hide", "hidden"))),
        Option("display.numeric", "Numbers substituted", (
            Choice("factors", "with conversion factors", "Unit conversions are written as factors equal to one"),
            Choice("values", "values only"),
            Choice("hide", "hidden"))),
        Option("display.result", "Result", (Choice("show", "shown"), Choice("hide", "hidden"))),
        Option("display.equation_numbers", "Equation numbers", (
            Choice("calculation", "one for each calculation", "On its first line, however many lines it's shown on"),
            Choice("line", "on every line"),
            Choice("labeled", "only with a label", "An equation marked #[eq:name]"))),
        Option("display.significant_figures", "Significant figures", (
            Choice("auto", "as its uncertainty allows", "Rounded where the uncertainty is; an exact value has 5"), *_numbers(3, 4, 5, 6))),
        Option("display.table_significant_figures", "Significant figures in tables", _numbers(3, 4, 5, 6)),
        Option("display.vectors", "Vectors and matrices", (
            Choice("bold", "bold"), Choice("arrow", "with an arrow", "An arrow over a vector, and a matrix in bold"),
            Choice("plain", "plain"))),
        Option("display.vector_values", "A vector's value", (
            Choice("column", "a column"),
            Choice("unit vectors", "with unit vectors", "Its components along i, j and k: (3 i + 4 j) kN"))),
        Option("display.inverse_functions", "Inverse sine and the like", (
            Choice("power", "sin⁻¹", "With a -1, as on a calculator: sin⁻¹, cos⁻¹, tan⁻¹, sinh⁻¹"),
            Choice("arc", "arcsin", "By name: arcsin, arccos, arctan, arcsinh"))),
        Option("display.index_start", "First index of an array", (
            Choice(0, "0, as in the code"), Choice(1, "1, as in most textbooks", "Only what's shown changes, not the code"))),
        Option("display.strict", "A name that isn't defined", (
            Choice(False, "an unknown", "The lines that use it are shown with it marked, and the solver can find it"),
            Choice(True, "an error, as in Python", "The cell stops there"))),
        Option("display.traceback", "Errors", (
            Choice(False, "only the notebook's lines"),
            Choice(True, "with the full traceback", "Every call, in kiloJoule and the libraries it uses too"))),
    )),
    ("solver", "Solver and optimizer", (
        Option("solver.enabled", "Solve for unknowns", (
            Choice(False, "only where a cell asks", "In cells that start with %%kilojoule --solve"),
            Choice(True, "in every cell", "A cell that starts with %%kilojoule --no-solve is left as it is"))),
        Option("solver.method", "Solver's method", _METHODS),
        Option("solver.fit", "Fit to a list of measurements", (
            Choice(False, "only where it's asked", "On a line marked #[fit], or in a cell with --fit"),
            Choice(True, "in every solved cell", "An equation that holds a list of measured values is fitted, and the others are exact"))),
        Option("solver.solved_lines", "Solution", (
            Choice("in report", "after the solver's report", "The equations stay in symbols where they are"),
            Choice("in place", "in the equations", "Each is drawn again where it is, with the values, in an earlier cell's output too"))),
        Option("solver.time_limit", "Time for a symbolic solution", _numbers(2.0, 5.0, 15.0, 60.0, units=" s"), " s"),
        Option("solver.steps_time_limit", "Time for a differential equation's steps",
               _numbers(5.0, 15.0, 30.0, 45.0, units=" s"), " s"),
        Option("solver.intervals", "Intervals for a partial differential equation", _numbers(50, 100, 200, 400)),
        Option("styles.mark_resolved", "Values found", (
            Choice(False, "not marked"),
            Choice(True, "marked", "A check under what the solver found, a diamond under what the optimizer picked"))),
        Option("optimize.method", "Optimizer's method", (
            Choice("auto", "symbolic, or numeric", "Symbolically where the objective is a formula in the design variables"),
            *_METHODS[1:])),
        Option("optimize.grid_points", "Optimizer's first search", _numbers(21, 41, 81, units=" points"), " points"),
    )),
    ("uncertainty", "Uncertainty", (
        Option("display.uncertainty", "Shown", (
            Choice("hide", "nowhere"),
            Choice("result", "on results"),
            Choice("terms,result", "on results and the values substituted"),
            Choice("result,details", "on results, and how it's calculated"),
            Choice("terms,result,details", "everywhere, and how it's calculated"))),
        Option("display.table_uncertainty", "Shown in tables", (
            Choice(False, "no"),
            Choice(True, "after each value", "In the tables of states and of processes"))),
        Option("display.uncertainty_form", "Written as", (
            Choice("absolute", "an amount", "(2.50 ± 0.01) m"), Choice("relative", "a percentage", "2.50 m ± 0.4 %"))),
        Option("display.uncertainty_digits", "Digits", _numbers(1, 2)),
        Option("display.digit_style", "Uncertain digits", (
            Choice("matched", "in the color of their ±", "Gray for the inputs' uncertainty, orange for a correlation's own"),
            Choice("correlation", "in color where only a correlation's", "The other uncertain digits are plain, and their ± gray"),
            Choice("plus-minus", "plain, with each ± in color"),
            Choice("fade", "lighter the less certain they are"),
            Choice("underline", "underlined where only a correlation's"),
            Choice("plain", "plain", "Each ± is gray"))),
        Option("display.error_bars", "On a plot", (
            Choice("leaning", "leaning bars", "They lean where one value of a point follows the other; a curve has a band"),
            Choice("cross", "upright and level bars", "A curve has a band"),
            Choice("ellipse", "an ellipse", "A curve has a band"),
            Choice("hide", "hidden", "A curve's band too"))),
        Option("uncertainty.typed", "A number typed with a decimal point", (
            Choice("GUM", "as its rounding leaves it", "2.5 is ± 0.057: 1.96 times a digit over √12, as the GUM has it"),
            Choice("last digit", "± 1 in its last digit", "2.5 is ± 0.1"),
            Choice("half digit", "± half of its last digit", "2.5 is ± 0.05"),
            Choice("exact", "exact"))),
        Option("uncertainty.properties", "A property value", (
            Choice(True, "as its source reports", "kiloJoule's estimate where the source gives none"),
            Choice(False, "exact"))),
        Option("uncertainty.correlations", "A correlation's own", (
            Choice("separate", "a ± of its own", "After that of the values put in it, which alone rounds the result"),
            Choice("combined", "in one ± with the rest"),
            Choice("off", "left out", "A correlation's result is uncertain only as its inputs are"))),
        Option("uncertainty.check", "Where it's a poor estimate", (
            Choice("warn", "a warning", "Where a ± is shown and its result curves or jumps over its inputs' uncertainties"),
            Choice("off", "nothing said"))),
        Option("uncertainty.monte_carlo", "How it's found", (
            Choice(False, "to first order", "From how much a result changes with each value"),
            Choice(True, "by Monte Carlo", "With every value drawn at random 10,000 times; slower"))),
        Option("uncertainty.slow", "A differential equation's solution", (
            Choice(True, "found by solving again", "And that of a function a formula gives"),
            Choice(False, "exact, which is faster", "And a function a formula gives"))),
        Option("uncertainty.track", "Carried through calculations", (
            Choice(True, "yes"), Choice(False, "no, every value is exact"))),
    )),
)
