"""A cell's calculations, shown line by line (:class:`Calculations`)"""

from __future__ import annotations

import ast
import contextlib
import inspect
import itertools
import logging
import uuid
from string.templatelib import Template
from dataclasses import dataclass, field
from IPython.display import Markdown
from typing import Any, TYPE_CHECKING

from .. import display as _package  # its settings are read where they're used, so a new value takes effect
from .._errors import has_source, source_note
from .._showcalc import (
    CommentBlock, EquationPart, Evaluator, Rendered, Renderer, Statement, debug_logging, parse_cell,
)
from .._showcalc import cancels as _cancels
from .._showcalc import conversions as _conversions
from .._showcalc import equations as _equations
from .._showcalc import formulas as _formulas
from .. import _once, _optimize, _warnings
from .._showcalc import indices as _indices
from .._showcalc import nabla as _nabla
from .._showcalc import labels as _labels
from .._showcalc import notes as _notes
from .._showcalc import default_variables as _default_variables
from .._showcalc import rates as _rates
from .._showcalc import text as _text
from .._showcalc import calculus as _calculus
from .._showcalc import solver as _solver
from .._showcalc import unknowns as _unknowns
from .._showcalc.flow import HOOK, instrument
from .._showcalc.parse import get_node_source
from .._showcalc.render import as_assignment
from .._uncertainty import _check, _digits, _infer
from .._uncertainty._core import checked as _checked
from .._uncertainty._core import correlating as _correlating
from .._uncertainty._core import following as _following
from .. import styles as _styles
from .._tensors import _index, _matrix
from ..common import get_caller_namespace
from ..organization import QuantityTable
from ..references import _libraries
from .. import _markers
from .._markers import flat_targets as _flat_targets
from . import IN_COLAB, _in_calculations, enable_mathjax_colab, logger
from ._latex import matrix_symbol, numeric_to_string
from ._format import (
    FormatCalculation, _LIMIT_OPS, _difference_units_same, _expansion, _factors_option, _optimizer_latex,
    _source_note, _tradeoff_goals, _units_text,
)
from ._equation import Equation, Text, _CheckedEquation
from ._hooks import _Hooks, _Shown
from ._records import value_record
from ._summary import Quantities, Summary

if TYPE_CHECKING:
    from .._markers import DisplayOptions

@dataclass
class _Redraw:
    """A line shown with unknowns, kept to be drawn again once the
    solver gives them values"""

    index: int
    node: ast.stmt
    options: object
    markdown: str
    """what it shows: as first shown, until it's drawn again"""
    done: bool = False
    first: str = ""
    """what it showed first, with its unknowns"""
    result: object = None
    """what showing it first gave, for the rubric"""
    reads: dict = field(default_factory=dict)
    """the names it read that had values, and the values then: it's
    drawn again with them, though a later line gives a name another"""
    unknowns: frozenset = frozenset()
    """the unknowns it read"""
    by: object = None
    """the other cell whose solve drew it again
    (:class:`~kilojoule._showcalc.solver.CellRef`), if it was another"""
    drawn: dict = field(default_factory=dict)
    """the values of its unknowns and targets it was drawn again with:
    a later solve that gives them new ones draws it again"""
    solved: str = ""
    """it drawn with the values, where that goes after the solver's
    report and its place keeps its symbolic form"""
    kind: str | None = None
    """what it is drawn with the values: ``"checked"``, an equation with
    ✓ or ≠ after its sides' values; ``"limit"``, one with a limit instead;
    ``"fitted"``, one its unknowns were fitted to, which holds nearly;
    ``"worked out"``, a calculation; ``None`` if it shows no value"""
    holds: bool = True
    """whether it holds, for an equation or a limit"""
    relations: list = field(default_factory=list)
    """the equations and limits it made"""
    marks_only: bool = False
    """whether it's kept only to take the marks off its unknowns once
    they're solved: a differential equation, the line that declares an
    unknown, a loop"""

    @property
    def closed(self) -> bool:
        """Whether its equations are out of use: it stays as it's
        shown, whatever its names are given since"""
        return bool(self.relations) and all(rel.closed for rel in self.relations)


_line_marks = False
"""Whether a cell's output says which of the cell's lines each part of it
came from: an HTML comment, ``<!--kilojoule-line{4}-->`` or
``<!--kilojoule-line{4-6}-->``, before what a statement showed and
``<!--/kilojoule-line-->`` after it. Nothing of them shows in a notebook.
It's for a tool that puts a cell's output beside its source and has to
match the two (:mod:`kilojoule.walkthrough`, which sets it in the kernel it
runs a step in); it isn't a setting, and nothing else in kiloJoule reads
the marks. With it, text marked ``script`` is shown too."""


def _symbolic_only(options):
    """A statement's display `options` for its symbolic form alone,
    without a box or emphasis: how a solved line is left in its place
    when its solved form goes in the report"""
    from dataclasses import replace

    if options is None:
        return _markers.DisplayOptions(show="s", details="")
    return replace(options, show="s", details="", words={}, box=False, emph=False)


def _reads(node):
    """The part of statement `node` that reads values: an assignment's or
    an expression's value, else the statement"""
    return node.value if isinstance(node, (ast.Assign, ast.Expr)) else node


def _calls(node) -> bool:
    """Whether evaluating expression `node` calls a function"""
    return any(isinstance(child, ast.Call) for child in ast.walk(node))


class Calculations:
    """Display every assignment statement in a cell (or arbitrary code
    string) as a LaTeX equation progression.

    The main entry point for the `%%kilojoule` Jupyter cell magic (see
    :mod:`kilojoule.magics`): parses the cell's source into statements,
    formats each assignment via :class:`FormatCalculation`, re-displays
    non-code lines (comments) as Markdown, and executes everything else
    (expressions, non-assignment statements) directly.
    """

    def __init__(
        self,
        namespace: dict[str, Any] | None = None,
        input_string: str | None = None,
        comments: bool = True,
        progression: bool = True,
        return_latex: bool = False,
        verbose: bool | None = None,
        execute: bool = False,
        symbolic: bool = True,
        numeric: bool = True,
        rubric: str | None = None,
        passes: str | int | None = None,
        strict: bool | None = None,
        solve: str | bool | None = None,
        fit: bool | None = None,
        solved_lines: str | None = None,
        show: str | None = None,
        shown: dict[str, str] | None = None,
        uncertainty: str | bool | None = None,
        correlations: str | None = None,
        check_uncertainty: str | None = None,
        digit_style: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        :param uncertainty: words separated by commas: where the cell's
            uncertainties are shown (``"hide"``, or any of ``"terms"``,
            ``"result"`` and ``"details"``), how they're written
            (``"absolute"`` or ``"relative"``), and whether they're
            calculated: ``"monte-carlo"`` or ``"first-order"`` (all of
            them, that way), ``"on"`` (or True), ``"quick"`` (all but the slow
            ones, such as a differential equation's) or ``"off"`` (or
            False: what the cell calculates is exact). ``None``, or what
            the words don't say, is as the settings say. The cell magic's
            ``--uncertainty`` and ``--no-uncertainty``. A line's
            ``#[uncertainty=...]`` says otherwise for that line
        :param correlations: what a correlation's own uncertainty adds to
            the cell's: ``"separate"`` (a second ±), ``"combined"`` (in one
            ± with the rest) or ``"off"``; ``None`` is as the
            ``uncertainty.correlations`` setting says. The cell magic's
            ``--correlations``; a line's ``#[correlations=...]`` says
            otherwise for that line
        :param check_uncertainty: what's done where an uncertainty the cell
            shows is a poor estimate: ``"warn"`` says so, and ``"off"``
            doesn't check; ``None`` is as the ``uncertainty.check``
            setting says. The cell magic's ``--check-uncertainty``; a
            line's ``#[check_uncertainty=...]`` says otherwise for that
            line
        :param digit_style: how the cell's uncertain digits and ± are
            styled, one of :data:`kilojoule.styles.DIGIT_STYLES` with any
            colors after it; ``None`` is as the ``display.digit_style``
            setting says. The cell magic's ``--digit-style``; a line's
            ``#[digit_style=...]`` says otherwise for that line
        :param shown: what the cell shows of a stage, in words, in place of
            what `show` or the settings say of it: ``{"symbolic": "steps",
            "numeric": "factors", "result": "show"}``, each or ``"hide"``.
            The cell magic's ``--symbolic``, ``--numeric`` and
            ``--result``
        :param show: the stages the cell's calculations show, as letters:
            s (symbolic), n (numbers substituted), r (result); a capital S
            for the symbolic steps and a capital N for unit conversions as
            factors; a u after n or r for that stage's values with their
            uncertainty, and U for how the result's is calculated
            (``"SNruU"``). A statement's ``#[show=...]`` still wins.
            (Default value = None: the ``display.show`` setting, without
            the n if not `progression`)
        :param namespace: namespace to execute/evaluate statements in (Default value = None, uses the caller's namespace)
        :param input_string: source to process (Default value = None, uses the current cell's input history)
        :param comments: re-display `#`-prefixed lines as Markdown instead of code (Default value = True).
            The cell magic's ``--comments``, which is deprecated: a string
            in the cell is shown as text without it.
        :param progression: show the full symbolic -> substituted -> numeric progression rather than just the final result (Default value = True)
        :param return_latex: currently unused (Default value = False)
        :param verbose: log debug messages while processing, shown under the
            cell (see :func:`kilojoule.debug_logging`); ``None`` is as the
            ``display.verbose`` setting says. The cell magic's
            ``--verbose`` and ``--no-verbose``
        :param execute: currently unused (statements are always executed) (Default value = False)
        :param symbolic: compute the symbolic form of each statement (Default value = True)
        :param numeric: compute the numeric form of each statement (Default value = True)
        :param rubric: how calculations with a rubric marker (``#[3]``, see
            :mod:`kilojoule.rubric`) appear in the rubric by default -- any
            of the letters s (symbolic), n (numbers substituted), r (result).
            A marker's own letters (``#[3 r]``) still win. (Default value =
            None: the notebook-wide setting from
            :func:`kilojoule.rubric.set_rubric_display` if there is one,
            else match the cell's display: a statement's ``show=`` letters
            (``#[show=sr]``), else ``"snr"`` with `progression` or ``"sr"``
            without)
        :param passes: how many passes of a ``for`` loop to show, a
            number or ``"all"``; a longer loop shows the first ones, a
            :math:`\\vdots` and the last. A loop's ``#[passes=8]`` marker
            still wins. (Default value = None: 5, and for a ``while`` loop
            1, its last pass.) The cell magic's ``--passes``, which is
            deprecated in favor of the marker.
        :param strict: stop at the first undefined name, as Python does.
            Without it, an undefined name is an unknown: each line that
            uses it is shown with the unknowns highlighted, its target
            becomes an unknown too, and the cell ends with a list of them
            (see :mod:`kilojoule._showcalc.unknowns`). ``None`` is as the
            ``display.strict`` setting says, but for a cell that `solve`
            solves, which needs its unknowns. The cell magic's
            ``--strict`` and ``--no-strict``
        :param solve: solve the cell's equations for its unknowns: ``True``
            or ``False``, ``None`` for the ``solver.enabled`` setting, or a
            method, ``"auto"`` (symbolic first, then numeric),
            ``"symbolic"`` or ``"numeric"``, to solve that way rather than
            the ``solver.method`` setting's. After each statement, the
            equations with unknowns that can be solved are, and the output
            says which and gives the values (see
            :mod:`kilojoule._showcalc.solver`). (Default value = None)
        :param fit: fit the cell's unknowns to the measurements in its
            equations that hold a list of them, such as ``Nu_m ==
            C*Re_m**n``, as ``#[fit]`` on each would; every other equation
            holds exactly. ``None`` is as the ``solver.fit`` setting says.
            The cell magic's ``--fit`` and ``--no-fit``
        :param **kwargs: passed through to :class:`FormatCalculation` for each statement
        :raises TypeError: for `repeat_for` or `repeat_n`, which were
            removed: a ``for`` loop in the cell does what they did
        """
        for name in ("repeat_for", "repeat_n"):
            if kwargs.get(name):
                raise TypeError(
                    f"`{name}` was removed: write a for loop in the cell instead "
                    "(in a terminal, kilojoule migrate NOTEBOOK.ipynb rewrites a notebook's cells)"
                )
            kwargs.pop(name, None)
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self._labels = _labels.registry(self.namespace)
        self.cell_string = input_string or self.namespace["_ih"][-1]
        # a line that is the derivative of an equation is read as the equation it gives; the
        # lines replaced, by number, with the equation each was the derivative of
        self._run_string, self._rates = _rates.replaced(self.cell_string)
        self._run_string = _default_variables.written_out(self._run_string, self.namespace)  # d(T) is kj.d(T)
        self.input_lines = self._run_string.split("\n")
        self.output = ""
        self.progression = progression
        if isinstance(uncertainty, bool):
            uncertainty = "on" if uncertainty else "off"
        # what the cell shows: its letters, or None, and its words for a stage
        self._letters, self._words = None, {}
        for stage, choice in (shown or {}).items():
            choices = _markers.SHOW_WORDS.get(stage)
            if choices is None or choice not in choices:
                raise TypeError(f"shown takes {', '.join(_markers.SHOW_WORDS)}, each one of its words"
                                + (f" ({', '.join(choices)})" if choices else "") + f"; not {stage!r}: {choice!r}")
            self._words[stage] = choice
        self._uncertainty_form = level = None
        if correlations is not None and correlations not in _markers.CORRELATION_CHOICES:
            raise TypeError("correlations takes 'separate', 'combined' or 'off', "
                            f"not {correlations!r}")
        self._correlations = correlations
        if check_uncertainty is not None and check_uncertainty not in _markers.CHECK_CHOICES:
            raise TypeError(f"check_uncertainty takes 'warn' or 'off', not {check_uncertainty!r}")
        self._doubted = set()  # the lines whose uncertainty was said to be a poor estimate
        self._unshown = set()  # the lines in a loop or an if that's hidden
        try:
            self._digit_style = None if digit_style is None else _styles.digit_style(digit_style)
            if show is not None:
                self._letters = _markers.parse_show(show)
            if uncertainty is not None:
                places, self._uncertainty_form, level = _markers.parse_uncertainty(uncertainty)
                if places is not None:
                    self._words["uncertainty"] = places
        except ValueError as error:
            raise TypeError(str(error)) from None
        self.comments = comments
        self.kwargs = kwargs
        self.execute = execute
        self.symbolic = symbolic
        self.numeric = numeric
        self.cell_output = ""
        if rubric:
            self.rubric_display = _markers.normalize_display(rubric)
        else:
            # None: each item matches how its statement is displayed
            self.rubric_display = _markers.default_display
        # None: 5 for a for loop, 1 (the last) for a while loop
        self.passes = _markers.normalize_passes(passes) if passes else None
        from .._params import SOLVED_LINES, SOLVER_METHODS, params

        self.verbose = params["display.verbose"] if verbose is None else verbose
        self.strict = (params["display.strict"] and not solve) if strict is None else strict
        if solve is not None and not isinstance(solve, bool) and solve not in SOLVER_METHODS:
            raise TypeError(
                f"solve must be True, False, None or one of {', '.join(map(repr, SOLVER_METHODS))}, "
                f"not {solve!r}")
        # whether the solver runs on this cell, and how
        self.solve = params["solver.enabled"] if solve is None else bool(solve)
        self.solve_method = solve if isinstance(solve, str) else params["solver.method"]
        # whether an equation that holds a list of measured values is fitted, with no #[fit]
        self.fit = params["solver.fit"] if fit is None else fit
        self._fitted_nodes = set()  # the ids of the statements that are, for drawing them again
        if fit and not self.solve:
            logger.warning("%%kilojoule --fit: nothing is fitted in a cell that isn't solved. Add --solve")
        # whether a solved line is drawn after the report, not in its place
        if solved_lines is not None and solved_lines not in SOLVED_LINES:
            raise TypeError(f"solved_lines must be one of {', '.join(map(repr, SOLVED_LINES))}, not {solved_lines!r}")
        self._in_report = (solved_lines or params["solver.solved_lines"]) == "in report"
        # the relations whose solutions the report has written out; here, not where a cell's
        # parts are run, since a plain call (kj.solve) runs its equations its own way
        self._written_relations = []
        self._check_explained = False  # whether a note has said how equations are checked
        # --no-solve: the optimizer doesn't search either
        self._no_search = solve is False
        self._optimizing = False  # whether the cell calls maximize(...) or minimize(...)
        self.lenient = None  # the cell's unknowns, while it runs
        self._in_compound = False
        self._body_equations = {}  # row -> EquationPart, #= lines in bodies
        self._display_options = {}

        token = _in_calculations.set(True)
        lines = _infer.cell_lines.set(self.input_lines)  # where a typed number's digits are read
        try:
            with (debug_logging(self.verbose), _following(level), _correlating(correlations),
                  _checked(check_uncertainty)):
                self.process_body()
        finally:
            _infer.cell_lines.reset(lines)
            _in_calculations.reset(token)

    def process_body(self) -> None:
        """Process `self.cell_string` top to bottom and display the accumulated
        result as a single Markdown block

        Parses the source (:func:`~kilojoule._showcalc.parse_cell`), and
        adds each statement's output from :meth:`process_node`, in order.
        With `self.comments`, the comment text before, between and after
        the statements is shown as Markdown in its place.

        Markers are never shown in the notebook, even with `self.comments`.
        Rubric markers (``#[3] label``, see :mod:`kilojoule.rubric`) define
        rubric items -- including each marked calculation's LaTeX stages
        -- stored in the displayed output's metadata, where
        :func:`kilojoule.rubric.export_rubric` reads them from the saved
        notebook. A marker's display options (``#[hide]``, ``#[box]``,
        ``#[show=sr]``) apply to its statement. A comment that starts like
        a marker but isn't one, or options that apply to no statement, are
        logged as warnings.

        If a statement raises, the output so far is displayed, including
        the failing statement's equation as far as it got, and the error
        is raised with a note giving the statement's cell lines.
        """
        self.cell_output = ""
        self.lenient = None if self.strict else _unknowns.Session(self.namespace)
        cell = parse_cell(self._run_string)
        self.tree = cell.tree
        if self.lenient is not None:
            # the points call forms' variables take their units from
            self.lenient.tree = cell.tree
        # values its last run solved are unknowns again
        self._cell = _solver.current_cell(cell.tree)
        if self.lenient is not None:
            self.lenient.running = self._cell
        registry = _unknowns.registry(self.namespace)
        # this cell's last output is replaced, not updated
        registry.outputs = [c for c in registry.outputs if not self._cell.reruns(c._cell)]
        self._cleared = []
        self._touched = []  # other cells' outputs to update
        self._notes = {}  # the notes given by markers, by their row
        self._named = {}  # what formulas' text has said variables are: (LaTeX, what it is) -> its line
        if registry.relations or registry.solved or registry.given or registry.limits:
            self._cleared = _solver.forget_cell(registry, self.namespace, self._cell, given=self.solve)
            # other cells' lines drawn with values just cleared show
            # their unknowns again
            for other in registry.outputs:
                if other._undraw():
                    self._touch(other)
        for row, message in cell.marker_problems:
            # the cell's first line is the %%kilojoule line
            logger.warning("%%%%kilojoule cell, line %d: %s", row + 1, message)
        rubric_markers = cell.rubric_markers
        options = cell.display_options
        self._body_equations = cell.body_equations
        self._display_options = options
        self._number_labels(cell, options)
        if self.lenient is None:
            self._run_parts(cell, rubric_markers, options)
            return
        self.lenient.adopt()  # x = Unknown("m") in an ordinary cell
        self.lenient.start()
        try:
            self._run_parts(cell, rubric_markers, options)
        finally:
            self.lenient.give_back()

    def _run_parts(self, cell, rubric_markers, options):
        """Process the parts of the parsed `cell`, in order, and display
        the result (:meth:`process_body`)"""
        marked_stmts = {cm.stmt for cm in rubric_markers if cm.stmt is not None}
        # lines with design variables are drawn again once the optimizer
        # gives them values, as the solver's unknowns are
        self._optimizing = not self.strict and not self._no_search and any(
            isinstance(part, Statement) and self._optimization_call(part.node) is not None for part in cell.parts)
        captured = {}
        self._captured = captured
        self._redraws = {}
        self._finds = []
        self._find_targets = []  # (entry, target node): an answer the solver finds is read again
        self._marked_values = {}  # statement index -> what it assigned, for its rubric item
        last = max((part.index for part in cell.parts if isinstance(part, Statement)), default=None)
        try:
            for part in cell.parts:
                match part:
                    case Statement(index=index, node=node):
                        start = len(self.cell_output)
                        result = self.process_node(node, options.get(index))
                        if index in marked_stmts:
                            captured[index] = result
                        self._keep_for_redraw(index, node, options.get(index), result, start)
                        self._mark_lines(start, node.lineno + 1, node.end_lineno + 1)
                        self._after_statement(options.get(index), last=index == last)
                        _libraries.note_node(node, self.namespace)
                        if options.get(index) is not None and options[index].find:
                            self._found(node, options[index].find_rows)
                        if index in marked_stmts:
                            self._marked_values[index] = self._assigned(node, result, options.get(index))
                        if isinstance(result, _Shown):
                            # #= lines in its bodies, for their markers
                            for row, equation in result.equations.items():
                                captured[_markers.EquationRef(row)] = equation
                    case EquationPart():
                        start = len(self.cell_output)
                        captured[part.ref] = self.process_equation(part, options.get(part.ref))
                        self._mark_lines(start, part.line.row + 1, part.line.last_row + 1)
                    case CommentBlock(text=text) if self.comments:
                        self._add_markdown(_labels.references(text, self._labels))
        except KeyboardInterrupt as error:
            # stopped by the user: at which statement
            if isinstance(part, Statement) and not has_source(error):
                error.add_note(_source_note(part.node, part.source))
            raise
        except Exception:
            # the output so far, ending with what the failing statement
            # showed (an equation's stages up to the error)
            if IN_COLAB:
                enable_mathjax_colab()
            self._template, self._complete = self.cell_output, False
            self._refresh_others()
            self._show()
            raise
        self._template, self._complete = self.cell_output, True
        self._rubric_args = (rubric_markers, captured, options)
        if IN_COLAB:
            enable_mathjax_colab()
        self._refresh_others()
        self._show()

    def _mark_lines(self, start, first, last):
        """With `_line_marks`, put a mark before and after what a statement
        added to `self.cell_output` from `start` on: the cell's lines it
        is on, `first` to `last`, the ``%%kilojoule`` line being line 1.
        What follows it and is nobody's line (the solver's report, the
        unknowns left) is then outside the marks."""
        if not _line_marks or len(self.cell_output) == start:
            return
        lines = f"{first}" if last == first else f"{first}-{last}"
        self.cell_output = (self.cell_output[:start] + f"<!--kilojoule-line{{{lines}}}-->\n\n"
                            + self.cell_output[start:] + "<!--/kilojoule-line-->\n\n")

    def _refresh_others(self):
        """Bring other cells' lines up to date with the values this cell
        left: put back those whose solved values are gone, and draw again
        those the solver gave values, or new ones. With solved lines
        in the report, the others' outputs keep their lines as
        first shown, and the ones this cell's values complete end this
        cell's output"""
        for other in _unknowns.registry(self.namespace).outputs:
            if other is not self and other._undraw():
                self._touch(other)
        solved = self._show_solved_lines(own=False)
        if solved:
            self._add_markdown(solved)
            self._template = self.cell_output

    def _show(self):
        """Display the cell's output. With lines the solver can draw
        again, it gets a display ID, so a later cell's solve can update it
        in place. Then update the other cells' outputs this run
        changed."""
        self.cell_output = self._compose()
        for problem in self._note_problems:
            logger.warning("%%%%kilojoule cell: %s", problem)
        kwargs = self._display_metadata()
        if self._redraws:
            self._display_id = uuid.uuid4().hex
            kwargs["display_id"] = self._display_id
            _unknowns.registry(self.namespace).outputs.append(self)
        _package.display(Markdown(self.cell_output), **kwargs)
        for other in self._touched:
            other._update()

    def _update(self):
        """Show this cell's output again, where it was shown, with the
        lines drawn again since, or put back"""
        self.cell_output = self._compose()
        _package.update_display(Markdown(self.cell_output), display_id=self._display_id, **self._display_metadata())

    def _display_metadata(self) -> dict:
        """The display's keyword arguments: the rubric items, the Find
        section's quantities and the look the notebook's exports have, if
        any"""
        if not self._complete:
            return {}
        saved = {}
        rubric = self._rubric_payload(*self._rubric_args)
        if rubric:
            saved["rubric"] = rubric
        if self._finds:
            self._refresh_finds()
            saved["find"] = self._finds
        from .._params import params

        if params["display.export_style"] != "current":
            # for an export made from outside the notebook
            saved["export_style"] = params["display.export_style"]
        return {"metadata": {"kilojoule": saved}} if saved else {}

    def _compose(self) -> str:
        """The cell's output, with its footnotes listed at its end"""
        output, self._note_problems = _notes.write(self._whole(), self._notes, _package.note_marks)
        return output

    def _whole(self) -> str:
        """The cell's output: its lines, each kept for drawing again in
        its place, then (unless a statement raised) the unknowns left, the
        lines another cell's solve drew again and the values cleared"""
        body = self._filled(self._template)
        if not self._complete:
            return body
        saved, self.cell_output = self.cell_output, body
        try:
            if self.lenient is not None:
                left = self.lenient.summary()
                names = [name for redraw in self._redraws.values() for name in self._names(redraw)]
                self._add_markdown(self._without_marks(left, names) if self._in_report else left)
            self._add_markdown(self._drawn_note())
            if self._cleared:
                self._add_markdown(self._cleared_note())
            if self.lenient is not None:
                self._add_report(self._set_aside_note())
            return self.cell_output
        finally:
            self.cell_output = saved

    def _touch(self, other):
        if not any(other is c for c in self._touched):
            self._touched.append(other)

    def _found(self, node, rows=()):
        """Keep the targets of a statement marked ``find`` (one of its
        part's answers), or of the assignments its markers mark in its
        body, and the units of their values once it's done, for the
        student version's scaffold (:mod:`kilojoule.assignments`)"""
        assignments = _markers.found_assignments(node, rows)
        if not assignments:
            logger.warning("%%%%kilojoule cell, line %d: `find` marks the line that calculates an answer, "
                           "and this one assigns nothing", node.lineno + 1)
            return
        flat = []
        for assignment in assignments:
            targets = list(assignment.targets) if isinstance(assignment, ast.Assign) else [assignment.target]
            while targets:
                target = targets.pop(0)
                if isinstance(target, (ast.Tuple, ast.List)):
                    targets[:0] = target.elts
                else:
                    flat.append((target, assignment.lineno))
        for target, lineno in flat:
            value = self._target_value(target)
            found = {"target": ast.unparse(target), "units": _units_text(value), "line": lineno + 1}
            record = value_record(value)
            if record is not None:
                found["value"] = record  # for the students' hash file
            self._finds.append(found)
            self._find_targets.append((found, target))

    def _refresh_finds(self):
        """Read again a ``find`` answer that was still unknown when its
        line ran: the solver's value, once solved (as :meth:`_item_values`
        does for rubric items)"""
        for found, target in getattr(self, "_find_targets", ()):
            if "value" in found:
                continue
            value = self._target_value(target)
            if value is _solver._MISSING or _unknowns.contains_unknown(value):
                continue
            record = value_record(value)
            if record is not None:
                found["value"] = record
                found["units"] = _units_text(value) or found.get("units", "")

    def _target_value(self, target):
        """An assignment target's value now (an unknown's, once solved),
        or ``_solver._MISSING``"""
        value = _solver._MISSING
        if isinstance(target, ast.Name):
            value = _solver.current(target.id, self.namespace)
            if value is _solver._MISSING:
                entry = _unknowns.registry(self.namespace).entries.get(target.id)
                value = entry.value if entry is not None else value
        else:
            outcome = Evaluator(self.namespace).outcome(target)
            if outcome.ok:
                value = outcome.value
        return value

    def _assigned(self, node, result, options):
        """What a marked statement assigned, for its rubric item: ``[(target node, value, find)]``, the values as
        the statement left them; ``None`` for one whose values aren't
        checked (a loop, a ``#=`` line, text)

        An assignment gives its targets; an ``if`` the assignments its
        branch ran; a ``Summary`` or ``Quantities`` of named quantities
        those quantities."""
        if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
            return None
        if isinstance(result, _Shown):
            assignments = result.assigned
        elif isinstance(node, _markers._ASSIGNMENTS) and isinstance(result, FormatCalculation):
            assignments = [node]
        elif isinstance(result, (Summary, Quantities)):
            names = result.names if isinstance(result, Quantities) else (
                result.quantities.names if result.quantities is not None else [])
            found = []
            for name in names:
                try:
                    target = ast.parse(name, mode="eval").body
                except SyntaxError:
                    continue
                found.append((target, self._target_value(target), False))
            return found or None
        else:
            return None
        finds = set()
        if options is not None and options.find:
            finds = {ast.unparse(t) for a in _markers.found_assignments(node, options.find_rows)
                     for t in _flat_targets(a)}
        found = []
        for assignment in assignments:
            for target in _flat_targets(assignment):
                find = ast.unparse(target) in finds
                if _indices.is_indexed(target, self.namespace) and isinstance(target.value, ast.Name):
                    target = target.value  # t[i] = ... gives t
                found.append((target, self._target_value(target), find))
        return found or None

    def _after_statement(self, options, last=True):
        """Keep the equations the statement made for the solver, with its
        label's number and the cell, and solve what can be solved now if
        the solver is on, adding the report

        :param last: whether it's the cell's last statement: unknowns are
            fitted to the equations marked ``#[fit]`` then, when all of
            them are there
        """
        lenient = self.lenient
        if lenient is None:
            return
        registry = lenient.registry
        for entry in registry.entries.values():
            if entry.cell is None:
                entry.cell = self._cell  # the statement made it
        problems = []
        method = options.solve if options is not None else None
        if method is not None and not any(rel.given is None for rel in lenient.pending):
            # the cell's first line is the %%kilojoule line
            logger.warning("%%%%kilojoule cell, line %s: `solve=%s` applies to no equation the solver uses: "
                           "the line has no unknown", lenient.line, method)
        condition = options.condition if options is not None else None
        if condition is not None and not any(_solver.is_condition(rel, registry) for rel in lenient.pending):
            logger.warning("%%%%kilojoule cell, line %s: `condition=` applies to no condition of a differential "
                           "equation: the line has no unknown function's value at a point", lenient.line)
        marked = options is not None and options.fit
        fit = marked or id(lenient.node) in self._fitted_nodes
        if marked and not any(rel.given is None and rel.op is None for rel in lenient.pending):
            logger.warning("%%%%kilojoule cell, line %s: `fit` applies to no equation the solver uses: the line "
                           "has no unknown", lenient.line)
        if lenient.pending:
            # the report names a hidden equation by its line: its number isn't shown
            label = options.label if options is not None and not options.hide else None
            number = self._labels.get(label) if label else None
            kept = next(reversed(self._redraws.values()), None)
            if kept is not None and kept.node is lenient.node:
                kept.relations = list(lenient.pending)
            for rel in lenient.pending:
                rel.cell, rel.label, rel.method = self._cell, number, method
                rel.details = self._asked_details(options)
                rel.condition = condition
                rel.fit = fit and rel.given is None and rel.op is None
                if rel.op is not None:
                    registry.limits.append(rel)  # a limit, for the optimizer
                elif rel.given is not None:
                    registry.given[rel.target] = rel
                else:
                    registry.relations.append(rel)
                if rel.problem is not None:
                    problems.append(rel)
            lenient.pending = []
        if not self.solve:
            return
        for rel in problems:
            self._add_report(f"**Not used by the solver:** {rel.reference()}: {rel.problem}.")
        try:
            # the line that completes the equations says how far their solution's uncertainty is followed
            with (_following(options.uncertainty_level if options is not None else None),
                  _correlating(options.correlations if options is not None else None),
                  _checked(options.check_uncertainty if options is not None else None)):
                blocks = _solver.solve(registry, self.namespace, self.solve_method, self._cell,
                                       add_column=lambda base, value, index: lenient.add_column(
                                           base, value, f"{base}[{index!r}] (solved)", index), fits=last)
        except Exception as error:
            # a fault in the solver: shown, and the cell goes on
            logger.exception("the solver failed after line %s", lenient.line)
            self._add_markdown(f"**The solver failed** after line {lenient.line}: "
                               f"{type(error).__name__}: {error}")
            return
        if blocks:
            with (self._written_as(options),
                  _checked(options.check_uncertainty if options is not None else None)):
                self._add_report(self._solver_report(blocks))
                self._check_solved(blocks)
        if any(block.solved for block in blocks):
            self._add_markdown(self._show_solved_lines())

    # ------------------------------------------------- redrawing

    def _keep_for_redraw(self, index, node, options, result, start):
        """If the statement just shown has unknowns and the cell solves,
        put a placeholder where its output went, so that once the solver
        gives its unknowns values it can be drawn again as a full
        calculation, or at least without their marks"""
        if not (self.solve or self._optimizing) or self.lenient is None or self._in_compound:
            return
        shown = self.cell_output[start:]
        if not self._calculates(node, result):
            marked = []
            _styles.restyled("unknown", shown, marked.append)
            if marked:
                token = f"\x00redraw{len(self._redraws)}\x00"
                self.cell_output = self.cell_output[:start] + token + "\n\n"
                shown = shown.rstrip("\n")
                self._redraws[token] = _Redraw(index, node, options, shown, first=shown, result=result, marks_only=True)
            return
        token = f"\x00redraw{len(self._redraws)}\x00"
        self.cell_output = self.cell_output[:start] + (token + "\n\n" if shown else "")
        reads = _reads(node)
        names = {
            n.id for n in ast.walk(reads) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        shown = shown.rstrip("\n") if shown else ""
        self._redraws[token] = _Redraw(
            index, node, options, shown, first=shown, result=result,
            reads={n: self.namespace[n] for n in names if n in self.namespace},
            unknowns=frozenset(self.lenient.missing(reads)))

    def _calculates(self, node, result) -> bool:
        """Whether statement `node`, whose showing gave `result`, is a line
        with unknowns that can be drawn again as a full calculation: not a
        differential equation, whose solution is in the report"""
        if isinstance(result, FormatCalculation):
            if not result.unknown or result.declaration or result.error:
                return False
        elif not (isinstance(result, _CheckedEquation) and getattr(result, "unknown", False)):
            return False
        registry = self.lenient.registry
        for name in self.lenient.missing(_reads(node)):
            if _solver.is_function_vector(name, registry) and not _solver.called_only(node, name):
                return False  # kj.d(X)/kj.d(t) == A @ X, with a vector of unknown functions
            if not _solver.is_function_variable(name, registry):
                continue
            of = _solver.function_variable_name(name, registry)
            if not _solver.called_only(node, name, of):
                return False
            if isinstance(of, tuple) and isinstance(result, _CheckedEquation) and not _solver.at_values(node, name, of):
                return False  # T(t=t_0, x=x) == T_i, for every x: a condition the solution was made to meet
        return True

    def _unmark(self) -> bool:
        """Show the unknowns that have been solved without the mark of an
        unknown (in the style of a value found) in the lines that keep
        their first form: a differential equation, a declaration, a line
        another of whose unknowns isn't solved. One whose value has been
        cleared has its mark again.

        :returns: whether a line changed
        """
        changed = False
        for redraw in self._redraws.values():
            if redraw.done or redraw.closed:
                continue
            text = self._without_marks(redraw.first, self._names(redraw))
            if text != redraw.markdown:
                redraw.markdown, changed = text, True
        return changed

    def _without_marks(self, text, names) -> str:
        """`text` with the unknowns that have been solved in the style of a
        value found, not of an unknown

        :param names: the names in it that were unknowns. A solved value that
            a later line converted or replaced is in neither registry
        """
        registry = _unknowns.registry(self.namespace)
        found = {}
        for name in dict.fromkeys((*registry.solved, *registry.given, *names)):
            if _solver.found(name, registry, self.namespace):
                value = _solver.current(name, self.namespace)
                role, latex = _unknowns.known_role(self.namespace, value), _solver.name_latex(name)
                # a vector's or a matrix's in bold or with an arrow, as its lines may show it
                token = _matrix.layout.set("columns")
                try:
                    symbols = latex, matrix_symbol(latex, value)
                finally:
                    _matrix.layout.reset(token)
                found.update(("".join(symbol.split()), role) for symbol in symbols)

        def restyled(symbol):
            role = found.get("".join(symbol.split()))
            return None if role is None else _styles.apply(role, symbol)

        return _styles.restyled("unknown", text, restyled)

    def _show_solved_lines(self, own=True, others=True, found="the solution") -> str:
        """Draw the lines that values just found complete: this cell's
        and earlier cells'. In place, each where it was shown,
        the earlier cells' outputs updated. In the report
        (``solver.solved_lines``), each keeps its symbols where it is,
        the solved ones no longer marked as unknowns, and what's
        returned is the lines drawn with the values, earlier cells' first,
        to go after the report of what was solved, after a note that says
        what they are.

        :param own: whether this cell's own lines are drawn too
        :param others: whether earlier cells' are
        :param found: what the values are, for the note
        :returns: the solved lines as Markdown, for the report; empty in
            place
        """
        solved = []
        outputs = [o for o in _unknowns.registry(self.namespace).outputs if o is not self] if others else []
        written, self._written_relations = self._written_relations, []
        for output in outputs + [self] * own:
            mine = output is self
            drawn = output._redraw_ready(by=None if mine else self._cell, in_report=self._in_report)
            unmarked = self._in_report and output._unmark()
            if (drawn or unmarked) and not mine:
                self._touch(output)  # drawn again there, or its marks taken off
            # an equation whose solution the report wrote out isn't drawn again in it
            solved += [(output, redraw) for redraw in drawn
                       if redraw.solved and not any(
                           any(rel is its.whole for its in redraw.relations)
                           or rel.line == redraw.node.lineno + 1 and output._cell.same(rel.cell, rel.statement)
                           for rel in written)]
        parts = []
        for kind, lines in itertools.groupby(solved, key=lambda line: line[1].kind):
            lines = list(lines)
            if kind is not None:
                parts.append(_labels.linked(self._drawn_as(kind, lines, found), self._labels))
            parts += [redraw.solved for _, redraw in lines]
        return "\n\n".join(parts)

    def _drawn_as(self, kind, lines, found) -> str:
        """The note before `lines` drawn with the values just found, as
        Markdown: which they are, and what's done with them. How an
        equation is checked is said once in a cell.

        :param kind: what they all are (:attr:`_Redraw.kind`)
        :param lines: ``(output, redraw)`` for each
        :param found: what the values are: ``the solution``
        """
        relations = [rel for output, redraw in lines for rel in redraw.relations or [_solver.Relation(
            None, None, (), {}, line=redraw.node.lineno + 1, statement=ast.unparse(redraw.node), cell=output._cell)]]
        refs = _solver.references(relations, self._cell)
        if kind == "worked out":
            return f"**Worked out** {refs} with {found}:"
        if kind == "fitted":
            return (f"**Compared** {refs} with {found}. A fit brings the two sides close, not equal, so "
                    r"$\approx$ is followed by how far apart they are:")
        held = {redraw.holds for _, redraw in lines}
        if kind == "limit":
            marks = [r"$\checkmark$ means the limit is met"]*(True in held)
            marks += ["a crossed-out sign means it isn't"]*(False in held)
            return f"**Checked** {refs} with {found}. Here {', and '.join(marks)}:"
        if self._check_explained and held == {True}:
            return f"**Checked** {refs} the same way:"
        self._check_explained = True
        marks = [r"$\checkmark$ means they agree"]*(True in held) + [r"$\neq$ means they don't agree"]*(False in held)
        return (f"**Checked** {refs} by putting {found} back in. Each side is worked out by itself, "
                f"and {', and '.join(marks)}:")

    def _redraw_ready(self, by=None, in_report=False) -> list:
        """Draw again each line kept for it whose unknowns all have values
        from the solver now: as the cell would have shown it had they been
        known, with the solved values in the ``solved`` style, and the
        other names' values as they were when it ran. Its assignment isn't
        kept: the values it would store are put back, so a solved value
        keeps where it came from.

        :param by: the cell whose solve gave the values, if it's another

        :param in_report: whether the line keeps its symbolic form in
            its place, its names in the styles they have now, and
            what's drawn is kept for the report
        :returns: the lines drawn again
        """
        lenient = self.lenient
        drew = []
        for token, redraw in self._redraws.items():
            if redraw.marks_only or redraw.closed or not self._ready(redraw) or (
                    redraw.done and not self._stale(redraw)):
                continue
            redraw.done, redraw.by = True, by
            saved = self._targets(redraw.node)
            # names a later line gave other values: as the line read them
            then = [(name, _solver.current(name, self.namespace)) for name, value in redraw.reads.items()
                    if self.namespace.get(name, _solver._MISSING) is not value]
            for name, _ in then:
                self.namespace[name] = redraw.reads[name]
            start = len(self.cell_output)
            self.lenient = None
            lines = _infer.cell_lines.set(self.input_lines)  # its own: another cell's may be running
            quiet = logging.getLogger(__name__).level
            logging.getLogger(__name__).setLevel(logging.ERROR)  # its markers were warned about already
            symbolic = None
            try:
                value = self.process_node(redraw.node, redraw.options)
                drawn = self.cell_output[start:]
                if in_report:
                    # in its place: its symbolic form alone, each name in the style it has now, so a
                    # name that was an unknown loses its mark, or has the mark of a value found
                    self.cell_output = self.cell_output[:start]
                    try:
                        self.process_node(redraw.node, _symbolic_only(redraw.options))
                        symbolic = self.cell_output[start:]
                    except Exception:
                        logger.debug("line %d's symbolic form couldn't be drawn again", redraw.node.lineno + 1,
                                     exc_info=True)
            except Exception:
                logger.debug("line %d couldn't be drawn again", redraw.node.lineno + 1, exc_info=True)
                continue
            finally:
                logging.getLogger(__name__).setLevel(quiet)
                _infer.cell_lines.reset(lines)
                self.lenient = lenient
                self.cell_output = self.cell_output[:start]
                for name, old in saved + then:
                    _solver.restore(name, old, self.namespace)
                redraw.drawn = self._values(redraw)  # not tried again with them
            if in_report:
                redraw.solved = _notes.unmarked(drawn).rstrip("\n")  # a note is marked where its line is
                redraw.markdown = redraw.first if symbolic is None else symbolic.rstrip("\n")
                redraw.kind, redraw.holds = self._drawn_kind(value, redraw.options)
            else:
                redraw.markdown, redraw.solved = drawn.rstrip("\n"), ""
            drew.append(redraw)
            if redraw.index in self._captured:
                self._captured[redraw.index] = value
        return drew

    def _drawn_kind(self, value, options) -> tuple:
        """What a line drawn with its values is (:attr:`_Redraw.kind`), and
        whether it holds

        :param value: what showing it gave
        :param options: its display options
        """
        stages = self._line_stages(options, self._default_stages())
        if "r" in stages and isinstance(value, _CheckedEquation):
            if set(value.operators) == {"\\approx"}:
                return "fitted", True
            if getattr(value, "holds", None) is not None:
                return "checked" if set(value.operators) == {"="} else "limit", value.holds
        return "worked out" if set("nr") & set(stages) else None, True

    def _undraw(self) -> bool:
        """Show each line drawn again whose values have since been cleared
        as it was first shown, with its unknowns

        :returns: whether a line was put back
        """
        changed = False
        for redraw in self._redraws.values():
            if redraw.done and not redraw.closed and not self._ready(redraw) and not self._all_found(redraw):
                redraw.done, redraw.markdown, redraw.by, redraw.drawn = False, redraw.first, None, {}
                redraw.solved = ""
                if redraw.index in self._captured:
                    self._captured[redraw.index] = redraw.result
                changed = True
        # a line that lost only the marks of some of its unknowns
        if any(not redraw.done and redraw.markdown != redraw.first for redraw in self._redraws.values()):
            changed = self._unmark() or changed
        return changed

    def _ready(self, redraw) -> bool:
        """Whether line `redraw` can be drawn again: each unknown it read,
        and each name or table entry it assigns, has the value the solver
        or an assignment to the unknown gave it, and every other name
        it reads has a value"""
        registry = _unknowns.registry(self.namespace)
        if set(self.lenient.missing(_reads(redraw.node))) - set(redraw.reads) - set(redraw.unknowns):
            return False
        return all(_solver.sourced(name, registry, self.namespace) for name in self._names(redraw))

    def _all_found(self, redraw) -> bool:
        """Whether none of line `redraw`'s names is an unknown now, though a
        later line may have given one another value than the solver's. The
        line stays as it was drawn, with the values it was solved with"""
        registry = _unknowns.registry(self.namespace)
        return all(_solver.found(name, registry, self.namespace) for name in self._names(redraw))

    def _names(self, redraw) -> list:
        """The unknowns line `redraw` read, and the names and table entries
        it assigns"""
        return list(redraw.unknowns) + [name for name, _ in self._targets(redraw.node)]

    def _values(self, redraw) -> dict:
        """The values line `redraw`'s unknowns and targets have now"""
        return {name: _solver.current(name, self.namespace) for name in self._names(redraw)}

    def _stale(self, redraw) -> bool:
        """Whether line `redraw` was drawn again with values the solver
        has since replaced"""
        return any(value is not redraw.drawn.get(name) for name, value in self._values(redraw).items())

    def _drawn_note(self) -> str:
        """The lines another cell's solve drew again, and which cell"""
        by = {}
        for redraw in self._redraws.values():
            if redraw.done and redraw.by is not None and not redraw.solved:
                by.setdefault(redraw.by, []).append(redraw.node.lineno + 1)
        parts = []
        for cell, rows in by.items():
            rows = sorted(rows)
            lines = ("line " if len(rows) == 1 else "lines ") + _solver._join([str(r) for r in rows])
            parts.append(f"**Drawn again** with values solved in {cell.text()}: {lines}")
        return "\n\n".join(parts)

    def _targets(self, node) -> list:
        """``(name, value)`` for each name or table entry assignment
        `node` stores into, with the value it has now"""
        if not isinstance(node, ast.Assign):
            return []
        evaluator = Evaluator(self.namespace)
        found = []

        def visit(target):
            match target:
                case ast.Name(id=name):
                    found.append((name, _solver.current(name, self.namespace)))
                case ast.Tuple(elts=elements) | ast.List(elts=elements):
                    for element in elements:
                        visit(element)
                case ast.Subscript(value=ast.Name(id=base)) if _indices.is_indexed(target, self.namespace):
                    found.append((base, _solver.current(base, self.namespace)))  # t[i] = ... gives t
                case ast.Subscript(value=ast.Name(id=base)) if base in self.namespace:
                    index = evaluator.outcome(target.slice)
                    cell = _unknowns.table_cell(self.namespace[base], index.value, base) if index.ok else None
                    if cell is not None:
                        found.append((cell, _solver.current(cell, self.namespace)))
                    else:
                        found.append((ast.unparse(target), _solver._MISSING))
                case _:
                    found.append((ast.unparse(target), _solver._MISSING))

        for target in node.targets:
            visit(target)
        return found

    def _filled(self, output) -> str:
        """`output` with each line kept for redrawing in its place, drawn
        again if it could be"""
        for token, redraw in self._redraws.items():
            output = output.replace(token, redraw.markdown)
        return output

    def _cell_shown(self) -> _markers.Shown:
        """What the cell's calculations show: by its ``--show``, else the
        ``display.show`` setting, with its words for a stage"""
        shown = self._letters or _markers.Shown(
            _package.default_stages(self.progression), _package.default_details(), _package.default_uncertainty())
        worded = _markers.with_words(shown, self._words)
        return worded if worded.stages else worded._replace(stages=shown.stages)

    def _line_shown(self, options) -> _markers.Shown:
        """What a statement with display `options` shows: by its letters,
        else the cell's (:meth:`_cell_shown`), with its words for a stage"""
        shown = self._cell_shown()
        if options is None:
            return shown
        if options.show is not None:
            shown = _markers.Shown(options.show, options.details or "", options.uncertainty or ())
        return _markers.with_words(shown, options.words)

    def _default_stages(self) -> str:
        """The stages a calculation of the cell shows with nothing said on
        its line"""
        return self._cell_shown().stages

    def _asked_details(self, options):
        """What a statement with display `options` shows in detail, if its
        line or its cell says anything of the symbolic stage; else
        ``None``"""
        line = options is not None and (options.show is not None or "symbolic" in options.words)
        if not line and self._letters is None and "symbolic" not in self._words:
            return None
        return self._line_details(options)

    def _line_details(self, options) -> str:
        """What a statement with display `options` shows in detail"""
        return self._line_shown(options).details

    def _line_stages(self, options, default):
        """The stages a statement with display `options` shows, `default`
        with nothing said on its line; ``None`` if it's `default`'s and
        that is ``None``. A line shows a stage at least: ``hide`` for
        every one leaves `default`."""
        if options is None or not (options.show or options.words):
            return default
        given = options.show or default
        if given is None:
            given = self._default_stages()
        return _markers.with_words(_markers.Shown(given, "", ()), options.words).stages or given

    def _block_details(self, block) -> str:
        """The stages solved `block`'s report shows in detail: a stage any
        of its equations' lines asks for; if none says, the cell's or the
        setting's"""
        asked = [rel.details for rel in block.relations if rel.details is not None]
        if asked:
            return "".join(letter for letter in "snu" if any(letter in details for details in asked))
        return self._line_details(None)

    def _solver_report(self, blocks) -> str:
        """What the solver did after a statement, as Markdown: for each
        block, the equations and the values, or why not"""
        from .. import styles
        from .._showcalc import steps as _steps

        parts = []
        for block in blocks:
            used = list(block.relations) + list(block.given) + list(block.checks)
            refs = _solver.references(used, self._cell)
            names = ", ".join(f"${self._symbol(v, block.values)}$" for v in block.variables)
            if not block.solved:
                parts.append(f"**Not solved:** {refs} for {names}: {block.note}.")
                continue
            how = _solver.HOW[block.method]
            text = f"**Solved** {refs} for {names}, {how}"
            stepped = "s" in self._block_details(block)
            too_wide = "steps wider than a page are left out" if block.steps is not None and block.steps.left_out else None
            notes = [note for note in (block.note, *((block.no_steps, too_wide) if stepped else ())) if note]
            if notes:
                text += f" ({'; '.join(notes)})"
            lines = self._step_lines(block.steps) if block.steps is not None and stepped else []
            # (the steps of equations with an integral end in the unknowns' solution)
            written = self._written(block) if self._in_report and not lines else None
            rows = []
            for name, value in block.values.items():
                shown = styles.apply('solved', matrix_symbol(_solver.name_latex(name), value))
                if isinstance(value, _calculus.SolvedFunction):
                    # T(t) = its closed form, or how it was solved
                    variable = ", ".join(_solver.name_latex(str(s)) for s in value.symbols)
                    shown += f"\\left( {variable} \\right)"
                    form = value.describe_latex(_package.significant_figures)
                else:
                    form = numeric_to_string(value)
                if lines:
                    lines.append(_steps.Line(shown, form, named=True))
                elif written is not None and name in written.rows:
                    # T_2 = T_1 + h/c_p, then with the values, then its value
                    # (with both forms: only those the cell's calculations show)
                    forms = written.rows[name]
                    if len(forms) == 2:
                        forms = [form for form, letter in zip(forms, "sn") if letter in self._default_stages()]
                    stages = [*forms, form.strip()]
                    rows.append(f"  {shown} &= " + " \\\\\n    &= ".join(stages))
                else:
                    rows.append(f"  {shown} &= {form}")
            parts.append(text + ":\n\n" + _labels.numbered(
                _steps.gathered(lines) if lines else
                "\\begin{align}\n" + " \\\\\n".join(rows) + "\n\\end{align}"))
        return "\n\n".join(parts)

    def _symbol(self, name, values) -> str:
        """Variable `name` in LaTeX as the cell's lines show it: a vector's
        or a matrix's in bold, or with an arrow. `values` are those the
        solver found"""
        value = values.get(name)
        if value is None:
            value = _solver.current(name, self.namespace)
            entry = _unknowns.registry(self.namespace).entries.get(name)
            if value is _solver._MISSING and entry is not None:
                value = entry.value
        return matrix_symbol(_solver.name_latex(name), value)

    def _check_solved(self, blocks):
        """Say which values the solver's report shows with an uncertainty
        that's a poor estimate"""
        if not _package.shows_uncertainty() or "r" not in self._default_stages():
            return
        for block in blocks:
            for name, value in block.values.items() if block.solved else ():
                if not isinstance(value, _calculus.SolvedFunction):
                    _check.warn(value, str(name), ("<solver>", 1))

    def _check_shown(self, node, calculation, options):
        """Say that the result a calculation shows has an uncertainty
        that's a poor estimate, if it is: once for a line, whatever a
        loop's passes give"""
        if (node.lineno in self._doubted or node.lineno in self._unshown or calculation.error or calculation.unknown
                or options is not None and options.hide or not _package.shows_uncertainty()
                or "r" not in (calculation.show or calculation._default_stages())):
            return
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        if _check.warn(calculation.value, ast.unparse(target), (_infer.cell_filename(), node.lineno)):
            self._doubted.add(node.lineno)

    def _step_lines(self, derivation) -> list:
        """The rows of `derivation`, the symbolic steps of a solution
        (:mod:`kilojoule._showcalc.steps`), in LaTeX"""
        from .. import styles
        from .._showcalc import steps

        def name_latex(name):
            role = _unknowns.known_role(self.namespace, _solver.current(name, self.namespace))
            return styles.apply(role, _solver.name_latex(name))

        symbol = {"\\cdot": "dot", "\\times": "times"}.get(_package.multiplication_symbol.strip())
        d = "d" if _package.differential == "italic" else "\\mathrm{d}"
        def written(rel):
            # a condition's sides as its line shows them; as the steps are written if they can't be
            try:
                sides = ast.parse(rel.source, mode="eval").body
                renderer = Renderer(Evaluator(self.namespace), rel.source.split("\n"))
                return [renderer.render(side).symbolic.strip() for side in (sides.left, sides.comparators[0])]
            except Exception:
                logger.debug("%s isn't drawn as it's written", rel.source, exc_info=True)
                return None

        try:
            return steps.written_lines(derivation, name_latex, symbol, d, _package.significant_figures,
                                       reference=lambda rel: rel.reference(self._cell), written=written)
        except Exception:
            logger.debug("the steps couldn't be drawn", exc_info=True)
            return []

    def _written(self, block):
        """Solved `block`'s solution written out with symbols
        (:mod:`kilojoule._showcalc.solution`), if it was solved
        symbolically and can be; else ``None``. Its equations are then
        kept as the ones the report needn't draw again."""
        from .. import styles
        from .._showcalc import solution

        if block.method != "symbolic":
            return None

        def name_latex(name):
            role = _unknowns.known_role(self.namespace, _solver.current(name, self.namespace))
            return styles.apply(role, _solver.name_latex(name))

        symbol = {"\\cdot": "dot", "\\times": "times"}.get(_package.multiplication_symbol.strip())
        try:
            found = solution.written(block, block.unknowns, self.namespace, name_latex, numeric_to_string,
                                     mul_symbol=symbol, timed=_solver._timed)
        except solution.NotWritten as why:
            logger.debug("the solution of %s isn't written out: %s", block.variables, why)
            return None
        except Exception:
            # a fault in writing it out: the report gives the values, and the cell goes on
            logger.debug("the solution of %s couldn't be written out", block.variables, exc_info=True)
            return None
        self._written_relations += found.relations
        return found

    def _set_aside_note(self) -> str:
        """The earlier equations and limits that aren't used any more, since
        an unknown of theirs is declared again. With the solver off, only if
        it had solved for one before"""
        lenient = self.lenient
        if not lenient.set_aside or not (self.solve or self._optimizing or lenient.solved_before):
            return ""
        where = _solver.references(lenient.set_aside, self._cell)
        read = {name for rel in lenient.set_aside for name in rel.variables}
        again = [name for name in dict.fromkeys(lenient.redeclared) if name in read]
        names = _solver._join([f"${self._symbol(name, {})}$" for name in again])
        several = len(lenient.set_aside) > 1
        return (f"**Set aside:** {where} {'are' if several else 'is'} not used any more, because {names} "
                f"{'are' if len(again) > 1 else 'is'} declared again.")

    def _cleared_note(self) -> str:
        """Values the cell cleared that other cells' equations helped
        solve: those cells need to run again"""
        registry = _unknowns.registry(self.namespace)
        lines = []
        for name, cells in self._cleared:
            if _solver.sourced(name, registry, self.namespace):
                continue  # solved again since
            where = ", ".join(c.text() for c in cells)
            lines.append(f"- ${_solver.name_latex(name)}$ was solved with equations from {where} too: "
                         f"run {'it' if len(cells) == 1 else 'them'} again to solve it")
        if not lines:
            return ""
        return "**Solved values cleared**\n\n" + "\n".join(lines)

    def _number_labels(self, cell, options):
        """Number the cell's labels (``#[eq:first-law]``) in the order they're
        written, before it runs, so a reference to an equation further down
        the cell finds its number: those of calculations, ``#=`` lines,
        ``==`` statements and ``Equation(...)`` statements that are shown,
        not in a loop (see :mod:`kilojoule._showcalc.labels`)"""
        in_loops = cell.loop_rows
        for key, option in sorted(
            ((k, o) for k, o in options.items() if o.label is not None and not o.hide),
            key=lambda item: item[1].label_row,
        ):
            if isinstance(key, _markers.EquationRef):
                if key.row not in in_loops:
                    self._labels.number(option.label)
                continue
            if isinstance(key, _markers.LoopRef):
                continue  # a loop in a body: not numbered (warned when it runs)
            node = cell.statements[key].node
            if isinstance(node, (ast.Assign, ast.AugAssign)) or (
                isinstance(node, ast.Expr)
                and (_equations.is_comparison(node.value) or _equations.is_limit(node.value)
                     or self._makes_equation(node.value))
            ):
                self._labels.number(option.label)

    def _add_markdown(self, text):
        """Add `text` to `self.cell_output` as a Markdown block of its own

        The blank lines around it are dropped, and a blank line ends it, so
        it never runs into the next block: two strings stay two
        paragraphs, and a heading after a state table (HTML) is still a
        heading. Text that is only whitespace adds nothing.
        """
        lines = text.split("\n")
        while lines and not lines[0].strip():
            del lines[0]
        while lines and not lines[-1].strip():
            del lines[-1]
        if lines:
            self.cell_output += "\n".join(lines) + "\n\n"

    def _add_report(self, text):
        """Add `text`, the solver's report, with the labeled equations it
        names as references to them"""
        self._add_markdown(_labels.linked(text, self._labels))

    def _item_values(self, stmt):
        """The values a marked statement assigned, as its rubric item
        records them: ``[{"target", "find", "value"}]``; a value
        still unknown when the statement ran is read again (the solver's,
        once solved)"""
        found = []
        for target, value, find in (getattr(self, "_marked_values", {}).get(stmt) or ()):
            if value is _solver._MISSING or _unknowns.contains_unknown(value):
                value = self._target_value(target)
            record = value_record(value)
            if record is not None:
                found.append({"target": ast.unparse(target), "find": find, "value": record})
        return found

    def _rubric_payload(self, rubric_markers, captured, options=None):
        """Build the rubric items for this run of the cell (``None`` if the
        cell has no markers) and record them for :func:`export_rubric`

        :param rubric_markers: :class:`~kilojoule._markers.CodeMarker`
            list from :func:`~kilojoule._markers.scan_code`
        :param captured: statement index -> what :meth:`process_node`
            returned for it (a :class:`FormatCalculation`, or an
            expression's value)
        :param options: statement index ->
            :class:`~kilojoule._markers.DisplayOptions`; a
            statement's ``show=`` letters stand in for the cell's display
        :returns: a JSON-serializable dict, or ``None``
        """
        if not rubric_markers:
            return None
        options = options or {}
        items = []
        for cm in rubric_markers:
            mk = cm.marker
            cell_display = self._line_stages(options.get(cm.stmt), self._default_stages())
            item = {
                "kind": mk.kind,
                "points": mk.points,
                "part": mk.part,
                "label": mk.text,
                "display": mk.display or self.rubric_display or cell_display,
                "line": cm.line,
            }
            if mk.manual:
                item["manual"] = True
            if mk.tol is not None:
                item["tol"] = mk.tol
            values = self._item_values(cm.stmt)
            if values:
                item["values"] = values
            if cm.equation is not None or isinstance(captured.get(cm.stmt), Equation):
                # a #= line, or an Equation(...) statement
                ref = cm.stmt if cm.equation is None else _markers.EquationRef(cm.equation)
                equation = captured.get(ref)
                if equation is not None:
                    item["display"] = mk.display or self.rubric_display or equation.stages
                    item["math"] = " \\\\ ".join(equation.rows(item["display"]))
            elif cm.stmt is not None:
                value = captured.get(cm.stmt)
                if isinstance(value, FormatCalculation):
                    item["latex"] = value.rubric_parts
                elif isinstance(value, str):
                    item["text"] = _notes.without_notes(value)
                elif isinstance(value, _Shown):
                    # an if statement: its "Since" line, then its branch's
                    # calculations and strings
                    item["steps"] = value.steps
                elif isinstance(value, (Summary, Quantities)):
                    item["math"] = value.rubric_math()
                    if not item["math"]:
                        item["warning"] = f"line {cm.line}: the marked summary has no quantities to show"
                    elif getattr(value, "state_tables", None) and str(value.state_tables).strip():
                        item["warning"] = (
                            f"line {cm.line}: the rubric gets this summary's quantities "
                            "but not its state tables"
                        )
                else:
                    item["warning"] = (
                        f"line {cm.line}: the marked statement isn't a calculation, a "
                        "string, or a Summary, so only the marker's text is used"
                    )
            items.append(item)
        payload = {
            "version": 1,
            "source_sha1": _markers.cell_hash(self.cell_string),
            "items": items,
        }
        # the cell's latest run, kept for export_rubric() in this kernel session
        _markers.SESSION_RUNS[payload["source_sha1"]] = [payload]
        return payload

    def process_equation(self, equation: EquationPart, options: DisplayOptions | None = None) -> Equation:
        """Show a ``#=`` line, adding its block to `self.cell_output`

        Its sides are rendered as a calculation's are, but nothing runs
        (see :mod:`kilojoule._showcalc.equations`): the symbolic form, and
        with ``n`` (``#[show=sn]``, or ``display.equation_show``) the
        known values substituted.

        :param equation: the :class:`~kilojoule._showcalc.parse.EquationPart`
        :param options: its markers'
            :class:`~kilojoule._markers.DisplayOptions`: `hide`,
            `box` and `show` (``s`` and ``n``)
        :returns: the :class:`Equation`, for the rubric
        """
        line = equation.line
        row = line.row + 1  # the cell's first line is the %%kilojoule line
        if options is not None and options.passes:
            logger.warning("%%%%kilojoule cell, line %d: `passes=` applies only to a loop (`for` or `while`)", row)
        try:
            with self._written_as(options):
                equation = Equation._of_line(line.sides, self.namespace,
                                             factors=_factors_option(options, self._line_details(options)))
        except Exception as e:
            e.add_note(source_note("line", row, f"#= {_markers.equation_text(line.sides)}"))
            raise
        return self._show_equation(equation, options, row)

    def _show_equation(self, equation, options, row):
        """Add `equation` (a ``#=`` line's, or an ``Equation(...)``
        statement's) to `self.cell_output`, as its markers' `options` say
        (:meth:`_apply_options`)"""
        self._apply_options(equation, options, row)
        if not equation.hide:
            self._notes.update(equation.footnotes or {})  # a formula's, listed with the cell's others
            self._add_markdown(self._noted(equation.markdown(), options))
        return equation

    def _noted(self, markdown, options, math=True) -> str:
        """`markdown`, what a line shows, with the mark of its note
        (``#[note="..."]``), if its `options` have one

        :param math: whether it's an equation, or else text
        """
        if options is None or options.note is None or not markdown.strip():
            return markdown
        self._notes[options.note_row] = _labels.references(options.note, self._labels)
        return _notes.marked(markdown, options.note_row, math)

    def _apply_options(self, equation, options, row):
        """Apply a ``#=`` line's or an ``Equation(...)`` statement's
        markers' `options` to `equation`: their ``show=`` letters replace
        the equation's (an ``r`` is dropped, with a warning), their
        ``box``, ``emph`` and ``hide`` add to the equation's own, their label
        replaces its own and numbers it, and each of their ``tex.``
        options replaces the equation's of the same key

        :param row: the line in the cell, for a warning
        """
        if options is not None:
            if options.label:
                equation.label = options.label
                equation.number = self._labels.number(options.label)
            if options.show:
                if "r" in options.show and "r" not in equation.LETTERS:
                    logger.warning(
                        "%%%%kilojoule cell, line %d: an equation has no result, so `show=` takes only s and n", row
                    )
                if "n" in options.show and equation.sides and all(_equations.is_atom(s) for s in equation.sides):
                    logger.warning(
                        "%%%%kilojoule cell, line %d: a line of raw LaTeX ($…$) has no values to substitute, "
                        "so `show=n` shows it as written", row
                    )
                equation.stages = equation._stages_for(options.show)
            if options.words:
                # (an equation has no result to show or hide)
                words = {name: word for name, word in options.words.items() if name != "result" or "r" in equation.LETTERS}
                equation.stages = _markers.with_words(
                    _markers.Shown(equation.stages, "", ()), words).stages or equation.stages
            if options.box:
                equation.box = True
            if options.emph:
                equation.emph = True
            if options.hide:
                equation.hide = True
            if options.tex:
                equation.tex = {**equation.tex, **options.tex}
        return equation

    def process_node(self, node: ast.stmt, options: DisplayOptions | None = None) -> Any:
        """:meth:`_process_node`, with the statement's values written as
        its line (or else its cell) says: where the ± is, how it's
        written, to how many figures, and whether it's calculated"""
        with (self._written_as(options), _following(options.uncertainty_level if options is not None else None),
              _checked(options.check_uncertainty if options is not None else None), _check.at_statement(node.lineno)):
            try:
                return self._process_node(node, options)
            except _calculus.NotAFunctionError as error:
                # raised where the derivative is worked out, wherever in the line's showing that is
                if not has_source(error):
                    error.add_note(_source_note(node, get_node_source(node, self.input_lines)))
                raise

    @contextlib.contextmanager
    def _written_as(self, options):
        """A ``with`` that writes values as a statement with display
        `options` shows them"""
        from ._latex import shown_as

        said = options is not None and (options.show is not None or "uncertainty" in options.words)
        form = options.uncertainty_form if options is not None else None
        # (None: the settings', which the cell can change as it runs)
        uncertainty = self._line_shown(options).uncertainty if (
            said or self._letters is not None or "uncertainty" in self._words) else None
        if form is not None and not said and not uncertainty and uncertainty is not None:
            uncertainty = ("result",)  # uncertainty=relative on a line that shows no ± shows its result's
        figures = correlations = digits = None
        if options is not None:
            figures, correlations, digits = options.sigfigs, options.correlations, options.digit_style
        with (shown_as(uncertainty, form or self._uncertainty_form, figures),
              _correlating(correlations or self._correlations), _styles.digits_as(digits or self._digit_style)):
            yield

    def _process_node(self, node, options=None):
        """Process a single top-level statement, adding its output to
        `self.cell_output`

        Assignments are formatted as an equation progression via
        :class:`FormatCalculation`, an augmented one (``x += y``) as
        ``x = x + y`` (see :func:`~kilojoule._showcalc.render.as_assignment`);
        bare expressions are evaluated and their `str()` added (nothing for
        ``None``, as in IPython; a string written in the cell is indented
        like a docstring, see :func:`inspect.cleandoc`). An ``if``
        statement shows the branch that ran, introduced by its condition
        ("Since ...:"), and a ``for`` loop each assignment once and then
        a line per pass (see :meth:`_process_compound`). Anything else
        (imports, function defs, ``while`` loops, ...) is executed directly. An error raised
        gets a note giving the statement's cell lines.

        :param node: the `ast.stmt` node to process
        :param options: the statement's
            :class:`~kilojoule._markers.DisplayOptions`, from its
            markers: `hide` runs it without adding its output (it is still
            formatted, for the rubric), and `box` and `show` apply to an
            assignment's equation, and `passes` to a loop
        :returns: the :class:`FormatCalculation` for an assignment, the
            value of a bare expression, what an ``if`` or ``for`` showed, or ``None``
            for anything else
        """
        source_code = get_node_source(node, self.input_lines)
        # what's said with a walkthrough's step isn't shown, but for the tool that builds it
        hide = options is not None and (options.hide or (options.script and not _line_marks))
        displayed = options is not None and (options.box or options.emph or options.show or options.words)
        if displayed and not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            # an expression's waits for its value: Equation(...) takes them
            self._warn_box_show(node)
        labeled = options is not None and options.label
        if labeled and not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            self._warn_label(node.lineno + 1)
        texed = options is not None and options.tex
        if texed and not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            self._warn_tex(node.lineno + 1)
        noted = options is not None and options.note is not None
        if noted and not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            self._warn_note(node.lineno + 1)
        if options is not None and (options.plot or options.table) and self._optimization_call(node) is None:
            logger.warning(
                "%%%%kilojoule cell, line %d: `plot` and `table` apply only to an optimizer's call "
                "(maximize, minimize, target or tradeoff)",
                node.lineno + 1,
            )
        if options is not None and options.passes and not isinstance(node, (ast.For, ast.While)):
            logger.warning(
                "%%%%kilojoule cell, line %d: `passes=` applies only to a loop (`for` or `while`)",
                node.lineno + 1,
            )
        match node:
            case ast.Assign() | ast.AugAssign() | ast.Expr():
                markdown, value = self._format_statement(node, source_code, options)
                if isinstance(value, Equation):
                    # Equation(...) or e = Equation(...): its markers apply
                    return self._show_equation(value, options, node.lineno + 1)
                if displayed and isinstance(node, ast.Expr) and not (
                        hasattr(type(value), "_kj_steps_") and not (options.box or options.emph)):
                    # a tool's steps take show=, as the calculations they are made of do
                    self._warn_box_show(node)
                if texed and isinstance(node, ast.Expr):
                    self._warn_tex(node.lineno + 1)
                if noted and isinstance(value, FormatCalculation):
                    markdown = self._noted(markdown, options)
                elif noted and isinstance(node, ast.Expr) and isinstance(value, str):
                    markdown = self._noted(markdown, options, math=False)
                elif noted:
                    self._warn_note(node.lineno + 1)
                if labeled and isinstance(value, FormatCalculation) and not value.error:
                    markdown = _labels.tag(markdown, self._labels.number(options.label), options.label)
                elif labeled:
                    self._warn_label(node.lineno + 1)
                if not hide:
                    self._add_markdown(markdown)
                if isinstance(value, FormatCalculation) and value.error:
                    raise value.error
                return value
            case ast.If() | ast.For() | ast.While() if self._uses_unknowns(node):
                return None
            case ast.If() | ast.For() | ast.While():
                self._in_compound = True
                try:
                    return self._process_compound(node, source_code, options)
                except NameError as e:
                    self._skip_or_raise(node, e)
                finally:
                    self._in_compound = False
            case _:
                try:
                    exec(_infer.compiled(source_code, first=node.lineno), self.namespace)
                except NameError as e:
                    e.add_note(_source_note(node, source_code))
                    self._skip_or_raise(node, e)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise

    def _makes_equation(self, value) -> bool:
        """Whether expression `value` is a call of :class:`Equation`
        (``Equation(...)``, ``kj.Equation(...)``)"""
        if not (isinstance(value, ast.Call) and isinstance(value.func, (ast.Name, ast.Attribute))) or _calls(value.func):
            return False
        try:
            return eval(compile(ast.Expression(value.func), _infer.cell_filename(), "eval"), self.namespace) is Equation
        except Exception:
            return False

    @staticmethod
    def _warn_label(row):
        logger.warning(
            "%%%%kilojoule cell, line %d: a label (`eq:...`) applies only to a calculation (`x = ...`) "
            "or an equation (`#= ...`, `a == b`, `Equation(...)`), not in a loop",
            row,
        )

    @staticmethod
    def _warn_note(row):
        logger.warning(
            "%%%%kilojoule cell, line %d: a footnote (`note=`) applies only to a calculation (`x = ...`), "
            "an equation (`#= ...`, `a == b`, `Equation(...)`) or text (a string), not in a loop",
            row,
        )

    @staticmethod
    def _warn_tex(row):
        logger.warning(
            "%%%%kilojoule cell, line %d: `tex.` options apply only to a calculation (`x = ...`) "
            "or an equation (`#= ...`, `a == b`, `Equation(...)`)",
            row,
        )

    @staticmethod
    def _warn_box_show(node):
        logger.warning(
            "%%%%kilojoule cell, line %d: `box`, `emph` and `show=` apply only to a calculation (`x = ...`) "
            "or an equation (`#= ...`, `Equation(...)`)",
            node.lineno + 1,
        )

    def _uses_unknowns(self, node) -> bool:
        """In lenient mode, whether ``if`` or loop `node` reads an
        undefined name: it isn't run, and each name it would assign that
        isn't defined is an unknown"""
        lenient = self.lenient
        if lenient is None:
            return False
        node = _cancels.without(node, self.namespace)
        lenient.begin(node.lineno + 1, node)
        missing = lenient.missing(node, assigned_inside=True)
        if not missing:
            return False
        for name in sorted(missing):
            lenient.supply(name)
        self._unknown_targets(node, missing)
        lenient.skip(lenient.supplied)
        return True

    def _unknown_targets(self, node, depends):
        """Make each name `node` assigns that isn't defined an unknown"""
        lenient = self.lenient
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                if not lenient.defined(child.id) and child.id not in lenient.made:
                    lenient.make_unknown(child.id, None, depends)

    def _skip_or_raise(self, node, error):
        """A statement that isn't an assignment or an expression (an
        ``if``, a loop, a ``def``) raised `error`, a ``NameError``: raise
        it, or in lenient mode, if the name isn't defined, carry on

        The name is an unknown, and so is each name the statement would
        have assigned that isn't defined. It may have run in part (some
        passes of a loop): the list at the end of the cell says it wasn't
        run.
        """
        lenient = self.lenient
        name = getattr(error, "name", None)
        if lenient is None or not name or lenient.defined(name):
            raise error
        lenient.begin(node.lineno + 1, node)
        lenient.supply(name)
        self._unknown_targets(node, {name})
        lenient.skip(lenient.supplied)

    @_once.line()
    def _format_statement(self, node, source_code, options=None):
        """Run an assignment or expression statement and format it

        A formula it calls (:mod:`kilojoule.formulas`) is shown expanded
        where it can be (:mod:`kilojoule._showcalc.formulas`), with the
        formula's name and source before it, a sentence after it that says
        what its variables are, and its uncertainty as a footnote; a
        formula used outside its range has a note under the line rather
        than a warning (a warning if the line isn't shown).

        :returns: ``(markdown, value)``: its output (``""`` for none) and
            the :class:`FormatCalculation` for an assignment (whose `error`
            is set if running it raised) or the expression's value; for
            ``Equation(...)`` or ``e = Equation(...)``, the :class:`Equation`
        """
        from ..formulas._formula import range_notes

        canceled = self._canceled(node, source_code)
        if canceled is None:
            expansion = _formulas.expand(node, self.namespace, self.input_lines)
        else:
            # it runs, and is shown but for its symbolic form, without them
            node, source_code = canceled.node, canceled.source
            expansion = _cancels.expand(canceled, self.namespace, self.input_lines)
        # in a loop or an if, a range warning stays a warning: a loop's
        # lines don't show the notes under a statement
        collect = contextlib.nullcontext([]) if self._in_compound else range_notes()
        with collect as outside, _matrix.line([node], self.namespace):
            if expansion is None:
                markdown, value = self._format_plain(node, source_code, options, canceled=canceled)
            else:
                with expansion.bound():
                    markdown, value = self._format_plain(node, source_code, options, expansion, canceled)
        if isinstance(value, FormatCalculation) and isinstance(node, (ast.Assign, ast.AugAssign)):
            self._check_shown(node, value, options)
        shown_with = isinstance(value, (FormatCalculation, Equation))
        before, notes = "", []
        if expansion is not None and shown_with:
            hidden = options is not None and (options.hide or (options.script and not _line_marks))
            # a line that isn't shown has named nothing for the lines after it
            named = dict(self._named) if hidden or self._in_compound else self._named
            symbolic = "s" in (self._line_stages(options, None) or self._default_stages())
            before, notes = self._formula_text(expansion.shown(named, node.lineno, symbolic))
        if node.lineno in self._rates and isinstance(value, Equation):
            before = "\n\n".join(filter(None, [self._rate_text(*self._rates[node.lineno]), before]))
        notes += [note.markdown for note in outside]
        for note in outside:
            _warnings.said(note.message)
        if before or notes:
            markdown = self._with_notes(markdown, value, notes, before)
        if outside and (not markdown or (options is not None and options.hide)):
            for note in outside:
                note.warn()
        return markdown, value

    def _rate_text(self, equation, order):
        """The line over an equation between rates: the equation it's the
        derivative of, in the notebook's symbols"""
        # the names alone, with no values: what isn't known isn't marked here
        names = {name: value for name, value in self.namespace.items() if callable(value)}
        renderer = Renderer(Evaluator(names), self.cell_string.split("\n"))
        left, right = (renderer.render(side).symbolic.strip() for side in (equation.left, equation.comparators[0]))
        which = {1: "rate of change", 2: "second rate of change"}.get(order, f"derivative of order {order}")
        return f"The {which} of ${left} = {right}$:"

    def _canceled(self, node, source_code):
        """Statement `node` with its canceled terms (``cancel(x)``) and
        without, a :class:`~kilojoule._showcalc.cancels.Statement`, or
        ``None`` if it cancels nothing"""
        try:
            return _cancels.read(node, source_code, self.namespace)
        except (TypeError, ValueError) as e:
            e.add_note(_source_note(node, source_code))
            raise

    def _formula_text(self, shown):
        """``(before, after)``: the line that introduces a statement's
        equation, and the paragraphs after it, for the formulas it uses
        (:class:`~kilojoule.formulas._formula.Shown`); each formula's
        footnote is kept for the end of the cell, its mark after the
        formula's name"""
        leads = []
        for text in shown:
            mark = ""
            if text.footnote:
                key = _notes.key(text.footnote)
                self._notes[key] = text.footnote
                mark = _notes.placeholder(key)
            leads.append((text.lead, mark))
        if len(leads) == 1:
            return shown[0].text(leads[0][1])[0], [shown[0].after] if shown[0].after else []
        # several in one statement: each paragraph after it says which formula it's about
        named = [lead + mark for lead, mark in leads]
        before = ", ".join(named[:-1]) + f" and {named[-1]}:" if named else ""
        return before, [f"{text.name}: {text.after.removeprefix('where ')}" for text in shown if text.after]

    @staticmethod
    def _with_notes(markdown, value, notes, before=""):
        """`markdown` with the line `before` over it and `notes` (Markdown
        paragraphs) under it, and in the equation or calculation `value`,
        so it keeps them"""
        text = "\n\n".join(notes)
        if isinstance(value, Equation):
            value.lead = "\n\n".join(filter(None, [before, value.lead]))
            value.note = "\n\n".join(filter(None, [value.note, text]))
            return "" if value.hide else value.markdown()
        if isinstance(value, FormatCalculation):
            value.output_string = "\n\n".join(filter(None, [before, value.output_string.strip(), text])) + "\n"
            return value.output_string
        return "\n\n".join(filter(None, [before, markdown, text])) if markdown else markdown

    def _format_plain(self, node, source_code, options=None, expansion=None, canceled=None):
        """:meth:`_format_statement`, with the formula calls in `expansion`
        (an :class:`~kilojoule._showcalc.formulas.Expansion`) shown
        expanded, if given, and the terms `canceled` struck through"""
        lenient = None if self._in_compound else self.lenient
        call = self._optimization_call(node)
        if call is not None:
            # maximize(eta_th): runs with the cell's unknowns as symbols
            return self._optimization(node, call, source_code, lenient, options)
        if expansion is not None and expansion.bare is not None:
            # formulas.NAME(...) giving every symbol: an equation
            return self._formula_equation(node, source_code, lenient, options, expansion)
        if isinstance(node, ast.Expr) and (_equations.is_comparison(node.value)
                                           or _equations.is_limit(node.value)):
            # lhs == rhs: an equation, checked when its values are known;
            # x >= 0.88: a limit, checked the same way
            equation = self._comparison(node, source_code, lenient, options, expansion, canceled)
            return ("" if equation.hide else equation.markdown()), equation
        if isinstance(node, ast.Expr):
            if lenient is not None and isinstance(node.value, ast.TemplateStr):
                # t"...": an undefined name is an unknown, shown highlighted
                lenient.begin(node.lineno + 1, node)
                for name in sorted(lenient.missing(node.value)):
                    lenient.supply(name)
                outcome = Evaluator(self.namespace, lenient).outcome(node.value)
                if not outcome.ok:
                    outcome.error.add_note(_source_note(node, source_code))
                    raise outcome.error
                result = outcome.value
            elif lenient is not None:
                lenient.begin(node.lineno + 1, node)
                missing = lenient.missing(node.value)
                if missing:
                    # it uses an unknown: it isn't run
                    for name in sorted(missing):
                        lenient.supply(name)
                    lenient.skip(lenient.supplied)
                    return "", None
                outcome = Evaluator(self.namespace, lenient).outcome(node.value)
                if not outcome.ok and (lenient.supplied or lenient.families):
                    # it uses an unknown: it isn't run
                    lenient.skip(lenient.supplied)
                    return "", None
                if not outcome.ok:
                    outcome.error.add_note(_source_note(node, source_code))
                    raise outcome.error
                result = outcome.value
            else:
                _once.again()
                try:
                    result = eval(_infer.compiled(source_code, "eval", node.lineno), self.namespace)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise
            if result is None:
                return "", result
            if isinstance(result, Template):
                # t"...": text with live values
                try:
                    markdown = _labels.references(_text.render(result, self.namespace), self._labels)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise
                return markdown, markdown
            if isinstance(result, Equation):
                return ("" if result.hide else result.markdown()), result
            if isinstance(result, Text):
                return ("" if result.hide else result.markdown), result.markdown
            if _unknowns.contains_unknown(result):
                return f"${numeric_to_string(result)}$", result
            if isinstance(result, str) and isinstance(node.value, (ast.Constant, ast.JoinedStr)):
                # \eqref{eq:...} in it: the label's number
                return _labels.references(inspect.cleandoc(result), self._labels), result
            steps = getattr(type(result), "_kj_steps_", None)
            if steps is not None:
                # a tool that shows its work, such as a solved heat exchanger: its steps, with the stages this line shows
                with _notes.kept() as footnotes:
                    shown = steps(result, self._line_shown(options))
                self._notes.update(footnotes)
                return shown or str(result), result
            formatted = getattr(type(result), "_repr_markdown_", None)
            if formatted is not None:
                # an object with a formatted view, such as kj.Sources(): as a cell of its own shows it
                return formatted(result) or str(result), result
            if isinstance(result, QuantityTable):
                # kj.states: the table, which Markdown takes as HTML
                return result._repr_html_() or str(result), result
            return str(result), result
        match node:
            case ast.Assign() if _indices.names_index(node.value, self.namespace):
                # i, j = kj.Index("i j") and delta = kj.kronecker: names for
                # the notation, with nothing to show
                try:
                    exec(_infer.compiled(source_code, first=node.lineno), self.namespace)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise
                return "", None
            case ast.Assign(targets=[target]) if self._makes_equation(node.value):
                # e = Equation("..."): shown as the equation, not a calculation
                try:
                    exec(_infer.compiled(source_code, first=node.lineno), self.namespace)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise
                equation = Evaluator(self.namespace).outcome(target).value
                return ("" if equation.hide else equation.markdown()), equation
        shown = node if expansion is None else expansion.node
        written = None
        if canceled is not None:
            written = canceled.written
            written = (as_assignment(written) if isinstance(written, ast.AugAssign) else written).value
        assignment = as_assignment(shown) if isinstance(shown, ast.AugAssign) else shown
        if hasattr(shown, "kilojoule_source"):
            assignment.kilojoule_source = shown.kilojoule_source
        formatted_calc = FormatCalculation(
            assignment,
            namespace=self.namespace,
            progression=self.progression,
            verbose=self.verbose,
            symbolic=self.symbolic,
            numeric=self.numeric,
            source_code=source_code,
            input_lines=self.input_lines if expansion is None else expansion.lines,
            solver_source=None if expansion is None or not expansion.expanded else expansion.source,
            show=self._line_stages(options, None),
            unknown_show=self._line_stages(options, _package.unknown_stages),
            stages=self._default_stages(),
            details=self._line_details(options),
            box=options is not None and options.box,
            emph=options is not None and options.emph,
            expand=options is not None and options.expand,
            tex=options.tex if options is not None else None,
            factors=options.factors if options is not None else None,
            canceled=written,
            raise_errors=False,
            lenient=lenient,
            **self.kwargs,
        )
        return formatted_calc.output_string, formatted_calc

    def _comparison(self, node, source_code, lenient, options=None, expansion=None, canceled=None):
        """A ``lhs == rhs`` statement (or a chain, ``a == b == c``) as a
        :class:`_CheckedEquation`

        Its sides are rendered as a calculation's right side is. When
        every value is known, a row with each side's value says whether
        they agree (:func:`~kilojoule._showcalc.equations.compare`). In
        lenient mode an undefined name is an unknown: the equation is
        shown with it highlighted, by default in its symbolic form only
        (`unknown_stages`), and isn't checked. Nothing is assigned.

        :param expansion: the statement with the formula calls in it
            expanded (:mod:`kilojoule._showcalc.formulas`): its sides
            are rendered, and the sides as written give the values; for
            a bare call giving every symbol, its sides are the formula's,
            and the values those the call gives
        :raises Exception: what evaluating a side raised, as Python would
            (an undefined name, in strict mode), with the statement's
            cell lines in a note
        """
        bare = expansion is not None and expansion.equation is not None
        compare = node.value
        if expansion is not None:
            compare = expansion.equation if bare else expansion.node.value
        shown = [compare.left, *compare.comparators]
        sides = shown if bare else [node.value.left, *node.value.comparators]
        evaluator = Evaluator(self.namespace, lenient)
        renderer = Renderer(evaluator, self.input_lines if expansion is None else expansion.lines)
        unknown = False
        if lenient is not None:
            lenient.begin(node.lineno + 1, node)
            missing = lenient.missing(node.value)
            for name in sorted(missing):
                lenient.supply(name)
            unknown = bool(missing)
        if _factors_option(options, self._line_details(options)):
            # each side's conversions as factors, in its own units
            renderer.plan = _conversions.plan(evaluator, self.namespace)
            for side in shown:
                renderer.plan.add(side, renderer.plan.value_units(side))
        rendered = [renderer.displayed(side, renderer.render(side)) for side in shown]
        if canceled is not None:
            compared = canceled.written.value
            lines = self.input_lines if expansion is None else expansion.lines
            rendered = [Rendered(_cancels.symbolic(side, self.namespace, lenient, lines)[0], r.numeric)
                        for side, r in zip([compared.left, *compared.comparators], rendered)]
        values = None
        if bare and not unknown:
            # the values the call gives (a Balance), in the formula's units
            outcome = evaluator.outcome(node.value)
            if outcome.ok:
                lhs, rhs = outcome.value.lhs, outcome.value.rhs
                try:
                    rhs = rhs.to(lhs.units)  # kJ/s -> kW
                except Exception:
                    pass
                values = [lhs, rhs]
            elif lenient is not None and (lenient.supplied or lenient.families):
                unknown = True
            else:
                outcome.error.add_note(_source_note(node, source_code))
                raise outcome.error
        elif not unknown or _unknowns.only_calculates(node.value, self.namespace):
            outcomes = [evaluator.outcome(side) for side in sides]
            failed = next((o for o in outcomes if not o.ok), None)
            if failed is not None and lenient is not None and (lenient.supplied or lenient.families):
                unknown = True  # a function's body used an unknown
            elif failed is not None:
                failed.error.add_note(_source_note(node, source_code))
                raise failed.error
            else:
                try:
                    for side in sides:
                        _indices.check(side, self.namespace)
                    values = _index.aligned([o.value for o in outcomes])
                except (TypeError, ValueError) as error:
                    if not unknown:
                        error.add_note(_source_note(node, source_code))
                        raise
                unknown = unknown or any(_unknowns.contains_unknown(v) for v in values or ())
        if (options is not None and options.expand and len(rendered) == 2
                and any(_nabla.uses(side, self.namespace) for side in shown)):
            # the operators written out, in a row after the first
            written = [_nabla.written_out(renderer, side) for side in shown]
            first, second = rendered
            text = f"{second.symbolic} \\\\\n  {written[0]} &= {written[1]}"
            rendered[1] = Rendered(text, text if first.numeric.strip() == first.symbolic.strip()
                                   and second.numeric.strip() == second.symbolic.strip() else second.numeric)
        limit = _equations.is_limit(compare)
        sides_values = [o.value for o in outcomes] if values is not None and not bare else []
        if unknown and lenient is not None and not limit and not bare:
            # lhs == rhs with unknowns: an equation for the solver
            written = [node.value.left, *node.value.comparators]
            for i, (a, b) in enumerate(zip(written, written[1:])):
                if not isinstance(node.value.ops[i], ast.Eq):
                    continue
                depends = lenient.missing(a) | lenient.missing(b)
                pair = (values[i], values[i + 1]) if values is not None else None
                lenient.relate(a, b, value=pair, depends=depends)
            if self.fit and len(sides) == 2 and lenient.pending and _solver.holds_measurements(
                    lenient.pending[-1], self.namespace):
                self._fitted_nodes.add(id(node))
        elif unknown and lenient is not None and limit and not bare:
            # x[6] >= 0.88 with unknowns: a limit for the optimizer
            written = [node.value.left, *node.value.comparators]
            for i, (a, b) in enumerate(zip(written, written[1:])):
                depends = lenient.missing(a) | lenient.missing(b)
                if depends:
                    lenient.relate(a, b, depends=depends, op=_LIMIT_OPS[type(node.value.ops[i])])
        check = None
        fit = ((options is not None and options.fit or id(node) in self._fitted_nodes)
               and not limit and not bare and len(sides) == 2)
        if values is not None and not unknown and fit:
            # its unknowns were fitted to it: it holds as nearly as it can
            check = _equations.fit_row(values, numeric_to_string)
        elif values is not None and not unknown:
            size = _equations.scale(evaluator, sides, values)
            if limit:
                relations = [_equations.check_limit(a, op, b, size, _package.check_tolerance)
                             for a, op, b in zip(values, compare.ops, values[1:])]
                check = _equations.limit_row(values, compare.ops, relations, numeric_to_string)
            else:
                relations = [_equations.compare(a, b, size, _package.check_tolerance) for a, b in zip(values, values[1:])]
                check = _equations.check_row(values, relations, numeric_to_string)
        default = (_package.unknown_stages or self._default_stages()) if unknown else self._default_stages()
        stages = self._line_stages(options, default)
        equation = _CheckedEquation(
            ast.unparse(node.value),
            [r.symbolic for r in rendered],
            [r.numeric for r in rendered],
            check,
            stages or default,
            box=options is not None and options.box,
            emph=options is not None and options.emph,
            expanded=self._expanded(node, sides, sides_values, evaluator, lenient)
            if options is not None and options.expand and not bare and not limit else (),
            operators=[_equations.LIMITS[type(op)] for op in compare.ops] if limit else ["\\approx"] if fit else None,
        )
        equation.unknown = unknown
        # whether it holds, if it was checked
        equation.holds = all(r.holds for r in relations) if check is not None and not fit else None
        return equation

    def _expanded(self, node, sides, values, evaluator, lenient) -> list:
        """The rows ``#[expand]`` adds to equation `node`: each element's,
        with its sums written out"""
        first = next((value for value in values if isinstance(value, _index.Indexed)), None)
        names = list(dict.fromkeys(first.free)) if first is not None else []
        return [" &= ".join(texts[:2]) for _, texts in _expansion(
            sides, names, self.namespace, lenient, evaluator, node.lineno + 1)]

    def _formula_equation(self, node, source_code, lenient, options, expansion):
        """A bare call of a formula giving every symbol
        (``formulas.steady_flow_energy(Qdot=..., ...)``): its sides,
        expanded, checked as a ``==`` statement is (:meth:`_comparison`)

        If it can't be expanded (which case applies depends on a value
        not known yet), it's shown as a ``#=`` line shows it, with the
        cell's names, and checked by the call when every value is known.
        """
        if expansion.equation is not None:
            equation = self._comparison(node, source_code, lenient, options, expansion)
            return ("" if equation.hide else equation.markdown()), equation
        formula, symbols = expansion.bare
        unknown = False
        if lenient is not None:
            lenient.begin(node.lineno + 1, node)
            missing = lenient.missing(node.value)
            for name in sorted(missing):
                lenient.supply(name)
            unknown = bool(missing)
        if not unknown:
            # the call checks it, and raises what it would raise
            outcome = Evaluator(self.namespace, lenient).outcome(node.value)
            if not outcome.ok:
                outcome.error.add_note(_source_note(node, source_code))
                raise outcome.error
        equation = Equation._of_formula(formula, symbols, self.namespace, note=False)
        if options is not None and (options.show or options.words):
            equation.stages = equation._stages_for(self._line_stages(options, equation.stages))
        return ("" if equation.hide else equation.markdown()), equation

    def _optimization_call(self, node):
        """The call, if statement `node` is one of the optimizer's
        (``maximize(...)``, ``front = tradeoff(...)``),
        else ``None``"""
        match node:
            case ast.Expr(value=ast.Call() as call) | ast.Assign(targets=[ast.Name()], value=ast.Call() as call):
                pass
            case _:
                return None
        if _calls(call.func):
            return None  # beam.load(w).force(F, x): reading its function would run load()
        outcome = Evaluator(self.namespace).outcome(call.func)
        return call if outcome.ok and _optimize.is_optimization(outcome.value) else None

    def _optimization(self, node, call, source_code, lenient, options=None):
        """Run one of the optimizer's calls with the cell's unknowns as
        symbols, as they are its objectives and design variables, and
        assign what it gives (``front = tradeoff(...)``)

        ``maximize(...)``, ``minimize(...)`` and ``target(...)`` search
        (:mod:`~kilojoule._showcalc.optimizer`): the result is written back
        as the solver's values are, and the cell's lines and earlier cells'
        are drawn again with it. The report is the statement's output,
        followed by the plot and the table its ``#[plot]`` and ``#[table]``
        markers ask for (`options`). ``tradeoff(...)`` gives its front, and
        writes nothing back."""
        if lenient is not None:
            lenient.begin(node.lineno + 1, node)
            for name in sorted(lenient.missing(call)):
                lenient.supply(name)
        requests = []
        token = _optimize._REQUESTS.set(requests if lenient is not None else None)
        try:
            outcome = Evaluator(self.namespace, lenient).outcome(call)
        finally:
            _optimize._REQUESTS.reset(token)
        if not outcome.ok:
            outcome.error.add_note(_source_note(node, source_code))
            if lenient is not None:
                self._explain_searched(outcome.error, call, lenient.registry)
            raise outcome.error
        if isinstance(node, ast.Assign):
            self.namespace[node.targets[0].id] = outcome.value
        shown = []
        value = outcome.value
        for request in requests:
            try:
                shown.append(_labels.linked(self._search(node, call, request, lenient, options), self._labels))
            except Exception as error:
                error.add_note(_source_note(node, source_code))
                raise
            if request.kind == "tradeoff":
                # front = tradeoff(...): the table of the front
                value = request.result
                if isinstance(node, ast.Assign):
                    self.namespace[node.targets[0].id] = value
        return "\n\n".join(m for m in shown if m), value

    def _explain_searched(self, error, call, registry):
        """Say in a note to `error` which names an earlier cell's search
        gave values, and how to search for them again"""
        read = {n.id for n in ast.walk(call) if isinstance(n, ast.Name)}
        found = {name: solved for name, solved in registry.solved.items()
                 if name in read and solved.entry is not None and solved.cell is not self._cell}
        if found:
            cells = _solver._join(list(dict.fromkeys(solved.cell.text() for solved in found.values())))
            error.add_note(f"{_solver._join([str(name) for name in found])} got "
                           f"{'its value' if len(found) == 1 else 'their values'} from the search in {cells}: to "
                           "search again, change that cell and run it again, or write the design variables and "
                           "their equations again in this one")

    def _search(self, node, call, request, lenient, options=None) -> str:
        """Search for `request`'s optimum, write it
        back, draw the lines that used its values again, and give the
        report, as Markdown, with the plot and the table if `options`
        asks for them (``#[plot]``, ``#[table]``)"""
        from .. import styles
        from .._showcalc import optimizer as _optimizer

        if self._no_search:
            return f"**Not optimized:** `%%kilojoule --no-solve` skips the search of `{ast.unparse(node)}`."
        if request.kind == "tradeoff":
            return self._tradeoff(node, call, request, lenient, options)
        verb = {"maximize": "Maximized", "minimize": "Minimized", "target": None}[request.kind]
        from .._params import params as _params

        method = request.method or _params["optimize.method"]
        search = _optimizer.Search(request.kind, call.args[0], request.objective, request.over, self.namespace,
                                   lenient.registry, lenient.missing, node.lineno + 1, ast.unparse(node),
                                   request.value, request.tol, method=method)
        result = search.run()
        request.search, request.outcome = search, result
        domains = [_optimizer.domain_latex(d, numeric_to_string, lambda t: styles.apply("design", t))
                   for d in search.designs]
        objective = _optimizer_latex(call.args[0], request.objective)
        if request.kind == "target":
            goal = f"{objective} = {numeric_to_string(request.value).strip()}"
            head = f"${goal}$ over " + _solver._join([f"${d}$" for d in domains])
        else:
            head = f"${objective}$ over " + _solver._join([f"${d}$" for d in domains])
        if search.limits:
            head += (", within the limit" + ("s" if len(search.limits) > 1 else "") + " on "
                     + _solver.references(search.limits, self._cell))
        view_notes, views = self._optimizer_views(search, result, objective, options)
        if result.best is None:
            text = f"**{'No design found for the target' if verb is None else 'Not optimized'}:** {head}: {result.note}."
            if view_notes:
                text += "\n\n" + "\n".join(f"- {n}" for n in view_notes)
            return text + views
        best = result.best
        add_column = None
        if lenient is not None:
            def add_column(base, value, index):
                return lenient.add_column(base, value, f"{base}[{index!r}] (solved)", index)
        written = request.written = search.write(best, self._cell, add_column)
        designs = [d.name for d in search.designs]
        met = request.kind == "target" and search.met(best)
        rows = [f"  {objective} &= {numeric_to_string(best.value)}" + (" \\quad \\checkmark" if met else "")]
        for name in designs + [n for n in written if n not in designs]:
            if isinstance(call.args[0], ast.Name) and str(name) == call.args[0].id:
                continue  # the objective, shown first
            role = "optimized" if name in designs else "solved"
            value = best.known[name]
            shown = _optimizer._value_latex(value, numeric_to_string)
            rows.append(f"  {styles.apply(role, _solver.name_latex(name))} &= {shown}")
        if verb is None:
            verb = "Met the target" if met else "Closest to the target"
        extra = (f", and {result.extra} more for the " + ("plot" if options.plot and not options.table else "table"
                                                           if not options.plot else "plot and the table")
                 if result.extra else "")
        from .._showcalc import optimizer_views as _views

        derivation = _views.derivation_markdown(search, best, objective, numeric_to_string,
                                                lambda t: styles.apply("design", t))
        text = (f"**{verb}** {head}: {result.method}; {result.evaluations} "
                f"point{'' if result.evaluations == 1 else 's'} evaluated{extra}.\n\n"
                + (derivation + "\n\n" if derivation else "")
                + _labels.numbered("\\begin{align}\n" + " \\\\\n".join(rows) + "\n\\end{align}"))
        if request.kind == "target" and not met:
            text += "\n\n" + self._target_miss(search, best, objective)
        notes = search.notes(result) + view_notes
        if notes:
            text += "\n\n" + "\n".join(f"- {n}" for n in notes)
        # the lines the optimum completes: in their places, or here
        solved = self._show_solved_lines(found="the values found")
        search.close()
        if solved:
            text += "\n\n" + solved
        text += views
        return text

    def _tradeoff(self, node, call, request, lenient, options) -> str:
        """A trade-off's search: the report and
        the front's table, as Markdown, with the plot and the table of
        every point if `options` asks for them. The
        :class:`~kilojoule._optimize.Front` goes to `request.result`.
        Nothing is written back: the design variables stay design
        variables, and the closing list says they were explored."""
        from .. import _optimize
        from .. import styles
        from .._showcalc import optimizer as _optimizer
        from .._showcalc import optimizer_views as _views

        goals = _tradeoff_goals(call, request)
        search = _optimizer.Search("tradeoff", None, None, request.over, self.namespace, lenient.registry,
                                   lenient.missing, node.lineno + 1, ast.unparse(node), goals=goals,
                                   points=request.points)
        result = search.run()
        request.search, request.outcome = search, result
        latexes = [_optimizer_latex(g.node, g.objective) for g in goals]
        domains = [_optimizer.domain_latex(d, numeric_to_string, lambda t: styles.apply("design", t))
                   for d in search.designs]
        named = []
        for goal, latex in zip(goals, latexes):
            how = {"maximize": "maximized", "minimize": "minimized"}.get(goal.kind)
            if how is None:
                how = f"closest to ${numeric_to_string(goal.value).strip()}$"
            named.append(f"${latex}$ ({how})")
        head = "between " + _solver._join(named) + " over " + _solver._join([f"${d}$" for d in domains])
        if search.limits:
            head += (", within the limit" + ("s" if len(search.limits) > 1 else "") + " on "
                     + _solver.references(search.limits, self._cell))
        for d in search.designs:
            lenient.explored[d.name] = node.lineno + 1
        over = _solver._join([str(d.name) for d in search.designs])
        texts = _solver._join([g.text for g in goals])
        if not result.front:
            request.result = _optimize.Front([], [])
            return f"**No trade-off found:** {head}: {result.note}."
        search.report_ranges(result.front, self._cell)
        count = len(result.front)
        caption = f"The trade-off between {texts} over {over}: the {count} design" + (
            "" if count == 1 else "s") + " on its front"
        table, names, rows = _views.front_table(search, result, latexes, caption)
        request.result = _optimize.Front(names, rows, table)
        text = (f"**Trade-off** {head}: {result.method}; {result.evaluations} "
                f"point{'' if result.evaluations == 1 else 's'} evaluated, {count} on the front.\n\n{table}")
        notes = search.front_notes(result)
        parts = []
        if options is not None and options.plot:
            note = _views.front_plot_note(search)
            if note:
                notes.append(note)
            else:
                caption = f"The trade-off between {texts} over {over}: its front"
                parts.append(_views.front_figure_html(search, result, latexes, caption))
        if options is not None and options.table:
            count = search.evaluations
            caption = f"The trade-off between {texts} over {over}: " + (
                "the point evaluated" if count == 1 else f"the {count} points evaluated")
            parts.append(_views.table_markdown(search, result, latexes, caption, self._cell))
        if notes:
            text += "\n\n" + "\n".join(f"- {n}" for n in notes)
        return text + "".join(f"\n\n{part}" for part in parts)

    @staticmethod
    def _target_miss(search, best, objective) -> str:
        """How far a target is missed, and the nearest result on its other
        side, if the search found one: "$\\Delta p$ is $2.9\\ kPa$ (5.8 %)
        below the target; the nearest result above it is $61.2\\ kPa$, at
        $D = 0.75\\ in$." """
        from .._showcalc import optimizer as _optimizer

        miss = search.miss_quantity(best)
        side = "below" if best.miss < 0 else "above"
        size = numeric_to_string(abs(miss)).strip()
        text = f"${objective}$ is ${size}$"
        if search.target != 0 and _difference_units_same(search._units):
            # not of a temperature in °C or °F, whose zero is arbitrary
            text += f" ({_digits.as_text(abs(best.miss / search.target) * 100, 2)} %)"
        text += f" {side} the target"
        other = [p for p in search._cache.values() if p.miss is not None and p.feasible(search.tolerance)
                 and (p.miss > 0) != (best.miss > 0)]
        if other:
            near = search.follow(min(other, key=lambda p: p.score))
            design = ", ".join(f"${_solver.name_latex(d.name)} = "
                               f"{_optimizer._value_latex(near.designs[d.name], numeric_to_string)}$"
                               for d in search.designs)
            text += (f"; the nearest result {'above' if side == 'below' else 'below'} it is "
                     f"${numeric_to_string(near.value).strip()}$, at {design}")
        return text + "."

    def _optimizer_views(self, search, result, objective, options) -> tuple:
        """The plot and the table that a call's ``#[plot]`` and
        ``#[table]`` ask for: ``(notes, markdown)``, the notes for the
        report's list (why there's no plot) and the figure and table to
        follow it"""
        from .._showcalc import optimizer_views as _views

        if options is None or not (options.plot or options.table) or not search.evaluations:
            return [], ""
        if "symbolically" in result.method:
            # a symbolic search evaluates only its candidates: the grid a
            # numeric one starts from draws the curve and fills the table
            before = search.evaluations
            search.fill_grid()
            result.extra = search.evaluations - before
        notes = []
        over = _solver._join([str(d.name) for d in search.designs])
        if search.kind == "target":
            goal = f"aiming it at {_views._value_text(search.value)}"
            doing = f"Aiming {search.text} at {_views._value_text(search.value)} over {over}"
        else:
            verb = {"maximize": "Maximizing", "minimize": "Minimizing"}[search.kind]
            goal, doing = f"{verb.lower()} it", f"{verb} {search.text} over {over}"
        parts = []
        if options.plot:
            axis, note = _views.plot_axis(search)
            if axis is None:
                notes.append(note)
            else:
                caption = f"{search.text} against {axis.name}: {goal} over {over}"
                parts.append(_views.figure_html(search, result, axis, objective, caption))
        if options.table:
            count = search.evaluations
            caption = f"{doing}: " + (
                "the point evaluated" if count == 1 else f"the {count} points evaluated")
            parts.append(_views.table_markdown(search, result, objective, caption, self._cell))
        return notes, "".join(f"\n\n{part}" for part in parts)

    def _process_compound(self, node, source_code, options=None):
        """Run an ``if`` statement or a ``for`` loop once, as Python runs
        it, and show what ran

        An ``if`` shows the branch that ran: its condition with the values
        it had ("Since $Re = 27483 \\ge 2300$:", see
        :func:`~kilojoule._showcalc.render.since_text`), then its
        assignments and expressions as at the top level. The branches that
        didn't run aren't shown; nor is the "Since" line of a branch that
        shows nothing.

        A ``for`` loop shows each assignment in its body once, with the
        values the loop variable takes, then a line per pass with the
        values substituted (see :func:`~kilojoule._showcalc.render.loop_blocks`).
        Up to `passes` passes are shown; past that, the first ones, a
        :math:`\\vdots` and the last. Anything else in the body (a string,
        an ``if``) is shown in its place in each pass shown.

        A loop directly in a loop's body is part of the same display: its
        equations among the first lines, with its variable's values after
        the first of them, and its passes' lines in each pass of the loop
        around it, with both loops' index values in the subscripts. Each
        loop is shortened on its own; a `passes` or `hide` marker on an
        inner loop's line applies to that loop. A loop in an ``if`` in a
        loop is shown as at the top level, in its place in the pass.

        A ``while`` loop is shown the same way, but by default only its
        last pass, with the number of passes ("after 12 passes"): how
        many it takes isn't known until it ends, and the last is the one
        that matters, as in an iteration that converges. A `passes` given
        for the statement or the cell shows the first ones as well.

        The statement is rewritten with calls to display hooks
        (:func:`~kilojoule._showcalc.flow.instrument`), which reach the
        hooks through a name added to the namespace while it runs. An
        error raised in a loop gets a note naming the pass.

        :param options: the statement's display options: `hide`, and
            `passes` for its loops (the cell's `passes` otherwise, and 1
            for a ``while`` loop if the cell gave none)
        :returns: a :class:`_Shown` with what it showed, for the rubric
        """
        hide = options is not None and options.hide
        if options is not None and options.passes:
            passes = while_passes = options.passes
        else:
            passes = self.passes or _package.DEFAULT_PASSES
            while_passes = self.passes or 1
        hidden = [node] if hide else []
        for inner in ast.walk(node):
            # the loops in its bodies: their own markers' options
            if inner is node or not isinstance(inner, (ast.For, ast.While)):
                continue
            inner_options = self._display_options.get(_markers.LoopRef(inner.lineno))
            if inner_options is not None and inner_options.hide:
                hidden.append(inner)
            if inner_options is not None and (
                    inner_options.box or inner_options.emph or inner_options.show or inner_options.words):
                self._warn_box_show(inner)
            if inner_options is not None and inner_options.label:
                self._warn_label(inner.lineno + 1)
        self._unshown.update(line for loop in hidden for line in range(loop.lineno, loop.end_lineno + 1))
        module, sites = instrument(node, self._body_equations.keys())
        hooks = _Hooks(self, sites, passes, while_passes)
        missing = object()
        before = self.namespace.get(HOOK, missing)
        self.namespace[HOOK] = hooks
        try:
            exec(compile(module, _infer.cell_filename(), "exec"), self.namespace)
        except Exception as e:
            if not has_source(e):
                e.add_note(_source_note(node, source_code))
            if hooks.interrupted:
                e.add_note(hooks.interrupted)
            raise
        finally:
            if before is missing:
                del self.namespace[HOOK]
            else:
                self.namespace[HOOK] = before
            if not hide:
                for markdown in hooks.shown.markdown:
                    self._add_markdown(markdown)
        return hooks.shown

    def _run_statement(self, node, source_code):
        """Run an assignment or expression without formatting it (in a
        pass of a loop that isn't shown)"""
        canceled = self._canceled(node, source_code)
        if canceled is not None:
            node, source_code = canceled.node, canceled.source
        try:
            if isinstance(node, ast.Expr):
                eval(_infer.compiled(source_code, "eval", node.lineno), self.namespace)
            else:
                exec(_infer.compiled(source_code, first=node.lineno), self.namespace)
        except Exception as e:
            e.add_note(_source_note(node, source_code))
            raise
