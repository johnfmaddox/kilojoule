"""One line of a calculation as LaTeX (:class:`FormatCalculation`): the
line as written, with its values, and its result"""

from __future__ import annotations

import ast
import numpy as np
from IPython.display import Latex, Markdown
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from .. import _complex
from .. import display as _package  # its settings are read where they're used, so a new value takes effect
from .._errors import source_note
from .._showcalc import Evaluator, Rendered, Renderer, assemble_equation, debug_logging
from .._showcalc import cancels as _cancels
from .._showcalc import conversions as _conversions
from .._showcalc import indices as _indices
from .._showcalc import labels as _labels
from .._showcalc import nabla as _nabla
from .._showcalc import calculus as _calculus
from .._showcalc import solver as _solver
from .._showcalc import unknowns as _unknowns
from .._showcalc.parse import is_placeholder, unit_comment
from .._showcalc.render import NEXT_ROW, _text_latex, is_plus_minus, without_conversion
from .._tensors import _index, _matrix
from ..common import get_caller_namespace
from ..references import _sources
from .. import _markers
from ..units import ureg, Quantity, display_units, is_offset_temperature
from . import IN_COLAB, enable_mathjax_colab, logger
from ._latex import element_subscript, name_to_latex, numeric_to_string, subscript_base

if TYPE_CHECKING:
    from .._showcalc.unknowns import Session

#: a limit's operator, as the solver keeps it
_LIMIT_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


def _tradeoff_goals(call, request) -> list:
    """A trade-off's goals in the order the call writes them, each with
    its expression from the call (``maximize=[eta_th, W_net]``,
    ``target=(dp, Quantity(50, 'kPa'))``) and its value from the
    request: the first is the one the ε-constraint method optimizes"""
    from .._showcalc.optimizer import Goal

    queues = {kind: list(values) for kind, values in request.goals.items()}
    goals = []
    for keyword in call.keywords:
        kind = keyword.arg
        if kind not in queues:
            continue
        given = keyword.value
        if kind == "target":
            single = isinstance(given, ast.Tuple) and len(given.elts) == 2 and not isinstance(
                given.elts[0], (ast.Tuple, ast.List))
            nodes = [given] if single else (given.elts if isinstance(given, (ast.List, ast.Tuple)) else None)
        else:
            nodes = given.elts if isinstance(given, (ast.List, ast.Tuple)) else [given]
        if nodes is None or len(nodes) != len(queues[kind]) or (
                kind == "target" and not all(isinstance(n, ast.Tuple) and len(n.elts) == 2 for n in nodes)):
            raise TypeError(f"tradeoff: write {kind}='s objectives in the call, as in "
                            + ("target=(dp, Quantity(50, 'kPa'))" if kind == "target" else f"{kind}=[a, b]")
                            + ", so that each can be worked out at each design")
        for item, value in zip(nodes, queues[kind]):
            if kind == "target":
                objective, aimed = value
                goals.append(Goal("target", item.elts[0], objective, aimed))
            else:
                goals.append(Goal(kind, item, value))
    return goals


def _difference_units_same(units) -> bool:
    """Whether a difference of values in `units` is in `units` too: not
    for °C or °F"""
    from .._showcalc.optimizer import _difference_units

    return units is None or _difference_units(units) == units


def _optimizer_latex(node, value) -> str:
    """The objective of ``maximize(...)``, as LaTeX: a name's, or the
    expression's with its unknowns' names"""
    if isinstance(node, (ast.Name, ast.Subscript, ast.Attribute)):
        return _solver.name_latex(ast.unparse(node))
    try:
        import sympy

        magnitude = _unknowns._magnitude(value)
        names = {s: _solver.name_latex(str(s)) for s in sympy.sympify(magnitude).free_symbols}
        return _complex.expression_latex(magnitude, symbol_names=names)
    except Exception:
        return f"\\text{{{ast.unparse(node)}}}"


def _source_note(node, source):
    """Exception note pointing at a failing statement, numbered as cell
    lines (the ``%%kilojoule`` line is line 1)"""
    source = getattr(node, "kilojoule_source", source)  # with its canceled terms
    return source_note("statement", node.lineno + 1, source, node.col_offset)


def _typed_value(evaluator, node):
    """The value of `node` if it is a temperature written out in °C or °F
    (``Quantity(20, 'degC')``, ``20*ureg.degC``), else ``None``"""
    written = _unknowns.is_quantity_call(node, evaluator.namespace) or (
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult))
    if written:
        outcome = evaluator.outcome(node)
        if outcome.ok and is_offset_temperature(outcome.value):
            return outcome.value
    return None


def _is_value(node, namespace) -> bool:
    """Whether `node` is a value with nothing to calculate: a name, a
    table entry, ``Quantity(...)``, ``x.plus_minus(u)``, or a list, tuple
    or dictionary of these"""
    match node:
        case ast.Name() | ast.Subscript() | ast.Attribute() | ast.Constant() | ast.ListComp():
            return True
        case ast.List(elts=parts) | ast.Tuple(elts=parts) | ast.Dict(values=parts):
            return all(_is_value(part, namespace) for part in parts)
        case _:
            return is_plus_minus(node) or bool(_unknowns.is_quantity_call(node, namespace))


def _same_units(evaluator, *nodes) -> bool:
    """Whether the values of `nodes` are shown in the same units: an
    absolute temperature in K that's shown in °C, and the same one after
    ``.to('degC')``"""
    units = set()
    for outcome in map(evaluator.outcome, nodes):
        value = outcome.value if outcome.ok else None
        if not hasattr(value, "units"):
            return False
        units.add(ureg.Unit(display_units(value) or value.units))
    return len(units) == 1


def _same_temperature(typed, value) -> bool:
    """Whether `typed`, in °C (°F), is `value`, an absolute temperature
    shown in that unit"""
    if typed.units != ureg.Unit(display_units(value)):
        return False
    try:
        return bool(np.allclose(typed.to(value.units).magnitude, value.magnitude))
    except Exception:
        return False


class FormatCalculation:
    """Format a single assignment statement (one AST node) as a multi-line
    LaTeX equation progression: symbolic form, then (optionally) the
    substituted-numbers form, then the final numeric result.

    Runs the :mod:`kilojoule._showcalc` stages for one statement: the right
    side is evaluated and rendered, the statement runs, then the target is
    rendered with its new value.
    """

    def __init__(
        self,
        input_node: ast.Assign | None = None,
        namespace: dict[str, Any] | None = None,
        progression: bool | None = None,
        verbose: bool = False,
        execute: bool = False,
        source_code: str | None = None,
        input_lines: list[str] | None = None,
        show: str | None = None,
        unknown_show: str | None = None,
        stages: str | None = None,
        details: str | None = None,
        box: bool = False,
        emph: bool = False,
        expand: bool = False,
        raise_errors: bool = True,
        lenient: Session | None = None,
        tex: dict[str, str] | None = None,
        factors: Any = None,
        solver_source: Callable | None = None,
        canceled: ast.expr | None = None,
        **kwargs: Any,
    ) -> None:
        """
        :param input_node: the `ast.Assign` node to format; for ``x += y``,
            the assignment it is shown as (Default value = None)
        :param namespace: namespace used to evaluate/look up variables (Default value = None, uses the caller's namespace)
        :param progression: show the full symbolic -> substituted -> numeric
            progression rather than just the final numeric result (Default value = None)
        :param verbose: log debug messages while formatting (see
            :func:`kilojoule.debug_logging`) (Default value = False)
        :param execute: unused (the statement always runs) (Default value = False)
        :param source_code: source text of the statement; this is what runs (Default value = None)
        :param input_lines: the full cell's source, split into lines (Default value = None)
        :param show: the stages to show, a combination of the letters s
            (symbolic), n (numbers substituted) and r (result), from a
            ``#[show=sr]`` marker; overrides `progression` (Default value =
            None)
        :param unknown_show: the stages to show if the line uses an
            unknown (Default value = None: `show`, or else the
            ``display.unknown_show`` setting's)
        :param stages: the stages the cell's calculations show, from its
            ``--show``, for a line with no `show` of its own (Default value
            = None: the ``display.show`` setting's)
        :param details: what's shown in detail, as lowercase letters: ``s``
            the symbolic steps of an integral, ``n`` unit conversions as
            factors, ``u`` how the result's uncertainty is calculated from
            its inputs' (Default value = None: the ``display.show``
            setting's capitals)
        :param box: box the last stage shown, from a ``#[box]`` marker
            (Default value = False)
        :param emph: put the last stage shown in the ``emphasis`` style
            (:mod:`kilojoule.styles`), from an ``#[emph]`` marker (Default
            value = False)
        :param tex: raw LaTeX from ``tex.`` markers, by key:
            ``symbolic`` replaces the right side's symbolic form, ``before``
            starts the first line and ``after`` ends the last, here and in
            `rubric_parts` (Default value = None)
        :param factors: show unit conversions in the substituted form as
            factors, from a ``#[factors=on]`` or ``#[factors=off]`` marker,
            or ``None`` for what `details` says (Default value = None)
        :param raise_errors: if running the statement raises, display the
            equation so far and raise the error; with ``False``, keep it in
            `self.error` for the caller (Default value = True)
        :param lenient: the cell's
            :class:`~kilojoule._showcalc.unknowns.Session`, which gives an
            undefined name an unknown, or ``None`` to stop at it as Python
            does. A line whose right side uses an unknown makes its target
            an unknown (`self.unknown`), shown by default with its symbolic
            form only (`unknown_stages`). (Default value = None)
        :param solver_source: gives the right side as code for an
            unknown the line makes (the solver's), from its node, when
            that isn't ``ast.unparse`` (a formula expanded, see
            :mod:`kilojoule._showcalc.formulas`) (Default value = None)
        :param canceled: the right side with its canceled terms
            (:mod:`kilojoule._showcalc.cancels`), for the symbolic form;
            `input_node` doesn't have them (Default value = None)
        :param **kwargs: unused
        """
        self.canceled = canceled
        self.indexed = None
        """the target of a line in index notation, ``t[i]``"""
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self.lenient = lenient
        self.unknown = False
        self.no_steps = None  # why an integral's steps are left out, if they ran out of time
        self.declaration = False
        """whether the line declares an unknown (``T_s = Unknown("K")``)"""
        self.skipped = False
        self.value = None
        """what the line assigned, once it has run"""
        self.input_node = input_node
        self.progression = progression
        self.verbose = verbose
        self.iscomplex = False
        self.source = source_code
        self.input_lines = input_lines
        self.show = show
        self.unknown_show = unknown_show or show or _package.unknown_stages
        self.stages = stages
        self.details = _package.default_details() if details is None else details
        self.box = box
        self.emph = emph
        self.expand = expand
        self.tex = dict(tex or {})
        # as factors where the line says so; else where its numbers are shown in detail (N)
        self.factors = _package.shows_factors(self.details) if factors is None else factors
        self.solver_source = solver_source or ast.unparse
        self.raise_errors = raise_errors
        self.error = None
        self.kwargs = kwargs
        with debug_logging(verbose):
            self._process_assignment_node()

    def display(self) -> None:
        """Render `self.output_string` as LaTeX in the notebook output"""
        if IN_COLAB:
            enable_mathjax_colab()
        _package.display(Latex(self.output_string))

    def _result_text(self, outcome, numeric, rhs, typed=None):
        """The result: a known absolute temperature in its display unit,
        after its value in K (degR) if the substituted step calculates in
        K and is shown (``549.12 K = 275.97 °C``)

        :param rhs: the rendered right side
        :param typed: the right side's value, if it is a value written out
            (``Quantity(20, 'degC')``): one in the display unit is the
            result as written, rather than converted back from K
        """
        if outcome.ok and (isinstance(outcome.value, _calculus.SolvedFunction)
                           or getattr(outcome.value, "_kj_function_array", False)):
            return numeric_to_string(outcome.value)  # a function of t: its closed form
        if not (outcome.ok and display_units(outcome.value)):
            return numeric
        value = outcome.value
        if typed is not None and _same_temperature(typed, value):
            return rhs.numeric
        shown = numeric_to_string(value)
        stages = self.show or self._default_stages()
        if not (self._shows_absolute and "n" in stages) or np.ndim(value.magnitude):
            # an array isn't repeated in K
            return shown
        absolute = numeric_to_string(value, absolute=True)
        if absolute.replace(" ", "") == rhs.numeric.replace(" ", ""):
            return shown  # the substituted step already reads 250 K
        return f"{absolute} = {shown}"

    def _with_tex(self, rhs, renderer=None):
        """The rendered right side `rhs`, with a ``#[tex.symbolic="…"]``
        marker's LaTeX as its symbolic form, or its canceled terms struck
        through in it"""
        if self.tex.get("symbolic"):
            return Rendered(self.tex["symbolic"], rhs.numeric)
        if self.canceled is not None and renderer is not None:
            symbolic, compound = _cancels.symbolic(self.canceled, self.namespace, self.lenient, self.input_lines)
            renderer.iscomplex = renderer.iscomplex or compound
            return Rendered(symbolic, rhs.numeric)
        return rhs

    def _tex_parts(self) -> dict:
        """``before`` and ``after`` from ``tex.`` markers, for
        `rubric_parts`; empty if the line has none, so nothing is saved
        for it"""
        return {key: self.tex[key] for key in ("before", "after") if self.tex.get(key)}

    def _process_assignment_node(self):
        """Build `self.output_string` and `self.rubric_parts` for
        `self.input_node`

        If running the statement raises, the error gets a note giving the
        statement's cell lines, and is raised after the equation so far is
        displayed, or kept in `self.error` (see `raise_errors`).
        """
        node = self.input_node
        lenient = self.lenient
        evaluator = Evaluator(self.namespace, lenient)
        renderer = Renderer(evaluator, self.input_lines)
        written, run = node, self.source
        try:
            _indices.check(node.value, self.namespace)
            self.indexed = _indices.target(node, self.namespace)
        except (TypeError, ValueError) as error:
            error.add_note(_source_note(node, self.source))
            raise
        if self.indexed is not None:
            # t[i] = sigma[i, j]*n[j]: the line gives t
            node, run = _indices.as_name(node, self.indexed)
            self.input_node, self.factors = node, False
        if lenient is not None:
            lenient.begin(node.lineno + 1, written)
            if is_placeholder(node) and self._placeholder(evaluator, renderer):
                return
            missing = lenient.missing(node.value)
            if missing:
                for name in sorted(missing):
                    lenient.supply(name)
                # worked out with the unknowns as symbols, for the result,
                # only if that can't change anything (no list.append(...))
                calculates = _unknowns.only_calculates(node.value, self.namespace)
                self._unknown_assignment(evaluator, renderer, evaluator.outcome(node.value) if calculates else None)
                return
            outcome = evaluator.outcome(node.value)
            if (outcome.ok and _calculus.is_variable(outcome.value) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                # t = kj.Variable("min")
                self._variable_assignment(evaluator, renderer)
                return
            if (outcome.ok and _unknowns.contains_unknown(outcome.value)) or (
                not outcome.ok and (lenient.supplied or lenient.families)
            ):
                # an unknown found as it ran: a function's body used one
                self._unknown_assignment(evaluator, renderer, outcome)
                return
            if outcome.ok:
                # cp[3] = 4.18 with no cp: a new column of states
                statement = ast.unparse(node)
                for target in node.targets:
                    self._add_column(evaluator, target, outcome.value, statement)
        self._check_indices(evaluator, written)
        # a conversion ending the right side (x.to('kPa')) shows in the
        # result, so the substituted form has the value before it
        value_node = without_conversion(node.value)
        if self.factors:
            # unit conversions shown as factors
            renderer.plan = _conversions.plan(evaluator, self.namespace)
            renderer.plan.add(value_node, renderer.plan.wanted_units(node.value, node.targets[0]))
        # a right side with nothing to calculate is the line's result: it has its uncertainty where results do
        # (not one shown in other units after it, which has its uncertainty there)
        renderer.as_result = (_is_value(value_node, self.namespace)
                              and not (renderer.plan and renderer.plan.factors)
                              and (value_node is node.value or _same_units(evaluator, value_node, node.value)))
        # a temperature on its own (T[2] = T[1]) reads the same in any unit
        rhs = self._with_tex(renderer.displayed(value_node, renderer.render(value_node)), renderer)
        renderer.as_result = False
        if (isinstance(value_node, ast.Constant) and isinstance(value_node.value, str)
                and renderer.process_entry(node.targets[0]) is not None):
            # processes[1, 2, 'path'] = 'isentropic': the path as text
            text = _text_latex(value_node.value)
            rhs = Rendered(text, text)
        if self.expand and _nabla.uses(value_node, self.namespace):
            rhs = _written_out(renderer, value_node, rhs)
        self._shows_absolute = renderer.shows_absolute
        typed = _typed_value(evaluator, value_node)
        error = evaluator.execute(run, node.lineno)
        if error and lenient is not None and (lenient.supplied or lenient.families):
            # the target uses an undefined name that couldn't be a column
            # (no states table, a value that isn't a number)
            lenient.skip(lenient.supplied)
            self.skipped = True
            error = None
            # rendered as written: reading cp[3] would make it an unknown
            lhs = Renderer(Evaluator(self.namespace), self.input_lines).target(node.targets[0])
            self.output_string = assemble_equation(
                _unknowns.style(lhs.symbolic), "", rhs, "", self.progression, renderer.iscomplex,
                stages=self.show or self._default_stages(), box=self.box, tex=self.tex, emph=self.emph)
            self.rubric_parts = {"lhs": lhs.symbolic, "mid": "", "symbolic": rhs.symbolic,
                                 "numeric": rhs.numeric, "result": "", "complex": bool(renderer.iscomplex),
                                 **self._tex_parts()}
            return
        if lenient is not None and not error:
            # a table entry that has a value now isn't an unknown
            for target in node.targets:
                if isinstance(target, ast.Subscript) and (cell := self._target_cell(evaluator, target)) is not None:
                    # (an unknown of an equation: this line is one too)
                    lenient.forget(cell)
        lhs = renderer.target(self.indexed or node.targets[0])
        stepped = None if error else self._integral_steps(evaluator, value_node, rhs)
        if stepped is not None:
            # an integral: its antiderivative between the limits, in symbols
            rhs, renderer.iscomplex = stepped, True
        if renderer.plan is not None and not error:
            # a conversion the plan couldn't foresee (a table column's)
            final = _conversions.final_factor(renderer.plan, value_node, evaluator.outcome(node.targets[0]).value)
            if final is not None:
                rhs = renderer.with_factor(value_node, rhs, final.latex(_package.significant_figures))
        lhs_numeric = "??" if error else self._result_text(
            evaluator.outcome(node.targets[0]), lhs.numeric, rhs, typed)
        if not error and renderer.row and len(_matrix.shape(evaluator.outcome(node.targets[0]).value)) == 1:
            with _matrix.laid_out("row"):
                lhs_numeric = numeric_to_string(evaluator.outcome(node.targets[0]).value)
        if not error and self.indexed is not None:
            # (one of 3 or more dimensions is only its symbol: nothing to add)
            lhs_numeric = lhs.numeric if lhs.numeric != lhs.symbolic else ""
        self.value = None if error else evaluator.outcome(node.targets[0]).value
        mid_symbolic = "".join(renderer.target(t).symbolic + " = " for t in node.targets[1:])
        self.iscomplex = renderer.iscomplex
        self.output_string = assemble_equation(
            lhs.symbolic,
            mid_symbolic,
            rhs,
            lhs_numeric,
            self.progression,
            self.iscomplex,
            stages=self.show or self._default_stages(),
            box=self.box,
            tex=self.tex,
            emph=self.emph,
            note=self.no_steps,
        )
        if self.expand and not error:
            self.output_string = _with_rows(self.output_string, self._expanded(evaluator, node.value, lhs.symbolic))
        if "u" in self.details and not error:
            # how the result's uncertainty comes from its inputs'
            self.output_string = _with_rows(self.output_string, self._propagation(
                evaluator, node.value, evaluator.outcome(node.targets[0]).value, lhs.symbolic))
        # each stage separately, so a rubric can show any subset of them
        # (see kilojoule.rubric)
        self.rubric_parts = {
            "lhs": lhs.symbolic,
            "mid": mid_symbolic,
            "symbolic": rhs.symbolic,
            "numeric": rhs.numeric,
            "result": lhs_numeric,
            "complex": bool(self.iscomplex),
            **self._tex_parts(),
        }
        if error:
            error.add_note(_source_note(node, self.source))
            self.error = error
            if self.raise_errors:
                if IN_COLAB:
                    enable_mathjax_colab()
                _package.display(Markdown(self.output_string))
                raise error

    def _propagation(self, evaluator, value_node, result, target) -> list:
        """The rows the show letters' U adds: how the uncertainty of
        `result`, the value of `value_node`, comes from those of the
        values the line reads (:mod:`kilojoule._showcalc.propagation`);
        none for an exact result, an array, or a line with nothing
        uncertain read by name"""
        from .._showcalc import propagation

        def value_of(part):
            outcome = evaluator.outcome(part)
            return outcome.value if outcome.ok else None

        symbol = {"\\cdot": "dot", "\\times": "times"}.get(_package.multiplication_symbol.strip())
        rows = []
        for part in propagation.parts_of(result):
            label = (_package.correlation_label or "corr") if part == propagation.CORRELATION else ""
            try:
                found = propagation.propagation(value_node, self.namespace, result, value_of, _solver._timed, part)
                rows += propagation.latex_rows(found, target.strip(), _solver.name_latex, symbol,
                                               result_figures=_package.uncertainty_digits, label=label)
            except propagation.NotShown as why:
                logger.debug("the uncertainty of %s isn't written out: %s", ast.unparse(value_node), why)
            except Exception:
                # a fault in writing it out: the line is shown without it, and the cell goes on
                logger.debug("the uncertainty of %s couldn't be written out", ast.unparse(value_node), exc_info=True)
        return rows

    def _default_stages(self) -> str:
        """The stages shown with no ``show=`` on the line: the cell's, else
        the ``display.show`` setting's"""
        return self.stages or _package.default_stages(self.progression)

    def _integral_steps(self, evaluator, value_node, rhs):
        """`rhs`, the rendered ``kj.Integral(f, (t, a, b))`` that
        `value_node` is, with the steps of working it out in symbols
        (:mod:`kilojoule._showcalc.steps`): the integral with its
        constants in front, the antiderivative between the limits and what
        that comes to, and that with the values in place of the integral
        with them. ``None``
        if `value_node` isn't one, or the steps can't be written; if they
        ran out of time, `self.no_steps` says so, for a note on the line."""
        if "s" not in self.details or not isinstance(value_node, ast.Call):
            return None
        function = evaluator.outcome(value_node.func)
        value = evaluator.outcome(value_node)
        if not (function.ok and function.value is _calculus.Integral and value.ok):
            return None
        from .. import styles
        from .._showcalc import steps

        def name_latex(name):
            role = _unknowns.known_role(self.namespace, _solver.current(name, self.namespace))
            return styles.apply(role, _solver.name_latex(name))

        def value_latex(name):
            return numeric_to_string(self.namespace[name])

        symbol = {"\\cdot": "dot", "\\times": "times"}.get(_package.multiplication_symbol.strip())
        d = "d" if _package.differential == "italic" else "\\mathrm{d}"
        try:
            derivation = steps.integral_steps(value_node, self.namespace, value.value, _solver._timed)
            in_symbols, with_values = steps.integral_stages(
                derivation, name_latex, value_latex, symbol, d, _package.significant_figures)
        except steps.OutOfTime as why:
            logger.debug("the steps of %s ran out of time: %s", ast.unparse(value_node), why)
            self.no_steps = f"no steps found within {_solver.time_limit:g} s"
            return None
        except steps.NotWritten as why:
            logger.debug("the steps of %s aren't written: %s", ast.unparse(value_node), why)
            return None
        except Exception:
            logger.debug("the steps of %s couldn't be written", ast.unparse(value_node), exc_info=True)
            return None
        _sources.record_software("SymPy", "integrals")
        return Rendered(NEXT_ROW.join([rhs.symbolic, *in_symbols]), with_values)

    def _expanded(self, evaluator, value_node, symbol) -> list:
        """The rows ``#[expand]`` adds: each element of the line's array
        (or its one value) with the sums written out, the numbers put in,
        and its value"""
        names, target = [], None
        if self.indexed is not None:
            names = _indices.order(self.indexed, self.namespace)
            target = self.namespace.get(self.indexed.value.id)
        rows = []
        stages = self.show or self._default_stages()
        for index, (symbolic, numeric) in _expansion(
                [value_node], names, self.namespace, self.lenient, evaluator, self.input_node.lineno + 1):
            left, result = symbol, None
            if self.indexed is not None:
                left = subscript_base(name_to_latex(self.indexed.value.id))
                left = f"{{{left}}}_{{ {element_subscript(index)} }}"
                if self.unknown:
                    left = _unknowns.styled(left, None)
                else:
                    result = target[index if len(index) > 1 else index[0]]
            elif not self.unknown:
                result = evaluator.outcome(value_node).value
            forms = [symbolic]
            if "n" in stages and not self.unknown:
                forms.append(numeric)
            if "r" in stages and not self.unknown:
                forms.append(numeric_to_string(result))
            kept = [f for k, f in enumerate(forms) if not k or f.replace(" ", "") != forms[k - 1].replace(" ", "")]
            row = f"{left} &= {kept[0].strip()}"
            if len(kept) == 3:  # the numbers on a line of their own
                row += f" \\\\\n    &= {kept[1].strip()} = {kept[2].strip()}"
            elif len(kept) == 2:
                row += f" = {kept[1].strip()}"
            rows.append(row)
        return rows

    def _check_indices(self, evaluator, node):
        """Raise ``TypeError`` for ``t = sigma[i, j]*n[j]``: the right side
        is an array with an index, which only ``t[i]`` says"""
        if self.indexed is not None or not _indices.uses(node.value, self.namespace):
            return
        value = evaluator.outcome(node.value).value
        if isinstance(value, _index.Indexed):
            names = ", ".join(dict.fromkeys(value.free))
            target = ast.unparse(node.targets[0])
            error = TypeError(f"the right side isn't summed over {names}: write {target}[{names}] = ... for the "
                              "whole array")
            error.add_note(_source_note(node, self.source))
            raise error

    def _variable_assignment(self, evaluator, renderer):
        """``t = kj.Variable("min")``: an independent variable, named
        after its target, shown as *variable* in its units"""
        node = self.input_node
        error = evaluator.execute(self.source, node.lineno)
        if error:
            error.add_note(_source_note(node, self.source))
            raise error
        text = _unknowns.declaration_latex(self.namespace[node.targets[0].id])
        lhs = renderer.target(node.targets[0]).symbolic
        self.output_string = assemble_equation(
            lhs, "", Rendered(text, text), "", self.progression, False,
            stages=self.unknown_show, box=self.box, tex=self.tex, emph=self.emph)
        self.rubric_parts = {"lhs": lhs, "mid": "", "symbolic": text, "numeric": text, "result": "",
                             "complex": False, **self._tex_parts()}

    def _unknown_assignment(self, evaluator, renderer, outcome):
        """A line whose right side uses an unknown: it doesn't run, and
        each target becomes an unknown that depends on the unknowns it
        used, in the units of the right side's value if it has one, else
        in those its name gives. The unknown keeps the right side, for
        the solver. A table entry (``T[2]``) is an unknown in its column's
        units, and the table isn't changed.

        Shown by default with its symbolic form only (`unknown_stages`);
        a ``#[show=snr]`` marker adds the substituted form, with unknowns
        left as symbols, and the result, worked out with the unknowns as
        symbols where the arithmetic allows (not through a property
        lookup or ``np.sqrt``; a formula's math functions do take one).
        """
        node = self.input_node
        lenient = self.lenient
        self._check_indices(evaluator, node)
        value = outcome.value if outcome is not None and outcome.ok else None
        if self.indexed is not None and value is not None:
            value = _index.ordered(value, _indices.order(self.indexed, self.namespace)) if isinstance(
                value, _index.Indexed) else None
        depends = set(lenient.supplied)
        value_node = without_conversion(node.value)
        declaration = _unknowns.is_declaration(value)
        if declaration:
            # T_s = Unknown("degC")
            if _unknowns.is_vector(value) and isinstance(node.targets[0], ast.Name):
                value = _unknowns._named(node.targets[0].id, value)  # its elements, d_0 and d_1
            text = _unknowns.declaration_latex(value)
            rhs = Rendered(text, text)
        else:
            if self.factors:
                # unit conversions as factors, in the units of
                # the result shown: the value's, or a conversion's ending it
                renderer.plan = _conversions.plan(evaluator, self.namespace)
                renderer.plan.add(value_node, renderer.plan.wanted_units(node.value))
            rhs = renderer.displayed(value_node, renderer.render(value_node))
            if self.expand and _nabla.uses(value_node, self.namespace):
                rhs = _written_out(renderer, value_node, rhs)
        rhs = self._with_tex(rhs, renderer)
        source = None if declaration else self.solver_source(node.value)
        if self.indexed is not None and value is None:
            source = None  # t[i] = tau[i, j]*n[j] with no tau: nothing says how many elements it has
        for target in node.targets:
            self._make_unknown(evaluator, target, outcome.value if declaration else value, depends, source)
        if self.indexed is not None:
            targets = [renderer.target(self.indexed).symbolic]
        else:
            targets = [_unknowns.styled(renderer.target(t).symbolic, value) for t in node.targets]
        lhs_symbolic = targets[0]
        mid_symbolic = "".join(t + " = " for t in targets[1:])
        result = ""
        if _unknowns.is_unknown(value) and not declaration:
            result = _unknowns.value_latex(value, _package.significant_figures)
        self.unknown = True
        self.declaration = declaration
        self.iscomplex = renderer.iscomplex
        self.output_string = assemble_equation(
            lhs_symbolic,
            mid_symbolic,
            rhs,
            result,
            self.progression,
            self.iscomplex,
            stages=self.unknown_show,
            box=self.box,
            tex=self.tex,
            emph=self.emph,
        )
        if self.expand and not declaration:
            self.output_string = _with_rows(self.output_string, self._expanded(evaluator, node.value, lhs_symbolic))
        self.rubric_parts = {
            "lhs": lhs_symbolic,
            "mid": mid_symbolic,
            "symbolic": rhs.symbolic,
            "numeric": rhs.numeric,
            "result": result,
            "complex": bool(self.iscomplex),
            **self._tex_parts(),
        }

    def _placeholder(self, evaluator, renderer) -> bool:
        """``x = ...``, a placeholder: each target is an
        unknown nothing calculates, still to do, in the units of the
        line's unit comment (``# [MW]``) or else its column's or its
        name's; shown as the target equal to a highlighted ?

        :returns: ``False``, and nothing done, if a target isn't a name or
            a table entry (it runs as plain Python)
        """
        node = self.input_node
        lenient = self.lenient
        names = []
        for target in node.targets:
            match target:
                case ast.Name(id=name):
                    names.append(name)
                case ast.Subscript() if (cell := self._target_cell(evaluator, target)) is not None:
                    names.append(cell)
                case ast.Subscript(value=ast.Name(id=base)) if (
                    not lenient.defined(base) and (element := self._target_element(evaluator, target)) is not None
                ):
                    names.append(element)
                case _:
                    return False
        units = self._unit_comment(node)
        entries = [lenient.make_placeholder(name, units) for name in names]
        text = _unknowns.placeholder_latex(entries[0].value)
        rhs = self._with_tex(Rendered(text, text))
        targets = [_unknowns.styled(renderer.target(t).symbolic, e.value) for t, e in zip(node.targets, entries)]
        mid_symbolic = "".join(t + " = " for t in targets[1:])
        self.unknown = True
        self.declaration = True  # nothing to draw again once solved
        self.output_string = assemble_equation(
            targets[0], mid_symbolic, rhs, "", self.progression, False,
            stages=self.unknown_show, box=self.box, tex=self.tex, emph=self.emph)
        self.rubric_parts = {"lhs": targets[0], "mid": mid_symbolic, "symbolic": rhs.symbolic,
                             "numeric": rhs.numeric, "result": "", "complex": False, **self._tex_parts()}
        return True

    def _unit_comment(self, node):
        """The units of a unit comment ending statement `node`'s last line
        (``# [MW]``; ``# []`` is dimensionless), or ``None`` if there's
        none or pint doesn't know them"""
        lines = self.input_lines or []
        if not 0 < node.end_lineno <= len(lines):
            return None
        comments = _markers.find_comments(lines[node.end_lineno - 1])
        if not comments or comments[-1][2]:
            return None
        units = unit_comment(comments[-1][1])
        if units is None:
            return None
        try:
            Quantity(1, units)
        except Exception:
            logger.warning("%%%%kilojoule cell, line %d: `# [%s]` isn't a unit kiloJoule knows, so the "
                           "placeholder takes its units from its name", node.lineno + 1, units)
            return None
        return units

    def _make_unknown(self, evaluator, target, value, depends, source):
        """Make assignment target `target` an unknown (see
        :meth:`_unknown_assignment`)

        :param source: the right side, as written, for `target`
        """
        lenient = self.lenient
        match target:
            case ast.Name(id=name):
                self._relate(self.indexed or target, lenient.make_unknown(name, value, depends, source), value,
                             depends, source)
            case ast.Tuple(elts=elements) | ast.List(elts=elements):
                values = value if isinstance(value, (tuple, list)) and len(value) == len(elements) else None
                for i, element in enumerate(elements):
                    part = None if source is None else f"({source})[{i}]"
                    self._make_unknown(evaluator, element, values[i] if values else None, depends, part)
            case ast.Subscript() if (cell := self._target_cell(evaluator, target)) is not None:
                # T[2] = ...: the entry is an unknown; the table isn't changed
                self._relate(target, lenient.make_unknown(cell, value, depends, source), value, depends, source)
            case ast.Subscript(value=ast.Name(id=base)) if (
                not lenient.defined(base) and (element := self._target_element(evaluator, target)) is not None
            ):
                # h[4] = ... with no h: the unknown h[4]
                self._relate(target, lenient.make_unknown(element, value, depends, source), value, depends, source)
            case _:
                # x.y = ...: not changed
                lenient.skip(depends)

    def _relate(self, target, entry, value, depends, source):
        """Keep the line as an equation for the solver: its target, now the unknown `entry`, equals its right side"""
        if source is None or entry is None or entry.kind != "depends":
            return
        self.lenient.relate(target, source, entry.name, value, depends)

    def _add_column(self, evaluator, target, value, statement):
        """Auto columns: if assignment target `target` is an
        element of a name that isn't defined (``cp[3]``), add that name as
        a column of ``states`` for `value` to go in, with a note at the end
        of the cell; if `statement` added it on an earlier run, note it
        again. Plain Python raises ``NameError`` instead.

        :param value: what the right side gave, for `target`
        :param statement: the statement, unparsed
        """
        lenient = self.lenient
        match target:
            case ast.Tuple(elts=elements) | ast.List(elts=elements):
                values = value if isinstance(value, (tuple, list)) and len(value) == len(elements) else None
                for i, element in enumerate(elements):
                    self._add_column(evaluator, element, values[i] if values else None, statement)
            case ast.Subscript(value=ast.Name(id=base)) if not lenient.defined(base):
                if (element := self._target_element(evaluator, target)) is not None:
                    lenient.add_column(base, value, statement, element.index)
            case ast.Subscript(value=ast.Name(id=base)):
                lenient.added_before(base, statement)

    def _target_element(self, evaluator, target):
        """The element of an undefined name that assignment target
        `target` names (``h[4]``), an
        :class:`~kilojoule._showcalc.unknowns.Indexed`, or ``None`` if its
        index holds an unknown or isn't a constant, a name or a tuple"""
        if self.lenient.missing(target.slice):
            return None
        index = evaluator.outcome(target.slice)
        if not index.ok or _unknowns.contains_unknown(index.value):
            return None
        key = index.value
        if not all(isinstance(k, (str, int)) and not isinstance(k, bool)
                   for k in (key if isinstance(key, tuple) else (key,))):
            return None
        return _unknowns.Indexed(target.value.id, key)

    def _target_cell(self, evaluator, target):
        """The table entry assignment target `target` names (``T[2]``,
        ``states[2, 'T']``), a :class:`~kilojoule._showcalc.unknowns.Cell`,
        or ``None``

        Its table must be a name in the namespace, and its index must
        hold no unknown.
        """
        if not (isinstance(target.value, ast.Name) and target.value.id in self.namespace):
            return None
        if self.lenient.missing(target.slice):
            return None
        index = evaluator.outcome(target.slice)
        if not index.ok or _unknowns.contains_unknown(index.value):
            return None
        return _unknowns.table_cell(self.namespace[target.value.id], index.value, target.value.id)


def _written_out(renderer, node, rendered):
    """`rendered`, expression `node`, with a row after its symbolic form
    that writes its ∇ operators out (``#[expand]``)"""
    symbolic = f"{rendered.symbolic} \\\\\n    &= {_nabla.written_out(renderer, node)}"
    return Rendered(symbolic, symbolic if rendered.numeric.strip() == rendered.symbolic.strip() else rendered.numeric)


def _expansion(sides, names, namespace, lenient, evaluator, line) -> list:
    """For ``#[expand]``: each element of a line in index notation, its
    index and the LaTeX of each of its `sides`, the sums written out, then
    of each with its values put in; none, with a warning, if the line has
    no index notation or is too long"""
    def value(node):
        return evaluator.outcome(node).value

    if not any(_indices.uses(side, namespace) for side in sides):
        if not any(_nabla.uses(side, namespace) for side in sides):
            logger.warning("%%%%kilojoule cell, line %d: `expand` writes out a line in index notation, or with "
                           "kj.grad, kj.div, kj.curl or kj.laplacian, and this isn't one", line)
        return []
    try:
        found = _indices.written_out(sides, names, namespace, value)
    except ValueError as error:
        logger.warning("%%%%kilojoule cell, line %d: `expand` leaves the line as it is: %s", line, error)
        return []
    rows = []
    for index, codes in found:
        rendered = [Renderer(Evaluator(namespace, lenient), [code]).render(ast.parse(code, mode="eval").body)
                    for code in codes]
        rows.append((index, [r.symbolic for r in rendered] + [r.numeric for r in rendered]))
    return rows


def _with_rows(markdown, rows) -> str:
    """Math block `markdown` with `rows` added at its end"""
    end = markdown.rfind("\n\\end{")
    return markdown if end < 0 or not rows else _labels.numbered(
        markdown[:end] + "".join(f"\\\\\n  {row}" for row in rows) + markdown[end:])


def _units_text(value):
    """The units of an answer's value as a unit comment writes them
    (``"MW"``, ``"degC"``, ``""`` for dimensionless), or ``None`` for a
    value that isn't a quantity"""
    if not isinstance(value, Quantity):
        return None
    shown = display_units(value)
    if shown:
        return str(shown)
    # ASCII, as a comment is typed: degC rather than °C, delta_degC rather than Δ°C
    text = f"{value.units:~C}"
    for symbol, name in (("°C", "degC"), ("°F", "degF"), ("°R", "degR")):
        text = text.replace("Δ" + symbol, "delta_" + name).replace(symbol, name)
    return text


def _factors_option(options, details=None) -> bool:
    """Whether a statement with markers' `options` shows its unit
    conversions as factors: its ``factors=`` marker, else whether its
    numbers are shown in detail, by `details` (the stages it shows in
    detail) or else the ``display.show`` setting"""
    if options is not None and options.factors is not None:
        return options.factors
    return _package.shows_factors(details)
