"""Formulas in ``%%kilojoule``

A formula is used the way any other function is: ``#=`` lines show,
code calculates.

- **A calculation expands it.** In
  ``Nu_D_air = formulas.dittus_boelter(Re_D=Re_D_air, Pr=Pr_air, process="cooling")``
  the call is shown as the formula's other side, with the notebook's
  expressions in place of its symbols and the case's coefficients as
  numbers: ``Nu_D_air = 0.023 Re_D_air^{4/5} Pr_air^{0.3}``. The
  substituted form and the result follow as for any calculation. Around
  it is what a report would write: the formula's name and source
  introduce it, a sentence after it that begins "where" says what each
  variable is and which case applies, then come the formula's notes, and
  a correlation's uncertainty is a footnote. What runs is the statement
  as written, so the result is the formula's.
- **``lhs == formulas.NAME(...)``** is a ``==`` statement with the right
  side expanded the same way.
- **A bare call that gives every symbol** is an equation: its two sides,
  each expanded, checked as a ``==`` statement is, with the values the
  call itself gives (:class:`~kilojoule.formulas.Balance`).
- **``#= formulas.NAME``**, with or without arguments, or
  ``.solved_for("x")``, shows the formula as
  :class:`~kilojoule.display.Equation` does (:func:`display_form`).
  ``formulas`` (or ``kj.formulas``) there is the library, not a name in
  the notebook.

A call is expanded only when what it computes is a side by itself (not
Colebrook's ``f``, which is on both sides), every other symbol of the
equation is given, and which case applies is known from the options and
the values. Otherwise it's shown as the call it is, with the same text
around it. A case chosen by a value the cell doesn't know yet waits for
the solver.

The formula's constants are shown as symbols, read from names bound in
the namespace while the line is shown (:meth:`Expansion.bound`); a
function the formula calls (``log``) that the notebook hasn't is bound
the same way.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import copy
import functools
import math
import numbers
import textwrap
from dataclasses import dataclass
from collections.abc import Iterator
from typing import Any, TYPE_CHECKING

from .._uncertainty import _infer

if TYPE_CHECKING:
    from ..formulas._formula import Case, Formula, Shown
    from .._markers import Sides

#: names a formula's constants are bound to while a line is shown
HIDDEN = "__kj_formula_"

#: the attribute of a correlation's equation, a node, that holds the call that gives its uncertainty
FACTOR = "kilojoule_accuracy"

#: the attribute of a call, a node, that holds the name its value is given (``Nu_air``, as written)
OUTPUT = "kilojoule_output"

#: the attribute of a formula's equation written out, a node, that holds the units of what it gives: mm and
#: W/m/K in it would leave m·W/mm
UNITS = "kilojoule_units"

#: the attribute of a name in a formula's equation written out, a node, that stands for an argument: the
#: unit, ``"K"`` or ``"degR"``, the formula takes a temperature typed in °C or °F in
ARGUMENT = "kilojoule_argument"
#: the attribute of such a name where a temperature in °C reads right as it's typed: a term of an average,
#: ``(T_s + T_inf)/2``, or of a sum whose other terms have no temperature, ``T_inf + q/h``
AS_TYPED = "kilojoule_as_typed"

_UNDECIDED = object()
_MISSING = object()


@functools.lru_cache(maxsize=64)
def _solved_for(formula, target):
    """`formula` solved for `target`: worked out once, since a line looks
    its formulas up several times while it's shown"""
    return formula.solved_for(target)


def _rearranged(func, namespace):
    """The formula that ``NAME.solved_for("x")`` gives, or that
    ``NAME.solved_for("x")[0]`` picks from its roots; ``None`` for any
    other code, or where it fails: running the line then says why"""
    root = None
    if isinstance(func, ast.Subscript):
        func, root = func.value, func.slice
    match func:
        case ast.Call(func=ast.Attribute(value=owner, attr="solved_for"),
                      args=[ast.Constant(value=str() as target)], keywords=[]):
            formula = resolve(owner, namespace)
        case _:
            return None
    if formula is None:
        return None
    try:
        found = _solved_for(formula, target)
        return found if root is None else found[ast.literal_eval(root)]
    except Exception:
        return None


def resolve(func: ast.expr, namespace: dict[str, Any]) -> Formula | None:
    """The formula a call's function is (``formulas.hilpert``,
    ``formulas.heat_transfer.hilpert``, ``f``), rearranged or not
    (``formulas.newton_cooling.solved_for("T_s")``), or ``None``

    Only a name, or attributes of one, is looked at, and nothing is called
    but a formula's ``solved_for``.
    """
    if isinstance(func, (ast.Call, ast.Subscript)):
        found = _rearranged(func, namespace)
        return found if getattr(found, "_kj_formula", False) else None
    root = func
    while isinstance(root, ast.Attribute):
        root = root.value
    if not isinstance(root, ast.Name) or root.id not in namespace:
        return None
    try:
        expression = ast.fix_missing_locations(ast.Expression(copy.deepcopy(func)))
        value = eval(compile(expression, _infer.cell_filename(), "eval"), namespace)
    except Exception:
        return None
    return value if getattr(value, "_kj_formula", False) else None


def absolute_argument(node: ast.AST, value: Any) -> Any:
    """An argument's `value` as the formula's equation calculates with it:
    a temperature in °C or °F as the absolute temperature, in K or °R"""
    from ..units import is_offset_temperature

    units = getattr(node, ARGUMENT, None)
    return value.to(units) if units is not None and is_offset_temperature(value) else value


class _Calculated(ast.NodeTransformer):
    """Writes a formula's equation as it's calculated: each argument in °C
    or °F as the absolute temperature the formula takes it as, ``T_L`` as
    ``T_L.to('K')``, except two that are subtracted, whose difference is
    then known to be one"""

    def __init__(self, namespace):
        self.namespace = namespace

    def _in_degrees(self, part):
        if not hasattr(part, ARGUMENT):
            return False
        value = _value(part, self.namespace)
        return absolute_argument(part, value) is not value

    def visit(self, part):
        if self._in_degrees(part):
            return self._in(part, getattr(part, ARGUMENT))
        return super().visit(part)

    def visit_BinOp(self, part):
        if isinstance(part.op, ast.Sub) and self._in_degrees(part.left) and self._in_degrees(part.right):
            return part
        return self.generic_visit(part)

    @staticmethod
    def _in(part, units):
        return ast.Call(ast.Attribute(part, "to", ast.Load()), [ast.Constant(units)], [])


class _ForSolver(_Calculated):
    """Writes it for the solver: every argument in °C or °F as an absolute
    temperature"""

    def visit_BinOp(self, part):
        return self.generic_visit(part)


def calculated(node: ast.expr, namespace: dict[str, Any]) -> ast.expr:
    """`node`, part of a formula's equation written out, as an expression
    that can be worked out: its arguments in °C or °F, which can't be
    multiplied or raised to a power, as absolute temperatures. A single
    argument is as it is, for its own value to be shown."""
    if hasattr(node, ARGUMENT) or not any(hasattr(part, ARGUMENT) for part in ast.walk(node)):
        return node
    return ast.fix_missing_locations(_Calculated(namespace).visit(copy.deepcopy(node)))


def in_its_units(node: ast.expr, value: Any) -> Any:
    """`value`, what a formula's equation written out (`node`) gives, in the
    formula's units if it holds an unknown: the name it's assigned to has
    its units from it, W and not m·W/mm. A known value is the formula's own."""
    from . import unknowns

    units = getattr(node, UNITS, None)
    return value.to(units) if units is not None and unknowns.is_unknown(value) else value


def _terms(node):
    """The terms of a sum, or `node` alone"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_terms(node.left), *_terms(node.right)]
    return [node]


def _mark_typed(tree, typed, units):
    """Mark the arguments in `tree` typed as quantities in the call
    (`typed`, their nodes) where they're multiplied, divided or raised to
    a power"""
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.Div | ast.Pow):
            for part in (node.left, node.right):
                if any(part is one for one in typed):
                    setattr(part, ARGUMENT, units)


def _mark_averages(tree):
    """Mark the arguments in `tree` that are only averaged, ``(a + b)/2``:
    a temperature in °C reads right there as it is"""
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant):
            terms = _terms(node.left)
            if len(terms) == node.right.value and all(hasattr(t, ARGUMENT) for t in terms):
                for term in terms:
                    setattr(term, AS_TYPED, True)


def _mark_sums(tree, value_of):
    """Mark the arguments in `tree` that are in a sum whose other terms have
    no temperature, ``T_inf + q/h``: those terms are a difference, so a
    temperature in °C reads right there as it is

    :param value_of: gives a name's value
    """
    from ..units import is_absolute_temperature, is_offset_temperature

    def is_sum(node):
        return isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub)

    def terms(node):
        """The terms of a sum with their signs"""
        if not is_sum(node):
            return [(1, node)]
        sign = -1 if isinstance(node.op, ast.Sub) else 1
        return [*terms(node.left), *((sign*s, term) for s, term in terms(node.right))]

    def has_temperature(term):
        values = [value_of(part) for part in ast.walk(term) if isinstance(part, ast.Name | ast.Subscript | ast.Attribute)]
        return any(is_offset_temperature(v) or is_absolute_temperature(v) for v in values)

    inside = {id(part) for node in ast.walk(tree) if is_sum(node) for part in (node.left, node.right)}
    for node in ast.walk(tree):
        if is_sum(node) and id(node) not in inside:
            found = [(sign, term) for sign, term in terms(node) if has_temperature(term)]
            if len(found) == 1 and found[0][0] == 1 and hasattr(found[0][1], ARGUMENT):
                setattr(found[0][1], AS_TYPED, True)


def _value(node, namespace):
    """`node`'s value, or ``_MISSING`` if evaluating it fails (a name the
    cell hasn't defined yet)"""
    try:
        expression = ast.fix_missing_locations(ast.Expression(copy.deepcopy(node)))
        return eval(compile(expression, _infer.cell_filename(), "eval"), namespace)
    except Exception:
        return _MISSING


@dataclass
class Use:
    """A formula a line calls, and the case it uses if that's known"""

    formula: object
    case: object = None
    expanded: bool = False
    #: the names the call gives, so the text after it can say which
    #: defaults it used
    given: frozenset = frozenset()
    #: the notebook's variables the call is shown with, ``(as written,
    #: the formula's symbol)``, in the order the equation uses them
    defined: tuple = ()
    #: what's stated of its accuracy for the values the call gives, or ``None`` for all that's stated
    accuracy: tuple | None = None


class Expansion:
    """A statement with the formula calls it makes expanded

    :ivar node: the statement, expanded (the original's nodes where they
        aren't changed, so their positions are the cell's)
    :ivar lines: the cell's lines, then the text of each formula side
        used, which the new nodes' positions point into
    :ivar equation: for a bare call giving every symbol, the ``==``
        comparison of its expanded sides, else ``None``
    :ivar bare: for a bare call giving every symbol, ``(formula,
        symbols)`` as :class:`~kilojoule.display.Equation` takes them
    :ivar uses: the formulas called, in order
    """

    def __init__(self, namespace: dict[str, Any], lines: list[str]) -> None:
        self.namespace = namespace
        self.lines = list(lines)
        self.bindings = {}  # hidden name -> a constant's value
        self.functions = {}  # name -> a function the formula calls that the notebook hasn't
        self.calls = set()  # the functions the formulas call
        self.uses = []
        self.node = None
        self.equation = None
        #: for a bare call giving every symbol: ``(formula, symbols)`` as
        #: Equation takes them, to show it when it can't be expanded
        self.bare = None

    @property
    def expanded(self) -> bool:
        return any(use.expanded for use in self.uses)

    @contextlib.contextmanager
    def bound(self) -> Iterator[Expansion]:
        """The constants' hidden names, and functions the notebook hasn't,
        in the namespace while the line is shown

        The math functions the formulas call take an unknown as a symbol
        meanwhile (:func:`~kilojoule._showcalc.evaluate.symbolic_functions`),
        so a formula called with an unknown is an expression of it in its
        output's units, for the solver.
        """
        from .evaluate import symbolic_functions

        added = []
        for name, value in {**self.bindings, **self.functions}.items():
            if name not in self.namespace:
                self.namespace[name] = value
                added.append(name)
        replaced = {}
        overlay = symbolic_functions({n: self.namespace[n] for n in self.calls if n in self.namespace})
        for name, function in overlay.items():
            replaced[name] = self.namespace[name]
            self.namespace[name] = function
        try:
            yield self
        finally:
            for name, value in replaced.items():
                self.namespace[name] = value
            for name in added:
                self.namespace.pop(name, None)

    def shown(self, named: dict[tuple[str, str], int] | None = None, line: int = 0,
              symbolic: bool = True) -> list[Shown]:
        """The text around the statement for each formula it uses (each
        once): its name and source, what its variables are, its case and
        notes, and its uncertainty

        :param named: what the cell's lines have said their variables are,
            ``(LaTeX, what it is) -> the line that said it``. As a report
            says what a symbol is where it first appears, a variable a
            line above has named isn't named again; those named here are
            added
        :param line: the statement's line in the cell
        :param symbolic: whether the statement shows its symbolic form.
            Without it only the result has a name there to say anything of
        """
        from . import equations

        found, here = [], set()
        for use in self.uses:
            defined = []
            for text, symbol in use.defined:
                if not symbolic and symbol != use.formula.output:
                    continue
                try:
                    latex = equations.render([text], self.namespace, None)[0][0].strip()
                except Exception:
                    continue  # a name that can't be drawn by itself is one the sentence leaves out
                said = (latex, use.formula.symbols[symbol].label)
                if said in here or (named is not None and named.setdefault(said, line) < line):
                    continue  # another formula of the statement has said it, or a line above
                here.add(said)
                defined.append((latex, symbol))
            # an expanded call has its intermediates written out
            shown = use.formula._shown(use.case, given=use.given, where=not use.expanded,
                                       accuracy=use.accuracy, defined=defined)
            if shown not in found:
                found.append(shown)
        return found

    def _defined(self, formula, call, case, expanded):
        """The notebook's variables `call` is shown with: the name its
        value is given, then each argument that's a name (``Re_air``,
        ``T[1]``) and not a longer expression or a number, in the order the
        equation of `case` uses their symbols; a call shown as the call
        it is shows every argument"""
        given = {k.arg: k.value for k in call.keywords if k.arg in formula.symbols and _is_variable(k.value)}
        output = getattr(call, OUTPUT, None)
        if output is not None and formula.output is not None:
            given = {formula.output: output, **given}
        if case is _UNDECIDED or (case is None and formula.per_case):
            order = list(given)
        else:
            order = [n for n in (formula.output, *formula._symbols_of(case)) if n in given]
            if not expanded:
                order += [n for n in given if n not in order]
        return tuple((given[n] if isinstance(given[n], str) else ast.unparse(given[n]), n)
                     for n in dict.fromkeys(order))

    def source(self, node: ast.BinOp) -> str:
        """`node` as Python, each constant as a quantity, for an unknown
        the solver will read (the hidden names aren't there then), and each
        argument in °C as the absolute temperature the formula takes it as"""
        bindings = self.bindings

        class Written(ast.NodeTransformer):
            def visit(self, part):
                factor = getattr(part, FACTOR, None)
                part = super().visit(part)
                if factor is None:
                    return part
                # a correlation's equation times 1 with the correlation's own uncertainty
                return ast.BinOp(part, ast.Mult(), super().visit(copy.deepcopy(factor)))

            def visit_Name(self, name):
                if name.id in bindings:
                    # exact: not a number typed in the cell, uncertain in its last digit
                    value = bindings[name.id]
                    text = f"Quantity({value.magnitude!r}, {str(value.units)!r}, uncertainty=0)"
                    return ast.parse(text, mode="eval").body
                return name

        return ast.unparse(Written().visit(_ForSolver(self.namespace).visit(copy.deepcopy(node))))

    # ------------------------------------------------------------- expanding

    def expression(self, node: ast.expr) -> ast.expr:
        """`node` (an expression) with each formula call in it expanded"""
        return _Expander(self).visit(copy.deepcopy(node))

    def _given(self, formula, call):
        """The call's keyword arguments, name -> node, if they're names the
        formula takes, else ``None``"""
        if call.args or any(k.arg is None for k in call.keywords):
            return None
        given = {k.arg: k.value for k in call.keywords}
        if not given.keys() <= set(formula.symbols) | set(formula.options):
            return None
        return given

    def plan(self, formula: Formula, call: ast.Call) -> tuple[int, dict[str, ast.expr], Case | None] | None:
        """``(side, given, case)`` to expand `call`: the side its output is
        alone on, the arguments, and the case; ``None`` if it can't be
        expanded"""
        if not formula.computes or formula.output is None:
            return None
        given = self._given(formula, call)
        if given is None or formula.output in given:
            return None
        case = self.case(formula, given)
        if case is _UNDECIDED:
            return None
        _, nodes = formula.equation_of(case)
        side = next((i for i, n in enumerate(nodes)
                     if isinstance(n, ast.Name) and n.id == formula.output), None)
        if side is None:
            return None
        if formula._missing(case, given.keys() | formula.defaults.keys() | {formula.output}):
            return None
        if not self._functions(formula, case):
            return None
        return side, given, case

    def case(self, formula: Formula, given: dict[str, ast.expr]) -> object:
        """The case the arguments `given` decide, ``None`` for a formula
        without cases, or ``_UNDECIDED``"""
        if not formula.cases:
            return None
        read = self._read(formula, given)
        if read is None:
            return _UNDECIDED
        values, options = read
        try:
            found = formula._candidates(formula.with_defaults(values), options)
        except (TypeError, ValueError):
            return _UNDECIDED
        return found[0] if len(found) == 1 else _UNDECIDED

    def accuracy(self, formula: Formula, given: dict[str, ast.expr]) -> tuple | None:
        """The rows of the formula's ``uncertainty`` that are for the values
        the arguments `given` have, or ``None`` if they can't be read"""
        read = self._read(formula, given) if len(formula.uncertainty) > 1 else None
        if read is None:
            return None
        return formula._accuracy_rows(formula.with_defaults(read[0]), read[1])

    def _read(self, formula, given):
        """``(values, options)`` of the arguments `given`, those whose values
        are known; ``None`` if an option isn't"""
        values, options = {}, {}
        for name, node in given.items():
            value = _value(node, self.namespace)
            if name in formula.options:
                if value is _MISSING or value not in formula.options[name]:
                    return None
                options[name] = value
            elif value is not _MISSING:
                try:
                    values[name] = formula._convert(name, value)
                except TypeError:
                    pass  # an unknown, or a value the call will refuse
        return values, options

    def _functions(self, formula, case=None):
        """Whether each function the equation `case` uses calls (and
        ``pi``) is the notebook's own, or one it hasn't (bound while shown)"""
        from ..formulas._formula import _NUMPY, FUNCTIONS

        _, nodes = formula.equation_of(case)
        nodes = [*nodes, *(node for _, node in formula._intermediates_of(case).values())]
        used = {n.func.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Call)}
        used |= {n.id for node in nodes for n in ast.walk(node)
                 if isinstance(n, ast.Name) and n.id == "pi"}
        self.calls |= used - {"pi"}
        for name in used:
            expected = _NUMPY[name]
            present = self.namespace.get(name, getattr(builtins, name, _MISSING))
            if present is _MISSING:
                self.functions[name] = expected
            elif name == "pi":
                if not (isinstance(present, numbers.Real) and present == math.pi):
                    return False
            elif present is not expected and present is not getattr(math, FUNCTIONS[name][2], None):
                return False
        return True

    def side(self, formula: Formula, index: int, given: dict[str, ast.expr], case: Case | None) -> ast.BinOp:
        """The formula's side `index` as a node: its text added to `lines`,
        its symbols replaced by the argument nodes in `given`, the case's
        coefficients by numbers, and its constants by hidden names"""
        from ..formulas._formula import _is_quantity, _plain_number, _quantity

        text = formula.equation_of(case)[0][index]
        tree = self._parsed(text)
        expansion = self
        absolute = self._absolute_units(given)
        degree = _quantity(1, "deg").units
        intermediates = formula._intermediates_of(case)
        typed = []

        class Names(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id in given:
                    argument = copy.deepcopy(given[node.id])
                    if isinstance(argument, (ast.Name, ast.Subscript, ast.Attribute)):
                        setattr(argument, ARGUMENT, absolute)
                    elif isinstance(argument, ast.Call):
                        typed.append(argument)
                    return argument
                if node.id in intermediates:
                    # written out: its expression, expanded the same way
                    return self.visit(expansion._parsed(intermediates[node.id][0]))
                if case is not None and node.id in case.params:
                    value = case.params[node.id]
                    if not _is_quantity(value):
                        return _number(_plain_number(value), node)
                    return expansion._hidden(node, value)
                if node.id in formula.constants:
                    return expansion._hidden(node, formula.constants[node.id])
                if node.id in formula.defaults:
                    # a symbol with a default the call leaves out: its value
                    value = formula.defaults[node.id]
                    if value.dimensionless and value.units != degree:  # an angle is shown in its degrees
                        return _number(_plain_number(value.to("").magnitude), node)
                    return expansion._hidden(node, value)
                return node

        tree = Names().visit(tree)
        _mark_typed(tree, typed, absolute)
        _mark_averages(tree)
        _mark_sums(tree, lambda part: self.bindings[part.id] if getattr(part, "id", None) in self.bindings
                   else _value(part, self.namespace))
        return tree

    def _absolute_units(self, given):
        """The unit a formula's temperatures typed in °C or °F are shown in
        where its equation multiplies or divides them: °R when every
        temperature given is in °F, else K, so that two of them in a ratio
        have one unit"""
        from ..units import is_absolute_temperature, is_offset_temperature

        values = [_value(node, self.namespace) for node in given.values()]
        temperatures = [v for v in values if is_offset_temperature(v) or is_absolute_temperature(v)]
        in_degF = temperatures and all(v.units == v._REGISTRY.degF for v in temperatures)
        return "degR" if in_degF else "K"

    def _parsed(self, text):
        """`text` parsed, added to `lines` so its nodes' positions point
        into it"""
        row = len(self.lines)
        self.lines.append(text)
        tree = ast.parse(text, mode="eval").body
        ast.increment_lineno(tree, row)
        return tree

    def _hidden(self, node, value):
        name = f"{HIDDEN}{len(self.bindings)}_{node.id}"
        self.bindings[name] = value
        # the source text at its position is the formula's own name (g)
        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)

    def bare_equation(self, call: ast.Call) -> ast.Compare | None:
        """The ``==`` comparison of a bare call's two sides, expanded, if it
        gives every symbol of the equation, else ``None``"""
        formula = resolve(call.func, self.namespace)
        if formula is None or not formula.computes:
            return None
        given = self._given(formula, call)
        if given is None:
            return None
        have = given.keys() | formula.defaults.keys()
        if not set(formula.equation_symbols) <= have:
            # every symbol of the equation of the case the call decides (an
            # intermediate's symbols in its place, if it doesn't give it)
            case = self.case(formula, given) if formula.cases else None
            if case is _UNDECIDED and formula.per_case:
                return None
            if formula._missing(None if case is _UNDECIDED else case, have):
                return None
        use = Use(formula, given=frozenset(given))
        use.defined = self._defined(formula, call, self.case(formula, given), False)
        self.uses.append(use)
        # shown as a #= line would show it, if it can't be expanded
        source = "\n".join(self.lines)
        self.bare = (formula, {name: (node.value if isinstance(node, ast.Constant)
                                      else ast.get_source_segment(source, node))
                               for name, node in given.items()})
        case = self.case(formula, given)
        if case is _UNDECIDED or not self._functions(formula, case):
            return None
        expander = _Expander(self)
        given = {name: expander.visit(copy.deepcopy(node)) for name, node in given.items()}
        left, right = (self.side(formula, i, given, case) for i in (0, 1))
        use.case, use.expanded = case, True
        use.defined = self._defined(formula, call, case, True)
        use.accuracy = self.accuracy(formula, given)
        return ast.copy_location(ast.Compare(left=left, ops=[ast.Eq()], comparators=[right]), call)


def _quantity_of(units):
    """1 in `units`"""
    from ..formulas._formula import _quantity

    return _quantity(1, units)


def _number(value, node):
    """A number as a node at `node`'s position: a constant, or ``-`` and
    one"""
    if value < 0:
        inner = ast.copy_location(ast.Constant(value=-value), node)
        return ast.copy_location(ast.UnaryOp(op=ast.USub(), operand=inner), node)
    return ast.copy_location(ast.Constant(value=value), node)


class _Expander(ast.NodeTransformer):
    """Replaces each formula call it can expand (:meth:`Expansion.plan`)
    by the formula's other side, and records each formula called"""

    def __init__(self, expansion):
        self.expansion = expansion

    def visit_Call(self, node):
        expansion = self.expansion
        formula = resolve(node.func, expansion.namespace)
        if formula is None:
            return self.generic_visit(node)
        use = Use(formula)
        expansion.uses.append(use)
        plan = expansion.plan(formula, node)  # its arguments as written
        written = copy.copy(node)
        written.keywords = list(node.keywords)
        node = self.generic_visit(node)  # a formula in an argument
        if plan is None:
            # shown as the call; the case, if the call decides it
            given = expansion._given(formula, node)
            if given is not None:
                case = expansion.case(formula, given)
                use.case = None if case is _UNDECIDED else case
                use.given = frozenset(given)
                use.defined = expansion._defined(formula, written, case, False)
                use.accuracy = expansion.accuracy(formula, given)
            return node
        side, given, case = plan
        use.defined = expansion._defined(formula, written, case, True)
        given = {k.arg: k.value for k in node.keywords}  # expanded
        use.given = frozenset(given)
        use.case, use.expanded = case, True
        use.accuracy = expansion.accuracy(formula, given)
        found = expansion.side(formula, 1 - side, given, case)
        units = formula.symbols[formula.output].units if formula.output is not None else ""
        if units and isinstance(found, ast.BinOp) and not _quantity_of(units).check("[temperature]"):
            setattr(found, UNITS, units)
        if any(row.percent is not None for row in formula.uncertainty):
            call = ast.Call(ast.Attribute(node.func, "_accuracy_factor", ast.Load()), [], node.keywords)
            setattr(found, FACTOR, call)
        return found


def _is_variable(node):
    """Whether an argument is a variable of the notebook's, ``Re_air`` or
    ``T[1]``, which a sentence can say something of"""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return isinstance(node, ast.Name)


def _name_output(node):
    """Mark the call that is all of statement `node`'s right side, or the
    other side of its ``==``, with the name its value is given
    (:data:`OUTPUT`), if that's a variable"""
    match node:
        case ast.Assign(targets=[name], value=ast.Call() as call):
            pass
        case ast.Expr(value=ast.Compare(left=name, ops=[ast.Eq()], comparators=[ast.Call() as call])):
            pass
        case ast.Expr(value=ast.Compare(left=ast.Call() as call, ops=[ast.Eq()], comparators=[name])):
            pass
        case _:
            return
    if not _is_variable(name):
        return
    # its value in other units is still its value: Vdot = formulas.NAME(...).to("L/min")
    while isinstance(call.func, ast.Attribute) and call.func.attr == "to" and isinstance(call.func.value, ast.Call):
        call = call.func.value
    setattr(call, OUTPUT, ast.unparse(name))


def _calls_formula(node, namespace):
    return any(isinstance(n, ast.Call) and resolve(n.func, namespace) is not None for n in ast.walk(node))


def expand(node: ast.stmt, namespace: dict[str, Any], lines: list[str]) -> Expansion | None:
    """An :class:`Expansion` of statement `node` (an assignment, an
    augmented one, or an expression), or ``None`` if it calls no formula

    :param lines: the cell's lines, which `node`'s positions point into
    """
    if not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
        return None
    if not _calls_formula(node.value, namespace):
        return None
    expansion = Expansion(namespace, lines)
    _name_output(node)
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        expansion.equation = expansion.bare_equation(node.value)
        if expansion.bare is not None:
            expansion.node = node
            return expansion
    new = copy.copy(node)
    new.value = expansion.expression(node.value)
    expansion.node = new
    return expansion


# ----------------------------------------------------------- #= lines


#: what a ``#=`` line may call the library: ``formulas``, and through
#: the package (``kj.formulas``), by these names or any other name the
#: notebook gives the package (``import kilojoule as kJ``)
_PACKAGES = ("kj", "kilojoule")


def _is_package(name, namespace) -> bool:
    if name in _PACKAGES:
        return True
    if namespace is None:
        return False
    import kilojoule

    return namespace.get(name) is kilojoule


def _is_library(node, namespace=None):
    match node:
        case ast.Name(id="formulas"):
            return True
        case ast.Attribute(value=ast.Name(id=package), attr="formulas") if _is_package(package, namespace):
            return True
    return False


def _names_library(node, namespace=None):
    """Whether an attribute chain or method call starts from the library"""
    while not _is_library(node, namespace):
        match node:
            case ast.Attribute(value=inner) | ast.Call(func=inner):
                node = inner
            case _:
                return False
    return True


def _is_solved_for(node):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "solved_for"


def _formula_of(node, text, namespace=None):
    """The formula a ``#=`` line names: ``formulas.NAME``,
    ``formulas.SET.NAME``, either with ``.solved_for("x")``"""
    from .. import formulas as library

    if _is_library(node, namespace):
        return library
    match node:
        case ast.Attribute(value=inner, attr=attr):
            owner = _formula_of(inner, text, namespace)
            try:
                return getattr(owner, attr)
            except AttributeError as error:
                raise LookupError(f"{ast.unparse(node)}: {error}") from None
        case ast.Call(func=ast.Attribute(value=inner, attr="solved_for"),
                      args=[ast.Constant(value=str() as target)], keywords=[]):
            formula = _formula_of(inner, text, namespace)
            solved = formula.solved_for(target)
            if isinstance(solved, list):
                raise ValueError(
                    f"{ast.unparse(node)} has {len(solved)} roots; show it with Equation(...) "
                    "for each, or the general form")
            return solved
    raise SyntaxError(
        f"#= {text}: a formula is shown as formulas.NAME, formulas.NAME(symbol=expression, ...) "
        "or formulas.NAME.solved_for('x')")


def display_form(sides: Sides, namespace: dict[str, Any] | None = None) -> tuple[Formula, dict[str, str]] | None:
    """``(formula, symbols)`` for a ``#=`` line that shows a formula
    (``#= formulas.NAME``, ``#= formulas.NAME(Re_D=Re_D_air, ...)``,
    ``#= formulas.NAME.solved_for("x")``), else ``None``

    `symbols` are as :class:`~kilojoule.display.Equation` takes them: an
    argument's expression as text, a number as itself, an option's
    choice.

    :param namespace: the notebook's, to know its name for the package
        (Default value = None: ``kj`` and ``kilojoule``)
    :raises LookupError: for a name the library hasn't
    :raises SyntaxError: for a form it doesn't read
    """
    if len(sides) != 1:
        return None
    text = textwrap.dedent(sides[0]).strip()
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        return None
    if not _names_library(node, namespace):
        return None
    call = None
    if isinstance(node, ast.Call) and not _is_solved_for(node):
        call, node = node, node.func
    formula = _formula_of(node, text, namespace)
    if not getattr(formula, "_kj_formula", False):
        raise LookupError(f"#= {text}: {ast.unparse(node)} is a set of formulas; name one of them")
    symbols = {}
    if call is not None:
        if call.args or any(k.arg is None for k in call.keywords):
            raise TypeError(f"#= {text}: a formula's symbols are given by name (Re_D=Re_D_air)")
        for keyword in call.keywords:
            value = keyword.value
            if isinstance(value, ast.Constant) and isinstance(value.value, (str, int, float)) \
                    and not isinstance(value.value, bool):
                symbols[keyword.arg] = value.value
            else:
                symbols[keyword.arg] = ast.get_source_segment(text, value)
    from ..references import _sources

    _sources.record_formula(formula)  # a formula shown in a solution is cited too
    return formula, symbols
