"""Equations shown and never run: ``#=`` lines in a
``%%kilojoule`` cell, and :class:`kilojoule.display.Equation` anywhere

A governing equation, a rearrangement or an intermediate form is written
as Python after ``#=``, or in a string, with any expression on either
side of each ``=``::

    #= Qdot - Wdot = mdot*(h[2] - h[1] + (Vel[2]**2 - Vel[1]**2)/2)
    #= eta_th = Wdot_net/Qdot_in = 1 - Qdot_out/Qdot_in   #[show=sn]
    Equation("eta_th = Wdot_net/Qdot_in", show="sn")

The marker grammar (:func:`kilojoule._markers.split_equation`)
splits the text at its top-level ``=`` signs; each side is rendered by
the same :class:`~.render.Renderer` as a calculation. By default an
equation shows its symbolic form only (``display.equation_show``); with
``n`` (``#[show=sn]``) a line below has the known values substituted and
everything else left as a symbol, highlighted as an unknown.

A ``#=`` line can show more than Python can write:
display forms (:mod:`.forms`: ``cancel(x)``, ``d(T)/d(t)``,
``Sum(f, i)``, ...), raw LaTeX between ``$`` signs, and ``~=`` for ≈.

Python never runs a ``#=`` line, and showing one runs nothing that could
change anything: a value is read only from an expression whose calls only
calculate (:func:`~.unknowns.only_calculates`), a name nothing defines is
a symbol, and the cell's unknowns aren't touched.
"""

from __future__ import annotations

import ast
import builtins
import logging
import numbers
import re
import textwrap
from dataclasses import dataclass

import numpy as np
from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING

from . import labels, unknowns
from .. import _complex, styles
from .._tensors import _index, _matrix
from .._uncertainty import _digits
from .evaluate import Evaluator, Outcome
from .render import Renderer

if TYPE_CHECKING:
    from .._tensors._matrix import MixedArray
    from ..units import Quantity

logger = logging.getLogger(__name__)

#: the stages a ``#=`` line shows unless its marker says otherwise:
#: ``s`` (symbolic) and ``n`` (known values substituted)
LETTERS = "sn"


class NotEvaluated(Exception):
    """A value a ``#=`` line doesn't read, because the expression calls a
    function that might do more than calculate"""


class _Symbols(dict):
    """The local namespace a ``#=`` line's values are read with: a name
    nothing defines is a symbol (an unknown from an earlier line, or a
    new one that no list of unknowns hears about), and a name used only
    with an index gives a symbol for each element (``h[2]``)"""

    def __init__(self, namespace, indexed):
        super().__init__()
        self.namespace = namespace
        self.indexed = indexed

    def _defined(self, name):
        return name in self.namespace or hasattr(builtins, name)

    def __getitem__(self, name):
        if self._defined(name):
            raise KeyError(name)
        if name in self.indexed:
            return _SymbolFamily(self, name)
        return self.symbol(name)

    def symbol(self, name):
        entry = unknowns.registry(self.namespace).entries.get(name)
        if entry is not None:
            return entry.value
        return unknowns._symbol(name)

    def __contains__(self, name):
        return not self._defined(name)


class _SymbolFamily:
    """An undefined name used only with an index: ``h[2]`` is a symbol"""

    def __init__(self, symbols, name):
        self.symbols = symbols
        self.name = name

    def __getitem__(self, index):
        if isinstance(index, (slice, list)) or unknowns.contains_unknown(index):
            raise TypeError(f"{self.name} isn't defined")
        return self.symbols.symbol(unknowns.Indexed(self.name, index))


class EquationEvaluator(Evaluator):
    """Reads the values a ``#=`` line shows, and runs nothing else

    An expression with a call that might do more than calculate isn't
    evaluated (its value shows as ``??``), a name nothing defines is a
    symbol, and a table entry the table doesn't have is one too
    (``T[5]``).
    """

    def __init__(self, namespace: dict, nodes: list[ast.expr]) -> None:
        super().__init__(namespace)
        indexed = frozenset().union(*(unknowns._indexed_only(node) for node in nodes))
        self._symbols = _Symbols(namespace, indexed)
        self._alone = _names_alone(nodes)
        self.known = False
        """whether a value was read for a name or a table entry, so the
        substituted form differs from the symbolic one"""

    def _eval(self, code):
        return eval(code, self.namespace, self._symbols)

    def outcome(self, node: ast.expr) -> Outcome:
        if node in self._outcomes:
            return self._outcomes[node]
        if not unknowns.only_calculates(node, self.namespace):
            result = self._outcomes[node] = Outcome(error=NotEvaluated(ast.unparse(node)))
            return result
        result = super().outcome(node)
        if isinstance(result.error, (KeyError, IndexError)) and isinstance(node, ast.Subscript):
            result = self._outcomes[node] = self._missing_entry(node, result)
        elif result.ok and node in self._alone and _is_table(result.value):
            # a column's name alone (m, T, x): the equation's symbol
            result = self._outcomes[node] = Outcome(value=self._symbols.symbol(node.id))
        if result.ok and isinstance(node, (ast.Name, ast.Subscript, ast.Attribute)) and _is_value(result.value):
            self.known = True
        return result

    def _missing_entry(self, node, failed):
        """A symbol for a table entry the table doesn't have (``T[5]``)"""
        container = super().outcome(node.value)
        index = super().outcome(node.slice)
        if not (container.ok and index.ok):
            return failed
        cell = unknowns.table_cell(container.value, index.value, ast.unparse(node.value))
        if cell is None:
            return failed
        return Outcome(value=self._symbols.symbol(cell))


def _names_alone(nodes) -> set:
    """The names in `nodes` that stand alone: not a table being indexed
    (``h`` in ``h[2]``), an object whose attribute is read, or a function
    being called"""
    held = set()
    for node in nodes:
        for child in ast.walk(node):
            if isinstance(child, (ast.Subscript, ast.Attribute)):
                held.add(child.value)
            elif isinstance(child, ast.Call):
                held.add(child.func)
    return {
        child for node in nodes for child in ast.walk(node)
        if isinstance(child, ast.Name) and child not in held
    }


def _is_table(value) -> bool:
    """Whether `value` is a table or one of its columns (``states``,
    ``T``), which a name alone in an equation doesn't show"""
    from ..organization import Column, QuantityTable

    return isinstance(value, (Column, QuantityTable))


def _is_value(value) -> bool:
    """Whether `value` is a number or a quantity a ``#=`` line shows in
    place of its symbol (not a table, a module or an unknown)"""
    if unknowns.is_unknown(value) or isinstance(value, bool):
        return False
    return isinstance(value, numbers.Number) or hasattr(value, "magnitude")


def text_sides(text: str) -> tuple:
    """The sides of an equation given as text, as to
    :class:`kilojoule.display.Equation`

    The text is split as a ``#=`` line's is
    (:func:`~kilojoule._markers.split_equation`), and may run over
    several lines inside brackets. Its indentation is ignored.

    :raises SyntaxError: if a side is empty or isn't an expression, or a
        bracket is left open
    :raises ValueError: if the text has a comment (a marker's options
        are the call's arguments: ``box=True``, ``show="sn"``)
    """
    from .. import _markers

    if not isinstance(text, str):
        raise TypeError(f"an equation is given as a string, not {type(text).__name__}")
    code = textwrap.dedent(text).strip()
    try:
        sides, marker, _ = _markers.split_equation(code)
    except _markers._Unclosed:
        raise SyntaxError(f"a bracket is left open in the equation {code!r}") from None
    except SyntaxError as error:
        error.add_note(f"in the equation {code!r}")
        raise
    if marker is not None:
        raise ValueError(
            f"the equation {code!r} has a comment, #{marker}; give display options as "
            "arguments (Equation(..., show='sn', box=True, hide=True))"
        )
    return sides


def letters(show: str) -> str:
    """`show` (``s`` and ``n``, any order), checked, in stage order. A
    capital N (unit conversions as factors) and a u after the n (the
    values with their uncertainty) are read as the n they go with.

    :raises ValueError: for anything else, ``r`` included: an equation
        has no result
    """
    from .._markers import parse_show

    try:
        stages, details, _ = parse_show(show)
    except ValueError:
        stages, details = "r", ""
    if "r" in stages or "u" in details:
        raise ValueError(
            f"show={show!r}: an equation is shown with the letters s (symbolic) and n "
            "(known values substituted), e.g. 'sn'; it has no result (r)"
        )
    return stages


def parse_sides(sides: Sequence[str]) -> tuple:
    """``(nodes, lines, atoms)``: each side's expression, the source they
    are parsed from (each side on lines of its own), for the renderer's
    source text, and the LaTeX of each ``$…$`` atom by the name it's
    parsed as"""
    from .. import _markers

    nodes, lines, atoms = [], [], {}

    def atom(match):
        key = _markers.atom_name(len(atoms))  # numbered across the sides
        atoms[key] = match.group(1).strip()
        return f" {key} "

    for side in sides:
        code = _markers.ATOM_RE.sub(atom, side).strip()
        tree = ast.parse(code, mode="eval")
        ast.increment_lineno(tree, len(lines))
        nodes.append(tree.body)
        lines += code.split("\n")
    return nodes, lines, atoms


def is_atom(side: str) -> bool:
    """Whether a side is one ``$…$`` atom, raw LaTeX"""
    from .. import _markers

    match = _markers.ATOM_RE.fullmatch(side.strip())
    return match is not None


def stages_shown(show: str | None = None) -> str:
    """The stages a ``#=`` line shows: `show` (a marker's ``show=``
    letters) if given, else ``display.equation_show``, without the ``r``
    an equation hasn't got"""
    from .. import display

    letters = show or display.equation_stages
    return "".join(c for c in letters if c in LETTERS) or "s"


def render(sides: Sequence[str], namespace: dict[str, Any], transform: Callable | None = None,
           factors: bool = False) -> tuple:
    """Render an equation's sides

    :param sides: each side's code
    :param transform: called with each side's expression and the
        evaluator, returns the expression to render (with a loop's index
        values in its subscripts, say), or ``None`` to render them as
        written
    :param factors: show unit conversions in the substituted form as
        factors, each side in its own units
    :returns: ``(symbolic, numeric, known)``: the sides' symbolic forms
        (unknowns not highlighted: they're an equation's general
        symbols), their substituted forms (unknowns highlighted), and
        whether any value was substituted

    Display forms (:mod:`.forms`) are rendered; the
    substituted form leaves a canceled term out, or has the value it
    cancels to. A side that's a comparison (``… <= 0``) has no
    parentheses around it.
    """
    from . import conversions, forms

    nodes, lines, atoms = parse_sides(sides)
    evaluator = EquationEvaluator(namespace, nodes)
    if transform is not None:
        nodes = [transform(node, evaluator) for node in nodes]
        evaluator._alone = _names_alone(nodes)  # the new nodes
    renderer = Renderer(evaluator, lines, roles=False, forms=True)
    renderer.atoms = atoms

    def plan(substituted):
        # each side's conversions as factors, in its own units
        renderer.plan = conversions.plan(evaluator, namespace)
        for node in substituted:
            renderer.plan.add(node, renderer.plan.value_units(node))

    with _matrix.line(nodes, namespace):
        return _rendered(renderer, evaluator, nodes, plan, factors)


def _rendered(renderer, evaluator, nodes, plan, factors) -> tuple:
    from . import forms

    cancels = forms.has_cancel(nodes)
    if factors and not cancels:
        plan(nodes)
    rendered = [_side(renderer, node) for node in nodes]
    symbolic = [r.symbolic for r in rendered]
    if cancels:
        # the substituted form from the sides without their canceled terms
        stripped = [forms.without_cancels(node) for node in nodes]
        evaluator._alone = evaluator._alone | _names_alone(stripped)
        if factors:
            plan(stripped)
        rendered = [_side(renderer, node) for node in stripped]
    return symbolic, [r.numeric for r in rendered], evaluator.known


def _side(renderer, node):
    """One side of an equation, rendered: a comparison without the
    parentheses it has inside an expression"""
    if isinstance(node, ast.Compare):
        return renderer._render_compare(node)
    return renderer.render(node)


def rows(symbolic: list[str] | tuple[str, str], numeric: list[str], known: bool, stages: str,
         relations: tuple[str, ...] | None = None) -> list:
    """The rows an equation shows, each its sides with ``&=`` (or its
    relation, `relations`: ``=`` or ``~=``) after the first: the symbolic
    form for ``s``, and the substituted form for ``n`` unless it's the
    same (with ``s`` too, nothing substituted)"""
    from .. import _markers

    relations = list(relations or ())
    relations += ["="] * (len(symbolic) - 1 - len(relations))
    forms = []
    if "s" in stages:
        forms.append(symbolic)
    if "n" in stages and (known or not forms):
        squeezed = " = ".join(numeric).replace(" ", "")
        if not forms or squeezed != " = ".join(symbolic).replace(" ", ""):
            forms.append(numeric)

    def row(sides):
        text = sides[0]
        for i, (relation, side) in enumerate(zip(relations, sides[1:])):
            symbol = _markers.RELATIONS[relation]
            text += f" &{symbol} {side}" if i == 0 else f" {symbol} {side}"
        return text

    return [row(sides) for sides in forms]


def boxed_row(row: str) -> str:
    """`row` in a box, whole: from the alignment point, without its ``&``
    (KaTeX, which draws a notebook's math in VS Code, hasn't mathtools'
    ``\\Aboxed``)"""
    return _whole_row(row, lambda text: f"\\boxed{{ {text} }}")


def emphasized_row(row: str) -> str:
    """`row` in the ``emphasis`` style (:mod:`kilojoule.styles`), whole,
    as :func:`boxed_row` boxes it"""
    return _whole_row(row, lambda text: styles.apply("emphasis", text))


def _whole_row(row, wrap) -> str:
    """`row` with `wrap` around all of it from the alignment point, which
    is moved to the start; a check's mark or residual stays outside"""
    note = _CHECK_NOTE_RE.search(row)
    after = ""
    if note is not None:
        row, after = row[: note.start()], row[note.start() :]
    if "&" in row:
        return f"& {wrap(row.replace('&', '', 1).strip())}{after}"
    return f"{wrap(row.strip())}{after}"


# what follows a check row's values (check_row)
_CHECK_NOTE_RE = re.compile(r" \\q?quad (?:\\checkmark|\\left\( .* \\right\)|\\text\{\(.*\)\})$")


def with_symbolic(sides: list[str], symbolic: str) -> tuple:
    """An equation's symbolic `sides` with raw LaTeX `symbolic` (a
    ``#[tex.symbolic="…"]`` marker's) in place of every side after the
    first; the first is kept, as a calculation's target is, so the
    ``&=`` stays where the other rows have it"""
    return (sides[0], symbolic) if len(sides) > 1 else (symbolic,)


def decorate(rows_shown: list[str], tex: dict[str, str]) -> list:
    """`rows_shown` with a ``#[tex.before="…"]`` marker's LaTeX at the
    start of the first and a ``#[tex.after="…"]`` marker's at the end of
    the last, as written

    :param tex: raw LaTeX by key, ``before`` and ``after`` (others are
        ignored), or ``None``
    """
    shown = list(rows_shown)
    if tex and shown:
        if tex.get("before"):
            shown[0] = f"{tex['before']} {shown[0]}"
        if tex.get("after"):
            shown[-1] = f"{shown[-1]} {tex['after']}"
    return shown


def block(rows_shown: list[str], box: bool = False, tex: dict[str, str] | None = None, emph: bool = False) -> str:
    """The LaTeX block for an equation's rows; `box` boxes the last
    (:func:`boxed_row`), `emph` puts it in the ``emphasis`` style inside
    the box (:func:`emphasized_row`), and `tex`'s ``before`` and
    ``after`` go around them, outside the box (:func:`decorate`)"""
    from .. import display

    shown = list(rows_shown)
    if emph:
        shown[-1] = emphasized_row(shown[-1])
    if box:
        shown[-1] = boxed_row(shown[-1])
    shown = decorate(shown, tex)
    environment = display.math_latex_environment
    body = " \\\\\n  ".join(shown)
    return labels.numbered(
        f"{display.math_delim_begin}\\begin{{{environment}}}\n  {body}\n\\end{{{environment}}}{display.math_delim_end}\n")


# ------------------------------------------------- lhs == rhs statements
#
# A ``%%kilojoule`` statement ``lhs == rhs`` is an equation
# that's evaluated: valid Python, shown as an equation, and checked when
# every value is known (``100 kJ/kg = 100 kJ/kg ✓``, or the residual).
# With unknowns it's shown with them highlighted, an equation for the
# solver.


def is_comparison(node: ast.expr) -> bool:
    """Whether expression `node` is ``a == b``, or a chain ``a == b == c``"""
    return isinstance(node, ast.Compare) and all(isinstance(op, ast.Eq) for op in node.ops)


# A statement ``a <= b`` (``<``, ``>``, ``>=``, or a chain such as
# ``0 <= x <= 1``) is a limit, as ``a == b`` is an
# equation: shown, and checked when every value is known (✓, or the
# negated relation and by how much it fails). With unknowns it's shown
# with them highlighted, a limit for the optimizer.

LIMITS = {ast.Lt: "<", ast.LtE: "\\le", ast.Gt: ">", ast.GtE: "\\ge"}
# a limit that fails, as ``==``'s \\neq
_FAILED = {ast.Lt: "\\nless", ast.LtE: "\\nleq", ast.Gt: "\\ngtr", ast.GtE: "\\ngeq"}


def is_limit(node: ast.expr) -> bool:
    """Whether expression `node` is a limit: ``a <= b``, ``a > b``, or a
    chain of them, ``0 <= x <= 1``"""
    return isinstance(node, ast.Compare) and all(type(op) in LIMITS for op in node.ops)


def check_limit(a: Quantity | float, op: ast.cmpop, b: Quantity | float, size: float, tolerance: float) -> "Relation":
    """Whether limit ``a op b`` holds, elementwise for arrays. ``<=`` and
    ``>=`` allow `tolerance` times `size` (see :func:`scale`), so a limit
    met with equality isn't failed by rounding; ``<`` and ``>`` don't.
    The residual is by how much it fails."""
    strict = isinstance(op, (ast.Lt, ast.Gt))
    below = isinstance(op, (ast.Lt, ast.LtE))  # a must be below b
    if not (_is_value(a) or isinstance(a, np.ndarray)) or not (_is_value(b) or isinstance(b, np.ndarray)):
        try:
            return Relation(bool(np.all(a < b if below and strict else a <= b if below
                                        else a > b if strict else a >= b)))
        except Exception:
            return Relation(False)
    try:
        residual = (a - b) if below else (b - a)  # how far a is past b
        excess = _magnitude(residual, None)
    except Exception:
        return Relation(False, note="the sides have different dimensions")
    if _complex.is_complex(excess):
        return Relation(False, note="complex numbers have no order")
    allowed = 0 if strict or size is None else tolerance * size
    holds = bool(np.all(excess < 0)) if strict else bool(np.all(excess <= allowed))
    if holds:
        return Relation(True)
    if strict and np.size(excess) == 1 and float(excess) == 0:
        return Relation(False, note="the sides are equal")
    return Relation(False, residual=residual if np.size(excess) == 1 else None)


def as_held(row: str) -> str:
    """A check row's values with each failed relation (``\\neq``,
    ``\\nleq``, ...) as the one that was checked, to compare with the
    substituted row"""
    row = row.replace("\\neq", "=")
    for op, failed in _FAILED.items():
        row = row.replace(failed, LIMITS[op])
    return row


def _unsigned(value):
    """`value`, a zero without its sign: ``-0.0 K`` is shown as ``0.0 K``"""
    try:
        magnitude = getattr(value, "magnitude", value)
        if np.ndim(magnitude) == 0 and magnitude == 0:
            return abs(value)
    except Exception:
        pass
    return value


def limit_row(values: list[Quantity | float], ops: list[ast.cmpop], relations: list[Relation],
              value_text: Callable) -> str:
    """The row with each side's value and the limits between them, then
    ✓ if every one holds, else the first that doesn't negated, and by how
    much it fails

    :param value_text: formats a value as LaTeX
    """
    values, units = _common_units(values)
    texts = [value_text(_unsigned(v)).strip() for v in values]
    row = texts[0]
    for i, (op, relation, text) in enumerate(zip(ops, relations, texts[1:])):
        symbol = LIMITS[type(op)] if relation.holds else _FAILED[type(op)]
        row += f" &{symbol} {text}" if i == 0 else f" {symbol} {text}"
    failed = next((r for r in relations if not r.holds), None)
    if failed is None:
        return row + " \\quad \\checkmark"
    if failed.note is not None:
        return row + f" \\qquad \\text{{({failed.note})}}"
    if failed.residual is None:
        return row
    residual = _in_units(failed.residual, units)
    return row + f" \\qquad \\left( \\text{{fails by }} {value_text(abs(residual)).strip()} \\right)"


@dataclass(frozen=True)
class Relation:
    """How two sides of a checked equation compare

    :ivar holds: whether they agree, to the tolerance
    :ivar residual: the first side less the second, if they're numbers
    :ivar relative: the residual as a fraction of the larger side, or of
        the largest term where the sides are no larger than the residual
        (``... == 0``), if that isn't zero
    :ivar note: why they can't be compared as numbers (different
        dimensions), or ``None``
    """

    holds: bool
    residual: object = None
    relative: float | None = None
    note: str | None = None


def _terms(node) -> list:
    """The terms added and subtracted at the top of expression `node`
    (``a - b + c``: ``a``, ``b`` and ``c``)"""
    match node:
        case ast.BinOp(op=ast.Add() | ast.Sub()):
            return _terms(node.left) + _terms(node.right)
        case ast.UnaryOp(op=ast.USub() | ast.UAdd()):
            return _terms(node.operand)
    return [node]


def _magnitude(value, units):
    """`value`'s magnitude in `units` (``None``: as it is), as an array of
    floats, or of complex numbers; raises if it can't be converted"""
    if units is not None:
        value = value.to(units)
    return _complex.settled(getattr(value, "magnitude", value), part=0)


def scale(evaluator: Evaluator, sides: list[ast.expr],
          values: list[Quantity | MixedArray | np.ndarray | float]) -> float | dict[int, float] | np.ndarray:
    """The size the sides of a checked equation are compared at: the
    largest term on any side, in the first side's units (each element's,
    for arrays), so ``Qdot - Wdot - mdot*(h[2] - h[1]) == 0`` is checked
    against the energies, not the zero"""
    units = getattr(values[0], "units", None)
    first = next((found for side in sides
                  if isinstance(found := evaluator.outcome(side).value, _index.Indexed)), None)
    if first is not None:
        evaluator = _InOrder(evaluator, first)
    if any(isinstance(value, _matrix.MixedArray) for value in values):
        return _element_sizes(evaluator, sides, values)
    sizes = []
    for side, value in zip(sides, values):
        candidates = [value]
        for term in (part for term in _terms(side) for part in (term, _whole(term)) if part is not None):
            outcome = evaluator.outcome(term)
            if outcome.ok:
                candidates.append(outcome.value)
            size = _solved_size(evaluator, term)
            if size is None:
                size = _product_size(evaluator, term)
            if size is not None:
                candidates.append(size)
        for candidate in candidates:
            try:
                sizes.append(np.abs(_magnitude(candidate, units)))
            except Exception:
                continue
    if not sizes:
        return None
    try:
        return np.maximum.reduce(np.broadcast_arrays(*sizes))
    except ValueError:
        return None


def _whole(term):
    """The complex number that `term` is the real or imaginary part of,
    ``z`` for ``z.real`` or ``np.imag(z)``: the part is as exact as the
    whole is; else ``None``"""
    match term:
        case ast.Attribute(value=whole, attr="real" | "imag"):
            return whole
        case ast.Call(func=ast.Attribute(value=ast.Name(id="np" | "numpy"), attr="real" | "imag"), args=[whole], keywords=[]):
            return whole
    return None


class _InOrder:
    """Gives the values of terms in index notation as arrays with their
    dimensions in the order of `first`'s, for :func:`scale`"""

    def __init__(self, evaluator, first):
        self.evaluator, self.first = evaluator, first
        self.namespace = evaluator.namespace

    def aligned(self, value):
        try:
            return _index.aligned([self.first, value])[1]
        except ValueError:
            return None

    def outcome(self, node):
        found = self.evaluator.outcome(node)
        return Outcome(value=self.aligned(found.value)) if isinstance(found.value, _index.Indexed) else found


def _indexed_size(evaluator, term):
    """The size of a term in index notation, ``sigma[i, j]*n[j]``: that of
    ``|sigma[i, j]|*|n[j]|``, as for :func:`_product_size`"""
    match term:
        case ast.BinOp(left=left, op=ast.Mult(), right=right):
            return _indexed_size(evaluator, left)*_indexed_size(evaluator, right)
        case ast.BinOp(left=left, op=ast.Div(), right=right):
            return _indexed_size(evaluator, left)/_indexed_size(evaluator, right)
    return abs(evaluator.outcome(term).value)


def _element_sizes(evaluator, sides, values):
    """:func:`scale` for vectors or matrices whose elements have their own
    units: the size of each element, by its index"""
    candidates = list(values)
    for side in sides:
        for term in _terms(side):
            candidates += [v for v in (evaluator.outcome(term).value, _product_size(evaluator, term)) if v is not None]
    shaped = next(value for value in values if isinstance(value, _matrix.MixedArray))
    sizes = {}
    for index, item in _matrix.elements(shaped):
        found = []
        for candidate in candidates:
            if _matrix.shape(candidate) != shaped.shape:
                continue
            element = candidate.items[index] if isinstance(candidate, _matrix.MixedArray) else candidate[index]
            try:
                found.append(float(np.abs(_magnitude(element, getattr(item, "units", None)))))
            except Exception:
                continue
        sizes[index] = max(found, default=0.0)
    return sizes


def _product_size(evaluator, term):
    """For a matrix product, ``K @ d``, the size of its terms: ``|K| @
    |d|``, so an element whose terms cancel to rounding is 0; else
    ``None``"""
    if isinstance(evaluator, _InOrder):
        try:
            return evaluator.aligned(_indexed_size(evaluator.evaluator, term))
        except Exception:
            return None
    match term:
        case ast.BinOp(left=left, op=ast.MatMult(), right=right):
            sizes = [_product_size(evaluator, side) for side in (left, right)]
        case _:
            return None
    try:
        left, right = (_absolute(evaluator.outcome(side).value) if size is None else size
                       for side, size in zip((left, right), sizes))
        return left @ right
    except Exception:
        return None


def _absolute(value):
    if isinstance(value, _matrix.MixedArray):
        items = value.items.copy()
        for index in np.ndindex(*items.shape):
            items[index] = abs(items[index])
        return _matrix.MixedArray(items)
    return abs(value)


def _compare_elements(a, b, sizes, tolerance) -> "Relation":
    """:func:`compare` for vectors or matrices whose elements have their
    own units"""
    if _matrix.shape(a) != _matrix.shape(b):
        if _matrix.shape(a) and _matrix.shape(b):
            return Relation(False, note="the sides have different sizes")
    shaped = a if isinstance(a, _matrix.MixedArray) else b
    holds = True
    for index, _ in _matrix.elements(shaped):
        x, y = (v.items[index] if isinstance(v, _matrix.MixedArray) else v[index] if _matrix.is_array(v) else v
                for v in (a, b))
        relation = compare(x, y, (sizes or {}).get(index), tolerance)
        if relation.note is not None:
            return relation
        holds = holds and relation.holds
    return Relation(holds)


def _solved_size(evaluator, term):
    """For a term that is a solved function at a point, ``T(t_1)`` or
    ``kj.at(kj.d(T)/kj.d(x), x=L)``, the size its solution has there
    (:meth:`~.calculus.SolvedFunction.size_at`); else ``None``"""
    from . import calculus

    if not isinstance(term, ast.Call):
        return None
    match term.func:
        case ast.Name():
            function, args, keywords = term.func, term.args, term.keywords
        case ast.Attribute(attr="at") if term.args:
            function, args, keywords = term.args[0], term.args[1:], term.keywords
        case _:
            return None
    outcome = evaluator.outcome(function)
    if not (outcome.ok and isinstance(outcome.value, calculus.SolvedFunction)):
        return None
    try:
        points = [evaluator.outcome(a) for a in args]
        named = {kw.arg: evaluator.outcome(kw.value) for kw in keywords if kw.arg is not None}
        if not all(o.ok for o in [*points, *named.values()]):
            return None
        return outcome.value.size_at(*(o.value for o in points), **{k: o.value for k, o in named.items()})
    except Exception:
        return None


def compare(a: Quantity | float | MixedArray, b: Quantity | float | MixedArray | np.ndarray,
            size: float | dict[int, float] | np.ndarray, tolerance: float) -> Relation:
    """Whether `a` and `b` agree: their difference is no more than
    `tolerance` times `size` (see :func:`scale`), elementwise for arrays"""
    if isinstance(a, _matrix.MixedArray) or isinstance(b, _matrix.MixedArray):
        return _compare_elements(a, b, size, tolerance)
    if not (_is_value(a) or isinstance(a, np.ndarray)) or not (_is_value(b) or isinstance(b, np.ndarray)):
        try:
            return Relation(bool(np.all(a == b)))
        except Exception:
            return Relation(False)
    try:
        residual = a - b  # in the first side's units, as the size is
        difference = _magnitude(residual, None)
    except Exception:
        return Relation(False, note="the sides have different dimensions")
    if size is None:
        return Relation(bool(np.all(difference == 0)), residual)
    holds = bool(np.all(np.abs(difference) <= tolerance * size))
    # the residual as a fraction of the larger side, or of the largest
    # term where the sides are no larger than it (a balance, ... == 0)
    first = _magnitude(a, None)
    first, second = np.abs(first), first if _complex.is_complex(first) else np.abs(first)
    larger = np.maximum(first, np.abs(second - difference)) if np.shape(first) == np.shape(difference) else first
    base = np.where(larger > np.abs(difference), larger, size)
    with np.errstate(divide="ignore", invalid="ignore"):
        fractions = np.where(base > 0, np.abs(difference) / np.where(base > 0, base, 1), 0)
    relative = float(np.max(fractions)) if np.any(base > 0) else None
    return Relation(holds, residual, relative)


def _zeros(values, relations):
    """`values` to show, with a side that agrees with an exact zero shown as
    0: ``kj.at(kj.d(T)/kj.d(x), x=x_max) == 0`` is ``0 K/m = 0``, not
    float noise such as ``3.6e-15 K/m = 0``"""
    shown = list(values)
    for i, relation in enumerate(relations):
        if not relation.holds:
            continue
        for j, other in ((i, i + 1), (i + 1, i)):
            if _zero_of(values[other], values[j]):
                shown[j] = type(values[j])(0, values[j].units) if hasattr(values[j], "units") else 0
    return shown


def _zero_of(zero, value) -> bool:
    """Whether `zero` is exactly 0 and `value`, whatever is left over in it,
    can be shown as 0 too: `zero` is bare, or in `value`'s units, or both are
    in units with no offset (0 K/m is 0 K/mm; 0 °C isn't 0 K)"""
    try:
        if np.ndim(getattr(zero, "magnitude", zero)) or np.ndim(getattr(value, "magnitude", value)):
            return False
        if getattr(zero, "magnitude", zero) != 0:
            return False
    except Exception:
        return False
    if not hasattr(zero, "units"):
        return True
    if not hasattr(value, "units"):
        return False
    if zero.units == value.units:
        return True
    try:
        return zero._ok_for_muldiv() and value._ok_for_muldiv() and zero.dimensionality == value.dimensionality
    except Exception:
        return False


def _common_units(values):
    """`values` to show, all in one set of units where they have the same
    dimensions but not the same units, and those units: the simplest of
    theirs, with the fewest unit factors, the later side's on a tie. So
    ``1.93 W/(m·mm) = 1928.6 W/m²`` is shown as ``1928.6 W/m² = 1928.6
    W/m²``. Values that can't all be converted are shown as they are,
    with units None."""
    if len(values) < 2 or not all(hasattr(v, "units") and hasattr(v, "to") for v in values):
        return list(values), None
    try:
        if len({str(v.units) for v in values}) < 2:
            return list(values), None
        if any(v.dimensionality != values[0].dimensionality for v in values[1:]):
            return list(values), None
        best = min(range(len(values)), key=lambda i: (len(values[i]._units), -i))
        units = values[best].units
        return [v if v.units == units else v.to(units) for v in values], units
    except Exception:
        return list(values), None


def _in_units(value, units):
    """`value` in `units`, if it converts; otherwise as it is"""
    if units is None or not hasattr(value, "to"):
        return value
    try:
        return value.to(units)
    except Exception:
        return value


def fit_row(values: list[Quantity | np.ndarray | float], value_text: Callable) -> str:
    """The row with each side's value for an equation its unknowns were
    fitted to (``#[fit]``), which holds as nearly as it can, and how far
    apart the sides are: for arrays, the root of the mean of the square of
    their differences, on a row after it

    :param value_text: formats a value as LaTeX
    """
    values, units = _common_units(values)
    texts = [value_text(_unsigned(v)).strip() for v in values]
    row = f"{texts[0]} &\\approx " + " \\approx ".join(texts[1:])
    try:
        residual = values[0] - values[1]
        apart = np.asarray(_magnitude(residual, None), dtype=float)
    except Exception:
        return row
    if apart.size > 1:
        # on a row of its own: two arrays side by side leave no room beside them
        root = float(np.sqrt(np.mean(np.square(apart))))
        root = type(residual)(root, residual.units) if hasattr(residual, "units") else root
        return row + (f" \\\\\n  &\\qquad \\left( \\text{{apart by }} {value_text(root).strip()} "
                      "\\text{, root mean square} \\right)")
    return row + f" \\qquad \\left( \\text{{apart by }} {value_text(abs(_in_units(residual, units))).strip()} \\right)"


def check_row(values: list[Quantity | MixedArray | np.ndarray | float], relations: list[Relation],
              value_text: Callable) -> str:
    """The row with each side's value, then ✓ if every pair agrees, else
    the residual of the first pair that doesn't. Sides with the same
    dimensions are shown in the same units (`_common_units`).

    :param value_text: formats a value as LaTeX
    """
    values, units = _common_units(values)
    texts = [value_text(_unsigned(v)).strip() for v in _zeros(values, relations)]
    row = texts[0]
    for i, (relation, text) in enumerate(zip(relations, texts[1:])):
        symbol = "=" if relation.holds else "\\neq"
        row += f" &{symbol} {text}" if i == 0 else f" {symbol} {text}"
    failed = next((r for r in relations if not r.holds), None)
    if failed is None:
        return row + " \\quad \\checkmark"
    if failed.note is not None:
        return row + f" \\qquad \\text{{({failed.note})}}"
    if failed.residual is None:
        return row
    note = f"\\text{{residual }} {value_text(_in_units(failed.residual, units)).strip()}"
    if failed.relative is not None and np.isfinite(failed.relative):
        note += f",\\ {_digits.as_text(failed.relative * 100, 2)}\\,\\%"
    return row + f" \\qquad \\left( {note} \\right)"
