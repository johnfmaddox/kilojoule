"""The solver: equations with unknowns, solved

A ``%%kilojoule`` cell's equations are its ``lhs == rhs`` statements and
its assignments whose right side uses an unknown (``h = c_p*(T_2 -
T_1)`` with ``T_2`` undefined). Assigning a value to a name that's an
unknown from an earlier line keeps both lines: ``h = 100*kJ/kg``
after the line above gives ``T_2``. Each is a :class:`Relation`, kept in
the namespace's registry (:class:`~kilojoule._showcalc.unknowns.Registry`)
with the cell it came from.

After each statement, :func:`solve` looks for equations it can solve.
The relations and their unknowns are matched (each relation to an
unknown it determines) and split into the smallest blocks that can be
solved in order, as EES and Modelica tools do (a Dulmage–Mendelsohn
decomposition, then strongly connected components). A block is solved
symbolically (``sympy.solve``, with a time limit) or numerically (the
notebook's own expressions evaluated with trial values, so a property
call such as ``water.h(T=T[2], x=0)`` works), as ``solver.method`` says.
Relations left over in a part with more equations than unknowns are checked
against the solution: a conflict solves nothing there.

Solved values go into the namespace or their table as ordinary values, so
plain cells, plots and ``Summary()`` see them. The registry keeps where each
came from (:class:`Solved`: the relations, and so the cells), and running
one of those cells again clears it first, so the cell shows it as an unknown
again and solves again. A cell is recognized by the ID the editor sends (VS
Code, JupyterLab), or on CoCalc, which sends none, by its statements' text.

An unknown function, ``T = Unknown("degC", of=t)``,
is solved from its differential equation and its conditions, the
equations that call it at a point (``T(t_0) == T_0``): in the matching,
a function whose equation is of order n is n unknowns, which its
conditions determine, with the unknowns its equation has. It's solved
symbolically with ``sympy.dsolve`` and the conditions, or numerically
by shooting: integrated from a condition's point, with the values there
found so that the conditions hold. A solved function is a
:class:`~kilojoule._showcalc.calculus.SolvedFunction`, a function of its
variable.

A function of two or three variables, ``T(t, x)``, is solved from a
partial differential equation: exactly where it has such a solution here
(:mod:`.exact`, :mod:`.exact_field`, :mod:`.exact_field_time`), and
numerically otherwise (:mod:`.pde`, :mod:`.field`, :mod:`.field_time`). Its
conditions give it for every value of one variable, at a value of the
other (``T(t=t_0, x=x) == T_i``).

Nothing here runs unless the solver is on: ``solver.enabled``, or
``%%kilojoule --solve``.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import logging
import math
import threading
import warnings
from dataclasses import dataclass, field, replace
from collections.abc import Callable, Iterator, Sequence
from typing import Any, TYPE_CHECKING

from .. import _complex
from .._tensors import _index, _matrix
from .._uncertainty import _core as _uncertainty, _digits, _symbolic as _expressions
from ..references import _sources
from . import calculus as _calculus
from . import exact as _exact
from . import exact_field as _exact_field
from . import exact_field_time as _exact_field_time
from . import field as _field
from . import field_time as _field_time
from . import pde as _pde
from . import search as _search
from . import unknowns as _unknowns

if TYPE_CHECKING:
    import sympy
    import types
    from .._tensors._matrix import MixedArray
    from ..organization._columns import Column, SpeciesKey
    from ..organization._processes import DifferenceColumn, FlowColumn, ProcessColumn
    from ..units import Quantity
    from .unknowns import Cell, Indexed, Registry

logger = logging.getLogger(__name__)

#: how long a symbolic solution may take, in seconds, before the block
#: is solved numerically (or, with ``"symbolic"``, left unsolved): the
#: ``solver.time_limit`` setting
time_limit = 5.0

#: how long the symbolic steps of a differential equation's solution may
#: take, in seconds, before the report leaves them out: the
#: ``solver.steps_time_limit`` setting. The equation is solved by then, so
#: there are steps to wait for, unlike an attempt at a solution there may
#: be none of. It's well under the 60 s a cell may take when a student's
#: notebook is checked.
steps_time_limit = 30.0

#: how a block was solved, for the reports
HOW = {"symbolic": "symbolically", "numeric": "numerically", "linear": "as a linear system"}


# ---------------------------------------------------------------- cells


@dataclass(frozen=True, eq=False)
class CellRef:
    """A run of a ``%%kilojoule`` cell, for telling relations' cells apart"""

    key: str | None = None
    """the cell's ID, if the editor sends one"""
    count: int | None = None
    """its execution count (``In [12]``), if it has one"""
    statements: frozenset = frozenset()
    """its statements, unparsed: how a cell is recognized without an ID"""
    noun: str = "line"
    """what its relations' numbers count: ``"equation"`` for a plain call
    (``kj.solve(...)``), whose equations are its arguments"""

    def same(self, other: "CellRef", statement: str | None = None) -> bool:
        """Whether `other`, the cell a relation came from, is a run of
        this cell. Without IDs, it is if this cell holds the relation's
        `statement`."""
        if other is None:
            return False
        if other is self:
            return True
        if self.key is not None and other.key is not None:
            return self.key == other.key
        return statement is not None and statement in self.statements

    def reruns(self, other: "CellRef") -> bool:
        """Whether this is a run of the cell `other` was: the same ID, or
        without IDs, a statement in common"""
        if other is None:
            return False
        if self.key is not None and other.key is not None:
            return self.key == other.key
        return not self.statements.isdisjoint(other.statements)

    def text(self) -> str:
        if self.noun == "equation":
            return "an earlier call" + (f" in cell [{self.count}]" if self.count is not None else "")
        return f"cell [{self.count}]" if self.count is not None else "another cell"


def current_cell(tree: ast.Module | None) -> CellRef:
    """The :class:`CellRef` of the cell running now, whose parsed code
    is `tree`"""
    key = count = None
    try:
        from IPython import get_ipython

        shell = get_ipython()
    except Exception:
        shell = None
    if shell is not None:
        result = getattr(getattr(shell, "displayhook", None), "exec_result", None)
        key = getattr(getattr(result, "info", None), "cell_id", None) or None
        # the running cell's In [n]: the shell's count is the next cell's
        # by now (IPython 9)
        count = getattr(result, "execution_count", None)
        if count is None:
            count = getattr(shell, "execution_count", None)
    statements = frozenset(ast.unparse(node) for node in getattr(tree, "body", ()))
    return CellRef(key, count, statements)


# ---------------------------------------------------------------- relations


@dataclass(eq=False)
class Relation:
    """An equation the solver can use: ``lhs == rhs``

    An assignment's left side is its target, as an expression.
    """

    lhs: ast.expr | None
    rhs: ast.expr | None
    variables: tuple
    """the registry names of the unknowns it had when entered"""
    symbols: dict
    """name -> ``(symbol, units)`` of each of them then"""
    residual: object = None
    """``lhs - rhs`` in base SI units, a sympy expression in the
    variables' symbols, or ``None`` if a side couldn't be worked out with
    symbols (a property lookup)"""
    bindings: dict = field(default_factory=dict)
    """the names the sides read that had values then, and the values"""
    line: int | None = None
    statement: str = ""
    """the statement, unparsed"""
    source: str = ""
    """the equation, as written"""
    target: object = None
    """an assignment's target, a registry name"""
    given: object = None
    """a value an assignment gave a name that was an unknown: the
    relation is a known value, kept for the report and the cell's
    re-run"""
    label: int | None = None
    """its ``eq:`` label's number, if it has one"""
    cell: CellRef | None = None
    problem: str | None = None
    """why it can't be used (its sides' units differ), if it can't"""
    method: str | None = None
    """its line's ``#[solve=…]`` marker: how the equations solved with it
    are solved, rather than the cell's method"""
    fit: bool = False
    """its line's ``#[fit]`` marker: it holds as nearly as it can, with the
    others marked, and not exactly: a measurement, of more than there are
    unknowns to find from them"""
    condition: str | None = None
    """its line's ``#[condition="..."]`` marker: what it says as a condition
    of a differential equation, in place of the words the steps have for it"""
    details: str | None = None
    """the stages its line, or its cell, asks to show in detail (the
    capitals of ``#[show=Snr]``, as lowercase letters); ``None`` if
    neither says, and the ``display.show`` setting does"""
    op: str | None = None
    """for a limit, ``lhs op rhs``: ``"<"``,
    ``"<="``, ``">"`` or ``">="``; ``None`` for an equation"""
    vectors: dict = field(default_factory=dict)
    """name -> its unknown vectors as they were then:
    arrays with a symbol for each unknown element"""
    residuals: list | None = None
    """for sides that are arrays, ``(index, residual)`` of each element"""
    element_changes: dict | None = None
    """for sides that are arrays, index -> how that element's residual
    changes with each cause of the uncertainty of the values in it, as
    `changes` has them for the whole"""
    stands: bool = False
    """whether it says what a vector of unknown functions is made of,
    ``X = kj.vector([x_1, x_2])``: not an equation of the functions, but
    what gives the vector once they're solved"""
    standing: dict = field(default_factory=dict)
    """name -> the relation (`stands`) that says what it's made of, for
    each vector of unknown functions the sides read"""
    changes: object = None
    """how `residual` changes with each cause of the uncertainty of the
    values in it, ``{cause: expression}`` (:mod:`kilojoule._uncertainty._symbolic`)"""
    parent: object = None
    """for one element's equation of a matrix equation, the relation it's
    an element of; or of an equation of a vector's elements, itself"""
    index: object = None
    """which element of the sides it is, or ``None`` for the whole"""
    closed: object = False
    """whether it's out of use: ``True`` once the optimizer has
    written what it gave, or an unknown it gave a value is declared
    again; or the cell (a :class:`CellRef`) that has started all its
    unknowns over. The solver and the optimizer leave it out, and its
    line stays as it's shown."""
    _code: tuple = None

    @property
    def whole(self) -> "Relation":
        """The relation as it was written: a matrix equation, for one of
        its elements"""
        return self.parent if self.parent is not None else self

    def reference(self, cell: CellRef | None = None) -> str:
        """How the report names it: ``(3)`` for a labeled one, else
        ``line 7``, with its cell when that isn't `cell`"""
        if self.label is not None:
            return f"({self.label})"
        if self.line is None:
            return f"`{self.source}`"  # kept by Equation(..., solve=True)
        text = f"{self.cell.noun if self.cell is not None else 'line'} {self.line}"
        if cell is not None and self.cell is not None and _elsewhere(self, cell):
            text += f" of {self.cell.text()}"
        return text

    def codes(self) -> tuple[types.CodeType, types.CodeType]:
        if self._code is None:
            self._code = tuple(
                None if side is None else compile(ast.Expression(side), "<solver>", "eval")
                for side in (self.lhs, self.rhs))
        return self._code


def _elsewhere(rel, cell) -> bool:
    """Whether relation `rel` isn't of `cell`, the cell or call reporting:
    two plain calls in a cell are apart"""
    if rel.cell.noun == "equation" or cell.noun == "equation":
        return rel.cell is not cell
    return not cell.same(rel.cell, rel.statement)


def _load(node):
    """`node`, an assignment target, as an expression that reads it"""
    node = ast.parse(ast.unparse(node), mode="eval").body
    return node


def relation(lhs: ast.expr, rhs: str | ast.expr, variables: list[str | Cell | Indexed], namespace: dict[str, Any],
             registry: Registry, line: int, statement: str,
             values: tuple[Quantity | MixedArray | sympy.Basic | float, Any] | None = None,
             target: str | Cell | Indexed | None = None, op: str | None = None, stands: bool = False) -> Relation:
    """A :class:`Relation` ``lhs == rhs``, with the unknowns `variables`

    :param lhs: the left side, an expression (an assignment's target)
    :param rhs: the right side, an expression, or its code as text
    :param values: the sides worked out with the unknowns as symbols, if
        they could be: ``(lhs, rhs)``
    :param op: for a limit, ``lhs op rhs``, its operator (``"<="``)
    :param stands: whether it says what `target`, a vector of unknown
        functions, is made of (:attr:`Relation.stands`)
    """
    if isinstance(rhs, str):
        rhs = ast.parse(rhs, mode="eval").body
    lhs = _load(lhs) if lhs is not None else None
    symbols, vectors, standing = {}, {}, {}
    for name in variables:
        entry = registry.entries.get(name)
        if entry is None:
            continue
        if _unknowns._is_vector_entry(entry):
            vectors[name] = entry.value
            if entry.stands and not (stands and name == target):
                made_of = next((rel for rel in reversed(registry.relations) if rel.stands and rel.target == name), None)
                if made_of is not None:
                    standing[name] = made_of
            continue
        magnitude = _unknowns._magnitude(entry.value)
        symbols[name] = (magnitude, getattr(entry.value, "units", None))
    read = {
        node.id for side in (lhs, rhs) if side is not None for node in ast.walk(side)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    bindings = {name: namespace[name] for name in read if name in namespace}
    found = Relation(lhs, rhs, tuple(variables), symbols, bindings=bindings, line=line, statement=statement,
                     source=f"{ast.unparse(lhs)} {op or '=='} {ast.unparse(rhs)}" if lhs is not None
                     else ast.unparse(rhs), target=target, op=op, vectors=vectors, stands=stands,
                     standing=standing)
    if stands:
        return found
    if values is not None and any(_matrix.is_array(side) for side in values):
        found.residuals, found.element_changes, found.problem = _element_residuals(*values)
    elif values is not None:
        try:
            found.residual = _difference(*values)
        except Exception as error:
            if _is_dimension_error(error):
                found.problem = f"its sides' units don't match ({error})"
            found.residual = None
        if found.residual is not None:
            with _expressions.guarded("an equation"):
                found.changes = _residual_changes(*values)
    if vectors and found.residual is None and found.residuals is None and found.problem is None:
        # matrices that can't be multiplied, or a function's error: say so now
        try:
            _trial_sides(found, namespace)
        except ValueError as error:
            found.problem = f"it can't be worked out ({error})"
        except Exception as error:
            logger.debug("%s isn't worked out with trial values: %s", found.source, error)
    if found.problem is None and found.residual is None and found.residuals is None:
        _check_derivatives(found, namespace, registry)
    return found


def _check_derivatives(rel, namespace, registry):
    """Raise :class:`~.calculus.NotAFunctionError` for `rel`, whose sides
    weren't worked out with symbols, if it has the derivative of an unknown
    that isn't a function, ``kj.d(x)/kj.d(t)`` with ``x = Unknown("K")``:
    worked out with a number tried for ``x``, the derivative would be 0,
    and the equation solved as if it weren't there. Working the sides out
    with symbols raises it where the derivative is taken."""
    for side in (rel.lhs, rel.rhs):
        for node in ast.walk(side) if side is not None else ():
            if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)):
                continue
            variable = _calculus._differential_of(node.right, namespace)
            if variable is None or not _calculus.is_variable(namespace.get(variable)):
                continue  # one in a name that isn't a variable has an error of its own, which says so
            symbol = _unknowns._magnitude(namespace.get(variable))
            for call in ast.walk(node.left):
                if not (isinstance(call, ast.Call) and _calculus._is_d(call.func, namespace) and call.args):
                    continue
                names = [n.id for n in ast.walk(call.args[0]) if isinstance(n, ast.Name)]
                unknown = [n for n in names if n in rel.variables and n in registry.entries]
                if not unknown or any(_changes_with(n, symbol, rel, namespace, registry) for n in names):
                    continue
                entry = registry.entries[unknown[0]]
                raise _calculus.NotAFunctionError(_calculus.not_a_function(
                    unknown[0], variable, vector=_unknowns._is_vector_entry(entry)))


def _changes_with(name, symbol, rel, namespace, registry) -> bool:
    """Whether what `name` holds in `rel` can change with the variable
    whose symbol is `symbol`: the variable, an unknown function, a vector
    of them, a solved function, or a known expression of the variable"""
    entry = registry.entries.get(name)
    if entry is not None:
        return _calculus.is_function(entry.value) or _unknowns.holds_functions(entry.value)
    value = rel.bindings.get(name, namespace.get(name))
    if isinstance(value, _calculus.SolvedFunction):
        return True
    magnitude = _unknowns._magnitude(value)
    items = [m for _, item in _matrix.elements(magnitude) if (m := _unknowns._magnitude(item)) is not None] \
        if _unknowns._holds_objects(magnitude) else [magnitude]
    return any(symbol in getattr(item, "free_symbols", ()) for item in items)


def _element_residuals(lhs, rhs) -> tuple:
    """``(residuals, changes, problem)``: for each element of a matrix
    equation ``lhs == rhs``, its index and ``lhs - rhs``
    (:func:`_difference`), but for those with nothing unknown, which only
    have to hold; how each of those residuals changes with the causes of
    its values' uncertainty, by its index; or why the equation can't be
    used"""
    from .. import display

    shapes = [_matrix.shape(side) for side in (lhs, rhs)]
    if all(shapes) and shapes[0] != shapes[1]:
        texts = [" by ".join(str(n) for n in s) if len(s) > 1 else f"a vector of {s[0]}" for s in shapes]
        return None, None, f"its sides have different sizes ({texts[0]} and {texts[1]})"
    found, changes = [], {}
    for index, _ in _matrix.elements(lhs if shapes[0] else rhs):
        a, b = (side.items[index] if isinstance(side, _matrix.MixedArray) else side[index] if s else side
                for side, s in zip((lhs, rhs), shapes))
        where = "[" + ", ".join(str(i) for i in (index if isinstance(index, tuple) else (index,))) + "]"
        try:
            residual = _difference(a, b)
            if _unknowns.is_unknown(residual):
                found.append((index, residual))
                with _expressions.guarded("an equation"):
                    changes[index] = _residual_changes(a, b)
                continue
            if _is_zero(residual):
                continue  # the same on both sides: the derivative of x, in a vector of x and its derivative
            difference, size = _sized(a, b)
        except Exception as error:
            if _is_dimension_error(error):
                return None, None, f"its sides' units don't match in element {where} ({error})"
            return None, None, f"element {where} can't be worked out ({error})"
        if abs(difference) > max(display.check_tolerance*size, 1e-12):
            return None, None, (f"its element {where} has no unknown in it and doesn't hold: "
                                f"{_number_text(a)} isn't {_number_text(b)}")
    return found, changes, None


def _number_text(value) -> str:
    number = _complex.number(getattr(value, "magnitude", value), _complex.NOISE)
    text = _digits.as_text(number, 5)
    return f"{text} {value.units:~P}".strip() if hasattr(value, "units") else text


# --------------------------------------------------------- vectors' elements


class Element(_unknowns.Indexed):
    """An element of an unknown vector or matrix, ``d[1]``, as a variable
    of the solver's: the registry has the whole vector, ``d``"""


def _element(symbol) -> Element:
    return Element(symbol.kilojoule_base, symbol.kilojoule_index)


def _vector_elements(vectors) -> dict:
    """:class:`Element` -> ``(symbol, units)`` for each unknown element of
    `vectors`, name -> value"""
    found = {}
    for value in vectors.values():
        units = getattr(value, "units", None)
        for _, item in _matrix.elements(value if units is None else value.magnitude):
            magnitude = _unknowns._magnitude(item)
            for symbol in _unknowns._unknown_symbols(magnitude) if hasattr(magnitude, "free_symbols") else ():
                if hasattr(symbol, "kilojoule_base"):
                    found[_element(symbol)] = (symbol, units if units is not None else getattr(item, "units", None))
    return found


def expand(rel: Relation, namespace: dict[str, Any]) -> list:
    """`rel` as scalar equations: each element of a matrix equation, with
    the elements it has as its variables. One with no
    vector in it is as it is, unless its unknowns are fitted to it
    (``#[fit]``) and its sides are arrays of measurements: then it's an
    equation for each."""
    if rel.stands:
        return []
    if not rel.vectors and rel.residuals is None:
        indices = _trial_indices(rel, namespace) if rel.fit else [None]
        if indices == [None]:
            return [rel]
        return [replace(rel, residual=None, parent=rel, index=index) for index in indices]
    elements = _vector_elements(rel.vectors)
    if rel.residuals is not None:
        residuals = rel.residuals
    elif rel.residual is not None:
        residuals = [(None, rel.residual)]
    else:
        # not worked out with symbols: every element is in every equation
        residuals = [(index, None) for index in _trial_indices(rel, namespace)]
    scalars = {name: (symbol, units) for name, (symbol, units) in rel.symbols.items()}
    found = []
    for index, residual in residuals:
        if residual is None or rel.fit:
            # (a measurement at 0 has no slope in it, and is still fitted with the others for both)
            symbols = {**scalars, **elements}
        else:
            free = residual.free_symbols
            symbols = {name: (symbol, units) for name, (symbol, units) in {**scalars, **elements}.items()
                       if _is_in(symbol, residual, free)}
        changes = (rel.element_changes or {}).get(index) if rel.residuals is not None else rel.changes
        found.append(replace(rel, variables=tuple(symbols), symbols=symbols, residual=residual, residuals=None,
                             changes=changes, element_changes=None, parent=rel, index=index))
    return found


def _is_in(symbol, residual, free) -> bool:
    """Whether an element's equation, with `residual`, has unknown `symbol`
    in it: a symbol, or an unknown function applied to its variable"""
    if getattr(symbol, "is_Symbol", False):
        return symbol in free
    function = getattr(symbol, "func", None)
    return residual.has(function) if getattr(function, "kilojoule", None) is True else True


def _trial_sides(rel, namespace) -> list:
    """The sides of `rel` with 1 for each unknown: for their shape and
    units, so a value outside a range isn't reported"""
    trials = {name: _unknowns._with_units(1.0, units) if units is not None else 1.0
              for name, (_, units) in {**rel.symbols, **_vector_elements(rel.vectors)}.items()}
    with _uncertainty.trials():
        return evaluate_codes(rel.codes(), rel.bindings, namespace, {}, trials, rel.vectors, rel.standing)


def _trial_indices(rel, namespace) -> list:
    """The indices of a matrix equation's elements, found by working its
    sides out with 1 for each unknown; ``[None]`` if they're one number"""
    try:
        sides = _trial_sides(rel, namespace)
    except Exception:
        return [None]
    side = next((side for side in sides if _matrix.is_array(side)), None)
    return [None] if side is None else [index for index, _ in _matrix.elements(side)]


def holds_measurements(rel: Relation, namespace: dict[str, Any]) -> bool:
    """Whether `rel` says the same of each value in a list of them, as
    ``Nu_m == C*Re_m**n`` and ``T(t=t_m) == T_m`` do: a list of
    measurements to fit its unknowns to. An equation of a list of
    unknowns, ``A @ x == b``, is a system of equations instead, which
    holds exactly."""
    if rel.given is not None or rel.op is not None or rel.vectors:
        return False
    names = {n.id for side in (rel.lhs, rel.rhs) if side is not None for n in ast.walk(side) if isinstance(n, ast.Name)}
    for value in (namespace.get(name) for name in names):
        if _matrix.is_array(value) and any(getattr(_unknowns._magnitude(item), "is_Symbol", False)
                                           for _, item in _matrix.elements(getattr(value, "magnitude", value))):
            return False
    return rel.residuals is not None or _trial_indices(rel, namespace) != [None]


def is_open(name: str | Element | Cell | Indexed, registry: Registry) -> bool:
    """Whether variable `name` has no value yet: a vector's element, while
    the vector is an unknown"""
    return (name.base if isinstance(name, Element) else name) in registry.entries


def assembled(value: Quantity | MixedArray,
              values: dict[str | Element, Quantity] | _Known) -> Quantity | MixedArray | None:
    """Unknown vector `value` with the numbers `values` (:class:`Element`
    or name -> value) for its unknowns, or ``None`` if one is missing"""
    import numpy as np

    from ..units import Quantity, display_units, mark_temperature

    units = getattr(value, "units", None)
    array = value if units is None else value.magnitude
    items = np.empty(array.shape, dtype=object)
    spreads = np.empty(array.shape, dtype=object)
    for index, item in _matrix.elements(array):
        magnitude = _unknowns._magnitude(item)
        own = units if units is not None else getattr(item, "units", None)
        symbols = _unknowns._unknown_symbols(magnitude) if hasattr(magnitude, "free_symbols") else ()
        numbers = {}
        for symbol in symbols:
            name = _element(symbol) if hasattr(symbol, "kilojoule_base") else symbol.name
            if name not in values:
                return None
            given = values[name]
            # an element named like d[1] is in the vector's units; a named
            # unknown among them (R_1) was put in them when it was made
            numbers[symbol] = _magnitude_in(given, own if hasattr(symbol, "kilojoule_base") else
                                            getattr(given, "units", None))
        number = _complex.number(magnitude.subs(numbers) if symbols else magnitude)
        spreads[index] = _element_spread(magnitude, symbols, values, own)
        items[index] = number if units is not None else _uncertainty.attach(
            Quantity(number, "" if own is None else own), spreads[index])
    if units is None:
        return _matrix.MixedArray(items)
    found = Quantity(_complex.settled(items.astype(complex)), units)
    if any(spread is not None for spread in spreads.flat):
        _uncertainty.attach(found, _uncertainty.gathered(list(spreads.flat), spreads.shape))
    return _matrix.mark(mark_temperature(found, display_units(value)))


def _element_spread(magnitude, symbols, values, units):
    """The spread of one element of an unknown vector, the expression
    `magnitude` of its unknowns `symbols`, from those of their `values`:
    in `units`, the element's"""
    if not _uncertainty.tracking():
        return None
    parts = []
    for symbol in symbols:
        name = _element(symbol) if hasattr(symbol, "kilojoule_base") else symbol.name
        given = values[name]
        if _uncertainty.spread_of(given) is None:
            continue
        if hasattr(symbol, "kilojoule_base") and units is not None:
            given = given.to(units)
        slope = 1.0 if magnitude == symbol else float(magnitude.diff(symbol))
        parts.append((slope, _uncertainty.spread_of(given)))
    return _uncertainty.combined(parts) if parts else None


def _gathered(tried, registry, namespace, known) -> list:
    """`tried`, the blocks of this solve, with those of matrix equations
    put together: the blocks that share an equation or a vector as one,
    its vectors whole. A vector some of whose elements nothing gives yet
    isn't solved, and its block is left out."""
    groups = []  # [(keys, blocks)]
    out = []
    for block in tried:
        keys = {id(rel.parent) for rel in block.relations if rel.parent is not None}
        keys |= {v.base for rel in block.relations for v in rel.variables if isinstance(v, Element)}
        if not keys or block.fits:
            # (measurements given as arrays are one block already, with all it found)
            out.append(block)
            continue
        together = [g for g in groups if g[0] & keys]
        merged = (keys.union(*(g[0] for g in together)), [b for g in together for b in g[1]] + [block])
        groups = [g for g in groups if g not in together] + [merged]
    for _, blocks in groups:
        blocks.sort(key=tried.index)
        names = list(dict.fromkeys(v.base if isinstance(v, Element) else v for b in blocks for v in b.variables))
        relations = [b for b in blocks]

        def of(found):
            return list(dict.fromkeys(rel.whole for rel in found))

        values = {}
        for name in names:
            entry = registry.entries.get(name)
            if _unknowns._is_vector_entry(entry):
                value = assembled(entry.value, _Known(namespace, known))
                if value is not None:
                    values[name] = value
            elif name in known:
                values[name] = known[name]
        solved = [b for b in relations if b.solved]
        failed = [b for b in relations if not b.solved]
        if values:
            notes = list(dict.fromkeys(b.note for b in solved if b.note))
            methods = {b.method for b in solved}
            method = "numeric" if "numeric" in methods else "linear" if "linear" in methods else "symbolic"
            out.append(Block(of(r for b in solved for r in b.relations), list(values), values, method,
                             "; ".join(notes) or None, of(r for b in solved for r in b.checks),
                             records=[r for b in solved for r in b.records],
                             no_steps=next((b.no_steps for b in solved if b.no_steps), None)))
        for block in failed:
            missing = {}
            for v in block.variables:
                missing.setdefault(v.base if isinstance(v, Element) else v, []).append(v)
            shown = []
            for name, parts in missing.items():
                whole = isinstance(parts[0], Element) and len(parts) == len(
                    _vector_elements({name: registry.entries[name].value}))
                shown += [name] if whole else parts
            out.append(Block(of(block.relations), shown, {}, None, block.note))
    return out


class _Known(dict):
    """The values solved so far, or else those the namespace has"""

    def __init__(self, namespace, known):
        super().__init__(known)
        self.namespace = namespace

    def __contains__(self, name):
        return super().__contains__(name) or current(name, self.namespace) is not _MISSING

    def __missing__(self, name):
        return current(name, self.namespace)


def given(name: str | Cell, value: Quantity | float, line: int, statement: str) -> Relation:
    """The relation of an assignment that gave `name`, an unknown from an
    earlier line, the known `value`"""
    return Relation(None, None, (name,), {}, line=line, statement=statement, source=statement,
                    target=name, given=value)


def _is_dimension_error(error) -> bool:
    return type(error).__name__ == "DimensionalityError"


def _magnitudes(lhs, rhs):
    """The magnitudes of `lhs` and `rhs` in the same units, `lhs`'s in
    base SI units; an absolute temperature in K, and an amount of a
    substance as one of the generic kind (kJ/kg as kJ/kg_water) where
    the other side is

    :raises DimensionalityError: if their units don't match
    """
    from pint import DimensionalityError

    from ..units import Quantity

    # a solved function: its expression, in its variable
    lhs = lhs.quantity() if isinstance(lhs, _calculus.SolvedFunction) else lhs
    rhs = rhs.quantity() if isinstance(rhs, _calculus.SolvedFunction) else rhs
    if not hasattr(lhs, "units") and not hasattr(rhs, "units"):
        return lhs, rhs
    # a bare 0 has any units: ``k*kj.d(T, 2)/kj.d(x)**2 + qdot == 0``
    if _is_zero(rhs):
        return lhs.to_base_units().magnitude, 0
    if _is_zero(lhs):
        return 0, rhs.to_base_units().magnitude
    a = lhs.to_base_units() if hasattr(lhs, "units") else Quantity(lhs, "")
    b = rhs.to_base_units() if hasattr(rhs, "units") else Quantity(rhs, "")
    try:
        return a.magnitude, b.to(a.units).magnitude
    except DimensionalityError:
        raise
    except Exception as error:
        raise DimensionalityError(a.units, b.units, a.dimensionality, b.dimensionality) from error


def _followed(lhs, rhs):
    """``(lhs - rhs, its spread)``: the difference in base SI units, as
    :func:`_magnitudes` takes it, and how it changes with each cause of
    the two sides' uncertainty (``None`` for none)"""
    from ..units import Quantity

    lhs = lhs.quantity() if isinstance(lhs, _calculus.SolvedFunction) else lhs
    rhs = rhs.quantity() if isinstance(rhs, _calculus.SolvedFunction) else rhs
    if _is_zero(rhs):
        a, b = lhs.to_base_units(), None
    elif _is_zero(lhs):
        a, b = None, rhs.to_base_units()
    else:
        a = lhs.to_base_units() if hasattr(lhs, "units") else Quantity(lhs, "")
        b = rhs.to_base_units() if hasattr(rhs, "units") else Quantity(rhs, "")
        b = b.to(a.units)
    parts = [(sign, spread) for sign, side in ((1.0, a), (-1.0, b))
             if side is not None and (spread := _uncertainty.spread_of(side)) is not None]
    difference = (a.magnitude if a is not None else 0) - (b.magnitude if b is not None else 0)
    import numpy as np

    return difference, (_uncertainty.combined(parts, np.shape(difference) or None) if parts else None)


def _residual_changes(lhs, rhs):
    """How ``lhs - rhs`` in base SI units (:func:`_difference`) changes
    with each cause of the uncertainty of the values in the two sides,
    ``{cause: expression}``; ``None`` for none"""
    from ..units import Quantity

    lhs = lhs.quantity() if isinstance(lhs, _calculus.SolvedFunction) else lhs
    rhs = rhs.quantity() if isinstance(rhs, _calculus.SolvedFunction) else rhs
    if not hasattr(lhs, "units") and not hasattr(rhs, "units"):
        return None
    if _is_zero(rhs):
        parts = [(1, _expressions.changes_of(lhs.to_base_units()))]
    elif _is_zero(lhs):
        parts = [(-1, _expressions.changes_of(rhs.to_base_units()))]
    else:
        a = lhs.to_base_units() if hasattr(lhs, "units") else Quantity(lhs, "")
        b = rhs.to_base_units() if hasattr(rhs, "units") else Quantity(rhs, "")
        parts = [(1, _expressions.changes_of(a)), (-1, _expressions.changes_of(b.to(a.units)))]
    return _expressions.plus(parts) or None


#: while a block of unknown functions is solved again for its uncertainty,
#: ``(cause, part, held, places)``: its equations and the values they use are taken
#: with that cause raised (1) or lowered (-1) by its uncertainty, or by a part of it.
#: `held` has what each condition changes by with each cause, by its ``id``
#: (:func:`_condition_changes`), and `places` where a partial differential
#: equation's uncertain ones are (:func:`_places_and_changes`)
_MOVED = contextvars.ContextVar("kilojoule_solver_moved", default=None)


def _moved_by(changes):
    """What a value with the `changes` is moved by, for the cause being
    raised or lowered now (:data:`_MOVED`)"""
    moved = _MOVED.get()
    if moved is None or not changes:
        return 0
    return moved[1]*changes.get(moved[0], 0)


def _typed_change(rel, namespace, known) -> float:
    """What `rel`'s residual is moved by, for the cause being raised or
    lowered now (:data:`_MOVED`), when that cause is a number typed in the
    equation itself (``T(t_0) == Quantity(90.0, "degC")``): a value the
    equation reads by name is moved where it's read
    (:func:`evaluate_codes`)"""
    cause, part, held, _ = _MOVED.get()
    changes = held.get(id(rel), rel.changes or {})
    if cause not in changes or cause in _named_causes(rel, namespace, known):
        return 0.0
    if id(rel) in held:
        return part*changes[cause]
    try:
        return float(_moved_by(rel.changes))
    except (TypeError, ValueError):
        return 0.0  # it changes with the unknowns: not followed


def _named_causes(rel, namespace, known, names=None):
    """The causes of the uncertainty of the values `rel` reads by name

    :param names: those names alone
    """
    if names is None:
        names = {name for code in rel.codes() if code is not None for name in code.co_names}
    return dict.fromkeys(cause for name in names for cause in _expressions.changes_of(
        rel.bindings.get(name, known.get(name, namespace.get(name)))) or ())


def _condition_changes(rel, block, namespace, registry, known):
    """What a condition of a solved block changes by with each cause of
    its uncertainty, at the solution, ``{cause: change}``. One that the
    place it's at has (``T(t=Quantity(10.0, "min"))``) changes it by the
    solution's slope there. ``None`` if it can't be found"""
    try:
        with _uncertainty.quietly():
            _, spread = _followed(*_evaluate(rel, namespace, registry, known, block.values))
        return {cause: float(change) for cause, change in (spread.shared if spread else {}).items()}
    except Exception as error:
        logger.debug("%s wasn't worked out with its solution: %s", rel.source, error, exc_info=True)
        return None


def _places_and_changes(rel, block, namespace, registry, known):
    """``(places, changes)`` of a partial differential equation's
    condition: the uncertain places it's at (:func:`.calculus.uncertain_places`),
    which can be moved, and what the rest of it changes by with each cause
    of its uncertainty, an expression in its unknown function. ``None`` if
    they can't be found"""
    functions = {name: registry.entries[name].value for name in block.variables}
    try:
        with _uncertainty.quietly(), _calculus.uncertain_places() as places:
            sides = _evaluate(rel, namespace, registry, known, functions)
            return places, _residual_changes(*sides) or {}
    except Exception as error:
        logger.debug("%s wasn't worked out again: %s", rel.source, error, exc_info=True)
        return None


#: the part of its uncertainty that a cause which moves a condition's place is moved by. The solution at that
#: place has to stay what the condition says, and it does as far as the change is in proportion to the move
_PLACE_STEP = 0.01


def _follow_functions(block, namespace, registry, known):
    """Give a block's solved functions, and the unknowns found with them,
    their uncertainty, by sequential perturbation: the block is solved
    again with each cause of the uncertainty of its equations' values
    raised and then lowered, and half the difference of the two solutions
    is that cause's part

    :returns: ``None``, or where it can't be solved again for one of them,
        what to tell the notebook. Then the values have no uncertainty: one
        with a part missing would look complete. The rest aren't tried. A
        symbolic solution that ran out of time is still being worked on,
        which slows the next one.
    """
    causes = {}
    places = {}
    held = {}
    moving = {}
    conditions = {id(rel) for rel in block.relations} - {id(rel) for group in block.group for rel in group.odes}
    for rel in block.relations:
        # (a fitted measurement's own digits aren't followed: the scatter says how good the measurements are)
        changes = {} if rel.fit else rel.changes or {}
        if id(rel) in conditions and block.group[0].partial and not _is_reading(rel, block.group[0].names):
            if (found := _places_and_changes(rel, block, namespace, registry, known)) is not None:
                moving[id(rel)], held[id(rel)] = found
                changes = found[1]
                places.update(dict.fromkeys(cause for _, _, by in found[0] for cause in by))
                causes.update(places)
        elif id(rel) in conditions:
            # a value only its place comes from isn't in its difference, T(r_i) - T_1
            named = _named_causes(rel, namespace, known)
            causes.update(named)
            inside = [node for side in (rel.lhs, rel.rhs) if side is not None for call in ast.walk(side)
                      if isinstance(call, ast.Call) for argument in (*call.args, *call.keywords)
                      for node in ast.walk(argument)]
            places.update(_named_causes(rel, namespace, known, {n.id for n in inside if isinstance(n, ast.Name)}))
            its = _condition_changes(rel, block, namespace, registry, known)
            if its is not None:
                held[id(rel)] = changes = its
                if any(isinstance(node, ast.Call) for node in inside):  # a place typed in it
                    places.update(dict.fromkeys(cause for cause in its if cause not in named))
        causes.update(dict.fromkeys(changes))
        for name in rel.symbols:
            if name in block.variables:
                continue
            value = _known_value(name, namespace, known)
            if isinstance(value, _calculus.SolvedFunction):
                causes.update(dict.fromkeys(value.changes))
            else:
                causes.update(dict.fromkeys(_expressions.changes_of(value) or ()))
    if not causes:
        return None
    variables = block.unknowns
    numerically = True

    def solved(cause, part):
        """``(values, None)``, or ``(None, why not)``, ``(None, None)`` for
        an error"""
        nonlocal numerically
        token = _MOVED.set((cause, part, held, moving))
        try:
            with _uncertainty.untracked(), _uncertainty.quietly():
                if block.group[0].partial:
                    return _march(block, variables, namespace, registry, known, block.method, again=True)
                if block.fits:
                    return _fit_functions(block, variables, namespace, registry, known, block.method, again=True)
                values = None
                if numerically:  # which is quick, whichever way the solution itself was found
                    values, why = _shoot(block, variables, namespace, registry, known)
                if values is None and block.method == "symbolic":
                    # one that can't be integrated, dividing by zero at a cylinder's center, can't be with
                    # another value moved either
                    numerically = False
                    values, why = _dsolve(block, variables, namespace, registry, known)
                return values, why
        except Exception as error:
            logger.debug("a block wasn't solved again for its uncertainty: %s", error, exc_info=True)
            return None, None
        finally:
            _MOVED.reset(token)

    def moved(cause, step):
        """The solutions with `cause` raised and lowered by `step`, as
        :func:`solved` gives them; the second isn't tried without the first"""
        sides = []
        for part in (step, -step):
            values, why = solved(cause, part)
            if values is None or not values.keys() >= block.values.keys():
                return None, why
            sides.append(values)
        return sides, None

    found = {name: {} for name in block.values}
    for cause in causes:
        step = _PLACE_STEP if cause in places else 1
        sides, why = moved(cause, step)
        if sides is None and step == 1 and block.slopes is not None:
            step = _PLACE_STEP
            sides, why = moved(cause, step)
        if sides is None:
            called = _uncertainty.called(cause, _uncertainty.names_of({**namespace, **known}))
            return _no_uncertainty(block, called, why)
        up, down = sides
        for name, value in block.values.items():
            above, below = up[name], down[name]
            if isinstance(value, _calculus.SolvedFunction):
                if value.units is not None:
                    above = above if above.units == value.units else above.to(value.units)
                    below = below if below.units == value.units else below.to(value.units)
                found[name][cause] = _calculus.half_difference(above, below).expression/step
            elif not _complex.is_complex(value):
                high, low = (float(getattr(side.to(value.units) if hasattr(value, "units") else side, "magnitude", side))
                             for side in (above, below))
                found[name][cause] = _uncertainty.settled((high - low)/2, max(abs(high), abs(low)))/step
    from ..units import Quantity

    for name, value in list(block.values.items()):
        changes = {cause: change for cause, change in found[name].items() if change != 0}
        if not changes:
            continue
        if isinstance(value, _calculus.SolvedFunction):
            value._changes = changes
        else:
            if not hasattr(value, "units"):
                value = Quantity(value, "")
            block.values[name] = _uncertainty.attach(_uncertainty.shifted(value, None),
                                                     _uncertainty.Spread(changes, (), _uncertainty.UNKNOWN,
                                                                         linear=True))
    return None


def _follow_scatter(block, namespace, registry, known):
    """Add to a block's fitted unknowns, and to the functions solved with
    them, the uncertainty that the scatter of the measurements leaves: the
    fit's covariance (:attr:`.search.Fit.covariance`), as causes of its
    own, so that what's calculated from two of the unknowns has what they
    share"""
    import numpy as np

    fit = block.fitted
    if fit is None or fit.covariance is None:
        return
    try:
        factor = _interval_factor(fit)*np.linalg.cholesky(fit.covariance)
    except np.linalg.LinAlgError:
        return
    variables = {v.name: v for v in block.unknowns}
    label = f"the fit of {_join([str(name) for name in fit.names if name is not None])}"
    causes = [_uncertainty.Cause(kind="fit", label=label, basis="the scatter of the measurements about the solution")
              for _ in fit.names]
    found = {name: {} for name in block.values}
    functions = [name for name, value in block.values.items() if isinstance(value, _calculus.SolvedFunction)]
    for i, name in enumerate(fit.names):
        if name is not None:
            value, variable = block.values[name], variables[name]
            if hasattr(value, "units"):
                # how the value shown changes with the number that was fitted
                sides = [float(variable.quantity(fit.x[i] + part).to(value.units).magnitude) for part in (1.0, -1.0)]
                per = (sides[0] - sides[1])/2
            else:
                per = 1.0
            for j, cause in enumerate(causes):
                if factor[i, j] != 0:
                    found[name][cause] = float(per*factor[i, j])
        if not functions:
            continue
        step = float(np.sqrt(fit.covariance[i, i]))  # (the functions' changes are divided by it again)
        sides = []
        for part in (step, -step):
            x = np.array(fit.x, dtype=float)
            x[i] += part
            token = _HELD.set(x)
            try:
                with _uncertainty.untracked(), _uncertainty.quietly():
                    again = _march if block.group[0].partial else _fit_functions
                    values, _ = again(block, block.unknowns, namespace, registry, known, block.method, again=True)
            except Exception as error:
                logger.debug("a block wasn't solved again for its fit's scatter: %s", error, exc_info=True)
                values = None
            finally:
                _HELD.reset(token)
            if values is None:
                return
            sides.append(values)
        for function in functions:
            value = block.values[function]
            above, below = (side[function] for side in sides)
            if value.units is not None:
                above = above if above.units == value.units else above.to(value.units)
                below = below if below.units == value.units else below.to(value.units)
            change = _calculus.half_difference(above, below).expression/step
            for j, cause in enumerate(causes):
                if factor[i, j] != 0:
                    found[function][cause] = found[function].get(cause, 0) + change*float(factor[i, j])
    from ..units import Quantity

    for name, value in list(block.values.items()):
        if not found[name]:
            continue
        if isinstance(value, _calculus.SolvedFunction):
            value._changes = {**value.changes, **found[name]}
            continue
        if not hasattr(value, "units"):
            value = Quantity(value, "")
        spread = _uncertainty.spread_of(value)
        shared = {**(spread.shared if spread is not None else {}), **found[name]}
        block.values[name] = _uncertainty.attach(_uncertainty.shifted(value, None),
                                                 _uncertainty.Spread(shared, (), _uncertainty.UNKNOWN, linear=True))


def _interval_factor(fit) -> float:
    """How many standard errors a fitted value's ± is: those of the
    interval that holds the part ``uncertainty.level`` of Student's t
    distribution for the measurements a fit has more than it takes, so
    that it means what any other ± does. That's 1.96 for 95 % of many
    measurements, and more for a few."""
    from scipy.stats import t

    level = _uncertainty._monte_carlo._package.level
    return float(t.ppf((1 + level)/2, fit.differences.size - fit.x.size))


def _no_uncertainty(block, moved=None, why=None) -> str:
    """What the notebook is told of a block of solved functions whose
    uncertainty couldn't be found

    :param moved: the input it couldn't be solved again for
    :param why: the solver's note of why not
    """
    names = _join([str(name) for name in block.values])
    odes = block.group[0].odes
    text = f"The uncertainty of {names} couldn't be found"
    if moved is not None:
        text += (f": the differential equation{'s' if len(odes) > 1 else ''} couldn't be solved again with {moved} raised "
                 "or lowered by its uncertainty")
        if why and "$" not in why:  # a note for the report can have math in it
            text += f" ({why})"
    text += f". It's left out of {names} and of what's calculated from {'it' if len(block.values) == 1 else 'them'}."
    if why and _within() in why:
        text += f" To give the solver longer: kj.setup(..., solver={{'time_limit': {2*time_limit:g}}})"
    return text


def _within() -> str:
    """The time limit, as the solver's notes give it"""
    return f"within {time_limit:g} s"


def _follow_uncertainty(block, namespace, registry, known):
    """Give a solved block's values the uncertainty its equations' values
    give them

    The equations hold at the solution: F(x, k) = 0, with x the unknowns
    and k the values the equations use. A change of k by its uncertainty
    changes each equation's two sides by δF, which their own spreads
    give, and the unknowns by δx with (∂F/∂x) δx = -δF. That's what
    solving again with each value raised and lowered would give, to first
    order, without solving again. ∂F/∂x is found by raising and lowering
    each unknown a little. How far that's off
    (:attr:`~kilojoule._uncertainty._core.Spread.bend`) comes from the
    equations' own bends at the solution, in the same way.
    """
    import numpy as np

    variables = block.unknowns
    if not _uncertainty.tracking() or not block.values or not variables:
        return
    if block.group is not None:
        if _uncertainty.slow():  # each cause takes solving the block twice more
            missing = _no_uncertainty(block)  # unless it gets to the end
            with _expressions.guarded("a solved function"):
                missing = _follow_functions(block, namespace, registry, known)
                if not missing:
                    _follow_scatter(block, namespace, registry, known)
            if missing and not _uncertainty.trying():
                where = block.group[0].odes[0].whole
                with answer(where.cell, where.line):
                    warnings.warn_explicit(missing, _uncertainty.UncertaintyWarning, "<solver>", 1)
            if _uncertainty.drawing() and not missing:
                warnings.warn(f"the solution of {references(block.group[0].odes)}, and what's calculated from it, have "
                              "their uncertainty to first order: a differential equation isn't solved again in every "
                              "Monte Carlo trial",
                              _uncertainty.UncertaintyWarning, stacklevel=2)
        return
    if any(map(_complex.is_complex, block.values.values())):
        return  # not followed, which the equations say when they're worked out with the values
    _follow_values(block, namespace, registry, known)
    if block.fits:
        try:
            _follow_scatter(block, namespace, registry, known)
        except Exception as error:  # an uncertainty never stops a solution
            logger.debug("the uncertainty of a fit couldn't be followed: %s", error, exc_info=True)


def _follow_values(block, namespace, registry, known):
    """:func:`_follow_uncertainty` for a block of equations with no unknown
    function. Where its unknowns are fitted to them (``#[fit]``), the
    change is the one that keeps the sum of the squares least, and a
    measurement's own digits aren't a cause: the scatter says how good the
    measurements are (:func:`_follow_scatter`)."""
    import numpy as np

    variables = block.unknowns
    relations = _whole_fits(block) if block.fits else block.relations
    scales = getattr(block.fitted, "scales", None)
    quiet = _uncertainty._perturbing.set(True)  # evaluated again for the uncertainty alone: no notes of its own
    try:
        names = [v.name for v in variables]
        x = np.array([float(getattr(block.values[name], "magnitude", block.values[name])) if v.units is None
                      else float(block.values[name].to(v.units).magnitude) for name, v in zip(names, variables)])

        def trial(values):
            return {v.name: v.quantity(float(xi)) for v, xi in zip(variables, values)}

        changes = {}
        sizes = []
        told = linear = False
        typed = [[] for _ in relations]  # the causes of the numbers typed in each
        for rel, keys in zip(relations, typed):
            with _uncertainty.same_causes(keys):
                difference, spread = _followed(*_evaluate(rel, namespace, registry, known, trial(x)))
            size = int(np.size(difference))
            if spread is not None:
                told = told or spread.told
                linear = linear or spread.linear
                if spread.own and not block.fits:
                    return  # an array whose elements each have their own: not followed through a solution
                for cause, change in spread.shared.items():
                    if block.fits and cause.kind == "typed" and cause in (rel.changes or {}):
                        continue  # a measurement's own digits
                    changes.setdefault(cause, {})[len(sizes)] = np.ravel(np.broadcast_to(change, np.shape(difference)))
            sizes.append(size)
        if not changes:
            return
        starts = np.concatenate(([0], np.cumsum(sizes)))
        if scales is None or np.size(scales) != int(starts[-1]):
            scales = np.ones(int(starts[-1]))

        def residuals(values):
            with _uncertainty.untracked():
                return np.concatenate([np.ravel(np.asarray(_difference(
                    *_evaluate(rel, namespace, registry, known, trial(values))), dtype=float)) for rel in relations])/scales

        jacobian = np.empty((int(starts[-1]), len(x)))
        for j, xj in enumerate(x):
            # linear equations have the same slope at any step: a large one, so the slope is exact to
            # rounding, and what cancels in the solution (K @ d - F) cancels in its uncertainty too
            step = max(abs(xj), 1.0) if block.method == "linear" else 1e-6 * max(abs(xj), 1e-6)
            up, down = x.copy(), x.copy()
            up[j], down[j] = xj + step, xj - step
            jacobian[:, j] = (residuals(up) - residuals(down)) / (2 * step)
        if not np.all(np.isfinite(jacobian)):
            return
        found = [{} for _ in x]
        weights = np.abs(np.linalg.pinv(jacobian))
        for cause, by_relation in changes.items():
            dF = np.zeros(int(starts[-1]))
            for i, change in by_relation.items():
                dF[starts[i]:starts[i + 1]] = change
            dF = dF/scales
            dx = np.linalg.lstsq(jacobian, -dF, rcond=None)[0]
            # an unknown that this one's changes to the equations cancel in
            dx = np.atleast_1d(_uncertainty.settled(dx, weights @ np.abs(dF), _uncertainty._CANCELLED))
            for j, change in enumerate(dx):
                if np.isfinite(change) and change != 0:
                    found[j][cause] = float(change)

        def drawn():
            """How far each unknown is from its value in each trial, with the equations solved in each"""
            monte_carlo = _uncertainty._monte_carlo
            sizes = np.array([max(abs(xi), _uncertainty.Spread(shared).first_order()) or 1.0 for xi, shared in zip(x, found)])

            def off(changes):
                moving = {v.name: _uncertainty.attach(v.quantity(float(xi)), _uncertainty.Spread({}, draws=change))
                          for v, xi, change in zip(variables, x, changes.T)}
                parts = []
                for rel, keys in zip(relations, typed):
                    with _uncertainty.same_causes(keys):
                        difference, spread = _followed(*_evaluate(rel, namespace, registry, known, moving))
                    its = np.broadcast_to(monte_carlo.draws_of(spread, np.shape(difference)),
                                          (len(changes), *np.shape(difference)))
                    parts.append(its.reshape(len(changes), -1))
                return np.concatenate(parts, axis=1)

            start = np.stack([monte_carlo.draws_of(_uncertainty.Spread(shared), ()) for shared in found], axis=1)
            return monte_carlo.solved(off, start, sizes)

        draws = [None]*len(x)
        if block.fits:
            linear = True  # (a fit isn't made again in every trial: its uncertainty is to first order)
        if _uncertainty.drawing() and not linear:
            try:
                draws = list(drawn().T)
                _uncertainty._monte_carlo.report_missing(f"{references(block.relations)} couldn't be solved", draws)
            except Exception as error:  # the first-order uncertainties stand
                logger.debug("a solution's trials couldn't be solved: %s", error, exc_info=True)
                draws = [None]*len(x)

        def equations_bend():
            """What each equation bends by, with the unknowns changing as found"""
            moving = {v.name: _uncertainty.attach(v.quantity(float(xi)), _uncertainty.Spread(shared) if shared else None)
                      for v, xi, shared in zip(variables, x, found)}
            bent = []
            for rel, keys in zip(relations, typed):
                with _uncertainty.every_bend(), _uncertainty.same_causes(keys):
                    difference, spread = _followed(*_evaluate(rel, namespace, registry, known, moving))
                bend = 0.0 if spread is None else spread.bend
                bent.append(np.ravel(np.broadcast_to(bend, np.shape(difference))))
            return np.concatenate(bent)

        bends = np.full(len(x), _uncertainty.UNKNOWN)
        if _uncertainty.checking() and not block.fits:
            # the equations hold for the averages over the causes too, so what they bend by moves the unknowns
            try:
                bent = equations_bend()
                if np.all(np.isfinite(bent)):
                    bends = np.atleast_1d(np.linalg.lstsq(jacobian, -bent, rcond=None)[0])
            except Exception as error:  # the uncertainties found stand
                logger.debug("a solution's uncertainty couldn't be checked: %s", error, exc_info=True)
        from ..units import Quantity

        for name, variable, shared, bend, its in zip(names, variables, found, bends, draws):
            if not shared and its is None:
                continue
            value = block.values[name]
            if not hasattr(value, "units"):
                value = Quantity(value, "")  # a number with an uncertainty is a quantity without units
            ratio = 1.0
            if variable.units is not None:
                ratio = float(variable.quantity(1.0).to(value.units).magnitude - variable.quantity(0.0).to(value.units).magnitude)
            spread = _uncertainty.Spread({cause: change * ratio for cause, change in shared.items()}, (),
                                         float(bend) * ratio, told, None if its is None else its*ratio, linear)
            block.values[name] = _uncertainty.attach(_uncertainty.shifted(value, None), spread)
    except Exception as error:  # an uncertainty never stops a solution
        logger.debug("the uncertainty of a solution couldn't be followed: %s", error, exc_info=True)
    finally:
        _uncertainty._perturbing.reset(quiet)


def _is_zero(value) -> bool:
    """Whether `value` is a bare zero: a number with no units"""
    if hasattr(value, "units"):
        return False
    try:
        return bool(value == 0) and not getattr(value, "free_symbols", None)
    except Exception:
        return False


def _difference(lhs, rhs):
    """``lhs - rhs`` in base SI units, as a magnitude (see
    :func:`_magnitudes`)"""
    a, b = _magnitudes(lhs, rhs)
    return a - b


def _sized(lhs, rhs):
    """``(lhs - rhs, the size of the larger side)``, magnitudes as numbers;
    a difference of complex numbers is one, though its imaginary part is 0"""
    a, b = (complex(side) if _complex.is_complex(side) else _complex.number(side) for side in _magnitudes(lhs, rhs))
    return a - b, max(abs(a), abs(b))


# ---------------------------------------------------------------- reading values

_MISSING = object()


def current(name: str | Element | Cell, namespace: dict[str, Any]) -> Any:
    """The value variable `name` has now, or ``_MISSING``"""
    if isinstance(name, _unknowns.Cell):
        column = name.column
        try:
            if name.state in column.dict:
                return column.dict[name.state]
        except Exception:
            return _MISSING
        return _MISSING
    if isinstance(name, _unknowns.Indexed):
        container = namespace.get(name.base)
        if container is None:
            return _MISSING
        try:
            return container[name.index]
        except Exception:
            return _MISSING
    return namespace.get(name, _MISSING)


#: trial values for table entries while a residual is evaluated:
#: ``(globals, {Cell: value})``
_TRIAL = contextvars.ContextVar("kilojoule_solver_trial", default=None)


def trial_entry(column: Column | DifferenceColumn | FlowColumn | ProcessColumn, state: str | SpeciesKey,
                frame: types.FrameType) -> Quantity | None:
    """The trial value of table entry ``column[state]`` if the code at
    `frame` is a residual being evaluated, else ``None``"""
    trial = _TRIAL.get()
    if trial is None or frame is None or frame.f_globals is not trial[0]:
        return None
    return trial[1].get(_unknowns.Cell(column, state))


class _Family:
    """An undefined name's elements (``cp[3]``) with trial values"""

    def __init__(self, name, values):
        self.name = name
        self.values = values

    def __getitem__(self, index):
        try:
            return self.values[index]
        except KeyError:
            raise NameError(f"name {self.name!r} is not defined", name=self.name) from None


# ---------------------------------------------------------------- variables


@dataclass
class Variable:
    """An unknown the solver is solving for"""

    name: object
    symbol: object
    units: object = None
    display: str | None = None
    guess: float = 1.0
    low: float = -math.inf
    high: float = math.inf
    guessed: bool = False
    """whether the guess was declared, rather than a default"""
    kind: str | None = None
    """what its default bounds come from (``"a quality"``), if it has
    them and no declared ones"""
    complex: bool = False
    """whether its value can be a complex number, which has no bounds"""

    def quantity(self, magnitude: float) -> Quantity | float:
        """`magnitude` in this variable's units"""
        if self.units is None:
            return magnitude
        return _unknowns._with_units(magnitude, self.units, self.display)

    def latex(self) -> str:
        from ..display import name_to_latex

        return name_to_latex(str(self.name))


def _element_variable(name, registry) -> Variable | None:
    """The :class:`Variable` of a vector's element. Its declaration's
    bounds are the only ones: a displacement or a component of a force can
    be negative"""
    entry = registry.entries.get(name.base)
    if entry is None:
        return None
    from ..units import display_units

    found = _vector_elements({name.base: entry.value}).get(name)
    if found is None:
        return None
    symbol, units = found
    variable = Variable(name, symbol, units, display_units(entry.value))
    _default_range(variable)
    variable.low, variable.high, variable.kind = -math.inf, math.inf, None
    return variable


def _variable(name, registry) -> Variable | None:
    from ..units import display_units

    if isinstance(name, Element):
        variable = _element_variable(name, registry)
        if variable is not None:
            _declared_range(variable, getattr(variable.symbol, "kilojoule_declaration", None))
        return variable
    entry = registry.entries.get(name)
    if entry is None:
        return None
    value = entry.value
    symbol = _unknowns._magnitude(value)
    units = getattr(value, "units", None)
    variable = Variable(name, symbol, units, display_units(value) if units is not None else None)
    _default_range(variable)
    _declared_range(variable, entry.declaration or _unknowns.declaration(value))
    return variable


def _declared_range(variable, declared):
    """The guess and bounds `declared` gives `variable`, in its units:
    its bounds replace the default ones on both sides, so one that's
    ``None`` is no bound"""
    units = variable.units
    if declared is not None and declared.complex:
        variable.complex = True
        # off the real axis, which an equation with real numbers in it wouldn't leave
        variable.guess = variable.guess * (1 + 0.5j)
    if declared is not None and (declared.complex or declared.low is not None or declared.high is not None):
        variable.low, variable.high, variable.kind = -math.inf, math.inf, None
    if declared is not None:
        def magnitude(v):
            return _complex.number(v.to(units).magnitude if hasattr(v, "to") and units is not None else
                                   getattr(v, "magnitude", v))

        if declared.low is not None:
            variable.low = magnitude(declared.low)
        if declared.high is not None:
            variable.high = magnitude(declared.high)
        if declared.guess is not None:
            variable.guess, variable.guessed = magnitude(declared.guess), True
        elif not variable.complex and not (variable.low <= variable.guess <= variable.high):
            variable.guess = _inside(variable.guess, variable.low, variable.high)


def _inside(guess, low, high):
    """A starting point between `low` and `high`, near `guess`"""
    if math.isfinite(low) and math.isfinite(high):
        return (low + high) / 2
    if math.isfinite(low):
        return low + max(abs(low), 1.0)
    if math.isfinite(high):
        return high - max(abs(high), 1.0)
    return guess


#: dimensionality -> (a typical value in base SI units, positive only,
#: what it is)
_TYPICAL = {
    "[temperature]": (300.0, True, "an absolute temperature"),
    "[mass] / [length] / [time] ** 2": (101325.0, True, "a pressure"),
    "[length] ** 3 / [mass]": (1.0, True, "a specific volume"),
    "[mass] / [length] ** 3": (1.0, True, "a density"),
    "[mass]": (1.0, True, "a mass"),
    "[length]": (1.0, True, "a length"),
    "[length] ** 2": (1.0, True, "an area"),
    "[length] ** 3": (1.0, True, "a volume"),
    "[time]": (1.0, True, "a time"),
    "[substance]": (1.0, True, "an amount"),
}


def _default_range(variable):
    """A variable's default guess and bounds, from its kind: an absolute
    temperature, a pressure, a specific volume or a density is positive,
    and a quality (``x``) is between 0 and 1"""
    units = variable.units
    if units is None:
        return
    from ..units import Quantity

    one = Quantity(1, units)
    base = _base_name(variable.name)
    if base == "x" and one.dimensionless:
        variable.guess, variable.low, variable.high = 0.5, 0.0, 1.0
        variable.kind = "a quality, between 0 and 1"
        return
    typical = _TYPICAL.get(str(one.dimensionality))
    if typical is None:
        return
    value, positive, kind = typical
    from .._params import params

    if kind == "a length" and not params["solver.positive_lengths"]:
        positive = False  # a coordinate, which may be negative
    try:
        variable.guess = float(Quantity(value, one.to_base_units().units).to(units).magnitude)
    except Exception:
        return
    if positive:
        variable.low = 0.0
        variable.kind = f"{kind}, positive"


def _base_name(name) -> str:
    if isinstance(name, _unknowns.Cell):
        return str(name).split("[")[0]
    if isinstance(name, _unknowns.Indexed):
        return name.base
    return str(name).split("_")[0]


# ---------------------------------------------------------------- the system


@dataclass
class Solved:
    """Where a solved value came from"""

    name: object
    value: object
    """the value written, as the namespace or table holds it"""
    relations: list
    """the relations it took: its block's, and those that gave or
    solved the values they used"""
    method: str
    cell: CellRef | None = None
    """the cell whose run solved it"""
    entry: object = None
    """for a value the optimizer gave, the unknown's
    registry entry, put back when the value is cleared: a design variable
    is one again"""
    before: object = None
    """for a value the solver found, the unknown's registry entry until
    then: put back when another cell than the one that made it clears the
    value, so the unknown keeps the units, guess and bounds it had"""


@dataclass
class Block:
    """Relations solved together, and what came of them"""

    relations: list
    variables: list
    values: dict = field(default_factory=dict)
    method: str | None = None
    note: str | None = None
    """why it isn't solved, or what to know about its solution"""
    checks: list = field(default_factory=list)
    """relations that weren't needed, checked against the solution"""
    given: list = field(default_factory=list)
    """the assignments that gave values its relations used"""
    key: tuple | None = None
    """what it's remembered by if it isn't solved"""
    group: object = None
    """the unknown function's :class:`_Group`, if it solves one"""
    unknowns: list = field(default_factory=list)
    """its variables as the solver had them (:class:`Variable`), kept
    for writing its solution out (:mod:`.solution`): once solved, they're
    no longer unknowns"""
    steps: object = None
    """for a differential equation solved symbolically, the steps of its
    solution in symbols (:class:`.steps.Derivation`), if they could be
    written"""
    no_steps: str | None = None
    """why its steps are left out, if they ran out of time"""
    slopes: object = None
    """for unknowns found with a partial differential equation, how its
    readings (:func:`_is_reading`) change with them: a row for each"""
    fits: list = field(default_factory=list)
    """its equations that hold as nearly as they can (``#[fit]``): those
    among its relations, and the others with its unknowns alone, which are
    more than it has unknowns for"""
    fitted: object = None
    """for unknowns fitted to them, the fit (:class:`.search.Fit`), with
    the unknowns' names in the order of its values as ``names``"""
    records: list = field(default_factory=list)
    """the sources and libraries its solution used, for ``kj.Sources()``:
    recorded once its values are written, and never if it isn't solved"""

    @property
    def solved(self) -> bool:
        return bool(self.values)


def active(registry: Registry, namespace: dict[str, Any]) -> list:
    """The relations with an unknown left, whose other variables have
    values, less those out of use (:attr:`Relation.closed`)"""
    found = []
    for rel in registry.relations:
        if rel.given is not None or rel.problem is not None or rel.closed:
            continue
        unknown = [v for v in rel.variables if v in registry.entries]
        if not unknown:
            continue
        if any(v not in registry.entries and current(v, namespace) is _MISSING for v in rel.variables):
            continue
        found.append(rel)
    return found


def is_function_variable(name: str | Element | Cell | Indexed, registry: Registry) -> bool:
    """Whether unknown `name` is an unknown function, ``Unknown(units,
    of=t)``"""
    entry = registry.entries.get(name)
    return entry is not None and _calculus.is_function(entry.value)


@dataclass(frozen=True)
class _Constant:
    """One of the n values that pin down unknown function `function`
    whose differential equation is of order n, in the matching: n
    conditions determine them"""

    function: str
    index: int

    def __str__(self):
        return f"{self.function}#{self.index}"


@dataclass(frozen=True)
class _Part:
    """One of the two real numbers a complex unknown is, or an equation
    of complex numbers gives, in the matching"""

    of: object
    index: int


@dataclass(eq=False)
class _Group:
    """Unknown functions of one variable solved together, as a system: their
    differential equations, and what solving them needs"""

    names: list
    """the functions, in the order they were first used"""
    odes: list
    """their differential equations, one for each function"""
    orders: dict
    """each function's order: its highest derivative in them"""
    scalars: list
    """the equations' other unknowns: a condition determines them too"""
    partial: tuple = ()
    """for functions of two variables, whose equations are partial
    differential equations: the names of the variable they're solved along
    and of the one they're solved across. The function that's solved for is
    of order 3 here, for its three conditions, and any it gives (a heat
    flux) of 0"""

    @property
    def constants(self) -> list:
        """the values that pin the functions down, n for an order n"""
        return [_Constant(name, k) for name in self.names for k in range(self.orders[name])]


def _calls_only(rel, name) -> bool:
    """Whether every use of unknown function `name` in `rel` calls it at a
    point (``T(t_0)``, or in ``kj.at(...)`` or ``kj.Integral(...)``): a
    condition, not a differential equation"""
    applied = rel.symbols[name][0] if name in rel.symbols else None
    variables = tuple(str(a) for a in applied.args) if applied is not None else None
    # a vector the function is an element of, X = kj.vector([x_1, x_2]), is a use of it too
    names = [name] + [vector for vector, value in rel.vectors.items() if _holds_function(value, applied)]
    return all(called_only(side, n, variables) for n in names for side in (rel.lhs, rel.rhs) if side is not None)


def _holds_function(vector, applied) -> bool:
    """Whether an element of `vector` has unknown function `applied`
    (``x_1(t)``) in it, as a function: not only its values at points"""
    if applied is None:
        return False
    return any(hasattr(part := _unknowns._magnitude(item), "has") and part.has(applied)
               and not part.free_symbols.isdisjoint(applied.args)
               for _, item in _matrix.elements(_unknowns._magnitude(vector)))


def is_function_vector(name: str | Element | Cell | Indexed, registry: Registry) -> bool:
    """Whether unknown `name` is a vector of unknown functions, ``X =
    kj.vector([x_1, x_2])``, with one of them in it as a function: a line
    with ``X`` in it is a differential equation's, as one with ``x_1`` is"""
    entry = registry.entries.get(name)
    if entry is None or not entry.stands:
        return False
    return any(hasattr(part := _unknowns._magnitude(item), "free_symbols") and any(
        not part.free_symbols.isdisjoint(f.args) for f in _unknowns._unknown_functions(part))
        for _, item in _matrix.elements(_unknowns._magnitude(entry.value)))


def is_condition(rel: Relation, registry: Registry) -> bool:
    """Whether `rel` is a condition of a differential equation: it has
    values of an unknown function at points, and no function itself"""
    functions = [name for name in rel.variables if is_function_variable(name, registry)]
    return bool(functions) and all(_calls_only(rel, name) for name in functions)


def called_only(tree: ast.AST, name: str, variable: str | tuple[str, ...] | None = None) -> bool:
    """Whether every use of `name` in code `tree` calls it at a point,
    ``T(t_0)``, or is in ``kj.at(...)`` or ``kj.Integral(...)``: it's
    taken at points, not as a function

    :param variable: the name of the function's variable, or a tuple of
        its variables' names: ``T(t)`` is the function itself, not
        a point
    """
    def visit(node, inside_at):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == name:
                if variable is not None and not inside_at and _itself(node, variable):
                    return False
                return all(visit(arg, inside_at) for arg in [*node.args, *node.keywords])
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("at", "Integral"):
                inside_at = True
        if isinstance(node, ast.Name) and node.id == name and not inside_at:
            return False
        return all(visit(child, inside_at) for child in ast.iter_child_nodes(node))

    return visit(tree, False)


def at_values(tree: ast.AST, name: str, variables: tuple[str, ...]) -> bool:
    """Whether code `tree` takes function `name` of several `variables` at a
    value of each, ``T(t=t_1, x=L)``, rather than for every value of one"""
    given = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        points = [(kw.arg, kw.value) for kw in node.keywords]
        if isinstance(node.func, ast.Name) and node.func.id == name:
            points += zip(variables, node.args)
        elif not (isinstance(node.func, ast.Attribute) and node.func.attr == "at"):
            continue
        given.update(v for v, value in points if not (isinstance(value, ast.Name) and value.id == v))
    return set(variables) <= given


def _itself(call, variable) -> bool:
    """Whether `call` is ``T(t)`` or ``T(t=t)`` (``T(t, x)``), its
    function's variable `variable` (a tuple of their names) its point:
    the function itself"""
    names = variable if isinstance(variable, tuple) else (variable,)
    given = dict(zip(names, call.args))
    for keyword in call.keywords:
        if keyword.arg is None or keyword.arg in given:
            return False
        given[keyword.arg] = keyword.value
    return (len(call.args) + len(call.keywords) == len(names) and set(given) == set(names)
            and all(isinstance(given[n], ast.Name) and given[n].id == n for n in names))


def function_variable_name(name: str, registry: Registry) -> str | tuple[str, str]:
    """The name of the variable unknown function `name` is a function of"""
    entry = registry.entries.get(name)
    if entry is None or not _calculus.is_function(entry.value):
        return None
    names = tuple(str(_unknowns._magnitude(v)) for v in _calculus.function_variables(entry.value))
    return names[0] if len(names) == 1 else names


def _order(rel, name) -> int:
    """The highest order of unknown function `name`'s derivatives in
    `rel`'s residual, with derivatives of products worked out
    (``d(r*dT/dr)/dr`` is second order)"""
    import sympy

    applied = rel.symbols[name][0]
    residual = sympy.sympify(rel.residual).doit()
    orders = [d.derivative_count for d in residual.atoms(sympy.Derivative) if d.expr == applied]
    return max(orders, default=0)


def _function_groups(relations, registry):
    """``(groups, waiting, unsolvable)``: each unknown function's
    :class:`_Group`, the system it's solved in (functions whose
    differential equations hold each other are one system); the relations
    of functions still short of differential equations, which wait for
    them; and a :class:`Block` for each system whose equations can't be
    solved, saying why"""
    functions = list(dict.fromkeys(v for rel in relations for v in rel.variables if is_function_variable(v, registry)))
    if not functions:
        return {}, set(), []
    # a relation that uses a function as a function, not at points, is a differential equation
    odes = [rel for rel in relations if any(v in functions and not _calls_only(rel, v) for v in rel.variables)]
    parent = {name: name for name in functions}

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for rel in odes:
        linked = [v for v in rel.variables if v in parent and not _calls_only(rel, v)]
        for other in linked[1:]:
            parent[root(other)] = root(linked[0])
    systems = {}
    for name in functions:
        systems.setdefault(root(name), []).append(name)
    groups, waiting, unsolvable = {}, set(), []
    for names in systems.values():
        mine = [rel for rel in relations if any(v in names for v in rel.variables)]
        equations = [rel for rel in odes if any(v in names and not _calls_only(rel, v) for v in rel.variables)]
        if len(equations) < len(names):
            waiting.update(mine)  # one for each function, still to come
            continue
        listed = _join([f"${name_latex(n)}$" for n in names])
        others = [v for rel in equations for v in dict.fromkeys(rel.variables) if is_open(v, registry) and v not in names]
        others = list(dict.fromkeys(others))
        note, along = None, ()
        of = {tuple(_unknowns._magnitude(v) for v in _calculus.function_variables(registry.entries[n].value))
              for n in names}
        partial = any(len(symbols) > 1 for symbols in of)
        if not partial and any(is_function_variable(v, registry)
                               and len(_calculus.function_variables(registry.entries[v].value)) > 1 for v in others):
            waiting.update(mine)  # q_s = h*(T(t, x=0) - T_inf): after T
            continue
        if len(equations) > len(names):
            note = (f"{references(equations)} are more differential equations than unknown functions ({listed}): "
                    "one is needed for each")
        elif any(is_function_variable(v, registry) for v in others):
            note = (f"{references(equations)} use another unknown function's value at a point, which a "
                    "system isn't solved with yet")
        elif len(of) > 1:
            note = f"{listed} are functions of different variables, which a system isn't solved with yet"
        elif (bad := next((rel for rel in equations if rel.residual is None), None)) is not None:
            note = f"{bad.reference()} can't be worked out with symbols (a function call, or units that don't match)"
        elif (held := {rel: found for rel in equations if (found := _held_in_integrals(rel, names))}):
            note = _integral_note(held, names)
        elif partial:
            try:
                orders, along = _partial_orders(names, equations)
            except _pde.NotSolved as why:
                note = str(why)
            # an unknown in a condition, such as h, is found with them
            others += [v for rel in mine if rel not in equations and not _at_points_only(rel, names)
                       for v in rel.variables if v not in names and v not in others and is_open(v, registry)
                       and not is_function_variable(v, registry)]
        else:
            orders = {n: max((_order(rel, n) for rel in equations if n in rel.symbols), default=0) for n in names}
            # equations with no derivative give the functions with none
            flat = [n for n in names if orders[n] == 0]
            plain = [rel for rel in equations if not _has_derivative(rel)]
            if len(plain) < len(flat):
                which = _join([f"${name_latex(n)}$" for n in flat])
                there = references(plain) if plain else "none"
                note = (f"{which} {'has' if len(flat) == 1 else 'have'} no derivative in {references(equations)}: "
                        f"each needs an equation with no derivative to give it, and of those there's {there}")
            elif len(plain) > len(flat):
                verb = "has" if len(plain) == 1 else "have"
                if flat:
                    which = _join([f"${name_latex(n)}$" for n in flat])
                    note = f"{references(plain)} {verb} no derivative, more of them than functions with none ({which})"
                else:
                    note = (f"{references(plain)} {verb} no derivative but ties functions that have one: "
                            "a constraint like that isn't solved yet")
        if note is not None:
            # said once, when its differential equations are entered
            block = Block(equations, list(names), note=note)
            block.key = (frozenset(equations), frozenset(names), frozenset())
            unsolvable.append(block)
            waiting.update(mine)
            continue
        group = _Group(list(names), equations, orders, others, along)
        for name in names:
            groups[name] = group
    return groups, waiting, unsolvable


def _held_in_integrals(rel, names) -> list:
    """The integrals in `rel`'s residual that hold one of the unknown
    functions `names`, ``kj.Integral(T(s), (s, t_0, t))``: with one,
    `rel` is an integral equation

    sympy doesn't say it can't solve one. ``dsolve`` takes an integral of
    T from a to b for ``T*(b - a)``, and ``solve`` gives ``y(t)`` as an
    expression with ``y`` still in its integral.
    """
    import sympy

    def held(expression):
        return [i for i in expression.atoms(sympy.Integral)
                if any(f.func.__name__ in names for f in _unknowns._unknown_functions(i))]

    residual = sympy.sympify(rel.residual)
    # the derivative of an integral up to t is the function itself, with no integral left
    return held(residual) and held(residual.doit())


def _integral_note(held, names) -> str:
    """Why a system with integral equations isn't solved, and how to write
    it so that it is, when each integral is one value

    :param held: each integral equation, and its integrals that hold the
        system's functions `names`
    """
    integrals = [i for found in held.values() for i in found]
    inside = {f.func.__name__: f for i in integrals for f in _unknowns._unknown_functions(i)}
    functions = _join([f"${name_latex(n)}$" for n in names if n in inside])
    where = references(list(held))
    note = (f"{where} {'has' if len(held) == 1 else 'have'} {functions} inside an integral: an integral equation "
            "isn't solved yet")
    variables = {_unknowns._magnitude(v) for f in inside.values() for v in _calculus._variables_of(f.func)}
    if any(i.free_symbols & variables for i in integrals):
        return note  # up to t, or with t in what's integrated: a function of t
    if len(set(integrals)) == 1:
        return (f"{note}. The integral's limits are fixed, so it's a single value: give it a name of its own first, "
                f"`I = kj.Integral(...)` on a line before, and use the name in {where}")
    return (f"{note}. The integrals' limits are fixed, so each is a single value: give each a name of its own first, "
            f"`I = kj.Integral(...)` on a line before, and use the names in {where}")


def _partial_orders(names, equations) -> tuple[dict, tuple]:
    """``(orders, along)``: how many conditions each of functions `names`
    of two or three variables needs, from their partial differential
    equations: three for the one that's solved for, four for a steady
    field, or five for a field that changes with time, and none for one
    given in terms of it; and the names of the variables it's solved along
    and across

    :raises pde.NotSolved: if the equations aren't of a kind that's solved
    """
    calls = {rel.symbols[n][0]: n for rel in equations for n in names if n in rel.symbols}
    call, equation, _ = _pde.reduced([(rel.residual, rel.reference()) for rel in equations], list(calls))
    count, places = 3, (0, 1)
    if len(call.args) == 3:
        along, across = _field_time.check(equation, call, references(equations))
        count, places = 5, (along, *across)
    elif _field.is_one(equation, call):
        _field.check(equation, call, references(equations))
        count = 4
    else:
        places = _pde.orders(equation, call, references(equations))
    return {n: count if n == calls[call] else 0 for n in names}, tuple(str(call.args[i]) for i in places)


def _short_of_conditions(groups, relations, registry) -> set:
    """The relations that wait for a partial differential equation's
    conditions: those that take its function at a point, while there are
    fewer than three that determine it. The registry says what it still
    needs, with an unknown in them too: what that one is found from."""
    waiting = set()
    for group in {id(g): g for g in groups.values() if g.partial}.values():
        mine = [rel for rel in relations if rel not in group.odes and any(v in group.names for v in rel.variables)]
        points = [rel for rel in mine if _at_points_only(rel, group.names)]
        have = len(mine) - len(points)
        name = group.constants[0].function
        f, t, x, *more = (f"${name_latex(n)}$" for n in (name, *group.partial))
        if have >= (count := len(group.constants)):
            if len(points) < len(group.scalars):
                others = _join([f"${name_latex(n)}$" for n in group.scalars])
                registry.needs[name] = (
                    f"with {others} unknown too, it takes an equation more for each unknown, such as what {f} is at one "
                    f"{_join([t, x, *more])}")
            continue
        waiting.update(points)
        registry.needs[name] = (
            f"its partial differential equation needs {count} conditions and has {have or 'none'}: " + (
                f"{f} at the start of {t}, for every {x} and {more[0]}, and one at each end of {x} and of {more[0]}, "
                f"for every {t}" if more else
                f"one at each end of {t}, for every {x}, and one at each end of {x}, for every {t}" if count == 4 else
                f"{f} at the start of {t}, for every {x}, and one at each end of {x}, for every {t}"))
        unread = [rel for rel in points if rel.residual is None]
        if any(all(v in group.names or not is_open(v, registry) for v in rel.variables)
               for rel in points if rel not in unread):
            registry.needs[name] += f". One that gives {f} at a single point isn't one of them"
        if unread:
            registry.needs[name] += (
                f". {references(unread).capitalize()} {'is' if len(unread) == 1 else 'are'}n't counted: "
                + ("a temperature in °C or °F can't be raised to a power, so write `.to('K')` after it"
                   if any(map(_raises_a_temperature, unread)) else
                   "it can't be worked out with symbols (a function call, or units that don't match)"))
    return waiting


def _raises_a_temperature(rel) -> bool:
    """Whether `rel` has a value in °C or °F raised to a power"""
    offset = {name for name, value in rel.bindings.items() if not getattr(value, "_is_multiplicative", True)}
    return any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)
               and any(isinstance(part, ast.Name) and part.id in offset for part in ast.walk(node.left))
               for side in (rel.lhs, rel.rhs) if side is not None for node in ast.walk(side))


def _at_points_only(rel, names) -> bool:
    """Whether `rel` takes one of functions `names` of two variables, and at
    values of both (``T(t=t_1, x=0*m) == T_1``): it isn't one of the
    conditions that determine the function"""
    names = [n for n in rel.symbols if n in names]
    if not names or rel.residual is None:
        return bool(names)
    import sympy

    symbols = {s for n in names for s in rel.symbols[n][0].args}
    return not sympy.sympify(rel.residual).free_symbols & symbols


def _is_reading(rel, names) -> bool:
    """Whether `rel`, solved with a partial differential equation of
    functions `names`, isn't one of its conditions but what an unknown in
    them is found from: a temperature measured at one time and place"""
    return not any(n in rel.symbols for n in names) or _at_points_only(rel, names)


def _has_derivative(rel) -> bool:
    """Whether `rel`'s residual has a derivative in it"""
    import sympy

    return bool(sympy.sympify(rel.residual).atoms(sympy.Derivative))


def _expanded(rel, registry, groups) -> list:
    """`rel`'s unknowns for the matching: an unknown function's system's
    constants (:class:`_Constant`) and its equations' other unknowns in
    its place"""
    found = []
    for v in dict.fromkeys(rel.variables):
        if not is_open(v, registry):
            continue
        group = groups.get(v)
        if group is None:
            found.append(v)
        else:
            found.extend(group.constants)
            found.extend(group.scalars)
    return list(dict.fromkeys(found))


def _matching(relations, adjacency):
    """A maximum matching of relations to variables (augmenting paths),
    in the order given, so the same system always matches the same way"""
    match_var = {}
    match_rel = {}

    def augment(rel, seen):
        for var in adjacency[rel]:
            if var in seen:
                continue
            seen.add(var)
            if var not in match_var or augment(match_var[var], seen):
                match_var[var] = rel
                match_rel[rel] = var
                return True
        return False

    for rel in relations:
        augment(rel, set())
    return match_rel, match_var


def _strong_components(nodes, edges):
    """Tarjan's strongly connected components of the graph `edges`, each
    after the ones it reaches: a relation after those it needs"""
    index = {}
    low = {}
    stack = []
    on_stack = set()
    found = []
    counter = [0]

    def visit(start):
        work = [(start, iter(edges[start]))]
        index[start] = low[start] = counter[0]
        counter[0] += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, children = work[-1]
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter[0]
                    counter[0] += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(edges[child])))
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    component = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                        if member is node:
                            break
                    found.append(component)

    for node in nodes:
        if node not in index:
            visit(node)
    return found


def decompose(relations: list[Relation], registry: Registry,
              adjacency: dict[Relation, Any] | None = None) -> tuple[list[Block], list[Block], list[Relation]]:
    """``(over, square, checks)``: the blocks of the part with more
    equations than unknowns, those of the part with as many, each in the
    order they can be solved, and the relations of the first part left
    over to check

    The part with more unknowns than equations is left out: its unknowns
    stay unknown.
    """
    if adjacency is None:
        adjacency = {rel: [v for v in dict.fromkeys(rel.variables) if is_open(v, registry)] for rel in relations}
    match_rel, match_var = _matching(relations, adjacency)
    users = {}
    for rel in relations:
        for var in adjacency[rel]:
            users.setdefault(var, []).append(rel)
    # rows reachable from an unmatched relation: more equations than unknowns
    over_rels, over_vars = set(), set()
    queue = [rel for rel in relations if rel not in match_rel]
    over_rels.update(queue)
    while queue:
        rel = queue.pop()
        for var in adjacency[rel]:
            if var in over_vars:
                continue
            over_vars.add(var)
            partner = match_var.get(var)
            if partner is not None and partner not in over_rels:
                over_rels.add(partner)
                queue.append(partner)
    # columns reachable from an unmatched variable: more unknowns
    under_rels, under_vars = set(), set()
    queue = [var for var in users if var not in match_var]
    under_vars.update(queue)
    while queue:
        var = queue.pop()
        for rel in users.get(var, ()):
            if rel in under_rels:
                continue
            under_rels.add(rel)
            partner = match_rel.get(rel)
            if partner is not None and partner not in under_vars:
                under_vars.add(partner)
                queue.append(partner)

    def blocks(chosen):
        chosen = [rel for rel in relations if rel in chosen and rel in match_rel]
        member = set(chosen)
        edges = {
            rel: [match_var[v] for v in adjacency[rel]
                  if v != match_rel[rel] and match_var.get(v) in member]
            for rel in chosen
        }
        found = []
        for component in _strong_components(chosen, edges):
            component = sorted(component, key=relations.index)
            mine = {match_rel[rel] for rel in component}
            order = [v for rel in component for v in adjacency[rel] if v in mine]
            found.append(Block(component, list(dict.fromkeys(order))))
        return found

    square = set(relations) - over_rels - under_rels
    checks = [rel for rel in relations if rel in over_rels and rel not in match_rel]
    return blocks(over_rels - under_rels), blocks(square), checks


def _can_be_complex(name, registry) -> bool:
    """Whether unknown `name`, or a constant of an unknown function's,
    can be a complex number"""
    if isinstance(name, _Constant):
        return _is_complex_function(name.function, registry)
    entry = registry.entries.get(name.base if isinstance(name, Element) else name)
    declared = entry and (entry.declaration or _unknowns.declaration(entry.value))
    return declared is not None and declared.complex


def _of_complex_numbers(rel, registry) -> bool:
    """Whether `rel` is an equation of complex numbers, which holds for
    both their parts: ``abs(z) == r`` isn't, for a complex ``z``"""
    of_one = any(_can_be_complex(name, registry) for name in rel.variables if is_open(name, registry))
    if rel.residual is None:
        return of_one
    import sympy

    expression = sympy.sympify(rel.residual)
    return (of_one or expression.has(sympy.I)) and not _complex.is_real(expression)


def decomposed(relations: list[Relation], registry: Registry,
               adjacency: dict[Relation, Any]) -> tuple[list[Block], list[Block], list[Relation]]:
    """:func:`decompose`, with a complex unknown counted as the two real
    numbers it is, and an equation of complex numbers as the two it
    gives. One such equation gives two real unknowns, or one complex
    one; the real part of an unknown alone doesn't give it."""
    twice = {rel: _of_complex_numbers(rel, registry) for rel in relations}
    if not any(twice.values()) and not any(_can_be_complex(v, registry) for found in adjacency.values() for v in found):
        return decompose(relations, registry, adjacency)

    def parts(item, both):
        return [_Part(item, k) for k in range(1 + both)]

    apart = {part: [p for v in adjacency[rel] for p in parts(v, _can_be_complex(v, registry))]
             for rel in relations for part in parts(rel, twice[rel])}
    over, square, checks = decompose(list(apart), registry, apart)
    used = set()
    for block in over + square:
        block.relations = list(dict.fromkeys(part.of for part in block.relations))
        block.variables = list(dict.fromkeys(part.of for part in block.variables))
        used.update(block.relations)
    # (an equation with one part used isn't left over: solving with it uses both)
    return over, square, [rel for rel in dict.fromkeys(part.of for part in checks) if rel not in used]


# ---------------------------------------------------------------- solving


def solve(registry: Registry, namespace: dict[str, Any], method: str = "auto", cell: CellRef | None = None,
          add_column: Callable | None = None, fits: bool = True) -> list:
    """Solve what the registry's relations can give: the blocks tried,
    solved or not, in order. Solved values are written to the namespace
    or their tables, and the registry keeps where they came from
    (:class:`Solved`)

    A block already tried and not solved isn't tried again until its
    relations, or the values they use, change.

    :param add_column: ``add_column(name, value, index)`` adds a column
        for an element of an undefined name (``cp[3]``) to be stored in,
        as an assignment would, and gives it, or ``None``
    :param fits: whether unknowns are fitted to the equations marked
        ``#[fit]`` now. A cell waits until its last statement, so that
        every measurement in it is there.
    """
    relations = [part for rel in active(registry, namespace) for part in expand(rel, namespace)]
    registry.needs = {}
    if not relations:
        return []
    groups, waiting, unsolvable = _function_groups(relations, registry)
    odes = {rel for group in groups.values() for rel in group.odes}
    waiting |= _short_of_conditions(groups, relations, registry)
    relations = [rel for rel in relations if rel not in waiting and rel not in odes]
    # the matching takes the conditions first, and a value at a point only for what they leave
    # and an equation that holds exactly before one that's fitted
    partial = {name for name, group in groups.items() if group.partial}
    relations.sort(key=lambda rel: (rel.fit, _at_points_only(rel, partial)))
    adjacency = {rel: _expanded(rel, registry, groups) for rel in relations}
    _fitted_together(relations, adjacency)
    over, square, checks = decomposed(relations, registry, adjacency)
    for block in over + square:
        _function_block(block, groups)
    checks = _fits(over + square, checks, registry)
    square = _plain_systems(groups, over + square) + square
    known = {}
    tried = []
    for block in unsolvable:
        if block.key not in registry.failed:
            registry.failed[block.key] = block.note
            tried.append(block)
    for group, group_checks in ((over, checks), (square, [])):
        solved_here = {}
        for block in group:
            uses = {v for rel in block.relations for v in rel.variables} - set(block.variables)
            key = (frozenset(rel.whole for rel in block.relations), frozenset(block.variables),
                   frozenset((v, id(_known_value(v, namespace, known))) for v in uses))
            if any(is_open(v, registry) and v not in known for v in uses):
                continue  # a block it needs wasn't solved
            if block.fits and not fits:
                continue  # more measurements can follow
            if key in registry.failed:
                continue
            block.key = key
            # the values tried have no uncertainty: the solution's is found after
            with _sources.capturing() as block.records, _uncertainty.untracked(), _uncertainty.trials():
                _solve_block(block, namespace, registry, known, method)
            with _sources.capturing() as again:
                _follow_uncertainty(block, namespace, registry, known)
            # solving again for the uncertainty isn't what gave the solution
            block.records += [record for record in again if not _sources.is_software(record)]
            if block.values and block.group is None:
                for rel in block.relations:
                    with answer(rel.whole.cell, rel.line):
                        _evaluate(rel, namespace, registry, known, block.values)
            tried.append(block)
            if block.solved:
                known.update(block.values)
                solved_here.update(block.values)
            else:
                registry.failed[key] = block.note
        if group_checks and solved_here:
            conflict = _check(group_checks, namespace, registry, known)
            last = next(b for b in reversed(tried) if b.solved)
            if conflict is None:
                last.checks = [rel for rel in group_checks if all(not is_open(v, registry) or v in known
                                                                    for v in rel.variables)]
            else:
                for name in solved_here:
                    known.pop(name, None)
                for block in tried:
                    if block in group:
                        block.values, block.note = {}, conflict
                        registry.failed[block.key] = conflict
    tried = _gathered(tried, registry, namespace, known)
    for block in tried:
        if block.solved:
            _write(block, namespace, registry, known, cell, add_column)
    _give_vectors(registry, namespace, known, cell)
    return tried


def _give_vectors(registry, namespace, known, cell):
    """Give each vector of unknown functions its value, once everything
    it's made of has one: the vector of their solutions, made as its line
    makes it (:attr:`Relation.stands`). The report doesn't list it: it has
    the functions."""
    for rel in list(registry.relations):
        if not rel.stands or rel.closed or rel.target not in registry.entries:
            continue
        others = [v for v in rel.variables if v != rel.target]
        if any(is_open(v, registry) or current(v, namespace) is _MISSING for v in others):
            continue
        try:
            value = _made_again(rel, namespace)
        except Exception as error:
            logger.debug("%s isn't made of its functions' solutions: %s", rel.target, error, exc_info=True)
            continue
        if _unknowns.contains_unknown(value):
            continue
        methods = {solved.method for v in others if (solved := registry.solved.get(v)) is not None}
        method = "numeric" if "numeric" in methods else next(iter(methods), "symbolic")
        _write(Block([rel], [rel.target], {rel.target: value}, method), namespace, registry, known, cell)


@contextlib.contextmanager
def first_warnings() -> Iterator[None]:
    """Give the first warning of each place that warns inside a ``with``:
    a line can be worked out for several designs"""
    with warnings.catch_warnings(record=True) as caught:
        yield
    places = {}
    for given in caught:
        places.setdefault((given.category, given.filename, given.lineno), given)
    for given in places.values():
        warnings.warn_explicit(given.message, given.category, given.filename, given.lineno)


@contextlib.contextmanager
def answer(cell: CellRef | None, line: int | None) -> Iterator[None]:
    """Work out in a ``with`` what's on `line` of `cell` with the values
    found, so that a formula or a property lookup outside its range there
    says so: the values tried on the way didn't
    (:func:`~kilojoule._uncertainty._core.trials`). An error is left for
    the lines that show it.

    The warning is at that line. A cell that shows a line with the values
    says it there, and once (:mod:`kilojoule._warnings`).
    """
    import numpy as np

    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        try:
            yield
        except Warning:
            raise  # the notebook has warnings raised
        except Exception as error:
            logger.debug("line %s couldn't be worked out with what was found: %s", line, error)
    in_cell = cell is not None and cell.noun == "line" and cell.count is not None and line is not None
    for given in caught:
        place = given.filename, given.lineno
        if in_cell and place[0] in ("<solver>", "<optimizer>"):
            place = f"Cell In[{cell.count}]", line
        warnings.warn_explicit(given.message, given.category, *place)


def _function_block(block, groups):
    """A block that determines an unknown function's constants
    (:class:`_Constant`) solves its system: its variables are the
    functions, and its first relations their differential equations. A
    system whose functions have no derivatives has no constants: a
    relation of it in the block says it's there."""
    functions = [v.function for v in block.variables if isinstance(v, _Constant)]
    functions += [v for rel in block.relations for v in rel.variables if v in groups and not groups[v].constants]
    if not functions:
        return
    systems = list({id(groups[f]): groups[f] for f in functions}.values())
    others = [v for v in block.variables if not isinstance(v, _Constant)]
    block.variables = list(dict.fromkeys([n for g in systems for n in g.names] + others))
    block.relations = [rel for group in systems for rel in group.odes] + block.relations
    block.group = systems


def _plain_systems(groups, blocks) -> list:
    """A block for each system with nothing to find but its functions:
    no derivatives, so no constants, and no other unknowns; it needs no
    conditions, so no block has it yet"""
    found = []
    have = {id(g) for block in blocks for g in (block.group or ())}
    for group in {id(g): g for g in groups.values()}.values():
        if group.constants or group.scalars or id(group) in have:
            continue
        block = Block(list(group.odes), list(group.names))
        block.group = [group]
        found.append(block)
    return found


def _fitted_together(relations, adjacency):
    """Give each equation to fit (``#[fit]``) the unknowns of all those it
    shares one with, in `adjacency`: the matching then puts them in one
    block, fitted together, and doesn't find one unknown from the first
    and the next from the second"""
    together = []  # [(unknowns, relations)]
    for rel in relations:
        if not rel.fit:
            continue
        mine = list(adjacency[rel])
        joined = [group for group in together if set(group[0]) & set(mine)]
        together = [group for group in together if group not in joined]
        together.append((list(dict.fromkeys([v for group in joined for v in group[0]] + mine)),
                         [r for group in joined for r in group[1]] + [rel]))
    for variables, fitted in together:
        for rel in fitted:
            adjacency[rel] = list(variables)


def _fits(blocks, checks, registry) -> list:
    """Give each block that has an equation to fit (``#[fit]``) all of
    them that have its unknowns alone (:attr:`Block.fits`): the matching
    gave it as many as it has unknowns for, and left the others to be
    checked. They join its relations. Returns `checks` less those."""
    left = list(checks)
    for block in blocks:
        mine = [rel for rel in block.relations if rel.fit]
        if not mine:
            continue
        variables = set(block.variables)
        more = [rel for rel in left
                if rel.fit and all(not is_open(v, registry) or v in variables for v in rel.variables)]
        block.fits = mine + more
        block.relations = block.relations + more
        taken = {id(rel) for rel in more}
        left = [rel for rel in left if id(rel) not in taken]
    return left


def _check(relations, namespace, registry, known):
    """``None`` if each relation holds with the values solved, else why
    not"""
    from .. import display

    for rel in relations:
        if rel.fit or any(is_open(v, registry) and v not in known for v in rel.variables):
            continue  # (a measurement that nothing is fitted to is shown beside the solution)
        try:
            with _uncertainty.trials():
                lhs, rhs = _evaluate(rel, namespace, registry, known, {})
            difference, size = _sized(lhs, rhs)
            difference = abs(difference)
        except Exception as error:
            return f"{rel.reference()} couldn't be checked: {error}"
        if difference > display.check_tolerance * size and difference > 1e-12:
            return (f"{rel.reference()} doesn't hold with that solution: there are more equations than "
                    "unknowns, and they disagree. To fit the unknowns to measurements, mark each "
                    "measurement's line `#[fit]`, or, for lists of them, add `--fit` to the cell's first line")
    return None


def _solve_block(block, namespace, registry, known, method):
    """Solve `block`, filling in its `values` and `method`, or its
    `note` saying why it isn't solved"""
    variables = [_variable(name, registry) for name in block.variables]
    if any(v is None for v in variables):
        block.note = "an unknown went away"
        return
    block.unknowns = variables
    # a #[solve=METHOD] marker on one of its equations
    asked = {}
    for rel in block.relations:
        if rel.method is not None:
            asked.setdefault(rel.method, []).append(rel)
    if len(asked) > 1:
        block.note = "its equations ask for different methods: " + _join(
            [f"`solve={m}` on {references(rels)}" for m, rels in asked.items()])
        return
    if asked:
        method = next(iter(asked))
    linear = any(isinstance(name, Element) for name in block.variables)
    symbolic, numeric = _linear if linear else _symbolic, _numeric
    if block.group is not None:
        if len(block.group) > 1:
            block.note = ("its conditions tie unknown functions " + _join(
                [f"${name_latex(n)}$" for g in block.group for n in g.names])
                          + " together, whose differential equations are apart, which the solver doesn't do yet")
            return
        symbolic, numeric = _dsolve, _shoot
        if block.group[0].partial or block.fits:
            solved = _march if block.group[0].partial else _fit_functions
            values, block.note = solved(block, variables, namespace, registry, known, method)
            if values is not None:
                block.values = values
                _add_steps(block, namespace, registry, known)
            return
    elif block.fits:
        values, block.note = _fit_values(block, variables, namespace, registry, known)
        if values is not None:
            block.values, block.method = values, "numeric"
        return
    reasons = []
    if method in ("auto", "symbolic"):
        values, reason = symbolic(block, variables, namespace, registry, known)
        if values is not None:
            block.values, block.method = values, block.method or "symbolic"
            block.note = reason
            _add_steps(block, namespace, registry, known)
            return
        reasons.append(reason)
        if method == "symbolic" or isinstance(reason, _Exact):
            block.note = reason
            return
    values, reason = numeric(block, variables, namespace, registry, known)
    if values is not None:
        block.values, block.method, block.note = values, "numeric", reason
        _add_steps(block, namespace, registry, known)
        return
    if isinstance(reason, _Exact) or not reasons or reasons[0] is None:
        block.note = reason
    else:
        block.note = f"{reasons[0]}; {reason}"


def _wants_steps(block) -> bool:
    """Whether solved `block`'s symbolic steps are worked out: one of its
    equations' lines shows its symbolic stage in detail (``#[show=S]``), or
    the ``display.show`` setting does. With the setting, they're worked out
    for a line that says otherwise too: the report leaves them out, and a
    later integral of the solved function can still be written in symbols."""
    from .. import display

    return "s" in display.default_details() or any("s" in (rel.details or "") for rel in block.relations)


def _add_steps(block, namespace, registry, known):
    """Give solved `block` the steps of its solution in symbols,
    if it has calculus in it and they can be written: a differential
    equation solved symbolically, whose solved functions get their forms
    in symbols too, or equations with an integral"""
    if not _wants_steps(block):
        return
    if block.group is not None:
        if block.method != "symbolic":
            return
        if any(rel.index is not None and not rel.fit for rel in block.relations):
            # an equation of vectors: its steps would be those of each element's equation
            # (a fitted one with an index is a measurement, which the steps leave out)
            block.no_steps = ("the steps of an equation written with vectors aren't shown: each element's "
                              "equation, written out, has them")
            return
    elif not any("Integral" in rel.source for rel in block.relations):
        return
    from . import exact_steps, steps

    # an integral can have no antiderivative, and sympy can be long in finding that out
    limit = steps_time_limit if block.group is not None else time_limit

    def timed(work):
        return _timed(work, limit)

    try:
        if block.group is not None:
            of = exact_steps.partial_steps if block.group[0].partial else steps.function_steps
            block.steps = of(block, namespace, registry, known, block.values, timed)
        else:
            block.steps = steps.equation_steps(block, namespace, registry, known, block.values, timed)
    except steps.OutOfTime as why:
        logger.debug("the steps of %s ran out of time: %s", block.variables, why)
        block.no_steps = (f"its steps took longer than {limit:g} s and are left out" if block.group is not None
                          else f"no steps found within {limit:g} s")
        return
    except steps.NotWritten as why:
        logger.debug("the steps of %s aren't written: %s", block.variables, why)
        return
    except Exception:
        # a fault in writing them: the report gives the solution, and the cell goes on
        logger.debug("the steps of %s couldn't be written", block.variables, exc_info=True)
        return
    for name, form in block.steps.forms.items():
        block.values[name].form = form
    if not block.steps.rows:
        block.steps = None
    elif block.group is None:
        _sources.record_software("SymPy", "integrals")


def _known_value(name, namespace, known):
    value = known.get(name, _MISSING)
    if value is _MISSING:
        value = current(name, namespace)
    return value


def _symbolic(block, variables, namespace, registry, known):
    """``(values, note)``: the block's solution worked out with sympy, or
    ``(None, why not)``"""
    import sympy

    residuals = []
    for rel in block.relations:
        expression, reason = _substituted(rel, block.variables, namespace, known)
        if expression is None:
            return None, reason
        residuals.append(expression)
    symbols = [v.symbol for v in variables]
    outcome = _timed(lambda: {"solutions": _solutions(residuals, symbols, [v.complex for v in variables])})
    if outcome is None:
        return None, f"no symbolic solution within {time_limit:g} s"
    if "error" in outcome:
        return None, "sympy found no symbolic solution"
    values, note = _choose(variables, outcome["solutions"])
    if values is None:
        if isinstance(note, _NotReal) and _are_polynomials(residuals, symbols):
            note = _Exact(note)  # sympy has them all: there's no real one to look for
        return None, note
    _sources.record_software("SymPy", "solving equations")
    return {v.name: v.quantity(x) for v, x in zip(variables, values)}, note


def _solutions(residuals, symbols, are_complex) -> list:
    """``sympy.solve``'s solutions, each a dict, of `residuals` for
    `symbols`. Where some of them are complex and some aren't
    (`are_complex`), or an equation is of real numbers (``abs(z) - r``),
    they're solved for the real numbers they come to: sympy would take
    every symbol as complex."""
    import sympy

    def solved(residuals, symbols):
        return sympy.solve(residuals, symbols, dict=True, **_floats(residuals))

    if not any(are_complex) and not any(r.has(sympy.I) for r in residuals):
        return solved(residuals, symbols)
    real = [_complex.is_real(r) for r in residuals]
    if all(are_complex) and not any(real) or 2*len(real) - sum(real) != len(symbols) + sum(are_complex):
        return solved(residuals, symbols)
    parts = {s: _complex.with_parts(s) if both else 2*(sympy.Dummy(str(s), real=True),)
             for s, both in zip(symbols, are_complex)}
    apart = []
    for residual, is_real in zip(residuals, real):
        across, up = residual.xreplace({s: found[0] for s, found in parts.items()}).as_real_imag()
        apart += [across] if is_real else [across, up]
    return [{s: whole.subs(solution) for s, (whole, *_) in parts.items()}
            for solution in solved(apart, [p for _, *found in parts.values() for p in found])
            if all(p in solution for _, *found in parts.values() for p in found)]


def _are_polynomials(residuals, symbols) -> bool:
    """Whether equations `residuals` are polynomials in `symbols`, or
    fractions of them"""
    import sympy

    return all(sympy.fraction(sympy.together(r))[0].is_polynomial(*symbols) for r in residuals)


def _linear(block, variables, namespace, registry, known):
    """``(values, note)``: the solution of a block with a vector's
    elements, by elimination where its equations are linear, else as
    :func:`_symbolic` gives it; or ``(None, why not)``"""
    import numpy as np
    import sympy

    residuals = []
    for rel in block.relations:
        expression, reason = _substituted(rel, block.variables, namespace, known)
        if expression is None:
            return None, reason
        residuals.append(expression)
    symbols = [v.symbol for v in variables]
    kind = complex if any(v.complex for v in variables) else float
    try:
        matrix, constants = sympy.linear_eq_to_matrix(residuals, symbols)
        a = np.array(matrix.tolist(), dtype=kind)
        b = np.array(constants.tolist(), dtype=kind)[:, 0]
    except (ValueError, TypeError):  # sympy's NonlinearError, or a symbol left
        if len(variables) > 4:
            return None, "its equations aren't linear"
        return _symbolic(block, variables, namespace, registry, known)
    # in base units a row of forces and one of moments, or displacements
    # in mm and rotations, differ in size: scaled before the matrix is judged
    rows = np.max(np.abs(a), axis=1)
    columns = np.max(np.abs(a), axis=0)
    if not (np.all(rows > 0) and np.all(columns > 0)):
        return None, _Exact(_SINGULAR)
    scaled = a/rows[:, None]
    columns = np.max(np.abs(scaled), axis=0)
    scaled = scaled/columns
    if np.linalg.cond(scaled) > 1e13:
        return None, _Exact(_SINGULAR)
    x = np.linalg.solve(scaled, b/rows)
    # what's left of terms that cancel is 0
    x[np.abs(x) < 1e-14*np.max(np.abs(x), initial=0)] = 0
    values = [kind(v) for v in x/columns]
    if not all(v.complex or v.low <= value <= v.high for v, value in zip(variables, values)):
        return None, _Exact("its only solution is outside the bounds: " + _roots(variables, [values])
                            + _bounds_text(variables))
    if len(values) > 1:
        block.method = "linear"
    _sources.record_software("SymPy", "solving equations")  # the matrix, from the equations
    _sources.record_software("NumPy", "solving equations")
    return {v.name: v.quantity(value) for v, value in zip(variables, values)}, None


_SINGULAR = ("its matrix is singular: the equations have no solution, or more than one (as for a structure "
             "that isn't held in place)")


def _timed(work, limit=None):
    """``work()``'s result, a dict, worked out in a thread for at most
    `limit` seconds (`time_limit` if it isn't given): ``None`` if it took
    longer, ``{"error": ...}`` if it raised. A browser's Python (Pyodide)
    can't start threads: the work is done here, with no limit"""
    outcome = {}

    def run():
        try:
            outcome.update(work())
        except Exception as error:  # NotImplementedError and the like
            outcome["error"] = error

    thread = threading.Thread(target=run, daemon=True, name="kilojoule-solver")
    try:
        thread.start()
    except RuntimeError:  # can't start new thread
        run()
        return outcome
    thread.join(time_limit if limit is None else limit)
    if thread.is_alive():
        return None
    return outcome


def _floats(expressions) -> dict:
    """``sympy.solve``'s options for `expressions`: with an exponential,
    a logarithm or the like, their floats are kept as they are, which
    sympy otherwise turns into fractions that can keep it busy for
    minutes (``exp(-1.2303*x) == 0.6154``)"""
    import sympy
    from sympy.core.function import AppliedUndef

    for expression in expressions:
        if any(not isinstance(f, AppliedUndef) for f in expression.atoms(sympy.Function)):
            return {"rational": False}
    return {}


def _substituted(rel, names, namespace, known):
    """``(expression, None)``: `rel`'s residual with the values of its
    unknowns not among `names` put in, a solved function's closed form
    for its calls; or ``(None, why not)``"""
    import sympy

    if rel.residual is None:
        return None, f"{rel.reference()} can't be worked out with symbols (a function call, or units that don't match)"
    expression = sympy.sympify(rel.residual)
    moving = _MOVED.get() is not None  # solved again for its uncertainty, with one cause raised or lowered
    if moving:
        held = _MOVED.get()[2].get(id(rel))
        expression = expression + _moved_by(rel.changes if held is None else held)
        moving = held is None  # what a condition changes by has the values it uses in it, and its place
    substitutions = {}
    for name, (symbol, units) in rel.symbols.items():
        if name in names:
            continue
        value = _known_value(name, namespace, known)
        if value is _MISSING:
            return None, f"{name} has no value"
        if isinstance(value, _calculus.SolvedFunction):
            if not value.symbolic and len(value.symbols) == 1:
                return None, f"${name_latex(name)}$ was solved numerically"
            closed = value
            form = closed.expression + _moved_by(closed.changes) if moving else closed.expression
            expression = expression.replace(
                symbol.func, lambda *args, closed=closed, form=form: form.subs(
                    dict(zip(closed.symbols, args)), simultaneous=True))
            if not value.symbolic:
                expression = _calculus.with_derivatives(expression.doit())
            expression = _points(expression).doit()
            continue
        substitutions[symbol] = _magnitude_in(value, units)
        if moving and hasattr(value, "units"):
            substitutions[symbol] += _moved_by(_expressions.changes_of(value if units is None else value.to(units)))
    expression = expression.subs(substitutions)
    if _MOVED.get() is not None and (places := _MOVED.get()[3].get(id(rel))):
        expression = _calculus.moved(expression, [(symbol, at, _moved_by(by)) for symbol, at, by in places])
    return expression, None


class _NotReal(str):
    """Why sympy gave no solution: those it found are complex numbers"""


def _alike(a, b) -> bool:
    """Whether two numbers, real or complex, are the same to rounding"""
    return abs(a - b) <= max(1e-9 * max(abs(a), abs(b)), 1e-12)


def _choose(variables, found, name_them=True):
    """``(values, note)``: the one solution among sympy's `found` within
    the variables' bounds (the one nearest the guesses, if they were
    given), or ``(None, why not)``; a real one, unless the variables can
    be complex

    :param name_them: whether the reason names complex solutions left
        out: not those of a function's constants of integration
    """
    symbols = [v.symbol for v in variables]
    solutions = []
    rejected = []
    not_real = []
    for solution in found:
        if any(s not in solution for s in symbols):
            continue
        try:
            numbers = [complex(solution[s].evalf()) for s in symbols]
        except (TypeError, ValueError):
            continue
        if any(abs(n.imag) > 1e-9 * max(abs(n.real), 1.0) for v, n in zip(variables, numbers) if not v.complex):
            not_real.append(numbers)
            continue
        # a part that is only rounding is 0
        values = [complex(*(0.0 if abs(part) <= _complex.NOISE * abs(n) else part for part in (n.real, n.imag)))
                  if v.complex else n.real for v, n in zip(variables, numbers)]
        if all(v.complex or v.low <= x <= v.high for v, x in zip(variables, values)):
            solutions.append(values)
        else:
            rejected.append(values)
    unique = []
    for values in solutions:
        if not any(all(map(_alike, values, u)) for u in unique):
            unique.append(values)
    if not unique:
        if rejected:
            return None, _Exact("its only solutions are outside the bounds: " + _roots(variables, rejected)
                                + _bounds_text(variables))
        if not_real and name_them:
            return None, _NotReal("its solutions are complex numbers, " + _roots(variables, not_real)
                                  + ": Unknown(..., complex=True) keeps them")
        return None, "sympy found no real symbolic solution"
    note = None
    if len(unique) > 1:
        if not any(v.guessed for v in variables):
            how = "a guess or bounds, as Unknown(..., guess=...) or bounds=(low, high)"
            if any(v.complex for v in variables):
                how = "a guess, as Unknown(..., complex=True, guess=...)"
            return None, _Exact(f"it has more than one solution, {_roots(variables, unique)}: give {how}")
        chosen = min(unique, key=lambda u: _distance(variables, u))
        note = "the solution nearest the guess; also " + _roots(variables, [u for u in unique if u is not chosen])
        unique = [chosen]
    elif rejected:
        note = "also " + _roots(variables, rejected) + ", outside the bounds" + _bounds_text(variables)
    return unique[0], note


def _function_parts(block, registry):
    """``(group, parts, symbol)``: the block's system, ``(name, sympy
    function, it applied to its variable)`` for each of its functions
    (``T(t)``), and the variable's symbol"""
    group = block.group[0]
    parts = []
    for name in group.names:
        applied = _calculus.applied(registry.entries[name].value)
        parts.append((name, applied.func, applied))
    return group, parts, parts[0][2].args[0]


def _solved_function(name, registry, **how):
    from ..units import display_units

    value = registry.entries[name].value
    return _calculus.SolvedFunction(name, _calculus.function_variable(value), getattr(value, "units", None),
                                    display_units(value) or None, complex=_is_complex_function(name, registry), **how)


def _is_complex_function(name, registry) -> bool:
    """Whether unknown function `name` was declared with ``complex=True``"""
    declared = _unknowns.declaration(registry.entries[name].value)
    return declared is not None and declared.complex


def _real_functions(group, registry, relations, expressions):
    """Why the block's unknown functions aren't solved: `relations` (with
    their `expressions`) have a complex number in them, and none of the
    functions was declared complex, so what's found would be a part of
    the solution; ``None`` if there's no such reason"""
    import sympy

    if any(_is_complex_function(name, registry) for name in group.names):
        return None
    found = [rel for rel, expression in zip(relations, expressions) if expression.has(sympy.I)]
    if not found:
        return None
    names = _join([f"${name_latex(name)}$" for name in group.names])
    return _Exact(f"{references(found)} {'has' if len(found) == 1 else 'have'} a complex number in "
                  f"{'it' if len(found) == 1 else 'them'}, and {names} "
                  f"{'was' if len(group.names) == 1 else 'were'} not declared complex: Unknown(..., complex=True)")


def _eliminated(group, parts, equations):
    """``(parts, equations, forms, None)``: the system with its functions
    that have no derivative taken out: the parts and equations
    left, and those functions' forms, ``{q(t): expression}``, in the
    others (``T(t)``); or ``(.., .., .., why not)``"""
    import sympy

    flat = {name for name in group.names if group.orders[name] == 0}
    if not flat:
        return parts, equations, {}, None
    plain = [(rel, e) for rel, e in zip(group.odes, equations) if not e.atoms(sympy.Derivative)]
    rest = [e for e in equations if e.atoms(sympy.Derivative)]
    calls = [call for name, _, call in parts if name in flat]
    where = references([rel for rel, _ in plain])
    names = _join([f"${name_latex(name)}$" for name, _, _ in parts if name in flat])
    found = [e for _, e in plain]
    outcome = _timed(lambda: {"solutions": sympy.solve(found, calls, dict=True, **_floats(found))})
    if outcome is None:
        return None, None, None, f"{where} couldn't be solved for {names} within {time_limit:g} s"
    solutions = [] if "error" in outcome else [s for s in outcome["solutions"] if set(s) == set(calls)]
    if not solutions:
        return None, None, None, (f"{where} couldn't be solved for {names}: sympy can't rearrange "
                                  f"{'it' if len(plain) == 1 else 'them'}")
    if len(solutions) > 1:
        return None, None, None, f"{where} {'has' if len(plain) == 1 else 'have'} more than one solution for {names}"
    forms = solutions[0]
    rest = [sympy.sympify(e.subs(forms)).doit() for e in rest]
    return [p for p in parts if p[0] not in flat], rest, forms, None


def _dsolve(block, variables, namespace, registry, known, held=()):
    """``(values, note)``: the block's unknown functions solved with
    ``sympy.dsolve``, their conditions then giving the constants and any
    unknowns with them; or ``(None, why not)``

    :param held: those of its unknowns that are fitted to measurements
        (:func:`_fit_functions`), and not found here. Then the
        measurements are left out, and what comes back is ``((forms,
        free), note)``: each function as an expression in its variable,
        those unknowns' symbols, and the constants of integration `free`
        that the conditions don't give.
    """
    import sympy

    group, parts, symbol = _function_parts(block, registry)
    kept = {v.symbol for v in held}
    relations = [rel for rel in block.relations if not (held and rel.fit)]
    scalars = [v for v in variables if v.name not in group.names and v.symbol not in kept]
    where = references(group.odes)
    expressions = []
    for rel in relations:
        expression, reason = _substituted(rel, block.variables, namespace, known)
        if expression is None:
            return None, reason
        expressions.append(expression)
    if (reason := _real_functions(group, registry, relations, expressions)) is not None:
        return None, reason
    complex_values = any(_is_complex_function(name, registry) for name in group.names)
    equations, conditions = expressions[:len(group.odes)], expressions[len(group.odes):]
    remaining, equations, flat, reason = _eliminated(group, parts, equations)
    if reason is not None:
        return None, _Exact(reason)
    applied = [a for _, _, a in remaining]

    def general_solution(equations):
        if len(applied) == 1:
            general = sympy.dsolve(equations[0], applied[0])
            if isinstance(general, list):
                if len(general) != 1:
                    return general
                general = general[0]
            return [general]
        return sympy.dsolve(equations, applied)

    def work():
        if not applied:
            general = []
        else:
            general = _with_parameters(equations, general_solution, complex_values)
            if general is None:  # as written, with its floats
                general = general_solution(equations)
            if complex_values:
                general = [in_exponentials(eq, symbol) if len(general) == 1 and isinstance(eq, sympy.Eq) else eq
                           for eq in general]
            if len(applied) == 1 and len(general) != 1:
                return {"many": general}
        forms = {eq.lhs: eq.rhs for eq in general}
        if set(forms) != set(applied) or len(general) != len(applied):
            return {"implicit": general}
        for call, form in flat.items():
            forms[call] = form.subs({a: forms[a] for a in applied})
        constants = sorted(set().union(*(f.free_symbols for f in forms.values())) - {symbol}
                           - {v.symbol for v in scalars} - kept, key=str)
        found = []
        for condition in conditions:
            for _, function, call in parts:
                form = forms[call]
                condition = condition.replace(function, lambda *args, form=form: form.subs(symbol, args[0]))
            found.append(_points(condition).doit())
        wanted = constants + [v.symbol for v in scalars]
        if not wanted:
            return {"forms": forms, "constants": [], "solutions": [{}]}  # nothing left to find
        are_complex = [complex_values]*len(constants) + [v.complex for v in scalars]
        return {"forms": forms, "constants": constants, "solutions": _solutions(found, wanted, are_complex)}

    outcome = _timed(work)
    if outcome is None:
        return None, f"no symbolic solution within {time_limit:g} s"
    if "error" in outcome or "implicit" in outcome:
        return None, f"sympy found no symbolic solution of {where}"
    if "many" in outcome:
        return None, f"sympy found more than one general solution of {where}"
    constants = [Variable(str(c), c, complex=complex_values) for c in outcome["constants"]]
    free = []
    if held:
        # the constants in terms of the unknowns to fit: there's no number yet to choose a solution by
        solutions = outcome["solutions"] if conditions else [{}]
        if complex_values or len(solutions) != 1 or any(v.symbol not in solutions[0] for v in scalars):
            return None, f"the conditions of {where} don't give its constants in one way"
        numbers, note = dict(solutions[0]), None
        free = [v.symbol for v in constants if v.symbol not in numbers]
    else:
        values, note = _choose(constants + scalars, outcome["solutions"], name_them=False)
        if values is None:
            return None, note
        numbers = dict(zip([v.symbol for v in constants + scalars], values))
    found = {}
    for name, _, call in parts:
        closed = outcome["forms"][call].subs(numbers)
        if not held:
            closed = _complex.with_numbers_combined(closed) if complex_values else _complex.real_form(closed)
        if closed.free_symbols - {symbol} - kept - set(free):
            return None, f"sympy's solution of {where} keeps " + ", ".join(
                map(str, closed.free_symbols - {symbol} - kept - set(free)))
        found[name] = closed if held else _solved_function(name, registry, expression=closed)
    if held:
        return (found, free), note
    found.update((v.name, v.quantity(x)) for v, x in zip(scalars, values[len(constants):]))
    _sources.record_software("SymPy", "solving differential equations")
    return found, note


def in_exponentials(solution: sympy.Eq, x: sympy.Symbol) -> sympy.Eq:
    """The general solution of a differential equation, an ``Eq``, with its
    sines and cosines as complex exponentials: ``C1*exp(-2*I*x) +
    C2*exp(2*I*x)`` for ``C1*sin(2*x) + C2*cos(2*x)``. Its constants of
    integration are new ones, which take in what the old ones are
    multiplied by; as it is if it can't be written so."""
    import sympy

    constants = sorted((s for s in solution.rhs.free_symbols if s.name.startswith("C") and s.name[1:].isdigit()), key=str)
    if not solution.rhs.has(sympy.sin, sympy.cos, sympy.sinh, sympy.cosh):
        return solution
    terms, rest = {}, sympy.Integer(0)
    for term in sympy.Add.make_args(sympy.expand(solution.rhs.rewrite(sympy.exp))):
        if not term.has(*constants):
            rest += term
            continue
        fixed, moving = term.as_independent(x)
        moving = sympy.powsimp(moving)
        terms[moving] = terms.get(moving, 0) + fixed
    matrix = sympy.Matrix([[sympy.diff(c, s) for s in constants] for c in terms.values()])
    if matrix.shape != (len(constants), len(constants)) or matrix.has(*constants) or matrix.rank() < len(constants):
        return solution
    ordered = sorted(terms, key=sympy.default_sort_key)
    particular = solution.rhs.subs({c: 0 for c in constants}) if rest else rest
    return sympy.Eq(solution.lhs, sympy.Add(particular, *(c * moving for c, moving in zip(constants, ordered))))


def _with_parameters(equations, solve, complex_values=False):
    """`solve(equations)` with each float in them a positive symbol (with
    its sign), the numbers put back in its solutions: ``[Eq, ...]``, or
    ``None`` if that fails or gives complex numbers, unless
    `complex_values` are wanted

    ``sympy.dsolve`` works much faster on symbols than on floats, which
    can keep it busy past the time limit (``1.407*T'' + 600`` recurses
    for 10 s), and than on exact fractions, which can make a first-order
    equation take minutes. Its solutions in symbols can't know the signs
    their square roots take, though: an oscillating solution comes out
    in complex exponentials, and then the floats as written give the
    real one."""
    import sympy

    floats = sorted(set().union(*(e.atoms(sympy.Float) for e in equations)) - {sympy.Float(0)}, key=float)
    if not floats:
        return None
    symbols = {f: sympy.Dummy(f"c{i}", positive=True) for i, f in enumerate(floats)}
    put = {f: s if f > 0 else -s for f, s in symbols.items()}
    back = {s: abs(f) for f, s in symbols.items()}
    try:
        general = solve([e.xreplace(put) for e in equations])
    except Exception:
        return None
    found = []
    for eq in general:
        if not isinstance(eq, sympy.Eq):
            return None
        rhs = sympy.nfloat(eq.rhs.xreplace(back))
        if rhs.has(sympy.I) and not complex_values:
            return None
        found.append(sympy.Eq(eq.lhs, rhs))
    return found


def _points(expression):
    """`expression` with each of its points (``Subs``, from ``kj.at``)
    worked out: simplified before the point is put in, or as a limit
    there, so ``r*dT/dr`` at ``r = 0`` with ``T = C1 + C2*log(r)`` is
    ``C2``, not ``0*oo``"""
    import sympy

    def at(subs):
        inner = subs.expr.doit()
        value = inner.subs(dict(zip(subs.variables, subs.point)))
        if not value.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo):
            return value
        inner = sympy.cancel(sympy.expand(inner))
        value = inner.subs(dict(zip(subs.variables, subs.point)))
        if value.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo) and len(subs.variables) == 1:
            value = sympy.limit(inner, subs.variables[0], subs.point[0])
        return value

    return expression.replace(lambda e: isinstance(e, sympy.Subs), at)


def _shoot(block, variables, namespace, registry, known, built=False, start=None):
    """``(values, None)``: the block's unknown functions solved
    numerically, by shooting: integrated together from a condition's
    point, with their values there (and any unknowns with them) found so
    that the conditions hold; or ``(None, why not)``. Functions with no
    derivative are taken out first, symbolically, and follow from
    the others.

    :param built: give ``((unknowns, trials), None)`` in place of the
        values: the functions' values at that point and the block's other
        unknowns, as :class:`Variable`, and ``trials(x)``, the solution for
        numbers `x` of them (:func:`_fit_functions` looks for those)
    :param start: where it's integrated from if no condition is at a
        known point, as a number in the variable's base units: a fit's
        first measurement
    """
    import sympy
    from sympy.core.function import AppliedUndef

    from ..units import display_units

    group, parts, symbol = _function_parts(block, registry)
    scalars = [v for v in variables if v.name not in group.names]
    where = references(group.odes)
    equations = []
    for rel in group.odes:
        equation, reason = _substituted(rel, block.variables, namespace, known)
        if equation is None:
            return None, reason
        equations.append(equation.doit())  # d(r*dT/dr)/dr as r*T'' + T'
    if (reason := _real_functions(group, registry, group.odes, equations)) is not None:
        return None, reason
    complex_values = any(_is_complex_function(name, registry) for name in group.names)
    remaining, equations, flat, reason = _eliminated(group, parts, equations)
    if reason is not None:
        return None, _Exact(reason)
    orders = [group.orders[name] for name, _, _ in remaining]
    offsets = [sum(orders[:i]) for i in range(len(orders))]
    size = sum(orders)
    slopes = None
    if remaining:
        highest = [sympy.Derivative(call, (symbol, n)) for (_, _, call), n in zip(remaining, orders)]
        outcome = _timed(lambda: {"solutions": sympy.solve(equations, highest, dict=True)})
        if outcome is None:
            return None, f"{where} couldn't be written with the highest derivatives alone {_within()}"
        if "error" in outcome or len(outcome["solutions"]) != 1 or \
                set(outcome["solutions"][0]) != set(highest):
            listed = _join([f"${name_latex(name)}$" for name, _, _ in remaining])
            return None, f"{where} couldn't be written with the highest derivatives of {listed} alone"
        states = sympy.symbols(f"y0:{size}", cls=sympy.Dummy)
        replace = {}
        for (_, _, call), n, offset in zip(remaining, orders, offsets):
            for k in range(n - 1, 0, -1):
                replace[sympy.Derivative(call, (symbol, k))] = states[offset + k]
        plain = {call: states[offset] for (_, _, call), offset in zip(remaining, offsets)}
        slopes = []
        for derivative in highest:
            slope = outcome["solutions"][0][derivative].subs(replace).subs(plain)
            if slope.atoms(sympy.Derivative) or slope.atoms(AppliedUndef):
                return None, f"{where} has a function the solver can't integrate"
            slopes.append(slope)
        slopes = sympy.lambdify([symbol, *states, *[v.symbol for v in scalars]], slopes,
                                "numpy" if complex_values else "math")
        _sources.record_software("SymPy", _REARRANGED)
        # where to start: the first condition's point that's known
        functions = {function for _, function, _ in parts}
        for rel in block.relations[len(group.odes):]:
            expression, _ = _substituted(rel, block.variables, namespace, known)
            if expression is None:
                continue
            points = [a.args[0] for a in expression.atoms(AppliedUndef) if a.func in functions]
            points += [s.point[0] for s in expression.atoms(sympy.Subs) if any(s.expr.has(f) for f in functions)]
            points = [p for p in points if p.is_number]
            if points:
                start = float(points[0])
                break
        if start is None:
            return None, "none of its conditions is at a point that's known, to integrate from"
    unknowns = []
    shown = []
    for (name, _, _), n in zip(remaining, orders):
        value = registry.entries[name].value
        first = _variable(name, registry)
        variable_units = getattr(_calculus.function_variable(value), "units", None)
        shown.append((name, _calculus.function_variable(value), first.units, display_units(value) or None))
        for k in range(n):
            if k == 0:
                state = Variable(_Constant(name, 0), None, first.units, first.display, first.guess, first.low,
                                 first.high, first.guessed, first.kind, complex_values)
            else:
                units = first.units
                if variable_units is not None:
                    units = units / variable_units ** k if units is not None else 1 / variable_units ** k
                state = Variable(_Constant(name, k), None, units, guess=0.0, complex=complex_values)
            unknowns.append(state)

    def trials(x):
        parameters = x[size:]
        found = {}
        if remaining:
            def rhs(t, y):
                highest_now = slopes(t, *y, *parameters)
                out = []
                for n, offset, top in zip(orders, offsets, highest_now):
                    out.extend(y[offset + 1:offset + n])
                    out.append(top)
                return out

            integrated = _calculus._Integrated(rhs, start, x[:size], size)
            for (name, variable, units, display), n, offset in zip(shown, orders, offsets):
                found[name] = _calculus.ode_function(name, variable, units, display, integrated, offset=offset, n=n)
        # the functions with no derivative, from the others
        given = {call: found[name].expression for name, _, call in remaining}
        given.update((v.symbol, xi) for v, xi in zip(scalars, parameters))
        for name, _, call in parts:
            if call in flat:
                found[name] = _solved_function(name, registry, expression=flat[call].subs(given))
        found.update((v.name, v.quantity(xi)) for v, xi in zip(scalars, parameters))
        return found

    if built:
        return (unknowns + scalars, trials), None
    if not unknowns and not scalars:
        return trials([]), None  # nothing to find: the functions follow from known values
    return _numeric(block, unknowns + scalars, namespace, registry, known,
                    relations=block.relations[len(group.odes):], trials=trials)


#: what sympy does for a differential equation that's solved numerically: the equation as it's written is
#: solved for its highest derivative, or taken apart, which the numeric solution then uses
_REARRANGED = "rearranging differential equations"


def _march(block, variables, namespace, registry, known, method, again=False):
    """``(values, note)``: the block's unknown functions of two variables
    solved exactly (:mod:`.exact`) or else numerically (:mod:`.pde`), any
    unknowns in their conditions found from its readings
    (:func:`_is_reading`), and what to know about them and the solution;
    or ``(None, why not)``. The block's method is then which of the two it
    was.

    :param method: ``"auto"``, or ``"symbolic"`` or ``"numeric"`` for one
        of them only
    :param again: whether it's solved again for its uncertainty: then the
        grid isn't checked, and the unknowns are near those found
    """
    from ..units import Quantity, display_units

    group = block.group[0]
    scalars = [v for v in variables if v.name not in group.names]
    readings = [rel for rel in block.relations if rel not in group.odes and _is_reading(rel, group.names)]
    conditions = [rel for rel in block.relations if rel not in group.odes and rel not in readings]
    if any(v.complex for v in scalars):
        return None, "a partial differential equation is solved for real numbers only"
    residuals = []
    for rel in [*group.odes, *conditions]:
        expression, reason = _substituted(rel, block.variables, namespace, known)
        if expression is None:
            return None, reason
        residuals.append((expression, rel.reference()))
    fits = _whole_fits(block)
    if fits:
        marked = [rel for rel in conditions if rel.fit]
        if marked:
            return None, (f"{references(marked)} {'is a condition' if len(marked) == 1 else 'are conditions'} of the "
                          "differential equation, which holds exactly: `fit` marks a measurement, at one "
                          f"{' and '.join(f'${name_latex(n)}$' for n in group.partial)}")
        exact = [rel for rel in readings if not rel.fit]
        if exact:
            return None, (f"{references(exact)} {'holds' if len(exact) == 1 else 'hold'} exactly and "
                          f"{references(fits)} as nearly as can be, which the solver doesn't do together yet: mark "
                          "every measurement `#[fit]`, or none")
    elif len(readings) != len(scalars):
        x, t = (f"${name_latex(n)}$" for n in reversed(group.partial))
        return None, (f"{_join([f'${v.latex()}$' for v in scalars])} {'is' if len(scalars) == 1 else 'are'} unknown "
                      f"too, and each needs an equation of its own, such as ${name_latex(group.constants[0].function)}$ "
                      f"at one {t} and {x}")
    count = len(group.odes)
    calls = {_calculus.applied(registry.entries[n].value): n for n in group.names}

    def solved(x=(), **how):
        """The functions, and the unknowns at `x`, which are `solution`'s"""
        put = {v.symbol: float(xi) for v, xi in zip(scalars, x)}
        given = [(e.subs(put) if put else e, where) for e, where in residuals]
        call, equation, forms = _pde.reduced(given[:count], list(calls))
        module = _field_time if len(call.args) == 3 else _field if _field.is_one(equation, call) else _pde
        parts = module.taken_apart(call, equation, forms, references(group.odes), given[count:])
        name = calls[call]
        value = registry.entries[name].value
        of = _calculus.function_variable(value)
        texts = tuple("" if getattr(v, "units", None) is None else f" {Quantity(1, v.units).units:~P}" for v in of)
        names = tuple(str(s) for s in call.args)
        exactly = {_field: _exact_field, _field_time: _exact_field_time}.get(module, _exact)
        solution = None if method == "numeric" else _exactly(exactly, parts, name, names, texts,
                                                             how.get("beyond", False), method)
        if solution is None and module is _field_time:
            # solved again for an uncertainty, a coarser grid will do: the two it's the difference of share it
            how = {**how, "rough": how.get("rough", False) or again}
        if solution is None:
            solution = module.Solution(module.read(parts), name, names, texts, **how)
        found = {name: _calculus.pde_function(name, of, getattr(value, "units", None), display_units(value) or None,
                                              solution)}
        for other, form in forms.items():
            found[calls[other]] = _solved_function(calls[other], registry,
                                                   expression=_in_solution(form, call, found[name]))
        found.update((v.name, v.quantity(float(xi))) for v, xi in zip(scalars, x))
        return found, solution

    try:
        if scalars and fits:
            return _fit_readings(block, scalars, fits, residuals, list(calls), solved, namespace, registry, known,
                                 again)
        if scalars:
            return _from_readings(block, scalars, readings, residuals, list(calls), solved, namespace, registry,
                                  known, again)
        found, solution = solved(compared=not again, beyond=again)
    except _pde.NotSolved as why:
        return None, str(why)
    if again:
        return found, None
    block.method = "symbolic" if isinstance(solution, _exact.Exact) else "numeric"
    _sources.record_software("SymPy", "solving differential equations" if block.method == "symbolic" else _REARRANGED)
    return found, _solution_note(solution, found[solution.name])


def _exactly(module, parts, name, names, units, beyond, method):
    """A partial differential equation's exact solution, or ``None`` for
    one to solve numerically

    :param module: the one that has its exact solutions
    :param parts: the equation and its conditions
    :raises pde.NotSolved: if it has none here, and `method` is
        ``"symbolic"`` or its range goes to infinity
    """
    try:
        with _sources.attempt() as records:
            found = module.solution(parts, name, names, units, beyond)
            if found is None:
                records.clear()
        return found
    except _exact.NotExact as why:
        if method == "symbolic":
            raise _pde.NotSolved(f"no exact solution: {why}") from None
        if parts.endless:
            raise _pde.NotSolved(str(why) if isinstance(why, _exact.Mistaken) else
                                 f"no exact solution: {why}. To solve it numerically, replace infinity in its condition "
                                 "with a distance the change doesn't reach") from None
        logger.debug("%s has no exact solution: %s", name, why)
        return None


def _from_readings(block, scalars, readings, residuals, calls, solved, namespace, registry, known, again):
    """``(values, note)`` or ``(None, why not)``, as :func:`_march` gives:
    unknowns `scalars` of a partial differential equation or its
    conditions found from `readings`, as many as there are unknowns, by
    solving it again for each value tried

    :param residuals: the equation's and its conditions' residuals
    :param calls: its functions, applied to their variables
    :param solved: ``solved(x, **how)``, the solution for values `x`
    """
    import numpy as np

    from .. import display

    last = {}

    def tried(x, **how):
        """Each reading's difference, and the size of its larger side"""
        found, _ = solved(x, **how)
        last["found"], last["sides"] = found, []
        differences, sizes = [], []
        with _uncertainty.trials(), _uncertainty.untracked():
            for rel in readings:
                sides = _evaluate(rel, namespace, registry, known, found)
                try:
                    difference, size = _sized(*sides)
                except Exception as error:
                    if _is_dimension_error(error):
                        last["units"] = f"the units in {rel.reference()} don't match ({error})"
                    raise
                if _MOVED.get() is not None:
                    difference += _typed_change(rel, namespace, known)
                last["sides"].append(sides)
                differences.append(difference)
                sizes.append(size)
        return np.array(differences, dtype=float), np.array(sizes, dtype=float)

    def exactly(x):
        differences, sizes = tried(x, compared=False, beyond=again)
        return differences, 1e-8*sizes

    multiply = [_multiplies(v.symbol, residuals, calls) for v in scalars]
    if again:
        x = np.array([_magnitude_in(block.values[v.name], v.units) for v in scalars], dtype=float)
        step = np.linalg.solve(block.slopes, tried(x, compared=False, beyond=True)[0])
        if np.any(np.abs(step[multiply]) > _FAR*np.abs(x[multiply])):
            return None, f"{_join([str(v.name) for v in scalars])} would change by more than half"
        _, holds = _search.polished(exactly, x - step, block.slopes, part=1e-3)
        return (last["found"], None) if holds else (
            None, f"no value of {_join([str(v.name) for v in scalars])} was found again")
    within = [_search.Range(max(v.low, 0.0) if positive else v.low, v.high, v.guess if v.guessed else None)
              for v, positive in zip(scalars, multiply)]
    listed = _join([f"${v.latex()}$" for v in scalars])
    looked = None
    if len(scalars) == 1:
        sides = {}

        def difference(x):
            found = tried([x], compared=False, rough=True)[0][0]
            sides[x] = last["sides"][0]
            return found

        looked = _search.one(difference, within[0])
        if not looked.tried:
            return None, last.get("units") or f"no value of {listed} could be tried: {looked.why}"
        if not looked.roots:
            return None, _Exact(_no_value_note(scalars[0], readings[0], looked, sides))
        x = np.array(looked.roots[:1])
    else:
        x = _search.several(lambda x: tried(x, compared=False, rough=True), within)
        if x is None:
            return None, last.get("units") or (
                f"no values of {listed} were found that {references(readings)} hold for: give each a guess, as "
                "Unknown(..., guess=...)")
    slopes = _search.slopes(lambda x: tried(x, compared=False, rough=True)[0], x, within)
    x, holds = _search.polished(exactly, x, slopes)
    if not holds:
        differences, sizes = tried(x, compared=False)
        if np.any(np.abs(differences) > display.check_tolerance*sizes):
            return None, (f"no value of {listed} was found that {references(readings)} "
                          f"{'holds' if len(readings) == 1 else 'hold'} for: give a guess, as Unknown(..., guess=...)")
    block.slopes = slopes
    found, solution = solved(x)
    exact = isinstance(solution, _exact.Exact)
    block.method = "symbolic" if exact else "numeric"
    _sources.record_software("SymPy", "solving differential equations" if exact else _REARRANGED)
    _sources.record_software("SciPy", "solving equations")  # for the unknowns the readings give
    with _uncertainty.untracked(), _uncertainty.quietly(), _pde.halved():
        halved = [_evaluate(rel, namespace, registry, known, found) for rel in readings]
    notes = _solution_note(solution, found[solution.name]), _readings_note(
        scalars, x, readings, halved, slopes, looked, multiply[0], solution)
    return found, "; ".join(filter(None, notes))


def _whole_fits(block) -> list:
    """The equations `block`'s unknowns are fitted to, each as it was
    written: one of arrays once, for all its elements"""
    return list({id(rel.whole): rel.whole for rel in block.fits}.values())


#: the values a block's unknowns are held at while it's solved again
#: (:func:`_follow_scatter`): they aren't fitted then
_HELD = contextvars.ContextVar("kilojoule_solver_held", default=None)


class _Measured:
    """What equations to fit give for a trial: their differences, each
    kind's divided by how far its values are spread, so that temperatures
    and heat fluxes fitted together count alike

    :ivar kinds: for each kind of quantity, in the order met: its
        dimensions, a side that has its units, and which differences are
        of it
    :ivar scales: what each difference is divided by, in base units
    :ivar first: the differences of the first trial, divided so
    """

    def __init__(self, relations, namespace, registry, known):
        self.relations, self.namespace, self.registry, self.known = relations, namespace, registry, known
        self.kinds, self.scales, self.counts, self.first = None, None, None, None

    def differences(self, found) -> "np.ndarray":
        """Every equation's difference, in base units, with solved values
        `found`"""
        import numpy as np

        each, sides = [], []
        with _uncertainty.trials(), _uncertainty.untracked():
            for rel in self.relations:
                lhs, rhs = _evaluate(rel, self.namespace, self.registry, self.known, found)
                try:
                    a, b = _magnitudes(lhs, rhs)
                except Exception as error:
                    if _is_dimension_error(error):
                        error.relation = rel
                    raise
                shape = np.broadcast_shapes(np.shape(a), np.shape(b))
                each.append(np.ravel(np.broadcast_to(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), shape)))
                sides.append((lhs, rhs, np.ravel(np.asarray(a, dtype=float)), np.ravel(np.asarray(b, dtype=float))))
        if self.kinds is None:
            self._sort(each, sides)
            self.first = np.concatenate(each)/self.scales
        return np.concatenate(each)

    def scaled(self, found) -> "np.ndarray":
        """The differences, each divided by its kind's scale"""
        return self.differences(found)/self.scales

    def _sort(self, each, sides):
        import numpy as np

        self.counts = [values.size for values in each]
        starts = np.concatenate(([0], np.cumsum(self.counts)))
        kinds = {}
        for i, (lhs, rhs, a, b) in enumerate(sides):
            side = lhs if hasattr(lhs, "units") else rhs
            dimensions = str(side.dimensionality) if hasattr(side, "dimensionality") else ""
            kind = kinds.setdefault(dimensions, {"side": side, "where": [], "values": []})
            kind["where"].extend(range(starts[i], starts[i + 1]))
            kind["values"].extend([a, b])
        self.kinds = list(kinds.values())
        self.scales = np.ones(int(starts[-1]))
        if len(self.kinds) > 1:
            for kind in self.kinds:
                spread = max(float(np.ptp(values)) for values in kind["values"])
                size = max(float(np.max(np.abs(values))) for values in kind["values"])
                self.scales[kind["where"]] = spread or size or 1.0


def _fit_readings(block, scalars, fits, residuals, calls, solved, namespace, registry, known, again):
    """``(values, note)`` or ``(None, why not)``, as :func:`_march` gives:
    unknowns `scalars` of a partial differential equation or its
    conditions fitted to measurements `fits`, more than there are
    unknowns: the values that make the sum of the squares of the
    measurements' differences from the solution least

    :param fits: the measurements, each as it was written
    :param residuals: the equation's and its conditions' residuals
    :param calls: its functions, applied to their variables
    :param solved: ``solved(x, **how)``, the solution for values `x`
    """
    import numpy as np

    held = _HELD.get()
    if held is not None:
        return solved(held, compared=False, beyond=True)[0], None
    measured = _Measured(fits, namespace, registry, known)
    last = {}

    def tried(x, **how):
        found, _ = solved(x, **how)
        try:
            return measured.scaled(found)
        except Exception as error:
            if _is_dimension_error(error):
                last["units"] = f"the units in {error.relation.reference()} don't match ({error})"
            raise

    def exactly(x):
        return tried(x, compared=False, beyond=again)

    multiply = [_multiplies(v.symbol, residuals, calls) for v in scalars]
    within = [_search.Range(max(v.low, 0.0) if positive else v.low, v.high, v.guess if v.guessed else None)
              for v, positive in zip(scalars, multiply)]
    listed = _join([f"${v.latex()}$" for v in scalars])
    if again:
        x = np.array([_magnitude_in(block.values[v.name], v.units) for v in scalars], dtype=float)
        fit = _search.fitted(exactly, within, start=x)
        if fit is None:
            return None, f"no value of {_join([str(v.name) for v in scalars])} was found again"
        if np.any(np.abs(fit.x - x)[multiply] > _FAR*np.abs(x[multiply])):
            return None, f"{_join([str(v.name) for v in scalars])} would change by more than half"
        return solved(fit.x, compared=False, beyond=True)[0], None
    fit = _search.fitted(exactly, within, rough=lambda x: tried(x, compared=False, rough=True))
    if fit is None:
        return None, last.get("units") or (
            f"no value of {listed} could be tried with {references(fits)}: give a guess, as Unknown(..., guess=...)")
    if fit.differences.size < len(scalars):
        return None, _too_few(fits, fit.differences.size, listed, len(scalars))
    found, solution = solved(fit.x)
    exact = isinstance(solution, _exact.Exact)
    block.method = "symbolic" if exact else "numeric"
    _sources.record_software("SymPy", "solving differential equations" if exact else _REARRANGED)
    _sources.record_software("SciPy", "fitting")
    fit.names, fit.apart = [v.name for v in scalars], fit.differences*measured.scales
    block.fitted = fit
    notes = _solution_note(solution, found[solution.name]), _fit_note(scalars, fits, fit, measured)
    return found, "; ".join(filter(None, notes))


def _fit_functions(block, variables, namespace, registry, known, method, again=False):
    """``(values, note)`` or ``(None, why not)``: the block's unknown
    functions of one variable, with the unknowns in their equations and
    conditions fitted to measurements (:attr:`Block.fits`), more than
    there are unknowns: the values that make the sum of the squares of the
    measurements' differences from the solution least

    The conditions hold exactly. A constant of integration they don't
    give, as where the function starts from an unknown value, is fitted
    with the unknowns. The solution is in closed form where sympy finds
    one with the unknowns as symbols, and else it's integrated again for
    each value tried.

    :param method: ``"auto"``, or ``"symbolic"`` or ``"numeric"`` for one
        of them only
    :param again: whether it's solved again for its uncertainty: the
        unknowns are near those found
    """
    import numpy as np

    group = block.group[0]
    scalars = [v for v in variables if v.name not in group.names]
    fits = _whole_fits(block)
    exact = [rel for rel in block.relations[len(group.odes):] if not rel.fit]
    listed = _join([f"${v.latex()}$" for v in scalars])
    if any(v.complex for v in variables):
        return None, "unknowns are fitted to measurements as real numbers only"
    if len(exact) > len(group.constants):
        return None, (f"{references(exact)} hold exactly and {references(fits)} as nearly as can be, which the "
                      "solver doesn't do together yet: mark every measurement `#[fit]`, or none")
    # the functions, for the numbers looked for: in closed form, or else integrated for each
    closed, why = None, None
    if method != "numeric" and block.method != "numeric":
        try:
            closed, why = _dsolve(block, variables, namespace, registry, known, held=scalars)
        except Exception as error:
            logger.debug("no closed form with %s as symbols: %s", [v.name for v in scalars], error, exc_info=True)
            closed, why = None, "sympy found no symbolic solution"
        if closed is None and method == "symbolic":
            return None, why
    if closed is not None:
        forms, free = closed
        # a constant of integration that no condition gives is one of the numbers looked for
        unknowns = [Variable(str(c), c) for c in free] + scalars
        names = [None]*len(free) + [v.name for v in scalars]
        exact = []

        def solved(x):
            put = {v.symbol: float(xi) for v, xi in zip(unknowns, x)}
            found = {name: _solved_function(name, registry, expression=_complex.real_form(form.subs(put)))
                     for name, form in forms.items()}
            found.update((v.name, v.quantity(float(xi))) for v, xi in zip(unknowns[len(free):], x[len(free):]))
            return found
    else:
        apart = Block(list(group.odes) + exact, list(block.variables))
        apart.group = block.group
        made, reason = _shoot(apart, variables, namespace, registry, known, built=True,
                              start=_first_place(fits, group.names, namespace, registry, known))
        if made is None:
            return None, reason
        unknowns, solved = made
        names = [None]*(len(unknowns) - len(scalars)) + [v.name for v in scalars]
    if not unknowns:
        return None, (f"{references(fits)} {'has' if len(fits) == 1 else 'have'} no unknown to fit: `fit` marks "
                      "measurements that an unknown in the equations is found from")

    held = _HELD.get()
    if held is not None:
        return solved(held), None
    measured = _Measured(fits, namespace, registry, known)
    last = {}

    def differences(x):
        """The conditions that hold exactly, each weighted so that it does, then the measurements"""
        try:
            found = solved(x)
            rows = measured.scaled(found)
            if not exact:
                return rows
            weight = _HOLDS*max(1.0, float(np.max(np.abs(measured.first))))
            held_to = []
            for rel in exact:
                difference, size = _sized(*_evaluate(rel, namespace, registry, known, found))
                if _MOVED.get() is not None:
                    difference += _typed_change(rel, namespace, known)
                held_to.append(weight*difference/(size or 1.0))
            return np.concatenate([np.array(held_to, dtype=float), rows])
        except Exception as error:
            if _is_dimension_error(error) and hasattr(error, "relation"):
                last["units"] = f"the units in {error.relation.reference()} don't match ({error})"
            last["why"] = error
            raise

    within = [_search.Range(v.low, v.high, v.guess if v.guessed else None) for v in unknowns]
    if again:
        fit = _search.fitted(differences, within, start=block.fitted.x)
        if fit is None:
            return None, f"no value of {_join([str(v.name) for v in scalars])} was found again"
        return solved(fit.x), None
    fit = _search.fitted(differences, within)
    if fit is None:
        return None, last.get("units") or (
            f"no value of {listed} could be tried with {references(fits)} ({last.get('why')}): give a guess, as "
            "Unknown(..., guess=...)")
    if fit.differences.size < len(unknowns):
        return None, _too_few(fits, fit.differences.size - len(exact), listed, len(unknowns) - len(exact))
    block.method = "symbolic" if closed is not None else "numeric"
    if closed is not None:  # (_shoot says so for one that's integrated)
        _sources.record_software("SymPy", "solving differential equations")
    _sources.record_software("SciPy", "fitting")
    fit.names, fit.apart = names, fit.differences[len(exact):]*measured.scales
    block.fitted = fit
    return solved(fit.x), _fit_note(scalars, fits, fit, measured)


#: how much more a condition that holds exactly counts than a measurement, in a fit of both
_HOLDS = 1e4


class _Probe:
    """In place of an unknown function where a measurement is worked out:
    keeps the points the function is taken at, and gives zeros"""

    def __init__(self, units):
        self.units, self.points = units, []

    def __call__(self, *args, **kwargs):
        import numpy as np

        from ..units import Quantity

        point = args[0] if args else next(iter(kwargs.values()))
        self.points.append(point)
        zeros = np.zeros(np.shape(getattr(point, "magnitude", point)))
        zeros = zeros if zeros.shape else 0.0
        return zeros if self.units is None else Quantity(zeros, self.units)


def _first_place(fits, names, namespace, registry, known) -> float | None:
    """The first point that measurements `fits` take one of functions
    `names` at, as a number in the variable's base units; ``None`` if none
    of them takes one plainly, as ``T(t=t_m)``"""
    import numpy as np

    probes = {name: _Probe(getattr(registry.entries[name].value, "units", None)) for name in names}
    for rel in fits:
        try:
            with _uncertainty.trials(), _uncertainty.untracked():
                _evaluate(rel, namespace, registry, known, probes)
        except Exception as error:
            logger.debug("%s doesn't say where it's measured: %s", rel.reference(), error)
    points = [point for probe in probes.values() for point in probe.points]
    if not points:
        return None
    first = points[0].to_base_units().magnitude if hasattr(points[0], "to_base_units") else points[0]
    return float(np.min(first))


def _fit_values(block, variables, namespace, registry, known):
    """``(values, note)`` or ``(None, why not)``: the block's unknowns
    fitted to its equations, all marked ``#[fit]`` and more than the
    unknowns: the values that make the sum of the squares of the
    equations' differences least"""
    fits = _whole_fits(block)
    exact = [rel for rel in block.relations if not rel.fit]
    listed = _join([f"${v.latex()}$" for v in variables])
    if exact:
        return None, (f"{references(exact)} {'holds' if len(exact) == 1 else 'hold'} exactly and {references(fits)} "
                      "as nearly as can be, which the solver doesn't do together yet: mark every equation that "
                      f"{listed} {'is' if len(variables) == 1 else 'are'} found from `#[fit]`, or none")
    if any(v.complex for v in variables) or any(isinstance(v.name, Element) for v in variables):
        return None, "unknowns are fitted to measurements as real numbers, one name each"
    for v in variables:  # Nu = C*Re_m**n, then Nu_m == Nu: no one value of Nu is what's wanted
        made = next((rel for rel in registry.relations if rel.target == v.name and not rel.closed and not rel.fit
                     and _trial_indices(rel, namespace) != [None]), None)
        if made is not None:
            name, line = f"${v.latex()}$", made.reference()
            return None, (f"{line} makes {name} a list with unknowns of its own, which the solver doesn't fit "
                          f"through a name yet: write the right side of {line} in place of {name}")
    measured = _Measured(fits, namespace, registry, known)
    last = {}

    def solved(x):
        return {v.name: v.quantity(float(xi)) for v, xi in zip(variables, x)}

    def differences(x):
        try:
            return measured.scaled(solved(x))
        except Exception as error:
            if _is_dimension_error(error) and hasattr(error, "relation"):
                last["units"] = f"the units in {error.relation.reference()} don't match ({error})"
            last["why"] = error
            raise

    fit = _search.fitted(differences, [_search.Range(v.low, v.high, v.guess if v.guessed else None) for v in variables])
    if fit is None:
        return None, last.get("units") or (
            f"no value of {listed} could be tried with {references(fits)} ({last.get('why')}): give a guess, as "
            "Unknown(..., guess=...)")
    if fit.differences.size < len(variables):
        return None, _too_few(fits, fit.differences.size, listed, len(variables))
    fit.names, fit.apart = [v.name for v in variables], fit.differences*measured.scales
    fit.scales = measured.scales
    block.fitted = fit
    _sources.record_software("SciPy", "fitting")
    return solved(fit.x), _fit_note(variables, fits, fit, measured)


def _too_few(fits, have, listed, count) -> str:
    """Why unknowns `listed` aren't fitted to `fits`: they have `have`
    measurements, fewer than the `count` numbers to find from them"""
    return (f"{references(fits)} {'has' if len(fits) == 1 else 'have'} {have} measurement{'' if have == 1 else 's'}, "
            f"and it takes {count} to find {listed}")


def _fit_note(variables, fits, fit, measured) -> str:
    """What to know about unknowns `variables` fitted to measurements
    `fits`, for the report: how many measurements, how far they are from
    the solution, and how sure that leaves each unknown"""
    import numpy as np

    from ..units import Quantity

    count = fit.apart.size
    free = fit.differences.size - fit.x.size  # the measurements more than it takes
    listed = _join([f"${v.latex()}$" for v in variables])
    text = (f"{listed} fitted to the {count} measurements of {references(fits)}, by least squares" if free > 0
            else f"{listed} from the measurement{'' if count == 1 else 's'} of {references(fits)}")
    apart = fit.apart
    parts = []
    for kind in measured.kinds:
        its = apart[kind["where"]]
        side = kind["side"]

        def shown(value, side=side):
            if not hasattr(side, "units"):
                return _pde.described(value, 2)
            base = Quantity(value, side.to_base_units().units)
            if not side.check("[temperature]"):
                try:
                    base = base.to(side.units)
                except Exception:
                    pass
            return f"{_pde.described(float(base.magnitude), 2)} {base.units:~P}".strip()

        root = float(np.sqrt(np.mean(its**2)))
        parts.append(f"{shown(root)} (root mean square), {shown(float(np.max(np.abs(its))))} at most" if its.size > 1
                     else shown(float(np.abs(its[0]))))
    if free > 0:
        text += f"; they differ from the solution by {_join(parts)}"
    if fit.covariance is not None:
        where = [fit.names.index(v.name) for v in variables]
        times = _interval_factor(fit)
        each = [f"{_change_text(v, times*float(np.sqrt(fit.covariance[i, i])))} in ${v.latex()}$"
                for i, v in zip(where, variables)]
        level = f"{100*_uncertainty._monte_carlo._package.level:g} %"
        text += (f", a scatter that leaves an uncertainty of {_join(each)} "
                 f"({'a ' + level + ' interval' if len(each) == 1 else level + ' intervals'})")
    elif free > 0:
        text += (". **The measurements don't tell " + ("its value" if len(variables) == 1 else "their values apart")
                 + "**: they barely change with " + ("it" if len(variables) == 1 else "one of them, or with a "
                                                     "combination of them"))
    return text


#: a coefficient found again for an uncertainty can't be farther off than this part of itself: past that it
#: doesn't change in proportion, and a smaller change of the cause is followed
_FAR = 0.5


def _multiplies(symbol, residuals, calls) -> bool:
    """Whether unknown `symbol` multiplies a function of `calls` in the
    `residuals`, or is where one is taken: a conductivity, a coefficient
    or a thickness, which is positive, and not a flux or a temperature"""
    import sympy

    functions = {call.func for call in calls}
    for expression, _ in residuals:
        if symbol not in expression.free_symbols:
            continue
        change = sympy.diff(expression, symbol)
        if any(change.has(f) for f in functions):
            return True
    return False


def _in_solution(form, call, solved):
    """`form`, an expression in the unknown function `call` and its
    derivatives, with the solution `solved` in its place"""
    import sympy

    put = {}
    for derivative in form.atoms(sympy.Derivative):
        counts = dict(derivative.variable_count)
        part = solved._derivative(tuple(int(counts.get(s, 0)) for s in call.args))
        put[derivative] = part.expression
    return form.xreplace(put).xreplace({call: solved.expression})


def _solution_note(solution, function) -> str:
    """What to know about a partial differential equation's `solution`, for
    the report: how good the first term of a series is on its own; how the
    range across was divided for a numeric one, and how good that is"""
    from ..units import Quantity

    along = solution.problem.along
    units = [getattr(v, "units", None) for v in function.variables]
    x, t = (f"${name_latex(solution.names[i])}$" for i in (1 - along, along))

    def shown(value, unit):
        return _pde.described(value) + ("" if unit is None else f" {Quantity(1, unit).units:~P}")

    if isinstance(solution, _field.Field):
        return _field_note(solution, function)
    if isinstance(solution, _field_time.Solution):
        t, x, y = (f"${name_latex(solution.names[i])}$" for i in (along, *solution.problem.across))
        text = f"with {solution.intervals} intervals of {x} and of {y}, closest together at the sides"
        if solution.coarse is None:
            return text
        try:
            apart, first, last = solution.checked()
        except ValueError as error:
            logger.debug("a partial differential equation's grid couldn't be checked: %s", error)
            return text + f"; the solution grows without limit before {t} = {_pde.described(solution.span())}{solution.units[along]}"
        return (f"{text}; half as many change ${name_latex(solution.name)}$ by "
                f"{'less than ' if apart == 0 else 'at most '}{_pde.described(max(apart, 1e-12), 2)}"
                f"{'' if function.units is None else f' {Quantity(1, function.units).units:~P}'} "
                f"from {t} = {shown(first, units[along])} to {shown(last, units[along])}")
    if isinstance(solution, _exact.Exact):
        after = solution.alone_from()
        if after is None:
            return ""
        what = "the product of two series" if isinstance(solution, _exact_field_time.Product) else "a series"
        return (f"{what}, whose first term alone is good to 1% from {t} = "
                f"{shown(solution.problem.start + after, units[along])} on")
    text = f"with {solution.intervals} intervals of {x}, closest together at its ends"
    try:
        apart, first, last = solution.checked()
    except ValueError as error:
        logger.debug("a partial differential equation's grid couldn't be checked: %s", error)
        return text + f"; the solution grows without limit before {t} = {_pde.described(solution.span())}{solution.units[along]}"
    return (f"{text}; half as many change ${name_latex(solution.name)}$ by "
            f"{'less than ' if apart == 0 else 'at most '}{_pde.described(max(apart, 1e-12), 2)}"
            f"{'' if function.units is None else f' {Quantity(1, function.units).units:~P}'} "
            f"from {t} = {shown(first, units[along])} to {shown(last, units[along])}")


def _field_note(solution, function) -> str:
    """:func:`_solution_note` for a steady field"""
    from ..units import Quantity

    x, y = (f"${name_latex(n)}$" for n in solution.names)
    if isinstance(solution, _exact.Exact):
        return ""
    units = "" if function.units is None else f" {Quantity(1, function.units).units:~P}"
    return (f"with {solution.intervals} intervals of {x} and of {y}, closest together at the sides; half as many "
            f"change ${name_latex(solution.name)}$ by at most {_pde.described(max(solution.checked(), 1e-12), 2)}"
            f"{units}")


#: a reading barely depends on an unknown when an error in it, or 1% of all that
#: the unknown can change it by if that's less, changes the unknown by more than
#: this part of it
_BARELY = 0.2


def _readings_note(scalars, x, readings, halved, slopes, looked, multiplies, solution) -> str:
    """How sure unknowns `scalars`, found at `x` from `readings`, are, for
    the report: how much half as many intervals change each, and an error
    in a reading; and where else one reading holds

    :param halved: each reading's two sides with half as many intervals;
        the same as with all of them for an exact solution
    :param slopes: how the readings' differences change with the unknowns
    :param looked: what the search for one unknown saw
    :param multiplies: whether that one multiplies the function
        (:func:`_multiplies`), so that its own size says what a small
        change of it is
    """
    import numpy as np

    try:
        inverse = np.linalg.inv(slopes)
    except np.linalg.LinAlgError:
        return ""
    on_grid = solution.coarse is not None
    coarser = np.abs(inverse @ [_sized(*sides)[0] for sides in halved]) if on_grid else np.zeros(len(scalars))
    found = []
    for i, v in enumerate(scalars):
        name = f"${v.latex()}$"
        # an error in a reading: 1 K, or a part of anything else
        errors = [(1.0, "1 K") if _is_temperature(sides) else (0.01*_sized(*sides)[1], "1%") for sides in halved]
        changes = [abs(inverse[i, j])*error for j, (error, _) in enumerate(errors)]
        j = int(np.argmax(changes))
        found.append((f"{name} changes by {_change_text(v, coarser[i])} with half as many, and by " if on_grid
                      else f"{name}, found numerically, changes by ")
                     + f"{_change_text(v, changes[j])} for an error of {errors[j][1]} in {readings[j].reference()}")
        if coarser[i] > _pde.COARSE*abs(x[i]) > 0:
            _pde.warn_coarse(str(v.name), float(coarser[i]/abs(x[i])), solution)
    text = "; ".join(found)
    if looked is None:
        return text
    name, where = f"${scalars[0].latex()}$", readings[0].reference()
    # as a conductivity goes to 0 a heat flux makes any temperature, so all it can change isn't enough to go by
    if multiplies and min(0.01*looked.span(), errors[0][0])*abs(inverse[0, 0]) > _BARELY*x[0]:
        text += f". **{where[0].upper()}{where[1:]} barely depends on {name} there**, so it says little about its value"
    if len(looked.roots) > 1:
        text += (f". {where[0].upper()}{where[1:]} holds for {len(looked.roots)} values of {name}: another is near "
                 f"{_magnitude_text(scalars[0], looked.roots[1])}. Give a guess for it, as Unknown(..., guess=...)")
    return text


def _is_temperature(sides) -> bool:
    """Whether an equation's `sides` are temperatures, or differences of
    them"""
    return any(hasattr(side, "check") and side.check("[temperature]") for side in sides)


def _change_text(variable, change) -> str:
    """A `change` in a :class:`Variable`, in its units, as text: kelvins
    for a temperature, whatever it's shown in"""
    from ..units import Quantity

    if variable.units is None:
        return _pde.described(change, 2)
    found = Quantity(change, variable.units)
    if variable.display and not found.check("[temperature]"):
        found = found.to(variable.display)
    return f"{_pde.described(float(found.magnitude), 2)} {found.units:~P}".strip()


def _no_value_note(variable, rel, looked, sides) -> str:
    """Why no value of one unknown makes reading `rel` hold: how far it
    can go

    :param sides: value tried -> the reading's two sides
    """
    from ..units import display_units

    def in_base(value):
        return float(value.to_base_units().magnitude if hasattr(value, "units") else value)

    name = f"${variable.latex()}$"
    low, high = (_magnitude_text(variable, looked.tried[i]) for i in (0, -1))
    note = f"{rel.reference()} doesn't hold for any {name} from {low} to {high}"
    for this, other in ((0, 1), (1, 0)):
        given = [in_base(sides[x][other]) for x in looked.tried]
        if max(given) - min(given) > 1e-9*max(map(abs, given)):
            continue  # both sides change with it
        side = [sides[x][this] for x in looked.tried]
        values = [in_base(value) for value in side]
        ends = []
        for value in (side[values.index(min(values))], side[values.index(max(values))]):
            shown = display_units(value) if hasattr(value, "units") else None
            ends.append(_number_text(value.to(shown) if shown else value))
        return f"{note}: its {('left', 'right')[this]} side is between {ends[0]} and {ends[1]}"
    return note


class _Exact(str):
    """Why a block has no solution, found exactly: there's no point
    looking numerically"""


def _bounds_text(variables) -> str:
    """The default bounds that applied, ``: x is a quality, between 0
    and 1``"""
    kinds = [f"${v.latex()}$ is {v.kind}" for v in variables if v.kind]
    if not kinds:
        return ""
    return " (" + "; ".join(kinds) + "; declare bounds with Unknown(..., bounds=(low, high)) to change that)"


def _roots(variables, solutions) -> str:
    from ..display import numeric_to_string

    parts = []
    for values in solutions:
        parts.append(", ".join(f"${v.latex()} = {numeric_to_string(v.quantity(x))}$" for v, x in zip(variables, values)))
    return " or ".join(parts)


def _distance(variables, values):
    return sum((abs(x - v.guess) / max(abs(v.guess), 1e-12)) ** 2 for v, x in zip(variables, values))


def _magnitude_in(value, units):
    return _complex.number(getattr(value, "magnitude", value) if units is None else value.to(units).magnitude)


def _evaluate(rel, namespace, registry, known, trials):
    """The relation's sides, with `trials` (variable -> value) for its
    unknowns and `known` for values solved so far"""
    sides = evaluate_codes(rel.codes(), rel.bindings, namespace, known, trials, rel.vectors, rel.standing)
    return sides if rel.index is None else [side[rel.index] if _matrix.is_array(side) else side for side in sides]


def evaluate_codes(codes: Sequence[types.CodeType], bindings: dict[str, Any], namespace: dict[str, Any],
                   known: dict[str | Element | Cell, Any], trials: dict[Any, Any] | None = None,
                   vectors: dict[str, Quantity] | None = None, standing: dict[str, Relation] | None = None) -> list:
    """The values of compiled expressions `codes` (``None`` for none),
    with `bindings` (the names they read that had values when written),
    and the values of unknowns `known` and `trials` (variable -> value)

    :param vectors: the unknown vectors they read, name -> value: each is
        put together from its elements' values, one without a value being 0
        (an equation doesn't depend on it)
    :param standing: those of them that are vectors of unknown functions,
        name -> the relation that says what each is made of
        (:attr:`Relation.stands`): each is made again of the functions'
        values
    """
    globals_ = dict(namespace)
    globals_.update(bindings)
    cells = {}
    families = {}
    for name, value in (*known.items(), *(trials or {}).items()):
        if isinstance(name, _unknowns.Cell):
            cells[name] = value
        elif isinstance(name, Element):
            continue
        elif isinstance(name, _unknowns.Indexed):
            families.setdefault(name.base, {})[name.index] = value
        else:
            globals_[name] = value
    given = {name for name in (*known, *(trials or {})) if isinstance(name, str)}
    for base, value in (vectors or {}).items():
        if base in namespace:
            continue
        made_of = (standing or {}).get(base)
        if made_of is not None:
            globals_[base] = _made_again(made_of, globals_, given)
            continue
        found = {name: 0.0 for name in _vector_elements({base: value})}
        found.update({name: v for name, v in known.items()})
        found.update(trials or {})
        globals_[base] = assembled(value, found)
    for base, values in families.items():
        if base not in namespace:
            globals_[base] = _Family(base, values)
    moved = _MOVED.get()
    if moved is not None:
        # solved again for its uncertainty: the values the expressions read, with one cause raised or lowered
        for name in {name for code in codes if code is not None for name in code.co_names}:
            change = (_expressions.changes_of(globals_.get(name)) or {}).get(moved[0])
            if change is not None:
                globals_[name] = _uncertainty.shifted(globals_[name], moved[1]*change)
    token = _TRIAL.set((globals_, cells))
    try:
        # the sides of an equation in index notation, element by element
        return _index.aligned([None if code is None else eval(code, globals_) for code in codes])
    finally:
        _TRIAL.reset(token)


def _made_again(made_of, values, given=()):
    """A vector of unknown functions, made again of what the relation
    `made_of` says it's made of (:attr:`Relation.stands`), with `values`
    for the names: the functions' solutions, or the values tried for them

    :param given: the names among `values` that are unknowns' values, which
        the names the relation read when it was written don't replace
    """
    scope = dict(values)
    scope.update((name, value) for name, value in made_of.bindings.items() if name not in given)
    for name, inner in made_of.standing.items():
        if name not in scope:
            scope[name] = _made_again(inner, values, given)
    return eval(made_of.codes()[1], scope)


def _numeric(block, variables, namespace, registry, known, relations=None, trials=None):
    """``(values, None)``: the block's solution found numerically, or
    ``(None, why not)``

    :param relations: the relations to hold, if not the block's
    :param trials: ``trials(x)``, the values of the block's unknowns for
        the numbers `x`, if not the variables' values themselves
    """
    import numpy as np
    from scipy.optimize import least_squares

    from .. import display

    if relations is None:
        relations = block.relations
    if trials is None:
        def trials(x):
            return {v.name: v.quantity(xi) for v, xi in zip(variables, x)}
    n = len(relations)
    # what's searched is real numbers: two, its parts, for a variable that can be complex
    low = np.array([v.low for v in variables for _ in range(1 + v.complex)])
    high = np.array([v.high for v in variables for _ in range(1 + v.complex)])
    both = any(v.complex for v in variables)

    def packed(values):
        return np.array([part for v, value in zip(variables, values)
                         for part in ((value.real, value.imag) if v.complex else (value,))], dtype=float)

    def values_at(x):
        x = iter(x)
        return [complex(next(x), next(x)) if v.complex else float(next(x)) for v in variables]

    def differences(found, scales):
        found = [d / s for (d, _), s in zip(found, scales)]
        return np.array([part for d in found for part in (d.real, d.imag)] if both else found)

    def sides(x):
        values = trials(values_at(x))
        out = []
        for rel in relations:
            lhs, rhs = _evaluate(rel, namespace, registry, known, values)
            try:
                out.append(_sized(lhs, rhs))
                if _MOVED.get() is not None:
                    out[-1] = (out[-1][0] + _typed_change(rel, namespace, known), out[-1][1])
            except Exception as error:
                if _is_dimension_error(error):
                    error.relation = rel
                raise
        return out

    last_error = None
    starts, nowhere, several = _starts(variables), None, None
    if len(variables) == 1 and n == 1 and not variables[0].guessed and not variables[0].complex:
        crossings, nowhere = _crossings(relations[0], variables[0], namespace, known, sides)
        starts = [*(np.array([x]) for x in crossings[:1]), *starts]
        if len(crossings) > 1:
            several = (f"the first of {len(crossings)} found; the next is near "
                       f"{_magnitude_text(variables[0], crossings[1])}. Give a guess for another, as "
                       "Unknown(..., guess=...)")
    for start in map(packed, starts):
        try:
            tried = sides(start)
            scales = [s if s > 0 else 1.0 for _, s in tried]
            both = both or any(_complex.is_complex(d) for d, _ in tried)  # a real unknown among complex numbers
            given = sum(1 + _complex.is_complex(d) for d, _ in tried)
            if any(v.complex for v in variables) and given < len(start):
                return None, _Exact(f"a complex number is two real ones: there are {len(start)} to find, and the "
                                    f"equations give {given}")
        except Exception as error:
            if _is_dimension_error(error):
                rel = getattr(error, "relation", None)
                where = rel.reference() if rel is not None else "an equation"
                return None, _Exact(f"the units in {where} don't match ({error})")
            last_error = error
            continue

        beyond = []  # the points where an equation couldn't be worked out, each with its error

        def residuals(x):
            try:
                return differences(sides(x), scales)
            except Exception as error:
                beyond.append((np.array(x, dtype=float), error))
                return np.full(n * (1 + both), 1e3)

        try:
            result = least_squares(residuals, start, bounds=(low, high), x_scale="jac", xtol=1e-14,
                                   ftol=1e-14, gtol=1e-14, max_nfev=200 * (n + 1))
        except Exception as error:
            last_error = error
            continue
        try:
            final = sides(result.x)
        except Exception as error:
            last_error = error
            continue
        # A side that is zero (d(theta)/d(x) == 0 at a fin's tip) says nothing
        # of how large the equation's terms are: how far the unknowns move it
        # does. Only rounding is allowed for: 1e-6 of 300 K would be too much.
        # Where the search stops at the end of a property's data, the small step
        # that measures it can't be worked out, and says nothing of that either:
        # counted, it would let any difference pass
        moves, stopped = np.abs(result.jac), None
        for x, error in beyond:
            moved = np.flatnonzero(x != result.x)
            if len(moved) == 1 and abs(x - result.x)[moved[0]] <= 1e-6*max(1.0, abs(result.x[moved[0]])):
                moves[:, moved[0]], stopped = 0.0, error
        terms = np.max((moves @ np.abs(result.x)).reshape(n, 1 + both), axis=1) * scales
        if all(abs(d) <= max(display.check_tolerance * size, 1e-10 * term, 1e-300) or abs(d) < 1e-12
               for (d, size), term in zip(final, terms)):
            _sources.record_software("SciPy", "solving equations")
            return trials(values_at(result.x)), several
        last_error = stopped or last_error
    if nowhere is not None:
        return None, _Exact(nowhere)
    if last_error is not None:
        return None, f"no numeric solution found ({type(last_error).__name__}: {last_error})"
    return None, "no numeric solution found from the guesses tried: give a guess, as Unknown(..., guess=...)"


def _magnitude_text(variable, value) -> str:
    """`value` of a :class:`Variable` as text, in the units it's shown in"""
    if variable.units is None:
        return _digits.as_text(value, 4)
    shown = variable.quantity(value)
    shown = shown.to(variable.display) if variable.display else shown
    return f"{_digits.as_text(float(shown.magnitude), 4)} {shown.units:~P}"


def _crossings(rel, variable, namespace, known, sides):
    """``(values, why not)``: for an equation of a partial differential
    equation's solution, ``T(t=t_x, x=0*m) == T_1``, the values of unknown
    `variable`, a time or a place, near which it holds, the first one
    first. How fast the solution changes differs so much along it that a
    search from one guess can miss them all, so it's looked at all along;
    ``([], None)`` for any other equation"""
    import numpy as np

    from ..units import Quantity

    names = {name for code in rel.codes() if code is not None for name in code.co_names}
    found = [rel.bindings.get(n, known.get(n, namespace.get(n))) for n in sorted(names)]
    found = [f for f in found if isinstance(f, _calculus.SolvedFunction)]
    grids = {id(s): (s, of) for f in found for s, of in _calculus.solutions_in(f)}
    if len(grids) != 1 or variable.units is None:
        return [], None
    (solution, of), = grids.values()
    looked = []
    for place, points in solution.looked_at():
        units = getattr(of[place], "units", None)
        if units is None or not Quantity(1, units).check(Quantity(1, variable.units).dimensionality):
            continue
        points = np.array(Quantity(points, units).to(variable.units).magnitude, dtype=float)
        differences = []
        for x in points:
            try:
                differences.append(float(sides(np.array([x]))[0][0]))
            except Exception:
                differences.append(np.nan)
        differences = np.array(differences)
        change = np.sign(differences[:-1])*np.sign(differences[1:]) < 0
        inside = (points[:-1] >= variable.low) & (points[1:] <= variable.high)
        if (at := np.flatnonzero(change & inside)).size:
            # where a straight line between the two would cross
            part = differences[at]/(differences[at] - differences[at + 1])
            return [float(v) for v in points[at] + part*(points[at + 1] - points[at])], None
        if np.any(np.isfinite(differences)):
            looked += [_magnitude_text(variable, points[0]), _magnitude_text(variable, points[-1])]
    if not looked:
        return [], None
    return [], f"it doesn't hold anywhere from ${name_latex(variable.name)}$ = {looked[0]} to {looked[-1]}"


def _starts(variables):
    """Starting points: the guesses, then a few others, always the same"""
    import numpy as np

    first = [_clip(v.guess, v) for v in variables]
    yield first
    for factor in (2.0, 0.5, 10.0, 0.1, -1.0):
        point = [_clip(v.guess * factor if v.guess else factor, v) for v in variables]
        if not np.allclose(point, first):
            yield point


def _clip(x, variable):
    """`x` strictly inside the variable's bounds"""
    if variable.complex:
        return x
    low, high = variable.low, variable.high
    span = (high - low) if math.isfinite(high - low) else max(abs(x), 1.0)
    margin = 1e-6 * span
    if math.isfinite(low) and x <= low:
        x = low + margin if not math.isfinite(high) else low + 0.01 * span
    if math.isfinite(high) and x >= high:
        x = high - margin if not math.isfinite(low) else high - 0.01 * span
    return x


# ---------------------------------------------------------------- results


def name_latex(name: str | Cell | Indexed) -> str:
    """Variable `name` as LaTeX: ``T_{2}`` for ``T[2]``"""
    from ..display import name_to_latex

    if isinstance(name, Element):
        return _unknowns.element_latex(_unknowns.element_symbol(name.base, name.index))
    return name_to_latex(str(name))


def _join(parts) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def references(relations: list[Relation], cell: CellRef | None = None) -> str:
    """How the report names `relations`: ``(3), (5) and lines 7
    and 9``, an equation by its label's number if it has one, else by its
    line, with its cell when that isn't `cell`"""
    labeled = []
    kept = []  # by Equation(..., solve=True): named by their text
    lines = {}
    for rel in sorted(relations, key=lambda r: (r.line or 0)):
        if rel.label is not None:
            if f"({rel.label})" not in labeled:
                labeled.append(f"({rel.label})")
            continue
        if rel.line is None and rel.cell is not None and rel.cell.noun == "equation":
            if f"`{rel.source}`" not in kept:
                kept.append(f"`{rel.source}`")
            continue
        other = cell is not None and rel.cell is not None and _elsewhere(rel, cell)
        where = rel.cell.text() if other else ""
        noun = rel.cell.noun if rel.cell is not None else "line"
        found = lines.setdefault((where, noun), [])
        if rel.line is not None and rel.line not in found:
            found.append(rel.line)
    parts = labeled + kept
    # this cell's lines first
    for (where, noun), numbers in sorted(lines.items(), key=lambda item: item[0][0] != ""):
        text = (f"{noun} " if len(numbers) == 1 else f"{noun}s ") + _join([str(n) for n in numbers])
        parts.append(text + (f" of {where}" if where else ""))
    return _join(parts)


def _write(block, namespace, registry, known, cell, add_column=None):
    """Put the block's values in the namespace or their tables, and keep
    where they came from"""
    provenance = list(block.relations) + list(block.checks)
    for rel in block.relations:
        for name in rel.variables:
            if name in block.values:
                continue
            earlier = registry.solved.get(name)
            if earlier is not None:
                provenance.extend(r for r in earlier.relations if r not in provenance)
            gave = registry.given.get(name)
            if gave is not None and gave not in provenance:
                provenance.append(gave)
                block.given.append(gave)
    for name, value in block.values.items():
        stored = _store(name, value, namespace, add_column)
        before = registry.entries.pop(name, None)
        registry.solved[name] = Solved(name, stored, provenance, block.method, cell, before=before)
        logger.debug("solved %s = %s (%s)", name, value, block.method)
    _sources.add(block.records)


def _store(name, value, namespace, add_column=None):
    """Store solved `value` for variable `name`: the value kept, as
    reading it gives it"""
    if isinstance(name, _unknowns.Cell):
        name.column[name.state] = value
    elif isinstance(name, _unknowns.Indexed):
        if name.base not in namespace and add_column is not None:
            # cp[3] with no cp: a column, as cp[3] = 4.18 adds
            add_column(name.base, value, name.index)
        namespace[name.base][name.index] = value
    else:
        namespace[name] = value
    kept = current(name, namespace)
    return value if kept is _MISSING else kept


def restore(name: str | Cell, value: Quantity | float, namespace: dict[str, Any]) -> None:
    """Put `value`, the very object variable `name` held, back after a
    line that stores into it was drawn again (``_MISSING``: take away
    what it stored)"""
    if value is _MISSING:
        clear(name, namespace)
    elif isinstance(name, _unknowns.Cell):
        name.column.dict[name.state] = value
    elif isinstance(name, _unknowns.Indexed):
        container = namespace[name.base]
        container.dict[getattr(container, "_key", lambda k: k)(name.index)] = value
    elif isinstance(name, str) and name.isidentifier():
        namespace[name] = value


def holds(name: str | Cell | Indexed, solved: Solved, namespace: dict[str, Any]) -> bool:
    """Whether variable `name` still holds the value the solver gave it"""
    now = current(name, namespace)
    return now is not _MISSING and now is solved.value


def sourced(name: str | Cell | Indexed, registry: Registry, namespace: dict[str, Any]) -> bool:
    """Whether variable `name` has the value the solver gave it, or the
    value an assignment gave it as an unknown: a line that used it
    as an unknown can be drawn again with it"""
    solved = registry.solved.get(name)
    if solved is not None:
        return holds(name, solved, namespace)
    return name in registry.given and current(name, namespace) is not _MISSING


def found(name: str | Cell | Indexed, registry: Registry, namespace: dict[str, Any]) -> bool:
    """Whether variable `name` isn't an unknown any more: it has the value
    the solver or an assignment gave it, or one a later line gave it since
    (``T_s = T_s.to('degC')``)"""
    now = current(name, namespace)
    return sourced(name, registry, namespace) or now is not _MISSING and not _unknowns.contains_unknown(now)


def clear(name: str | Cell | Indexed, namespace: dict[str, Any]) -> None:
    """Take solved variable `name`'s value away"""
    if isinstance(name, _unknowns.Cell):
        column = name.column
        if hasattr(column, "_pop"):
            column._pop(name.state)
        else:
            column.dict.pop(name.state, None)
    elif isinstance(name, _unknowns.Indexed):
        container = namespace.get(name.base)
        if container is not None and hasattr(container, "dict"):
            key = getattr(container, "_key", lambda k: k)(name.index)
            if hasattr(container, "_pop"):
                container._pop(key)
            else:
                container.dict.pop(key, None)
    else:
        namespace.pop(name, None)


def close(relations: list[Relation], closed: bool | CellRef = True) -> None:
    """Take `relations` out of use (:attr:`Relation.closed`), or with
    `closed` ``False``, put them back"""
    for rel in relations:
        rel.whole.closed = closed


def forget_cell(registry: Registry, namespace: dict[str, Any], cell: CellRef, given: bool = True) -> list:
    """Before `cell` runs again: take away the values solved with its
    relations, or given by them, and drop its relations. The values
    other cells' relations took part in are cleared too, and those
    relations dropped until their cells run again. An unknown another
    cell made is that unknown again, as it was before it was solved, so
    `cell` finds what it found on its first run. The relations `cell`
    took out of use are back in use, until it does so again.

    :param given: take the values its assignments gave unknowns
        away too, so it shows them as unknowns, as on its first run: only
        when the cell solves. With the solver off, a value an assignment
        gave stays

    :returns: ``(name, cell)`` for each value cleared that another
        cell's relations helped solve, for the note
    """
    def mine(rel):
        return cell.same(rel.cell, rel.statement)

    for rel in registry.relations + registry.limits:
        if isinstance(rel.closed, CellRef) and cell.reruns(rel.closed):
            rel.closed = False
    # the unknowns of this cell's equations, which it enters again: not
    # those of equations out of use, whose names another cell may have
    # given values since
    entered = {v for rel in registry.relations if mine(rel) and not rel.closed for v in rel.variables}
    others = []
    stale = set()
    for name, solved in list(registry.solved.items()):
        if name not in entered and not any(mine(rel) for rel in solved.relations):
            continue
        held = holds(name, solved, namespace)
        if held:
            clear(name, namespace)
        del registry.solved[name]
        before = solved.before
        if held and before is not None and before.cell is not None and not cell.reruns(before.cell):
            # an earlier cell's unknown again, in the units that cell gave it
            registry.entries.setdefault(name, before)
        if solved.entry is not None:
            # the optimizer's value: an unknown (a design variable) again,
            # and the other cells' equations still hold
            registry.entries[name] = solved.entry
            close(solved.relations, False)
            continue
        auto = registry.columns.get(getattr(name, "base", None))
        if auto is not None and auto.statement.endswith("(solved)") and not auto.column.dict:
            # the column the solver added for cp[3]: added again if solved again
            registry.drop_column(auto.name)
        other = [rel for rel in solved.relations if not mine(rel)]
        stale.update(map(id, other))
        cells = []
        for rel in other:
            if rel.cell is not None and not any(rel.cell is c for c in cells):
                cells.append(rel.cell)
        if cells:
            others.append((name, cells))
    for name, rel in list(registry.given.items()):
        if mine(rel):
            if given and current(name, namespace) is rel.given:
                clear(name, namespace)
            del registry.given[name]
    registry.relations = [rel for rel in registry.relations if not mine(rel) and id(rel) not in stale]
    registry.limits = [rel for rel in registry.limits if not mine(rel)]
    kept = set(registry.relations)
    for key in [k for k in registry.failed if not k[0] <= kept]:
        del registry.failed[key]
    return others
