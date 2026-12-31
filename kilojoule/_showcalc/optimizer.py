"""The optimizer: ``maximize``, ``minimize`` and
``target`` over design variables, in a ``%%kilojoule`` cell

A design variable, ``r_p = Design(bounds=(2, 30))`` or ``D =
Design("in", values=[0.5, 0.75, 1])``, is an unknown that the equations
leave free. ``maximize(eta_th)`` picks the design variables that make
``eta_th`` largest:

- **What it searches.** Every design variable the objective depends on,
  through the cell's equations and those of earlier cells (the solver's
  relations, :mod:`~kilojoule._showcalc.solver`), that isn't optimized
  yet; ``over=`` names them instead. The limits (``x[6] >= 0.88``
  statements) that depend on those design variables apply.
- **A trial point.** The design variables are given trial values, the
  equations that the objective and the limits need are solved block by
  block, as the solver splits them (an assignment's right side is just
  worked out; any other block is solved numerically, from the last
  point's solution), and the objective and the limits are evaluated. A
  point where that fails (a state outside a property's range) is
  infeasible: skipped, and counted in a note.
- **Symbolically first** (``method="auto"``): when the objective works
  out to a formula in the design variables (no property calls), where
  its gradient is zero and on the boundary of the ranges, each candidate
  worked out by the model; otherwise numerically.
- **The search.** Every combination of listed values, up to
  :data:`max_combinations` (past it, for ``maximize`` and ``minimize``,
  seeded differential evolution); over ranges, for each combination, a grid
  of :data:`grid_points` across each range (fewer each for more
  variables), so that a second peak isn't taken for the best, then a
  local search from the grid's best point: Brent's method for one
  variable, L-BFGS-B for more, SLSQP with limits. Everything is
  deterministic, so running a cell again gives the same result.
- **A target** (``target(dp, Quantity(50, 'kPa'))``): the score is
  the miss's size. Over one range, the grid's crossings of the target are
  refined with Brent's method; more than one design meeting it, or a
  target met along a curve over two ranges, is an error. With none, the
  closest design, found as ``minimize`` finds its optimum.
- **The result.** The design variables and every value solved on the
  way are written back as the solver writes its values, tagged
  with the call: running its cell again clears them, and the design
  variables are design variables again. The report says what was
  searched, the best value and design, how it was found, and warns of
  an optimum at the end of a range, a limit that holds with equality,
  and infeasible points.
"""

from __future__ import annotations

import ast
import itertools
import logging
import math
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from . import solver as _solver
from . import unknowns as _unknowns
from .._uncertainty import _core as _uncertainty
from ..references import _sources

if TYPE_CHECKING:
    import pint
    import sympy
    from .._plain import _Opaque
    from ..units import Quantity
    from .solver import CellRef
    from .unknowns import Cell, Registry

logger = logging.getLogger(__name__)

#: how many points across one design variable's range the grid has (the
#: ``optimize.grid_points`` setting); with more variables, fewer each
grid_points = 21
#: the most combinations of listed values tried (the
#: ``optimize.max_combinations`` setting)
max_combinations = 1000

#: how many points a trade-off finds on its front over ranges (its
#: ``points=``)
front_points = 11

#: the most ranges a symbolic search takes: each more triples the faces
#: of the box it compares
_SYMBOLIC_RANGES = 3

#: the longest formula, in sympy's operations, the symbolic search
#: differentiates
_MAX_OPERATIONS = 200

#: how many points across each range check a symbolic optimum, by the
#: number of ranges (the objective's formula is cheap to work out)
_CHECK_POINTS = {1: 401, 2: 61, 3: 21}

#: how close to the end of a range, as a fraction of it, is at its end
_AT_END = 1e-6


class _Infeasible(Exception):
    """A trial point that can't be evaluated"""


class _NoSymbolic(Exception):
    """Why a search can't be done symbolically: it's done numerically
    instead, unless ``method="symbolic"``"""


class _UnitsMismatch(TypeError):
    """A target in units the objective's values don't convert to: an
    error in the call, not an infeasible point"""


@dataclass
class _Design:
    """A design variable searched"""

    name: object
    entry: object
    values: tuple | None = None
    """the values allowed, for a list"""
    variable: object = None
    """for a range, its :class:`~kilojoule._showcalc.solver.Variable`
    (units, bounds and guess)"""

    def at(self, u):
        """The value a fraction `u` along its range"""
        v = self.variable
        return v.quantity(v.low + float(u) * (v.high - v.low))


@dataclass
class Point:
    """A trial point: the design variables' values, and what came of
    them"""

    designs: dict
    """name -> value"""
    known: dict = field(default_factory=dict)
    """name -> value: the design variables and every value solved"""
    value: object = None
    """the objective's value"""
    score: float | None = None
    """what's minimized: the objective in base SI units, negated to
    maximize; ``None`` if the point couldn't be evaluated"""
    margins: list = field(default_factory=list)
    """``(margin, size)`` for each limit: how far inside it the point is
    (negative outside), in base SI units, and the larger side"""
    error: str | None = None
    miss: float | None = None
    """for a target, the objective less the target, in the target's
    units"""
    values: tuple = ()
    """for a trade-off, each goal's value"""
    scores: tuple = ()
    """each goal's score, what's minimized: the first is `score`"""
    misses: tuple = ()
    """each goal's miss, for a target goal, else ``None``"""
    u: tuple = ()
    """the range variables' fractions along their ranges"""
    grid: bool = False
    """whether it's one of the grid's points, rather than the local
    search's"""
    followed: bool = False
    """whether its values have their uncertainty (:meth:`Search.follow`)"""

    def feasible(self, tolerance: float) -> bool:
        return self.score is not None and all(m >= -tolerance * max(s, 1e-300) or m >= -1e-12
                                              for m, s in self.margins)

    def violation(self) -> float:
        """How far outside the limits it is, each relative to its size"""
        return sum(max(0.0, -m) / max(s, 1e-300) for m, s in self.margins)


@dataclass
class Result:
    """What a search found"""

    best: Point | None
    evaluations: int
    method: str
    infeasible: list
    """the points that couldn't be evaluated"""
    ties: list = field(default_factory=list)
    """the other combinations of listed values as good as the best"""
    note: str | None = None
    """why nothing was found, if nothing was"""
    extra: int = 0
    """points evaluated after the search, for its plot or table"""
    evolution: tuple | None = None
    """past ``optimize.max_combinations``, ``(tried, combinations)``: how
    many combinations of listed values differential evolution tried"""


@dataclass
class Derivation:
    """How a symbolic search found its optimum, for the report"""

    kind: str
    """``"optimum"``: where the gradient is zero; ``"target"``: where the
    objective equals the target"""
    formula: object
    """the objective, a sympy expression in the ranges' symbols (each a
    magnitude in its variable's units), in the objective's units or the
    target's"""
    roots: list
    """``{symbol: number}`` for each real point where the gradient is
    zero (the objective equals the target), in the ranges or not"""
    points: list
    """the candidates, worked out by the model"""


@dataclass
class FrontResult:
    """What a trade-off found"""

    front: list
    """the points on the front, by the first goal's value"""
    anchors: list
    """each goal's best point alone, in the goals' order (from the
    front)"""
    evaluations: int
    method: str
    infeasible: list
    """the points that couldn't be evaluated"""
    note: str | None = None
    """why there's no front, if there isn't one"""


@dataclass
class Goal:
    """One objective of a search: ``maximize(eta_th)``, or one of a
    trade-off's"""

    kind: str
    """``"maximize"``, ``"minimize"`` or ``"target"``"""
    node: object
    """the objective as written, an expression"""
    objective: object
    """its value with the unknowns as symbols"""
    value: object = None
    """for a target, the value to aim for"""

    def __post_init__(self):
        self.text = ast.unparse(self.node)
        self.code = compile(ast.Expression(self.node), "<optimizer>", "eval")
        # a target in its own units: water's kg_w/m³ and plain kg/m³
        # differ in base units; a temperature's miss is a difference
        self.units = getattr(self.value, "units", None) if self.kind == "target" else None
        self.target = _scalar(self.value, "the target", self.units) if self.kind == "target" else None

    @property
    def formula_units(self) -> pint.Unit | None:
        """The units a symbolic formula has the objective in: a target's,
        but K or °R for one in °C or °F, which adds an offset to a power
        law (``T = (81 + 2.502e9/ε)**0.25 - 273.15``)"""
        from ..units import _OFFSET, ABSOLUTE_UNITS, is_offset_temperature

        if self.units is not None and is_offset_temperature(self.value):
            return self.value.to(ABSOLUTE_UNITS[_OFFSET[self.value._units]]).units
        return self.units

    @property
    def formula_target(self) -> float:
        """The target in :attr:`formula_units`, as a number"""
        if self.formula_units == self.units:
            return self.target
        return _scalar(self.value.to(self.formula_units), "the target", self.formula_units)

    def score(self, number: float) -> float:
        """What's minimized for the objective's value `number`"""
        if self.kind == "target":
            return abs(number - self.target)
        return -number if self.kind == "maximize" else number


class Search:
    """One call of ``maximize`` or ``minimize`` in a ``%%kilojoule`` cell

    :param kind: ``"maximize"`` or ``"minimize"``
    :param node: the objective as written, an expression
    :param objective: its value with the unknowns as symbols
    :param over: the design variables named by ``over=``, or ``None``
    :param missing: the cell's ``missing(node)``: the unknowns an
        expression reads
    :raises ValueError: if the search can't be set up: the objective
        depends on no design variable, or on an unknown nothing
        determines; ``over=`` names one it doesn't depend on, or leaves
        out one it does; an equation determines a design variable
    """

    def __init__(self, kind: str, node: ast.expr | None, objective: Quantity | _Opaque | sympy.Basic | None,
                 over: list[Quantity | sympy.Basic] | None, namespace: dict[str, Any], registry: Registry,
                 missing: Callable, line: int, statement: str, value: Quantity | float | None = None,
                 tol: Quantity | float | None = None, goals: list[Goal] | None = None, points: int | None = None,
                 method: str = "auto") -> None:
        from .. import display

        self.kind = kind
        self.method = method
        """``"auto"``: symbolically where the objective is a formula in
        the design variables, else numerically; ``"symbolic"`` or
        ``"numeric"`` only"""
        self._symbolic_off = None  # why not, once a symbolic attempt timed out
        self.derivations = {}
        """the listed values' key -> the :class:`Derivation` of a symbolic
        search with them, for the report"""
        self.goals = goals if goals is not None else [Goal(kind, node, objective, value)]
        node, objective = self.goals[0].node, self.goals[0].objective
        self.points = points
        self.node = node
        self.objective = objective
        self.namespace = namespace
        self.registry = registry
        self.line = line
        self.statement = statement
        self.tolerance = display.check_tolerance
        self.text = ast.unparse(node)
        self.called = f"{kind}({self.text})"
        self.value = value
        if kind == "target":
            from .optimizer_views import _value_text

            self.called = f"target({self.text}, {_value_text(value)})"
            self._units = self.goals[0].units
            self.target = self.goals[0].target
            self._absolute = _absolute_tolerance(tol, self._units)
            self._relative = (float(getattr(tol, "magnitude", tol)) if self._absolute is None and tol is not None
                              else self.tolerance)
            self._largest = 0.0
        # maximize's and minimize's tol=: how near the best counts as the
        # optimum, in the score's base SI units, or as a fraction of it
        self._optimum_absolute = self._optimum_relative = None
        self._tol_text = None
        if kind in ("maximize", "minimize") and tol is not None:
            from .optimizer_views import _value_text

            if hasattr(tol, "units") and not tol.dimensionless:
                from ..units import Quantity

                amount = Quantity(tol.magnitude, _difference_units(tol.units))
                self._optimum_absolute = float(amount.to_base_units().magnitude)
                self._tol_text = _value_text(tol)
            else:
                self._optimum_relative = float(getattr(tol, "magnitude", tol))
                self._tol_text = f"{self._optimum_relative * 100:g} % of the optimum"
        if kind == "tradeoff":
            self.called = "tradeoff(" + ", ".join(f"{g.kind}={g.text}" for g in self.goals) + ")"
        self.code = self.goals[0].code
        read = {n.id for g in self.goals for n in ast.walk(g.node)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        self.bindings = {name: namespace[name] for name in read if name in namespace}
        self._cache = {}
        self._guesses = {}
        self.evaluations = 0
        self._prepare(over, missing)

    # ------------------------------------------------------------ the system

    def _prepare(self, over, missing):
        registry = self.registry
        entries = registry.entries
        self.all_designs = {name for name, entry in entries.items()
                            if entry.declaration is not None and entry.declaration.design}
        relations = [rel for rel in _solver.active(registry, self.namespace)
                     if not any(_solver.is_function_variable(v, registry) for v in rel.variables)]
        # matrix equations aren't solved for each trial of the design
        # variables yet
        relations = [rel for rel in relations if not rel.vectors and rel.residuals is None]
        adjacency = {rel: [v for v in dict.fromkeys(rel.variables) if v in entries and v not in self.all_designs]
                     for rel in relations}
        over_blocks, square, checks = _solver.decomposed(relations, registry, adjacency)
        self._order = square
        self._block_of = {v: block for block in square for v in block.variables}
        self._over_vars = {v for block in over_blocks for v in block.variables}
        self._over_rels = [rel for block in over_blocks for rel in block.relations] + list(checks)
        self._relations_of = {}
        for rel in relations:
            for v in adjacency[rel]:
                self._relations_of.setdefault(v, []).append(rel)

        reads = []
        for goal in self.goals:
            reads.extend(n for n in missing(goal.node) if n not in reads)
        blocks, designs, undetermined, overdetermined = self._closure(reads)
        if vectors := [n for n in undetermined if n in entries and _unknowns.is_vector(entries[n].value)]:
            raise ValueError(
                f"{self.called}: the objective depends on {_names(vectors)}, from a matrix equation, and the "
                "optimizer doesn't solve matrix equations for each trial of the design variables yet: write "
                "each element as an equation, with a name of its own (d_1, d_2)")
        if undetermined:
            raise ValueError(
                f"{self.called}: the objective depends on {_names(undetermined)}, which nothing "
                "determines: give " + ("it" if len(undetermined) == 1 else "them")
                + " a value or an equation, or declare " + ("it" if len(undetermined) == 1 else "them")
                + " a design variable, with Design(...)")
        if overdetermined:
            raise ValueError(self._overconstrained(overdetermined))
        if not designs:
            raise ValueError(
                f"{self.called}: the objective doesn't depend on a design variable that isn't "
                "optimized yet: declare one with Design(...), and work the objective out from it")
        named = self._named(over) if over is not None else None
        if named is not None:
            extra = [n for n in named if n not in designs]
            if extra:
                raise ValueError(
                    f"{self.called}: over= names {_names(extra)}, but the objective doesn't depend on "
                    + ("it" if len(extra) == 1 else "them"))
        searched = set(named) if named is not None else set(designs)

        # the limits on the design variables searched
        self.limits = []
        for rel in registry.limits:
            if rel.closed:
                continue
            unknown = [v for v in rel.variables if v in entries]
            if not unknown or any(v not in entries and _solver.current(v, self.namespace) is _solver._MISSING
                                  for v in rel.variables):
                continue
            more, its_designs, its_undetermined, its_over = self._closure(unknown)
            if not its_designs & searched:
                continue
            if its_undetermined:
                raise ValueError(
                    f"{self.called}: the limit on {rel.reference()}, `{rel.source}`, depends on "
                    f"{_names(its_undetermined)}, which nothing determines: give "
                    + ("it" if len(its_undetermined) == 1 else "them") + " a value or an equation")
            if its_over:
                raise ValueError(self._overconstrained(its_over))
            self.limits.append(rel)
            blocks.extend(b for b in more if b not in blocks)
            designs |= its_designs
        left = designs - searched
        if left:
            raise ValueError(
                f"{self.called}: the search depends on {_names(sorted(left, key=str))} too, which "
                "over= leaves out: give " + ("it" if len(left) == 1 else "them") + " a value, or add "
                + ("it" if len(left) == 1 else "them") + " to over=")
        self.blocks = [block for block in self._order if block in blocks]
        order = sorted(designs, key=lambda n: entries[n].line or 0)
        self.designs = []
        for name in order:
            entry = entries[name]
            if entry.declaration.values is not None:
                self.designs.append(_Design(name, entry, values=tuple(entry.declaration.values)))
            else:
                self.designs.append(_Design(name, entry, variable=_solver._variable(name, registry)))
        self.lists = [d for d in self.designs if d.values is not None]
        self.ranges = [d for d in self.designs if d.values is None]
        self.relations = [rel for block in self.blocks for rel in block.relations]

    def _closure(self, start):
        """``(blocks, design variables, undetermined, overconstrained)``:
        what working out the unknowns `start` takes"""
        entries = self.registry.entries
        queue = list(start)
        seen = set()
        blocks, designs, undetermined, over = [], set(), [], []
        under = []
        while queue:
            name = queue.pop(0)
            if name in seen:
                continue
            seen.add(name)
            if name in self.all_designs:
                designs.add(name)
                continue
            if name not in entries:
                continue  # it has a value
            block = self._block_of.get(name)
            if block is None:
                if name in self._over_vars:
                    over.append(name)
                    continue
                # more unknowns than equations: the names nothing gives a
                # value, not those worked out from them, are named
                under.append(name)
                queue.extend(v for rel in self._relations_of.get(name, ()) for v in rel.variables)
                continue
            if block not in blocks:
                blocks.append(block)
                queue.extend(v for rel in block.relations for v in rel.variables)
        free = [n for n in under if entries[n].kind != "depends"]
        undetermined.extend(free or under)
        # an equation of design variables alone determines one
        for rel in self._over_rels:
            if rel.variables and all(v in self.all_designs for v in rel.variables if v in entries) and \
                    any(v in designs for v in rel.variables) and rel not in over:
                over.append(rel)
        return blocks, designs, undetermined, over

    def _overconstrained(self, found) -> str:
        names = [f for f in found if not isinstance(f, _solver.Relation)]
        rels = [f for f in found if isinstance(f, _solver.Relation)]
        rels += [rel for rel in self._over_rels if any(v in names for v in rel.variables) and rel not in rels]
        where = f" ({_solver.references(rels)})" if rels else ""
        return (f"{self.called}: with the design variables given values, there are more "
                f"equations than unknowns{where}: an equation determines a design variable, which the equations "
                "must leave free. Take the equation out, or make the variable an Unknown(...) for the solver")

    def _named(self, over) -> list:
        """The registry names of the design variables `over` lists"""
        found = []
        for item in over:
            symbol = _unknowns._magnitude(item)
            name = next((n for n in self.all_designs if _unknowns._magnitude(self.registry.entries[n].value) == symbol),
                        None)
            if name is None:
                raise ValueError(f"{self.called}: over= names {item}, which is optimized already")
            found.append(name)
        return found

    # ------------------------------------------------------------ a trial point

    def evaluate(self, designs: dict[str | Cell, Any], u: tuple[float, ...] = ()) -> Point:
        """The point with the design variables' values `designs`"""
        key = tuple((str(n), _key(v)) for n, v in designs.items())
        found = self._cache.get(key)
        if found is not None:
            return found
        self.evaluations += 1
        point = Point(dict(designs), u=tuple(u))
        known = dict(designs)
        with _quiet():
            self._trial(point, known)
        self._cache[key] = point
        return point

    def _check_units(self, value, goal=None):
        """A target's value must be in units the objective's values
        convert to (water's kg_w/m³ to kg/m³): checked here, as the
        objective may have had no units until the search gave it
        values"""
        goal = goal or self.goals[0]
        has = hasattr(value, "units") and not value.dimensionless
        if goal.units is None and not has:
            return
        if goal.units is not None and has:
            try:
                value.to(goal.units)
                return
            except Exception:
                pass
        shown = f"{value.units:~P}" if has else "no units"
        what = "the objective's" if len(self.goals) == 1 else f"`{goal.text}`'s"
        raise _UnitsMismatch(f"{self.called}: the target doesn't convert to {what} units ({shown})")

    def _trial(self, point, known):
        """Work out `point`: its blocks, the objective and the limits"""
        try:
            for block in self.blocks:
                self._solve(block, known)
            values = _solver.evaluate_codes(tuple(g.code for g in self.goals), self.bindings, self.namespace, known)
            numbers = []
            for goal, value in zip(self.goals, values):
                if goal.kind == "target" and not _unknowns.contains_unknown(value):
                    self._check_units(value, goal)
                what = "the objective" if len(self.goals) == 1 else f"`{goal.text}`"
                numbers.append(_scalar(value, what, goal.units))
            value, score = values[0], numbers[0]
            margins = [self._margin(rel, known) for rel in self.limits]
        except _UnitsMismatch:
            raise
        except _Infeasible as error:
            point.error = str(error)
        except Exception as error:
            point.error = f"{type(error).__name__}: {error}"
        else:
            point.known, point.value, point.margins = known, self._in_units(value), margins
            point.values = tuple(self._in_units(v, g) for v, g in zip(values, self.goals))
            point.scores = tuple(g.score(x) for g, x in zip(self.goals, numbers))
            point.misses = tuple(x - g.target if g.kind == "target" else None for g, x in zip(self.goals, numbers))
            if self.kind == "tradeoff":
                point.score = point.scores[0]
            elif self.kind == "target":
                point.miss = score - self.target
                point.score = abs(point.miss)
                self._largest = max(self._largest, abs(score))
            else:
                point.score = -score if self.kind == "maximize" else score

    def _solve(self, block, known):
        """Solve `block` with the values `known`, adding its values"""
        registry = self.registry
        name = self._assigned(block)
        if name is not None:
            rel = block.relations[0]
            value = _solver.evaluate_codes((rel.codes()[1],), rel.bindings, self.namespace, known)[0]
            if _unknowns.contains_unknown(value):
                raise _Infeasible(f"{rel.reference()} gave no value")
            known[name] = _like(value, registry.entries.get(name))
            return
        variables = [_solver._variable(name, registry) for name in block.variables]
        for v in variables:
            last = self._guesses.get(v.name)
            if last is not None:
                v.guess = _solver._clip(last, v)
        values, note = _solver._numeric(block, variables, self.namespace, registry, known)
        if values is None:
            block_copy = _solver.Block(list(block.relations), list(block.variables))
            _solver._solve_block(block_copy, self.namespace, registry, known, "auto")
            values, note = (block_copy.values or None), block_copy.note
        if values is None:
            raise _Infeasible(f"{_solver.references(block.relations)} couldn't be solved: {note}")
        for v in variables:
            try:
                self._guesses[v.name] = _solver._magnitude_in(values[v.name], v.units)
            except Exception:
                pass
        known.update(values)

    def _margin(self, rel, known):
        lhs, rhs = _solver.evaluate_codes(rel.codes(), rel.bindings, self.namespace, known)
        difference, size = _solver._sized(lhs, rhs)
        return (-difference if rel.op in ("<", "<=") else difference), size

    def _in_units(self, value, goal=None):
        """The objective's value in the units of its unknown, if it has
        them (an assignment's name); a target's in the target's units"""
        from ..units import display_units, mark_temperature

        goal = goal or self.goals[0]
        like = goal.value if goal.kind == "target" else goal.objective
        units = getattr(like, "units", None)
        if units is None or not hasattr(value, "to"):
            return value
        try:
            # an absolute temperature shown as its unknown is (in °C)
            return mark_temperature(value.to(units), display_units(like))
        except Exception:
            return value

    # ------------------------------------------------------------ the search

    def run(self) -> Result | FrontResult:
        """:meth:`_run`, with no uncertainty followed while it searches, then the values of what it found
        given theirs (:meth:`follow`). The libraries used count if it found something."""
        with _uncertainty.untracked(), _sources.capturing() as records:
            result = self._run()
        found = result.front if isinstance(result, FrontResult) else [result.best]
        found = [point for point in found if point is not None]
        _sources.add(records if found else [r for r in records if not _sources.is_software(r)])
        for point in found:
            self.follow(point)
        return result

    def follow(self, point: Point) -> Point:
        """Give the values of `point`, one the search evaluated, the
        uncertainty that what they're calculated from gives them

        A design is exact: it's a choice, not a measurement. What's
        calculated with it isn't, so the point's equations are worked out
        once more at the values found, with uncertainties followed. A
        block that can't be followed keeps its values as they are."""
        if point.followed or point.score is None or not _uncertainty.tracking():
            return point
        point.followed = True
        known = {d.name: _exact(point.designs[d.name]) for d in self.designs if d.name in point.designs}
        try:
            with _quiet(), _sources.capturing() as records:
                for block in self.blocks:
                    known.update(self._follow_block(block, known, point.known))
                values = _solver.evaluate_codes(tuple(g.code for g in self.goals), self.bindings, self.namespace, known)
        except Exception as error:  # an uncertainty never stops a search
            logger.debug("the uncertainty of an optimum couldn't be followed: %s", error, exc_info=True)
            return point
        # working them out again for the uncertainty isn't what found the design
        _sources.add([record for record in records if not _sources.is_software(record)])
        point.known = known
        point.designs = {name: known.get(name, value) for name, value in point.designs.items()}
        point.values = tuple(self._in_units(v, g) for v, g in zip(values, self.goals))
        point.value = point.values[0]
        return point

    def _follow_block(self, block, known, found):
        """The values of `block`'s variables, those of `found`, with the
        uncertainty that the values `known` give them"""
        name = self._assigned(block)
        if name is not None:
            rel = block.relations[0]
            value = _solver.evaluate_codes((rel.codes()[1],), rel.bindings, self.namespace, known)[0]
            return {name: _like(value, self.registry.entries.get(name))}
        values = {name: found[name] for name in block.variables}
        solved = _solver.Block(list(block.relations), list(block.variables), values=values,
                               unknowns=[_solver._variable(name, self.registry) for name in block.variables])
        _solver._follow_uncertainty(solved, self.namespace, self.registry, known)
        return solved.values

    @staticmethod
    def _assigned(block) -> str | Cell | None:
        """The variable that `block` gives a value by assignment, its right
        side worked out; ``None`` for equations to solve"""
        if len(block.relations) == 1 and len(block.variables) == 1:
            rel, name = block.relations[0], block.variables[0]
            if rel.target == name and rel.lhs is not None and not _reads(rel.rhs, name):
                return name
        return None

    def _run(self) -> Result | FrontResult:
        """Search, and give what was found"""
        combinations = 1
        for d in self.lists:
            combinations *= len(d.values)
        if combinations > max_combinations:
            if self.kind in ("maximize", "minimize") and self.method != "symbolic":
                return self._run_evolution(combinations)
            why = ("a symbolic search tries each one" if self.kind in ("maximize", "minimize") else
                   "a target must be shown met by one design only" if self.kind == "target" else
                   "a trade-off's front needs each one")
            raise ValueError(
                f"{self.called}: the listed values make {combinations} combinations, more than "
                f"optimize.max_combinations ({max_combinations}), and {why}: list fewer values, or raise the "
                "setting")
        if self.kind == "target":
            return self._run_target(combinations)
        if self.kind == "tradeoff":
            return self._run_tradeoff(combinations)
        results = []
        method = None
        methods = []
        symbolic_ties = []
        for combination in itertools.product(*(d.values for d in self.lists)):
            fixed = {d.name: v for d, v in zip(self.lists, combination)}
            if self.ranges:
                try:
                    best, method, ties = self._ranges(fixed)
                except _NoSymbolic as reason:
                    return Result(None, self.evaluations, "symbolically", [], note=f"no symbolic optimum: {reason}")
                symbolic_ties.extend(ties)
                methods.append(method)
            else:
                best = self.evaluate(fixed)
            results.append(best)
        everything = list(self._cache.values())
        infeasible = [p for p in everything if p.score is None]
        feasible = [p for p in results if p is not None and p.feasible(self.tolerance)]
        if self.lists:
            method = _listed_method(combinations, len(self.lists), len(self.ranges), methods)
        if not feasible:
            if any(p.score is not None for p in everything):
                worst = min((p for p in everything if p.score is not None), key=Point.violation)
                note = "no design found meets the limits" + self._closest(worst)
            elif infeasible:
                note = f"no design could be evaluated: {_where(infeasible[0], self)}{infeasible[0].error}"
            else:
                note = "no design found"
            return Result(None, self.evaluations, method, infeasible, note=note)
        best = min(feasible, key=lambda p: p.score)
        ties = [p for p in feasible + symbolic_ties if p is not best and abs(p.score - best.score) <= self._tie(best.score)]
        if self._tol_text is not None:
            method += f", to within {self._tol_text}"
        return Result(best, self.evaluations, method, infeasible, ties)

    def _run_evolution(self, combinations) -> Result:
        """Past :data:`max_combinations`: differential evolution
        (``scipy.optimize.differential_evolution``) over each list's
        index, an integer, and the ranges together, seeded so a re-run
        gives the same design; then the ranges searched again for the best
        combination it found. A heuristic: the report says how many
        combinations it tried."""
        import numpy as np
        from scipy.optimize import NonlinearConstraint, differential_evolution

        lists, n = len(self.lists), len(self.ranges)

        def point(x):
            fixed = {d.name: d.values[int(round(i))] for d, i in zip(self.lists, x[:lists])}
            return self._at(fixed, np.clip(x[lists:], 0.0, 1.0)) if n else self.evaluate(fixed)

        failed = 1e30  # finite, so the population's spread stays a number

        def fun(x):
            p = point(x)
            return failed if p.score is None else p.score

        constraints = ()
        if self.limits:
            def margins(x):
                p = point(x)
                if p.score is None:
                    return -np.ones(len(self.limits))
                return np.array([m / max(size, 1e-300) for m, size in p.margins])

            constraints = (NonlinearConstraint(margins, 0.0, np.inf),)
        bounds = [(0, len(d.values) - 1) for d in self.lists] + [(0.0, 1.0)] * n
        with _quiet():
            outcome = differential_evolution(fun, bounds, integrality=[True] * lists + [False] * n,
                                             constraints=constraints, seed=0, polish=False, maxiter=60,
                                             popsize=15, tol=self._optimum_relative or (
                                                 0.0 if self._optimum_absolute is not None else 1e-8),
                                             atol=self._optimum_absolute or 0.0)
        _sources.record_software("SciPy", "optimizing")
        tried = {tuple(_key(p.designs[d.name]) for d in self.lists) for p in self._cache.values()}
        best = point(outcome.x)
        method = (f"differential evolution over the {combinations} combinations of values"
                  + (" and the range" + ("s" if n > 1 else "") if n else "")
                  + f", as they're more than optimize.max_combinations ({max_combinations}), seeded; "
                  f"it tried {len(tried)} of them")
        fixed = {d.name: best.designs[d.name] for d in self.lists}
        if n:
            refined, how, ties = self._ranges(fixed)
            if refined is not None and refined.feasible(self.tolerance) and (
                    not best.feasible(self.tolerance) or refined.score <= best.score):
                best = refined
            method += f", then for the best: {how}"
        everything = list(self._cache.values())
        infeasible = [p for p in everything if p.score is None]
        if best.score is None or not best.feasible(self.tolerance):
            scored = [p for p in everything if p.score is not None]
            note = ("no design found meets the limits" + self._closest(min(scored, key=Point.violation)) if scored
                    else f"no design could be evaluated: {_where(infeasible[0], self)}{infeasible[0].error}"
                    if infeasible else "no design found")
            return Result(None, self.evaluations, method, infeasible, note=note)
        if self._tol_text is not None:
            method += f", to within {self._tol_text}"
        return Result(best, self.evaluations, method, infeasible, evolution=(len(tried), combinations))

    def _optimum_tolerance(self, reference):
        """`tol=` as an amount of the score, near the score `reference`, or
        ``None`` without one"""
        if self._optimum_absolute is not None:
            return self._optimum_absolute
        if self._optimum_relative is not None:
            return self._optimum_relative * max(abs(reference), 1e-300)
        return None

    def _tie(self, best) -> float:
        """How near the best score `best` another counts as a tie"""
        found = self._optimum_tolerance(best)
        return found if found is not None else self.tolerance * max(abs(best), 1e-300)

    def _ranges(self, fixed):
        """The best over the ranges with the listed values `fixed`:
        ``(best, method, ties)``, symbolically first unless
        ``method="numeric"``

        :raises _NoSymbolic: with ``method="symbolic"``, if there's no
            symbolic optimum
        """
        if self.method != "numeric":
            try:
                return self._symbolic_ranges(fixed)
            except _NoSymbolic as reason:
                if self.method == "symbolic":
                    raise
                logger.debug("%s: numerically, as %s", self.called, reason)
        best, method = self._over_ranges(fixed)
        return best, method, []

    # ------------------------------------------------------------ a trade-off

    def _run_tradeoff(self, combinations) -> FrontResult:
        """A trade-off's front: over lists alone, every combination,
        less the dominated ones; over ranges, the ε-constraint method:
        each goal optimized alone, then the first optimized with the
        others held no worse than each of a series of levels between
        those optima"""
        import numpy as np

        k = len(self.goals)
        points = self.points or front_points
        if self.ranges and k > 2 and combinations * points ** (k - 1) > max_combinations:
            raise ValueError(
                f"{self.called}: with {k} objectives over ranges, the levels make {points}^{k - 1} = "
                f"{points ** (k - 1)} searches" + (f" for each of {combinations} combinations of listed values"
                                                  if combinations > 1 else "")
                + f", more than optimize.max_combinations ({max_combinations}): give points= fewer, trade off "
                "fewer objectives, or raise the setting")
        candidates = []
        inner = None
        for combination in itertools.product(*(d.values for d in self.lists)):
            fixed = {d.name: v for d, v in zip(self.lists, combination)}
            if not self.ranges:
                candidates.append(self.evaluate(fixed))
                continue
            own = []
            for j in range(k):
                best, inner = self._over_ranges(fixed, goal=j)
                own.append(best)
            good = [p for p in own if p is not None and p.feasible(self.tolerance)]
            candidates.extend(good)
            if len(good) < k:
                continue
            spans = []
            for j in range(1, k):
                best_j, worst_j = own[j].scores[j], max(p.scores[j] for p in own)
                levels = np.linspace(best_j, worst_j, points)
                spans.append(levels[1:-1] if k == 2 else levels)
            for chosen in itertools.product(*spans):
                best, _ = self._over_ranges(fixed, goal=0, levels=list(zip(range(1, k), chosen)))
                if best is not None:
                    candidates.append(best)
        if self.ranges:
            held = _solver._join([f"`{g.text}`" for g in self.goals[1:]])
            if k == 2:
                levels = f"each of {points - 2} level" + ("" if points == 3 else "s")
            else:
                levels = (f"each of the {points}^{k - 1} = {points ** (k - 1)} combinations of {points} levels "
                          "each")
            method = (f"each objective optimized alone, then `{self.goals[0].text}` with {held} held to "
                      f"{levels} between those optima (the ε-constraint method), each by {inner}")
            if self.lists:
                method = f"for each of the {combinations} " + (
                    "values" if len(self.lists) == 1 else "combinations of values") + ", " + method
        else:
            method = (f"each of the {combinations} " + ("values" if len(self.lists) == 1 else "combinations of values")
                      + " tried, and those another beats on every objective dropped")
        everything = list(self._cache.values())
        infeasible = [p for p in everything if p.score is None]
        front = _nondominated([p for p in candidates if p.feasible(self.tolerance)], self.tolerance)
        front.sort(key=lambda p: (_number(p.values[0]), p.scores))
        note = None
        if not front:
            if any(p.score is not None for p in everything):
                worst = min((p for p in everything if p.score is not None), key=Point.violation)
                note = "no design found meets the limits" + self._closest(worst)
            elif infeasible:
                note = f"no design could be evaluated: {_where(infeasible[0], self)}{infeasible[0].error}"
            else:
                note = "no design found"
        # each goal's best alone: the front's best for it
        best_alone = [min(front, key=lambda p: p.scores[j]) for j in range(k)] if front else []
        return FrontResult(front, best_alone, self.evaluations, method, infeasible, note)

    def front_notes(self, result: FrontResult) -> list:
        """A trade-off's warnings: front points at the end of a range,
        and points that couldn't be evaluated"""
        found = self.kept_notes()
        ends = []
        for i, d in enumerate(self.ranges):
            at = [end for end, test in (("lower", lambda u: u <= _AT_END), ("upper", lambda u: u >= 1 - _AT_END))
                  if any(p.u and test(p.u[i]) for p in result.front)]
            if at:
                which = "both ends" if len(at) == 2 else f"the {at[0]} end"
                ends.append(f"{which} of the range of ${_solver.name_latex(d.name)}$")
        if ends:
            found.append(f"The front reaches {_solver._join(ends)}: it may go on outside "
                         + ("it" if len(ends) == 1 and not ends[0].startswith("both") else "them"))
        if result.infeasible:
            first = result.infeasible[0]
            count = len(result.infeasible)
            found.append(f"{count} of the {result.evaluations} points tried couldn't be evaluated, and "
                         f"{'was' if count == 1 else 'were'} skipped: {_where(first, self)}{first.error}")
        return found

    # ------------------------------------------------------------ a target

    def met(self, point: Point) -> bool:
        """Whether `point` meets the target, within the tolerance"""
        if point.miss is None or not point.feasible(self.tolerance):
            return False
        return abs(point.miss) <= self.allowed()

    def allowed(self) -> float:
        """How far from the target counts as met, in the target's units:
        the absolute `tol=`, else the relative one times the target (times
        the largest value seen, for a target of 0)"""
        if self._absolute is not None:
            return self._absolute
        return self._relative * (abs(self.target) if self.target != 0 else max(self._largest, 1e-300))

    def _run_target(self, combinations) -> Result:
        """``target``'s search: the design that meets the target, which
        must be the only one, else the closest"""
        found = []  # (best, meetings) for each combination of listed values
        method = None
        methods = []
        for combination in itertools.product(*(d.values for d in self.lists)):
            fixed = {d.name: v for d, v in zip(self.lists, combination)}
            if not self.ranges:
                point = self.evaluate(fixed)
                found.append((point, [point] if self.met(point) else []))
            elif len(self.ranges) == 1:
                try:
                    best, method, meetings = self._target_one(fixed)
                except _NoSymbolic as reason:
                    return Result(None, self.evaluations, "symbolically", [], note=f"no symbolic solution: {reason}")
                found.append((best, meetings))
                methods.append(method)
            else:
                if self.method == "symbolic":
                    return Result(None, self.evaluations, "symbolically", [], note=(
                        "no symbolic solution: over two ranges or more, a target is met along a curve, if at all, "
                        "and its closest point is found only numerically"))
                best, method = self._target_ranges(fixed)
                found.append((best, [best] if best is not None and self.met(best) else []))
                methods.append(method)
        if self.lists:
            method = _listed_method(combinations, len(self.lists), len(self.ranges), methods)
        everything = list(self._cache.values())
        infeasible = [p for p in everything if p.score is None]
        meetings = [p for _, ps in found for p in ps]
        if len(meetings) > 1:
            raise ValueError(
                f"{self.called}: the target is met at " + _solver._join([self._plain(p) for p in meetings])
                + ": more than one design meets it, so none is chosen. Narrow "
                + ("the range or the list" if self.ranges and self.lists else "the range" if self.ranges
                   else "the list")
                + " so that one design meets it, or add a second goal with kj.tradeoff(...)")
        if meetings:
            return Result(meetings[0], self.evaluations, method, infeasible)
        feasible = [p for p, _ in found if p is not None and p.feasible(self.tolerance)]
        if not feasible:
            if any(p.score is not None for p in everything):
                worst = min((p for p in everything if p.score is not None), key=Point.violation)
                note = "no design found meets the limits" + self._closest(worst)
            elif infeasible:
                note = f"no design could be evaluated: {_where(infeasible[0], self)}{infeasible[0].error}"
            else:
                note = "no design found"
            return Result(None, self.evaluations, method, infeasible, note=note)
        best = min(feasible, key=lambda p: p.score)
        ties = [p for p in feasible if p is not best and abs(p.score - best.score) <= self.allowed()]
        if ties:
            raise ValueError(
                f"{self.called}: " + _solver._join([self._plain(p) for p in [best] + ties])
                + " come equally close to the target, from either side, so none is chosen. Change the range or the "
                "list, or the target")
        return Result(best, self.evaluations, method, infeasible)

    def _target_one(self, fixed):
        """A target over one range: symbolically first unless
        ``method="numeric"``, as :meth:`_ranges`"""
        if self.method != "numeric":
            try:
                return self._symbolic_target(fixed)
            except _NoSymbolic as reason:
                if self.method == "symbolic":
                    raise
                logger.debug("%s: numerically, as %s", self.called, reason)
        return self._target_range(fixed)

    def _target_range(self, fixed):
        """Over one range: ``(best, method, meetings)``. The grid's
        crossings of the target are each refined by Brent's method
        (``scipy.optimize.brentq``); a run of grid points that meet it is
        one meeting, at its closest point. With none, the closest point,
        as ``minimize`` finds it."""
        import numpy as np
        from scipy.optimize import brentq

        per = max(3, grid_points)
        axis = np.linspace(0.0, 1.0, per)
        grid = [self._at(fixed, [u]) for u in axis]
        for point in grid:
            point.grid = True
        meetings = []
        run = []
        for point in grid + [None]:
            if point is not None and self.met(point):
                run.append(point)
                continue
            if run:
                meetings.append(min(run, key=lambda p: p.score))
                run = []

        def miss(u):
            p = self._at(fixed, [u])
            if p.miss is None:
                raise _Infeasible(p.error or "it couldn't be evaluated")
            return p.miss

        crossings = 0
        for a, b in zip(grid, grid[1:]):
            usable = all(p.miss is not None and p.feasible(self.tolerance) and not self.met(p) for p in (a, b))
            if not usable or a.miss * b.miss >= 0:
                continue
            crossings += 1
            try:
                root = brentq(miss, a.u[0], b.u[0], xtol=1e-14, rtol=1e-14, maxiter=200)
            except Exception:
                continue
            candidate = self._at(fixed, [root])
            if self.met(candidate):
                _sources.record_software("SciPy", "solving equations")
                meetings.append(candidate)
        method = f"a grid of {per} points" + ("" if not crossings else ", then Brent's method on " + (
            "the crossing" if crossings == 1 else "each crossing"))
        if meetings:
            meetings.sort(key=lambda p: p.u)
            return min(meetings, key=lambda p: p.score), method, meetings
        best, method = self._over_ranges(fixed)
        return best, method, []

    def _target_ranges(self, fixed):
        """Over two ranges or more: ``(best, method)``, the closest point,
        as ``minimize`` finds it. Where the grid has points on both sides
        of the target, it's met along a curve, or a surface, which is an
        error."""
        import numpy as np

        n = len(self.ranges)
        per = max(3, round(1 + (grid_points - 1) / 2 ** (n - 1)))
        axis = np.linspace(0.0, 1.0, per)
        grid = [self._at(fixed, u) for u in itertools.product(axis, repeat=n)]
        misses = [p.miss for p in grid if p.miss is not None and p.feasible(self.tolerance)]
        if misses and min(misses) < -self.allowed() and max(misses) > self.allowed():
            names = _solver._join([str(d.name) for d in self.ranges])
            where = f" with {', '.join(f'{n} = {_plain_value(v)}' for n, v in fixed.items())}" if fixed else ""
            raise ValueError(
                f"{self.called}: the target is met along a " + ("curve" if n == 2 else "surface")
                + f" over {names}{where}, not at one design: fix all but one of them, or add a second goal with "
                "kj.tradeoff(...)")
        return self._over_ranges(fixed)

    def _plain(self, point) -> str:
        """`point`'s design, as plain text: ``D = 0.75 in``"""
        return ", ".join(f"{d.name} = {_plain_value(point.designs[d.name])}" for d in self.designs)

    def miss_quantity(self, point: Point) -> Quantity | float:
        """`point`'s miss, the objective less the target, in the target's
        units (a temperature as a difference)"""
        from ..units import Quantity

        if self._units is None or point.miss is None:
            return point.miss
        miss = Quantity(point.miss, _difference_units(self._units))
        try:
            spread = _uncertainty.spread_of((point.value - self.value).to(miss.units))
        except Exception:
            spread = None
        return _uncertainty.attach(miss, spread)

    def _closest(self, point) -> str:
        failed = [(rel, m, s) for rel, (m, s) in zip(self.limits, point.margins) if m < -self.tolerance * s]
        if not failed:
            return ""
        rel, margin, _ = failed[0]
        return f": the closest, at {_design_text(point, self)}, misses `{rel.source}` ({rel.reference()})"

    def _over_ranges(self, fixed, goal=0, levels=()):
        """The best point over the ranges, with the listed values
        `fixed`, and how it was found

        :param goal: the goal whose score is minimized: a trade-off's
            others are held within `levels`
        :param levels: ``(j, level)`` pairs: goal ``j``'s score must be
            at most `level`, the ε-constraint of a trade-off
        """
        import numpy as np

        n = len(self.ranges)
        per = max(3, round(1 + (grid_points - 1) / 2 ** (n - 1)))
        axis = np.linspace(0.0, 1.0, per)
        grid = [self._at(fixed, u) for u in itertools.product(axis, repeat=n)]
        for point in grid:
            point.grid = True
        method = f"a grid of {len(grid)} points, then "
        scored = [p for p in grid if p.score is not None]
        if not scored:
            return None, method + "nothing to refine"
        # each level's scale, so its constraint is about 1 across the grid
        level_scales = [max(max(p.scores[j] for p in scored) - min(p.scores[j] for p in scored), abs(level), 1e-300)
                        for j, level in levels]

        def level_violation(p):
            return sum(max(0.0, p.scores[j] - level) / size for (j, level), size in zip(levels, level_scales))

        def ok(p):
            return p.feasible(self.tolerance) and level_violation(p) <= self.tolerance

        def key(p):
            return p.scores[goal]

        feasible = [p for p in scored if ok(p)]
        start = min(feasible, key=key) if feasible else min(scored, key=lambda p: p.violation() + level_violation(p))
        scores = [key(p) for p in scored]
        scale = max(abs(key(start)), max(scores) - min(scores), 1e-300)
        penalty = (max(scores) - key(start)) / scale + 1.0

        def fun(u):
            p = self._at(fixed, np.clip(u, 0.0, 1.0))
            if p.score is None:
                return penalty
            return (key(p) - key(start)) / scale

        # tol=: the local search stops once the objective changes by less
        # than it (in fun's units)
        wanted = self._optimum_tolerance(key(start)) if self.kind in ("maximize", "minimize") and not levels \
            else None
        f_tol = None if wanted is None else wanted / scale

        if n == 1 and not self.limits and not levels:
            from scipy.optimize import minimize_scalar

            i = int(round(start.u[0] * (per - 1)))
            low, high = axis[max(i - 1, 0)], axis[min(i + 1, per - 1)]
            xatol = 1e-10
            if f_tol is not None and 0 < i < per - 1:
                # near the optimum f - f* ~ f''(u - u*)^2 / 2: the step that
                # changes f by f_tol, from the grid's curvature there
                h = axis[1] - axis[0]
                around = [grid[j] for j in (i - 1, i, i + 1)]
                if all(p.score is not None for p in around):
                    curvature = (key(around[0]) - 2 * key(around[1]) + key(around[2])) / scale / h ** 2
                    if curvature > 0:
                        xatol = min(max(math.sqrt(2 * f_tol / curvature), 1e-10), h / 2)
            outcome = minimize_scalar(lambda x: fun([x]), bounds=(low, high), method="bounded",
                                      options={"xatol": xatol})
            candidate = self._at(fixed, [outcome.x])
            method += "Brent's method"
        else:
            from scipy.optimize import minimize

            if self.limits or levels:
                sizes = [max(s, 1e-300) for _, s in start.margins]

                def margin(u, i):
                    p = self._at(fixed, np.clip(u, 0.0, 1.0))
                    return p.margins[i][0] / sizes[i] if p.score is not None else -1.0

                def within(u, k):
                    p = self._at(fixed, np.clip(u, 0.0, 1.0))
                    j, level = levels[k]
                    return (level - p.scores[j]) / level_scales[k] if p.score is not None else -1.0

                constraints = [{"type": "ineq", "fun": margin, "args": (i,)} for i in range(len(self.limits))]
                constraints += [{"type": "ineq", "fun": within, "args": (k,)} for k in range(len(levels))]
                outcome = minimize(fun, np.array(start.u), method="SLSQP", bounds=[(0.0, 1.0)] * n,
                                   constraints=constraints,
                                   options={"ftol": f_tol if f_tol is not None else 1e-12, "maxiter": 200})
                method += "SLSQP"
            else:
                outcome = minimize(fun, np.array(start.u), method="L-BFGS-B", bounds=[(0.0, 1.0)] * n,
                                   options={"ftol": f_tol if f_tol is not None else 1e-15, "gtol": 1e-10,
                                            "maxiter": 500})
                method += "L-BFGS-B"
            candidate = self._at(fixed, np.clip(outcome.x, 0.0, 1.0))
        _sources.record_software("SciPy", "optimizing")
        better = [p for p in (candidate, start) if ok(p)]
        if not better:
            return start, method
        return min(better, key=key), method

    # ------------------------------------------------------------ symbolically

    def _formula(self, fixed, goal=None):
        """The goal's objective as a sympy expression in the ranges'
        symbols (each a magnitude in its variable's units), with the
        listed values `fixed`: the equations it depends on solved with
        sympy, block by block. A target's objective is in the target's
        units; another's in its own, which orders designs as its base
        units do.

        :raises _NoSymbolic: an equation or the objective can't be worked
            out with symbols (a property call), or a block has no single
            symbolic solution
        """
        import sympy

        goal = goal or self.goals[0]
        entries = self.registry.entries
        names = {v for block in self.blocks for v in block.variables} | {d.name for d in self.ranges}
        solved = {}
        for block in self.blocks:
            residuals = []
            for rel in block.relations:
                expression, reason = _solver._substituted(rel, names, self.namespace, fixed)
                if expression is None:
                    raise _NoSymbolic(reason)
                residuals.append(sympy.sympify(expression).subs(solved))
            symbols = [_unknowns._magnitude(entries[v].value) for v in block.variables]
            # floats kept as they are: sympy otherwise makes x**0.2857
            # x**(2857/10000), whose roots can keep it busy past the time
            # limit, in a step that never lets it stop
            found = sympy.solve(residuals, symbols, dict=True, rational=False)
            complete = [f for f in found if all(x in f for x in symbols)]
            if len(complete) > 1:
                complete = self._real_branch(complete, block)
            if len(complete) != 1:
                which = _solver.references(block.relations)
                raise _NoSymbolic(f"{which} " + ("has no symbolic solution" if not complete else
                                                 "has more than one symbolic solution"))
            solved.update({x: complete[0][x] for x in symbols})
        # the listed values in their symbols' place
        for name, given in fixed.items():
            entry_value = entries[name].value
            units = getattr(entry_value, "units", None)
            try:
                solved[_unknowns._magnitude(entry_value)] = _solver._magnitude_in(given, units)
            except Exception as error:
                raise _NoSymbolic(f"{name}'s value {given!r} isn't a number") from error
        value = goal.objective
        if goal.kind == "target" and goal.units is not None:
            try:
                value = value.to(goal.formula_units)
            except Exception as error:
                raise _NoSymbolic(f"the objective isn't in the target's units: {error}") from error
        expression = sympy.sympify(_unknowns._magnitude(value)).subs(solved)
        allowed = {d.variable.symbol for d in self.ranges}
        extra = expression.free_symbols - allowed
        if extra:
            raise _NoSymbolic("the objective depends on " + ", ".join(sorted(map(str, extra)))
                              + ", which isn't worked out symbolically")
        if expression.has(sympy.Abs, sympy.Piecewise, sympy.Min, sympy.Max, sympy.sign, sympy.floor,
                          sympy.ceiling):
            raise _NoSymbolic("the objective has a corner (an absolute value, a minimum or the like)")
        # a formula sympy would take minutes over, past the time limit, in
        # a thread that can't be stopped: a root of a sum holding a root (a
        # cubic's roots), or a very long one
        if _nested_root(expression) or sympy.count_ops(expression) > _MAX_OPERATIONS:
            raise _NoSymbolic("the objective's formula is too involved to differentiate")
        return expression

    def _real_branch(self, solutions, block) -> list:
        """Of a block's symbolic `solutions`, those that are real and
        within the unknowns' bounds at the middle of the ranges (a cubic's
        one real root of three). The objective is checked across the
        ranges later, so a branch that turns complex elsewhere is caught
        there."""
        middle = {d.variable.symbol: (d.variable.low + d.variable.high) / 2 for d in self.ranges}
        kept = []
        for solution in solutions:
            ok = True
            for name in block.variables:
                symbol = _unknowns._magnitude(self.registry.entries[name].value)
                number = _real(solution[symbol].subs(middle))
                variable = _solver._variable(name, self.registry)
                if number is None or (variable is not None and not variable.low <= number <= variable.high):
                    ok = False
                    break
            if ok:
                kept.append(solution)
        return kept or solutions

    def _symbolic(self, fixed, work):
        """`work()` with the time limit of the solver's symbolic attempts
        (``solver.time_limit``)

        :raises _NoSymbolic: it raised, or ran out of time; a time-out
            stops this search's symbolic attempts
        """
        if self._symbolic_off is not None:
            raise _NoSymbolic(self._symbolic_off)
        outcome = _solver._timed(lambda: {"result": work()})
        if outcome is None:
            self._symbolic_off = f"no symbolic optimum within {_solver.time_limit:g} s"
            raise _NoSymbolic(self._symbolic_off)
        error = outcome.get("error")
        if isinstance(error, _NoSymbolic):
            raise error
        if error is not None:
            raise _NoSymbolic(f"sympy couldn't: {type(error).__name__}: {error}") from error
        return outcome["result"]

    def _box(self, expression, roots=None):
        """The candidates for the best of `expression` over the ranges'
        box: where its gradient is zero inside, and the same on each face,
        down to the corners. Each is ``{symbol: number}``.

        :raises _NoSymbolic: more ranges than :data:`_SYMBOLIC_RANGES`, or
            a gradient that's zero along a curve rather than at points
        """
        if len(self.ranges) > _SYMBOLIC_RANGES:
            raise _NoSymbolic(f"over more than {_SYMBOLIC_RANGES} ranges, only numerically")
        signed = _signed(self.ranges)
        bounds = {signed[d.variable.symbol]: (d.variable.low, d.variable.high) for d in self.ranges}
        found = []
        top = [] if roots is not None else None
        _faces(expression.subs(signed), list(bounds), bounds, {}, found, top)
        back = {v: k for k, v in signed.items()}
        found = [{back[x]: value for x, value in candidate.items()} for candidate in found]
        if roots is not None:
            roots.extend({back[x]: value for x, value in root.items()} for root in top)
        unique = []
        for candidate in found:
            if not any(all(math.isclose(candidate[x], u[x], rel_tol=1e-9, abs_tol=1e-12) for x in u)
                       for u in unique):
                unique.append(candidate)
        return unique

    def _checked(self, expression, candidates, sense):
        """Check the best of `candidates` against `expression` worked out
        across the ranges (a fine grid, cheap with the formula): a better
        point, or one where it isn't finite, means sympy missed something

        :param sense: 1 to minimize, -1 to maximize
        :raises _NoSymbolic: if so
        """
        import numpy as np
        import sympy

        symbols = [d.variable.symbol for d in self.ranges]
        function = sympy.lambdify(symbols, expression, modules="numpy")
        per = _CHECK_POINTS.get(len(symbols), 11)
        axes = [np.linspace(d.variable.low, d.variable.high, per) for d in self.ranges]
        mesh = np.meshgrid(*axes, indexing="ij")
        with np.errstate(all="ignore"), _quiet():
            values = np.asarray(function(*mesh), dtype=complex) * np.ones(mesh[0].shape)
            best = min(sense * complex(function(*[c[x] for x in symbols])).real for c in candidates)
        if not np.all(np.isfinite(values)) or np.any(np.abs(values.imag) > 1e-9 * np.maximum(np.abs(values.real), 1)):
            raise _NoSymbolic("the objective isn't defined, or isn't finite, everywhere in the range"
                              + ("s" if len(symbols) > 1 else ""))
        values = sense * values.real
        scale = max(float(np.max(np.abs(values))), 1e-300)
        if float(np.min(values)) < best - 1e-9 * scale:
            raise _NoSymbolic("sympy missed an optimum")

    def _symbolic_ranges(self, fixed):
        """``maximize``'s or ``minimize``'s optimum over the ranges, with
        the listed values `fixed`, found symbolically: ``(best, method,
        ties)``. The candidates are worked out by the model, as any trial
        point is, so the values written back are the same as a numeric
        search's.

        :raises _NoSymbolic: no symbolic optimum, or one outside the
            limits (which a numeric search handles)
        """
        sense = -1 if self.kind == "maximize" else 1

        roots = []

        def work():
            expression = self._formula(fixed)
            candidates = self._box(expression, roots)
            if not candidates:
                raise _NoSymbolic("no candidates")
            self._checked(expression, candidates, sense)
            return expression, candidates

        expression, candidates = self._symbolic(fixed, work)
        points = [self._at(fixed, self._fractions(c)) for c in candidates]
        failed = [p for p in points if p.score is None]
        if failed:
            raise _NoSymbolic(f"{_where(failed[0], self)}{failed[0].error}")
        best = min(points, key=lambda p: p.score)
        if not best.feasible(self.tolerance):
            broken = [rel for rel, (m, size) in zip(self.limits, best.margins) if m < -self.tolerance * max(size, 1e-300)]
            raise _NoSymbolic("the optimum over the range misses " + (_solver.references(broken) if broken else
                                                                       "a limit"))
        ties = [p for p in points if p is not best and abs(p.score - best.score) <= self._tie(best.score)
                and p.feasible(self.tolerance)]
        _sources.record_software("SymPy", "optimizing")
        self.derivations[_fixed_key(fixed)] = Derivation("optimum", expression, roots, points)
        return best, _symbolic_method(len(self.ranges)), ties

    def fill_grid(self) -> None:
        """Evaluate the grid a numeric search starts from, for each
        combination of listed values: for the plot and the table of a
        search that didn't need it (a symbolic one)"""
        import numpy as np

        n = len(self.ranges)
        if not n:
            return
        per = grid_points if n == 1 else max(3, round(1 + (grid_points - 1) / 2 ** (n - 1)))
        axis = np.linspace(0.0, 1.0, per)
        for combination in itertools.product(*(d.values for d in self.lists)):
            fixed = {d.name: v for d, v in zip(self.lists, combination)}
            for u in itertools.product(axis, repeat=n):
                self._at(fixed, u).grid = True

    def _fractions(self, candidate):
        return [min(max((candidate[d.variable.symbol] - d.variable.low) / (d.variable.high - d.variable.low), 0.0),
                    1.0) for d in self.ranges]

    def _symbolic_target(self, fixed):
        """A target over one range, symbolically: ``(best, method,
        meetings)``, as :meth:`_target_range` gives them. Where the
        objective equals the target; with no such place, the closest
        point, the least of the squared miss.

        :raises _NoSymbolic: as :meth:`_symbolic_ranges`, and for a root
            that isn't met or is outside the limits
        """
        import sympy

        d = self.ranges[0]
        x, low, high = d.variable.symbol, d.variable.low, d.variable.high

        every = []

        def work():
            expression = self._formula(fixed)
            signed = _signed(self.ranges)
            target = self.goals[0].formula_target
            found = sympy.solve(expression.subs(signed) - target, signed[x], rational=False)
            every.extend(sorted(r for r in (_real(v) for v in found) if r is not None))
            every.insert(0, expression)
            roots = [r for r in every[1:] if low <= r <= high]
            if roots:
                return "roots", [{x: r} for r in roots]
            squared = (expression - target) ** 2
            candidates = self._box(squared)
            self._checked(squared, candidates, 1)
            return "closest", candidates

        kind, candidates = self._symbolic(fixed, work)
        points = [self._at(fixed, self._fractions(c)) for c in candidates]
        failed = [p for p in points if p.score is None]
        if failed:
            raise _NoSymbolic(f"{_where(failed[0], self)}{failed[0].error}")
        if kind == "roots":
            if not all(self.met(p) for p in points):
                raise _NoSymbolic("a root sympy found doesn't meet the target, or misses a limit")
            _sources.record_software("SymPy", "solving equations")
            self.derivations[_fixed_key(fixed)] = Derivation("target", every[0], [{x: r} for r in every[1:]], points)
            return points[0], "symbolically, solving for where it equals the target", points
        best = min(points, key=lambda p: p.score)
        if not best.feasible(self.tolerance):
            raise _NoSymbolic("the closest point misses a limit")
        _sources.record_software("SymPy", "optimizing")
        return best, ("symbolically: it equals the target nowhere in the range, so the closest point, where the "
                      "miss's derivative is zero or at an end"), []

    def _at(self, fixed, u):
        values = dict(fixed)
        u = tuple(float(x) for x in u)
        for d, x in zip(self.ranges, u):
            values[d.name] = d.at(x)
        return self.evaluate(values, u)

    # ------------------------------------------------------------ the report

    def kept_notes(self) -> list:
        """A warning for the names the search used as numbers though an
        earlier search worked them out from a design variable this one
        searches: likely an equation left out of a copied cell"""
        solved = self.registry.solved
        searched = {d.name for d in self.designs}
        read = {n for rel in self.relations + self.limits for n in rel.bindings}
        read.update(n.id for goal in self.goals for n in ast.walk(goal.node) if isinstance(n, ast.Name))
        groups = {}
        for name in sorted(read - searched, key=str):
            found = solved.get(name)
            if found is None or found.entry is None or not _solver.holds(name, found, self.namespace) or \
                    any(name in block.variables for block in self.blocks):
                continue
            # the design variables it was worked out from
            queue, seen = [name], set()
            while queue:
                at = queue.pop()
                if at not in seen:
                    seen.add(at)
                    queue.extend(v for rel in found.relations if rel.target == at for v in rel.variables)
            if on := sorted(searched & (seen - {name}), key=str):
                groups.setdefault((found.cell.text(), tuple(on)), []).append(name)

        def math(names):
            return _solver._join([f"${_solver.name_latex(n)}$" for n in names])

        return [f"{math(names)} {'keeps its value' if len(names) == 1 else 'keep their values'} from the search in "
                f"{cell}, so {'it doesn' if len(names) == 1 else 'they don'}'t change with {math(on)} here: if "
                f"{'it' if len(names) == 1 else 'they'} should, write {'its equation' if len(names) == 1 else 'their equations'} "
                "in this cell too" for (cell, on), names in groups.items()]

    def notes(self, result: Result) -> list:
        """The warnings for `result`: an optimum at the end of a range, a
        limit that holds with equality, infeasible points, ties"""
        from ..display import numeric_to_string

        best = result.best
        found = self.kept_notes()
        met = self.kind == "target" and self.met(best)
        for d, u in zip(self.ranges, best.u):
            if not met and (u <= _AT_END or u >= 1 - _AT_END):
                end = "lower" if u <= _AT_END else "upper"
                beyond = "the target may be met outside it" if self.kind == "target" else \
                    "the optimum may be outside it"
                found.append(f"${_solver.name_latex(d.name)} = {numeric_to_string(best.designs[d.name]).strip()}$ "
                             f"is the {end} end of its range: {beyond}")
        for rel, (margin, size) in zip(self.limits, best.margins):
            if abs(margin) <= max(1e-6 * max(size, 1e-300), 1e-12):
                found.append(f"the limit `{rel.source}` ({rel.reference()}) holds with equality: it sets the optimum")
        if result.infeasible:
            first = result.infeasible[0]
            count = len(result.infeasible)
            found.append(f"{count} of the {result.evaluations} points tried couldn't be evaluated, and "
                         f"{'was' if count == 1 else 'were'} skipped: {_where(first, self)}{first.error}")
        for tie in result.ties[:3]:
            found.append(f"{_design_text(tie, self)} gives the same value, within the tolerance")
        if result.evolution is not None:
            tried, combinations = result.evolution
            found.append(f"differential evolution is a heuristic: it tried {tried} of the {combinations} "
                         "combinations of listed values, and a better one may be among the rest. List fewer "
                         "values, or raise optimize.max_combinations to try them all")
        return found

    def write(self, best: Point, cell: CellRef, add_column: Callable | None = None) -> list:
        """Write the best point's values back, as the solver writes its, tagged with the call: the names written, in order"""
        registry = self.registry
        call = _solver.Relation(None, self.node, tuple(best.known), {}, line=self.line, statement=self.statement,
                                source=self.statement, cell=cell)
        self.used = provenance = list(self.relations) + list(self.limits) + [call]
        written = []
        for name, value in best.known.items():
            entry = registry.entries.get(name)
            stored = _solver._store(name, value, self.namespace, add_column)
            registry.entries.pop(name, None)
            registry.solved[name] = _solver.Solved(name, stored, provenance, "optimized", cell, entry=entry)
            written.append(name)
        self.report_ranges([best], cell)
        return written

    def report_ranges(self, points: list[Point], cell: CellRef) -> None:
        """Have a formula or a property lookup that's outside its range at
        one of the `points` found say so, once for each line: the points
        tried on the way didn't"""
        relations = [rel for block in self.blocks for rel in block.relations] + list(self.limits)
        with _solver.first_warnings():
            for point in points:
                for rel in relations:
                    with _solver.answer(rel.whole.cell, rel.line):
                        _solver.evaluate_codes(rel.codes(), rel.bindings, self.namespace, point.known)
                with _solver.answer(cell, self.line):
                    _solver.evaluate_codes([g.code for g in self.goals], self.bindings, self.namespace, point.known)

    def close(self) -> None:
        """Take the equations and limits the search used out of use, once
        the lines that show them are drawn with what it wrote: a
        later cell that uses their names again starts anew. They're back
        when their cell, or the call's, runs again."""
        _solver.close(self.used)


# ---------------------------------------------------------------- helpers


def _faces(expression, symbols, bounds, at, found, top=None):
    """Add to `found` the points where `expression`'s gradient in
    `symbols` is zero inside their bounds, with the symbols already fixed
    `at`, then do the same on each face (one more symbol at an end)

    :param top: a list for the real points where the gradient is zero,
        inside the bounds or not, on this call's level only (for the
        report's derivation)
    """
    import sympy

    if not symbols:
        found.append(dict(at))
        return
    free = [x for x in symbols if expression.has(x)]
    if free:
        gradient = [sympy.diff(expression, x) for x in free]
        solutions = sympy.solve(gradient, free, dict=True, rational=False)
        for solution in solutions:
            if any(x not in solution for x in free):
                raise _NoSymbolic("its derivative is zero along a curve, not at points")
            numbers = {x: _real(solution[x]) for x in free}
            if any(v is None for v in numbers.values()):
                continue
            if top is not None:
                top.append(dict(numbers))
            if all(bounds[x][0] < numbers[x] < bounds[x][1] for x in free):
                point = dict(at)
                point.update(numbers)
                # the symbols it doesn't depend on: any value; the middle
                for x in symbols:
                    point.setdefault(x, (bounds[x][0] + bounds[x][1]) / 2)
                found.append(point)
    for i, x in enumerate(symbols):
        rest = symbols[:i] + symbols[i + 1:]
        for end in bounds[x]:
            face = dict(at)
            face[x] = end
            _faces(expression.subs(x, end), rest, bounds, face, found)


def _nested_root(expression) -> bool:
    """Whether `expression` has a fractional power of something that
    holds a fractional power itself: ``(27*r + sqrt(729*r**2 + 108))**(1/3)``"""
    import sympy

    def fractional(power):
        return isinstance(power, sympy.Pow) and not power.exp.is_integer

    return any(fractional(p) and any(fractional(q) for q in p.base.atoms(sympy.Pow))
               for p in expression.atoms(sympy.Pow))


def _fixed_key(fixed) -> tuple:
    return tuple((str(n), _key(v)) for n, v in fixed.items())


def _signed(ranges) -> dict:
    """A symbol for each range's, that knows its sign: sympy can take
    ``p**0.2857`` apart only for a positive ``p``"""
    import sympy

    found = {}
    for d in ranges:
        low = d.variable.low
        options = {"positive": True} if low > 0 else {"nonnegative": True} if low >= 0 else {"real": True}
        found[d.variable.symbol] = sympy.Dummy(str(d.variable.symbol), **options)
    return found


def _real(value):
    """`value`, a sympy number, as a real float, or ``None`` if it isn't
    one (complex, or still holding a symbol)"""
    try:
        number = complex(value.evalf())
    except (TypeError, ValueError, AttributeError):
        return None
    if abs(number.imag) > 1e-9 * max(abs(number.real), 1.0):
        return None
    return number.real


def _listed_method(combinations, lists, ranges, methods) -> str:
    """How a search over `combinations` of listed values went, with
    `methods` the range search's for each, if there are ranges"""
    listed = f"each of the {combinations} values" if lists == 1 else f"each of the {combinations} combinations of values"
    if not ranges:
        return listed + " tried"
    where = "range" + ("s" if ranges > 1 else "")
    symbolic = [m for m in methods if m.startswith("symbolically")]
    numeric = [m for m in methods if not m.startswith("symbolically")]
    if not numeric:
        return f"{listed}, {symbolic[0]}"
    if not symbolic:
        return f"{listed}, with {numeric[-1]} over the {where}"
    return (f"{listed}: for {len(symbolic)}, {symbolic[0]}; for {len(numeric)}, {numeric[-1]} over the {where}")


def _symbolic_method(ranges) -> str:
    if ranges == 1:
        return "symbolically, where its derivative is zero and at the ends of the range"
    return "symbolically, where its gradient is zero and on the boundary of the ranges"


def _dominates(a, b, tolerance) -> bool:
    """Whether point `a` is at least as good as `b` on every goal and
    better on one (each score within `tolerance` of its size counts as
    equal)"""
    better = False
    for x, y in zip(a.scores, b.scores):
        slack = tolerance * max(abs(x), abs(y), 1e-300)
        if x > y + slack:
            return False
        if x < y - slack:
            better = True
    return better


def _nondominated(points, tolerance) -> list:
    """`points` less those another dominates, and less repeats (the same
    scores within the tolerance)"""
    kept = []
    for p in points:
        if any(_dominates(q, p, tolerance) for q in points if q is not p):
            continue
        if any(all(abs(x - y) <= tolerance * max(abs(x), abs(y), 1e-300) for x, y in zip(p.scores, q.scores))
               for q in kept):
            continue
        kept.append(p)
    return kept


def _number(value) -> float:
    """`value`'s magnitude, for ordering; 0 for anything else"""
    try:
        return float(getattr(value, "magnitude", value))
    except Exception:
        return 0.0


def _plain_value(value) -> str:
    from .optimizer_views import _value_text

    return _value_text(value)


def _difference_units(units):
    """The units of a difference of values in `units`: ``delta_degC``
    for ``degC``"""
    from ..units import ureg

    units = ureg.Unit(units) if isinstance(units, str) else units
    if units == ureg.degC:
        return ureg.delta_degC
    if units == ureg.degF:
        return ureg.delta_degF
    return units


def _absolute_tolerance(tol, units):
    """`tol`, if it's a quantity with units, in the target's `units` (a
    temperature as a difference: 0.5 °C is 0.5 K); else ``None``"""
    if tol is None or not hasattr(tol, "units") or tol.dimensionless:
        return None
    from ..units import Quantity

    tol = Quantity(tol.magnitude, _difference_units(tol.units))
    return float(tol.to(_difference_units(units)).magnitude) if units is not None else float(tol.magnitude)


class _quiet:
    """numpy's and Python's warnings off while a trial point is worked
    out: a point where a square root goes negative is infeasible, and
    the report counts it, so ``RuntimeWarning: invalid value`` at each
    such point says nothing more. A formula or a property lookup outside
    its range isn't reported either: at the optimum, its line does."""

    def __enter__(self):
        import warnings

        import numpy as np

        self._errors = np.errstate(all="ignore")
        self._warnings = warnings.catch_warnings()
        self._trying = _uncertainty.trials()
        self._errors.__enter__()
        self._warnings.__enter__()
        self._trying.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)
        return self

    def __exit__(self, *exc):
        self._trying.__exit__(*exc)
        self._warnings.__exit__(*exc)
        self._errors.__exit__(*exc)
        return False


def _names(names) -> str:
    """Names for an error message, as written: ``T[2]``"""
    return _solver._join([str(n) for n in names])


def _reads(node, name) -> bool:
    """Whether expression `node` reads variable `name`"""
    text = str(name)
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id == text:
            return True
        if isinstance(child, ast.Subscript) and ast.unparse(child) == text:
            return True
    return False


def _key(value):
    try:
        if hasattr(value, "magnitude"):
            return (float(value.magnitude), str(value.units))
        return float(value)
    except Exception:
        return repr(value)


def _exact(value):
    """A design's `value` with no uncertainty, whatever digits a listed one
    was typed with"""
    return value if _uncertainty.spread_of(value) is None else _uncertainty.without(value)


def _like(value, entry):
    """`value` in its unknown's units, if they convert, and an absolute
    temperature shown as the unknown is (in °C)"""
    from ..units import display_units, mark_temperature

    unknown = getattr(entry, "value", None)
    units = getattr(unknown, "units", None)
    if units is None or not hasattr(value, "to"):
        return value
    try:
        return mark_temperature(value.to(units), display_units(unknown))
    except Exception:
        return value


def _scalar(value, what, units=None) -> float:
    """`value`, one real number or quantity, in base SI units, or in
    `units` if given"""
    import numpy as np

    if _unknowns.contains_unknown(value):
        raise _Infeasible(f"{what} still holds an unknown")
    if units is not None and hasattr(value, "to"):
        magnitude = value.to(units).magnitude
    else:
        magnitude = value.to_base_units().magnitude if hasattr(value, "to_base_units") else value
    if np.ndim(magnitude) != 0:
        raise _Infeasible(f"{what} isn't one value")
    number = complex(magnitude)
    if number.imag != 0 or not math.isfinite(number.real):
        raise _Infeasible(f"{what} is {magnitude}, not a finite real number")
    return number.real


def _design_text(point, search) -> str:
    from ..display import numeric_to_string

    return ", ".join(f"${_solver.name_latex(d.name)} = {_value_latex(point.designs[d.name], numeric_to_string)}$"
                     for d in search.designs)


def _where(point, search) -> str:
    return f"at {_design_text(point, search)}, "


def _value_latex(value, numeric_to_string) -> str:
    if isinstance(value, str):
        return f"\\text{{{value}}}"
    if isinstance(value, bool):
        return f"\\text{{{value}}}"
    return numeric_to_string(value).strip()


def domain_latex(design: _Design, numeric_to_string: Callable, role: Callable) -> str:
    """``r_p \\in [2, 30]``, or ``N \\in \\{0, 1, 2\\}`` (past 6
    values, the first 3 and the last 2)"""
    name = role(_solver.name_latex(design.name))
    if design.values is not None:
        shown = [_value_latex(v, numeric_to_string) for v in design.values]
        if len(shown) > 6:
            shown = shown[:3] + ["\\ldots"] + shown[-2:]
        return f"{name} \\in \\{{ {', '.join(shown)} \\}}"
    v = design.variable
    low, high = (numeric_to_string(v.quantity(x)).strip() for x in (v.low, v.high))
    return f"{name} \\in \\left[ {low},\\ {high} \\right]"
