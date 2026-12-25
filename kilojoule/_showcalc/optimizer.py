"""The optimizer (roadmap feature 14): ``maximize``, ``minimize`` and
``target`` over design variables, in a ``%%showcalc`` cell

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
- **The search.** Every combination of listed values, up to
  :data:`max_combinations`; over ranges, for each combination, a grid
  of :data:`grid_points` across each range (fewer each for more
  variables), so that a second peak isn't taken for the best, then a
  local search from the grid's best point: Brent's method for one
  variable, L-BFGS-B for more, SLSQP with limits. Everything is
  deterministic: a re-run gives the same result (guideline 3).
- **A target** (``target(dp, Quantity(50, 'kPa'))``, D30): the score is
  the miss's size. Over one range, the grid's crossings of the target are
  refined with Brent's method; more than one design meeting it, or a
  target met along a curve over two ranges, is an error. With none, the
  closest design, found as ``minimize`` finds its optimum.
- **The result.** The design variables and every value solved on the
  way are written back as the solver writes its values (D94), tagged
  with the call: running its cell again clears them, and the design
  variables are design variables again. The report says what was
  searched, the best value and design, how it was found, and warns of
  an optimum at the end of a range, a limit that holds with equality,
  and infeasible points.
"""

import ast
import itertools
import logging
import math
from dataclasses import dataclass, field

from . import solver as _solver
from . import unknowns as _unknowns

logger = logging.getLogger(__name__)

#: how many points across one design variable's range the grid has (the
#: ``optimize.grid_points`` setting); with more variables, fewer each
grid_points = 21
#: the most combinations of listed values tried (the
#: ``optimize.max_combinations`` setting)
max_combinations = 1000

#: how close to the end of a range, as a fraction of it, is at its end
_AT_END = 1e-6


class _Infeasible(Exception):
    """A trial point that can't be evaluated"""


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
    u: tuple = ()
    """the range variables' fractions along their ranges"""
    grid: bool = False
    """whether it's one of the grid's points, rather than the local
    search's"""

    def feasible(self, tolerance) -> bool:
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


class Search:
    """One call of ``maximize`` or ``minimize`` in a ``%%showcalc`` cell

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

    def __init__(self, kind, node, objective, over, namespace, registry, missing, line, statement, value=None,
                 tol=None):
        from .. import display

        self.kind = kind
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
            # in the target's own units: water's kg_w/m³ and plain kg/m³
            # differ in base units; a temperature's miss is a difference
            self._units = getattr(value, "units", None)
            self.target = _scalar(value, "the target", self._units)
            self._absolute = _absolute_tolerance(tol, self._units)
            self._relative = (float(getattr(tol, "magnitude", tol)) if self._absolute is None and tol is not None
                              else self.tolerance)
            self._largest = 0.0
        self.code = compile(ast.Expression(node), "<optimizer>", "eval")
        read = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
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
        adjacency = {rel: [v for v in dict.fromkeys(rel.variables) if v in entries and v not in self.all_designs]
                     for rel in relations}
        over_blocks, square, checks = _solver.decompose(relations, registry, adjacency)
        self._order = square
        self._block_of = {v: block for block in square for v in block.variables}
        self._over_vars = {v for block in over_blocks for v in block.variables}
        self._over_rels = [rel for block in over_blocks for rel in block.relations] + list(checks)
        self._relations_of = {}
        for rel in relations:
            for v in adjacency[rel]:
                self._relations_of.setdefault(v, []).append(rel)

        blocks, designs, undetermined, overdetermined = self._closure(missing(self.node))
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

    def evaluate(self, designs, u=()) -> Point:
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

    def _check_units(self, value):
        """A target's value must be in units the objective's values
        convert to (water's kg_w/m³ to kg/m³): checked here, as the
        objective may have had no units until the search gave it
        values"""
        has = hasattr(value, "units") and not value.dimensionless
        if self._units is None and not has:
            return
        if self._units is not None and has:
            try:
                value.to(self._units)
                return
            except Exception:
                pass
        shown = f"{value.units:~P}" if has else "no units"
        raise _UnitsMismatch(f"{self.called}: the target doesn't convert to the objective's units ({shown})")

    def _trial(self, point, known):
        """Work out `point`: its blocks, the objective and the limits"""
        try:
            for block in self.blocks:
                self._solve(block, known)
            value = _solver.evaluate_codes((self.code,), self.bindings, self.namespace, known)[0]
            if self.kind == "target" and not _unknowns.contains_unknown(value):
                self._check_units(value)
            score = _scalar(value, "the objective", self._units if self.kind == "target" else None)
            margins = [self._margin(rel, known) for rel in self.limits]
        except _UnitsMismatch:
            raise
        except _Infeasible as error:
            point.error = str(error)
        except Exception as error:
            point.error = f"{type(error).__name__}: {error}"
        else:
            point.known, point.value, point.margins = known, self._in_units(value), margins
            if self.kind == "target":
                point.miss = score - self.target
                point.score = abs(point.miss)
                self._largest = max(self._largest, abs(score))
            else:
                point.score = -score if self.kind == "maximize" else score

    def _solve(self, block, known):
        """Solve `block` with the values `known`, adding its values"""
        registry = self.registry
        if len(block.relations) == 1 and len(block.variables) == 1:
            rel, name = block.relations[0], block.variables[0]
            if rel.target == name and rel.lhs is not None and not _reads(rel.rhs, name):
                # an assignment: its right side, worked out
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

    def _in_units(self, value):
        """The objective's value in the units of its unknown, if it has
        them (an assignment's name); a target's in the target's units"""
        units = getattr(self.value if self.kind == "target" else self.objective, "units", None)
        if units is None or not hasattr(value, "to"):
            return value
        try:
            return value.to(units)
        except Exception:
            return value

    # ------------------------------------------------------------ the search

    def run(self) -> Result:
        """Search, and give what was found"""
        combinations = 1
        for d in self.lists:
            combinations *= len(d.values)
        if combinations > max_combinations:
            raise ValueError(
                f"{self.called}: the listed values make {combinations} combinations, more than "
                f"optimize.max_combinations ({max_combinations}): list fewer values, or raise the setting")
        if self.kind == "target":
            return self._run_target(combinations)
        results = []
        method = None
        for combination in itertools.product(*(d.values for d in self.lists)):
            fixed = {d.name: v for d, v in zip(self.lists, combination)}
            if self.ranges:
                best, method = self._over_ranges(fixed)
            else:
                best = self.evaluate(fixed)
            results.append(best)
        everything = list(self._cache.values())
        infeasible = [p for p in everything if p.score is None]
        feasible = [p for p in results if p is not None and p.feasible(self.tolerance)]
        if self.lists:
            listed = (f"each of the {combinations} values" if len(self.lists) == 1
                      else f"each of the {combinations} combinations of values")
            method = listed + (f", with {method} over the range" + ("s" if len(self.ranges) > 1 else "")
                               if self.ranges else " tried")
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
        ties = [p for p in feasible if p is not best
                and abs(p.score - best.score) <= self.tolerance * max(abs(best.score), 1e-300)]
        return Result(best, self.evaluations, method, infeasible, ties)

    # ------------------------------------------------------------ a target

    def met(self, point) -> bool:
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
        must be the only one, else the closest (D30)"""
        found = []  # (best, meetings) for each combination of listed values
        method = None
        for combination in itertools.product(*(d.values for d in self.lists)):
            fixed = {d.name: v for d, v in zip(self.lists, combination)}
            if not self.ranges:
                point = self.evaluate(fixed)
                found.append((point, [point] if self.met(point) else []))
            elif len(self.ranges) == 1:
                best, method, meetings = self._target_range(fixed)
                found.append((best, meetings))
            else:
                best, method = self._target_ranges(fixed)
                found.append((best, [best] if best is not None and self.met(best) else []))
        if self.lists:
            listed = (f"each of the {combinations} values" if len(self.lists) == 1
                      else f"each of the {combinations} combinations of values")
            method = listed + (f", with {method} over the range" + ("s" if len(self.ranges) > 1 else "")
                               if self.ranges else " tried")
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

    def miss_quantity(self, point):
        """`point`'s miss, the objective less the target, in the target's
        units (a temperature as a difference)"""
        from ..units import Quantity

        if self._units is None or point.miss is None:
            return point.miss
        return Quantity(point.miss, _difference_units(self._units))

    def _closest(self, point) -> str:
        failed = [(rel, m, s) for rel, (m, s) in zip(self.limits, point.margins) if m < -self.tolerance * s]
        if not failed:
            return ""
        rel, margin, _ = failed[0]
        return f": the closest, at {_design_text(point, self)}, misses `{rel.source}` ({rel.reference()})"

    def _over_ranges(self, fixed):
        """The best point over the ranges, with the listed values
        `fixed`, and how it was found"""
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
        feasible = [p for p in scored if p.feasible(self.tolerance)]
        start = min(feasible, key=lambda p: p.score) if feasible else min(scored, key=Point.violation)
        scores = [p.score for p in scored]
        scale = max(abs(start.score), max(scores) - min(scores), 1e-300)
        penalty = (max(scores) - start.score) / scale + 1.0

        def fun(u):
            p = self._at(fixed, np.clip(u, 0.0, 1.0))
            if p.score is None:
                return penalty
            return (p.score - start.score) / scale

        if n == 1 and not self.limits:
            from scipy.optimize import minimize_scalar

            i = int(round(start.u[0] * (per - 1)))
            low, high = axis[max(i - 1, 0)], axis[min(i + 1, per - 1)]
            outcome = minimize_scalar(lambda x: fun([x]), bounds=(low, high), method="bounded",
                                      options={"xatol": 1e-10})
            candidate = self._at(fixed, [outcome.x])
            method += "Brent's method"
        else:
            from scipy.optimize import minimize

            if self.limits:
                sizes = [max(s, 1e-300) for _, s in start.margins]

                def margin(u, i):
                    p = self._at(fixed, np.clip(u, 0.0, 1.0))
                    return p.margins[i][0] / sizes[i] if p.score is not None else -1.0

                constraints = [{"type": "ineq", "fun": margin, "args": (i,)} for i in range(len(self.limits))]
                outcome = minimize(fun, np.array(start.u), method="SLSQP", bounds=[(0.0, 1.0)] * n,
                                   constraints=constraints, options={"ftol": 1e-12, "maxiter": 200})
                method += "SLSQP"
            else:
                outcome = minimize(fun, np.array(start.u), method="L-BFGS-B", bounds=[(0.0, 1.0)] * n,
                                   options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500})
                method += "L-BFGS-B"
            candidate = self._at(fixed, np.clip(outcome.x, 0.0, 1.0))
        better = [p for p in (candidate, start) if p.feasible(self.tolerance)]
        if not better:
            return start, method
        return min(better, key=lambda p: p.score), method

    def _at(self, fixed, u):
        values = dict(fixed)
        u = tuple(float(x) for x in u)
        for d, x in zip(self.ranges, u):
            values[d.name] = d.at(x)
        return self.evaluate(values, u)

    # ------------------------------------------------------------ the report

    def notes(self, result) -> list:
        """The warnings for `result`: an optimum at the end of a range, a
        limit that holds with equality, infeasible points, ties"""
        from ..display import numeric_to_string

        best = result.best
        found = []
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
        return found

    def write(self, best, cell, add_column=None) -> list:
        """Write the best point's values back, as the solver writes its
        (D94), tagged with the call: the names written, in order"""
        registry = self.registry
        call = _solver.Relation(None, self.node, tuple(best.known), {}, line=self.line, statement=self.statement,
                                source=self.statement, cell=cell)
        provenance = list(self.relations) + list(self.limits) + [call]
        written = []
        for name, value in best.known.items():
            entry = registry.entries.get(name)
            stored = _solver._store(name, value, self.namespace, add_column)
            registry.entries.pop(name, None)
            registry.solved[name] = _solver.Solved(name, stored, provenance, "optimized", cell, entry=entry)
            written.append(name)
        return written


# ---------------------------------------------------------------- helpers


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
    such point says nothing more"""

    def __enter__(self):
        import warnings

        import numpy as np

        self._errors = np.errstate(all="ignore")
        self._warnings = warnings.catch_warnings()
        self._errors.__enter__()
        self._warnings.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)
        return self

    def __exit__(self, *exc):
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


def _like(value, entry):
    """`value` in its unknown's units, if they convert"""
    units = getattr(getattr(entry, "value", None), "units", None)
    if units is None or not hasattr(value, "to"):
        return value
    try:
        return value.to(units)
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


def domain_latex(design, numeric_to_string, role) -> str:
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
