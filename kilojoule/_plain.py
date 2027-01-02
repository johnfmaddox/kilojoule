"""The solver and the optimizer in plain Python: ``solve``, the optimizer's calls with an objective given as text or
as a function, and ``Equation(..., solve=True)``.

Python works out ``x + y == 5*m`` and throws the result away, so an
equation can't be given as an expression outside a ``%%kilojoule`` cell:
it's given as text, or as an :class:`~kilojoule.display.Equation`, which
keeps its text. Each is run here as the statement a cell would have for
it, in the namespace the call was made in, by the cell's own machinery
(:class:`_Call`), so it means what it means there: a property call can
hold an unknown, ``T(t=t_0)`` names a function, a formula is expanded.
Nothing is displayed: a call gives a :class:`Solution`, which a notebook
shows, as any value, where it ends a cell.

The equations go in the namespace's registry with those of its
``%%kilojoule`` cells, and the values are written as those a cell solves
are. A call inside a function has the function's names, and its
values are only in the :class:`Solution`.
"""

from __future__ import annotations

import ast
import collections.abc
import inspect
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Sequence

from . import _optimize, _warnings
from . import display as _display
from ._params import solver_warning
from ._showcalc import default_variables as _default_variables
from ._showcalc import equations as _equations
from ._showcalc import notes as _notes
from ._showcalc import solver as _solver
from ._showcalc import unknowns as _unknowns
from ._showcalc.evaluate import Evaluator

if TYPE_CHECKING:
    from .display import Equation
    from .units import Quantity
    import types
    from ._optimize import Front


class Solution(collections.abc.Mapping):
    """What ``kj.solve()`` and the optimizer's calls give back in plain
    Python: the values found, by name::

        found = kj.solve("x + y = L", "x - y = dL")
        found["x"]          # a value
        found["T[2]"]       # a table entry's
        dict(found)         # all of them

    ``print(found)`` lists the values with how each was found, and a
    notebook shows the equations and the report, as a ``%%kilojoule`` cell
    does. An unknown that wasn't found isn't in it, and asking for it says
    why.

    :ivar how: how the values were found, a line for each group of
        equations
    :ivar notes: what to know about them, such as an optimum at the end
        of a range
    :ivar unsolved: the unknowns that weren't found, each with why
    :ivar objective: for the optimizer's calls, the objective's value at
        the best design
    :param values: the values found, by name
    :param markdown: what a notebook shows for it
    """

    def __init__(self, values: dict, how: Sequence[str] = (), notes: Sequence[str] = (),
                 unsolved: dict[str, str] | None = None, objective: Any = None, markdown: str = "") -> None:
        self._found = {str(name): value for name, value in values.items()}
        self.how = list(how)
        """how the values were found, a line for each group of equations"""
        self.notes = list(notes)
        """what to know about them, such as an optimum at the end of a
        range"""
        self.unsolved = {str(name): why for name, why in (unsolved or {}).items()}
        """the unknowns not found: name -> why"""
        self.objective = objective
        """the objective's value at the best design, for the optimizer's
        calls"""
        self._markdown = markdown

    def __getitem__(self, name):
        if isinstance(name, str):
            if name in self._found:
                return self._found[name]
            if name in self.unsolved:
                raise KeyError(f"{name} wasn't found: {self.unsolved[name]}")
        raise KeyError(f"{name!r}: the solution has " + (", ".join(self._found) or "no values"))

    def __iter__(self):
        return iter(self._found)

    def __len__(self):
        return len(self._found)

    def _repr_markdown_(self):
        return self._markdown

    def __repr__(self):
        lines = [f"{name} = {_text(value)}" for name, value in self._found.items()]
        if self.objective is not None:
            lines.insert(0, f"objective = {_text(self.objective)}")
        lines += self.how
        lines += [f"{name} not found: {why}" for name, why in self.unsolved.items()]
        lines += [f"note: {note}" for note in self.notes]
        return "\n".join(lines) or "nothing to solve"


def _text(value) -> str:
    """A value as text"""
    from ._showcalc.calculus import SolvedFunction
    from ._showcalc.optimizer_views import _value_text

    if isinstance(value, SolvedFunction):
        return "a function of " + " and ".join(str(s) for s in value.symbols)
    try:
        return _value_text(value)
    except (TypeError, ValueError):
        return str(value)  # an array


def _plain_text(markdown) -> str:
    """A report's note, Markdown with LaTeX in it, as text"""

    def math(match):
        text = match[1]
        text = re.sub(r"\\(?:mathrm|text|textrm)\s*\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"_\{([^{}]*)\}", r"_\1", text)
        text = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", text)
        text = text.replace(r"\ ", " ").replace("{", "").replace("}", "").replace("\\", "")
        return " ".join(text.split())

    return re.sub(r"\$([^$]*)\$", math, markdown or "").replace("`", "")


# ---------------------------------------------------------------- equations


@dataclass(eq=False)
class _Given:
    """An equation or limit given to a call: ``a = b``, ``a = b = c`` or
    ``x <= 5``"""

    number: int | None
    """which one of the call's it is, from 1; ``None`` for one kept by
    ``Equation(..., solve=True)``"""
    text: str
    sides: list
    """its sides, as text"""
    limit: str | None = None
    """for a limit, the whole of it, as text"""
    label: int | None = None
    """its label's number, for a labeled ``Equation``"""

    def named(self) -> str:
        return self.text if self.number is None else f"equation {self.number}, {self.text}"


def _side(text):
    return ast.parse(f"({text.strip()}\n)", mode="eval").body


def _read(item, number, call) -> _Given:
    """`item`, an argument of `call`, as an equation or a limit

    :raises TypeError: for one that isn't text or an ``Equation``
    :raises ValueError: for text that isn't an equation or a limit
    :raises SyntaxError: for text that isn't Python
    """
    from . import _markers

    label = None
    if isinstance(item, _display.Equation):
        if getattr(item, "formula", None) is not None:
            raise TypeError(
                f"{call}: an Equation of a formula only shows it. To solve with the formula, call it in an "
                f"equation's text: \"y = kj.formulas.{item.formula.name}(...)\"")
        label = None if item.hide else item.number
        sides, relations, text = item.sides, item.relations, item.text
    elif isinstance(item, str):
        sides = _equations.text_sides(item)
        relations, text = _markers.relations_of(sides), item
    else:
        raise TypeError(
            f"{call} takes each equation as text, \"x + y = L\", or as an Equation, not "
            + ("what a comparison gives: Python works x == y out before the call sees it"
               if _optimize._is_comparison(item) else repr(item)))
    text = " ".join(text.split())
    if any(relation != "=" for relation in relations):
        raise ValueError(f"{call}: {text!r} has a ~=, which only shows an approximation: an equation has =")
    nodes = [_side(side) for side in sides]
    if len(nodes) == 1:
        node = nodes[0]
        if _equations.is_limit(node):
            return _Given(number, text, [], limit=ast.unparse(node), label=label)
        if _equations.is_comparison(node):
            return _Given(number, text, [ast.unparse(n) for n in (node.left, *node.comparators)], label=label)
        raise ValueError(f"{call}: {text!r} isn't an equation: it has no =")
    if any(isinstance(node, ast.Compare) for node in nodes):
        raise ValueError(f"{call}: {text!r} mixes = with another comparison: give each on its own")
    # as written, where it fits on a line: 1e3 stays 1e3
    return _Given(number, text, [ast.unparse(n) if "\n" in s.strip() else s.strip() for n, s in zip(nodes, sides)],
                  label=label)


def _flat(items):
    """The equations given, with those in lists and tuples"""
    for item in items:
        if isinstance(item, (list, tuple)):
            yield from _flat(item)
        else:
            yield item


def _equations_given(items, call) -> list:
    return [_read(item, i, call) for i, item in enumerate(_flat(items), 1)]


def _names_in(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _names(given) -> set:
    """The names equation or limit `given` uses"""
    texts = [given.limit] if given.limit is not None else given.sides
    return set().union(*(_names_in(_side(text)) for text in texts))


def _statements(given, defines=False) -> list:
    """The statements a cell would have for `given`: ``a == b`` for each
    pair of its sides, or ``a = b`` for the first if it `defines` its
    left side"""
    if given.limit is not None:
        return [given.limit]
    sides = [f"({s})" if isinstance(_side(s), (ast.BoolOp, ast.IfExp, ast.Lambda)) else s for s in given.sides]
    return [f"{a} {'=' if defines and i == 0 else '=='} {b}" for i, (a, b) in enumerate(zip(sides, sides[1:]))]


# ------------------------------------------------------------ the optimizer


@dataclass
class Aim:
    """What an optimizer's plain call looks for"""

    kind: str
    """``"maximize"``, ``"minimize"``, ``"target"`` or ``"tradeoff"``"""
    goals: dict
    """``{"maximize": [text or function, ...], "minimize": [...],
    "target": [(text or function, value), ...]}``"""
    over: object = None
    tol: object = None
    method: str | None = None
    points: int | None = None


class _Opaque:
    """An objective worked out only at each design, with no formula: it
    isn't a number, a quantity or an expression"""


def _arguments(function) -> list:
    """The parameters a plain call gives `function`, by name: those with
    no default"""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):  # np.sin
        raise TypeError(f"the names of {function!r}'s arguments aren't known: write a function that calls it, "
                        "such as lambda r: ...") from None
    return [p for p in parameters.values()
            if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


class _Goals:
    """An aim's objectives as expressions: text as written, a function as
    a call of it with its arguments' names"""

    def __init__(self, aim):
        self.aim = aim
        self.functions = {}
        """the name each function has in the call -> the function"""
        texts = {kind: [self._text(g[0] if kind == "target" else g) for g in goals]
                 for kind, goals in aim.goals.items()}
        if aim.kind == "tradeoff":
            parts = [f"{kind}=[{', '.join(found)}]" for kind, found in texts.items() if found and kind != "target"]
            if texts.get("target"):
                parts.append("target=[" + ", ".join(f"({t}, None)" for t in texts["target"]) + "]")
            self.call = f"tradeoff({', '.join(parts)})"
        else:
            self.call = f"{aim.kind}({texts[aim.kind][0]})"

    def _text(self, objective) -> str:
        kind = self.aim.kind
        if isinstance(objective, str):
            try:
                node = ast.parse(objective.strip(), mode="eval").body
            except SyntaxError as error:
                raise SyntaxError(
                    f"{kind}: the objective, {objective!r}, isn't an expression. Its equation goes after it, as in "
                    f"{kind}(\"C\", \"C = a*r + b/r\")") from error
            if isinstance(node, ast.Compare):
                raise TypeError(f"{kind} takes an expression to optimize, not a comparison: a limit goes after it, "
                                "with the equations")
            return ast.unparse(node)
        if not callable(objective):
            raise TypeError(f"{kind}: give every objective as text or as a function, not {objective!r}")
        name = getattr(objective, "__name__", "")
        if not name.isidentifier():  # a lambda, a partial
            name = "objective"
        base, i = name, 1
        while self.functions.get(name, objective) is not objective:
            i += 1
            name = f"{base}_{i}"
        self.functions[name] = objective
        arguments = [f"{p.name}={p.name}" if p.kind is p.KEYWORD_ONLY else p.name for p in _arguments(objective)]
        return f"{name}({', '.join(arguments)})"

    def nodes(self, call) -> dict:
        """The objectives' expressions in `call`, parsed, as the goals are"""
        if call.args:
            return {self.aim.kind: [call.args[0]]}
        return {k.arg: [item.elts[0] if k.arg == "target" else item for item in k.value.elts]
                for k in call.keywords}


# ----------------------------------------------------------------- the call


class _Call(_display.Calculations):
    """A plain call's equations, run as a ``%%kilojoule`` cell's
    statements are, and not displayed

    :param call: what the call is, for messages: ``"solve"``
    :param given: its :class:`_Given` equations and limits
    :param namespace: where it was made
    :param solving: solve them, with the registry's (``Equation(...,
        solve=True)`` only keeps them)
    :param method: the solver's method, or ``None`` for the setting
    :param aim: an :class:`Aim`, for the optimizer
    """

    def __init__(self, call, given, namespace, solving=False, method=None, aim=None):
        self.call = call
        self.given = given
        self.solving = solving
        self.aim = aim
        self.goals = _Goals(aim) if aim is not None else None
        self.request = None
        self.blocks = []
        self.unused = []
        """``(equation, why)`` for each the solver can't use, or that
        doesn't hold"""
        super().__init__(namespace=namespace, input_string="pass", solve=method if method is not None else True,
                         strict=False, verbose=False)

    def process_body(self):
        self.registry = registry = _unknowns.registry(self.namespace)
        self.cell_output = ""
        self.lenient = _unknowns.Session(self.namespace)
        self._optimizing = self.aim is not None
        self._redraws, self._captured, self._touched = {}, {}, []
        self._notes, self._named = {}, {}  # footnotes, and the variables a formula's text has named
        self._bound = {}  # the names given to an objective's function here -> what they held
        self._forget_last()
        try:
            self.lenient.adopt()
            self._source()
            for index, node in enumerate(self.tree.body):
                self._enter(index, node)
            if self.aim is not None:
                self._look()
            elif self.solving:
                self._work_out()
        finally:
            self._give_back()
        # lines of %%kilojoule cells the values complete are drawn again
        self._refresh_others()
        for other in self._touched:
            other._update()
        # with its footnotes, such as a correlation's uncertainty, listed at its end
        self.cell_output = _notes.write(self._filled(self.cell_output), self._notes, _display.note_marks)[0].strip()
        registry.outputs = [c for c in registry.outputs if c is not self]

    def _forget_last(self):
        """Take away what an earlier run of this call left: what all of
        the cell's calls did, in a cell run again; else what a call with
        one of the same equations did (one in a loop)"""
        registry = self.registry
        statements = {ast.unparse(ast.parse(text)) for given in self.given for defines in (False, True)
                      for text in _statements(given, defines and isinstance(_side(given.sides[0]), ast.Name)
                                              if given.limit is None else False)}
        if self.goals is not None:
            statements.add(self.goals.call)
        here = _solver.current_cell(None)
        self._cell = _solver.CellRef(here.key, here.count, frozenset(statements), "equation")
        again = here.key is not None and registry.plain_runs.get(here.key) != here.count
        if here.key is not None:
            registry.plain_runs[here.key] = here.count
        ref = self._cell if again else _solver.CellRef(None, here.count, self._cell.statements)
        self._cleared = _solver.forget_cell(registry, self.namespace, ref)
        for other in registry.outputs:
            if other._undraw():
                self._touch(other)

    def _give_back(self):
        """Put the unknowns still not known back in their names, and what
        an objective's function took the name of"""
        for name, value in self._bound.items():
            if value is _solver._MISSING:
                self.namespace.pop(name, None)
            else:
                self.namespace[name] = value
        self.lenient.give_back(everything=True)

    # ------------------------------------------------------------- equations

    def _source(self):
        """Write the equations as a cell's source, and keep which each
        line is

        A name with no value yet, alone on an equation's left, is defined
        by it, and takes its units. Such an equation goes before those
        that use the name, whatever order they're given in."""
        defining = {}
        for given in self.given:
            if given.limit is not None:
                continue
            left = _side(given.sides[0])
            if (isinstance(left, ast.Name) and left.id not in defining and not self.lenient.defined(left.id)
                    and left.id not in self.registry.entries
                    and left.id not in _names_in(_side(given.sides[1]))):
                defining[left.id] = given
        ordered, placing = [], []

        def place(given):
            if given in ordered or given in placing:
                return
            placing.append(given)
            for name in sorted(_names(given) & defining.keys()):
                place(defining[name])
            placing.remove(given)
            ordered.append(given)

        for given in self.given:
            place(given)
        lines, self._given_at = [], []
        for given in ordered:
            for line in _statements(given, given in defining.values()):
                lines.append(line)
                self._given_at.append(given)
        self.cell_string = _default_variables.written_out("\n".join(lines), self.namespace)  # d(T) is kj.d(T)
        self.input_lines = self.cell_string.split("\n")
        self.tree = self.lenient.tree = ast.parse(self.cell_string)
        self.lenient.start()

    def _enter(self, index, node):
        """Run a statement, and keep the equation it makes"""
        given, registry = self._given_at[index], self.registry
        start = len(self.cell_output)
        derived = [name for name in sorted(_names(given)) if _unknowns.is_unknown(self.namespace.get(name))]
        if derived:
            raise TypeError(
                f"{self.call}: {derived[0]} was worked out from an unknown in plain Python, which keeps no equation "
                f"for it: give its equation too, as text, \"{derived[0]} = ...\", and take that line out")
        try:
            result = self.process_node(node)
        except Exception as error:
            self._explain(error, given)
            raise
        self._keep_for_redraw(index, node, None, result, start)
        pending = list(self.lenient.pending)
        solve, self.solve = self.solve, False
        self._after_statement(None)
        self.solve = solve
        for relation in pending:
            relation.line, relation.label = given.number, given.label
            if relation.problem is not None:
                self.unused.append((given, f"it isn't used: {relation.problem}{self._undeclared(relation)}"))
        if isinstance(node, ast.Assign):
            name = node.targets[0].id
            if name in self.namespace and name not in registry.entries:
                # nothing in it is unknown: its value is kept as a solved
                # one, so that running the call again works it out again
                value = self.namespace[name]
                made = _solver.given(name, value, given.number, ast.unparse(node))
                made.cell, made.label = self._cell, given.label
                registry.solved[name] = _solver.Solved(name, value, [made], "assigned", self._cell)
                self.blocks.append(_solver.Block([made], [name], {name: value}, "assigned"))
        elif getattr(result, "holds", None) is False:
            self.unused.append((given, "it doesn't hold" + self._solved_before(given)))

    def _solved_before(self, given) -> str:
        """For an equation with nothing left to solve for, its names an
        earlier call gave values: likely what it was to give"""
        names = sorted(_names(given) & self.registry.solved.keys())
        if not names:
            return ""
        return (f". {_solver._join(names)} already {'has a value' if len(names) == 1 else 'have values'} from an "
                f"earlier call: to solve for {'it' if len(names) == 1 else 'them'} again, declare "
                f"{'it' if len(names) == 1 else 'them'} again first, {names[0]} = Unknown('units')")

    def _undeclared(self, relation) -> str:
        """For an equation whose units don't match, its unknowns that have
        no units: likely why"""
        entries = self.registry.entries
        names = [str(n) for n in relation.variables
                 if n in entries and entries[n].kind == "undefined" and not hasattr(entries[n].value, "units")]
        return "".join(f". {n} has no units: declare it, {n} = Unknown('units')" for n in names)

    def _explain(self, error, given=None):
        """Say in a note which equation raised `error`, rather than the
        statement made from it"""
        if hasattr(error, "__notes__"):
            error.__notes__ = [n for n in error.__notes__ if not n.startswith("in this %%kilojoule statement")]
        if given is not None:
            error.add_note(f"in {self.call}: {given.named()}")

    # --------------------------------------------------------------- solving

    def _work_out(self):
        def add_column(base, value, index):
            return self.lenient.add_column(base, value, f"{base}[{index!r}] (solved)", index)

        blocks = _solver.solve(self.registry, self.namespace, self.solve_method, self._cell, add_column=add_column)
        self.blocks += blocks
        if blocks:
            self._add_report(self._solver_report(blocks))
        if any(block.solved for block in blocks):
            self._add_markdown(self._show_solved_lines(others=False))

    def solution(self) -> Solution:
        """What was found, with a warning for what wasn't"""
        registry = self.registry
        values, how, unsolved = {}, [], {}
        if not self.given:
            # kj.solve(): what the equations kept gave, on an earlier run too
            values.update((name, solved.value) for name, solved in registry.solved.items()
                          if any(_kept(r) for r in solved.relations))
        for block in self.blocks:
            if block.solved:
                values.update(block.values)
            if block.method == "assigned":
                continue
            refs = self._references([*block.relations, *block.given, *block.checks])
            note = _plain_text(block.note)
            if block.solved:
                way = _solver.HOW[block.method]
                names = _solver._join([str(v) for v in block.variables])
                how.append(f"solved {refs} for {names}, {way}" + (f" ({note})" if note else ""))
            else:
                unsolved.update((v, f"{refs}: {note}") for v in block.variables if v in registry.entries)
        usable = [r for r in registry.relations if r.problem is None]
        left = list(dict.fromkeys(
            v for r in usable if (r.cell is self._cell if self.given else _kept(r)) for v in r.variables
            if v in registry.entries))
        for name in left:
            if name in unsolved:
                continue
            if name in registry.needs:
                unsolved[name] = _plain_text(registry.needs[name])
                continue
            using = [r for r in usable if name in r.variables]
            tied = _solver._join(sorted({str(v) for r in using for v in r.variables if v in registry.entries}))
            unsolved[name] = (f"{self._references(using)} {'leaves' if len(using) == 1 else 'leave'} {tied} unknown: "
                              "it takes as many equations as unknowns")
        notes = [f"{given.named()}: {why}" for given, why in self.unused] + self.cleared()
        for why in dict.fromkeys(unsolved.values()):
            solver_warning(f"{self.call}: {_solver._join([str(n) for n in unsolved if unsolved[n] == why])} not found: "
                           f"{why}")
        for note in notes:
            solver_warning(f"{self.call}: {note}")
        return Solution(values, how, notes, unsolved, markdown=self.cell_output)

    def cleared(self) -> list:
        """Notes on the values an earlier run found with another cell's
        equations too, which were taken away with it"""
        groups = {}
        for name, cells in self._cleared:
            if not _solver.sourced(name, self.registry, self.namespace):
                groups.setdefault(tuple(dict.fromkeys(c.text() for c in cells)), []).append(str(name))
        return [f"{_solver._join(names)} {'was' if len(names) == 1 else 'were'} solved with equations from "
                f"{_solver._join(where)} too, and cleared with this run: run {'that' if len(where) == 1 else 'those'} "
                "again to solve for them" for where, names in groups.items()]

    def _references(self, relations) -> str:
        return _plain_text(_solver.references(relations, self._cell))

    # ------------------------------------------------------------ optimizing

    def _look(self):
        """Search for the aim's best design, as its call in a cell does"""
        aim, goals, lenient = self.aim, self.goals, self.lenient
        node = ast.parse("\n" * len(self.input_lines) + goals.call).body[0]
        call = node.value
        for name, function in goals.functions.items():
            for parameter in _arguments(function):
                if not lenient.defined(parameter.name) and parameter.name not in self.registry.entries:
                    raise TypeError(
                        f"{self.call}: {name} takes {parameter.name}, which has no value here: make it a design "
                        f"variable, {parameter.name} = kj.Design('units', bounds=(low, high)), or give it a value")
        for name, function in goals.functions.items():
            if self.namespace.get(name) is not function:
                self._bound[name] = self.namespace.get(name, _solver._MISSING)
                self.namespace[name] = function
        nodes = goals.nodes(call)
        # the objectives, and not the call: minimize isn't a name of theirs
        read = ast.Expr(ast.Tuple([n for found in nodes.values() for n in found], ast.Load()))
        lenient.begin(node.lineno + 1, read)
        for name in sorted(lenient.missing(read), key=str):
            lenient.supply(name)
        try:
            self._look_for(node, call, nodes)
        except Exception as error:
            self._explain(error)
            chosen = sorted(str(n) for n, s in self.registry.solved.items()
                            if n in _names_in(read) and s.entry is not None and _unknowns.is_design(s.entry.value))
            if chosen:
                error.add_note(f"{_solver._join(chosen)} got {'its value' if len(chosen) == 1 else 'their values'} from "
                               "an earlier call: to search again, declare "
                               f"{'it' if len(chosen) == 1 else 'them'} again first, with kj.Design(...)")
            raise

    def _look_for(self, node, call, nodes):
        """Check the objectives, expressions `nodes`, and search"""
        aim, goals = self.aim, self.goals
        found = {"maximize": [], "minimize": [], "target": []}
        for kind, given in aim.goals.items():
            for item, side in zip(given, nodes.get(kind, ())):
                if kind == "target":
                    found[kind].append((self._worked_out(side, item[0], item[1]), item[1]))
                else:
                    found[kind].append(self._worked_out(side, item))
        over, method = self._over(), aim.method
        if goals.functions:
            if method == "symbolic":
                raise ValueError(f"{self.call}: a function is searched numerically: for method='symbolic', give the "
                                 "objective as text")
            method = "numeric"
        if aim.kind == "tradeoff":
            self.request = _optimize.Request("tradeoff", None, over, goals=found, points=aim.points)
        else:
            objective, value = found[aim.kind][0] if aim.kind == "target" else (found[aim.kind][0], None)
            self.request = _optimize.Request(aim.kind, objective, over, value, aim.tol, method=method)
        self._add_markdown(self._search(node, call, self.request, self.lenient))

    def _worked_out(self, node, objective, value=None):
        """The objective with the unknowns as symbols, checked; for a
        function, or one that can't be worked out so (a property call), an
        :class:`_Opaque`: the search works it out at each design"""
        found = None
        if isinstance(objective, str):
            outcome = Evaluator(self.namespace, self.lenient).outcome(node)
            if outcome.ok:
                found = outcome.value
                _optimize._objective(self.call, found)
            elif not self.lenient.missing(node):
                raise outcome.error
        checked = _unknowns._symbol("objective") if found is None else found
        if value is not None:
            _optimize._target_value(checked, value)
        if self.aim.kind != "tradeoff":
            _optimize._tolerance(checked, self.aim.tol, self.aim.kind, value)
        return _Opaque() if found is None else found

    def _over(self):
        """``over=``'s design variables, given by name or as the variables
        themselves, as the registry has them"""
        if self.aim.over is None:
            return None
        found = []
        for item in _optimize._listed(self.aim.over):
            name = item if isinstance(item, str) else next(
                (n for n, made in self.registry.declared.items() if made is item), None)
            entry = self.registry.entries.get(name)
            if entry is None or not _unknowns.is_design(entry.value):
                raise TypeError("over= takes design variables, declared with Design(...) and not optimized yet, or "
                                f"their names; not {item!r}")
            found.append(entry.value)
        _optimize._over(found)
        return found

    def best(self) -> Solution:
        """What the optimizer found, with a warning for what's wrong"""
        search, result = self.request.search, self.request.outcome
        notes = [f"{given.named()}: {why}" for given, why in self.unused] + self.cleared()
        for note in notes:
            solver_warning(f"{self.call}: {note}")
        if result.best is None:
            why = _plain_text(result.note)
            solver_warning(f"{self.call}: no design found: {why}")
            return Solution({}, (), notes, {d.name: why for d in search.designs}, markdown=self.cell_output)
        notes += [_plain_text(n) for n in search.notes(result)]
        if self.aim.kind == "target" and not search.met(result.best):
            miss = _plain_text(self._target_miss(search, result.best, "\\text{" + search.text + "}"))
            solver_warning(f"{self.call}: the target isn't met: {miss}")
            notes.append(miss)
        points = f"{result.evaluations} point{'' if result.evaluations == 1 else 's'} evaluated"
        return Solution({name: result.best.known[name] for name in self.request.written},
                        [f"found {_plain_text(result.method)}; {points}"], notes,
                        objective=result.best.value, markdown=self.cell_output)

    def front(self):
        """A trade-off's front, with a warning if there's none"""
        for given, why in self.unused:
            solver_warning(f"{self.call}: {given.named()}: {why}")
        if not self.request.outcome.front:
            solver_warning(f"{self.call}: no trade-off found: {_plain_text(self.request.outcome.note)}")
        return self.request.result


def _kept(relation) -> bool:
    """Whether `relation` is there for any call to solve: kept by
    ``Equation(..., solve=True)``, or a ``%%kilojoule`` cell's"""
    return relation.line is None or relation.cell is None or relation.cell.noun != "equation"


# -------------------------------------------------------------------- calls


def _run(call, given, frame, **how) -> _Call:
    """Run a plain call made in `frame`"""
    if _display._in_calculations.get():
        raise RuntimeError(f"{call} is for plain Python. In a %%kilojoule cell, write each equation as a line of its "
                           "own, lhs == rhs")
    namespace = _display._frame_namespace(frame)
    try:
        with _warnings.at_call(frame):
            return _Call(call, given, namespace, **how)
    finally:
        if namespace is not frame.f_globals:
            # a copy of a function's names: nothing uses its registry again
            _unknowns._REGISTRIES.pop(id(namespace), None)


def solve(*equations: str | Equation, method: str | None = None) -> Solution:
    """Solve equations for their unknowns, in plain Python: a script, a
    function or an ordinary notebook cell::

        x = Unknown("m")
        y = Unknown("m")
        found = kj.solve("x + y = L", "x - y = dL")
        found["x"]

    An unknown is a name declared with ``Unknown(...)``; a name with no
    value that an equation gives (``Q = m*c_p*dT``); or an undefined name
    whose units its name gives (``T_2``). The names are those where the
    call is made. The equations kept by ``Equation(..., solve=True)``, by
    earlier calls and by ``%%kilojoule`` cells are solved with them; with
    no arguments, those alone.

    The values are written to their names and tables, and given back.
    Called inside a function, the names' values are only given back. A
    warning says what wasn't solved, and why.

    In a ``%%kilojoule`` cell, write the equations as lines of their own
    in place of this call.

    :param *equations: the equations, each as text, Python on each side
        of ``=`` (or ``==``), or as a :class:`~kilojoule.display.Equation`
    :param method: how to solve: ``"auto"`` (with algebra, then
        numerically), ``"symbolic"`` or ``"numeric"`` (default: the
        ``solver.method`` setting)
    :returns: the values found, by name
    :raises TypeError: for an equation that isn't text or an ``Equation``
    :raises ValueError: for text with no ``=``, for a limit (``x <= 5``),
        or for a `method` that isn't one of those
    """
    import sys

    _optimize._method("solve", method)
    given = _equations_given(equations, "solve")
    for item in given:
        if item.limit is not None:
            raise ValueError(f"solve: {item.text!r} is a limit, for the optimizer. To say where an unknown can be, "
                             "give it bounds: Unknown('units', bounds=(low, high))")
    frame = sys._getframe(1)
    try:
        if not given:
            registry = _unknowns.registry(frame.f_globals)
            if frame.f_locals is not frame.f_globals or not (registry.relations or registry.solved):
                raise ValueError("solve() has no equations: give them, or keep some first with "
                                 "Equation(..., solve=True)")
        return _run("solve", given, frame, solving=True, method=method).solution()
    finally:
        del frame


def keep(equation: Equation, frame: types.FrameType) -> None:
    """Keep `equation`, an ``Equation(..., solve=True)`` made in `frame`,
    for the solver"""
    call = "Equation(..., solve=True)"
    given = _read(equation, None, call)
    if given.limit is not None:
        raise ValueError(f"{call}: {given.text!r} is a limit, not an equation")
    if frame.f_locals is not frame.f_globals and not _display._in_calculations.get():
        raise RuntimeError(f"{call} keeps an equation with the notebook's or script's names: in a function, give the "
                           "equations to kj.solve(...)")
    kept = _run(call, [given], frame)
    for note in [f"{item.text}: {why}" for item, why in kept.unused] + kept.cleared():
        solver_warning(f"{call}: {note}")


def is_plain(*objectives: Any) -> bool:
    """Whether an optimizer's call with these objectives, one of them text
    or a function, is a plain one: none is in a ``%%kilojoule`` cell"""
    from .units import Quantity

    return not _display._in_calculations.get() and any(
        isinstance(o, str) or callable(o) and not isinstance(o, Quantity) for o in objectives)


def optimize(aim: Aim, equations: tuple[Any, ...], frame: types.FrameType) -> Front | Solution:
    """Run an optimizer's plain call: a :class:`Solution`, or a
    :class:`~kilojoule._optimize.Front` for a trade-off"""
    call = _run(aim.kind, _equations_given(equations, aim.kind), frame, aim=aim)
    return call.front() if aim.kind == "tradeoff" else call.best()
