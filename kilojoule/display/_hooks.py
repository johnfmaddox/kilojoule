"""Showing a cell's lines as it runs: loops, branches and the lines inside
them (the calls :mod:`kilojoule._showcalc.flow` puts in a cell)"""

import ast
import collections.abc
import sys
from dataclasses import dataclass, field, replace

from .._showcalc import Evaluator, Renderer
from .._showcalc import equations as _equations
from .._showcalc.flow import breaks_out
from .._showcalc.parse import get_node_source
from .._showcalc.render import loop_blocks, loop_variables as _loop_variables, noted, pass_row, since_text, with_index_values
from .. import _markers
from ._format import FormatCalculation, _factors_option
from ._equation import Equation

@dataclass
class _Shown:
    """What a statement holding others showed: Markdown blocks for the
    notebook, and the same as rubric steps (``{"text": ...}``,
    ``{"latex": FormatCalculation.rubric_parts}`` or ``{"math": ...}``,
    the aligned lines of a loop)"""

    markdown: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    equations: dict = field(default_factory=dict)
    """row -> the :class:`Equation` of each ``#=`` line shown (its first
    pass's, in a loop), for a marker on it"""
    assigned: list = field(default_factory=list)
    """the assignments that ran outside any loop (an ``if``'s branch's),
    whose targets' values its rubric item records"""


class _Loop:
    """The passes of a ``for`` or ``while`` loop being shown

    Which passes are shown is decided as they start. If the loop's length
    is known (a list, a ``range``, ...) and no ``break`` can end it early,
    only those passes are formatted; the others just run. Otherwise every
    pass is formatted, and only the first ones and the latest are kept.

    A loop directly in the body of a loop being shown is *merged* into it:
    its equations go on the first lines of the outermost such loop (its
    `root`), and its passes' lines into the current pass of the loop
    around it. A loop anywhere else in a body (in an ``if`` in a loop) is
    shown as at the top level, in its place in the pass.

    :param iterable: a ``for`` loop's iterable, or ``None`` for a
        ``while`` loop
    :param parent: the running loop this one is in, or ``None``
    :param hidden: whether it runs without being shown (``#[hide]`` on
        its line)
    """

    def __init__(self, index, site, iterable, limit, renderer, parent=None, hidden=False):
        node = site.node
        self.index = index
        self.site = site
        self.parent = parent
        self.merged = parent is not None and site.header
        self.root = parent.root if self.merged else self
        #: the loops from the root to this one, by site index
        self.chain = (parent.chain if self.merged else []) + [index]
        # nothing of it is shown: hidden, in a loop that is, or in a pass
        # of a loop that isn't shown
        self.quiet = hidden or (parent is not None and (parent.quiet or not (self.merged or parent.rendering)))
        self.limit = None if limit == "all" else limit
        self.is_while = isinstance(node, ast.While)
        if self.is_while:
            self.names, self.count, range_text = [], None, ""
        else:
            self.names = list(dict.fromkeys(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)))
            known = isinstance(iterable, collections.abc.Sized) and not breaks_out(node)
            self.count = len(iterable) if known else None
            range_text = renderer.loop_range(node.target, node.iter)
        #: the variables of this loop and of the loops it is in, outermost first
        self.all_names = (parent.all_names if parent is not None else []) + self.names
        #: the variables of the loops around the root, whose values a
        #: standalone loop's first lines show in their subscripts
        self.outside_names = self.root.parent.all_names if self.root.parent is not None else []
        self.header = {}  # on the root: site index -> ("lhs &= symbolic", chain), or None
        self.ranges = {}  # on the root: loop site index -> its variable's values
        if range_text:
            self.root.ranges.setdefault(index, range_text)
        self.kept = []  # [(pass number, items)] formatted and shown
        self.pending = []  # [(branch, text)] for "Since" lines in this pass
        self.current = None
        self.rendering = False
        self.total = 0

    def start(self, number):
        """Pass `number` (from 0) begins"""
        self.total = number + 1
        self.pending = []
        limit, count = self.limit, self.count
        if self.quiet or (self.parent is not None and not self.parent.rendering):
            self.rendering = False
        elif limit is None or count is None:
            self.rendering = True
        else:
            self.rendering = count <= limit or number < limit - 1 or number == count - 1
        if limit is not None and count is None and number >= limit:
            # more passes than are shown: keep the first ones, and this
            # one as the latest
            self.kept = [(n, items) for n, items in self.kept if n < limit - 1]
        self.current = [] if self.rendering else None
        if self.rendering:
            self.kept.append((number, self.current))

    def add(self, kind, content, step, site):
        """An item of the current pass, after the "Since" lines of the
        branches it is in"""
        self.extend([(kind, content, step)], site)

    def extend(self, items, site):
        """Items of the current pass, after the "Since" lines of the
        branches `site` is in"""
        for branch, text in self.pending:
            if branch in site.branches:
                self.current.append(("block", text, {"text": text}))
        self.pending = []
        self.current.extend(items)

    def describe(self, namespace) -> str:
        """The current pass, for an error's note: ``in the pass where i =
        'N2'`` (``i = 'N2', j = 'O2'`` in a loop inside a loop), or ``in
        pass 3`` of a ``while`` loop"""
        chain, loop = [], self
        while loop is not None:
            chain.insert(0, loop)
            loop = loop.parent
        values = ", ".join(f"{name} = {namespace.get(name)!r}" for name in self.all_names)
        counted = next((loop for loop in reversed(chain) if loop.is_while), None)
        if counted is None:
            return f"in the pass where {values}"
        if not values:
            return f"in pass {counted.total}"
        return f"in pass {counted.total} of the `while` loop, where {values}"

    def _passes(self, complete) -> list:
        """The passes shown, each a list of items, with ``None`` where
        passes are left out; a ``while`` loop that ended without an error
        gives the number of passes on its last line"""
        if self.is_while and complete and self.kept:
            count = f"\\text{{after {self.total} pass{'' if self.total == 1 else 'es'}}}"
            items = self.kept[-1][1]
            rows = [k for k, (kind, _, _) in enumerate(items) if kind == "row"]
            if rows:
                kind, content, step = items[rows[-1]]
                items[rows[-1]] = (kind, f"{content} \\qquad {count}", step)
            else:
                text = f"after {self.total} pass{'' if self.total == 1 else 'es'}"
                items.append(("block", text, {"text": text}))
        passes, previous = [], -1
        for number, items in self.kept:
            if number != previous + 1:
                passes.append(None)  # passes left out before this one
            passes.append(items)
            previous = number
        if previous < self.total - 1:
            passes.append(None)  # passes ran after the last one shown (an error)
        return passes

    def items(self, complete=True) -> list:
        """A merged loop's passes as items of the current pass of the loop
        around it: their lines, a :math:`\\vdots` where passes are left
        out, and a ``gap`` after each pass if a pass has several lines"""
        passes = self._passes(complete)
        grouped = any(sum(kind == "row" for kind, _, _ in items) > 1 for items in passes if items)
        out = []
        for items in passes:
            if items is None:
                out.append(("row", "\\vdots &", None))
                continue
            out += items
            if grouped and items:
                out.append(("gap", None, None))
        return out

    def blocks(self, complete=True) -> list:
        """``[(markdown, step)]``: the loop's display, or nothing if no
        pass showed anything

        :param complete: whether the loop ended without an error; a
            ``while`` loop's last line then gives the number of passes
        """
        if not any(line is not None for line in self.header.values()) and not any(
            items for _, items in self.kept
        ):
            return []
        # each loop's values after the first line of its equations; the
        # first line overall has the outer loop's
        header, placed = [], set()
        for index in sorted(self.header):
            if self.header[index] is None:
                continue  # a #= line that's hidden, or shows no symbolic form
            line, chain = self.header[index]
            ranges = [self.ranges[i] for i in chain if i not in placed and i in self.ranges]
            placed.update(chain)
            header.append((line, ",\\quad ".join(ranges)))
        return loop_blocks(header, self._passes(complete))


class _Hooks:
    """The calls a statement rewritten by
    :func:`~kilojoule._showcalc.flow.instrument` makes as it runs

    A branch's "Since" line waits until the branch shows something, so a
    branch that shows nothing (``pass``) leaves no line behind.
    """

    def __init__(self, calculations, sites, passes, while_passes):
        self.calculations = calculations
        self.sites = sites
        self.passes_shown = passes
        self.while_passes_shown = while_passes
        self.shown = _Shown()
        self.pending = []  # [(branch, text)] for "Since" lines not yet shown
        self.loops = []  # the loops whose passes are running, innermost last
        self.interrupted = None  # the note naming the pass an error ended a loop in

    def _renderer(self):
        calc = self.calculations
        return Renderer(Evaluator(calc.namespace), calc.input_lines)

    def _loop_of(self, site):
        """The running loop `site` is directly in (or in an ``if`` in),
        or ``None``"""
        if self.loops and site.loop == self.loops[-1].index:
            return self.loops[-1]
        return None

    def _emit(self, site, markdown, step):
        """Output that isn't part of a loop's passes, after the "Since"
        lines of the branches `site` is in"""
        for branch, text in self.pending:
            if branch in site.branches:
                self.shown.markdown.append(text)
                self.shown.steps.append({"text": text})
        self.pending = []
        self.shown.markdown.append(markdown)
        if step:
            self.shown.steps.append(step)

    def since(self, index, holds):
        site = self.sites[index]
        loop = self._loop_of(site)
        if loop is not None and not loop.rendering:
            return
        renderer = self._renderer()
        test = site.node.test
        if loop is not None:
            test = with_index_values(test, set(loop.all_names), renderer.evaluator)
        text = since_text(renderer, test, holds)
        pending = loop.pending if loop is not None else self.pending
        # a branch this one isn't inside has ended
        pending[:] = [(b, t) for b, t in pending if b in site.branches]
        pending.append(((index, holds), text))

    def statement(self, index):
        site = self.sites[index]
        calc = self.calculations
        loop = self._loop_of(site)
        source_code = get_node_source(site.node, calc.input_lines)
        calculation = isinstance(site.node, (ast.Assign, ast.AugAssign))
        if loop is not None and not loop.rendering:
            first = site.header and calculation and index not in loop.root.header
            if loop.quiet or not first:
                calc._run_statement(site.node, source_code)
                return
        node = site.node
        if loop is not None:
            # subscripts show the index values of the loops whose passes
            # it's shown in: in an if in the loop, all of them, as the
            # pass's lines do; on the loop's first lines, those of the
            # loops around a loop shown in a pass
            names = loop.outside_names if site.header else loop.all_names
            if names:
                node = with_index_values(node, set(names), self._renderer().evaluator)
        token = _loop_variables.set(frozenset(loop.all_names)) if loop is not None else None
        try:
            markdown, value = calc._format_statement(node, source_code)
        finally:
            if token is not None:
                _loop_variables.reset(token)
        step = None
        if isinstance(value, FormatCalculation):
            step = {"latex": value.rubric_parts}
        elif isinstance(value, Equation) and markdown:
            step = {"math": " \\\\ ".join(value.rows())}
        elif isinstance(value, str) and markdown:
            step = {"text": value}
        if loop is None:
            if isinstance(value, FormatCalculation):
                self.shown.assigned.append(site.node)
            if markdown.strip():
                self._emit(site, markdown, step)
        elif site.header and isinstance(value, FormatCalculation):
            parts = value.rubric_parts
            loop.root.header.setdefault(index, (noted(f"{parts['lhs']} &= {parts['mid']}{parts['symbolic']}",
                                                      value.no_steps), loop.chain))
            if loop.rendering:
                renderer = self._renderer()
                target = with_index_values(value.input_node.targets[0], set(loop.all_names), renderer.evaluator)
                lhs = renderer.target(target).symbolic
                row = pass_row(lhs, parts["symbolic"], parts["numeric"], parts["result"], calc.progression)
                loop.add("row", row, None, site)
        elif markdown.strip():
            loop.add("block", markdown, step, site)
        if isinstance(value, FormatCalculation) and value.error:
            raise value.error

    def equation(self, index):
        """A ``#=`` line in a body

        Outside a loop, and in an ``if`` in one, it's shown in its place,
        as at the top level (in a loop with the pass's index values in its
        subscripts). Directly in a loop's body its symbolic form goes on
        the loop's first lines once, as an assignment's equation does, and
        with ``n`` (``#[show=sn]``) each pass shown has a line with the
        values substituted.
        """
        site = self.sites[index]
        calc = self.calculations
        loop = self._loop_of(site)
        if loop is not None and loop.quiet:
            return
        first = loop is not None and site.header and index not in loop.root.header
        if loop is not None and not loop.rendering and not first:
            return
        row = site.node.lineno
        line = calc._body_equations[row].line
        options = calc._display_options.get(_markers.EquationRef(row))
        if loop is not None and options is not None and options.label:
            # shown more than once: not numbered
            if first:
                calc._warn_label(row + 1)
            options = replace(options, label=None)
        if loop is not None and options is not None and options.note is not None:
            if first:
                calc._warn_note(row + 1)
            options = replace(options, note=None)
        transform = None
        if loop is not None:
            names = set(loop.outside_names if site.header else loop.all_names)
            if names:
                transform = lambda node, evaluator: with_index_values(node, names, evaluator)  # noqa: E731
        factors = _factors_option(options)
        equation = calc._apply_options(
            Equation._of_line(line.sides, calc.namespace, transform, factors), options, row + 1
        )
        self.shown.equations.setdefault(row, equation)
        if equation.hide:
            if first:
                loop.root.header[index] = None
            return
        if loop is None or not site.header:
            markdown = calc._noted(equation.markdown(), options)
            step = {"math": " \\\\ ".join(equation.rows())}
            if loop is None:
                self._emit(site, markdown, step)
            else:
                loop.add("block", markdown, step, site)
            return
        stages = equation.stages
        if first:
            general = equation._plain_rows("s")[0] if "s" in stages else None
            if general is not None and equation.emph:
                general = _equations.emphasized_row(general)
            if general is not None and equation.box:
                general = _equations.boxed_row(general)
            if general is not None:
                general = _equations.decorate([general], equation.tex)[0]
            loop.root.header[index] = None if general is None else (general, loop.chain)
        if loop.rendering and "n" in stages:
            names = set(loop.all_names)
            values = Equation._of_line(
                line.sides, calc.namespace, lambda node, evaluator: with_index_values(node, names, evaluator), factors
            )
            (substituted,) = values.rows("n")
            if equation.emph and "s" not in stages:
                substituted = _equations.emphasized_row(substituted)
            if equation.box and "s" not in stages:
                substituted = _equations.boxed_row(substituted)
            if "s" not in stages:
                # no first-lines form: each pass's line is the equation's
                substituted = _equations.decorate([substituted], equation.tex)[0]
            if "&=" not in substituted:
                substituted = f"{substituted} &"
            loop.add("row", substituted, None, site)

    def _start(self, index, iterable):
        """A loop shown from now on, with the passes and `hide` its own
        line's markers give it (one in a body), or the statement's"""
        site = self.sites[index]
        is_while = isinstance(site.node, ast.While)
        limit = self.while_passes_shown if is_while else self.passes_shown
        hidden = False
        if index > 0:
            # a loop inside the statement: its own markers
            options = self.calculations._display_options.get(_markers.LoopRef(site.node.lineno))
            if options is not None:
                limit = options.passes or limit
                hidden = options.hide
        parent = self.loops[-1] if self.loops and site.loop == self.loops[-1].index else None
        loop = _Loop(index, site, iterable, limit, self._renderer(), parent, hidden)
        self.loops.append(loop)
        return loop

    def passes(self, index, iterable):
        """The loop's iterable, marking the start of each pass"""
        loop = self._start(index, iterable)
        for number, item in enumerate(iterable):
            loop.start(number)
            yield item
        # all passes ran: show them now, before the loop's else runs
        self._finish(loop)

    def test(self, index, value):
        """A ``while`` loop's condition, `value`, marking the start of
        each pass while it holds"""
        loop = self.loops[-1] if self.loops else None
        if loop is None or loop.index != index:
            loop = self._start(index, None)
        if value:
            loop.start(loop.total)
        else:
            # the passes are over: show them now, before the loop's else runs
            self._finish(loop)
        return value

    def end(self, index):
        """After the loop, however it ended"""
        loop = self.loops[-1] if self.loops else None
        if loop is not None and loop.index == index:
            # a break or an error ended it
            error = sys.exception() is not None
            if error and self.interrupted is None:
                # the innermost loop names the pass
                self.interrupted = loop.describe(self.calculations.namespace)
            self._finish(loop, complete=not error)

    def _finish(self, loop, complete=True):
        self.loops.pop()
        if loop.quiet:
            return
        parent = loop.parent
        if loop.merged:
            items = loop.items(complete)
            if items and parent.rendering:
                parent.extend(items, loop.site)
            return
        for markdown, step in loop.blocks(complete):
            if parent is None:
                self._emit(loop.site, markdown, step)
            elif parent.rendering:
                parent.add("block", markdown, step, loop.site)
