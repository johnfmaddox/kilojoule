"""``#=`` lines: equations a ``%%showcalc`` cell shows and never runs
(roadmap feature 2)

A governing equation, a rearrangement or an intermediate form is written
as Python after ``#=``, with any expression on either side of each ``=``::

    #= Qdot - Wdot = mdot*(h[2] - h[1] + (Vel[2]**2 - Vel[1]**2)/2)
    #= eta_th = Wdot_net/Qdot_in = 1 - Qdot_out/Qdot_in   #[show=sn]

The marker grammar (:func:`kilojoule.rubric._markers.split_equation`)
splits the text at its top-level ``=`` signs; each side is rendered by
the same :class:`~.render.Renderer` as a calculation. By default an
equation shows its symbolic form only (``display.equation_show``); with
``n`` (``#[show=sn]``) a line below has the known values substituted and
everything else left as a symbol, highlighted as an unknown.

Python never runs a ``#=`` line, and showing one runs nothing that could
change anything: a value is read only from an expression whose calls only
calculate (:func:`~.unknowns.only_calculates`), a name nothing defines is
a symbol, and the cell's unknowns aren't touched.
"""

import ast
import builtins
import logging
import numbers

from . import unknowns
from .evaluate import Evaluator, Outcome
from .render import Renderer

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

    def __init__(self, namespace: dict, nodes):
        super().__init__(namespace)
        indexed = frozenset().union(*(unknowns._indexed_only(node) for node in nodes))
        self._symbols = _Symbols(namespace, indexed)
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


def _is_value(value) -> bool:
    """Whether `value` is a number or a quantity a ``#=`` line shows in
    place of its symbol (not a table, a module or an unknown)"""
    if unknowns.is_unknown(value) or isinstance(value, bool):
        return False
    return isinstance(value, numbers.Number) or hasattr(value, "magnitude")


def parse_sides(sides) -> tuple:
    """``(nodes, lines)``: each side's expression, and the source they
    are parsed from (each side on lines of its own), for the renderer's
    source text"""
    nodes, lines = [], []
    for side in sides:
        tree = ast.parse(side, mode="eval")
        ast.increment_lineno(tree, len(lines))
        nodes.append(tree.body)
        lines += side.split("\n")
    return nodes, lines


def stages_shown(show=None) -> str:
    """The stages a ``#=`` line shows: `show` (a marker's ``show=``
    letters) if given, else ``display.equation_show``, without the ``r``
    an equation hasn't got"""
    from .. import display

    letters = show or display.equation_stages
    return "".join(c for c in letters if c in LETTERS) or "s"


def render(sides, namespace) -> tuple:
    """Render an equation's sides

    :param sides: each side's code
    :returns: ``(symbolic, numeric, known)``: the sides' symbolic forms
        (unknowns not highlighted: they're an equation's general
        symbols), their substituted forms (unknowns highlighted), and
        whether any value was substituted
    """
    nodes, lines = parse_sides(sides)
    evaluator = EquationEvaluator(namespace, nodes)
    renderer = Renderer(evaluator, lines, style_unknowns=False)
    rendered = [renderer.render(node) for node in nodes]
    return [r.symbolic for r in rendered], [r.numeric for r in rendered], evaluator.known


def rows(symbolic, numeric, known, stages) -> list:
    """The rows an equation shows, each its sides with ``&=`` after the
    first: the symbolic form for ``s``, and the substituted form for
    ``n`` unless it's the same (with ``s`` too, nothing substituted)"""
    forms = []
    if "s" in stages:
        forms.append(symbolic)
    if "n" in stages and (known or not forms):
        squeezed = " = ".join(numeric).replace(" ", "")
        if not forms or squeezed != " = ".join(symbolic).replace(" ", ""):
            forms.append(numeric)
    return [f"{sides[0]} &= " + " = ".join(sides[1:]) if len(sides) > 1 else sides[0] for sides in forms]


def block(rows_shown, box=False) -> str:
    """The LaTeX block for an equation's rows; `box` boxes the last
    (``\\Aboxed``, across its alignment point)"""
    from .. import display

    shown = list(rows_shown)
    if box:
        last = shown[-1]
        shown[-1] = f"\\Aboxed{{ {last} }}" if "&=" in last else f"\\boxed{{ {last} }}"
    environment = display.math_latex_environment
    body = " \\\\\n  ".join(shown)
    return f"{display.math_delim_begin}\\begin{{{environment}}}\n  {body}\n\\end{{{environment}}}{display.math_delim_end}\n"
