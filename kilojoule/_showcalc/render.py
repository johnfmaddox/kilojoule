"""Render stage of ``%%kilojoule``: turn an expression's AST, with values
from the evaluate stage, into LaTeX.

Each expression gets a *symbolic* form (variable names as symbols) and a
*numeric* form (values substituted). The renderer never runs code itself:
it asks the :class:`~kilojoule._showcalc.evaluate.Evaluator` for the
values it shows. See :mod:`kilojoule._showcalc` for how the stages fit
together.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import copy
import logging
import math
import numbers
from dataclasses import dataclass, replace
from collections.abc import Iterator
from typing import TYPE_CHECKING

from .formulas import ARGUMENT, AS_TYPED, absolute_argument
from .parse import get_node_source
from ..units import is_absolute_temperature, is_temperature_difference, known_temperature
from . import calculus, indices, labels, nabla, unknowns
from .._tensors import _fields, _index, _matrix
from .. import _complex, styles

if TYPE_CHECKING:
    from .cancels import _Evaluator
    from .equations import EquationEvaluator
    from .evaluate import Evaluator, Outcome

logger = logging.getLogger(__name__)

# the nodes whose numeric form is one value, which can be shown in another unit
_LEAVES = (ast.Name, ast.Subscript, ast.Attribute)
# functions whose result doesn't depend on the unit a temperature is shown
# in, as a property lookup's doesn't
_SELECTIONS = frozenset({"min", "max"})
#: the parts of a complex number, ``np.real(W)`` or ``W.real``, by what's written around it
_COMPLEX_PARTS = {
    "real": ("\\operatorname{Re}\\left( ", " \\right)"), "imag": ("\\operatorname{Im}\\left( ", " \\right)"),
    "angle": ("\\arg\\left( ", " \\right)"),
    "conj": ("\\overline{ ", " }"), "conjugate": ("\\overline{ ", " }"),
}
_MATH_MODULES = frozenset({"np", "numpy", "math", "scipy", "sp", "sympy"})
#: functions written as mathematics writes them, not upright by name:
#: kiloJoule's Bessel functions (``I_0(x)`` is $I_0(x)$), the error
#: functions, the gamma function and the exponential integral
_SPECIAL_FUNCTIONS = {
    "I_0": "I_{0}", "I_1": "I_{1}", "I_2": "I_{2}", "K_0": "K_{0}", "K_1": "K_{1}",
    "J_0": "J_{0}", "J_1": "J_{1}", "Y_0": "Y_{0}", "Y_1": "Y_{1}",
    "erf": "\\operatorname{erf}", "erfc": "\\operatorname{erfc}", "erfinv": "\\operatorname{erf}^{-1}",
    "ierfc": "\\operatorname{ierfc}", "Gamma": "\\Gamma", "exp1": "E_{1}",
    "blackbody_fraction": "F_{0 \\rightarrow \\lambda}",
    # the exact series of transient conduction (kilojoule.formulas._transient)
    "plane_wall_theta": "\\theta^*_{\\mathrm{wall}}", "cylinder_theta": "\\theta^*_{\\mathrm{cyl}}",
    "sphere_theta": "\\theta^*_{\\mathrm{sph}}",
    "plane_wall_Q_ratio": "\\left(Q/Q_o\\right)_{\\mathrm{wall}}",
    "cylinder_Q_ratio": "\\left(Q/Q_o\\right)_{\\mathrm{cyl}}",
    "sphere_Q_ratio": "\\left(Q/Q_o\\right)_{\\mathrm{sph}}",
    "erfcx": "\\operatorname{erfcx}",
    # spreading resistance and the elliptic integrals (kilojoule.formulas._spreading)
    "rectangle_spreading": "\\psi_{\\mathrm{rect}}", "rectangle_spreading_at": "\\psi_{\\mathrm{rect}}",
    "disk_spreading": "\\psi_{\\mathrm{disk}}", "ellipk": "K", "ellipe": "E",
    # view factors between rectangles (kilojoule.formulas._view_factors)
    "parallel_rectangles": "F_{\\parallel}", "perpendicular_rectangles": "F_{\\perp}",
    "separate_spheres": "F_{\\mathrm{spheres}}", "tube_rows": "F_{\\mathrm{rows}}",
    # heat exchangers solved by a series or numerically (kilojoule.formulas._exchangers)
    "cross_flow_unmixed": "\\varepsilon_{\\times}",
    "one_pass_shell": "P_{\\mathrm{E}}", "divided_flow_shell": "P_{\\mathrm{J}}",
    "regenerator": "\\varepsilon_{\\mathrm{reg}}", "conducting_wall": "\\varepsilon_{\\lambda}",
    # the charts of a tube bank's pressure drop (kilojoule.formulas._tube_banks)
    "aligned_bank_friction": "f_{\\mathrm{aligned}}", "staggered_bank_friction": "f_{\\mathrm{staggered}}",
    "staggered_bank_correction": "\\chi_{\\mathrm{staggered}}",
}

#: the inverse functions, by the names math (``asin``) and numpy
#: (``arcsin``) have for them -> the function each is the inverse of
_INVERSE_FUNCTIONS = {prefix + name: name for name in ("sin", "cos", "tan", "sinh", "cosh", "tanh")
                      for prefix in ("a", "arc")}

# pint's methods that give a quantity in other units
_CONVERSIONS = frozenset({"to", "to_base_units", "to_reduced_units", "to_root_units", "to_compact"})


def _is_conversion(node: ast.AST) -> bool:
    """Whether `node` is a call such as ``x.to('kPa')`` or ``x.to_base_units()``"""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _CONVERSIONS
    )


def without_conversion(node: ast.AST) -> ast.AST:
    """The value a conversion is applied to: `x` for ``x.to('kPa')`` (and
    for ``x.to('K').to('degC')``), or `node` itself if it isn't one

    A conversion that ends the right side of an assignment is shown by the
    result, so the substituted form shows the value before it.
    """
    while _is_conversion(node):
        node = node.func.value
    return node


def as_assignment(node: ast.AugAssign) -> ast.Assign:
    """``x += y`` as the assignment it is shown as, ``x = x + y``

    The ``x`` on the right is a copy of the target, so it shows the value
    the target had before the statement ran, and the target the value
    after. Only the display changes: the statement still runs as written,
    which for a list or an array changes it in place. The new nodes take
    the statement's position, so they compile.
    """
    current = copy.deepcopy(node.target)
    for child in ast.walk(current):
        if isinstance(getattr(child, "ctx", None), ast.Store):
            child.ctx = ast.Load()
    value = ast.copy_location(ast.BinOp(left=current, op=node.op, right=node.value), node)
    return ast.copy_location(ast.Assign(targets=[node.target], value=value), node)


# functions that add or multiply a sequence's terms, and the operator shown
_REDUCTIONS = {"sum": "\\sum", "fsum": "\\sum", "prod": "\\prod"}
# modules whose reductions take the sequence as an argument: np.sum(x)
_REDUCTION_MODULES = frozenset({"math", "np", "numpy"})


def _reduction(node: ast.AST) -> tuple | None:
    """``(operator, sequence)`` if `node` adds or multiplies a sequence's
    terms: ``sum(x)``, ``math.fsum(x)``, ``math.prod(x)``, ``np.sum(x)``,
    ``x.sum()``. ``None`` for anything else, including a call with more
    arguments (``sum(x, start)``, ``np.sum(x, axis=0)``)."""
    if not isinstance(node, ast.Call) or node.keywords:
        return None
    match node.func:
        case ast.Name(id=name) if name in _REDUCTIONS and len(node.args) == 1:
            return _REDUCTIONS[name], node.args[0]
        case ast.Attribute(value=ast.Name(id=module), attr=name) if (
            name in _REDUCTIONS and module in _REDUCTION_MODULES and len(node.args) == 1
        ):
            return _REDUCTIONS[name], node.args[0]
        case ast.Attribute(value=sequence, attr=name) if name in _REDUCTIONS and not node.args:
            return _REDUCTIONS[name], sequence
    return None


def _is_sum(node: ast.AST) -> bool:
    """Whether `node` is shown as terms added together, so it needs
    parentheses as a factor; ``(a + b).to('cm')`` is, since the conversion
    isn't shown"""
    match without_conversion(node):
        case ast.BinOp(op=ast.Add() | ast.Sub()):
            return True
        case ast.Call():
            reduction = _reduction(without_conversion(node))
            return reduction is not None and reduction[0] == "\\sum"
    return False


def _code_latex(source: str) -> str:
    """Code as upright LaTeX text, for what is shown as written"""
    for char in "\\{}_%#&$":
        source = source.replace(char, "\\" + char if char != "\\" else "\\backslash ")
    return "\\mathtt{" + source.replace(" ", "\\ ") + "}"


# comparison operators: `==` gets a question mark, since a plain `=` would
# read as one more step of the equation
_COMPARISONS = {
    ast.Lt: "<",
    ast.LtE: "\\le",
    ast.Gt: ">",
    ast.GtE: "\\ge",
    ast.Eq: "\\overset{?}{=}",
    ast.NotEq: "\\ne",
    ast.In: "\\in",
    ast.NotIn: "\\notin",
    ast.Is: "\\ \\mathrm{is}\\ ",
    ast.IsNot: "\\ \\mathrm{is\\ not}\\ ",
}

# operators on bits (or on numpy arrays of booleans: `(T > a) & (T < b)`)
_BIT_OPERATORS = {
    ast.BitAnd: "\\mathbin{\\&}",
    ast.BitOr: "\\mathbin{|}",
    ast.BitXor: "\\oplus",
    ast.LShift: "\\ll",
    ast.RShift: "\\gg",
}

_BOOL_OPERATORS = {ast.And: "\\ \\mathrm{and}\\ ", ast.Or: "\\ \\mathrm{or}\\ "}


def _is_operation(node: ast.AST) -> bool:
    """Whether `node` is a binary operation other than a power (which is
    shown as a superscript, so never needs parentheses)"""
    node = without_conversion(node)
    return isinstance(node, ast.BinOp) and not isinstance(node.op, ast.Pow)


def _parenthesized(rendered: "Rendered") -> "Rendered":
    return Rendered(f"\\left( {rendered.symbolic} \\right)", f"\\left( {rendered.numeric} \\right)")


def _unsigned(latex: str) -> str:
    """`latex` in parentheses if it starts with a sign, for an operand
    after another operator or under an exponent: a · (−b), not a · −b;
    (−a)², not −a²"""
    if latex.lstrip().startswith(("-", "+")):
        return f"\\left( {latex} \\right)"
    return latex


def is_plus_minus(node: ast.AST) -> bool:
    """Whether `node` is pint's ``x.plus_minus(u)`` with an uncertainty"""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "plus_minus"
        and _plus_minus_arguments(node) is not None
    )


def _plus_minus_arguments(node: ast.Call) -> tuple | None:
    """``(error, relative)`` for ``x.plus_minus(error, relative=...)``, as
    pint takes them (positional or keyword; `relative` is ``None`` if not
    given), or ``None`` if the call has no `error` or other arguments"""
    arguments = dict(zip(("error", "relative"), node.args))
    for kw in node.keywords:
        if kw.arg not in ("error", "relative") or kw.arg in arguments:
            return None
        arguments[kw.arg] = kw.value
    if len(node.args) > 2 or "error" not in arguments:
        return None
    return arguments["error"], arguments.get("relative")


def _shown_as_value(node: ast.AST, namespace=None) -> bool:
    """Whether :meth:`Renderer.render` shows `node`'s numeric form as its
    value (a name, ``T[2]``, ``obj.x``, ``Quantity(...)`` by any name),
    not as an expression with values substituted"""
    match node:
        case ast.Name() | ast.Subscript() | ast.Attribute() | ast.Constant():
            return True
        case ast.Call() if unknowns.is_quantity_call(node, namespace):
            return True
        case ast.Call() if _is_conversion(node):
            return _shown_as_value(node.func.value, namespace)
        case _:
            return False


@dataclass(frozen=True, slots=True)
class Rendered:
    """An expression's two LaTeX forms"""

    symbolic: str
    numeric: str


def _renders_binop(node: ast.AST) -> bool:
    """Whether rendering `node` makes the equation multi-line: it reaches
    a binary operation or a conditional expression, following the same
    children :meth:`Renderer.render` does. It doesn't look inside syntax
    shown as written (lambdas, f-strings, set and dict comprehensions,
    ...)."""
    match node:
        case ast.BinOp() | ast.IfExp():
            return True
        case ast.Subscript():
            return _renders_binop(node.value) or _renders_binop(node.slice)
        case ast.UnaryOp():
            return _renders_binop(node.operand)
        case ast.Call(func=ast.Attribute(attr="net"), args=[_, _, *_], keywords=[]):
            return True  # q.net(1, 2, 3) is shown as a sum
        case ast.Call():
            parts = [*node.args, *(kw.value for kw in node.keywords)]
            if isinstance(node.func, ast.Attribute):
                parts.append(node.func)
            return any(_renders_binop(part) for part in parts)
        case ast.Attribute():
            return _renders_binop(node.value)
        case ast.List() | ast.Tuple() | ast.Set():
            return any(_renders_binop(e) for e in node.elts)
        case ast.Dict():
            return any(_renders_binop(part) for part in [*node.keys, *node.values] if part is not None)
        case ast.Compare():
            return any(_renders_binop(part) for part in [node.left, *node.comparators])
        case ast.BoolOp():
            return any(_renders_binop(value) for value in node.values)
        case ast.Slice():
            return any(_renders_binop(part) for part in (node.lower, node.upper, node.step) if part is not None)
        case ast.ListComp() | ast.GeneratorExp():
            parts = [node.elt]
            for generator in node.generators:
                parts += [generator.target, generator.iter]
            return any(_renders_binop(part) for part in parts)
        case _:
            return False


#: the variables of the loops a statement is shown in: like a
#: comprehension's, they're never in the ``known`` role
loop_variables = contextvars.ContextVar("loop_variables", default=frozenset())


class Renderer:
    """Renders the expressions of one statement

    :param evaluator: gives the values of expressions
    :param lines: the cell's source, split into lines, for the source text
        that is shown as written (unsupported syntax, function names)
    :param roles: highlight names and table entries in the symbolic form
        by their roles (:mod:`kilojoule.styles`): ``unknown`` (also in the
        substituted form, where unknowns always are) and ``known``
    :param forms: render display forms (:mod:`.forms`: ``cancel(x)``,
        ``d(T)/d(t)``, ``Sum(f, i)``, ...) and ``$…$`` atoms
        (:attr:`atoms`), as on a ``#=`` line
    """

    def __init__(self, evaluator: _Evaluator | EquationEvaluator | Evaluator, lines: list, roles: bool = True,
                 forms: bool = False) -> None:
        # the display settings (multiplication_symbol, upright_multichar_names,
        # ...) and naming helpers live in kilojoule.display and are read at
        # render time, so changing them there takes effect
        from .. import display

        self._display = display
        self.evaluator = evaluator
        self.lines = lines
        self.roles = roles
        self._not_known = 0  # rendering a target or an index: no known role
        #: whether the values rendered are the line's own, not ones substituted into it: a right side
        #: that is one value (L = Quantity(2.50, "m"), T_2 = T_1) or a list of them is shown with its
        #: uncertainty where only results are
        self.as_result = False
        self._partial = False  # a derivative of a function of more than one variable: ∂
        # names a comprehension or a loop around the statement binds: not known
        self._bound = frozenset(loop_variables.get())
        self.iscomplex = False  # set once any binary operation is rendered
        # the leaves whose numeric form shows an absolute temperature in K
        # (degR), and whether anything else does
        self._absolute_leaves = set()
        self._absolute_other = False
        #: whether a vector on the left of a matrix made the value a row
        self.row = False
        #: the conversion factors to show (:mod:`.conversions`), or None
        self.plan = None
        self.forms = forms
        #: while the ∇ operators are written out (:mod:`.nabla`), the terms
        #: that need no brackets
        self.written_out = []
        #: a ``$…$`` atom's LaTeX by the name it's parsed as
        self.atoms = {}
        # the variables of the display forms being rendered (a sum's index,
        # an integral's variable): shown as written in the substituted form
        self._form_bound = frozenset()

    @contextlib.contextmanager
    def binding(self, names: set[str]) -> Iterator[None]:
        """Render with `names` bound by a display form (:mod:`.forms`):
        never in the ``known`` role, and shown as written in the
        substituted form"""
        names = frozenset(names)
        saved = self._bound, self._form_bound
        self._bound, self._form_bound = self._bound | names, self._form_bound | names
        try:
            yield
        finally:
            self._bound, self._form_bound = saved

    @contextlib.contextmanager
    def canceled(self, term: ast.expr) -> Iterator[None]:
        """Render `term`, a canceled one: a calculated line doesn't read
        its names, so one that isn't defined is a symbol rather than an
        unknown, and it may have display forms (``cancel(d(E)/d(t))``)
        whose names the notebook doesn't use"""
        if self.forms or getattr(self.evaluator, "lenient", None) is None:
            yield
            return
        from . import forms
        from .evaluate import Evaluator

        namespace = self.evaluator.namespace
        used = {(forms.form_name(node) or "").split(".")[0] for node in ast.walk(term)}
        saved = self.evaluator, self.forms
        self.evaluator, self.forms = Evaluator(namespace), not any(name in namespace for name in used)
        try:
            yield
        finally:
            self.evaluator, self.forms = saved

    def _mentions_bound(self, node) -> bool:
        """Whether `node` reads a variable a display form binds"""
        return bool(self._form_bound) and any(
            isinstance(name, ast.Name) and name.id in self._form_bound for name in ast.walk(node)
        )

    @property
    def shows_absolute(self) -> bool:
        """Whether a numeric form rendered so far shows an absolute
        temperature in K (degR): the result is then shown in K too, before
        its display unit"""
        return bool(self._absolute_leaves) or self._absolute_other

    # -------------------------------------------------------------- source text

    def source(self, node: ast.AST) -> str:
        """The node's source text as written"""
        return get_node_source(node, self.lines)

    def _function_code(self, call: ast.Call) -> str:
        """The function a call calls, as code: ``f``, ``water.h``,
        ``adder(1)``, ``functions[0]``"""
        code = self.code(call.func)
        named = isinstance(call.func, (ast.Name, ast.Attribute, ast.Call, ast.Subscript))
        return code if named else f"({code})"

    def code(self, node: ast.AST) -> str:
        """The node as code text: the source as written, except that sums,
        differences, products, calls, attributes and lists are rebuilt from
        their parts"""
        match node:
            case ast.BinOp(left=left, op=ast.Add(), right=right):
                return f"{self.code(left)} + {self.code(right)}"
            case ast.BinOp(left=left, op=ast.Sub(), right=right):
                return f"{self.code(left)} - ({self.code(right)})"
            case ast.BinOp(left=left, op=ast.Mult(), right=right):
                return f"({self.code(left)})*({self.code(right)})"
            case ast.Call():
                if _is_conversion(node) or is_plus_minus(node):
                    return self.code(node.func.value)
                function = self._function_code(node)
                parts = [self.code(arg) for arg in node.args]
                parts += [f"**{self.code(kw.value)}" if kw.arg is None else f"{kw.arg} = {self.code(kw.value)}"
                          for kw in node.keywords]
                return f"{function}(" + ", ".join(parts) + ")"
            case ast.Attribute():
                return f"{self.code(node.value)}.{node.attr}"
            case ast.List():
                return "[" + ",".join(self.code(e) for e in node.elts) + "]"
            case _:
                return self.source(node)

    # ------------------------------------------------------------------ values

    def numeric_text(self, outcome: Outcome, code: str, node: ast.expr | None = None, shown: bool = False) -> str:
        """A value as LaTeX: an expression that refers to an undefined name
        shows as its code, any other error as ``??``

        An absolute temperature is shown as it is calculated with, in K
        (degR), unless `shown`: in its display unit (degC, degF), where
        that can't change what the step reads as (see :meth:`displayed`).

        :param node: the leaf being shown, if it is one
        """
        display = self._display
        if not outcome.ok:
            if isinstance(outcome.error, (NameError, SyntaxError)):
                return display.escape_multi_subscript_names(code)
            return "??"
        if unknowns.is_unknown(outcome.value):
            return unknowns.value_latex(outcome.value, display.significant_figures)
        if not shown and hasattr(node, ARGUMENT) and not hasattr(node, AS_TYPED):
            # a formula takes a temperature typed in °C as the absolute one: T_L/T_H is 298 K/773 K, not 25 °C/500 °C
            outcome = replace(outcome, value=absolute_argument(node, outcome.value))
        try:
            # a value substituted into the line, unless it's the line's own (its target, or a value
            # that is the whole right side): the show letters' nu puts a ± on it, and ru on the line's own
            with display.as_operand(not (self._not_known or self.as_result)):
                text = display.numeric_to_string(outcome.value, absolute=not shown)
        except (NameError, SyntaxError):
            return display.escape_multi_subscript_names(code)
        except Exception:
            return "??"
        if not shown and is_absolute_temperature(outcome.value):
            if node is None:
                self._absolute_other = True
            else:
                self._absolute_leaves.add(id(node))
        return text

    def displayed(self, node: ast.AST, rendered: "Rendered") -> "Rendered":
        """`rendered`, with a leaf that is a known absolute temperature
        shown in its display unit (30 °C rather than 303.15 K)

        Used where the unit can't change what the step reads as: a
        difference of two temperatures, a temperature plus or minus a
        difference, a comparison, a property lookup's argument, or the
        whole right side. A product or quotient shows K.
        """
        if not isinstance(node, _LEAVES):
            return rendered
        outcome = self.evaluator.outcome(node)
        if not (outcome.ok and known_temperature(outcome.value)):
            return rendered
        self._absolute_leaves.discard(id(node))
        return Rendered(rendered.symbolic, self.numeric_text(outcome, self.source(node), shown=True))

    def _value_of(self, node):
        outcome = self.evaluator.outcome(node)
        return outcome.value if outcome.ok else None

    def name_latex(self, code: str, outcome: Outcome) -> str:
        """A variable as a symbol: the value's own ``.latex`` if it has one
        (constants such as ``gravity``), else built from the name"""
        if outcome.ok:
            try:
                if hasattr(outcome.value, "latex"):
                    return outcome.value.latex
            except Exception:
                pass
        return self._display.name_to_latex(code)

    # ------------------------------------------------------------------ render

    def render(
        self,
        node: ast.AST,
        *,
        nested_attr: bool = False,
        in_fn_call: bool = False,
    ) -> Rendered:
        """Render an expression

        :param nested_attr: the node is the object of an attribute
        :param in_fn_call: the node is the function of a call
        """
        match node:
            case ast.Constant(value=bool() | None):
                text = f"\\mathrm{{{node.value}}}"
                result = Rendered(text, text)
            case ast.Constant(value=complex()):
                text = _complex.latex(node.value, "{:.15g}".format) if node.value else f"0{_complex.imaginary_unit()}"
                result = Rendered(text, text)
            case ast.Constant():
                text = f"{node.value}"
                result = Rendered(text, text)
            case ast.Name():
                result = self._render_name(node)
            case ast.Subscript():
                result = self._render_subscript(node)
            case ast.BinOp():
                result = self._render_binop(node)
            case ast.UnaryOp():
                result = self._render_unaryop(node)
            case ast.Compare():
                result = _parenthesized(self._render_compare(node))
            case ast.BoolOp():
                result = _parenthesized(self._render_boolop(node))
            case ast.IfExp():
                result = self._render_ifexp(node)
            case ast.Call():
                result = self._render_call(node)
            case ast.Attribute():
                result = self._render_attribute(node, nested_attr, in_fn_call)
            case ast.List():
                result = self._render_list(node)
            case ast.Tuple() | ast.Set():
                result = self._render_items(node)
            case ast.Dict():
                result = self._render_dict(node)
            case ast.Slice():
                result = self._render_slice(node)
            case ast.ListComp():
                result = self._render_listcomp(node)
            case _:
                # shown as written (lambdas, f-strings, set and dict
                # comprehensions, ...), with its value
                code = self.source(node)
                result = Rendered(_code_latex(code), self.numeric_text(self.evaluator.outcome(node), code))
        if self.plan is not None:
            result = self.with_factor(node, result)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "render %s %s -> symbolic %r, numeric %r",
                type(node).__name__,
                ast.unparse(node),
                result.symbolic,
                result.numeric,
            )
        return result

    def with_factor(self, node: ast.AST, rendered: Rendered, factor: str | None = None) -> Rendered:
        """`rendered`, with the conversion factor the plan gives `node`
        (or `factor`, LaTeX) after its substituted form, which is in
        parentheses if it is a sum"""
        if factor is None:
            factor = self.plan.factor_latex(node, self._display.significant_figures)
        if factor is None:
            return rendered
        numeric = rendered.numeric.strip()
        if _is_sum(node) or isinstance(node, ast.IfExp):
            numeric = f"\\left( {numeric} \\right)"
        return Rendered(rendered.symbolic, f"{numeric} {self._display.multiplication_symbol.strip()} {factor}")

    def target(self, node: ast.AST) -> Rendered:
        """Render an assignment's target: as :meth:`render`, but never in
        the ``known`` role, since the line is what gives it its value"""
        self._not_known += 1
        try:
            return self.render(node)
        finally:
            self._not_known -= 1

    def _render_name(self, node):
        if self.forms:
            if node.id in self.atoms:
                return Rendered(self.atoms[node.id], self.atoms[node.id])
            if node.id == "oo" and "oo" not in self.evaluator.namespace:
                return Rendered("\\infty", "\\infty")  # sympy's name
        code = self.source(node)
        outcome = self.evaluator.outcome(node)
        symbolic = self.name_latex(code, outcome)
        if outcome.ok:
            symbolic = self._display.matrix_symbol(symbolic, outcome.value)
        if self.roles and outcome.ok and unknowns.is_unknown(outcome.value):
            symbolic = unknowns.style(symbolic, outcome.value)
        elif node.id not in self._bound and self._is_known(outcome):
            symbolic = styles.apply(unknowns.known_role(self.evaluator.namespace, outcome.value), symbolic)
        if node.id in self._form_bound:
            return Rendered(symbolic, symbolic)
        if outcome.ok and calculus.is_variable(outcome.value):
            return Rendered(symbolic, symbolic)  # t, the independent variable
        if outcome.ok and isinstance(outcome.value, calculus.SolvedFunction):
            # T, a function of t: T(t) with the values
            variable = ", ".join(self._display.name_to_latex(str(s)) for s in outcome.value.symbols)
            return Rendered(symbolic, f"{symbolic}\\left( {variable} \\right)")
        return Rendered(symbolic, self.numeric_text(outcome, code, node))

    def _is_known(self, outcome) -> bool:
        """Whether a name or table entry whose value is `outcome` is in
        the ``known`` role: a number, an array or a quantity, but not as
        a target (:meth:`target`) or in a subscript's index (``T[i]``'s
        ``i`` is part of the symbol)"""
        if not self.roles or self._not_known or not outcome.ok:
            return False
        value = outcome.value
        if isinstance(value, bool) or unknowns.contains_unknown(value):
            return False
        return isinstance(value, numbers.Number | _matrix.MixedArray) or hasattr(value, "dtype") or (
            hasattr(value, "magnitude") and hasattr(value, "units"))

    def _render_subscript(self, node):
        """``T[2]``: the base with the index as a subscript; ``A[i, j]``
        has the indices separated by commas"""
        display = self._display
        if indices.is_indexed(node, self.evaluator.namespace):
            return self._render_indexed(node)
        if isinstance(node.value, ast.Name) and isinstance(
                self.evaluator.namespace.get(node.value.id), _fields.Coordinates):
            outcome = self.evaluator.outcome(node)
            if outcome.ok and calculus.is_variable(outcome.value):
                text = self._display.name_to_latex(str(unknowns._magnitude(outcome.value)))  # X[0] is x
                return Rendered(text, text)
        if self.forms and not isinstance(node.value, (ast.Name, ast.Subscript, ast.Attribute)):
            return self._render_held(node)
        entry = self.process_entry(node)
        if entry is not None:
            return self._render_process_entry(node, *entry)
        if (summed := self._render_species_sum(node)) is not None:
            return summed
        whole = self.evaluator.outcome(node.value)
        vector = isinstance(node.value, ast.Name) and whole.ok and _matrix.is_array(whole.value)
        # an element's symbol is plain, d_0, in any style of vectors, and
        # its role is shown on all of it
        roles, self.roles = self.roles, self.roles and not vector
        try:
            with _matrix.elementwise():
                base = self.render(node.value)
        finally:
            self.roles = roles
        found = indices.parts(node)
        # v['B', 'A'], B as seen from A: a point may have a substance's name, 'C' or 'He'
        seen_from = len(found) == 2 and getattr(self._value_of(node.value), "relative", False)
        species = None if seen_from else self._species(node.value, found)
        self._not_known += 1
        try:
            if len(found) == 2 and self._process_column(node.value) is not None:
                # q[2, 3]: process 2 -> 3
                subscript = display.process_subscript(*(self._index_latex(index) for index in found))
            elif species is not None:
                # y[2, 'CO2']: a state's species, species first, y_{CO2,2}
                subscript = f"{species},{self._index_latex(found[0])}"
                if isinstance(node.value, ast.Name) and node.value.id.endswith("_i") \
                        and len(node.value.id) > 2:
                    # p_i[2, 'CO2'], a partial pressure: p_{CO2,2}
                    symbol = display.name_to_latex(node.value.id[:-2])
                    base = Rendered(symbol, symbol)
            elif seen_from:
                # v_{B/A}
                subscript = "/".join(self._index_latex(index) for index in found)
            elif display.index_start and _matrix.is_array(self._value_of(node.value)):
                # A[0, 1] shown as A_{1,2}
                subscript = ",".join(
                    self._display.element_subscript((index.value,))
                    if isinstance(index, ast.Constant) and isinstance(index.value, int) else self._index_latex(index)
                    for index in found)
            else:
                subscript = ",".join(self._index_latex(index) for index in found)
        finally:
            self._not_known -= 1
        symbolic = f"{{{display.subscript_base(base.symbolic)}}}_{{ {subscript} }}"
        outcome = self.evaluator.outcome(node)
        if outcome.ok and not _matrix.is_array(whole.value):
            symbolic = display.matrix_symbol(symbolic, outcome.value)  # v['B'], a vector kept at a point
        if self.roles and (
            (outcome.ok and unknowns.is_unknown(outcome.value))
            or isinstance(self.evaluator.outcome(node.value).value, unknowns.Family)
        ):
            # a table entry that's an unknown, or an element of an
            # undefined name (cp[3], cp[i])
            symbolic = unknowns.styled(symbolic, outcome.value if outcome.ok else None)
        elif self._is_known(outcome) and not any(
            isinstance(name, ast.Name) and name.id in self._bound for name in ast.walk(node)
        ):
            # y[i] in sum(y[i] for i in ...) has no one value
            symbolic = styles.apply(
                unknowns.known_role(self.evaluator.namespace, whole.value if vector else outcome.value), symbolic)
        if self._mentions_bound(node):
            return Rendered(symbolic, symbolic)  # mdot[i] in Sum(mdot[i]*h[i], i)
        numeric = self.numeric_text(outcome, self.source(node), node)
        return Rendered(symbolic, numeric)

    def _render_indexed(self, node):
        """``sigma[i, j]``, in index notation: σ_ij, and its array with
        the indices as a subscript"""
        display = self._display
        namespace = self.evaluator.namespace
        whole = self.evaluator.outcome(node.value)
        fixed = isinstance(whole.value, _index.Kronecker | _index.LeviCivita)
        roles, self.roles = self.roles, False
        try:
            with _matrix.elementwise():
                base = whole.value.symbol if fixed else self.render(node.value).symbolic
        finally:
            self.roles = roles
        texts, key = [], []
        for part in indices.parts(node):
            value = self.evaluator.outcome(part).value
            index = type(value) is _index.Index
            key.append(slice(None) if index else value)
            texts.append(display.name_to_latex(value.name) if index else display.element_subscript((value,)))
        symbolic = f"{{{display.subscript_base(base)}}}_{{ {indices.subscript(texts)} }}"
        if fixed:
            return Rendered(symbolic, symbolic)
        plain = symbolic
        undefined = not whole.ok or isinstance(whole.value, unknowns.Family)
        if self.roles and (undefined or unknowns.is_unknown(whole.value)):
            symbolic = unknowns.styled(symbolic, None if undefined else whole.value)
        elif self._is_known(whole):
            symbolic = styles.apply(unknowns.known_role(namespace, whole.value), symbolic)
        array = whole.value[tuple(key)] if whole.ok and _matrix.is_array(whole.value) and any(
            k != slice(None) for k in key) else whole.value
        if not whole.ok or not 0 < len(_matrix.shape(array)) < 3:
            return Rendered(symbolic, symbolic if not whole.ok else plain)
        left = [text for text, k in zip(texts, key) if k == slice(None)]
        with _matrix.laid_out("columns"):
            return Rendered(symbolic, display.array_latex(array, indices.subscript(left)))

    def _render_species_sum(self, node):
        """``H_in['burner']`` of a reacting process: Σ N_i h̄_i over its
        inlets' species, term by term with their values; else
        ``None``"""
        from ..organization import FlowColumn, species_label, species_terms

        column = self.evaluator.outcome(node.value).value
        if not (isinstance(column, FlowColumn) and column.flow.side in ("in", "out")
                and column.flow.basis == "amount" and column.table is not None):
            return None
        index = self.evaluator.outcome(node.slice)
        if not index.ok or column.table.reaction(index.value) is None:
            return None
        table = column.table
        streams = table.streams(index.value)
        states = table.states_table
        display = self._display
        symbol = {"h": "h_molar", "u": "u_molar", "s": "s_molar", "g": "g_molar"}[column.flow.source]
        symbolic, numeric = [], []
        for state in streams[0 if column.flow.side == "in" else 1]:
            terms = species_terms(states, state, column.flow.source)
            if terms is None:
                return None
            for sub, amount, molar in terms:
                index_code = f"[{state!r}, {species_label(sub)!r}]"
                n_latex = display.to_latex("N" + index_code, namespace={})
                value_latex = display.to_latex(symbol + index_code, namespace={})
                symbolic.append(f"{n_latex} {display.multiplication_symbol} {value_latex}")
                n_text = self._substituted(amount)
                value_text = self._substituted(molar)
                if value_text.lstrip().startswith("-"):
                    value_text = f"\\left( {value_text} \\right)"
                numeric.append(f"{n_text} {display.multiplication_symbol} {value_text}")
        self.iscomplex = True
        if len(symbolic) == 1:
            return Rendered(symbolic[0], numeric[0])
        # a sum, in parentheses, so H_out - H_in subtracts all of it
        return Rendered(f"\\left( {' + '.join(symbolic)} \\right)",
                        f"\\left( {' + '.join(numeric)} \\right)")

    def _render_held(self, node):
        """``(expr)[T]`` on a ``#=`` line: `expr` in parentheses, with the
        index as a subscript, as a property held constant is written,
        (∂s/∂p)_T"""
        inner = self.render(node.value)
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        self._not_known += 1
        try:
            subscript = ",".join(self._index_latex(index) for index in indices)
        finally:
            self._not_known -= 1
        return Rendered(
            f"{{\\left( {inner.symbolic} \\right)}}_{{ {subscript} }}",
            f"{{\\left( {inner.numeric} \\right)}}_{{ {subscript} }}",
        )

    def _species(self, value_node, indices):
        """The species LaTeX if ``value[state, 'CO2']`` names a state's
        species (a two-part index whose second part is a substance, of
        anything but a process column), else ``None``"""
        if len(indices) != 2 or not (isinstance(indices[1], ast.Constant)
                                     and isinstance(indices[1].value, str)):
            return None
        if self._process_column(value_node) is not None:
            return None
        from ..organization import as_species, species_latex

        species = as_species(indices[1].value)
        return None if species is None else species_latex(species)

    def _index_latex(self, node) -> str:
        """One index of a subscript: each word of it that is more than one
        character (``T['exit']``) in a group of its own, and upright if
        `upright_multichar_names` is set; a slice as rendered"""
        display = self._display
        index = self.render(node)
        if isinstance(node, ast.Slice):
            return index.symbolic
        parts = []
        for part in index.symbolic.split():
            if "\\" not in part and len(part) > 1:
                if display.upright_multichar_names:
                    part = display.adjust_italics(part, in_subscript=True)
                parts.append(f"{{{part}}}")
            else:
                parts.append(part)
        return "\\,".join(parts)

    def _render_binop(self, node):
        if isinstance(node.op, ast.Div) and not self._partial and self._is_partial(node):
            # kj.d(T)/kj.d(t), T a function of t and x: ∂T/∂t
            self._partial = True
            try:
                return self._render_binop(node)
            finally:
                self._partial = False
        self.iscomplex = True
        if self.forms and isinstance(node.op, ast.Div):
            from . import forms

            if forms.is_operator_derivative(node):
                return forms.operator_derivative(self, node)
        if (
            isinstance(node.op, ast.Div)
            and isinstance(node.left, ast.BinOp)
            and isinstance(node.left.op, ast.Mult)
            and self.code_form(node.left.right) in ("d", "partial")
            and self._is_code_denominator(node.right)
        ):
            # m*c_p*kj.d(T)/kj.d(t), which Python reads as (m*c_p*dT)/dt:
            # shown as m c_p dT/dt
            factor = self.render(node.left.left)
            fraction = self.render(ast.BinOp(node.left.right, ast.Div(), node.right))
            times = self._display.multiplication_symbol
            if indices.touch(node.left.left, node.left.right.args[0], self.evaluator.namespace):
                times = "\\,"  # V_j ∂V_i/∂x_j
            if _is_sum(node.left.left):
                factor = Rendered(f"\\left( {factor.symbolic} \\right)", f"\\left( {factor.numeric} \\right)")
            return Rendered(f" {factor.symbolic} {times} {fraction.symbolic} ",
                            f" {factor.numeric} {times} {fraction.numeric} ")
        if isinstance(node.op, ast.MatMult):
            return self._render_matrix_product(node.left, node.right)
        left = self.render(node.left)
        right = self.render(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            left, right = self._temperatures_shown(node, left, right)
        ls, ln, rs, rn = left.symbolic, left.numeric, right.symbolic, right.numeric

        match node.op:
            case ast.Add():
                # a + (−b), not a + −b: in the code, or for a negative value
                rs, rn = self._unsigned(node.right, rs, rn)
                return Rendered(f"{ls} + {rs}", f"{ln} + {rn}")
            case ast.Sub():
                if _is_sum(node.right):
                    rs = f" \\left( {rs} \\right)"
                    rn = f"\\left( {rn} \\right)"
                rs, rn = self._unsigned(node.right, rs, rn)
                return Rendered(f" {ls} - {rs} ", f" {ln} - {rn} ")
            case ast.Mult():
                if _is_sum(node.left):
                    ls = f"\\left( {ls} \\right)"
                    ln = f"\\left( {ln} \\right)"
                if _is_sum(node.right):
                    rs = f"\\left( {rs} \\right)"
                    rn = f"\\left( {rn} \\right)"
                # a · (−b), not a · −b; a factor on the left needs none
                rs, rn = self._unsigned(node.right, rs, rn)
                times = self._display.multiplication_symbol
                if indices.touch(node.left, node.right, self.evaluator.namespace):
                    times = "\\,"  # σ_ij n_j
                if not self.written_out:
                    if nabla.starts(node.right, self.evaluator.namespace):
                        times = "\\,"  # k ∇T
                    if nabla.ends(node.left, self.evaluator.namespace):
                        ls, ln = f"\\left( {ls} \\right)", f"\\left( {ln} \\right)"
                if self.forms:
                    from . import forms

                    if forms.is_differential(node.left) or forms.is_differential(node.right):
                        times = "\\,"  # P dV, not P · dV
                    elif forms.is_operator_derivative(node.right):
                        times = "\\,"  # 1/r ∂/∂r(…), not 1/r · ∂/∂r(…)
                return Rendered(f" {ls} {times} {rs} ", f" {ln} {times} {rn} ")
            case ast.Div():
                return Rendered(f"\\frac{{ {ls} }}{{ {rs} }}", f"\\frac{{ {ln} }}{{ {rn} }}")
            case ast.Pow():
                # the base under a conversion: (a + b).to('cm')**2 is (a + b)²
                if isinstance(without_conversion(node.left), ast.BinOp):
                    ls = f"\\left({ls}\\right)"
                    ln = f"\\left({ln}\\right)"
                else:
                    if "\\ " in ln or "^" in ln:
                        ln = f"\\left({ln} \\right)"
                    if nabla.operator(node.left, self.evaluator.namespace) and not self.written_out:
                        ls, ln = f"\\left( {ls} \\right)", f"\\left( {ln} \\right)"
                    # (−a)², not −a²: a negative base, written or as a value
                    ls, ln = self._unsigned(node.left, ls, ln)
                if isinstance(node.right, ast.BinOp) and not isinstance(node.right.op, ast.Div):
                    rs = f"\\left({rs}\\right)"
                    rn = f"\\left({rn}\\right)"
                return Rendered(f"{{{ls}}}^{{{rs}}}", f"{{{ln}}}^{{{rn}}}")
            case ast.FloorDiv():
                return Rendered(
                    f"\\left\\lfloor \\frac{{ {ls} }}{{ {rs} }} \\right\\rfloor",
                    f"\\left\\lfloor \\frac{{ {ln} }}{{ {rn} }} \\right\\rfloor",
                )
            case ast.Mod():
                # an operand that is a sum or any binary operation but a
                # power is in parentheses: `a*b % c` would read as
                # a*(b % c) without them
                if _is_sum(node.left) or _is_operation(node.left):
                    ls, ln = f"\\left( {ls} \\right)", f"\\left( {ln} \\right)"
                if _is_sum(node.right) or _is_operation(node.right):
                    rs, rn = f"\\left( {rs} \\right)", f"\\left( {rn} \\right)"
                if rn.strip().startswith("-"):
                    rn = f"\\left( {rn} \\right)"
                return Rendered(f" {ls} \\bmod {rs} ", f" {ln} \\bmod {rn} ")
            case op if type(op) in _BIT_OPERATORS:
                # these bind less tightly than arithmetic, so an arithmetic
                # operand is in parentheses (as a comparison already is)
                if _is_operation(node.left):
                    ls, ln = f"\\left( {ls} \\right)", f"\\left( {ln} \\right)"
                if _is_operation(node.right):
                    rs, rn = f"\\left( {rs} \\right)", f"\\left( {rn} \\right)"
                operator = _BIT_OPERATORS[type(op)]
                return Rendered(f" {ls} {operator} {rs} ", f" {ln} {operator} {rn} ")
            case _:
                # every operator Python has is above; one added later is
                # shown as written
                logger.warning(
                    "%%kilojoule can't show the %s operator yet: %s",
                    type(node.op).__name__,
                    ast.unparse(node),
                )
                code = _code_latex(self.source(node))
                return Rendered(code, code)

    def _render_matrix_product(self, left, right, operator=None):
        """``K @ d``: the factors side by side, with a vector on the left
        of a matrix transposed; ``a @ b`` of two vectors is their dot
        product. An operand that is an operation but a power, or another
        product, is in parentheses.

        :param operator: ``"\\\\times"``, for a cross product
        """
        a, b = (_matrix.shape(self._value_of(node)) for node in (left, right))
        chain = any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult) for node in (left, right))
        if operator is None and len(a) == 1 and len(b) == 1 and not chain:
            operator = "\\cdot"
        transposed = operator is None and len(a) == 1 and len(b) == 2

        def factor(node):
            shown = self.render(node)
            # 2 K d needs none for 2 K
            product = operator is None and isinstance(node, ast.BinOp) and (
                isinstance(node.op, ast.MatMult) or (isinstance(node.op, ast.Mult) and node is left))
            if (_is_sum(node) or _is_operation(node)) and not product:
                return _parenthesized(shown)
            if node is left and not self.written_out and nabla.ends(node, self.evaluator.namespace):
                return _parenthesized(shown)
            if shown.numeric.strip().startswith("-"):
                return Rendered(shown.symbolic, f"\\left( {shown.numeric} \\right)")
            return shown

        with _matrix.laid_out("row") if transposed else contextlib.nullcontext():
            first = factor(left)
        if transposed and self._written_out(left):
            first = Rendered(first.numeric, first.numeric)  # its values, in a row
        elif transposed:
            first = Rendered(f"{{{first.symbolic}}}^{{\\mathsf{{T}}}}", first.numeric)
        if (transposed or self.row) and not isinstance(right, ast.BinOp):
            self.row = len(b) == 2  # a row times a matrix is a row
        second = factor(right)
        operator = operator or "\\,"
        return Rendered(f" {first.symbolic} {operator} {second.symbolic} ",
                        f" {first.numeric} {operator} {second.numeric} ")

    def _written_out(self, node) -> bool:
        """Whether `node` is a vector or a matrix written out as numbers,
        ``kj.vector([1, 2], "mm")``"""
        return (isinstance(node, ast.Call)
                and _matrix.function_name(node, self.evaluator.namespace) in ("vector", "matrix", "tensor")
                and all(isinstance(n, ast.Constant | ast.List | ast.Tuple | ast.UnaryOp | ast.USub | ast.Load)
                        for a in node.args for n in ast.walk(a)))

    def _render_elements(self, node) -> Rendered:
        """``kj.vector([R_1, 0, 5*kN])``: its elements as written, then its
        value"""
        value = self.numeric_text(self.evaluator.outcome(node), self.code(node))
        rows = node.args[0] if node.args else None
        if self._written_out(node) or node.keywords or not isinstance(rows, ast.List | ast.Tuple):
            return Rendered(value, value)
        lists = ast.List | ast.Tuple
        name = _matrix.function_name(node, self.evaluator.namespace)
        if name == "tensor" and rows.elts and isinstance(rows.elts[0], lists):
            if any(isinstance(e, lists) for row in rows.elts if isinstance(row, lists) for e in row.elts):
                return Rendered(value, value)  # 3 or more dimensions
            name = "matrix"
        if name == "matrix":
            if not all(isinstance(row, ast.List | ast.Tuple) for row in rows.elts):
                return Rendered(value, value)
            text = " \\\\ ".join(" & ".join(self.render(e).symbolic for e in row.elts) for row in rows.elts)
        else:
            text = " \\\\ ".join(self.render(e).symbolic for e in rows.elts)
        units = ""
        if len(node.args) == 2:
            units = getattr(self.evaluator.outcome(node).value, "units", None)
            units = f"\\ {units:~L}" if units is not None and f"{units:~L}" else ""
        if name == "vector" and self._in_unit_vectors(node, rows):
            return Rendered(f"{self._component_sum(rows)}{units}", value)
        return Rendered(f"\\begin{{pmatrix}}{text}\\end{{pmatrix}}{units}", value)

    def _in_unit_vectors(self, node, rows) -> bool:
        """Whether ``kj.vector([...])`` is written as a sum along the unit
        vectors, as its value is (``display.vector_form``)"""
        from .. import display

        if display.vector_form != "ijk" or len(rows.elts) not in (2, 3) or _matrix.with_matrices.get():
            return False
        outcome = self.evaluator.outcome(node)
        return outcome.ok and not isinstance(outcome.value, _matrix.MixedArray)

    def _component_sum(self, rows) -> str:
        """The elements of a vector as written, each with its unit vector;
        a 0 written as such is left out"""
        from .. import display

        terms = []
        for element in rows.elts:
            if isinstance(element, ast.Constant) and not isinstance(element.value, bool) and element.value == 0:
                terms.append(None)
                continue
            negative = isinstance(element, ast.UnaryOp) and isinstance(element.op, ast.USub)
            shown = element.operand if negative else element
            grouped = isinstance(shown, ast.BinOp) and isinstance(shown.op, ast.Add | ast.Sub)
            terms.append((self.render(shown).symbolic.strip(), negative, grouped))
        return display.unit_vector_sum(terms)

    def _render_matrix_call(self, node):
        """A call of a matrix function (``np.linalg.inv(K)``,
        ``kj.dot(a, b)``) as it's written by hand, or ``None`` for any
        other call, or one with other arguments"""
        name = _matrix.function_name(node, self.evaluator.namespace)
        if name in nabla.OPERATORS and node.args:
            return nabla.render(self, node, name)
        if name == "coordinates":
            outcome = self.evaluator.outcome(node)
            text = nabla.value_latex(outcome.value) if outcome.ok else ast.unparse(node)
            return Rendered(text, text)
        if name == "tensor" and node.args and indices.uses(node.args[0], self.evaluator.namespace):
            return self.render(node.args[0])  # kj.tensor(sigma[i, j]*n[j], i)
        if name in ("vector", "matrix", "tensor"):
            return self._render_elements(node)
        if name is None or node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            return None
        if len(node.args) != (2 if name in ("solve", "dot", "cross") else 1):
            return None
        if name in ("dot", "cross"):
            return self._render_matrix_product(*node.args, operator="\\times" if name == "cross" else None)
        first = self.render(node.args[0])
        if name in ("det", "norm"):
            opening, closing = ("|", "|") if name == "det" else ("\\lVert", "\\rVert")
            return Rendered(*(f"\\left{opening} {text} \\right{closing}" for text in (first.symbolic, first.numeric)))
        if _is_operation(node.args[0]) or _is_sum(node.args[0]):
            first = _parenthesized(first)
        elif "\\ " in first.numeric:
            first = Rendered(first.symbolic, f"\\left( {first.numeric} \\right)")
        if name == "transpose":
            return Rendered(f"{{{first.symbolic}}}^{{\\mathsf{{T}}}}",
                            self.numeric_text(self.evaluator.outcome(node), self.code(node)))
        inverse = Rendered(*(f"{{{text}}}^{{-1}}" for text in (first.symbolic, first.numeric)))
        if name == "inv":
            return inverse
        self.iscomplex = True
        second = self.render(node.args[1])
        if _is_operation(node.args[1]) or _is_sum(node.args[1]):
            second = _parenthesized(second)
        return Rendered(f"{inverse.symbolic} \\, {second.symbolic}", f"{inverse.numeric} \\, {second.numeric}")

    def _unsigned(self, node, symbolic, numeric):
        """An operand's symbolic and numeric forms, each in parentheses if
        it starts with a sign (:func:`_unsigned`); a ``$…$`` atom is shown
        as written"""
        if isinstance(node, ast.Name) and node.id in self.atoms:
            return symbolic, numeric
        return _unsigned(symbolic), _unsigned(numeric)

    def _temperatures_shown(self, node, left, right):
        """The operands of a sum or difference, with temperatures in their
        display unit where that reads right: both of a difference of two
        temperatures (80 °C − 30 °C = 50 Δ°C), and the temperature of a
        temperature plus or minus a difference (30 °C + 10 Δ°C)"""
        a, b = self._value_of(node.left), self._value_of(node.right)
        if isinstance(node.op, ast.Sub) and known_temperature(a) and known_temperature(b):
            return self.displayed(node.left, left), self.displayed(node.right, right)
        if known_temperature(a) and is_temperature_difference(b):
            return self.displayed(node.left, left), right
        if isinstance(node.op, ast.Add) and is_temperature_difference(a) and known_temperature(b):
            return left, self.displayed(node.right, right)
        return left, right

    def _render_unaryop(self, node):
        operand = self.render(node.operand)
        if isinstance(node.op, (ast.USub, ast.UAdd)):
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            symbolic = operand.symbolic
            # -(a + b), not -a + b; and -(-a), not --a
            if _is_sum(node.operand) or isinstance(node.operand, ast.UnaryOp):
                symbolic = f"\\left( {symbolic} \\right)"
            numeric = operand.numeric
            # a value could be negative itself, so it's in parentheses: a
            # number written in the code (-1) can't be
            if not isinstance(node.operand, ast.Constant):
                numeric = f"\\left( {numeric} \\right)"
            return Rendered(f"{sign}{symbolic}", f"{sign}{numeric}")
        # `not` and `~` (bitwise, or logical on a numpy array of booleans)
        if _is_operation(node.operand):
            operand = _parenthesized(operand)
        sign = "\\mathrm{not}\\ " if isinstance(node.op, ast.Not) else "\\sim "
        return Rendered(sign + operand.symbolic, sign + operand.numeric)

    def _render_compare(self, node):
        """``a < b``, ``a <= b < c``, ``x == y``, ``s in names``, ...
        without the parentheses :meth:`render` puts around it"""
        operands = [node.left, *node.comparators]
        # temperatures compare the same in any unit
        temperatures = all(known_temperature(self._value_of(o)) for o in operands)
        first = self.render(node.left)
        if temperatures:
            first = self.displayed(node.left, first)
        symbolic, numeric = first.symbolic, first.numeric
        for op, comparator in zip(node.ops, node.comparators):
            operator = _COMPARISONS[type(op)]
            value = self.render(comparator)
            if temperatures:
                value = self.displayed(comparator, value)
            symbolic += f" {operator} {value.symbolic}"
            numeric += f" {operator} {value.numeric}"
        return Rendered(symbolic, numeric)

    def _render_boolop(self, node):
        """``a and b``, ``a or b or c`` without the parentheses
        :meth:`render` puts around it (a comparison or another ``and`` or
        ``or`` among the operands has its own)"""
        operator = _BOOL_OPERATORS[type(node.op)]
        values = [self.render(value) for value in node.values]
        return Rendered(
            operator.join(v.symbolic for v in values), operator.join(v.numeric for v in values)
        )

    def _render_condition(self, node):
        """The test of a conditional expression: a comparison, ``and`` or
        ``or`` without parentheses"""
        match node:
            case ast.Compare():
                return self._render_compare(node)
            case ast.BoolOp():
                return self._render_boolop(node)
        return self.render(node)

    def _render_ifexp(self, node):
        """``a if test else b`` as cases, each value with its condition;
        an ``else`` that is itself a conditional (``a if s else b if t
        else c``) adds its cases

        Every value is evaluated for the substituted form, also the ones
        the condition doesn't choose: one that can't be is shown as ``??``
        (or its code, for a name that isn't defined).
        """
        self.iscomplex = True  # a block of cases is too tall to follow on one line
        rows = []
        while isinstance(node, ast.IfExp):
            rows.append((self.render(node.body), self._render_condition(node.test)))
            node = node.orelse
        rows.append((self.render(node), None))

        def cases(form):
            lines = []
            for value, condition in rows:
                when = f"\\mathrm{{if}}\\ {getattr(condition, form)}" if condition else "\\mathrm{otherwise}"
                lines.append(f"{getattr(value, form)} & {when}")
            return "\\begin{cases} " + " \\\\ ".join(lines) + " \\end{cases}"

        return Rendered(cases("symbolic"), cases("numeric"))

    def _render_items(self, node):
        """A tuple, ``(a, b)``, or a set, ``{a, b}``: every element (a
        list, which can hold many values, is shortened)"""
        items = [self._render_item(e) for e in node.elts]
        if isinstance(node, ast.Set):
            opening, closing = "\\left\\{ ", " \\right\\}"
        else:
            opening, closing = "\\left( ", (", " if len(items) == 1 else " ") + "\\right)"
        return Rendered(
            opening + ", ".join(i.symbolic for i in items) + closing,
            opening + ", ".join(i.numeric.strip() for i in items) + closing,
        )

    def _render_dict(self, node):
        """``{k: v, ...}``: each key with its value; a key that is a
        string is shown as written, in quotes, so it can't be mistaken for
        a variable"""
        symbolic, numeric = [], []
        for key, value in zip(node.keys, node.values):
            if key is None:
                # {**other}: shown as written
                text = _code_latex("**" + self.source(value))
                symbolic.append(text)
                numeric.append(text)
                continue
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                text = _code_latex(self.source(key))
                key = Rendered(text, text)
            else:
                key = self.render(key)
            value = self.render(value)
            symbolic.append(f"{key.symbolic}: {value.symbolic}")
            numeric.append(f"{key.numeric.strip()}: {value.numeric.strip()}")
        return Rendered(
            "\\left\\{ " + ", ".join(symbolic) + " \\right\\}",
            "\\left\\{ " + ", ".join(numeric) + " \\right\\}",
        )

    def _render_slice(self, node):
        """``1:n`` (in ``T[1:n]``), with its parts rendered; a part left
        out is left out"""
        parts = [
            self.render(part) if part is not None else Rendered("", "")
            for part in (node.lower, node.upper)
        ]
        if node.step is not None:
            parts.append(self.render(node.step))
        # `{:}` so the colon isn't spaced as a relation
        return Rendered("{:}".join(p.symbolic for p in parts), "{:}".join(p.numeric for p in parts))

    def process_entry(self, node: ast.expr) -> tuple[ast.Constant, ast.Constant, str] | None:
        """For ``processes[2, 3, 'path']``, an entry of the processes table
        named by its process and column: the index nodes of the process's
        two states and the column's name; else ``None``"""
        from ..organization import ProcessTable

        if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Tuple):
            return None
        indices = node.slice.elts
        if not (len(indices) == 3 and isinstance(indices[2], ast.Constant) and isinstance(indices[2].value, str)):
            return None
        outcome = self.evaluator.outcome(node.value)
        if not (outcome.ok and isinstance(outcome.value, ProcessTable)):
            return None
        return indices[0], indices[1], indices[2].value

    def _render_process_entry(self, node, first, last, column):
        """``processes[2, 3, 'path']`` as the column's symbol with the
        process as its subscript, path_{2→3}, as ``q[2, 3]`` is q_{2→3}"""
        display = self._display
        self._not_known += 1
        try:
            subscript = display.process_subscript(self._index_latex(first), self._index_latex(last))
        finally:
            self._not_known -= 1
        symbolic = f"{{{display.subscript_base(display.name_to_latex(column))}}}_{{ {subscript} }}"
        outcome = self.evaluator.outcome(node)
        if outcome.ok and isinstance(outcome.value, str):
            return Rendered(symbolic, _text_latex(outcome.value))
        return Rendered(symbolic, self.numeric_text(outcome, self.source(node), node))

    def _process_column(self, node):
        """The process column `node` gives (``q``), or ``None``"""
        from ..organization import ProcessColumn

        outcome = self.evaluator.outcome(node)
        return outcome.value if outcome.ok and isinstance(outcome.value, ProcessColumn) else None

    def _render_net(self, node):
        """``q.net(1, 2, 3)``: the cycle's entries added,
        q_{1→2} + q_{2→3} + q_{3→1}, with their values, and 0 for a
        process the column has no entry for; or ``None`` if it isn't
        a process column's net sum of states that have values"""
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "net" and not node.keywords):
            return None
        column = self._process_column(node.func.value)
        if column is None:
            return None
        from ..organization import process_states

        states = []
        for arg in node.args:
            outcome = self.evaluator.outcome(arg)
            if not outcome.ok:
                return None
            states.append(outcome.value)
        try:
            ids = column.cycle(*states)
        except TypeError:
            return None
        self.iscomplex = True
        display = self._display
        base = display.subscript_base(self.render(node.func.value).symbolic)
        entries = unknowns.registry(self.evaluator.namespace).entries
        symbolic, numeric = [], []
        for pid in ids:
            symbol = f"{{{base}}}_{{ {display.process_subscript(*process_states(pid))} }}"
            if pid in column.dict:
                value = self._substituted(column.dict[pid])
                symbol = styles.apply("known", symbol)
            elif (entry := entries.get(unknowns.Cell(column, pid))) is not None:
                value = unknowns.value_latex(entry.value, display.significant_figures)
                symbol = unknowns.styled(symbol, entry.value)
            else:
                value = "0"
            if numeric and value.lstrip().startswith("-"):
                value = f"\\left( {value} \\right)"
            symbolic.append(symbol)
            numeric.append(value)
        return Rendered(" + ".join(symbolic), " + ".join(numeric))

    def _render_call(self, node):
        if self.forms:
            from . import forms

            if (name := forms.form_name(node)) is not None:
                return forms.render(self, node, name)
        if (part := self._render_complex_part(node)) is not None:
            return part
        if (name := self.code_form(node)) is not None:
            # kj.d(T), kj.at(f, x=a) on a code line, shown as on a #= line
            from . import forms

            return forms.render(self, node, name)
        if (matrix := self._render_matrix_call(node)) is not None:
            return matrix
        if (function := self._unknown_function_call(node)) is not None:
            return function
        if (net := self._render_net(node)) is not None:
            return net
        if _is_conversion(node):
            return self._render_conversion(node)
        if (reduction := _reduction(node)) is not None:
            return self._render_reduction(*reduction)
        if is_plus_minus(node):
            return self._render_plus_minus(node)
        called = None
        if isinstance(node.func, ast.Attribute):
            function_symbol = self.render(node.func, in_fn_call=True).symbolic
        elif isinstance(node.func, ast.Name):
            function_symbol = node.func.id
        else:
            # what another call gives, an element of a list, a lambda:
            # adder(1)(x), functions[0](x)
            called = self._called(node.func)
        name = self._function_code(node).split(".")[-1] if called is None else ""
        if called is not None:
            opening, closing = f"{called}\\left( ", " \\right)"
        elif name == "abs":
            opening, closing = " \\left| ", " \\right|"
        elif name == "sqrt":
            opening, closing = "\\sqrt{", "}"
        elif name in _SPECIAL_FUNCTIONS and isinstance(node.func, ast.Name):
            opening, closing = f"{_SPECIAL_FUNCTIONS[name]}\\left( ", " \\right)"
        elif name in _INVERSE_FUNCTIONS and self._is_mathematics(node.func):
            opening, closing = f"{self._inverse_function(name, function_symbol)}\\left( ", " \\right)"
        else:
            if not isinstance(node.func, ast.Attribute):
                # an attribute's symbol is already escaped
                function_symbol = function_symbol.replace("_", "\\_")
            opening, closing = f"\\mathrm{{ {function_symbol} }}\\left( ", " \\right)"

        # a property object's lookup: the property by name over the
        # object, then by its symbol with the values put in
        symbolic_opening = opening
        property_lookup = self._property_lookup(node)
        if property_lookup is not None:
            symbolic_opening, opening = property_lookup
            closing = " \\right)"

        # a property lookup (water.h(T=T[1], ...)) or min/max takes a
        # temperature in any unit, so it's shown in its display unit
        owner = self._function_code(node).split(".")[0]
        lookup = (isinstance(node.func, ast.Attribute) and owner not in _MATH_MODULES) or name in _SELECTIONS
        symbolic_parts, numeric_parts = [], []
        for arg in node.args:
            rendered = self.render(arg)
            if lookup:
                rendered = self.displayed(arg, rendered)
            symbolic_parts.append(rendered.symbolic)
            numeric_parts.append(rendered.numeric)
        for kw in node.keywords:
            if kw.arg is None:
                # f(**options): as written
                options = _code_latex(f"**{self.code(kw.value)}")
                symbolic_parts.append(options)
                numeric_parts.append(options)
                continue
            value = self.render(kw.value)
            if lookup:
                value = self.displayed(kw.value, value)
            keyword = f"\\mathrm{{ {kw.arg.replace('_', '\\_')} }}"
            if property_lookup is not None:
                keyword = self._keyword_symbol(kw.arg) or keyword
            symbolic_parts.append(f"{keyword} = {value.symbolic}")
            numeric_parts.append(f"{keyword} = {value.numeric}")
        symbolic = symbolic_opening + ", ".join(symbolic_parts) + closing
        numeric = opening + ", ".join(numeric_parts) + closing

        if unknowns.is_quantity_call(node, self.evaluator.namespace):
            symbolic = numeric = self.numeric_text(self.evaluator.outcome(node), self.code(node))
            if hasattr(node, ARGUMENT):  # typed in °C in a formula's call, and multiplied or divided there
                numeric = self.numeric_text(self.evaluator.outcome(node), self.code(node), node)
        return Rendered(symbolic, numeric)

    def _called(self, function: ast.expr) -> str:
        """A called function that isn't a name or an object's own, as
        LaTeX: what another call gives as that call, ``adder(1)``, and
        anything else as it's written, ``functions[0]``"""
        if isinstance(function, ast.Call):
            return self.render(function).symbolic
        code = self.code(function)
        return _code_latex(code if isinstance(function, ast.Subscript) else f"({code})")

    @staticmethod
    def _is_mathematics(function: ast.AST) -> bool:
        """Whether a call's function is by its name alone (``arcsin``) or
        from a module of mathematics (``np.arcsin``), not an object's own"""
        return isinstance(function, ast.Name) or (
            isinstance(function.value, ast.Name) and function.value.id in _MATH_MODULES)

    @staticmethod
    def _inverse_function(name: str, symbol: str) -> str:
        """An inverse function's name as the ``display.inverse_functions``
        setting has it: sin to the -1, or arcsin for ``asin`` too

        :param name: its name in the code, ``arcsin`` or ``asin``
        :param symbol: its name as shown, with the module it's from
        """
        from .. import display

        of = _INVERSE_FUNCTIONS[name]
        before, _, after = symbol.rpartition(name)
        if display.inverse_functions == "arc":
            return f"\\mathrm{{ {before}arc{of}{after} }}"
        return f"\\mathrm{{ {before}{of}{after} }}^{{-1}}"

    def _property_lookup(self, node) -> tuple | None:
        """For a property object's lookup, ``water.density(T=T[1], p=p[1])``,
        how the function is written in the symbolic form and in the
        substituted one, each up to its opening parenthesis; ``None`` for
        any other call

        Called by its full name, the property is named in words over the
        object first, then written as its symbol where the values go in:
        ``density_water(T = T_1, …) = ρ_water(T = 20 °C, …)``. Called by a
        short name or a shortcut it is its symbol in both. The symbol is
        the nomenclature's for the property (:mod:`kilojoule.nomenclature`).
        """
        if not isinstance(node.func, ast.Attribute):
            return None
        from .. import aliases

        owner = self._value_of(node.func.value)
        if not isinstance(owner, aliases.PropertyNames):
            return None
        written = node.func.attr
        try:
            full = aliases.canonical(written, owner.__dict__.get("_aliases") or {},
                                     aliases._has(type(owner)))
        except Exception:
            full = None
        if full is None:
            return None
        parts = self.code(node.func.value).split(".")
        if len(parts) > 1 and self._is_kilojoule(parts[0]):
            parts = parts[1:]
        under = "\\mathrm{" + ".".join(parts).replace("_", "\\_") + "}"
        symbol = self._display.name_to_latex(full)
        words = "\\mathrm{" + full.replace("_", "\\ ") + "}"

        def opening(function):
            return f"\\underset{{ {under} }}{{ {function} }}\\left( "

        return opening(words if written == full else symbol), opening(symbol)

    def _keyword_symbol(self, keyword) -> str | None:
        """A property lookup's keyword as its symbol: ``temperature=`` and
        ``T=`` are both T; ``None`` for a keyword that isn't a property"""
        from .. import aliases

        try:
            full = aliases.canonical(keyword)
        except Exception:
            full = None
        return None if full is None else self._display.name_to_latex(full)

    def code_form(self, node: ast.AST) -> str | None:
        """``"d"`` or ``"at"`` for a call of ``kj.d`` or ``kj.at`` (the
        kilojoule module under any name), which a code line shows as a
        ``#=`` line shows ``d`` and ``at``, or ``"cancel"`` for a canceled
        term (:mod:`.cancels`); else ``None``"""
        if getattr(self.evaluator, "cancels", False) and isinstance(node, ast.Call):
            from . import forms

            if forms.form_name(node) == "cancel":
                return "cancel"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "d":
            from . import calculus

            if self.evaluator.namespace.get("d") is calculus.d:  # in a notebook with no name for kiloJoule
                return "partial" if self._partial else "d"
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("d", "at", "Integral") and isinstance(node.func.value, ast.Name)):
            return None
        import kilojoule

        if self.evaluator.namespace.get(node.func.value.id) is not kilojoule:
            return None
        return "partial" if node.func.attr == "d" and self._partial else node.func.attr

    def _is_partial(self, node) -> bool:
        """Whether `node` is a derivative, ``kj.d(T)/kj.d(t)``, of a
        function of more than one variable"""
        if not self._is_code_denominator(node.right):
            return False
        from . import calculus

        if indices.uses(node.right, self.evaluator.namespace):
            return True  # ∂V_i/∂x_j
        for child in ast.walk(node.right):
            if isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
                system = self.evaluator.namespace.get(child.value.id)
                if isinstance(system, _fields.Coordinates) and len(system) > 1:
                    return True  # ∂V_0/∂x, X[0] being x
        for child in ast.walk(node.left):
            if self.code_form(child) == "d" and child.args:
                outcome = self.evaluator.outcome(child.args[0])
                if outcome.ok and calculus.count_variables(outcome.value) > 1:
                    return True
        return False

    def _is_code_denominator(self, node) -> bool:
        """Whether `node` is ``kj.d(t)`` or ``kj.d(t)**n``"""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            node = node.left
        return self.code_form(node) in ("d", "partial")

    def _unknown_function_call(self, node):
        """``T(t_0)`` or ``T(t=t_0)``, with ``T`` an unknown function
        (``Unknown(units, of=t)``, or made by a call form) or one the
        solver solved: its symbol, styled, and the point; ``T(0, x)`` for
        ``T(t=0)`` of a function of t and x, its variables in order;
        ``None`` for any other call"""
        if not isinstance(node.func, ast.Name) or not (node.args or node.keywords):
            return None
        if any(kw.arg is None for kw in node.keywords):
            return None
        from . import calculus

        outcome = self.evaluator.outcome(node.func)
        if not (outcome.ok and calculus.is_callable(outcome.value)):
            return None
        names = [str(unknowns._magnitude(v)) for v in calculus.function_variables(outcome.value)]
        if len(node.args) + len(node.keywords) > max(len(names), 1):
            return None
        if len(names) <= 1:
            points = [node.args[0] if node.args else node.keywords[0].value]
        else:
            given = dict(zip(names, node.args))
            given.update((kw.arg, kw.value) for kw in node.keywords)
            if not set(given) <= set(names):
                return None
            points = [given.get(n) for n in names]
        # a variable it isn't given a value of is its symbol
        rendered = [self.render(p) if p is not None else Rendered(*[self._display.name_to_latex(n)]*2)
                    for p, n in zip(points, names)]
        symbol = self._render_name(node.func).symbolic
        return Rendered(f"{symbol}\\left( {', '.join(r.symbolic for r in rendered)} \\right)",
                        f"{symbol}\\left( {', '.join(r.numeric for r in rendered)} \\right)")

    def _render_conversion(self, node):
        """``x.to(units)``: `x`'s symbol, and its value in the new units

        An expression (``(P*t).to('kJ')``) is shown with its values
        substituted as written, which is right in any units; the result
        shows the conversion.
        """
        receiver = node.func.value
        shown = self.render(receiver)
        if self.plan is not None and receiver in self.plan.factors:
            # the value before it, with a factor (5 MPa · (1000 kPa / 1 MPa))
            return shown
        if _shown_as_value(receiver, self.evaluator.namespace):
            return Rendered(shown.symbolic, self.numeric_text(self.evaluator.outcome(node), self.code(node)))
        return shown

    def _render_plus_minus(self, node):
        """pint's ``x.plus_minus(u)``: `x` plus or minus `u`, and the
        values as a measurement, ``(20.0 ± 2.5) mph``

        A relative uncertainty (``relative=True``) is a fraction of `x`: a
        number is shown as a percentage, ``x ± 2.5%``, and anything else as
        ``x (1 ± u)``. If `x` and `u` are both written as values
        (``Quantity(20.0, 'mph').plus_minus(2.5)``), the symbolic form is
        the measurement too. Where results are shown with their
        uncertainty, the values of a line that is only this are its
        result, which isn't repeated.
        """
        from ..display._latex import uncertainty_shown

        receiver = node.func.value
        error_node, relative_node = _plus_minus_arguments(node)
        as_result, self.as_result = self.as_result, False
        x = self.render(receiver)
        u = self.render(error_node)
        self.as_result = as_result
        relative = False
        if relative_node is not None:
            outcome = self.evaluator.outcome(relative_node)
            try:
                relative = outcome.ok and bool(outcome.value)
            except Exception:  # an array, ...
                pass

        def written(value, error):
            if not relative:
                return f"{value} \\pm {error}"
            if isinstance(error_node, ast.Constant) and isinstance(error_node.value, (int, float)):
                return f"{value} \\pm {self._percent(error_node.value)}"
            return f"{value} \\left( 1 \\pm {error} \\right)"

        symbolic = written(x.symbolic, u.symbolic)
        if as_result and not relative and "result" in uncertainty_shown() and self.evaluator.outcome(node).ok:
            numeric = self.numeric_text(self.evaluator.outcome(node), self.code(node), shown=True)
        else:
            # values pint can't take are substituted as written
            numeric = self._measurement(receiver, error_node, relative) or written(x.numeric, u.numeric)
        if x.symbolic == x.numeric and u.symbolic == u.numeric:
            symbolic = numeric
        return Rendered(symbolic, numeric)

    def _percent(self, fraction) -> str:
        return f"{self._display.numeric_to_string(100 * fraction).strip()}\\%"

    def _measurement(self, receiver, error_node, relative) -> str | None:
        """``(x ± u) units`` with the values of `receiver` and the
        uncertainty, as pint takes them (`u` in the units of `x`, or a
        fraction of `x` if `relative`), or ``None`` if either has no value
        or they aren't a quantity and a number or quantity"""
        x_outcome = self.evaluator.outcome(receiver)
        u_outcome = self.evaluator.outcome(error_node)
        if not (x_outcome.ok and u_outcome.ok):
            return None
        quantity, error = x_outcome.value, u_outcome.value
        number = self._display.numeric_to_string
        try:
            if relative:
                error_text = self._percent(error)
            else:
                if hasattr(error, "units"):
                    error = error.to(quantity.units).magnitude
                error_text = number(error).strip()
            text = f"\\left( {number(quantity.magnitude).strip()} \\pm {error_text} \\right)"
            units = f"{quantity.units:~L}"
        except Exception:
            return None
        return text + (f"\\ {units}" if units else "")

    def _render_complex_part(self, node) -> "Rendered | None":
        """``W.real``, ``np.imag(W)``, ``np.angle(W)`` or ``W.conjugate()``
        as Re(W), Im(W), arg(W) or W with a bar over it; ``None`` for
        anything else"""
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Name(id=module), attr=name), args=[of], keywords=[]) if (
                    module in _MATH_MODULES and name in _COMPLEX_PARTS):
                pass
            case ast.Attribute(value=of, attr="real" | "imag" as name) | ast.Call(
                    func=ast.Attribute(value=of, attr="conjugate" | "conj" as name), args=[], keywords=[]):
                value = self._value_of(of)
                if not (hasattr(value, "_magnitude") or isinstance(value, numbers.Number | calculus.SolvedFunction)):
                    return None
            case _:
                return None
        opening, closing = _COMPLEX_PARTS[name]
        rendered = self.render(of)
        return Rendered(f"{opening}{rendered.symbolic}{closing}", f"{opening}{rendered.numeric}{closing}")

    def _render_attribute(self, node, nested_attr, in_fn_call):
        if not nested_attr and not in_fn_call and (part := self._render_complex_part(node)) is not None:
            return part
        if node.attr == "T" and not nested_attr and not in_fn_call and _matrix.is_array(self._value_of(node.value)):
            # K.T, the transpose; kj.T and states.T are columns
            base = self.render(node.value)
            if _is_operation(node.value) or _is_sum(node.value):
                base = _parenthesized(base)
            return Rendered(f"{{{base.symbolic}}}^{{\\mathsf{{T}}}}",
                            self.numeric_text(self.evaluator.outcome(node), self.code(node), node))
        if node.attr == "inf" and self._value_of(node) == math.inf:
            return Rendered("\\infty", "\\infty")  # np.inf
        # the object's own display isn't shown, only its code
        if _renders_binop(node.value):
            self.iscomplex = True
        code = self.code(node)
        if nested_attr:
            return Rendered(code, code)
        *owner, attribute = code.split(".")
        if owner and self._is_kilojoule(owner[0]):
            owner = owner[1:]  # kj.constants.gravity as constants.gravity
        if owner:
            symbolic = f"\\underset{{ {'.'.join(owner)} }}{{ {attribute} }}".replace("_", "\\_")
        elif in_fn_call:  # kj.ureg(...): the function, as ureg(...) is
            symbolic = attribute.replace("_", "\\_")
        else:  # kj.T: the column, written as T is
            symbolic = self.name_latex(attribute, self.evaluator.outcome(node))
        if in_fn_call:
            return Rendered(symbolic, symbolic)
        return Rendered(symbolic, self.numeric_text(self.evaluator.outcome(node), code, node))

    def _is_kilojoule(self, name) -> bool:
        """Whether `name` is the kilojoule package in the namespace
        (``import kilojoule as kj``)"""
        import kilojoule

        return self.evaluator.namespace.get(name) is kilojoule

    def _render_item(self, node):
        """An element of a list, tuple or set literal: a string as its
        text, as an index and the list's value show it"""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            from ..display import string_item_latex

            text = string_item_latex(node.value)
            return Rendered(text, text)
        return self.render(node)

    def _render_list(self, node):
        """``[a, b]``, written as its value is, with the elements between
        the first and the last left out of a list of more than 3"""
        items = [self._render_item(e) for e in node.elts]
        if len(items) > 3:
            items = [items[0], Rendered("\\ldots", "\\ldots"), items[-1]]
        return Rendered(
            "\\left[ " + ", ".join(i.symbolic for i in items) + " \\right]",
            "\\left[ " + ", ".join(i.numeric.strip() for i in items) + " \\right]",
        )

    # -------------------------------------------------------------- sequences

    def _render_listcomp(self, node):
        """``[f(i) for i in x]``: the element with its index, and the values"""
        values, error = self._sequence_values(node)
        if error is not None:
            raise error
        indices = [self._index(generator) for generator in node.generators]
        lower = ",\\ ".join(
            f"{start},\\ldots,{end}" if end is not None else start for start, end in indices
        )
        texts = [self._value_text(value) for value in values]
        if len(texts) > 3:
            texts = [texts[0], "\\ldots", texts[-1]]
        return Rendered(
            f"{{\\left[ {self._element(node.elt, node.generators)} \\right]}}_{{{lower}}}",
            "\\left[ " + ", ".join(texts) + " \\right]",
        )

    def _render_reduction(self, operator, sequence):
        """``sum(x)``, ``math.prod(x)``, ``x.sum()``, ...: the operator
        applied to the sequence, and its terms' values joined by ``+`` or
        the multiplication symbol (the first, ``\\ldots`` and the last for
        more than three)

        A list written out (``sum([a, b, c])``) is shown as its terms:
        ``a + b + c``.
        """
        join = " + " if operator == "\\sum" else f" {self._display.multiplication_symbol.strip()} "
        if isinstance(sequence, (ast.List, ast.Tuple)):
            terms = []
            for element in sequence.elts:
                term = self.render(element)
                if operator == "\\prod" and _is_sum(element):
                    term = Rendered(f"\\left( {term.symbolic} \\right)", f"\\left( {term.numeric} \\right)")
                terms.append(term)
            if not terms:
                return Rendered("0" if operator == "\\sum" else "1", "0" if operator == "\\sum" else "1")
            numeric = [terms[0].numeric] + [_parenthesize_negative(t.numeric) for t in terms[1:]]
            return Rendered(join.join(t.symbolic for t in terms), join.join(numeric))
        if isinstance(sequence, (ast.ListComp, ast.GeneratorExp)):
            symbolic = ""
            for generator in sequence.generators:
                start, end = self._index(generator)
                symbolic += f"{operator}_{{{start}}}" + (f"^{{{end}}}" if end is not None else "")
            element = self._element(sequence.elt, sequence.generators)
            if _is_sum(sequence.elt):
                element = f"\\left( {element} \\right)"
            symbolic += f" {element}"
        else:
            symbolic = f"{operator} {self.render(sequence).symbolic}"
        return Rendered(symbolic, self._joined_values(sequence, operator, join))

    def _index(self, generator) -> tuple:
        """``(lower, upper)`` for a comprehension's ``for i in x``: see
        :meth:`_index_range`"""
        return self._index_range(generator.target, generator.iter, generator.ifs)

    def loop_range(self, target: ast.Name, iterable: ast.expr) -> str:
        """The values a ``for`` loop's variable takes, as a sum writes
        its index: ``i = 1, \\ldots, 11`` for ``range(1, 12)``, else
        ``i \\in \\mathrm{comps}``"""
        lower, upper = self._index_range(target, iterable)
        return lower if upper is None else f"{lower}, \\ldots, {upper}"

    def _index_range(self, target, iterable, conditions=()) -> tuple:
        """``(lower, upper)`` for ``for i in x``: ``("i \\in x", None)``; for
        ``range``, ``("i=1", "3")``. A condition (``if i != 'Ar'``) is
        added to `lower` as written."""
        if isinstance(target, ast.Name):
            name = self.target(target).symbolic
        else:
            name = _code_latex(self.source(target))
        upper = None
        match iterable:
            case ast.Call(func=ast.Name(id="range"), args=[*bounds], keywords=[]) if len(bounds) in (1, 2):
                first = self.render(bounds[0]).symbolic if len(bounds) == 2 else "0"
                lower = f"{name}={first}"
                upper = self._range_last(bounds[-1])
            case _:
                lower = f"{name} \\in {self.render(iterable).symbolic}"
        for condition in conditions:
            lower += f",\\ {_code_latex(self.source(condition))}"
        return lower, upper

    def _range_last(self, stop) -> str:
        """The last value of ``range(..., stop)``: one less than `stop`"""
        match stop:
            case ast.Constant(value=int(value)):
                return str(value - 1)
            case ast.BinOp(left=left, op=ast.Add(), right=ast.Constant(value=1)):
                return self.render(left).symbolic
            case ast.BinOp(left=left, op=ast.Add(), right=ast.Constant(value=int(value))):
                return f"{self.render(left).symbolic}+{value - 1}"
            case ast.BinOp(left=left, op=ast.Sub(), right=ast.Constant(value=int(value))):
                return f"{self.render(left).symbolic}-{value + 1}"
        return f"{self.render(stop).symbolic}-1"

    def _element(self, node, generators) -> str:
        """The symbol of a comprehension's element, which uses the loop
        variable, so it can't always be evaluated: shown as written if it
        can't be rendered. The names its `generators` bind are never in
        the ``known`` role, whatever the namespace holds under them."""
        bound = {
            name.id for generator in generators for name in ast.walk(generator.target)
            if isinstance(name, ast.Name)
        }
        saved, self._bound = self._bound, self._bound | bound
        try:
            return self.render(node).symbolic
        except Exception:
            return _code_latex(self.source(node))
        finally:
            self._bound = saved

    def _sequence_values(self, node) -> tuple:
        """``(values, error)``: the items of the sequence `node` gives, as a
        list, or the exception raised"""
        if isinstance(node, ast.GeneratorExp):
            # evaluated as a list, so its items can be read
            node = ast.fix_missing_locations(
                ast.copy_location(ast.ListComp(elt=node.elt, generators=node.generators), node)
            )
        outcome = self.evaluator.outcome(node)
        if not outcome.ok:
            return None, outcome.error
        try:
            return list(outcome.value), None
        except Exception as error:
            return None, error

    def _joined_values(self, sequence, operator, join) -> str:
        values, error = self._sequence_values(sequence)
        if error is not None:
            if isinstance(error, (NameError, SyntaxError)):
                return self._display.escape_multi_subscript_names(self.code(sequence))
            return "??"
        if not values:
            return "0" if operator == "\\sum" else "1"
        texts = [self._value_text(value) for value in values]
        texts = [texts[0]] + [_parenthesize_negative(text) for text in texts[1:]]
        if len(texts) > 3:
            texts = [texts[0], "\\ldots", texts[-1]]
        return join.join(text.strip() for text in texts)

    def _value_text(self, value) -> str:
        """An item of a sequence as LaTeX; a string is shown as upright
        text, not evaluated as code"""
        if isinstance(value, str):
            return _code_latex(value).replace("\\mathtt", "\\mathrm", 1)
        if is_absolute_temperature(value):
            self._absolute_other = True
        return self._substituted(value, absolute=True).strip()

    def _substituted(self, value, **options) -> str:
        """A value that isn't an expression of the line, such as a term of
        a sum, as :func:`kilojoule.display.numeric_to_string` writes one
        substituted into it, or as a result if the line is only values
        (`as_result`)"""
        with self._display.as_operand(not self.as_result):
            return self._display.numeric_to_string(value, **options)


def _parenthesize_negative(text: str) -> str:
    """A term after an operator, in parentheses if it's negative"""
    return f"\\left( {text.strip()} \\right)" if text.strip().startswith("-") else text


# a condition's comparisons in a "Since ..." line, where == is an equation
_SINCE_OPERATORS = {
    ast.Lt: "<",
    ast.LtE: "\\le",
    ast.Gt: ">",
    ast.GtE: "\\ge",
    ast.Eq: "=",
    ast.NotEq: "\\ne",
    ast.In: "\\in",
    ast.NotIn: "\\notin",
    ast.Is: "=",
    ast.IsNot: "\\ne",
}
# the comparison that holds when one doesn't
_REVERSED = {
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}


def _has_variables(node: ast.AST) -> bool:
    """Whether an expression reads a variable (a called function's name
    doesn't count: ``Quantity(0, 'kW')`` has none)"""
    called = {id(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
    return any(isinstance(n, ast.Name) and id(n) not in called for n in ast.walk(node))


def _text_latex(text: str) -> str:
    """A string as upright text in math"""
    for char, escaped in (("\\", "\\textbackslash{}"), ("{", "\\{"), ("}", "\\}")):
        text = text.replace(char, escaped)
    for char in "_%&#$":
        text = text.replace(char, "\\" + char)
    return f"\\text{{{text}}}"


def _symbol(renderer, node: ast.AST) -> str:
    """An operand's symbolic form; a string written in the code as text"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _text_latex(node.value)
    return renderer.render(node).symbolic.strip()


def _with_value(renderer, node: ast.AST) -> str:
    """An operand as its symbol and value, ``\\mathrm{Re} = 27483``, or
    once if it has no variables (``2300``) or they look the same"""
    symbolic = _symbol(renderer, node)
    if not _has_variables(node):
        return symbolic
    outcome = renderer.evaluator.outcome(node)
    if outcome.ok and isinstance(outcome.value, str):
        value = _text_latex(outcome.value)
    else:
        # a condition's value is shown on its own, a temperature in its
        # display unit
        value = renderer.numeric_text(outcome, renderer.source(node), shown=True).strip()
    if symbolic.replace(" ", "") == value.replace(" ", ""):
        return value
    return f"{symbolic} = {value}"


def _condition_latex(renderer, node: ast.AST, operators=None) -> str:
    """A condition with its operands' values: each comparison's operands
    as :func:`_with_value` shows them (with `operators` in place of the
    comparison's own, if given), ``and``/``or`` between conditions"""
    match node:
        case ast.Compare(left=left, ops=ops, comparators=comparators):
            operators = operators or ops
            if len(ops) == 1 and isinstance(operators[0], (ast.Eq, ast.Is)):
                # x == 3 holds: "x = 3", not "x = 3 = 3"
                terms = [_symbol(renderer, left)]
                if _has_variables(comparators[0]):
                    terms.append(_symbol(renderer, comparators[0]))
                terms.append(_with_value(renderer, comparators[0]).rpartition(" = ")[2])
                shown = []
                for term in terms:
                    if not shown or shown[-1].replace(" ", "") != term.replace(" ", ""):
                        shown.append(term)
                return " = ".join(shown)
            text = _with_value(renderer, left)
            for op, comparator in zip(operators, comparators):
                text += f" {_SINCE_OPERATORS[type(op)]} {_with_value(renderer, comparator)}"
            return text
        case ast.BoolOp(op=op, values=values):
            word = "and" if isinstance(op, ast.And) else "or"
            parts = []
            for value in values:
                part = _condition_latex(renderer, value)
                if isinstance(value, ast.BoolOp):
                    part = f"\\left( {part} \\right)"
                parts.append(part)
            return f"\\ \\mathrm{{{word}}}\\ ".join(parts)
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return f"\\mathrm{{not}}\\ \\left( {_condition_latex(renderer, operand)} \\right)"
        case _:
            return _with_value(renderer, node)


def since_text(renderer: Renderer, test: ast.AST, holds: bool) -> str:
    """The Markdown line that introduces a branch: ``Since $Re = 27483 \\ge
    2300$:``

    :param test: the ``if``'s condition
    :param holds: whether the branch is the ``if``'s body (the condition
        held) or its ``else`` (it didn't). An ``else`` reverses a single
        comparison (``<`` to ``\\ge``, ``==`` to ``\\ne``, ``in`` to
        ``\\notin``) and a ``not``; any other condition is shown as
        "Since (...) is false"
    """
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return since_text(renderer, test.operand, not holds)
    if holds:
        return f"Since ${_condition_latex(renderer, test)}$:"
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        reversed_op = _REVERSED[type(test.ops[0])]()
        return f"Since ${_condition_latex(renderer, test, [reversed_op])}$:"
    if isinstance(test, (ast.Compare, ast.BoolOp)):
        return f"Since $\\left( {_condition_latex(renderer, test)} \\right)$ is false:"
    return f"Since ${_with_value(renderer, test)}$:"


def with_index_values(target: ast.AST, names: set, evaluator: EquationEvaluator | Evaluator) -> ast.AST:
    """A copy of an assignment target in which each subscript index that
    reads one of the variables `names` (a loop's) is its value, so that
    ``psi[state]`` shows as :math:`\\psi_1` in the pass where `state` is 1,
    and ``A[n, n-1]`` as :math:`A_{2,1}` where `n` is 2. An index whose
    value isn't a number or a string is left as written."""
    target = copy.deepcopy(target)
    for subscript in [n for n in ast.walk(target) if isinstance(n, ast.Subscript)]:
        indices = subscript.slice.elts if isinstance(subscript.slice, ast.Tuple) else [subscript.slice]
        values = []
        for index in indices:
            if any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(index)):
                outcome = evaluator.outcome(index)
                value = outcome.value if outcome.ok else None
                if isinstance(value, numbers.Integral) and not isinstance(value, bool):
                    index = ast.copy_location(ast.Constant(value=int(value)), index)
                elif isinstance(value, (str, float)):
                    index = ast.copy_location(ast.Constant(value=value), index)
            values.append(index)
        if isinstance(subscript.slice, ast.Tuple):
            subscript.slice.elts = values
        else:
            subscript.slice = values[0]
    return target


#: between the rows of a stage that has several, an integral's steps
NEXT_ROW = " \\\\\n    &= "


def last_row(stage: str) -> str:
    """The last row of a stage's LaTeX, without its spaces: what the next
    stage is compared with, to leave it out if it's the same"""
    return stage.rsplit(NEXT_ROW, 1)[-1].replace(" ", "")


def noted(row: str, note: str | None) -> str:
    """A row's LaTeX with `note`, a few words on it, after it"""
    return f"{row.rstrip()} \\qquad \\text{{({note})}}" if note else row


def pass_row(lhs: str, symbolic: str, numeric: str, result: str, progression: bool) -> str:
    """One assignment's line in a pass of a loop: the target with the
    pass's index values, then the numbers substituted (with
    `progression`) and the result, each skipped if it's the same as the
    one before; the numbers substituted are skipped too if they're the
    same as the `symbolic` form (the loop's first line), as
    :func:`assemble_equation` does; the result is in the ``result``
    role's style"""
    forms, previous = [], last_row(symbolic)
    for text in ([numeric] if progression else []) + [None]:
        shown = result if text is None else text
        squeezed = shown.replace(" ", "")
        if squeezed and squeezed != previous:
            forms.append(styles.apply("result", shown.strip()) if text is None else shown.strip())
            previous = squeezed
    return f"{lhs} &= " + " = ".join(forms or [styles.apply("result", result.strip())])


def loop_blocks(header: list, passes: list) -> list:
    """A loop's display: each equation in its body once, the loop
    variable's values after the first, then the lines of each pass shown

    A loop directly in the loop's body is part of the same display: its
    equations are among the first lines, its variable's values after the
    first of them, and its passes' lines are in each pass of the loop
    around it, in their place.

    :param header: ``(line, ranges)`` for each equation in the bodies,
        `line` being ``"lhs &= symbolic"`` and `ranges` the values of the
        variables of the loops it is the first line of
        (:meth:`Renderer.loop_range`; ``""`` for none)
    :param passes: for each pass shown, its items in order, ``("row",
        line, None)`` for a line of the equations (:func:`pass_row`),
        ``("block", markdown, step)`` for anything else (a string, an
        ``if``'s "Since" line or equation), and ``("gap", None, None)``
        after a pass of a loop inside this one whose passes have several
        lines each; ``None`` where passes are left out (shown as
        :math:`\\vdots`)
    :returns: ``[(markdown, step)]``, consecutive lines joined into one
        aligned block (step ``{"math": ...}`` for the rubric)
    """
    from .. import display

    segments = []  # ["rows", [[line, space after]]] or ["block", markdown, step]

    def add_row(line):
        if segments and segments[-1][0] == "rows":
            segments[-1][1].append([line, None])
        else:
            segments.append(["rows", [[line, None]]])

    def space_after(space):
        if segments and segments[-1][0] == "rows":
            segments[-1][1][-1][1] = space

    for line, ranges in header:
        add_row(f"{line} \\qquad {ranges}" if ranges else line)
    # a body with several lines a pass: a little space after the header
    # and between passes, so each pass's lines read as a group; more if
    # a loop inside has spaces between its own passes
    grouped = any(sum(kind == "row" for kind, _, _ in items) > 1 for items in passes if items)
    inner = any(kind == "gap" for items in passes if items for kind, _, _ in items)
    space = "2ex" if inner else "1ex"
    if grouped:
        space_after(space)
    for items in passes:
        if items is None:
            add_row("\\vdots &")
            continue
        for kind, content, step in items:
            if kind == "row":
                add_row(content)
            elif kind == "gap":
                space_after("1ex")
            else:
                segments.append(["block", content, step])
        if grouped:
            space_after(space)
    environment = display.math_latex_environment
    blocks = []
    for segment in segments:
        if segment[0] == "block":
            blocks.append((segment[1], segment[2]))
            continue
        rows = segment[1]
        text = ""
        for j, (line, space) in enumerate(rows):
            text += line
            if j < len(rows) - 1:
                text += f" \\\\[{space}]\n  " if space else " \\\\\n  "
        markdown = labels.numbered(
            f"{display.math_delim_begin}\\begin{{{environment}}}\n  {text}\n"
            f"\\end{{{environment}}}{display.math_delim_end}\n"
        )
        blocks.append((markdown, {"math": " \\\\ ".join(line for line, _ in rows)}))
    return blocks


def assemble_equation(lhs_symbolic: str, mid_symbolic: str, rhs: Rendered, lhs_numeric: str, progression: bool,
                      iscomplex: bool, stages: str | None = None, box: bool = False, tex: dict[str, str] | None = None,
                      emph: bool = False, note: str | None = None) -> str:
    """The LaTeX block for an assignment: the target, then the stages
    shown, each skipped if it's the same as the one before, or as the
    last of its rows (the rule the rubric uses,
    :func:`kilojoule.rubric._notebook.equation`)

    With three stages for an expression with a binary operation
    (`iscomplex`), each is on a line of its own; so is the result after
    an integral's steps, if the last of them has the numbers already.

    :param rhs: the :class:`Rendered` right side
    :param lhs_numeric: the target's value after the assignment ran
    :param progression: without `stages`, show the symbolic form,
        substituted form and result (``"snr"``), or else only the symbolic
        form and result (``"sr"``)
    :param stages: the stages to show, a combination of ``"snr"``
    :param box: box the last stage shown
    :param emph: put the last stage shown in the ``emphasis`` style
        (:mod:`kilojoule.styles`), inside the box
    :param tex: raw LaTeX from ``tex.`` markers by key: ``before`` starts
        the first line and ``after`` ends the last, outside the box
        (``symbolic`` is already `rhs`'s symbolic form)
    :param note: a few words after the symbolic form, such as why an
        integral has no steps; the stages after it are on lines of their
        own then
    """
    from .. import display

    if not stages:
        stages = display.default_stages(progression)
    forms, previous, numbers_in_steps = [], None, False
    for letter, text in (("s", rhs.symbolic), ("n", rhs.numeric), ("r", lhs_numeric)):
        squeezed = text.replace(" ", "")
        if letter not in stages or not squeezed:
            continue
        if squeezed == previous:
            numbers_in_steps = letter == "n" and NEXT_ROW in rhs.symbolic
            continue
        if letter == "r" and styles.style("result"):
            text = styles.apply("result", text.strip())
        forms.append(text)
        previous = last_row(text) if letter == "s" else squeezed
    if not forms:
        forms = [rhs.symbolic]
    if emph:
        forms[-1] = styles.apply("emphasis", forms[-1].strip())
    if box:
        forms[-1] = f"\\boxed{{ {forms[-1].strip()} }}"
    first, rest = forms[0], forms[1:]
    if note and "s" in stages:
        first, iscomplex, numbers_in_steps = noted(first, note), True, True
    tex = tex or {}
    before = f"{tex['before']} " if tex.get("before") else ""
    environment = display.math_latex_environment
    result = (
        f"{display.math_delim_begin}\\begin{{{environment}}}\n"
        f"  {before}{lhs_symbolic} &= {mid_symbolic} {first} "
    )
    if len(rest) == 2 and iscomplex:
        result += f"\\\\\n    &= {rest[0]}\\\\\n    &= {rest[1]}"
    elif len(rest) == 2:
        result += f" = {rest[0]} = {rest[1]}"
    elif rest and numbers_in_steps:
        result += f"\\\\\n    &= {rest[0]}"
    elif rest:
        result += f" = {rest[0]} "
    if tex.get("after"):
        result += f" {tex['after']}"
    return labels.numbered(result + f"\n\\end{{{environment}}}{display.math_delim_end}\n")
