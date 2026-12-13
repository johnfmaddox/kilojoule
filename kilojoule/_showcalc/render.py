"""Render stage of ``%%showcalc``: turn an expression's AST, with values
from the evaluate stage, into LaTeX.

Each expression gets a *symbolic* form (variable names as symbols) and a
*numeric* form (values substituted). The renderer never runs code itself:
it asks the :class:`~kilojoule._showcalc.evaluate.Evaluator` for the
values it shows. See :mod:`kilojoule._showcalc` for how the stages fit
together.
"""

import ast
import logging
from dataclasses import dataclass

from .parse import get_node_source

logger = logging.getLogger(__name__)

_DEFAULT_DELIMITERS = ("\\left[", "\\right]")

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


def _shown_as_value(node: ast.AST) -> bool:
    """Whether :meth:`Renderer.render` shows `node`'s numeric form as its
    value (a name, ``T[2]``, ``obj.x``, ``Quantity(...)``), not as an
    expression with values substituted"""
    match node:
        case ast.Name() | ast.Subscript() | ast.Attribute() | ast.Constant():
            return True
        case ast.Call(func=ast.Name(id="Quantity")):
            return True
        case ast.Call() if _is_conversion(node):
            return _shown_as_value(node.func.value)
        case _:
            return False


@dataclass(frozen=True, slots=True)
class Rendered:
    """An expression's two LaTeX forms"""

    symbolic: str
    numeric: str


def _renders_binop(node: ast.AST) -> bool:
    """Whether rendering `node` reaches a binary operation (which makes the
    equation multi-line), following the same children :meth:`Renderer.render`
    does: it doesn't look inside syntax shown as written (tuples,
    conditionals, lambdas, ...)"""
    match node:
        case ast.BinOp():
            return True
        case ast.Subscript():
            return _renders_binop(node.value) or _renders_binop(node.slice)
        case ast.UnaryOp(op=ast.USub()):
            return _renders_binop(node.operand)
        case ast.Call():
            parts = [*node.args, *(kw.value for kw in node.keywords)]
            if isinstance(node.func, ast.Attribute):
                parts.append(node.func)
            return any(_renders_binop(part) for part in parts)
        case ast.Attribute():
            return _renders_binop(node.value)
        case ast.List():
            return any(_renders_binop(e) for e in node.elts)
        case ast.ListComp():
            parts = [node.elt]
            for generator in node.generators:
                parts += [generator.target, generator.iter]
            return any(_renders_binop(part) for part in parts)
        case _:
            return False


class Renderer:
    """Renders the expressions of one statement

    :param evaluator: gives the values of expressions
    :param lines: the cell's source, split into lines, for the source text
        that is shown as written (unsupported syntax, function names)
    """

    def __init__(self, evaluator, lines: list):
        # the display settings (multiplication_symbol, upright_multichar_names,
        # ...) and naming helpers live in kilojoule.display and are read at
        # render time, so changing them there takes effect
        from .. import display

        self._display = display
        self.evaluator = evaluator
        self.lines = lines
        self.iscomplex = False  # set once any binary operation is rendered

    # -------------------------------------------------------------- source text

    def source(self, node: ast.AST) -> str:
        """The node's source text as written"""
        return get_node_source(node, self.lines)

    def _function_code(self, call: ast.Call) -> str:
        if isinstance(call.func, ast.Attribute):
            return self.code(call.func)
        return call.func.id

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
                if _is_conversion(node) or self._function_code(node).split(".")[-1] == "plus_minus":
                    return self.code(node.func.value)
                function = self._function_code(node)
                parts = [self.code(arg) for arg in node.args]
                parts += [f"{kw.arg} = {self.code(kw.value)}" for kw in node.keywords]
                return f"{function}(" + ", ".join(parts) + ")"
            case ast.Attribute():
                return f"{self.code(node.value)}.{node.attr}"
            case ast.List():
                return "[" + ",".join(self.code(e) for e in node.elts) + "]"
            case _:
                return self.source(node)

    # ------------------------------------------------------------------ values

    def numeric_text(self, outcome, code: str) -> str:
        """A value as LaTeX: an expression that refers to an undefined name
        shows as its code, any other error as ``??``"""
        display = self._display
        if not outcome.ok:
            if isinstance(outcome.error, (NameError, SyntaxError)):
                return display.escape_multi_subscript_names(code)
            return "??"
        try:
            return display.numeric_to_string(outcome.value)
        except (NameError, SyntaxError):
            return display.escape_multi_subscript_names(code)
        except Exception:
            return "??"

    def name_latex(self, code: str, outcome) -> str:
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
        nested_attr=False,
        in_fn_call=False,
        join_symb=", ",
        list_delim=_DEFAULT_DELIMITERS,
    ) -> Rendered:
        """Render an expression

        :param nested_attr: the node is the object of an attribute
        :param in_fn_call: the node is the function of a call
        :param join_symb: separator for a list comprehension's values
        :param list_delim: brackets around a list comprehension's values
        """
        match node:
            case ast.Constant():
                text = f"{node.value}"
                result = Rendered(text, text)
            case ast.Name():
                result = self._render_name(node)
            case ast.Subscript():
                result = self._render_subscript(node)
            case ast.BinOp():
                result = self._render_binop(node)
            case ast.UnaryOp(op=ast.USub()):
                operand = self.render(node.operand)
                result = Rendered(f"-{operand.symbolic}", f"-\\left( {operand.numeric} \\right)")
            case ast.UnaryOp():
                logger.warning(
                    "%%showcalc can't show the %s operator yet: %s",
                    type(node.op).__name__,
                    ast.unparse(node),
                )
                result = Rendered(" ", " ")
            case ast.Call():
                result = self._render_call(node)
            case ast.Attribute():
                result = self._render_attribute(node, nested_attr, in_fn_call)
            case ast.List():
                result = self._render_list(node)
            case ast.ListComp():
                result = self._render_listcomp(node, join_symb, list_delim)
            case _:
                # shown as written, with its value
                outcome = self.evaluator.outcome(node)
                if not outcome.ok:
                    raise outcome.error
                result = Rendered(self.source(node), f"{outcome.value}")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "render %s %s -> symbolic %r, numeric %r",
                type(node).__name__,
                ast.unparse(node),
                result.symbolic,
                result.numeric,
            )
        return result

    def _render_name(self, node):
        code = self.source(node)
        outcome = self.evaluator.outcome(node)
        return Rendered(self.name_latex(code, outcome), self.numeric_text(outcome, code))

    def _render_subscript(self, node):
        display = self._display
        base = self.render(node.value)
        index = self.render(node.slice)
        parts = []
        for part in index.symbolic.split():
            if "\\" not in part and len(part) > 1:
                if display.upright_multichar_names:
                    part = display.adjust_italics(part, in_subscript=True)
                parts.append(f"{{{part}}}")
            else:
                parts.append(part)
        subscript = "\\,".join(parts)
        symbolic = f"{{{display.subscript_base(base.symbolic)}}}_{{ {subscript} }}"
        numeric = self.numeric_text(self.evaluator.outcome(node), self.source(node))
        return Rendered(symbolic, numeric)

    def _render_binop(self, node):
        self.iscomplex = True
        left = self.render(node.left)
        right = self.render(node.right)
        ls, ln, rs, rn = left.symbolic, left.numeric, right.symbolic, right.numeric

        def is_sum(side):
            return isinstance(side, ast.BinOp) and isinstance(side.op, (ast.Add, ast.Sub))

        match node.op:
            case ast.Add():
                return Rendered(f"{ls} + {rs}", f"{ln} + {rn}")
            case ast.Sub():
                if is_sum(node.right):
                    rs = f" \\left( {rs} \\right)"
                    rn = f"\\left( {rn} \\right)"
                if rn.startswith("-"):
                    rn = f"\\left( {rn} \\right)"
                return Rendered(f" {ls} - {rs} ", f" {ln} - {rn} ")
            case ast.Mult():
                if is_sum(node.left):
                    ls = f"\\left( {ls} \\right)"
                    ln = f"\\left( {ln} \\right)"
                if is_sum(node.right):
                    rs = f"\\left( {rs} \\right)"
                    rn = f"\\left( {rn} \\right)"
                times = self._display.multiplication_symbol
                return Rendered(f" {ls} {times} {rs} ", f" {ln} {times} {rn} ")
            case ast.Div():
                return Rendered(f"\\frac{{ {ls} }}{{ {rs} }}", f"\\frac{{ {ln} }}{{ {rn} }}")
            case ast.Pow():
                if isinstance(node.left, ast.BinOp):
                    ls = f"\\left({ls}\\right)"
                    ln = f"\\left({ln}\\right)"
                elif "\\ " in ln or "^" in ln:
                    ln = f"\\left({ln} \\right)"
                if isinstance(node.right, ast.BinOp) and not isinstance(node.right.op, ast.Div):
                    rs = f"\\left({rs}\\right)"
                    rn = f"\\left({rn}\\right)"
                return Rendered(f"{{{ls}}}^{{{rs}}}", f"{{{ln}}}^{{{rn}}}")
            case _:
                logger.warning(
                    "%%showcalc can't show the %s operator yet: %s",
                    type(node.op).__name__,
                    ast.unparse(node),
                )
                return Rendered(" ", " ")

    def _render_call(self, node):
        if _is_conversion(node):
            return self._render_conversion(node)
        if isinstance(node.func, ast.Attribute):
            function_symbol = self.render(node.func, in_fn_call=True).symbolic
        else:
            function_symbol = node.func.id
        name = self._function_code(node).split(".")[-1]
        if name == "abs":
            opening, closing = " \\left| ", " \\right|"
        elif name == "sqrt":
            opening, closing = "\\sqrt{", "}"
        else:
            if not isinstance(node.func, ast.Attribute):
                # an attribute's symbol is already escaped
                function_symbol = function_symbol.replace("_", "\\_")
            opening, closing = f"\\mathrm{{ {function_symbol} }}\\left( ", " \\right)"

        symbolic_parts, numeric_parts = [], []
        for arg in node.args:
            rendered = self.render(arg)
            symbolic_parts.append(rendered.symbolic)
            numeric_parts.append(rendered.numeric)
        for kw in node.keywords:
            value = self.render(kw.value)
            keyword = kw.arg.replace("_", "\\_")
            symbolic_parts.append(f"\\mathrm{{ {keyword} }} = {value.symbolic}")
            numeric_parts.append(f"\\mathrm{{ {keyword} }} = {value.numeric}")
        symbolic = opening + ", ".join(symbolic_parts) + closing
        numeric = opening + ", ".join(numeric_parts) + closing

        match name:
            case "Quantity":
                symbolic = numeric = self.numeric_text(self.evaluator.outcome(node), self.code(node))
            case "plus_minus":
                symbolic = numeric = self._plus_minus(node)
        if name == "sum":
            symbolic = numeric = ""
            if node.args and isinstance(node.args[0], ast.ListComp):
                comprehension = node.args[0]
                values = self.render(comprehension, join_symb="+", list_delim=("", ""))
                element = self.render(comprehension.elt)
                for generator in comprehension.generators:
                    target = self.render(generator.target)
                    iterable = self.render(generator.iter)
                    symbolic += f"\\sum_{{{target.symbolic}={iterable.symbolic}}}"
                symbolic += f"{{ {element.symbolic} }}"
                numeric += f"{{ {values.numeric} }}"
        return Rendered(symbolic, numeric)

    def _render_conversion(self, node):
        """``x.to(units)``: `x`'s symbol, and its value in the new units

        An expression (``(P*t).to('kJ')``) is shown with its values
        substituted as written, which is right in any units; the result
        shows the conversion.
        """
        receiver = node.func.value
        shown = self.render(receiver)
        if _shown_as_value(receiver):
            return Rendered(shown.symbolic, self.numeric_text(self.evaluator.outcome(node), self.code(node)))
        return shown

    def _plus_minus(self, node):
        uncertainty = node.args[0].value
        relative = False
        for kw in node.keywords:
            if kw.arg == "relative":
                relative = kw.value.value
        uncertainty_text = f"{100 * uncertainty}\\%" if relative else f"{uncertainty}"
        self.render(node.func.value)
        outcome = self.evaluator.outcome(node.func.value)
        if not outcome.ok:
            raise outcome.error
        quantity = outcome.value
        return f"\\left( {quantity.magnitude} \\pm {uncertainty_text} \\right)\\ {quantity.units:~L}"

    def _render_attribute(self, node, nested_attr, in_fn_call):
        # the object's own display isn't shown, only its code
        if _renders_binop(node.value):
            self.iscomplex = True
        code = self.code(node)
        if nested_attr:
            return Rendered(code, code)
        *owner, attribute = code.split(".")
        symbolic = f"\\underset{{ {'.'.join(owner)} }}{{ {attribute} }}".replace("_", "\\_")
        if in_fn_call:
            return Rendered(symbolic, symbolic)
        return Rendered(symbolic, self.numeric_text(self.evaluator.outcome(node), code))

    def _render_list(self, node):
        items = [self.render(e) for e in node.elts]
        if len(items) <= 3:
            return Rendered(
                "[" + ",".join(i.symbolic for i in items) + "]",
                "[" + ",".join(i.numeric for i in items) + "]",
            )
        return Rendered(
            f"[{items[0].symbolic}, \\ldots, {items[-1].symbolic}]",
            f"[{items[0].numeric}, \\ldots, {items[-1].numeric}]",
        )

    def _render_listcomp(self, node, join_symb, list_delim):
        outcome = self.evaluator.outcome(node)
        if not outcome.ok:
            raise outcome.error
        values = outcome.value
        element = self.render(node.elt)
        symbolic = f"{{\\left[ {element.symbolic} \\right]}}"
        for generator in node.generators:
            target = self.render(generator.target)
            iterable = self.render(generator.iter)
            symbolic += f"_{{{target.symbolic}={iterable.symbolic}}}"

        def text(value):
            # to_numeric evaluates a string value as code (a quirk kept for now)
            return self._display.to_numeric(value, self.evaluator.namespace)

        if len(values) <= 3:
            numeric = list_delim[0] + join_symb.join(text(v) for v in values) + list_delim[1]
        else:
            numeric = f"[{text(values[0])}{join_symb}\\ldots{join_symb}{text(values[-1])}]"
        return Rendered(symbolic, numeric)


def assemble_equation(lhs_symbolic, mid_symbolic, rhs, lhs_numeric, progression, iscomplex):
    """The LaTeX block for an assignment: the target, then as many of the
    symbolic, substituted and result forms as differ from each other (only
    the result without `progression`)

    :param rhs: the :class:`Rendered` right side
    :param lhs_numeric: the target's value after the assignment ran
    """
    from .. import display

    environment = display.math_latex_environment
    result = (
        f"{display.math_delim_begin}\\begin{{{environment}}}\n"
        f"  {lhs_symbolic} &= {mid_symbolic} {rhs.symbolic} "
    )
    symbolic = rhs.symbolic.replace(" ", "")
    numeric = rhs.numeric.replace(" ", "")
    value = lhs_numeric.replace(" ", "")
    if progression:
        if symbolic != numeric != value:
            if iscomplex:
                result += f"\\\\\n    &= {rhs.numeric}\\\\\n    &= {lhs_numeric}"
            else:
                result += f" = {rhs.numeric} = {lhs_numeric}"
        elif symbolic != numeric:
            result += f" = {rhs.numeric} "
        elif numeric != value:
            result += f" = {lhs_numeric} "
    else:
        result += f" = {lhs_numeric}"
    return result + f"\n\\end{{{environment}}}{display.math_delim_end}\n"
