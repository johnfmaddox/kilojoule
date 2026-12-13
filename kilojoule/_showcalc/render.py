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
    parentheses as a factor"""
    match node:
        case ast.BinOp(op=ast.Add() | ast.Sub()):
            return True
        case ast.Call():
            reduction = _reduction(node)
            return reduction is not None and reduction[0] == "\\sum"
    return False


def _code_latex(source: str) -> str:
    """Code as upright LaTeX text, for what is shown as written"""
    for char in "\\{}_%#&$":
        source = source.replace(char, "\\" + char if char != "\\" else "\\backslash ")
    return "\\mathtt{" + source.replace(" ", "\\ ") + "}"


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
        case ast.ListComp() | ast.GeneratorExp():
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
    ) -> Rendered:
        """Render an expression

        :param nested_attr: the node is the object of an attribute
        :param in_fn_call: the node is the function of a call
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
                result = self._render_listcomp(node)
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

        match node.op:
            case ast.Add():
                return Rendered(f"{ls} + {rs}", f"{ln} + {rn}")
            case ast.Sub():
                if _is_sum(node.right):
                    rs = f" \\left( {rs} \\right)"
                    rn = f"\\left( {rn} \\right)"
                if rn.startswith("-"):
                    rn = f"\\left( {rn} \\right)"
                return Rendered(f" {ls} - {rs} ", f" {ln} - {rn} ")
            case ast.Mult():
                if _is_sum(node.left):
                    ls = f"\\left( {ls} \\right)"
                    ln = f"\\left( {ln} \\right)"
                if _is_sum(node.right):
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
        if (reduction := _reduction(node)) is not None:
            return self._render_reduction(*reduction)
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
            f"{{\\left[ {self._element(node.elt)} \\right]}}_{{{lower}}}",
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
            element = self._element(sequence.elt)
            if _is_sum(sequence.elt):
                element = f"\\left( {element} \\right)"
            symbolic += f" {element}"
        else:
            symbolic = f"{operator} {self.render(sequence).symbolic}"
        return Rendered(symbolic, self._joined_values(sequence, operator, join))

    def _index(self, generator) -> tuple:
        """``(lower, upper)`` for ``for i in x``: ``("i \\in x", None)``; for
        ``range``, ``("i=1", "3")``. A condition (``if i != 'Ar'``) is
        added to `lower` as written."""
        target = generator.target
        if isinstance(target, ast.Name):
            name = self.render(target).symbolic
        else:
            name = _code_latex(self.source(target))
        upper = None
        match generator.iter:
            case ast.Call(func=ast.Name(id="range"), args=[*bounds], keywords=[]) if len(bounds) in (1, 2):
                first = self.render(bounds[0]).symbolic if len(bounds) == 2 else "0"
                lower = f"{name}={first}"
                upper = self._range_last(bounds[-1])
            case iterable:
                lower = f"{name} \\in {self.render(iterable).symbolic}"
        for condition in generator.ifs:
            lower += f",\\ {_code_latex(self.source(condition))}"
        return lower, upper

    def _range_last(self, stop) -> str:
        """The last value of ``range(..., stop)``: one less than `stop`"""
        match stop:
            case ast.Constant(value=int(value)):
                return str(value - 1)
            case ast.BinOp(left=left, op=ast.Add(), right=ast.Constant(value=1)):
                return self.render(left).symbolic
        return f"{self.render(stop).symbolic}-1"

    def _element(self, node) -> str:
        """The symbol of a comprehension's element, which uses the loop
        variable, so it can't always be evaluated: shown as written if it
        can't be rendered"""
        try:
            return self.render(node).symbolic
        except Exception:
            return _code_latex(self.source(node))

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
        return self._display.numeric_to_string(value).strip()


def _parenthesize_negative(text: str) -> str:
    """A term after an operator, in parentheses if it's negative"""
    return f"\\left( {text.strip()} \\right)" if text.strip().startswith("-") else text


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
