"""Display forms: calls a ``#=`` line shows as mathematics Python can't
write (roadmap feature 2, D41)

A ``#=`` line is never run, so a call on it needn't name a function. These
names are shown, never looked up::

    #= cancel(d(E_cv)/d(t), 0) = Qdot - cancel(Wdot) + mdot*(h[1] - h[2])
    #= s[2] - s[1] = Integral(c_p/T, (T, T[1], T[2])) - R*log(p[2]/p[1])
    #= h_fg = T*v_fg*(partial(p)/partial(T))["sat"]

======================================  =====================================
written                                 shown
======================================  =====================================
``cancel(x)``                           `x` struck through
``cancel(x, v)``, ``cancel(x, v, "r")``  struck through, `v` above, reason under
``cancel(x, "reason")``                 struck through, reason under
``d(x)``, ``d(x, 2)``                   dx, d²x (upright d, ``display.differential``)
``delta(x)``, ``partial(x, n)``         δx, ∂ⁿx
``at(f, x=a)``, ``at(f, "label")``      f evaluated at x = a
``at(f, (x, a, b))``                    f between a and b
``Sum(f, i)``, ``Sum(f, (i, a, b))``    ∑ (``Sum(f, "in")``: text under it)
``Product(...)``                        ∏, as ``Sum``
``Integral(f, x)``, ``(x, a, b)``       ∫ f dx; ``Integral(f)`` has no dx;
                                        ``closed=True`` is ∮
``Limit(f, x, a)``, ``"+"``, ``"-"``    lim as x → a, from above or below
``underbrace(x, label)``                a brace under `x` (``overbrace``: over)
``tex.NAME(a, b)``                      ``\\NAME{a}{b}``
======================================  =====================================

A string in a display form is text. A form's variables (a sum's index, an
integral's or a limit's variable, what a differential applies to, what
``at`` evaluates at) are shown as written in the substituted form, never
with a value. In the substituted form a canceled term is left out, as 0 in
a sum and 1 in a product, or is the value it cancels to (D43):
:func:`without_cancels` gives the sides it's rendered from.

The renderer calls :func:`render` for a call :func:`form_name` names, when
it renders with ``forms=True`` (:class:`~.render.Renderer`): only a
``#=`` line's sides and :class:`kilojoule.display.Equation`'s text. On a
calculation or a ``==`` statement they're ordinary calls.
"""

from __future__ import annotations

import ast
import copy
from typing import TYPE_CHECKING

from .render import Rendered, _is_sum, _text_latex

if TYPE_CHECKING:
    from .render import Renderer

#: the display forms, by the name they're called by
FORMS = frozenset({
    "cancel", "d", "delta", "partial", "at", "underbrace", "overbrace", "Sum", "Product", "Integral", "Limit",
})

#: the display forms that are differentials
DIFFERENTIALS = frozenset({"d", "delta", "partial"})

# how each is written, for the error a form written otherwise raises
_USAGE = {
    "cancel": 'cancel(x), cancel(x, value), cancel(x, value, "reason") or cancel(x, "reason")',
    "d": "d(x), or d(x, n) for the nth differential",
    "delta": "delta(x)",
    "partial": "partial(x), or partial(x, n) for the nth",
    "at": 'at(f, x=a), at(f, "label") or at(f, (x, a, b))',
    "underbrace": "underbrace(x, label), the label text in quotes or an expression",
    "overbrace": "overbrace(x, label), the label text in quotes or an expression",
    "Sum": 'Sum(f, i), Sum(f, (i, a, b)) or Sum(f, "label"), one or more of them',
    "Product": 'Product(f, i), Product(f, (i, a, b)) or Product(f, "label"), one or more of them',
    "Integral": "Integral(f), Integral(f, x) or Integral(f, (x, a, b)), closed=True for a closed path",
    "Limit": 'Limit(f, x, a), or Limit(f, x, a, "+") or "-" from above or below',
}


def form_name(node: ast.AST) -> str | None:
    """The display form `node` calls (``"cancel"``, ``"tex.vec"``), or
    ``None`` if it isn't a call to one"""
    if not isinstance(node, ast.Call):
        return None
    match node.func:
        case ast.Name(id=name) if name in FORMS:
            return name
        case ast.Attribute(value=ast.Name(id="tex"), attr=attr):
            return f"tex.{attr}"
    return None


def is_differential(node: ast.expr) -> bool:
    """Whether `node` is a differential, ``d(x)``, ``delta(x)`` or
    ``partial(x)``"""
    return form_name(node) in DIFFERENTIALS


def has_cancel(nodes: list[ast.expr]) -> bool:
    """Whether any of the expressions `nodes` cancels a term"""
    return any(form_name(child) == "cancel" for node in nodes for child in ast.walk(node))


def render(renderer: Renderer, node: ast.Call, name: str) -> Rendered:
    """The display form `name` that `node` calls, rendered

    :raises TypeError: if it isn't written as the form is
    """
    if name.startswith("tex."):
        return _tex(renderer, node, name[len("tex."):])
    return _RENDERERS[name](renderer, node, name)


# ------------------------------------------------------------------ helpers


def _wrong(name) -> TypeError:
    where = "" if name == "cancel" else "on a #= line, "  # cancel works in a calculation too (D177)
    return TypeError(f"{where}{name}(...) is written {_USAGE[name]}")


def _is_text(node) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _names(node) -> set:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def _written(renderer, node) -> str:
    """`node`'s symbol, as written: its names are variables, not values"""
    with renderer.binding(_names(node)):
        return renderer.render(node).symbolic


def _label(renderer, node) -> str:
    """A label: text for a string, else the expression's symbol"""
    return _text_latex(node.value) if _is_text(node) else renderer.render(node).symbolic


def _grouped(node, text) -> str:
    """`text` in parentheses if `node` is an operation (not a power,
    shown as a superscript), so what follows applies to all of it"""
    return f"\\left( {text} \\right)" if _is_compound(node) else text


def _differential_d(renderer) -> str:
    """The d of a differential: upright (ISO 80000-2) unless
    ``display.differential`` is ``"italic"``"""
    return "d" if renderer._display.differential == "italic" else "\\mathrm{d}"


def _body(renderer, node, variables, grouped) -> Rendered:
    """A form's operand, with `variables` bound; in parentheses if it's a
    sum and `grouped`"""
    with renderer.binding(variables):
        body = renderer.render(node)
    if grouped and _is_sum(node):
        body = Rendered(f"\\left( {body.symbolic} \\right)", f"\\left( {body.numeric} \\right)")
    return body


# ------------------------------------------------------------------- forms


def cancel_parts(node: ast.Call) -> tuple:
    """``(term, value, reason)`` of ``cancel(term, value, "reason")``:
    `value` an expression or ``None``, `reason` a string or ``None``

    :raises TypeError: if it isn't written as ``cancel`` is
    """
    args = list(node.args)
    if node.keywords or not 1 <= len(args) <= 3:
        raise _wrong("cancel")
    term, rest = args[0], args[1:]
    value = rest.pop(0) if rest and not _is_text(rest[0]) else None
    if len(rest) > 1 or (rest and not _is_text(rest[0])):
        raise _wrong("cancel")
    return term, value, rest[0].value if rest else None


def _cancel(renderer, node, name):
    term, value, reason = cancel_parts(node)
    with renderer.canceled(term):
        shown = renderer.render(term)
    symbolic, numeric = f"\\cancel{{ {shown.symbolic} }}", shown.numeric
    if value is not None:
        # \cancelto isn't in KaTeX, which draws a notebook's math in VS
        # Code: the value goes above (D44)
        value = renderer.render(value)
        symbolic, numeric = f"\\overset{{ {value.symbolic} }}{{ {symbolic} }}", value.numeric
    if reason is not None:
        symbolic = f"\\underset{{ {_text_latex(reason)} }}{{ {symbolic} }}"
    return Rendered(symbolic, numeric)


def _differential_symbol(renderer, node, name) -> str:
    """The d, δ or ∂ of a differential, with its order"""
    most = 1 if name == "delta" else 2
    if node.keywords or not 1 <= len(node.args) <= most:
        raise _wrong(name)
    symbol = {"d": _differential_d(renderer), "delta": "\\delta", "partial": "\\partial"}[name]
    if len(node.args) == 2:
        symbol = f"{symbol}^{{ {_written(renderer, node.args[1])} }}"
    return symbol


def _differential(renderer, node, name):
    symbol = _differential_symbol(renderer, node, name)
    target = _grouped(node.args[0], _written(renderer, node.args[0]))
    text = f"{symbol} {target}"
    return Rendered(text, text)


def _is_compound(node) -> bool:
    """Whether `node` is an operation that a differential puts in
    parentheses (not a power, shown as a superscript)"""
    return (isinstance(node, ast.BinOp) and not isinstance(node.op, ast.Pow)) or isinstance(
        node, (ast.UnaryOp, ast.Compare, ast.BoolOp)
    )


def _is_denominator(node) -> bool:
    """Whether `node` is what a derivative is taken with respect to: a
    differential, a power of one, or a product of those"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _is_denominator(node.left) and _is_denominator(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return is_differential(node.left)
    return is_differential(node)


def is_operator_derivative(node: ast.expr) -> bool:
    """Whether `node` is ``d(expr)/d(x)`` or ``partial(expr)/partial(x)``
    with `expr` an operation: shown as the operator d/dx applied to
    ``(expr)``, as a derivation writes it"""
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and form_name(node.left) in ("d", "partial")
        and len(node.left.args) >= 1
        and _is_compound(node.left.args[0])
        and _is_denominator(node.right)
    )


def operator_derivative(renderer: Renderer, node: ast.BinOp) -> Rendered:
    """``partial(k*r*partial(T)/partial(r))/partial(r)`` as
    ∂/∂r (k r ∂T/∂r)"""
    symbol = _differential_symbol(renderer, node.left, form_name(node.left))
    of = renderer.render(node.right).symbolic
    target = _written(renderer, node.left.args[0])
    text = f"\\frac{{ {symbol} }}{{ {of} }} \\left( {target} \\right)"
    return Rendered(text, text)


def _at(renderer, node, name):
    args = node.args
    upper = None
    if len(args) == 1 and node.keywords and all(k.arg is not None for k in node.keywords):
        variables = {k.arg for k in node.keywords}
        symbolic, numeric = [], []
        for keyword in node.keywords:
            symbol = renderer._display.name_to_latex(keyword.arg)
            value = renderer.render(keyword.value)
            symbolic.append(f"{symbol} = {value.symbolic}")
            numeric.append(f"{symbol} = {value.numeric}")
        lower = Rendered(",\\ ".join(symbolic), ",\\ ".join(numeric))
    elif len(args) == 2 and not node.keywords and _is_text(args[1]):
        variables = set()
        text = _text_latex(args[1].value)
        lower = Rendered(text, text)
    elif len(args) == 2 and not node.keywords and isinstance(args[1], ast.Tuple) and len(args[1].elts) == 3:
        variable, a, b = args[1].elts
        variables = _names(variable)
        lower, upper = renderer.render(a), renderer.render(b)
    else:
        raise _wrong(name)
    body = _body(renderer, args[0], variables, grouped=False)

    def form(attr):
        text = f"\\left. {getattr(body, attr)} \\right|_{{ {getattr(lower, attr)} }}"
        return text + (f"^{{ {getattr(upper, attr)} }}" if upper is not None else "")

    return Rendered(form("symbolic"), form("numeric"))


def _limits(renderer, limits, name) -> tuple:
    """``(variables, parts)`` for a sum's or an integral's limits: the
    names they bind, and ``(variable, lower, upper)`` for each, the
    bounds rendered (``None`` if not given) and `variable` as written
    (``None`` for a text label, whose text is `lower`)"""
    variables, parts = set(), []
    for limit in limits:
        if _is_text(limit) and name in ("Sum", "Product"):
            text = _text_latex(limit.value)
            parts.append((None, Rendered(text, text), None))
        elif isinstance(limit, (ast.Name, ast.Subscript)):
            variables |= _names(limit)
            parts.append((_written(renderer, limit), None, None))
        elif isinstance(limit, ast.Tuple) and len(limit.elts) == 3:
            variable, a, b = limit.elts
            variables |= _names(variable)
            parts.append((_written(renderer, variable), renderer.render(a), renderer.render(b)))
        else:
            raise _wrong(name)
    return variables, parts


def _reduction(renderer, node, name):
    if node.keywords or not node.args:
        raise _wrong(name)
    operator = "\\sum" if name == "Sum" else "\\prod"
    variables, parts = _limits(renderer, node.args[1:], name)
    body = _body(renderer, node.args[0], variables, grouped=True)

    def form(attr):
        signs = ""
        for variable, lower, upper in parts:
            if lower is None:
                below = variable
            elif variable is None:
                below = getattr(lower, attr)
            else:
                below = f"{variable}={getattr(lower, attr)}"
            signs += f"{operator}_{{ {below} }}"
            if upper is not None:
                signs += f"^{{ {getattr(upper, attr)} }}"
        return f"{signs or operator} {getattr(body, attr)}"

    return Rendered(form("symbolic"), form("numeric"))


def _integral(renderer, node, name):
    closed = False
    for keyword in node.keywords:
        if keyword.arg != "closed" or not (
            isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, bool)
        ):
            raise _wrong(name)
        closed = keyword.value.value
    if not node.args or (closed and len(node.args) > 2):
        raise _wrong(name)
    variables, parts = _limits(renderer, node.args[1:], name)
    body = _body(renderer, node.args[0], variables, grouped=bool(parts))
    sign = "\\oint" if closed else "\\int"
    d = _differential_d(renderer)

    def form(attr):
        # the last limit's sign is outermost, as sympy reads them
        signs = []
        for _, lower, upper in reversed(parts):
            if lower is None:
                signs.append(sign)
            else:
                signs.append(f"{sign}_{{ {getattr(lower, attr)} }}^{{ {getattr(upper, attr)} }}")
        differentials = "".join(f" \\,{d} {variable}" for variable, _, _ in parts)
        return f"{' '.join(signs) or sign} {getattr(body, attr)}{differentials}"

    return Rendered(form("symbolic"), form("numeric"))


def _limit(renderer, node, name):
    args, direction = list(node.args), None
    for keyword in node.keywords:
        if keyword.arg != "dir" or not _is_text(keyword.value):
            raise _wrong(name)
        direction = keyword.value.value
    if len(args) == 4 and _is_text(args[3]) and direction is None:
        direction = args.pop().value
    if len(args) != 3 or direction not in (None, "+", "-", "+-"):
        raise _wrong(name)
    function, variable, point = args
    body = _body(renderer, function, _names(variable), grouped=True)
    symbol = _written(renderer, variable)
    point = renderer.render(point)
    side = {"+": "^{+}", "-": "^{-}"}.get(direction, "")  # "+-": from both, as with none

    def form(attr):
        return f"\\lim_{{ {symbol} \\to {{{getattr(point, attr)}}}{side} }} {getattr(body, attr)}"

    return Rendered(form("symbolic"), form("numeric"))


def _brace(renderer, node, name):
    if node.keywords or len(node.args) != 2:
        raise _wrong(name)
    term, label = node.args
    shown = renderer.render(term)
    text = _label(renderer, label)  # as on the symbolic row, in both
    mark = "_" if name == "underbrace" else "^"
    return Rendered(
        f"\\{name}{{ {shown.symbolic} }}{mark}{{ {text} }}",
        f"\\{name}{{ {shown.numeric} }}{mark}{{ {text} }}",
    )


def _tex(renderer, node, command):
    """``tex.NAME(a, b)``: ``\\NAME{a}{b}``, the arguments as on the
    symbolic row in both forms (an accent over a number means nothing)"""
    if not (command.isascii() and command.isalpha()):
        raise TypeError(f"on a #= line, tex.{command}(...) names a LaTeX command, which is letters only")
    if node.keywords:
        raise TypeError(
            f"on a #= line, tex.{command}(...) takes its arguments in order, no keywords: "
            f"each is one {{…}} of \\{command}"
        )
    # no spaces inside the braces: a color's name can't have them (KaTeX)
    text = f"\\{command}" + "".join(f"{{{_label(renderer, arg).strip()}}}" for arg in node.args)
    return Rendered(text, text)


_RENDERERS = {
    "cancel": _cancel,
    "d": _differential,
    "delta": _differential,
    "partial": _differential,
    "at": _at,
    "Sum": _reduction,
    "Product": _reduction,
    "Integral": _integral,
    "Limit": _limit,
    "underbrace": _brace,
    "overbrace": _brace,
}


# -------------------------------------------- the substituted form (D43)


def without_cancels(node: ast.expr) -> ast.expr:
    """A copy of expression `node` without its canceled terms, for the
    substituted form: ``cancel(x)`` is left out, as 0 in a sum and 1 in a
    product (``cancel(m)/V`` is ``1/V``), and ``cancel(x, v)`` is `v`. A
    side that's canceled whole is 0."""
    stripped = _strip(copy.deepcopy(node))
    return stripped if stripped is not None else _constant(0, node)


def _constant(value, where) -> ast.Constant:
    return ast.copy_location(ast.Constant(value), where)


def _strip(node):
    """`node` without its canceled terms (changed in place), or ``None``
    if it's all canceled"""
    if form_name(node) == "cancel":
        _, value, _ = cancel_parts(node)
        return value
    match node:
        case ast.BinOp(op=ast.Add() | ast.Sub() | ast.Mult() | ast.MatMult()):
            left, right = _strip(node.left), _strip(node.right)
            if left is None:
                if right is None or not isinstance(node.op, ast.Sub):
                    return right
                return ast.copy_location(ast.UnaryOp(op=ast.USub(), operand=right), node)
            if right is None:
                return left
            node.left, node.right = left, right
            return node
        case ast.BinOp(op=ast.Div()):
            left, right = _strip(node.left), _strip(node.right)
            if right is None:
                return left
            node.left = left if left is not None else _constant(1, node.left)
            node.right = right
            return node
        case ast.BinOp(op=ast.Pow()):
            left, right = _strip(node.left), _strip(node.right)
            if left is None or right is None:
                return left
            node.left, node.right = left, right
            return node
        case ast.Call(func=ast.Attribute(value=value, attr="to")):
            # a conversion of what's left
            value = _strip(value)
            if value is None:
                return None
            node.func.value = value
            return node
        case ast.UnaryOp(op=ast.USub() | ast.UAdd()):
            operand = _strip(node.operand)
            if operand is None:
                return None
            node.operand = operand
            return node
    # anywhere else (an argument, a comparison), a canceled term is 0
    for field, value in ast.iter_fields(node):
        if isinstance(value, ast.AST):
            setattr(node, field, _kept(value))
        elif isinstance(value, list):
            setattr(node, field, [_kept(item) if isinstance(item, ast.AST) else item for item in value])
    return node


def _kept(node):
    """`node` stripped (:func:`_strip`), an expression canceled whole
    being 0"""
    stripped = _strip(node)
    if stripped is None:
        return _constant(0, node) if isinstance(node, ast.expr) else node
    return stripped
