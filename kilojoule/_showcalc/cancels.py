"""``cancel(x)`` on a calculated line: a term struck through and left out
of the calculation (roadmap D177)::

    %%kilojoule
    Q_in = m*(u[2] - u[1]) + cancel(Delta_KE) + cancel(W_out, 0, "rigid tank")

The line runs without its canceled terms, as the substituted form of a
``#=`` line has them (:func:`.forms.without_cancels`): 0 in a sum, 1 in a
product, or the value given. Its symbolic form has them struck through.
What a canceled term reads doesn't have to be defined.

:func:`kilojoule.cancel` is the function outside a ``%%kilojoule`` line.
"""

from __future__ import annotations

import ast
import copy
from typing import Any, TYPE_CHECKING

from . import calculus, forms, formulas
from .evaluate import Evaluator
from .render import Renderer, as_assignment, without_conversion
from .._cancel import cancel

if TYPE_CHECKING:
    from .formulas import Expansion
    from .unknowns import Session


# ------------------------------------------------------ %%kilojoule lines


def _is_call(node, namespace) -> bool:
    """Whether `node` calls kiloJoule's ``cancel``: by that name, unless
    the notebook uses it for something else, or as ``kj.cancel``"""
    if not isinstance(node, ast.Call):
        return False
    match node.func:
        case ast.Name(id="cancel"):
            return namespace.get("cancel", cancel) is cancel
        case ast.Attribute(value=ast.Name(id=module), attr="cancel"):
            return calculus.is_kilojoule(namespace.get(module))
    return False


class Statement:
    """An assignment or expression statement with canceled terms

    :ivar written: the statement with its ``cancel`` calls, for its
        symbolic form
    :ivar node: the statement without its canceled terms, for the rest
    :ivar source: its code, which runs
    """

    def __init__(self, written: ast.stmt, source: str) -> None:
        self.written = written
        self.node = _stripped(written)
        self.source = ast.unparse(self.node)
        # what an error's note shows: the line as written
        self.node.kilojoule_source = source


def read(node: ast.stmt, source: str, namespace: dict[str, Any]) -> Statement | None:
    """The :class:`Statement` that `node` is, or ``None`` if it cancels
    nothing

    :raises TypeError: for a ``cancel`` that isn't written as one is
    :raises ValueError: for a right side that's canceled whole, with no
        value given
    """
    if not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)) or isinstance(node.value, ast.TemplateStr):
        return None
    calls = [child for child in ast.walk(node.value) if isinstance(child, ast.Call)]
    cancels = [call for call in calls if _is_call(call, namespace)]
    if not cancels or any(forms.form_name(call) == "cancel" and call not in cancels for call in calls):
        return None
    written = copy.deepcopy(node)
    for call in ast.walk(written.value):
        if _is_call(call, namespace):
            call.func = ast.copy_location(ast.Name("cancel", ast.Load()), call.func)
    return Statement(written, source)


def _stripped(node):
    """A copy of statement `node` without its canceled terms"""
    new = copy.copy(node)
    new.value = forms._strip(copy.deepcopy(node.value))
    if new.value is not None:
        return new
    if isinstance(node, ast.AugAssign):
        # x += cancel(y): x stays as it is
        return _stripped(as_assignment(node))
    raise ValueError("the whole right side is canceled, so it has no value: give the one it cancels to, "
                     "as in cancel(x, 0)")


def without(node: ast.stmt, namespace: dict[str, Any]) -> ast.stmt:
    """A copy of an ``if`` or a loop whose lines don't have their canceled
    terms, for the names it reads; any other statement as it is"""
    if not isinstance(node, (ast.If, ast.For, ast.While)):
        try:
            statement = read(node, "", namespace)
        except (TypeError, ValueError):
            return node  # raised when the line runs
        return node if statement is None else statement.node
    new = copy.copy(node)
    new.body = [without(child, namespace) for child in node.body]
    new.orelse = [without(child, namespace) for child in node.orelse]
    return new


def expand(statement: Statement, namespace: dict[str, Any], lines: list[str]) -> Expansion | None:
    """The statement's formula calls expanded (:func:`.formulas.expand`),
    with `statement`'s nodes changed to the expanded ones; ``None`` if it
    calls none, or cancels a term in a call's arguments"""
    for call in ast.walk(statement.written.value):
        if (isinstance(call, ast.Call) and forms.form_name(call) != "cancel" and forms.has_cancel([call])
                and formulas._calls_formula(call, namespace)):
            return None
    expansion = formulas.expand(statement.written, namespace, lines)
    if expansion is not None and expansion.bare is None:
        source = statement.node.kilojoule_source
        statement.written = expansion.node
        expansion.node = _stripped(expansion.node)
        expansion.node.kilojoule_source = source
    return expansion


class _Evaluator(Evaluator):
    """Reads values for the symbolic form of a line with canceled terms:
    an expression's value is the one without them"""

    cancels = True

    def outcome(self, node):
        if node not in self._outcomes and forms.has_cancel([node]):
            self._outcomes[node] = super().outcome(forms.without_cancels(node))
        return super().outcome(node)


def symbolic(node: ast.expr, namespace: dict[str, Any], lenient: Session | None, lines: list[str]) -> tuple:
    """``(LaTeX, whether it's a compound expression)`` of the symbolic
    form of expression `node`, its canceled terms struck through"""
    renderer = Renderer(_Evaluator(namespace, lenient), lines)
    node = without_conversion(node)
    return renderer.displayed(node, renderer.render(node)).symbolic, renderer.iscomplex
