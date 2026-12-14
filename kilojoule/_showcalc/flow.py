"""Statements that hold others in ``%%showcalc`` (``if``, and later ``for``
and ``while``): the statement runs once, as Python runs it, with calls to
display hooks added to its body.

:func:`instrument` rewrites an ``if`` statement's AST:

- each branch starts with a call that shows its condition ("Since ...:");
- each assignment and expression in a branch is replaced by a call that
  runs it and shows it, as at the top level of a cell;
- every other statement (an import, a ``for`` loop, ``pass``, ...) is
  left as it is, so it runs without being shown.

Python evaluates the conditions, so only the branch that runs is shown,
and each statement in it runs once. The values shown are read the way a
top-level statement reads them, by evaluating the expressions again: a
condition's operands just after Python tested it, an assignment's right
side just before it runs. The hooks are an object the rewritten code
reaches under the name :data:`HOOK`, which the caller puts in the
namespace while the statement runs.
"""

import ast
from dataclasses import dataclass

#: the name the rewritten statement calls its hooks by
HOOK = "__kilojoule_showcalc__"


@dataclass(frozen=True)
class Site:
    """A place in a statement where a hook is called

    :ivar node: the statement shown there (an assignment or expression),
        or, for a branch, the ``if`` statement
    :ivar branches: the branches the site is in, outermost first, each as
        ``(site, holds)``: the index of the ``if``'s site, and whether the
        site is in the ``if``'s body (``True``) or its ``else`` (``False``)
    """

    node: ast.AST
    branches: tuple


class _Instrument:
    def __init__(self):
        self.sites = []

    def _call(self, method, node, branches, *args, index=None):
        """A statement calling hook `method` for a new site at `node`, or
        for site `index`, and the site's index"""
        if index is None:
            index = len(self.sites)
            self.sites.append(Site(node, branches))
        call = ast.Call(
            func=ast.Attribute(value=ast.Name(id=HOOK, ctx=ast.Load()), attr=method, ctx=ast.Load()),
            args=[ast.Constant(value=index)] + [ast.Constant(value=a) for a in args],
            keywords=[],
        )
        statement = ast.Expr(value=call)
        for new in ast.walk(statement):
            ast.copy_location(new, node)
        return statement, index

    def body(self, statements, branches):
        out = []
        for statement in statements:
            match statement:
                case ast.Assign() | ast.AugAssign() | ast.Expr():
                    out.append(self._call("statement", statement, branches)[0])
                case ast.If():
                    out.append(self.if_(statement, branches))
                case _:
                    out.append(statement)
        return out

    def if_(self, node, branches):
        since, index = self._call("since", node, branches, True)
        body = [since] + self.body(node.body, branches + ((index, True),))
        orelse = node.orelse
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            # elif (or an else holding only an if): a branch beside this one
            orelse = [self.if_(orelse[0], branches)]
        elif orelse:
            # the else's "Since" reverses this if's condition
            otherwise, _ = self._call("since", node, branches, False, index=index)
            orelse = [otherwise] + self.body(orelse, branches + ((index, False),))
        return ast.copy_location(ast.If(test=node.test, body=body, orelse=orelse), node)


def instrument(node: ast.If) -> tuple[ast.Module, list[Site]]:
    """`node` rewritten with calls to the display hooks, and the sites the
    calls name (a call's first argument is its site's index)

    The hooks are ``since(site, holds)`` at the start of each branch,
    where `holds` is ``False`` for an ``else``, and ``statement(site)`` in
    place of each assignment and expression.
    """
    rewriter = _Instrument()
    statement = rewriter.if_(node, ())
    return ast.Module(body=[statement], type_ignores=[]), rewriter.sites
