"""Statements that hold others in ``%%kilojoule`` (``if``, ``for`` and
``while``): the statement runs once, as Python runs it, with calls to
display hooks added to it.

:func:`instrument` rewrites the statement's AST:

- each branch of an ``if`` starts with a call that shows its condition
  ("Since ...:");
- a ``for`` loop's iterable is passed through a call that marks each
  pass, and so is a ``while`` loop's condition; a call after the loop
  (in a ``finally``) lays the passes out;
- each assignment and expression in a body is replaced by a call that
  runs it and shows it, as at the top level of a cell, or as a line of
  a pass;
- each ``#=`` line in a body (a ``pass`` statement in the cell's tree,
  see :attr:`kilojoule._showcalc.parse.Cell.body_equations`) is replaced
  by a call that shows the equation;
- a loop inside a loop, or inside an ``if``, is rewritten the same way,
  its site naming the loop it is in;
- every other statement (an import, ``pass``, ``break``, ...) is left as
  it is, so it runs without being shown.

Python evaluates the conditions and runs the loops, so ``break``,
``continue`` and a loop's ``else`` behave as in plain Python, and each
statement runs once each time Python reaches it. The values shown are
read the way a top-level statement reads them, by evaluating the
expressions again: a condition's operands just after Python tested it,
an assignment's right side just before it runs. The hooks are an object
the rewritten code reaches under the name :data:`HOOK`, which the caller
puts in the namespace while the statement runs.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Optional
from collections.abc import Collection

#: the name the rewritten statement calls its hooks by
HOOK = "__kilojoule_showcalc__"


@dataclass(frozen=True)
class Site:
    """A place in a statement where a hook is called

    :ivar node: the statement shown there (an assignment or expression,
        or the ``pass`` standing for a ``#=`` line), or the ``if``,
        ``for`` or ``while`` statement (for a loop, `loop` and `header`
        say where the loop itself is)
    :ivar branches: the branches the site is in, outermost first, each as
        ``(site, holds)``: the index of the ``if``'s site, and whether the
        site is in the ``if``'s body (``True``) or its ``else`` (``False``)
    :ivar loop: the index of the site of the loop the site is in, or
        ``None``
    :ivar header: whether the site is directly in the loop's body, so its
        equation is shown once above the passes; one inside an ``if`` in
        the body is shown in full in each pass. A loop directly in a
        loop's body shares its header (see
        :meth:`kilojoule.display.Calculations._process_compound`).
    """

    node: ast.AST
    branches: tuple
    loop: Optional[int] = None
    header: bool = False


def breaks_out(loop: ast.For | ast.While) -> bool:
    """Whether a ``break`` can end `loop` early: one in its body, but not
    in the body of a loop inside it, which ends that loop"""

    def search(statements):
        for statement in statements:
            match statement:
                case ast.Break():
                    return True
                case ast.For() | ast.AsyncFor() | ast.While():
                    if search(statement.orelse):
                        return True
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    pass
                case _:
                    blocks = [getattr(statement, name, []) for name in ("body", "orelse", "finalbody")]
                    blocks += [handler.body for handler in getattr(statement, "handlers", [])]
                    blocks += [case.body for case in getattr(statement, "cases", [])]
                    if any(search(block) for block in blocks):
                        return True
        return False

    return search(loop.body)


def _hook(method, node, *args) -> ast.Call:
    """A call to hook `method` with `args` (site indices and flags as
    constants, or expression nodes, kept as they are), placed at `node`"""
    constants = [ast.Constant(value=arg) for arg in args if not isinstance(arg, ast.AST)]
    given = iter(constants)
    name = ast.Name(id=HOOK, ctx=ast.Load())
    func = ast.Attribute(value=name, attr=method, ctx=ast.Load())
    call = ast.Call(
        func=func,
        args=[arg if isinstance(arg, ast.AST) else next(given) for arg in args],
        keywords=[],
    )
    for new in (call, func, name, *constants):
        ast.copy_location(new, node)
    return call


class _Instrument:
    def __init__(self, equations=frozenset()):
        self.sites = []
        self.equations = equations

    def _site(self, site: Site) -> int:
        self.sites.append(site)
        return len(self.sites) - 1

    def _statement(self, method, node, *args) -> ast.Expr:
        return ast.copy_location(ast.Expr(value=_hook(method, node, *args)), node)

    def body(self, statements, branches, loop=None, header=False):
        """`statements` rewritten. `loop` is the index of the loop they
        are in, and `header` says whether directly in its body."""
        out = []
        for statement in statements:
            match statement:
                case ast.Assign() | ast.AugAssign() | ast.Expr():
                    index = self._site(Site(statement, branches, loop, header))
                    out.append(self._statement("statement", statement, index))
                case ast.Pass() if statement.lineno in self.equations:
                    index = self._site(Site(statement, branches, loop, header))
                    out.append(self._statement("equation", statement, index))
                case ast.If():
                    out.append(self.if_(statement, branches, loop))
                case ast.For():
                    out.append(self.for_(statement, branches, loop, header))
                case ast.While():
                    out.append(self.while_(statement, branches, loop, header))
                case _:
                    out.append(statement)
        return out

    def if_(self, node, branches, loop=None):
        index = self._site(Site(node, branches, loop))
        body = [self._statement("since", node, index, True)]
        body += self.body(node.body, branches + ((index, True),), loop)
        orelse = node.orelse
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            # elif (or an else holding only an if): a branch beside this one
            orelse = [self.if_(orelse[0], branches, loop)]
        elif orelse:
            # the else's "Since" reverses this if's condition
            otherwise = [self._statement("since", node, index, False)]
            orelse = otherwise + self.body(orelse, branches + ((index, False),), loop)
        return ast.copy_location(ast.If(test=node.test, body=body, orelse=orelse), node)

    def for_(self, node, branches, outer=None, header=False):
        """`outer` is the index of the loop this one is in, and `header`
        says whether directly in its body"""
        index = self._site(Site(node, branches, outer, header))
        loop = ast.For(
            target=node.target,
            iter=_hook("passes", node.iter, index, node.iter),
            body=self.body(node.body, branches, index, header=True),
            # a loop's else runs once, after the passes, where the loop is
            orelse=self.body(node.orelse, branches, outer, header),
            type_comment=None,
        )
        return self._ended(loop, node, index)

    def while_(self, node, branches, outer=None, header=False):
        index = self._site(Site(node, branches, outer, header))
        loop = ast.While(
            test=_hook("test", node.test, index, node.test),
            body=self.body(node.body, branches, index, header=True),
            orelse=self.body(node.orelse, branches, outer, header),
        )
        return self._ended(loop, node, index)

    def _ended(self, loop, node, index) -> ast.Try:
        """`loop` followed by the ``end`` hook, however it ends"""
        end = self._statement("end", node, index)
        statement = ast.Try(body=[ast.copy_location(loop, node)], handlers=[], orelse=[], finalbody=[end])
        return ast.copy_location(statement, node)


def instrument(node: ast.If | ast.For | ast.While,
               equations: Collection[int] = frozenset()) -> tuple[ast.Module, list[Site]]:
    """`node` rewritten with calls to the display hooks, and the sites the
    calls name (a call's first argument is its site's index)

    :param equations: the rows of the ``#=`` lines in the statement's
        bodies, each a ``pass`` statement in `node`

    The hooks are ``since(site, holds)`` at the start of each branch,
    where `holds` is ``False`` for an ``else``; ``passes(site, iterable)``
    around a ``for`` loop's iterable, ``test(site, condition)`` around a
    ``while`` loop's condition, which it returns, and ``end(site)`` after
    the loop; and
    ``statement(site)`` in place of each assignment and expression, and
    ``equation(site)`` in place of each ``#=`` line.
    """
    rewriter = _Instrument(frozenset(equations))
    (statement,) = rewriter.body([node], ())
    return ast.Module(body=[statement], type_ignores=[]), rewriter.sites
