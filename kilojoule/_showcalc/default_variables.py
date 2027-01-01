"""Names that are independent variables without being declared, and ``d(...)``

``t``, ``x``, ``y``, ``z`` and ``r`` (the ``solver.variables`` setting, which
also gives their units) become independent variables in a ``%%kilojoule``
cell that uses them as one: what a derivative is taken with respect to, what
an integral is over, or what an unknown is a function of::

    h = g*t**2/2
    V = d(h)/d(t)

Anywhere else such a name is what it would be without this: an unknown, a
value, or a table's column. So an equation can still be solved for ``t``,
and a value left out of a calculation is still noticed.

``d(...)`` is ``kj.d(...)``. Only a call is: ``d`` alone is a name like any
other, such as a diameter.
"""

from __future__ import annotations

import ast
import re
import types
from typing import Any

from . import calculus

_CALL_OF_D = re.compile(r"(?<![\w.])d\s*\(")
_SCOPES = (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


# ---------------------------------------------------------------- d(...)


def _own_d(tree, namespace) -> bool:
    """Whether the notebook has a function of its own named ``d``, which
    ``d(...)`` then calls: one it defines, or an unknown function"""
    from . import unknowns

    value = namespace.get("d")
    if value is not None and value is not calculus.d:
        if calculus.is_callable(value) or (callable(value) and not hasattr(value, "magnitude")):
            return True
    entry = unknowns.registry(namespace).entries.get("d")
    if entry is not None and calculus.is_function(entry.value):
        return True
    for node in ast.walk(tree):
        match node:
            case ast.FunctionDef(name="d") | ast.AsyncFunctionDef(name="d") | ast.ClassDef(name="d"):
                return True
            case ast.Assign(targets=targets, value=given) if any(
                isinstance(name, ast.Name) and name.id == "d" for target in targets for name in ast.walk(target)
            ):
                # d = lambda x: ..., or d = Unknown("m", of=t)
                if isinstance(given, ast.Lambda) or (
                        isinstance(given, ast.Call) and any(kw.arg == "of" for kw in given.keywords)):
                    return True
    return False


def _module_name(namespace) -> str | None:
    """The name the notebook has kiloJoule under: ``"kj"``"""
    if isinstance(namespace.get("kj"), types.ModuleType) and calculus.is_kilojoule(namespace["kj"]):
        return "kj"
    return next((name for name, value in list(namespace.items())
                 if isinstance(value, types.ModuleType) and calculus.is_kilojoule(value)), None)


def written_out(source: str, namespace: dict[str, Any]) -> str:
    """A cell's code with each ``d(...)`` written ``kj.d(...)``, on the
    same line, unless the notebook has a function of its own named ``d``

    :param source: the cell's code
    :param namespace: the notebook's names
    """
    if not _CALL_OF_D.search(source):
        return source
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source  # the cell says so itself
    places = {(node.func.lineno, node.func.col_offset) for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "d"}
    module = _module_name(namespace) if places else None
    if module is None or _own_d(tree, namespace):
        return source
    lines = source.split("\n")
    for row, column in sorted(places, reverse=True):
        # columns are counted in bytes
        line = lines[row - 1].encode("utf-8")
        if line[column:column + 1] == b"d":
            lines[row - 1] = (line[:column] + f"{module}.".encode() + line[column:]).decode("utf-8")
    return "\n".join(lines)


# ------------------------------------------------- names used as variables


def _called(node, namespace, name, function) -> bool:
    """Whether call `node` calls kiloJoule's `function`, as ``kj.name``
    or by a name the notebook has it under"""
    match node.func:
        case ast.Attribute(value=ast.Name(id=module), attr=attribute):
            return attribute == name and calculus.is_kilojoule(namespace.get(module))
        case ast.Name(id=own):
            return namespace.get(own) is function
    return False


def _walk(node):
    """`node` and what's in it, without the bodies of functions: their
    names are looked up when they're called"""
    yield node
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, _SCOPES):
            yield from _walk(child)


def used_as_variables(node: ast.AST, namespace: dict[str, Any]) -> set[str]:
    """The names `node`, a cell or a statement, uses as an independent
    variable: the ``t`` of ``kj.d(h)/kj.d(t)``, of
    ``kj.Integral(f, (t, a, b))`` and of ``Unknown("m", of=t)``"""
    from .unknowns import Unknown

    found = set()
    for child in _walk(node):
        match child:
            case ast.BinOp(op=ast.Div(), right=below):
                name = calculus._differential_of(below, namespace)
                if name is not None:
                    found.add(name)
            case ast.Call(keywords=keywords) if _called(child, namespace, "Unknown", Unknown):
                for keyword in keywords:
                    if keyword.arg == "of":
                        items = keyword.value.elts if isinstance(keyword.value, ast.Tuple) else [keyword.value]
                        found |= {item.id for item in items if isinstance(item, ast.Name)}
            case ast.Call(args=[_, ast.Name(id=name)]) if _called(child, namespace, "Integral", calculus.Integral):
                found.add(name)
            case ast.Call(args=[_, ast.Tuple(elts=[ast.Name(id=name), *_])]) if _called(
                    child, namespace, "Integral", calculus.Integral):
                found.add(name)
    return found


def limits_of(tree: ast.AST, name: str, namespace: dict[str, Any]) -> list[ast.expr]:
    """The limits that integrals over `name` have in a cell, in the order
    written: a variable takes its units from them"""
    found = []
    for child in _walk(tree):
        match child:
            case ast.Call(args=[_, ast.Tuple(elts=[ast.Name(id=variable), *limits])]) if (
                variable == name and _called(child, namespace, "Integral", calculus.Integral)
            ):
                found.extend(limits)
    return sorted(found, key=lambda node: (node.lineno, node.col_offset))


def read_alone(node: ast.AST) -> set[str]:
    """The names `node` reads other than with an index: the ``x`` of
    ``3*x``, and not that of ``x[1]``"""
    indexed = {id(child.value) for child in _walk(node) if isinstance(child, ast.Subscript)}
    return {child.id for child in _walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and id(child) not in indexed}


def worked_with(node: ast.AST) -> set[str]:
    """The names an assignment calculates with, as in ``s = v*t``: what a
    table's whole column can't be"""
    if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
        return set()
    return {child.id for part in _walk(node.value) if isinstance(part, (ast.BinOp, ast.UnaryOp))
            for child in ast.iter_child_nodes(part) if isinstance(child, ast.Name)}


def calls_only(node: ast.AST, name: str) -> bool:
    """Whether `node` has `name` only where it's called: ``d(h)``"""
    called = {id(child.func) for child in ast.walk(node) if isinstance(child, ast.Call)}
    return all(id(child) in called for child in ast.walk(node) if isinstance(child, ast.Name) and child.id == name)
