"""Index notation on a ``%%kilojoule`` line (roadmap feature 25, step 3):
which subscripts are in it, and how they're written.

``t[i] = sigma[i, j]*n[j]`` gives the name ``t`` the array of its right
side (:func:`target`); plain Python has no ``t`` to put it in. The
arithmetic is :mod:`kilojoule._tensors._index`'s.
"""

from __future__ import annotations

import ast
import copy

import numpy as np
from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING

from .._tensors import _fields, _index, _matrix
from .._uncertainty import _infer

if TYPE_CHECKING:
    from .._tensors._index import Indexed


def parts(node: ast.Subscript) -> list:
    """The indices of subscript `node`, each a node"""
    return list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]


def _is_index(node, namespace) -> bool:
    return isinstance(node, ast.Name) and type(namespace.get(node.id)) is _index.Index


def is_indexed(node: ast.AST, namespace: dict[str, Any]) -> bool:
    """Whether `node` is a subscript with a ``kj.Index`` in it,
    ``sigma[i, j]`` or ``sigma[i, 0]``"""
    return isinstance(node, ast.Subscript) and any(_is_index(part, namespace) for part in parts(node))


def uses(node: ast.AST, namespace: dict[str, Any]) -> bool:
    """Whether expression `node` has index notation in it"""
    return any(is_indexed(child, namespace) for child in ast.walk(node))


def names_index(node: ast.expr, namespace: dict[str, Any]) -> bool:
    """Whether expression `node`, an assignment's right side, is what
    index notation is written with: ``kj.Index("i j")``, or
    ``kj.kronecker`` for a name of the notebook's own"""
    call = isinstance(node, ast.Call)
    path = node.func if call else node
    if not isinstance(path, (ast.Name, ast.Attribute)) or any(
            not isinstance(n, (ast.Name, ast.Attribute, ast.Load)) for n in ast.walk(path)):
        return False
    try:
        value = eval(compile(ast.Expression(path), _infer.cell_filename(), "eval"), namespace)
    except Exception:
        return False
    return value is _index.Index if call else isinstance(value, _index.Kronecker | _index.LeviCivita)


def target(node: ast.Assign, namespace: dict[str, Any]) -> ast.Subscript | None:
    """The target of assignment `node`, ``t[i]``, if it's in index
    notation, else ``None``

    :raises TypeError: for one that can't name a new array
    """
    found = [t for t in node.targets if uses(t, namespace)]
    if not found:
        return None
    if len(node.targets) > 1 or not is_indexed(node.targets[0], namespace) or not isinstance(
            node.targets[0].value, ast.Name):
        raise TypeError("a line in index notation gives one array, as in t[i] = sigma[i, j]*n[j]")
    from ..organization import Column

    (only,), name = found, node.targets[0].value.id
    names = [part.id for part in parts(only) if _is_index(part, namespace)]
    if len(names) < len(parts(only)):
        raise TypeError(f"{ast.unparse(only)} = ...: the left side takes a kj.Index in every place")
    if len({namespace[n] for n in names}) < len(names):
        raise TypeError(f"{ast.unparse(only)} = ...: an index can be on the left side once")
    if isinstance(namespace.get(name), Column):
        raise TypeError(f"{name} is a table's column, so it can't be the array {ast.unparse(only)}: "
                        "use another name")
    return only


def order(node: ast.Subscript, namespace: dict[str, Any]) -> tuple:
    """The names of the indices of target `node`"""
    return tuple(namespace[part.id].name for part in parts(node))


def as_name(node: ast.Assign, only: ast.Subscript) -> tuple[ast.Assign, str]:
    """``(node, source)``: assignment `node` with the name of its target
    `only` in the target's place, and the code that runs it"""
    new = copy.copy(node)
    new.targets = [ast.copy_location(ast.Name(only.value.id, ast.Store()), only)]
    indices = ", ".join(ast.unparse(part) for part in parts(only))
    source = f"{only.value.id} = __import__('kilojoule').tensor({ast.unparse(node.value)}, {indices})"
    return new, source


def _differential(node, namespace):
    """The ``V[i]`` of ``kj.d(V[i])``, half of a derivative, else ``None``"""
    from .calculus import _is_d

    if isinstance(node, ast.Call) and node.args and _is_d(node.func, namespace):
        return node.args[0]
    return None


def check(node: ast.expr, namespace: dict[str, Any]) -> None:
    """Raise ``ValueError`` if an index is in a term of expression `node`
    more than twice: ``a[j]*b[j]*c[j]`` doesn't say which two are summed"""

    def counts(child) -> dict:
        match child:
            case ast.Subscript() if is_indexed(child, namespace):
                found = {}
                for part in parts(child):
                    if _is_index(part, namespace):
                        name = namespace[part.id].name
                        found[name] = found.get(name, 0) + 1
            case ast.BinOp(op=ast.Mult() | ast.Div()):
                found = counts(child.left)
                for name, n in counts(child.right).items():
                    found[name] = found.get(name, 0) + n
            case ast.BinOp(op=ast.Add() | ast.Sub()):
                left, right = counts(child.left), counts(child.right)
                found = {name: max(left.get(name, 0), right.get(name, 0)) for name in (*left, *right)}
            case ast.UnaryOp():
                found = counts(child.operand)
            case ast.Call(func=ast.Attribute(value=value, attr="to")):
                found = counts(value)
            case ast.Call() if (inner := _differential(child, namespace)) is not None:
                found = counts(inner)
            case _:
                for grandchild in ast.iter_child_nodes(child):
                    counts(grandchild)
                return {}
        for name, n in found.items():
            if n > 2:
                raise ValueError(f"the index {name} is in one term {n} times, so it isn't clear which two are "
                                 "summed over: use another index for one pair")
        return found

    counts(node)


def _edge(node, side):
    """The factor at the `side` end of product `node`"""
    while True:
        match node:
            case ast.BinOp(op=ast.Mult()):
                node = getattr(node, side)
            case ast.Call(func=ast.Attribute(value=value, attr="to")):
                node = value
            case _:
                return node


def touch(left: ast.expr, right: ast.expr, namespace: dict[str, Any]) -> bool:
    """Whether the product `left`*`right` puts two factors with indices
    side by side, written with no sign between them: σ_ij n_j"""
    return is_indexed(_edge(left, "right"), namespace) and is_indexed(_edge(right, "left"), namespace)


def subscript(texts: list[str]) -> str:
    """The indices `texts`, LaTeX, as one subscript: ``ij``, or with
    commas if one has more than one character"""
    single = all(len(text) == 1 or (text.startswith("\\") and text[1:].isalpha()) for text in texts)
    return (" " if single else ",").join(texts)


def value_latex(value: Indexed) -> str:
    """An :class:`~kilojoule._tensors._index.Indexed` value as LaTeX: its array
    with its indices as a subscript"""
    from ..display import array_latex, name_to_latex

    whole = _index._worked_out(value)
    if len(whole.indices) > 2:
        return f"\\left( \\cdot \\right)_{{ {subscript([name_to_latex(n) for n in whole.indices])} }}"
    with _matrix.laid_out("columns"):
        return array_latex(_index.ordered(whole, whole.indices),
                           subscript([name_to_latex(n) for n in whole.indices]))


# --------------------------------------------------------------- written out


#: the most terms ``#[expand]`` writes out
MOST_TERMS = 100


class _Writer:
    """Writes expressions in index notation out, element by element, as
    ordinary code: ``sigma[0, 0]*n[0] + sigma[0, 1]*n[1]``

    A 0 or a 1 from a Kronecker delta or the permutation symbol isn't
    written: its term, or it, is left out (``None`` stands for a 0).
    """

    def __init__(self, nodes, namespace, values):
        """
        :param nodes: the line's expressions, for the indices' sizes
        :param values: gives the value of an expression node, or ``None``
        """
        self.namespace, self.values = namespace, values
        self.sizes, self.terms = {}, 0
        for node in nodes:
            for n in ast.walk(node):
                if not is_indexed(n, namespace):
                    continue
                whole = values(n.value)
                if _matrix.is_array(whole) or isinstance(whole, _fields.Coordinates):
                    shape = _matrix.shape(whole) if _matrix.is_array(whole) else (len(whole),)
                    for part, size in zip(parts(n), shape):
                        if _is_index(part, namespace):
                            self.sizes[namespace[part.id].name] = size

    def size(self, name) -> int:
        return self.sizes.get(name, _index.DIMENSIONS)

    def _counts(self, node) -> dict:
        """index name -> how many times product `node` has it"""
        match node:
            case ast.Subscript() if is_indexed(node, self.namespace):
                names = [self.namespace[p.id].name for p in parts(node) if _is_index(p, self.namespace)]
                return {name: names.count(name) for name in names}
            case ast.BinOp(op=ast.Mult() | ast.Div()):
                found = self._counts(node.left)
                for name, n in self._counts(node.right).items():
                    found[name] = found.get(name, 0) + n
                return found
            case ast.BinOp(op=ast.Add() | ast.Sub()):
                # the free indices of a sum, once each
                return {name: 1 for name, n in self._counts(node.left).items() if n == 1}
            case ast.UnaryOp():
                return self._counts(node.operand)
            case ast.Call(func=ast.Attribute(value=value, attr="to")):
                return self._counts(value)
            case ast.Call() if (inner := _differential(node, self.namespace)) is not None:
                return self._counts(inner)
        return {}

    def write(self, node, at):
        """`node` with the indices `at`, name -> number, and each repeated
        index of its terms summed over"""
        match node:
            case ast.BinOp(left=left, op=ast.Add() | ast.Sub(), right=right):
                return self._sum(self.write(left, at), node.op, self.write(right, at))
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return self._negative(self.write(operand, at))
            case ast.Call(func=ast.Attribute(value=value, attr="to")) if uses(value, self.namespace):
                return self.write(value, at)
            case ast.BinOp(left=left, op=ast.Div(), right=right) if not uses(right, self.namespace):
                # (a_0 b_0 + a_1 b_1)/2, not each term over 2
                left = self.write(left, at)
                return None if left is None else ast.BinOp(left, ast.Div(), right)
        summed = [name for name, n in self._counts(node).items() if n == 2 and name not in at]
        total = None
        for numbers in np.ndindex(*(self.size(name) for name in summed)):
            term = self._term(node, {**at, **dict(zip(summed, numbers))})
            self.terms += term is not None
            if self.terms > MOST_TERMS:
                raise ValueError(f"it has more than {MOST_TERMS} terms")
            total = self._sum(total, ast.Add(), term)
        return total

    def _term(self, node, at):
        match node:
            case ast.Subscript() if is_indexed(node, self.namespace):
                key = [at[self.namespace[p.id].name] if _is_index(p, self.namespace) else ast.literal_eval(p)
                       for p in parts(node)]
                whole = self.values(node.value)
                if isinstance(whole, _index.Kronecker | _index.LeviCivita):
                    number = whole[tuple(key)]
                    return None if not number else ast.Constant(1) if number == 1 else self._negative(ast.Constant(1))
                index = [ast.Constant(int(k)) for k in key]
                return ast.Subscript(node.value, index[0] if len(index) == 1 else ast.Tuple(index, ast.Load()),
                                     ast.Load())
            case ast.BinOp(left=left, op=ast.Mult(), right=right):
                return self._product(self._term(left, at), self._term(right, at))
            case ast.BinOp(left=left, op=ast.Div(), right=right):
                left = self._term(left, at)
                return None if left is None else ast.BinOp(left, ast.Div(), self._term(right, at))
            case ast.BinOp(op=ast.Add() | ast.Sub()) | ast.UnaryOp(op=ast.USub()):
                return self.write(node, at)
            case ast.BinOp(left=left, op=op, right=right):
                left = self.write(left, at)
                return None if left is None else ast.BinOp(left, op, self.write(right, at))
            case ast.Call(func=ast.Attribute(value=value, attr="to")) if uses(value, self.namespace):
                return self.write(value, at)
            case ast.Call() if (inner := _differential(node, self.namespace)) is not None:
                inner = self._term(inner, at)  # ∂V_i/∂x_j
                return None if inner is None else ast.Call(node.func, [inner, *node.args[1:]], node.keywords)
            case ast.Call() if uses(node, self.namespace):
                return ast.Call(node.func, [self.write(a, at) or ast.Constant(0) for a in node.args], node.keywords)
        return node

    @staticmethod
    def _is_one(node) -> bool:
        return isinstance(node, ast.Constant) and node.value == 1

    def _negative(self, node):
        if node is None:
            return None
        return node.operand if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) else ast.UnaryOp(
            ast.USub(), node)

    def _product(self, left, right):
        if left is None or right is None:
            return None
        negative = False
        sides = []
        for side in (left, right):
            if isinstance(side, ast.UnaryOp) and isinstance(side.op, ast.USub):
                negative, side = not negative, side.operand
            sides.append(side)
        left, right = sides
        found = right if self._is_one(left) else left if self._is_one(right) else ast.BinOp(left, ast.Mult(), right)
        return self._negative(found) if negative else found

    def _sum(self, left, op, right):
        if isinstance(op, ast.Sub):
            right = self._negative(right)
        if left is None or right is None:
            return right if left is None else left
        if isinstance(right, ast.UnaryOp) and isinstance(right.op, ast.USub):
            return ast.BinOp(left, ast.Sub(), right.operand)
        return ast.BinOp(left, ast.Add(), right)


def written_out(sides: list[ast.expr], names: Sequence[str], namespace: dict[str, Any], values: Callable) -> list:
    """For each element of a line in index notation, ``(index, [code for
    each side])``: the sides with their sums written out

    :param sides: the line's expressions, nodes
    :param names: the free indices, names in order
    :param values: gives the value of an expression node, or ``None``
    :raises ValueError: for one with too many terms to read
    """
    writer = _Writer(sides, namespace, values)
    found = []
    for numbers in np.ndindex(*(writer.size(name) for name in names)):
        at = dict(zip(names, numbers))
        found.append((numbers, [ast.unparse(ast.fix_missing_locations(writer.write(side, at) or ast.Constant(0)))
                                for side in sides]))
    return found
