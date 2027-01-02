"""The rate of change of an equation: ``kj.d(2*s_A + s_B == l)/kj.d(t)``

A constraint, such as a rope's fixed length, ties positions together, and
its rate of change ties their velocities. A line of a ``%%kilojoule`` cell
that is the derivative of an equation is replaced, before the cell is read,
by the equation it gives, ``2*v_A + v_B == 0``, so the rest of the cell, the
solver among it, takes it as an equation written there.

The derivative is taken term by term, with the terms in the order they were
written. What changes with time is told from the names: under the dynamics
preset the rate of a position ``s_A`` is the velocity ``v_A``, that of a
velocity an acceleration ``a_A``, and so on. A coordinate ``x_A`` has the
rate ``xdot_A``, shown with a dot. Every other name is a constant, unless
the line says that it varies.
"""

from __future__ import annotations

import ast
import re
from typing import Any

#: the rate of a name that starts like one of these, by how it starts
PAIRS = {"s": "v", "v": "a", "theta": "omega", "omega": "alpha"}
#: a name with no such partner has its rate shown with a dot: x, xdot, xddot
DOTTED = ("x", "y", "z")
#: a table's column that is a position vector: r["A"] has the rate v["A"], where r_w alone is a radius
TABLE_PAIRS = {**PAIRS, "r": "v"}

_ZERO, _ONE = ast.Constant(0), ast.Constant(1)
_START = re.compile(r"[A-Za-z]+")


class _NotOne(Exception):
    """The line isn't the derivative of an equation"""


def _is_d(node) -> bool:
    """Whether `node` is a call of ``kj.d`` or ``d``"""
    return isinstance(node, ast.Call) and (isinstance(node.func, ast.Attribute) and node.func.attr == "d"
                                           or isinstance(node.func, ast.Name) and node.func.id == "d")


def _whole(node, what):
    if node is None:
        return 1
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool) and node.value > 0:
        return node.value
    raise ValueError(f"the order of {what} is a whole number of 1 or more")


def _parts(statement):
    """``(equation, order, names that vary)`` of a line that is the
    derivative of an equation; raises :class:`_NotOne` for any other"""
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.BinOp) \
            or not isinstance(statement.value.op, ast.Div):
        raise _NotOne
    above, below = statement.value.left, statement.value.right
    if not _is_d(above) or not above.args or not isinstance(above.args[0], ast.Compare):
        raise _NotOne
    equation = above.args[0]
    if len(equation.ops) != 1 or not isinstance(equation.ops[0], ast.Eq):
        raise ValueError("kj.d(...) takes the derivative of one equation, left == right")
    power = None
    if isinstance(below, ast.BinOp) and isinstance(below.op, ast.Pow):
        below, power = below.left, below.right
    if not _is_d(below) or len(below.args) != 1:
        raise ValueError("the derivative of an equation is divided by kj.d(t): kj.d(left == right)/kj.d(t)")
    order = _whole(above.args[1] if len(above.args) > 1 else None, "kj.d(...)")
    if order != _whole(power, "kj.d(t)**n"):
        raise ValueError("the orders differ: a second derivative is kj.d(left == right, 2)/kj.d(t)**2")
    varying = set()
    for keyword in above.keywords:
        if keyword.arg != "varying":
            raise ValueError(f"kj.d of an equation takes varying=, not {keyword.arg}=")
        items = keyword.value.elts if isinstance(keyword.value, (ast.Tuple, ast.List)) else [keyword.value]
        if not all(isinstance(item, ast.Name) for item in items):
            raise ValueError("varying= is a name in the equation, or a tuple of them: varying=(L, phi)")
        varying |= {item.id for item in items}
    return equation, order, varying


def _dotted(name):
    """A name's rate shown with a dot: ``x_A`` -> ``xdot_A`` -> ``xddot_A``"""
    start = _START.match(name).group()
    rest = name[len(start):]
    for end, more in (("dddot", "ddddot"), ("ddot", "dddot"), ("dot", "ddot")):
        if start.endswith(end) and len(start) > len(end):
            return start[:-len(end)] + more + rest
    return f"{start}dot{rest}"


class _Rates:
    """Takes the derivative of an expression of a cell with time

    :param pairs: whether names have the dynamics preset's partners
    :param varying: the names the line says vary
    """

    def __init__(self, pairs: bool, varying: set[str]) -> None:
        self.pairs, self.varying = pairs, varying

    def name(self, name: str) -> str | None:
        """The name of a name's rate; ``None`` for a constant"""
        start = _START.match(name)
        start = start.group() if start else ""
        if self.pairs and start in PAIRS:
            return PAIRS[start] + name[len(start):]
        plain = re.sub(r"d+ot$", "", start)
        if name in self.varying or (plain != start and plain) or (self.pairs and start in DOTTED):
            return _dotted(name)
        return None

    def of(self, node: ast.expr) -> ast.expr:
        """The derivative of `node`, with its zeros and ones left out"""
        match node:
            case ast.Constant():
                return _ZERO
            case ast.Name():
                found = self.name(node.id)
                return _ZERO if found is None else ast.Name(found)
            case ast.Subscript(value=ast.Name(id=table)):
                if self.pairs and table in TABLE_PAIRS:
                    return ast.Subscript(ast.Name(TABLE_PAIRS[table]), node.slice)
                return _ZERO
            case ast.UnaryOp(op=ast.USub()):
                return _negative(self.of(node.operand))
            case ast.UnaryOp(op=ast.UAdd()):
                return self.of(node.operand)
            case ast.BinOp(op=ast.Add()):
                return _sum(self.of(node.left), self.of(node.right))
            case ast.BinOp(op=ast.Sub()):
                return _sum(self.of(node.left), self.of(node.right), ast.Sub())
            case ast.BinOp(op=ast.Mult()):
                return _sum(_product(self.of(node.left), node.right), _product(node.left, self.of(node.right)))
            case ast.BinOp(op=ast.Div()):
                top, bottom = self.of(node.left), self.of(node.right)
                if bottom is _ZERO:
                    return _ZERO if top is _ZERO else ast.BinOp(top, ast.Div(), node.right)
                return ast.BinOp(_sum(_product(top, node.right), _product(node.left, bottom), ast.Sub()), ast.Div(),
                                 ast.BinOp(node.right, ast.Pow(), ast.Constant(2)))
            case ast.BinOp(op=ast.Pow()):
                if self.of(node.right) is not _ZERO:
                    raise ValueError(f"the power in {ast.unparse(node)} changes with time, which isn't taken apart here")
                inner = self.of(node.left)
                return _product(_product(node.right, _power(node.left, node.right)), inner)
            case ast.Call(args=[argument], keywords=[]):
                inner = self.of(argument)
                if inner is _ZERO:
                    return _ZERO
                if (node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")) == "sqrt":
                    half = _halved(inner)  # sqrt(x**2 + h**2): the 2 of x**2's rate goes with the root's
                    return ast.BinOp(inner, ast.Div(), ast.BinOp(ast.Constant(2), ast.Mult(), node)) if half is None \
                        else ast.BinOp(half, ast.Div(), node)
                return _product(self._outer(node, argument), inner)
            case ast.Call():
                if all(self.of(part) is _ZERO for part in [*node.args, *(k.value for k in node.keywords)]):
                    return _ZERO
        if not any(self._changes(part) for part in ast.walk(node)):
            return _ZERO
        raise ValueError(f"the rate of change of {ast.unparse(node)} isn't known here: write the equation with sums, "
                         "products, powers, square roots, sines and cosines")

    def _changes(self, node):
        return isinstance(node, ast.Name) and self.name(node.id) is not None \
            or isinstance(node, ast.Subscript) and self.of(node) is not _ZERO

    @staticmethod
    def _outer(call, argument):
        """The derivative of a function of one argument with that argument"""
        function = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")

        def called(name):
            func = ast.Attribute(call.func.value, name) if isinstance(call.func, ast.Attribute) else ast.Name(name)
            return ast.Call(func, [argument], [])

        two = ast.Constant(2)
        match function:
            case "sin":
                return called("cos")
            case "cos":
                return _negative(called("sin"))
            case "tan":
                return ast.BinOp(_ONE, ast.Div(), ast.BinOp(called("cos"), ast.Pow(), two))
            case "exp":
                return call
            case "ln" | "log":
                return ast.BinOp(_ONE, ast.Div(), argument)
        raise ValueError(f"the rate of change of {ast.unparse(call)} isn't known here: write the equation with sums, "
                         "products, powers, square roots, sines and cosines")


def _negative(node):
    if node is _ZERO:
        return _ZERO
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return node.operand
    return ast.UnaryOp(ast.USub(), node)


def _sum(left, right, op=None):
    op = op or ast.Add()
    if right is _ZERO:
        return left
    if left is _ZERO:
        return right if isinstance(op, ast.Add) else _negative(right)
    if isinstance(right, ast.UnaryOp) and isinstance(right.op, ast.USub):  # a + -b is a - b
        return ast.BinOp(left, ast.Sub() if isinstance(op, ast.Add) else ast.Add(), right.operand)
    if isinstance(op, ast.Add) and isinstance(right, ast.BinOp) and isinstance(right.op, (ast.Add, ast.Sub)):
        return ast.BinOp(_sum(left, right.left), right.op, right.right)  # a + (b + c) needs no parentheses
    return ast.BinOp(left, op, right)


def _product(left, right):
    if left is _ZERO or right is _ZERO:
        return _ZERO
    if left is _ONE or isinstance(left, ast.Constant) and left.value == 1:
        return right
    if right is _ONE or isinstance(right, ast.Constant) and right.value == 1:
        return left
    for first, second in ((left, right), (right, left)):  # a sign goes in front
        if isinstance(first, ast.UnaryOp) and isinstance(first.op, ast.USub):
            inner = (first.operand, second) if first is left else (second, first.operand)
            return _negative(_product(*inner))
    # r*(-sin(theta)*omega) and 2*(x*xdot) are written with no parentheses
    if isinstance(right, ast.BinOp) and isinstance(right.op, ast.Mult):
        return _product(_product(left, right.left), right.right)
    # xdot*xdot is a square
    if ast.dump(left) == ast.dump(right):
        return ast.BinOp(right, ast.Pow(), ast.Constant(2))
    if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mult) and ast.dump(left.right) == ast.dump(right):
        return ast.BinOp(left.left, ast.Mult(), ast.BinOp(right, ast.Pow(), ast.Constant(2)))
    return ast.BinOp(left, ast.Mult(), right)


def _halved(node):
    """`node` with a 2 taken out of each of its terms; ``None`` if one has none"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, right = _halved(node.left), _halved(node.right)
        return None if left is None or right is None else ast.BinOp(left, node.op, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _halved(node.operand)
        return None if inner is None else _negative(inner)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if isinstance(node.left, ast.Constant) and node.left.value == 2:
            return node.right
        inner = _halved(node.left)
        return None if inner is None else ast.BinOp(inner, ast.Mult(), node.right)
    return None


def _power(base, exponent):
    if isinstance(exponent, ast.Constant) and isinstance(exponent.value, (int, float)):
        less = exponent.value - 1
        return _ONE if less == 0 else base if less == 1 else ast.BinOp(base, ast.Pow(), ast.Constant(less))
    return ast.BinOp(base, ast.Pow(), ast.BinOp(exponent, ast.Sub(), _ONE))


def rate_of(equation: str | ast.Compare, order: int = 1, varying: Any = (), pairs: bool | None = None) -> str:
    """The equation between the rates of change of an equation's two sides

    :param equation: the equation, as code
    :param order: how many times the derivative is taken
    :param varying: names that change with time beside those their
        spelling says do
    :param pairs: whether names have the dynamics preset's partners
        (default: whether that preset is in use)
    :returns: the equation it gives, as code
    :raises ValueError: if nothing in it changes with time, or for a
        function whose derivative isn't known here
    """
    if isinstance(equation, str):
        equation = ast.parse(equation, mode="eval").body
    rates = _Rates(_in_use() if pairs is None else pairs, set(varying))
    left, right = equation.left, equation.comparators[0]
    written = ast.unparse(equation)
    for _ in range(order):
        left, right = rates.of(left), rates.of(right)
    if left is _ZERO and right is _ZERO:
        raise ValueError(f"nothing in {written} changes with time by its name. Under kj.setup(\"dynamics\") s, v, x, y, z, "
                         "theta and omega do; say which others do with varying=, as in kj.d(L == 2*b, varying=(L, b))/kj.d(t)")
    return ast.unparse(ast.fix_missing_locations(ast.Compare(left, [ast.Eq()], [right])))


def _in_use() -> bool:
    """Whether the names of the dynamics preset are in effect"""
    from .. import _setup

    return "x" in _setup.name_kinds()


def replaced(source: str) -> tuple[str, dict[int, tuple[ast.Compare, int]]]:
    """A cell's code with each line that is the derivative of an equation
    replaced by the equation it gives, on the same line

    :param source: the cell's code
    :returns: the code, and for each line replaced, by its number from 1,
        the equation it was the derivative of, and the derivative's order
    """
    if "==" not in source or not re.search(r"\bd\(", source):
        return source, {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source, {}  # the cell says so itself
    lines, found = source.split("\n"), {}
    for statement in reversed(tree.body):
        try:
            equation, order, varying = _parts(statement)
        except _NotOne:
            continue
        try:
            new = rate_of(equation, order, varying)
        except ValueError as error:
            error.add_note(f"Raised by: {ast.unparse(statement)}")
            raise
        first, last = statement.lineno - 1, statement.end_lineno - 1
        # columns are counted in bytes; what follows the statement, a marker among it, stays
        after = lines[last].encode("utf-8")[statement.end_col_offset:].decode("utf-8")
        before = lines[first].encode("utf-8")[:statement.col_offset].decode("utf-8")
        lines[first:last + 1] = [before + new + after] + [""]*(last - first)
        found[first + 1] = equation, order
    return "\n".join(lines), found
