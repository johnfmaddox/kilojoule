"""Vector calculus on a ``%%kilojoule`` line:
``kj.grad(T, xy)`` is shown as ∇T, ``kj.div(q, xy)`` as ∇·q,
``kj.curl(V, xyz)`` as ∇×V and ``kj.laplacian(T, xy)`` as ∇²T. With
``#[expand]``, each is written out in its coordinates. The values are
:mod:`kilojoule._tensors._fields`'s.
"""

from __future__ import annotations

import ast
from typing import Any, TYPE_CHECKING

from .._tensors import _fields, _matrix

if TYPE_CHECKING:
    from .._tensors._fields import Cartesian, Cylindrical, Spherical
    from .render import Rendered, Renderer

OPERATORS = {"grad": "\\nabla ", "div": "\\nabla \\cdot ", "curl": "\\nabla \\times ", "laplacian": "\\nabla^{2} "}

#: what multiplies each component's derivative: (the factor in front,
#: what's inside the derivative with the component), by coordinate
_DIV = {
    "Cartesian": [("", ""), ("", ""), ("", "")],
    "Cylindrical": [("\\frac{1}{@r}", "@r"), ("\\frac{1}{@r}", ""), ("", "")],
    "Spherical": [("\\frac{1}{@r^{2}}", "@r^{2}"), ("\\frac{1}{@r \\sin @t}", "\\sin @t"),
                  ("\\frac{1}{@r \\sin @t}", "")],
}
#: the same of the Laplacian: what's inside multiplies the derivative
_LAPLACIAN = {
    "Cartesian": [("", ""), ("", ""), ("", "")],
    "Cylindrical": [("\\frac{1}{@r}", "@r"), ("\\frac{1}{@r^{2}}", ""), ("", "")],
    "Spherical": [("\\frac{1}{@r^{2}}", "@r^{2}"), ("\\frac{1}{@r^{2} \\sin @t}", "\\sin @t"),
                  ("\\frac{1}{@r^{2} \\sin^{2} @t}", "")],
}
_GRAD = {
    "Cartesian": ["", "", ""],
    "Cylindrical": ["", "\\frac{1}{@r}", ""],
    "Spherical": ["", "\\frac{1}{@r}", "\\frac{1}{@r \\sin @t}"],
}
#: each component of the curl: two terms, (front, inside, component, by)
_CURL = {
    "Cartesian": [[("", "", 2, 1), ("", "", 1, 2)], [("", "", 0, 2), ("", "", 2, 0)],
                  [("", "", 1, 0), ("", "", 0, 1)]],
    "Cylindrical": [[("\\frac{1}{@r}", "", 2, 1), ("", "", 1, 2)], [("", "", 0, 2), ("", "", 2, 0)],
                    [("\\frac{1}{@r}", "@r", 1, 0), ("\\frac{1}{@r}", "", 0, 1)]],
    "Spherical": [[("\\frac{1}{@r \\sin @t}", "\\sin @t", 2, 1), ("\\frac{1}{@r \\sin @t}", "", 1, 2)],
                  [("\\frac{1}{@r \\sin @t}", "", 0, 2), ("\\frac{1}{@r}", "@r", 2, 0)],
                  [("\\frac{1}{@r}", "@r", 1, 0), ("\\frac{1}{@r}", "", 0, 1)]],
}


def _names(node) -> set:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def _d(renderer, coordinates) -> str:
    """∂, or d for a field of one coordinate"""
    from .forms import _differential_d

    return "\\partial" if len(coordinates) > 1 else _differential_d(renderer)


def operator(node: ast.AST, namespace: dict[str, Any]) -> str | None:
    """``"grad"``, ``"div"``, ``"curl"`` or ``"laplacian"`` for a call of
    one with a field and its coordinates, else ``None``"""
    if not isinstance(node, ast.Call):
        return None
    name = _matrix.function_name(node, namespace)
    return name if name in OPERATORS and node.args else None


def uses(node: ast.expr, namespace: dict[str, Any]) -> bool:
    """Whether expression `node` has one of the operators in it"""
    return any(operator(child, namespace) for child in ast.walk(node))


def coordinates_call(node: ast.AST, namespace: dict[str, Any]) -> bool:
    """Whether `node` is ``kj.Cartesian(x, y)``, or another system's"""
    return isinstance(node, ast.Call) and _matrix.function_name(node, namespace) == "coordinates"


def starts(node: ast.expr, namespace: dict[str, Any]) -> bool:
    """Whether product or term `node` starts with ∇, so that what's before
    it is written with no sign between: k ∇T"""
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.MatMult):
        node = node.left
    return operator(node, namespace) is not None


def ends(node: ast.expr, namespace: dict[str, Any]) -> bool:
    """Whether factor `node` ends with an operator, whose field would take
    in what's after it: (∇T) · V, not ∇T · V"""
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.MatMult):
        node = node.right
    return operator(node, namespace) is not None


def value_latex(coordinates: Cylindrical) -> str:
    """A coordinate system as a line shows it"""
    from ..display import name_to_latex

    names = ",\\ ".join(name_to_latex(str(s)) for s in coordinates.symbols)
    return f"\\text{{{coordinates.title} coordinates}}\\ \\left( {names} \\right)"


class Written:
    """Writes the operators out in their coordinates, for `renderer`"""

    def __init__(self, renderer: Renderer) -> None:
        self.renderer = renderer
        self.namespace = renderer.evaluator.namespace

    # ------------------------------------------------------------- parts

    def coordinates(self, node: ast.Call) -> Cartesian | Cylindrical | Spherical:
        found = node.args[1] if len(node.args) > 1 else next(
            (kw.value for kw in node.keywords if kw.arg == "coordinates"), None)
        outcome = self.renderer.evaluator.outcome(found) if found is not None else None
        value = outcome.value if outcome is not None and outcome.ok else None
        return value if isinstance(value, _fields.Coordinates) else None

    def _name(self, coordinates, place) -> str:
        from ..display import name_to_latex

        role = coordinates.roles[place]
        return name_to_latex(str(coordinates.symbols[list(coordinates.given).index(role)]))

    def _put(self, text, coordinates) -> str:
        """`text` with the names of r and θ in it; without θ, sin θ is 1"""
        if "@t" in text:
            text = text.replace("@t", self._name(coordinates, 1))
        return text.replace("@r", self._name(coordinates, 0)) if "@r" in text else text

    def _by(self, coordinates, place, of, order=1) -> str:
        """∂(of)/∂u, u the coordinate at `place`"""
        d = _d(self.renderer, coordinates)
        power = f"^{{{order}}}" if order > 1 else ""
        return f"\\frac{{ {d}{power} {of} }}{{ {d} {self._name(coordinates, place)}{power} }}"

    def _apply(self, coordinates, place, inside) -> str:
        """∂/∂u (inside)"""
        d = _d(self.renderer, coordinates)
        return f"\\frac{{ {d} }}{{ {d} {self._name(coordinates, place)} }} \\left( {inside} \\right)"

    def _text(self, node) -> str:
        """`node` as a derivative is taken of it"""
        from .render import _is_operation, _is_sum

        text = self.renderer.render(node).symbolic.strip()
        compound = _is_sum(node) or _is_operation(node) or operator(node, self.namespace)
        return f"\\left( {text} \\right)" if compound else text

    def _shape(self, node):
        outcome = self.renderer.evaluator.outcome(node)
        return _matrix.shape(outcome.value) if outcome.ok else ()

    def component(self, node: ast.expr, coordinates: Cartesian | Cylindrical | Spherical, place: int) -> str:
        """The component of vector field `node` at `place`"""
        inner = operator(node, self.namespace)
        if inner == "grad" and (own := self.coordinates(node)) is not None:
            return self.gradient(node, own, place)
        given = list(coordinates.places)
        match node:
            case ast.BinOp(left=left, op=ast.Mult(), right=right):
                if self._shape(left) == () and self._shape(right) != ():
                    factor = self.renderer.render(left).symbolic.strip()
                    from .render import _is_sum

                    return (f"\\left( {factor} \\right)" if _is_sum(left) else factor) + " \\, " + self.component(
                        right, coordinates, place)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return f"-{self.component(operand, coordinates, place)}"
            case ast.Call(func=ast.Attribute(value=value, attr="to")) if inner is None:
                return self.component(value, coordinates, place)
            case ast.Call(args=[ast.List(elts=items) | ast.Tuple(elts=items), *_]) if (
                _matrix.function_name(node, self.namespace) == "vector" and len(items) == len(given)
            ):
                return self._text(items[given.index(place)])
        if len(coordinates) == 1 and self._shape(node) == ():
            return self._text(node)
        from ..display import subscript_base

        if isinstance(node, ast.Name):
            with _matrix.elementwise():  # a component's symbol is plain in any style of vectors
                base = subscript_base(self._text(node))
        else:
            base = self._text(node)
        return f"{{{base}}}_{{{self._name(coordinates, place)}}}"

    # --------------------------------------------------------- operators

    def gradient(self, node: ast.Call, coordinates: Cartesian, place: int) -> str:
        front = _GRAD[type(coordinates).__name__][place]
        return f"{self._put(front, coordinates)} {self._by(coordinates, place, self._text(node.args[0]))}".strip()

    def _sum(self, terms) -> str:
        return " + ".join(terms)

    def _term(self, coordinates, front, inside, of, by) -> str:
        front, inside = self._put(front, coordinates), self._put(inside, coordinates)
        if not inside and "\\frac" not in of and "\\, " not in of and not of.startswith("-"):
            return f"{front} {self._by(coordinates, by, of)}".strip()
        if inside and of.startswith("-"):
            of = f"\\left( {of} \\right)"
        return f"{front} {self._apply(coordinates, by, f'{inside} \\, {of}' if inside else of)}".strip()

    def rows(self, node: ast.Call) -> str | list[str]:
        """What `node`, a call of an operator, is written out: one text
        for a scalar, a list for a vector, or ``None`` if it's left as it
        is"""
        name, coordinates = operator(node, self.namespace), self.coordinates(node)
        if coordinates is None:
            return None
        system, field = type(coordinates).__name__, node.args[0]
        if name == "grad":
            return [self.gradient(node, coordinates, place) for place in coordinates.places]
        size = len(self._shape(field))
        if name == "laplacian":
            if size:
                return None  # ∇²V: ∇(∇·V) − ∇×(∇×V), too long in cylindrical coordinates
            terms = []
            of = self._text(field)
            for place in coordinates.places:
                front, inside = _LAPLACIAN[system][place]
                if inside:
                    terms.append(self._term(coordinates, front, inside, self._by(coordinates, place, of), place))
                else:
                    terms.append(f"{self._put(front, coordinates)} {self._by(coordinates, place, of, 2)}".strip())
            return self._sum(terms)
        if size == 2:
            return None  # the divergence of a tensor: index notation says it better
        if name == "div":
            return self._sum([self._term(coordinates, *_DIV[system][place],
                                         self.component(field, coordinates, place), place)
                              for place in coordinates.places])
        items = []
        for pair in _CURL[system]:
            text = ""
            for sign, (front, inside, k, by) in zip(("", "-"), pair):
                if k in coordinates.places and by in coordinates.places:
                    text += f" {sign or ('+' if text else '')} " + self._term(
                        coordinates, front, inside, self.component(field, coordinates, k), by)
            items.append(text.strip() or "0")
        return items


def render(renderer: Renderer, node: ast.Call, name: str) -> Rendered:
    """The call `node` of operator `name` as LaTeX: ∇T, or written out if
    the renderer is asked to (``written_out``)"""
    from .render import Rendered, _is_operation, _is_sum

    if renderer.written_out:
        rows = Written(renderer).rows(node)
        if isinstance(rows, list):
            # full-size fractions, with room between the rows
            text = " \\\\[4pt] ".join(row.replace("\\frac", "\\dfrac") for row in rows)
            text = f"\\begin{{pmatrix}}{text}\\end{{pmatrix}}"
            return Rendered(text, text)
        if rows is not None:
            alone = " + " not in rows or any(node is term for term in renderer.written_out)
            text = rows if alone else f"\\left[ {rows} \\right]"
            return Rendered(text, text)
    field = node.args[0]
    with renderer.binding(_names(field)):
        shown = renderer.render(field).symbolic.strip()
    inner = operator(field, renderer.evaluator.namespace)
    if _is_sum(field) or _is_operation(field) or (inner and not (inner == "grad" and name in ("div", "curl"))):
        shown = f"\\left( {shown} \\right)"
    text = f"{OPERATORS[name]}{shown}"
    return Rendered(text, text)


def added(node: ast.expr) -> list:
    """The terms of expression `node` with a + before them, which need no
    brackets"""
    match node:
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            return added(left) + added(right)
        case ast.BinOp(left=left, op=ast.Sub(), right=right):
            fraction = isinstance(right, ast.BinOp) and isinstance(right.op, ast.Div)
            return added(left) + (added(right) if fraction else [])
        case ast.BinOp(left=left, op=ast.Div()):
            return added(left)  # a numerator
    return [node]


def written_out(renderer: Renderer, node: ast.expr) -> str:
    """Expression `node` with its operators written out (``#[expand]``)"""
    renderer.written_out = added(node) + [None]
    try:
        with renderer.binding(_names(node)):
            return renderer.render(node).symbolic.strip()
    finally:
        renderer.written_out = []
