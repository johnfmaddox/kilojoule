"""Vectors and matrices with units: ``kj.vector``,
``kj.matrix`` and the functions of them, ``kj.inv``, ``kj.det``,
``kj.norm``, ``kj.dot`` and ``kj.cross``.

A vector or a matrix is a :class:`~kilojoule.units.Quantity` holding a
numpy array, marked as one (:func:`is_marked`) so a ``%%kilojoule`` line
shows it as a column rather than a list of values. pint keeps one unit
for a whole array, so one whose elements have different dimensions, such
as a beam's stiffness matrix (kN/m, kN and kN·m), is a
:class:`MixedArray` of quantities.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import operator
import types
from typing import Any, TYPE_CHECKING

import numpy as np
from collections.abc import Iterator

from .. import _uncertainty as _package
from .._uncertainty import _core, _symbolic

if TYPE_CHECKING:
    from ..units import Quantity
    from ._fields import Cartesian

_MARK = "kilojoule_matrix"


def mark(value: Quantity | MixedArray) -> Quantity | MixedArray:
    """`value`, a quantity holding an array, marked as a vector or matrix"""
    if hasattr(value, "units") and np.ndim(value.magnitude):
        value.__dict__[_MARK] = True
    return value


def is_marked(value: Any) -> bool:
    """Whether `value` was made a vector or matrix (``kj.vector``, or
    arithmetic on one), rather than an array of values"""
    return isinstance(value, MixedArray) or bool(getattr(value, "__dict__", {}).get(_MARK))


def _rebuilt(array, numbers, spread=None):
    """`numbers` as a quantity like `array`: in its units, and shown as it
    is; with the uncertainty `spread`, if one is given"""
    from ..units import display_units, mark_temperature

    found = mark_temperature(type(array)(numbers, array.units), display_units(array))
    if spread is not None:
        _core.attach(found, spread)
    return mark(found) if is_marked(array) else found


def _gathered(found, items, units):
    """`found`, the quantity put together from `items`, with the
    uncertainty of each of them"""
    if not _core.tracking():
        return found
    if not _core.is_numeric(found.magnitude):
        if not any(_symbolic.changes_of(item) for item in items.flat):
            return found
        converted = np.empty(items.shape, dtype=object)
        for index in np.ndindex(*items.shape):
            converted[index] = items[index].to(units) if hasattr(items[index], "units") else items[index]
        return _symbolic.gathered(found, converted)
    spreads = [_core.spread_of(item) for item in items.flat]
    if not any(spread is not None for spread in spreads):
        return found
    spreads = [None if spread is None else _core.spread_of(item.to(units)) for item, spread in zip(items.flat, spreads)]
    return _core.attach(found, _core.gathered(spreads, items.shape))


def _carried(function, result, *arrays):
    """`result`, what `function` gives for `arrays`, with the uncertainty
    theirs give it: `function` is worked out again with each uncertain
    value raised and lowered"""
    if not _core.tracking():
        return result
    inputs = []
    for array in arrays:
        if isinstance(array, MixedArray):
            inputs += [item for item in array.items.flat if _core.spread_of(item) is not None]
        elif _core.spread_of(array) is not None:
            inputs.append(array)
    if not inputs:
        return result

    def replaced(array, new):
        if not isinstance(array, MixedArray):
            return new.get(id(array), array)
        items = np.empty(array.shape, dtype=object)
        for index in np.ndindex(*array.shape):
            items[index] = new.get(id(array.items[index]), array.items[index])
        return MixedArray(items)

    def flat(found):
        return list(found.items.flat) if isinstance(found, MixedArray) else found

    def call(new):
        return flat(function(*(replaced(array, new) for array in arrays)))

    base = flat(result)
    spreads = _core.perturbed(call, inputs, _core._leaves(base), elementwise=False, what=f"kj.{function.__name__}")
    found = _core.rebuilt(base, spreads, _package.dimensionless)
    if isinstance(result, MixedArray):
        items = np.empty(result.shape, dtype=object)
        for index, item in zip(np.ndindex(*result.shape), found):
            items[index] = item
        return MixedArray(items)
    return mark(found) if is_marked(result) else found


def _times_units(numbers, a, b):
    """`numbers` in the units of `a` times those of `b`"""
    from ..units import Quantity

    if not (hasattr(a, "units") or hasattr(b, "units")):
        return numbers
    return mark(numbers*(Quantity(1, getattr(a, "units", ""))*Quantity(1, getattr(b, "units", ""))))


def _linear(operation, result, *arrays):
    """`result`, what `operation` (on magnitudes, linear in each) gives
    for `arrays`, with the uncertainty theirs give it"""
    if not hasattr(result, "units") or not _core.tracking() or all(_core.spread_of(a) is None for a in arrays):
        return result
    spread = _core.multilinear(operation, list(arrays))
    if spread is NotImplemented:  # elements with an uncertainty of their own: each raised and lowered
        def again(*moved):
            return type(result)(operation(*(getattr(a, "magnitude", a) for a in moved)), result.units)

        return _carried(again, result, *arrays)
    return _core.attach(result, spread)


def shape(value: Any) -> tuple:
    """The shape of `value`: ``()`` for a number or a quantity of one"""
    return tuple(np.shape(getattr(value, "magnitude", value))) if not isinstance(value, MixedArray) else value.shape


def is_array(value: Any) -> bool:
    """Whether `value` is an array of any kind"""
    if isinstance(value, MixedArray):
        return True
    return isinstance(getattr(value, "magnitude", value), np.ndarray) and bool(shape(value))


def elements(value: Quantity | Cartesian | MixedArray | np.ndarray) -> Iterator[tuple[int | tuple[int, ...], Any]]:
    """``(index, element)`` for each element of `value`, an array: the
    index a number for a vector and a tuple for a matrix"""
    items = value.items if isinstance(value, MixedArray) else value
    for index in np.ndindex(*shape(value)):
        key = index[0] if len(index) == 1 else index
        yield key, items[key]


class MixedArray:
    """A vector or a matrix whose elements have different dimensions, in a
    numpy array of quantities, `items`

    ``+``, ``-``, ``*``, ``/`` and ``@`` work element by element, each
    product and sum checked for its units; a result whose elements all
    have one dimension is a quantity again.
    """

    __array_ufunc__ = None  # numpy arrays and quantities leave their arithmetic to it

    def __init__(self, items: np.ndarray) -> None:
        self.items = items

    @property
    def shape(self) -> tuple[int, ...]:
        return self.items.shape

    @property
    def ndim(self) -> int:
        return self.items.ndim

    @property
    def size(self) -> int:
        return self.items.size

    @property
    def T(self) -> MixedArray:
        return MixedArray(self.items.T)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from . import _index

        if _index.has_index(index):  # sigma[i, j]
            return _index.at(self, index)
        found = self.items[index]
        return collected(found) if isinstance(found, np.ndarray) else found

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def _with(self, other, operation, reflected=False):
        a, b = self.items, _objects(other)
        if b is None:
            return NotImplemented
        found = operation(b, a) if reflected else operation(a, b)
        if operation is not operator.matmul:
            return collected(found)
        # 300 kN/m times 1 mm in kN, not kN mm/m
        if not isinstance(found, np.ndarray):
            return _reduced(found)
        out = np.empty(found.shape, dtype=object)
        for index in np.ndindex(*found.shape):
            out[index] = _reduced(found[index])
        return collected(out)

    def __add__(self, other):
        return self._with(other, operator.add)

    def __radd__(self, other):
        return self._with(other, operator.add, True)

    def __sub__(self, other):
        return self._with(other, operator.sub)

    def __rsub__(self, other):
        return self._with(other, operator.sub, True)

    def __mul__(self, other):
        return self._with(other, operator.mul)

    def __rmul__(self, other):
        return self._with(other, operator.mul, True)

    def __truediv__(self, other):
        return self._with(other, operator.truediv)

    def __matmul__(self, other):
        return self._with(other, operator.matmul)

    def __rmatmul__(self, other):
        return self._with(other, operator.matmul, True)

    def __neg__(self):
        return MixedArray(-self.items)

    def __pos__(self):
        return self

    def __abs__(self):
        return MixedArray(abs(self.items))

    def __repr__(self):
        def text(item):
            return "[" + " ".join(text(i) for i in item) + "]" if isinstance(item, np.ndarray) else (
                f"{item:~P}" if hasattr(item, "units") else str(item))

        return text(self.items)

    __str__ = __repr__


def _objects(value):
    """`value` as an array of objects, its elements quantities if it has
    units; one element (a number or a quantity) as an array of no
    dimensions"""
    if isinstance(value, MixedArray):
        return value.items
    if not isinstance(value, (np.ndarray, int, float)) and not hasattr(value, "magnitude"):
        if not np.isscalar(value) and not hasattr(value, "free_symbols"):
            return None
    out = np.empty(shape(value), dtype=object)
    if not is_array(value):
        out[()] = value
        return out
    for index, element in elements(value):
        out[index] = element
    return out


def _reduced(value):
    try:
        return value.to_reduced_units() if hasattr(value, "units") else value
    except Exception:  # an expression of unknowns
        return value


def _dimension(value):
    from ..units import Quantity

    return Quantity(1, value.units).to_base_units().units if hasattr(value, "units") else Quantity(1, "").units


def _is_zero(value) -> bool:
    """Whether `value` is a 0 written without units"""
    return not hasattr(value, "units") and not hasattr(value, "free_symbols") and value == 0


def _has_unknown_function(item) -> bool:
    """Whether `item` is an expression with one of kiloJoule's unknown
    functions in it, ``Unknown(units, of=t)``"""
    if not hasattr(item, "atoms"):
        return False
    from sympy.core.function import AppliedUndef

    return any(getattr(f.func, "kilojoule", None) is True for f in item.atoms(AppliedUndef))


def _magnitudes(items, units):
    """The magnitudes of `items`, an array of quantities, in `units`; a
    float array, or of objects if any is an expression"""
    out = np.empty(items.shape, dtype=object)
    for index in np.ndindex(*items.shape):
        item = items[index]
        out[index] = item.to(units).magnitude if hasattr(item, "units") else item
    if any(_has_unknown_function(item) for item in out.flat):
        # (not left to float(): for an unknown function's derivative at a point, sympy runs out of stack
        # before it says that it isn't a number)
        return out
    try:
        return out.astype(float)
    except TypeError:
        return out  # with unknowns


def collected(items: np.ndarray) -> Quantity | MixedArray:
    """`items`, an array of quantities and numbers, as one quantity if
    they have one dimension, else a :class:`MixedArray`. A 0 without units
    takes the others'."""
    from ..units import Quantity, display_units, mark_temperature

    flat = [item for item in items.flat if not _is_zero(item)]
    if not flat:
        return mark(Quantity(items.astype(float), ""))
    if len({_dimension(item) for item in flat}) > 1:
        return MixedArray(items)
    first = next((item for item in flat if hasattr(item, "units")), None)
    if first is None:
        return mark(Quantity(_magnitudes(items, ""), ""))
    found = mark(_gathered(Quantity(_magnitudes(items, first.units), first.units), items, first.units))
    shown = {display_units(item) for item in flat}
    return mark_temperature(found, shown.pop()) if len(shown) == 1 else found


def _made(what, values, units, dimensions):
    from ..units import ABSOLUTE_UNITS, Quantity, mark_temperature

    if isinstance(values, MixedArray) or is_array(values):
        if len(shape(values)) != dimensions:
            raise ValueError(f"kj.{what}(...) takes {'a list of rows' if dimensions == 2 else 'one list of values'}, "
                             f"not an array of shape {shape(values)}")
        if units is not None:
            values = values.to(units) if hasattr(values, "units") else Quantity(np.array(values), units)
        elif isinstance(values, np.ndarray):
            values = Quantity(np.array(values), "") if values.dtype != object else collected(values)
        elif hasattr(values, "units"):
            from ..units import display_units

            values = _core.attach(mark_temperature(Quantity(np.array(values.magnitude), values.units),
                                                   display_units(values)), _core.spread_of(values))
        return mark(values) if hasattr(values, "units") else values
    rows = [list(row) for row in values] if dimensions == 2 else list(values)
    if dimensions == 2 and len({len(row) for row in rows}) > 1:
        raise ValueError(f"kj.matrix(...): its rows have different lengths, {', '.join(str(len(r)) for r in rows)}")
    if not rows or (dimensions == 2 and not rows[0]):
        raise ValueError(f"kj.{what}(...) has no elements")
    items = np.empty((len(rows), len(rows[0])) if dimensions == 2 else len(rows), dtype=object)
    for index in np.ndindex(*items.shape):
        item = rows[index[0]][index[1]] if dimensions == 2 else rows[index[0]]
        if hasattr(item, "quantity") and hasattr(item, "expression"):
            item = item.quantity()  # a solved function, as the expression it is in its variable
        if is_array(item) or isinstance(item, (list, tuple, str)) or item is None:
            hint = ": kj.matrix(...) takes a list of rows" if dimensions == 1 else ""
            raise TypeError(f"kj.{what}(...): each element is one number or quantity, not {item!r}{hint}")
        if units is not None and not hasattr(item, "units"):
            stored = ABSOLUTE_UNITS.get(str(units), str(units))
            item = Quantity(item, str(units)).to(stored) if stored != str(units) else Quantity(item, stored)
        items[index] = item
    if units is not None:
        for index in np.ndindex(*items.shape):
            items[index] = items[index].to(ABSOLUTE_UNITS.get(str(units), str(units)))
        found = collected(items)
        return mark_temperature(found, str(units)) if str(units) in ABSOLUTE_UNITS else found
    return collected(items)


def vector(values: Any, units: str | None = None) -> Any:
    """A vector, from its elements::

        kj.vector([3, 0, 5], "kN")
        kj.vector([5*kN, 0, 2*kN])                             # each with its own units
        kj.vector([0, kj.Unknown("mm"), kj.Unknown("mm")])     # with unknowns to solve for

    A ``%%kilojoule`` line shows it as a column. Elements of different
    kinds, such as a displacement and a rotation, keep their own units.

    :param values: the elements: numbers, quantities or unknowns; or an
        array
    :param units: the units of the numbers, and the units to convert
        quantities to
    :returns: the vector
    """
    found = _made("vector", values, units, 1)
    if isinstance(found, MixedArray):
        bare = [str(i) for i, item in elements(found) if _is_zero(item)]
        if bare:
            raise ValueError(f"kj.vector(...): its elements have different units, so the 0 at index {bare[0]} "
                             "needs its own, as in Quantity(0, 'mm')")
    return found


def matrix(rows: Any, units: str | None = None) -> Any:
    """A matrix, from its rows: ``kj.matrix([[2, -1], [-1, 1]], "kN/mm")``

    Elements of different kinds keep their own units, as a beam's
    stiffness matrix has them, in kN/m, kN and kN·m. They must belong
    together, the way a matrix that multiplies a vector needs: the units
    of each row times those of each column. A 0 with no units takes the
    ones that fit. The forces that give a structure's two joints their
    displacements, from its stiffness matrix::

        K = kj.matrix([[2, -1], [-1, 2]], "kN/mm")
        d = kj.vector([2, 1], "mm")
        F = K @ d                         # [3 0] kN

    :param rows: a list of rows, or an array with two dimensions
    :param units: the units of the numbers, and the units to convert
        quantities to
    :returns: the matrix
    :raises ValueError: for rows of different lengths, or units that
        don't belong together
    """
    found = _made("matrix", rows, units, 2)
    if isinstance(found, MixedArray):
        from ..units import Quantity

        row_units, column_units = _factors(found)
        items = found.items.copy()
        for i, j in np.ndindex(*items.shape):
            if _is_zero(items[i, j]):
                if row_units[i] is None or column_units[j] is None:
                    raise ValueError(f"kj.matrix(...): the 0 at [{i}, {j}] needs units: nothing else in its row "
                                     "and column says what they are")
                items[i, j] = Quantity(0, row_units[i]*column_units[j])
        found = MixedArray(items)
    return found


def _factors(matrix):
    """``(row units, column units)`` whose products are the units of the
    elements of `matrix`, a :class:`MixedArray`; ``None`` for a row or a
    column of zeros without units"""
    from ..units import Quantity

    items = matrix.items
    if items.ndim != 2:
        raise ValueError("a matrix has two dimensions")
    m, n = items.shape
    rows, columns = [None]*m, [None]*n
    known = {(i, j): getattr(items[i, j], "units", Quantity(1, "").units)
             for i, j in np.ndindex(m, n) if not _is_zero(items[i, j])}
    for start in range(m):
        if rows[start] is not None or not any(i == start for i, _ in known):
            continue
        rows[start] = Quantity(1, "").units
        changed = True
        while changed:
            changed = False
            for (i, j), units in known.items():
                if rows[i] is not None and columns[j] is None:
                    columns[j], changed = units/rows[i], True
                elif columns[j] is not None and rows[i] is None:
                    rows[i], changed = units/columns[j], True
    for (i, j), units in known.items():
        if Quantity(1, rows[i]*columns[j]).dimensionality != Quantity(1, units).dimensionality:
            raise ValueError(
                f"kj.matrix(...): the units don't belong to one matrix: the element at [{i}, {j}] is in "
                f"{items[i, j].units if hasattr(items[i, j], 'units') else 'no units'}, and the others in its row "
                f"and column need {Quantity(1, rows[i]*columns[j]).units}")
    return rows, columns


def _numbers(matrix):
    """``(magnitudes, row units, column units)`` of a
    :class:`MixedArray`"""
    rows, columns = _factors(matrix)
    numbers = np.empty(matrix.shape, dtype=float)
    for i, j in np.ndindex(*matrix.shape):
        numbers[i, j] = matrix.items[i, j].to(rows[i]*columns[j]).magnitude
    return numbers, rows, columns


def _square(matrix, name):
    size = shape(matrix)
    if len(size) != 2 or size[0] != size[1]:
        what = "a vector" if len(size) == 1 else f"{size[0]} × {size[1]}" if len(size) == 2 else "not a matrix"
        raise ValueError(f"kj.{name}(...) takes a square matrix, and this is {what}")


def inv(matrix: Any) -> Any:
    """The inverse of a matrix, in one over its units

    The displacements of a structure's two joints, from its stiffness
    matrix and the forces on them::

        K = kj.matrix([[2, -1], [-1, 2]], "kN/mm")
        F = kj.vector([3, 0], "kN")
        d = kj.inv(K) @ F                 # [2 1] mm

    :param matrix: a square matrix
    :returns: its inverse
    """
    _square(matrix, "inv")
    _record()
    return _carried(_inv, _inv(matrix), matrix)


def _record():
    """Note, for ``kj.Sources()``, that NumPy works it out"""
    from ..references import _sources

    _sources.record_software("NumPy", "linear algebra")


def _inv(matrix):
    from ..units import Quantity

    if isinstance(matrix, MixedArray):
        numbers, rows, columns = _numbers(matrix)
        found = np.linalg.inv(numbers)
        items = np.empty(found.shape, dtype=object)
        for i, j in np.ndindex(*found.shape):
            items[i, j] = Quantity(found[i, j], 1/(columns[i]*rows[j]))
        return collected(items)
    if hasattr(matrix, "units"):
        return mark(Quantity(np.linalg.inv(matrix.magnitude), 1/matrix.units))
    return np.linalg.inv(matrix)


def det(matrix: Any) -> Any:
    """The determinant of a matrix, with its units

    A stiffness matrix with a determinant of 0 has no inverse: the
    structure it stands for isn't held in place. This one's isn't 0::

        K = kj.matrix([[2, -1], [-1, 2]], "kN/mm")
        kj.det(K)                         # 3 kN²/mm²

    :param matrix: a square matrix
    :returns: its determinant
    """
    _square(matrix, "det")
    _record()
    return _carried(_det, _det(matrix), matrix)


def _det(matrix):
    from ..units import Quantity

    if isinstance(matrix, MixedArray):
        numbers, rows, columns = _numbers(matrix)
        units = Quantity(1, "").units
        for factor in (*rows, *columns):
            units = units*factor
        return Quantity(float(np.linalg.det(numbers)), units)
    if hasattr(matrix, "units"):
        return Quantity(float(np.linalg.det(matrix.magnitude)), matrix.units**shape(matrix)[0])
    return np.linalg.det(matrix)


def norm(vector: Any) -> Any:
    """The length of a vector: the square root of the sum of its elements
    squared

    The size of a force, from its components::

        F = kj.vector([3, 4], "kN")
        kj.norm(F)                        # 5 kN

    :param vector: the vector
    :returns: its length, in its units
    """
    _record()
    from .._showcalc import calculus

    if calculus.of_variables(vector) and len(shape(vector)) == 1:
        # functions of a variable, as a velocity is of time: the speed is one too
        squares = vector[0]**2
        for i in range(1, shape(vector)[0]):
            squares = squares + vector[i]**2
        return np.sqrt(squares)
    return np.linalg.norm(vector)


def dot(a: Any, b: Any) -> Any:
    """The dot product of two vectors

    The work a force does over a displacement::

        F = kj.vector([30, 40], "N")
        d = kj.vector([2, 1], "m")
        W = kj.dot(F, d).to("J")          # 100 J

    :param a: one vector
    :param b: the other
    :returns: the dot product, a single value
    """
    if len(shape(a)) != 1 or len(shape(b)) != 1:
        raise ValueError("kj.dot(a, b) takes two vectors; the product of a matrix and a vector is K @ d")
    return a @ b


def cross(a: Any, b: Any) -> Any:
    """The cross product of two vectors of three elements

    The moment of a force about a point, from where the force acts and
    its components::

        r = kj.vector([400, 300, 0], "mm")
        F = kj.vector([0, 0, -200], "N")
        M = kj.cross(r, F).to("N*m")      # [-60 80 0] m⋅N

    :param a: the first vector
    :param b: the second
    :returns: the cross product, a vector
    """
    if shape(a) != (3,) or shape(b) != (3,):
        raise ValueError("kj.cross(a, b) takes two vectors of three elements")
    return collected(np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]], dtype=object)) \
        if hasattr(a, "units") or hasattr(b, "units") or MixedArray in (type(a), type(b)) else np.cross(a, b)


# ------------------------------------------------------------- on a line


#: how a vector (an array with one dimension) not marked as one is shown:
#: ``"columns"`` on a line that calculates with matrices, ``"row"`` for one
#: on the left of a matrix, or ``None`` for a list of values
layout = contextvars.ContextVar("kilojoule_matrix_layout", default=None)


def _functions():
    from . import _fields, _index

    return {id(np.linalg.inv): "inv", id(np.linalg.det): "det", id(np.linalg.norm): "norm",
            id(np.linalg.solve): "solve", id(np.dot): "dot", id(np.cross): "cross", id(np.transpose): "transpose",
            id(inv): "inv", id(det): "det", id(norm): "norm", id(dot): "dot", id(cross): "cross",
            id(vector): "vector", id(matrix): "matrix", id(_index.tensor): "tensor",
            id(_fields.grad): "grad", id(_fields.div): "div", id(_fields.curl): "curl",
            id(_fields.laplacian): "laplacian", id(_fields.Cartesian): "coordinates",
            id(_fields.Cylindrical): "coordinates", id(_fields.Spherical): "coordinates"}


def function_name(call: ast.Call, namespace: dict[str, Any]) -> str | None:
    """The matrix function that `call`, a call's node, calls: ``"inv"``
    for ``np.linalg.inv(K)`` or ``kj.inv(K)``, or ``None``"""
    path, node = [], call.func
    while isinstance(node, ast.Attribute):
        path.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in namespace:
        return None
    value = namespace[node.id]
    for attribute in reversed(path):
        if not isinstance(value, types.ModuleType):
            return None
        value = getattr(value, attribute, None)
    return _functions().get(id(value))


def is_matrix_line(nodes: list[ast.AST], namespace: dict[str, Any]) -> bool:
    """Whether expressions `nodes` calculate with vectors or matrices: a
    matrix product, a matrix function, or a vector made with
    ``kj.vector``"""
    for node in nodes:
        for child in ast.walk(node):
            match child:
                case ast.BinOp(op=ast.MatMult()):
                    return True
                case ast.Name(id=name) if name in namespace and type(namespace[name]).__name__ == "Index" \
                        and type(namespace[name]).__module__ == "kilojoule._tensors._index":
                    return True
                case ast.Call() if function_name(child, namespace) is not None:
                    return True
                case ast.Name(id=name, ctx=ast.Load()) if name in namespace and is_marked(namespace[name]):
                    return True
    return False


#: whether the line being shown has a matrix in it. Its vectors are then
#: columns, whatever ``display.vector_values`` says: a matrix times a sum
#: of unit vectors isn't how a matrix equation is written
with_matrices = contextvars.ContextVar("kilojoule_with_matrices", default=False)

_MATRIX_FUNCTIONS = frozenset({"matrix", "inv", "det", "solve", "tensor", "transpose"})


def has_matrices(nodes: list[ast.AST], namespace: dict[str, Any]) -> bool:
    """Whether expressions `nodes` hold a matrix: one made or worked on by
    a matrix function, a name that is one, or an index of index notation"""
    for node in nodes:
        for child in ast.walk(node):
            match child:
                case ast.Call() if function_name(child, namespace) in _MATRIX_FUNCTIONS:
                    return True
                case ast.Name(id=name) if name in namespace and (
                        len(shape(namespace[name])) > 1 if is_array(namespace[name])
                        else type(namespace[name]).__name__ in ("Index", "Indexed")
                        and type(namespace[name]).__module__ == "kilojoule._tensors._index"):
                    return True
    return False


@contextlib.contextmanager
def line(nodes: list[ast.AST], namespace: dict[str, Any]) -> Iterator[None]:
    """While a line with expressions `nodes` is shown, its vectors are
    columns if it calculates with matrices"""
    token = layout.set("columns") if is_matrix_line(nodes, namespace) else None
    matrices = with_matrices.set(True) if token is not None and has_matrices(nodes, namespace) else None
    try:
        yield
    finally:
        if matrices is not None:
            with_matrices.reset(matrices)
        if token is not None:
            layout.reset(token)


@contextlib.contextmanager
def laid_out(how: str) -> Iterator[None]:
    token = layout.set(how)
    try:
        yield
    finally:
        layout.reset(token)


#: set while the base of an element, the d of ``d[0]``, is shown: its
#: symbol is plain in any style of vectors
plain_symbols = contextvars.ContextVar("kilojoule_matrix_plain_symbols", default=False)


@contextlib.contextmanager
def elementwise() -> Iterator[None]:
    token = plain_symbols.set(True)
    try:
        yield
    finally:
        plain_symbols.reset(token)
