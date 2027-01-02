"""Index (Einstein) notation: ``Index``,
``tensor``, ``kronecker`` and ``levi_civita``.

An array indexed by an :class:`Index`, ``sigma[i, j]``, is an
:class:`Indexed`: the array with a name for each dimension. A product sums
over an index two factors share, and a sum lines its terms up by index, so
``sigma[i, j]*n[j]`` is the vector of tractions. One with no index left is
an ordinary quantity.

A Kronecker delta has no size of its own. It stays a pair of indices
(`pending`) until something says how many values they take: multiplied by
an array it only renames an index.
"""

from __future__ import annotations

import itertools

import numpy as np
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

from .._uncertainty import _core
from . import _matrix

if TYPE_CHECKING:
    import pint
    from ..units import Quantity
    from ._matrix import MixedArray

#: the size of a Kronecker delta that nothing else gives one
DIMENSIONS = 3


class Index:
    """An index, for index notation: ``i, j = kj.Index("i j")``

    An index that appears twice in a term is summed over:
    ``sigma[i, j]*n[j]``. Two of the same name are the same index. The
    stress on a plane whose normal is n, from the stresses at a point::

        i, j = kj.Index("i j")
        sigma = kj.tensor([[80, 30, 0], [30, 40, 0], [0, 0, 0]], "MPa")
        n = kj.vector([0.6, 0.8, 0])
        t = kj.tensor(sigma[i, j]*n[j], i)        # [72 50 0] MPa: j is summed over, i is left
        sigma[j, j]/3                             # 40 MPa, the mean stress: no index is left

    :param names: its name; or several names, separated by spaces or
        commas, for one index each
    :raises TypeError: for anything but names as text
    """

    __slots__ = ("name",)

    def __new__(cls, names: str) -> Index | tuple[Index, ...]:
        if not isinstance(names, str) or not (found := names.replace(",", " ").split()):
            raise TypeError(f'kj.Index(...) takes names, as in kj.Index("i j"), not {names!r}')
        for name in found:
            if not name.isidentifier():
                raise ValueError(f"kj.Index(...): {name!r} isn't a name")
        made = []
        for name in found:
            index = super().__new__(cls)
            index.name = name
            made.append(index)
        return made[0] if len(made) == 1 else tuple(made)

    def __eq__(self, other):
        return self.name == other.name if isinstance(other, Index) else NotImplemented

    def __hash__(self):
        return hash((Index, self.name))

    def __reduce__(self):
        return Index, (self.name,)

    def __repr__(self):
        return self.name

    def __array__(self, *args, **kwargs):
        # numpy, asked for A[i]
        raise TypeError(f"a NumPy array can't be indexed by {self.name}, a kj.Index: make it a tensor first, "
                        "A = kj.tensor(A)")


def has_index(key: Any) -> bool:
    """Whether subscript `key` has an :class:`Index` in it"""
    return type(key) is Index or (type(key) is tuple and any(type(k) is Index for k in key))


def _names(names) -> str:
    names = list(dict.fromkeys(names))
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else (names[0] if names else "none")


class Indexed:
    """`array` with a name for each of its dimensions, `indices`, and
    Kronecker deltas not worked out yet, `pending`, pairs of names

    Every name is there once: :func:`_settle` sums over the repeated ones.
    """

    __slots__ = ("array", "indices", "pending")
    __array_ufunc__ = None  # numpy arrays and quantities leave their arithmetic to it
    __hash__ = None

    def __init__(self, array: Quantity | float | MixedArray | np.ndarray, indices: Sequence[str],
                 pending: Sequence[tuple[str, str]] = ()) -> None:
        self.array, self.indices, self.pending = array, tuple(indices), tuple(pending)

    @property
    def free(self) -> tuple:
        """The names of its indices, each once"""
        return self.indices + tuple(itertools.chain.from_iterable(self.pending))

    # ------------------------------------------------------------ arithmetic

    def __mul__(self, other):
        if getattr(other, "_kj_differential", False):
            return NotImplemented  # V[j]*kj.d(V[i])/kj.d(X[j])
        if isinstance(other, Indexed):
            shared = [n for n in self.indices if n in other.indices]
            array = _contract(self.array, self.indices, other.array, other.indices, shared)
            indices = [n for n in (*self.indices, *other.indices) if n not in shared]
            return _settle(array, indices, self.pending + other.pending)
        _scalar(other, "multiplied by")
        return Indexed(self.array*other, self.indices, self.pending)

    def __rmul__(self, other):
        _scalar(other, "multiplied by")
        return Indexed(other*self.array, self.indices, self.pending)

    def __truediv__(self, other):
        if isinstance(other, Indexed):
            raise TypeError(f"{other._subscript()} can't be divided by: index notation has no division by a vector")
        _scalar(other, "divided by")
        return Indexed(self.array/other, self.indices, self.pending)

    def __rtruediv__(self, other):
        raise TypeError(f"{self._subscript()} can't be divided by: index notation has no division by a vector")

    def __pow__(self, other):
        raise TypeError(f"a power of {self._subscript()} isn't clear in index notation: write the product, "
                        "a[i]*a[i], which sums over i")

    def __neg__(self):
        return Indexed(-self.array, self.indices, self.pending)

    def __pos__(self):
        return self

    def __abs__(self):
        return Indexed(abs(self.array), self.indices, self.pending)

    def __add__(self, other):
        a, b = _aligned(self, other, "added to")
        return Indexed(a.array + b.array, a.indices)

    def __radd__(self, other):
        if _matrix.shape(other) == () and _matrix._is_zero(other):
            return self  # sum(...) starts from 0
        a, b = _aligned(self, other, "added to")
        return Indexed(b.array + a.array, a.indices)

    def __sub__(self, other):
        a, b = _aligned(self, other, "subtracted from")
        return Indexed(a.array - b.array, a.indices)

    def __rsub__(self, other):
        return -self + other

    def __eq__(self, other):
        if not isinstance(other, Indexed):
            return NotImplemented
        a, b = _aligned(self, other, "compared with")
        return a.array == b.array

    def to(self, units: str | pint.Unit) -> Indexed:
        """The same in `units`"""
        return Indexed(self.array.to(units), self.indices, self.pending)

    def __bool__(self):
        raise ValueError(f"{self._subscript()} has more than one value")

    def _subscript(self) -> str:
        return f"a term with the index {self.free[0]}" if len(self.free) == 1 else (
            f"a term with the indices {_names(self.free)}")

    def __repr__(self):
        whole = _worked_out(self)
        return f"{whole.array} (by {', '.join(whole.indices)})"


def _scalar(value, how):
    if _matrix.is_array(value) or isinstance(value, (list, tuple, str)) or value is None:
        raise TypeError(f"a term in index notation can't be {how} a whole array: give the array its indices too, "
                        "as in sigma[i, j]*n[j]")


def _sizes(*terms) -> dict:
    """index name -> how many values it takes, from the arrays of `terms`"""
    return {name: size for term in terms for name, size in zip(term.indices, _matrix.shape(term.array))}


def _worked_out(term, sizes=None):
    """`term` with an array for each pending Kronecker delta, of the size
    `sizes` gives its indices, or else its own array's, or 3"""
    if not term.pending:
        return term
    sizes = {**_sizes(term), **(sizes or {})}
    own = set(_sizes(term).values())
    size = own.pop() if len(own) == 1 else DIMENSIONS
    array, indices = term.array, term.indices
    for a, b in term.pending:
        eye = np.eye(sizes.get(a, sizes.get(b, size)))
        array = _contract(array, indices, eye, (a, b), ())
        indices = (*indices, a, b)
    return Indexed(array, indices)


def _aligned(a, b, how):
    """`a` and `b` with their deltas worked out, and `b`'s dimensions in
    the order of `a`'s"""
    if not isinstance(b, Indexed) or not isinstance(a, Indexed) or set(a.free) != set(b.free):
        left = _names(a.free) if isinstance(a, Indexed) else "none"
        right = _names(b.free) if isinstance(b, Indexed) else "none"
        raise ValueError(f"the terms {how} each other need the same free indices (those not summed over): "
                         f"one has {left}, the other {right}")
    sizes = _sizes(a, b)
    a, b = _worked_out(a, sizes), _worked_out(b, sizes)
    for name, size in _sizes(b).items():
        _check_size(name, _sizes(a)[name], size)
    return a, Indexed(_transposed(b.array, [b.indices.index(n) for n in a.indices]), a.indices)


def _check_size(name, a, b):
    if a != b:
        raise ValueError(f"the index {name} takes {a} values in one term and {b} in another")


def _settle(array, indices, pending=()):
    """The term with `array`'s dimensions named `indices` and the
    Kronecker deltas `pending`, summed over each name that's there twice;
    a number or a quantity if no name is left"""
    indices, pending = list(indices), [tuple(pair) for pair in pending]
    while True:
        repeated = next((n for n in indices if indices.count(n) > 1), None)
        if repeated is not None:
            if indices.count(repeated) > 2:
                raise ValueError(f"the index {repeated} is there more than twice in one term")
            array, indices = _trace(array, indices, repeated)
            continue
        for k, (a, b) in enumerate(pending):
            rest = pending[:k] + pending[k + 1:]
            if a == b:  # delta_ii: the number of dimensions
                own = set(_matrix.shape(array))
                array = array*(own.pop() if len(own) == 1 else DIMENSIONS)
                pending = rest
                break
            for name, other in ((a, b), (b, a)):
                if name in indices:  # A_ij delta_jk is A_ik
                    indices[indices.index(name)] = other
                    pending = rest
                    break
                at = next((m for m, pair in enumerate(rest) if name in pair), None)
                if at is not None:  # delta_ij delta_jk is delta_ik
                    pair = rest[at]
                    rest[at] = (other, pair[1] if pair[0] == name else pair[0])
                    pending = rest
                    break
            else:
                continue
            break
        else:
            break
    if not indices and not pending:
        return array
    return Indexed(array, indices, pending)


# ---------------------------------------------------------------- arrays


def _is_plain(array) -> bool:
    """Whether numpy can work with `array`'s numbers"""
    if isinstance(array, _matrix.MixedArray):
        return False
    return np.asarray(getattr(array, "magnitude", array)).dtype.kind in "biuf"


def _transposed(array, axes):
    if list(axes) == list(range(len(axes))):
        return array
    if isinstance(array, _matrix.MixedArray):
        return _matrix.MixedArray(np.transpose(array.items, axes))
    if hasattr(array, "units"):
        spread = _core.spread_of(array)
        if spread is not None:
            spread = spread.rearranged(lambda part: np.transpose(part, axes), np.shape(array.magnitude))
        return _matrix._rebuilt(array, np.transpose(array.magnitude, axes), spread)
    return np.transpose(array, axes)


def _trace(array, indices, name):
    """`array` summed over the two dimensions named `name`"""
    first = indices.index(name)
    second = indices.index(name, first + 1)
    shape = _matrix.shape(array)
    _check_size(name, shape[first], shape[second])
    rest = [k for k in range(len(indices)) if k not in (first, second)]
    if _is_plain(array):
        def trace(numbers):
            return np.trace(np.asarray(numbers), axis1=first, axis2=second)

        numbers = trace(getattr(array, "magnitude", array))
        found = _matrix._linear(trace, _matrix._rebuilt(array, numbers), array) if hasattr(array, "units") else numbers
    else:
        def element(index):
            key = [None]*len(indices)
            for k, i in zip(rest, index):
                key[k] = i
            total = None
            for n in range(shape[first]):
                key[first] = key[second] = n
                total = _plus(total, array[tuple(key)])
            return total

        found = _filled([shape[k] for k in rest], element)
    return found, [indices[k] for k in rest]


def _contract(a, a_names, b, b_names, shared):
    """The product of arrays `a` and `b`, summed over the names `shared`;
    its dimensions are those left of `a`, then of `b`"""
    a_shape, b_shape = dict(zip(a_names, _matrix.shape(a))), dict(zip(b_names, _matrix.shape(b)))
    for name in shared:
        _check_size(name, a_shape[name], b_shape[name])
    if not a_names or not b_names:
        return a*b
    left = [n for n in a_names if n not in shared]
    right = [n for n in b_names if n not in shared]
    if _is_plain(a) and _is_plain(b):
        numbers = {name: k for k, name in enumerate(dict.fromkeys((*a_names, *b_names)))}
        def summed(x, y):
            return np.einsum(np.asarray(x), [numbers[n] for n in a_names], np.asarray(y), [numbers[n] for n in b_names],
                             [numbers[n] for n in (*left, *right)])

        product = summed(getattr(a, "magnitude", a), getattr(b, "magnitude", b))
        return _matrix._linear(summed, _matrix._times_units(product, a, b), a, b)

    def element(index):
        at = dict(zip((*("a" + n for n in left), *("b" + n for n in right)), index))
        total = None
        for summed in np.ndindex(*(a_shape[n] for n in shared)):
            over = dict(zip(shared, summed))
            x = a[tuple(over[n] if n in over else at["a" + n] for n in a_names)]
            y = b[tuple(over[n] if n in over else at["b" + n] for n in b_names)]
            if not (_matrix._is_zero(x) or _matrix._is_zero(y)):
                total = _plus(total, _matrix._reduced(x*y))
        return 0 if total is None else total

    return _filled([a_shape[n] for n in left] + [b_shape[n] for n in right], element)


def _plus(total, value):
    if total is None or _matrix._is_zero(total):
        return value
    return total if _matrix._is_zero(value) else total + value


def _filled(shape, element):
    """An array of `shape` with ``element(index)`` in each place"""
    if not shape:
        return element(())
    items = np.empty(tuple(shape), dtype=object)
    for index in np.ndindex(*shape):
        items[index] = element(index)
    return _matrix.collected(items)


def derivative(of: Quantity | Indexed, variable: Indexed, order: int = 1) -> Quantity | Indexed:
    """``kj.d(V[i])/kj.d(X[j])``: the derivative of each component of `of`
    by each of the coordinates `variable`, either of them one value;
    summed over an index in both, as ``kj.d(V[i])/kj.d(X[i])`` is"""
    from . import _fields
    from .._showcalc import calculus

    if order != 1:
        raise TypeError("a second derivative in index notation is written as one of the other, which says what's "
                        "summed: kj.d(kj.d(T)/kj.d(X[j]))/kj.d(X[j])")
    if not isinstance(of, Indexed) and _matrix.is_array(of):
        raise TypeError("a term in index notation can't be a derivative of a whole array: give the array its indices "
                        "too, as in kj.d(V[i])/kj.d(X[j])")
    names = of.indices if isinstance(of, Indexed) else ()
    array = of.array if isinstance(of, Indexed) else of
    by = variable.indices if isinstance(variable, Indexed) else ()
    variables = variable.array if isinstance(variable, Indexed) else variable

    def element(index):
        inner, outer = index[:len(names)], index[len(names):]
        value = array if not inner else array[inner if len(inner) > 1 else inner[0]]
        return _fields.tidy(calculus.derivative(value, variables if not outer else variables[outer[0]]))

    found = _filled([*_matrix.shape(array), *_matrix.shape(variables)] if by else _matrix.shape(array), element)
    return _settle(found, (*names, *by), of.pending if isinstance(of, Indexed) else ())


# ---------------------------------------------------------------- made and read


def at(array: Quantity | MixedArray | np.ndarray, key: Any) -> Quantity | Indexed:
    """``array[key]``, with an :class:`Index` in `key`: summed over an
    index that's there twice, ``sigma[k, k]``"""
    key = key if isinstance(key, tuple) else (key,)
    dimensions = len(_matrix.shape(array))
    if len(key) != dimensions:
        if not dimensions:
            raise TypeError(f"this is one value, so it can't be indexed by {', '.join(map(str, key))}")
        raise IndexError(f"the array has {dimensions} dimension{'s' if dimensions > 1 else ''}, and "
                         f"[{', '.join(map(str, key))}] gives {len(key)} "
                         f"{'indices' if len(key) > 1 else 'index'}")
    if any(isinstance(k, slice) for k in key):
        raise IndexError("a slice can't be mixed with a kj.Index")
    if any(type(k) is not Index for k in key):
        array = array[tuple(slice(None) if type(k) is Index else k for k in key)]
    return _settle(array, [k.name for k in key if type(k) is Index])


def put(array: Quantity, key: Index, value: Indexed) -> None:
    """``array[key] = value`` with an :class:`Index` in `key`, in plain
    Python: every element, in the array's units"""
    key = key if isinstance(key, tuple) else (key,)
    if any(type(k) is not Index for k in key):
        raise IndexError("an assignment takes a kj.Index in every place: t[i], not sigma[i, 0]")
    found = tensor(value, *key)
    if _matrix.shape(found) != _matrix.shape(array):
        raise ValueError(f"the array has shape {_matrix.shape(array)}, and the values {_matrix.shape(found)}")
    array[...] = found


def ordered(value: Indexed, names: Sequence[str]) -> Quantity | MixedArray:
    """:class:`Indexed` `value` as an array with its dimensions in the
    order of `names`"""
    whole = _worked_out(value)
    if sorted(whole.indices) != sorted(names):
        raise ValueError(f"the left side's indices are {_names(names)}, and the right side's free indices "
                         f"{_names(whole.indices)}: they have to be the same")
    array = _transposed(whole.array, [whole.indices.index(n) for n in names])
    if isinstance(array, np.ndarray):
        array = _matrix.collected(array) if array.dtype == object else _unitless(array)
    return _matrix.mark(array)


def _unitless(array):
    from ..units import Quantity

    return Quantity(array, "")


def aligned(values: list[Any]) -> list:
    """The sides of an equation as arrays that match element by element:
    `values` as they are if none is an :class:`Indexed`

    :raises ValueError: if their free indices differ
    """
    terms = [value for value in values if isinstance(value, Indexed)]
    if not terms:
        return list(values)
    first = next((term for term in terms if not term.pending), terms[0])
    found = []
    for value in values:
        if value is None or (not isinstance(value, Indexed) and _matrix._is_zero(value)):
            found.append(value)  # ... == 0
            continue
        _, term = _aligned(first, value, "compared with")
        found.append(ordered(term, first.indices or _worked_out(first).indices))
    return found


def tensor(values: Any, *order: Any) -> Any:
    """An array of any number of dimensions, to write with indices; or the
    array an expression in index notation works out to::

        kj.tensor([[80, 30], [30, 40]], "MPa")     # as kj.matrix
        kj.tensor([1, 0], "m")                     # as kj.vector
        kj.tensor(sigma[i, j]*n[j], i)             # the array whose dimension is i

    More nested lists give more dimensions. For an expression with more
    than one free index, name them in the order you want the dimensions.

    :param values: nested lists, an array, or an expression with free
        indices
    :param *order: the units of the numbers; or, for an expression, its
        free indices in order
    :returns: the array
    """
    if order and all(isinstance(k, Index) for k in order):
        if not isinstance(values, Indexed):
            raise ValueError(f"kj.tensor(..., {', '.join(map(str, order))}): the expression has no free indices "
                             "(each is summed over)")
        return ordered(values, [k.name for k in order])
    if isinstance(values, Indexed):
        if len(values.free) > 1:
            raise ValueError(f"kj.tensor(...): say which index is which dimension, as in "
                             f"kj.tensor(..., {', '.join(values.free)})")
        return ordered(values, values.free)
    if len(order) > 1 or (order and not isinstance(order[0], str)):
        raise TypeError("kj.tensor(values, 'units') or kj.tensor(expression, i, j)")
    units = order[0] if order else None

    def depth(item):
        if _matrix.is_array(item):
            return len(_matrix.shape(item))
        return 1 + depth(item[0]) if isinstance(item, (list, tuple)) and len(item) else 0

    dimensions = depth(values)
    if dimensions == 1:
        return _matrix.vector(values, units)
    if dimensions == 2:
        return _matrix.matrix(values, units)
    if not dimensions:
        raise TypeError("kj.tensor(...) takes lists of values, an array, or an expression in index notation")
    if _matrix.is_array(values):
        return _matrix._made("tensor", values, units, dimensions)
    layers = [tensor(value, *order) for value in values]
    if len({_matrix.shape(layer) for layer in layers}) > 1:
        raise ValueError("kj.tensor(...): its lists have different lengths")
    items = np.empty((len(layers), *_matrix.shape(layers[0])), dtype=object)
    for k, layer in enumerate(layers):
        for index, element in _matrix.elements(layer):
            items[(k, *index)] = element
    return _matrix.collected(items)


class Kronecker:
    """The Kronecker delta, ``kj.kronecker[i, j]``: 1 where its indices
    are equal, else 0. It takes the size of what it's used with, 3 if
    nothing gives one."""

    symbol, title = "\\delta", "Kronecker delta"

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise IndexError("the Kronecker delta takes two indices, kj.kronecker[i, j]")
        if not has_index(key):
            return int(key[0] == key[1])
        if all(type(k) is Index for k in key):
            return _settle(1, [], [(key[0].name, key[1].name)])
        return at(np.eye(DIMENSIONS, dtype=int), key)

    def __repr__(self):
        return "kj.kronecker"


class LeviCivita:
    """The permutation symbol, ``kj.levi_civita[i, j, k]``: 1 for an even
    permutation of the three axes, −1 for an odd one, 0 if two are
    equal"""

    symbol, title = "\\varepsilon", "permutation symbol"
    _array = np.array([[[(i - j)*(j - k)*(k - i)//2 for k in range(3)] for j in range(3)] for i in range(3)])

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 3:
            raise IndexError("the permutation symbol takes three indices, kj.levi_civita[i, j, k]")
        return at(self._array, key) if has_index(key) else int(self._array[key])

    def __repr__(self):
        return "kj.levi_civita"


kronecker = Kronecker()
levi_civita = LeviCivita()
