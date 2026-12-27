"""``cancel(x)`` in plain Python (roadmap D177): the value a canceled term
has in a calculation. On a ``%%kilojoule`` line the term is left out before
the line runs, and struck through (:mod:`kilojoule._showcalc.cancels`).
"""


def cancel(term, *value_and_reason):
    """A term that cancels: its value in a calculation, and a term struck
    through on a ``%%kilojoule`` line or a ``#=`` line

    ``cancel(x)`` is left out of the arithmetic it's in, as 0 in a sum
    and 1 in a product; ``cancel(x, v)`` is the value `v`. Either takes
    a reason in quotes last, shown under the term.

    >>> 5 + cancel(3)
    5
    >>> 5*cancel(3, 2, "given")
    10
    """
    rest = list(value_and_reason)
    value = rest.pop(0) if rest and not isinstance(rest[0], str) else CANCELED
    if len(rest) > 1 or (rest and not isinstance(rest[0], str)):
        from ._showcalc import forms

        raise forms._wrong("cancel")
    return value


class Canceled:
    """What a term canceled without a value is in plain Python: nothing
    added in a sum, and a factor of 1 in a product"""

    __array_ufunc__ = None  # a numpy array leaves its arithmetic to this class

    def __add__(self, other):
        return other

    __radd__ = __rsub__ = __mul__ = __rmul__ = __matmul__ = __rmatmul__ = __rtruediv__ = __add__

    def __sub__(self, other):
        return other if isinstance(other, Canceled) else -other

    def __truediv__(self, other):
        return other if isinstance(other, Canceled) else 1/other

    def __pow__(self, other):
        return self

    def __rpow__(self, other):
        return other

    def __neg__(self):
        return self

    __pos__ = __abs__ = __neg__

    def to(self, *args, **kwargs):
        """Itself, in any units"""
        return self

    def __repr__(self):
        return "canceled"


#: the term canceled, in plain Python
CANCELED = Canceled()
