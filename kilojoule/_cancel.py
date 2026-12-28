"""``cancel(x)`` in plain Python (roadmap D177): the value a canceled term
has in a calculation. On a ``%%kilojoule`` line the term is left out before
the line runs, and struck through (:mod:`kilojoule._showcalc.cancels`).
"""

from __future__ import annotations

from typing import Any


def cancel(term: Any, *value_and_reason: Any) -> Any:
    """Mark a term that cancels: it's struck through where the line is
    shown, and left out of the calculation

    ``cancel(x)`` counts as 0 in a sum and as 1 in a product.
    ``cancel(x, v)`` counts as the value `v`, which is shown above the
    struck term. Either takes a reason in quotes last, shown under the
    term::

        5 + cancel(3)               # 5
        5*cancel(3, 2, "given")     # 10

    :param term: the term that cancels
    :param *value_and_reason: the value it takes, the reason as text, or
        the value then the reason
    :returns: the value the term counts as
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

    def to(self, *args: str, **kwargs: Any) -> Canceled:
        """Itself, in any units"""
        return self

    def __repr__(self):
        return "canceled"


#: the term canceled, in plain Python
CANCELED = Canceled()
