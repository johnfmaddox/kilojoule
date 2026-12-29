"""
    _digits
    ~~~~~~~
    The digits a value with an uncertainty is shown with: the uncertainty
    rounded to one significant digit (or two), and the value to the same
    decimal place, so that its last digit is the first uncertain one. A
    number typed as 2.5 is ±0.1 and is shown as 2.5 again; 1.25 ± 0.25 is
    1.2 ± 0.3.

    The digits are the same whether or not the uncertainty is shown.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

#: the most significant figures a value is shown with
MAX_FIGURES = 15


def _decimal(number, place):
    """`number` rounded at `place`, half away from zero, as it's written:
    1.25 at -1 is 1.3, where the float's own rounding gives 1.2"""
    return Decimal(repr(float(number))).quantize(Decimal(1).scaleb(place), rounding=ROUND_HALF_UP)


def last_place(size: float, digits: int = 1) -> int | None:
    """The power of ten of the last digit shown for an uncertainty
    `size`: -1 for 0.25 (0.3), -2 for 0.25 with two digits; ``None`` for
    one that isn't a positive number"""
    if not size > 0 or not math.isfinite(size):
        return None
    place = math.floor(math.log10(size)) - (digits - 1)
    shown = float(_decimal(size, place))
    # 0.097 to one digit is 0.1, a place higher
    return math.floor(math.log10(shown) + 1e-12) - (digits - 1)


def _fixed(number, place):
    """`number` rounded at `place`, written without an exponent"""
    return f"{_decimal(number, place):.{max(-place, 0)}f}"


def rounded(value: float, size: float, digits: int = 1) -> tuple[str, str, int | None]:
    """A value and its uncertainty as text, rounded to match

    :returns: ``(value, uncertainty, exponent)``: with an `exponent`, both
        are to be multiplied by ten to that power, ``("2.280", "0.003",
        5)``; ``None`` for none
    """
    place = last_place(size, digits)
    if place is None or not math.isfinite(value):
        return f"{value:.5g}", "", None
    shown = _decimal(value, place)
    if shown == 0:
        return _fixed(0.0, place), _fixed(size, place), None
    top = shown.adjusted()
    figures = max(1, min(top - place + 1, MAX_FIGURES))
    # as Python's g format picks: a power of ten for a small number, and
    # for one with more digits before the point than are significant
    if top < -4 or place > 0:
        decimals = figures - 1
        return (f"{shown.scaleb(-top):.{decimals}f}", f"{_decimal(size, place).scaleb(-top):.{decimals}f}", top)
    return _fixed(value, place), _fixed(size, place), None


def separate(value: float, size: float, parts: tuple, digits: int = 1) -> tuple[str, list, int | None]:
    """A value whose uncertainty is written in parts, ``110 ± 3 ± 30``:
    the value to the place `size`, the whole uncertainty, gives, and each
    part to its own digits

    :returns: ``(value, parts, exponent)``, a part that's zero as ``""``.
        A number of up to five digits is written without a power of ten:
        the last ± says which of its digits are certain.
    """
    number, _, exponent = rounded(value, size, digits)
    place = last_place(size, digits)
    if exponent is not None and place is not None and 0 <= exponent < 5:
        number, exponent = _fixed(value, place), None
    return number, [written(part, digits, exponent) for part in parts], exponent


def written(size: float, digits: int = 1, exponent: int | None = None) -> str:
    """An uncertainty by itself, to its own digits; ``""`` for zero

    :param exponent: the power of ten that's written after it
    """
    place = last_place(size, digits)
    if place is None:
        return ""
    if exponent is None:
        return _fixed(size, place)
    return f"{_decimal(size, place).scaleb(-exponent):.{max(exponent - place, 0)}f}"


def split(number: str, place: int) -> tuple[str, str]:
    """A number written without an exponent, as ``"442.46"``, cut after
    its digit at the power of ten `place`: ``("4", "42.46")`` at 2,
    ``("442", ".46")`` at 0. A number that ends by then is whole, and one
    that starts past it has only its sign on the left."""
    sign = number[:len(number) - len(number.lstrip("+-"))]
    whole, _, _ = number[len(sign):].partition(".")
    keep = len(whole) - max(place, 0) if place >= 0 else len(whole) + 1 - place
    at = len(sign) + max(keep, 0)
    return number[:at], number[at:]


def figures(value: float, size: float, digits: int = 1) -> int | None:
    """How many significant figures `value` is shown with for an
    uncertainty `size`, or ``None`` if the uncertainty doesn't say"""
    place = last_place(size, digits)
    if place is None or not math.isfinite(value):
        return None
    shown = _decimal(value, place)
    if shown == 0:
        return 1
    return max(1, min(shown.adjusted() - place + 1, MAX_FIGURES))


def percent(value: float, size: float, digits: int = 1) -> str:
    """An uncertainty as a percentage of the value, to two significant
    digits at least: ``"0.40"`` for 0.01 of 2.5"""
    if value == 0 or not math.isfinite(value) or not math.isfinite(size):
        return ""
    ratio = abs(100.0 * size / value)
    if ratio == 0:
        return "0"
    place = math.floor(math.log10(ratio)) - (max(digits, 2) - 1)
    return _fixed(ratio, place)
