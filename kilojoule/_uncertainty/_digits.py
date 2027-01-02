"""
    _digits
    ~~~~~~~
    The digits a value with an uncertainty is shown with: the uncertainty
    rounded to two significant digits (or one), and the value to the same
    decimal place. 1.25 ± 0.254 is 1.25 ± 0.25.

    A number as it was entered keeps the digits it was entered with: one
    given as 2.5 ± 0.1 is 2.5 ± 0.1 again, not 2.50 ± 0.10. One typed as
    2.5, whose uncertainty is a convention, has one digit of it: 2.50 ± 0.06.

    Where a correlation's uncertainty is written apart from that of
    everything else, the value is rounded by everything else's alone. The
    correlation's is often a hundred times larger, and rounding by it would
    drop the digits that say how the value follows from its inputs.

    An interval that isn't even about the value, one found by Monte Carlo,
    is written by its ends: 0.028 (0.028 to 0.046).

    The digits are the same whether or not the uncertainty is shown.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from ..units import Quantity

#: the most significant figures a value is shown with
MAX_FIGURES = 15

#: the types of a number that is written with so many significant figures
_REAL = (float, int, np.floating, np.integer)

#: the significant digits of a calculated number that count when it's rounded. Those after them are left over from the
#: calculation: a conversion of units leaves 318.15 as 318.15000000000003, and a numeric solution as 318.1499999997
_COUNTED = 11
_COUNTED_FORMAT = f"%.{_COUNTED - 1}e"

#: the digits of a power of ten, raised
_SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

#: the most numbers of an array that are each checked for a five (:func:`_fives`)
_FEW = 20


class Parts(NamedTuple):
    """The uncertainty of one number, as it's written"""

    inputs: float
    """that of the values it was calculated from; all of it, where a
    correlation's isn't written apart"""
    correlation: float = 0.0
    """a correlation's own, where that's written apart"""
    entered: bool = False
    """whether the number is one that was entered, and not calculated"""
    typed: int | None = None
    """for a number typed with no uncertainty, the power of ten of its last
    digit"""
    ends: tuple | None = None
    """how far the two ends of its interval are from the value, where a ±
    doesn't say it"""
    sided: bool = False
    """whether those ends are the two sides its one cause was given with,
    and not found from trials"""


@dataclass
class Written:
    """A number and its uncertainty as text"""

    zones: tuple
    """the number in three pieces: the digits no uncertainty reaches, those
    only the correlation's does, and those the inputs' does"""
    inputs: str
    """the inputs' uncertainty, ``""`` for none"""
    correlation: str
    """the correlation's, ``""`` for none"""
    exponent: int | None
    """the power of ten all of them are to be multiplied by"""
    ends: tuple = ()
    """the two ends of its interval, where that's written in place of a ±"""

    @property
    def number(self) -> str:
        return "".join(self.zones)


def _decimal(number, place):
    """`number` rounded at `place`, half away from zero, as it's written:
    1.25 at -1 is 1.3, where the float's own rounding gives 1.2. So is
    1.2499999999999, a 1.25 that was calculated."""
    written = Decimal(repr(float(number)))
    counted = written.adjusted() - _COUNTED + 1
    if counted < place:
        written = written.quantize(Decimal(1).scaleb(counted))
    return written.quantize(Decimal(1).scaleb(place), rounding=ROUND_HALF_UP)


def half_up(value: Any, figures: int | None = None, place: int | None = None) -> Any:
    """A number rounded to so many significant `figures`, or at the power
    of ten `place`, as it's done by hand: 318.15 to four figures is 318.2.
    Python's own formats round the binary number nearest it, which is a
    little less, to 318.1. A value that isn't a decimal number is returned
    as it is.
    """
    if not isinstance(value, float | np.floating) or not math.isfinite(value) or value == 0:
        return value
    number = Decimal(repr(float(value)))
    if place is None:
        place = number.adjusted() - figures + 1
    if number.as_tuple().exponent >= place:
        return value  # it has no digits past there
    rounded = float(_decimal(value, place))
    return rounded if math.isfinite(rounded) else value  # the largest float rounds up to more than a float holds


def as_text(value: float | complex, figures: int) -> str:
    """A number to so many significant `figures`, a five rounded up, as
    Python's ``g`` format writes it: ``318.2``, ``1.2e-07``"""
    return f"{half_up(value, figures):.{figures}g}"


def as_printed(value: float, figures: int) -> str:
    """:func:`as_text` with a power of ten as a quantity is printed with
    one: ``1.2×10⁻⁷``"""
    number, exponent, power = as_text(value, figures).partition("e")
    return f"{number}×10{str(int(power)).translate(_SUPERSCRIPTS)}" if exponent else number


def to_places(value: float, places: int) -> str:
    """A number to so many decimal `places`, a five rounded up, as
    Python's ``f`` format writes it: ``318.20``"""
    return f"{half_up(value, place=-places):.{places}f}"


def _at_a_five(value: Any, figures: int) -> bool:
    """Whether :func:`half_up` could round a number to so many significant
    `figures` differently than Python's own format does: the digits after
    them are a five and nothing more, give or take what a calculation
    leaves over. Checking first saves the decimal arithmetic for the few
    numbers that need it."""
    if not isinstance(value, _REAL):
        return False
    rest = _COUNTED - figures
    if rest < 2:
        return True
    # the digits after them, of those that count: d.dddd500000e+02. One more or less in the last of them is taken too,
    # since the number is tidied from its shortest text, which can end one off from this
    tail = (_COUNTED_FORMAT % abs(value))[_COUNTED + 1 - rest:_COUNTED + 1]
    return tail[:1] in ("4", "5") and tail in ("4" + "9"*(rest - 1), "5" + "0"*(rest - 1), "5" + "0"*(rest - 2) + "1")


def _fives(numbers: np.ndarray, figures: int) -> list:
    """Where the numbers of an array are at a five (:func:`_at_a_five`):
    their places in it, counted as in ``numbers.flat``"""
    values = numbers.ravel().tolist()
    if len(values) <= _FEW or figures > _COUNTED - 2:
        near = range(len(values))
    else:
        # many numbers are looked over by arithmetic first, which is quick and takes any that is a hundred times as far
        # from a five as the check allows; the power of ten of a number too small for a float is not exact enough, so
        # that one is taken
        size = np.abs(np.asarray(values))
        with np.errstate(all="ignore"):
            digits = size/10.0**(np.floor(np.log10(size)) - figures + 1)
            near = np.abs(digits % 1.0 - 0.5) < 10.0**(figures + 2 - _COUNTED)
        near = np.flatnonzero(near | ((size < 1e-300) & (size > 0))).tolist()
    return [at for at in near if _at_a_five(values[at], figures)]


def _written(array: np.ndarray) -> Any:
    """The index of the numbers numpy writes of an array: all of them, or
    those at the two ends of each axis of a long one"""
    options = np.get_printoptions()
    edge = options["edgeitems"]
    if array.size <= options["threshold"]:
        return ...
    return np.ix_(*(np.r_[:edge, size - edge:size] if size > 2*edge else np.arange(size) for size in array.shape))


def quantity_half_up(quantity: Quantity, figures: int) -> Quantity:
    """A quantity, or an array of them, to write with so many significant
    `figures`: a copy with the numbers rounded by :func:`half_up` where
    that differs from what Python's own format gives, and the quantity
    itself where none does"""
    magnitude = quantity._magnitude
    if isinstance(magnitude, np.ndarray):
        if magnitude.dtype.kind != "f":
            return quantity
        written = _written(magnitude)
        numbers = np.array(magnitude[written])
        fives = _fives(numbers, figures)
        if not fives:
            return quantity
        for at in fives:
            numbers.flat[at] = half_up(numbers.flat[at], figures)
        shown = copy.copy(quantity)
        shown._magnitude = magnitude.copy()
        shown._magnitude[written] = numbers
        return shown
    if not _at_a_five(magnitude, figures):
        return quantity
    shown = copy.copy(quantity)
    shown._magnitude = half_up(float(magnitude), figures)  # a whole number too: 101325 to five figures is 1.0133e+05
    return shown


def quantity_text(quantity: Quantity, figures: int) -> str:
    """:func:`as_text` for a quantity, or an array of them, with its
    units: ``318.2 K``"""
    return f"{quantity_half_up(quantity, figures):.{figures}g~P}"


def sympy_float(number: Any, figures: int) -> Any:
    """:func:`half_up` for a sympy ``Float``, a number in an expression"""
    import sympy

    value = float(number)
    if not math.isfinite(value) or value == 0:  # 0 is also one too small for a float
        return sympy.Float(number, figures)
    return sympy.Float(repr(float(half_up(value, figures))), figures)


def last_place(size: float, digits: int = 2) -> int | None:
    """The power of ten of the last digit shown for an uncertainty
    `size`: -1 for 0.25 to one digit (0.3), -2 to two; ``None`` for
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


def rounded(value: float, size: float, digits: int = 2) -> tuple[str, str, int | None]:
    """A value and its uncertainty as text, rounded to match

    :returns: ``(value, uncertainty, exponent)``: with an `exponent`, both
        are to be multiplied by ten to that power, ``("2.280", "0.003",
        5)``; ``None`` for none
    """
    place = last_place(size, digits)
    if place is None or not math.isfinite(value):
        return as_text(value, 5), "", None
    number, exponent = _at(value, place)
    if exponent is None:
        return number, _fixed(size, place), None
    return number, f"{_decimal(size, place).scaleb(-exponent):.{len(number.partition('.')[2])}f}", exponent


def _at(value, place):
    """A value rounded at `place` as text, and the power of ten to multiply
    it by, as Python's ``g`` format picks one: for a small number, and for
    one with more digits before the point than are significant"""
    shown = _decimal(value, place)
    if shown == 0:
        return _fixed(0.0, place), None
    top = shown.adjusted()
    if top < -4 or place > 0:
        figures = max(1, min(top - place + 1, MAX_FIGURES))
        return f"{shown.scaleb(-top):.{figures - 1}f}", top
    return _fixed(value, place), None


def at_place(value: float, place: int, scientific: bool = False) -> tuple[str, int | None]:
    """A value rounded at the power of ten `place` as text, and the power
    of ten to multiply it by: ``None`` unless `scientific`, however large or
    small it is, as the numbers in a column are written"""
    if not scientific:
        return _fixed(value, place), None
    shown = _decimal(value, place)
    top = place if shown == 0 else max(shown.adjusted(), place)
    return f"{shown.scaleb(-top):.{top - place}f}", top


def figures_of(value: float, figures: int) -> tuple[str, int | None]:
    """A value to so many significant figures, and the power of ten to
    multiply it by"""
    number, e, power = f"{half_up(value, figures):.{figures}}".partition("e")
    return number, int(power) if e else None


def last_of(value: float, figures: int) -> int | None:
    """The power of ten of a value's last digit when it has so many
    significant figures: -1 for 29.0 to three; ``None`` for 0"""
    if value == 0 or not math.isfinite(value):
        return None
    return math.floor(math.log10(abs(half_up(value, figures))) + 1e-12) - figures + 1


def digits_of(size: float, digits: int, entered: bool) -> int:
    """How many digits an uncertainty is written with: one for the ±0.1 of
    a number entered with it, or typed as 2.5; `digits` for any other"""
    if entered and digits > 1 and size > 0 and math.isfinite(size):
        lead = size/10.0**math.floor(math.log10(size) + 1e-9)
        if abs(lead - round(lead)) < 1e-6:
            return 1
    return digits


def written(size: float, digits: int = 2, exponent: int | None = None, last: int | None = None) -> str:
    """An uncertainty by itself, to its own digits; ``""`` for zero

    :param exponent: the power of ten that's written after it
    :param last: the power of ten of the last digit of the value beside it,
        where that has a number of figures of its own: the uncertainty is
        rounded there if it's finer, and is ``""`` if that leaves nothing
    """
    place = last_place(size, digits)
    if place is None:
        return ""
    if last is not None and place < last:
        place = last
        if not _decimal(size, place):
            return ""
    if exponent is None:
        return _fixed(size, place)
    return f"{_decimal(size, place).scaleb(-exponent):.{max(exponent - place, 0)}f}"


def write(value: float, parts: Parts, digits: int = 2, number: tuple | None = None, exact: int = 5,
          shown: bool = True, last: int | None = None) -> Written:
    """A value and its uncertainty as text

    :param digits: the significant digits of an uncertainty
    :param number: the value as text with its power of ten
        (:func:`figures_of`), to write it so whatever its uncertainty
    :param exact: how many figures it has where the inputs are exact
    :param shown: whether the ± is shown; a number typed with no
        uncertainty and shown without one has the digits it was typed with
    :param last: the power of ten of the last digit of `number`
        (:func:`last_of`), the finest its uncertainty is written to
    """
    own = 1 if parts.typed is not None else digits_of(parts.inputs, digits, parts.entered)
    place = last_place(parts.inputs, own)
    if number is not None:
        text, exponent = number
    elif place is None or not math.isfinite(value):
        text, exponent = figures_of(value, exact)
    else:
        if parts.typed is not None and not shown:
            place = parts.typed
        text, exponent = _at(value, place)
    sides = None
    if parts.ends is not None and parts.sided and number is None and math.isfinite(value):
        # entered with its two sides: it has the digits they were given with
        sides = min((last_place(abs(end), digits_of(abs(end), digits, True)) for end in parts.ends if end),
                    default=None)
        if sides is not None:
            text, exponent = _at(value, sides)
    lead = None if place is None else last_place(parts.inputs, own) + own - 1  # its first digit
    far = last_place(parts.correlation, digits)
    far = None if far is None else far + digits - 1
    pieces = zones(text, lead, far, exponent or 0)
    if parts.ends is not None and math.isfinite(value):
        return Written(pieces, "", "", exponent, _ends(value, parts.ends, digits, exponent or 0, sides))
    return Written(pieces, written(parts.inputs, own, exponent, last),
                   written(parts.correlation, digits, exponent, last), exponent)


def _ends(value, ends, digits, exponent, place=None):
    """The ends of an interval as text, rounded at `place`, or where half
    its width is"""
    low, high = ends
    place = last_place((high - low)/2, digits) if place is None else place
    if place is None:  # all of it at one value
        place = last_place(max(abs(low), abs(high)), digits)
    return tuple(f"{_decimal(value + end, place).scaleb(-exponent):.{max(exponent - place, 0)}f}" for end in ends)


def zones(number: str, inputs: int | None, correlation: int | None, exponent: int = 0) -> tuple[str, str, str]:
    """A number written without an exponent in three pieces, by how far up
    its digits each uncertainty reaches: ``("1", "09", ".61")`` for 109.61
    ± 0.22 ± 27

    :param inputs: the power of ten of the first digit of the inputs'
        uncertainty, ``None`` for none
    :param correlation: that of the correlation's
    :param exponent: the power of ten written after the number
    """
    if not number.lstrip("-")[:1].isdigit():
        return number, "", ""
    last = len(number) if inputs is None else len(split(number, inputs - exponent + 1)[0])
    first = last if correlation is None else min(last, len(split(number, correlation - exponent + 1)[0]))
    return number[:first], number[first:last], number[last:]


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


def percent(value: float, size: float, digits: int = 2) -> str:
    """An uncertainty as a percentage of the value, to two significant
    digits at least: ``"0.40"`` for 0.01 of 2.5"""
    if value == 0 or not math.isfinite(value) or not math.isfinite(size):
        return ""
    ratio = abs(100.0 * size / value)
    if ratio == 0:
        return "0"
    place = math.floor(math.log10(ratio)) - (max(digits, 2) - 1)
    return _fixed(ratio, place)
