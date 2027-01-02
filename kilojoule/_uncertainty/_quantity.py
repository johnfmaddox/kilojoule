"""
    _quantity
    ~~~~~~~~~
    What kiloJoule's Quantity does with an uncertainty: :class:`Uncertain`,
    which :mod:`kilojoule.units` mixes into it.

    Each operation calculates as it always did, then gives the result the
    :class:`~._core.Spread` its operands' give it: by the first-order rule
    for ``+ - * / **``, a conversion, a sign or an index; by sequential
    perturbation for numpy's functions.
"""

from __future__ import annotations

import math
import operator
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
from collections.abc import Iterator

from .. import _complex, _uncertainty as _package
from . import _check, _core, _digits, _infer, _monte_carlo, _symbolic, _text
from ._core import ATTRIBUTE, Cause, _untracked

if TYPE_CHECKING:
    from ..units import Quantity
    import pint

_SUBTRACTS = (operator.sub, operator.isub)

#: (from units, to units) -> how much a value in the second changes per change in the first
_RATIOS = {}

#: array methods that only move or repeat elements
_REARRANGE = frozenset({"flatten", "ravel", "reshape", "transpose", "squeeze", "swapaxes", "copy", "repeat", "take",
                        "astype"})

#: numpy functions whose result isn't a value of the kind its arguments are: positions, counts, tests
_NO_VALUE = frozenset({"argmax", "argmin", "argsort", "argwhere", "nonzero", "flatnonzero", "searchsorted",
                       "count_nonzero", "shape", "size", "ndim", "isclose", "allclose", "array_equal", "sign",
                       "isnan", "isfinite", "isinf", "digitize", "histogram", "unique", "lexsort", "argpartition"})


def _get(value):
    """The spread a value carries, or ``None``"""
    holder = getattr(value, "__dict__", None)
    return None if holder is None else holder.get(ATTRIBUTE)


def _number(value):
    """The number an operand calculates with: a quantity's magnitude, 1
    for a unit, or the number itself; ``None`` for anything else"""
    magnitude = getattr(value, "_magnitude", None)
    if magnitude is None:
        if hasattr(value, "_units"):
            return 1.0  # a unit: q*ureg.m
        magnitude = value
        if type(magnitude) in (list, tuple):  # [1, 2]*q
            try:
                magnitude = np.asarray(magnitude, dtype=float)
            except (TypeError, ValueError):
                return None
    return magnitude if _core.is_numeric(magnitude) else None


def _over(result, value, otherwise):
    """``result/value``, and `otherwise` where `value` is zero"""
    if isinstance(value, (float, int)) and isinstance(result, (float, int)):
        return result / value if value else otherwise
    with np.errstate(all="ignore"):
        nonzero = np.not_equal(value, 0)
        return np.where(nonzero, np.divide(result, np.where(nonzero, value, 1)), otherwise)


def _is_division(op):
    return op in (operator.truediv, operator.floordiv, operator.itruediv, operator.ifloordiv) \
        or "div" in getattr(op, "__name__", "")


def _array_changes(value):
    """How an operand of a matrix product changes with each cause of its
    uncertainty, ``{cause: change}``: an expression's changes, or an array
    of numbers' own, with a cause for each element that has an uncertainty
    of its own (:meth:`.Cause.element`); ``None`` for none"""
    found = _symbolic.changes_of(value)
    if found is not None:
        return found
    spread = _get(value)
    if spread is None:
        return None
    shape = np.shape(value._magnitude)
    changes = {cause: np.broadcast_to(change, shape) for cause, change in spread.shared.items()}
    for cause, index, change in spread.own:
        index, change = np.broadcast_to(index, shape), np.broadcast_to(change, shape)
        for place in np.ndindex(shape):
            if index[place] >= 0 and change[place]:
                element = cause.element(int(index[place]))
                moved = changes.get(element)
                if moved is None or not moved.flags.writeable:
                    moved = changes[element] = np.zeros(shape) if moved is None else np.array(moved, dtype=float)
                moved[place] += change[place]
    return changes


class Budget(list):
    """What a value's uncertainty comes from: a list of ``(cause, size,
    share, basis)``, the largest first

    `cause` names it, `size` is its part of the uncertainty, in the
    value's units, `share` its fraction of the whole (of the variance:
    the shares add to 1), and `basis` where the figure comes from, with
    kiloJoule's estimates marked as such. In a notebook it's shown as a
    table.
    """

    def __init__(self, rows: list[tuple[str, float, float, str]], units: str) -> None:
        super().__init__(rows)
        self.units = units

    def _repr_markdown_(self) -> str:
        lines = ["| Cause | Uncertainty | Share | From |", "|:--|--:|--:|:--|"]
        for cause, size, share, basis in self:
            lines.append(f"| {cause} | {_digits.as_text(size, 2)} {self.units} | {_digits.to_places(100*share, 1)}% "
                         f"| {basis} |")
        return "\n".join(lines)

    def __repr__(self) -> str:
        width = max([len(str(cause)) for cause, *_ in self] + [5])
        return "\n".join(f"{str(cause):<{width}}  {_digits.as_text(size, 2):>9} {self.units}  "
                         f"{_digits.to_places(100*share, 1):>5}%  {basis}"
                         for cause, size, share, basis in self)


class Uncertain:
    """What a quantity with an uncertainty adds to pint's: see the
    module's text, and :mod:`kilojoule.units` for the class it's part of"""

    def __new__(cls, value: Any, units: str | None = None, *,
                uncertainty: float | str | Quantity | tuple | None = None,
                standard_uncertainty: float | str | Quantity | tuple | None = None, exact: bool | None = None):
        standard = standard_uncertainty is not None
        if standard:
            if uncertainty is not None:
                raise TypeError("a value has uncertainty= or standard_uncertainty=, not both: `uncertainty` is "
                                f"what the ± is, {100*_package.level:g} % of its distribution")
            uncertainty = standard_uncertainty
        if uncertainty is None and exact is None:
            if units is not None and _get(value) is not None:
                return value.to(units)  # Quantity(x, "kPa") of a value with an uncertainty: it keeps it
            if not _infer._own(sys._getframe(1).f_code.co_filename):
                return super().__new__(cls, value, units)  # kiloJoule's own, pint's, numpy's
        elif exact and uncertainty is not None and (
                isinstance(uncertainty, str) or _two_sided(uncertainty)
                or np.any(np.not_equal(getattr(uncertainty, "magnitude", uncertainty), 0))):
            raise TypeError("a value is exact or has an uncertainty, not both")
        size = relative = None
        kind = "given"
        if isinstance(value, str) and units is None:
            parsed = _text.parse(value)
            if parsed is not None:
                size, relative = parsed.size, parsed.relative
                value, standard = f"{parsed.value} {parsed.units}".strip(), standard or (
                    parsed.standard and uncertainty is None)
            elif uncertainty is None and not exact:
                number = _text.leading_number(value)
                if number is not None:
                    size, kind = _infer.of_text(number), "typed"
        elif hasattr(value, "std_dev"):  # a number of the uncertainties package
            value, size, standard = value.nominal_value, value.std_dev, uncertainty is None or standard
        elif hasattr(getattr(value, "_magnitude", None), "std_dev"):  # pint's Measurement
            size, standard = value._magnitude.std_dev, uncertainty is None or standard
            value = super().__new__(cls, value._magnitude.nominal_value, value._units)
            if units is not None:
                value, units = value.to(units), None
                size = size * _ratio(value._REGISTRY, value._units, value._units)
        inst = super().__new__(cls, value, units)
        if exact or not _core.tracking():
            inst.__dict__.pop(ATTRIBUTE, None)
            return inst
        if not _core.is_numeric(inst._magnitude):
            return inst
        cause = None
        if _two_sided(uncertainty):
            (size, cause), relative, kind = inst._two_sides(uncertainty), False, "given"
        elif uncertainty is not None:
            if isinstance(uncertainty, tuple) and len(uncertainty) == 2 and not np.ndim(inst._magnitude):
                raise ValueError(f"an uncertainty that isn't even is given by its two sides, each more than zero and "
                                 f"the lower with a minus sign, as uncertainty=(+0.02, -0.01): {uncertainty!r}")
            size, relative, kind = inst._uncertainty_size(uncertainty), False, "given"
        elif size is None and not hasattr(value, "_magnitude"):
            size, kind = _infer.typed(value, depth=2), "typed"
        elif isinstance(size, str):
            size = inst._uncertainty_size(size)
        if size is None:
            return inst  # a quantity given keeps its own; anything else is exact
        if relative:
            size = np.abs(inst._magnitude) * size
        if standard:
            size = size * _package.coverage_factor()
        return inst._with_uncertainty(size, kind, cause)

    # ------------------------------------------------------------- reading it

    @classmethod
    def _difference_units(cls, units):
        """The units a difference of values in `units` has"""
        return units

    def _uncertainty_size(self, uncertainty):
        """An uncertainty as given, as a number in this value's units"""
        if isinstance(uncertainty, str):
            text = uncertainty.strip()
            if text.endswith("%"):
                return np.abs(self._magnitude) * float(text[:-1]) / 100.0
            uncertainty = self.__class__(text)
        if hasattr(uncertainty, "_magnitude"):
            if uncertainty._units == self._units:
                size = uncertainty._magnitude
            else:
                size = uncertainty.to(self._difference_units(self._units))._magnitude
        else:
            size = np.asarray(uncertainty, dtype=float) if isinstance(uncertainty, (list, tuple)) else uncertainty
        if np.any(np.less(size, 0)):
            raise ValueError(f"an uncertainty can't be negative: {uncertainty!r}. One that isn't even is given by its "
                             "two sides: uncertainty=(+0.02, -0.01)")
        return size

    def _two_sides(self, sides):
        """An uncertainty given by its two sides, ``(+0.02, -0.01)`` in
        either order: half of the two together, as a number in this
        value's units, and the cause that keeps how much farther one side
        reaches. It's followed by Monte Carlo
        (:func:`._monte_carlo.of_cause`), and says so where that's off."""
        up, down = (np.asarray(self._uncertainty_size(_unsigned(side)), dtype=float)
                    for side in sorted(sides, key=_is_negative))
        if not (np.all(up > 0) and np.all(down > 0)):
            raise ValueError(f"each side of an uncertainty that isn't even is more than zero: {sides!r}")
        shape = np.shape(self._magnitude)
        ratio = np.array(np.broadcast_to(up/down, shape)) if shape else float(up/down)
        units = f"{self._REGISTRY.Quantity(1, self._difference_units(self._units)).units:~P}"
        _check.say_uneven(_core._plain(up), _core._plain(down), f" {units}" if units else "")
        return (up + down)/2, Cause(kind="given", basis="given", ratio=ratio)

    def _with_uncertainty(self, size, kind="given", cause=None):
        """Give this value the uncertainty `size`, in its units: one for
        each element of an array, each its own"""
        if cause is None:
            basis = {"typed": "the last digit typed", "given": "given"}.get(kind, kind)
            cause = Cause(kind=kind, basis=basis)
        size = np.asarray(size, dtype=float)
        if np.ndim(self._magnitude) and size.ndim == 0:
            size = np.full(np.shape(self._magnitude), float(size))
        if size.ndim and np.shape(self._magnitude) != size.shape:
            size = np.broadcast_to(size, np.shape(self._magnitude)).copy()
        spread = _core.each(cause, size) if size.ndim else _core.single(cause, float(size))
        return _core.attach(self, spread)

    @property
    def uncertainty(self) -> Quantity:
        """The value's uncertainty, as a quantity in its units: zero for
        an exact value

        It's what the ± stands for: the root of the sum of the squares of
        the parts each cause of uncertainty gives. A temperature's is a
        difference (0.5 Δ°C).
        """
        spread = _get(self)
        if spread is not None and not spread.told and _infer.called_by_notebook():
            _check.warn(self)
        if spread is None:
            size = np.zeros(np.shape(self._magnitude)) if np.ndim(self._magnitude) else 0.0
        else:
            size = spread.size()
            if np.ndim(self._magnitude) and np.ndim(size) == 0:
                size = np.full(np.shape(self._magnitude), size)
        return super().__new__(self.__class__, size, self._difference_units(self._units))

    @property
    def standard_uncertainty(self) -> Quantity:
        """The value's uncertainty as a standard uncertainty, one standard
        deviation, as a quantity in its units

        The ± is the interval that holds 95 % of a normal distribution
        (the ``uncertainty.level`` setting), 1.96 times this.
        """
        size = self.uncertainty
        return super().__new__(self.__class__, size._magnitude/_package.coverage_factor(), size._units)

    def _uncertainty_part(self, which):
        spread = _get(self)
        size = 0.0 if spread is None else spread.parts("correlation")[which]
        if np.ndim(self._magnitude):
            size = np.broadcast_to(size, np.shape(self._magnitude)).copy()
        return super().__new__(self.__class__, size, self._difference_units(self._units))

    @property
    def input_uncertainty(self) -> Quantity:
        """The part of the uncertainty that comes from the values it was
        calculated from: numbers entered and properties looked up, and not
        the correlations used

        ``x.uncertainty`` is the root of the sum of the squares of this and
        ``x.correlation_uncertainty``.
        """
        return self._uncertainty_part(1)

    @property
    def correlation_uncertainty(self) -> Quantity:
        """The part of the uncertainty that comes from the correlations of
        the formula library it was calculated with: zero for none, or where
        ``uncertainty.correlations`` is ``"off"``"""
        return self._uncertainty_part(0)

    @property
    def relative_uncertainty(self) -> float | np.ndarray:
        """The uncertainty as a fraction of the value: 0.02 for 2 %

        A value of zero has none (``nan``), unless it's exact (0). A
        temperature's is taken of the absolute temperature.
        """
        size = self.uncertainty._magnitude
        value = self._magnitude
        if self._difference_units(self._units) != self._units:
            value = self.to_base_units()._magnitude
            size = size * _ratio(self._REGISTRY, self._units, self.to_base_units()._units)
        with np.errstate(all="ignore"):
            found = np.where(np.equal(size, 0), 0.0, np.abs(np.divide(size, np.where(np.equal(value, 0), np.nan, value))))
        return float(found) if np.ndim(found) == 0 else found

    @property
    def interval(self) -> tuple[Quantity, Quantity]:
        """The ends of the interval the ± stands for: the value less and
        plus its uncertainty, or, where that was found by Monte Carlo, the
        interval that holds ``uncertainty.level`` (95 %) of the trials

        The second needn't have the value in its middle, or in it at all:
        1/x for x = 0.5 ± 0.2 is 2, and 95 % of its trials are between
        1.4 and 3.3.
        """
        spread, shape = _get(self), np.shape(self._magnitude)
        given = None if spread is None else _monte_carlo.given_ends(spread, shape)
        if given is not None:
            return tuple(_core.shifted(self, _core._plain(end)) for end in given)
        draws = None if spread is None else _monte_carlo.shown(spread, shape)
        if draws is None:
            size = 0.0 if spread is None else spread.size()
            low, high = -np.asarray(size), np.asarray(size)
        else:
            low, high = _monte_carlo.interval(draws)
        return tuple(_core.shifted(self, _core._plain(end)) for end in (low, high))

    @property
    def trials(self) -> Quantity:
        """The value in each of the trials of its uncertainty, an array
        with the trials first: for a histogram, or for a chance
        (``np.mean(T.trials > T_max)``)

        Trial number 7 of one value goes with trial number 7 of any other.
        A value whose uncertainty was found to first order has the trials
        that its changes with each cause give.
        """
        shape = np.shape(self._magnitude)
        draws = np.broadcast_to(_monte_carlo.draws_of(_get(self), shape), (_package.trials, *shape))
        return _core.shifted(self, draws)

    @property
    def is_exact(self) -> bool:
        """Whether the value has no uncertainty"""
        return _get(self) is None

    def exact(self) -> Quantity:
        """The same value, exact: a copy with no uncertainty

        For a number that is what it is by definition or by count, or a
        design value: ``Quantity(2.5, "m").exact()``, the same as
        ``Quantity(2.5, "m", exact=True)``. A pipe that's to be cut to
        2.5 m::

            L = Quantity(2.5, "m")            # (2.50 ± 0.06) m: taken as read to its last digit
            L = L.exact()                     # 2.5 m
            L.is_exact                        # True
        """
        return _core.without(self)

    def plus_minus(self, error: float | str | Quantity | tuple, relative: bool = False,
                   standard: bool = False) -> Quantity:
        """The same value with the uncertainty `error`, in place of any
        it had

        A speed read from a gauge to 2.5 mph, a conductivity a handbook
        gives to 5 %, and a temperature whose readings scatter with a
        standard deviation of 0.2 °C::

            V = Quantity(20.0, "mph").plus_minus(2.5)                     # (20.0 ± 2.5) mph
            k = Quantity(0.72, "W/m/K").plus_minus("5 %")                 # (0.720 ± 0.036) W/K/m
            k = Quantity(0.72, "W/m/K").plus_minus(0.05, relative=True)   # the same
            T = Quantity(25.0, "degC").plus_minus(0.2, standard=True)     # (25.00 ± 0.39) °C

        :param error: the uncertainty: a number in the value's units, a
            quantity, or text (``"2 %"``, ``"1 mm"``); or its two sides,
            ``(+0.02, -0.01)``, for one that isn't even
        :param relative: whether `error` is a fraction of the value
            (``0.02`` for 2 %)
        :param standard: whether `error` is a standard uncertainty (one
            standard deviation), which is converted to the 95 % interval
            that a ± is
        :returns: a copy; its value is still a plain number
        """
        new = _core.without(self)
        if not _core.is_numeric(self._magnitude):
            return new
        factor = _package.coverage_factor() if standard else 1.0
        if _two_sided(error):
            if relative:
                error = tuple(np.abs(self._magnitude)*_fraction(side) for side in error)
            if _core.tracking():
                size, cause = new._two_sides(error)
                new._with_uncertainty(size * factor, "given", cause)
            return new
        if relative:
            size = np.abs(self._magnitude) * _fraction(error)
        else:
            size = self._uncertainty_size(error)
        if not np.any(size):
            return new
        if _core.tracking():
            new._with_uncertainty(size * factor, "given")
        return new

    def uncertainty_budget(self, namespace: dict | None = None) -> Budget:
        """What the uncertainty comes from: each cause, its part of the
        uncertainty and its share of the whole, the largest first

        A cause is a value given or typed with an uncertainty, named by
        the variable that holds it, a property's source, or a correlation. For an array,
        the budget is of its uncertainties taken together.

        The heat a surface gives off to air, where the heat transfer
        coefficient is the least well known::

            h = Quantity(25.0, "W/m^2/K", uncertainty="10 %")
            A_s = Quantity(0.50, "m^2")
            Delta_T = Quantity(40.0, "delta_degC", uncertainty=0.5)
            q = (h*A_s*Delta_T).to("W")       # (500 ± 51) W
            q.uncertainty_budget()            # h: 50 W, 97.2 % of it; Delta_T: 6.3 W, 1.5 %; A_s: 5.7 W, 1.2 %

        :param namespace: where to look for the variables' names (default:
            the caller's)
        :returns: a list of ``(cause, size, share, basis)``
        """
        spread = _get(self)
        units = f"{self.uncertainty.units:~P}"
        if spread is None:
            return Budget([], units)
        if namespace is None:
            frame = sys._getframe(1)
            namespace = {**frame.f_globals, **frame.f_locals}
        names = _core.names_of(namespace)
        parts = {cause: float(np.sqrt(np.sum(np.square(part)))) for cause, part in spread.causes().items()}
        total = sum(part * part for part in parts.values()) or 1.0
        rows = []
        together = {}  # values given with their covariance: their causes are one row
        for cause, part in sorted(parts.items(), key=lambda item: -item[1]):
            if cause.kind == "correlated":
                together[cause.label] = (together.get(cause.label, (0.0, ""))[0] + part * part, cause.basis)
                continue
            rows.append((_core.called(cause, names), part, part * part / total, cause.basis))
        rows += [(label, math.sqrt(square), square / total, basis) for label, (square, basis) in together.items()]
        return Budget(sorted(rows, key=lambda row: -row[1]), units)

    def __format__(self, spec: str) -> str:
        # f"{x}" is what print(x) writes; a format of one's own is of the value alone
        return super().__format__(spec) if spec else str(self)

    def __str__(self) -> str:
        # as a notebook shows it: rounded where its uncertainty is, with the ± where the display settings say
        spread = _get(self)
        magnitude = self._magnitude
        if spread is None or not isinstance(magnitude, (float, int, np.floating, np.integer)):
            return super().__str__()
        from .. import display

        shown = display.shows_uncertainty()
        if not (display.auto_figures or shown):
            return super().__str__()
        value, parts = float(magnitude), _core.written_parts(spread)[()]
        if shown:
            _check.warn(self)
        if not (parts.inputs > 0 or parts.correlation > 0 or parts.ends):
            return super().__str__()
        digits = display.uncertainty_digits
        relative = (display.uncertainty_form == "relative" and value != 0
                    and self._difference_units(self._units) == self._units)
        number = last = None
        if not display.auto_figures:
            number = (_digits.as_text(value, display.significant_figures), None)
            last = None if relative else _digits.last_of(value, display.significant_figures)
        text = _digits.write(value, parts, digits, number, display.EXACT_FIGURES, shown, last)
        power = "" if text.exponent is None else f"e{text.exponent:+03d}"
        units = f"{self.units:~P}"
        after = ""
        if shown and math.isfinite(value):
            label = f"_{display.correlation_label}" if display.correlation_label else ""
            for size, error, its in ((parts.inputs, text.inputs, ""), (parts.correlation, text.correlation, label)):
                if error:
                    after += f" ± {_digits.percent(value, size, digits)} %{its}" if relative else f" ± {error}{its}"
            if text.ends:  # in the value's units, whichever way a ± would be
                relative = False
                if not power:
                    return f"{text.number} ({' to '.join(text.ends)}) {units}".strip()
                after = f" ({' to '.join(text.ends)})"
        if relative or not after:
            return f"{text.number}{power} {units}".strip() + after
        together = f"({text.number}{after}){power}" if units or power else text.number + after
        return f"{together} {units}".strip()

    # ------------------------------------------------------------ arithmetic

    def _spread_of_sum(self, other, op, result, mine, theirs):
        if not _core.is_numeric(getattr(result, "_magnitude", None)):
            return None
        registry = self._REGISTRY
        parts = []
        if mine is not None:
            parts.append((_ratio(registry, self._units, result._units), mine))
        if theirs is not None:
            factor = _ratio(registry, other._units, result._units)
            parts.append((-factor if op in _SUBTRACTS else factor, theirs))
        return _core.combined(parts, np.shape(result._magnitude) or None)

    def _add_sub(self, other, op):
        mine, theirs = _get(self), _get(other)
        if mine is None and theirs is None and not _symbolic.has(self, other):
            return super()._add_sub(other, op)
        token = _untracked.set(True)
        try:
            result = super()._add_sub(other, op)
        finally:
            _untracked.reset(token)
        if result is NotImplemented or not _core.tracking():
            return result
        if _symbolic.is_expression(result._magnitude):
            return self._changes_of_sum(other, op, result)
        if _complex.is_complex(result):
            return _core.not_followed(result)
        return _core.attach(result, self._spread_of_sum(other, op, result, mine, theirs))

    def _iadd_sub(self, other, op):
        mine, theirs = _get(self), _get(other)
        if mine is None and theirs is None:
            return super()._iadd_sub(other, op)
        units = self._units
        token = _untracked.set(True)
        try:
            result = super()._iadd_sub(other, op)
        finally:
            _untracked.reset(token)
        if result is NotImplemented:
            return result
        if not _core.tracking() or not _core.is_numeric(getattr(result, "_magnitude", None)):
            if _complex.is_complex(result):
                _core.not_followed(result)
            return _core.attach(result, None)
        registry = self._REGISTRY
        parts = []
        if mine is not None:
            parts.append((_ratio(registry, units, result._units), mine))
        if theirs is not None:
            factor = _ratio(registry, other._units, result._units)
            parts.append((-factor if op in _SUBTRACTS else factor, theirs))
        return _core.attach(result, _core.combined(parts, np.shape(result._magnitude) or None))

    def _changes_of_sum(self, other, op, result):
        """`result`, a sum that's an expression, with its changes (:mod:`._symbolic`)"""
        with _symbolic.guarded("a sum"):
            registry = self._REGISTRY
            parts = [(_ratio(registry, self._units, result._units), _symbolic.changes_of(self))]
            theirs = _symbolic.changes_of(other)
            if theirs:
                factor = _ratio(registry, other._units, result._units)
                parts.append((-factor if op in _SUBTRACTS else factor, theirs))
            return _symbolic.attach(result, _symbolic.plus(parts))
        return result

    def _changes_of_product(self, other, division, result):
        """`result`, a product or a quotient that's an expression, with its changes"""
        with _symbolic.guarded("a product"):
            a, r = self._magnitude, result._magnitude
            b = other._magnitude if hasattr(other, "_magnitude") else 1 if hasattr(other, "_units") else other
            mine, theirs = _symbolic.changes_of(self), _symbolic.changes_of(other)
            arrays = isinstance(r, np.ndarray)
            parts = []
            if division:
                # as written, a/b: 1/b and -a/b². With the operands' units put together first (kg and
                # kg_water), the result isn't a/b, and its own size gives the slopes
                plain = arrays or _symbolic.over(a, b) == r
                if mine:
                    parts.append((_symbolic.over(1, b) if plain else _slope(r, a, _symbolic.over(1, b)), mine))
                if theirs:
                    parts.append((_symbolic.times(-1, _symbolic.over(a, _symbolic.times(b, b)) if plain
                                                  else _symbolic.over(r, b)), theirs))
            else:
                plain = arrays or _symbolic.times(a, b) == r
                if mine:
                    parts.append((b if plain else _slope(r, a, b), mine))
                if theirs:
                    parts.append((a if plain else _slope(r, b, a), theirs))
            return _symbolic.attach(result, _symbolic.plus(parts))
        return result

    def _changes_of_power(self, other, result):
        """`result`, a power that's an expression, with its changes"""
        with _symbolic.guarded("a power"):
            import sympy

            a, r = self._magnitude, result._magnitude
            n = other.to_root_units()._magnitude if hasattr(other, "_magnitude") else other
            mine, theirs = _symbolic.changes_of(self), _symbolic.changes_of(other)
            parts = []
            if mine:
                parts.append((_symbolic.times(n, a**(n - 1)), mine))
            if theirs and not isinstance(a, np.ndarray):
                factor = _ratio(self._REGISTRY, other._units, other.to_root_units()._units)
                parts.append((r*sympy.log(a)*factor, theirs))
            return _symbolic.attach(result, _symbolic.plus(parts))
        return result

    def _spread_of_product(self, a, b, other, division, result, mine, theirs, draws=None):
        r = _number(result)
        if r is None or a is None or b is None:
            return None
        parts = []
        with np.errstate(all="ignore"):
            if mine is not None:
                parts.append((_over(r, a, np.divide(1.0, b) if division else b), mine))
            if theirs is not None:
                if division:
                    parts.append((-np.divide(r, b), theirs))
                else:
                    parts.append((_over(r, b, a), theirs))
            bends = _bends_of_product(r, a, b, division, mine, theirs) if _core.checking() else ()
        return _core.combined(parts, np.shape(r) or None, bends, draws)

    def _mul_div(self, other, magnitude_op, units_op=None, **kwargs):
        mine, theirs = _get(self), _get(other)
        if mine is None and theirs is None and not _symbolic.has(self, other):
            return super()._mul_div(other, magnitude_op, units_op, **kwargs)
        token = _untracked.set(True)
        try:
            result = super()._mul_div(other, magnitude_op, units_op, **kwargs)
        finally:
            _untracked.reset(token)
        if result is NotImplemented or not _core.tracking():
            return result
        if _symbolic.is_expression(result._magnitude):
            if magnitude_op is operator.matmul:
                return self._changes_of_matmul(other, result)
            return self._changes_of_product(other, _is_division(units_op or magnitude_op), result)
        if _complex.is_complex(result):
            return _core.not_followed(result)
        if magnitude_op is operator.matmul:
            return _core.attach(result, self._spread_of_matmul(other, result, mine, theirs))
        division = _is_division(units_op or magnitude_op)
        spread = self._spread_of_product(
            _number(self), _number(other), other, division, result, mine, theirs,
            lambda: _monte_carlo.operated(lambda x, y: x._mul_div(y, magnitude_op, units_op, **kwargs), [self, other], result))
        return _core.attach(result, spread)

    def _changes_of_matmul(self, other, result):
        """`result`, a matrix product that's an expression (one of the two
        has an unknown in it), with its changes: ``δA @ B + A @ δB``, as
        :meth:`_spread_of_matmul` has them for numbers"""
        with _symbolic.guarded("a matrix product"):
            a = self._magnitude
            b = other._magnitude if hasattr(other, "_magnitude") else other
            found = {}
            for operand, changes, moved in ((a, _array_changes(self), lambda change: operator.matmul(change, b)),
                                            (b, _array_changes(other), lambda change: operator.matmul(a, change))):
                for cause, change in (changes or {}).items():
                    if np.shape(change) != np.shape(operand):  # one change for all its elements
                        change = np.broadcast_to(np.asarray(change, dtype=object), np.shape(operand))
                    term = moved(change)
                    found[cause] = np.add(found[cause], term) if cause in found else term
            return _symbolic.attach(result, found)
        return result

    def _spread_of_matmul(self, other, result, mine, theirs):
        """The spread of ``self @ other``: each element of the product is
        a sum over a row and a column, so a cause's change is
        ``δA @ B + A @ δB``, the rule of a product with the sums kept"""
        a, b, r = _number(self), _number(other), _number(result)
        if a is None or b is None or r is None:
            return None
        spread = _core.multilinear(operator.matmul, [self if mine is not None else a, other if theirs is not None else b])
        if spread is NotImplemented:
            # elements with an uncertainty of their own: each is raised and lowered
            found = _core.through(operator.matmul, (self, other), {}, _core.shifted(result, None),
                                  _package.dimensionless, what="a matrix product")
            return _get(found)
        return spread

    def _imul_div(self, other, magnitude_op, units_op=None, **kwargs):
        mine, theirs = _get(self), _get(other)
        if mine is None and theirs is None:
            return super()._imul_div(other, magnitude_op, units_op, **kwargs)
        a, b = _number(self), _number(other)
        before = _before(self, mine)
        if isinstance(a, np.ndarray):
            a = a.copy()  # changed in place
        token = _untracked.set(True)
        try:
            result = super()._imul_div(other, magnitude_op, units_op, **kwargs)
        finally:
            _untracked.reset(token)
        if result is NotImplemented:
            return result
        if not _core.tracking():
            return _core.attach(result, None)
        if _complex.is_complex(result):
            return _core.attach(_core.not_followed(result), None)
        division = _is_division(units_op or magnitude_op)
        operation = operator.truediv if division else operator.mul
        return _core.attach(result, self._spread_of_product(
            a, b, other, division, result, mine, theirs,
            lambda: _monte_carlo.operated(operation, [before, other], result)))

    def __rtruediv__(self, other):
        mine = _get(self)
        if mine is None and not _symbolic.has(self):
            return super().__rtruediv__(other)
        token = _untracked.set(True)
        try:
            result = super().__rtruediv__(other)
        finally:
            _untracked.reset(token)
        if result is NotImplemented or not _core.tracking():
            return result
        if _symbolic.is_expression(result._magnitude):
            with _symbolic.guarded("a quotient"):
                slope = _symbolic.times(-1, _symbolic.over(result._magnitude, self._magnitude))
                return _symbolic.attach(result, _symbolic.plus([(slope, _symbolic.changes_of(self))]))
            return result
        r, a = _number(result), _number(self)
        if r is None or a is None:
            return _core.not_followed(result) if _complex.is_complex(result) else result
        with np.errstate(all="ignore"):
            bends = _bends_of_product(r, 1.0, a, True, None, mine) if _core.checking() else ()
            return _core.attach(result, _core.combined(
                [(-np.divide(r, a), mine)], np.shape(r) or None, bends,
                lambda: _monte_carlo.operated(lambda x: other/x, [self], result)))

    def _spread_of_power(self, a, other, result, mine, theirs, draws=None):
        r = _number(result)
        if r is None or a is None:
            return None
        n = other.to_root_units()._magnitude if hasattr(other, "_magnitude") else other
        if not _core.is_numeric(n):
            return None
        parts = []
        with np.errstate(all="ignore"):
            if mine is not None:
                slope = n * np.power(np.asarray(a, dtype=float), np.subtract(n, 1))
                parts.append((np.where(np.isfinite(slope), slope, _over(n * r, a, 0.0)), mine))
            if theirs is not None:
                factor = _ratio(self._REGISTRY, other._units, other.to_root_units()._units)
                slope = r * np.log(np.abs(np.asarray(a, dtype=float))) * factor
                parts.append((np.where(np.isfinite(slope), slope, 0.0), theirs))
            bends = ()
            if _core.checking():
                bends = _bends_of_power(r, np.asarray(a, dtype=float), n, mine, theirs,
                                        1.0 if theirs is None else factor)
        return _core.combined(parts, np.shape(r) or None, bends, draws)

    def __pow__(self, other):
        mine, theirs = _get(self), _get(other)
        if mine is None and theirs is None and not _symbolic.has(self, other):
            return super().__pow__(other)
        token = _untracked.set(True)
        try:
            result = super().__pow__(other)
        finally:
            _untracked.reset(token)
        if result is NotImplemented or not _core.tracking() or result is self:
            return result
        if _symbolic.is_expression(result._magnitude):
            return self._changes_of_power(other, result)
        if _complex.is_complex(result):
            return _core.not_followed(result)
        return _core.attach(result, self._spread_of_power(
            _number(self), other, result, mine, theirs,
            lambda: _monte_carlo.operated(operator.pow, [self, other], result)))

    def __ipow__(self, other):
        mine, theirs = _get(self), _get(other)
        if mine is None and theirs is None:
            return super().__ipow__(other)
        a = _number(self)
        before = _before(self, mine)
        if isinstance(a, np.ndarray):
            a = a.copy()
        token = _untracked.set(True)
        try:
            result = super().__ipow__(other)
        finally:
            _untracked.reset(token)
        if result is NotImplemented:
            return result
        if not _core.tracking():
            return _core.attach(result, None)
        if _complex.is_complex(result):
            return _core.attach(_core.not_followed(result), None)
        return _core.attach(result, self._spread_of_power(
            a, other, result, mine, theirs, lambda: _monte_carlo.operated(operator.pow, [before, other], result)))

    def __rpow__(self, other):
        if _get(self) is None or not _core.tracking():
            return super().__rpow__(other)
        token = _untracked.set(True)
        try:
            result = super().__rpow__(other)
        finally:
            _untracked.reset(token)
        return _core.through(lambda q: other ** q, (self,), {}, result, _package.dimensionless, elementwise=True,
                             what="a power")

    def _signed(self, result, factor, draws=None):
        mine = _get(self)
        if _symbolic.has(self) and _core.tracking() and result is not self:
            with _symbolic.guarded("a sign"):
                return _symbolic.attach(result, _symbolic.plus([(factor, _symbolic.changes_of(self))]))
            return result
        if mine is None or not _core.tracking() or not _core.is_numeric(getattr(result, "_magnitude", None)):
            return result
        return _core.attach(result, _core.combined([(factor, mine)], np.shape(result._magnitude) or None, draws=draws))

    def __neg__(self):
        return self._signed(super().__neg__(), -1.0)

    def __pos__(self):
        return self._signed(super().__pos__(), 1.0)

    def __abs__(self):
        if _symbolic.has(self) and not _complex.is_real(self._magnitude):
            # |W| changes by the part of W's change along W
            along = _complex.conjugate(self._magnitude) / abs(self._magnitude)
            with _symbolic.guarded("a size"):
                return _symbolic.attach(super().__abs__(), _symbolic.each(
                    _symbolic.changes_of(self), lambda change: _complex.real_part(along * change)))
            return super().__abs__()
        if _symbolic.has(self):
            import sympy

            return self._signed(super().__abs__(), sympy.sign(self._magnitude))
        if _get(self) is None:
            return super().__abs__()
        result = super().__abs__()
        return self._signed(result, np.where(np.less(self._magnitude, 0), -1.0, 1.0),
                            lambda: _monte_carlo.operated(abs, [self], result))

    def __round__(self, ndigits=None):
        return self._signed(super().__round__(ndigits), 1.0)

    def __copy__(self):
        new = super().__copy__()
        mine = _get(self)
        if mine is not None:
            new.__dict__[ATTRIBUTE] = mine
        if _symbolic.has(self):
            new.__dict__[_symbolic.ATTRIBUTE] = self.__dict__[_symbolic.ATTRIBUTE]
        return new

    def __deepcopy__(self, memo):
        new = super().__deepcopy__(memo)
        mine = _get(self)
        if mine is not None:
            new.__dict__[ATTRIBUTE] = mine
        if _symbolic.has(self):
            new.__dict__[_symbolic.ATTRIBUTE] = self.__dict__[_symbolic.ATTRIBUTE]
        return new

    # ----------------------------------------------------------- conversions

    def _converted(self, result, units):
        """`result`, this value in other units, with its spread; `units`
        are this value's before the conversion"""
        mine = _get(self)
        if _symbolic.has(self) and _core.tracking() and _symbolic.is_expression(getattr(result, "_magnitude", None)):
            with _symbolic.guarded("a conversion"):
                factor = _ratio(self._REGISTRY, units, result._units)
                return _symbolic.attach(result, _symbolic.plus([(factor, _symbolic.changes_of(self))]))
            return result
        if mine is None or not _core.tracking() or not _core.is_numeric(getattr(result, "_magnitude", None)):
            if result is self:
                self.__dict__.pop(ATTRIBUTE, None)
            return result
        if result._units == units:
            spread = mine
        else:
            spread = mine.scaled(_ratio(self._REGISTRY, units, result._units))
        return _core.attach(result, spread)

    def to(self, other: str | pint.Unit | pint.util.UnitsContainer | None = None, *contexts: Any,
           **ctx_kwargs: Any) -> Quantity:
        if _get(self) is None and not _symbolic.has(self):
            return super().to(other, *contexts, **ctx_kwargs)
        return self._converted(super().to(other, *contexts, **ctx_kwargs), self._units)

    def ito(self, other: str | None = None, *contexts: Any, **ctx_kwargs: Any) -> None:
        mine, units = _get(self), self._units
        super().ito(other, *contexts, **ctx_kwargs)
        if mine is not None:
            self.__dict__[ATTRIBUTE] = mine
            self._converted(self, units)

    def to_base_units(self, *args: Any, **kwargs: Any) -> Quantity:
        return self._converted(super().to_base_units(*args, **kwargs), self._units)

    def to_root_units(self) -> Quantity:
        return self._converted(super().to_root_units(), self._units)

    def to_reduced_units(self) -> Quantity:
        return self._converted(super().to_reduced_units(), self._units)

    def to_compact(self, *args: Any, **kwargs: Any) -> Quantity:
        return self._converted(super().to_compact(*args, **kwargs), self._units)

    def ito_base_units(self, *args: Any, **kwargs: Any) -> None:
        mine, units = _get(self), self._units
        super().ito_base_units(*args, **kwargs)
        if mine is not None:
            self.__dict__[ATTRIBUTE] = mine
            self._converted(self, units)

    def ito_root_units(self) -> None:
        mine, units = _get(self), self._units
        super().ito_root_units()
        if mine is not None:
            self.__dict__[ATTRIBUTE] = mine
            self._converted(self, units)

    # ---------------------------------------------------------------- arrays

    def __getitem__(self, key):
        column = self.__dict__.get("kilojoule_column")
        if column is not None:  # x[1], with x an independent variable and a table's column
            return column[key]
        result = super().__getitem__(key)
        mine = _get(self)
        if mine is None and _symbolic.has(self) and _core.tracking() and hasattr(result, "_magnitude"):
            with _symbolic.guarded("an element"):
                return _symbolic.attach(result, {cause: change[key] if isinstance(change, np.ndarray) else change
                                                 for cause, change in _symbolic.changes_of(self).items()})
            return result
        if mine is None or not _core.tracking() or not hasattr(result, "_magnitude"):
            return result
        try:
            return _core.attach(result, mine.at(key, np.shape(self._magnitude)))
        except (IndexError, TypeError, ValueError):
            return result

    def __setitem__(self, key, value):
        if "kilojoule_column" in self.__dict__:
            self.__dict__["kilojoule_column"][key] = value
            return
        mine, theirs = _get(self), _get(value)
        super().__setitem__(key, value)
        if mine is None and theirs is None:
            return
        if not _core.tracking() or not _core.is_numeric(self._magnitude):
            self.__dict__.pop(ATTRIBUTE, None)
            return
        factor = 1.0
        if theirs is not None and value._units != self._units:
            factor = _ratio(self._REGISTRY, value._units, self._units)
        _core.attach(self, _placed(mine, key, np.shape(self._magnitude), theirs, factor))

    def __iter__(self):
        elements = super().__iter__()  # raises TypeError for a value that isn't an array, as pint does
        mine = _get(self)
        if mine is None or not _core.tracking():
            return elements
        shape = np.shape(self._magnitude)
        return (_core.attach(element, mine.at(i, shape)) for i, element in enumerate(elements))

    @property
    def T(self) -> Quantity:
        result = super().T
        mine = _get(self)
        if mine is None or not _core.tracking():
            return result
        return _core.attach(result, mine.rearranged(np.transpose, np.shape(self._magnitude)))

    @property
    def flat(self) -> Iterator[Quantity]:
        mine = _get(self)
        if mine is None or not _core.tracking():
            yield from super().flat
            return
        flat = mine.rearranged(np.ravel, np.shape(self._magnitude))
        for i, element in enumerate(super().flat):
            yield _core.attach(element, flat.at(i, (np.size(self._magnitude),)) if flat is not None else None)

    def _numpy_method_wrap(self, func, *args, **kwargs):
        mine = _get(self)
        inputs = _core.tracked_in(*args, *kwargs.values()) if _core.tracking() else []
        if (mine is None and not inputs) or not _core.tracking():
            return super()._numpy_method_wrap(func, *args, **kwargs)
        token = _untracked.set(True)
        try:
            result = super()._numpy_method_wrap(func, *args, **kwargs)
        finally:
            _untracked.reset(token)
        name = func.__name__
        if name in _NO_VALUE or not hasattr(result, "_magnitude"):
            return result
        if name in _REARRANGE and mine is not None and not inputs:
            shape = np.shape(self._magnitude)
            return _core.attach(result, mine.rearranged(lambda a: getattr(a, name)(*args, **kwargs), shape))

        def call(q, *a, **k):
            return getattr(q, name)(*a, **k)

        return _core.through(call, (self, *args), kwargs, result, _package.dimensionless, what=name)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if not _core.tracking():
            return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if not _core.tracked_in(*inputs):
            return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        parent = super()

        def call(*a, **k):
            return parent.__array_ufunc__(ufunc, method, *a, **k)

        token = _untracked.set(True)
        try:
            result = call(*inputs, **kwargs)
        finally:
            _untracked.reset(token)
        name = getattr(ufunc, "__name__", "")
        if result is NotImplemented or name in _NO_VALUE or "out" in kwargs:
            return result
        elementwise = method == "__call__" and getattr(ufunc, "signature", None) is None
        return _core.through(call, inputs, kwargs, result, _package.dimensionless, elementwise=elementwise,
                             what=name or "a numpy function")

    def __array_function__(self, func, types, args, kwargs):
        if not _core.tracking():
            return super().__array_function__(func, types, args, kwargs)
        if not _core.tracked_in(*args, *kwargs.values()):
            return super().__array_function__(func, types, args, kwargs)
        parent = super()

        def call(*a, **k):
            return parent.__array_function__(func, types, a, k)

        token = _untracked.set(True)
        try:
            result = call(*args, **kwargs)
        finally:
            _untracked.reset(token)
        name = getattr(func, "__name__", "")
        if result is NotImplemented or name in _NO_VALUE or "out" in kwargs:
            return result
        return _core.through(call, args, kwargs, result, _package.dimensionless, what=name or "a numpy function")


def _is_negative(side) -> bool:
    """Whether a side of an uncertainty is the one below the value"""
    if isinstance(side, str):
        return side.strip().startswith(("-", "\N{MINUS SIGN}"))
    try:
        return bool(np.all(np.less(getattr(side, "_magnitude", side), 0)))
    except TypeError:
        return False


def _two_sided(uncertainty) -> bool:
    """Whether an uncertainty is given by its two sides, ``(+0.02,
    -0.01)``: a tuple of two, one of them with a minus sign"""
    return isinstance(uncertainty, tuple) and len(uncertainty) == 2 and sum(map(_is_negative, uncertainty)) == 1


def _unsigned(side):
    """A side of an uncertainty without its sign"""
    if isinstance(side, str):
        return side.strip().lstrip("+-\N{MINUS SIGN}")
    if hasattr(side, "_magnitude"):
        return side.__class__(np.abs(side._magnitude), side._units)
    return np.abs(side)


def _fraction(error):
    """A relative uncertainty as a number: 0.02 for 2 %"""
    if hasattr(error, "_magnitude"):
        if not error.dimensionless:
            raise ValueError(f"{error} is not a valid relative error.")
        return error.to("")._magnitude
    return error


def _before(value, spread):
    """A copy of `value`, about to be changed in place, for its draws"""
    if not _core.drawing():
        return None
    copy = _core.shifted(value, 0.0)
    return copy if spread is None else _core.attach(copy, spread)


def _bends_of_product(r, a, b, division, mine, theirs):
    """What ``r = a*b`` or ``r = a/b`` adds to the bends of its operands
    (:attr:`~._core.Spread.bend`): half of each second derivative times
    the variance or the covariance it goes with, and for ``a*b`` what the
    product of the two bends adds"""
    bends = []
    if division:
        if theirs is not None:
            bends.append(np.divide(r, np.square(b)) * _core.covariance(theirs, theirs))
        if mine is not None and theirs is not None:
            bends.append(-np.divide(_over(r, a, np.divide(1.0, b)), b) * _core.covariance(mine, theirs))
    elif mine is not None and theirs is not None:
        slope = _over(_over(r, a, b), b, 1.0)
        bends.append(slope * _core.covariance(mine, theirs))
        if _core._is_bent(mine.bend) and _core._is_bent(theirs.bend):
            # small, except beside what's left where the other bends cancel: exp(x**2)*erfc(x)
            bends.append(slope * mine.bend * theirs.bend)
    return [_finite(bend) for bend in bends]


def _bends_of_power(r, a, n, mine, theirs, factor):
    """What ``r = a**n`` adds to the bends of its operands

    :param factor: how much `n` changes per change in the exponent's own
        units
    """
    bends = []
    if mine is not None:
        curving = 0.5 * n * np.subtract(n, 1)
        bends.append(np.where(curving == 0, 0.0, curving * np.power(a, np.subtract(n, 2.0)))
                     * _core.covariance(mine, mine))
    if theirs is not None:
        log = np.log(np.abs(a))
        bends.append(0.5 * r * np.square(log * factor) * _core.covariance(theirs, theirs))
        if mine is not None:
            bends.append(np.power(a, np.subtract(n, 1.0)) * (1.0 + n * log) * factor * _core.covariance(mine, theirs))
    return [_finite(bend) for bend in bends]


def _finite(bend):
    return _core._plain(np.where(np.isfinite(bend), bend, _core.UNKNOWN))


def _slope(result, value, otherwise):
    """``result/value``, how a product changes with one of its factors;
    `otherwise` where the factor is zero, or an array of expressions"""
    if isinstance(value, np.ndarray) or isinstance(result, np.ndarray):
        return otherwise
    try:
        if value == 0:
            return otherwise
    except Exception:
        return otherwise
    return result/value


def _ratio(registry, source, target):
    """How much a value in units `target` changes when the same value in
    `source` changes by one: 1.8 from K to °F, 1 from °C to K"""
    if source == target:
        return 1.0
    key = (source, target)
    found = _RATIOS.get(key)
    if found is None:
        token = _untracked.set(True)
        try:
            try:
                found = float(registry.convert(1.0, source, target) - registry.convert(0.0, source, target))
            except Exception:
                # units that add without converting to each other (K as a difference, a plain kg taking on
                # a substance): the sizes of the two
                found = float(registry._get_root_units(source)[0] / registry._get_root_units(target)[0])
        finally:
            _untracked.reset(token)
        if not math.isfinite(found) or found == 0:
            found = 1.0
        _RATIOS[key] = found
    return found


def _placed(mine, key, shape, theirs, factor):
    """The spread of an array of `shape` (its own `mine`) after the
    elements `key` are set to a value whose spread is `theirs`"""
    shared = {}
    own = []
    bend = 0.0
    if any(spread is not None and np.any(spread.bend) for spread in (mine, theirs)):
        bend = np.array(np.broadcast_to(0.0 if mine is None else mine.bend, shape), dtype=float)
        bend[key] = 0.0 if theirs is None else np.multiply(factor, theirs.bend)
    if mine is not None:
        for cause, change in mine.shared.items():
            full = np.array(np.broadcast_to(change, shape), dtype=float)
            full[key] = 0.0
            shared[cause] = full
        for cause, index, change in mine.own:
            index = np.array(np.broadcast_to(index, shape))
            change = np.array(np.broadcast_to(change, shape), dtype=float)
            index[key] = -1
            change[key] = 0.0
            own.append((cause, index, change))
    if theirs is not None:
        for cause, change in theirs.shared.items():
            full = shared.get(cause)
            if full is None:
                full = np.zeros(shape)
            full[key] = np.multiply(factor, change)
            shared[cause] = full
        for cause, index, change in theirs.own:
            full_index = np.full(shape, -1)
            full_change = np.zeros(shape)
            full_index[key] = index
            full_change[key] = np.multiply(factor, change)
            own.append((cause, full_index, full_change))
    shared = {cause: change for cause, change in shared.items() if np.any(change)}
    draws, linear = None, _core.is_linear(mine, theirs)
    if not linear and any(spread is not None and spread.draws is not None for spread in (mine, theirs)):
        draws = np.array(np.broadcast_to(_monte_carlo.draws_of(mine, shape), (_package.trials, *shape)))
        its = draws[(slice(None), *_core._as_tuple(key))]
        new = _monte_carlo.draws_of(theirs, _monte_carlo.shape_of(theirs))
        its[...] = np.multiply(factor, _monte_carlo.aligned(new, its.ndim - 1))
        draws[(slice(None), *_core._as_tuple(key))] = its
    told = any(spread is not None and spread.told for spread in (mine, theirs))
    return _core._spread(shared, own, bend, told, draws, linear)
