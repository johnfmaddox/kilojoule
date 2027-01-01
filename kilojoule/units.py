"""
units
~~~~~
The package-wide pint `UnitRegistry` (`ureg`), `Quantity`, and
`Measurement` classes, with kiloJoule's own rules for

- temperatures: absolute values shown in °C or °F, and differences

- substance units: ``kg_water``, ``kJ/kmol_CO2``, defined on first use
  for any substance in the registry; plain kg and kmol take on a
  substance, and different substances never combine

- angles: a radian is dropped from a product (``omega*r`` is in m/s), and
  Hz converts to rad/s and rpm as cycles per second

and a few conveniences (`cfm`, `lbm`, `USD`).
"""

from __future__ import annotations

import functools as _functools
import operator as _operator
import sys as _sys
from contextvars import ContextVar as _ContextVar

import pint
from pint import UnitRegistry
from pint.util import UnitsContainer as _UnitsContainer
from collections.abc import Callable, Collection
from typing import Any, TYPE_CHECKING

from . import _complex
from ._cancel import Canceled as _Canceled
from ._tensors import _index
from ._uncertainty import _core as _uncertainty, _digits
from ._uncertainty._quantity import Uncertain as _Uncertain
from ._tensors._matrix import MixedArray as _MixedArray, is_marked as _is_marked, mark as _mark

# The inverse hyperbolic functions give a plain number, not an angle as
# pint has it (arccosh(3) in rad), so a shape factor 2 pi L/arccosh(2z/D)
# is in m, with no 1 rad/1 shown converting it
from pint.facets.numpy.numpy_func import implement_func as _implement_func, implements as _implements

if TYPE_CHECKING:
    import numpy as np
    from .mixtures import Mixture
    from .substances import Substance

for _name in ("arcsinh", "arccosh", "arctanh"):
    _implement_func("ufunc", _name, input_units="", output_unit="")
del _name

# ---------------------------------------------------------------------------
# Temperatures. Temperatures from tables and property objects
# are absolute (K or °R); one that kiloJoule knows is a temperature carries
# the unit it is shown in (`display_units`, "degC" or "degF"). The
# difference of two absolute temperatures is a difference unit (Δ°C, Δ°F),
# which cancels against K (°R) in products.
# ---------------------------------------------------------------------------

_ABSOLUTE = {
    _UnitsContainer({"kelvin": 1}): "kelvin",
    _UnitsContainer({"degree_Rankine": 1}): "degree_Rankine",
}
_OFFSET = {
    _UnitsContainer({"degree_Celsius": 1}): "degC",
    _UnitsContainer({"degree_Fahrenheit": 1}): "degF",
}
_DIFFERENCE = {
    _UnitsContainer({"delta_degree_Celsius": 1}): "degC",
    _UnitsContainer({"delta_degree_Fahrenheit": 1}): "degF",
}
#: the difference unit of each display unit, and the absolute unit with the
#: same size
DIFFERENCE_UNITS = {"degC": "delta_degC", "degF": "delta_degF"}
ABSOLUTE_UNITS = {"degC": "K", "degF": "degR"}
# a difference unit and the absolute unit of the same size, which cancel
_SAME_SIZE = (("delta_degree_Celsius", "kelvin"), ("delta_degree_Fahrenheit", "degree_Rankine"))

_OFFSET_NOTE = (
    "A temperature in °C or °F is in an offset unit, which can't be multiplied, divided or "
    "raised to a power. Use T.to('K') (or 'degR') for the absolute temperature, or subtract "
    "two temperatures for a difference. Temperatures in a kiloJoule table, or from a property "
    "object, are already absolute."
)


def _units_of(quantity):
    """`quantity`'s units, or ``None`` if it isn't a pint quantity (a
    DataFrame's attributes can be columns)"""
    return quantity._units if isinstance(quantity, pint.Quantity) else None


def display_units(quantity: Any) -> str | None:
    """The unit an absolute temperature is shown in (``"degC"``,
    ``"degF"``), or ``None`` for anything else, including a temperature
    kiloJoule doesn't know is absolute (a value typed in K could be a
    difference)"""
    if _units_of(quantity) not in _ABSOLUTE:
        return None
    return quantity.__dict__.get("display_units")


def mark_temperature(quantity: Quantity, display: str | None) -> Quantity:
    """Mark `quantity`, if it is an absolute temperature (K or °R), as one
    shown in `display` (``"degC"``, ``"degF"``, or ``None`` for its own
    units); returns `quantity`"""
    if display is not None and _units_of(quantity) in _ABSOLUTE:
        quantity.display_units = display
    return quantity


def is_absolute_temperature(quantity: Any) -> bool:
    """Whether `quantity` is in K or °R"""
    return _units_of(quantity) in _ABSOLUTE


def is_offset_temperature(quantity: Any) -> bool:
    """Whether `quantity` is in °C or °F"""
    return _units_of(quantity) in _OFFSET


def is_temperature_difference(quantity: Any) -> bool:
    """Whether `quantity` is in Δ°C or Δ°F"""
    return _units_of(quantity) in _DIFFERENCE


def _converted_temperature(quantity) -> bool:
    """Whether `quantity` (in K or °R) was converted from a temperature
    kiloJoule knew was absolute: ``Quantity(20, 'degC').to('K')``, or a
    marked one's ``.to('K')``. It's shown in its own units, but it's no
    more a difference than the temperature it came from"""
    return _units_of(quantity) in _ABSOLUTE and quantity.__dict__.get("converted_temperature", False)


def known_temperature(quantity: Any) -> bool:
    """Whether `quantity` is an absolute temperature kiloJoule knows is
    one: marked with its display unit, or written in °C or °F"""
    return display_units(quantity) is not None or is_offset_temperature(quantity)


def _difference_display(a, b):
    """The display unit for a difference of `a` and `b`: a marked
    temperature's, or an offset temperature's own"""
    for q in (a, b):
        shown = display_units(q) or _OFFSET.get(_units_of(q))
        if shown:
            return shown
    return None


_OFFSET_DIFFERENCE = {units: DIFFERENCE_UNITS[shown] for units, shown in _OFFSET.items()}
_DIFFERENCE_OF = _OFFSET_DIFFERENCE
_ABSOLUTE_OF = {units: ABSOLUTE_UNITS[shown] for units, shown in _OFFSET.items()}

_ADD_NOTE = (
    "Adding two temperatures has no meaning. If one of them is a temperature difference, "
    "write it in delta_degC (delta_degF), e.g. Quantity(20, 'delta_degC'), or calculate it as "
    "the difference of two temperatures."
)


class AmbiguousTemperatureError(pint.OffsetUnitCalculusError):
    """A value in K (°R), or in units that reduce to K, subtracted from a
    temperature in °C (°F), when kiloJoule can't tell whether it is a
    temperature or a temperature difference

    The drop in temperature through a wall is a difference, and
    ``.to("delta_degC")`` says so::

        T_s = Quantity(80, "degC")                        # the wall's hot side
        drop = Quantity(2, "kW")*Quantity(5, "K/kW")      # the heat flow times the wall's resistance: 10 K
        T_s - drop
        # AmbiguousTemperatureError: ... 80 °C − 10 K: kiloJoule can't tell whether 10 K is a
        # temperature or a temperature difference. ...
        T_s - drop.to("delta_degC")                       # 70 °C

    The message gives the result read each way, and how to write each.
    """


def _ambiguous_subtraction(offset, other):
    """The error for ``offset - other``, with a note giving both readings
    and how to write each"""
    difference = _DIFFERENCE_OF[offset._units]
    error = AmbiguousTemperatureError(offset._units, other._units)
    try:
        as_difference = offset - other.to(difference)
        as_temperature = offset - mark_temperature(other.to(_ABSOLUTE_OF[offset._units]), _OFFSET[offset._units])
        readings = (
            f" Read as a temperature difference, the result is {_digits.quantity_text(as_difference, 5)}; read as "
            f"an absolute temperature, {_digits.quantity_text(as_temperature, 5)}."
        )
    except Exception:
        readings = ""
    whole, taken = _digits.quantity_text(offset, 5), _digits.quantity_text(other, 5)
    error.add_note(
        f"{whole} − {taken}: kiloJoule can't tell whether {taken} is a temperature or a "
        f"temperature difference.{readings} A rate equation gives a difference (q*R, q/(h*A), "
        f"Q/(mdot*c_p)): convert it with .to('{difference}'). An equation of state or a temperature "
        f"ratio gives an absolute temperature (p*v/R, T.to('K')*(p_2/p_1)**n): convert it with "
        f".to('{_OFFSET[offset._units]}') before subtracting."
    )
    return error


def _as_difference(a, b, op):
    """The operand of ``a + b`` (``a - b``) that must be a temperature
    difference, if pint would call the operation ambiguous: a value in K
    (°R), or in units that reduce to it, added to a temperature in °C
    (°F) (``T_inf + q*R``), unless kiloJoule knows it is a temperature
    (marked).

    Subtracted from °C (°F), the same value could be either: a
    difference (``T_inf - q*R``) or an absolute temperature (``T_1 -
    p*v/R``), and its units don't say which (``q/(mdot*c_p)`` reduces to
    K or not depending on the units of q). Unless kiloJoule knows it is a
    temperature (marked), when pint reads it as one, that raises
    :class:`AmbiguousTemperatureError`, with a note giving both readings.
    A value written in Δ°C (Δ°F) is a difference and works."""
    if not isinstance(b, pint.Quantity):
        return None
    adding = op in (_operator.add, _operator.iadd)
    for offset, other in ((a, b), (b, a)):
        if other is a and not adding:
            continue  # x − 30 °C: x can't be a difference
        if offset._units not in _OFFSET or other._units in _OFFSET or other._units in _DIFFERENCE:
            continue
        if other.dimensionality != {"[temperature]": 1}:
            continue
        if display_units(other) is not None or _converted_temperature(other):
            return None  # a known temperature: pint reads it as one
        if not adding:
            raise _ambiguous_subtraction(offset, other)
        return other
    return None


class TemperatureQuantity(UnitRegistry.Quantity):
    """pint's Quantity, knowing absolute temperatures from differences

    - A temperature minus a temperature is a difference: K − K (°R − °R)
      gives Δ°C (Δ°F) when either was marked as shown in °C (°F), or
      written in °C (°F). Unmarked K − K stays K.
    - An absolute temperature plus or minus a difference is an absolute
      temperature, marked as shown like the temperature.
    - Something added to a temperature in °C (°F) is a difference: 27 °C +
      q/(mdot·c_p) works when q/(mdot·c_p) is in K, where pint would call
      it ambiguous. A temperature kiloJoule knows is one (from a table or
      property object) can't be added to one in °C: that raises, with a
      note.
    - Something in K (°R) subtracted from a temperature in °C (°F) could
      be a difference or a temperature. A known temperature is read as
      one; anything else raises :class:`AmbiguousTemperatureError`, with a
      note saying how to write each.
    - ``.to('K')`` (``.to('degR')``) of a temperature in °C (°F), or of a
      marked one, is still known to be a temperature for the two rules
      above, though it's shown in K.
    - A difference unit cancels against the absolute unit of the same size
      in a product or quotient: kJ/(kg·K) × Δ°C is kJ/kg.
    - Multiplying an offset temperature (°C) raises pint's
      ``OffsetUnitCalculusError`` with a note saying what to write instead.
    """

    def _temperature_result(self, other, op, result):
        if not isinstance(other, pint.Quantity) or not isinstance(result, pint.Quantity):
            return result
        own, theirs = self._units, other._units
        if op in (_operator.sub, _operator.isub):
            temperatures = (own in _ABSOLUTE or own in _OFFSET) and (theirs in _ABSOLUTE or theirs in _OFFSET)
            if temperatures and result._units in _ABSOLUTE:
                shown = _difference_display(self, other)
                if shown is not None:
                    return result.to(DIFFERENCE_UNITS[shown])
                return result
        # absolute ± difference is absolute (pint already gives the
        # absolute unit); keep showing it as the temperature was shown
        if result._units in _ABSOLUTE:
            if own in _ABSOLUTE and theirs in _DIFFERENCE:
                shown = display_units(self) or _DIFFERENCE[theirs]
            elif theirs in _ABSOLUTE and own in _DIFFERENCE and op in (_operator.add, _operator.iadd):
                shown = display_units(other) or _DIFFERENCE[own]
            else:
                return result
            if result is self:  # in place: keep its mark
                return result
            result.display_units = shown
        return result

    def _note_conversion(self, result):
        """Mark `result`, converted from `self`, as a temperature if `self`
        was known to be one"""
        if result._units in _ABSOLUTE and (
            self._units in _OFFSET or display_units(self) is not None or _converted_temperature(self)
        ):
            result.__dict__["converted_temperature"] = True
        return result

    def to(self, other: str | pint.Unit | pint.util.UnitsContainer | None = None, *contexts: Any,
           **ctx_kwargs: Any) -> Quantity:
        return self._note_conversion(super().to(other, *contexts, **ctx_kwargs))

    def ito(self, other: str | None = None, *contexts: Any, **ctx_kwargs: Any) -> None:
        known = self._units in _OFFSET or display_units(self) is not None or _converted_temperature(self)
        super().ito(other, *contexts, **ctx_kwargs)
        self.__dict__.pop("converted_temperature", None)
        if known and self._units in _ABSOLUTE:
            self.__dict__["converted_temperature"] = True

    def _add_sub(self, other, op):
        if (difference := _as_difference(self, other, op)) is not None:
            if difference is other:
                return self._add_sub(other.to(_OFFSET_DIFFERENCE[self._units]), op)
            # self is the difference, added to an offset temperature
            return self.to(_OFFSET_DIFFERENCE[other._units])._add_sub(other, op)
        try:
            result = super()._add_sub(other, op)
        except pint.OffsetUnitCalculusError as error:
            if op in (_operator.add, _operator.iadd):
                error.add_note(_ADD_NOTE)
            raise
        return self._temperature_result(other, op, result)

    def _iadd_sub(self, other, op):
        if _as_difference(self, other, op) is not None:
            return self._add_sub(other, op)  # changes units: not in place
        try:
            result = super()._iadd_sub(other, op)
        except pint.OffsetUnitCalculusError as error:
            if op in (_operator.add, _operator.iadd):
                error.add_note(_ADD_NOTE)
            raise
        return self._temperature_result(other, op, result)

    @staticmethod
    def _cancel_differences(result):
        units = getattr(result, "_units", None)
        if units is None or len(units) < 2:
            return result
        for difference, absolute in _SAME_SIZE:
            if difference in units and absolute in units:
                n = units[difference]
                result = result.__class__(
                    result._magnitude, units.remove([difference]).add(absolute, n)
                )
                units = result._units
        return result

    def _mul_div(self, other, magnitude_op, units_op=None, **kwargs):
        try:
            result = super()._mul_div(other, magnitude_op, units_op, **kwargs)
        except pint.OffsetUnitCalculusError as error:
            error.add_note(_OFFSET_NOTE)
            raise
        return self._cancel_differences(result)

    def _imul_div(self, other, magnitude_op, units_op=None, **kwargs):
        try:
            result = super()._imul_div(other, magnitude_op, units_op, **kwargs)
        except pint.OffsetUnitCalculusError as error:
            error.add_note(_OFFSET_NOTE)
            raise
        result.__dict__.pop("converted_temperature", None)  # T *= 2 isn't a temperature known as one
        return self._cancel_differences(result)

    def __rtruediv__(self, other):
        try:
            return self._cancel_differences(super().__rtruediv__(other))
        except pint.OffsetUnitCalculusError as error:
            error.add_note(_OFFSET_NOTE)
            raise

    def __pow__(self, other):
        if isinstance(other, _Canceled):
            return self
        try:
            return super().__pow__(other)
        except pint.OffsetUnitCalculusError as error:
            error.add_note(_OFFSET_NOTE)
            raise


# ---------------------------------------------------------------------------
# Substance units. A mass or mole unit, an underscore and a
# substance (kg_water, kmol_CO2, lbmol_R134a) is a unit of that substance
# alone, in a pint dimension of its own: [mass_water], [substance_water]
# ([substance] is pint's name for amount of substance). Units are defined
# the first time pint reads one, and the suffix must name a substance in the
# registry (kilojoule.substances), so kg_water, kg_H2O and kg_R718 are one
# unit. Plain kg and kmol are generic: they take on a substance in
# arithmetic (2 kg + 3 kg_water is 5 kg_water; kg/s × kJ/kg_water is kJ/s).
# Different substances never combine on their own.
# ---------------------------------------------------------------------------
import itertools as _itertools
import math as _math
import re as _re
import warnings as _warnings
from fractions import Fraction as _Fraction
from functools import lru_cache as _lru_cache
from typing import NamedTuple as _NamedTuple

#: the plain units a substance unit is made from, and what they measure
_BASES = {"gram": "mass", "pound": "mass", "mole": "amount", "pound_mole": "amount"}
_BASE_ORDER = ("pound_mole", "gram", "pound", "mole")  # longest match first

# Three substances have names of their own in units, not the registry's:
# [mass_water], [mass_dry_air] and [mass_humid_air]. Air and dry air are one
# substance.
_WATER = "XLYOFNOQVPJJNP-UHFFFAOYSA-N"
_SLUGS = {_WATER: "water", "air": "dry_air", "humid air": "humid_air"}  # substance id -> name in units
_IDS = {slug: id_ for id_, slug in _SLUGS.items()}  # name in units -> substance id
#: short names written as a unit's suffix, besides the registry's names
_SUFFIX_ALIASES = {"w": "water", "a": "air", "da": "air", "ha": "humid air"}
#: abbreviations of the three substances above, without loading the registry
_LEGACY_ABBREVIATIONS = {"water": "w", "dry_air": "a", "humid_air": "ha"}
_REFRIGERANT = _re.compile(r"R\d")

#: The name in units of a sum of different substances' amounts:
#: kg_water + kg_CO2 is 2 kg_mixed, shown as kg. It acts as a plain
#: unit (it takes on a substance in products, conversions and table rows)
#: except in a sum, where a plain unit would take on the other operand's
#: substance and N_CO2 + N_H2O + N_N2 would end in kmol_N2.
_MIXED = "mixed"
_MIXED_DIMENSIONS = ("[mass_mixed]", "[substance_mixed]")
_MIXED_TEXT = _re.compile(r"\\?_mixed(?![A-Za-z0-9_])")

#: each mixture's components, by name in units; air and
#: humid air are found on first use, others come from define_mixture()
_COMPONENTS = {}

#: abbreviations set for this session, by the substance's name as written
#: (``params["abbreviations"]``, ``Properties(..., abbreviation=...)``)
_ABBREVIATION_SETTINGS = {}

_REG = None  # the registry, once built
_DEFINING = False


class _Info(_NamedTuple):
    """The mass and mole units in a unit container: (name, exponent,
    kind, relabelable) for each generic one, (name, exponent, kind, slug)
    for each substance one"""

    generic: tuple
    substance: tuple
    mixed: bool = False  # a mixed amount's unit among the generic ones


_NO_INFO = _Info((), ())


@_lru_cache(maxsize=None)
def _unit_kind(name):
    """``("generic", kind, relabelable)``, ``("substance", kind, slug)`` or
    None for one unit's canonical name"""
    dims = _REG._get_dimensionality(_UnitsContainer({name: 1}))
    if len(dims) != 1:
        return None
    ((dim, exponent),) = dims.items()
    if exponent != 1:
        return None
    if dim in ("[mass]", "[substance]"):
        kind = "mass" if dim == "[mass]" else "amount"
        return ("generic", kind, _generic_base(name) is not None)
    for kind, head in (("mass", "[mass_"), ("amount", "[substance_")):
        if dim.startswith(head):
            slug = dim[len(head):-1]
            if slug == _MIXED:  # a sum of different substances: plain, mostly
                return ("generic", kind, True)
            return ("substance", kind, slug)
    return None


@_lru_cache(maxsize=None)
def _is_mixed(name):
    """Whether one unit's canonical name is a mixed amount's (kilogram_mixed)"""
    dims = _REG._get_dimensionality(_UnitsContainer({name: 1}))
    return len(dims) == 1 and next(iter(dims)) in _MIXED_DIMENSIONS


def _has_mixed(units):
    return _info(units).mixed


def _plain_name(name, slug=None):
    """The plain unit of a substance unit (`slug`) or a mixed amount's
    unit: kilogram_water, kilogram_mixed -> kilogram"""
    if slug is not None and slug != _MIXED:
        return _generic_unit(name, slug)
    return name[: -len(_MIXED) - 1] if _is_mixed(name) else name


def _unmixed(units):
    """`units` with mixed amounts' units made plain"""
    return _relabel(units, {name: _plain_name(name) for name, *_ in _info(units).generic
                            if _is_mixed(name)})


def _generic_base(name):
    """The plain unit `name` is a prefix of (``"gram"`` for
    ``"kilogram"``), or None"""
    for base in _BASE_ORDER:
        if name.endswith(base):
            prefix = name[: -len(base)]
            if not prefix or prefix in _REG._prefixes:
                return base
    return None


@_lru_cache(maxsize=4096)
def _info(units):
    if _REG is None or not units:
        return _NO_INFO
    generic, substance = [], []
    for name, exponent in units.items():
        kind = _unit_kind(name)
        if kind is None:
            continue
        (generic if kind[0] == "generic" else substance).append((name, exponent, kind[1], kind[2]))
    if not generic and not substance:
        return _NO_INFO
    return _Info(tuple(generic), tuple(substance), any(_is_mixed(name) for name, *_ in generic))


@_lru_cache(maxsize=None)
def _substance_unit(generic_name, slug):
    """The unit of `slug` matching a plain unit: kilogram -> kilogram_water
    (a mixed amount's unit counts as plain: kilogram_mixed -> kilogram_water)"""
    return _REG.get_name(f"{_plain_name(generic_name)}_{slug}")


def _generic_unit(substance_name, slug):
    """The plain unit matching a substance unit: kilogram_water -> kilogram"""
    return substance_name[: -len(slug) - 1]


def _relabel(units, mapping):
    """`units` with each unit named in `mapping` replaced"""
    if not mapping:
        return units
    items = {}
    for name, exponent in units.items():
        new = mapping.get(name, name)
        items[new] = items.get(new, 0) + exponent
    return _UnitsContainer({name: n for name, n in items.items() if n})


def _substances_in(units):
    return {slug for *_, slug in _info(units).substance}


def _drop(units, slugs=None):
    """`units` with the substance units of `slugs` made plain; by default
    all of them, and mixed amounts' units too"""
    if slugs is None:
        units = _unmixed(units)
    return _relabel(units, {name: _generic_unit(name, slug)
                            for name, _, _, slug in _info(units).substance
                            if slugs is None or slug in slugs})


# -- mixtures


def _components(slug):
    """The names in units of a mixture's components; empty for anything
    that isn't a mixture"""
    found = _COMPONENTS.get(slug)
    if found is not None:
        return found
    found = frozenset()
    if slug == "humid_air":
        found = frozenset({"dry_air", "water"})
    elif slug in _IDS:
        from . import substances

        listed = substance(slug).components  # air: NASA's N2, O2, Ar and CO2
        if listed:
            found = frozenset(substance_slug(substances.get(name, warn=False)) for name in listed)
    _COMPONENTS[slug] = found
    return found


def define_mixture(mixture: str | Mixture, components: Collection[str | Substance]) -> None:
    """Make `mixture` a mixture of `components` for substance units:
    kg_N2/kmol_p + kg_CO2/kmol_p is then kg_p/kmol_p, and
    y_CO2·p in kmol_CO2/kmol_p × kPa comes out in kPa. Air (N2, O2, Ar and
    CO2) and humid air (dry air and water) are mixtures already.

    :param mixture: the mixture, as a registry substance or anything
        :func:`kilojoule.substances.get` takes
    :param components: its components, each as `mixture` is given
    """
    slug = substance_slug(mixture)
    _COMPONENTS[slug] = frozenset(substance_slug(c) for c in components)
    _is_fraction.cache_clear()


def _take_on(units, slug):
    """`units` with every plain mass and mole unit made `slug`'s"""
    return _relabel(units, {name: _substance_unit(name, slug)
                            for name, _, _, ok in _info(units).generic if ok})


# -- arithmetic


def _for_product(units, other, sign):
    """`units` with each plain unit that would cancel a substance unit of
    `other` in the product (`sign` 1) or quotient (-1) made that
    substance's, where only one substance could be meant"""
    mine, theirs = _info(units), _info(other)
    if not mine.generic or not theirs.substance:
        return units
    mapping = {}
    for name, exponent, kind, ok in mine.generic:
        if not ok:
            continue
        candidates = {slug for _, e, k, slug in theirs.substance
                      if k == kind and exponent * e * sign < 0}
        if len(candidates) == 1:
            mapping[name] = _substance_unit(name, candidates.pop())
    return _relabel(units, mapping)


def _for_sum(units, target_dims):
    """`units` with plain units made a substance's so that its dimensions
    are `target_dims`, if exactly one way does; otherwise None"""
    # a mixed amount doesn't take on a substance in a sum (see _MIXED)
    generic = [(name, kind) for name, _, kind, ok in _info(units).generic
               if ok and not _is_mixed(name)]
    if not generic:
        return None
    targets = {"mass": [], "amount": []}
    for dim in target_dims:
        if dim.startswith("[mass_"):
            targets["mass"].append(dim[6:-1])
        elif dim.startswith("[substance_"):
            targets["amount"].append(dim[11:-1])
    options = [[None, *targets[kind]] for _, kind in generic]
    if all(len(o) == 1 for o in options) or _prod(len(o) for o in options) > 256:
        return None
    found = set()
    for choice in _itertools.product(*options):
        mapping = {name: _substance_unit(name, slug)
                   for (name, _), slug in zip(generic, choice) if slug}
        if not mapping:
            continue
        candidate = _relabel(units, mapping)
        if _REG._get_dimensionality(candidate) == target_dims:
            found.add(candidate)
    return found.pop() if len(found) == 1 else None


def _prod(numbers):
    result = 1
    for n in numbers:
        result *= n
    return result


def _with_units(quantity, units):
    """`quantity` with its units relabeled (same size, so the same
    magnitude)"""
    new = quantity.__class__(quantity._magnitude, units)
    # attributes kiloJoule sets on a value: display_units, property_source, ...
    for name, attribute in quantity.__dict__.items():
        if not name.startswith("_") or name in (_uncertainty.ATTRIBUTE, "_changes"):  # the same size: the same uncertainty
            setattr(new, name, attribute)
    return new


def _paired(dims, slugs):
    """Whether the substances `slugs` cancel against plain mass or mole
    units `dims` holds implicitly, as kJ/kg_water's kg_water against the kg
    in kJ, or V²/(2 c_p,air)'s kg_air against the kg in J/kg (written m²/s²).
    A humidity ratio, kg_water/kg_air, holds no plain mass: not paired."""
    for plain, head in (("[mass]", "[mass_"), ("[substance]", "[substance_")):
        exponents = [e for e in (dims.get(f"{head}{slug}]", 0) for slug in slugs) if e]
        if not exponents:
            continue
        g = dims.get(plain, 0)
        if not g or any(e * g > 0 for e in exponents) or sum(exponents) != -g:
            return False
    return True


def _join_by_dropping(a, b):
    """`a` and `b` in matching units, when one has no substance units and
    the other's substances cancel plain mass its units hold implicitly
    (h_water + V²/2, T + V²/(2 c_p,air)); otherwise None"""
    for sub, plain in ((a, b), (b, a)):
        info = _info(sub._units)
        if not info.substance or _info(plain._units).substance:
            continue
        if not _paired(sub.dimensionality, {slug for *_, slug in info.substance}):
            continue
        dropped = _drop(sub._units)
        if _REG._get_dimensionality(dropped) != plain.dimensionality:
            continue
        if sub is a:  # a keeps its units, as pint keeps the first operand's
            return a, b.__class__(b.m_as(dropped), a._units)
        return a, b.to(a._units)
    return None


def _numerator_amounts(units):
    """{name: slug} of the mass and mole units with exponent 1: a
    substance's slug, _MIXED for a mixed amount, None for a plain unit"""
    info = _info(units)
    found = {name: (_MIXED if _is_mixed(name) else None)
             for name, exponent, _, _ in info.generic if exponent == 1}
    found.update({name: slug for name, exponent, _, slug in info.substance if exponent == 1})
    return found


def _mix_for_sum(a, b):
    """`a` and `b` relabeled so that amounts of different substances add,
    or None when they differ in anything else

    The sum is a mixture's amount when the units name a mixture per
    amount, and every substance added is the mixture or one of its
    components: kg_N2/kmol_p + kg_CO2/kmol_p is kg_p/kmol_p. Otherwise it
    is a mixed amount, shown as plain kg or kmol: kg_water + kg_CO2."""
    na, nb = _numerator_amounts(a._units), _numerator_amounts(b._units)
    if not na or not nb:
        return None
    plain_a = _relabel(a._units, {n: _plain_name(n, s) for n, s in na.items()})
    plain_b = _relabel(b._units, {n: _plain_name(n, s) for n, s in nb.items()})
    if _REG._get_dimensionality(plain_a) != _REG._get_dimensionality(plain_b):
        return None  # e.g. kJ/kg_air + kJ/kg_water: values per amount (rule 3)
    labels = set(na.values()) | set(nb.values())
    added = labels - {None, _MIXED}
    if len(added) < 2 and _MIXED not in labels:
        return None
    per = {slug for _, exponent, _, slug in _info(plain_a).substance if exponent < 0}
    mixtures = sorted(m for m in per if _components(m))
    target = _MIXED
    if mixtures:
        fits = [m for m in mixtures if added <= _components(m) | {m}]
        if len(fits) == 1:
            target = fits[0]
        elif not fits:
            error = pint.DimensionalityError(a._units, b._units, a.dimensionality, b.dimensionality)
            outside = sorted(_display_name(s) for s in added - _components(mixtures[0]) - {mixtures[0]})
            error.add_note(
                f"{_describe(a._units)} and {_describe(b._units)} are per amount of "
                f"{_display_name(mixtures[0])}, which has no {_join_names(outside)} among its "
                f"components ({_join_names(sorted(_display_name(c) for c in _components(mixtures[0])))}).")
            raise error
    relabel = lambda amounts: {n: _substance_unit(_plain_name(n, s), target)
                               for n, s in amounts.items()}
    return (_with_units(a, _relabel(a._units, relabel(na))),
            _with_units(b, _relabel(b._units, relabel(nb))))


def _join_names(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _pair_for_sum(a, b, mix=True):
    """`a` and `b`, with a plain unit in one taking on the other's
    substance so they can be added; with `mix`, amounts of different
    substances relabeled to add (:func:`_mix_for_sum`)"""
    ia, ib = _info(a._units), _info(b._units)
    if not ia.substance and not ib.substance and not (mix and (ia.mixed or ib.mixed)):
        return a, b
    da, db = a.dimensionality, b.dimensionality
    if da == db:
        return a, b
    if ia.generic and ib.substance and (units := _for_sum(a._units, db)) is not None:
        return _with_units(a, units), b
    if ib.generic and ia.substance and (units := _for_sum(b._units, da)) is not None:
        return a, _with_units(b, units)
    if mix and (mixed := _mix_for_sum(a, b)) is not None:
        return mixed
    return _join_by_dropping(a, b) or (a, b)


@_lru_cache(maxsize=4096)
def _is_fraction(units):
    """Whether `units` are a component's ratio to its mixture and nothing
    else: kmol_CO2/kmol_p, kg_water/kg_humid_air"""
    info = _info(units)
    if info.generic or len(info.substance) != 2 or len(units) != 2:
        return False
    (_, e1, k1, s1), (_, e2, k2, s2) = info.substance
    if k1 != k2 or {e1, e2} != {1, -1}:
        return False
    component, mixture = (s1, s2) if e1 == 1 else (s2, s1)
    return component in _components(mixture)


def _without_amounts(units):
    """Whether `units` have dimensions and no mass or mole unit: kPa, m³"""
    info = _info(units)
    return not info.generic and not info.substance and bool(_REG._get_dimensionality(units))


def _cancel_fraction(a, b):
    """`a` and `b`, with a component's ratio to its mixture made a plain
    number next to a quantity with no mass or mole units:
    y_CO2·p in kmol_CO2/kmol_p × kPa is in kPa"""
    a_units = getattr(a, "_units", None)
    b_units = getattr(b, "_units", None)
    if a_units is None or b_units is None or not (_info(a_units).substance
                                                  or _info(b_units).substance):
        return a, b
    if _is_fraction(a_units) and _without_amounts(b_units):
        return _plain_fraction(a), b
    if _is_fraction(b_units) and _without_amounts(a_units) and isinstance(b, pint.Quantity):
        return a, _plain_fraction(b)
    return a, b


@_lru_cache(maxsize=1024)
def _fraction_factor(units):
    """The pure number one of `units` is (mol_CO2/kmol_p: 0.001)"""
    return _REG.Quantity(1, _drop(units)).m_as("")


def _plain_fraction(q):
    return q.__class__(q._magnitude * _fraction_factor(q._units), _UnitsContainer())


def _pair_for_product(a, b, sign):
    """`a` and `b`, with plain units that cancel the other's substance
    units taking that substance on"""
    a_units = getattr(a, "_units", None)
    b_units = getattr(b, "_units", None)
    if a_units is None or b_units is None:
        return a, b
    ia, ib = _info(a_units), _info(b_units)
    if not ((ia.generic and ib.substance) or (ib.generic and ia.substance)):
        return a, b
    new_a, new_b = _for_product(a_units, b_units, sign), _for_product(b_units, a_units, sign)
    if new_a is not a_units:
        a = _with_units(a, new_a)
    if new_b is not b_units:
        if isinstance(b, pint.Unit):
            b = a._REGISTRY.Quantity(1, b._units)
        b = _with_units(b, new_b)
    return a, b


def _describe(units):
    return f"{_REG.Unit(units):~P}" or "dimensionless"


def _note_sum(error, a, b):
    """Add a note on adding different substances to `error`"""
    if not isinstance(b, pint.Quantity):
        return
    mine, theirs = _substances_in(a._units), _substances_in(b._units)
    if not mine and not theirs or mine == theirs:
        return
    names = ", ".join(sorted(_display_name(s) for s in mine | theirs))
    per = lambda units: {slug for _, e, _, slug in _info(units).substance if e < 0}
    if per(a._units) != per(b._units):  # values per amount of different substances (rule 3)
        advice = ("Values per amount of different substances don't add. For a value per amount of "
                  "a mixture, weight each by its fraction: y_CO2*h_CO2 + y_H2O*h_H2O. ")
    else:
        advice = "To add them as plain values, convert each with .to(), e.g. .to('kJ/kg'). "
    error.add_note(
        f"{_describe(a._units)} and {_describe(b._units)} are for different substances ({names}), "
        f"which kiloJoule doesn't add. {advice}A plain number times a property value isn't an "
        "amount: write 1*h_CO2 + 2*h_H2O as Quantity(1, 'kmol')*h_CO2 + Quantity(2, 'kmol')*h_H2O."
    )


# -- conversions


def _exponents(dims):
    """{slug: [mass exponent, amount exponent]} of a dimensionality"""
    found = {}
    for dim, exponent in dims.items():
        if dim in _MIXED_DIMENSIONS:
            continue
        if dim.startswith("[mass_"):
            found.setdefault(dim[6:-1], [0, 0])[0] += exponent
        elif dim.startswith("[substance_"):
            found.setdefault(dim[11:-1], [0, 0])[1] += exponent
    return found


def _molar_mass(slug, src, dst):
    """The molar mass of `slug`, in g/mol (= kg/kmol)"""
    from .common import MissingPropertyError

    try:
        return substance(slug).M.magnitude
    except MissingPropertyError as missing:
        error = pint.DimensionalityError(src, dst)
        error.add_note(f"{missing}, so its mass and amount don't convert.")
        raise error from None


def _resolve(reg, value, src, dst):
    """The value and units to convert, for `src` and `dst` with different
    dimensions: a substance `dst` doesn't have is dropped, plain mass and
    mole units `src` has take on the substance `dst` has, and the mass and
    amount of a substance both name convert through its molar mass. Mass
    never becomes amount otherwise, so ``.to("kmol")`` still tells a mass
    from an amount. A mixed amount converts as a plain one."""
    src, dst = _unmixed(src), _unmixed(dst)
    src_dims, dst_dims = reg._get_dimensionality(src), reg._get_dimensionality(dst)
    if src_dims == dst_dims:
        return value, src, dst
    mine, theirs = _exponents(src_dims), _exponents(dst_dims)
    only_src = [s for s in mine if s not in theirs]
    only_dst = [s for s in theirs if s not in mine]
    if only_src and only_dst:
        error = pint.DimensionalityError(src, dst, src_dims, dst_dims)
        error.add_note(
            f"{_describe(src)} is for {', '.join(_display_name(s) for s in only_src)} and "
            f"{_describe(dst)} for {', '.join(_display_name(s) for s in only_dst)}: one substance "
            "doesn't convert to another. .to() with plain units (kg, kmol) drops the substance."
        )
        raise error
    for slug, (mass, amount) in mine.items():
        if slug in theirs:
            k = theirs[slug][0] - mass
            if k and mass + amount == sum(theirs[slug]):
                value = value * _molar_mass(slug, src, dst) ** k
                src = src * _UnitsContainer({f"gram_{slug}": k, f"mole_{slug}": -k})
    if only_src:
        src = _drop(src, set(only_src))
    if only_dst:
        # the plain mass and mole units `src` has take on `dst`'s substance;
        # a value with none (a plain number) doesn't
        if len(only_dst) == 1 and any(ok for *_, ok in _info(src).generic):
            src = _take_on(src, only_dst[0])
        elif (new := _for_sum(src, dst_dims)) is not None:
            src = new
        elif _paired(dst_dims, only_dst):
            # V²/2 in kJ/kg_water: the kg_water cancels the kg in kJ
            dst = _drop(dst, set(only_dst))
    return value, src, dst


# -- quantities and the registry


_DIVISIONS = (_operator.truediv, _operator.floordiv, _operator.itruediv, _operator.ifloordiv)


def _sign(op):
    """-1 for a division, 1 for a product (pint passes a casting helper as
    the magnitude operation of ``/`` and the operator as the units one)"""
    return -1 if op in _DIVISIONS or "div" in getattr(op, "__name__", "") else 1


#: numpy's name for a function -> sympy's
_SYMPY_NAMES = {"arcsin": "asin", "arccos": "acos", "arctan": "atan",
                "arcsinh": "asinh", "arccosh": "acosh", "arctanh": "atanh",
                **{n: n for n in ("exp", "log", "sin", "cos", "tan", "sinh", "cosh", "tanh")}}


def _of_a_variable(name, quantity):
    """numpy's function `name` of a quantity whose magnitude is an
    expression in a ``kj.Variable``, as an expression: ``exp(-t/tau)`` in
    ``kj.Integral(Qdot_0*exp(-t/tau), (t, t_0, t_1))``. ``None`` for any
    other quantity (an unknown's is left to the solver) or function."""
    magnitude = quantity._magnitude
    if isinstance(magnitude, (float, int)) or "sympy" not in _sys.modules:
        return None
    import sympy

    from ._showcalc.unknowns import is_unknown

    if not isinstance(magnitude, sympy.Basic) or is_unknown(quantity):
        return None
    if name == "sqrt":
        return quantity**0.5
    if name == "conjugate":
        return quantity.conjugate()
    if name == "log10":
        function = lambda x: sympy.log(x, 10)  # noqa: E731
    elif name in _SYMPY_NAMES:
        function = getattr(sympy, _SYMPY_NAMES[name])
    else:
        return None
    from ._uncertainty import _symbolic

    inside = quantity.to("")
    found = quantity.__class__(function(inside.magnitude), "")
    changes = _symbolic.changes_of(inside)
    if changes:
        # the chain rule: the function's slope where it's taken, times how what's inside changes
        with _symbolic.guarded(f"{name}(...)"):
            dummy = sympy.Dummy("u")
            slope = sympy.diff(function(dummy), dummy).subs(dummy, inside.magnitude)
            _symbolic.attach(found, _symbolic.plus([(slope, changes)]))
    return found


def _angle_of_variables(y, x):
    """``np.arctan2(y, x)`` where one of the two is an expression in a
    ``kj.Variable``: the angle of the point (x, y) as an expression, a plain
    number of radians, as ``np.arctan`` of one is. ``None`` for anything
    else."""
    if "sympy" not in _sys.modules:
        return None
    import sympy

    from ._showcalc.unknowns import is_unknown

    magnitudes = [getattr(value, "_magnitude", value) for value in (y, x)]
    if not any(isinstance(m, sympy.Basic) for m in magnitudes) or any(is_unknown(value) for value in (y, x)):
        return None
    first = y if isinstance(y, pint.Quantity) else x
    # the two in the same units: only their ratio matters
    y, x = (value.to(first.units) if isinstance(value, pint.Quantity) else first.__class__(value, "").to(first.units)
            for value in (y, x))
    from ._uncertainty import _symbolic

    up, across = sympy.sympify(y.magnitude), sympy.sympify(x.magnitude)
    found = first.__class__(sympy.atan2(up, across), "")
    changes_up, changes_across = _symbolic.changes_of(y), _symbolic.changes_of(x)
    if changes_up or changes_across:
        # the angle turns by (x dy - y dx)/(x**2 + y**2)
        with _symbolic.guarded("arctan2(...)"):
            square = up**2 + across**2
            _symbolic.attach(found, _symbolic.plus([(across/square, changes_up), (-up/square, changes_across)]))
    return found


class SubstanceQuantity(TemperatureQuantity):
    """kiloJoule's Quantity: :class:`TemperatureQuantity`, with substance
    units

    - A plain mass or mole unit takes on a substance: in ``+`` and ``-``
      when that makes the two operands match (2 kg + 3 kg_water is
      5 kg_water), and in ``*`` and ``/`` when it would cancel a unit of
      exactly one substance (kg/s × kJ/kg_water is kJ/s).
    - Amounts of different substances add to a plain amount: kg_water +
      kg_CO2 is 2 kg, kept as a mixed amount, which takes on no substance in
      a later sum. With a mixture per amount in the units, the sum is the
      mixture's: kg_N2/kmol_p + kg_CO2/kmol_p is kg_p/kmol_p. Values per
      amount of different substances never add (kJ/kg_air + kJ/kg_water
      raises ``DimensionalityError``, with a note), and comparisons don't
      mix substances.
    - A component's ratio to its mixture cancels next to a quantity with
      no mass or mole units: kmol_CO2/kmol_p × kPa is kPa.
    - ``.to()`` drops a substance for plain units (``.to("kg")``), and
      converts one substance's mass and amount through its molar mass.
    """

    def _sympy_(self):
        # sympy calls this for a quantity on the right of a sympy symbol's
        # operator, as with a unitless unknown, ``epsilon*sigma``. A
        # quantity with units isn't a sympy number: sympy's operator then
        # gives way to the quantity's (``__rmul__``), which keeps the
        # units. Otherwise sympy tries ``float(quantity)``, which raises
        # DimensionalityError. A dimensionless one is its number.
        import sympy

        if self.dimensionless:
            return sympy.sympify(self.to("").magnitude)
        raise sympy.SympifyError(self)

    def _add_sub(self, other, op):
        if isinstance(other, (_Canceled, _MixedArray, _index.Indexed)):
            return NotImplemented
        if isinstance(other, pint.Quantity):
            a, other = _pair_for_sum(self, other)
            if a is not self:
                return a._add_sub(other, op)
        try:
            return _as_matrix(super()._add_sub(other, op), self, other)
        except pint.DimensionalityError as error:
            _note_sum(error, self, other)
            raise

    def __getitem__(self, key):
        if _index.has_index(key):  # sigma[i, j], in index notation
            return _index.at(self, key)
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        if _index.has_index(key):
            _index.put(self, key, value)
        else:
            super().__setitem__(key, value)

    def __matmul__(self, other):
        if isinstance(other, _MixedArray):
            return NotImplemented
        return _mark(super().__matmul__(other))

    def __rmatmul__(self, other):
        return _mark(super().__rmatmul__(other))

    def __neg__(self):
        return _as_matrix(super().__neg__(), self)

    @property
    def T(self) -> Quantity:
        return _as_matrix(mark_temperature(type(self)(self._magnitude.T, self._units), display_units(self)), self)

    def to(self, other: str | pint.Unit | pint.util.UnitsContainer | None = None, *contexts: Any,
           **ctx_kwargs: Any) -> Quantity:
        return _as_matrix(super().to(other, *contexts, **ctx_kwargs), self)

    def __str__(self) -> str:
        formatter = getattr(self._REGISTRY, "formatter", None)
        if formatter is None or formatter.default_format != DEFAULT_FORMAT:
            return super().__str__()  # an older pint, or a format the registry was given: pint writes it
        # rounded as a calculation shows it, a five up: 318.15 to four figures is 318.2, not the 318.1 of the float
        return formatter.format_quantity(_digits.quantity_half_up(self, _TEXT_FIGURES))

    def _iadd_sub(self, other, op):
        if isinstance(other, (_Canceled, _MixedArray, _index.Indexed)):
            return NotImplemented
        if isinstance(other, pint.Quantity):
            a, other = _pair_for_sum(self, other)
            if a is not self:  # changes units: not in place
                return a._add_sub(other, op)
        try:
            return super()._iadd_sub(other, op)
        except pint.DimensionalityError as error:
            _note_sum(error, self, other)
            raise

    def _mul_div(self, other, magnitude_op, units_op=None, **kwargs):
        if isinstance(other, (_Canceled, _MixedArray, _index.Indexed)):
            return NotImplemented
        sign = _sign(units_op or magnitude_op)
        a = self
        if sign == 1:
            a, other = _cancel_fraction(a, other)
        a, other = _pair_for_product(a, other, sign)
        if a is not self:
            return _as_matrix(super(SubstanceQuantity, a)._mul_div(other, magnitude_op, units_op, **kwargs),
                              self, other)
        return _as_matrix(super()._mul_div(other, magnitude_op, units_op, **kwargs), self, other)

    def _imul_div(self, other, magnitude_op, units_op=None, **kwargs):
        if isinstance(other, (_Canceled, _MixedArray, _index.Indexed)):
            return NotImplemented
        sign = _sign(units_op or magnitude_op)
        a = self
        if sign == 1:
            a, other = _cancel_fraction(a, other)
        a, other = _pair_for_product(a, other, sign)
        if a is not self:  # changes units: not in place
            plain = {_operator.imul: _operator.mul, _operator.itruediv: _operator.truediv,
                     _operator.ifloordiv: _operator.floordiv}[magnitude_op]
            return super(SubstanceQuantity, a)._mul_div(other, plain, units_op, **kwargs)
        return super()._imul_div(other, magnitude_op, units_op, **kwargs)

    def compare(self, other: Quantity | float, op: Callable) -> bool | np.ndarray:
        # 1 kg < 2 kg_water as 1 kg + 2 kg_water adds, as == already does;
        # different substances don't compare (1 kg_water != 1 kg_CO2), and
        # a mixed amount compares as a plain one
        if isinstance(other, pint.Quantity):
            a, other = self, other
            if _has_mixed(a._units):
                a = _with_units(a, _unmixed(a._units))
            if _has_mixed(other._units):
                other = _with_units(other, _unmixed(other._units))
            a, other = _pair_for_sum(a, other, mix=False)
            if a is not self:
                return a.compare(other, op)
        return super().compare(other, op)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        name = getattr(ufunc, "__name__", "")
        if method == "__call__" and len(inputs) == 1 and not kwargs:
            symbolic = _of_a_variable(name, inputs[0])
            if symbolic is not None:
                return symbolic
        if method == "__call__" and name == "arctan2" and len(inputs) == 2 and not kwargs:
            symbolic = _angle_of_variables(*inputs)
            if symbolic is not None:
                return symbolic
        if method == "__call__" and len(inputs) == 2 and all(
                isinstance(q, pint.Quantity) for q in inputs):
            if name in ("add", "subtract"):
                inputs = _pair_for_sum(*inputs)
            elif name == "multiply":
                inputs = _pair_for_product(*_cancel_fraction(*inputs), 1)
            elif name in ("true_divide", "divide"):
                inputs = _pair_for_product(*inputs, -1)
        return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)


@_implements("linalg.inv", "function")
def _inverse(a):
    """``np.linalg.inv`` of a matrix with units, which pint leaves out"""
    from ._tensors._matrix import inv

    return inv(a)


def _part(quantity, name):
    """The part `name` of a quantity that is a complex number, an array of
    them or an expression of them, in its units: its ``real`` part, its
    ``imag`` part or its ``conjugate``"""
    import numpy as np

    from ._uncertainty import _symbolic

    magnitude = quantity._magnitude
    if not _symbolic.is_expression(magnitude):
        if name == "imag":
            return quantity.__class__(np.imag(magnitude), quantity._units)
        # of the same kind, so shown the same way: a temperature in °C
        found = _uncertainty.shifted(quantity, None)
        found._magnitude = magnitude.real if name == "real" else np.conjugate(magnitude)
        return _uncertainty.attach(found, _uncertainty.spread_of(quantity))
    of_expression = {"real": _complex.real_part, "imag": _complex.imaginary_part, "conjugate": _complex.conjugate}[name]
    if getattr(magnitude, "ndim", 0):
        items = np.empty(magnitude.shape, dtype=object)
        for index in np.ndindex(*magnitude.shape):
            items[index] = of_expression(magnitude[index])
        return _as_matrix(quantity.__class__(items, quantity._units), quantity)
    found = of_expression(magnitude)
    found = quantity.__class__(_complex.number(found) if found.is_number else found, quantity._units)
    changes = _symbolic.changes_of(quantity)
    if changes:
        with _symbolic.guarded("a part of a complex number"):
            _symbolic.attach(found, _symbolic.each(changes, of_expression))
    return found


@_implements("real", "function")
def _real(val):
    """``np.real`` of a quantity, which pint leaves out"""
    return val.real


@_implements("imag", "function")
def _imag(val):
    """``np.imag`` of a quantity, which pint leaves out"""
    return val.imag


@_implements("angle", "function")
def _angle(z, deg=False):
    """``np.angle`` of a quantity, which pint leaves out: a quantity in
    radians, or in degrees"""
    import numpy as np

    from ._uncertainty import _symbolic

    magnitude = z._magnitude
    angle = _complex.argument(magnitude) if _symbolic.is_expression(magnitude) else np.angle(magnitude)
    found = z.__class__(angle, "radian")
    return found.to("degree") if deg else found


def _as_matrix(result, *operands):
    """`result`, marked as a vector or a matrix (:mod:`kilojoule._tensors._matrix`)
    if one of the `operands` it was calculated from is"""
    if any(_is_marked(operand) for operand in operands):
        _mark(result)
    return result


# ---------------------------------------------------------------------------
# Angles. A radian is a length over a length, and pint keeps it in a product:
# omega*r in m·rad/s, a torque times an angular speed in N·m·rad/s. kiloJoule
# drops it there, so the first is in m/s and the second converts to W with
# nothing left over. An angle on its own or with time alone keeps its unit
# (rad, rad/s, rad/s², rpm), and so does a value whose units were typed
# (``Quantity(500, "N*m/rad")``) or asked for (``.to("N*m/rad")``): the rule
# is for the result of a product, a quotient or a power. An angle in another
# unit is converted to radians before it is dropped: 30° × 2 m is 1.047 m.
#
# Hz is a count of cycles per second wherever it's converted to or from the
# rate of an angle: 1 Hz is 2π rad/s and 60 rpm. To or from 1/s it's 1 to 1.
# ---------------------------------------------------------------------------
_RADIAN = "radian"
_TURN = "turn"
_MISSING = object()
#: off while text with units is read, and inside an operation whose result
#: the rule is about to be applied to
_angle_rule = _ContextVar("kilojoule_angle_rule", default=True)
_ANGLE_ROOTS = {}  # unit name -> (radians in one, the units left beside the radian), or None
_TIME_ONLY = {}  # unit name -> whether it measures time alone, or nothing
_HERTZ = {}  # unit name -> how many hertz it is (kilohertz: 1000), or None


def _angle_root(name):
    """What a unit of angle is in radians: its size, and the units left
    beside the radian (none for a degree, 1/s for rpm). ``None`` for any
    other unit, a steradian among them"""
    found = _ANGLE_ROOTS.get(name, _MISSING)
    if found is not _MISSING:
        return found
    if _REG is None:
        return None
    try:
        factor, root = _REG.get_root_units(name)
    except Exception:  # not a unit's name
        found = None
    else:
        root = root._units
        rest = root.remove([_RADIAN]) if _RADIAN in root else None
        if rest is None or root[_RADIAN] != 1 or any(key != "second" for key in rest):
            found = None
        else:
            found = (float(factor), rest)
    _ANGLE_ROOTS[name] = found
    return found


def _time_only(name):
    """Whether a unit measures time alone (s, min, 1/s), or nothing (%)"""
    found = _TIME_ONLY.get(name)
    if found is None:
        try:
            found = set(_REG.get_dimensionality(name)) <= {"[time]"}
        except Exception:
            found = False
        _TIME_ONLY[name] = found
    return found


def _without_angles(result):
    """`result`, a product, a quotient or a power, without its units of
    angle where they multiply another unit: ``omega*r`` in m/s, and ``2 π/ω``
    in s. An angle alone or with time (rad, rad/s, rpm) is returned as it is"""
    units = getattr(result, "_units", None)
    if not units or not isinstance(result, pint.Quantity):
        return result
    angles = [(name, exponent, root) for name, exponent in units.items()
              if (root := _angle_root(name)) is not None]
    if not angles:
        return result
    held = {name for name, _, _ in angles}
    alone = all(_time_only(name) for name in units if name not in held)
    if alone and sum(exponent for _, exponent, _ in angles) > 0:
        return result
    target = units
    for name, exponent, (_, rest) in angles:
        target = target.remove([name])
        for key, n in rest.items():
            target = target.add(key, n*exponent)
    if held == {_RADIAN}:  # the same size
        return _with_units(result, target)
    token = _angle_rule.set(False)
    try:
        return result.to(target)
    finally:
        _angle_rule.reset(token)


def _dropping_angles(method):
    """`method`, which multiplies, divides or raises to a power, with the
    rule for angles applied to what it returns. The same operations inside
    it (a Monte Carlo trial's) are left alone, so the result and its
    uncertainty are converted once, together"""

    @_functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        if not _angle_rule.get():
            return method(self, *args, **kwargs)
        token = _angle_rule.set(False)
        try:
            result = method(self, *args, **kwargs)
        finally:
            _angle_rule.reset(token)
        return _without_angles(result)

    return wrapped


#: numpy's functions that multiply or divide units, which the rule for
#: angles applies to
_PRODUCTS = frozenset({
    "multiply", "divide", "true_divide", "floor_divide", "power", "float_power", "square", "sqrt", "cbrt",
    "reciprocal", "matmul", "dot", "vdot", "cross", "inner", "outer", "tensordot", "einsum", "kron", "prod",
    "nanprod", "cumprod", "trapz", "trapezoid", "gradient", "det", "inv", "solve",
})


def _hertz(name):
    """How many hertz a unit is (1000 for kHz), or ``None`` for a unit
    that isn't hertz with a prefix"""
    found = _HERTZ.get(name, _MISSING)
    if found is _MISSING:
        found = None
        if name.endswith("hertz"):
            try:
                found = float(_REG.get_root_units(name)[0])
            except Exception:
                found = None
        _HERTZ[name] = found
    return found


def _cycles(value, src, dst):
    """`value`, `src` and `dst` with hertz written as turns per second,
    when the conversion is between a frequency in hertz and the rate of an
    angle (rad/s, rpm): 1 Hz is then 2π rad/s. Unchanged for any other
    conversion, so 1 Hz is still 1/s"""
    hertz = [(side, name, exponent, size) for side, units in ((1, src), (-1, dst))
             for name, exponent in units.items() if (size := _hertz(name)) is not None]
    if not hertz:
        return value, src, dst
    count = sum(side*exponent for side, _, exponent, _ in hertz)
    angle = sum(side*exponent for side, units in ((-1, src), (1, dst))
                for name, exponent in units.items() if _angle_root(name) is not None)
    if not count or count != angle:
        return value, src, dst
    for side, name, exponent, size in hertz:
        value = value*size**(side*exponent)
        units = (src if side == 1 else dst).remove([name]).add(_TURN, exponent).add("second", -exponent)
        if side == 1:
            src = units
        else:
            dst = units
    return value, src, dst


class UncertainQuantity(_Uncertain, SubstanceQuantity):
    """A value with its units, and with an uncertainty unless it's exact

    ``qty`` is the same class under a shorter name. It is Pint's
    ``Quantity``, with four additions: a temperature typed in °C or °F
    calculates as a temperature should, a mass or an amount can carry its
    substance (``kg_water``), an array of values is shown as a list, and a
    value carries its uncertainty. What else it has is Pint's:
    ``.to("kW")`` converts, ``.magnitude`` is the number alone and
    ``.units`` the units alone.

    ``Quantity(2.5, "m")`` is 2.5 m ± 0.06 m: a number typed with a decimal
    point is known to its last digit, rounded, so ``2.50`` is ±0.006 and
    ``300.`` is ±0.6. A number typed without one (``300``, ``1e-3``) is
    exact, and so is a name or an expression (``Quantity(L_0, "m")``,
    ``Quantity(1/3, "")``), which has no digits to read. To say otherwise::

        Quantity(2.5, "m", uncertainty=0.02)    # in the value's units
        Quantity(2.5, "m", uncertainty="2 %")   # of the value
        Quantity(25.0, "degC", uncertainty=Quantity(0.5, "K"))
        Quantity(2.5, "m", uncertainty=(+0.02, -0.01))   # farther one way
        Quantity("2.5 ± 0.02 m")
        Quantity(2.5, "m", standard_uncertainty=0.01)    # one standard deviation
        Quantity("2.50(1) m")                   # the same
        Quantity(2.5, "m", exact=True)

    An uncertainty is a ±, the interval that holds 95 % of where the value
    could be. A standard uncertainty is converted to it.

    The value is the plain number it always was, and every calculation
    gives the same result with or without the uncertainty, which is
    carried beside it: ``x.uncertainty``, ``x.relative_uncertainty``, ``x.standard_uncertainty``,
    ``x.is_exact``, ``x.exact()``, ``x.plus_minus(u)`` and
    ``x.uncertainty_budget()``. Arithmetic, conversions, numpy's functions,
    property lookups and the formula library all carry it, and it knows
    what two values have in common: ``x - x`` is exactly zero.

    :param value: the number, a list or an array of them, or text with the
        units, ``"2.5 m"``
    :param units: the units
    :param uncertainty: the uncertainty: a number in the value's units, a
        quantity, or text (``"2 %"``, ``"1 mm"``); for an array, one for
        all its elements or one for each, each element's its own. One that
        isn't even is a tuple of its two sides, the lower with a minus
        sign, ``(+0.02, -0.01)`` or ``("+2 %", "-1 %")``: the value is
        then as likely to be above as below, and Monte Carlo follows it
        (``uncertainty.monte_carlo``). Without that it's taken as an even
        one, half of the two sides together.
    :param standard_uncertainty: in place of `uncertainty`, the standard
        uncertainty, one standard deviation, in any of the same forms. The
        ± is 1.96 times it (the ``uncertainty.level`` setting)
    :param exact: ``True`` for a value with no uncertainty
    :raises TypeError: for `exact` with an `uncertainty` that isn't zero,
        or for both kinds of uncertainty
    :raises ValueError: for a negative `uncertainty`, or a side of zero
    """

    @property
    def real(self) -> Quantity:
        """The real part of a complex number, or of an expression of one:
        the velocity potential of a complex potential"""
        return _part(self, "real")

    @property
    def imag(self) -> Quantity:
        """The imaginary part of a complex number, or of an expression of
        one: the stream function of a complex potential"""
        return _part(self, "imag")

    def conjugate(self) -> Quantity:
        """The complex conjugate"""
        return _part(self, "conjugate")

    @classmethod
    def _difference_units(cls, units):
        # the uncertainty of a temperature in °C is in Δ°C
        return _OFFSET_DIFFERENCE.get(units, units)

    # the rule for angles, on every operation that multiplies units

    @_dropping_angles
    def _mul_div(self, other, magnitude_op, units_op=None, **kwargs):
        return super()._mul_div(other, magnitude_op, units_op, **kwargs)

    @_dropping_angles
    def _imul_div(self, other, magnitude_op, units_op=None, **kwargs):
        return super()._imul_div(other, magnitude_op, units_op, **kwargs)

    @_dropping_angles
    def __rtruediv__(self, other):
        return super().__rtruediv__(other)

    @_dropping_angles
    def __pow__(self, other):
        return super().__pow__(other)

    @_dropping_angles
    def __ipow__(self, other):
        return super().__ipow__(other)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        result = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if getattr(ufunc, "__name__", "") in _PRODUCTS and _angle_rule.get():
            return _without_angles(result)
        return result

    def __array_function__(self, func, types, args, kwargs):
        result = super().__array_function__(func, types, args, kwargs)
        if getattr(func, "__name__", "") in _PRODUCTS and _angle_rule.get():
            return _without_angles(result)
        return result


class _Registry(UnitRegistry):
    """pint's registry, with :class:`UncertainQuantity` as its Quantity,
    defining substance units on first use"""

    Quantity = UncertainQuantity

    def parse_expression(self, input_string, case_sensitive=None, **values):
        # units as they were typed stay as typed: "500 N*m/rad"
        token = _angle_rule.set(False)
        try:
            return super().parse_expression(input_string, case_sensitive, **values)
        finally:
            _angle_rule.reset(token)

    def parse_unit_name(self, unit_name, case_sensitive=None):
        found = super().parse_unit_name(unit_name, case_sensitive)
        if found or _REG is None or _DEFINING or "_" not in unit_name:
            return found
        if _define_from_text(self, unit_name, case_sensitive):
            return super().parse_unit_name(unit_name, case_sensitive)
        return found

    def _convert(self, value, src, dst, inplace=False, **ctx_kwargs):
        if _REG is not None and src != dst:
            value, src, dst = _cycles(value, src, dst)
        if _REG is not None and src != dst and (_info(src).substance or _info(dst).substance
                                                or _has_mixed(src) or _has_mixed(dst)):
            original = src, dst
            value, src, dst = _resolve(self, value, src, dst)
            if (src, dst) != original:
                try:
                    return super()._convert(value, src, dst, inplace, **ctx_kwargs)
                except pint.DimensionalityError:
                    raise pint.DimensionalityError(
                        *original, self._get_dimensionality(original[0]),
                        self._get_dimensionality(original[1])) from None
        return super()._convert(value, src, dst, inplace, **ctx_kwargs)


try:
    # pint caches its parsed unit definitions on disk, which cuts building
    # the registry from ~0.2 s to ~0.03 s after the first run
    ureg = _Registry(cache_folder=":auto:")
except Exception:  # e.g. no writable cache folder
    ureg = _Registry()
#: the significant figures of a quantity as text
_TEXT_FIGURES = 5
DEFAULT_FORMAT = f".{_TEXT_FIGURES}g~P"  # explicit 'g' so integer magnitudes format too
if hasattr(ureg, "formatter"):  # pint >= 0.24
    ureg.formatter.default_format = DEFAULT_FORMAT
else:  # older pint
    ureg.default_format = DEFAULT_FORMAT
ureg.default_LaTeX_format = r"~L"
Quantity = ureg.Quantity
Quantity.__doc__ = UncertainQuantity.__doc__  # pint makes the registry's own class of it, without its text
#: A short name for Quantity: ``qty(300, "K")``, or one string,
#: ``qty("300 K")``
qty = Quantity
Measurement = ureg.Measurement

# the liter is written L: a lower-case l reads as the digit one. Either is still read.
ureg.define("liter = decimeter ** 3 = L = l = ℓ = litre")
ureg.define("pound_mole = 453.59237*mol = lbmol")
ureg.define("@alias pound = lbm")
# dry air, humid air and water have more spellings than the units made on
# first use for other substances, so they're defined here
ureg.define("gram_dry_air = [mass_dry_air] = g_a = g_dry_air = ga ")
ureg.define(
    "pound_dry_air = 453.59237 * gram_dry_air = lb_dry_air = lba = lb_a = lbm_a = lbma = lb_dry_air = lbm_dry_air"
)
ureg.define("gram_humid_air = [mass_humid_air] = g_ha = gha = g_humid_air")
ureg.define(
    "pound_humid_air = 453.59237 * gram_humid_air = lb_humid_air = lbha = lbmha = lbm_humid_air"
)
ureg.define("gram_water = [mass_water] = g_water = gw = g_w")
ureg.define(
    "pound_water = 453.59237 * gram_water = lb_water = lb_w = lbw = lbmw = lbm_w = lbm_water"
)
ureg.define(
    "mole_dry_air = [substance_dry_air] = mol_dry_air = mol_a = mola = mol_da = molda"
)
ureg.define(
    "pound_mole_dry_air = 453.59237 * mol_dry_air = lbmol_dry_air = lbmol_a = lbmola = lbmol_da = lbmolda"
)
ureg.define(
    "mole_humid_air = [substance_humid_air] = mol_humid_air = mol_ha = molha = mol_ha = molha"
)
ureg.define(
    "pound_mole_humid_air = 453.59237 * mol_humid_air = lbmol_humid_air = lbmol_ha = lbmolha = lbmol_ha = lbmolha"
)
ureg.define("mole_water = [substance_water] = mol_water = mol_w = molw")
ureg.define("pound_mole_water = 453.59237 * mol_water = lbmol_water = lbmol_w = lbmolw")
# a sum of different substances' amounts (_MIXED), shown as plain kg, kmol
ureg.define("gram_mixed = [mass_mixed] = g_mixed")
ureg.define("pound_mixed = 453.59237 * gram_mixed = lb_mixed = lbm_mixed")
ureg.define("mole_mixed = [substance_mixed] = mol_mixed")
ureg.define("pound_mole_mixed = 453.59237 * mole_mixed = lbmol_mixed")
# cubic feet per minute
ureg.define("cubic_feet_per_minute = ft^3/min = cfm = CFM")

# Currency
ureg.define("USD = [currency]")

_REG = ureg


# -- defining substance units


def _lookup(text, unit_name):
    """The substance a unit's suffix names; an unknown one is an
    UndefinedUnitError with the closest names"""
    from . import substances

    try:
        return substances.get(_SUFFIX_ALIASES.get(text, text))
    except substances.UnknownSubstanceError as unknown:
        error = pint.UndefinedUnitError(unit_name)
        error.add_note(f"{unknown}. A unit for one substance is a mass or mole unit, an "
                       "underscore and the substance: kg_water, kmol_CO2, lbm_R134a.")
        raise error from None


def _define_from_text(reg, text, case_sensitive):
    """Define the substance unit `text` (``kg_CO2``), if it is one:
    the suffix starts after the longest plain mass or mole unit"""
    global _DEFINING
    plain_parse = super(_Registry, reg).parse_unit_name
    for i in reversed([i for i, c in enumerate(text) if c == "_"]):
        base_text, suffix = text[:i], text[i + 1:]
        if not suffix or not base_text:
            continue
        found = plain_parse(base_text, case_sensitive)
        if len(found) != 1 or found[0][1] not in _BASES:
            continue
        prefix, unit_name, _ = found[0]
        sub = _lookup(suffix, text)
        _DEFINING = True
        try:
            slug = _define_substance(reg, sub)
            if not plain_parse(text, case_sensitive):
                rest = _without_prefix(reg, base_text, prefix, case_sensitive)
                reg.define(f"@alias {unit_name}_{slug} = {rest}_{suffix}")
        finally:
            _DEFINING = False
        return True
    return False


def _without_prefix(reg, text, prefix, case_sensitive):
    """`text` (``kg``) without its prefix (``g``)"""
    if not prefix:
        return text
    definition = reg._prefixes[prefix]
    for written in (definition.name, definition.symbol, *definition.aliases):
        if written and text.startswith(written):
            rest = text[len(written):]
            found = super(_Registry, reg).parse_unit_name(rest, case_sensitive)
            if found and found[0][0] == "":
                return rest
    return text


def _new_slug(sub):
    slug = _re.sub(r"[^0-9A-Za-z]+", "_", sub.name).strip("_") or _re.sub(r"\W", "", sub.id)
    if slug in _IDS or slug == _MIXED or slug.endswith(f"_{_MIXED}"):
        slug = f"{slug}_{_re.sub(r'[^0-9A-Za-z]', '', sub.id)[:8]}"
    return slug


def _plain_suffix(sub, slug):
    """The suffix plain text shows for a substance: kg_CO2, kg_R134a"""
    from . import substances

    if _REFRIGERANT.match(sub.name) and sub.name.isidentifier():
        return sub.name
    formula = sub.formula
    if sub.kind == "pure" and formula and formula.isidentifier():
        try:
            if substances.get(formula, warn=False) == sub:
                return formula
        except substances.UnknownSubstanceError:
            pass
    return slug


def _define_substance(reg, sub):
    """Define the units of a registry substance, once; returns the name
    its units use"""
    slug = _SLUGS.get(sub.id)
    if slug is not None:
        return slug
    slug = _new_slug(sub)
    plain = _plain_suffix(sub, slug)
    if any(f"{unit}_{plain}" in reg._units for unit in ("g", "lb", "mol", "lbmol")):
        plain = slug
    aliases = lambda unit: f"{unit}_{plain}" + (f" = {unit}_{slug}" if plain != slug else "")
    reg.define(f"gram_{slug} = [mass_{slug}] = {aliases('g')}")
    reg.define(f"pound_{slug} = 453.59237 * gram_{slug} = {aliases('lb')}")
    reg.define(f"mole_{slug} = [substance_{slug}] = {aliases('mol')}")
    reg.define(f"pound_mole_{slug} = 453.59237 * mole_{slug} = {aliases('lbmol')}")
    _SLUGS[sub.id] = slug
    _IDS[slug] = sub.id
    return slug


# -- the public functions


def substance(slug: str) -> Mixture | Substance:
    """The registry substance of a name used in units (``"water"``,
    ``"dry_air"``, ``"carbon_dioxide"``)"""
    from . import substances

    return substances.get(_IDS[slug])


def substance_slug(substance_: Mixture | Substance) -> str:
    """The name `substance_`'s units use, defining them if needed:
    ``"water"`` for ``"H2O"``

    :param substance_: a :class:`~kilojoule.substances.Substance`, or a
        name, formula or identifier
    """
    from . import substances

    sub = substances.get(substance_, stacklevel=2)
    if sub.id in _SLUGS:
        return _SLUGS[sub.id]
    global _DEFINING
    _DEFINING = True
    try:
        return _define_substance(ureg, sub)
    finally:
        _DEFINING = False


def with_substance(quantity: Quantity | str, substance_: Mixture | Substance) -> Quantity | str:
    """`quantity` with its plain mass and mole units made `substance_`'s:
    kJ/kg -> kJ/kg_water. Units of another substance are left as they
    are. Anything without units is returned as it is.

    :param substance_: a :class:`~kilojoule.substances.Substance`, or a
        name, formula or identifier
    """
    units = getattr(quantity, "_units", None)
    if units is None or not _info(units).generic:
        return quantity
    new = _take_on(units, substance_slug(substance_))
    return quantity if new is units else _with_units(quantity, new)


def without_substance(quantity: Quantity) -> Quantity:
    """`quantity` in plain mass and mole units: kJ/kg_water -> kJ/kg (the
    same as ``.to()`` with the plain units)"""
    units = getattr(quantity, "_units", None)
    if units is None or not (_info(units).substance or _has_mixed(units)):
        return quantity
    new = _with_units(quantity, _drop(units))
    new.__dict__.pop(LOOKUP_ATTRIBUTE, None)  # no longer the lookup's value
    return new


LOOKUP_ATTRIBUTE = "lookup_substance"
"""The attribute a property object sets on the values it gives: its
registry substance. A ``states`` table takes the state's substance from
it, as it does for ``fix()``. Arithmetic and ``.to()`` give new values
without it."""


def tag_lookup(quantity: Quantity | str, substance_: Mixture | Substance) -> Quantity | str:
    """`quantity`, marked as a property lookup of `substance_` (see
    :data:`LOOKUP_ATTRIBUTE`); anything that can't hold the mark is
    returned as it is"""
    if substance_ is not None and isinstance(quantity, pint.Quantity):
        setattr(quantity, LOOKUP_ATTRIBUTE, substance_)
    return quantity


def lookup_substance(quantity: Quantity) -> Substance | None:
    """The registry substance of the property object that gave
    `quantity`, or None for a value that isn't a lookup's"""
    return getattr(quantity, LOOKUP_ATTRIBUTE, None)


def to_keeping_substance(quantity: Quantity, units: str | pint.Unit) -> Quantity:
    """`quantity` converted to `units`, whose plain mass and mole units
    take on the substances `quantity` has: kJ/kg_water to ``"kJ/kg"``
    gives kJ/kg_water, Btu/lb_water to ``"kJ/kg"`` gives kJ/kg_water.
    This is how a table column holds each state's value in the column's
    units without dropping the state's substance. A
    `quantity` without substance units, or `units` that already name a
    substance, is converted with ``.to(units)``.

    :param quantity: a Quantity
    :param units: anything ``.to()`` accepts
    """
    src = quantity._units
    if _info(src).substance:
        target = Quantity(1, units)._units
        if _info(target).generic and not _info(target).substance:
            relabeled = _for_sum(target, _REG._get_dimensionality(src))
            if relabeled is not None:
                return quantity.to(relabeled)
    return quantity.to(units)


def substances_of(quantity: Quantity) -> frozenset[Substance]:
    """The substances `quantity`'s units are for, as registry substances"""
    units = getattr(quantity, "_units", None)
    if units is None:
        return frozenset()
    return frozenset(substance(slug) for slug in _substances_in(units))


def is_generic(quantity: Quantity) -> bool:
    """Whether `quantity` has a plain mass or mole unit (kg, kmol) that
    could take on a substance"""
    units = getattr(quantity, "_units", None)
    return units is not None and any(ok for *_, ok in _info(units).generic)


def check_substance(quantity: Quantity | float, substance_: Mixture | Substance, what: str = "the value") -> None:
    """Raise ``DimensionalityError`` if `quantity` has units of a
    substance other than `substance_`; for a property object's inputs"""
    units = getattr(quantity, "_units", None)
    if units is None:
        return
    found = _substances_in(units)
    if not found:
        return
    slug = substance_slug(substance_)
    others = found - {slug}
    if others:
        expected = _take_on(_drop(units), slug)
        error = pint.DimensionalityError(units, expected, _REG._get_dimensionality(units),
                                         _REG._get_dimensionality(expected))
        error.add_note(
            f"{what} is in {_describe(units)}, for "
            f"{', '.join(sorted(_display_name(s) for s in others))}, not {_display_name(slug)}. "
            ".to() with plain units (kg, kmol) drops the substance if that is what you meant.")
        raise error


#: the inputs of a state a property object checks for another substance's units
STATE_INPUTS = frozenset({"T", "p", "v", "d", "rho", "u", "h", "s", "x", "v_molar", "d_molar",
                          "rho_molar", "u_molar", "h_molar", "s_molar"})


class SubstanceUnits:
    """For a property object with a registry ``substance`` (None for one
    without): results in the substance's units (kJ/kg_water), inputs
    checked for another substance's, and the substance's
    :attr:`abbreviation`"""

    substance = None

    @property
    def abbreviation(self) -> str:
        """The subscript the substance's units show (kg_w for ``"w"``),
        for every object of the substance; None without a registry
        substance"""
        return None if self.substance is None else abbreviation(self.substance)

    @abbreviation.setter
    def abbreviation(self, text: str) -> None:
        if self.substance is None:
            raise ValueError(f"{self} has no substance in kiloJoule's registry, so its values "
                             "are in plain units, without an abbreviation")
        set_abbreviation(self.substance, text)

    def _in_substance_units(self, quantity):
        """`quantity` with its plain mass and mole units made the
        substance's, marked as a lookup of the substance (see
        :func:`tag_lookup`)"""
        if self.substance is None:
            return quantity
        return tag_lookup(with_substance(quantity, self.substance), self.substance)

    def _check_inputs(self, kwargs):
        """Raise ``DimensionalityError`` for a state input in another
        substance's units"""
        if self.substance is None:
            return
        for key, value in kwargs.items():
            if key in STATE_INPUTS:
                check_substance(value, self.substance, what=key)


# -- display


def _display_name(slug):
    """A substance's name for messages, without loading the registry for
    water, dry air and humid air"""
    if slug in _LEGACY_ABBREVIATIONS:
        return slug.replace("_", " ")
    try:
        return substance(slug).name
    except Exception:
        return slug


@_lru_cache(maxsize=None)
def _setting_id(key):
    from . import substances

    try:
        return substances.get(key, warn=False).id
    except substances.UnknownSubstanceError:
        return None


def _default_abbreviation(slug):
    if slug in _LEGACY_ABBREVIATIONS:
        return _LEGACY_ABBREVIATIONS[slug]
    sub = substance(slug)
    if sub.abbreviation:
        return sub.abbreviation
    if _REFRIGERANT.match(sub.name):
        return sub.name
    if sub.kind == "pure" and sub.formula:
        return sub.formula
    return sub.name


def _abbreviation_of_slug(slug):
    if _ABBREVIATION_SETTINGS:
        id_ = _IDS.get(slug)
        for key, text in _ABBREVIATION_SETTINGS.items():
            if _setting_id(key) == id_:
                return text
    return _default_abbreviation(slug)


def abbreviation(substance_: str | Substance) -> str:
    """The abbreviation substance units show for `substance_`, as a
    subscript: ``"w"`` for water (kg_w), ``"CO2"`` for carbon dioxide

    By default: the registry's short name (w, a, ha), a refrigerant's
    number (R134a), or the formula; :func:`set_abbreviation`,
    ``Properties(..., abbreviation=...)`` and the ``[abbreviations]``
    section of the user's ``kilojoule.toml`` change it.
    """
    return _abbreviation_of_slug(substance_slug(substance_))


def set_abbreviation(substance_: str | Substance, text: str | None) -> None:
    """Show `substance_`'s units with `text` as the subscript, everywhere,
    for the session (``params["abbreviations"]``); a change from an
    abbreviation set before warns that it applies everywhere

    :param text: the subscript, e.g. ``"w"``; None goes back to the default
    """
    from . import substances

    sub = substances.get(substance_, stacklevel=2)
    slug = substance_slug(sub)
    before = [key for key in _ABBREVIATION_SETTINGS if _setting_id(key) == sub.id]
    previous = _ABBREVIATION_SETTINGS.get(before[0]) if before else None
    for key in before:
        del _ABBREVIATION_SETTINGS[key]
    if text is None:
        return
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"an abbreviation is text, not {text!r}")
    _ABBREVIATION_SETTINGS[sub.name] = text
    if previous is not None and previous != text:
        _warnings.warn(
            f"{sub.name}'s units now show {text!r}, not {previous!r}, everywhere: an "
            "abbreviation belongs to the substance, not to one property object",
            UserWarning, stacklevel=3)


def _abbreviation_latex(text):
    """An abbreviation as LaTeX in a subscript: a formula's digits as
    subscripts (``\\mathrm{CO}_{2}``), anything else upright"""
    from .substances import parse_formula

    if any(c.isdigit() for c in text) and parse_formula(text) is not None:
        return "".join(f"_{{{part}}}" if part.isdigit() else f"\\mathrm{{{part}}}"
                       for part in _re.findall(r"\d+(?:\.\d+)?|[^\d]+", text))
    return f"\\mathrm{{{text.replace('_', chr(92) + '_')}}}"


_PLAIN_DIMENSIONS = ({"[mass]": 1}, {"[substance]": 1})


@_lru_cache(maxsize=None)
def _split(symbol):
    """(plain unit, slug) of a substance unit as written, or None"""
    if "_" not in symbol:
        return None
    try:
        dims = ureg.get_dimensionality(symbol)
    except Exception:
        return None
    slugs = _exponents(dims)
    if len(slugs) != 1 or len(dims) != 1:
        return None
    (slug,) = slugs
    # the longest prefix that is a plain mass or mole unit: pound_mole_dry_air
    # splits after pound_mole, not after pound
    for i in reversed([i for i, c in enumerate(symbol) if c == "_"]):
        base = symbol[:i]
        try:
            base_dims = dict(ureg.get_dimensionality(base))
        except Exception:
            continue
        if base_dims in _PLAIN_DIMENSIONS:
            return base, slug
    return None


def split_substance_unit(symbol: str) -> tuple[str, str] | None:
    """Split a substance-specific unit into its mass or mole unit and the
    abbreviation shown for the substance

    A unit counts as substance-specific when its pint dimension is one of
    kilojoule's own, such as ``[mass_water]``, so ordinary units with an
    underscore in their name (``degree_Celsius``) are never split.

    :param symbol: one unit, as pint writes it, e.g. ``"kg_water"``,
        ``"lbmol_dry_air"``, ``"kilogram_water"``
    :returns: ``("kg", "w")``, or ``None`` if `symbol` isn't
        substance-specific
    """
    split = _split(symbol)
    if split is None:
        return None
    return split[0], _abbreviation_of_slug(split[1])


_LATEX_UNIT_RE = _re.compile(r"\\mathrm\{((?:[^{}\\]|\\_)+)\}")


def substance_subscripts_latex(latex: str) -> str:
    r"""Rewrite each ``\mathrm{kg\_water}`` in pint's LaTeX for a unit as
    ``\mathrm{kg}_{\mathrm{w}}``; anything else is left as it is"""

    def _replace(m):
        split = split_substance_unit(m.group(1).replace("\\_", "_"))
        if split is None:
            return m.group(0)
        base = split[0].replace("_", "\\_")
        return f"\\mathrm{{{base}}}_{{{_abbreviation_latex(split[1])}}}"

    return _LATEX_UNIT_RE.sub(_replace, latex)


_TEXT_UNIT_RE = _re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def substance_subscripts_text(text: str) -> str:
    r"""Write each substance-specific unit in plain unit text with a math
    subscript, ``"kJ/kg_water"`` -> ``"kJ/kg$_\mathrm{w}$"``, for text that
    MathJax, matplotlib, or the PDF export typesets (table headers, axis
    labels). Unicode has no subscript for most letters, w included."""

    def _replace(m):
        split = split_substance_unit(m.group(0))
        if split is None:
            return m.group(0)
        latex = _abbreviation_latex(split[1])
        subscript = latex if latex.count("\\mathrm") == 1 and "_" not in latex.replace("\\_", "") \
            else f"{{{latex}}}"
        return f"{split[0]}$_{subscript}$"

    return _TEXT_UNIT_RE.sub(_replace, text)


_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⋅⁻", "0123456789.-")
#: a unit's exponent written with five decimals or more, in each of the formats: LaTeX and HTML, pint's short
#: form, and Python
_LONG_EXPONENT = _re.compile(r"(?:(?<=\^\{)|(?<=sup>))-?\d+\.\d{5,}|⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+⋅[⁰¹²³⁴⁵⁶⁷⁸⁹]{5,}|(?<=\*\*)( ?)-?\d+\.\d{5,}")


def exponent_text(exponent: float | str) -> str:
    """A unit's exponent as text: ``2``, ``0.5``, also for
    ``0.49999999999999994``, and ``1/3`` for ``0.333333``, which no short
    decimal is equal to

    :param exponent: the exponent, or the text of it with six digits
    """
    value = float(exponent)
    if _math.isclose(value, round(value, 4), rel_tol=1e-9):
        return f"{round(value, 4):g}"
    fraction = _Fraction(value).limit_denominator(12)
    return str(fraction) if _math.isclose(fraction, value, rel_tol=5e-6) else str(exponent)


def _exponents_as_fractions(text):
    """A unit's `text` with an exponent such as 0.333333 as 1/3"""

    def short(found):
        digits = found.group()
        plain = digits.translate(_SUPERSCRIPTS).strip()
        fraction = exponent_text(plain)
        if fraction == plain:
            return digits
        if digits[0] in "⁻⁰¹²³⁴⁵⁶⁷⁸⁹":
            return f"^({fraction})"
        return fraction if found.group(1) is None else f"{found.group(1)}({fraction})"

    return _LONG_EXPONENT.sub(short, text)


def units_text(units: str | pint.Unit) -> str:
    """Units as text for a table header or axis label: pint's short form
    (``kJ/kg``) with substance subscripts (see
    :func:`substance_subscripts_text`)

    :param units: a pint ``Unit``, or anything ``Quantity(1, units)`` accepts
    """
    return substance_subscripts_text(f"{Quantity(1, units).units:~P}")


if hasattr(ureg, "formatter"):  # pint >= 0.24; older pint keeps kg_water
    from pint.delegates.formatter.latex import LatexFormatter as _LatexFormatter

    class _SubstanceLatexFormatter(_LatexFormatter):
        """pint's LaTeX formatter (``~L``), with substance subscripts"""

        def format_unit(self, unit, uspec="", sort_func=None, **babel_kwds):
            return substance_subscripts_latex(
                super().format_unit(unit, uspec, sort_func=sort_func, **babel_kwds)
            )

    ureg.formatter._formatters["L"] = _SubstanceLatexFormatter(ureg)

    from pint.delegates.formatter.plain import PrettyFormatter as _PrettyFormatter

    class _MeasurementPrettyFormatter(_PrettyFormatter):
        """pint's pretty formatter (``~P``, the default format), able to
        format a measurement (``x.plus_minus(u)``)

        pint passes a measurement's whole format spec to the uncertainties
        package, which rejects pint's ``~`` (abbreviated units), so
        ``str()`` of a measurement raised ``ValueError`` with the default
        ``.5g~P``. The units still get the ``~``.
        """

        def format_uncertainty(self, uncertainty, unc_spec="", sort_func=None, **babel_kwds):
            return super().format_uncertainty(
                uncertainty, unc_spec.replace("~", ""), sort_func=sort_func, **babel_kwds
            )

    ureg.formatter._formatters["P"] = _MeasurementPrettyFormatter(ureg)

    def _symbolic_magnitude(format_magnitude, latex):
        """`format_magnitude` that writes a sympy magnitude as sympy does

        An unknown (``Unknown("K")``, kilojoule.display) is a Quantity
        whose magnitude is a sympy expression, which a number format such
        as the default ``.5g`` can't take: ``str()`` of one raised
        ``TypeError``. sympy isn't imported for this; a magnitude can only
        be a sympy expression once something else has imported it.
        """

        def wrapped(self, magnitude, mspec="", *args, **kwargs):
            sympy = _sys.modules.get("sympy")
            if sympy is not None and isinstance(magnitude, sympy.Basic):
                return _complex.expression_latex(magnitude) if latex else str(magnitude)
            return format_magnitude(self, magnitude, mspec, *args, **kwargs)

        return wrapped

    def _without_mixed(format_unit):
        """`format_unit` that shows a mixed amount's unit as the plain one,
        kg_mixed as kg (see _MIXED), and a third as 1/3"""

        def wrapped(self, unit, *args, **kwargs):
            return _MIXED_TEXT.sub("", _exponents_as_fractions(format_unit(self, unit, *args, **kwargs)))

        return wrapped

    for _key, _formatter in list(ureg.formatter._formatters.items()):
        _cls = type(_formatter)
        ureg.formatter._formatters[_key] = type(_cls.__name__, (_cls,), {
            "format_magnitude": _symbolic_magnitude(_cls.format_magnitude, _key in ("L", "Lx")),
            "format_unit": _without_mixed(_cls.format_unit),
            "__doc__": _cls.__doc__,
        })(ureg)
