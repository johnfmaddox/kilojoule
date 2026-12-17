"""
units
~~~~~
The package-wide pint `UnitRegistry` (`ureg`), `Quantity`, and
`Measurement` classes, plus custom unit definitions needed for
humid-air properties (dry-air/humid-air/water mass and mole units)
and a few conveniences (`cfm`, `USD`).
"""

import operator as _operator

import pint
from pint import UnitRegistry
from pint.util import UnitsContainer as _UnitsContainer

# ---------------------------------------------------------------------------
# Temperatures (feature 10). Temperatures from tables and property objects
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


def display_units(quantity):
    """The unit an absolute temperature is shown in (``"degC"``,
    ``"degF"``), or ``None`` for anything else, including a temperature
    kiloJoule doesn't know is absolute (a value typed in K could be a
    difference)"""
    if _units_of(quantity) not in _ABSOLUTE:
        return None
    return quantity.__dict__.get("display_units")


def mark_temperature(quantity, display):
    """Mark `quantity`, if it is an absolute temperature (K or °R), as one
    shown in `display` (``"degC"``, ``"degF"``, or ``None`` for its own
    units); returns `quantity`"""
    if display is not None and _units_of(quantity) in _ABSOLUTE:
        quantity.display_units = display
    return quantity


def is_absolute_temperature(quantity) -> bool:
    """Whether `quantity` is in K or °R"""
    return _units_of(quantity) in _ABSOLUTE


def is_offset_temperature(quantity) -> bool:
    """Whether `quantity` is in °C or °F"""
    return _units_of(quantity) in _OFFSET


def is_temperature_difference(quantity) -> bool:
    """Whether `quantity` is in Δ°C or Δ°F"""
    return _units_of(quantity) in _DIFFERENCE


def known_temperature(quantity) -> bool:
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

_ADD_NOTE = (
    "Adding two temperatures has no meaning. If one of them is a temperature difference, "
    "write it in delta_degC (delta_degF), e.g. Quantity(20, 'delta_degC'), or calculate it as "
    "the difference of two temperatures."
)


def _as_difference(a, b, op):
    """The operand of ``a + b`` (``a - b``) that must be a temperature
    difference, if pint would call the operation ambiguous: a value in K
    (°R) added to a temperature in °C (°F) (``q*R`` in W·K/W is just K),
    unless kiloJoule knows it is a temperature (marked), or a calculated
    difference (``q/(mdot*c_p)``, in W·s·K/kJ) subtracted from one. A plain
    K subtracted from °C is left to pint, which reads it as an absolute
    temperature (80 °C − 303.15 K = 50 Δ°C)."""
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
        if adding and display_units(other) is None or other._units not in _ABSOLUTE:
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
        return self._cancel_differences(result)

    def __rtruediv__(self, other):
        try:
            return self._cancel_differences(super().__rtruediv__(other))
        except pint.OffsetUnitCalculusError as error:
            error.add_note(_OFFSET_NOTE)
            raise

    def __pow__(self, other):
        try:
            return super().__pow__(other)
        except pint.OffsetUnitCalculusError as error:
            error.add_note(_OFFSET_NOTE)
            raise


class _Registry(UnitRegistry):
    """pint's registry, with :class:`TemperatureQuantity` as its Quantity"""

    Quantity = TemperatureQuantity


try:
    # pint caches its parsed unit definitions on disk, which cuts building
    # the registry from ~0.2 s to ~0.03 s after the first run
    ureg = _Registry(cache_folder=":auto:")
except Exception:  # e.g. no writable cache folder
    ureg = _Registry()
DEFAULT_FORMAT = r".5g~P"  # explicit 'g' so integer magnitudes format too
if hasattr(ureg, "formatter"):  # pint >= 0.24
    ureg.formatter.default_format = DEFAULT_FORMAT
else:  # older pint
    ureg.default_format = DEFAULT_FORMAT
ureg.default_LaTeX_format = r"~L"
Quantity = ureg.Quantity
Measurement = ureg.Measurement

# define custom ureg for dealing with humid air
# lbmol
ureg.define("pound_mole = 453.59237*mol = lbmol")
# mass of dry air
ureg.define("gram_dry_air = [mass_dry_air] = g_a = g_dry_air = ga ")
ureg.define(
    "pound_dry_air = 453.59237 * gram_dry_air = lb_dry_air = lba = lb_a = lbm_a = lbma = lb_dry_air = lbm_dry_air"
)
# mass of humid air
ureg.define("gram_humid_air = [mass_humid_air] = g_ha = gha = g_humid_air")
ureg.define(
    "pound_humid_air = 453.59237 * gram_humid_air = lb_humid_air = lbha = lbmha = lbm_humid_air"
)
# mass of water
ureg.define("gram_water = [mass_water] = g_water = gw = g_w")
ureg.define(
    "pound_water = 453.59237 * gram_water = lb_water = lb_w = lbw = lbmw = lbm_w = lbm_water"
)
# molecules of dry air
ureg.define(
    "mole_dry_air = [substance_dry_air] = mol_dry_air = mol_a = mola = mol_da = molda"
)
ureg.define(
    "pound_mole_dry_air = 453.59237 * mol_dry_air = lbmol_dry_air = lbmol_a = lbmola = lbmol_da = lbmolda"
)
# molecules of humid air
ureg.define(
    "mole_humid_air = [substance_humid_air] = mol_humid_air = mol_ha = molha = mol_ha = molha"
)
ureg.define(
    "pound_mole_humid_air = 453.59237 * mol_humid_air = lbmol_humid_air = lbmol_ha = lbmolha = lbmol_ha = lbmolha"
)
# molecules of water
ureg.define("mole_water = [substance_water] = mol_water = mol_w = molw")
ureg.define("pound_mole_water = 453.59237 * mol_water = lbmol_water = lbmol_w = lbmolw")
# cubic feet per minute
ureg.define("cubic_feet_per_minute = ft^3/min = cfm = CFM")

# Currency
ureg.define("USD = [currency]")


# ---------------------------------------------------------------------------
# Substance-specific units (kg_water, kJ/kg_a, kmol_water, ...) display with
# the substance as a subscript, kg_w, instead of a literal "kg_water"
# ---------------------------------------------------------------------------
import re as _re
from functools import lru_cache as _lru_cache

#: Subscript shown for a substance suffix, the same abbreviations as the
#: psychrometric chart's axis labels. Any other suffix shows as written.
SUBSTANCE_SUBSCRIPTS = {"water": "w", "dry_air": "a", "da": "a", "humid_air": "ha"}

_PLAIN_DIMENSIONS = ({"[mass]": 1}, {"[substance]": 1})


@_lru_cache(maxsize=None)
def split_substance_unit(symbol):
    """Split a substance-specific unit into its mass or mole unit and the
    subscript to show for the substance

    A unit counts as substance-specific when its pint dimension is one of
    kilojoule's own, such as ``[mass_water]``, so ordinary units with an
    underscore in their name (``degree_Celsius``) are never split.

    :param symbol: one unit, as pint writes it, e.g. ``"kg_water"``,
        ``"lbmol_dry_air"``, ``"kilogram_water"``
    :returns: ``("kg", "w")``, or ``None`` if `symbol` isn't
        substance-specific
    """
    if "_" not in symbol:
        return None
    try:
        dims = ureg.get_dimensionality(symbol)
    except Exception:
        return None
    if not any(str(d).startswith(("[mass_", "[substance_")) for d in dims):
        return None
    # the longest prefix that is a plain mass or mole unit: pound_mole_dry_air
    # splits after pound_mole, not after pound
    for i in reversed([i for i, c in enumerate(symbol) if c == "_"]):
        base, substance = symbol[:i], symbol[i + 1:]
        try:
            base_dims = dict(ureg.get_dimensionality(base))
        except Exception:
            continue
        if base_dims in _PLAIN_DIMENSIONS:
            return base, SUBSTANCE_SUBSCRIPTS.get(substance, substance)
    return None


_LATEX_UNIT_RE = _re.compile(r"\\mathrm\{((?:[^{}\\]|\\_)+)\}")


def substance_subscripts_latex(latex):
    r"""Rewrite each ``\mathrm{kg\_water}`` in pint's LaTeX for a unit as
    ``\mathrm{kg}_{\mathrm{w}}``; anything else is left as it is"""

    def _replace(m):
        split = split_substance_unit(m.group(1).replace("\\_", "_"))
        if split is None:
            return m.group(0)
        base, substance = (s.replace("_", "\\_") for s in split)
        return f"\\mathrm{{{base}}}_{{\\mathrm{{{substance}}}}}"

    return _LATEX_UNIT_RE.sub(_replace, latex)


_TEXT_UNIT_RE = _re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def substance_subscripts_text(text):
    r"""Write each substance-specific unit in plain unit text with a math
    subscript, ``"kJ/kg_water"`` -> ``"kJ/kg$_\mathrm{w}$"``, for text that
    MathJax, matplotlib, or the PDF export typesets (table headers, axis
    labels). Unicode has no subscript for most letters, w included."""

    def _replace(m):
        split = split_substance_unit(m.group(0))
        if split is None:
            return m.group(0)
        return f"{split[0]}$_\\mathrm{{{split[1]}}}$"

    return _TEXT_UNIT_RE.sub(_replace, text)


def units_text(units):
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
