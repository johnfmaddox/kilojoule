"""
    organization
    ~~~~~~~~~~~~
    Storage and tabular display for sets of thermodynamic states. See
    :class:`QuantityTable` for the main entry point, backed by a
    :class:`PropertyDict` per property column.
"""
from .units import (
    ureg,
    Quantity,
    units_text,
    mark_temperature,
    ABSOLUTE_UNITS,
    substances_of,
    to_keeping_substance,
    with_substance,
    without_substance,
    lookup_substance,
)
import pint
from .common import (
    get_caller_namespace,
    preferred_units_from_symbol,
    display_temperature,
    AmbiguousUnitsError,
)
from ._lazy import LazyModule
from ._showcalc import unknowns as _unknowns
from ._logging import verbose_logging
from IPython.display import display, HTML, Math, Latex, Markdown
import re
import html
import logging
import math
import numbers

logger = logging.getLogger(__name__)

pd = LazyModule("pandas")  # loads when a table is first displayed

default_table_caption = "State Properties"
"""Caption shown above a :meth:`QuantityTable.display` table, in both the
notebook's own HTML output and (via
:func:`kilojoule._pdf_export.html_table_to_latex`, which reads it back out
of the ``<caption>`` tag added here) the PDF export."""

table_sig_figs = 4
"""Significant figures shown for the smallest nonzero value in each column
of a displayed :class:`QuantityTable`. Every value in a column gets the
same number of decimal places, so the column lines up the way a printed
property table does (e.g. h: 125.7, 3399.5; s: 0.4368, 6.7266)."""

table_max_decimals = 6
"""Most decimal places a displayed :class:`QuantityTable` column uses. A
column whose smallest nonzero value would need more (e.g. a viscosity of
1.8e-05) is shown in scientific notation with `table_sig_figs` significant
figures instead."""


def column_decimals(values, sig_figs=None, max_decimals=None):
    """Decimal places for a table column: enough to show the column's
    smallest nonzero magnitude with `sig_figs` significant figures

    :param values: the column's numbers (NaN and non-numbers are ignored)
    :param sig_figs: significant figures for the smallest nonzero value
        (Default value = None, uses `table_sig_figs`)
    :param max_decimals: largest number of decimal places to use
        (Default value = None, uses `table_max_decimals`)
    :returns: the number of decimal places, or `None` if more than
        `max_decimals` would be needed (use scientific notation instead)
    """
    sig_figs = table_sig_figs if sig_figs is None else sig_figs
    max_decimals = table_max_decimals if max_decimals is None else max_decimals
    magnitudes = [
        abs(v)
        for v in values
        if _is_number(v) and math.isfinite(v) and v != 0
    ]
    if not magnitudes:
        return 0
    decimals = sig_figs - 1 - math.floor(math.log10(min(magnitudes)))
    if decimals > max_decimals:
        return None
    return max(decimals, 0)


def _is_number(value):
    """Whether `value` is a real number (bools excluded)"""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _format_number(value, decimals, sig_figs):
    """Format one table value with a fixed number of decimal places
    (`decimals`), or in scientific notation if `decimals` is `None`;
    missing values become ``-`` and anything that isn't a number (e.g. a
    phase name) is passed through unchanged"""
    if value is None or (_is_number(value) and math.isnan(value)):
        return "-"
    if not _is_number(value):
        return value
    if decimals is None:
        text = f"{value:.{max(sig_figs - 1, 0)}e}"
    else:
        text = f"{value:.{decimals}f}"
    if text.startswith("-") and float(text) == 0:
        text = text[1:]  # no "-0.000" for values that round to zero
    return text

default_property_dict = {
    "T": "degC",  # Temperature: unit options ('K','degC','degF','degR')
    "p": "kPa",  # pressure: unit options ('kPa','bar','psi','atm',etc.)
    "v": "m^3/kg",  # specific volume
    "u": "kJ/kg",  # specific internal energy
    "h": "kJ/kg",  # specific enthalpy
    "s": "kJ/kg/K",  # specific entropy
    "x": "",  # quality: dimensionless units enter as an empty string
    "phi": "kJ/kg",  # specific exergy
    "psi": "kJ/kg",  # specific exergy
    "m": "kg",  # mass
    "mdot": "kg/s",  # mass flow rate
    "V": "m^3",  # volume
    "Vdot": "m^3/s",  # volumetric flow rate
    "X": "kJ",  # exergy
    "Xdot": "kW",  # exergy rate
}


class PropertyDict:
    """A single property column of a :class:`QuantityTable`: a dict of
    per-state values (keyed by state ID, e.g. `"1"`, `"2"`), all held in a
    common unit.

    Values are coerced to `self.units` on assignment, and re-converted in
    bulk if `self.units` is changed via :meth:`set_units`.

    A temperature column holds absolute temperatures (K or degR) and can be
    shown in degC or degF (`self.display_units`): ``T[1]`` is then 303.15 K,
    shown as 30 degC in the table, ``Summary`` and results, and
    ``T[1]*(p[2]/p[1])**0.2857`` needs no ``.to('K')`` (feature 10).
    """

    def __init__(self, property_symbol=None, units=None, unit_system="SI_C"):
        """
        :param property_symbol: symbol this column represents, e.g. 'T' (Default value = None)
        :param units: units to store values in (Default value = None, inferred from `property_symbol`/`unit_system` via :meth:`set_units`)
        :param unit_system: unit system used to infer `units` when not given explicitly -- one of 'SI_C', 'SI_K', 'English_F', 'English_R' (Default value = "SI_C")
        """
        self.dict = {}
        self.property_symbol = property_symbol
        self.unit_system = unit_system
        self.table = None
        """The :class:`QuantityTable` this column belongs to, if any: a
        column the table doesn't show appears once it gets a value"""
        self.decimals = None
        """Decimal places to show for this column when its table is
        displayed, or `None` to choose them from the values (see
        :func:`column_decimals`)"""
        self.display_units = None
        """The unit a temperature column is shown in (``"degC"``,
        ``"degF"``), or `None` to show values in `self.units`"""
        self.set_units(units)

    def set_units(self, units=None, display=None):
        """Set (or infer) `self.units` and convert any existing values to it

        A temperature column always holds absolute temperatures: units of
        ``"degC"`` (``"degF"``) store K (degR) and show degC (degF).

        :param units: units to use (Default value = None, inferred from
            `self.property_symbol`/`self.unit_system`; falls back to `None`
            -- unconverted, unit-agnostic storage -- if inference fails)
        :param display: the unit to show an absolute temperature column in,
            ``"degC"`` or ``"degF"`` (Default value = None: as `units` says)
        """
        if units is None:
            try:
                units = preferred_units_from_symbol(self.property_symbol, self.unit_system)
            except Exception:
                units = None
            else:
                if display is None and _is_temperature_unit(units):
                    display = display_temperature(self.unit_system)
        if units is not None and str(units) in ABSOLUTE_UNITS:
            # an offset unit: store absolute, show offset
            display = display or str(units)
            units = ABSOLUTE_UNITS[str(units)]
        if display is not None and display not in ABSOLUTE_UNITS:
            raise ValueError(f"display={display!r}: a column can be shown in "
                             + " or ".join(repr(u) for u in ABSOLUTE_UNITS))
        self.units = units
        self.display_units = display if units is not None and _is_temperature_unit(units) else None
        self._update_units()

    @property
    def shown_units(self):
        """The units the column is shown in: `display_units`, or `units`"""
        return self.display_units or self.units

    def _store(self, value):
        """`value` in `self.units`, marked as shown in `self.display_units`

        A value keeps its own substance: a column in kJ/kg holds water's
        enthalpy in kJ/kg_water and air's in kJ/kg_a (Refactor C)."""
        if isinstance(value, Quantity):
            result = to_keeping_substance(value, self.units)
        else:
            # a plain number is in the units the column is shown in
            result = Quantity(value, self.shown_units).to(self.units)
        return mark_temperature(result, self.display_units)

    def _update_units(self):
        """Convert every stored value to `self.units` (a no-op if `self.units` is `None`)"""
        if self.units is not None:
            for k, v in self.dict.items():
                self.dict[k] = self._store(v)

    def __repr__(self):
        """`<kilojoule.PropertyDict for {property_symbol}>`"""
        return f"<kilojoule.PropertyDict for {self.property_symbol}>"

    def __getitem__(self, item):
        """Look up the value for a state, by ID (coerced to `str`)

        In a ``%%showcalc`` cell, the cell's code gets an unknown for a
        state the column has no value for (roadmap feature 3)."""
        try:
            return self.dict[str(item)]
        except KeyError:
            from ._showcalc.unknowns import table_unknown

            unknown = table_unknown(self, item)
            if unknown is None:
                raise
            return unknown

    def __setitem__(self, item, value):
        """Set the value for a state, by ID (coerced to `str`); converts `value`
        to `self.units` if a Quantity, or wraps it as one, if `self.units` is set

        In a ``%%showcalc`` cell, a value that holds an unknown isn't
        stored: the entry is an unknown (roadmap feature 3)."""
        if _unknowns.is_unknown(value) and _unknowns.table_store(self, item, value):
            return
        result = value
        if value is not None:
            if self.table is not None:
                # the state's substance (Refactor C)
                value = self.table._fit_to_state(str(item), value, self.property_symbol)
            if self.units is not None:
                result = self._store(value)
            else:
                result = value
                result.property_symbol = self.property_symbol
        self.dict[str(item)] = result
        if self.table is not None:
            self.table._show(self.property_symbol)

    def __delitem__(self, item):
        """Remove the value for a state, by ID"""
        del self.dict[item]


QuantityDict = PropertyDict


def _header_units(units):
    """The units a column's header shows: `units` without its substance
    when it names one (kJ/kg_a is shown kJ/kg, whatever substance a state's
    value is in: the substance column names it), and as they are when they
    name two (kg_w/kg_a), which the ratio needs to be read"""
    if units is None:
        return None
    quantity = Quantity(1, units)
    if len(substances_of(quantity)) == 1:
        return without_substance(quantity).units
    return units


SUBSTANCE = "substance"
"""The name of a :class:`QuantityTable`'s substance column"""


def _as_substance(value):
    """The registry substance `value` names: a
    :class:`~kilojoule.substances.Substance`, a property object, or a
    name, formula or identifier"""
    from . import substances

    if isinstance(value, substances.Substance):
        return value
    if isinstance(value, str):
        return substances.get(value, stacklevel=3)
    if hasattr(value, "substance"):
        if value.substance is None:
            raise ValueError(f"{value} has no substance in kiloJoule's registry, so a state "
                             "can't take it as its substance")
        return value.substance
    raise TypeError(f"A state's substance is a substance's name or a property object, "
                    f"not {value!r}")


def _humid_air():
    from . import substances

    return substances.get("humid air")


def _parts(substance):
    """The substances a state of `substance` also holds values of: humid
    air's values are per kg of dry air (kJ/kg_a) and of water (kg_w/kg_a)"""
    from . import substances

    if substance == _humid_air():
        return (substances.get("air"), substances.get("water"))
    return ()


def _basis(substance):
    """The substance a state's plain values take on: its own, or None for
    humid air, whose plain kg could be dry air or humid air"""
    return None if substance == _humid_air() else substance


def _check_fits(state, substance, value, what="the value"):
    """Raise ``DimensionalityError`` if `value`'s units name one substance
    that isn't the state's (or one of humid air's parts)"""
    named = substances_of(value)
    if len(named) != 1:
        return  # plain, or a ratio such as kg_w/kg_a
    (other,) = named
    if other == substance or other in _parts(substance):
        return
    expected = with_substance(without_substance(value), substance)
    error = pint.DimensionalityError(value.units, expected.units)
    error.add_note(
        f"State {state} is {substance.name}, and {what} is in {value.units:~P}, for "
        f"{other.name}. Give the value another state, or set this state's substance first: "
        f"states[{state!r}, 'substance'] = {other.name!r}. .to() with plain units (kg, kmol) "
        "drops the value's substance."
    )
    raise error


class SubstanceColumn(PropertyDict):
    """A :class:`QuantityTable`'s ``substance`` column: each state's
    registry substance (Refactor C)

    A state gets its substance from, in order: setting it,
    ``states[1, 'substance'] = 'water'`` (a name, formula or property
    object); a property lookup stored in the state, ``fix()`` included;
    or else the first value whose units name one substance. Once a state
    has one, its plain values take it on (2 kg/s becomes 2 kg_water/s), and
    a value of another substance raises ``DimensionalityError``. Humid air
    holds values of dry air and water too, and its plain values stay plain.
    The table shows the column first, by the substances' names.
    """

    def __init__(self):
        super().__init__(SUBSTANCE)
        self.inferred = set()
        """States whose substance came from a value's units, which a
        property lookup may replace"""

    def set_units(self, units=None, display=None):
        self.units = None
        self.display_units = None

    def __repr__(self):
        return "<kilojoule.SubstanceColumn>"

    def __setitem__(self, item, value):
        state = str(item)
        if value is None:
            self.dict.pop(state, None)
            self.inferred.discard(state)
            return
        substance = _as_substance(value)
        if self.table is None:
            self.dict[state] = substance
        else:
            self.table._set_state_substance(state, substance)

    def __delitem__(self, item):
        del self.dict[item]
        self.inferred.discard(item)


def _is_temperature_unit(units) -> bool:
    """Whether `units` (text or a pint unit) are a temperature, absolute or
    offset (not a difference)"""
    try:
        quantity = Quantity(1, units)
    except Exception:
        return False
    return quantity.dimensionality == {"[temperature]": 1} and "delta" not in str(quantity.units)


class QuantityTable:
    """A table of thermodynamic states (rows) by property (columns), backed
    by a :class:`PropertyDict` per column.

    States are keyed by an ID string (e.g. `"1"`, `"2"`), set via
    `table[state, property] = value`; a whole state's properties are read
    back as a dict via `table[state]`. Supports rendering as a pandas
    DataFrame or HTML table (:meth:`to_pandas`/:meth:`display`), and
    filling in a state's unknown properties from a property source given
    enough independent properties (:meth:`fix`).
    """

    def __init__(
        self,
        # properties=default_property_dict,
        properties=None,
        property_source=None,
        unit_system="kSI_C",
        add_to_namespace=None,
    ):
        """
        :param properties: columns to create up front -- a list/tuple of
            property symbols (units inferred from `unit_system`), or a dict
            of `{symbol: units}` (Default value = None, no columns; use
            :meth:`add_property` or `table[state, prop] = value` to add them later)
        :param property_source: default property source used by :meth:`fix`
            when not given explicitly (Default value = None)
        :param unit_system: unit system used to infer units for `properties`
            given as a list/tuple, and for columns added later without
            explicit units -- one of 'SI_C', 'SI_K', 'English_F', 'English_R' (Default value = "kSI_C")
        :param add_to_namespace: if given, also bind each column as a
            variable in this namespace (or the caller's namespace if `True`) (Default value = None)
        """
        self.columns = []
        self.dict = {}
        self._removed = set()  # columns remove_property() took out
        self.dict[SUBSTANCE] = SubstanceColumn()  # shown once a state has one
        self.dict[SUBSTANCE].table = self
        self.unit_system = unit_system
        self.property_source = property_source
        self.properties = self.columns
        if add_to_namespace is not None:
            self.parent_namespace = get_caller_namespace()
        else:
            self.parent_namespace = None
        if properties is None:
            pass
        elif isinstance(properties, (list, tuple)):
            for prop in properties:
                self.add_property(prop, add_to_namespace=self.parent_namespace)
        elif isinstance(properties, dict):
            for prop, unit in properties.items():
                self.add_property(
                    prop, units=unit, add_to_namespace=self.parent_namespace
                )
        else:
            raise ValueError("Expected properties to be a list, tuple, or dict")

    def add_to_namespace(self, namespace=None):
        """Add table column names to local namespace as primary variables"""
        if namespace is None:
            namespace = get_caller_namespace()
        for column in self.columns:
            namespace[column] = self.dict[column]

    def add_property(
        self, property, units=None, unit_system=None, add_to_namespace=None
    ):
        """Add a new (initially empty) column to the table

        :param property: property symbol for the new column
        :param units: units for the column (Default value = None, inferred from `unit_system`/`property` if not given)
        :param unit_system: unit system to infer units from if `units` is not given -- one of 'SI_C', 'SI_K', 'English_F', 'English_R' (Default value = None, falls back to `self.unit_system`)
        :param add_to_namespace: if given, also bind the new column as a
            variable in this namespace (or the caller's namespace if `True`) (Default value = None)
        :returns: the new column's `PropertyDict`
        """
        property = str(property)
        if property in self.dict:
            # a column the table has but doesn't show: show it, keeping the
            # same column object, which notebooks hold as a name
            self._removed.discard(property)
            self._show(property)
            return self.dict[property]
        self.columns.append(property)
        if units is not None:
            self.dict[property] = PropertyDict(property, units=units)
        elif unit_system is not None:
            self.dict[property] = PropertyDict(property, unit_system=unit_system)
        else:
            self.dict[property] = PropertyDict(property, unit_system=self.unit_system)
        self.dict[property].table = self
        if add_to_namespace is not None:
            if add_to_namespace is True:
                namespace = get_caller_namespace()
            else:
                namespace = add_to_namespace
            namespace[property] = self.dict[property]
        return self.dict[property]

    def _show(self, property):
        """Add a column the table holds to the columns it shows (and
        :meth:`fix` fills), unless :meth:`remove_property` removed it"""
        if property not in self.columns and property not in self._removed:
            if property == SUBSTANCE:
                self.columns.insert(0, property)  # a label for the row
            else:
                self.columns.append(property)

    # -- each state's substance (Refactor C)

    def _set_state_substance(self, state, substance, inferred=False, why=""):
        """Make `substance` the state's: its values must fit it, and its
        plain ones take it on

        :param why: what makes it the state's substance, for the error
            (" (T is a property of air)")
        """
        column = self.dict[SUBSTANCE]
        for name, values in self.dict.items():
            value = values.dict.get(state) if name != SUBSTANCE else None
            if not isinstance(value, Quantity):
                continue
            named = substances_of(value)
            if len(named) != 1:
                continue
            (other,) = named
            if other != substance and other not in _parts(substance):
                error = pint.DimensionalityError(
                    value.units, with_substance(without_substance(value), substance).units)
                error.add_note(
                    f"State {state} holds {name} in {value.units:~P}, for {other.name}, so it "
                    f"can't be {substance.name}{why}. Give the new value another state, or "
                    f"remove the state's {name} first: del {name}[{state!r}].")
                raise error
        column.dict[state] = substance
        if inferred:
            column.inferred.add(state)
        else:
            column.inferred.discard(state)
        self._show(SUBSTANCE)
        basis = _basis(substance)
        if basis is None:
            return
        for name, values in self.dict.items():
            value = values.dict.get(state) if name != SUBSTANCE else None
            if isinstance(value, Quantity):
                values.dict[state] = with_substance(value, basis)

    def _lookup_substance(self, state, substance, what):
        """A property lookup of `substance` for the state: it sets the
        state's substance, unless the state already has another one that
        wasn't only inferred"""
        column = self.dict[SUBSTANCE]
        current = column.dict.get(state)
        if current == substance:
            column.inferred.discard(state)
        elif current is None or state in column.inferred:
            self._set_state_substance(
                state, substance, why=f" ({what} is a property of {substance.name})")
        else:
            error = ValueError(
                f"State {state} is {current.name}, and {what} is a property of {substance.name}.")
            error.add_note(f"Give it another state, or set this state's substance first: "
                           f"states[{state!r}, 'substance'] = {substance.name!r}.")
            raise error

    def _fit_to_state(self, state, value, what=None):
        """`value` for the state: it may set the state's substance, it
        must fit it, and a plain value takes it on"""
        if not isinstance(value, Quantity):
            return value
        what = what or "the value"
        column = self.dict[SUBSTANCE]
        tagged = lookup_substance(value)
        if tagged is not None:
            self._lookup_substance(state, tagged, what)
        elif column.dict.get(state) is None:
            named = substances_of(value)
            if len(named) == 1:
                self._set_state_substance(state, next(iter(named)), inferred=True)
        current = column.dict.get(state)
        if current is None:
            return value
        _check_fits(state, current, value, what)
        basis = _basis(current)
        return value if basis is None else with_substance(value, basis)

    def remove_property(self, property):
        """Remove a column from `self.columns` (silently a no-op if not present)

        .. note:: only removes the name from `self.columns` -- the
           underlying `PropertyDict` is left in `self.dict`, just no longer
           iterated over.

        :param property: property symbol of the column to remove
        """
        property = str(property)
        try:
            self.columns.remove(property)
        except ValueError:
            pass
        else:
            self._removed.add(property)

    def _list_like(self, value):
        """Try to detect a list-like structure excluding strings

        :param value: value to test
        :returns: `True` if `value` looks like a sequence (has `__getitem__`
            or `__iter__`) and is not a string
        """
        return not hasattr(value, "strip") and (
            hasattr(value, "__getitem__") or hasattr(value, "__iter__")
        )

    def display(
        self,
        *args,
        row=None,
        rows=None,
        dropna=True,
        show=True,
        transpose=False,
        caption=None,
        decimals=None,
        **kwargs,
    ):
        """Render the table (or one state's row) as HTML

        :param *args: passed through to :meth:`to_pandas`
        :param row: render only this state's row (Default value = None, renders the full table)
        :param rows: currently unused (Default value = None)
        :param dropna: drop columns that are entirely empty (Default value = True)
        :param show: display the HTML immediately (Default value = True)
        :param transpose: transpose the table before rendering (Default value = False)
        :param caption: caption shown above the table, via a native HTML
            ``<caption>`` element -- also what
            :func:`kilojoule._pdf_export.html_table_to_latex` reads back
            out to caption the same table in the PDF export, so the two
            stay in sync automatically (Default value = None, uses
            `default_table_caption`; pass `False`/`""` for no caption)
        :param decimals: decimal places per column -- an int for every
            column, or a dict such as ``{"T": 1}`` for some (Default value =
            None: each column's own `decimals` setting, else chosen from its
            values by :func:`column_decimals`). Columns are formatted from
            the whole table even when `row` is given, so a single state
            matches the full table.
        :param **kwargs: passed through to :meth:`to_pandas`, `DataFrame.transpose`, and `DataFrame.to_html`
        :returns: the rendered HTML string
        """
        df = self.to_pandas(
            *args,
            dropna=dropna,
            formatted=True,
            decimals=decimals,
            **kwargs,
        )

        if row is not None:
            df = pd.DataFrame(df.loc[str(row)])

        if transpose:
            df = df.transpose(**kwargs)

        result = df.to_html(**kwargs).replace("NaN", "-")
        if caption is None:
            caption = default_table_caption
        if caption:
            result = re.sub(
                r"(<table\b[^>]*>)",
                r"\1\n  <caption>%s</caption>" % html.escape(caption),
                result,
                count=1,
            )
        if show:
            display(HTML(result))
        return result

    def to_dict(self):
        """Plain `{column: {state: value}}` nested dict of the table's contents"""
        return {i: self.dict[i].dict for i in self.columns}

    def _atoi(self, text):
        """`int(text)` if `text` is all digits, else `text` unchanged; used by
        :meth:`_natural_keys` to sort state IDs like "2" before "10\""""
        return int(text) if text.isdigit() else text

    def _natural_keys(self, text):
        """Sort key that splits `text` on runs of digits so numeric state IDs
        sort in numeric rather than lexical order (e.g. "2" before "10")"""
        return [self._atoi(c) for c in re.split(r"(\d+)", text)]

    def to_pandas(
        self,
        *args,
        dropna=True,
        plainstr=False,
        formatted=False,
        decimals=None,
        **kwargs,
    ):
        """Render the table as a pandas DataFrame, magnitudes only (units moved
        into the column headers) and rows sorted by natural state-ID order

        :param *args: currently unused
        :param dropna: drop columns that are entirely empty (Default value = True)
        :param plainstr: use plain `"symbol [units]"` column headers instead of
            LaTeX-rendered `"$symbol$ [units]"` (Default value = False)
        :param formatted: return display strings instead of numbers: each
            column with a fixed number of decimal places, missing values as
            ``-`` (Default value = False)
        :param decimals: with `formatted`, decimal places per column -- an
            int, or a dict such as ``{"T": 1}`` (Default value = None, see
            :meth:`display`)
        :param **kwargs: currently unused
        :returns: the resulting DataFrame
        """
        df = pd.DataFrame(self.to_dict())
        # Note to self: delaying the import of `display.to_latex()` until the .to_pandas()
        # method is called avoids a circular import race condition...but the library should
        # probably be restructured so this isn't needed
        from .display import to_latex

        for prop in df.keys():
            if prop == SUBSTANCE:
                df[prop] = df[prop].map(lambda s: getattr(s, "name", s))
            elif self.dict[prop].units is not None:
                shown = self.dict[prop].shown_units
                df[prop] = df[prop].apply(
                    lambda x, shown=shown: (x.to(shown).m if isinstance(x, Quantity) else x)
                )
        if dropna:
            df = df.dropna(axis="columns", how="all")
        # df.fillna("-", inplace=True) # <- removed to avoid incompatible type warning in newer versions of pandas
        if formatted:
            df = self._format_columns(df, decimals)
        df.index = df.index.map(str)
        headers = {}
        for prop in df.keys():
            shown = _header_units(self.dict[prop].shown_units)
            if shown is None:
                continue
            if plainstr:
                headers[prop] = f"{prop} [{Quantity(1, shown).units:~P}]"
            else:
                headers[prop] = f"${to_latex(prop)}$ [{units_text(shown)}]"
        df = df.rename(headers, axis=1)

        def atoi(text):
            return int(text) if text.isdigit() else text

        def natural_keys(text):
            return [atoi(c) for c in re.split(r"(\d+)", text)]

        a = df.index.tolist()
        a.sort(key=self._natural_keys)
        df = df.reindex(a)
        return df

    def _format_columns(self, df, decimals=None):
        """Turn each column of a magnitudes-only DataFrame (keyed by property
        symbol, as built inside :meth:`to_pandas`) into display strings with
        a fixed number of decimal places per column

        :param df: DataFrame of magnitudes, one column per property
        :param decimals: an int for every column, a dict of per-column ints,
            or `None` (see :meth:`display`)
        :returns: a new DataFrame of strings
        """
        formatted = {}
        for prop in df.columns:
            values = df[prop].tolist()
            if isinstance(decimals, dict):
                places = decimals.get(prop, self.dict[prop].decimals)
            elif decimals is not None:
                places = decimals
            else:
                places = self.dict[prop].decimals
            if places is None:
                places = column_decimals(values)
            formatted[prop] = [
                _format_number(v, places, table_sig_figs) for v in values
            ]
        return pd.DataFrame(formatted, index=df.index, dtype=object)

    def _identify_symbol(self, quant, property_source):
        """Returns the corresponding symbol associated with a quantity for the property data
        If there are multiple columns with the same units, raise an AmbiguousUnitsError
        """
        for u, s in property_source._units_to_independent_property.items():
            try:
                quant.to(u)
                if len(s) > 1:
                    raise AmbiguousUnitsError(
                        f"It is not possible to determine the symbol from the argument units: {quant} could be associated with any of the following symbols: {s}\nTry using the (keyword=value) syntax, i.e. "
                        + " or ".join([f"func({i}={quant})" for i in s])
                    )
                return s[0]
            except pint.DimensionalityError:
                pass
        else:
            raise ValueError

    @verbose_logging
    def fix(self, *args, **kwargs):
        """Fix a state based on known properties

        Use the known properties at a state to evaluate all unknown
        properties at that state using the property tables store in
        property_source.  If a default property source has been
        defined for the table, it will be used for property
        evaluation.  If a default property source has not been set, or
        if the table contains multiple fluids, the property table that
        should be used to fix the state needs to be provided as an
        argument.  There must already be enough independent properties
        defined for the state to evaluate the unknown properties (1,
        2, or 3 depending on the fluid).

        Args:
          state (str): state to fix
          property_source (property_table): table to use when evaluating properties
                 (Default = None)

          **kwargs:

        """
        from .display import numeric_to_string

        result = ""
        property_source = None
        arg_props = []
        prop_dicts = []
        for arg in args:
            if ".Properties" in str(type(arg)):
                property_source = arg
            elif isinstance(arg, Quantity):
                arg_props.append(arg)
            elif isinstance(arg, PropertyDict):
                prop_dicts.append(arg)
            else:
                state = str(arg)
        kwarg_props = {}
        for key, value in kwargs.items():
            if key in self.columns:
                kwarg_props[key] = value
            elif key == "property_source":
                property_source = value
            elif key == "state":
                state = value
        for prop_dict in prop_dicts:
            kwarg_props[prop_dict.property_symbol] = prop_dict.dict[str(state)]

        property_source = property_source or self.property_source
        state = str(state)
        substance = getattr(property_source, "substance", None)
        if substance is not None:
            # as for any property lookup (Refactor C)
            self._lookup_substance(state, substance, f"fix({state!r})")
        known_props = [p for p in self[state].keys() if p != SUBSTANCE]

        for arg in arg_props:
            kwarg_props[self._identify_symbol(arg, property_source)] = arg
        if kwarg_props:
            result += f'\n\nFixing state ${state}$ as {property_source.fluid} at {", ".join([f"${key}_{{{state}}}={numeric_to_string(val)}$" for key,val in kwarg_props.items()])}'
            result += "\n"
            for prop,value in kwarg_props.items():
                self.__setitem__([state, prop], value)
            for col in [col for col in self.columns
                        if col not in kwarg_props.keys() and col != SUBSTANCE]:
                try:
                    value = getattr(property_source, col)(**kwarg_props)
                    self.__setitem__([state, col], value)
                except Exception as e:
                    pass
        else:
            result += f"Fixing state ${state}$ as {property_source.fluid} using previously defined values "
            unknown_props = [
                i
                for i in self.columns
                if i not in known_props and i != SUBSTANCE and hasattr(property_source, i)
            ]
            indep_props_comb = [
                [i, j] for i in known_props for j in known_props if i != j
            ]
            depri_comb = [
                ["T", "p"],
                ["p", "T"],
                ["T", "h"],
                ["h", "T"],
                ["T", "u"],
                ["u", "T"],
            ]
            for comb in depri_comb:
                try:
                    indep_props_comb.append(
                        indep_props_comb.pop(indep_props_comb.index(comb))
                    )
                except:
                    pass
            logger.debug(
                "property_source: %s; known_props: %s; unknown_props: %s",
                property_source,
                known_props,
                unknown_props,
            )
            for up in unknown_props:
                exit_loop = False
                logger.debug("trying to fix %s", up)
                for ipc in indep_props_comb:
                    if exit_loop:

                        break
                    if "ID" not in ipc:
                        try:
                            indep_dict = {
                                ipc[0]: self[state][ipc[0]],
                                ipc[1]: self[state][ipc[1]],
                            }
                            logger.debug("using: %s", indep_dict)
                            value = getattr(property_source, up)(**indep_dict)
                            # if 'unknown' in value:
                            #     raise
                            self.__setitem__([state, up], value)
                            logger.debug("%s for %s: %s", up, state, value)
                            exit_loop = True
                            break
                        except Exception as e:
                            logger.debug("%s from %s failed: %s", up, ipc, e)

                else:
                    logger.debug("unable to fix %s for state %s", up, state)
        result += self.display(row=state, show=False, transpose=True)
        result += "\n"
        result += r"<br />"
        return result

    @property
    def rows(self):
        """Sorted list of state IDs present in any column (natural sort order,
        e.g. "2" before "10"); also exposed as `self.states`"""
        sts = []
        for prop, prop_dict in self.dict.items():
            for state in prop_dict.dict.keys():
                sts.append(state)
        sts = list(set(sts))
        sts.sort(key=self._natural_keys)
        return sts

    # `states` was previously a plain attribute snapshotted once in
    # __init__ (`self.states = self.rows`), which froze it at whatever
    # `rows` was at construction time -- typically empty. Aliasing the
    # property here keeps it live, matching `self.properties = self.columns`.
    states = rows

    def __getitem__(self, key, include_all=None):
        """Look up a state, a single property/state cell, or a range of states

        - `table[state]`: a dict of every column's value for that state, plus `"ID"`
        - `table[state, property]`: the single value at that cell (matching
          :meth:`__setitem__`'s `table[state, property] = value`)
        - `table[start:stop]`: a list of state dicts for the states between
          `start` and `stop` (by state ID, or by position if not found/`None`)

        :param key: a state ID, a `(state, property)` pair, or a slice of state IDs
        :param include_all: for slices, use `range(start, stop)` (ignoring
            `key.step`) instead of `range(start, stop, key.step or 1)` (Default value = None)
        :returns: a state dict, a single value, or a list of state dicts
        """
        if isinstance(key, slice):
            states = self.states
            len_states = len(states)
            try:
                start = states.index(str(key.start))
            except:
                if key.start is None:
                    start = 0
                elif key.start < 0:
                    start = len_states + key.start + 1
                else:
                    start = key.start
            try:
                stop = states.index(str(key.stop))
            except:
                if key.stop is None:
                    stop = len_states
                elif key.stop < 0:
                    stop = len_states + key.stop + 1
                else:
                    stop = key.stop
            if include_all:
                return [self[states[i]] for i in range(start, stop)]
            else:
                step = key.step or 1
                return [self[states[i]] for i in range(start, stop, step)]

        if self._list_like(key):
            len_var = len(key)
            if len_var == 0:
                raise IndexError("Received empty index.")
            elif len_var == 1:
                key = str(key)
                state_dict = {
                    i: self.dict[i][key]
                    for i in self.columns
                    if key in self.dict[i].dict.keys()
                }
                state_dict["ID"] = key
                return state_dict
            elif len_var == 2:
                state = str(key[0])
                property = str(key[1])
                column = self.dict[property]
                try:
                    return column.dict[state]
                except KeyError:
                    # in a %%showcalc cell, an unknown (see PropertyDict)
                    from ._showcalc.unknowns import table_unknown

                    unknown = table_unknown(column, state)
                    if unknown is None:
                        raise
                    return unknown
            else:
                raise IndexError("Received too long index.")
        else:
            key = str(key)
            state_dict = {
                i: self.dict[i][key]
                for i in self.columns
                if key in self.dict[i].dict.keys()
            }
            if "ID" not in state_dict.keys():
                state_dict["ID"] = key
            return state_dict

    def __setitem__(self, index, value):
        """Set a single property/state cell: `table[state, property] = value`

        Creates the column via :meth:`add_property` first if it doesn't
        already exist.

        :param index: a `(state, property)` pair (single-level and >2-level
            indices raise `IndexError`, not yet implemented)
        :param value: the value to store
        """
        if self._list_like(index):
            len_var = len(index)
            if len_var == 0:
                raise IndexError("Received empty index.")
            elif len_var == 1:
                # self.dict[index[0]] = value
                raise IndexError(
                    "Recieved index of level 1: Assigned values at this level not implemented yet"
                )
            elif len_var == 2:
                state = str(index[0])
                property = str(index[1])
                if _unknowns.is_unknown(value) and property in self.dict:
                    # in a %%showcalc cell, not stored (see PropertyDict)
                    if _unknowns.table_store(self.dict[property], state, value):
                        return
                if property not in self.columns:
                    self.add_property(property)
                self.dict[property][state] = value
            else:
                raise IndexError("Received too long index.")
        else:
            raise IndexError("Recieved index of level 1: Not implemented yet")

    def __iter__(self):
        """Iterate over column (property) names"""
        return iter(self.dict)

    def __delitem__(self, item):
        """Delete a state, by ID, from every column"""
        item = str(item)
        for column in self.columns:
            if item in self.dict[column].dict:
                del self.dict[column][item]

    def __str__(self, *args, **kwargs):
        """Plain-text table via `to_pandas(plainstr=True, formatted=True).to_string()`"""
        return self.to_pandas(
            *args, plainstr=True, formatted=True, **kwargs
        ).to_string()
