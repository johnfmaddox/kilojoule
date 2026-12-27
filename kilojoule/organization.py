"""
    organization
    ~~~~~~~~~~~~
    Storage and tabular display for sets of thermodynamic states. See
    :class:`QuantityTable` for the main entry point, backed by a
    :class:`Column` per property column.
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
from .references import _sources
from IPython.display import display, HTML, Math, Latex, Markdown
import re
import html
import logging
import math
import numbers
from collections import Counter, defaultdict
from collections.abc import Mapping

logger = logging.getLogger(__name__)

pd = LazyModule("pandas")  # loads when a table is first displayed

default_table_caption = "State Properties"
"""Caption shown above a :meth:`QuantityTable.display` table, in both the
notebook's own HTML output and (via
:func:`kilojoule.export._pdf.html_table_to_latex`, which reads it back out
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


class Column:
    """A single property column of a :class:`QuantityTable` (``T``,
    ``h``): per-state values keyed by state ID (``"1"``, ``"2s"``), all held
    in a common unit. ``h[1]`` is a value, ``1 in h`` asks whether state 1
    has one, and ``for v in h`` gives the values in the table's order.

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
        self.species = {}
        """Values of a state's species (D63), by :class:`SpeciesKey`:
        ``N[2, 'CO2']``"""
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
            for k, v in getattr(self, "species", {}).items():
                if self.property_symbol not in FRACTION_COLUMNS:
                    self.species[k] = self._store(v)

    def __repr__(self):
        """`<kilojoule.Column for {property_symbol}>`"""
        return f"<kilojoule.Column for {self.property_symbol}>"

    def __getitem__(self, item):
        """Look up the value for a state, by ID (coerced to `str`)

        In a ``%%kilojoule`` cell, the cell's code gets an unknown for a
        state the column has no value for (roadmap feature 3).

        A range, ``h[1:4]``, is a :class:`ColumnRange` of the states from 1
        to 4, both included, in the table's order (D37)."""
        if isinstance(item, slice):
            states = self.table.rows if self.table is not None else sorted(self.dict, key=_natural_key)
            return ColumnRange(self, _id_range(states, item, self.property_symbol))
        key = self._key(item)
        if isinstance(key, SpeciesKey):
            return self._species_value(key)
        try:
            value = self.dict[key]
        except KeyError:
            from ._showcalc.unknowns import table_unknown

            unknown = table_unknown(self, key)
            if unknown is None:
                raise
            return unknown
        if _sources.has_pending(value) and _sources.from_notebook():
            _sources.used(value)  # feature 19: a fix() value the notebook uses
        return value

    def __setitem__(self, item, value):
        """Set the value for a state, by ID (coerced to `str`); converts `value`
        to `self.units` if a Quantity, or wraps it as one, if `self.units` is set

        In a ``%%kilojoule`` cell, a value that holds an unknown isn't
        stored: the entry is an unknown (roadmap feature 3). `None` removes
        the entry."""
        key = self._key(item)
        if _unknowns.is_unknown(value) and _unknowns.table_store(self, key, value):
            return
        if isinstance(key, SpeciesKey):
            self._set_species(key, value)
            return
        if value is None:
            self.dict.pop(key, None)
            return
        result = value
        if value is not None:
            substances = getattr(self.table, "dict", {}).get(SUBSTANCE)
            before = substances.dict.get(key) if substances is not None else None
            try:
                if self.table is not None:
                    # the state's substance (Refactor C)
                    value = self.table._fit_to_state(key, value, self.property_symbol)
                if self.units is not None:
                    result = self._store(value)
                else:
                    result = value
                    result.property_symbol = self.property_symbol
            except Exception:
                # a value that doesn't fit leaves the state as it was
                if substances is not None and before is None:
                    substances.dict.pop(key, None)
                raise
        self.dict[key] = result
        if self.table is not None:
            self.table._show(self.property_symbol)

    def __delitem__(self, item):
        """Remove the value for a state, by ID (coerced to `str`), or a
        species' (``del N[2, 'CO2']``)"""
        key = self._key(item)
        if isinstance(key, SpeciesKey):
            del self.species[key]
        else:
            del self.dict[key]

    def __contains__(self, item):
        """Whether the column has a value for a state: ``1 in h``, or for
        a state's species: ``(2, 'CO2') in N``"""
        key = self._key(item)
        if isinstance(key, SpeciesKey):
            return key in self.species
        return key in self.dict

    def _holds(self, key):
        """Whether the column has a value for an entry's key"""
        return key in (self.species if isinstance(key, SpeciesKey) else self.dict)

    def _pop(self, key, default=None):
        """Remove an entry by its key, and return its value"""
        return (self.species if isinstance(key, SpeciesKey) else self.dict).pop(key, default)

    def _key(self, item):
        """The ID an index names: a state's ID is its text, so ``T[1]`` is
        ``T['1']``; a state and a substance, ``N[2, 'CO2']``, name the
        state's species (a :class:`SpeciesKey`, D63)"""
        if isinstance(item, SpeciesKey):
            return item
        if isinstance(item, tuple):
            if len(item) == 2:
                return species_key(*item)
            raise KeyError(f"{self.property_symbol}{list(item)}: an entry of a states column is "
                           f"a state, {self.property_symbol}[2], or a state's species, "
                           f"{self.property_symbol}[2, 'CO2']")
        return str(item)

    def index_text(self, key):
        """How an entry's ID is written in its name, ``T[2s]``: the ID
        itself; a species', ``y[2,'CO2']``"""
        if isinstance(key, SpeciesKey):
            return f"{key.state},{key.label!r}"
        return key

    def entry_index(self, key):
        """An entry's index as Python code: ``1`` or ``'2s'``; a
        species', ``2, 'CO2'``"""
        if isinstance(key, SpeciesKey):
            return f"{_index_text(key.state)}, {key.label!r}"
        return _index_text(key)

    # -- a state's species (D63)

    def _species_value(self, key):
        """``N[2, 'CO2']``: the value, filling the state's species rows
        from its fix() first, and showing them"""
        table = self.table
        if table is not None:
            table._use_species(key)
        try:
            return self.species[key]
        except KeyError:
            from ._showcalc.unknowns import table_unknown

            unknown = table_unknown(self, key, depth=3)
            if unknown is None:
                raise KeyError(f"{self.property_symbol}[{self.entry_index(key)}] has no "
                               "value") from None
            return unknown

    def _set_species(self, key, value):
        """``N[2, 'CO2'] = 3``: store a species' value"""
        if value is None:
            self.species.pop(key, None)
            return
        if self.table is not None:
            self.table._check_species(key)
            self.table._use_species(key)  # a fix()'s rows first, so this value wins
        self.species[key] = self._fit_species(key, value)

    def _fit_species(self, key, value):
        """`value` for a state's species: a fraction (``y``, ``mf``) in
        the species' units per the state's (kmol_CO2/kmol_P); anything
        else in the column's units, a plain amount taking on the species
        (kmol_CO2)"""
        what = f"{self.property_symbol}[{self.entry_index(key)}]"
        if self.property_symbol in FRACTION_COLUMNS:
            mixture = self.table._state_substance(key.state) if self.table is not None else None
            return _fraction(value, key.substance, mixture, FRACTION_COLUMNS[self.property_symbol],
                             what)
        if self.units is not None:
            value = self._store(value)
        elif not isinstance(value, Quantity):
            return value
        value = with_substance(value, key.substance)
        others = substances_of(value) - {key.substance}
        if others:
            error = pint.DimensionalityError(
                value.units, with_substance(without_substance(value), key.substance).units)
            error.add_note(
                f"{what} is a value of {key.substance.name}, and this one is in "
                f"{value.units:~P}, for {', '.join(sorted(o.name for o in others))}.")
            raise error
        return value

    @property
    def states(self):
        """The IDs of the states the column has a value for, in the
        table's order (natural order without a table: ``2`` before ``10``,
        ``2`` before ``2s``)"""
        if self.table is not None:
            return [state for state in self.table.rows if state in self.dict]
        return sorted(self.dict, key=_natural_key)

    def __iter__(self):
        """The column's values, in the table's order of states: ``max(T)``,
        ``for v in h``. As with a pandas Series, ``in`` asks about states
        (``1 in h``) while iterating gives values; :meth:`items` gives
        ``(state, value)`` pairs and :attr:`states` the IDs."""
        if _sources.from_notebook():
            _sources.used_all(self.dict.values())
        return (self.dict[state] for state in self.states)

    def items(self):
        """``(state, value)`` pairs, in the table's order of states"""
        if _sources.from_notebook():
            _sources.used_all(self.dict.values())
        return [(state, self.dict[state]) for state in self.states]



def _natural_key(text):
    """Sort key that orders state IDs as a person would: ``2`` before
    ``10``, and ``2`` before ``2s``"""
    return [int(c) if c.isdigit() else c for c in re.split(r"(\d+)", text)]


def _index_text(state):
    """A state ID as it's written in an index: ``1`` or ``'2s'``"""
    return state if re.fullmatch(r"0|[1-9]\d*", state) else repr(state)


def _id_range(states, key, what):
    """The IDs in `states` (in order) from `key.start` to `key.stop`, both
    included, by ID (D37); an open end runs to the first or last state"""
    if key.step is not None:
        raise TypeError(f"A range of states has no step: {what}[{key.start}:{key.stop}]")

    def position(bound, default):
        if bound is None:
            return default
        try:
            return states.index(str(bound))
        except ValueError:
            raise KeyError(f"{what} has no state {str(bound)!r} to start or end a range at; "
                           f"its states are {', '.join(states) or 'none yet'}") from None

    first = position(key.start, 0)
    last = position(key.stop, len(states) - 1)
    return states[first : last + 1]


def _column_name(column, namespace=None):
    """The name a notebook knows `column` by: its symbol, unless the
    namespace binds the column to another name (``c_v`` for ``cv``)"""
    symbol = column.property_symbol
    if namespace is None or namespace.get(symbol) is column:
        return symbol
    for name, value in namespace.items():
        if value is column and not name.startswith("_"):
            return name
    return symbol


class ColumnRange:
    """A column's entries for a range of states: ``h[1:4]`` is states 1 to
    4, both included, in the table's order (D37)

    It iterates the values (a state without one raises ``KeyError``, as
    ``h[3]`` does), and :func:`entry_names` turns it into the names
    ``Summary`` and ``check_solutions`` take: ``Summary(h[1:4])`` shows
    ``h[1]`` to ``h[4]``.
    """

    def __init__(self, column, states):
        self.column = column
        self.states = list(states)

    def __iter__(self):
        if _sources.from_notebook():
            self._used()
        return (self.column[state] for state in self.states)

    def __len__(self):
        return len(self.states)

    def items(self):
        """``(state, value)`` pairs"""
        if _sources.from_notebook():
            self._used()
        return [(state, self.column[state]) for state in self.states]

    def _used(self):
        """The notebook iterates the range: its values count as used
        (feature 19); ``Summary(h[1:4])``, iterating inside kiloJoule, doesn't"""
        _sources.used_all(self.column.dict.get(state) for state in self.states)

    def names(self, namespace=None):
        """The entries' names, ``["h[1]", "h['2s']", …]``

        :param namespace: where to find the column's name (Default value =
            None: its symbol)
        """
        name = _column_name(self.column, namespace)
        return [f"{name}[{self.column.entry_index(state)}]" for state in self.states]

    def __repr__(self):
        span = f"{self.states[0]} to {self.states[-1]}" if self.states else "no states"
        return f"<{self.column.property_symbol}, states {span}>"


def entry_names(variables, namespace=None):
    """`variables` as a list of names: each :class:`ColumnRange` becomes
    its entries' names, and names stay as they are

    :param variables: a name, a :class:`ColumnRange`, or a list of them
    :param namespace: where to find each column's name (Default value = None)
    """
    if isinstance(variables, ColumnRange):
        variables = [variables]
    names = []
    for item in variables:
        if isinstance(item, ColumnRange):
            names.extend(item.names(namespace))
        else:
            names.append(item)
    return names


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


_SPECIES_GASES = {}


def _rows_define(substance, state):
    """Whether `substance` is a mixture whose composition is `state`'s
    species rows (``kj.Mixture(species=state)``, D64)"""
    return substance is not None and getattr(substance, "species_state", None) == str(state)


def _species_gas(species, unit_system):
    """The ideal gas of a species on the formation basis, or None"""
    key = (species.id, unit_system)
    if key not in _SPECIES_GASES:
        from . import idealgas

        try:
            _SPECIES_GASES[key] = idealgas.Properties(species, unit_system=unit_system,
                                                      convention="formation")
        except Exception as error:
            logger.debug("no ideal gas for species %s: %s", species, error)
            _SPECIES_GASES[key] = None
    return _SPECIES_GASES[key]


class SubstanceColumn(Column):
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
        del self.dict[str(item)]
        self.inferred.discard(str(item))


# -------------------------------------------------------------- species

#: The states columns whose species entries are fractions of the state's
#: mixture, and what of: y[2, 'CO2'] in kmol_CO2/kmol_P, mf[2, 'CO2'] in
#: kg_CO2/kg_P (D19 rule 4)
FRACTION_COLUMNS = {"y": "kmol", "mf": "kg"}

#: The states columns that fix() fills in a mixture state's species rows,
#: besides the fractions: each species' molar mass, partial pressure, and
#: amounts (from the state's), and, for an ideal gas, its molar h, s and
#: g at the state's T and its partial pressure, on the formation basis
SPECIES_FILLED = ("y", "mf", "M", "p_i", "N", "m", "mdot", "h_molar", "s_molar", "g_molar")


class SpeciesKey(str):
    """The key of a state's species in a states column, ``N[2, 'CO2']``
    (D63): text unique to the state and substance, with both

    ``state`` is the state's ID, ``substance`` the registry substance, and
    ``label`` how the substance is written (its formula, CO2)."""

    def __new__(cls, state, substance):
        key = super().__new__(cls, f"{state}\x1f{substance.id}")
        key.state = str(state)
        key.substance = substance
        return key

    @property
    def label(self):
        return species_label(self.substance)

    def __reduce__(self):
        return SpeciesKey, (self.state, self.substance)


def species_label(substance):
    """How a species is written in an index and a row: a pure
    substance's formula (CO2, H2O), else its abbreviation (a, P)"""
    from .units import abbreviation

    if substance.kind == "pure" and substance.formula and substance.formula.isidentifier():
        return substance.formula
    return abbreviation(substance)


def species_latex(substance):
    """A species as LaTeX: \\mathrm{CO}_{2}"""
    from .units import _abbreviation_latex

    return _abbreviation_latex(species_label(substance))


def as_species(value):
    """The registry substance a species index names, or None if it names
    none: ``'CO2'``, ``'carbon dioxide'``, a Substance"""
    from . import substances

    if isinstance(value, substances.Substance):
        return value
    if not isinstance(value, str):
        return None
    try:
        return substances.get(value, warn=False)
    except substances.UnknownSubstanceError:
        return None


def species_key(state, species):
    """The :class:`SpeciesKey` of ``column[state, species]``

    :raises KeyError: if `species` names no substance"""
    from . import substances

    if isinstance(species, substances.Substance):
        return SpeciesKey(state, species)
    if not isinstance(species, str):
        raise KeyError(f"[{_index_text(str(state))}, {species!r}]: the second index of a states "
                       "column is a species, a substance's name or formula: N[2, 'CO2']")
    try:
        return SpeciesKey(state, substances.get(species, stacklevel=4))
    except substances.UnknownSubstanceError as error:
        error.add_note("The second index of a states column is a species, a substance's name or "
                       "formula: N[2, 'CO2'].")
        raise


def _species_row_label(key, latex, indented):
    """A species row's label: ``$\\quad\\mathrm{CO}_{2}$`` in a table
    shown as HTML, ``  CO2`` as text, ``2, CO2`` in a DataFrame"""
    if latex:
        return f"$\\quad {species_latex(key.substance)}$"
    if indented:
        return f"  {key.label}"
    return f"{key.state}, {key.label}"


def _amount_unit(kind, substance):
    """1 kmol or 1 kg of `substance`"""
    return with_substance(Quantity(1, kind), substance)


def _fraction(value, species, mixture, kind, what):
    """A species' fraction of its state's mixture: a plain number in
    kmol_CO2/kmol_P (`kind` ``"kmol"``) or kg_CO2/kg_P (``"kg"``), once
    the state has a substance; a value with units kept, if they fit"""
    if isinstance(value, Quantity) and not value.dimensionless:
        named = substances_of(value)
        allowed = {species} | ({mixture} if mixture is not None else set())
        try:
            value.to("")
            fits = not (named - allowed)
        except pint.DimensionalityError:
            fits = False
        if not fits:
            error = pint.DimensionalityError(value.units, "")
            error.add_note(f"{what} is a fraction of {species.name} in its state's mixture, a "
                           f"plain number or in {kind}_{species_label(species)}/{kind} units.")
            raise error
        if mixture is not None and named != allowed:
            value = value.to(_amount_unit(kind, species).units / _amount_unit(kind, mixture).units)
        return value
    if mixture is None:
        return value if isinstance(value, Quantity) else Quantity(value, "")
    number = value.to("").magnitude if isinstance(value, Quantity) else value
    return Quantity(number, _amount_unit(kind, species).units / _amount_unit(kind, mixture).units)


def _is_temperature_unit(units) -> bool:
    """Whether `units` (text or a pint unit) are a temperature, absolute or
    offset (not a difference)"""
    try:
        quantity = Quantity(1, units)
    except Exception:
        return False
    return quantity.dimensionality == {"[temperature]": 1} and "delta" not in str(quantity.units)


class FixReport(str):
    """What :meth:`QuantityTable.fix` did, as Markdown with the state's
    row: ``%%kilojoule`` shows it, and so does a plain cell"""

    def _repr_markdown_(self):
        return str(self)


def _is_property_source(value):
    """Whether `value` is a property object (``realfluid.Properties``, …)"""
    if value is None or isinstance(value, (Quantity, Column, QuantityTable, str, numbers.Number)):
        return False
    return type(value).__name__.endswith("Properties") or callable(getattr(value, "T", None))


def _fix_order_ok(state, source, known):
    """Whether ``fix()``'s arguments are in order (D34)"""
    if state is None or _is_property_source(state) or isinstance(state, (Quantity, Column)):
        return False
    if source is not None and not _is_property_source(source):
        return False
    return all(isinstance(item, (Quantity, Column)) for item in known)


def _lookup_method(source, name):
    """`source`'s method for the property `name`, or None for a column it
    can't look up (``mdot``) or a constant (``M``)

    Asking evaluates a constant, which isn't a use: what that records is
    dropped (feature 19)."""
    with _sources.capturing():
        method = getattr(source, name, None)
    return method if callable(method) else None


def _lookup_failure(error, known):
    """Why a lookup failed, briefly"""
    text = str(error).strip()
    if error is None or not text or "incompatible function arguments" in text or len(known) < 2:
        return f"not enough known properties: {', '.join(known) or 'none'}"
    line = text.splitlines()[0]
    return line if len(line) <= 120 else line[:117] + "..."


def _name_in(value, namespace, default):
    """The name `namespace` binds `value` to, or `default`"""
    for name, bound in (namespace or {}).items():
        if bound is value and not name.startswith("_"):
            return name
    return default


class _Columns(Mapping):
    """A table's shown columns, by name, in order (D36)"""

    def __init__(self, table):
        self._table = table

    def __getitem__(self, name):
        if name in self._table._shown:
            return self._table.dict[name]
        raise KeyError(f"The table shows no column {name!r}; it shows {', '.join(self._table._shown)}")

    def __iter__(self):
        return iter(list(self._table._shown))

    def __len__(self):
        return len(self._table._shown)

    def __contains__(self, name):
        return name in self._table._shown

    def __repr__(self):
        return f"<columns: {', '.join(self._table._shown)}>"


class QuantityTable:
    """A table of thermodynamic states (rows) by property (columns), backed
    by a :class:`Column` per column.

    States are keyed by an ID string (e.g. `"1"`, `"2"`), set via
    `table[state, property] = value`; a whole state's properties are read
    back as a dict via `table[state]`. Supports rendering as a pandas
    DataFrame or HTML table (:meth:`to_pandas`/:meth:`display`), and
    filling in a state's unknown properties from a property source given
    enough independent properties (:meth:`fix`).
    """

    column_class = Column
    """The class of the columns :meth:`add_property` makes"""

    @property
    def caption(self):
        """The caption :meth:`display` shows, `default_table_caption`"""
        return default_table_caption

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
        self._shown = []  # the names of the columns shown, in order
        self.dict = {}
        self._removed = set()  # columns remove_property() took out
        # each state's species rows (D63): the species shown, in order, and
        # the property object of a mixture state's fix(), whose rows fill
        # when first used
        self._species_shown = {}
        self._species_sources = {}
        self._species_stale = set()
        self.dict[SUBSTANCE] = SubstanceColumn()  # shown once a state has one
        self.dict[SUBSTANCE].table = self
        self.unit_system = unit_system
        self.property_source = property_source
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

    @property
    def columns(self):
        """The columns shown, in order, by name: ``states.columns['T']`` is
        the T column, and ``for name in states.columns`` gives their names
        (D36)"""
        return _Columns(self)

    properties = columns

    def __iter__(self):
        """The states' IDs, in order (D36): ``for state in states``"""
        return iter(self.rows)

    def __len__(self):
        """The number of states"""
        return len(self.rows)

    def __contains__(self, state):
        """Whether the table has a state: ``'2s' in states``"""
        return str(state) in self.rows

    def add_to_namespace(self, namespace=None):
        """Add table column names to local namespace as primary variables"""
        if namespace is None:
            namespace = get_caller_namespace()
        for column in self._shown:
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
        :returns: the new column's `Column`
        """
        property = str(property)
        if property in self.dict:
            # a column the table has but doesn't show: show it, keeping the
            # same column object, which notebooks hold as a name
            self._removed.discard(property)
            self._show(property)
            return self.dict[property]
        self._shown.append(property)
        if units is not None:
            self.dict[property] = self.column_class(property, units=units)
        elif unit_system is not None:
            self.dict[property] = self.column_class(property, unit_system=unit_system)
        else:
            self.dict[property] = self.column_class(property, unit_system=self.unit_system)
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
        if property not in self._shown and property not in self._removed:
            if property == SUBSTANCE:
                self._shown.insert(0, property)  # a label for the row
            else:
                self._shown.append(property)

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
        self._check_species_of(state, substance)
        column.dict[state] = substance
        if inferred:
            column.inferred.add(state)
        else:
            column.inferred.discard(state)
        self._show(SUBSTANCE)
        self._fit_species_to_state(state)
        basis = _basis(substance)
        if basis is None:
            return
        for name, values in self.dict.items():
            value = values.dict.get(state) if name != SUBSTANCE else None
            if isinstance(value, Quantity):
                values.dict[state] = with_substance(value, basis)

    # -- each state's species (D63)

    def _state_substance(self, state):
        """The state's substance, or None"""
        return self.dict[SUBSTANCE].dict.get(str(state))

    def _components(self, state):
        """The components of the state's mixture, ``{Substance: y}``
        (y None for humid air's), or None for a state with no substance"""
        from .mixtures import components_of

        substance = self._state_substance(state)
        if substance is None:
            return None
        parts = components_of(substance)
        if parts is None:
            raise ValueError(f"State {state} is {substance.name}, not a mixture, so it has no "
                             "species; a mixture's states do (kj.Mixture)")
        return parts

    def _check_species(self, key, substance=None):
        """Raise ValueError if `key`'s species isn't a component of its
        state's mixture (or of `substance`'s, the state's to be)"""
        from .mixtures import components_of

        substance = substance or self._state_substance(key.state)
        if substance is None or _rows_define(substance, key.state):
            return  # the state's rows give its composition (D64): any species
        try:
            parts = components_of(substance)
        except ValueError:  # another state's rows, which can't be read yet
            return
        if parts is None:
            if getattr(key.substance, "id", None) == getattr(substance, "id", None):
                return  # a pure substance's one species: N['F', 'C3H8'] (D66)
            raise ValueError(f"State {key.state} is {substance.name}, not a mixture, so it has no "
                             f"species such as {key.label}; a mixture's states do (kj.Mixture)")
        if key.substance in parts:
            return
        names = ", ".join(species_label(p) for p in parts)
        raise ValueError(f"State {key.state} is {substance.name}, whose components are {names}; "
                         f"it has no {key.substance.name}")

    def _check_species_of(self, state, substance):
        """Raise ValueError if the state's species entries don't fit
        `substance`, the state's to be"""
        for column in self.dict.values():
            for key in column.species:
                if key.state == state:
                    self._check_species(key, substance)

    def _fit_species_to_state(self, state):
        """The state's species entries, once the state has a substance:
        each a component, and plain fractions in its units"""
        keys = [(column, key) for column in self.dict.values()
                for key in list(column.species) if key.state == state]
        mixture = self._state_substance(state)
        for column, key in keys:
            kind = FRACTION_COLUMNS.get(column.property_symbol)
            value = column.species[key]
            if kind is not None and isinstance(value, Quantity) and value.dimensionless:
                column.species[key] = _fraction(value, key.substance, mixture, kind,
                                                f"{column.property_symbol}[...]")

    def _use_species(self, key):
        """The notebook set or read `key`: its state shows its species
        rows from now on, filled from its fix() first"""
        state = key.state
        if state in self._species_stale:
            self._fill_species(state)
        shown = self._species_shown.setdefault(state, [])
        if key.substance not in shown:
            shown.append(key.substance)
        substance = self._state_substance(state)
        if _rows_define(substance, state):
            substance._observe({key.substance})

    def _species_in(self, state):
        """The species the state has an entry for, in any column"""
        return {key.substance for column in self.dict.values() for key in column.species
                if key.state == str(state)}

    def _species_rows(self, state):
        """The species rows the state shows, in order: its mixture's
        components first"""
        shown = self._species_shown.get(state)
        if not shown:
            return []
        try:
            parts = self._components(state) or {}
        except ValueError:
            parts = {}
        held = {key.substance for column in self.dict.values() for key in column.species
                if key.state == state}
        order = [p for p in parts if p in held or p in shown]
        order += [p for p in shown if p not in order and p in held]
        return [SpeciesKey(state, p) for p in order]

    def _fill_species(self, state):
        """Fill the state's species rows from the property object of its
        fix(): each species' fraction, molar mass, partial pressure and
        amounts, and with an ideal gas, its molar h, s and g at the
        state's T and its partial pressure (formation basis)"""
        self._species_stale.discard(state)
        source = self._species_sources.get(state)
        if source is None:
            return
        from .mixtures import components_of

        try:
            fractions = components_of(source.substance)
        except ValueError as error:  # rows not given yet, or unknown (D64)
            logger.debug("species of state %s not filled: %s", state, error)
            return
        if not fractions or None in fractions.values():
            return
        # a composition from these rows: the column it's read from stays
        from .mixtures import COMPOSITION_COLUMNS

        kept = None
        if _rows_define(source.substance, state):
            held = self._species_in_columns(state)
            kept = next((name for name in COMPOSITION_COLUMNS if name in held), None)
        masses = {sp: y * sp.M.to("kg/kmol").magnitude for sp, y in fractions.items()}
        total = sum(masses.values())
        own = {name: self.dict[name].dict.get(state) for name in ("T", "p", "N", "m", "mdot")
               if name in self.dict}
        ideal = type(source).__module__.endswith("idealgas")
        for sp, y in fractions.items():
            key = SpeciesKey(state, sp)
            values = {"y": y, "mf": masses[sp] / total, "M": sp.M}
            if own.get("p") is not None:
                values["p_i"] = y * own["p"]
            for name, fraction in (("N", "y"), ("m", "mf"), ("mdot", "mf")):
                if isinstance(own.get(name), Quantity):
                    values[name] = without_substance(own[name]) * values[fraction]
            if ideal and own.get("T") is not None and values.get("p_i") is not None:
                gas = _species_gas(sp, source.unit_system)
                if gas is not None:
                    T, p_i = own["T"], values["p_i"]
                    values["h_molar"] = gas.h_molar(T=T)
                    values["s_molar"] = gas.s_molar(T=T, p=p_i)
                    values["g_molar"] = gas.g_molar(T=T, p=p_i)
            for name, value in values.items():
                column = self.dict.get(name)
                if column is not None and name != kept:
                    column.species[key] = column._fit_species(key, value)

    def _species_in_columns(self, state):
        """The columns holding any of the state's species entries"""
        return {name for name, column in self.dict.items()
                if any(key.state == state for key in column.species)}

    def _forget_species(self, state):
        """Remove the state's species entries and rows"""
        for column in self.dict.values():
            for key in [k for k in column.species if k.state == state]:
                del column.species[key]
        self._species_shown.pop(state, None)
        self._species_sources.pop(state, None)
        self._species_stale.discard(state)

    def _clear_species(self):
        """Remove every species entry and row"""
        for column in self.dict.values():
            column.species.clear()
        self._species_shown.clear()
        self._species_sources.clear()
        self._species_stale.clear()

    def _record_species_source(self, state, source):
        """fix() looked the state up with `source`: a mixture's states fill
        their species rows from it, now if shown, else when first used"""
        from .mixtures import components_of

        substance = getattr(source, "substance", None)
        try:
            parts = components_of(substance) if substance is not None else None
        except ValueError:  # rows not given yet: filled once they are (D64)
            parts = {substance: 1.0} if _rows_define(substance, state) else None
        if not parts or None in parts.values() or not hasattr(source, "unit_system"):
            self._species_sources.pop(state, None)
            self._species_stale.discard(state)
            return
        self._species_sources[state] = source
        self._species_stale.add(state)
        if self._species_shown.get(state):
            self._fill_species(state)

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
           underlying `Column` is left in `self.dict`, just no longer
           iterated over.

        :param property: property symbol of the column to remove
        """
        property = str(property)
        try:
            self._shown.remove(property)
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
            :func:`kilojoule.export._pdf.html_table_to_latex` reads back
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
            caption = self.caption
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
        return {i: self.dict[i].dict for i in self._shown}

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
        data = self.to_dict()
        # each state's species rows (D63), under the state
        species = {state: keys for state in self._species_shown
                   if (keys := self._species_rows(state))}
        species_keys = {str(key): key for keys in species.values() for key in keys}
        if species_keys:
            data = {name: dict(values) for name, values in data.items()}
            for name, column in self.dict.items():
                if name in self._removed or not column.species:
                    continue
                for text, key in species_keys.items():
                    if key in column.species:
                        data.setdefault(name, {})[text] = column.species[key]
        df = pd.DataFrame(data)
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

        a = [text for text in df.index.tolist() if text not in species_keys]
        a += [state for state in species if state not in a]  # a state with only species values
        a.sort(key=self._natural_keys)
        if species_keys:
            a = [row for state in a for row in [state] + [str(k) for k in species.get(state, ())]
                 if row == state or row in df.index]
        df = df.reindex(a)
        if species_keys:
            df.index = [_species_row_label(species_keys[text], formatted and not plainstr, plainstr)
                        if text in species_keys else text for text in df.index]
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
    def fix(self, state=None, source=None, *known, **known_by_name):
        """Fix a state: look up the state's other properties from ones it
        knows, with a property object

        ``states.fix(2, water)`` uses the properties state 2 already has.
        ``states.fix(2, water, p, h)`` uses the p and h columns' values for
        state 2, ``states.fix(2, water, p[2], h=h[2])`` values (by their
        units, or by keyword). Given properties are stored, and every other
        column the property object can look up is (re)computed (D35).

        The arguments come in this order (D34): the state, the property
        object, then the known properties. Another order raises
        ``TypeError`` with the call written the right way.

        :param state: the state's ID
        :param source: the property object (Default value = None: the
            table's `property_source`)
        :param *known: known properties: columns (``p``) or values with
            units (``p[2]``)
        :param **known_by_name: known properties by name (``h=h[2]``)
        :returns: a :class:`FixReport`: the state's row, with the
            properties used and any it couldn't find
        """
        from .display import numeric_to_string, to_latex

        if not _fix_order_ok(state, source, known):
            raise self._fix_order_error((state, source, *known), known_by_name)
        source = self.property_source if source is None else source
        if source is None:
            raise TypeError(f"states.fix({_index_text(str(state))}) needs a property object: "
                            f"states.fix({_index_text(str(state))}, water), or a table with a "
                            "property_source")
        state = str(state)
        substance = getattr(source, "substance", None)
        if substance is not None:
            # as for any property lookup (Refactor C)
            self._lookup_substance(state, substance, f"fix({state!r})")
        self._species_stale.discard(state)  # filled below, once the state's row is
        given = {}
        for item in known:
            if isinstance(item, Column):
                if state not in item.dict:
                    raise KeyError(f"{item.property_symbol}[{_index_text(state)}] has no value "
                                   "for fix() to use")
                given[item.property_symbol] = item.dict[state]
            else:
                given[self._identify_symbol(item, source)] = item
        given.update(known_by_name)
        fluid = getattr(source, "fluid", source)

        def entry(prop):  # h_{2}, as Summary writes it
            return "$" + to_latex(f"{prop}[{_index_text(state)}]") + "$"

        failed = {}
        if given:
            head = (f"\n\nFixing state ${state}$ as {fluid} at "
                    + ", ".join(f"{entry(key)[:-1]}={numeric_to_string(val)}$"
                                for key, val in given.items())
                    + "\n")
            for prop, value in given.items():
                self.__setitem__([state, prop], value)
            for col in [c for c in self._shown if c not in given and c != SUBSTANCE]:
                method = _lookup_method(source, col)
                if method is None:
                    continue
                try:
                    with _sources.capturing() as records:
                        value = method(**given)
                    if not isinstance(value, str):  # "N/A": not defined here (x of a vapor)
                        self.__setitem__([state, col], value)
                        self._keep_sources(col, state, records)
                except Exception as error:
                    failed[col] = _lookup_failure(error, list(given))
        else:
            known_now = [p for p in self[state] if p not in (SUBSTANCE, "ID")]
            unknown = [c for c in self._shown
                       if c not in known_now and c != SUBSTANCE and _lookup_method(source, c)]
            pairs = [[i, j] for i in known_now for j in known_now if i != j]
            for last in (["T", "p"], ["p", "T"], ["T", "h"], ["h", "T"], ["T", "u"], ["u", "T"]):
                if last in pairs:  # T and p don't fix a two-phase state
                    pairs.append(pairs.pop(pairs.index(last)))
            logger.debug("property_source: %s; known: %s; unknown: %s", source, known_now, unknown)
            used = {}
            for prop in unknown:
                method = _lookup_method(source, prop)
                error = None
                for a, b in pairs:
                    try:
                        with _sources.capturing() as records:
                            value = method(**{a: self.dict[a].dict[state],
                                              b: self.dict[b].dict[state]})
                        if not isinstance(value, str):  # "N/A": not defined here (x of a vapor)
                            self.__setitem__([state, prop], value)
                            self._keep_sources(prop, state, records)
                    except Exception as e:
                        logger.debug("%s from %s and %s failed: %s", prop, a, b, e)
                        error = e
                    else:
                        used[prop] = (a, b)
                        break
                else:
                    failed[prop] = _lookup_failure(error, known_now)
            head = f"Fixing state ${state}$ as {fluid}"
            if used:
                (main, _), = Counter(used.values()).most_common(1)
                head += f" from {entry(main[0])} and {entry(main[1])}"
                others = [f"{entry(p)} from {entry(a)} and {entry(b)}"
                          for p, (a, b) in used.items() if (a, b) != main]
                if others:
                    head += " (" + "; ".join(others) + ")"
            elif not unknown:
                head += ": every property it can look up is known"
            head += " "
        self._record_species_source(state, source)
        result = head + self.display(row=state, show=False, transpose=True) + "\n"
        if failed:
            by_reason = defaultdict(list)
            for prop, reason in failed.items():
                by_reason[reason].append(entry(prop))
            result += "\n" + "\n\n".join(
                f"Not found: {', '.join(props)} ({reason})" for reason, props in by_reason.items()
            ) + "\n"
        result += r"<br />"
        return FixReport(result)

    def _keep_sources(self, prop, state, records):
        """Keep the sources of the value fix() just stored with it, for
        ``kj.Sources()``: used once the notebook reads it, else listed as
        in the states table only (D77)"""
        column = self.dict.get(prop)
        if column is not None and state in column.dict:
            _sources.pending(column, state, column.dict[state], records)

    def _fix_order_error(self, args, known_by_name):
        """``TypeError`` for a ``fix()`` call whose arguments are out of
        order, with the call written the right way when it can tell"""
        namespace = get_caller_namespace(3)
        states = [a for a in args if isinstance(a, (str, numbers.Integral)) and not isinstance(a, bool)]
        sources = [a for a in args if _is_property_source(a)]
        known = [a for a in args if isinstance(a, (Quantity, Column))]
        message = ("fix() takes the state, then the property object, then the known properties: "
                   "states.fix(2, water, p, h)")
        if len(states) == 1 and len(sources) <= 1 and len(states) + len(sources) + len(known) == len(
                [a for a in args if a is not None]):
            parts = [_index_text(str(states[0]))]
            parts += [_name_in(sources[0], namespace, "water")] if sources else []
            for item in known:
                parts.append(_column_name(item, namespace) if isinstance(item, Column)
                             else f"Quantity({item.magnitude!r}, '{item.units:~}')")
            parts += [f"{key}={_name_in(value, namespace, '…')}" for key, value in known_by_name.items()]
            table = _name_in(self, namespace, "states")
            message += f". Write it {table}.fix({', '.join(parts)})"
        elif any(not isinstance(a, (Quantity, Column)) and not _is_property_source(a)
                 for a in args[2:]):
            message += ". A known property given by position is a column (p) or a value with units " \
                       "(p[2]); give a plain number by name (x=0)"
        return TypeError(message)

    @property
    def rows(self):
        """Sorted list of state IDs present in any column (natural sort order,
        e.g. "2" before "10"); also exposed as `self.states`"""
        sts = []
        for prop, prop_dict in self.dict.items():
            for state in prop_dict.dict.keys():
                sts.append(state)
            sts.extend(key.state for key in getattr(prop_dict, "species", ()))
        sts = list(set(sts))
        sts.sort(key=self._natural_keys)
        return sts

    states = rows

    def __getitem__(self, key):
        """Look up a state, a single property/state cell, or a range of states

        - `table[state]`: a dict of every column's value for that state, plus `"ID"`
        - `table[state, property]`: the single value at that cell (matching
          :meth:`__setitem__`'s `table[state, property] = value`)
        - `table[1:4]`: a list of state dicts, for states 1 to 4, both
          included, in the table's order (D37)

        :param key: a state ID, a `(state, property)` pair, or a range of state IDs
        :returns: a state dict, a single value, or a list of state dicts
        """
        if isinstance(key, slice):
            return [self[state] for state in _id_range(self.rows, key, "states")]

        if self._list_like(key):
            len_var = len(key)
            if len_var == 0:
                raise IndexError("Received empty index.")
            elif len_var == 1:
                key = str(key)
                state_dict = {
                    i: self.dict[i][key]
                    for i in self._shown
                    if key in self.dict[i].dict.keys()
                }
                state_dict["ID"] = key
                return state_dict
            elif len_var == 2:
                state = str(key[0])
                property = str(key[1])
                column = self.dict[property]
                try:
                    value = column.dict[state]
                    if _sources.has_pending(value) and _sources.from_notebook():
                        _sources.used(value)
                    return value
                except KeyError:
                    # in a %%kilojoule cell, an unknown (see Column)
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
                for i in self._shown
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
                    # in a %%kilojoule cell, not stored (see Column)
                    if _unknowns.table_store(self.dict[property], state, value):
                        return
                if property not in self._shown:
                    self.add_property(property)
                self.dict[property][state] = value
            else:
                raise IndexError("Received too long index.")
        else:
            raise IndexError("Recieved index of level 1: Not implemented yet")

    def __delitem__(self, item):
        """Delete a state, by ID, from every column, with its species"""
        item = str(item)
        for column in self._shown:
            if item in self.dict[column].dict:
                del self.dict[column][item]
        self._forget_species(item)

    def __str__(self, *args, **kwargs):
        """Plain-text table via `to_pandas(plainstr=True, formatted=True).to_string()`"""
        return self.to_pandas(
            *args, plainstr=True, formatted=True, **kwargs
        ).to_string()


# ---------------------------------------------------------------- processes

default_process_caption = "Processes"
"""Caption shown above a :meth:`ProcessTable.display` table"""

PATH = "path"
"""The name of a :class:`ProcessTable`'s column of paths"""

_SEPARATOR = "-"


def process_id(key):
    """The ID a process index names: ``'2-3'`` for ``(2, 3)`` or
    ``'2-3'``, the name itself for a process named for its equipment
    (``'comp'``)"""
    if isinstance(key, tuple):
        if len(key) != 2:
            raise KeyError(f"A process goes from one state to another, q[2, 3]; got {key!r}")
        return _SEPARATOR.join(str(state) for state in key)
    return str(key)


def process_states(pid):
    """The two states a process ID names, ``('2', '3')`` for ``'2-3'``,
    or ``None`` for a name such as ``'comp'``"""
    parts = pid.split(_SEPARATOR)
    if len(parts) == 2 and all(parts):
        return tuple(parts)
    return None


def _process_text(pid):
    """A process ID as it's written in an index: ``2, 3`` or ``'comp'``"""
    pair = process_states(pid)
    if pair is None:
        return _index_text(pid)
    return ", ".join(_index_text(state) for state in pair)


def _mixture_name(state):
    """The abbreviation of the mixture a reaction makes state `state`:
    its ID (P, kg_P), or ``mix2`` for one that can't be in a unit's
    name (a number)"""
    state = str(state)
    if state.isidentifier():
        return state
    return "mix" + re.sub(r"\W", "_", state)


def _reaction_basis(reaction, basis):
    """The factor on a reaction's coefficients that gives one species
    the amount `basis`; 1 for none"""
    if basis is None:
        return 1.0
    if not isinstance(basis, Quantity):
        raise TypeError(f"basis= is an amount of one species, Quantity(1, 'kmol_C3H8'); got "
                        f"{basis!r}")
    named = substances_of(basis)
    if len(named) != 1:
        raise ValueError(f"basis= names one species in its units, as Quantity(1, 'kmol_C3H8'); "
                         f"got {basis.units:~P}")
    sub = next(iter(named))
    sides = [sum(group.get(sub, 0) for group in groups)
             for groups in (reaction.reactants, reaction.products)]
    if all(sides) or not any(sides):
        where = "both sides of" if all(sides) else "not in"
        raise ValueError(f"basis=: {sub.name} is {where} {reaction.equation!r}; give the amount "
                         f"of a species on one side")
    try:
        amount = to_keeping_substance(basis, "kmol")
    except pint.DimensionalityError:
        amount = to_keeping_substance(basis / sub.M, "kmol")
    return amount.magnitude / float(sides[0] or sides[1])


def _stream_ids(states, which):
    """The state IDs of a process's inlets or outlets, from one state or
    a list of them, as a tuple"""
    if isinstance(states, (list, tuple, set)):
        ids = tuple(str(state) for state in states)
        if not ids:
            raise ValueError(f"A process needs at least one {which}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"A process's {which}s are different states; got {list(states)!r}")
        return ids
    return (str(states),)


def _process_label(pid):
    """A process ID as the table shows it: $2\\to 3$, or its name"""
    pair = process_states(pid)
    if pair is None:
        return pid
    return f"${pair[0]} \\to {pair[1]}$"


#: the names of the columns of every :class:`ProcessTable`, so a name
#: such as ``q[2,3]`` is written with an arrow wherever it's shown
process_symbols = set()


class ProcessColumn(Column):
    """A column of a :class:`ProcessTable` (``q``, ``Wdot``): values by
    process. ``q[2, 3]`` is process 2→3, the same entry as ``q['2-3']``;
    ``Wdot['comp']`` is a process named for its equipment.

    ``q.net(1, 2, 3, 4)`` adds a cycle's entries, with their signs.
    """

    def __init__(self, property_symbol=None, units=None, unit_system="SI_C"):
        super().__init__(property_symbol, units=units, unit_system=unit_system)
        if property_symbol is not None:
            process_symbols.add(str(property_symbol))

    def __repr__(self):
        return f"<kilojoule.ProcessColumn for {self.property_symbol}>"

    def set_units(self, units=None, display=None):
        """As for :class:`Column`; the units of a column ``setup()`` gives
        the processes table (``q``, ``Wdot``) come from its kind of
        quantity when not given"""
        if units is None and self.property_symbol is not None:
            from ._setup import process_units

            units = process_units(str(self.property_symbol), self.unit_system)
        super().set_units(units, display)

    def __getitem__(self, item):
        """A process's value, ``q[2, 3]``; ``q[:]`` is every process the
        column has a value for, as a :class:`ColumnRange`"""
        if isinstance(item, slice):
            if item != slice(None):
                raise TypeError(f"A process column has no ranges: name its processes, "
                                f"{self.property_symbol}[1, 2], or take them all, "
                                f"{self.property_symbol}[:]")
            return ColumnRange(self, self.states)
        return super().__getitem__(item)

    def entry_index(self, key):
        """An entry's index as Python code: ``2, 3`` or ``'comp'``"""
        return _process_text(key)

    def _key(self, item):
        return process_id(item)

    def index_text(self, key):
        """``2,3`` for process ``'2-3'``, as in ``q[2,3]``"""
        pair = process_states(key)
        return key if pair is None else ",".join(pair)

    @property
    def states(self):
        """The processes the column has a value for, in the table's order"""
        if self.table is not None:
            return [pid for pid in self.table.rows if pid in self.dict]
        return sorted(self.dict, key=_natural_key)

    processes = states

    def cycle(self, *states):
        """The process IDs of a cycle through `states`, back to the first:
        ``['1-2', '2-3', '3-1']`` for ``cycle(1, 2, 3)``"""
        if len(states) < 2:
            raise TypeError(f"net() takes a cycle's states, in order: "
                            f"{self.property_symbol}.net(1, 2, 3, 4)")
        ids = [str(state) for state in states]
        return [process_id(pair) for pair in zip(ids, ids[1:] + ids[:1])]

    def net(self, *states):
        """The sum of the column's entries around a cycle through `states`:
        ``q.net(1, 2, 3, 4)`` is q[1,2] + q[2,3] + q[3,4] + q[4,1]

        Each entry keeps its sign, so heat transfer out is negative. A
        process with no entry adds nothing; ``%%kilojoule`` shows it as a
        0 in the sum.

        :param *states: the cycle's states, in order; the last process
            goes from the last state back to the first
        """
        from ._showcalc.unknowns import entry_unknown

        total = None
        for pid in self.cycle(*states):
            value = self.dict.get(pid)
            if value is None:
                value = entry_unknown(self, pid)
            if value is None:
                continue
            total = value if total is None else total + value
        if total is None:
            return Quantity(0, self.units) if self.units is not None else 0
        return total


DIFFERENCE_PREFIX = "Delta_"
"""The start of a difference column's name: ``Delta_h`` for ``h``"""


def _difference_units(column):
    """The units of the change in a states column's property: its own,
    or for a temperature shown in degC (degF), delta_degC (delta_degF)"""
    if column.display_units in ("degC", "degF"):
        return "delta_" + column.display_units
    return column.units


def has_difference(column) -> bool:
    """Whether a states column's property has a change over a process:
    a column with units that aren't dimensionless, other than a
    substance's constants (M, R, c_v, c_p)"""
    from ._setup import CONSTANT_PROPERTIES

    if column.units is None or column.property_symbol == SUBSTANCE:
        return False
    if column.property_symbol in CONSTANT_PROPERTIES:
        return False
    try:
        return not Quantity(1, column.units).dimensionless
    except Exception:
        return False


#: The states columns a state's amount is read from, in order, to weight
#: a per-amount value: per unit of dry air or water (humid air, before m,
#: since a plain kg times kJ/kg_a is kJ too), per unit mass (m), or per
#: mole (N, through the molar mass); and their rates
_WEIGHTS = {"amount": ("m_a", "m_w", "m", "N"), "rate": ("mdot_a", "mdot_w", "mdot")}

#: Extensive states columns that are a weighted value too, for a state
#: with no value of its own: m·v is Vol, mdot·v is Vdot, m·phi is X and
#: mdot·psi is Xdot (D65)
_WEIGHTED_SOURCES = {"Vol": ("v", "amount"), "Vdot": ("v", "rate"),
                     "X": ("phi", "amount"), "Xdot": ("psi", "rate")}


def _molar_mass(states, state):
    """A state's molar mass: its M, else its substance's; or None"""
    column = states.dict.get("M")
    M = column.dict.get(state) if column is not None else None
    if M is None:
        substance = states._state_substance(state)
        if isinstance(substance, str):
            from . import substances

            try:
                substance = substances.get(substance)
            except Exception:
                substance = None
        M = getattr(substance, "M", None)
    return M if isinstance(M, Quantity) else None


def weighted(states, state, value, basis, units=None):
    """A per-amount `value` of `state` times the state's own amount,
    ``m[2]*h[2]`` (`basis` ``"amount"``) or ``mdot[2]*h[2]`` (``"rate"``),
    in `units`; or ``None`` if the state has no amount that fits

    The amount is the first of m_a, m_w, m and N (as N·M), or of
    mdot_a, mdot_w and mdot, that the state has and that gives `units`:
    humid air's h, per kg of dry air, is weighted by m_a (D65).
    """
    if not isinstance(value, Quantity):
        return None
    for name in _WEIGHTS[basis]:
        column = states.dict.get(name)
        amount = column.dict.get(state) if column is not None else None
        if not isinstance(amount, Quantity):
            continue
        if name == "N":
            M = _molar_mass(states, state)
            if M is None:
                continue
            amount = amount * M
        product = amount * value
        try:
            return product.to(units) if units is not None else product.to_reduced_units()
        except pint.DimensionalityError:
            continue
    return None


#: a species' molar property: the states column that may hold it, the
#: ideal gas's method, and whether it needs the partial pressure
_MOLAR = {"u": (None, "u_molar", False), "h": ("h_molar", "h_molar", False),
          "s": ("s_molar", "s_molar", True), "g": ("g_molar", "g_molar", True)}
_R_MOLAR = Quantity(8.31446261815324, "kJ/kmol/K")


def species_terms(states, state, source):
    """``[(substance, N_i, ū_i or h̄_i, s̄_i, ḡ_i)]`` for a state's species
    rows (D66): each species' value from the state's ``h_molar``,
    ``s_molar`` or ``g_molar`` row if it has one (a value looked up in a
    table, or filled by ``fix()``), else as an ideal gas at the state's T
    (and its partial pressure, y_i·p) on the formation basis. ū_i is
    h̄_i − R̄T. ``None`` if the state has no N rows, or a value can't be had.
    """
    column = states.dict.get("N")
    rows = {key.substance: value for key, value in (column.species.items() if column else ())
            if key.state == state and isinstance(value, Quantity)}
    if not rows or source not in _MOLAR:
        return None
    name, method, needs_p = _MOLAR[source]
    T = states.dict["T"].dict.get(state) if "T" in states.dict else None
    p = states.dict["p"].dict.get(state) if "p" in states.dict else None
    n = {sub: to_keeping_substance(value, "kmol").magnitude for sub, value in rows.items()}
    total = sum(n.values())
    if total <= 0:
        return None
    terms = []
    for sub, value in rows.items():
        key = species_key(state, sub)
        held = name or "h_molar"
        molar = states.dict[held].species.get(key) if held in states.dict else None
        if molar is not None and source == "u":
            if not isinstance(T, Quantity):
                return None
            molar = molar - with_substance(_R_MOLAR, sub) * T.to("K")
        if molar is None:
            gas = _species_gas(sub, states.unit_system)
            if gas is None or not isinstance(T, Quantity) or (needs_p and not isinstance(p, Quantity)):
                return None
            kwargs = {"T": T, "p": p * (n[sub] / total)} if needs_p else {"T": T}
            molar = getattr(gas, method)(**kwargs)
        terms.append((sub, value, molar))
    return terms


def species_sum(states, state, source, basis, units=None):
    """Σ N_i·ū_i (h̄_i, s̄_i, ḡ_i) over a state's species rows, from
    :func:`species_terms`, so the sums across a reaction compare (D66)

    With `basis` ``"rate"``, the amounts are scaled to the state's mdot.
    ``None`` if a term can't be had, or there's no mdot for a rate.
    """
    terms = species_terms(states, state, source)
    if terms is None:
        return None
    total = sum(value * molar for _, value, molar in terms)
    if basis == "rate":
        mdot = states.dict["mdot"].dict.get(state) if "mdot" in states.dict else None
        if not isinstance(mdot, Quantity):
            return None
        n = {sub: to_keeping_substance(value, "kmol").magnitude for sub, value, _ in terms}
        mass = sum(n_i * sub.M.to(f"{sub.M.units:~}").magnitude for sub, n_i in n.items())  # kg
        per_second = Quantity(to_keeping_substance(mdot, "kg/s").magnitude / mass, "1/s")
        total = total * per_second
    return total.to(units) if units is not None else total


def _extensive(column) -> bool:
    """Whether a states column's values add over streams (D65)"""
    from ._setup import COLUMNS, EXTENSIVE_KINDS

    return COLUMNS.get(str(column.property_symbol)) in EXTENSIVE_KINDS


class DifferenceColumn(ProcessColumn):
    """``Delta_h``: the change in a state property over each process,
    ``Delta_h[2, 3]`` = ``h[3] - h[2]``

    In a table that fills them in (``setup("thermo")``), a process whose
    two states both have the property gets the difference, worked out
    again each time it's read or shown, so it follows the states. A value
    set by hand (``Delta_u[1, 2] = q[1, 2] - w[1, 2]``) is kept until both
    states have the property; then their difference replaces it, as
    ``fix()`` replaces values it can look up (D60).
    """

    def __init__(self, source, units=None, unit_system="SI_C"):
        self.source = str(source)
        """The states column it's the change in: ``"h"``"""
        self.computed = set()
        """Processes whose value is the states' difference"""
        super().__init__(DIFFERENCE_PREFIX + self.source, units=units, unit_system=unit_system)

    def __repr__(self):
        return f"<kilojoule.DifferenceColumn for {self.property_symbol}>"

    def _source(self):
        table = self.table
        if table is None or not table.differences or table.states_table is None:
            return None
        return table.states_table.dict.get(self.source)

    def difference(self, process):
        """The states' difference for a process, ``h[3] - h[2]``, or
        ``None`` if a state doesn't have the property (or the table
        doesn't fill differences in)

        A process with several inlets or outlets has Σ out − Σ in for a
        column whose values add (m, Vol, X, …), and none for the others
        (D65). Vol, Vdot, X and Xdot take m·v, mdot·v, m·phi and mdot·psi
        for a state with no value of its own.
        """
        source = self._source()
        if source is None:
            return None
        streams = self.table.streams(process_id(process))
        if streams is None:
            return None
        inlets, outlets = streams
        single = len(inlets) == 1 and len(outlets) == 1
        if not single and not _extensive(source):
            return None
        values = {}
        for state in (*inlets, *outlets):
            values[state] = self._state_value(source, state)
            if values[state] is None:
                return None
        if single:
            try:
                value = values[outlets[0]] - values[inlets[0]]
            except pint.DimensionalityError:
                # per kg of different substances, across a reaction (D66): no change
                return None
        else:
            value = sum(values[s] for s in outlets[1:]) + values[outlets[0]] - sum(
                values[s] for s in inlets[1:]) - values[inlets[0]]
        return self._store(value) if self.units is not None else value

    def _state_value(self, source, state):
        """A state's value in `source`, or its weighted value (``m*v``
        for Vol); ``None`` if it has neither"""
        value = source.dict.get(state)
        if value is None and self.source in _WEIGHTED_SOURCES:
            name, basis = _WEIGHTED_SOURCES[self.source]
            states = self.table.states_table
            column = states.dict.get(name)
            intensive = column.dict.get(state) if column is not None else None
            value = weighted(states, state, intensive, basis, source.units)
        return value

    def refresh(self):
        """Fill in the states' difference for each process of the table"""
        for pid in self.computed:
            self.dict.pop(pid, None)
        self.computed.clear()
        if self._source() is None:
            return
        for pid in self.table._process_ids():
            value = self.difference(pid)
            if value is not None:
                self.dict[pid] = value
                self.computed.add(pid)
        if self.computed and self.shown_when_filled:
            self.table._show(self.property_symbol)

    #: whether the table shows the column once it has a value, rather
    #: than once the notebook uses it
    shown_when_filled = True

    def __getitem__(self, item):
        """The change over a process: the states' difference where both
        have the property, else a value set by hand"""
        if not isinstance(item, slice):
            value = self.difference(item)
            if value is not None:
                if _sources.from_notebook():
                    self._used(item)
                return value
            self._forget(self._key(item))
        else:
            self.refresh()
        return super().__getitem__(item)

    def _used(self, process):
        """The notebook read this process's change: the states' values it's
        made from count as used (feature 19)"""
        source = self._source()
        ids = self.table.state_ids(process_id(process)) if source is not None else None
        if ids:
            _sources.used_all(source.dict.get(state) for state in ids)

    def _forget(self, pid):
        """Drop a difference the states no longer give"""
        if pid in self.computed:
            self.computed.discard(pid)
            self.dict.pop(pid, None)

    def __setitem__(self, item, value):
        self.computed.discard(self._key(item))
        super().__setitem__(item, value)

    def __delitem__(self, item):
        self.computed.discard(self._key(item))
        super().__delitem__(item)

    def __contains__(self, item):
        if self.difference(item) is not None:
            return True
        self._forget(self._key(item))
        return super().__contains__(item)

    @property
    def states(self):
        self.refresh()
        return super().states

    processes = states

    def items(self):
        self.refresh()
        return super().items()


class FlowColumn(DifferenceColumn):
    """A processes column worked out from its states' values weighted by
    each state's own amount (D65): ``Delta_H['mix']`` is Σ out m·h − Σ in
    m·h, ``H_in['burner']`` is Σ in m·h, and ``Delta_Hdot`` and
    ``Hdot_in`` the same with mdot. ``_setup.FLOW_COLUMNS`` lists them.

    Filled, as a ``Delta_`` column is, when every state it uses has the
    value and an amount: the first of m_a, m_w, m and N (as N·M), or of
    mdot_a, mdot_w and mdot, whose product with the value has the
    column's units. With each state's own amount, ``Delta_U[1, 2]`` is
    ``m[2]*u[2] - m[1]*u[1]``, for a closed system or a tank filling.
    """

    def __init__(self, name, flow, units=None, unit_system="SI_C"):
        self.flow = flow
        """Its :class:`kilojoule._setup.Flow`: the value weighted, by
        amount or rate, and which streams"""
        self.source = flow.source
        self.computed = set()
        ProcessColumn.__init__(self, name, units=units, unit_system=unit_system)

    def __repr__(self):
        return f"<kilojoule.FlowColumn for {self.property_symbol}>"

    @property
    def shown_when_filled(self):
        """A change (``Delta_H``) shows once filled, as D60's do; a sum
        over inlets or outlets (``H_in``) once the notebook uses it, so a
        cycle's processes don't each show m·h of their states"""
        return self.flow.side == "net"

    def _state_value(self, source, state):
        """A state's value in `source`; for g, h − T s from the state's
        h, T and s when it has no g of its own"""
        value = source.dict.get(state)
        if value is None and self.flow.source == "g":
            states = self.table.states_table
            h, T, s = (states.dict[name].dict.get(state) if name in states.dict else None
                       for name in ("h", "T", "s"))
            if all(isinstance(q, Quantity) for q in (h, T, s)):
                try:
                    value = h - T.to("K") * s  # an absolute T, whatever it's shown in
                except pint.DimensionalityError:
                    return None
        return value

    def __getitem__(self, item):
        value = super().__getitem__(item)
        if not isinstance(item, slice) and self.table is not None:
            self.table._show(self.property_symbol)
        return value

    def difference(self, process):
        """Its value for a process, from the states, or ``None``"""
        source = self._source()
        if source is None:
            return None
        streams = self.table.streams(process_id(process))
        if streams is None:
            return None
        inlets, outlets = streams
        states = self.table.states_table
        units = self.units or None
        reacting = self.table.reaction(process) is not None
        totals = {}
        for side, ids in (("in", inlets), ("out", outlets)):
            if self.flow.side not in ("net", side):
                continue
            total = None
            for state in ids:
                if reacting:
                    value = species_sum(states, state, self.flow.source, self.flow.basis, units)
                else:
                    value = weighted(states, state, self._state_value(source, state),
                                     self.flow.basis, units)
                if value is None:
                    return None
                total = value if total is None else total + value
            totals[side] = total
        if self.flow.side == "net":
            value = totals["out"] - totals["in"]
        else:
            value = totals[self.flow.side]
        return self._store(value) if self.units is not None else value


class PathColumn(Column):
    """A :class:`ProcessTable`'s ``path`` column: how a process goes from
    its first state to its last, as plots draw it (``'isentropic'``,
    ``'isobaric'``)"""

    def __init__(self):
        super().__init__(PATH)

    def set_units(self, units=None, display=None):
        self.units = None
        self.display_units = None

    def __repr__(self):
        return "<kilojoule.PathColumn>"

    _key = staticmethod(process_id)

    def __setitem__(self, item, value):
        key = self._key(item)
        if value is None:
            self.dict.pop(key, None)
            return
        if not isinstance(value, str):
            raise TypeError(f"A process's path is text, such as 'isentropic'; got {value!r}")
        self.dict[key] = value
        if self.table is not None:
            self.table._show(PATH)


class ProcessRow(dict):
    """One process of a :class:`ProcessTable`, as a dict of its entries
    with its ``ID``. A plot draws it from its states:
    ``Ts.plot_process(processes[2, 3])``."""

    def __init__(self, table, pid, entries):
        super().__init__(entries)
        self.table = table
        self.process = pid

    @property
    def state_ids(self):
        """The IDs of its first and last states, ``('2', '3')``, or
        ``None`` for a named process given none (:meth:`ProcessTable.add`)
        or one with several inlets or outlets"""
        return self.table.state_ids(self.process)

    @property
    def reaction(self):
        """Its :class:`kilojoule.reactions.Reaction`, or ``None`` (D66)"""
        return self.table.reaction(self.process)

    @property
    def inlets(self):
        """The IDs of its inlet states, ``('F', 'A')``, or ``()``"""
        streams = self.table.streams(self.process)
        return streams[0] if streams else ()

    @property
    def outlets(self):
        """The IDs of its outlet states, ``('P',)``, or ``()``"""
        streams = self.table.streams(self.process)
        return streams[1] if streams else ()

    def _state(self, which):
        ids = self.state_ids
        if ids is None and self.table.streams(self.process) is not None:
            raise KeyError(f"Process {self.process!r} has {len(self.inlets)} inlet(s) and "
                           f"{len(self.outlets)} outlet(s): its first and last states, and "
                           f"plots of it, are for one stream in and one out")
        if ids is None:
            raise KeyError(f"Process {self.process!r} has no states: give them with "
                           f"processes.add({self.process!r}, 1, 2)")
        states = self.table.states_table
        if states is None:
            raise KeyError(f"Process {self.process!r} has no states table to find its states in")
        state = ids[which]
        if state not in states:
            raise KeyError(f"Process {_process_label(self.process).strip('$')} goes from state "
                           f"{ids[0]} to state {ids[1]}, and the states table has no state {state}")
        return states[state]

    @property
    def begin(self):
        """Its first state, as a dict (``states[2]``)"""
        return self._state(0)

    @property
    def end(self):
        """Its last state, as a dict (``states[3]``)"""
        return self._state(1)


class ProcessTable(QuantityTable):
    """A table of processes (rows) by quantity (columns): the heat
    transfer and work of each step of a cycle, next to the ``states``
    table.

    A process is named by its states, ``q[2, 3]`` for 2→3 (its ID is
    ``'2-3'``, so ``q['2-3']`` is the same entry), or for its equipment,
    ``Wdot['comp']``. ``processes[2, 3]`` is the process as a dict, which a
    plot draws, and ``processes[2, 3, 'path'] = 'isentropic'`` says how.
    ``processes.add('comp', 1, 2)`` gives a named process its states.
    """

    column_class = ProcessColumn

    @property
    def caption(self):
        """The caption :meth:`display` shows, `default_process_caption`"""
        return default_process_caption

    def __init__(self, properties=None, states=None, unit_system="kSI_C", add_to_namespace=None):
        """
        :param properties: columns to create up front, as for
            :class:`QuantityTable` (Default value = None)
        :param states: the :class:`QuantityTable` of the processes'
            states (Default value = None)
        :param unit_system: as for :class:`QuantityTable` (Default value = "kSI_C")
        :param add_to_namespace: as for :class:`QuantityTable` (Default value = None)
        """
        super().__init__(properties=properties, unit_system=unit_system,
                         add_to_namespace=add_to_namespace)
        del self.dict[SUBSTANCE]  # a process has no substance of its own
        self.dict[PATH] = PathColumn()
        self.dict[PATH].table = self
        self.states_table = states
        self._states = {}
        """process ID -> (inlets, outlets), for named processes"""
        self._reactions = {}
        """process ID -> its :class:`kilojoule.reactions.Reaction` (D66)"""
        self._reaction_rows = {}
        """process ID -> the species entries its reaction filled"""
        self.differences = False
        """Whether ``Delta_`` columns are filled in from the states table
        (D60); ``setup("thermo")`` turns it on"""

    def _show(self, property):
        if property not in self._shown and property not in self._removed:
            if property == PATH:
                self._shown.insert(0, property)  # describes the row
            else:
                self._shown.append(property)

    def _fit_to_state(self, state, value, what=None):
        """A process has no substance: its values are stored as they are"""
        return value

    def add(self, process, begin=None, end=None, path=None, reaction=None, basis=None):
        """Add a process, or say what a process's states and path are

        ``processes.add('comp', 1, 2)`` names the compressor's process
        from state 1 to state 2, so ``Ts.plot_process(processes['comp'])``
        can draw it; ``processes.add(2, 3, path='isobaric')`` gives 2→3 its
        path. A list gives several inlets or outlets (D65):
        ``processes.add('mix', [1, 2], 3)`` for a mixing chamber,
        ``processes.add('hx', [1, 3], [2, 4])`` for a heat exchanger.

        :param process: a name, or the first state if `begin` and `end`
            aren't both given
        :param begin: the first state, or the last if `process` is the
            first; with `process` a name, the inlet or a list of inlets
        :param end: the last state, or a list of outlets, with `process`
            a name
        :param path: how the process goes, ``'isentropic'``, for one
            stream in and one out (Default value = None)
        :param reaction: a reaction among the process's states, as text
            or a :class:`kilojoule.reactions.Reaction` (D66): each
            reactant term or group in parentheses goes to the inlets in
            order, the products to the outlets, and the species' amounts
            fill the states' N rows (Default value = None)
        :param basis: with `reaction`, the amount of one species, such as
            ``Quantity(1, 'kmol_C3H8')`` or ``Quantity(1, 'kg_C3H8')``;
            the others scale with it. By default, each species' amount is
            its coefficient in kmol (Default value = None)
        :returns: the process, a :class:`ProcessRow`
        """
        if basis is not None and reaction is None:
            raise TypeError("basis= goes with reaction=")
        if isinstance(process, (list, tuple, set)):
            raise TypeError("A process with several inlets or outlets needs a name: "
                            "processes.add('mix', [1, 2], 3)")
        if end is None and begin is not None:
            if isinstance(begin, (list, tuple, set)):
                raise TypeError(f"Give a process's outlets too: processes.add({process!r}, "
                                f"{list(begin)!r}, 3)")
            pid = process_id((process, begin))
        elif begin is None and end is None:
            pid = process_id(process)
        else:
            pid = process_id(process)
            if process_states(pid) is not None:
                raise ValueError(f"A process named for its states, {pid!r}, has those states")
            streams = (_stream_ids(begin, "inlet"), _stream_ids(end, "outlet"))
            shared = set(streams[0]) & set(streams[1])
            if shared:
                raise ValueError(f"Process {pid!r}: state {sorted(shared)[0]} can't be an inlet "
                                 f"and an outlet")
            if path is not None and not (len(streams[0]) == len(streams[1]) == 1):
                raise ValueError(f"Process {pid!r} has several inlets or outlets: a path is "
                                 f"for one stream in and one out")
            self._states[pid] = streams
        if path is not None and self.state_ids(pid) is None and self.streams(pid) is not None:
            raise ValueError(f"Process {pid!r} has several inlets or outlets: a path is "
                             f"for one stream in and one out")
        if reaction is not None:
            self._react(pid, reaction, basis)
        self._states.setdefault(pid, None)
        if path is not None:
            self.dict[PATH][pid] = path
        return self[pid]

    def reaction(self, process):
        """The process's :class:`kilojoule.reactions.Reaction`, or ``None``"""
        return self._reactions.get(process_id(process))

    def _react(self, pid, reaction, basis):
        """Put `reaction`'s species in process `pid`'s states (D66)"""
        from . import reactions
        from .mixtures import Mixture, components_of

        if isinstance(reaction, str):
            reaction = reactions.Reaction(reaction, _stacklevel=5)
        elif not isinstance(reaction, reactions.Reaction):
            raise TypeError(f"reaction= is a reaction, as text or kj.reactions.Reaction; got "
                            f"{reaction!r}")
        streams = self.streams(pid)
        if streams is None:
            raise ValueError(f"Process {pid!r} needs its states for a reaction: "
                             f"processes.add({pid!r}, ['F', 'A'], 'P', reaction=...)")
        states = self.states_table
        if states is None or "N" not in states.dict:
            raise ValueError("A reaction fills its states' N rows: the processes table needs a "
                             "states table with an N column")
        placed = {}
        for groups, ids, which in ((reaction.reactants, streams[0], "reactant"),
                                   (reaction.products, streams[1], "product")):
            if len(ids) == 1:
                merged = {}
                for group in groups:
                    for sub, n in group.items():
                        merged[sub] = merged.get(sub, 0) + n
                placed[ids[0]] = merged
            elif len(groups) == len(ids):
                placed.update(zip(ids, groups))
            else:
                where = "inlets" if which == "reactant" else "outlets"
                raise ValueError(
                    f"{reaction.equation!r} has {len(groups)} {which} terms or groups for process "
                    f"{pid!r}'s {len(ids)} {where}: give each stream its term, grouping a "
                    f"stream's species in parentheses, as 'C3H8 + 5 (O2 + 3.76 N2) -> …'")
        factor = _reaction_basis(reaction, basis)
        # each state's substance first, so nothing is filled if one doesn't fit
        for state, group in placed.items():
            current = states._state_substance(state)
            if current is None or _rows_define(current, state):
                continue
            if len(group) == 1 and getattr(current, "id", None) == next(iter(group)).id:
                continue
            parts = components_of(current) if len(group) > 1 else None
            total = float(sum(group.values()))
            if parts and set(parts) == set(group) and all(
                    abs(float(group[sub]) / total - (parts[sub] or 0)) < 1e-9 for sub in group):
                continue
            written = " + ".join(f"{float(n):g} {species_label(sub)}" for sub, n in group.items())
            made = (next(iter(group)).name if len(group) == 1
                    else f"kj.Mixture(species={state!r})")
            raise ValueError(
                f"State {state} is {current.name}, and process {pid!r}'s reaction gives it "
                f"{written}. Give the state no substance (the reaction makes it {made}), or "
                f"the same composition.")
        N = states.dict["N"]
        for key in self._reaction_rows.pop(pid, ()):
            N.species.pop(key, None)  # what the reaction filled before, if it changed
        for key in [key for key in N.species if key.state in placed]:
            N.species.pop(key)  # and any other species, e.g. from kj.equilibrium (D67)
        filled = []
        for state, group in placed.items():
            if states._state_substance(state) is None:
                if len(group) == 1:
                    states.dict[SUBSTANCE][state] = next(iter(group))
                else:
                    Mixture(species=state, table=states, abbreviation=_mixture_name(state))
            for sub, n in group.items():
                N[state, sub] = Quantity(float(n) * factor, "kmol")
                filled.append(species_key(state, sub))
            N[state] = Quantity(float(sum(group.values())) * factor, "kmol")
        self._reactions[pid] = reaction
        self._reaction_rows[pid] = filled

    def streams(self, process):
        """A process's inlet and outlet states, ``(('1', '2'), ('3',))``,
        or ``None`` for a named process given none (D65)"""
        pid = process_id(process)
        streams = self._states.get(pid)
        if streams is not None:
            return streams
        pair = process_states(pid)
        return None if pair is None else ((pair[0],), (pair[1],))

    def state_ids(self, process):
        """The IDs of a process's first and last states, ``('2', '3')``,
        or ``None`` for one given no states or with several inlets or
        outlets"""
        streams = self.streams(process)
        if streams is None or len(streams[0]) != 1 or len(streams[1]) != 1:
            return None
        return streams[0][0], streams[1][0]

    @property
    def rows(self):
        """The process IDs, in natural order: ``1-2``, ``2-3``, ``10-11``,
        then named processes"""
        return sorted(self._process_ids(), key=self._natural_keys)

    def _process_ids(self):
        """The processes the table has: named by :meth:`add`, or with a
        value that isn't only the states' difference"""
        ids = set(self._states)
        for column in self.dict.values():
            computed = getattr(column, "computed", ())
            ids.update(pid for pid in column.dict if pid not in computed)
        return ids

    def add_property(self, property, units=None, unit_system=None, add_to_namespace=None):
        """As for :class:`QuantityTable`; ``Delta_h`` is the change in the
        states column ``h`` over each process (a :class:`DifferenceColumn`)"""
        from ._setup import FLOW_COLUMNS

        property = str(property)
        if property not in self.dict and property in FLOW_COLUMNS:
            column = FlowColumn(property, FLOW_COLUMNS[property], units=units,
                                unit_system=unit_system or self.unit_system)
            column.table = self
            self.dict[property] = column
            self._shown.append(property)
            if add_to_namespace is not None:
                namespace = get_caller_namespace() if add_to_namespace is True else add_to_namespace
                namespace[property] = column
            return column
        source = property[len(DIFFERENCE_PREFIX):] if property.startswith(DIFFERENCE_PREFIX) else None
        if property not in self.dict and source:
            states = self.states_table
            if units is None and states is not None and source in states.dict:
                units = _difference_units(states.dict[source])
            column = DifferenceColumn(source, units=units, unit_system=unit_system or self.unit_system)
            column.table = self
            self.dict[property] = column
            self._shown.append(property)
            if add_to_namespace is not None:
                namespace = get_caller_namespace() if add_to_namespace is True else add_to_namespace
                namespace[property] = column
            return column
        return super().add_property(property, units=units, unit_system=unit_system,
                                    add_to_namespace=add_to_namespace)

    def refresh(self):
        """Fill in the ``Delta_`` columns from the states table, for each
        states column with units (D60), with a column for any the table
        doesn't have yet; a no-op unless `differences` is on"""
        if not self.differences or self.states_table is None:
            return
        for name, column in list(self.states_table.dict.items()):
            if not has_difference(column):
                continue
            delta = self.dict.get(DIFFERENCE_PREFIX + name)
            if delta is None:
                delta = self.add_property(DIFFERENCE_PREFIX + name)
                self._shown.remove(delta.property_symbol)
            if not isinstance(delta, DifferenceColumn) or isinstance(delta, FlowColumn):
                continue
            units = _difference_units(column)
            if delta.units != units:
                delta.set_units(units)
            delta.refresh()
        for column in list(self.dict.values()):
            if isinstance(column, FlowColumn):
                column.refresh()

    states = rows
    processes = rows

    def _split(self, key):
        """``(process ID, column name or None)`` for an index:
        ``processes[2, 3]``, ``processes[2, 3, 'q']``, ``processes['comp', 'q']``"""
        if isinstance(key, tuple) and len(key) >= 2 and isinstance(key[-1], str) and key[-1] in self.dict:
            rest = key[:-1]
            return process_id(rest[0] if len(rest) == 1 else rest), key[-1]
        return process_id(key), None

    def __contains__(self, process):
        return process_id(process) in self.rows

    def __getitem__(self, key):
        """A process as a :class:`ProcessRow` (``processes[2, 3]``,
        ``processes['comp']``), or one entry (``processes[2, 3, 'q']``)"""
        if isinstance(key, slice):
            raise TypeError("A process table has no ranges: name its processes, processes[1, 2]")
        self.refresh()
        pid, name = self._split(key)
        if name is not None:
            return self.dict[name][pid]
        entries = {column: self.dict[column].dict[pid]
                   for column in self._shown if pid in self.dict[column].dict}
        entries["ID"] = pid
        return ProcessRow(self, pid, entries)

    def __setitem__(self, index, value):
        """One entry: ``processes[2, 3, 'path'] = 'isentropic'``,
        ``processes['comp', 'Wdot'] = …``"""
        if not (isinstance(index, tuple) and len(index) >= 2 and isinstance(index[-1], str)):
            raise IndexError("Set one entry of a process: processes[2, 3, 'q'] = …")
        name, rest = index[-1], index[:-1]
        pid = process_id(rest[0] if len(rest) == 1 else rest)
        if _unknowns.is_unknown(value) and name in self.dict:
            if _unknowns.table_store(self.dict[name], pid, value):
                return
        if name not in self._shown:
            self.add_property(name)
        self.dict[name][pid] = value

    def __delitem__(self, item):
        """Delete a process from every column"""
        pid = process_id(item)
        for column in self.dict.values():
            column.dict.pop(pid, None)
        self._states.pop(pid, None)
        self._reactions.pop(pid, None)
        self._reaction_rows.pop(pid, None)

    def clear(self):
        """Empty every column, and forget the processes' states"""
        for column in self.dict.values():
            column.dict.clear()
            if isinstance(column, DifferenceColumn):
                column.computed.clear()
        self._states.clear()
        self._reactions.clear()
        self._reaction_rows.clear()

    def to_dict(self):
        self.refresh()
        return super().to_dict()

    def to_pandas(self, *args, **kwargs):
        self.refresh()
        df = super().to_pandas(*args, **kwargs)
        if not kwargs.get("plainstr"):
            df.index = df.index.map(_process_label)
        return df

    def display(self, *args, row=None, **kwargs):
        if row is not None:
            row = _process_label(process_id(row))
        return super().display(*args, row=row, **kwargs)
