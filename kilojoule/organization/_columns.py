"""A table's columns: a property's values by state (:class:`Column`), the
substance column and the species a mixture's columns are keyed by"""

from __future__ import annotations

import pint
import re
import math
import numbers
from typing import Any, Iterable, TYPE_CHECKING

from .. import organization as _package  # its settings are read where they're used, so a new value takes effect
from ..units import (
    Quantity, mark_temperature, ABSOLUTE_UNITS, substances_of, to_keeping_substance, with_substance,
    without_substance,
)
from ..common import preferred_units_from_symbol, display_temperature
from .._showcalc import unknowns as _unknowns
from .._uncertainty._digits import half_up
from .._uncertainty._properties import NAMING, naming_a_state
from ..references import _sources
from . import logger

if TYPE_CHECKING:
    from ..substances import Substance

def column_decimals(values: Iterable[Any], sig_figs: int | None = None, max_decimals: int | None = None) -> int | None:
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
    sig_figs = _package.table_sig_figs if sig_figs is None else sig_figs
    max_decimals = _package.table_max_decimals if max_decimals is None else max_decimals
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
        text = f"{half_up(value, max(sig_figs, 1)):.{max(sig_figs - 1, 0)}e}"
    else:
        text = f"{half_up(value, place=-decimals):.{decimals}f}"
    if text.startswith("-") and float(text) == 0:
        text = text[1:]  # no "-0.000" for values that round to zero
    return text


class Column:
    """A column of a table: a property's value for each state

    ``T``, ``h`` and the rest are columns. ``h[1]`` is state 1's value,
    and ``h[1] = ...`` sets it. ``1 in h`` says whether state 1 has one,
    ``for value in h`` gives the values in the table's order, and
    ``h[1:4]`` is the entries for states 1 to 4. A state's name can be
    text: ``h["2s"]``.

    A value is converted to the column's units when it's set. A
    temperature column holds absolute temperatures (K or °R) and can show
    them in °C or °F: ``T[1]`` is then 303.15 K, shown as 30 °C, so
    ``T[2]/T[1]`` needs no conversion.

    A table makes its own columns. One more, for each state's altitude::

        Alt = kj.states.add_property("Alt", "ft")
        Alt[1] = Quantity(1200, "m")
        Alt[1]                            # 3937 ft: converted to the column's units
        Alt[2] = 5000                     # a plain number is in the column's units
        2 in Alt                          # True
        max(Alt)                          # 5000 ft

    :param property_symbol: the column's name, such as ``"T"``
    :param units: the units its values are kept in (default: the unit
        system's for its name)
    :param unit_system: the unit system to take the units from, by name:
        ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"``
    """

    def __init__(self, property_symbol: str | None = None, units: str | pint.Unit | None = None,
                 unit_system: str = "SI_C") -> None:
        self.dict = {}
        self.species = {}
        """Values of a state's species, by :class:`SpeciesKey`:
        ``N[2, 'CO2']``"""
        self.property_symbol = property_symbol
        self.full_name = None
        """The column's full name (``"temperature"`` for ``T``), if it is
        one of kiloJoule's: what the nomenclature names its symbol by"""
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
        self.relative = False
        """Whether a second index is the point the first is seen from,
        ``v['B', 'A']``, as under the dynamics preset; otherwise it is a
        state's species, ``N[2, 'CO2']``"""
        self.set_units(units)

    @property
    def symbol(self) -> str:
        """The name the column is written and shown as: the short name
        the nomenclature gives its full name, or its own"""
        if self.full_name:
            from .._setup import short_name

            return short_name(self.full_name) or str(self.property_symbol)
        return str(self.property_symbol)

    def set_units(self, units: str | None = None, display: str | None = None) -> None:
        """Set the column's units, and convert the values it has

        A temperature column always holds absolute temperatures: with
        ``"degC"`` it keeps K and shows °C, and with ``"degF"`` it keeps
        °R and shows °F.

        A table in kPa and °C, changed to psi and °F::

            p[1] = Quantity(100, "kPa")
            T[1] = Quantity(30, "degC")
            p.set_units("psi")
            p[1]                          # 14.504 psi
            T.set_units("degF")
            T[1]                          # 545.67 °R, which the table shows as 86 °F

        :param units: the units (default: the unit system's for the
            column's name; for a name it doesn't know, values are kept as
            they're given)
        :param display: the unit an absolute temperature column is shown
            in, ``"degC"`` or ``"degF"`` (default: as `units` says)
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
    def shown_units(self) -> str | pint.Unit | None:
        """The units the column is shown in: `display_units`, or `units`"""
        return self.display_units or self.units

    def _store(self, value):
        """`value` in `self.units`, marked as shown in `self.display_units`

        A value keeps its own substance: a column in kJ/kg holds water's
        enthalpy in kJ/kg_water and air's in kJ/kg_a."""
        if isinstance(value, Quantity):
            result = to_keeping_substance(value, self.units)
            if self.property_symbol in NAMING:  # a quality of 0 or 1 names saturated liquid or vapor: it's exact
                result = naming_a_state(result)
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
        state the column has no value for.

        A range, ``h[1:4]``, is a :class:`ColumnRange` of the states from 1
        to 4, both included, in the table's order."""
        if isinstance(item, slice):
            states = self.table.rows if self.table is not None else sorted(self.dict, key=_natural_key)
            return ColumnRange(self, _id_range(states, item, self.property_symbol))
        key = self._key(item)
        if isinstance(key, SpeciesKey):
            return self._species_value(key)
        if isinstance(key, RelativeKey) and (between := self._between(key)) is not None:
            return between
        try:
            value = self.dict[key]
        except KeyError:
            from .._showcalc.unknowns import table_unknown

            unknown = table_unknown(self, key)
            if unknown is None:
                raise
            return unknown
        if _sources.has_pending(value) and _sources.from_notebook():
            _sources.used(value)  # a value fix() gave, which the notebook now uses
        return value

    def __setitem__(self, item, value):
        """Set the value for a state, by ID (coerced to `str`); converts `value`
        to `self.units` if a Quantity, or wraps it as one, if `self.units` is set

        In a ``%%kilojoule`` cell, a value that holds an unknown isn't
        stored: the entry is an unknown. `None` removes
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
                    # a plain mass or mole unit takes on the state's substance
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
        return self._holds(key)

    def _holds(self, key):
        """Whether the column has a value for an entry's key: one of its
        own, or for one point seen from another, both points' values"""
        if isinstance(key, SpeciesKey):
            return key in self.species
        if isinstance(key, RelativeKey) and self._between(key) is not None:
            return True
        return key in self.dict

    def _pop(self, key, default=None):
        """Remove an entry by its key, and return its value"""
        return (self.species if isinstance(key, SpeciesKey) else self.dict).pop(key, default)

    def _key(self, item):
        """The ID an index names: a state's ID is its text, so ``T[1]`` is
        ``T['1']``; a state and a substance, ``N[2, 'CO2']``, name the
        state's species (a :class:`SpeciesKey`)"""
        if isinstance(item, SpeciesKey):
            return item
        if isinstance(item, RelativeKey):
            return item
        if isinstance(item, tuple):
            if len(item) == 2 and self.relative:
                return RelativeKey(*item)
            if len(item) == 2:
                return species_key(*item)
            raise KeyError(f"{self.property_symbol}{list(item)}: an entry of a states column is "
                           f"a state, {self.property_symbol}[2], or a state's species, "
                           f"{self.property_symbol}[2, 'CO2']")
        return str(item)

    def _between(self, key):
        """``v['B', 'A']`` from the two points, ``v['B'] - v['A']``, when
        the column has both; ``None`` when it doesn't, and the entry is
        then what was given for it, or an unknown"""
        of, seen_from = self.dict.get(key.point), self.dict.get(key.reference)
        if of is None or seen_from is None:
            return None
        return of - seen_from

    def index_text(self, key: str | SpeciesKey) -> str:
        """How an entry's ID is written in its name, ``T[2s]``: the ID
        itself; a species', ``y[2,'CO2']``"""
        if isinstance(key, SpeciesKey):
            return f"{key.state},{key.label!r}"
        return key

    def entry_index(self, key: str | SpeciesKey) -> str:
        """An entry's index as Python code: ``1`` or ``'2s'``; a
        species', ``2, 'CO2'``; a point seen from another, ``'B', 'A'``"""
        if isinstance(key, SpeciesKey):
            return f"{_index_text(key.state)}, {key.label!r}"
        if isinstance(key, RelativeKey):
            return f"{_index_text(key.point)}, {_index_text(key.reference)}"
        return _index_text(key)

    # -- a state's species

    def _species_value(self, key):
        """``N[2, 'CO2']``: the value, filling the state's species rows
        from its fix() first, and showing them"""
        table = self.table
        if table is not None:
            table._use_species(key)
        try:
            return self.species[key]
        except KeyError:
            from .._showcalc.unknowns import table_unknown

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
    def states(self) -> list[str]:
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

    def items(self) -> list[tuple[str, Any]]:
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
    included, by ID; an open end runs to the first or last state"""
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
    if namespace is None:
        return symbol
    for name in (column.symbol, symbol):  # the nomenclature's symbol first
        if namespace.get(name) is column:
            return name
    for name, value in namespace.items():
        if value is column and not name.startswith("_"):
            return name
    return symbol


class ColumnRange:
    """A column's entries for a range of states: ``h[1:4]`` is states 1 to
    4, both included, in the table's order

    Looping over it gives the values, and a state with no value raises
    ``KeyError``, as ``h[3]`` does. ``kj.Summary`` and
    ``kj.check_solutions`` take one in place of a list of names:
    ``kj.Summary(h[1:4])`` shows ``h[1]`` to ``h[4]``.

    The enthalpies of three states of a cycle::

        h[1] = Quantity(250, "kJ/kg")
        h[2] = Quantity(420, "kJ/kg")
        h[3] = Quantity(1500, "kJ/kg")
        max(h[1:3])                       # 1500 kJ/kg
        len(h[2:])                        # 2: from state 2 to the last one
        kj.Summary(h[1:3])                # shows h[1], h[2] and h[3]

    :param column: the column
    :param states: the states' names, in order
    """

    def __init__(self, column: Column, states: Iterable[str]) -> None:
        self.column = column
        self.states = list(states)

    def __iter__(self):
        if _sources.from_notebook():
            self._used()
        return (self.column[state] for state in self.states)

    def __len__(self):
        return len(self.states)

    def items(self) -> list[tuple[str, Any]]:
        """``(state, value)`` pairs"""
        if _sources.from_notebook():
            self._used()
        return [(state, self.column[state]) for state in self.states]

    def _used(self):
        """The notebook iterates the range: its values count as used; ``Summary(h[1:4])``, iterating inside kiloJoule, doesn't"""
        _sources.used_all(self.column.dict.get(state) for state in self.states)

    def names(self, namespace: dict[str, Any] | None = None) -> list[str]:
        """The entries' names, ``["h[1]", "h['2s']", …]``

        :param namespace: where to find the column's name (Default value =
            None: its symbol)
        """
        name = _column_name(self.column, namespace)
        return [f"{name}[{self.column.entry_index(state)}]" for state in self.states]

    def __repr__(self):
        span = f"{self.states[0]} to {self.states[-1]}" if self.states else "no states"
        return f"<{self.column.property_symbol}, states {span}>"


def entry_names(variables: ColumnRange | list[str | dict[str, Quantity | str] | ColumnRange],
                namespace: dict[str, Any] | None = None) -> list[Any]:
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
    from .. import substances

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
    from .. import substances

    return substances.get("humid air")


def _parts(substance):
    """The substances a state of `substance` also holds values of: humid
    air's values are per kg of dry air (kJ/kg_a) and of water (kg_w/kg_a)"""
    from .. import substances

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
    species rows (``kj.Mixture(species=state)``)"""
    return substance is not None and getattr(substance, "species_state", None) == str(state)


def _species_gas(species, unit_system):
    """The ideal gas of a species on the formation basis, or None"""
    key = (species.id, unit_system)
    if key not in _SPECIES_GASES:
        from .. import idealgas

        try:
            _SPECIES_GASES[key] = idealgas.Properties(species, unit_system=unit_system,
                                                      convention="formation")
        except Exception as error:
            logger.debug("no ideal gas for species %s: %s", species, error)
            _SPECIES_GASES[key] = None
    return _SPECIES_GASES[key]


class SubstanceColumn(Column):
    """A :class:`QuantityTable`'s ``substance`` column: each state's
    registry substance

    A state gets its substance from, in order: setting it,
    ``states[1, 'substance'] = 'water'`` (a name, formula or property
    object); a property lookup stored in the state, ``fix()`` included;
    or else the first value whose units name one substance. Once a state
    has one, its plain values take it on (2 kg/s becomes 2 kg_water/s), and
    a value of another substance raises ``DimensionalityError``. Humid air
    holds values of dry air and water too, and its plain values stay plain.
    The table shows the column first, by the substances' names.
    """

    def __init__(self) -> None:
        super().__init__(SUBSTANCE)
        self.inferred = set()
        """States whose substance came from a value's units, which a
        property lookup may replace"""

    def set_units(self, units: str | pint.Unit | None = None, display: str | None = None) -> None:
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
#: kg_CO2/kg_P
FRACTION_COLUMNS = {"y": "kmol", "mf": "kg"}

#: The states columns that fix() fills in a mixture state's species rows,
#: besides the fractions: each species' molar mass, partial pressure, and
#: amounts (from the state's), and, for an ideal gas, its molar h, s and
#: g at the state's T and its partial pressure, on the formation basis
SPECIES_FILLED = ("y", "mf", "M", "p_i", "N", "m", "mdot", "h_molar", "s_molar", "g_molar")


class RelativeKey(str):
    """The key of one point as seen from another in a column of the
    dynamics preset, ``v['B', 'A']``: the text ``"B/A"``, which is how it
    is written in a subscript and as the table's row, with the two
    points as ``point`` and ``reference``"""

    def __new__(cls, point, reference):
        key = super().__new__(cls, f"{point}/{reference}")
        key.point = str(point)
        key.reference = str(reference)
        return key

    def __reduce__(self):
        return RelativeKey, (self.point, self.reference)


class SpeciesKey(str):
    """The key of a state's species in a states column, ``N[2, 'CO2']``: text unique to the state and substance, with both

    ``state`` is the state's ID, ``substance`` the registry substance, and
    ``label`` how the substance is written (its formula, CO2)."""

    def __new__(cls, state, substance):
        key = super().__new__(cls, f"{state}\x1f{substance.id}")
        key.state = str(state)
        key.substance = substance
        return key

    @property
    def label(self) -> str:
        return species_label(self.substance)

    def __reduce__(self):
        return SpeciesKey, (self.state, self.substance)


def species_label(substance: Substance) -> str:
    """How a species is written in an index and a row: a pure
    substance's formula (CO2, H2O), else its abbreviation (a, P)"""
    from ..units import abbreviation

    if substance.kind == "pure" and substance.formula and substance.formula.isidentifier():
        return substance.formula
    return abbreviation(substance)


def species_latex(substance: Substance) -> str:
    """A species as LaTeX: \\mathrm{CO}_{2}"""
    from ..units import _abbreviation_latex

    return _abbreviation_latex(species_label(substance))


def as_species(value: str) -> Substance | None:
    """The registry substance a species index names, or None if it names
    none: ``'CO2'``, ``'carbon dioxide'``, a Substance"""
    from .. import substances

    if isinstance(value, substances.Substance):
        return value
    if not isinstance(value, str):
        return None
    try:
        return substances.get(value, warn=False)
    except substances.UnknownSubstanceError:
        return None


def species_key(state: str | int, species: str | int | Substance) -> SpeciesKey:
    """The :class:`SpeciesKey` of ``column[state, species]``

    :raises KeyError: if `species` names no substance"""
    from .. import substances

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
