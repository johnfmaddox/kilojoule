"""The states table (:class:`QuantityTable`)"""

from __future__ import annotations

import pint
from IPython.display import display, HTML
import contextlib
import re
import html
import math
import numbers
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .. import organization as _package  # its settings are read where they're used, so a new value takes effect
from ..units import (
    ABSOLUTE_UNITS, Quantity, units_text, substances_of, with_substance, without_substance, lookup_substance,
)
from ..common import get_caller_namespace, AmbiguousUnitsError
from .._showcalc import unknowns as _unknowns
from .._logging import verbose_logging
from ..references import _sources
from . import logger, pd
from ._columns import (
    Column, FRACTION_COLUMNS, SUBSTANCE, SpeciesKey, SubstanceColumn, _basis, _check_fits, _column_name,
    _format_number, _fraction, _header_units, _id_range, _index_text, _is_number, _parts, _rows_define, _species_gas,
    _species_row_label, column_decimals, species_label,
)

class FixReport(str):
    """What :meth:`QuantityTable.fix` did: the state's row, with the
    properties it used and any it couldn't find

    A cell that ends with it shows it, and so does a ``%%kilojoule`` cell.
    Kept under a name, it's shown where you like::

        water = kj.realfluid.Properties("water")
        T[1] = Quantity(50, "degC")
        p[1] = Quantity(100, "kPa")
        report = kj.states.fix(1, water)
        report                            # "Fixing state 1 as water from T₁ and p₁", and state 1's row
    """

    def _repr_markdown_(self):
        return str(self)


def _is_property_source(value):
    """Whether `value` is a property object (``realfluid.Properties``, …)"""
    if value is None or isinstance(value, (Quantity, Column, QuantityTable, str, numbers.Number)):
        return False
    return type(value).__name__.endswith("Properties") or callable(getattr(value, "T", None))


def _fix_order_ok(state, source, known):
    """Whether ``fix()``'s arguments are in order"""
    if state is None or _is_property_source(state) or isinstance(state, (Quantity, Column)):
        return False
    if source is not None and not _is_property_source(source):
        return False
    return all(isinstance(item, (Quantity, Column)) for item in known)


def _lookup_method(source, name):
    """`source`'s method for the property `name`, or None for a column it
    can't look up (``mdot``) or a constant (``M``)

    Asking evaluates a constant, which isn't a use: what that records is
    dropped."""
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


class _ColumnDict(dict):
    """A table's columns by key, which also answers to each column's
    other names: its full name and the short name the nomenclature gives
    it (``names``, kept by :func:`kilojoule._setup.bind_names`). The
    keys, and so iteration, are the columns' own."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.names = {}

    def key(self, name):
        """The key of the column `name` names"""
        return self.names.get(name, name) if isinstance(name, str) else name

    def __getitem__(self, name):
        return super().__getitem__(self.key(name))

    def __contains__(self, name):
        return super().__contains__(self.key(name))

    def get(self, name, default=None):
        return super().get(self.key(name), default)

    def own(self, key, default=None):
        """The column with this key, whatever the nomenclature names: a
        preset can give one column's key to another as its symbol (``s``
        is the position under ``"dynamics"``), and the tables' own
        bookkeeping still means the first"""
        return super().get(key, default)


class _Row(dict):
    """A state's values by column, which also answers to each column's
    other names (``states[1]["temperature"]``)"""

    def __init__(self, values, columns):
        super().__init__(values)
        self._columns = columns

    def __missing__(self, name):
        key = self._columns.key(name)
        if key != name and key in self:
            return self[key]
        raise KeyError(name)


class _Columns(Mapping):
    """A table's shown columns, by name, in order"""

    def __init__(self, table):
        self._table = table

    def __getitem__(self, name):
        name = self._table.dict.key(name)
        if name in self._table._shown:
            return self._table.dict[name]
        raise KeyError(f"The table shows no column {name!r}; it shows {', '.join(self._table._shown)}")

    def __iter__(self):
        return iter(list(self._table._shown))

    def __len__(self):
        return len(self._table._shown)

    def __contains__(self, name):
        return self._table.dict.key(name) in self._table._shown

    def __repr__(self):
        return f"<columns: {', '.join(self._table._shown)}>"



def _certain_decimals(places, column, state):
    """`places`, the decimal places of a column, or fewer for an entry
    whose uncertainty reaches further left: a value in a table is rounded
    where its uncertainty is too"""
    from .. import display
    from .._uncertainty import _digits

    if places is None or not display.auto_figures:
        return places
    parts = _entry_parts(column, state)
    if parts is None:
        return places
    digits = _digits.digits_of(parts.inputs, display.uncertainty_digits, parts.entered)
    last = parts.typed if parts.typed is not None else _digits.last_place(parts.inputs, digits)
    return places if last is None else min(places, max(-last, 0))


def _entry_parts(column, state):
    """An entry's uncertainty (:class:`~kilojoule._uncertainty._digits.Parts`),
    or ``None`` for an exact one

    :param state: a state, or a species' row as text
    """
    from .._uncertainty import _core

    try:
        value = column.dict.get(state)
        if value is None:
            value = next((v for key, v in column.species.items() if str(key) == state), None)
        spread = _core.spread_of(value)
        return None if spread is None else _core.written_parts(spread)[()]
    except Exception:
        return None


#: around each part of an entry that has a style of its own, until the table's HTML is written:
#: characters pandas doesn't escape or drop
_ZONES = {"correlation_digits": ("\ue002", "\ue003"), "uncertain_digits": ("\ue000", "\ue001"),
          "uncertainty": ("\ue004", "\ue005"), "correlation_uncertainty": ("\ue006", "\ue007")}
#: around what's written under a correlation's ±
_UNDER = ("\ue008", "\ue009")


def _mark_zones(text, parts):
    """A formatted entry with its uncertain digits between the characters
    of :data:`_ZONES`"""
    from .. import display
    from .._uncertainty import _digits

    if parts is None or not isinstance(text, str) or not text.lstrip("-")[:1].isdigit():
        return text
    number, e, power = text.partition("e")
    exponent = int(power) if e else None
    return _marked(_digits.write(0.0, parts, display.uncertainty_digits, (number, exponent)).zones) + e + power


def _marked(zones):
    """A number's three zones, the uncertain ones between the characters
    of :data:`_ZONES`"""
    certain, *rest = zones
    return certain + "".join(f"{start}{piece}{end}" if piece else "" for piece, (start, end) in
                             zip(rest, (_ZONES["correlation_digits"], _ZONES["uncertain_digits"])))


def _with_uncertainty(value, parts, text, given, relative, mark):
    """An entry with its ±

    :param value: the number, in the units shown
    :param parts: its uncertainty (:func:`_entry_parts`)
    :param text: the number as the table has it without the ±: a power of
        ten in it is kept
    :param given: whether `text` has the digits it was asked to have; else
        the number is rounded where its ± is, as it is outside a table
    :param relative: whether the ± can be a percentage
    :param mark: whether to put the characters of :data:`_ZONES` around
        the parts that have a style
    """
    from .. import display
    from .._uncertainty import _digits

    number, e, power = text.partition("e")
    exponent = int(power) if e else None
    digits = display.uncertainty_digits
    place = _digits.last_place(parts.inputs, _digits.digits_of(parts.inputs, digits, parts.entered))
    if not given and place is not None:
        number, exponent = _digits.at_place(value, place, scientific=bool(e))
    shown = _digits.write(value, parts, digits, (number, exponent))
    relative = relative and display.uncertainty_form == "relative" and value != 0
    space = "\xa0" if mark else " "
    after = ""
    for role, size, error, label in (("uncertainty", parts.inputs, shown.inputs, ""),
                                     ("correlation_uncertainty", parts.correlation, shown.correlation,
                                      display.correlation_label)):
        if error:
            error = f"{_digits.percent(value, size, digits)}{space}%" if relative else error
            if label:
                error += f"{_UNDER[0]}{label}{_UNDER[1]}" if mark else f"_{label}"
            start, end = _ZONES[role] if mark else ("", "")
            after += f"{space}{start}±{space}{error}{end}"
    if shown.ends:  # an interval that isn't even about the value, in its units
        relative = False
        start, end = _ZONES["uncertainty"] if mark else ("", "")
        after = f"{space}{start}({f'{space}to{space}'.join(shown.ends)}){end}"
    number = _marked(shown.zones) if mark else shown.number
    power = "" if exponent is None else f"e{exponent:+03d}"
    return f"({number}{after}){power}" if power and not relative else number + power + after


def _zone_styles():
    """The CSS of each part of an entry that has a style of its own, for
    those whose style has any"""
    from .. import styles

    return {role: css for role in _ZONES if (css := styles.css(styles.style(role)))}


class QuantityTable:
    """A table of states: a row for each state and a column for each
    property

    ``kj.states`` is the notebook's table, made by ``kj.setup()``. An
    entry is written and read through its column: ``T[1] = Quantity(300,
    "K")``, ``h[2]``. A state's name is a number or text (``"2s"``).
    :meth:`fix` looks up a state's other properties from the ones it has,
    and :meth:`display` shows the table.

    Water at the inlet of a pump, and the work to bring it to 2 MPa with
    no change in entropy::

        water = kj.realfluid.Properties("water")
        T[1] = Quantity(50, "degC")
        p[1] = Quantity(100, "kPa")
        kj.states.fix(1, water)                                 # looks up v, u, h, s and the rest
        kj.states.fix(2, water, p=Quantity(2, "MPa"), s=s[1])   # state 2, from its p and s
        w_pump = h[1] - h[2]                                    # (-1.9222 ± 0.0039) kJ/kg_water
        kj.states.display()                                     # shows the table: a row for each state

    :param properties: the columns to start with: a list of names, with
        units from `unit_system`, or a dict of name: units (default: no
        columns; :meth:`add_property` adds them)
    :param property_source: the property object :meth:`fix` uses when it
        isn't given one
    :param unit_system: the unit system that gives a column its units
        when you don't, by name: ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"``
    :param add_to_namespace: ``True`` makes each column a name where the
        table is created; a dict puts the columns in it
    """

    column_class = Column
    """The class of the columns :meth:`add_property` makes"""

    _row_names = ("state", "states")

    @property
    def caption(self) -> str:
        """The caption :meth:`display` puts above the table: the
        ``display.table_caption`` setting"""
        return _package.default_table_caption

    def __init__(
        self,
        # properties=default_property_dict,
        properties: Sequence[str] | dict[str, str] | None = None,
        property_source: Any = None,
        unit_system: str = "kSI_C",
        add_to_namespace: bool | dict | None = None,
    ) -> None:
        self._shown = []  # the names of the columns shown, in order
        self.dict = _ColumnDict()
        self._removed = set()  # columns remove_property() took out
        # each state's species rows: the species shown, in order, and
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
    def columns(self) -> Mapping[str, Column]:
        """The columns the table shows, in order, by name:
        ``kj.states.columns["T"]`` is the T column, and ``for name in
        kj.states.columns`` gives their names"""
        return _Columns(self)

    properties = columns

    def __iter__(self):
        """The states' IDs, in order: ``for state in states``"""
        return iter(self.rows)

    def __len__(self):
        """The number of states"""
        return len(self.rows)

    def __contains__(self, state):
        """Whether the table has a state: ``'2s' in states``"""
        return str(state) in self.rows

    def add_to_namespace(self, namespace: dict[str, Any] | None = None) -> None:
        """Add table column names to local namespace as primary variables"""
        if namespace is None:
            namespace = get_caller_namespace()
        for column in self._shown:
            namespace[column] = self.dict[column]

    def add_property(
        self, property: str, units: str | pint.Unit | None = None, unit_system: str | None = None,
        add_to_namespace: bool | dict | None = None,
    ) -> Column:
        """Add a column to the table::

            kj.states.add_property("Alt", "ft")

        :param property: the column's name, as calculations write it
        :param units: the column's units (default: the unit system's for
            a name it knows)
        :param unit_system: the unit system to take the units from, by
            name: ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (default: the table's)
        :param add_to_namespace: ``True`` makes the column a name where
            this is called; a dict puts the column in it
        :returns: the column
        """
        property = self.dict.key(str(property))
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

    # -- each state's substance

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

    # -- each state's species

    def _state_substance(self, state):
        """The state's substance, or None"""
        return self.dict[SUBSTANCE].dict.get(str(state))

    def _components(self, state):
        """The components of the state's mixture, ``{Substance: y}``
        (y None for humid air's), or None for a state with no substance"""
        from ..mixtures import components_of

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
        from ..mixtures import components_of

        substance = substance or self._state_substance(key.state)
        if substance is None or _rows_define(substance, key.state):
            return  # the state's rows give its composition: any species
        try:
            parts = components_of(substance)
        except ValueError:  # another state's rows, which can't be read yet
            return
        if parts is None:
            if getattr(key.substance, "id", None) == getattr(substance, "id", None):
                return  # a pure substance's one species: N['F', 'C3H8']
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
        from ..mixtures import components_of

        try:
            fractions = components_of(source.substance)
        except ValueError as error:  # rows not given yet, or unknown
            logger.debug("species of state %s not filled: %s", state, error)
            return
        if not fractions or None in fractions.values():
            return
        # a composition from these rows: the column it's read from stays
        from ..mixtures import COMPOSITION_COLUMNS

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
        from ..mixtures import components_of

        substance = getattr(source, "substance", None)
        try:
            parts = components_of(substance) if substance is not None else None
        except ValueError:  # rows not given yet: filled once they are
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

    def remove_property(self, property: str) -> None:
        """Take a column out of the table, so it's no longer shown

        Its values are kept, and :meth:`add_property` brings it back.
        Nothing happens if the table doesn't show the column.

        A table of an ideal gas's states has no use for the quality, x::

            kj.states.remove_property("x")
            "x" in kj.states.columns          # False
            kj.states.add_property("x")       # brings it back

        :param property: the column's name
        """
        property = self.dict.key(str(property))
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
        *args: Any,
        row: str | int | None = None,
        rows: Any = None,
        dropna: bool = True,
        show: bool = True,
        transpose: bool = False,
        caption: str | bool | None = None,
        decimals: int | dict[str, int] | None = None,
        uncertainty: bool | None = None,
        **kwargs: Any,
    ) -> str:
        """Show the table, or one state's row::

            water = kj.realfluid.Properties("water")
            T[1] = Quantity(50, "degC")
            p[1] = Quantity(100, "kPa")
            kj.states.fix(1, water)
            kj.states.display()                       # every state
            kj.states.display(row=1)                  # state 1 alone, down the page
            kj.states.display(decimals={"T": 1})      # T to one decimal place
            kj.states.display(uncertainty=True)       # each value with its ±

        :param *args: passed on to :meth:`to_pandas`
        :param row: a state, to show its row alone (default: every state)
        :param rows: not used
        :param dropna: ``False`` keeps the columns that have no values
        :param show: ``False`` returns the table without showing it
        :param transpose: ``True`` puts the states across the top
        :param caption: the caption above the table; ``False`` or ``""``
            for none (default: the ``display.table_caption`` setting)
        :param decimals: decimal places: a number for every column, or a
            dict for some, such as ``{"T": 1}`` (default: each column's
            own ``decimals``, or chosen from its values). A single row is
            formatted as it is in the whole table
        :param uncertainty: whether each value has its ± after it
            (default: the ``display.table_uncertainty`` setting)
        :param **kwargs: passed on to :meth:`to_pandas`, and to pandas'
            ``DataFrame.to_html``
        :returns: the table as HTML
        """
        if uncertainty is None:
            uncertainty = _package.table_uncertainty
        zones = _zone_styles()
        df = self.to_pandas(
            *args,
            dropna=dropna,
            formatted=True,
            decimals=decimals,
            uncertainty=uncertainty,
            mark_zones=bool(zones or uncertainty),
            **kwargs,
        )

        if row is not None:
            df = pd.DataFrame(df.loc[str(row)])

        if transpose:
            df = df.transpose(**kwargs)

        # pandas shortens a long entry, which one with its ± can be
        with pd.option_context("display.max_colwidth", None) if uncertainty else contextlib.nullcontext():
            result = df.to_html(**kwargs).replace("NaN", "-")
        for role, (start, end) in _ZONES.items():
            css = zones.get(role)
            result = result.replace(start, f'<span style="{css}">' if css else "")
            result = result.replace(end, "</span>" if css else "")
        result = result.replace(_UNDER[0], "<sub>").replace(_UNDER[1], "</sub>")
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

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """The table's values as a dict of dicts::

            T[1] = Quantity(50, "degC")
            p[1] = Quantity(100, "kPa")
            values = kj.states.to_dict()
            values["p"]["1"]                  # 100 kPa
            values["T"]["1"]                  # 323.15 K: a temperature is kept as an absolute one

        :returns: each column's values by state, by the column's name
        """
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
        *args: Any,
        dropna: bool = True,
        plainstr: bool = False,
        formatted: bool = False,
        decimals: int | dict[str, int] | None = None,
        uncertainty: bool | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """The table as a pandas DataFrame of numbers, with each column's
        units in its heading

        Headings as plain text, to pick a column out by::

            T[1] = Quantity(50, "degC")
            p[1] = Quantity(100, "kPa")
            T[2] = Quantity(120, "degC")
            p[2] = Quantity(2, "MPa")
            df = kj.states.to_pandas(plainstr=True)
            list(df.columns)                  # ['T [°C]', 'p [kPa]']
            df["p [kPa]"].max()               # 2000.0, a plain number

        :param *args: not used
        :param dropna: ``False`` keeps the columns that have no values
        :param plainstr: ``True`` writes the headings as plain text,
            ``T [K]``, not as LaTeX
        :param formatted: ``True`` gives text as the table shows it: each
            column to a fixed number of decimal places, and ``-`` for a
            missing value
        :param decimals: with `formatted`, the decimal places, as
            :meth:`display` takes them
        :param uncertainty: with `formatted`, whether each value has its ±
            after it (default: the ``display.table_uncertainty`` setting)
        :param **kwargs: not used
        :returns: the DataFrame, its rows in the states' order
        """
        data = self.to_dict()
        # each state's species rows, under the state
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
        if len(df):
            _sources.record_software("pandas", "tables")
        # Note to self: delaying the import of `display.to_latex()` until the .to_pandas()
        # method is called avoids a circular import race condition...but the library should
        # probably be restructured so this isn't needed
        from ..display import to_latex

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
            df = self._format_columns(df, decimals, mark_zones=kwargs.get("mark_zones", False),
                                      uncertainty=_package.table_uncertainty if uncertainty is None else uncertainty)
        df.index = df.index.map(str)
        headers = {}
        for prop in df.keys():
            shown = _header_units(self.dict[prop].shown_units)
            if shown is None:
                continue
            # the column's symbol by the nomenclature in effect
            name = getattr(self.dict[prop], "full_name", None) or prop
            if plainstr:
                headers[prop] = f"{self.dict[prop].symbol} [{Quantity(1, shown).units:~P}]"
            else:
                headers[prop] = f"${to_latex(name)}$ [{units_text(shown)}]"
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

    def _format_columns(self, df, decimals=None, mark_zones=False, uncertainty=False):
        """Turn each column of a magnitudes-only DataFrame (keyed by property
        symbol, as built inside :meth:`to_pandas`) into display strings with
        a fixed number of decimal places per column

        :param df: DataFrame of magnitudes, one column per property
        :param decimals: an int for every column, a dict of per-column ints,
            or `None` (see :meth:`display`)
        :param mark_zones: mark the parts of each entry that have a style
        :param uncertainty: write each entry with its ±
        :returns: a new DataFrame of strings
        """
        from .. import display
        from .._uncertainty import _check

        formatted = {}
        for prop in df.columns:
            values = df[prop].tolist()
            if isinstance(decimals, dict):
                places = decimals.get(prop, self.dict[prop].decimals)
            elif decimals is not None:
                places = decimals
            else:
                places = self.dict[prop].decimals
            given = places is not None or not display.auto_figures
            if places is None:
                places = column_decimals(values)
            formatted[prop] = [
                _format_number(v, _certain_decimals(places, self.dict[prop], state), _package.table_sig_figs)
                for state, v in zip(df.index, values)
            ]
            if not (mark_zones or uncertainty):
                continue
            relative = uncertainty and str(self.dict[prop].shown_units) not in ABSOLUTE_UNITS
            for i, (state, value, text) in enumerate(zip(df.index, values, formatted[prop])):
                parts = _entry_parts(self.dict[prop], state)
                if (uncertainty and parts is not None and (parts.inputs > 0 or parts.correlation > 0 or parts.ends)
                        and _is_number(value) and math.isfinite(value)):
                    formatted[prop][i] = _with_uncertainty(float(value), parts, text, given, relative, mark_zones)
                    _check.warn(self.dict[prop].dict.get(state), f"{prop}[{state}]")
                elif mark_zones:
                    formatted[prop][i] = _mark_zones(text, parts)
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
    def fix(self, state: str | int | None = None, source: Any = None, *known: Column | Quantity,
            **known_by_name: Quantity | float) -> FixReport:
        """Fix a state: look up its other properties from the ones it
        has::

            kj.states.fix(2, water)                # from what state 2 has
            kj.states.fix(2, water, p, h)          # from its p and h entries
            kj.states.fix(2, water, p[2], h=h[2])  # from values: by their units, or by name

        The properties given are stored, and every other column the
        property object can look up is filled in, replacing what was
        there. The arguments come in this order: the state, the property
        object, then what's known.

        :param state: the state's name
        :param source: the property object to look them up with, such as
            ``water`` (default: the one the table was given when it was
            made)
        :param *known: what's known: columns (``p``) or values with units
            (``p[2]``)
        :param **known_by_name: what's known, by name (``h=h[2]``)
        :returns: a report of what it did: the state's row, with the
            properties it used and any it couldn't find
        :raises TypeError: for arguments in another order; the message
            has the call written the right way
        """
        from ..display import numeric_to_string, to_latex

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
            # as for any property lookup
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
            column = self.dict.get(prop)
            name = getattr(column, "full_name", None) or prop
            return "$" + to_latex(f"{name}[{_index_text(state)}]") + "$"

        failed = {}
        if given:
            head = (f"Fixing state ${state}$ as {fluid} at "
                    + ", ".join(f"{entry(key)[:-1]}={numeric_to_string(val)}$"
                                for key, val in given.items())
                    + "\n")
            for prop, value in given.items():
                self.__setitem__([state, prop], value)
            given_keys = {self.dict.key(name) for name in given}
            for col in [c for c in self._shown if c not in given_keys and c != SUBSTANCE]:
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
        in the states table only"""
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
    def rows(self) -> list[str]:
        """The names of the states the table has, in order: ``"2"`` comes
        before ``"10"``"""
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
          included, in the table's order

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
                return _Row(state_dict, self.dict)
            elif len_var == 2:
                state = str(key[0])
                property = self.dict.key(str(key[1]))
                column = self.dict[property]
                try:
                    value = column.dict[state]
                    if _sources.has_pending(value) and _sources.from_notebook():
                        _sources.used(value)
                    return value
                except KeyError:
                    # in a %%kilojoule cell, an unknown (see Column)
                    from .._showcalc.unknowns import table_unknown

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
            return _Row(state_dict, self.dict)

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
                property = self.dict.key(str(index[1]))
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

    def _repr_html_(self):
        """The table, as :meth:`display` shows it, for a cell that ends
        with it; ``None`` when there's nothing in it, so the cell shows
        its `repr` and not an empty table"""
        table = self.display(show=False)
        return table if "<td" in table else None

    def __repr__(self):
        """`<kilojoule.QuantityTable: 3 states>`"""
        one, several = self._row_names
        count = len(self)
        rows = f"{count} {one if count == 1 else several}" if count else f"no {several} yet"
        return f"<kilojoule.{type(self).__name__}: {rows}>"

    def __str__(self, *args, **kwargs):
        """Plain-text table via `to_pandas(plainstr=True, formatted=True).to_string()`"""
        if not len(self):
            return f"No {self._row_names[1]} yet"
        return self.to_pandas(
            *args, plainstr=True, formatted=True, **kwargs
        ).to_string()

PATH = "path"
"""The name of a :class:`ProcessTable`'s column of paths"""

_SEPARATOR = "-"
