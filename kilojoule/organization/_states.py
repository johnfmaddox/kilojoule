"""The states table (:class:`QuantityTable`)"""

import pint
from IPython.display import display, HTML
import re
import html
import numbers
from collections import Counter, defaultdict
from collections.abc import Mapping

from .. import organization as _package  # its settings are read where they're used, so a new value takes effect
from ..units import Quantity, units_text, substances_of, with_substance, without_substance, lookup_substance
from ..common import get_caller_namespace, AmbiguousUnitsError
from .._showcalc import unknowns as _unknowns
from .._logging import verbose_logging
from ..references import _sources
from . import logger, pd
from ._columns import (
    Column, FRACTION_COLUMNS, SUBSTANCE, SpeciesKey, SubstanceColumn, _basis, _check_fits, _column_name,
    _format_number, _fraction, _header_units, _id_range, _index_text, _parts, _rows_define, _species_gas,
    _species_row_label, column_decimals, species_label,
)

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
        return _package.default_table_caption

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
            explicit units -- by name: ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (Default value = "kSI_C")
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
        :param unit_system: unit system to infer units from if `units` is not given -- by name: ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (Default value = None, falls back to `self.unit_system`)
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
        from ..mixtures import components_of

        try:
            fractions = components_of(source.substance)
        except ValueError as error:  # rows not given yet, or unknown (D64)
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
                _format_number(v, places, _package.table_sig_figs) for v in values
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

PATH = "path"
"""The name of a :class:`ProcessTable`'s column of paths"""

_SEPARATOR = "-"
