"""
    _table
    ~~~~~~
    Interpolated or exact lookup in a property table stored as a
    metadata-annotated CSV. :mod:`kilojoule.tables.combustion` builds on
    it. See :class:`Table` for the file format and lookup behavior.
"""

from __future__ import annotations

import ast
import functools
import logging
import re
import warnings

import numpy as np
import pandas as pd
import pint
import pint_pandas  # noqa: F401 -- registers the "pint[...]" dtypes
from scipy.interpolate import interp1d

from kilojoule._logging import verbose_logging
from kilojoule.common import AmbiguousUnitsError
from kilojoule.units import Quantity, ureg
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

pint.set_application_registry(ureg)

logger = logging.getLogger(__name__)

header_regex = re.compile(r"^#\s?(\w*):\s?(.*)")


def _record_libraries(*names):
    """Note, for ``kj.Sources()``, the libraries that looked a value up"""
    from kilojoule.references import _sources

    for name in names:
        _sources.record_software(name, "looking up tables")


class Table:
    """Interpolated or exact lookup in a property table stored as a
    metadata-annotated CSV.

    The CSV's leading `#`-commented lines are parsed as `key: value` metadata
    (e.g. `# interpolate: True`, `# index_col: 0`, `# delimiter: ;`), and the
    first data row gives each column's units. Each column is exposed as a
    bound lookup method named after its (sanitized) symbol, e.g.
    `table.h(T=...)`. If the `interpolate` metadata key is true, lookups
    linearly interpolate one column against another; otherwise they filter
    rows by exact match (for tables of discrete states, e.g. a row per
    substance).
    """

    def __init__(self, file: Path, unit_system: str = "kSI_K", verbose: bool = False) -> None:
        """
        :param file: path to the data file
        :param unit_system: unit system used for return values -- one of 'SI_C', 'SI_K', 'English_F', 'English_R' (Default value = "kSI_K")
        :param verbose: show debug messages from this table's lookups
            (see :func:`kilojoule.debug_logging`) (Default value = False)
        """
        self.verbose = verbose
        self.file = file
        self.unit_system = unit_system
        self.parse_header()
        self.read_table()
        # Add a partially-populated lookup method for each property column in the table
        self._interp_table = self._params.get("interpolate", False)
        if isinstance(self._interp_table, str):
            self._interp_table = self._interp_table.strip().lower() == "true"
        for c in self.columns:
            col_func = functools.partial(self._property_lookup, c, verbose=self.verbose)
            setattr(self, re.sub(r"\W|^(?=\d)", "_", c), col_func)

    def parse_header(self) -> None:
        """Parse the file's leading `#`-commented lines into `self._params`

        Each `# key: value` line becomes an entry in `self._params` and is
        also set as an attribute on the instance (name-sanitized).
        """
        self._params = {}
        with open(self.file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.startswith("#"):
                    continue
                if (result := header_regex.fullmatch(line.strip())) is not None:
                    self._params[result.group(1)] = result.group(2)
        for name, val in self._params.items():
            setattr(self, re.sub(r"\W|^(?=\d)", "_", name), val)

    def read_table(self) -> None:
        """Read the CSV data (below the header comments) into `self.df` and build
        the symbol/unit lookup dictionaries

        Honors the `index_col` and `delimiter` metadata keys parsed by
        :meth:`parse_header`. The first data row is treated as each
        column's units and used to cast columns to pint-quantified dtypes
        where possible. Populates `self.symbol_to_units`,
        `self.units_to_symbol`, and `self.columns`.
        """
        index_col = self._params.get("index_col", None)
        if isinstance(index_col, str) and re.match(r"^\[?[\d,\s]*\]?$", index_col.strip()):
            index_col = ast.literal_eval(index_col.strip())
        delimiter = self._params.get("delimiter", ",")
        self.df = pd.read_csv(
            self.file,
            header=[0],
            comment="#",
            delimiter=delimiter,
            index_col=index_col,
        )
        # treat the first data row as units
        self._units = self.df.iloc[0, :].fillna("None")
        self.df = self.df.drop(0)
        for col in self.df.columns:
            u = self._units[col]
            try:
                self.df[col] = self.df[col].astype(float)
                self.df = self.df.astype({col: f"pint[{u}]"})
            except (ValueError, pint.UndefinedUnitError):
                pass

        u2s = {}
        for s, u in self._units.items():
            u2s.setdefault(u, []).append(s)
        self.symbol_to_units = dict(self._units.items())
        self.units_to_symbol = u2s
        self.columns = self.symbol_to_units.keys()

    @verbose_logging
    def _interp(
        self,
        dependent_property,
        independent_property,
        independent_value,
        df,
        verbose=False,
    ):
        """Linearly interpolate one table column against another over a (possibly
        pre-filtered) subset of rows

        :param dependent_property: symbol of the column to look up
        :param independent_property: symbol of the column to interpolate against
        :param independent_value: value of the independent property; if not
            already a Quantity, it is assumed to be in the column's units
            (with a warning)
        :param df: the (possibly filtered) dataframe to interpolate within
        :param verbose: show debug messages for this call (Default value = False)
        :returns: interpolated value of `dependent_property` as a Quantity
        """
        ind_series = df[independent_property].values.quantity.magnitude
        dep_series = df[dependent_property].values.quantity.magnitude
        ind_units = self.symbol_to_units[independent_property]
        dep_units = self.symbol_to_units[dependent_property]
        interp_func = interp1d(ind_series, dep_series)
        _record_libraries("SciPy")
        logger.debug(
            "interpolating %s against %s=%s (%s -> %s)",
            dependent_property,
            independent_property,
            independent_value,
            ind_units,
            dep_units,
        )
        if not isinstance(independent_value, Quantity):
            # if the value provided is not a Quantity, assume it is in the same units as the table
            warnings.warn(
                f"Expected {independent_property}={independent_value} to be a Quantity with units of '{ind_units}' but received a value of type {type(independent_value)}.\nConverting to a Quantity with units of '{ind_units}'...\n To remove this warning, convert the value to a Quantity before using it in this function."
            )
            independent_value = Quantity(independent_value, ind_units)
        return Quantity(
            float(interp_func(independent_value.to(ind_units).magnitude)), dep_units
        )

    def _identify_symbol(self, quant, all=False):
        """Returns the corresponding symbol associated with a quantity for the property data
        If there are multiple columns with the same units, raise an AmbiguousUnitsError
        """
        if isinstance(quant, str):
            s = self.units_to_symbol["None"]
        else:
            for u, s in self.units_to_symbol.items():
                try:
                    quant.to(u)
                    break
                except (pint.DimensionalityError, pint.UndefinedUnitError, AttributeError):
                    pass
            else:
                raise ValueError(f"no column of the table has the units of {quant}")
        if len(s) > 1 and not all:
            raise AmbiguousUnitsError(
                f"It is not possible to determine the symbol from the argument units: {quant} could be associated with any of the following symbols: {s}\nTry using the (keyword=value) syntax, i.e. "
                + " or ".join([f"func({i}={quant})" for i in s])
            )
        if all:
            return s
        else:
            return s[0]

    @verbose_logging
    def _property_lookup(self, dep_sym, *args, verbose=False, **kwargs):
        """Bound method installed for each property column.

        If the table's `interpolate` metadata is true, interpolates
        `dep_sym` against the independent property/properties given
        positionally (matched to a column by units/type) or by keyword
        (`symbol=value`); string-valued arguments filter rows by exact
        match before interpolating. If `interpolate` is false, performs an
        exact-match row lookup instead, returning `dep_sym` for the row(s)
        matching every argument. A positional string matches a row if it
        equals any of the row's text columns, so `('H2O', 'l')` picks the
        row whose formula is H2O and whose phase is l.

        :param dep_sym: symbol of the property being looked up
        :param *args: independent value(s), matched to a column by units/type
        :param verbose: show debug messages for this call (Default value = False)
        :param **kwargs: independent value(s) passed as `symbol=value` instead
        :returns: interpolated Quantity, or the matching row's value (a
            pandas Series if several rows match)
        :raises TypeError: if an exact-match lookup is given no arguments,
            or a keyword that is not a column
        :raises ValueError: if an exact-match argument matches no row
        """
        _record_libraries("pandas")
        if self._interp_table:
            df = self.df
            indep_syms = []
            indep_vals = []
            for arg in args:
                indep_syms.append(self._identify_symbol(arg))
                indep_vals.append(arg)
            for k, v in kwargs.items():
                indep_syms.append(k)
                indep_vals.append(v)
            for sym, val in zip(indep_syms, indep_vals):
                if isinstance(val, str):
                    logger.debug("filtering the table with %s == %r", sym, val)
                    df = df[df[sym] == val]
                else:
                    indep_sym = sym
                    indep_val = val
            return self._interp(dep_sym, indep_sym, indep_val, df=df, verbose=verbose)
        else:
            if not args and not kwargs:
                raise TypeError(
                    f"{dep_sym}() needs the row to look up, e.g. {dep_sym}('CO2')"
                )
            criteria = [(self._identify_symbol(arg, all=True), arg) for arg in args]
            for sym, val in kwargs.items():
                if sym not in self.df.columns:
                    raise TypeError(
                        f"{dep_sym}() got {sym}={val!r}, but the table has no "
                        f"column {sym!r}; its columns are {list(self.df.columns)}"
                    )
                criteria.append(([sym], val))
            df = self.df
            matched = []
            for syms, val in criteria:
                mask = np.zeros(len(df), dtype=bool)
                for sym in syms:
                    mask |= np.array([v == val for v in df[sym]], dtype=bool)
                if not mask.any():
                    among = f" among the rows matching {matched}" if matched else ""
                    raise ValueError(f"no row of the table matches {val!r}{among}")
                logger.debug("filtering the table with %s == %r", syms, val)
                df = df[mask]
                matched.append(val)
            result = df[dep_sym]
            self._matched = df.index  # the rows, for a subclass that tags the value
            return result if len(result) > 1 else result.iloc[0]

    def head(self, *args: Any, **kwargs: Any) -> Any:
        """Preview the first rows of the table, suppressing pint-pandas warnings

        :param *args: passed through to `pandas.DataFrame.head`
        :param **kwargs: passed through to `pandas.DataFrame.head`
        :returns: the first rows of `self.df` as a pandas DataFrame
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.df.head(*args, **kwargs)

    def __repr__(self):
        """Table name and caption from the file's header metadata, if given, else the file path"""
        name = self._params.get("name", self._params.get("Name"))
        caption = self._params.get("caption", None)
        result = ""
        if name is not None:
            result += name
        else:
            result += " " + str(self.file)
        if caption is not None:
            result += ": " + caption
        return f"{type(self)}{result}"

    def __str__(self, *args, **kwargs):
        """Full table contents as a string, via `pandas.DataFrame.to_string`"""
        return self.df.to_string()
