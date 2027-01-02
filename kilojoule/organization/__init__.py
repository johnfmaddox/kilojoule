"""
    organization
    ~~~~~~~~~~~~
    Storage and tabular display for sets of thermodynamic states. See
    :class:`QuantityTable` for the main entry point, backed by a
    :class:`Column` per property column.
"""

from .._lazy import LazyModule
import logging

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

table_uncertainty = False
"""Whether each value in a displayed :class:`QuantityTable` has its ± after
it."""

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


# ---------------------------------------------------------------- processes

default_process_caption = "Processes"
"""Caption shown above a :meth:`ProcessTable.display` table"""


#: the names of the columns of every :class:`ProcessTable`, so a name
#: such as ``q[2,3]`` is written with an arrow wherever it's shown
process_symbols = set()

# The code is in the modules beside this one; every name is still reached here.
from ._columns import (
    column_decimals, _format_number, Column, ColumnRange, entry_names, SUBSTANCE, _rows_define, SubstanceColumn,
    FRACTION_COLUMNS, SPECIES_FILLED, SpeciesKey, species_label, species_latex, as_species, species_key,
)
from ._states import FixReport, QuantityTable, PATH
from ._processes import (
    process_id, process_states, _mixture_name, ProcessColumn, DIFFERENCE_PREFIX, _difference_units, has_difference,
    weighted, species_terms, species_sum, DifferenceColumn, FlowColumn, PathColumn, ProcessRow, ProcessTable,
)

__all__ = [
    "as_species", "Column", "column_decimals", "ColumnRange", "default_process_caption", "default_property_dict",
    "default_table_caption", "DIFFERENCE_PREFIX", "DifferenceColumn", "entry_names", "FixReport", "FlowColumn",
    "FRACTION_COLUMNS", "has_difference", "PATH", "PathColumn", "process_id", "process_states", "process_symbols",
    "ProcessColumn", "ProcessRow", "ProcessTable", "QuantityTable", "SPECIES_FILLED", "species_key",
    "species_label", "species_latex", "species_sum", "species_terms", "SpeciesKey", "SUBSTANCE", "SubstanceColumn",
    "table_max_decimals", "table_sig_figs", "table_uncertainty", "weighted",
]
