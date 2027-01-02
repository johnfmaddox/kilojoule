"""What a student's notebook holds when it has run, collected in its own kernel by the cell :func:`check_submissions
<kilojoule.rubric._check.check_submissions>` adds at the end

The cell is ``import kilojoule.rubric._collect as _kj_check;
_kj_check.collected(globals())``. Its result shows as one output of the
type :data:`MIME`, which the checker reads back: every name bound to a
quantity, a number or an array of numbers, and every entry of the
notebook's states, processes and other quantity tables (``T[2]``,
``q[2, 3]``), each with :func:`~kilojoule.display._records.value_record`'s
record of its value (its magnitude in base units, the base units and the
units shown).

Left out: names starting with ``_`` (IPython's ``_``, ``_3``, ``In``'s
helpers, the cell's own), modules, functions, classes, and the objects a
library import put there unchanged (``from kilojoule.symbols import *``
gives ``pi`` and the property columns' names; a student's own ``g = 9.81``
is theirs, so it's kept).
"""

from __future__ import annotations

import ast
import sys
import types
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..organization._columns import Column
    from ..organization._processes import ProcessColumn

#: the output's MIME type
MIME = "application/vnd.kilojoule.check+json"
#: an array with more elements than this is recorded by its shape only
MAX_ELEMENTS = 10000
SCHEMA = 1


class Collected:
    """The values collected, shown as one :data:`MIME` output"""

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    def _repr_mimebundle_(self, include=None, exclude=None):
        n = len(self.data["values"])
        return {MIME: self.data, "text/plain": f"kiloJoule check: {n} values collected"}


def _library_objects() -> dict:
    """``id(object) -> name`` of what the star imports and ``kj`` give,
    so a name still bound to the library's own object is left out"""
    found = {}
    for module_name in ("kilojoule.symbols", "kilojoule", "kilojoule.units", "math", "numpy"):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for name in dir(module):
            try:
                found[id(getattr(module, name))] = name
            except Exception:
                continue
    return found


def entry_label(name: str, column: Column | ProcessColumn, key: str) -> str:
    """A table entry's name as code writes it, the same however it was
    indexed: ``T[2]`` for ``T['2']``, ``q[2, 3]`` for ``q['2-3']``,
    ``T['2s']``"""
    text = f"{name}[{column.entry_index(key)}]"
    try:
        return ast.unparse(ast.parse(text, mode="eval").body)
    except SyntaxError:
        return text


def _record(value):
    """:func:`~kilojoule.display._records.value_record`'s record of `value`, with an array too large
    to keep recorded by its shape"""
    import numpy as np

    from ..display._records import value_record

    size = getattr(value, "size", None)
    if size is None and hasattr(value, "magnitude"):
        size = getattr(value.magnitude, "size", None)
    if isinstance(size, (int, np.integer)) and size > MAX_ELEMENTS:
        shape = getattr(value, "shape", None)
        return {"too_large": True, "shape": list(shape) if shape is not None else None}
    return value_record(value)


def collect(namespace: dict[str, Any]) -> dict:
    """``{"values": {name: record}, "tables": {label: table name},
    "skipped": [...]}`` for a namespace"""
    from ..organization import Column, QuantityTable

    library = _library_objects()
    values, tables, skipped = {}, {}, []

    def column_entries(name, column):
        for key in list(column.dict) + list(getattr(column, "species", {})):
            store = column.dict if key in column.dict else column.species
            try:
                record = _record(store[key])
            except Exception:
                record = None
            if record is None:
                continue
            label = entry_label(name, column, key)
            values.setdefault(label, record)
            tables.setdefault(label, name)

    columns_seen = set()
    for name, value in list(namespace.items()):
        if name.startswith("_") or isinstance(value, (types.ModuleType, types.FunctionType,
                                                       types.BuiltinFunctionType, type)):
            continue
        if isinstance(value, Column):
            columns_seen.add(id(value))
            column_entries(name, value)
            continue
        if isinstance(value, QuantityTable):
            continue
        if library.get(id(value)) == name:
            continue
        try:
            record = _record(value)
        except Exception as err:  # a student's object whose conversion fails
            skipped.append(f"{name}: {type(err).__name__}")
            continue
        if record is not None:
            values[name] = record
    # a table's columns no name is bound to: by the table's column names
    for value in list(namespace.values()):
        if isinstance(value, QuantityTable):
            for name, column in value.dict.items():
                if isinstance(column, Column) and id(column) not in columns_seen:
                    columns_seen.add(id(column))
                    column_entries(str(name), column)
    return {"values": values, "tables": tables, "skipped": skipped}


def collected(namespace: dict[str, Any]) -> Collected:
    """The check cell's result: what `namespace` holds, as one output"""
    try:
        data = collect(namespace)
    except Exception as err:  # never lose the run to the collector
        data = {"values": {}, "tables": {}, "skipped": [], "error": f"{type(err).__name__}: {err}"}
    data["schema"] = SCHEMA
    return Collected(data)
