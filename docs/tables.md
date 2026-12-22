---
title: State tables
status: draft
updated: 2026-12-22
---

# State tables

A notebook keeps its states in one table, `states`, with a row per state and a column per property. `setup()` makes it, with the columns its preset names, and binds each column to its name, so `T`, `p` and `h` are the table's columns. The table is a `QuantityTable` and each column a `Column` (`kilojoule.organization`):

```python
from kilojoule import *
setup("thermo", T="degC")
water = realfluid.Properties("water")

T[1] = Quantity(50, "degC")
p[1] = Quantity(100, "kPa")
states.fix(1, water)
```

## Entries

| Write | Gives |
| --- | --- |
| `T[1] = …`, `h['2s'] = …` | sets a state's value; the ID is text, so `T[1]` is `T['1']` |
| `T[1]` | the value (in plain Python, `KeyError` if state 1 has none; in `%%showcalc`, an unknown) |
| `states[1, 'T']` | the same value |
| `1 in T` | whether state 1 has a value for T |
| `T[1] = None`, `del T[1]` | removes the value |
| `del states[1]` | removes the state from every column |

Each column has one unit, and a value is converted to it as it's stored. A temperature column holds absolute temperatures and shows them in °C or °F. `T.set_units('degF')` changes a column's unit. `states.add_property('Alt', 'ft')` adds a column and returns it.

## States and columns

| Write | Gives |
| --- | --- |
| `for state in states`, `list(states)` | the states' IDs, in order: `1`, `2`, `2s`, `3`, `10` |
| `len(states)`, `'2s' in states` | how many states there are, whether there's a state 2s |
| `states[1]` | state 1 as a dict, with its `ID`; plots take it: `Ts.plot_state(states[1])` |
| `states.columns` | the columns shown, by name: `states.columns['T']` is the T column, and `for name in states.columns` gives their names |
| `for v in h`, `list(h)`, `max(T)` | column h's values, in the table's order of states |
| `h.items()`, `h.states` | `(state, value)` pairs; the IDs of the states h has a value for |

As with a pandas Series, `in` asks about states (`1 in h`) while iterating a column gives its values.

## Ranges

A range takes states by ID, with both ends included, in the table's order:

| Write | Gives |
| --- | --- |
| `states[1:4]` | states 1 to 4 as dicts, `2s` included if the table has it |
| `states['2s':]`, `states[:3]` | from 2s to the last state; from the first to 3 |
| `h[1:4]` | column h for states 1 to 4: iterate it for the values, or give it to `Summary` and `check_solutions` |

```python
Summary(h[1:4], n_col=4)            # instead of Summary([f'h[{i}]' for i in range(1, 5)], n_col=4)
check_solutions([T[1:4], 'eta_th'])
```

An end the table doesn't have is an error. A range has no step.

## Fixing a state

`states.fix(state, source, *known, **known)` looks up a state's other properties from ones it knows. The arguments come in this order: the state, the property object, then the known properties.

| Write | Uses |
| --- | --- |
| `states.fix(2, water)` | what state 2 already has: the first pair that works, with T and p tried last |
| `states.fix(2, water, p, h)` | the p and h columns' values for state 2 |
| `states.fix(2, water, p[2], h=h[2])` | values: by their units, or by name where units can't tell (h and u) |
| `states.fix(2)` | the table's `property_source` |

Given properties are stored, and every other column the property object can look up is computed again, replacing what was there. The report shows the state's row and says which properties it used ("from $p_2$ and $h_2$"), and lists any it couldn't find, with the reason: `Not found: p₂, v₂, … (not enough known properties: T)`. A property that isn't defined at the state, such as the quality of a superheated vapor, is left empty without a note.

Another order raises `TypeError` with the call written the right way: `states.fix(12, p, x, water)` says to write `states.fix(12, water, p, x)`.

## Substances

Each state records its substance, in a `substance` column shown first. A property lookup or `fix()` sets it, or you can: `states[1, 'substance'] = 'water'`. A state's values keep its substance (kJ/kg_water), and headers show the column's unit without one (`h [kJ/kg]`). So one table holds states of different substances: in a humid-air table, condensate or spray water is a water state of its own (`states.fix('w', water, T, x=0)`), in the same `h` and `s` columns as the air. See [Substances](substances.md#units-of-a-substance).

## Showing a table

`states.display()` shows the table, `Summary()` shows it with the notebook's other values, and `states.to_pandas()` gives a DataFrame of numbers. Each column gets one number of decimal places; `states.display(decimals={"T": 1})` or `T.decimals = 1` changes it.
