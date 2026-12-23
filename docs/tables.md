---
title: State and process tables
status: draft
updated: 2026-12-22
---

# State and process tables

A notebook keeps its states in one table, `kj.states`, with a row per state and a column per property. `kj.setup()` gives it the columns its preset names, and `from kilojoule.symbols import *` binds each column to its name, so `T`, `p` and `h` are the table's columns. The table is a `QuantityTable` and each column a `Column` (`kilojoule.organization`):

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")
water = kj.realfluid.Properties("water")

T[1] = Quantity(50, "degC")
p[1] = Quantity(100, "kPa")
kj.states.fix(1, water)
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

Each column has one unit, and a value is converted to it as it's stored. A temperature column holds absolute temperatures and shows them in °C or °F. `T.set_units('degF')` changes a column's unit. `kj.states.add_property('Alt', 'ft')` adds a column and returns it.

## States and columns

| Write | Gives |
| --- | --- |
| `for state in states`, `list(states)` | the states' IDs, in order: `1`, `2`, `2s`, `3`, `10` |
| `len(states)`, `'2s' in states` | how many states there are, whether there's a state 2s |
| `states[1]` | state 1 as a dict, with its `ID`; plots take it: `Ts.plot_state(states[1])` |
| `kj.states.columns` | the columns shown, by name: `kj.states.columns['T']` is the T column, and `for name in states.columns` gives their names |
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
kj.Summary(h[1:4], n_col=4)            # instead of kj.Summary([f'h[{i}]' for i in range(1, 5)], n_col=4)
kj.check_solutions([T[1:4], 'eta_th'])
```

An end the table doesn't have is an error. A range has no step.

## Fixing a state

`kj.states.fix(state, source, *known, **known)` looks up a state's other properties from ones it knows. The arguments come in this order: the state, the property object, then the known properties.

| Write | Uses |
| --- | --- |
| `kj.states.fix(2, water)` | what state 2 already has: the first pair that works, with T and p tried last |
| `kj.states.fix(2, water, p, h)` | the p and h columns' values for state 2 |
| `kj.states.fix(2, water, p[2], h=h[2])` | values: by their units, or by name where units can't tell (h and u) |
| `kj.states.fix(2)` | the table's `property_source` |

Given properties are stored, and every other column the property object can look up is computed again, replacing what was there. The report shows the state's row and says which properties it used ("from $p_2$ and $h_2$"), and lists any it couldn't find, with the reason: `Not found: p₂, v₂, … (not enough known properties: T)`. A property that isn't defined at the state, such as the quality of a superheated vapor, is left empty without a note.

Another order raises `TypeError` with the call written the right way: `kj.states.fix(12, p, x, water)` says to write `kj.states.fix(12, water, p, x)`.

## Substances

Each state records its substance, in a `substance` column shown first. A property lookup or `fix()` sets it, or you can: `states[1, 'substance'] = 'water'`. A state's values keep its substance (kJ/kg_water), and headers show the column's unit without one (`h [kJ/kg]`). So one table holds states of different substances: in a humid-air table, condensate or spray water is a water state of its own (`kj.states.fix('w', water, T, x=0)`), in the same `h` and `s` columns as the air. See [Substances](substances.md#units-of-a-substance).

## Showing a table

`kj.states.display()` shows the table, `kj.Summary()` shows it with the notebook's other values, and `kj.states.to_pandas()` gives a DataFrame of numbers. Each column gets one number of decimal places; `kj.states.display(decimals={"T": 1})` or `T.decimals = 1` changes it.

## Processes

A second table, `kj.processes`, holds what happens between states: heat transfer and work, a row per process. `kj.setup("thermo")` and `kj.setup("humid air")` give it the columns `q` and `w` (per unit mass), `Q` and `W`, and `Qdot` and `Wdot`, bound to those names as the state columns are. Other presets show none, but any column appears once it gets a value.

```python
q[2, 3] = u[3] - u[2]            # process 2→3, shown as q₂→₃
w[1, 2] = u[1] - u[2]
Wdot['comp'] = mdot[1]*(h[1] - h[2])   # a process named for its equipment
```

| Write | Gives |
| --- | --- |
| `q[2, 3]`, `q['2-3']` | process 2→3's value; its ID is `'2-3'` |
| `Wdot['comp']` | a process named for its equipment |
| `processes[2, 3]` | the process as a dict, with its `ID` |
| `processes[2, 3, 'q']`, `processes['comp', 'Wdot']` | one entry |
| `processes[2, 3, 'path'] = 'isentropic'` | how the process goes, for plots |
| `kj.processes.add('comp', 1, 2)` | gives a named process its first and last states |
| `(2, 3) in q`, `list(q)`, `q.items()` | as for a state column, in the table's order |
| `q[:]` | every process the column has, for `Summary` and `check_solutions` |

A process table has no substance column: its values keep the units they come with (kJ/kg_a from air's enthalpies). It has no ranges either, other than `q[:]`.

In `%%showcalc`, `q[2, 3]` is written $q_{2\to3}$, a process that isn't in the table is an unknown as a missing state's value is, and an undefined name used with two states, `Qdot_loss[2, 3] = …`, adds a column to `processes` (D6). A name that starts like a column the table shows, `q_in` or `w_net`, takes that column's units when it's an unknown.

### Changes in state properties

With `kj.setup("thermo")`, the table also has a `Delta_` column for each states column with units: `Delta_h[2, 3]` is `h[3] - h[2]`. It's filled in for each of the table's processes whose two states both have the property, and worked out again each time it's read or shown, so it follows the states, as `fix()` fills in what it can look up. A temperature's change is in Δ°C (Δ°F) when temperatures are shown in °C (°F), else in K (°R). Dimensionless columns (`x`, `phase`, `y`, `mf`, `gamma`) have none, and neither do a substance's constants (`M`, `R`, `c_v`, `c_p`).

```python
w[1, 2] = u[1] - u[2]
Delta_u[1, 2]                  # u[2] - u[1], from the states
q[2, 3] = Delta_u[2, 3] + w[2, 3]
kj.processes.add(3, 4)            # a process with no heat or work, for its Δ columns
```

A value set by hand, `Delta_u[3, 4] = q[3, 4] - w[3, 4]`, is kept until both states have u; then their difference replaces it. Reading `Delta_h[1, 3]` gives the difference for any two states, but only the table's processes are shown. Other presets have the same columns, empty unless you set them.

### Net sums

`q.net(1, 2, 3, 4)` adds a column's entries around a cycle, from the first state back to it: q₁→₂ + q₂→₃ + q₃→₄ + q₄→₁. The entries keep their signs, so give heat transfer out and work in as negative values. A process with no entry adds nothing. `%%showcalc` writes the sum out, with a 0 for each process that has no entry, so a wrong sign shows:

```python
w_net = w.net(1, 2, 3, 4)
```

$$w_{\mathrm{net}} = w_{1\to2} + w_{2\to3} + w_{3\to4} + w_{4\to1} = -250\ \mathrm{kJ/kg} + 0 + 600\ \mathrm{kJ/kg} + 0 = 350\ \mathrm{kJ/kg}$$

### Plotting a process

A plot draws a process from its states: `Ts.plot_process(processes[2, 3])` is `Ts.plot_process(states[2], states[3])`, along the process's path if it has one. Without one, the path comes from the states, as it does for two states: a property that's the same at both (`p[3] = p[2]`) is held constant, and two states with the same entropy (`s[2] = s[1]`) are joined by an isentropic line. A named process needs its states first, from `kj.processes.add('comp', 1, 2)`.

Set the path next to the process's analysis: in `%%showcalc`, `processes[1, 2, 'path'] = 'isentropic'` shows as path<sub>1→2</sub> = isentropic.

### Showing the table

`kj.processes.display()` shows it, with processes as $1\to2$ and the `path` column first. `kj.Summary()` shows it after the states table, once it has a process.

