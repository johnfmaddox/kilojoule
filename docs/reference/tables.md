---
title: States and processes
updated: 2026-12-27
---

# States and processes

The two tables `kj.setup()` makes, and the columns a notebook reads and writes them through. [State and process tables](../tables.md) is the guide.

## The states table

`kj.states` is the notebook's states table, a `QuantityTable`. `T[1] = ...` writes an entry through a column, and `kj.states.fix(1, water)` looks up the rest of a state.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.states` | the notebook's states table | [States and columns](../tables.md#states-and-columns) |
| `kj.states.fix()` | looks up a state's other properties from the ones it has | [Fixing a state](../tables.md#fixing-a-state) |
| `kj.states.display()` | shows the table | [Showing a table](../tables.md#showing-a-table) |
| `kj.states.add_property()` | adds a column of your own | [Setting up a notebook](../setup.md#presets) |
| `kj.states.to_pandas()` | the table as a DataFrame of numbers | [Showing a table](../tables.md#showing-a-table) |
| `kj.QuantityTable` | the class, for a second table | |

```{eval-rst}
.. autoclass:: kilojoule.QuantityTable
   :members: fix, display, add_property, remove_property, to_pandas, to_dict, states, columns, caption

.. autoclass:: kilojoule.organization.FixReport
```

## The processes table

`kj.processes` is the notebook's processes table, a `ProcessTable`. Its entries are named by the states a process joins: `q[2, 3]` is the heat for the process from state 2 to state 3.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.processes` | the notebook's processes table | [Processes](../tables.md#processes) |
| `kj.processes.add()` | adds a process, or says which states and path it has | [Processes](../tables.md#processes) |
| `kj.processes.display()` | shows the table | [Showing the table](../tables.md#showing-the-table) |
| `kj.ProcessTable` | the class, for a second table | |

```{eval-rst}
.. autoclass:: kilojoule.ProcessTable
   :members: add, display, add_property, refresh, clear, streams, state_ids, reaction, processes, to_pandas, to_dict
```

## Columns

A column is a name you index: `h[1]` is the enthalpy of state 1, and `h[1:4]` the entries for states 1 to 4. `from kilojoule.symbols import *` brings every column into the notebook, and each is on `kj` too (`kj.h`). Which columns a table shows depends on the preset given to `kj.setup()`.

```{eval-rst}
.. autoclass:: kilojoule.organization.Column
   :members: set_units

.. autoclass:: kilojoule.organization.ColumnRange

.. autoclass:: kilojoule.organization.ProcessColumn
   :members: net, cycle

.. autoclass:: kilojoule.organization.DifferenceColumn

.. autoclass:: kilojoule.organization.FlowColumn
```

### Of a state

| Names | What they hold |
| --- | --- |
| `T`, `p`, `v`, `density` | temperature, pressure, specific volume, density |
| `u`, `h`, `s` | specific internal energy, enthalpy and entropy |
| `g` | specific Gibbs function. It's on `kj` only (`kj.g`), since a notebook often names gravity `g` |
| `x`, `phase` | quality, and the phase by name |
| `c_p`, `c_v`, `gamma`, `k` | specific heats, their ratio, and thermal conductivity |
| `m`, `mdot` | mass and mass flow rate |
| `Vol`, `volume`, `Vdot`, `Vel` | volume (two names), volume flow rate, and velocity |
| `phi`, `psi` | specific exergy, and specific flow exergy. In a humid-air notebook `phi` is the relative humidity, as `rel_hum` is |
| `X`, `Xdot` | exergy, and its rate |
| `M`, `R`, `N` | molar mass, specific gas constant, and amount in moles |
| `h_molar`, `s_molar`, `g_molar` | enthalpy, entropy and Gibbs function per mole |
| `y`, `mf`, `p_i` | of a species in a mixture: mole fraction, mass fraction and partial pressure |

### Of humid air

| Names | What they hold |
| --- | --- |
| `omega`, `rel_hum` | humidity ratio, and relative humidity |
| `T_wb`, `T_dp` | wet-bulb and dew-point temperatures |
| `p_w` | partial pressure of the water vapor |
| `m_a`, `m_w`, `mdot_a`, `mdot_w` | mass and mass flow rate of the dry air, and of the water |

### Of a process

| Names | What they hold |
| --- | --- |
| `q`, `w` | heat and work per unit mass |
| `Q`, `W` | heat and work |
| `Qdot`, `Wdot` | rates of heat and work |
| `Delta_T`, `Delta_h`, `Delta_s`, … | the change in a state's column over the process: `Delta_h[1, 2]` is `h[2] - h[1]` |
| `Delta_H`, `Delta_S`, `Delta_U`, `Delta_G`, and each with `dot` | the change weighted by each state's amount: mass times specific enthalpy out, less the same in |
| `H_in`, `H_out`, `Hdot_in`, `Hdot_out` | the enthalpy the inlets carry in, and the outlets carry out |

Every column of a state has its `Delta_` column:

`Delta_N`, `Delta_T`, `Delta_T_dp`, `Delta_T_wb`, `Delta_Vdot`, `Delta_Vel`, `Delta_Vol`, `Delta_X`, `Delta_Xdot`, `Delta_density`, `Delta_g`, `Delta_g_molar`, `Delta_h`, `Delta_h_molar`, `Delta_k`, `Delta_m`, `Delta_m_a`, `Delta_m_w`, `Delta_mdot`, `Delta_mdot_a`, `Delta_mdot_w`, `Delta_omega`, `Delta_p`, `Delta_p_w`, `Delta_phi`, `Delta_psi`, `Delta_s`, `Delta_s_molar`, `Delta_u`, `Delta_v`, `Delta_volume`.

The amount-weighted ones are `Delta_G`, `Delta_Gdot`, `Delta_H`, `Delta_Hdot`, `Delta_S`, `Delta_Sdot`, `Delta_U` and `Delta_Udot`.
