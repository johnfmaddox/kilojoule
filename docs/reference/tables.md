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

Each column has a full name, and a short name that is its symbol in the [nomenclature](../nomenclature.md). Both are names for the same column: `kj.temperature is kj.T`. The short names below are kiloJoule's defaults; a course's nomenclature can change them.

| Full name | Short name | What it holds |
| --- | --- | --- |
| `temperature` | `T` | temperature |
| `pressure` | `p` | pressure |
| `specific_volume` | `v` | specific volume |
| `density` | `rho` | density |
| `specific_internal_energy` | `u` | specific internal energy |
| `specific_enthalpy` | `h` | specific enthalpy |
| `specific_entropy` | `s` | specific entropy |
| `specific_gibbs_energy` | `g` | specific Gibbs function. The short name is on `kj` only (`kj.g`), since a notebook often names gravity `g` |
| `quality` | `x` | quality |
| `phase` | `phase` | the phase, by name |
| `isobaric_specific_heat` | `c_p` | specific heat at constant pressure |
| `isochoric_specific_heat` | `c_v` | specific heat at constant volume |
| `heat_capacity_ratio` | `gamma` | ratio of specific heats |
| `thermal_conductivity` | `k` | thermal conductivity |
| `mass` | `m` | mass |
| `mass_flow_rate` | `mdot` | mass flow rate |
| `volume` | `Vol` | volume |
| `volumetric_flow_rate` | `Vdot` | volume flow rate |
| `velocity` | `Vel` | velocity |
| `specific_exergy` | `phi` | specific exergy. In a humid-air notebook `phi` is the relative humidity |
| `specific_flow_exergy` | `psi` | specific flow exergy |
| `exergy` | `X` | exergy |
| `exergy_rate` | `Xdot` | rate of exergy |
| `molar_mass` | `M` | molar mass |
| `specific_gas_constant` | `R` | specific gas constant |
| `amount` | `N` | amount in moles |
| `molar_enthalpy` | `h_molar` | enthalpy per mole |
| `molar_entropy` | `s_molar` | entropy per mole |
| `molar_gibbs_energy` | `g_molar` | Gibbs function per mole |
| `mole_fraction` | `y` | mole fraction of a species in a mixture |
| `mass_fraction` | `mf` | mass fraction of a species |
| `partial_pressure` | `p_i` | partial pressure of a species |

### Of humid air

| Full name | Short name | What it holds |
| --- | --- | --- |
| `humidity_ratio` | `omega` | humidity ratio |
| `relative_humidity` | `phi`, `rel_hum` | relative humidity; `phi` in a humid-air notebook |
| `wet_bulb_temperature` | `T_wb` | wet-bulb temperature |
| `dew_point_temperature` | `T_dp` | dew-point temperature |
| `water_vapor_pressure` | `p_w` | partial pressure of the water vapor |
| `dry_air_mass` | `m_a` | mass of the dry air |
| `water_mass` | `m_w` | mass of the water |
| `dry_air_mass_flow_rate` | `mdot_a` | mass flow rate of the dry air |
| `water_mass_flow_rate` | `mdot_w` | mass flow rate of the water |

### Of a process

| Full name | Short name | What it holds |
| --- | --- | --- |
| `specific_heat_transfer` | `q` | heat transfer per unit mass |
| `specific_work` | `w` | work per unit mass |
| `heat_transfer` | `Q` | heat transfer |
| `work` | `W` | work |
| `heat_transfer_rate` | `Qdot` | rate of heat transfer |
| `power` | `Wdot` | power |
| `Delta_internal_energy` | `Delta_U` | change in internal energy: each state's mass times its `u`, out less in |
| `Delta_enthalpy` | `Delta_H` | change in enthalpy, weighted the same way |
| `Delta_entropy` | `Delta_S` | change in entropy |
| `Delta_gibbs_energy` | `Delta_G` | change in Gibbs function |
| `Delta_internal_energy_rate` | `Delta_Udot` | rate of change in internal energy, weighted by each state's mass flow rate |
| `Delta_enthalpy_rate` | `Delta_Hdot` | rate of change in enthalpy |
| `Delta_entropy_rate` | `Delta_Sdot` | rate of change in entropy |
| `Delta_gibbs_energy_rate` | `Delta_Gdot` | rate of change in Gibbs function |
| `enthalpy_in` | `H_in` | enthalpy the inlets carry in |
| `enthalpy_out` | `H_out` | enthalpy the outlets carry out |
| `enthalpy_rate_in` | `Hdot_in` | rate of enthalpy in |
| `enthalpy_rate_out` | `Hdot_out` | rate of enthalpy out |

Every column of a state that has units has its `Delta_` column, the change over the process: `Delta_specific_enthalpy[1, 2]`, or `Delta_h[1, 2]`, is `h[2] - h[1]`.

| Full name | Short name | Change in |
| --- | --- | --- |
| `Delta_temperature` | `Delta_T` | temperature |
| `Delta_pressure` | `Delta_p` | pressure |
| `Delta_specific_volume` | `Delta_v` | specific volume |
| `Delta_specific_internal_energy` | `Delta_u` | specific internal energy |
| `Delta_specific_enthalpy` | `Delta_h` | specific enthalpy |
| `Delta_specific_entropy` | `Delta_s` | specific entropy |
| `Delta_mass` | `Delta_m` | mass |
| `Delta_mass_flow_rate` | `Delta_mdot` | mass flow rate |
| `Delta_volume` | `Delta_Vol` | volume |
| `Delta_volumetric_flow_rate` | `Delta_Vdot` | volume flow rate |
| `Delta_velocity` | `Delta_Vel` | velocity |
| `Delta_exergy` | `Delta_X` | exergy |
| `Delta_exergy_rate` | `Delta_Xdot` | rate of exergy |
| `Delta_specific_exergy` | `Delta_phi` | specific exergy |
| `Delta_specific_flow_exergy` | `Delta_psi` | specific flow exergy |
| `Delta_amount` | `Delta_N` | amount in moles |
| `Delta_dry_air_mass` | `Delta_m_a` | mass of the dry air |
| `Delta_water_mass` | `Delta_m_w` | mass of the water |
| `Delta_dry_air_mass_flow_rate` | `Delta_mdot_a` | mass flow rate of the dry air |
| `Delta_water_mass_flow_rate` | `Delta_mdot_w` | mass flow rate of the water |
| `Delta_thermal_conductivity` | `Delta_k` | thermal conductivity |
| `Delta_wet_bulb_temperature` | `Delta_T_wb` | wet-bulb temperature |
| `Delta_dew_point_temperature` | `Delta_T_dp` | dew-point temperature |
| `Delta_water_vapor_pressure` | `Delta_p_w` | partial pressure of the water vapor |
| `Delta_humidity_ratio` | `Delta_omega` | humidity ratio |
| `Delta_density` | `Delta_rho` | density |
| `Delta_molar_enthalpy` | `Delta_h_molar` | enthalpy per mole |
| `Delta_molar_entropy` | `Delta_s_molar` | entropy per mole |
| `Delta_molar_gibbs_energy` | `Delta_g_molar` | Gibbs function per mole |
| `Delta_specific_gibbs_energy` | `Delta_g` | specific Gibbs function |
