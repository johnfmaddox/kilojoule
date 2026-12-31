---
title: Conduction, radiation and heat exchangers
updated: 2026-12-31
---

# Conduction, radiation and heat exchangers

Models for problems a formula doesn't cover: conduction in two dimensions on a grid, radiation between the surfaces of an enclosure, a heat exchanger with its two streams, and the compressors, turbines, pumps and other devices that go with exchangers in a cycle.

## Conduction on a grid

[Conduction on a grid](../conduction.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.conduction.Grid` | a rectangle of material divided into square elements | [Building one](../conduction.md#building-one) |
| `.remove()`, `.material()`, `.generation()` | cut a shape out, change a region's material, generate heat | [Building one](../conduction.md#building-one) |
| `.fix()`, `.convection()`, `.heat_flux()` | the boundary conditions | [Building one](../conduction.md#building-one) |
| `.solve()`, `.T`, `.heat_rate()`, `.plot()` | the steady temperatures, and what's read from them | [Results](../conduction.md#results) |
| `.transient()`, `.dt_max` | temperatures in time, and the longest stable time step | [Transient](../conduction.md#transient) |

```{eval-rst}
.. autoclass:: kilojoule.conduction.Grid
   :members: x, y, nodes, remove, material, generation, fix, convection, heat_flux, unknown_count, solve, T, heat_rate, plot, dt_max, transient

.. autoclass:: kilojoule.conduction.Boundary
   :members: heat_rate

.. autoclass:: kilojoule.conduction.Transient
   :members: at
```

## Radiation in an enclosure

[Radiation in an enclosure](../radiation.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.radiation.Enclosure` | surfaces that exchange radiation with one another | [The surfaces](../radiation.md#the-surfaces) |
| `.surface()` | adds a surface: its area, emissivity, and temperature or heat rate | [The surfaces](../radiation.md#the-surfaces) |
| `.view_factor()` | sets the view factor from one surface to another | [View factors](../radiation.md#view-factors) |
| `.solve()`, `.T`, `.q`, `.J`, `.exchange()`, `.table()` | the solution, and what's read from it | [Results](../radiation.md#results) |
| `kj.radiation.view_factor()` | the view factor between two flat polygons | [View factors between polygons](../radiation.md#view-factors-between-polygons) |
| `kj.radiation.rectangle()`, `kj.radiation.area()` | a rectangle's corners, and a polygon's area | [View factors between polygons](../radiation.md#view-factors-between-polygons) |

```{eval-rst}
.. autoclass:: kilojoule.radiation.Enclosure
   :members: surface, view_factor, F, solve, T, q, J, exchange, table

.. autoclass:: kilojoule.radiation.Surface
   :members: T, q, J

.. autofunction:: kilojoule.radiation.view_factor

.. autofunction:: kilojoule.radiation.rectangle

.. autofunction:: kilojoule.radiation.area
```

## Heat exchangers

[Heat exchangers](../exchangers.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.exchangers.HeatExchanger` | a heat exchanger of a given flow arrangement | [The arrangement](../exchangers.md#the-arrangement) |
| `.stream()` | says what the hot or the cold stream is: a heat capacity rate, or a fluid | [The streams](../exchangers.md#the-streams) |
| `.solve()`, `.q`, `.UA`, `.effectiveness`, `.F`, `.pinch`, `.table()` | the solution, and what's read from it | [Solving](../exchangers.md#solving) |
| `.profile`, `.zones`, `.plot()` | the two temperatures along it, and its parts between changes of phase | [A fluid that changes phase](../exchangers.md#a-fluid-that-changes-phase) |
| `kj.exchangers.temperature_effectiveness()`, `kj.exchangers.transfer_units()`, `kj.exchangers.correction_factor()` | an arrangement's relation, its inverse and its LMTD correction factor | [The relations by themselves](../exchangers.md#the-relations-by-themselves) |
| `kj.exchangers.regenerator_effectiveness()`, `kj.exchangers.axial_conduction_effectiveness()` | a counterflow regenerator, and a wall that conducts along the exchanger | [Regenerators and conducting walls](../exchangers.md#regenerators-and-conducting-walls) |
| `kj.exchangers.CoolingTower` | a counterflow cooling tower, by Merkel's method: `.water()`, `.air()`, `.solve()`, `.T_out`, `.range`, `.approach` | [A cooling tower](../exchangers.md#a-cooling-tower) |
| `kj.exchangers.CoolingCoil` | a counterflow coil that cools and dries humid air: `.air()`, `.coolant()`, `.solve()`, `.q`, `.condensate`, `.air_T_out` | [A cooling coil](../exchangers.md#a-cooling-coil) |
| `kj.exchangers.EvaporativeCooler` | an evaporative condenser or closed-circuit fluid cooler, a wetted coil in rising air: `.condensing()` or `.fluid()`, `.air()`, `.water()`, `.solve()`, `.q`, `.water_T`, `.evaporation`, `.plot()` | [An evaporative condenser](../exchangers.md#an-evaporative-condenser) |
| `kj.exchangers.EnthalpyWheel` | an energy recovery wheel between supply and exhaust air, from its rated effectivenesses: `.supply()`, `.exhaust()`, `.solve()`, `.supply_T_out`, `.q`, `.moisture` | [An enthalpy wheel](../exchangers.md#an-enthalpy-wheel) |
| `.formulas` | the library's formulas a solved exchanger, tower, coil, cooler or wheel used, each with its source | [The formulas behind it, and their sources](../exchangers.md#the-formulas-behind-it-and-their-sources) |
| `.steps()` | the solution's steps, as a `%%kilojoule` cell shows calculations | [Showing the steps](../exchangers.md#showing-the-steps) |
| `.solve(fouling=...)`, `.cleanliness`, `.over_surface`, `.A_clean`, `.clean()` | an exchanger in service, with deposits on its surfaces, and what they cost it | [Fouling](../exchangers.md#fouling) |
| `kj.exchangers.Passage` | the tubes or channels a stream goes through, for its pressure drop and pumping power: `.solve()`, `.pressure_drop`, `.pumping_power`, `.velocity`, `.Re`, `.f` | [Pressure drop and pumping power](../exchangers.md#pressure-drop-and-pumping-power) |
| `.off_design()`, `kj.exchangers.OffDesign` | a solved exchanger, tower, coil, cooler or wheel at the same size as one input changes: `curves['q']`, `.table()`, `.plot()`, `.points` | [Off the design point](../exchangers.md#off-the-design-point) |

```{eval-rst}
.. autoclass:: kilojoule.exchangers.HeatExchanger
   :members: stream, solve, q, q_max, effectiveness, UA, A, U, U_clean, cleanliness, over_surface, A_clean, UA_clean, clean, mean_temperature_difference, C_r, NTU, F, pinch, pinch_location, profile, zones, plot, table, steps, formulas, off_design

.. autoclass:: kilojoule.exchangers.Stream
   :members: T_in, T_out, h_in, h_out, x_out, looked_up

.. autoclass:: kilojoule.exchangers.CoolingTower
   :members: water, air, solve, T_out, q, NTU, range, approach, effectiveness, air_enthalpy_out, air_T_out, evaporation, table, off_design

.. autoclass:: kilojoule.exchangers.CoolingCoil
   :members: air, coolant, solve, q, q_sensible, q_latent, condensate, air_T_out, humidity_ratio_out, relative_humidity_out, coolant_T_out, wet_fraction, table, off_design

.. autoclass:: kilojoule.exchangers.EvaporativeCooler
   :members: condensing, fluid, air, water, solve, q, fluid_T_out, water_T, water_T_max, air_enthalpy_out, air_T_out, evaporation, effectiveness, profile, plot, table, steps, formulas, off_design

.. autoclass:: kilojoule.exchangers.EnthalpyWheel
   :members: supply, exhaust, solve, supply_T_out, supply_humidity_ratio_out, supply_relative_humidity_out, exhaust_T_out, exhaust_humidity_ratio_out, exhaust_relative_humidity_out, q, q_sensible, q_latent, moisture, effectiveness, table, steps, formulas, off_design

.. autoclass:: kilojoule.exchangers.Passage
   :members: solve, pressure_drop, friction_pressure_drop, fittings_pressure_drop, pumping_power, shaft_power, velocity, Re, f, flow_area, surface_area, table, steps, formulas

.. autoclass:: kilojoule.exchangers.OffDesign
   :members: values, table, plot, steps, formulas

.. autofunction:: kilojoule.exchangers.temperature_effectiveness

.. autofunction:: kilojoule.exchangers.transfer_units

.. autofunction:: kilojoule.exchangers.correction_factor

.. autofunction:: kilojoule.exchangers.regenerator_effectiveness

.. autofunction:: kilojoule.exchangers.axial_conduction_effectiveness
```

## Steady-flow devices

[Compressors, turbines, pumps and other devices](../devices.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.devices.Compressor` | an adiabatic compressor, from its isentropic efficiency or a measured outlet: `.inlet()`, `.solve()`, `.T_out`, `.h_out`, `.w_in`, `.power` | [A compressor](../devices.md#a-compressor) |
| `kj.devices.Turbine` | an adiabatic turbine, from its isentropic efficiency or a measured outlet: `.inlet()`, `.solve()`, `.T_out`, `.x_out`, `.w_out`, `.power` | [A turbine](../devices.md#a-turbine) |
| `kj.devices.Pump` | a pump for a liquid, from its efficiency, with a fluid or a density: `.solve()`, `.w_in`, `.head`, `.power`; `incompressible=` takes the liquid as incompressible | [A pump](../devices.md#a-pump) |
| `kj.devices.Fan` | a fan, from its efficiency: `.solve()`, `.power`, `.air_power`, `.temperature_rise` | [A fan](../devices.md#a-fan) |
| `kj.devices.Nozzle` | an adiabatic nozzle, from its isentropic efficiency or a measured velocity: `.inlet()`, `.solve()`, `.V_out`, `.T_out`, `.A_out` | [A nozzle](../devices.md#a-nozzle) |
| `kj.devices.Diffuser` | an adiabatic diffuser, from its efficiency or a measured pressure: `.inlet()`, `.solve()`, `.p_out`, `.T_out`, `.pressure_rise` | [A diffuser](../devices.md#a-diffuser) |
| `kj.devices.Valve` | a throttling valve: `.inlet()`, `.solve()`, `.T_out`, `.x_out`, `.entropy_generated` | [A valve](../devices.md#a-valve) |
| `.steps()`, `.formulas`, `.table()` | a solved device's steps, the library's formulas behind it, and the solution as text | [Showing the steps](../devices.md#showing-the-steps) |

```{eval-rst}
.. autoclass:: kilojoule.devices.Compressor
   :members: inlet, solve, p_in, T_in, h_in, s_in, p_out, T_out, h_out, s_out, h_out_s, T_out_s, w_in, w_in_s, power, efficiency, pressure_ratio, entropy_generated, table, steps, formulas

.. autoclass:: kilojoule.devices.Turbine
   :members: inlet, solve, p_in, T_in, h_in, s_in, p_out, T_out, h_out, s_out, h_out_s, T_out_s, x_out, w_out, w_out_s, power, efficiency, pressure_ratio, entropy_generated, table, steps, formulas

.. autoclass:: kilojoule.devices.Pump
   :members: inlet, solve, p_in, T_in, h_in, s_in, p_out, T_out, h_out, s_out, w_in, w_in_s, head, pressure_rise, power, efficiency, incompressible, entropy_generated, table, steps, formulas

.. autoclass:: kilojoule.devices.Fan
   :members: solve, power, air_power, w_in, temperature_rise, pressure_rise, V_dot, m_dot, efficiency, table, steps, formulas

.. autoclass:: kilojoule.devices.Nozzle
   :members: inlet, solve, p_in, T_in, h_in, s_in, p_out, T_out, h_out, s_out, h_out_s, x_out, V_in, V_out, V_out_s, A_out, efficiency, entropy_generated, table, steps, formulas

.. autoclass:: kilojoule.devices.Diffuser
   :members: inlet, solve, p_in, T_in, h_in, s_in, p_out, T_out, h_out, s_out, p_out_s, pressure_rise, V_in, V_out, efficiency, entropy_generated, table, steps, formulas

.. autoclass:: kilojoule.devices.Valve
   :members: inlet, solve, p_in, T_in, h_in, s_in, p_out, T_out, h_out, s_out, x_out, pressure_drop, temperature_change, entropy_generated, table, steps, formulas
```
