---
title: Heat exchangers
status: draft
updated: 2026-12-30
---

# Heat exchangers

`kj.exchangers.HeatExchanger` sizes and rates a heat exchanger, and `kj.exchangers.CoolingTower` a cooling tower. You choose its flow arrangement, say what is known of the hot stream and of the cold stream, and give one more fact about the exchanger: its `UA`, its effectiveness, its heat rate, one stream's outlet, or the closest the two temperatures may come. It finds the rest, with units.

```python
import kilojoule as kj
from kilojoule.symbols import *

hx = kj.exchangers.HeatExchanger('shell and tube', shell='E', tube_passes=2)
hx.stream('hot', C=Quantity(4.2, 'kW/K'), T_in=Quantity(150, 'degC'))
hx.stream('cold', m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(20, 'degC'))
hx.solve(UA=Quantity(9, 'kW/K'))
hx.q.to('kW')                # 355.58 kW
hx.effectiveness             # 0.6513
hx.F                         # 0.6789
hx.hot.T_out.to('degC')      # 65.34 °C
hx.cold.T_out.to('degC')     # 76.71 °C
hx.table()
```

For one exchanger with constant specific heats, the formulas give the same answers a line at a time, and show the work: `counterflow_effectiveness`, `shell_and_tube_effectiveness`, `divided_flow_shell_effectiveness` and the others listed [below](#related-formulas). The exchanger object is for the rest: finding the size from the duty without rearranging a relation by hand, arrangements whose relations are long, and fluids whose properties change along the way or that change phase.

## The arrangement

| Arrangement | Options |
| --- | --- |
| `'counterflow'` | |
| `'parallel flow'` | |
| `'cross flow'` | `mixed='neither'` (the default), `'both'`, `'hot'` or `'cold'`: the streams that are mixed across their flow. A stream in separate passages, such as air between fins, is unmixed |
| `'shell and tube'` | `shell=`, the shell's TEMA letter; `tube_passes=`; `shells=`, how many in series; `shell_fluid='hot'` or `'cold'` |

The shells are:

| `shell=` | Shell | Tube passes |
| --- | --- | --- |
| `'E'` | one pass, the usual shell | any number |
| `'J'` | divided flow: the shell fluid enters at the middle and half leaves at each end | any number |
| `'G'` | split flow: in at the middle, out to both ends on one side of a long baffle and back on the other | 1 or 2 |
| `'H'` | double split flow: two split-flow shells end to end | 1 or 2 |

- **A shell's relation is solved, not looked up.** The energy balances of the shell fluid and of each tube pass are solved exactly for the arrangement, with the shell fluid mixed across each section and the same area in each tube pass. The formula library's closed forms agree with it to nine digits or more.
- **It matters which fluid is in the shell.** The split-flow and divided-flow shells, and a one-pass shell with an odd number of tube passes, give a different effectiveness when the two fluids trade places. `shell_fluid` says which stream is in the shell.
- **Several shells in series** (`shells=2`) have the two fluids in overall counterflow, each shell with an equal share of the area.
- **Cross flow with neither fluid mixed** uses the exact series, not the one-line approximation of most textbooks, which is up to 4% low below NTU = 1.

## The streams

`hx.stream('hot', ...)` and `hx.stream('cold', ...)` say what each stream is. A plain number is taken to be in SI units: W/K, kg/s, J/kg/K, K, Pa.

| Call | The stream |
| --- | --- |
| `stream(side, C=..., T_in=...)` | a heat capacity rate that stays the same |
| `stream(side, m_dot=..., c_p=..., T_in=...)` | the same, from its flow rate and specific heat |
| `stream(side, C=math.inf, T_in=...)` | a fluid that condenses or evaporates at one temperature |
| `stream(side, fluid=..., m_dot=..., p=..., T_in=...)` | a fluid whose properties are looked up along the exchanger |

Add `T_out=...` when a stream's outlet temperature is known; that takes the place of what `solve` would be given.

A stream given a `fluid` (a `kj.realfluid.Properties` or `kj.idealgas.Properties` object) has its temperature looked up from its enthalpy at every point, so its specific heat can vary and it can change phase part of the way through. Its inlet is `T_in`, or `x_in` for a mixture of liquid and vapor, or `h_in`; its outlet, if known, is `T_out`, `x_out` or `h_out`. The pressure is taken to be the same throughout (1 atm if you leave it out).

> [!note] A looked-up fluid needs counterflow or parallel flow
>
> The two temperatures are followed from one end of the exchanger to the other, which only these two arrangements allow. For a shell-and-tube or cross-flow exchanger give each stream a heat capacity rate, at its mean temperature.

## Solving

`hx.solve(...)` takes one of these and returns the exchanger:

| Given | Finds |
| --- | --- |
| `UA=` | the heat rate and outlets of an exchanger of that size (rating) |
| `q=`, `effectiveness=`, or a stream's outlet | the `UA` that the duty needs (sizing) |
| `pinch=` | the exchanger in which the two temperatures come no closer than this (counterflow and parallel flow) |
| `A=` with `U=` | as `UA=`, from an area and an overall coefficient |

Then:

| Result | What it is |
| --- | --- |
| `hx.q`, `hx.UA` | the heat rate and the overall conductance |
| `hx.hot.T_out`, `hx.cold.T_out` | the outlet temperatures |
| `hx.effectiveness`, `hx.q_max` | the heat rate over the most possible, and that most: what a counterflow exchanger without end would transfer |
| `hx.NTU`, `hx.C_r`, `hx.F` | transfer units, capacity rate ratio and LMTD correction factor, for heat capacity rates that stay the same |
| `hx.mean_temperature_difference` | `q/UA` |
| `hx.pinch`, `hx.pinch_location` | the smallest temperature difference along it, and where (counterflow and parallel flow) |
| `hx.profile`, `hx.plot()` | the two temperatures against the heat transferred (counterflow and parallel flow). The plot is in °C; `hx.plot(y_units='K')` for another unit |
| `hx.zones` | its parts between changes of phase |
| `hx.hot.h_out`, `hx.hot.x_out` | a looked-up fluid's outlet enthalpy and quality |
| `hx.table()` | the streams and the solution, as text |

Sizing the exchanger above for a hot outlet of 80 °C:

```python
hx = kj.exchangers.HeatExchanger('shell and tube', shell='E', tube_passes=2)
hx.stream('hot', C=Quantity(4.2, 'kW/K'), T_in=Quantity(150, 'degC'), T_out=Quantity(80, 'degC'))
hx.stream('cold', m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(20, 'degC'))
hx.solve()
hx.UA.to('kW/K')             # 4.716 kW/K
hx.F                         # 0.879
```

An arrangement can't always reach a duty at any size: parallel flow stops when the two outlets meet, and a shell with two tube passes well before counterflow does. `solve` then raises an error that says the most it can reach.

## A fluid that changes phase

A condenser that takes R-134a vapor at 1 MPa and 70 °C to subcooled liquid, with water that it may approach within 3 °C:

```python
water = kj.realfluid.Properties('Water')
r134a = kj.realfluid.Properties('R134a')

condenser = kj.exchangers.HeatExchanger('counterflow')
condenser.stream('hot', fluid=r134a, m_dot=Quantity(0.05, 'kg/s'), p=Quantity(1, 'MPa'), T_in=Quantity(70, 'degC'))
condenser.stream('cold', fluid=water, m_dot=Quantity(0.4, 'kg/s'), p=Quantity(1, 'atm'), T_in=Quantity(20, 'degC'))
condenser.solve(pinch=Quantity(3, 'delta_degC'))
condenser.q.to('kW')             # 11.01 kW
condenser.UA                     # 709.6 W/K
condenser.hot.T_out.to('degC')   # 23.0 °C
condenser.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/exchangers-1.png)
<!-- kj:end -->

The plot has the two temperatures against the heat transferred, from the refrigerant's inlet on the left. The refrigerant is cooled as a vapor, condenses along the level part, and is cooled as a liquid. The two come closest at the right end, where the refrigerant leaves at 23 °C and the water enters at 20 °C. `condenser.zones` has the three parts, from the hot stream's inlet:

| `hot` | `cold` | `q` | `UA` |
| --- | --- | --- | --- |
| vapor | liquid | 1.64 kW | 64.1 W/K |
| two-phase | liquid | 8.18 kW | 508.0 W/K |
| liquid | liquid | 1.19 kW | 137.5 W/K |

Each zone has its own overall coefficient, since condensing transfers heat far better than cooling a vapor does. Give `U` as a function of what the two streams are, and `solve` works with the area: each zone's `UA` over its `U`.

```python
U = {'vapor': 400, 'two-phase': 1500, 'liquid': 700}        # W/m²/K, by what the refrigerant is

condenser.solve(A=Quantity(1.2, 'm^2'), U=lambda hot, cold: Quantity(U[hot], 'W/m^2/K'))
condenser.q.to('kW')             # 11.22 kW
[zone['A'] for zone in condenser.zones]      # 0.161, 0.341 and 0.698 m²
```

The function is called with `'liquid'`, `'two-phase'` or `'vapor'` for a looked-up fluid, and `'single phase'` for a stream with a heat capacity rate (or a fluid above its critical pressure). The coefficients themselves come from the convection, boiling and condensation formulas.

`q_max` is found the same way for any pair of streams: it is the heat rate at which the two temperatures first meet somewhere along a counterflow exchanger, which for a fluid that changes phase is often inside it, where condensing starts, and not at an end.

## The relations by themselves

Three functions give an arrangement's relation without building an exchanger. They are written with one fluid's temperature effectiveness, `P_1`, its number of transfer units `NTU_1 = UA/C_1` and `R_1 = C_1/C_2`; fluid 1 is the shell fluid of a shell-and-tube exchanger, and either fluid of the others.

```python
kj.exchangers.temperature_effectiveness('shell and tube', 2.0, 0.8, shell='G', tube_passes=2)   # 0.6798
kj.exchangers.transfer_units('cross flow', 0.6, 0.8)                                            # 1.514
kj.exchangers.correction_factor('cross flow', 0.6, 0.8)                                         # 0.866
```

At `NTU_1 = 2` and `R_1 = 0.8`, a one-pass shell with two tube passes reaches 0.607, a divided-flow shell 0.603, a split-flow shell 0.680 and counterflow 0.711.

## Regenerators and conducting walls

Two more functions solve cases no closed form covers.

`kj.exchangers.regenerator_effectiveness(NTU_o, C_r, C_ratio=1, hA_ratio=1)` is for a counterflow regenerator: a matrix that one stream heats and the other cools in turn, as a rotary wheel or a pair of switched beds. `C_r` is the matrix's heat capacity rate (its mass times its specific heat times its rotations per time) over the smaller stream's. The matrix's periodic operation is solved numerically.

```python
kj.exchangers.regenerator_effectiveness(5, 2)        # 0.8085
kj.exchangers.regenerator_effectiveness(5, 1e4)      # 0.8333, a counterflow exchanger's 5/6
```

`kj.exchangers.axial_conduction_effectiveness(NTU, C_ratio, conduction)` is for a counterflow exchanger whose wall conducts heat from its hot end to its cold end, which matters in compact, very effective exchangers. `conduction` is the wall's conductivity times its cross-section over its length, over the smaller heat capacity rate.

```python
kj.exchangers.axial_conduction_effectiveness(20, 1, 0.02)    # 0.9352, against 0.9524 without conduction
```

## A cooling tower

`kj.exchangers.CoolingTower` is a counterflow tower: water falls through rising air and is cooled by evaporation, toward the air's wet-bulb temperature. It uses Merkel's method, with the saturation curve of `kj.humidair` and no straight-line approximation of it.

```python
tower = kj.exchangers.CoolingTower()
tower.water(m_dot=Quantity(10, 'kg/s'), T_in=Quantity(40, 'degC'))
tower.air(m_dot=Quantity(9, 'kg/s'), T_in=Quantity(30, 'degC'), wet_bulb_temperature=Quantity(24, 'degC'))
tower.solve(NTU=1.5)
tower.T_out.to('degC')       # 29.2 °C
tower.range                  # 10.8 °C
tower.approach               # 5.2 °C
tower.q.to('kW')             # 451.5 kW
tower.evaporation            # 0.162 kg/s
```

- **The air** is given by its temperature and either `relative_humidity=` or `wet_bulb_temperature=`; its flow is of dry air.
- **The size** is `NTU`, the tower's number of transfer units on the water, `K a V/m_dot_w` (the Merkel number). Give `T_out=` or `approach=` instead to find the size a duty needs.
- **The range** is how much the water is cooled, and **the approach** how far above the wet-bulb temperature it leaves.
- **The leaving air is taken as saturated**, which gives its temperature (`air_T_out`) and the water evaporated (`evaporation`), the make-up the tower needs apart from drift and blowdown.
- **With too little air** the water can't reach the wet-bulb temperature at any size: the air becomes saturated at the water's temperature first. `effectiveness` is the heat rate over the most that the air flow allows.

The formulas `cooling_tower_heat_rate` and `cooling_tower_capacity_ratio` do the same with saturated air's enthalpy taken as a straight line in temperature; for this tower they give 465.5 kW, 3% more.

## A cooling coil

`kj.exchangers.CoolingCoil` cools humid air with chilled water or brine in counterflow, and dries the air wherever the coil's surface is below the air's dew point.

```python
coil = kj.exchangers.CoolingCoil()
coil.air(m_dot=Quantity(2, 'kg/s'), T_in=Quantity(27, 'degC'), relative_humidity=0.5)
coil.coolant(m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.19, 'kJ/kg/K'), T_in=Quantity(6, 'degC'))
coil.solve(hA_air=Quantity(8, 'kW/K'), hA_coolant=Quantity(12, 'kW/K'))
coil.q.to('kW')              # 46.4 kW
coil.q_sensible.to('kW')     # 32.1 kW
coil.q_latent.to('kW')       # 14.3 kW
coil.condensate              # 0.00576 kg/s
coil.air_T_out.to('degC')    # 11.4 °C
coil.humidity_ratio_out      # 0.00832
coil.wet_fraction            # 0.81
```

- **`hA_air`** is the air side's conductance: its convection coefficient times its surface, with fins counted at their efficiency. **`hA_coolant`** is the conductance from the surface to the coolant: the tube wall and the coolant's coefficient times its surface, in series.
- **The surface temperature is found at each point** of the coil, where what the air gives the surface, by convection and by the vapor that condenses, is what the coolant takes from it. Vapor is taken to diffuse to the surface as heat does (a Lewis number of 1).
- **Where the surface is above the dew point the coil is dry** and is an ordinary counterflow exchanger; `wet_fraction` is the share of the surface that is wet.
- **The air's flow is of dry air**, as in the humid air properties.

## Related formulas

| Formula | Gives |
| --- | --- |
| `heat_exchanger_effectiveness`, `number_of_transfer_units`, `capacity_rate_ratio` | the definitions of the effectiveness method |
| `temperature_effectiveness`, `fluid_transfer_units`, `fluid_capacity_rate_ratio`, `effectiveness_from_temperature_effectiveness` | the same on one fluid: P, NTU and R |
| `counterflow_effectiveness`, `parallel_flow_effectiveness` | the two simple arrangements |
| `cross_flow_unmixed_effectiveness`, `cross_flow_unmixed_series_effectiveness`, `cross_flow_both_mixed_effectiveness`, `cross_flow_cmax_mixed_effectiveness`, `cross_flow_cmin_mixed_effectiveness` | cross flow |
| `shell_and_tube_effectiveness`, `three_tube_pass_shell_effectiveness`, `four_tube_pass_shell_effectiveness`, `multiple_shell_pass_effectiveness` | one-pass shells |
| `divided_flow_shell_effectiveness`, `split_flow_shell_effectiveness`, `double_split_flow_shell_effectiveness` | the J, G and H shells |
| `series_exchangers_effectiveness` | two exchangers that both fluids pass through in turn |
| `log_mean_temperature_difference`, `lmtd_correction_factor`, `lmtd_correction_from_ntu` | the log mean temperature difference and its correction for any arrangement |
| `regenerator_effectiveness`, `matrix_nusselt_number`, `matrix_friction_factor` | a regenerator, and the screens and felts its matrix is made of |
