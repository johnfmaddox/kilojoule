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
```

The results are read from the exchanger. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
q = hx.q.to('kW')
epsilon = hx.effectiveness
F = hx.F
T_h_out = hx.hot.T_out.to('degC')
T_c_out = hx.cold.T_out.to('degC')
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q &=  \underset{ hx }{ q }  = 3.5558\times 10^{5}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 355.58\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon &=  \underset{ hx }{ effectiveness }  =  0.65125  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   F &=  \underset{ hx }{ F }  =  0.67887  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{h,\mathrm{out}} &=  \underset{ hx.hot }{ \verb!T_out! }  = 338.49\ \mathrm{K} = 65.337\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{c,\mathrm{out}} &=  \underset{ hx.cold }{ \verb!T_out! }  = 349.86\ \mathrm{K} = 76.712\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
<!-- kj:end -->

For one exchanger with constant specific heats, the formulas give the same answers a line at a time, and show the work: `counterflow_effectiveness`, `shell_and_tube_effectiveness`, `divided_flow_shell_effectiveness` and the others listed [below](#the-formulas-behind-it-and-their-sources). The exchanger object is for the rest: finding the size from the duty without rearranging a relation by hand, arrangements whose relations are long, and fluids whose properties change along the way or that change phase.

## The arrangement

![Parallel flow, counterflow, cross flow, and a shell with one shell pass and two tube passes](../kilojoule/formulas/heat_transfer/figures/heat_exchangers.svg)

| Arrangement | Options |
| --- | --- |
| `'counterflow'` | |
| `'parallel flow'` | |
| `'cross flow'` | `mixed='neither'` (the default), `'both'`, `'hot'` or `'cold'`: the streams that are mixed across their flow. A stream in separate passages, such as air between fins, is unmixed |
| `'shell and tube'` | `shell=`, the shell's TEMA letter; `tube_passes=`; `shells=`, how many in series; `shell_fluid='hot'` or `'cold'` |

Cross flow, by which streams are mixed:

![Cross flow with neither fluid mixed, with one mixed, and with both mixed](../kilojoule/formulas/heat_transfer/figures/cross_flow_mixing.svg)

Fins keep the fluid between them from mixing, and so do tubes the fluid inside them. As drawn, with the hot stream in the tubes, the three are `mixed='neither'`, `'cold'` and `'both'`.

The shells are:

| `shell=` | Shell | Tube passes |
| --- | --- | --- |
| `'E'` | one pass, the usual shell | 1 to 16 |
| `'J'` | divided flow: the shell fluid enters at the middle and half leaves at each end | 1 to 16 |
| `'G'` | split flow: in at the middle, out to both ends on one side of a long baffle and back on the other | 1 or 2 |
| `'H'` | double split flow: two split-flow shells end to end | 1 or 2 |

The shell fluid's path through each:

![The shell fluid's path through a one-pass shell (E), a split-flow shell (G), a double split-flow shell (H) and a divided-flow shell (J)](../kilojoule/formulas/heat_transfer/figures/shell_types.svg)

And two shells in series, `shells=2`:

![Two shells in series, each with two tube passes: the tube fluid goes through one and then the other, and the shell fluid the other way](../kilojoule/formulas/heat_transfer/figures/shells_in_series.svg)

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
| `hx.steps()` | the lines that find the same by hand, shown as calculations ([Showing the steps](#showing-the-steps)) |

Sizing the exchanger above for a hot outlet of 80 °C:

```python
hx = kj.exchangers.HeatExchanger('shell and tube', shell='E', tube_passes=2)
hx.stream('hot', C=Quantity(4.2, 'kW/K'), T_in=Quantity(150, 'degC'), T_out=Quantity(80, 'degC'))
hx.stream('cold', m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(20, 'degC'))
hx.solve()
```

```python
%%kilojoule
UA = hx.UA.to('kW/K')
F = hx.F
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{UA} &=  \underset{ hx }{ UA }  = 4715.8\ \frac{\mathrm{W}}{\mathrm{K}} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 4.7158\ \frac{\mathrm{kW}}{\mathrm{K}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   F &=  \underset{ hx }{ F }  =  0.87896  
> \end{aligned}
> $$
<!-- kj:end -->

An arrangement can't always reach a duty at any size: parallel flow stops when the two outlets meet, and a shell with two tube passes well before counterflow does. `solve` then raises an error that says the most it can reach.

## Showing the steps

A solved exchanger can show how its answer is found: the lines that do the same by hand with the library's formulas, each with its equation, its numbers and its result. In a `%%kilojoule` cell, a line that ends in the solved exchanger shows them:

```python
%%kilojoule
hx.solve()
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   C_{c} &=   \dot{m}_{c}  \cdot  c_{p,c} \\
>     &= 1{\color{gray}{.5}}\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  4.1{\color{gray}{8}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= 6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{\mathrm{min}} &=  C_{h}  = 4{\color{gray}{.2}}\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{\mathrm{max}} &=  C_{c}  = 6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{r} &=  \frac{ C_{\mathrm{min}} }{ C_{\mathrm{max}} } \\
>     &= \frac{ 4{\color{gray}{.2}}\ \frac{\mathrm{kW}}{\mathrm{K}} }{ 6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}} } \\
>     &= 0.6{\color{gray}{70}}
> \end{aligned}
> $$
>
> Heat capacity rate ratio. 0 <= C\_r <= 1. C\_r = 0 when one stream boils or condenses, since its heat capacity rate is then infinite.
>
> $$
> \begin{aligned}
>   q_{\mathrm{max}} &=   C_{\mathrm{min}}  \cdot  \left(  T_{h,\mathrm{in}} - T_{c,\mathrm{in}}  \right) \\
>     &=  4{\color{gray}{.2}}\ \frac{\mathrm{kW}}{\mathrm{K}}  \cdot  \left(  150\ \mathrm{{}^{\circ}C} - 20\ \mathrm{{}^{\circ}C}  \right) \\
>     &= 5{\color{gray}{46}}\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=   C_{h}  \cdot  \left(  T_{h,\mathrm{in}} - T_{h,\mathrm{out}}  \right) \\
>     &=  4{\color{gray}{.2}}\ \frac{\mathrm{kW}}{\mathrm{K}}  \cdot  \left(  150\ \mathrm{{}^{\circ}C} - 80\ \mathrm{{}^{\circ}C}  \right) \\
>     &= 29{\color{gray}{4}}\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon &=  \frac{ q }{ q_{\mathrm{max}} } \\
>     &= \frac{ 29{\color{gray}{4}}\ \mathrm{kW} }{ 5{\color{gray}{46}}\ \mathrm{kW} } \\
>     &= 0.53846
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon_{1} &= \frac{ 2 }{ 1 + C_{r} + \frac{  \sqrt{1 + {C_{r}}^{2}}  \cdot  \left( 1 + \mathrm{ exp }\left(  -\mathrm{NTU}_1  \cdot  \sqrt{1 + {C_{r}}^{2}}  \right) \right)  }{  1 - \mathrm{ exp }\left(  -\mathrm{NTU}_1  \cdot  \sqrt{1 + {C_{r}}^{2}}  \right)  } }
> \end{aligned}
> $$
>
> Effectiveness, shell and tube, one shell pass, from Kays and London (1984). For one shell pass, epsilon = epsilon\_1 and NTU = NTU\_1. For n shell passes, NTU\_1 = NTU/n, from the area of one shell, and multiple\_shell\_pass\_effectiveness combines them.
>
> Solved for the number of transfer units:
>
> $$
> \begin{aligned}
>   \mathrm{NTU}_{1} &=  1.1{\color{gray}{23}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{UA} &=   \mathrm{NTU}_{1}  \cdot  C_{\mathrm{min}} \\
>     &=  1.1{\color{gray}{23}}  \cdot  4{\color{gray}{.2}}\ \frac{\mathrm{kW}}{\mathrm{K}} \\
>     &= 4{\color{gray}{.72}}\ \frac{\mathrm{kW}}{\mathrm{K}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{c,\mathrm{out}} &=  T_{c,\mathrm{in}} + \frac{ q }{ C_{c} } \\
>     &= 20\ \mathrm{{}^{\circ}C} + \frac{ 29{\color{gray}{4}}\ \mathrm{kW} }{ 6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}} } \\
>     &= 6{\color{gray}{6.9}}\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
<!-- kj:end -->

- **The stages shown are the cell's**, as for any calculation: `#[show=r]` on the line gives the results alone, and `%%kilojoule --show sr` leaves out the numbers for the whole cell.
- **`hx.steps()`** gives the same anywhere, and `print(hx.steps())` the lines themselves, to copy into a cell of your own and change.
- **Sizing** shows the arrangement's relation, then the number of transfer units it gives when solved for it. The arrangements that have no closed form (the exact cross-flow series, a shell with five or more tube passes) show their relation as one function.
- **A fluid whose properties are looked up** is followed through many short parts, so its steps are a part's equations and a table of the zones. A cooling tower and a cooling coil show their governing equations and their results the same way.

## A fluid that changes phase

A condenser that takes R-134a vapor at 1 MPa and 70 °C to subcooled liquid, with water that it may approach within 3 °C:

```python
water = kj.realfluid.Properties('Water')
r134a = kj.realfluid.Properties('R134a')

condenser = kj.exchangers.HeatExchanger('counterflow')
condenser.stream('hot', fluid=r134a, m_dot=Quantity(0.05, 'kg/s'), p=Quantity(1, 'MPa'), T_in=Quantity(70, 'degC'))
condenser.stream('cold', fluid=water, m_dot=Quantity(0.4, 'kg/s'), p=Quantity(1, 'atm'), T_in=Quantity(20, 'degC'))
condenser.solve(pinch=Quantity(3, 'delta_degC'))
condenser.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/exchangers-4.png)
<!-- kj:end -->

The plot has the two temperatures against the heat transferred, from the refrigerant's inlet on the left. The refrigerant is cooled as a vapor, condenses along the level part, and is cooled as a liquid. The two come closest at the right end, where the refrigerant leaves 3 °C above the entering water.

The heat rate, the size it takes and the refrigerant's outlet temperature:

```python
%%kilojoule
q = condenser.q.to('kW')
UA = condenser.UA
T_h_out = condenser.hot.T_out.to('degC')
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q &=  \underset{ condenser }{ q }  = 1.1014\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 11.014\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{UA} &=  \underset{ condenser }{ UA }  = 709.64\ \frac{\mathrm{W}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{h,\mathrm{out}} &=  \underset{ condenser.hot }{ \verb!T_out! }  = 296.15\ \mathrm{K} = 23.0\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
<!-- kj:end -->

`condenser.zones` has the three parts, from the hot stream's inlet:

<!-- kj:setup
from IPython.display import Markdown

def zones_table(exchanger, **columns):
    rows = ["| " + " | ".join(f"`{name}`" for name in ("hot", "cold", *columns)) + " |",
            "|" + " --- |"*(2 + len(columns))]
    for zone in exchanger.zones:
        values = (f"{zone[name].to(units):{form}~P}" for name, (units, form) in columns.items())
        rows.append("| " + " | ".join((zone["hot"], zone["cold"], *values)) + " |")
    return Markdown("\n".join(rows))

zones_table(condenser, q=("kW", ".2f"), UA=("W/K", ".1f"))
-->
<!-- kj:output plain -->
| `hot` | `cold` | `q` | `UA` |
| --- | --- | --- | --- |
| vapor | liquid | 1.64 kW | 64.1 W/K |
| two-phase | liquid | 8.18 kW | 508.0 W/K |
| liquid | liquid | 1.19 kW | 137.5 W/K |
<!-- kj:end -->

Each zone has its own overall coefficient, since condensing transfers heat far better than cooling a vapor does. Give `U` as a function of what the two streams are, and `solve` works with the area: each zone's `UA` over its `U`.

```python
U = {'vapor': 400, 'two-phase': 1500, 'liquid': 700}        # W/m²/K, by what the refrigerant is

condenser.solve(A=Quantity(1.2, 'm^2'), U=lambda hot, cold: Quantity(U[hot], 'W/m^2/K'))
```

```python
%%kilojoule
q = condenser.q.to('kW')
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q &=  \underset{ condenser }{ q }  = 1.1223\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 11.223\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

Each zone now has its area too, `zone['A']`:

<!-- kj:setup
zones_table(condenser, q=("kW", ".2f"), UA=("W/K", ".1f"), A=("m^2", ".3f"))
-->
<!-- kj:output plain -->
| `hot` | `cold` | `q` | `UA` | `A` |
| --- | --- | --- | --- | --- |
| vapor | liquid | 1.64 kW | 64.5 W/K | 0.161 m² |
| two-phase | liquid | 8.18 kW | 512.0 W/K | 0.341 m² |
| liquid | liquid | 1.40 kW | 488.2 W/K | 0.697 m² |
<!-- kj:end -->

The function is called with `'liquid'`, `'two-phase'` or `'vapor'` for a looked-up fluid, and `'single phase'` for a stream with a heat capacity rate (or a fluid above its critical pressure). The coefficients themselves come from the convection, boiling and condensation formulas.

`q_max` is found the same way for any pair of streams: it is the heat rate at which the two temperatures first meet somewhere along a counterflow exchanger, which for a fluid that changes phase is often inside it, where condensing starts, and not at an end.

## The relations by themselves

Three functions give an arrangement's relation without building an exchanger. They are written with one fluid's temperature effectiveness, `P_1`, its number of transfer units `NTU_1 = UA/C_1` and `R_1 = C_1/C_2`; fluid 1 is the shell fluid of a shell-and-tube exchanger, and either fluid of the others.

![A heat exchanger's two fluids, with the inlet and outlet temperatures and the heat capacity rate of each](../kilojoule/formulas/heat_transfer/figures/two_fluid_exchanger.svg)

```python
P_1 = kj.exchangers.temperature_effectiveness('shell and tube', 2.0, 0.8, shell='G', tube_passes=2)
NTU_1 = kj.exchangers.transfer_units('cross flow', 0.6, 0.8)
F = kj.exchangers.correction_factor('cross flow', 0.6, 0.8)
print(f"P_1 = {P_1:.4f}   NTU_1 = {NTU_1:.3f}   F = {F:.3f}")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> P_1 = 0.6798   NTU_1 = 1.514   F = 0.866
> ```
<!-- kj:end -->

What the arrangements reach at `NTU_1 = 2` and `R_1 = 0.8`:

<!-- kj:setup
rows = ["| Arrangement | `P_1` |", "| --- | --- |"]
for name, arrangement, options in [
        ("one-pass shell, two tube passes", "shell and tube", dict(shell="E", tube_passes=2)),
        ("divided-flow shell, two tube passes", "shell and tube", dict(shell="J", tube_passes=2)),
        ("split-flow shell, two tube passes", "shell and tube", dict(shell="G", tube_passes=2)),
        ("counterflow", "counterflow", {})]:
    rows.append(f"| {name} | {kj.exchangers.temperature_effectiveness(arrangement, 2.0, 0.8, **options):.3f} |")
Markdown("\n".join(rows))
-->
<!-- kj:output plain -->
| Arrangement | `P_1` |
| --- | --- |
| one-pass shell, two tube passes | 0.607 |
| divided-flow shell, two tube passes | 0.603 |
| split-flow shell, two tube passes | 0.680 |
| counterflow | 0.711 |
<!-- kj:end -->

## Regenerators and conducting walls

Two more functions solve cases no closed form covers.

`kj.exchangers.regenerator_effectiveness(NTU_o, C_r, C_ratio=1, hA_ratio=1)` is for a counterflow regenerator: a matrix that one stream heats and the other cools in turn, as a rotary wheel or a pair of switched beds. `C_r` is the matrix's heat capacity rate (its mass times its specific heat times its rotations per time) over the smaller stream's. The matrix's periodic operation is solved numerically; the formula `periodic_regenerator_effectiveness` is the same solution.

![A rotary regenerator: a wheel of matrix that turns through the hot stream and then the cold stream](../kilojoule/formulas/heat_transfer/figures/regenerator_wheel.svg)

```python
slow = kj.exchangers.regenerator_effectiveness(5, 2)
fast = kj.exchangers.regenerator_effectiveness(5, 1e4)
print(f"{slow:.4f}   {fast:.4f}")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.8086   0.8333
> ```
<!-- kj:end -->

The second, whose matrix hardly changes temperature in a turn, is a counterflow exchanger's 5/6.

`kj.exchangers.axial_conduction_effectiveness(NTU, C_ratio, conduction)` is for a counterflow exchanger whose wall conducts heat from its hot end to its cold end, which matters in compact, very effective exchangers. `conduction` is the wall's conductivity times its cross-section over its length, over the smaller heat capacity rate. The formula `conducting_wall_effectiveness` is the same solution.

![A counterflow heat exchanger whose wall conducts heat along its length, from its hot end to its cold end](../kilojoule/formulas/heat_transfer/figures/conducting_wall.svg)

```python
print(f"{kj.exchangers.axial_conduction_effectiveness(20, 1, 0.02):.4f}")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.9352
> ```
<!-- kj:end -->

Without conduction it would be 20/21, or 0.9524.

## A cooling tower

`kj.exchangers.CoolingTower` is a counterflow tower: water falls through rising air and is cooled by evaporation, toward the air's wet-bulb temperature. It uses Merkel's method, with the saturation curve of `kj.humidair` and no straight-line approximation of it.

![A counterflow cooling tower: warm water falls through fill, and air rises through it](../kilojoule/formulas/thermo/figures/cooling_tower.svg)

```python
tower = kj.exchangers.CoolingTower()
tower.water(m_dot=Quantity(10, 'kg/s'), T_in=Quantity(40, 'degC'))
tower.air(m_dot=Quantity(9, 'kg/s'), T_in=Quantity(30, 'degC'), wet_bulb_temperature=Quantity(24, 'degC'))
tower.solve(NTU=1.5)
```

```python
%%kilojoule
T_w_out = tower.T_out.to('degC')
Delta_T_range = tower.range
Delta_T_approach = tower.approach
q = tower.q.to('kW')
m_dot_evap = tower.evaporation
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{w,\mathrm{out}} &=  \underset{ tower }{ \verb!T_out! }  = 302.37\ \mathrm{K} = 29.215\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}T_{\mathrm{range}} &=  \underset{ tower }{ range }  = 10.785\ \mathrm{\Delta {}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}T_{\mathrm{approach}} &=  \underset{ tower }{ approach }  = 5.2151\ \mathrm{\Delta {}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=  \underset{ tower }{ q }  = 4.5146\times 10^{5}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 451.46\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{evap}} &=  \underset{ tower }{ evaporation }  = 0.16212\ \frac{\mathrm{kg}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

- **The air** is given by its temperature and either `relative_humidity=` or `wet_bulb_temperature=`; its flow is of dry air.
- **The size** is `NTU`, the tower's number of transfer units on the water, `K a V/m_dot_w` (the Merkel number). Give `T_out=` or `approach=` instead to find the size a duty needs.
- **The range** is how much the water is cooled, and **the approach** how far above the wet-bulb temperature it leaves.
- **The leaving air is taken as saturated**, which gives its temperature (`air_T_out`) and the water evaporated (`evaporation`), the make-up the tower needs apart from drift and blowdown.
- **With too little air** the water can't reach the wet-bulb temperature at any size: the air becomes saturated at the water's temperature first. `effectiveness` is the heat rate over the most that the air flow allows.

<!-- kj:setup
# the same tower by the two formulas, with the saturation specific heat over the range found above
humid_air = kj.humidair.Properties()
mdot_a, mdot_w = Quantity(9, 'kg/s'), Quantity(10, 'kg/s')
h_a = humid_air.specific_enthalpy(temperature=Quantity(30, 'degC'), wet_bulb_temperature=Quantity(24, 'degC'))
h_sw = humid_air.specific_enthalpy(temperature=Quantity(40, 'degC'), relative_humidity=1)
h_so = humid_air.specific_enthalpy(temperature=tower.T_out, relative_humidity=1)
m_star = kj.formulas.cooling_tower_capacity_ratio(mdot_a=mdot_a, c_s=(h_sw - h_so)/tower.range, mdot_w=mdot_w,
                                                  c_pw=Quantity(4.186, 'kJ/kg/K'))
assert m_star > 1  # so the effectiveness is found on the water, as the formula's instructions say
epsilon_a = kj.formulas.counterflow_effectiveness(NTU=m_star*1.5*mdot_w/mdot_a, C_r=1/m_star)/m_star
Qdot = kj.formulas.cooling_tower_heat_rate(epsilon_a=epsilon_a, mdot_a=mdot_a, h_sw=h_sw, h_a=h_a)
assert Qdot > tower.q
Markdown("The formulas `cooling_tower_heat_rate` and `cooling_tower_capacity_ratio` do the same with saturated air's "
         "enthalpy taken as a straight line in temperature; for this tower they give "
         f"{Qdot.to('kW'):.1f~P}, {float(Qdot/tower.q) - 1:.0%} more.")
-->
<!-- kj:output plain -->
The formulas `cooling_tower_heat_rate` and `cooling_tower_capacity_ratio` do the same with saturated air's enthalpy taken as a straight line in temperature; for this tower they give 465.5 kW, 3% more.
<!-- kj:end -->

## A cooling coil

`kj.exchangers.CoolingCoil` cools humid air with chilled water or brine in counterflow, and dries the air wherever the coil's surface is below the air's dew point.

![A cooling coil in a duct: air crosses finned tubes whose coolant goes row by row against it, and water condenses on the part of the surface below the dew point](_static/figures/cooling-coil.svg)

```python
coil = kj.exchangers.CoolingCoil()
coil.air(m_dot=Quantity(2, 'kg/s'), T_in=Quantity(27, 'degC'), relative_humidity=0.5)
coil.coolant(m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.19, 'kJ/kg/K'), T_in=Quantity(6, 'degC'))
coil.solve(hA_air=Quantity(8, 'kW/K'), hA_coolant=Quantity(12, 'kW/K'))
```

```python
%%kilojoule
q = coil.q.to('kW')
q_sensible = coil.q_sensible.to('kW')
q_latent = coil.q_latent.to('kW')
m_dot_condensate = coil.condensate
T_a_out = coil.air_T_out.to('degC')
omega_out = coil.humidity_ratio_out
f_wet = coil.wet_fraction
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q &=  \underset{ coil }{ q }  = 4.6397\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 46.397\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{sensible}} &=  \underset{ coil }{ \verb!q_sensible! }  = 3.211\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 32.11\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{latent}} &=  \underset{ coil }{ \verb!q_latent! }  = 1.4287\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 14.287\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{condensate}} &=  \underset{ coil }{ condensate }  = 0.0057583\ \frac{\mathrm{kg}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{a,\mathrm{out}} &=  \underset{ coil }{ \verb!air_T_out! }  = 284.52\ \mathrm{K} = 11.374\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \omega_{\mathrm{out}} &=  \underset{ coil }{ \verb!humidity_ratio_out! }  =  0.0083164  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   f_{\mathrm{wet}} &=  \underset{ coil }{ \verb!wet_fraction! }  =  0.80798  
> \end{aligned}
> $$
<!-- kj:end -->

- **`hA_air`** is the air side's conductance: its convection coefficient times its surface, with fins counted at their efficiency. **`hA_coolant`** is the conductance from the surface to the coolant: the tube wall and the coolant's coefficient times its surface, in series.
- **The surface temperature is found at each point** of the coil, where what the air gives the surface, by convection and by the vapor that condenses, is what the coolant takes from it. Vapor is taken to diffuse to the surface as heat does (a Lewis number of 1).
- **Where the surface is above the dew point the coil is dry** and is an ordinary counterflow exchanger; `wet_fraction` is the share of the surface that is wet.
- **The air's flow is of dry air**, as in the humid air properties.

## The formulas behind it, and their sources

Every relation these tools use is a formula of the library too, with its source, its assumptions and its range. A solved exchanger, tower or coil names the ones it used, and `kj.Sources()` at the end of a notebook lists their sources with the rest, as it does for a formula that a cell evaluates.

```python
for solved in (hx, condenser, tower, coil):
    for formula in solved.formulas:
        print(formula.id, [citation.short for citation in formula.citations])
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> shell_and_tube_effectiveness ['Kays and London (1984)']
> log_mean_temperature_difference []
> lmtd_rate_equation []
> merkel_number ['Merkel (1925)', 'Kloppers and Kröger (2005)']
> cooling_coil_surface_balance ['Threlkeld (1970)', 'Braun et al. (1989)']
> wet_surface_condensation_rate ['Threlkeld (1970)', 'Braun et al. (1989)']
> ```
<!-- kj:end -->

The log mean temperature difference is a definition, and the library gives it no source.

| The tool | Its formula |
| --- | --- |
| `'counterflow'`, `'parallel flow'` | `counterflow_effectiveness`, `parallel_flow_effectiveness`; followed from end to end, `log_mean_temperature_difference` and `lmtd_rate_equation` on each part |
| `'cross flow'`, neither mixed | `cross_flow_unmixed_series_effectiveness` |
| `'cross flow'`, both mixed | `cross_flow_both_mixed_effectiveness` |
| `'cross flow'`, one mixed | `cross_flow_cmax_mixed_effectiveness` or `cross_flow_cmin_mixed_effectiveness`, by which stream is the mixed one |
| shell `'E'` with 1, 2, 3 or 4 tube passes | `counterflow_effectiveness`, `shell_and_tube_effectiveness`, `three_tube_pass_shell_effectiveness`, `four_tube_pass_shell_effectiveness` |
| shell `'E'` with 5 to 16 | `tube_passes_shell_effectiveness` |
| shell `'J'` with 1, 2 or 4 tube passes | `divided_flow_shell_effectiveness` |
| shell `'J'` with any other number | `tube_passes_divided_flow_shell_effectiveness` |
| shells `'G'` and `'H'` | `split_flow_shell_effectiveness`, `double_split_flow_shell_effectiveness` |
| `shells=2` and more | with the shell's own, `multiple_shell_pass_effectiveness` |
| a stream at one temperature (`C=math.inf`) | `single_stream_effectiveness` |
| `correction_factor` | the arrangement's, and `lmtd_correction_from_ntu` |
| `regenerator_effectiveness` | `periodic_regenerator_effectiveness` |
| `axial_conduction_effectiveness` | `conducting_wall_effectiveness` |
| `CoolingTower` | `merkel_number`, whose integral the tower takes over many more temperatures than the formula's four |
| `CoolingCoil` | `cooling_coil_surface_balance` and `wet_surface_condensation_rate`, at each point along the coil |

More formulas for heat exchangers:

| Formula | Gives |
| --- | --- |
| `heat_exchanger_effectiveness`, `number_of_transfer_units`, `capacity_rate_ratio` | the definitions of the effectiveness method |
| `temperature_effectiveness`, `fluid_transfer_units`, `fluid_capacity_rate_ratio`, `effectiveness_from_temperature_effectiveness` | the same on one fluid: P, NTU and R |
| `cross_flow_unmixed_effectiveness` | the one-line approximation for cross flow with neither fluid mixed |
| `series_exchangers_effectiveness` | two exchangers that both fluids pass through in turn |
| `lmtd_correction_factor` | the correction for a shell with two tube passes, from the terminal temperatures |
| `regenerator_effectiveness`, `matrix_nusselt_number`, `matrix_friction_factor` | a one-line fit for a regenerator, and the screens and felts its matrix is made of |
| `cooling_tower_heat_rate`, `cooling_tower_capacity_ratio` | a cooling tower by the effectiveness method |
