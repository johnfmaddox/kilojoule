---
title: Heat exchangers
status: draft
updated: 2026-12-31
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
| `U=` with any of the others | the area too, `hx.A` |
| `fouling=` with `U=` or `UA=` | the exchanger in service, with deposits on its surfaces ([Fouling](#fouling)) |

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
| `hx.A`, `hx.U` | its area and its overall coefficient, when it was solved with `U=` |
| `hx.cleanliness`, `hx.over_surface`, `hx.A_clean`, `hx.clean()` | what fouling costs it ([Fouling](#fouling)) |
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

## Fouling

Deposits build up on an exchanger's surfaces in service: scale, sediment, corrosion, biological growth. They add a resistance in series with the others, the fouling resistance, and the exchanger is built with enough extra area to do its duty with them.

![A tube when clean and after a time in service, with deposits on its inner and outer surfaces](../kilojoule/formulas/heat_transfer/figures/fouled_tube.svg)

`fouling=` in `solve` takes that resistance. `U` is then the clean exchanger's coefficient, and the exchanger is solved as it is in service. Sizing the shell-and-tube exchanger above for the same hot outlet of 80 °C, with a clean coefficient of 1200 W/m²·K and a fouling resistance of 0.0004 m²·K/W:

```python
service = kj.exchangers.HeatExchanger('shell and tube', shell='E', tube_passes=2)
service.stream('hot', C=Quantity(4.2, 'kW/K'), T_in=Quantity(150, 'degC'), T_out=Quantity(80, 'degC'))
service.stream('cold', m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(20, 'degC'))
service.solve(U=Quantity(1200, 'W/m^2/K'), fouling=Quantity(0.0004, 'm^2*K/W'))
```

```python
%%kilojoule
A_f = service.A
A_c = service.A_clean
CF = service.cleanliness
OS = service.over_surface
q_new = service.clean().q.to('kW')
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   A_{f} &=  \underset{ service }{ A }  = 5.8162\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{c} &=  \underset{ service }{ \verb!A_clean! }  = 3.9299\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{CF} &=  \underset{ service }{ cleanliness }  =  0.67568  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{OS} &=  \underset{ service }{ \verb!over_surface! }  =  0.48  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{new}} &=  \underset{ service.clean() }{ q }  = 3.3598\times 10^{5}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = 335.98\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

The fouled exchanger needs 48% more area than a clean one would, and while it is new it transfers more than its duty of 294 kW.

| Result | What it is |
| --- | --- |
| `hx.U`, `hx.U_clean` | the overall coefficient in service, and clean |
| `hx.cleanliness` | the cleanliness factor: the coefficient in service over the clean one |
| `hx.over_surface` | the extra area fouling calls for, as a fraction of the area a clean exchanger needs for the same heat rate |
| `hx.A_clean` | that clean area |
| `hx.clean()` | the same exchanger without its deposits, solved: what it does when new or just cleaned |

A line that ends in the solved exchanger shows the steps, with the fouling lines among them:

```python
%%kilojoule
service  #[show=r]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   C_{c} &=  6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{\mathrm{min}} &=  4{\color{gray}{.2}}\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{\mathrm{max}} &=  6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{r} &=  0.6{\color{gray}{70}} 
> \end{aligned}
> $$
>
> Heat capacity rate ratio. 0 <= C\_r <= 1. C\_r = 0 when one stream boils or condenses, since its heat capacity rate is then infinite.
>
> $$
> \begin{aligned}
>   q_{\mathrm{max}} &=  5{\color{gray}{46}}\ \mathrm{kW} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=  29{\color{gray}{4}}\ \mathrm{kW} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon &=  0.53846 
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
>   \mathrm{UA} &=  4{\color{gray}{.72}}\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   U_{f} &=  8{\color{gray}{11}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} 
> \end{aligned}
> $$
>
> Overall heat transfer coefficient of a fouled surface, from Lienhard V and Lienhard IV (2024), Eq. 2.36. Deposits add a resistance in series with the others. Rprimeprime\_f is for a unit of the area that U is based on, and is of the order of 1e-4 m^2 K/W for most liquids: it matters where U\_c is large (U\_c\*Rprimeprime\_f is not small) and hardly at all where a gas side limits U.
>
> $$
> \begin{aligned}
>   A &=  5{\color{gray}{.82}}\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{CF} &=  0.6{\color{gray}{76}} 
> \end{aligned}
> $$
>
> Cleanliness factor. 1 for a clean surface, less as deposits build up. With fouled\_overall\_coefficient, CF = 1/(1 + U\_c\*Rprimeprime\_f): the same deposit costs an exchanger with a large clean coefficient more than one with a small coefficient.
>
> $$
> \begin{aligned}
>   \mathrm{OS} &=  0{\color{gray}{.48}} 
> \end{aligned}
> $$
>
> Extra area for fouling. For the same heat rate and mean temperature difference, U\_f\*A\_f = U\_c\*A\_c, so A\_f/A\_c = U\_c/U\_f = 1 + U\_c\*Rprimeprime\_f and OS = A\_f/A\_c - 1. It is the cleanliness factor's other face: OS = 1/CF - 1.
>
> $$
> \begin{aligned}
>   T_{c,\mathrm{out}} &=  6{\color{gray}{6.9}}\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
<!-- kj:end -->

- **The resistance is for a unit of the area `U` is based on.** With deposits on both surfaces of a tube, add the two on one area first: `kj.formulas.total_fouling_resistance` scales the inner surface's by the ratio of the areas.
- **With `UA=` and no `U`**, give the whole resistance, in K/W: `hx.solve(UA=..., fouling=Quantity(2e-5, 'K/W'))`. `UA` is then the clean exchanger's conductance.
- **With a coefficient for each phase** (`U=` a function), the resistance is added in every part, and the cleanliness is the area a clean exchanger needs over this one's.
- **No values are built in.** A fouling resistance depends on the fluid, its velocity and temperature, the surface, and the time between cleanings, and published values are rough. It is of the order of 0.0001 m²·K/W for most liquids, so it matters where the clean coefficient is large, as in a water-to-water exchanger, and hardly at all where a gas side limits the coefficient (Lienhard and Lienhard, 2024, Table 2.3).

![The cleanliness factor and the extra area that fouling calls for, against the clean coefficient times the fouling resistance](../kilojoule/formulas/heat_transfer/figures/fouling_cleanliness.svg)

## Pressure drop and pumping power

`kj.exchangers.Passage` is the tubes or channels one stream goes through. It finds the stream's pressure drop there and the power to pump it, from the library's friction formulas.

![A stream's path through the tubes of an exchanger with two passes: in at one header, along half the tubes, around in the far header and back along the rest](../kilojoule/formulas/fluids/figures/tube_passes.svg)

Forty tubes of 16 mm bore and 3 m long, in two passes, with 6 kg/s of water at a mean temperature of 40 °C. The properties are looked up at the stream's mean temperature, and the line that solves the passage shows its steps:

```python
tubes = kj.exchangers.Passage(D=Quantity(16, 'mm'), L=Quantity(3, 'm'), tubes=40, passes=2,
                              roughness=Quantity(0.0015, 'mm'), K_pass=1.5)
```

```python
%%kilojoule
T_m = Quantity(40, 'degC')
p = Quantity(2, 'bar')
rho = water.rho(T=T_m, p=p)
mu = water.mu(T=T_m, p=p)
tubes.solve(m_dot=Quantity(6, 'kg/s'), rho=rho, mu=mu, efficiency=0.7)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{m} &=  40\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p &=  2\ \mathrm{bar} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{m}, p = p \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 40\ \mathrm{{}^{\circ}C}, p = 2\ \mathrm{bar} \right) = 992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu &=  \underset{ \mathrm{water} }{ \mu }\left( T = T_{m}, p = p \right)  = \underset{ \mathrm{water} }{ \mu }\left( T = 40\ \mathrm{{}^{\circ}C}, p = 2\ \mathrm{bar} \right) = 0.00065{\color{gray}{27}}\ \mathrm{Pa} \cdot \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{c} &=  \frac{  \pi  \cdot  {D}^{2}  }{ 4 } \\
>     &= \frac{   3.1416   \cdot  {\left(16\ \mathrm{mm} \right)}^{2}  }{ 4 } \\
>     &= 201.06\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   V &=  \frac{  \dot{m}  \cdot  N_{p}  }{   \rho  \cdot  N_{t}   \cdot  A_{c}  } \\
>     &= \frac{  6\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot   2   }{   992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot   40    \cdot  201.06\ \mathrm{mm}^{2}  } \cdot \left( \frac{ 10^{6}\ \mathrm{mm}^{2} }{ 1\ \mathrm{m}^{2} } \right) \\
>     &= 1.5037{\color{gray}{17}}\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Velocity in the tubes of a multipass exchanger. Each pass has N\_t/N\_p tubes side by side, which share the flow. A\_c is the flow area of one tube, pi\*D\*\*2/4 for a round one. More passes for the same tubes mean a higher velocity: a better convection coefficient, and a pressure drop that rises with about the cube of the number of passes.
>
> $$
> \begin{aligned}
>   Re_{D} &=  \frac{   \rho  \cdot  V   \cdot  D  }{ \mu } \\
>     &= \frac{ 992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  1.5037{\color{gray}{17}}\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  16\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{Pa} \cdot \mathrm{s} }{ 1000\ \mathrm{kg} \cdot \mathrm{mm}/\left(\mathrm{m}^{2} \cdot \mathrm{s}\right) } \right) }{ 0.00065{\color{gray}{27}}\ \mathrm{Pa} \cdot \mathrm{s} } \\
>     &= 3.6{\color{gray}{57}}\times 10^{4}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   f &=  \mathrm{ \underset{ formulas }{ \verb!moody_friction_factor! } }\left( \mathrm{ \verb!Re_D! } = Re_{D}, \mathrm{ epsilon } = \epsilon, \mathrm{ D } = D \right)  = \mathrm{ \underset{ formulas }{ \verb!moody_friction_factor! } }\left( \mathrm{ \verb!Re_D! } = 3.6{\color{gray}{57}}\times 10^{4}, \mathrm{ epsilon } = 0.001{\color{gray}{5}}\ \mathrm{mm}, \mathrm{ D } = 16\ \mathrm{mm} \right) = 0.02{\color{#CC5F14}{27}}{\color{gray}{08}}
> \end{aligned}
> $$
>
> Moody friction factor, from Moody (1944); Colebrook (1939). $\mathrm{Re}_ D > \mathrm{Re}_ {cr}$: $\frac{ 1 }{ \sqrt{f} } = -2.0  \cdot  \mathrm{ log10 }\left( \frac{ \frac{ \epsilon }{ D } }{ 3.7 } + \frac{ 2.51 }{  \mathrm{Re}_ D  \cdot  \sqrt{f}  } \right)$, with $\mathrm{Re}_ {cr} = 2300$ (its default). Laminar, f = 64/Re\_D, up to the critical Reynolds number Re\_cr (2300 unless given); Colebrook above, implicit in f (kiloJoule solves it numerically). Haaland is an explicit approximation within about 2 %. Uncertainty: ±15 %.
>
> $$
> \begin{aligned}
>   \Delta{}p &=  \frac{    N_{p}  \cdot  \left( \frac{  f  \cdot  L  }{ D } + K_{p} \right)   \cdot  \rho   \cdot  {V}^{2}  }{ 2 } \\
>     &= \frac{     2   \cdot  \left( \frac{  0.02{\color{#CC5F14}{27}}{\color{gray}{08}}  \cdot  3\ \mathrm{m}  }{ 16\ \mathrm{mm} } + 1.5 \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \right)   \cdot  992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}   \cdot  {\left(1.5037{\color{gray}{17}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{ 2 } \cdot \left( \frac{ 1\ \mathrm{kPa} }{ 1\ \mathrm{kg}/\left(\mathrm{mm} \cdot \mathrm{s}^{2}\right) } \right) \\
>     &= 1{\color{#CC5F14}{2.9}}{\color{gray}{18}}\ \mathrm{kPa}
> \end{aligned}
> $$
>
> Pressure drop through the tubes of a multipass exchanger, from Moody (1944). The Darcy-Weisbach equation for the N\_p passes in series, each of length L, with each pass's fittings as a loss coefficient K\_p on the velocity in the tubes. V is the velocity in the tubes (tube\_pass\_velocity) and D their diameter (the hydraulic diameter for channels that are not round).
>
> $$
> \begin{aligned}
>   \dot{V} &=  \frac{ \dot{m} }{ \rho } \\
>     &= \frac{ 6\ \frac{\mathrm{kg}}{\mathrm{s}} }{ 992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 1000\ \mathrm{l} }{ 1\ \mathrm{m}^{3} } \right) \\
>     &= 6.046{\color{gray}{80}}\ \frac{\mathrm{l}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{pump}} &=   \Delta{}p  \cdot  \dot{V} \\
>     &= 1{\color{#CC5F14}{2.9}}{\color{gray}{18}}\ \mathrm{kPa}  \cdot  6.046{\color{gray}{80}}\ \frac{\mathrm{l}}{\mathrm{s}} \cdot \left( \frac{ 1\ \mathrm{W} }{ 1\ \mathrm{kPa} \cdot \mathrm{l}/\mathrm{s} } \right) \\
>     &= 7{\color{#CC5F14}{8}}{\color{gray}{.11}}\ \mathrm{W}
> \end{aligned}
> $$
>
> Pumping power. Vdot is the volume flow rate, mdot/rho. Divide by the pump's efficiency for the shaft power.
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{shaft}} &=  \frac{ \dot{W}_{\mathrm{pump}} }{ \eta_{\mathrm{pump}} } \\
>     &= \frac{ 7{\color{#CC5F14}{8}}{\color{gray}{.11}}\ \mathrm{W} }{  0.7  } \\
>     &= 1{\color{#CC5F14}{11}}{\color{gray}{.59}}\ \mathrm{W}
> \end{aligned}
> $$
<!-- kj:end -->

| Option of `Passage` | What it is |
| --- | --- |
| `D`, `L` | a tube's inner diameter and the length of one pass |
| `tubes`, `passes` | how many tubes there are, all passes together, and how many passes they are divided evenly among |
| `roughness` | the wall's roughness height; smooth if left out |
| `K_pass` | the loss coefficients of one pass added up, on the velocity in the tubes; 0 if left out, which is friction alone |
| `flow_area`, `laminar` | for channels that are not round tubes: one channel's flow area, with `D` its hydraulic diameter, and the friction factor times the Reynolds number of laminar flow in it (64 in a round tube, 96 between wide plates) |

| Result | What it is |
| --- | --- |
| `tubes.pressure_drop` | the stream's pressure drop |
| `tubes.friction_pressure_drop`, `tubes.fittings_pressure_drop` | its two parts: friction along the tubes, and the passes' fittings |
| `tubes.pumping_power`, `tubes.shaft_power` | the power given to the stream, and the power to the pump's shaft at its `efficiency` |
| `tubes.velocity`, `tubes.Re`, `tubes.f` | the velocity in the tubes, the Reynolds number and the friction factor |
| `tubes.surface_area`, `tubes.flow_area` | the surface the stream wets, all tubes together, and one tube's flow area |
| `tubes.table()`, `tubes.steps()` | the solution as text, and its steps |

- **`K_pass` is yours to choose.** A pass has a sudden contraction into the tubes and a sudden expansion out of them, which `kj.formulas.sudden_contraction_loss` and `sudden_expansion_loss` give, and a turn in the header between passes. Design texts allow a few velocity heads for each pass.
- **The friction factor** is the library's `moody_friction_factor`: laminar up to a Reynolds number of 2300, and Colebrook's equation above. Between 2300 and about 4000 the flow is neither, and the result comes with a warning.
- **Properties are taken at one temperature**, the stream's mean, and the density is taken as constant. A gas whose density changes much through the exchanger needs `kj.formulas.compact_core_pressure_drop`, which has the acceleration term.
- **The shell side of a baffled shell is not here.** Its flow goes across the tubes and through the baffle windows, with leaks around both, and no open source gives a method for it that could be built in. `kj.formulas.tube_bank_pressure_drop` gives the drop across a bank of tubes from chart values.

### Size against pumping power

A smaller exchanger does the same duty if the fluid moves faster, since the convection coefficient rises with velocity, but the pressure drop rises faster. The [optimizer](optimizer.md) lays that trade out. Here 4 kg/s of water is heated from 20 °C to 70 °C by steam condensing at 120 °C on the outside of 16 mm tubes, and the choice is how many tubes share the flow:

```python
import math

T_m, p = Quantity(45, 'degC'), Quantity(2, 'bar')
rho, mu, k, Pr, c_p = (getattr(water, name)(T=T_m, p=p) for name in ('rho', 'mu', 'k', 'Pr', 'c_p'))
m_dot, D = Quantity(4, 'kg/s'), Quantity(16, 'mm')
h_o, R_f = Quantity(9000, 'W/m^2/K'), Quantity(0.0002, 'm^2*K/W')

def area(N_t):
    """The area the duty needs with N_t tubes side by side"""
    V = kj.formulas.tube_pass_velocity(mdot=m_dot, rho=rho, N_t=N_t, A_c=math.pi*D**2/4)
    Re_D = (rho*V*D/mu).to('')
    f = kj.formulas.moody_friction_factor(Re_D=Re_D, epsilon=Quantity(0, 'mm'), D=D)
    h_i = (kj.formulas.gnielinski(Re_D=Re_D, Pr=Pr, f=f)*k/D).to('W/m^2/K')
    heater = kj.exchangers.HeatExchanger('counterflow')
    heater.stream('hot', C=math.inf, T_in=Quantity(120, 'degC'))
    heater.stream('cold', m_dot=m_dot, c_p=c_p, T_in=Quantity(20, 'degC'), T_out=Quantity(70, 'degC'))
    return heater.solve(U=1/(1/h_i + 1/h_o), fouling=R_f).A

def pumping(N_t):
    """The power to pump the water through them"""
    L = area(N_t)/(N_t*math.pi*D)
    passage = kj.exchangers.Passage(D=D, L=L, tubes=N_t, K_pass=1.5)
    return passage.solve(m_dot=m_dot, rho=rho, mu=mu).pumping_power
```

```python
%%kilojoule
N_t = kj.Design(values=[10, 15, 20, 30, 40, 60])
A = area(N_t)
P_pump = pumping(N_t)
front = kj.tradeoff(minimize=[A, P_pump])  #[plot]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu N_{t}}}} &=  {??} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu A}}} &=  \mathrm{ area }\left( {\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu N_{t}}}} \right) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu P_{\mathrm{pump}}}}} &=  \mathrm{ pumping }\left( {\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu N_{t}}}} \right) 
> \end{aligned}
> $$
>
> **Trade-off** between $A$ (minimized) and $P_{\mathrm{pump}}$ (minimized) over ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu N_{t}}}} \in \lbrace 10, 15, 20, 30, 40, 60 \rbrace$: each of the 6 values tried, and those another beats on every objective dropped; 6 points evaluated, 6 on the front.
>
> *The trade-off between A and P\_pump over N\_t: the 6 designs on its front*
>
> | $N_{t}$ | $A$ [m²] | $P_{\mathrm{pump}}$ [W] |
> |:---|---|---|
> | 10 | 4.686 | 108.937 |
> | 15 | 5.133 | 39.825 |
> | 20 | 5.561 | 19.867 |
> | 30 | 6.386 | 7.668 |
> | 40 | 7.191 | 3.987 |
> | 60 | 8.791 | 1.638 |
>
> <figure style="text-align:center">![What the cell draws](_static/guides/exchangers-12.png)<figcaption>The trade-off between A and P_pump over N_t: its front</figcaption></figure>
>
> **Unknowns**
>
> - ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu N_{t}}}}$ is a design variable on line 2; no units; one of $10$, $15$, $20$, $30$, $40$, $60$; explored in the trade-off on line 5, not fixed
> - ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu A}}}$ (line 3) depends on ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu N_{t}}}}$; no units: declare them with `A = Unknown('units')`
> - ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu P_{\mathrm{pump}}}}}$ (line 4) depends on ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu N_{t}}}}$; no units: declare them with `P_pump = Unknown('units')`
<!-- kj:end -->

Every design is on the front: fewer tubes always mean less area and more pumping power. Which is best depends on what each costs. With prices for the area and the energy, `kj.minimize` of their sum picks one design.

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
| `fouling=` | `fouled_overall_coefficient`, `cleanliness_factor` and `fouling_over_surface` |
| `Passage` | `tube_pass_velocity`, `moody_friction_factor`, `tube_passes_pressure_drop` and `pumping_power` |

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
| `overall_heat_transfer_coefficient`, `tube_overall_heat_transfer_coefficient`, `total_fouling_resistance` | the overall coefficient from each side's convection, fouling and the wall |
| `darcy_weisbach`, `minor_loss`, `sudden_contraction_loss`, `sudden_expansion_loss`, `compact_core_pressure_drop`, `tube_bank_pressure_drop` | pressure drops of pipes, fittings, compact cores and tube banks |
