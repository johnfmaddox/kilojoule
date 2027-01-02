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
hx.hot(C=Quantity(4.2, 'kW/K'), T_in=Quantity(150, 'degC'))
hx.cold(m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(20, 'degC'))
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
>   q &=  \underset{ hx }{ q }  = 3.5{\color{gray}{56}}\times 10^{5}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(35{\color{gray}{5.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.8}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon &=  \underset{ hx }{ effectiveness }  = 0.65{\color{gray}{13}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0086}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   F &=  \underset{ hx }{ F }  = 0.67{\color{gray}{89}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0076}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{h,\mathrm{out}} &=  \underset{ hx.hot }{ \verb!T_out! }  = 33{\color{gray}{8.5}}\ \mathrm{K} = \left(6{\color{gray}{5.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.1}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{c,\mathrm{out}} &=  \underset{ hx.cold }{ \verb!T_out! }  = 34{\color{gray}{9.9}}\ \mathrm{K} = \left(7{\color{gray}{6.7}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.5}}}\right)\ \mathrm{{}^{\circ}C}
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

`hx.hot` and `hx.cold` are the two streams. Call one to say what it is, as `hx.hot(...)`, and read its temperatures from it afterward, as `hx.hot.T_out`:

| Call | The stream |
| --- | --- |
| `hx.hot(C=..., T_in=...)` | a heat capacity rate that stays the same |
| `hx.hot(m_dot=..., c_p=..., T_in=...)` | the same, from its flow rate and specific heat |
| `hx.hot(T=...)` | a fluid that condenses or evaporates at one temperature |
| `hx.hot(fluid=..., m_dot=..., p=..., T_in=...)` | a fluid whose properties are looked up along the exchanger |

Every tool on this page takes its streams this way: a cooling tower has `tower.water(...)` and `tower.air(...)`, and the cooled water's temperature is `tower.water.T_out`.

> [!note] Give each input its units
>
> An input that has units is a quantity, in whatever units you have it: `T_in=Quantity(150, 'degC')`. A plain number there is an error, since 150 could be in °C or in K. Inputs without units, such as `effectiveness=`, `NTU=` and `relative_humidity=`, are plain numbers.

Add `T_out=...` when a stream's outlet temperature is known; that takes the place of what `solve` would be given. Call the stream again to change it, and then solve the exchanger again.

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
| `hx.off_design(...)` | the exchanger at the same size as one input changes ([Off the design point](#off-the-design-point)) |
| `hx.table()` | the streams and the solution, as text |
| `hx.steps()` | the lines that find the same by hand, shown as calculations ([Showing the steps](#showing-the-steps)) |

Sizing the exchanger above for a hot outlet of 80 °C:

```python
hx = kj.exchangers.HeatExchanger('shell and tube', shell='E', tube_passes=2)
hx.hot(C=Quantity(4.2, 'kW/K'), T_in=Quantity(150, 'degC'), T_out=Quantity(80, 'degC'))
hx.cold(m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(20, 'degC'))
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
>   \mathrm{UA} &=  \underset{ hx }{ UA }  = 4{\color{gray}{.72}}\times 10^{3}\ \frac{\mathrm{W}}{\mathrm{K}} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(4{\color{gray}{.72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.14}}}\right)\ \frac{\mathrm{kW}}{\mathrm{K}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   F &=  \underset{ hx }{ F }  = 0.87{\color{gray}{90}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0086}}} 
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
>     &= 1.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  4.18\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= \left(6{\color{gray}{.27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \frac{\mathrm{kW}}{\mathrm{K}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{\mathrm{min}} &=  C_{h}  = \left(4.2{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{\mathrm{max}} &=  C_{c}  = \left(6{\color{gray}{.27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> Heat capacity rate ratio:
>
> $$
> \begin{aligned}
>   C_{r} &=  \frac{ C_{\mathrm{min}} }{ C_{\mathrm{max}} } \\
>     &= \frac{ 4.2\ \frac{\mathrm{kW}}{\mathrm{K}} }{ 6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}} } \\
>     &= 0.6{\color{gray}{70}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.027}}}
> \end{aligned}
> $$
>
> where $C_{\mathrm{min}}$ is the smaller heat capacity rate and $C_{\mathrm{max}}$ is the larger heat capacity rate. $0 \le C_{r} \le 1$. $C_{r} = 0$ when one stream boils or condenses, since its heat capacity rate is then infinite.
>
> $$
> \begin{aligned}
>   q_{\mathrm{max}} &=   C_{\mathrm{min}}  \cdot  \left(  T_{h,\mathrm{in}} - T_{c,\mathrm{in}}  \right) \\
>     &=  4.2\ \frac{\mathrm{kW}}{\mathrm{K}}  \cdot  \left(  150\ \mathrm{{}^{\circ}C} - 20\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(54{\color{gray}{6.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 7.4}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=   C_{h}  \cdot  \left(  T_{h,\mathrm{in}} - T_{h,\mathrm{out}}  \right) \\
>     &=  4.2\ \frac{\mathrm{kW}}{\mathrm{K}}  \cdot  \left(  150\ \mathrm{{}^{\circ}C} - 80\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(29{\color{gray}{4.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.0}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon &=  \frac{ q }{ q_{\mathrm{max}} } \\
>     &= \frac{ 29{\color{gray}{4.0}}\ \mathrm{kW} }{ 54{\color{gray}{6.0}}\ \mathrm{kW} } \\
>     &= 0.53846
> \end{aligned}
> $$
>
> Effectiveness, shell and tube, one shell pass (Kays and London, 1984):
>
> $$
> \begin{aligned}
>   \epsilon_{1} &= \frac{ 2 }{ 1 + C_{r} + \frac{  \sqrt{1 + {C_{r}}^{2}}  \cdot  \left( 1 + \mathrm{ exp }\left(  -\mathrm{NTU}_1  \cdot  \sqrt{1 + {C_{r}}^{2}}  \right) \right)  }{  1 - \mathrm{ exp }\left(  -\mathrm{NTU}_1  \cdot  \sqrt{1 + {C_{r}}^{2}}  \right)  } }
> \end{aligned}
> $$
>
> where $\epsilon_{1}$ is the effectiveness of one shell pass, $C_{r}$ is the heat capacity rate ratio, and $\mathrm{NTU}_ 1$ is the number of transfer units of one shell pass. For one shell pass, $\epsilon = \epsilon_{1}$ and $\mathrm{NTU} = \mathrm{NTU}_ 1$. For $n$ shell passes, $\mathrm{NTU}_ 1 = \mathrm{NTU}/n$, from the area of one shell, and `multiple_shell_pass_effectiveness` combines them.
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
>     &=  1.1{\color{gray}{23}}  \cdot  4.2\ \frac{\mathrm{kW}}{\mathrm{K}} \\
>     &= \left(4{\color{gray}{.72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.14}}}\right)\ \frac{\mathrm{kW}}{\mathrm{K}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{c,\mathrm{out}} &=  T_{c,\mathrm{in}} + \frac{ q }{ C_{c} } \\
>     &= 20\ \mathrm{{}^{\circ}C} + \frac{ 29{\color{gray}{4.0}}\ \mathrm{kW} }{ 6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}} } \\
>     &= \left(6{\color{gray}{6.9}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.9}}}\right)\ \mathrm{{}^{\circ}C}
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
condenser.hot(fluid=r134a, m_dot=Quantity(0.050, 'kg/s'), p=Quantity(1, 'MPa'), T_in=Quantity(70, 'degC'))
condenser.cold(fluid=water, m_dot=Quantity(0.400, 'kg/s'), p=Quantity(1, 'atm'), T_in=Quantity(20, 'degC'))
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
>   q &=  \underset{ condenser }{ q }  = 1.1{\color{gray}{01}}\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(11{\color{gray}{.01}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.17}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{UA} &=  \underset{ condenser }{ UA }  = \left(7{\color{gray}{10}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 13}}}\right)\ \frac{\mathrm{W}}{\mathrm{K}} 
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
>   q &=  \underset{ condenser }{ q }  = 1.1{\color{gray}{22}}\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(11{\color{gray}{.22}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.17}}}\right)\ \mathrm{kW}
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
service.hot(C=Quantity(4.20, 'kW/K'), T_in=Quantity(150, 'degC'), T_out=Quantity(80, 'degC'))
service.cold(m_dot=Quantity(1.5, 'kg/s'), c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(20, 'degC'))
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
>   A_{f} &=  \underset{ service }{ A }  = \left(5{\color{gray}{.82}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.29}}}\right)\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{c} &=  \underset{ service }{ \verb!A_clean! }  = \left(3.9{\color{gray}{30}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.081}}}\right)\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{CF} &=  \underset{ service }{ cleanliness }  = 0.6{\color{gray}{76}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.031}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{OS} &=  \underset{ service }{ \verb!over_surface! }  = 0.4{\color{gray}{80}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.068}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{new}} &=  \underset{ service.clean() }{ q }  = 3.3{\color{gray}{60}}\times 10^{5}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(33{\color{gray}{6.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.5}}}\right)\ \mathrm{kW}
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
>   C_{\mathrm{min}} &=  4.20\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{\mathrm{max}} &=  6{\color{gray}{.27}}\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> Heat capacity rate ratio:
>
> $$
> \begin{aligned}
>   C_{r} &=  0.6{\color{gray}{70}} 
> \end{aligned}
> $$
>
> $0 \le C_{r} \le 1$. $C_{r} = 0$ when one stream boils or condenses, since its heat capacity rate is then infinite.
>
> $$
> \begin{aligned}
>   q_{\mathrm{max}} &=  546{\color{gray}{.00}}\ \mathrm{kW} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=  294{\color{gray}{.00}}\ \mathrm{kW} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon &=  0.53846 
> \end{aligned}
> $$
>
> Effectiveness, shell and tube, one shell pass (Kays and London, 1984):
>
> $$
> \begin{aligned}
>   \epsilon_{1} &= \frac{ 2 }{ 1 + C_{r} + \frac{  \sqrt{1 + {C_{r}}^{2}}  \cdot  \left( 1 + \mathrm{ exp }\left(  -\mathrm{NTU}_1  \cdot  \sqrt{1 + {C_{r}}^{2}}  \right) \right)  }{  1 - \mathrm{ exp }\left(  -\mathrm{NTU}_1  \cdot  \sqrt{1 + {C_{r}}^{2}}  \right)  } }
> \end{aligned}
> $$
>
> where $\epsilon_{1}$ is the effectiveness of one shell pass, $C_{r}$ is the heat capacity rate ratio, and $\mathrm{NTU}_ 1$ is the number of transfer units of one shell pass. For one shell pass, $\epsilon = \epsilon_{1}$ and $\mathrm{NTU} = \mathrm{NTU}_ 1$. For $n$ shell passes, $\mathrm{NTU}_ 1 = \mathrm{NTU}/n$, from the area of one shell, and `multiple_shell_pass_effectiveness` combines them.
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
>   \mathrm{UA} &=  4.7{\color{gray}{16}}\ \frac{\mathrm{kW}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> Overall heat transfer coefficient of a fouled surface (Lienhard V and Lienhard IV, 2024, Eq. 2.36):
>
> $$
> \begin{aligned}
>   U_{f} &=  8{\color{gray}{11}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} 
> \end{aligned}
> $$
>
> where $U_{f}$ is the overall heat transfer coefficient, fouled. Deposits add a resistance in series with the others. ${{R}'}'_ {f}$ is for a unit of the area that $U$ is based on, and is of the order of 1e-4 $\mathrm{m^{2}\thinspace K/W}$ for most liquids: it matters where $U_{c}$ is large ($U_{c}\thinspace {{R}'}'_ {f}$ is not small) and hardly at all where a gas side limits $U$.
>
> $$
> \begin{aligned}
>   A &=  5{\color{gray}{.82}}\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> Cleanliness factor:
>
> $$
> \begin{aligned}
>   \mathrm{CF} &=  0.6{\color{gray}{76}} 
> \end{aligned}
> $$
>
> 1 for a clean surface, less as deposits build up. With `fouled_overall_coefficient`, $\mathit{CF} = 1/(1 + U_{c}\thinspace {{R}'}'_ {f})$: the same deposit costs an exchanger with a large clean coefficient more than one with a small coefficient.
>
> Extra area for fouling:
>
> $$
> \begin{aligned}
>   \mathrm{OS} &=  0.4{\color{gray}{80}} 
> \end{aligned}
> $$
>
> where $\mathrm{OS}$ is the extra area for fouling, as a fraction of the clean area. For the same heat rate and mean temperature difference, $U_{f}\thinspace A_{f} = U_{c}\thinspace A_{c}$, so $A_{f}/A_{c} = U_{c}/U_{f} = 1 + U_{c}\thinspace {{R}'}'_ {f}$ and $\mathit{OS} = A_{f}/A_{c} - 1$. It is the cleanliness factor's other face: $\mathit{OS} = 1/\mathrm{CF} - 1$.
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
tubes = kj.exchangers.Passage(D=Quantity(16, 'mm'), L=Quantity(3, 'm'), tubes=40, tube_passes=2,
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
>   \rho &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{m}, p = p \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 40\ \mathrm{{}^{\circ}C}, p = 2\ \mathrm{bar} \right) = \left(992.2{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.030}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu &=  \underset{ \mathrm{water} }{ \mu }\left( T = T_{m}, p = p \right)  = \underset{ \mathrm{water} }{ \mu }\left( T = 40\ \mathrm{{}^{\circ}C}, p = 2\ \mathrm{bar} \right) = \left(0.00065{\color{gray}{27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000065}}}\right)\ \mathrm{Pa} \cdot \mathrm{s}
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
> Velocity in the tubes of a multipass exchanger:
>
> $$
> \begin{aligned}
>   V &=  \frac{  \dot{m}  \cdot  N_{p}  }{   \rho  \cdot  N_{t}   \cdot  A_{c}  } \\
>     &= \frac{  6\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot   2   }{   992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot   40    \cdot  201.06\ \mathrm{mm}^{2}  } \cdot \left( \frac{ 10^{6}\ \mathrm{mm}^{2} }{ 1\ \mathrm{m}^{2} } \right) \\
>     &= \left(1.5037{\color{gray}{17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000045}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $V$ is the mean velocity in the tubes; $\dot{m}$ is the mass flow rate of the stream; $N_{p}$ is the number of passes; $\rho$ is the fluid density; $N_{t}$ is the number of tubes, all passes together; and $A_{c}$ is the flow area of one tube. Each pass has $N_t/N_p$ tubes side by side, which share the flow. A round tube's flow area is $\pi\thinspace D^{2}/4$. More passes for the same tubes mean a higher velocity: a better convection coefficient, and a pressure drop that rises with about the cube of the number of passes.
>
> $$
> \begin{aligned}
>   Re_{D} &=  \frac{   \rho  \cdot  V   \cdot  D  }{ \mu } \\
>     &= \frac{ 992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  1.5037{\color{gray}{17}}\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  16\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{Pa} \cdot \mathrm{s} }{ 1000\ \mathrm{kg} \cdot \mathrm{mm}/\left(\mathrm{m}^{2} \cdot \mathrm{s}\right) } \right) }{ 0.00065{\color{gray}{27}}\ \mathrm{Pa} \cdot \mathrm{s} } \\
>     &= \left(3.6{\color{gray}{57}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.037}}}\right)\times 10^{4}
> \end{aligned}
> $$
>
> Moody friction factor (Moody, 1944; Colebrook, 1939):<sup>†</sup>
>
> $$
> \begin{aligned}
>   f &=  \mathrm{ \underset{ formulas }{ \verb!moody_friction_factor! } }\left( \mathrm{ \verb!Re_D! } = Re_{D}, \mathrm{ epsilon } = \epsilon, \mathrm{ D } = D \right)  = \mathrm{ \underset{ formulas }{ \verb!moody_friction_factor! } }\left( \mathrm{ \verb!Re_D! } = 3.6{\color{gray}{57}}\times 10^{4}, \mathrm{ epsilon } = 0.0015\ \mathrm{mm}, \mathrm{ D } = 16\ \mathrm{mm} \right) = 0.02{\color{#CC5F14}{27}}{\color{gray}{08}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000051}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0034_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $f$ is the Darcy friction factor, $\epsilon$ is the roughness height, $D$ is the tube diameter, $Re_{D}$ is the Reynolds number, $\mathrm{Re}_ {cr} = 2300$ (its default), and $\frac{ 1 }{ \sqrt{f} } = -2.0  \cdot  \mathrm{ log10 }\left( \frac{ \frac{ \epsilon }{ D } }{ 3.7 } + \frac{ 2.51 }{  \mathrm{Re}_ D  \cdot  \sqrt{f}  } \right)$ for $\mathrm{Re}_ D > \mathrm{Re}_ {cr}$. Laminar, $f = 64/\mathrm{Re}_ D$, up to the critical Reynolds number $\mathrm{Re}_ {cr}$ (2300 unless given); Colebrook above, implicit in $f$ (kiloJoule solves it numerically). Haaland is an explicit approximation within about 2 %.
>
> Pressure drop through the tubes of a multipass exchanger (Moody, 1944):
>
> $$
> \begin{aligned}
>   \Delta{}p &=  \frac{    N_{p}  \cdot  \left( \frac{  f  \cdot  L  }{ D } + K_{p} \right)   \cdot  \rho   \cdot  {V}^{2}  }{ 2 } \\
>     &= \frac{     2   \cdot  \left( \frac{  0.02{\color{#CC5F14}{27}}{\color{gray}{08}}  \cdot  3\ \mathrm{m}  }{ 16\ \mathrm{mm} } + 1.5 \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \right)   \cdot  992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}   \cdot  {\left(1.5037{\color{gray}{17}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{ 2 } \cdot \left( \frac{ 1\ \mathrm{kPa} }{ 1\ \mathrm{kg}/\left(\mathrm{mm} \cdot \mathrm{s}^{2}\right) } \right) \\
>     &= \left(1{\color{#CC5F14}{2.9}}{\color{gray}{18}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.022}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.4_{\mathrm{corr}}}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $\Delta{}p$ is the pressure drop, $L$ is the length of one pass, $D$ is the tube diameter (hydraulic diameter), and $K_{p}$ is the sum of the loss coefficients of one pass. The Darcy-Weisbach equation for the $N_p$ passes in series, each of length $L$, with each pass's fittings as a loss coefficient $K_p$ on the velocity in the tubes. $V$ is from `tube_pass_velocity`. For channels that are not round, $D$ is the hydraulic diameter.
>
> $$
> \begin{aligned}
>   \dot{V} &=  \frac{ \dot{m} }{ \rho } \\
>     &= \frac{ 6\ \frac{\mathrm{kg}}{\mathrm{s}} }{ 992.2{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 1000\ \mathrm{L} }{ 1\ \mathrm{m}^{3} } \right) \\
>     &= \left(6.046{\color{gray}{80}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00018}}}\right)\ \frac{\mathrm{L}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Pumping power:
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{pump}} &=   \Delta{}p  \cdot  \dot{V} \\
>     &= 1{\color{#CC5F14}{2.9}}{\color{gray}{18}}\ \mathrm{kPa}  \cdot  6.046{\color{gray}{80}}\ \frac{\mathrm{L}}{\mathrm{s}} \cdot \left( \frac{ 1\ \mathrm{W} }{ 1\ \mathrm{kPa} \cdot \mathrm{L}/\mathrm{s} } \right) \\
>     &= \left(7{\color{#CC5F14}{8}}{\color{gray}{.11}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.13}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 8.7_{\mathrm{corr}}}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $\dot{V}$ is the volume flow rate. $\dot{V} = \dot{m}/\rho$. Divide by the pump's efficiency for the shaft power.
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{shaft}} &=  \frac{ \dot{W}_{\mathrm{pump}} }{ \eta_{\mathrm{pump}} } \\
>     &= \frac{ 7{\color{#CC5F14}{8}}{\color{gray}{.11}}\ \mathrm{W} }{  0.7  } \\
>     &= \left(1{\color{#CC5F14}{11}}{\color{gray}{.59}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.19}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 12_{\mathrm{corr}}}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Moody friction factor: ±15 % (White, 2016, Sec. 6.6).</small>
<!-- kj:end -->

| Option of `Passage` | What it is |
| --- | --- |
| `D`, `L` | a tube's inner diameter and the length of one pass |
| `tubes`, `tube_passes` | how many tubes there are, all passes together, and how many passes they are divided evenly among |
| `roughness` | the wall's roughness height; smooth if left out |
| `K_pass` | the loss coefficients of one pass added up, on the velocity in the tubes. Left out, the pressure drop is the friction along the tubes alone, and the table and the steps say so; `K_pass=0` for passes with no such losses |
| `flow_area`, `laminar` | for channels that are not round tubes: one channel's flow area, with `D` its hydraulic diameter, and the friction factor times the Reynolds number of laminar flow in it (64 in a round tube, 96 between wide plates) |

| Result | What it is |
| --- | --- |
| `tubes.pressure_drop` | the stream's pressure drop: friction and, with `K_pass=`, the passes' fittings |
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
    heater.hot(T=Quantity(120, 'degC'))
    heater.cold(m_dot=m_dot, c_p=c_p, T_in=Quantity(20, 'degC'), T_out=Quantity(70, 'degC'))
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

Three functions give an arrangement's relation without building an exchanger: `arrangement_effectiveness`, its inverse `transfer_units`, and the LMTD `correction_factor`. They are written with one fluid's temperature effectiveness, `P_1`, its number of transfer units `NTU_1 = UA/C_1` and `R_1 = C_1/C_2`; fluid 1 is the shell fluid of a shell-and-tube exchanger, and either fluid of the others.

![A heat exchanger's two fluids, with the inlet and outlet temperatures and the heat capacity rate of each](../kilojoule/formulas/heat_transfer/figures/two_fluid_exchanger.svg)

```python
P_1 = kj.exchangers.arrangement_effectiveness('shell and tube', 2.0, 0.8, shell='G', tube_passes=2)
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
    rows.append(f"| {name} | {kj.exchangers.arrangement_effectiveness(arrangement, 2.0, 0.8, **options):.3f} |")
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

Two formulas of the library are solved numerically, for cases no closed form covers.

`kj.formulas.periodic_regenerator_effectiveness` is for a counterflow regenerator: a matrix that one stream heats and the other cools in turn, as a rotary wheel or a pair of switched beds. `C_r` is the matrix's heat capacity rate (its mass times its specific heat times its rotations per time) over the smaller stream's, and `NTU_o` the number of transfer units from one stream to the other through the matrix. `C_ratio` is the smaller stream's heat capacity rate over the larger's, and `hA_ratio` the conductance on the smaller stream's side over the other's; both are 1 if left out.

![A rotary regenerator: a wheel of matrix that turns through the hot stream and then the cold stream](../kilojoule/formulas/heat_transfer/figures/regenerator_wheel.svg)

```python
slow = kj.formulas.periodic_regenerator_effectiveness(NTU_o=5, C_r=2)
fast = kj.formulas.periodic_regenerator_effectiveness(NTU_o=5, C_r=1e4)
print(f"{slow:.4f~P}   {fast:.4f~P}")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.8086   0.8333
> ```
<!-- kj:end -->

The second, whose matrix hardly changes temperature in a turn, is a counterflow exchanger's 5/6.

`kj.formulas.conducting_wall_effectiveness` is for a counterflow exchanger whose wall conducts heat from its hot end to its cold end, which matters in compact, very effective exchangers. `lambda_w` is the wall's conductivity times its cross-section over its length, over the smaller heat capacity rate.

![A counterflow heat exchanger whose wall conducts heat along its length, from its hot end to its cold end](../kilojoule/formulas/heat_transfer/figures/conducting_wall.svg)

```python
epsilon = kj.formulas.conducting_wall_effectiveness(NTU=20, C_r=1, lambda_w=0.02)
print(f"{epsilon:.4f~P}")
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
T_w_out = tower.water.T_out.to('degC')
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
>   T_{w,\mathrm{out}} &=  \underset{ tower.water }{ \verb!T_out! }  = 302.3{\color{gray}{65}}\ \mathrm{K} = \left(29.2{\color{gray}{15}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.061}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}T_{\mathrm{range}} &=  \underset{ tower }{ range }  = \left(10.7{\color{gray}{85}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.061}}}\right)\ \mathrm{\Delta {}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}T_{\mathrm{approach}} &=  \underset{ tower }{ approach }  = \left(5.2{\color{gray}{15}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.061}}}\right)\ \mathrm{\Delta {}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=  \underset{ tower }{ q }  = 4.5{\color{gray}{15}}\times 10^{5}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(45{\color{gray}{1.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.6}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{evap}} &=  \underset{ tower }{ evaporation }  = \left(0.16{\color{gray}{21}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

- **The air** is given by its temperature and one of `relative_humidity=`, `wet_bulb_temperature=` and `humidity_ratio=`, here as in the other tools with humid air; its flow is of dry air.
- **The size** is `NTU`, the tower's number of transfer units on the water, `K a V/m_dot_w` (the Merkel number). Give `T_out=` or `approach=` instead to find the size a duty needs.
- **The range** is how much the water is cooled, and **the approach** how far above the wet-bulb temperature it leaves.
- **The leaving air is taken as saturated**, which gives its temperature (`tower.air.T_out`) and the water evaporated (`tower.evaporation`), the make-up the tower needs apart from drift and blowdown.
- **With too little air** the water can't reach the wet-bulb temperature at any size: the air becomes saturated at the water's temperature first. `effectiveness` is the heat rate over the most that the air flow allows.

<!-- kj:setup
# the same tower by the two formulas, with the saturation specific heat over the range found above
humid_air = kj.humidair.Properties()
mdot_a, mdot_w = Quantity(9, 'kg/s'), Quantity(10, 'kg/s')
h_a = humid_air.specific_enthalpy(temperature=Quantity(30, 'degC'), wet_bulb_temperature=Quantity(24, 'degC'))
h_sw = humid_air.specific_enthalpy(temperature=Quantity(40, 'degC'), relative_humidity=1)
h_so = humid_air.specific_enthalpy(temperature=tower.water.T_out, relative_humidity=1)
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
T_a_out = coil.air.T_out.to('degC')
omega_out = coil.air.humidity_ratio_out
f_wet = coil.wet_fraction
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q &=  \underset{ coil }{ q }  = 4.6{\color{gray}{40}}\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(46{\color{gray}{.40}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.39}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{sensible}} &=  \underset{ coil }{ \verb!q_sensible! }  = 3.2{\color{gray}{11}}\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(32{\color{gray}{.11}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{latent}} &=  \underset{ coil }{ \verb!q_latent! }  = 1.4{\color{gray}{29}}\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(14{\color{gray}{.29}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.20}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{condensate}} &=  \underset{ coil }{ condensate }  = \left(0.005{\color{gray}{76}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00010}}}\right)\ \frac{\mathrm{kg}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{a,\mathrm{out}} &=  \underset{ coil.air }{ \verb!T_out! }  = 284{\color{gray}{.52}}\ \mathrm{K} = \left(11{\color{gray}{.37}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.10}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \omega_{\mathrm{out}} &=  \underset{ coil.air }{ \verb!humidity_ratio_out! }  = \left(0.0083{\color{gray}{16}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000069}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   f_{\mathrm{wet}} &=  \underset{ coil }{ \verb!wet_fraction! }  = 0.8{\color{gray}{08}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.010}}} 
> \end{aligned}
> $$
<!-- kj:end -->

- **`hA_air`** is the air side's conductance: its convection coefficient times its surface, with fins counted at their efficiency. **`hA_coolant`** is the conductance from the surface to the coolant: the tube wall and the coolant's coefficient times its surface, in series.
- **The surface temperature is found at each point** of the coil, where what the air gives the surface, by convection and by the vapor that condenses, is what the coolant takes from it. Vapor is taken to diffuse to the surface as heat does (a Lewis number of 1).
- **Where the surface is above the dew point the coil is dry** and is an ordinary counterflow exchanger; `wet_fraction` is the share of the surface that is wet.
- **The air's flow is of dry air**, as in the humid air properties.

## An evaporative condenser

`kj.exchangers.EvaporativeCooler` is a coil of tubes that is kept wet: water is sprayed over it, falls to a sump and is pumped back to the sprays, while air rises through the coil. The fluid in the tubes heats the water film, and the film gives that heat to the air, mostly by evaporating. With a fluid that condenses in the tubes it is an evaporative condenser, and with one that is only cooled, a closed-circuit fluid cooler.

![An evaporative cooler: water sprayed over a coil of tubes falls to a sump and is pumped back, while air rises through the coil and carries off the heat of the fluid in the tubes](../kilojoule/formulas/thermo/figures/evaporative_cooler.svg)

A condenser for refrigerant at 35 °C, in air at 30 °C with a wet bulb of 24 °C:

```python
evaporative = kj.exchangers.EvaporativeCooler()
evaporative.fluid(T=Quantity(35, 'degC'))
evaporative.air(m_dot=Quantity(6, 'kg/s'), T_in=Quantity(30, 'degC'), wet_bulb_temperature=Quantity(24, 'degC'))
evaporative.water(m_dot=Quantity(4.5, 'kg/s'))
evaporative.solve(UA=Quantity(30, 'kW/K'), KA=Quantity(5.4, 'kg/s'))
```

```python
%%kilojoule
q = evaporative.q.to('kW')
T_w = evaporative.water.T.to('degC')
T_w_max = evaporative.water.T_max.to('degC')
T_a_out = evaporative.air.T_out.to('degC')
m_dot_evap = evaporative.evaporation
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q &=  \underset{ evaporative }{ q }  = 1.19{\color{gray}{11}}\times 10^{5}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(119{\color{gray}{.11}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.86}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{w} &=  \underset{ evaporative.water }{ T }  = 303.7{\color{gray}{49}}\ \mathrm{K} = \left(30.5{\color{gray}{99}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.034}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{w,\mathrm{max}} &=  \underset{ evaporative.water }{ \verb!T_max! }  = 304.3{\color{gray}{99}}\ \mathrm{K} = \left(31.2{\color{gray}{49}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.026}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{a,\mathrm{out}} &=  \underset{ evaporative.air }{ \verb!T_out! }  = 301.5{\color{gray}{64}}\ \mathrm{K} = \left(28.4{\color{gray}{14}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.023}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{evap}} &=  \underset{ evaporative }{ evaporation }  = \left(0.050{\color{gray}{56}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00032}}}\right)\ \frac{\mathrm{kg}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

| Call | What it says |
| --- | --- |
| `fluid(T=...)` | the fluid in the tubes condenses at one temperature |
| `fluid(C=..., T_in=...)`, or `m_dot=` and `c_p=` | in place of that, a fluid that is cooled; `flow='down'` (the default) when it enters the top row of tubes, `'up'` when it enters the bottom one |
| `air(m_dot=..., T_in=..., wet_bulb_temperature=...)` | the entering air; `relative_humidity=` or `humidity_ratio=` in place of the wet bulb |
| `water(m_dot=...)` | the water the pump sends round |
| `solve(UA=..., KA=...)` | `UA`, from the fluid in the tubes to the water film; `KA`, the mass transfer coefficient from the film to the air times the wetted surface. `hA_air=` in place of `KA` gives the air side as a convection conductance |

| Result | What it is |
| --- | --- |
| `q` | the heat rate taken from the fluid, all of which the air carries off |
| `fluid.T_out` | the fluid's leaving temperature |
| `water.T`, `water.T_max` | the water's temperature at the sprays (and in the sump), and the warmest it gets on the way down |
| `air.h_out`, `air.T_out`, `evaporation` | the leaving air, and the water to be made up, taking that air to be saturated |
| `profile`, `plot()` | the fluid's and the water's temperatures down the coil |
| `table()`, `steps()`, `formulas` | the solution as text, its steps, and the library's formulas behind it |

### A fluid cooler, from its tubes

The two conductances come from the coil's tubes and flows. The library has Mizushina's fits for the water film's coefficient and for the mass transfer to the air, for tubes on a triangular pitch of two diameters. This is the vertical cooler worked in the paper those fits are taken from (Erens and Dreyer, 1989): 13 rows of 20 tubes, 34 mm outside and 27.6 mm inside, 1.385 m long, in a casing 1.395 m wide, cooling 2.778 kg/s of water from 50 °C. The coefficient inside the tubes is taken as 1510 W/m²·K.

```python
cooler = kj.exchangers.EvaporativeCooler()
cooler.fluid(m_dot=Quantity(2.778, 'kg/s'), c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(50, 'degC'))
cooler.air(m_dot=Quantity(6.008, 'kg/s'), T_in=Quantity(28, 'degC'), wet_bulb_temperature=Quantity(23.71, 'degC'))
cooler.water(m_dot=Quantity(4.5833, 'kg/s'))
d_o, d_i, L_t, W = Quantity(0.034, 'm'), Quantity(0.0276, 'm'), Quantity(1.385, 'm'), Quantity(1.395, 'm')
m_dot_a, m_dot_w = Quantity(6.008, 'kg/s'), Quantity(4.5833, 'kg/s')
mu_a, mu_w = Quantity(1.86e-5, 'Pa*s'), water.mu(T=Quantity(30, 'degC'), p=Quantity(1, 'atm'))
h_i, k_t = Quantity(1510, 'W/m^2/K'), Quantity(45, 'W/m/K')
```

```python
%%kilojoule
Gamma_w = (m_dot_w/(2*20*L_t)).to('kg/m/s')
h_w = kj.formulas.mizushina_film_coefficient(Gamma_w=Gamma_w, d_o=d_o)
U = kj.formulas.tube_overall_heat_transfer_coefficient(basis='outer surface', h_i=h_i, h_o=h_w, D_i=d_i, D_o=d_o, k=k_t)
UA = (U*pi*d_o*L_t*20*13).to('kW/K')
Re_w = (4*Gamma_w/mu_w).to('')
Re_a = (m_dot_a/(L_t*(W - 20*d_o))*d_o/mu_a).to('')
Ka = kj.formulas.mizushina_evaporative_mass_transfer(Re_a=Re_a, Re_w=Re_w, d_o=d_o)
KA = (Ka*W*L_t*13*(W/20)*sin(Quantity(60, 'deg'))).to('kg/s')
cooler.solve(UA=UA, KA=KA)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \Gamma_{w} &=  \frac{ \dot{m}_{w} }{   2  \cdot  20   \cdot  L_{t}  } \\
>     &= \frac{ 4.5833\ \frac{\mathrm{kg}}{\mathrm{s}} }{   2  \cdot  20   \cdot  1.385\ \mathrm{m}  } \\
>     &= \left(0.0827{\color{gray}{31}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000034}}}\right)\ \frac{\mathrm{kg}}{\left(\mathrm{m} \cdot \mathrm{s}\right)}
> \end{aligned}
> $$
>
> Water film on horizontal tubes, heat transfer coefficient (Mizushina et al., 1967; Erens and Dreyer, 1989, Eq. 29):<sup>†</sup>
>
> $$
> \begin{aligned}
>   h_{w} &=   C  \cdot  {\left(\frac{ \Gamma_{w} }{ d_{o} }\right)}^{\frac{ 1 }{ 3 }} \\
>     &=  2103.0\ \frac{\mathrm{s}^{1/3} \cdot \mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{kg}^{1/3} \cdot \mathrm{m}^{4/3}\right)}  \cdot  {\left(\frac{ 0.0827{\color{gray}{31}}\ \frac{\mathrm{kg}}{\left(\mathrm{m} \cdot \mathrm{s}\right)} }{ 0.034\ \mathrm{m} }\right)}^{\frac{ 1 }{ 3 }} \\
>     &= \left(28{\color{gray}{29}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 16}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> where $h_{w}$ is the heat transfer coefficient between the tube and the water film; $\Gamma_{w}$ is the flow of water down one side of a tube, per length of tube; and $d_{o}$ is the tube outer diameter. A dimensional fit, with $h_w$ in $\mathrm{W/m^{2}\thinspace K}$ when $\Gamma$ is in $\mathrm{kg/m\thinspace s}$ and $d_o$ in $m$. $\Gamma$ is the flow of water down one side of a tube per length of tube: with the water spread over $N$ tubes side by side, each of length $L$, $\Gamma = \dot{m}_ {w}$/(2 N $L$). Parker and Treybal's fit has the same form with a somewhat smaller constant.
>
> Overall heat transfer coefficient, plain tube, for basis = outer surface:
>
> $$
> \begin{aligned}
>   U &=  \frac{ 1 }{ \frac{ d_{o} }{  d_{i}  \cdot  h_{i}  } + \frac{  {{R}'}'_{f,i}  \cdot  d_{o}  }{ d_{i} } + \frac{  d_{o}  \cdot  \mathrm{ ln }\left( \frac{ d_{o} }{ d_{i} } \right)  }{  2  \cdot  k_{t}  } + {{R}'}'_{f,o} + \frac{ 1 }{ h_{w} } } \\
>     &= \frac{ 1 }{ \frac{ 0.034\ \mathrm{m} }{  0.0276\ \mathrm{m}  \cdot  1510\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  } + \frac{  0\ \frac{\mathrm{K} \cdot \mathrm{m}^{2}}{\mathrm{W}}  \cdot  0.034\ \mathrm{m}  }{ 0.0276\ \mathrm{m} } + \frac{  0.034\ \mathrm{m}  \cdot  \mathrm{ ln }\left( \frac{ 0.034\ \mathrm{m} }{ 0.0276\ \mathrm{m} } \right)  }{  2  \cdot  45\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  } + 0\ \frac{\mathrm{K} \cdot \mathrm{m}^{2}}{\mathrm{W}} + \frac{ 1 }{ 28{\color{gray}{29}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} } } \\
>     &= \left(8{\color{gray}{01}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 15}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> where $U$ is the overall heat transfer coefficient, $d_{i}$ is the tube inner diameter, $h_{i}$ is the inner surface convection coefficient, $k_{t}$ is the tube wall thermal conductivity, $h_{w}$ is the outer surface convection coefficient, ${{R}'}'_ {f,i} = 0\ \mathrm{K \cdot m^{2}/W}$ (its default), and ${{R}'}'_ {f,o} = 0\ \mathrm{K \cdot m^{2}/W}$ (its default). From $1/\mathrm{UA} = 1/(h_{i}\thinspace A_{i}) + R''_ {f,i}/A_{i} + \ln(D_{o}/D_{i})/(2\thinspace\pi\thinspace k\thinspace L) + R''_ {f,o}/A_{o} + 1/(h_{o}\thinspace A_{o})$, divided by $A_{o} = \pi\thinspace D_{o}\thinspace L$ or $A_{i} = \pi\thinspace D_{i}\thinspace L$, so the length cancels. $U_{o}\thinspace A_{o} = U_{i}\thinspace A_{i}$.
>
> $$
> \begin{aligned}
>   \mathrm{UA} &=       U  \cdot  \pi   \cdot  d_{o}   \cdot  L_{t}   \cdot  20   \cdot  13 \\
>     &= 8{\color{gray}{01}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot   3.1416    \cdot  0.034\ \mathrm{m}   \cdot  1.385\ \mathrm{m}   \cdot  20   \cdot  13 \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) \\
>     &= \left(30.8{\color{gray}{17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.085}}}\right)\ \frac{\mathrm{kW}}{\mathrm{K}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re_{w} &=  \frac{  4  \cdot  \Gamma_{w}  }{ \mu_{w} } \\
>     &= \frac{ 4  \cdot  0.0827{\color{gray}{31}}\ \frac{\mathrm{kg}}{\left(\mathrm{m} \cdot \mathrm{s}\right)} \cdot \left( \frac{ 1\ \mathrm{Pa} \cdot \mathrm{s} }{ 1\ \mathrm{kg}/\left(\mathrm{m} \cdot \mathrm{s}\right) } \right) }{ 0.00079{\color{gray}{72}}\ \mathrm{Pa} \cdot \mathrm{s} } \\
>     &= 41{\color{gray}{5.1}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.2}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re_{a} &=  \frac{  \frac{ \dot{m}_{a} }{  L_{t}  \cdot  \left(  W -  20  \cdot  d_{o}   \right)  }  \cdot  d_{o}  }{ \mu_{a} } \\
>     &= \frac{ \frac{ 6.008\ \frac{\mathrm{kg}}{\mathrm{s}} }{  1.385\ \mathrm{m}  \cdot  \left(  1.395\ \mathrm{m} -  20  \cdot  0.034\ \mathrm{m}   \right)  }  \cdot  0.034\ \mathrm{m} \cdot \left( \frac{ 1\ \mathrm{Pa} \cdot \mathrm{s} }{ 1\ \mathrm{kg}/\left(\mathrm{m} \cdot \mathrm{s}\right) } \right) }{ 1.86\times 10^{-5}\ \mathrm{Pa} \cdot \mathrm{s} } \\
>     &= \left(1.1{\color{gray}{09}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.036}}}\right)\times 10^{4}
> \end{aligned}
> $$
>
> Wetted tube bank, mass transfer to air (Mizushina et al., 1967; Erens and Dreyer, 1989, Eqs. 25 to 27):<sup>‡</sup>
>
> $$
> \begin{aligned}
>   Ka &=     C  \cdot  {Re_{a}}^{0.9}   \cdot  {Re_{w}}^{0.15}   \cdot  {\left(\frac{ d_{o} }{ d_{\mathrm{ref}} }\right)}^{-2.6} \\
>     &=    5.0278\times 10^{-8}\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{3} \cdot \mathrm{s}\right)}  \cdot  {\left(1.1{\color{gray}{09}}\times 10^{4} \right)}^{0.9}   \cdot  {41{\color{gray}{5.1}}}^{0.15}   \cdot  {\left(\frac{ 0.034\ \mathrm{m} }{ 1\ \mathrm{m} }\right)}^{-2.6} \\
>     &= \left(3.5{\color{gray}{70}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.052}}}\right)\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{3} \cdot \mathrm{s}\right)}
> \end{aligned}
> $$
>
> where $Ka$ is the mass transfer coefficient times the air-water surface per volume; $Re_{a}$ is the Reynolds number of the air, on the tube diameter and the velocity through the narrowest section; and $Re_{w}$ is the Reynolds number of the water film, $4\thinspace\Gamma/\mu_{w}$. A dimensional fit: $K a$ in $\mathrm{kg/m^{3}\thinspace s}$ with $d_o$ in $m$. $\mathrm{Re}_ w = 4\thinspace\Gamma/\mu_{w}$, with $\Gamma$ the flow of water down one side of a tube per length. Times the volume of the bank it is $K\thinspace A$, the conductance for `enthalpy_potential_heat_flux`.
>
> $$
> \begin{aligned}
>   \mathrm{KA} &=       Ka  \cdot  W   \cdot  L_{t}   \cdot  13   \cdot  \frac{ W }{ 20 }   \cdot  \mathrm{ sin }\left( 60\ \mathrm{deg} \right) \\
>     &=      3.5{\color{gray}{70}}\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{3} \cdot \mathrm{s}\right)}  \cdot  1.395\ \mathrm{m}   \cdot  1.385\ \mathrm{m}   \cdot  13   \cdot  \frac{ 1.395\ \mathrm{m} }{ 20 }   \cdot  \mathrm{ sin }\left( 60\ \mathrm{deg} \right) \\
>     &= \left(5.4{\color{gray}{17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.078}}}\right)\ \frac{\mathrm{kg}}{\mathrm{s}}
> \end{aligned}
> $$
>
> At each point of the coil the air takes heat from the water film, as sensible heat and as vapor together, in proportion to one enthalpy difference (Merkel's method):
>
> Heat flux from a wet surface to air (enthalpy potential) (Merkel, 1925; Erens and Dreyer, 1989, Eq. 21):
>
> $$
> \begin{aligned}
>   q'' &=  K  \cdot  \left(  h_{s,w} - h_a  \right) 
> \end{aligned}
> $$
>
> where $q''$ is the heat flux from the wet surface to the air, sensible and latent together; $K$ is the mass transfer coefficient, on the humidity ratio; $h_{s,w}$ is the enthalpy of saturated air at the water's temperature; and $h_a$ is the enthalpy of the air. Merkel's simplification: with a Lewis number of 1 the sensible heat, $h_{c}\thinspace (T_{w} - T_{a})$, and the heat carried by the vapor, $K\thinspace (\omega_{\mathrm{sw}} - \omega_{a})\thinspace h_{fg}$, add up to one mass transfer coefficient times one enthalpy difference, and $K = h_{c}/c_{\mathrm{pm}}$ with $c_{\mathrm{pm}}$ the humid air's specific heat. Along the surface the air's enthalpy rises by this flux over its flow: $\dot{m}_ {a}\thinspace\mathrm{d} h_a = K\thinspace (h_{s,w} - h_a)$ dA.
>
> The film is heated by the fluid in the tubes and cooled by the air, and what is left over warms the water as it falls:
>
> Energy balance of the water film in an evaporative cooler (Erens and Dreyer, 1989, Eqs. 17, 21 and 22; Parker and Treybal, 1961):
>
> $$
> \begin{aligned}
>   q''_w &=   U  \cdot  \left(  T_p - T_w  \right)  -  K  \cdot  \left(  h_{s,w} - h_a  \right)  
> \end{aligned}
> $$
>
> where $q''_ w$ is the net heat flux into the water film; $U$ is the overall heat transfer coefficient from the fluid in the tubes to the water film, on the outer surface; $T_p$ is the temperature of the fluid in the tubes; $T_w$ is the temperature of the water film; $K$ is the mass transfer coefficient, on the humidity ratio; $h_{s,w}$ is the enthalpy of saturated air at the water's temperature; and $h_a$ is the enthalpy of the air. The net flux warms the water as it falls over the tubes: $\dot{m}_ {w}\thinspace c_{\mathrm{pw}}\thinspace\mathrm{d} T_w = q''_ w\thinspace\mathrm{dA}$. The water is pumped from the sump back to the sprays, so it returns to the top at the temperature it left the bottom with, and over the whole coil the net heat is zero: all the heat of the fluid in the tubes goes to the air. Where the tubes are hottest the water warms, and lower down it cools again.
>
> The cooler solves these with the air's and the fluid's own balances from the top of the coil to the bottom, for the water temperature that comes back to the sprays as it left the sump. Over the whole coil the water keeps none of the heat: all of it goes to the air.
>
> | Result | |
> | --- | --- |
> | heat rate | (181.65 ± 0.89) kW |
> | fluid outlet | (34.357 ± 0.077) °C |
> | water at the sprays and in the sump | (31.642 ± 0.086) °C |
> | warmest water in the coil | (34.898 ± 0.064) °C |
> | leaving air, taken as saturated | (30.241 ± 0.043) °C |
> | water evaporated | (0.06564 ± 0.00054) kg/s |
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> No published uncertainty was found for Water film on horizontal tubes, heat transfer coefficient (Mizushina).</small><br>
> <small><sup>‡</sup> No published uncertainty was found for Wetted tube bank, mass transfer to air (Mizushina).</small>
<!-- kj:end -->

The paper's own solution by Merkel's method is 180.7 kW. It does not give its coefficient inside the tubes, so the agreement is as close as can be expected.

```python
cooler.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/exchangers-22.png)
<!-- kj:end -->

- **The water's temperature is found, not given.** It comes back to the sprays as it left the sump, having warmed where the tubes are hottest and cooled again below. With a fluid that is cooled it changes by several degrees down the coil.
- **Merkel's method** takes one enthalpy difference to drive both the heat and the vapor from the water to the air (a Lewis number of 1), and leaves the water lost to evaporation out of the energy balance, as the cooling tower does.
- **The air rises against the falling water**, and each is taken as uniform across the coil.
- **The leaving air is taken as saturated** for its temperature and for the water evaporated.

## An enthalpy wheel

`kj.exchangers.EnthalpyWheel` is an energy recovery wheel: a building's supply air and its exhaust air pass through the two halves of a turning wheel, which carries heat and, with a desiccant on it, moisture from one stream to the other. It serves as well for a plate exchanger between the two streams.

![An energy recovery wheel between the supply air and the exhaust air, with the stations numbered as the rating standard numbers them](../kilojoule/formulas/thermo/figures/energy_wheel.svg)

Its performance is given as two rated effectivenesses, as AHRI Standard 1060 defines them: a sensible one on the temperatures and a latent one on the humidity ratios. A summer day, with 1.2 kg/s of outdoor air at 35 °C and 50% relative humidity and 1.0 kg/s of return air at 24 °C and 50%. The line that solves the wheel shows its steps:

```python
wheel = kj.exchangers.EnthalpyWheel()
wheel.supply(m_dot=Quantity(1.2, 'kg/s'), T_in=Quantity(35, 'degC'), relative_humidity=0.5)
wheel.exhaust(m_dot=Quantity(1.0, 'kg/s'), T_in=Quantity(24, 'degC'), relative_humidity=0.5)
```

```python
%%kilojoule
wheel.solve(sensible=0.75, latent=0.70)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{min}} &=  \dot{m}_{e}  = \left(1.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \frac{\mathrm{kg}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> Energy recovery ventilator, sensible effectiveness (AHRI, 2018, Eq. C1):
>
> $$
> \begin{aligned}
>   \varepsilon_s &= \frac{  \dot{m}_2  \cdot  \left(  T_1 - T_2  \right)  }{  \dot{m}_{\min}  \cdot  \left(  T_1 - T_3  \right)  }
> \end{aligned}
> $$
>
> where $\varepsilon_s$ is the sensible effectiveness, $\dot{m}_ 2$ is the mass flow rate of dry air in the supply stream, $T_1$ is the temperature of the supply air entering (outdoor air), $T_2$ is the temperature of the supply air leaving, $\dot{m}_ {\min}$ is the smaller of the supply and exhaust flows of dry air, and $T_3$ is the temperature of the exhaust air entering (return air). The stations are those of the standard: 1 is the supply (outdoor) air entering and 2 leaving, 3 the exhaust (return) air entering and 4 leaving. The capacity rates of the standard are $\dot{m}\thinspace c_{p}$ for sensible heat and $\dot{m}\thinspace h_{fg}$ for moisture, with one $c_{p}$ and one $h_{fg}$ for both streams, so their ratio is the ratio of the dry air flows.
>
> Solved for the supply air's leaving temperature:
>
> $$
> \begin{aligned}
>   T_{2} &=   T_{1} -   \epsilon_{s}  \cdot  \frac{ \dot{m}_{\mathrm{min}} }{ \dot{m}_{s} }   \cdot  \left(  T_{1} - T_{3}  \right) \\
>     &=  35\ \mathrm{{}^{\circ}C} -    0.75   \cdot  \frac{ 1.0\ \frac{\mathrm{kg}}{\mathrm{s}} }{ 1.2\ \frac{\mathrm{kg}}{\mathrm{s}} }   \cdot  \left(  35\ \mathrm{{}^{\circ}C} - 24\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(28{\color{gray}{.13}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.51}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> Energy recovery ventilator, latent effectiveness (AHRI, 2018, Eq. C1):
>
> $$
> \begin{aligned}
>   \varepsilon_l &= \frac{  \dot{m}_2  \cdot  \left(  \omega_1 - \omega_2  \right)  }{  \dot{m}_{\min}  \cdot  \left(  \omega_1 - \omega_3  \right)  }
> \end{aligned}
> $$
>
> where $\varepsilon_l$ is the latent effectiveness, $\dot{m}_ 2$ is the mass flow rate of dry air in the supply stream, $\omega_1$ is the humidity ratio of the supply air entering (outdoor air), $\omega_2$ is the humidity ratio of the supply air leaving, $\dot{m}_ {\min}$ is the smaller of the supply and exhaust flows of dry air, and $\omega_3$ is the humidity ratio of the exhaust air entering (return air). The stations are those of the standard: 1 is the supply (outdoor) air entering and 2 leaving, 3 the exhaust (return) air entering and 4 leaving. The capacity rates of the standard are $\dot{m}\thinspace c_{p}$ for sensible heat and $\dot{m}\thinspace h_{fg}$ for moisture, with one $c_{p}$ and one $h_{fg}$ for both streams, so their ratio is the ratio of the dry air flows.
>
> Solved for its leaving humidity ratio:
>
> $$
> \begin{aligned}
>   \omega_{2} &=   \omega_{1} -   \epsilon_{l}  \cdot  \frac{ \dot{m}_{\mathrm{min}} }{ \dot{m}_{s} }   \cdot  \left(  \omega_{1} - \omega_{3}  \right) \\
>     &=  0.0178{\color{gray}{52}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} -    0.7   \cdot  \frac{ 1.0\ \frac{\mathrm{kg}}{\mathrm{s}} }{ 1.2\ \frac{\mathrm{kg}}{\mathrm{s}} }   \cdot  \left(  0.0178{\color{gray}{52}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} - 0.0093{\color{gray}{40}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}  \right) \\
>     &= \left(0.012{\color{gray}{89}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00037}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> The exhaust air takes up the water the supply air gives, and the energy:
>
> $$
> \begin{aligned}
>   \omega_{4} &=  \omega_{3} +  \frac{ \dot{m}_{s} }{ \dot{m}_{e} }  \cdot  \left(  \omega_{1} - \omega_{2}  \right) \\
>     &= 0.0093{\color{gray}{40}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} +  \frac{ 1.2\ \frac{\mathrm{kg}}{\mathrm{s}} }{ 1.0\ \frac{\mathrm{kg}}{\mathrm{s}} }  \cdot  \left(  0.0178{\color{gray}{52}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} - 0.012{\color{gray}{89}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}  \right) \\
>     &= \left(0.0152{\color{gray}{99}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000076}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{1} &=  \underset{ \mathrm{air} }{ h }\left( T = T_{1}, \omega = \omega_{1} \right)  = \underset{ \mathrm{air} }{ h }\left( T = 35\ \mathrm{{}^{\circ}C}, \omega = 0.0178{\color{gray}{52}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \right) = \left(81{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.84}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{2} &=  \underset{ \mathrm{air} }{ h }\left( T = T_{2}, \omega = \omega_{2} \right)  = \underset{ \mathrm{air} }{ h }\left( T = 28{\color{gray}{.13}}\ \mathrm{{}^{\circ}C}, \omega = 0.012{\color{gray}{89}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \right) = \left(6{\color{gray}{1.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.6}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{3} &=  \underset{ \mathrm{air} }{ h }\left( T = T_{3}, \omega = \omega_{3} \right)  = \underset{ \mathrm{air} }{ h }\left( T = 24\ \mathrm{{}^{\circ}C}, \omega = 0.0093{\color{gray}{40}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \right) = \left(47{\color{gray}{.91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.49}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{4} &=  h_{3} +  \frac{ \dot{m}_{s} }{ \dot{m}_{e} }  \cdot  \left(  h_{1} - h_{2}  \right) \\
>     &= 47{\color{gray}{.91}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} +  \frac{ 1.2\ \frac{\mathrm{kg}}{\mathrm{s}} }{ 1.0\ \frac{\mathrm{kg}}{\mathrm{s}} }  \cdot  \left(  81{\color{gray}{.00}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} - 6{\color{gray}{1.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}  \right) \\
>     &= \left(71{\color{gray}{.69}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.74}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{4} &=  \underset{ \mathrm{air} }{ T }\left( h = h_{4}, \omega = \omega_{4} \right)  = \underset{ \mathrm{air} }{ T }\left( h = 71{\color{gray}{.69}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}, \omega = 0.0152{\color{gray}{99}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \right) = \left(32{\color{gray}{.33}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.69}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=   \dot{m}_{s}  \cdot  \left(  h_{1} - h_{2}  \right) \\
>     &= 1.2\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  \left(  81{\color{gray}{.00}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} - 6{\color{gray}{1.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}  \right) \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= \left(2{\color{gray}{3.8}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.4}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> Energy recovery ventilator, total effectiveness (AHRI, 2018, Eq. C2):
>
> $$
> \begin{aligned}
>   \epsilon_{t} &=  \frac{  \dot{m}_{s}  \cdot  \left(  h_{1} - h_{2}  \right)  }{  \dot{m}_{\mathrm{min}}  \cdot  \left(  h_{1} - h_{3}  \right)  } \\
>     &= \frac{  1.2\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  \left(  81{\color{gray}{.00}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} - 6{\color{gray}{1.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}  \right)  }{  1.0\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  \left(  81{\color{gray}{.00}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} - 47{\color{gray}{.91}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}  \right)  } \\
>     &= 0.718{\color{gray}{68}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00029}}}
> \end{aligned}
> $$
>
> where $\epsilon_{t}$ is the total effectiveness, $\dot{m}_ {s}$ is the mass flow rate of dry air in the supply stream, $h_{1}$ is the enthalpy of the supply air entering (outdoor air), $h_{2}$ is the enthalpy of the supply air leaving, $\dot{m}_ {\mathrm{min}}$ is the smaller of the supply and exhaust flows of dry air, and $h_{3}$ is the enthalpy of the exhaust air entering (return air). Enthalpies are per mass of dry air (`moist_air_enthalpy`). The standard writes the numerator and denominator as $\dot{m}\thinspace c_{p}\thinspace\lvert t_{1} - t_{2} \rvert + \dot{m}\thinspace h_{fg}\thinspace\lvert W_{1} - W_{2} \rvert$, with fixed values of $c_{p}$ and $h_{fg}$ for rating: the same thing when heat and moisture go the same way, with the enthalpy of moist air taken as linear. It lies between the sensible and the latent effectiveness.
<!-- kj:end -->

| Result | What it is |
| --- | --- |
| `supply.T_out`, `supply.humidity_ratio_out`, `supply.relative_humidity_out` | the supply air as it leaves, toward the building |
| `exhaust.T_out`, `exhaust.humidity_ratio_out`, `exhaust.relative_humidity_out` | the exhaust air as it leaves, to the outdoors |
| `q`, `q_sensible`, `q_latent` | the energy the supply air gives the exhaust air, and its two parts |
| `moisture` | the water the supply air gives the exhaust air |
| `effectiveness` | the total effectiveness, on the enthalpies |
| `table()`, `steps()`, `formulas` | the solution as text, its steps, and the library's formulas behind it |

- **Signs follow the supply air.** `q` and `moisture` are what the supply air gives up: positive in summer, when it is cooled and dried, and negative in winter, when it is warmed and humidified.
- **`latent=0`**, the default, is a wheel without a desiccant or a plate of metal: heat only.
- **The effectivenesses are yours to give**, from the maker's rating. They depend on the wheel's speed, its matrix and its desiccant, and the tool has no model of those. For a wheel that transfers heat only, `kj.formulas.periodic_regenerator_effectiveness` finds the sensible one from the matrix's transfer units.
- **A stream that would leave past saturation gets a warning.** In cold weather the exhaust air can be cooled below its dew point, and water condenses or frost forms in the wheel, which rated effectivenesses don't describe.
- **Leakage between the streams is left out.** The standard's net effectiveness and its transfer ratios account for it.

## Off the design point

A solved exchanger is one operating point, usually the one it was sized for: its design point. In service the flow rates and the inlet temperatures move away from it, while the exchanger stays the size it was built. `off_design` solves it again at that size as one input changes, and gives the results at each value.

Here is the shell-and-tube exchanger sized with a fouling allowance [above](#fouling), as its cold stream's flow rate goes from a third of the 1.5 kg/s it was sized for to twice that:

```python
curves = service.off_design('cold', m_dot=Quantity([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], 'kg/s'))
curves
```

<!-- kj:output -->
> [!example] Output
>
> | cold stream's mass flow rate (kg/s) | heat rate (kW) | hot outlet (°C) | cold outlet (°C) | effectiveness |
> | --- | --- | --- | --- | --- |
> | 0.5 | 193.38 ± 0.78 | 103.96 ± 0.18 | 112.53 ± 0.37 | 0.7117 ± 0.0029 |
> | 1 | 263.3 ± 1.9 | 87.31 ± 0.45 | 82.99 ± 0.46 | 0.4846 ± 0.0036 |
> | 1.5 | 294.0 ± 2.5 | 80.00 ± 0.59 | 66.89 ± 0.41 | 0.5385 ± 0.0046 |
> | 2 | 310.9 ± 2.9 | 75.97 ± 0.68 | 57.19 ± 0.35 | 0.5695 ± 0.0052 |
> | 2.5 | 321.6 ± 3.1 | 73.43 ± 0.73 | 50.78 ± 0.30 | 0.5890 ± 0.0056 |
> | 3 | 329.0 ± 3.3 | 71.68 ± 0.77 | 46.23 ± 0.26 | 0.6025 ± 0.0059 |
<!-- kj:end -->

You name the stream, and give the one input that changes by the name the stream takes it by (`m_dot=`, `C=`, `T_in=`, `T=`, `x_in=` and the others), with its values: a quantity that holds an array, or a list for an input without units. The exchanger keeps its area and its overall coefficient when it was solved with `U=`, and its `UA` otherwise, deposits and all.

| | |
| --- | --- |
| `curves['q']`, `curves['hot.T_out']` | a result at each value, as an array: any result of the exchanger, a stream's with the stream in front |
| `curves.values` | the values of the input that changes |
| `curves.table()`, `curves.table('q', 'NTU')` | the results as text: the main ones, or the ones you name |
| `curves.plot()`, `curves.plot('hot.T_out', 'cold.T_out')` | results against the input, with the design point marked. Results on one plot need the same units; `x_units=` and `y_units=` change the axes' |
| `curves.points` | the exchanger solved at each value, for anything else of it: `curves.points[0].steps()` |
| `curves.design` | the exchanger at its design point |
| `curves.steps()`, `curves.formulas` | the curves' steps, and the library's formulas behind them |

### A coefficient that changes with the flow rate

That exchanger kept its coefficient `U` at every flow rate. A stream's convection coefficient rises with its flow rate, though. A correlation of the form $\mathrm{Nu} = C \mathrm{Re}^n \mathrm{Pr}^m$ makes it go with the flow rate to the power $n$: 0.8 for turbulent flow in a tube, about 0.6 for flow across a bank of tubes.

![A convection coefficient over its design value against the flow rate over its design value, for three exponents](../kilojoule/formulas/heat_transfer/figures/coefficient_flow_factor.svg)

Only that stream's part of the resistance between the two streams changes. The wall, the deposits and the other stream's convection stay as they are, so the overall conductance changes less than the coefficient does. How much less depends on the share $s$ of the design resistance $1/UA$ that is on that stream's side:

![The overall conductance over its design value against one stream's flow rate over its design value, for four shares of the design resistance on that stream's side, with an exponent of 0.8](../kilojoule/formulas/heat_transfer/figures/off_design_conductance.svg)

`resistance_share=` and `flow_exponent=` are $s$ and $n$. With the cold stream in the tubes, in turbulent flow, and 40 % of the resistance on its side:

```python
import numpy as np

flows = Quantity(np.linspace(0.5, 3, 26), 'kg/s')
curves = service.off_design('cold', m_dot=flows, resistance_share=0.4, flow_exponent=0.8)
curves.plot('hot.T_out', 'cold.T_out');
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/exchangers-25.png)
<!-- kj:end -->

In a `%%kilojoule` cell, a line that ends in the curves shows their steps: the conductance worked at the last value, and the results at each value (12 of them when there are more).

```python
%%kilojoule
curves
```

<!-- kj:output -->
> [!example] Output
>
> Off its design point the exchanger keeps its size, and only the cold stream's mass flow rate changes. Its conductance changes because that stream's convection coefficient does, with the flow rate to the power n. At the design point that stream's side has the share s of the resistance between the two streams:
>
> Overall conductance off the design flow rate:
>
> $$
> \begin{aligned}
>   \mathrm{UA} &=  \frac{ \mathrm{UA}_{d} }{   s  \cdot  {\left(\frac{ \dot{m} }{ \dot{m}_{d} }\right)}^{-n}  + 1 - s  } \\
>     &= \frac{ 47{\color{gray}{16}}\ \frac{\mathrm{W}}{\mathrm{K}} }{    0.4   \cdot  {\left(\frac{ 3.0\ \frac{\mathrm{kg}}{\mathrm{s}} }{ 1.5\ \frac{\mathrm{kg}}{\mathrm{s}} }\right)}^{-\left(  0.8  \right)}  + 1 -  0.4   } \\
>     &= \left(5{\color{gray}{.68}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.16}}}\right)\times 10^{3}\ \frac{\mathrm{W}}{\mathrm{K}}
> \end{aligned}
> $$
>
> where $\mathrm{UA}$ is the overall conductance at the flow rate $\dot{m}$, $\mathrm{UA}_ {d}$ is the overall conductance at the design point, $s$ is the share of the design resistance $1/UA_d$ on the varied stream's side, $\dot{m}$ is the mass flow rate of the varied stream, $\dot{m}_ {d}$ is its mass flow rate at the design point, and $n$ is the exponent of the Reynolds number in that stream's convection correlation. The resistances between the two streams are in series: $1/\mathrm{UA}$ is the varied stream's convection resistance plus the rest (the wall, any deposits and the other stream's convection). At the design point the first is the share $s$ of $1/UA_d$. Off it, that stream's coefficient goes as $\dot{m}^{n}$ (`coefficient_flow_factor`), so its resistance is multiplied by $(\dot{m}/\dot{m}_ d)^{-n}$ while the rest stays. With $s = 0$ the conductance stays $UA_d$; with $s = 1$ it follows the coefficient.
>
> With that, the exchanger is solved as at its design point. With the cold stream's mass flow rate at 3 kg/s:
>
> | Result | |
> | --- | --- |
> | heat rate | (357.4 ± 4.3) kW |
> | hot outlet | (64.9 ± 1.0) °C |
> | cold outlet | (48.50 ± 0.34) °C |
> | effectiveness | 0.6545 ± 0.0077 |
> | UA | (5.68 ± 0.16)e+03 W/K |
>
> The same at 12 of the 26 values of the cold stream's mass flow rate:
>
> | cold stream's mass flow rate (kg/s) | heat rate (kW) | hot outlet (°C) | cold outlet (°C) | effectiveness | UA (W/K) |
> | --- | --- | --- | --- | --- | --- |
> | 0.5 | 171.4 ± 2.4 | 109.20 ± 0.56 | 102.0 ± 1.1 | 0.6307 ± 0.0088 | (3.02 ± 0.12)e+03 |
> | 0.7 | 208.8 ± 3.0 | 100.28 ± 0.70 | 91.4 ± 1.0 | 0.5490 ± 0.0078 | (3.53 ± 0.13)e+03 |
> | 1 | 249.6 ± 3.5 | 90.57 ± 0.83 | 79.71 ± 0.85 | 0.4593 ± 0.0065 | (4.09 ± 0.14)e+03 |
> | 1.2 | 270.0 ± 3.7 | 85.71 ± 0.89 | 73.83 ± 0.75 | 0.4945 ± 0.0068 | (4.37 ± 0.15)e+03 |
> | 1.4 | 286.7 ± 3.9 | 81.73 ± 0.93 | 69.00 ± 0.67 | 0.5251 ± 0.0071 | (4.61 ± 0.15)e+03 |
> | 1.6 | 300.7 ± 4.0 | 78.41 ± 0.95 | 64.96 ± 0.60 | 0.5507 ± 0.0073 | (4.81 ± 0.16)e+03 |
> | 1.9 | 317.7 ± 4.1 | 74.35 ± 0.98 | 60.01 ± 0.52 | 0.5819 ± 0.0075 | (5.06 ± 0.16)e+03 |
> | 2.1 | 327.2 ± 4.2 | 72.11 ± 0.99 | 57.27 ± 0.48 | 0.5992 ± 0.0076 | (5.21 ± 0.16)e+03 |
> | 2.3 | 335.4 ± 4.2 | 70.1 ± 1.0 | 54.88 ± 0.44 | 0.6142 ± 0.0077 | (5.33 ± 0.16)e+03 |
> | 2.5 | 342.6 ± 4.2 | 68.4 ± 1.0 | 52.78 ± 0.41 | 0.6275 ± 0.0077 | (5.45 ± 0.16)e+03 |
> | 2.8 | 352.0 ± 4.2 | 66.2 ± 1.0 | 50.07 ± 0.37 | 0.6446 ± 0.0077 | (5.60 ± 0.16)e+03 |
> | 3 | 357.4 ± 4.3 | 64.9 ± 1.0 | 48.50 ± 0.34 | 0.6545 ± 0.0077 | (5.68 ± 0.16)e+03 |
<!-- kj:end -->

- **`resistance_share` comes from the design point.** It is $1/(hA)$ of that stream over $1/UA$, both at the design flow rate: work the stream's coefficient out there with its correlation. A gas against a liquid has nearly all of the resistance on the gas's side.
- **The deposits stay.** An exchanger solved with `fouling=` keeps that resistance at every flow rate, so `resistance_share` can be no more than what the deposits leave.
- **`flow_exponent` holds within one flow regime.** A flow that drops from turbulent to laminar changes it. For that, or for properties that change, give `size=` a function, as below.
- **A stream given as `C`** changes by `C=`; with `resistance_share` and `flow_exponent` it is taken to change through the flow rate, the specific heat staying the same.

### A size worked out at each value

`size=` takes a function of the changed input's value that gives `solve`'s arguments there, for anything the two numbers above don't describe. The [fluid cooler](#a-fluid-cooler-from-its-tubes) got its two conductances from Mizushina's fits, and the spray water's flow rate is in both of them. This function works them out again for another flow rate, and `off_design` solves the cooler with them:

```python
def conductances(m_dot_w):
    """The cooler's two conductances with m_dot_w of water sprayed over its tubes"""
    Gamma_w = (m_dot_w/(2*20*L_t)).to('kg/m/s')
    h_w = kj.formulas.mizushina_film_coefficient(Gamma_w=Gamma_w, d_o=d_o)
    U = kj.formulas.tube_overall_heat_transfer_coefficient(basis='outer surface', h_i=h_i, h_o=h_w, D_i=d_i, D_o=d_o, k=k_t)
    Ka = kj.formulas.mizushina_evaporative_mass_transfer(Re_a=Re_a, Re_w=(4*Gamma_w/mu_w).to(''), d_o=d_o)
    return {'UA': U*pi*d_o*L_t*20*13, 'KA': Ka*W*L_t*13*(W/20)*sin(Quantity(60, 'deg'))}

sprays = cooler.off_design('water', m_dot=Quantity([3.0, 4.0, 4.5833, 5.0, 6.0], 'kg/s'), size=conductances)
print(sprays.table('q', 'fluid.T_out', 'water.T'))
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> water's mass flow rate (kg/s)  heat rate (kW)  fluid outlet (°C)  spray water (°C)
>                             3   180.11 ± 0.91     34.489 ± 0.079    31.285 ± 0.089
>                             4   181.15 ± 0.90     34.400 ± 0.077    31.527 ± 0.087
>                        4.5833   181.65 ± 0.89     34.357 ± 0.077    31.642 ± 0.086
>                             5   181.98 ± 0.89     34.329 ± 0.076    31.713 ± 0.085
>                             6   182.68 ± 0.88     34.268 ± 0.075    31.856 ± 0.083
> ```
<!-- kj:end -->

More water wets the tubes with a thicker, faster film, and the cooler rejects a little more heat for it.

### The tower, the coil, the cooler and the wheel

Each of the other tools has `off_design` too, with its own streams. A cooling tower's cold water temperature against the air's wet-bulb temperature is the curve a tower is bought by:

```python
tower.off_design('air', wet_bulb_temperature=Quantity(np.linspace(14, 28, 15), 'degC')).plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/exchangers-28.png)
<!-- kj:end -->

| Tool | Its streams | What it keeps | With `flow_exponent=` |
| --- | --- | --- | --- |
| `HeatExchanger` | `'hot'`, `'cold'` | its area and `U`, or its `UA` | with `resistance_share=`, the stream's part of the resistance changes |
| `CoolingTower` | `'water'`, `'air'` | its mass transfer coefficient times its surface, so its transfer units change with the water's flow rate | that product goes with the stream's flow rate to that power, from the fill's data |
| `CoolingCoil` | `'air'`, `'coolant'` | `hA_air` and `hA_coolant` | the stream's own conductance changes |
| `EvaporativeCooler` | `'air'`, `'water'`, `'fluid'` | `UA` and `KA` | for the air, `KA` changes |
| `EnthalpyWheel` | `'supply'`, `'exhaust'` | its two rated effectivenesses | |

All of them take `size=`. The air's state can change by `relative_humidity=`, `wet_bulb_temperature=` or `humidity_ratio=`, whichever of them the design point was given.

## Uncertainty

A value given with [an uncertainty](uncertainty.md), or typed with decimals, is followed into every result. So is the uncertainty of what a tool looks up on its way: a fluid's properties, the humid air's, and a passage's friction factor. An overall conductance from a correlation is often no better known than 20 %:

```python
C_h = Quantity(4.20, 'kW/K', uncertainty=0.05)
m_dot_c = Quantity(1.50, 'kg/s', uncertainty=0.02)
UA = Quantity(9.0, 'kW/K', uncertainty=1.8)
unsure = kj.exchangers.HeatExchanger('shell and tube', shell='E', tube_passes=2)
unsure.hot(C=C_h, T_in=Quantity(150, 'degC'))
unsure.cold(m_dot=m_dot_c, c_p=Quantity(4.18, 'kJ/kg/K'), T_in=Quantity(20, 'degC'))
unsure.solve(UA=UA)
print(unsure.table())
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> shell and tube, one pass (E) with 2 tube passes
> stream                            T in (K)    T out (K)
> hot     C = (4.20 ± 0.05) kW/K      423.15  338.5 ± 3.2
> cold    C = (6.270 ± 0.084) kW/K    293.15  349.9 ± 2.2
> q = (356 ± 14) kW
> UA = (9.0 ± 1.8) kW/K
> effectiveness = 0.651 ± 0.025
> F = 0.679 ± 0.080
> ```
<!-- kj:end -->

The heat rate is known to 4 %, though the conductance is only known to 20 %: an exchanger this size already transfers most of what two tube passes can, so more or less conductance changes it little. The budget says how much of the uncertainty comes from each value:

```python
unsure.q.uncertainty_budget()
```

<!-- kj:output -->
> [!example] Output
>
> | Cause | Uncertainty | Share | From |
> |:--|--:|--:|:--|
> | UA | 1.3e+04 W | 96.3% | given |
> | C_h | 2.2e+03 W | 2.6% | given |
> | m_dot_c | 1.4e+03 W | 1.1% | given |
> | a typed value | 1.5e+02 W | 0.0% | the last digit typed |
<!-- kj:end -->

- **How it's found.** The tool is solved again with each uncertain value raised and lowered by its uncertainty, and half the difference is that value's part in each result. The properties from one source are raised and lowered together.
- **What has none of its own.** The relation between the effectiveness and the transfer units is the exact solution of the exchanger's energy balances. No uncertainty is published for Merkel's method or for the coil's surface balance, so theirs isn't in the ±.
- **What takes time.** A tool that looks properties up along the way (a fluid in an exchanger, a tower, a coil, an evaporative cooler) takes up to a few seconds the first time one of its results is read, and nothing after that. `%%kilojoule --uncertainty quick` leaves these out, as it does [the others that take time](uncertainty.md#the-ones-that-take-time).
- **Off the design point.** The values a curve is drawn over are exact: it shows what the tool does at just that flow rate. `curves['q'].uncertainty` and the table have the uncertainty at each point, and the plot draws the values alone.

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
| a stream at one temperature (`T=`) | `single_stream_effectiveness` |
| `correction_factor` | the arrangement's, and `lmtd_correction_from_ntu` |
| `CoolingTower` | `merkel_number`, whose integral the tower takes over many more temperatures than the formula's four |
| `CoolingCoil` | `cooling_coil_surface_balance` and `wet_surface_condensation_rate`, at each point along the coil |
| `EvaporativeCooler` | `evaporative_cooler_film_balance` and `enthalpy_potential_heat_flux`, at each point down the coil |
| `EnthalpyWheel` | `energy_recovery_sensible_effectiveness`, `energy_recovery_latent_effectiveness` and `energy_recovery_total_effectiveness` |
| `fouling=` | `fouled_overall_coefficient`, `cleanliness_factor` and `fouling_over_surface` |
| `Passage` | `tube_pass_velocity`, `moody_friction_factor`, `tube_passes_pressure_drop` and `pumping_power` |
| `off_design` with `resistance_share=` and `flow_exponent=` | `off_design_conductance` for an exchanger, and `coefficient_flow_factor` for the others |

More formulas for heat exchangers:

| Formula | Gives |
| --- | --- |
| `heat_exchanger_effectiveness`, `number_of_transfer_units`, `capacity_rate_ratio` | the definitions of the effectiveness method |
| `temperature_effectiveness`, `fluid_transfer_units`, `fluid_capacity_rate_ratio`, `effectiveness_from_temperature_effectiveness` | the same on one fluid: P, NTU and R |
| `cross_flow_unmixed_effectiveness` | the one-line approximation for cross flow with neither fluid mixed |
| `series_exchangers_effectiveness` | two exchangers that both fluids pass through in turn |
| `lmtd_correction_factor` | the correction for a shell with two tube passes, from the terminal temperatures |
| `periodic_regenerator_effectiveness`, `conducting_wall_effectiveness` | a regenerator, and a wall that conducts along the exchanger ([above](#regenerators-and-conducting-walls)) |
| `regenerator_effectiveness`, `matrix_nusselt_number`, `matrix_friction_factor` | a one-line fit for a regenerator, and the screens and felts its matrix is made of |
| `cooling_tower_heat_rate`, `cooling_tower_capacity_ratio` | a cooling tower by the effectiveness method |
| `mizushina_film_coefficient`, `mizushina_evaporative_mass_transfer` | the water film's coefficient and the mass transfer to the air, for an evaporative cooler's tubes |
| `overall_heat_transfer_coefficient`, `tube_overall_heat_transfer_coefficient`, `total_fouling_resistance` | the overall coefficient from each side's convection, fouling and the wall |
| `darcy_weisbach`, `minor_loss`, `sudden_contraction_loss`, `sudden_expansion_loss`, `compact_core_pressure_drop`, `tube_bank_pressure_drop` | pressure drops of pipes, fittings, compact cores and tube banks |
