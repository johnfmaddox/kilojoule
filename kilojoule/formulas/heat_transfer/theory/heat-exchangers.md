---
title: Heat exchangers
summary: Devices that pass heat from a hot fluid to a cold one through a wall. Their overall coefficient, the log mean temperature difference and effectiveness-NTU methods for every flow arrangement, fouling, and the surfaces of compact exchangers.
builds_on: [overall-heat-transfer-coefficient, flow-arrangements, log-mean-temperature-difference, effectiveness-ntu, conservation-of-energy, convection-coefficient]
---

# Heat exchangers

## Two streams and a wall

A heat exchanger passes heat from a hot fluid to a cold one through a wall that keeps them apart. A car's radiator is one, and so are a power plant's condenser and the coil of an air conditioner. Whatever its shape, three relations describe it. An [energy balance](../../concepts/conservation-of-energy.md) on each stream says what the heat does to that stream:

$$
q = C_h (T_{h,i} - T_{h,o}) = C_c (T_{c,o} - T_{c,i})
$$

Here $C = \dot{m} c_p$ is a stream's heat capacity rate, and the subscripts are for hot and cold, in and out. The third relation is a rate equation: it says how much heat the wall can pass for the temperatures on its two sides. The balances alone can't fix the outlet temperatures, and the rate equation alone can't either. Every heat exchanger problem is the three solved together.

## The overall coefficient

Between the two fluids the heat passes by convection to the wall, by conduction through it, and by convection again on the other side, with a layer of deposits on each surface once the exchanger has been in service. These resistances in series are gathered into one [overall heat transfer coefficient](../../concepts/overall-heat-transfer-coefficient.md) $U$, so that locally the heat flux is $U$ times the difference between the two fluids' temperatures. The two [convection coefficients](../../concepts/convection-coefficient.md) come from the correlations for flow in tubes and across them, and the larger resistance of the two sides sets $U$. The product $UA$ with the surface area, in W/K, is the size of the exchanger as far as heat is concerned.

## The arrangement and the temperature difference

The difference between the two temperatures isn't one number: it changes along the exchanger, and how it changes depends on the [flow arrangement](../../concepts/flow-arrangements.md).

![The two fluids' temperatures along a parallel-flow and a counterflow heat exchanger](../figures/exchanger_temperatures.svg)

In parallel flow the fluids enter together, and the difference starts large and dies away. In counterflow they enter at opposite ends, and the difference stays more even. So counterflow transfers more heat with the same $UA$, and its cold fluid can leave hotter than its hot fluid leaves, which parallel flow can never do. Cross-flow and shell-and-tube exchangers fall between the two.

## Two methods

There are two ways to write the rate equation, and they give the same answers. The first uses an average of the temperature difference, the [log mean temperature difference](../../concepts/log-mean-temperature-difference.md): $q = U A \Delta T_{lm}$. It needs all four temperatures, so it suits sizing, where the temperatures are specified and the area is wanted.

The second is the [effectiveness-NTU](../../concepts/effectiveness-ntu.md) method. The effectiveness $\varepsilon$ is the heat rate as a fraction of the most that the inlet temperatures allow, and for each arrangement it depends on two numbers only: the number of transfer units, $\mathrm{NTU} = UA/C_{\min}$, and the ratio of the heat capacity rates. It needs only the inlet temperatures, so it suits rating, where the exchanger exists and its outlets are wanted.

## Choosing a formula

| What's wanted | Start with | Also |
|---|---|---|
| $UA$ from the two sides | [Overall heat transfer coefficient](../overall_heat_transfer_coefficient.toml) | for a [plain tube](../tube_overall_heat_transfer_coefficient.toml) |
| The heat rate from one stream's temperatures | [Energy balance](../heat_exchanger_energy_balance.toml) | [heat capacity rate](../heat_capacity_rate.toml) |
| The area, all temperatures known | [Log mean temperature difference](../log_mean_temperature_difference.toml) in the [rate equation](../lmtd_rate_equation.toml) | the [correction factor](../lmtd_correction_factor.toml) for a shell-and-tube exchanger |
| The outlets of an exchanger of known size | [NTU](../number_of_transfer_units.toml) and the [capacity rate ratio](../capacity_rate_ratio.toml), then the effectiveness for the arrangement | the [maximum heat rate](../maximum_heat_transfer_rate.toml) it's a fraction of |
| The effectiveness of an arrangement | [Counterflow](../counterflow_effectiveness.toml), [parallel flow](../parallel_flow_effectiveness.toml), [shell and tube](../shell_and_tube_effectiveness.toml), [cross flow](../cross_flow_unmixed_series_effectiveness.toml) | cross flow with one fluid or both [mixed](../cross_flow_both_mixed_effectiveness.toml), [several shell passes](../multiple_shell_pass_effectiveness.toml) |
| One stream boils or condenses | [Effectiveness, $C_r = 0$](../single_stream_effectiveness.toml) | |
| Other shells and odd numbers of tube passes | [Temperature effectiveness](../temperature_effectiveness.toml) with [any number of tube passes](../tube_passes_shell_effectiveness.toml) | the [divided-flow](../divided_flow_shell_effectiveness.toml) and [split-flow](../split_flow_shell_effectiveness.toml) shells |
| What fouling costs | [Fouled overall coefficient](../fouled_overall_coefficient.toml) | the [cleanliness factor](../cleanliness_factor.toml), the [extra area](../fouling_over_surface.toml) to allow |
| A coefficient for a compact surface | [Finned tube bank](../briggs_young.toml), [louvered fin](../louvered_fin_colburn.toml), [offset strip fin](../offset_strip_fin_colburn.toml), [chevron plate](../martin_chevron.toml) | |
| A regenerator | [Regenerator effectiveness](../regenerator_effectiveness.toml) | |
| A flow rate off its design value | [Overall conductance off the design flow rate](../off_design_conductance.toml) | |

Both methods take $U$ and the specific heats as constant, so look the specific heats up at each stream's mean temperature. Take care with which stream has the smaller heat capacity rate: NTU and the effectiveness are built on it. And a value of $U$ belongs to one area, inside or outside, while $UA$ doesn't.

## Example: an oil cooler

Engine oil at 110 °C flows at 0.40 kg/s through a counterflow oil cooler. Water enters the other side at 20 °C and 0.25 kg/s. The cooler has 6 m² of surface and an overall coefficient of 250 W/m²·K. How much heat does it transfer, and at what temperatures do the oil and the water leave?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
oil = kj.realfluid.Properties("SAE 30 engine oil")
water = kj.realfluid.Properties("water")
p_atm = Quantity(1, "atm")
T_h_i = Quantity(110, "degC")
T_c_i = Quantity(20, "degC")
mdot_h = Quantity(0.40, "kg/s")
mdot_c = Quantity(0.25, "kg/s")
U = Quantity(250, "W/m^2/K")
A = Quantity(6, "m^2")
T_h_m = Quantity(80, "degC")
T_c_m = Quantity(45, "degC")
```

The size and the inlets are known and the outlets aren't, so this is a job for the effectiveness-NTU method. The specific heats are taken at each stream's mean temperature, guessed here as 80 °C for the oil and 45 °C for the water, to be checked against the outlets. Each outlet temperature is the inlet's plus or minus a change $q/C$, and `.to("delta_degC")` says that it's a change in temperature and not a temperature.

```python
%%kilojoule
c_p_h = oil.c_p(T=T_h_m)
c_p_c = water.c_p(T=T_c_m, p=p_atm)
C_h = kj.formulas.heat_capacity_rate(mdot=mdot_h, c_p=c_p_h)
C_c = kj.formulas.heat_capacity_rate(mdot=mdot_c, c_p=c_p_c)
C_r = kj.formulas.capacity_rate_ratio(C_min=C_h, C_max=C_c)
NTU = kj.formulas.number_of_transfer_units(UA=U*A, C_min=C_h)
epsilon = kj.formulas.counterflow_effectiveness(NTU=NTU, C_r=C_r)
q_max = kj.formulas.maximum_heat_transfer_rate(C_min=C_h, T_h_i=T_h_i, T_c_i=T_c_i)
q_hx = (epsilon*q_max).to("kW")
T_h_o = T_h_i - (q_hx/C_h).to("delta_degC")
T_c_o = T_c_i + (q_hx/C_c).to("delta_degC")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   c_{p,h} &=  \underset{ \mathrm{oil} }{ c_{p} }\left( T = T_{h,m} \right)  = \underset{ \mathrm{oil} }{ c_{p} }\left( T = 80\ \mathrm{{}^{\circ}C} \right) = \left(2{\color{gray}{.07}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.10}}}\right)\times 10^{3}\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{p,c} &=  \underset{ \mathrm{water} }{ c_{p} }\left( T = T_{c,m}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ c_{p} }\left( T = 45\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(418{\color{gray}{0.1}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.2}}}\right)\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}
> \end{aligned}
> $$
>
> Heat capacity rate:
>
> $$
> \begin{aligned}
>   C_{h} &=   \dot{m}_{h}  \cdot  c_{p,h} \\
>     &= 0.40\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  2{\color{gray}{.07}}\times 10^{3}\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)} \cdot \left( \frac{ 1\ \mathrm{W} }{ 1\ \mathrm{J}/\mathrm{s} } \right) \\
>     &= \left(8{\color{gray}{27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 43}}}\right)\ \frac{\mathrm{W}}{\mathrm{K}}
> \end{aligned}
> $$
>
> where $\dot{m}_ {h}$ is the mass flow rate and $c_{p,h}$ is the specific heat at constant pressure. Written $C_{h}$ for the hot fluid and $C_{c}$ for the cold. The smaller of the two is $C_{\mathrm{min}}$, the larger $C_{\mathrm{max}}$.
>
> Heat capacity rate:
>
> $$
> \begin{aligned}
>   C_{c} &=   \dot{m}_{c}  \cdot  c_{p,c} \\
>     &= 0.25\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  418{\color{gray}{0.1}}\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)} \cdot \left( \frac{ 1\ \mathrm{W} }{ 1\ \mathrm{J}/\mathrm{s} } \right) \\
>     &= \left(10{\color{gray}{45}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 24}}}\right)\ \frac{\mathrm{W}}{\mathrm{K}}
> \end{aligned}
> $$
>
> where $\dot{m}_ {c}$ is the mass flow rate and $c_{p,c}$ is the specific heat at constant pressure. Written $C_{h}$ for the hot fluid and $C_{c}$ for the cold. The smaller of the two is $C_{\mathrm{min}}$, the larger $C_{\mathrm{max}}$.
>
> Heat capacity rate ratio:
>
> $$
> \begin{aligned}
>   C_{r} &=  \frac{ C_{h} }{ C_{c} } \\
>     &= \frac{ 8{\color{gray}{27}}\ \frac{\mathrm{W}}{\mathrm{K}} }{ 10{\color{gray}{45}}\ \frac{\mathrm{W}}{\mathrm{K}} } \\
>     &= 0.7{\color{gray}{91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.045}}}
> \end{aligned}
> $$
>
> where $C_{h}$ is the smaller heat capacity rate and $C_{c}$ is the larger heat capacity rate. $0 \le C_{r} \le 1$. $C_{r} = 0$ when one stream boils or condenses, since its heat capacity rate is then infinite.
>
> Number of transfer units:
>
> $$
> \begin{aligned}
>   \mathrm{NTU} &=  \frac{  U  \cdot  A  }{ C_{h} } \\
>     &= \frac{  250\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  6\ \mathrm{m}^{2}  }{ 8{\color{gray}{27}}\ \frac{\mathrm{W}}{\mathrm{K}} } \\
>     &= 1.8{\color{gray}{14}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.095}}}
> \end{aligned}
> $$
>
> With the heat capacity rate ratio $C_{r}$, $\mathrm{NTU}$ gives the effectiveness of a given flow arrangement.
>
> Effectiveness, counterflow (Kays and London, 1984), for $C_{r} < 1$:
>
> $$
> \begin{aligned}
>   \epsilon &=  \frac{  1 - \mathrm{ exp }\left(  -\mathrm{NTU}  \cdot  \left(  1 - C_{r}  \right)  \right)  }{  1 -  C_{r}  \cdot  \mathrm{ exp }\left(  -\mathrm{NTU}  \cdot  \left(  1 - C_{r}  \right)  \right)   } \\
>     &= \frac{  1 - \mathrm{ exp }\left(  -\left( 1.8{\color{gray}{14}} \right)  \cdot  \left(  1 - 0.7{\color{gray}{91}}  \right)  \right)  }{  1 -  0.7{\color{gray}{91}}  \cdot  \mathrm{ exp }\left(  -\left( 1.8{\color{gray}{14}} \right)  \cdot  \left(  1 - 0.7{\color{gray}{91}}  \right)  \right)   } \\
>     &= 0.6{\color{gray}{88}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.022}}}
> \end{aligned}
> $$
>
> where $\epsilon$ is the effectiveness. As $\mathrm{NTU}$ grows, $\epsilon$ approaches 1 for any $C_{r}$. `evaluate("NTU", ...)` gives $\mathrm{NTU}$ from $\epsilon$.
>
> Maximum possible heat transfer rate:
>
> $$
> \begin{aligned}
>   q_{\mathrm{max}} &=   C_{h}  \cdot  \left(  T_{h,i} - T_{c,i}  \right) \\
>     &=  8{\color{gray}{27}}\ \frac{\mathrm{W}}{\mathrm{K}}  \cdot  \left(  110\ \mathrm{{}^{\circ}C} - 20\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(7{\color{gray}{.44}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.39}}}\right)\times 10^{4}\ \mathrm{W}
> \end{aligned}
> $$
>
> where $T_{h,i}$ is the hot fluid inlet temperature and $T_{c,i}$ is the cold fluid inlet temperature. Only an infinitely long counterflow heat exchanger reaches it.
>
> $$
> \begin{aligned}
>   q_{\mathrm{hx}} &=   \epsilon  \cdot  q_{\mathrm{max}} \\
>     &= 0.6{\color{gray}{88}}  \cdot  7{\color{gray}{.44}}\times 10^{4}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) \\
>     &= \left(5{\color{gray}{1.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.1}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{h,o} &=   T_{h,i} - \frac{ q_{\mathrm{hx}} }{ C_{h} } \\
>     &=  110\ \mathrm{{}^{\circ}C} - \frac{ 5{\color{gray}{1.2}}\ \mathrm{kW} }{ 8{\color{gray}{27}}\ \frac{\mathrm{W}}{\mathrm{K}} } \cdot \left( \frac{ 1000\ \mathrm{W} }{ 1\ \mathrm{kW} } \right) \\
>     &= \left(4{\color{gray}{8.1}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.0}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{c,o} &=  T_{c,i} + \frac{ q_{\mathrm{hx}} }{ C_{c} } \\
>     &= 20\ \mathrm{{}^{\circ}C} + \frac{ 5{\color{gray}{1.2}}\ \mathrm{kW} }{ 10{\color{gray}{45}}\ \frac{\mathrm{W}}{\mathrm{K}} } \cdot \left( \frac{ 1000\ \mathrm{W} }{ 1\ \mathrm{kW} } \right) \\
>     &= \left(6{\color{gray}{9.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.3}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
<!-- kj:end -->

The oil has the smaller heat capacity rate, so NTU and the maximum heat rate are built on it. With an NTU of 1.8 the cooler transfers 69 percent of the most possible, 51 kW, and the water leaves at 69 °C, hotter than the oil leaves at 48 °C. Parallel flow could never do that: the same cooler in parallel flow would have an effectiveness of 0.54. The outlets put the mean temperatures at 79 °C and 44.5 °C, close to the guesses, so the specific heats stand.

## Where to go from here

- The convection coefficients on the two sides of the wall: [Internal forced convection](internal-convection.md) for flow in tubes, and [External forced convection](external-convection.md) for flow across tubes and tube banks.
- Condensers and evaporators, where one stream changes phase: [Boiling and condensation](boiling-condensation.md).
- Fins, which most gas-side surfaces have: [Fins](fins.md).
- kiloJoule's heat exchanger tool, which sizes and rates an exchanger of any of these arrangements, with fluids whose properties change along it or that change phase: [Heat exchangers](../../../../docs/exchangers.md).
