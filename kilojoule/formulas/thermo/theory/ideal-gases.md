---
title: Ideal gases
summary: "The ideal gas law and what follows from it: energy and enthalpy from the specific heats, changes in entropy, and the isentropic, polytropic and isothermal processes that model compression and expansion."
builds_on: [ideal-gas, specific-heats, state-and-properties, polytropic-process, entropy, reversible-and-isentropic-processes]
---

# Ideal gases

## A substance with simple properties

The properties of most substances have to be looked up. A gas at low density is the exception. Its molecules are so far apart that they hardly affect one another, and its pressure $p$, its temperature $T$ and its specific volume $v$, the volume of a unit mass, then follow one equation, the law of an [ideal gas](../../concepts/ideal-gas.md):

$$
p v = R T
$$

$R$ is the gas constant of the particular gas, the universal constant divided by the gas's molar mass, and $p$ and $T$ are absolute. Air, nitrogen, helium and combustion gases are ideal at ordinary pressures. Steam and refrigerants near [saturation](../../concepts/saturation-and-quality.md), where a vapor is close to condensing, are not, and the formulas on this page fail for them.

## Energy from temperature alone

Because its molecules don't interact, the internal energy $u$ of an ideal gas, which is the energy of those molecules, depends only on its temperature. So does its [enthalpy](../../concepts/enthalpy.md) $h$. Their changes come straight from the [specific heats](../../concepts/specific-heats.md), in any process:

$$
u_2 - u_1 = c_v (T_2 - T_1) \qquad h_2 - h_1 = c_p (T_2 - T_1)
$$

The two specific heats differ by $R$, and their ratio is $\gamma$. They rise with temperature. Taking them as constant, at the average temperature, is good over a few hundred degrees. Over a wider range use a property lookup, which carries the variation.

## Entropy, and the isentropic process

The [entropy](../../concepts/entropy.md) of an ideal gas depends on both temperature and pressure: it rises with the one and falls with the other. A process with no heat transfer and no friction leaves the entropy unchanged, and is called [isentropic](../../concepts/reversible-and-isentropic-processes.md). It's the ideal that compressors, turbines, nozzles and the strokes of an engine are measured against. Setting the change in entropy to zero ties the temperature to the pressure:

$$
\frac{T_2}{T_1} = \left( \frac{p_2}{p_1} \right)^{(\gamma - 1)/\gamma}
$$

A gas compressed this way gets hot, and one expanded this way gets cold, with no heat exchanged at all.

## The path decides the work

Between the same two pressures, the work of compressing a gas depends on how the gas is cooled on the way. Cooling keeps the gas dense, and a denser gas takes less work to push to a higher pressure.

![Pressure against volume for isothermal, polytropic and isentropic compression between the same two pressures](../figures/compression_paths.svg)

With no cooling the path is isentropic and the work is greatest. With enough cooling to hold the temperature the path is isothermal and the work is least. A compressor with some cooling lies between, on a [polytropic](../../concepts/polytropic-process.md) path $p v^n = \mathrm{constant}$ with $n$ between 1 and $\gamma$.

## Choosing a formula

| You need | Start with | Also |
|---|---|---|
| Pressure, specific volume or temperature from the other two | [Ideal gas law](../ideal_gas_law.toml) | |
| $c_p$ or $c_v$ from the gas constant and $\gamma$ | [Specific heats of an ideal gas from their ratio](../ideal_gas_specific_heat.toml) | |
| The change in entropy between two states | [constant specific heats](../ideal_gas_entropy_change.toml) | [variable specific heats](../ideal_gas_entropy_change_s0.toml), from tabulated $s^\circ$ |
| The end of an isentropic compression or expansion | [temperature](../isentropic_temperature.toml), from the pressures or the volumes | [pressure](../isentropic_pressure.toml), from the volumes |
| The work of a gas in a cylinder | [Boundary work, isothermal ideal gas](../isothermal_boundary_work.toml) | [polytropic](../polytropic_boundary_work.toml), and isentropic with $n = \gamma$ |
| The work of a compressor | [Work of compressing an ideal gas in steady flow](../steady_flow_compression_work.toml) | |

Temperatures and pressures in these formulas are absolute: kelvins, and never a gauge pressure. kiloJoule converts a temperature given in °C. The isentropic formulas take one value of $\gamma$, so over a large temperature change they are estimates: the variable-specific-heat forms, or the property lookups of `kj.idealgas`, are closer.

## Example: compressing air, with and without cooling

A compressor draws in 500 L/s of air at 100 kPa and 300 K and delivers it at 800 kPa. What power does it take if the air isn't cooled at all, and how hot does the air leave? What power would it take if the air were cooled enough to stay at 300 K?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo")
-->

```python
air = kj.idealgas.Properties("air")
Vdot_1 = Quantity(500, "L/s")
T_1 = Quantity(300, "K")
p_1 = Quantity(100, "kPa")
p_2 = Quantity(800, "kPa")
```

The gas constant and the ratio of specific heats are properties of air. The ideal gas law turns the volume drawn in into a mass flow rate. With no cooling and no friction the compression is isentropic: the isentropic relation gives the temperature at the exit, and the power is the flow times the rise in enthalpy, $c_p (T_2 - T_1)$. The isothermal case has a formula of its own.

```python
%%kilojoule
R_air = air.R
gamma_air = air.gamma(T=T_1)
v_1 = kj.formulas.ideal_gas_law.solved_for("v")(p=p_1, R=R_air, T=T_1)
mdot_air = (Vdot_1/v_1).to("kg/s")
T_2 = kj.formulas.isentropic_temperature(T_1=T_1, p_1=p_1, p_2=p_2, gamma=gamma_air, given="pressures")
c_p_air = kj.formulas.ideal_gas_specific_heat(R=R_air, gamma=gamma_air, of="constant pressure")
Wdot_s = (mdot_air*c_p_air*(T_2 - T_1)).to("kW")
w_T = kj.formulas.steady_flow_compression_work(R=R_air, T_1=T_1, p_1=p_1, p_2=p_2, process="isothermal")
Wdot_T = (mdot_air*w_T).to("kW")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   R_{\mathrm{air}} &=  \underset{ air }{ R }  = 0.28705\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \gamma_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \gamma }\left( T = T_{1} \right)  = \underset{ \mathrm{air} }{ \gamma }\left( T = 300\ \mathrm{K} \right) = 1.4{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.014}}}
> \end{aligned}
> $$
>
> Ideal gas law, solved for $v$:
>
> $$
> \begin{aligned}
>   v_{1} &=  \frac{  R_{\mathrm{air}}  \cdot  T_{1}  }{ p_{1} } \\
>     &= \frac{  0.28705\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}  \cdot  300\ \mathrm{K}  }{ 100\ \mathrm{kPa} } \cdot \left( \frac{ 1\ \mathrm{kPa} \cdot \mathrm{m}^{3} }{ 1\ \mathrm{kJ} } \right) \\
>     &= 0.86115\ \frac{\mathrm{m}^{3}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> where $v_{1}$ is the specific volume, $R_{\mathrm{air}}$ is the gas constant, $T_{1}$ is the temperature, and $p_{1}$ is the pressure. The gas constant is that of the particular gas, $R_{u}/M$. Pressure and temperature are absolute.
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{air}} &=  \frac{ \dot{V}_{1} }{ v_{1} } \\
>     &= \frac{ 500\ \frac{\mathrm{L}}{\mathrm{s}} }{ 0.86115\ \frac{\mathrm{m}^{3}}{\mathrm{kg}} } \cdot \left( \frac{ 1\ \mathrm{m}^{3} }{ 1000\ \mathrm{L} } \right) \\
>     &= 0.58062\ \frac{\mathrm{kg}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Isentropic process of an ideal gas: temperature, for given = pressures:
>
> $$
> \begin{aligned}
>   T_{2} &=   T_{1}  \cdot  {\left(\frac{ p_{2} }{ p_{1} }\right)}^{\frac{  \gamma_{\mathrm{air}} - 1  }{ \gamma_{\mathrm{air}} }} \\
>     &=  300\ \mathrm{K}  \cdot  {\left(\frac{ 800\ \mathrm{kPa} }{ 100\ \mathrm{kPa} }\right)}^{\frac{  1.4{\color{gray}{00}} - 1  }{ 1.4{\color{gray}{00}} }} \\
>     &= \left(54{\color{gray}{3.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.1}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
>
> where $T_{2}$ is the temperature at state 2; $T_{1}$ is the temperature at state 1; $p_{2}$ is the pressure at state 2; $p_{1}$ is the pressure at state 1; and $\gamma_{\mathrm{air}}$ is the ratio of specific heats, $c_{p}/c_{v}$. From the ideal gas's entropy change set to zero. With specific heats that vary, use the relative pressures or the s0 function instead (`ideal_gas_entropy_change_s0`); with constant ones at the average of the two temperatures the error is small.
>
> Specific heats of an ideal gas from their ratio, for of = constant pressure:
>
> $$
> \begin{aligned}
>   c_{p,\mathrm{air}} &=  \frac{  \gamma_{\mathrm{air}}  \cdot  R_{\mathrm{air}}  }{  \gamma_{\mathrm{air}} - 1  } \\
>     &= \frac{  1.4{\color{gray}{00}}  \cdot  0.28705\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}  }{  1.4{\color{gray}{00}} - 1  } \\
>     &= \left(1.0{\color{gray}{05}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.025}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}
> \end{aligned}
> $$
>
> where $c_{p,\mathrm{air}}$ is the specific heat: $c_{p}$ or $c_{v}$ and $R_{\mathrm{air}}$ is the gas constant of the gas. They differ by the gas constant, $c_{p} - c_{v} = R$, because heating at constant pressure also does the work of expansion. $\gamma$ is 5/3 for monatomic gases, about 1.4 for diatomic ones near room temperature and 1.3 or less for larger molecules.
>
> $$
> \begin{aligned}
>   \dot{W}_{s} &=    \dot{m}_{\mathrm{air}}  \cdot  c_{p,\mathrm{air}}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>     &= 0.58062\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.0{\color{gray}{05}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  54{\color{gray}{3.4}}\ \mathrm{K} - 300\ \mathrm{K}  \right) \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= \left(14{\color{gray}{2.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.2}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> Work of compressing an ideal gas in steady flow, for process = isothermal:
>
> $$
> \begin{aligned}
>   w_{T} &=    R_{\mathrm{air}}  \cdot  T_{1}   \cdot  \mathrm{ ln }\left( \frac{ p_{2} }{ p_{1} } \right) \\
>     &=   0.28705\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}  \cdot  300\ \mathrm{K}   \cdot  \mathrm{ ln }\left( \frac{ 800\ \mathrm{kPa} }{ 100\ \mathrm{kPa} } \right) \\
>     &= 179.07\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> where $w_{T}$ is the work into the compressor per unit mass. The reversible steady-flow work is the integral of $v\thinspace\mathrm{d} p$. Cooling the gas as it is compressed lowers the work: isothermal compression takes the least, isentropic the most. With intercooling between two stages back to the inlet temperature, the least total work is with equal pressure ratios, $\sqrt{p_{2}/p_{1}}$ each.
>
> $$
> \begin{aligned}
>   \dot{W}_{T} &=   \dot{m}_{\mathrm{air}}  \cdot  w_{T} \\
>     &= 0.58062\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  179.07\ \frac{\mathrm{kJ}}{\mathrm{kg}} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= 103.97\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

With no cooling the air leaves at 543 K, about 270 °C, and the compressor takes 142 kW. Held at 300 K it would take 104 kW, 27 percent less. With some cooling the power falls between the two, which is why large compressors are built in stages with coolers between them. Both figures are for a compressor without friction: a real one takes more, by its isentropic efficiency.

The ± on the exit temperature comes from the uncertainty kiloJoule carries on $\gamma$. Taking $\gamma$ as constant costs little over this range: with specific heats that vary, kiloJoule's air properties put the exit about 4 K lower and the power within half a kilowatt.

## Where to go from here

- How close a real compressor or turbine comes to the isentropic ideal: [The second law: entropy and efficiencies](second-law.md).
- These processes joined into the Otto, Diesel and Brayton cycles: [Gas power cycles](gas-power-cycles.md).
- A gas that isn't ideal, and how to tell: [Property relations and equations of state](property-relations.md).
- An ideal gas moving fast enough for its density to change: [Compressible flow](../../fluids/theory/compressible.md) in fluid mechanics.
- The gases kiloJoule has ideal-gas properties for, and how to ask for them: [Substances](../../../../docs/substances.md).
