---
title: Gas power cycles
summary: The ideal cycles that stand for engines whose working fluid stays a gas. The Otto, Diesel and dual cycles model piston engines, and the Brayton cycle models gas turbines and jet engines.
builds_on: [air-standard-cycles, thermal-efficiency-and-cop, reversible-and-isentropic-processes, ideal-gas, specific-heats, carnot-limit]
---

# Gas power cycles

## An engine as a cycle

A car's engine or a gas turbine takes in air, burns fuel in it and throws the products away. To study it, the engine is replaced by a simpler model: a fixed mass of air, an [ideal gas](../../concepts/ideal-gas.md), that goes around a closed cycle. The burning becomes heat added from outside, the exhaust becomes heat rejected, and every process is taken as [internally reversible](../../concepts/reversible-and-isentropic-processes.md), with no friction in the gas. These are the [air-standard](../../concepts/air-standard-cycles.md) assumptions.

With constant [specific heats](../../concepts/specific-heats.md) as well, each cycle's [thermal efficiency](../../concepts/thermal-efficiency-and-cop.md) becomes a formula in one or two ratios. This page's formulas are of that kind. They give an upper bound and the right trends, not a real engine's efficiency.

## Piston engines: Otto, Diesel and dual

In a piston engine the compression and the expansion are fast, with little time for heat to leave the gas, so they're modelled as isentropic: reversible, with no heat transfer. The cycles differ in how the heat is added. In a spark-ignition engine the mixture burns almost at once, while the piston hardly moves: the Otto cycle adds heat at constant volume. In a diesel the fuel burns as it's injected, while the piston moves out: the Diesel cycle adds heat at constant pressure. The dual cycle does some of each, and is closer to both kinds of engine.

![Pressure against volume for the air-standard Otto, Diesel and dual cycles](../figures/reciprocating_cycles.svg)

## The compression ratio

The number that matters most for a piston engine is the compression ratio $r$, the largest volume of the cylinder over the smallest. The Otto cycle's efficiency depends on nothing else:

$$
\eta_{th} = 1 - \frac{1}{r^{\gamma - 1}}
$$

$\gamma$ is the ratio of specific heats, 1.4 for air at room temperature. A higher compression ratio means the heat is added to hotter gas, and more of it can become work. At the same compression ratio a Diesel cycle is less efficient than an Otto cycle, the more so the longer its heat addition lasts, which its cutoff ratio measures. Diesel engines do better in practice because they compress air alone, with no fuel in it to ignite too early: they run at compression ratios of 12 to 24, against 8 to 12 for spark-ignition engines.

## Gas turbines: the Brayton cycle

A gas turbine does the same things in steady flow, each in its own component: the air is compressed in a compressor, heated in a combustor and expanded in a turbine, and the exhaust carries the rejected heat away. Its ideal cycle, the Brayton cycle, has isentropic compression and expansion, with heat added and rejected at constant pressure.

![Temperature against entropy for the air-standard Brayton cycle](../figures/brayton_cycle.svg)

Its efficiency depends on the pressure ratio $r_p$ across the compressor, as the Otto cycle's does on $r$. The difference from a piston engine is how much of the turbine's work the compressor takes back: 40 to 80 percent, the back work ratio. So the net work is the difference of two large numbers, and it falls quickly when the compressor or the turbine is less than ideal. For given inlet and peak temperatures, it is greatest at one pressure ratio.

## Jet engines

A jet engine is a gas turbine whose turbine takes only the work that the compressor needs. The hot gas leaves it still at a high pressure and expands in a nozzle instead, and the engine's output is the momentum of that jet. The thrust is the mass flow rate times the gain in velocity. Thrust made by a small flow leaving very fast wastes kinetic energy in the air left behind, which is what the propulsive efficiency measures.

## Choosing a formula

| The engine | Start with | Also |
|---|---|---|
| Spark-ignition (gasoline) engine | [Otto cycle](../otto_efficiency.toml) | [compression ratio](../compression_ratio.toml), [mean effective pressure](../mean_effective_pressure.toml) |
| Compression-ignition (diesel) engine | [Diesel cycle](../diesel_efficiency.toml) | [dual cycle](../dual_cycle_efficiency.toml) |
| Gas turbine | [Brayton cycle](../brayton_efficiency.toml), simple or with a regenerator, which preheats the compressed air with the exhaust | [back work ratio](../back_work_ratio.toml), [pressure ratio for the most work](../brayton_optimum_pressure_ratio.toml) |
| Jet engine | [Thrust of a jet engine](../jet_thrust.toml) | [propulsive efficiency](../propulsive_efficiency.toml) |
| The state after an isentropic compression or expansion | [Isentropic temperature](../isentropic_temperature.toml) | [isentropic pressure](../isentropic_pressure.toml) |

The compression ratio $r$ is a ratio of volumes, and the Brayton cycle's $r_p$ a ratio of pressures: don't put one in for the other. Temperatures are absolute. All of these formulas take $\gamma$ as constant, and it falls from 1.4 toward 1.3 at the temperatures inside an engine, so they overstate the efficiency even of the ideal cycle.

## Example: an Otto cycle

In each cylinder of a spark-ignition engine the piston sweeps 500 cm³, and 62.5 cm³ is left above it at the top of its stroke, the clearance volume. At the start of compression the air is at 100 kPa and 300 K, and the fuel adds 1000 kJ of heat to each kilogram of air. Model it as an Otto cycle: what are its efficiency, its mean effective pressure and its highest temperature?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="K")
-->

```python
air = kj.idealgas.Properties("air")
V_d = Quantity(500, "cm^3")
V_c = Quantity(62.5, "cm^3")
T_1 = Quantity(300, "K")
p_1 = Quantity(100, "kPa")
q_in = Quantity(1000, "kJ/kg")
```

The compression ratio gives the efficiency, and the efficiency the net work. The mean effective pressure is the net work over the volume the piston sweeps, so it needs the specific volumes at the two ends of the stroke. The air's properties are taken at the inlet temperature, as the cold-air-standard model has them.

```python
%%kilojoule
r = kj.formulas.compression_ratio(V_d=V_d, V_c=V_c)
gamma_air = air.gamma(T=T_1)
c_v_air = air.c_v(T=T_1)
eta_th = kj.formulas.otto_efficiency(r=r, gamma=gamma_air)
w_net = eta_th*q_in
v_1 = air.v(T=T_1, p=p_1)
v_2 = v_1/r
MEP = kj.formulas.mean_effective_pressure(w_net=w_net, v_max=v_1, v_min=v_2)
T_2 = kj.formulas.isentropic_temperature(T_1=T_1, v_1=v_1, v_2=v_2, gamma=gamma_air, given="volumes")
T_3 = T_2 + q_in/c_v_air
```

<!-- kj:output -->
> [!example] Output
>
> Compression ratio from the clearance:
>
> $$
> \begin{aligned}
>   r &=  \frac{ V_{d} + V_{c} }{ V_{c} } \\
>     &= \frac{ 500\ \mathrm{cm}^{3} + 62.5\ \mathrm{cm}^{3} }{ 62.5\ \mathrm{cm}^{3} } \\
>     &= 9.00{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0072}}}
> \end{aligned}
> $$
>
> where $r$ is the compression ratio, the largest volume over the smallest; $V_{d}$ is the displacement volume, swept by the piston; and $V_{c}$ is the clearance volume, left at top dead center. The displacement is the bore's area times the stroke, per cylinder.
>
> $$
> \begin{aligned}
>   \gamma_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \gamma }\left( T = T_{1} \right)  = \underset{ \mathrm{air} }{ \gamma }\left( T = 300\ \mathrm{K} \right) = 1.4{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.014}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{v,\mathrm{air}} &=  \underset{ \mathrm{air} }{ c_{v} }\left( T = T_{1} \right)  = \underset{ \mathrm{air} }{ c_{v} }\left( T = 300\ \mathrm{K} \right) = \left(0.71{\color{gray}{78}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0072}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}
> \end{aligned}
> $$
>
> Efficiency of the ideal Otto cycle:
>
> $$
> \begin{aligned}
>   \eta_{\mathrm{th}} &=   1 - {r}^{\left( 1 - \gamma_{\mathrm{air}} \right)} \\
>     &=  1 - {9.00{\color{gray}{00}}}^{\left( 1 - 1.4{\color{gray}{00}} \right)} \\
>     &= 0.5{\color{gray}{85}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.013}}}
> \end{aligned}
> $$
>
> where $\eta_{\mathrm{th}}$ is the thermal efficiency; and $\gamma_{\mathrm{air}}$ is the ratio of specific heats, $c_{p}/c_{v}$. Isentropic compression, heat added at constant volume, isentropic expansion, heat rejected at constant volume. The efficiency depends on the compression ratio alone, which engine knock limits to about 8 to 12; real engines reach roughly half of this figure.
>
> $$
> \begin{aligned}
>   w_{\mathrm{net}} &=   \eta_{\mathrm{th}}  \cdot  q_{\mathrm{in}} \\
>     &=  0.5{\color{gray}{85}}  \cdot  1000\ \frac{\mathrm{kJ}}{\mathrm{kg}} \\
>     &= \left(5{\color{gray}{85}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 13}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{1} &=  \underset{ \mathrm{air} }{ v }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{air} }{ v }\left( T = 300\ \mathrm{K}, p = 100\ \mathrm{kPa} \right) = 0.86115\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{2} &=  \frac{ v_{1} }{ r } \\
>     &= \frac{ 0.86115\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}} }{ 9.00{\color{gray}{00}} } \\
>     &= \left(0.0956{\color{gray}{84}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000077}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> Mean effective pressure:
>
> $$
> \begin{aligned}
>   \mathrm{MEP} &=  \frac{ w_{\mathrm{net}} }{  v_{1} - v_{2}  } \\
>     &= \frac{ 5{\color{gray}{85}}\ \frac{\mathrm{kJ}}{\mathrm{kg}} }{  0.86115\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}} - 0.0956{\color{gray}{84}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}}  } \cdot \left( \frac{ 1\ \mathrm{kPa} }{ 1\ \mathrm{kJ}/\mathrm{m}^{3} } \right) \\
>     &= \left(7{\color{gray}{64}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 17}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $w_{\mathrm{net}}$ is the net work of the cycle per unit mass, $v_{1}$ is the largest specific volume in the cycle, and $v_{2}$ is the smallest specific volume in the cycle. It compares engines of different size: the larger it is, the more work from a given displacement. With total work and volumes instead of specific ones, the definition is the same.
>
> Isentropic process of an ideal gas: temperature, for given = volumes:
>
> $$
> \begin{aligned}
>   T_{2} &=   T_{1}  \cdot  {\left(\frac{ v_{1} }{ v_{2} }\right)}^{\left( \gamma_{\mathrm{air}} - 1 \right)} \\
>     &=  300\ \mathrm{K}  \cdot  {\left(\frac{ 0.86115\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}} }{ 0.0956{\color{gray}{84}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}} }\right)}^{\left( 1.4{\color{gray}{00}} - 1 \right)} \\
>     &= \left(7{\color{gray}{22}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 22}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
>
> where $T_{2}$ is the temperature at state 2, $T_{1}$ is the temperature at state 1, $v_{1}$ is the specific volume at state 1, and $v_{2}$ is the specific volume at state 2. From the ideal gas's entropy change set to zero. With specific heats that vary, use the relative pressures or the s0 function instead (`ideal_gas_entropy_change_s0`); with constant ones at the average of the two temperatures the error is small.
>
> $$
> \begin{aligned}
>   T_{3} &=  T_{2} + \frac{ q_{\mathrm{in}} }{ c_{v,\mathrm{air}} } \\
>     &= 7{\color{gray}{22}}\ \mathrm{K} + \frac{ 1000\ \frac{\mathrm{kJ}}{\mathrm{kg}} }{ 0.71{\color{gray}{78}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)} } \\
>     &= \left(21{\color{gray}{16}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 26}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
<!-- kj:end -->

The efficiency, 58 percent, comes from the compression ratio alone: the heat added doesn't enter it. A real engine with this compression ratio reaches about half of it. The mean effective pressure times the 500 cm³ the piston sweeps is the net work of one cycle, about 0.38 kJ in each cylinder. The gas peaks near 2100 K, hotter than any metal could stand for long: the engine survives because the gas is that hot only for an instant. The ± on each result comes from the uncertainty of the air's $\gamma$ and $c_v$.

## Where to go from here

- The isentropic relations these cycles are built from: [Ideal gases](ideal-gases.md).
- Compressors and turbines that aren't ideal, and what that costs: [The second law: entropy and efficiencies](second-law.md).
- Where the heat comes from, and how much a fuel gives: [Combustion](combustion.md).
- The nozzle of a jet engine, where the gas reaches the speed of sound: [Compressible flow](../../fluids/theory/compressible.md).
- kiloJoule's tools for a cycle: [State and process tables](../../../../docs/tables.md), and [Compressors, turbines, pumps and other devices](../../../../docs/devices.md) for a gas turbine's machines.
