---
title: Exergy
summary: The work that a mass, a flowing stream or a heat transfer could deliver if it were brought reversibly to the state of its surroundings, how real processes destroy that potential, and the efficiency that measures how much of it is kept.
builds_on: [exergy, second-law, entropy, reversible-and-isentropic-processes, carnot-limit, enthalpy]
---

# Exergy

## Energy that can do work

An energy balance never shows a loss. Energy is conserved, so every kilojoule that enters a device leaves it or stays in it. Yet a kilojoule of electricity can do things that a kilojoule of lukewarm water can't. What a real process loses is the ability to do work, and [exergy](../../concepts/exergy.md) is the measure of that ability: the most useful work that could be had by bringing something into equilibrium with its surroundings.

The surroundings set the zero. Air or water at the temperature $T_0$ and pressure $p_0$ of the environment can drive nothing, however much energy it holds. That condition is called the dead state. Exergy therefore belongs to a state and its environment together, and a value of it means something only with its $T_0$ and $p_0$, often 25 °C and 100 kPa.

![A stream brought reversibly to the state of its environment, giving work and exchanging heat with the environment only](../figures/exergy_stream.svg)

## What carries exergy

Picture a stream led through an ideal device that brings it to the dead state [reversibly](../../concepts/reversible-and-isentropic-processes.md), as in the figure, exchanging heat only with the environment. The work that comes out, for each unit of mass, is the stream's flow exergy:

$$
\psi = (h - h_0) - T_0 (s - s_0) + \frac{\mathrm{Vel}^2}{2} + g z
$$

The first term is the energy the stream gives up, as [enthalpy](../../concepts/enthalpy.md). The second is the part of that energy which has to go to the environment as heat, to carry away the [entropy](../../concepts/entropy.md) the stream arrived with. Kinetic and potential energy are work already, and count in full. A mass that doesn't flow has the same form, with internal energy in place of enthalpy and a term for the work of pushing back the atmosphere. Heat $Q$ at a temperature $T$ carries the work a [Carnot engine](../../concepts/carnot-limit.md) would make of it, $Q (1 - T_0/T)$, and work is exergy in full.

## Destroyed, not conserved

Exergy is not conserved. A reversible process passes on all the exergy it receives, and every real process destroys some, in proportion to the entropy it generates:

$$
X_{destroyed} = T_0 S_{gen}
$$

This is the Gouy–Stodola relation, and it puts the [second law](../../concepts/second-law.md) in kilojoules. Friction, the pressure drop through a valve, mixing, combustion and heat transfer across a temperature difference all generate entropy, so they all destroy exergy. An exergy balance on a device then reads: the exergy that enters, less the exergy that leaves, less the exergy destroyed, is the change of the exergy stored inside. The destroyed part is the work a reversible device would have delivered and the real one didn't. Worked out for each component of a plant, it shows where the losses are.

![Energy and exergy of the steam through the turbine of the example below, for each kilogram: the energy that goes in all comes out, while part of the exergy is destroyed](../../concepts/figures/exergy_bars.svg)

## How good a device is

The second-law efficiency compares what a device does with the best the second law allows between the same states:

$$
\eta_{II} = \frac{X_{recovered}}{X_{expended}}
$$

For a turbine it's the work delivered over the drop in the flow exergy of the fluid. For a heat engine it's the thermal efficiency over the Carnot efficiency. It can tell a very different story from an efficiency based on energy. An electric heater turns all of its electricity into heat, which is 100 percent by energy. But that heat arrives at room temperature, where it's worth little work, and the second-law efficiency is only a few percent.

## Choosing a formula

| You want | Use | Note |
|---|---|---|
| The exergy of a fixed mass, such as the contents of a tank or a cylinder | [Exergy of a closed system](../closed_system_exergy.toml) | it's never negative |
| The exergy of a stream that enters or leaves a device | [Exergy of a flowing stream](../flow_exergy.toml) | for an ideal gas with constant specific heats, [Flow exergy of an ideal gas](../ideal_gas_flow_exergy.toml) needs only $T$ and $p$ |
| The exergy that goes with a heat transfer | [Exergy of heat](../heat_exergy.toml) | $T$ is the temperature where the heat crosses the boundary |
| The exergy lost in a process | [Exergy destroyed](../exergy_destruction.toml) | the entropy generated comes from an entropy balance, for a [closed system](../second_law_closed_system.toml) or a [steady flow](../second_law_steady_flow.toml) |
| A measure of a device | [Second-law efficiency](../second_law_efficiency.toml) | say what counts as recovered and what as expended |

Take $h_0$ and $s_0$ for the same substance as $h$ and $s$, at $T_0$ and $p_0$ and from the same source, so that the arbitrary zeros of enthalpy and entropy cancel. For water at 25 °C and 100 kPa that's the liquid. A stream at a pressure below $p_0$ can have a negative flow exergy, and heat below $T_0$ carries exergy in the direction opposite to the heat.

## Example: the exergy destroyed in a steam turbine

Steam enters a turbine at 4 MPa and 450 °C and leaves at 50 kPa with a [quality](../../concepts/saturation-and-quality.md) of 0.95. The turbine is adiabatic: it loses no heat. The surroundings are at 25 °C and 100 kPa. For each kilogram of steam, how much work does the turbine deliver, how much could it have delivered, and how much exergy does it destroy?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")
-->

State 0 is the dead state, state 1 the inlet and state 2 the exit. Each is fixed by two properties, and the table looks up the rest.

```python
water = kj.realfluid.Properties("water")
m_s = Quantity(1, "kg")
temperature[0], pressure[0] = Quantity(25, "degC"), Quantity(100, "kPa")
temperature[1], pressure[1] = Quantity(450, "degC"), Quantity(4, "MPa")
pressure[2], quality[2] = Quantity(50, "kPa"), 0.95
for state in [0, 1, 2]:
    kj.states.fix(state, water)
kj.states.display();
```

<!-- kj:output -->
> [!example] Output
>
> **State Properties**
>
> |   | substance | $T$ [°C] | $p$ [kPa] | $v$ [m³/kg] | $u$ [kJ/kg] | $h$ [kJ/kg] | $s$ [kJ/K/kg] | $x$ [] | $c_{v}$ [kJ/K/kg] | $c_{p}$ [kJ/K/kg] | $\gamma$ [] |
> | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
> | 0 | water | 25.00 | 100.00 | 0.001003 | 104.8 | 104.9 | 0.3672 | - | 4.138 | 4.181 | 1.011 |
> | 1 | water | 450.00 | 4000.00 | 0.080043 | 3011.0 | 3331.2 | 6.939 | - | 1.727 | 2.310 | 1.338 |
> | 2 | water | 81.32 | 50.00 | 3.0781 | 2376.1 | 2530.0 | 7.268 | 0.9500 | 1.520 | 2.024 | 1.332 |
<!-- kj:end -->

With no heat loss, the work is the drop in enthalpy. The most it could have been is the drop in flow exergy. The difference is the exergy destroyed, found here from the entropy generated, which for an adiabatic device is the rise in the steam's entropy.

```python
%%kilojoule
W_out = m_s*(specific_enthalpy[1] - specific_enthalpy[2])
psi_1 = kj.formulas.flow_exergy(h=specific_enthalpy[1], h_0=specific_enthalpy[0], T_0=temperature[0], s=specific_entropy[1], s_0=specific_entropy[0])
psi_2 = kj.formulas.flow_exergy(h=specific_enthalpy[2], h_0=specific_enthalpy[0], T_0=temperature[0], s=specific_entropy[2], s_0=specific_entropy[0])
X_expended = m_s*(psi_1 - psi_2)
S_gen = m_s*(specific_entropy[2] - specific_entropy[1])
X_d = kj.formulas.exergy_destruction(T_0=temperature[0], S_gen=S_gen)
eta_II = kj.formulas.second_law_efficiency(X_recovered=W_out, X_expended=X_expended)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   W_{\mathrm{out}} &=   m_{s}  \cdot  \left(  {h}_{ 1 } - {h}_{ 2 }  \right) \\
>     &=  1\ \mathrm{kg}  \cdot  \left(  333{\color{gray}{1.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 253{\color{gray}{0.0}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  \right) \\
>     &= \left(80{\color{gray}{1.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.6}}}\right)\ \mathrm{kJ}
> \end{aligned}
> $$
>
> Exergy of a flowing stream:
>
> $$
> \begin{aligned}
>   \psi_{1} &=    {h}_{ 1 } - {h}_{ 0 }  -  {T}_{ 0 }  \cdot  \left(  {s}_{ 1 } - {s}_{ 0 }  \right)   + \frac{ {\mathrm{Vel}}^{2} }{ 2 } +  g  \cdot  z \\
>     &=   333{\color{gray}{1.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 104{\color{gray}{.92}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  -  298.15\ \mathrm{K}  \cdot  \left(  6.9{\color{gray}{39}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)} - 0.367{\color{gray}{20}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}  \right)   + \frac{ {\left(0.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} }{ 2 } \cdot \left( \frac{ 1\ \mathrm{kJ}/\mathrm{kg} }{ 1000\ \mathrm{m}^{2}/\mathrm{s}^{2} } \right) + 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  0\ \mathrm{m} \cdot \left( \frac{ 1\ \mathrm{kJ}/\mathrm{kg} }{ 1000\ \mathrm{m}^{2}/\mathrm{s}^{2} } \right) \\
>     &= \left(126{\color{gray}{7.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.5}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> where $\psi_{1}$ is the specific flow exergy, ${h}_ { 1 }$ is the specific enthalpy, ${h}_ { 0 }$ is the specific enthalpy at the dead state, ${T}_ { 0 }$ is the temperature of the environment (the dead state), ${s}_ { 1 }$ is the specific entropy, ${s}_ { 0 }$ is the specific entropy at the dead state, $\mathrm{Vel} = 0\ \mathrm{m/s}$ (its default), $z = 0\ \mathrm{m}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). The reversible work of a steady-flow device is the drop in flow exergy between its inlet and its outlet (plus the exergy of any heat). Kinetic and potential energy are exergy in full.
>
> Exergy of a flowing stream:
>
> $$
> \begin{aligned}
>   \psi_{2} &=    {h}_{ 2 } - {h}_{ 0 }  -  {T}_{ 0 }  \cdot  \left(  {s}_{ 2 } - {s}_{ 0 }  \right)   + \frac{ {\mathrm{Vel}}^{2} }{ 2 } +  g  \cdot  z \\
>     &=   253{\color{gray}{0.0}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 104{\color{gray}{.92}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  -  298.15\ \mathrm{K}  \cdot  \left(  7.2{\color{gray}{68}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)} - 0.367{\color{gray}{20}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}  \right)   + \frac{ {\left(0.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} }{ 2 } \cdot \left( \frac{ 1\ \mathrm{kJ}/\mathrm{kg} }{ 1000\ \mathrm{m}^{2}/\mathrm{s}^{2} } \right) + 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  0\ \mathrm{m} \cdot \left( \frac{ 1\ \mathrm{kJ}/\mathrm{kg} }{ 1000\ \mathrm{m}^{2}/\mathrm{s}^{2} } \right) \\
>     &= \left(367{\color{gray}{.62}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.74}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> where $\psi_{2}$ is the specific flow exergy, ${h}_ { 2 }$ is the specific enthalpy, ${s}_ { 2 }$ is the specific entropy, $\mathrm{Vel} = 0\ \mathrm{m/s}$ (its default), $z = 0\ \mathrm{m}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). The reversible work of a steady-flow device is the drop in flow exergy between its inlet and its outlet (plus the exergy of any heat). Kinetic and potential energy are exergy in full.
>
> $$
> \begin{aligned}
>   X_{\mathrm{expended}} &=   m_{s}  \cdot  \left(  \psi_{1} - \psi_{2}  \right) \\
>     &=  1\ \mathrm{kg}  \cdot  \left(  126{\color{gray}{7.0}}\ \frac{\mathrm{kJ}}{\mathrm{kg}} - 367{\color{gray}{.62}}\ \frac{\mathrm{kJ}}{\mathrm{kg}}  \right) \\
>     &= \left(89{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.8}}}\right)\ \mathrm{kJ}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   S_{\mathrm{gen}} &=   m_{s}  \cdot  \left(  {s}_{ 2 } - {s}_{ 1 }  \right) \\
>     &=  1\ \mathrm{kg}  \cdot  \left(  7.2{\color{gray}{68}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)} - 6.9{\color{gray}{39}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}  \right) \\
>     &= \left(0.329{\color{gray}{30}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00066}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{K}}
> \end{aligned}
> $$
>
> Exergy destroyed (Gouy-Stodola):
>
> $$
> \begin{aligned}
>   X_{d} &=   {T}_{ 0 }  \cdot  S_{\mathrm{gen}} \\
>     &=  298.15\ \mathrm{K}  \cdot  0.329{\color{gray}{30}}\ \frac{\mathrm{kJ}}{\mathrm{K}} \\
>     &= \left(98{\color{gray}{.18}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.20}}}\right)\ \mathrm{kJ}
> \end{aligned}
> $$
>
> where $X_{d}$ is the exergy destroyed and $S_{\mathrm{gen}}$ is the entropy generated. It is the reversible work less the work actually had, and it is never negative. An exergy balance on any system: exergy in, less exergy out, less exergy destroyed, equals the change in the system's exergy.
>
> Second-law efficiency:
>
> $$
> \begin{aligned}
>   \eta_{\mathrm{II}} &=  \frac{ W_{\mathrm{out}} }{ X_{\mathrm{expended}} } \\
>     &= \frac{ 80{\color{gray}{1.2}}\ \mathrm{kJ} }{ 89{\color{gray}{9.4}}\ \mathrm{kJ} } \\
>     &= 0.8908{\color{gray}{34}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000021}}}
> \end{aligned}
> $$
>
> where $W_{\mathrm{out}}$ is the exergy recovered: the useful work or the exergy gained by what is being heated, cooled or compressed; and $X_{\mathrm{expended}}$ is the exergy expended: the drop in exergy of the source, or the work supplied. It is 1 less the exergy destroyed over the exergy expended. For a heat engine it is the thermal efficiency over the Carnot efficiency; for a turbine, the work over the drop in flow exergy; for a refrigerator, its coefficient of performance over the Carnot one. An electric heater has a first-law efficiency of 1 and a second-law efficiency of a few percent.
<!-- kj:end -->

Each kilogram of steam gives up 899 kJ of flow exergy and delivers 801 kJ of work, a second-law efficiency of 0.89. The other 98 kJ is destroyed, and the two routes to it agree: it's the exergy expended less the work, and it's also $T_0 S_{gen}$. The energy balance shows none of this, because all of the enthalpy the steam lost became work. The loss is in the exit state, which has more entropy, and so more enthalpy, than the exit of a reversible turbine would. The steam still holds 368 kJ/kg of exergy as it leaves, for whatever comes after the turbine to use or to waste.

## Where to go from here

- Where the entropy generated comes from, and the isentropic efficiency that a turbine is more often rated by: [The second law: entropy and efficiencies](second-law.md).
- The energy balances that every exergy analysis starts from: [The first law: energy balances](energy-balances.md).
- The states table used in the example: [State and process tables](../../../../docs/tables.md).
