---
title: "The first law: energy balances"
summary: "Keeping account of energy: the balance for a fixed mass and for a device that fluid flows through steadily, the work of a gas in a cylinder, and the efficiency and coefficient of performance that score a cycle."
builds_on: [conservation-of-energy, system-and-control-volume, work-and-heat, state-and-properties, enthalpy, steady-flow-devices, thermal-efficiency-and-cop]
---

# The first law: energy balances

## Energy is counted, never made

The first law of thermodynamics says that energy is [conserved](../../concepts/conservation-of-energy.md). A system's energy changes only by what crosses its boundary, so every formula on this page is one sentence written for a particular case: what goes in, less what comes out, is the change in what is stored.

The work of a problem is therefore in the setting up. Choose the [system](../../concepts/system-and-control-volume.md) and draw its boundary. List what crosses it: [heat, work](../../concepts/work-and-heat.md), and mass if it is open. Then find the [properties](../../concepts/state-and-properties.md) at each state, from a table or a property lookup. The balance itself is a line of arithmetic.

![A closed system and a control volume in steady flow, with the heat, work and mass that cross each boundary](../figures/energy_balances.svg)

## A fixed mass

A closed system keeps the same mass, which goes from a state 1 to a state 2. With its kinetic and potential energy unchanged, what it stores is internal energy $u$, the energy of its molecules:

$$
Q - W = m (u_2 - u_1)
$$

$Q$ is the heat added to the system and $W$ the work the system does. For a gas in a cylinder the work is boundary work, the area under the process on pressure-volume axes, so it depends on the path the process takes and not only on its end states. A [polytropic](../../concepts/polytropic-process.md) path covers most cases. The heat has no formula of its own here. It's usually what the balance is solved for.

## A steady flow through a device

A turbine, a compressor or a nozzle is a control volume: fluid flows through it. Each unit mass that enters brings its [enthalpy](../../concepts/enthalpy.md) $h$, which is its internal energy plus the work of pushing it in, and its kinetic and potential energy. At [steady state](../../concepts/steady-state.md) nothing accumulates inside, and the balance is between rates:

$$
\dot{Q} - \dot{W} = \dot{m} \left( h_e - h_i + \frac{\mathrm{Vel}_e^2 - \mathrm{Vel}_i^2}{2} + g (z_e - z_i) \right)
$$

$\dot{m}$ is the mass flow rate, $\mathrm{Vel}$ the velocity and $z$ the height, at the inlet $i$ and the exit $e$. Each of the [steady-flow devices](../../concepts/steady-flow-devices.md) keeps a few of these terms. A turbine trades enthalpy for work, a nozzle trades it for velocity, and a valve has neither heat nor work, so the enthalpy leaves as it came.

## Around a cycle

A system that goes around a cycle returns to its first state, so its energy is unchanged and the net work it delivers equals the net heat it takes in. That gives the two scores of a cycle. A heat engine's [thermal efficiency](../../concepts/thermal-efficiency-and-cop.md) is the net work over the heat supplied. A refrigerator's or a heat pump's coefficient of performance is the heat it moves over the work it takes.

![A heat engine and a refrigerator or heat pump, each between a hot and a cold reservoir](../figures/heat_engine_and_refrigerator.svg)

The first law makes the energies add up. It doesn't say how high an efficiency can be: that takes [the second law](second-law.md).

## Choosing a formula

| The situation | Start with | Also |
|---|---|---|
| A fixed mass between two states: a tank, a piston and cylinder | [First law, closed system](../closed_system_energy.toml) | |
| The work of a gas expanding or being compressed in a cylinder | [Boundary work, polytropic process](../polytropic_boundary_work.toml) | [isothermal](../isothermal_boundary_work.toml), for an ideal gas |
| A turbine, compressor, pump or any device with one stream | [First law, steady flow](../steady_flow_energy.toml) | |
| A nozzle or a diffuser | [Exit velocity of a nozzle](../nozzle_exit_velocity.toml) | |
| A valve or another restriction | [Throttling valve](../throttling_valve.toml) | |
| Two streams that mix | [Adiabatic mixing of two streams](../adiabatic_mixing.toml) | |
| A fan in a duct | [Temperature rise of air through a fan](../fan_temperature_rise.toml) | |
| The score of a heat engine | [Thermal efficiency of a heat engine](../thermal_efficiency.toml) | |
| The score of a refrigerator or a heat pump | [Coefficient of performance](../coefficient_of_performance.toml) | |

Watch the signs: in these formulas heat is positive into the system and work is positive out of it, so a heat loss and a compressor's work are negative numbers. Take the values of $u$ and $h$ at every state from the same source, because tables put their zeros in different places. And keep the shortcut $c_p \Delta T$ for [ideal gases](ideal-gases.md): for steam or a refrigerant, look the enthalpy up.

## Example: steam expanding in a cylinder

A cylinder with a piston holds 50 g of steam at 1000 kPa and 300 °C. The steam pushes the piston out until its pressure has fallen to 200 kPa, along a polytropic path with $n = 1.2$. How much work does the steam do, and how much heat does it exchange with the cylinder?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
m_s = Quantity(50, "g")
T_1 = Quantity(300, "degC")
p_1 = Quantity(1000, "kPa")
p_2 = Quantity(200, "kPa")
n = 1.2
```

The steam is a closed system. Temperature and pressure fix its first state. The path gives the specific volume at the end, which is the volume of a unit mass, and that volume with the pressure fixes the second state. The path also gives the work, and the energy balance then gives the heat.

```python
%%kilojoule
v_1 = water.v(T=T_1, p=p_1)
u_1 = water.u(T=T_1, p=p_1)
v_2 = v_1*(p_1/p_2)**(1/n)
u_2 = water.u(p=p_2, v=v_2)
T_2 = water.T(p=p_2, v=v_2)
w_b = kj.formulas.polytropic_boundary_work(p_1=p_1, v_1=v_1, p_2=p_2, v_2=v_2, n=n)
W_b = (m_s*w_b).to("kJ")
Q_in = W_b + m_s*(u_2 - u_1)
kj.formulas.closed_system_energy(Q=Q_in, W=W_b, m=m_s, u_1=u_1, u_2=u_2)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{1} &=  \underset{ \mathrm{water} }{ v }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ v }\left( T = 300\ \mathrm{{}^{\circ}C}, p = 1000\ \mathrm{kPa} \right) = \left(0.257{\color{gray}{99}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00013}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   u_{1} &=  \underset{ \mathrm{water} }{ u }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ u }\left( T = 300\ \mathrm{{}^{\circ}C}, p = 1000\ \mathrm{kPa} \right) = \left(279{\color{gray}{3.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.6}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{2} &=   v_{1}  \cdot  {\left(\frac{ p_{1} }{ p_{2} }\right)}^{\frac{ 1 }{ n }} \\
>     &=  0.257{\color{gray}{99}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}  \cdot  {\left(\frac{ 1000\ \mathrm{kPa} }{ 200\ \mathrm{kPa} }\right)}^{\frac{ 1 }{  1.2  }} \\
>     &= \left(0.986{\color{gray}{45}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00049}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   u_{2} &=  \underset{ \mathrm{water} }{ u }\left( p = p_{2}, v = v_{2} \right)  = \underset{ \mathrm{water} }{ u }\left( p = 200\ \mathrm{kPa}, v = 0.986{\color{gray}{45}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}} \right) = \left(259{\color{gray}{4.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.2}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{2} &=  \underset{ \mathrm{water} }{ T }\left( p = p_{2}, v = v_{2} \right)  = \underset{ \mathrm{water} }{ T }\left( p = 200\ \mathrm{kPa}, v = 0.986{\color{gray}{45}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}} \right) = \left(160.8{\color{gray}{99}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.081}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> Boundary work, polytropic process:
>
> $$
> \begin{aligned}
>   w_{b} &=  \frac{   p_{2}  \cdot  v_{2}  -  p_{1}  \cdot  v_{1}   }{  1 - n  } \\
>     &= \frac{   200\ \mathrm{kPa}  \cdot  0.986{\color{gray}{45}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}  -  1000\ \mathrm{kPa}  \cdot  0.257{\color{gray}{99}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}   }{  1 -  1.2   } \cdot \left( \frac{ 1\ \mathrm{kJ} }{ 1\ \mathrm{kPa} \cdot \mathrm{m}^{3} } \right) \\
>     &= \left(303{\color{gray}{.49}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.15}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> where $w_{b}$ is the specific boundary work done by the system, $p_{2}$ is the pressure at state 2, $v_{2}$ is the specific volume at state 2, $p_{1}$ is the pressure at state 1, $v_{1}$ is the specific volume at state 1, and $n$ is the polytropic exponent. $w_{b}$ is work done by the system. For $n = 1$ use the isothermal form.
>
> $$
> \begin{aligned}
>   W_{b} &=   m_{s}  \cdot  w_{b} \\
>     &= 50\ \mathrm{g}  \cdot  303{\color{gray}{.49}}\ \frac{\mathrm{kJ}}{\mathrm{kg}} \cdot \left( \frac{ 1\ \mathrm{kg} }{ 1000\ \mathrm{g} } \right) \\
>     &= \left(15.17{\color{gray}{46}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0076}}}\right)\ \mathrm{kJ}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Q_{\mathrm{in}} &=  W_{b} +  m_{s}  \cdot  \left(  u_{2} - u_{1}  \right) \\
>     &= 15.17{\color{gray}{46}}\ \mathrm{kJ} + 50\ \mathrm{g}  \cdot  \left(  259{\color{gray}{4.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 279{\color{gray}{3.6}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  \right) \cdot \left( \frac{ 1\ \mathrm{kg} }{ 1000\ \mathrm{g} } \right) \\
>     &= \left(5.2{\color{gray}{03}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.024}}}\right)\ \mathrm{kJ}
> \end{aligned}
> $$
>
> First law, closed system:
>
> $$
> \begin{aligned}
>    Q_{\mathrm{in}} - W_{b}  &=  m_{s}  \cdot  \left(  u_{2} - u_{1}  \right) \\
>    5.2{\color{gray}{03}}\ \mathrm{kJ} - 15.17{\color{gray}{46}}\ \mathrm{kJ}  &=  50\ \mathrm{g}  \cdot  \left(  259{\color{gray}{4.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 279{\color{gray}{3.6}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  \right) \\
>   \left(-9.9{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.021}}}\right)\ \mathrm{kJ} &= \left(-9.9{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.021}}}\right)\ \mathrm{kJ} \quad \checkmark
> \end{aligned}
> $$
>
> where $Q_{\mathrm{in}}$ is the heat transfer into the system; $W_{b}$ is the work done by the system; $m_{s}$ is the mass; $u_{2}$ is the specific internal energy, state 2; and $u_{1}$ is the specific internal energy, state 1. $Q$ is heat transfer into the system and $W$ work done by it.
<!-- kj:end -->

The steam does 15.2 kJ of work on the piston, but its internal energy falls by only 10.0 kJ. The other 5.2 kJ has to come in as heat, so on this path the cylinder warms the steam as it expands. The last line puts the values back into the first law, and the check mark says that its two sides agree.

The steam ends at 161 °C. Had the cylinder been insulated and the expansion free of friction, the same steam would have reached 200 kPa at about 120 °C and done about 13 kJ of work. Between the same two pressures, the work depends on the path.

## Where to go from here

- When the fluid is a gas such as air, its properties follow from simple formulas: [Ideal gases](ideal-gases.md).
- What the first law can't say, which is how good a device or a cycle can be: [The second law: entropy and efficiencies](second-law.md).
- The balances of this page put together into engines: [Gas power cycles](gas-power-cycles.md).
- kiloJoule's device objects solve a turbine, compressor, pump, nozzle or valve from its inlet and its efficiency: [Compressors, turbines, pumps and other devices](../../../../docs/devices.md). For the states of a whole problem in one table, see [State and process tables](../../../../docs/tables.md).
