---
title: Pumps, turbines and flow meters
summary: The machines that add head to a flow or take it out, and the meters that find a flow rate from a pressure difference. Pump power and similarity, the margin against cavitation, turbines, and orifice, nozzle, venturi and Pitot meters.
builds_on: [head-and-head-loss, bernoulli-equation, cavitation, mass-flow-rate, dimensionless-groups, conservation-of-energy]
---

# Pumps, turbines and flow meters

## What a pump does to a flow

A pump adds mechanical energy to a liquid. Counted for each unit of the liquid's weight, that energy is the pump's [head](../../concepts/head-and-head-loss.md) $h_{pump}$, and the power the liquid receives is its weight flow rate times the head. The shaft has to [supply more](../pump_power.toml), by the pump's efficiency $\eta$:

$$
\dot{W} = \frac{\rho g \dot{V} h_{pump}}{\eta}
$$

A pump has no one head. The maker's curve gives its head against its flow rate, and for a centrifugal pump, the common kind that flings the liquid outward with a spinning impeller, the head falls as the flow rises. The pipe system has a curve too, the head it needs at each flow rate, which rises with the flow. The pump runs where the two curves cross.

![A pump runs where its curve meets the system's: the static head and the head lost](../figures/pump_system_curves.svg)

## One pump at another speed, and pumps of one family

For pumps of one shape, the flow rate, the head and the power each make a dimensionless group with the speed $N$ and the size, and the groups of head and power depend only on the group of flow. From that come the [affinity laws](../pump_affinity_laws.toml): for one pump, the flow rate goes as $N$, the head as $N^2$ and the power as $N^3$. Each point of the curve moves to a corresponding point at the new speed.

![A pump's head against flow rate at two speeds, with the corresponding points joined](../figures/pump_curves.svg)

The same groups, combined so that the size drops out, give the [specific speed](../pump_specific_speed.toml). It tells which kind of pump suits a duty: a centrifugal pump for a high head and a small flow, an axial one, a propeller in a pipe, for a low head and a large flow.

## The margin against cavitation

A liquid boils if its pressure falls to its vapor pressure, and the lowest pressure in a pumped system is usually at the pump's inlet. Bubbles of vapor that form there collapse inside the pump and damage it. This is [cavitation](../../concepts/cavitation.md). The margin against it is the [net positive suction head](../npsh_available.toml), the head at the inlet above the head of the vapor pressure:

$$
\mathrm{NPSH} = \frac{p_{in} - p_v}{\rho g} + \frac{V_{in}^2}{2 g}
$$

What the system makes available has to exceed what the pump's maker says it requires. That often decides how high above the supply a pump may stand.

## Turbines

A turbine is a pump run backward: it takes head from the flow and delivers $\eta$ times the flow's power to its shaft. In both machines the rotor works by changing the fluid's swirl, its motion around the shaft. The torque is the mass flow rate times the change in the angular momentum of each kilogram, which is [Euler's turbomachine equation](../euler_turbomachine_head.toml). A wind turbine stands in the open air, so the only energy it can take is the wind's kinetic energy, and it can't take all of that: air brought to rest would block the air behind it. At best it takes 16/27 of the kinetic energy that would blow through the area its rotor sweeps, which is the [Betz limit](../wind_turbine_power.toml).

## Meters that read a pressure difference

Squeeze a flow through a throat and it speeds up, and by [Bernoulli's equation](../../concepts/bernoulli-equation.md) its pressure falls. The pressure difference between pipe and throat then [gives the flow rate](../obstruction_flow_meter.toml). A [discharge coefficient](../discharge_coefficient.toml) $C_d$ corrects the ideal result for friction and for the jet narrowing past an orifice.

![An orifice plate, a flow nozzle and a venturi in a pipe, each with taps for the pressure difference](../figures/flow_meters.svg)

A [Pitot-static tube](../pitot_tube.toml) measures the speed at one point instead, from the pressure rise where the flow is brought to rest on its tip.

## Choosing a formula

| You want | Start with | Also |
|---|---|---|
| The shaft power of a pump, from its head and flow | [Pump power](../pump_power.toml) | the head the system needs: [mechanical energy balance](../mechanical_energy_balance.toml) |
| Where a pump runs on a pipe line | [Operating point of a pump](../pump_operating_point.toml) | the line's [system head](../system_head.toml), a [parabolic pump curve](../pump_curve_parabola.toml) |
| Two pumps together | [Pumps in series](../pumps_in_series.toml) | [pumps in parallel](../pumps_in_parallel.toml) |
| The same pump at another speed or size | [Affinity laws](../pump_affinity_laws.toml) | |
| The kind of pump for a duty | [Specific speed](../pump_specific_speed.toml) | |
| Whether a pump will cavitate | [NPSH available](../npsh_available.toml) | [from the tank it draws from](../npsh_from_source.toml), the [cavitation number](../cavitation_number.toml) |
| The ideal head of a rotor, from its blade speeds | [Euler's turbomachine equation](../euler_turbomachine_head.toml) | |
| The power of a wind turbine | [Wind turbine power](../wind_turbine_power.toml) | |
| The flow rate through an orifice, a nozzle or a venturi | [Obstruction flow meter](../obstruction_flow_meter.toml) | its [discharge coefficient](../discharge_coefficient.toml), and an [orifice plate's from its geometry](../orifice_discharge_coefficient.toml) |
| The speed at a point | [Pitot-static tube](../pitot_tube.toml) | |
| The flow rate of an open channel | [Weir](../weir_flow_rate.toml) | |

The affinity laws join corresponding points of two curves. They don't say where a slowed pump will run: that's where its new curve crosses the system's. In the NPSH the pressures are absolute, not gauge. An orifice passes only about 0.6 of the ideal flow and a venturi nearly all of it, so the coefficients aren't interchangeable.

## Example: a pump, checked and slowed down

A centrifugal pump delivers 20 L/s of water at 25 °C against a head of 32 m, turning at 1750 rpm with an efficiency of 78 percent. At its inlet, a pipe 100 mm in diameter, the absolute pressure is 60 kPa, and the maker says it requires an NPSH of 3 m. What power does the pump take, is it safe from cavitation, and what changes if it's slowed to 1450 rpm?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
T_w = Quantity(25, "degC")
Vdot_1 = Quantity(20, "L/s")
h_1 = Quantity(32, "m")
N_1 = Quantity(1750, "rpm")
N_2 = Quantity(1450, "rpm")
eta_p = 0.78
p_in = Quantity(60, "kPa")
D_in = Quantity(100, "mm")
```

The density and the vapor pressure are looked up, the vapor pressure as the pressure of saturated liquid at the water's temperature. The affinity laws give the ratio of each new value to the old one.

```python
%%kilojoule
rho_w = water.rho(T=T_w, p=p_in)
p_v = water.p(T=T_w, x=0).to("kPa")
Wdot_1 = kj.formulas.pump_power(rho=rho_w, Vdot=Vdot_1, h_pump=h_1, eta=eta_p).to("kW")
N_s = kj.formulas.pump_specific_speed(omega=N_1, Vdot=Vdot_1, h_pump=h_1)
V_in = (Vdot_1/(pi*D_in**2/4)).to("m/s")
NPSH_a = kj.formulas.npsh_available(p_in=p_in, p_v=p_v, rho=rho_w, V_in=V_in)  #[factors=off]
r_V = kj.formulas.pump_affinity_laws(N_1=N_1, N_2=N_2, quantity="flow rate")
r_h = kj.formulas.pump_affinity_laws(N_1=N_1, N_2=N_2, quantity="head")
r_W = kj.formulas.pump_affinity_laws(N_1=N_1, N_2=N_2, quantity="power")
Wdot_2 = r_W*Wdot_1
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho_{w} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{w}, p = p_{\mathrm{in}} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 25\ \mathrm{{}^{\circ}C}, p = 60\ \mathrm{kPa} \right) = \left(997.0{\color{gray}{29}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.030}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{v} &=  \underset{ \mathrm{water} }{ p }\left( T = T_{w}, x = 0 \right)  = \underset{ \mathrm{water} }{ p }\left( T = 25\ \mathrm{{}^{\circ}C}, x = 0 \right) \cdot \left( \frac{ 1\ \mathrm{kPa} }{ 1000\ \mathrm{Pa} } \right) = \left(3.169{\color{gray}{93}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00079}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> Pump power from its head:
>
> $$
> \begin{aligned}
>   \dot{W}_{1} &=  \frac{    \rho_{w}  \cdot  g   \cdot  \dot{V}_{1}   \cdot  h_{1}  }{ \eta_{p} } \\
>     &= \frac{    997.0{\color{gray}{29}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  20\ \frac{\mathrm{L}}{\mathrm{s}}   \cdot  32\ \mathrm{m}  }{  0.78  } \cdot \left( \frac{ 1\ \mathrm{kW} \cdot \mathrm{m} \cdot \mathrm{s}^{3} }{ 10^{6}\ \mathrm{kg} \cdot \mathrm{L} } \right) \\
>     &= \left(8.022{\color{gray}{58}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00024}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> where $\dot{W}_ {1}$ is the power to the pump's shaft, $\rho_{w}$ is the density of the fluid, $\dot{V}_ {1}$ is the volume flow rate, $h_{1}$ is the head supplied by the pump, $\eta_{p}$ is the efficiency of the pump, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). $\rho\thinspace g\thinspace\dot{V}\thinspace h$ is the power given to the fluid. For a turbine the shaft gets $\eta$ times that.
>
> Specific speed of a pump:
>
> $$
> \begin{aligned}
>   N_{s} &=  \frac{  N_{1}  \cdot  \sqrt{\dot{V}_{1}}  }{ {\left( g  \cdot  h_{1} \right)}^{\frac{ 3 }{ 4 }} } \\
>     &= \frac{  1750\ \mathrm{rpm}  \cdot  \sqrt{20\ \frac{\mathrm{L}}{\mathrm{s}}}  }{ {\left( 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  32\ \mathrm{m} \right)}^{\frac{ 3 }{ 4 }} } \cdot \left( \frac{ 1\ \mathrm{m}^{1.5} }{ 301.9753\ \mathrm{L}^{0.5} \cdot \mathrm{rpm} \cdot \mathrm{s} } \right) \\
>     &= 0.3476
> \end{aligned}
> $$
>
> where $N_{s}$ is the specific speed, $N_{1}$ is the angular velocity of the shaft, $h_{1}$ is the head, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). Below about 1.5, a centrifugal (radial) pump is the efficient choice; from 1.5 to 3.5 a mixed-flow pump; above that an axial one. The US customary form, in `rpm*sqrt(gpm)/ft^(3/4)`, is 2734 times this.
>
> $$
> \begin{aligned}
>   V_{\mathrm{in}} &=  \frac{ \dot{V}_{1} }{ \frac{  \pi  \cdot  {D_{\mathrm{in}}}^{2}  }{ 4 } } \\
>     &= \frac{ 20\ \frac{\mathrm{L}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(100\ \mathrm{mm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 1000\ \mathrm{m} \cdot \mathrm{mm}^{2} }{ 1\ \mathrm{L} } \right) \\
>     &= 2.5465\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Net positive suction head available:
>
> $$
> \begin{aligned}
>   \mathrm{NPSH}_{a} &=  \frac{  p_{\mathrm{in}} - p_{v}  }{  \rho_{w}  \cdot  g  } + \frac{ {V_{\mathrm{in}}}^{2} }{  2  \cdot  g  } \\
>     &= \frac{  60\ \mathrm{kPa} - 3.169{\color{gray}{93}}\ \mathrm{kPa}  }{  997.0{\color{gray}{29}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } + \frac{ {\left(2.5465\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \\
>     &= \left(6.142{\color{gray}{94}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00019}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $p_{\mathrm{in}}$ is the absolute pressure at the pump's inlet, $p_{v}$ is the vapor pressure of the liquid, $V_{\mathrm{in}}$ is the mean velocity at the pump's inlet, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). It must exceed the $\mathrm{NPSH}$ the pump requires, which its maker gives and which rises with the flow. Drawing from a tank, $p_{in}$ follows from the energy balance: the tank's pressure head, less the lift and the suction line's losses.
>
> Pump affinity laws, for quantity = flow rate:
>
> $$
> \begin{aligned}
>   r_{V} &=   \frac{ N_{2} }{ N_{1} }  \cdot  {1}^{3} \\
>     &=  \frac{ 1450\ \mathrm{rpm} }{ 1750\ \mathrm{rpm} }  \cdot  {1}^{3} \\
>     &= 0.82857
> \end{aligned}
> $$
>
> where $r_{V}$ is the new value over old: of the flow rate, the head or the power; $N_{2}$ is the new rotational speed; $N_{1}$ is the old rotational speed; and $D_2/D_1 = 1$ (its default). From the machine's dimensionless groups: flow coefficient $\dot{V}/(N\thinspace D^{3})$, head coefficient $g\thinspace h/(N\thinspace D)^{2}$ and power coefficient $P/(\rho\thinspace N^{3}\thinspace D^{5})$ stay the same at corresponding points. Slowing a pump by 20% cuts its power nearly in half.
>
> Pump affinity laws, for quantity = head:
>
> $$
> \begin{aligned}
>   r_{h} &=   {\left(\frac{ N_{2} }{ N_{1} }\right)}^{2}  \cdot  {1}^{2} \\
>     &=  {\left(\frac{ 1450\ \mathrm{rpm} }{ 1750\ \mathrm{rpm} }\right)}^{2}  \cdot  {1}^{2} \\
>     &= 0.68653
> \end{aligned}
> $$
>
> where $r_{h}$ is the new value over old: of the flow rate, the head or the power; and $D_2/D_1 = 1$ (its default). From the machine's dimensionless groups: flow coefficient $\dot{V}/(N\thinspace D^{3})$, head coefficient $g\thinspace h/(N\thinspace D)^{2}$ and power coefficient $P/(\rho\thinspace N^{3}\thinspace D^{5})$ stay the same at corresponding points. Slowing a pump by 20% cuts its power nearly in half.
>
> Pump affinity laws, for quantity = power:
>
> $$
> \begin{aligned}
>   r_{W} &=    1  \cdot  {\left(\frac{ N_{2} }{ N_{1} }\right)}^{3}   \cdot  {1}^{5} \\
>     &=   1  \cdot  {\left(\frac{ 1450\ \mathrm{rpm} }{ 1750\ \mathrm{rpm} }\right)}^{3}   \cdot  {1}^{5} \\
>     &= 0.56884
> \end{aligned}
> $$
>
> where $r_{W}$ is the new value over old: of the flow rate, the head or the power; $D_2/D_1 = 1$ (its default); and $\rho_2/\rho_1 = 1$ (its default). From the machine's dimensionless groups: flow coefficient $\dot{V}/(N\thinspace D^{3})$, head coefficient $g\thinspace h/(N\thinspace D)^{2}$ and power coefficient $P/(\rho\thinspace N^{3}\thinspace D^{5})$ stay the same at corresponding points. Slowing a pump by 20% cuts its power nearly in half.
>
> $$
> \begin{aligned}
>   \dot{W}_{2} &=   r_{W}  \cdot  \dot{W}_{1} \\
>     &=  0.56884  \cdot  8.022{\color{gray}{58}}\ \mathrm{kW} \\
>     &= \left(4.563{\color{gray}{56}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00014}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

The pump takes 8.0 kW at its shaft. Its specific speed of 0.35 is well below 1.5, so a centrifugal pump is the right kind for this duty. The inlet has 6.1 m of NPSH against the 3 m required, twice what's needed. At 1450 rpm the corresponding point has 83 percent of the flow and 69 percent of the head, 16.6 L/s at 22 m, for 57 percent of the power: 4.6 kW. Whether the pump runs at that point depends on the system's curve.

## Where to go from here

- The head a system needs, which the pump has to match: [Flow in pipes and ducts](pipe-flow.md).
- kiloJoule's pipe and pump objects, which find where a pump runs on a system, with its power and its suction head: [Pipe systems](../../../../docs/pipes.md).
- Weirs and gates, the meters of open channels: [Open-channel flow](open-channel.md).
- Compressors and turbines for gases and steam, where the density changes and the work is a change of enthalpy: [The first law: energy balances](../../thermo/theory/energy-balances.md) in thermodynamics.
- kiloJoule's device objects, which solve a pump, a fan or a turbine from its inlet state and its efficiency: [Compressors, turbines, pumps and other devices](../../../../docs/devices.md).
