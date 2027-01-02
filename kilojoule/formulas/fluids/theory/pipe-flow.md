---
title: Flow in pipes and ducts
summary: The pressure a fluid loses to friction as it flows through pipes, ducts and fittings, and the head a pump must supply to drive it. Friction factors, laminar flows, entry lengths, fittings and the energy balance of a pipe system.
builds_on: [head-and-head-loss, friction-factor, reynolds-number, laminar-and-turbulent-flow, fully-developed-flow, hydraulic-diameter, bernoulli-equation]
---

# Flow in pipes and ducts

## Friction uses up pressure

A fluid in a pipe sticks to the wall, by the [no-slip condition](../../concepts/no-slip-condition.md), and the wall drags on the fluid sliding past it. Something has to push against that drag, and in a level pipe it's the pressure, which falls steadily along the pipe. Past the entrance, once the flow is [fully developed](../../concepts/fully-developed-flow.md) and the shape of its velocity profile no longer changes, every metre of pipe takes the same drop. The [Darcy–Weisbach equation](../darcy_weisbach.toml) writes it as

$$
\Delta p = f \frac{L}{D} \frac{\rho V^2}{2}
$$

for a length $L$ of pipe of diameter $D$. $V$ is the mean velocity, the volume flow rate over the pipe's cross-sectional area, which some of the formulas below write as $u_m$. All that's hard about the flow is in one number, the [friction factor](../../concepts/friction-factor.md) $f$.

## What sets the friction factor

The [Reynolds number](../../concepts/reynolds-number.md) $\mathrm{Re}_ D = V D/\nu$ decides first. Below about 2300 the flow is [laminar](../../concepts/laminar-and-turbulent-flow.md). Its velocity profile is a parabola, the friction can be worked out exactly ([Hagen–Poiseuille flow](../hagen_poiseuille.toml)), and $f = 64/\mathrm{Re}_ D$ whatever the wall is made of. Above about 4000 the flow is turbulent, and the wall's roughness matters too: $f$ depends on $\mathrm{Re}_ D$ and on the relative roughness $\varepsilon/D$, the height of the wall's bumps over the diameter. The Colebrook equation gives it, and the Moody chart is a plot of that equation: the [Moody friction factor](../moody_friction_factor.toml) below solves it. Between 2300 and 4000 the flow switches back and forth between the two, and no formula is reliable.

![A tube of diameter D carrying a flow, with a magnified view of its wall, whose roughness height is epsilon](../figures/tube_roughness.svg)

## Fittings, and ducts that aren't round

Valves, bends, entrances and changes of size each stir the flow up, and the stirring costs pressure. Each such minor loss is written as a loss coefficient $K_L$ times the dynamic pressure $\rho V^2/2$. The losses along the pipe and in its fittings add, and the sum is usually written as a [head loss](../../concepts/head-and-head-loss.md), the height of fluid whose weight would give the same pressure drop:

$$
h_L = \left(f \frac{L}{D} + \Sigma K_L\right) \frac{V^2}{2 g}
$$

A duct that isn't round uses the same equations with its [hydraulic diameter](../../concepts/hydraulic-diameter.md), four times the flow's area over its wetted perimeter, in place of $D$. That works well in turbulent flow. In laminar flow each shape has a constant of its own in place of the 64.

## The energy balance of a pipe system

Between two points of a system, whatever the fluid gains in pressure $p$, speed $V$ and height $z$, and whatever friction takes from it, has to come from a pump. Written in heads:

$$
h_{pump} = \frac{p_2 - p_1}{\rho g} + \frac{V_2^2 - V_1^2}{2 g} + z_2 - z_1 + h_L
$$

This [mechanical energy balance](../mechanical_energy_balance.toml) is [Bernoulli's equation](../../concepts/bernoulli-equation.md) with a pump and friction added. It's used in two ways. When the flow rate is known, every term on the right can be worked out and the pump's head follows, as in the example below. When the pump or the head available is known, the flow rate is the unknown. The friction factor depends on it, so the equation has to be solved by trial, or by a solver.

## Choosing a formula

| You want | Start with | Also |
|---|---|---|
| The friction factor of a round pipe | [Moody friction factor](../moody_friction_factor.toml) | explicit in $f$: [Haaland](../haaland.toml), [Swamee–Jain](../swamee_jain.toml); across the transition: [Churchill](../churchill_friction_factor.toml); smooth tubes: [Petukhov](../petukhov_friction_factor.toml) |
| The pressure drop of a length of pipe | [Darcy–Weisbach](../darcy_weisbach.toml) | water mains by rule of thumb: [Hazen–Williams](../hazen_williams.toml) |
| Laminar flow, from the pressure difference to the flow rate | [Hagen–Poiseuille](../hagen_poiseuille.toml) | [between plates](../plane_poiseuille.toml), [in an annulus](../annulus_poiseuille.toml) |
| Laminar friction in a duct that isn't round | [Rectangular duct](../rectangular_duct_laminar_friction.toml) | [plates and triangles](../noncircular_duct_laminar_friction.toml), [any shape](../muzychka_yovanovich_friction.toml), its [hydraulic diameter](../hydraulic_diameter.toml) |
| The loss of a fitting | [Minor loss](../minor_loss.toml) | [sudden expansion](../sudden_expansion_loss.toml), [sudden contraction](../sudden_contraction_loss.toml), [equivalent length](../equivalent_length.toml) |
| The head loss of a pipe with its fittings | [Head loss](../head_loss.toml) | |
| The flow rate a head loss drives, or the diameter for a flow rate, with no trial | [Flow rate at a head loss](../pipe_flow_rate_swamee_jain.toml) | [diameter for a flow rate and head loss](../pipe_diameter_swamee_jain.toml) |
| Pipes joined end to end, or side by side | [Pipes in series](../pipes_in_series.toml) | [pipes in parallel](../pipes_in_parallel.toml) |
| A network of pipes | [Continuity at a junction](../node_continuity.toml) and the [head balance around a loop](../loop_head_balance.toml) | the [Hardy Cross correction](../hardy_cross_correction.toml) |
| The head along a line, to see where the pressure is lowest | [Hydraulic grade line](../hydraulic_grade_line.toml) | [energy grade line](../energy_grade_line.toml) |
| The head a pump must supply, or the flow a head drives | [Mechanical energy balance](../mechanical_energy_balance.toml) | [pumping power](../pumping_power.toml) |
| Where the flow becomes fully developed | [Laminar entry length](../laminar_hydrodynamic_entry_length.toml) | [a duct of any shape](../duct_hydrodynamic_entry_length.toml) |
| The force a flow puts on a bend, a reducer or a nozzle | [Force on a bend, along the inlet](../pipe_bend_force_x.toml) | [across the inlet](../pipe_bend_force_y.toml) |
| The velocity across a turbulent pipe flow | [Power-law profile](../turbulent_pipe_power_law.toml) | its [mean velocity](../power_law_mean_velocity.toml) |
| A liquid that thins or thickens as it is sheared: paint, polymer melts, food | [Power-law fluid](../power_law_fluid.toml) | its [pressure drop](../power_law_pipe_pressure_drop.toml) and [velocity profile](../power_law_velocity_profile.toml) in laminar flow, the [generalized Reynolds number](../metzner_reed_reynolds_number.toml), its [turbulent friction factor](../dodge_metzner_friction_factor.toml) |
| A material that flows only above a yield stress: slurries, drilling mud, toothpaste | [Bingham plastic](../bingham_plastic.toml) | its [flow rate in a pipe](../buckingham_reiner.toml) and [plug radius](../bingham_plug_radius.toml), the [Hedstrom number](../hedstrom_number.toml), where it [stops being laminar](../bingham_critical_yield_ratio.toml) and at [which Reynolds number](../bingham_laminar_reynolds.toml) |
| A tube or a channel roughened with ribs | [Ribbed tube](../ribbed_tube_friction.toml) | [ribbed channel](../ribbed_channel_friction.toml) |
| The pressure surge when a valve slams shut | [Water hammer](../water_hammer.toml) | [pressure wave speed](../pressure_wave_speed.toml) |

Check the Reynolds number before anything else, since laminar and turbulent friction factors can differ several times over. Check which friction factor a source means: the Fanning friction factor is a quarter of the Darcy one used here, and the ribbed-surface formulas give the Fanning one. And where a pipe changes size, check which velocity a loss coefficient is built on.

## Example: pumping water to a higher tank

A pump moves 4 L/s of water at 20 °C from one open tank to another whose surface is 12 m higher. The pipe between them is 80 m of commercial steel, 50 mm in diameter, with a roughness of 0.045 mm. It has a sharp-edged entrance, two threaded 90° elbows, a fully open gate valve and an exit into the upper tank. What head must the pump supply, and what power does it take if its efficiency is 70 percent?

![A pump lifting liquid from a lower tank, point 1, to a higher tank, point 2, through a pipe with a head loss](../figures/pipe_system.svg)

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
T_w = Quantity(20, "degC")
p_atm = Quantity(101325, "Pa")
Vdot_w = Quantity(4, "L/s")
D = Quantity(50, "mm")
L = Quantity(80, "m")
epsilon = Quantity(0.045, "mm")
z_2 = Quantity(12, "m")
K_sum = 0.5 + 2*0.9 + 0.2 + 1    # entrance, two elbows, gate valve, exit
eta_p = 0.70
```

The Reynolds number chooses the friction factor, the friction factor and the fittings give the head loss, and the energy balance between the two water surfaces gives the pump's head. Both surfaces are at atmospheric pressure and hardly move, so the pump's head goes to the lift and to the losses.

```python
%%kilojoule
rho_w = water.rho(T=T_w, p=p_atm)
nu_w = water.nu(T=T_w, p=p_atm)
V_m = (Vdot_w/(pi*D**2/4)).to("m/s")
Re_D = kj.formulas.reynolds_number(V=V_m, D=D, nu=nu_w)
f = kj.formulas.moody_friction_factor(Re_D=Re_D, epsilon=epsilon, D=D)
h_L = kj.formulas.head_loss(f=f, L=L, D=D, V=V_m, K_sum=K_sum)
h_pump = kj.formulas.mechanical_energy_balance(p_1=p_atm, p_2=p_atm, rho=rho_w, z_2=z_2, h_L=h_L)  #[factors=off]
Wdot_pump = kj.formulas.pump_power(rho=rho_w, Vdot=Vdot_w, h_pump=h_pump, eta=eta_p).to("kW")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho_{w} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{w}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 101325\ \mathrm{Pa} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \nu_{w} &=  \underset{ \mathrm{water} }{ \nu }\left( T = T_{w}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ \nu }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 101325\ \mathrm{Pa} \right) = \left(1.0{\color{gray}{03}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.010}}}\right)\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   V_{m} &=  \frac{ \dot{V}_{w} }{ \frac{  \pi  \cdot  {D}^{2}  }{ 4 } } \\
>     &= \frac{ 4\ \frac{\mathrm{L}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(50\ \mathrm{mm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 1000\ \mathrm{m} \cdot \mathrm{mm}^{2} }{ 1\ \mathrm{L} } \right) \\
>     &= 2.0372\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Reynolds number:
>
> $$
> \begin{aligned}
>   Re_{D} &=  \frac{  V_{m}  \cdot  D  }{ \nu_{w} } \\
>     &= \frac{  2.0372\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  50\ \mathrm{mm}  }{ 1.0{\color{gray}{03}}\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= \left(1.0{\color{gray}{15}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.010}}}\right)\times 10^{5}
> \end{aligned}
> $$
>
> where $V_{m}$ is the velocity, $D$ is the characteristic length (diameter), and $\nu_{w}$ is the kinematic viscosity. For a tube, $V$ is the mean velocity and $D$ the diameter (the hydraulic diameter for other ducts); across a cylinder or sphere, $V$ is the free-stream velocity.
>
> Moody friction factor (Moody, 1944; Colebrook, 1939):<sup>†</sup>
>
> $$
> \begin{aligned}
>   f &=  \mathrm{ \underset{ formulas }{ \verb!moody_friction_factor! } }\left( \mathrm{ \verb!Re_D! } = Re_{D}, \mathrm{ epsilon } = \epsilon, \mathrm{ D } = D \right)  = \mathrm{ \underset{ formulas }{ \verb!moody_friction_factor! } }\left( \mathrm{ \verb!Re_D! } = 1.0{\color{gray}{15}}\times 10^{5}, \mathrm{ epsilon } = 0.045\ \mathrm{mm}, \mathrm{ D } = 50\ \mathrm{mm} \right) = 0.02{\color{#CC5F14}{17}}{\color{gray}{99}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000045}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0033_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $f$ is the Darcy friction factor, $\epsilon$ is the roughness height, $D$ is the tube diameter, $\mathrm{Re}_ {cr} = 2300$ (its default), and $\frac{ 1 }{ \sqrt{f} } = -2.0  \cdot  \mathrm{ log10 }\left( \frac{ \frac{ \epsilon }{ D } }{ 3.7 } + \frac{ 2.51 }{  \mathrm{Re}_ D  \cdot  \sqrt{f}  } \right)$ for $\mathrm{Re}_ D > \mathrm{Re}_ {cr}$. Laminar, $f = 64/\mathrm{Re}_ D$, up to the critical Reynolds number $\mathrm{Re}_ {cr}$ (2300 unless given); Colebrook above, implicit in $f$ (kiloJoule solves it numerically). Haaland is an explicit approximation within about 2 %.
>
> Head loss of a pipe with fittings:
>
> $$
> \begin{aligned}
>   h_{L} &=  \frac{  \left( \frac{  f  \cdot  L  }{ D } + K_{\mathrm{sum}} \right)  \cdot  {V_{m}}^{2}  }{  2  \cdot  g  } \\
>     &= \frac{  \left( \frac{ 0.02{\color{#CC5F14}{17}}{\color{gray}{99}}  \cdot  80\ \mathrm{m} \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) }{ 50\ \mathrm{mm} } +  3.5  \right)  \cdot  {\left(2.0372\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \\
>     &= \left({\color{#CC5F14}{8.1}}{\color{gray}{21}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.015}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.1_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $h_{L}$ is the head loss, $L$ is the length of the pipe, $D$ is the pipe diameter, $K_{\mathrm{sum}}$ is the sum of the fittings' loss coefficients, $V_{m}$ is the mean velocity in the pipe, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\thinspace g\thinspace h_L$.
>
> Mechanical energy balance of a pipe system:
>
> $$
> \begin{aligned}
>   h_{\mathrm{pump}} &=   \frac{  p_{\mathrm{atm}} - p_{\mathrm{atm}}  }{  \rho_{w}  \cdot  g  } + \frac{   1  \cdot  {V_{2}}^{2}  -  1  \cdot  {V_{1}}^{2}   }{  2  \cdot  g  } + z_{2} - z_{1}  + h_{\mathrm{turbine}} + h_{L} \\
>     &=  \frac{  101325\ \mathrm{Pa} - 101325\ \mathrm{Pa}  }{  998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } + \frac{   1  \cdot  {\left(0.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  -  1  \cdot  {\left(0.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}   }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } + 12\ \mathrm{m} - 0\ \mathrm{m}  + 0\ \mathrm{m} + {\color{#CC5F14}{8.1}}{\color{gray}{21}}\ \mathrm{m} \\
>     &= \left(2{\color{#CC5F14}{0.1}}{\color{gray}{21}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.015}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.1_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $h_{\mathrm{pump}}$ is the head supplied by the pump, $p_{\mathrm{atm}}$ is the pressure at point 2, $p_{\mathrm{atm}}$ is the pressure at point 1, $\rho_{w}$ is the density of the fluid, $z_{2}$ is the height of point 2, $h_{L}$ is the head loss between the points, $V_1 = 0\ \mathrm{m/s}$ (its default), $V_2 = 0\ \mathrm{m/s}$ (its default), $\alpha_1 = 1$ (its default), $\alpha_2 = 1$ (its default), $z_1 = 0\ \mathrm{m}$ (its default), $h_{turbine} = 0\ \mathrm{m}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). Bernoulli's equation with a pump, a turbine and friction: the pump's head goes to raising the pressure, the speed and the height and to the losses. With no pump, solve it for the flow that makes the losses use up the head available.
>
> Pump power from its head:
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{pump}} &=  \frac{    \rho_{w}  \cdot  g   \cdot  \dot{V}_{w}   \cdot  h_{\mathrm{pump}}  }{ \eta_{p} } \\
>     &= \frac{    998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  4\ \frac{\mathrm{L}}{\mathrm{s}}   \cdot  2{\color{#CC5F14}{0.1}}{\color{gray}{21}}\ \mathrm{m}  }{  0.7  } \cdot \left( \frac{ 1\ \mathrm{kW} \cdot \mathrm{m} \cdot \mathrm{s}^{3} }{ 10^{6}\ \mathrm{kg} \cdot \mathrm{L} } \right) \\
>     &= \left(1.1{\color{#CC5F14}{25}}{\color{gray}{51}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00085}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.062_{\mathrm{corr}}}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> where $\dot{W}_ {\mathrm{pump}}$ is the power to the pump's shaft, $\dot{V}_ {w}$ is the volume flow rate, $\eta_{p}$ is the efficiency of the pump, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). $\rho\thinspace g\thinspace\dot{V}\thinspace h$ is the power given to the fluid. For a turbine the shaft gets $\eta$ times that.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Moody friction factor: ±15 % (White, 2016, Sec. 6.6).</small>
<!-- kj:end -->

The Reynolds number is about 100 000, well into the turbulent range, and the friction factor of 0.022 is typical of steel pipe. Friction takes 8.1 m of head, nearly all of it along the pipe: the fittings' 3.5 velocity heads come to only 0.7 m. So the pump has to supply 20 m, 12 m for the lift and the rest for friction, and it takes 1.1 kW. The second ±, in orange, is the 15 percent of the Moody chart carried through. It's 1.1 m of the head loss but only about 5 percent of the pump's head, because the lift is known exactly.

## Where to go from here

- kiloJoule's pipe objects, which solve a line with its fittings and its pump, pipes in parallel and whole networks: [Pipe systems](../../../../docs/pipes.md).
- Liquids whose viscosity isn't one number, with kiloJoule's tools for them: [Liquids that aren't Newtonian](../../../../docs/rheology.md).
- The machine that supplies the head, and the meters that measure the flow: [Pumps, turbines and flow meters](pumps-meters.md).
- The heat transfer of the same flows, which needs the same Reynolds number and friction factor: [Internal forced convection](../../heat_transfer/theory/internal-convection.md).
- A liquid that doesn't fill its pipe, or flows in a channel: [Open-channel flow](open-channel.md).
- A gas fast enough for its density to change along the pipe: [Compressible flow](compressible.md).
- When the flow rate is the unknown, kiloJoule's [solver](../../../../docs/solver.md) finds it from the same formulas.
