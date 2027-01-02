---
title: Basic relations and dimensionless groups
summary: The relations a flow problem starts from. Bernoulli's equation trades pressure against speed and height, a momentum balance gives the force of a jet, Newton's law of viscosity gives the shear in a thin layer, and the dimensionless groups say which effects matter.
builds_on: [bernoulli-equation, viscosity, reynolds-number, dimensionless-groups, conservation-of-mass, mass-flow-rate]
---

# Basic relations and dimensionless groups

## Three balances

The formulas of fluid mechanics rest on three balances over a region of the flow, called a [control volume](../../concepts/system-and-control-volume.md). Mass is conserved: in a steady flow, what flows in flows out ([conservation of mass](../../concepts/conservation-of-mass.md)). Momentum follows Newton's second law: in a steady flow, the net force on the fluid is the rate at which momentum leaves the region less the rate at which it enters. Energy is conserved, and friction turns part of a flow's mechanical energy into heat. The formulas on this page are those balances in their simplest forms, and the later topics add what these leave out.

## Bernoulli's equation

Follow the fluid along a [streamline](../../concepts/streamlines-and-stream-function.md), the line its velocity points along, in a steady flow of constant density. Where friction can be neglected, [Bernoulli's equation](../../concepts/bernoulli-equation.md) says that the sum

$$
p + \frac{1}{2} \rho V^2 + \rho g z
$$

keeps one value along the line. Here $p$ is the pressure, $V$ the speed, $z$ the height and $\rho$ the density. Where the flow speeds up or climbs, its pressure falls. It is the energy balance of a flow that loses nothing to friction, so it suits short, smooth stretches: a nozzle, a contraction, the flow around a body outside its [boundary layer](../../concepts/boundary-layer.md).

![Two points on a streamline, each with its pressure, speed and height](../figures/streamline.svg)

## The force of a jet

A fluid that changes speed or direction is being pushed, and it pushes back. The momentum balance gives the force without any detail of the flow inside the region: it is the [mass flow rate](../../concepts/mass-flow-rate.md) $\dot{m} = \rho A V$ times the change in velocity. A jet of area $A$ and speed $V$ that a plate turns through 90 degrees loses all of its momentum along its first direction, so it pushes on the plate with the force $\rho A V^2$. A bucket that turns it right around doubles that.

## Shear in a thin layer

[Viscosity](../../concepts/viscosity.md) makes a fluid resist being sheared. In a thin layer between a fixed surface and one that slides over it, the velocity rises in a straight line from zero to the sliding surface's speed, and the shear stress is the viscosity times that gradient, $\tau = \mu V/h$. This is Couette flow, the model of a lubricated bearing. A liquid film that runs down a wall is as simple: its weight is balanced by the shear at the wall. Both are [laminar](../../concepts/laminar-and-turbulent-flow.md) flows that can be solved exactly.

## Dimensionless groups

Which of these effects matter in a given flow? A [dimensionless group](../../concepts/dimensionless-groups.md) answers by comparing two of them. The [Reynolds number](../../concepts/reynolds-number.md),

$$
\mathrm{Re}_L = \frac{V L}{\nu}
$$

compares inertia with viscous forces, and says whether a flow is laminar or turbulent. The Froude number compares inertia with gravity, the Weber number inertia with [surface tension](../../concepts/surface-tension.md). A group near one means that both effects count. A very large or very small one means that one of the two dominates. Two flows of the same shape with the same groups behave alike, which is what lets a model stand in for the real thing.

## Choosing a formula

| The question | Formula |
|---|---|
| Pressure, speed and height at two points of a flow without friction | [Bernoulli's equation](../bernoulli.toml) |
| Speed of a jet from an opening in a tank | [Torricelli's law](../torricelli.toml) |
| Force of a jet on a plate or vane that turns it | [Force of a jet on a fixed vane](../jet_force_on_vane.toml) |
| Pressure on a body, or shear stress on a wall, without dimensions | [Pressure coefficient](../pressure_coefficient.toml), [friction coefficient](../skin_friction_coefficient.toml) |
| Shear stress in a thin film under a sliding surface: a bearing, a viscometer | [Shear stress in Couette flow](../couette_shear_stress.toml) |
| Thickness of a liquid film that runs down a wall | [Thickness of a laminar falling film](../falling_film_thickness.toml) |
| How many dimensionless groups does a problem have? | [Buckingham Pi theorem](../buckingham_pi_theorem.toml) |
| Is the flow laminar or turbulent? | [Reynolds number](../reynolds_number.toml) |
| Does the liquid's open surface matter: waves, open channels, ship models | [Froude number](../froude_number.toml) |
| Does surface tension matter: drops, sprays, coatings | [Weber](../weber_number.toml), [capillary](../capillary_number.toml) and [Ohnesorge](../ohnesorge_number.toml) numbers |
| How often does a body shed vortices? | [Strouhal number](../strouhal_number.toml) |
| Is a liquid close to cavitating, forming vapor bubbles where its pressure is low? | [Cavitation number](../cavitation_number.toml) |
| Is a gas too thin to be treated as a continuous fluid? | [Knudsen number](../knudsen_number.toml) |
| A particle that settles, or a bed of them about to lift | [Archimedes number](../archimedes_number.toml) |

Bernoulli's equation holds only for steady flow of constant density without friction, between two points of one streamline. Across a pump, along a long pipe or through a wake it doesn't, and the [energy balance of a pipe system](../mechanical_energy_balance.toml) takes its place. Use gauge pressures at both points or absolute at both. For a dimensionless group, check which length and which velocity the formula that uses it means.

## Example: a nozzle on a fire hose

A fire hose 65 mm in diameter ends in a nozzle that narrows to 25 mm. Water at 20 °C leaves the nozzle at 30 m/s into the air. What gauge pressure does the hose need just ahead of the nozzle, is the flow in the hose laminar or turbulent, and how hard does the jet push on a wall that it strikes squarely?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
D_hose = Quantity(65, "mm")
D_jet = Quantity(25, "mm")
V_jet = Quantity(30.0, "m/s")
T_w = Quantity(20, "degC")
p_atm = Quantity(1, "atm")
p_jet = Quantity(0, "kPa")
theta_wall = Quantity(90, "deg")
```

The same volume of water passes the hose and the nozzle each second, which gives the speed in the hose. Bernoulli's equation then gives the pressure that speeds the water up. It holds between two points in either order, so the jet is taken as its point 1, where everything is known, and the hose as its point 2. The pressures are gauge pressures, so the jet's is zero.

```python
%%kilojoule
rho_w = water.rho(T=T_w, p=p_atm)
nu_w = water.nu(T=T_w, p=p_atm)
V_hose = (V_jet*(D_jet/D_hose)**2).to("m/s")
p_hose = kj.formulas.bernoulli(p_1=p_jet, rho=rho_w, V_1=V_jet, V_2=V_hose).to("kPa")
Re_D = kj.formulas.reynolds_number(V=V_hose, D=D_hose, nu=nu_w)
A_jet = (pi*D_jet**2/4).to("cm^2")
F_wall = kj.formulas.jet_force_on_vane(rho=rho_w, A=A_jet, V=V_jet, theta=theta_wall).to("N")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho_{w} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{w}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \nu_{w} &=  \underset{ \mathrm{water} }{ \nu }\left( T = T_{w}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ \nu }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(1.0{\color{gray}{03}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.010}}}\right)\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   V_{\mathrm{hose}} &=   V_{\mathrm{jet}}  \cdot  {\left(\frac{ D_{\mathrm{jet}} }{ D_{\mathrm{hose}} }\right)}^{2} \\
>     &=  30.0\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  {\left(\frac{ 25\ \mathrm{mm} }{ 65\ \mathrm{mm} }\right)}^{2} \\
>     &= \left(4.43{\color{gray}{79}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0084}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Bernoulli's equation:
>
> $$
> \begin{aligned}
>   p_{\mathrm{hose}} &=  p_{\mathrm{jet}} + \frac{  \rho_{w}  \cdot  \left(  {V_{\mathrm{jet}}}^{2} - {V_{\mathrm{hose}}}^{2}  \right)  }{ 2 } +   \rho_{w}  \cdot  g   \cdot  \left(  z_{1} - z_{2}  \right) \\
>     &= 0\ \mathrm{kPa} + \frac{  998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  \left(  {\left(30.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} - {\left(4.43{\color{gray}{79}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  \right)  }{ 2 } +   998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  \left(  0\ \mathrm{m} - 0\ \mathrm{m}  \right) \\
>     &= \left(43{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.7}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $p_{\mathrm{hose}}$ is the pressure at point 2, $p_{\mathrm{jet}}$ is the pressure at point 1, $\rho_{w}$ is the density of the fluid, $V_{\mathrm{jet}}$ is the speed at point 1, $V_{\mathrm{hose}}$ is the speed at point 2, $z_1 = 0\ \mathrm{m}$ (its default), $z_2 = 0\ \mathrm{m}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). $p + \rho\thinspace V^{2}/2 + \rho\thinspace g\thinspace z$ stays the same along a streamline: where the flow speeds up or climbs, its pressure falls. It leaves out friction, so it suits short, smooth stretches of flow (nozzles, contractions, the flow around a body outside its boundary layer), not long pipes.
>
> Reynolds number:
>
> $$
> \begin{aligned}
>   Re_{D} &=  \frac{  V_{\mathrm{hose}}  \cdot  D_{\mathrm{hose}}  }{ \nu_{w} } \\
>     &= \frac{  4.43{\color{gray}{79}}\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  65\ \mathrm{mm}  }{ 1.0{\color{gray}{03}}\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= \left(2.8{\color{gray}{75}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.029}}}\right)\times 10^{5}
> \end{aligned}
> $$
>
> where $V_{\mathrm{hose}}$ is the velocity, $D_{\mathrm{hose}}$ is the characteristic length (diameter), and $\nu_{w}$ is the kinematic viscosity. For a tube, $V$ is the mean velocity and $D$ the diameter (the hydraulic diameter for other ducts); across a cylinder or sphere, $V$ is the free-stream velocity.
>
> $$
> \begin{aligned}
>   A_{\mathrm{jet}} &=  \frac{  \pi  \cdot  {D_{\mathrm{jet}}}^{2}  }{ 4 } \\
>     &= \frac{   3.1416   \cdot  {\left(25\ \mathrm{mm} \right)}^{2}  }{ 4 } \cdot \left( \frac{ 1\ \mathrm{cm}^{2} }{ 100\ \mathrm{mm}^{2} } \right) \\
>     &= 4.9087\ \mathrm{cm}^{2}
> \end{aligned}
> $$
>
> Force of a jet on a fixed vane:
>
> $$
> \begin{aligned}
>   F_{\mathrm{wall}} &=     \rho_{w}  \cdot  A_{\mathrm{jet}}   \cdot  {V_{\mathrm{jet}}}^{2}   \cdot  \left(  1 - \mathrm{ cos }\left( \theta_{\mathrm{wall}} \right)  \right) \\
>     &= 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  4.9087\ \mathrm{cm}^{2}   \cdot  {\left(30.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}   \cdot  \left(  1 - \mathrm{ cos }\left( 90\ \mathrm{deg} \right)  \right) \cdot \left( \frac{ 1\ \mathrm{m} \cdot \mathrm{N} \cdot \mathrm{s}^{2} }{ 10000\ \mathrm{cm}^{2} \cdot \mathrm{kg} } \right) \\
>     &= \left(44{\color{gray}{1.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.7}}}\right)\ \mathrm{N}
> \end{aligned}
> $$
>
> where $F_{\mathrm{wall}}$ is the force on the vane, along the jet's first direction; $A_{\mathrm{jet}}$ is the cross-sectional area of the jet; $V_{\mathrm{jet}}$ is the speed of the jet; and $\theta_{\mathrm{wall}}$ is the angle the jet is turned through. The momentum equation for a control volume around the vane: the mass flow times the change in its velocity along the jet. A flat plate turns the jet 90 degrees; a bucket that reverses it doubles the force. Across the jet the force is $\rho\thinspace A\thinspace V^{2}\thinspace\sin(\theta)$.
<!-- kj:end -->

The hose needs about 440 kPa, more than four atmospheres, and nearly all of it goes into the jet's speed: the dynamic pressure of the water in the hose is only 10 kPa. The Reynolds number is far above the 2300 at which flow in a tube turns turbulent, so the flow in the hose is turbulent. The jet pushes on the wall with 441 N, the weight of about 45 kg. The ± on the pressure and the force comes from the jet's speed, which was given to a tenth of a meter per second.

## Where to go from here

- Finding a problem's dimensionless groups from its variables, with kiloJoule's tool for it: [Dimensional analysis](../../../../docs/dimensional.md).
- Pressure in a fluid that doesn't move, where Bernoulli's equation reduces to the hydrostatic one: [Fluid statics](statics.md).
- Friction, fittings and pumps added to Bernoulli's equation: [Flow in pipes and ducts](pipe-flow.md).
- The meters that Bernoulli's equation makes possible: [Pumps, turbines and flow meters](pumps-meters.md).
- The velocity at every point of a flow, and the equations these balances become there: [Flow fields](kinematics.md).
