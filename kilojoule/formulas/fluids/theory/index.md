---
title: Fluid mechanics
summary: How liquids and gases behave at rest and in motion, from the pressure on a dam to the flow in a pipe, the drag on a car and the lift of a wing. Three conservation laws and a handful of dimensionless groups organize all of it.
builds_on: [viscosity, conservation-of-mass, bernoulli-equation, reynolds-number, dimensionless-groups, boundary-layer]
---

# Fluid mechanics

## What a fluid is

A solid pushed sideways deforms a little and then holds. A fluid doesn't hold: under a shear stress, however small, it keeps deforming for as long as the stress acts. Liquids and gases are both fluids. Two things follow. A fluid at rest carries no shear at all, only pressure, and that makes [fluid statics](statics.md) simple. A fluid in motion resists the sliding of its layers through its [viscosity](../../concepts/viscosity.md), and that resistance is the source of every friction loss and of most drag. A liquid keeps nearly the same density wherever it flows. A gas does too at low speed: only above about a third of the speed of sound does its density change enough to matter.

## Three conservation laws

Nearly every formula of the subject is one of three laws applied to a region of a flow, called a [control volume](../../concepts/system-and-control-volume.md). Mass is conserved, which ties the speed of a flow to the area it passes through ([conservation of mass](../../concepts/conservation-of-mass.md)). Momentum changes only by a force, which gives the force of a flow on a bend, a vane or a body. Energy is conserved, which along a [streamline](../../concepts/streamlines-and-stream-function.md) without friction is [Bernoulli's equation](../../concepts/bernoulli-equation.md), and with friction and pumps is the energy balance of a pipe system. The unknowns are the same each time: the velocity and the pressure, and for a fast gas the density and the temperature.

## Dimensionless groups say which flow it is

The laws are easy to state and, for most real flows, impossible to solve by hand. So the subject leans on measurements, and measurements are organized by [dimensionless groups](../../concepts/dimensionless-groups.md). The [Reynolds number](../../concepts/reynolds-number.md) compares inertia with viscous forces and says whether a flow is [laminar or turbulent](../../concepts/laminar-and-turbulent-flow.md). The [Mach number](../../concepts/mach-number.md) compares the flow's speed with the speed of sound and says whether the density changes. The [Froude number](../../concepts/froude-number.md) does the same with the speed of a wave on a liquid's open surface. [Friction factors](../../concepts/friction-factor.md), [drag coefficients](../../concepts/drag-and-lift.md) and loss coefficients are all measured once and reported against these groups, and a first step in any problem is to work the groups out.

## Ideal flow outside, friction at the wall

A fluid doesn't slip along a solid surface ([no-slip condition](../../concepts/no-slip-condition.md)). At a high Reynolds number, the region in which the fluid is slowed by the surface is a thin [boundary layer](../../concepts/boundary-layer.md). Outside it the flow behaves as if it had no viscosity, and Bernoulli's equation and [potential flow](potential-flow.md) describe it. Inside it are the friction on the surface and, where the layer breaks away from a blunt body, the cause of most of its drag. In a pipe the layers fill the whole cross section, and friction is felt everywhere. Knowing which of the two pictures applies, and where, is most of choosing a formula.

## The topics, and an order to read them

The ten topics are in an order that can be read straight through. The first two are the base for all the others.

| Topic | The question it answers | Read first |
|---|---|---|
| [Basic relations and dimensionless groups](basics.md) | How do pressure, speed and height trade off, and which effects matter? | |
| [Fluid statics](statics.md) | What does a fluid at rest do to walls, gates and floating bodies? | |
| [Flow fields](kinematics.md) | How is a flow described point by point? | Basic relations |
| [Potential flow](potential-flow.md) | What is the flow around a body when friction is left out? | Flow fields |
| [Flow in pipes and ducts](pipe-flow.md) | How much pressure does it take to drive a flow through a pipe system? | Basic relations |
| [Pumps, turbines and flow meters](pumps-meters.md) | Which pump fits a system, and how is a flow measured? | Flow in pipes |
| [External flow](external-flow.md) | What are the drag and the lift on a body? | Basic relations |
| [Open-channel flow](open-channel.md) | How does a liquid flow with its surface open to the air, as in a river or a canal? | Fluid statics, flow in pipes |
| [Compressible flow](compressible.md) | What changes when a gas moves near or above the speed of sound? | Basic relations |
| [Two-phase flow and porous media](two-phase-porous.md) | How do a liquid and a gas flow together, or a fluid through a bed of particles? | Flow in pipes |

For pipes, pumps and drag, go from the first two topics straight to flow in pipes. Flow fields and potential flow are the more mathematical branch: they describe a flow at every point, and explain lift.

## Example: which flow is it?

A car 4.5 m long travels at 30 m/s through still air at 20 °C. Before any formula for its drag is chosen, two groups say what kind of flow this is.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
air = kj.realfluid.Properties("air")
V_car = Quantity(30, "m/s")
L_car = Quantity(4.5, "m")
T_air = Quantity(20, "degC")
p_atm = Quantity(1, "atm")
```

```python
%%kilojoule
nu_air = air.nu(T=T_air, p=p_atm)
c_air = air.speed_of_sound(T=T_air, p=p_atm)
Re_L = kj.formulas.reynolds_number(V=V_car, D=L_car, nu=nu_air)
Ma = kj.formulas.mach_number(V=V_car, c=c_air)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \nu_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \nu }\left( T = T_{\mathrm{air}}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \nu }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(1.5{\color{gray}{11}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.076}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \mathrm{speed\ of\ sound} }\left( T = T_{\mathrm{air}}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ a }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(343{\color{gray}{.34}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.69}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Reynolds number:
>
> $$
> \begin{aligned}
>   Re_{L} &=  \frac{  V_{\mathrm{car}}  \cdot  L_{\mathrm{car}}  }{ \nu_{\mathrm{air}} } \\
>     &= \frac{  30\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  4.5\ \mathrm{m}  }{ 1.5{\color{gray}{11}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \\
>     &= \left(8{\color{gray}{.93}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.46}}}\right)\times 10^{6}
> \end{aligned}
> $$
>
> where $V_{\mathrm{car}}$ is the velocity, $L_{\mathrm{car}}$ is the characteristic length (diameter), and $\nu_{\mathrm{air}}$ is the kinematic viscosity. For a tube, $V$ is the mean velocity and $D$ the diameter (the hydraulic diameter for other ducts); across a cylinder or sphere, $V$ is the free-stream velocity.
>
> Mach number:
>
> $$
> \begin{aligned}
>   Ma &=  \frac{ V_{\mathrm{car}} }{ c_{\mathrm{air}} } \\
>     &= \frac{ 30\ \frac{\mathrm{m}}{\mathrm{s}} }{ 343{\color{gray}{.34}}\ \frac{\mathrm{m}}{\mathrm{s}} } \\
>     &= 0.087{\color{gray}{38}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00017}}}
> \end{aligned}
> $$
>
> where $c_{\mathrm{air}}$ is the speed of sound. Below about 0.3 a gas flows with density changes under 5% and can be treated as incompressible. Above 1 the flow is supersonic and shock waves appear.
<!-- kj:end -->

The Reynolds number is in the millions, so inertia dominates: viscosity acts only in a thin boundary layer on the car, turbulent over most of its length, and in the wake behind it. The Mach number is far below 0.3, so the air's density hardly changes. This is an external flow of constant density at a high Reynolds number, and the drag formulas of [External flow](external-flow.md) are the ones to use.

## What to know first

The subject needs Newton's laws, the idea of a balance over a region, and calculus: derivatives for the topics on flow fields, integrals for forces on surfaces. Compressible flow also needs the thermodynamics of an [ideal gas](../../concepts/ideal-gas.md), which [Thermodynamics](../../thermo/theory/index.md) covers.

## Where to go from here

- Heat carried by a flow depends on the same boundary layers: [Heat transfer](../../heat_transfer/theory/index.md) takes up convection from here.
- kiloJoule's tool for velocity fields, streamlines and the potential flow around a body: [Flow fields and potential flow](../../../../docs/flow.md).
- Its tool for nozzles, shocks and ducts: [Compressible flow](../../../../docs/compressible.md).
