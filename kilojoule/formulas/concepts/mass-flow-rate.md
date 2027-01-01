---
title: Mass flow rate and mean velocity
summary: The mass flow rate is the mass of fluid that passes a cross section each second, and the volume flow rate is the volume. The mean velocity is the volume flow rate divided by the area of the section.
group: Fluid flow
symbol: mdot
terms: [mass flow rate, volume flow rate, volumetric flow rate, mean velocity, average velocity, mass flux, mass velocity]
builds_on: [conservation-of-mass]
---

# Mass flow rate and mean velocity

## Three measures of a flow

How much fluid passes a cross section of a pipe or a duct can be said in three ways, and each follows from another.

| Quantity | Symbol | Units | Relation |
|---|---|---|---|
| Volume flow rate | $\dot{V}$ | m³/s | $V A$ |
| Mass flow rate | $\dot{m}$ | kg/s | $\rho \dot{V} = \rho V A$ |
| Mean velocity | $V$ | m/s | $\dot{V}/A = \dot{m}/\rho A$ |

Here $A$ is the area of the cross section and $\rho$ the fluid's density. The mass flow rate for each unit of area, $\dot{m}/A = \rho V$, is the mass flux, also called the mass velocity, in kg/s·m². Formulas for boiling, condensation and compact heat exchangers are written with it.

## Mean velocity

The velocity isn't the same across a section. It is zero at the wall, by the [no-slip condition](no-slip-condition.md), and greatest near the middle. The mean velocity is the one uniform velocity that would carry the same flow:

$$
V = \frac{1}{A} \int_A u \thinspace dA = \frac{\dot{V}}{A}
$$

It is the velocity that the [Reynolds number](reynolds-number.md) of a pipe, the [friction factor](friction-factor.md) and every loss formula are built on, written $V$ or $u_m$. The velocity on the axis is higher: twice the mean in [laminar](laminar-and-turbulent-flow.md) flow in a round tube, and about 1.2 times the mean in turbulent flow.

![The velocity profile of laminar flow in a pipe, a parabola that is fastest at the center, beside the uniform profile at the mean velocity V, half the speed at the center, which carries the same flow rate](figures/mean_velocity.svg)

## Why the mass flow rate is the one to carry

Mass is conserved, so in a steady flow the mass flow rate is the same at every section of a duct, whatever happens to the area, the density or the velocity along the way ([conservation of mass](conservation-of-mass.md)). The volume flow rate stays the same only while the density does, which is true of a liquid and not of a gas that is heated or compressed. That makes $\dot{m}$ the natural measure of a flow in an energy balance, where the heat a stream takes up is $\dot{m} c_p \Delta T$. A pipe's Reynolds number can be written with it directly too: [Reynolds number from the mass flow rate](../fluids/mass_flow_reynolds_number.toml).
