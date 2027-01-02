---
title: Grashof and Rayleigh numbers
summary: The groups that say how strongly buoyancy drives a flow in free convection. The Grashof number compares buoyancy with viscous forces, and the Rayleigh number, its product with the Prandtl number, is what free-convection correlations are written in.
group: Dimensionless groups
symbol: Ra
terms: [Rayleigh number, Grashof number]
formulas: [heat_transfer.rayleigh_number, heat_transfer.grashof_number]
builds_on: [forced-and-free-convection, buoyancy, thermal-diffusivity, dimensionless-groups]
---

# Grashof and Rayleigh numbers

## What they compare

In [free convection](forced-and-free-convection.md) no fan or pump sets the speed, so there is no velocity to build a [Reynolds number](reynolds-number.md) on. What drives the flow is [buoyancy](buoyancy.md): fluid warmed by a surface at $T_s$ is lighter than the fluid at $T_\infty$ around it. The Grashof number, $\mathrm{Gr}_ L = g \beta (T_s - T_\infty) L^3/\nu^2$, compares that buoyancy with the viscous forces that resist the motion. The Rayleigh number is the Grashof number times the [Prandtl number](prandtl-number.md):

$$
\mathrm{Ra}_L = \mathrm{Gr}_L \mathrm{Pr} = \frac{g \beta (T_s - T_\infty) L^3}{\nu \alpha}
$$

$g$ is the acceleration of gravity, $L$ a [characteristic length](characteristic-length.md), $\nu$ the kinematic viscosity and $\alpha$ the [thermal diffusivity](thermal-diffusivity.md). A surface colder than the fluid drives the flow downward instead, and the groups use the size of the temperature difference.

## The expansion coefficient

$\beta$ is the volumetric thermal expansion coefficient: the fraction by which the fluid's density falls for each degree its temperature rises, in 1/K. It is what turns a temperature difference into a difference of density. For an ideal gas $\beta = 1/T$, with $T$ the absolute temperature, taken at the [film temperature](film-temperature.md). For a liquid it is a property to look up.

## How they're used

The Rayleigh number does for free convection what the Reynolds number does for forced convection. A correlation gives the [Nusselt number](nusselt-number.md) as a function of it and the Prandtl number, and its size says what kind of flow to expect:

| Where | What happens |
|---|---|
| Vertical plate, $\mathrm{Ra}_ x$ near $10^9$ | the boundary layer turns [turbulent](laminar-and-turbulent-flow.md) |
| Horizontal layer heated from below, $\mathrm{Ra}_ L$ below 1708 | the fluid doesn't move, and heat crosses by conduction alone |

The Grashof number appears by itself in the test for mixed convection, $\mathrm{Gr}_ L/\mathrm{Re}_ L^2$.

## Which length, which temperatures

The length is cubed, so the choice matters a great deal, and each formula states it: the height of a vertical plate, the diameter of a cylinder or sphere, the surface's area over its perimeter for a horizontal plate, the gap between the hot and cold walls of an enclosure. In an enclosure the temperature difference is the one between those two walls. For a surface with a uniform heat flux, whose temperature isn't known at the start, some formulas use a modified Rayleigh number built on the flux.

A difference of composition can make the density differ as well, as where water evaporates into air. The Grashof number is then built on the [density difference itself](../mass_transfer/mass_grashof_number.toml).
