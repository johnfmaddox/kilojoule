---
title: Schmidt number
summary: A property of a mixture, the ratio of how fast momentum diffuses to how fast a species does. It sets the thickness of the concentration boundary layer against the velocity one, as the Prandtl number does for the thermal layer.
group: Dimensionless groups
symbol: Sc
terms: [Schmidt number]
formulas: [mass_transfer.schmidt_number]
builds_on: [viscosity, ficks-law, prandtl-number, dimensionless-groups]
---

# Schmidt number

## What it compares

[Viscosity](viscosity.md) spreads momentum through a fluid, and [diffusion](ficks-law.md) spreads a species through it. Each has a diffusivity, in m²/s: the kinematic viscosity $\nu$ for momentum, and the diffusion coefficient $D_{AB}$ for species A in the fluid B. The Schmidt number is their ratio:

$$
\mathrm{Sc} = \frac{\nu}{D_{AB}} = \frac{\mu}{\rho D_{AB}}
$$

It is the mass transfer counterpart of the [Prandtl number](prandtl-number.md), $\nu/\alpha$. Like the Prandtl number it says nothing about the flow. It belongs to a pair: the fluid, and the species diffusing in it.

## Typical values

| Species, in air at 25 °C and 1 atm | Sc |
|---|---|
| Hydrogen | 0.20 |
| Water vapor | 0.62 |
| Methane | 0.72 |
| Carbon dioxide | 0.94 |

In a gas it is near 1, as the Prandtl number is, because the same molecular motion carries momentum, heat and species. In a liquid, molecules diffuse far more slowly than momentum does, and the Schmidt number is of the order of 1000.

## What it tells you

Over a surface that gives off a species there are two [boundary layers](boundary-layer.md): one where the velocity changes, of thickness $\delta$, and one where the concentration changes, of thickness $\delta_c$. The Schmidt number sets one against the other. For laminar flow, roughly,

$$
\frac{\delta}{\delta_c} \approx \mathrm{Sc}^{1/3}
$$

In a gas the two layers are about equally thick. In a liquid the concentration layer is about a tenth as thick as the velocity layer. Mass transfer correlations have the Schmidt number wherever heat transfer ones have the Prandtl number, usually to the power 1/3, and what they give is a [Sherwood number](sherwood-number.md).
