---
title: Sherwood number
summary: The mass transfer coefficient without its dimensions, h_m L/D_AB. It's what a convection mass transfer correlation gives, and the counterpart of the Nusselt number.
group: Dimensionless groups
symbol: Sh
terms: [Sherwood number]
formulas: [mass_transfer.sherwood_number]
builds_on: [mass-transfer-coefficient, nusselt-number, dimensionless-groups]
---

# Sherwood number

## What it is

The [mass transfer coefficient](mass-transfer-coefficient.md) $h_m$, made dimensionless with a length $L$ and the diffusion coefficient $D_{AB}$ of the species in the fluid, is the Sherwood number:

$$
\mathrm{Sh}_L = \frac{h_m L}{D_{AB}}
$$

Think of a layer of still fluid of thickness $L$. [Diffusion](ficks-law.md) alone would carry a flux $D_{AB} \Delta C_A/L$ across it, and convection carries $h_m \Delta C_A$. The Sherwood number is the second over the first: how many times better the moving fluid carries the species than the fluid at rest would. It is to mass transfer what the [Nusselt number](nusselt-number.md) is to heat transfer.

## Why correlations give it

For one shape in forced convection, the Sherwood number depends only on the [Reynolds number](reynolds-number.md) and the [Schmidt number](schmidt-number.md). By the [heat and mass transfer analogy](heat-and-mass-transfer-analogy.md) the function is the one that gives the Nusselt number from the Reynolds and Prandtl numbers, so a heat transfer correlation becomes a mass transfer one with the names changed:

| Surface | Heat transfer | Mass transfer |
|---|---|---|
| Flat plate, laminar, average | $\overline{\mathrm{Nu}}_ L = 0.664 \mathrm{Re}_ L^{1/2} \mathrm{Pr}^{1/3}$ | $\overline{\mathrm{Sh}}_ L = 0.664 \mathrm{Re}_ L^{1/2} \mathrm{Sc}^{1/3}$ |
| Tube, laminar, fully developed, uniform wall temperature or concentration | $\mathrm{Nu}_ D = 3.66$ | $\mathrm{Sh}_ D = 3.66$ |
| Sphere in a still fluid | $\mathrm{Nu}_ D = 2$ | $\mathrm{Sh}_ D = 2$ |

The library has these as the [flat plate](../mass_transfer/flat_plate_laminar_sherwood.toml), [tube](../mass_transfer/tube_flow_sherwood.toml) and [Ranz–Marshall](../mass_transfer/ranz_marshall_sherwood.toml) formulas. To use one, work out the groups it asks for, get the Sherwood number, and turn it back into a coefficient: $h_m = \mathrm{Sh}_ L D_{AB}/L$, with the length the correlation is built on.

## Local and average

As with the Nusselt number, $\mathrm{Sh}_ x$ is the local value at a distance $x$, for the flux there, and $\overline{\mathrm{Sh}}_ L$, with a bar, is the average over the surface, for the total rate.
