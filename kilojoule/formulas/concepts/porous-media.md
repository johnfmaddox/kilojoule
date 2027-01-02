---
title: Porous media
summary: A solid full of connected pores that a fluid can flow through, such as a packed bed of particles, sand, a filter or a wick. Its porosity says how much of it is open, and its permeability how easily a fluid passes, by Darcy's law.
group: Fluid flow
terms: [porous medium, porous media, porous solid, porosity, permeability, "Darcy's law", superficial velocity, packed bed, void fraction of the bed, "bed's void fraction", fluidization, fluidized bed]
applies_to: [flow=porous medium]
formulas: [fluids.darcy_law, fluids.kozeny_carman, fluids.ergun]
builds_on: [viscosity, reynolds-number, hydraulic-diameter]
---

# Porous media

## A solid full of passages

A porous medium is a solid with connected pores that a fluid can pass through: soil, a filter, the wick of a heat pipe, a stack of wire screens, or a packed bed, which is a vessel filled with particles. The fluid winds through more passages than anyone could follow, so the medium is described by averages.

![Flow up through a packed bed of particles of diameter d_p and void fraction epsilon, with the pressure drop over its depth L](../fluids/figures/packed_bed_flow.svg)

The porosity, $\varepsilon$ or $\phi$, is the share of the volume that's open. For a bed it's also called the bed's void fraction, and randomly packed spheres have 0.36 to 0.42. The superficial velocity $V$ is the volume flow rate over the whole cross-section, as if the solid weren't there. The fluid in the pores moves faster, at $V/\varepsilon$ on average.

## Darcy's law and permeability

In slow flow the pressure drop is all [viscous](viscosity.md), and it's in proportion to the velocity. That's Darcy's law, for a pressure drop $\Delta p$ over a thickness $L$:

$$
V = \frac{K}{\mu} \frac{\Delta p}{L}
$$

The permeability $K$, in m², belongs to the medium and not to the fluid. It goes as the square of the pore size and rises steeply with the porosity: for a bed of particles of diameter $d_p$, the [Kozeny–Carman](../fluids/kozeny_carman.toml) estimate is $K = \varepsilon^3 d_p^2 / (180 (1 - \varepsilon)^2)$, about $4 \times 10^{-9}$ m² for 2 mm spheres at a porosity of 0.4. Darcy's law holds while the [Reynolds number](reynolds-number.md) built on the particle or pore size is below about 1.

## Faster flow

Above that, the fluid's inertia adds a loss that goes as $\rho V^2$, as the fluid speeds up and turns at every grain. The [Ergun equation](../fluids/ergun.toml) adds the two:

$$
\frac{\Delta p}{L} = 150 \frac{\mu V (1 - \varepsilon)^2}{\varepsilon^3 d_p^2} + 1.75 \frac{\rho V^2 (1 - \varepsilon)}{\varepsilon^3 d_p}
$$

The terms are equal at a particle Reynolds number $\rho V d_p/\mu$ of about $86 (1 - \varepsilon)$. Both are very sensitive to the porosity, so a small error in $\varepsilon$ is a large one in $\Delta p$.

## Fluidization

When the flow is upward through loose particles, the pressure drop can't exceed the weight of the particles, less their buoyancy, on each unit of the bed's area. At the [minimum fluidization velocity](../fluids/minimum_fluidization_velocity.toml) it just equals it. The particles lift and move apart, and the bed flows like a liquid: it's a fluidized bed. Faster flow expands the bed, and the pressure drop stays about the same.
