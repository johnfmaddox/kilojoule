---
title: Peclet number
summary: The ratio of the heat a flow carries along with it to the heat conducted through the fluid. It is the product of the Reynolds and Prandtl numbers.
group: Dimensionless groups
symbol: Pe
terms: [Peclet number, Péclet number]
formulas: [heat_transfer.peclet_number]
builds_on: [reynolds-number, prandtl-number, thermal-diffusivity, dimensionless-groups]
---

# Peclet number

## What it compares

A moving fluid transports heat in two ways. It carries it along bodily, which is advection, and it conducts it, as a solid would. Across a length $L$ with a temperature difference $\Delta T$, a stream of velocity $V$, density $\rho$ and specific heat $c_p$ carries a flux of about $\rho c_p V \Delta T$, and conduction, with a conductivity $k$, gives about $k \Delta T/L$. The Peclet number is the first over the second:

$$
\mathrm{Pe}_L = \frac{V L}{\alpha} = \mathrm{Re}_L \mathrm{Pr}
$$

$\alpha = k/(\rho c_p)$ is the fluid's [thermal diffusivity](thermal-diffusivity.md). The group is the [Reynolds number](reynolds-number.md) with $\alpha$ in place of the kinematic viscosity $\nu$, which is why it equals the Reynolds number times the [Prandtl number](prandtl-number.md). Use the same length as in the Reynolds number it goes with.

## What it tells you

At a large Peclet number the flow carries heat downstream much faster than conduction can spread it. Changes of temperature are then confined to thin layers next to surfaces, and conduction along the direction of flow can be left out of an analysis. Most flows of engineering interest are of this kind.

At a Peclet number near 1 or below, which takes a very slow flow or a very small passage, conduction spreads heat in every direction, upstream too, and the fluid behaves much like a solid that happens to move.

## Where it appears

- **Liquid metals.** Their Prandtl number is so small that heat spreads far beyond the velocity [boundary layer](boundary-layer.md), and the Nusselt number depends on the Reynolds and Prandtl numbers only through their product. Their correlations are written in the Peclet number alone, such as [Skupinski's](../heat_transfer/skupinski.toml) for a tube and the [flat plate's](../heat_transfer/flat_plate_liquid_metal_local.toml).
- **Entry regions.** The [Graetz number](fully-developed-flow.md), which says how far along a tube the temperature profile has developed, is the Peclet number times $D/L$.
- **Other groups.** The [Stanton number](stanton-number.md) is the [Nusselt number](nusselt-number.md) over the Peclet number.

In mass transfer the same group is built with the diffusion coefficient in place of $\alpha$, and equals the Reynolds number times the [Schmidt number](schmidt-number.md).
