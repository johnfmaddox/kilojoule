---
title: Nusselt number
summary: The convection coefficient without its dimensions, h L/k. It's what a convection correlation gives, and it says how much better moving fluid carries heat than the same fluid at rest.
group: Dimensionless groups
symbol: Nu
terms: [Nusselt number]
formulas: [heat_transfer.nusselt_number]
builds_on: [convection-coefficient, dimensionless-groups]
---

# Nusselt number

## What it is

The [convection coefficient](convection-coefficient.md) $h$ depends on the fluid, the speed, the size and the shape. Made dimensionless with a length $L$ and the fluid's conductivity $k$, it becomes the Nusselt number:

$$
\mathrm{Nu}_L = \frac{h L}{k}
$$

Think of a layer of still fluid of thickness $L$. Conduction alone would carry a flux $k \Delta T / L$ across it, and convection carries $h \Delta T$. The Nusselt number is the second over the first: how many times better the moving fluid does than the fluid at rest. A value of 1 means the motion adds nothing.

## Why correlations give it

For one shape, the Nusselt number depends only on a few other dimensionless numbers, whatever the fluid, size and speed. In forced convection those are the [Reynolds number](reynolds-number.md) and the [Prandtl number](prandtl-number.md), and in free convection the [Rayleigh number](rayleigh-number.md) and the Prandtl number. One curve then stands for every experiment, and that curve is the correlation.

To use one, work out the groups it asks for, get the Nusselt number, and turn it back into a coefficient: $h = \mathrm{Nu}_ L k / L$, with the same $L$ the correlation was built on and the fluid's $k$.

## Local and average

$h$ changes along a surface, so the Nusselt number does too. $\mathrm{Nu}_ x$ is the local value at a distance $x$, for the heat flux there. $\overline{\mathrm{Nu}}_ L$, with a bar, is the average over the whole surface, for the total heat rate. Take care which one a correlation gives.

## Not the Biot number

The [Biot number](biot-number.md) is written the same way, $h L/k$, but its $k$ is the conductivity of the solid, and it answers a different question: whether the solid's inside is at one temperature.
