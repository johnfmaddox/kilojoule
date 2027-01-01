---
title: Thermal diffusivity
summary: A material's thermal conductivity divided by the heat it stores for each degree and unit of volume, in m²/s. It sets how fast a change of temperature spreads through the material.
group: Conduction
symbol: alpha
terms: [thermal diffusivity]
builds_on: [fouriers-law, specific-heats]
---

# Thermal diffusivity

## What it is

When a solid's temperature is changing, two of its abilities compete. It conducts heat, in proportion to its [thermal conductivity](fouriers-law.md) $k$. And it stores heat as it warms, in proportion to its density $\rho$ times its [specific heat](specific-heats.md) $c_p$, the energy that a unit of volume takes up for each degree. The thermal diffusivity is the first over the second:

$$
\alpha = \frac{k}{\rho c_p}
$$

Its units are m²/s. A material with a large $\alpha$ passes heat on faster than it soaks it up, and a change at its surface is soon felt deep inside. With constant properties and no heat generated in the material, it's the only property left in the equation for conduction when temperatures change with time: $\partial T/\partial t = \alpha \partial^2 T/\partial x^2$ in one direction.

## How far, how fast

In a time $t$ a change of temperature reaches a distance of the order of $\sqrt{\alpha t}$. Turned around, a body of size $L$ takes a time of the order of $L^2/\alpha$ to respond. Twice as thick takes four times as long. The [Fourier number](fourier-number.md) $\alpha t/L^2$ is that comparison, made dimensionless.

| Material, near room temperature | $\alpha$, m²/s |
|---|---|
| Copper | $117 \times 10^{-6}$ |
| Aluminum | $97 \times 10^{-6}$ |
| Air at 1 atm | $22 \times 10^{-6}$ |
| Carbon steel | $15 \times 10^{-6}$ to $18 \times 10^{-6}$ |
| Stainless steel | $4 \times 10^{-6}$ |
| Glass, brick, concrete | $0.5 \times 10^{-6}$ to $0.7 \times 10^{-6}$ |
| Water | $0.14 \times 10^{-6}$ |
| Wood, plastics | about $0.1 \times 10^{-6}$ |

## Not the conductivity

A low conductivity doesn't mean a low diffusivity. Air conducts poorly, but it stores so little heat in a given volume that its diffusivity is larger than steel's. Water conducts better than wood and responds about as slowly, because it stores so much.

In a steady state nothing is being stored, and $\alpha$ drops out: only $k$ matters. It comes back wherever [temperatures change with time](../heat_transfer/theory/transient-conduction.md), and in two ratios of diffusivities: the [Prandtl number](prandtl-number.md), $\nu/\alpha$ with $\nu$ the kinematic viscosity, and the [Lewis number](lewis-number.md), $\alpha/D_{AB}$ with $D_{AB}$ the diffusion coefficient of one substance in another.
