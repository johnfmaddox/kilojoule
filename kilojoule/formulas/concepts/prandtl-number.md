---
title: Prandtl number
summary: A fluid property, the ratio of how fast momentum diffuses to how fast heat does. It sets the thickness of the thermal boundary layer against the velocity one.
group: Dimensionless groups
symbol: Pr
terms: [Prandtl number]
formulas: [heat_transfer.prandtl_number]
builds_on: [viscosity, thermal-diffusivity, dimensionless-groups]
---

# Prandtl number

## What it compares

[Viscosity](viscosity.md) spreads momentum through a fluid, and conduction spreads heat. Each has a diffusivity, in m²/s: the kinematic viscosity $\nu$ for momentum and the [thermal diffusivity](thermal-diffusivity.md) $\alpha$ for heat. The Prandtl number is their ratio:

$$
\mathrm{Pr} = \frac{\nu}{\alpha} = \frac{\mu c_p}{k}
$$

Unlike the [Reynolds number](reynolds-number.md), it says nothing about the flow. It's a property of the fluid at its temperature, found in the same tables as the conductivity.

## Typical values

| Fluid | Pr |
|---|---|
| Liquid metals | 0.004 to 0.03 |
| Gases | about 0.7 |
| Water | 2 to 13 |
| Oils | 50 to 100 000 |

## What it tells you

Over a heated surface there are two [boundary layers](boundary-layer.md): one where the velocity changes, of thickness $\delta$, and one where the temperature changes, of thickness $\delta_t$. The Prandtl number sets one against the other. For laminar flow, roughly,

$$
\frac{\delta}{\delta_t} \approx \mathrm{Pr}^{1/3}
$$

In a gas the two are about equal. In an oil the thermal layer is far thinner than the velocity one, and in a liquid metal heat spreads far beyond it. This is why nearly every convection correlation has the Prandtl number in it, often to the power 1/3, and why a correlation fitted to air and water doesn't hold for a liquid metal.
