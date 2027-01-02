---
title: Fourier's law and thermal conductivity
summary: Heat conducts from hot to cold at a rate proportional to the temperature gradient. The constant of proportionality is the material's thermal conductivity, in W/m·K.
group: Conduction
symbol: k
terms: ["Fourier's law", thermal conductivity]
formulas: [heat_transfer.fourier_law]
builds_on: [heat-rate-and-heat-flux, modes-of-heat-transfer]
---

# Fourier's law and thermal conductivity

## The law

Conduction is heat transfer through a material without the material moving. Where one part is hotter than the part next to it, its atoms, molecules or free electrons pass energy on. Fourier's law says how fast. The [heat flux](heat-rate-and-heat-flux.md) in a direction $x$ is proportional to how steeply the temperature changes along $x$:

$$
q''_x = -k \frac{dT}{dx}
$$

$q''_ x$ is in W/m², and $dT/dx$, the temperature gradient, in K/m. The minus sign makes the flux positive in the direction in which the temperature falls: heat flows down the gradient, from hot to cold. The heat rate through an area $A$ normal to $x$ is $q_x = q''_ x A$.

The law isn't derived from anything more basic. It's what measurements show, and it defines the constant $k$. Applied to a wall, it gives a heat rate proportional to the temperature difference across the wall, which is the idea of a [thermal resistance](thermal-resistance.md) and the start of [Steady conduction](../heat_transfer/theory/steady-conduction.md).

## Thermal conductivity

The thermal conductivity $k$, in W/m·K, is a property of the material. Near room temperature it spans more than four orders of magnitude:

| Material | $k$, W/m·K |
|---|---|
| Copper | 400 |
| Aluminum | 240 |
| Carbon steel | 50 to 60 |
| Stainless steel | 15 |
| Glass, brick, concrete | 0.7 to 1.4 |
| Water | 0.6 |
| Wood, plastics | 0.1 to 0.5 |
| Fiber and foam insulation | 0.02 to 0.05 |
| Air | 0.026 |

Metals conduct well because their free electrons carry heat as they carry charge, so a good electrical conductor is a good conductor of heat. A gas conducts poorly because its molecules are far apart. Insulation works by holding a gas still in fibers or cells, and its conductivity is close to the gas's.

$k$ changes with temperature. A formula takes one value, so look it up at the mean temperature of the material.

## What it's confused with

$k$ says how much heat flows for a given gradient. How fast a change of temperature spreads through a material is another property, the [thermal diffusivity](thermal-diffusivity.md), which also counts the heat the material stores on the way.

$k$ also isn't the [convection coefficient](convection-coefficient.md) $h$. Both relate a heat flux to a temperature difference, but $k$ belongs to a material and $h$ to a flow over a surface.
