---
title: Mass transfer
summary: How one species of a mixture moves through it because its concentration differs from place to place, as water vapor leaves a wet surface or a gas seeps through a wall. The methods are those of heat transfer, with concentration in place of temperature.
builds_on: [fouriers-law, thermal-resistance, convection-coefficient, boundary-layer, nusselt-number, ideal-gas]
---

# Mass transfer

## What it is

Leave a glass of water out and it slowly empties. Nothing pushes the water out. The vapor at its surface is more concentrated than the vapor in the room, and that difference alone moves it. Mass transfer is the study of this: the movement of one species, one chemical component of a mixture, through the mixture because its [concentration](../../concepts/species-concentration.md) differs from place to place.

Drying and humidifying, evaporative cooling, a gas leaking through a seal, carbon soaking into hot steel and oxygen reaching a living cell are all mass transfer. The flow of a whole fluid along a pipe is not: that is fluid mechanics. Mass transfer is about one species moving relative to the rest.

## The same methods as heat transfer

A species moves down a difference of concentration as heat moves down a difference of temperature, and by the same two mechanisms.

| | Heat transfer | Mass transfer |
|---|---|---|
| Driven by | a temperature difference | a concentration difference |
| In a medium at rest | conduction: [Fourier's law](../../concepts/fouriers-law.md), conductivity $k$ | diffusion: [Fick's law](../../concepts/ficks-law.md), diffusion coefficient $D_{AB}$ |
| To a fluid flowing over a surface | convection: [convection coefficient](../../concepts/convection-coefficient.md) $h$ | convection: [mass transfer coefficient](../../concepts/mass-transfer-coefficient.md) $h_m$ |
| A correlation gives | the [Nusselt number](../../concepts/nusselt-number.md), from the Reynolds and Prandtl numbers | the [Sherwood number](../../concepts/sherwood-number.md), from the Reynolds and [Schmidt](../../concepts/schmidt-number.md) numbers |

So a reader who knows heat transfer knows most of this subject already. Resistances in series, boundary layers and correlations all carry over, and the [heat and mass transfer analogy](../../concepts/heat-and-mass-transfer-analogy.md) says exactly how. Only radiation has no counterpart.

## What is new

Three things have no counterpart in heat transfer, and they are where the care goes.

- There is one temperature, but there are several measures of how much of a species is present: its mass density, its molar concentration, its mass and mole fractions, and in a gas its partial pressure. A problem has to keep to one.
- Temperature is continuous across a surface between two phases, and concentration is not. The vapor just above a water surface is not at the concentration of the water. A law of equilibrium for the two phases gives one from the other.
- Mass transfer seldom comes alone. Evaporation takes latent heat, so it cools the surface it leaves, and the heat transfer and the mass transfer have to be solved together. The [Lewis number](../../concepts/lewis-number.md) links them.

## The two topics

Read them in order. Convection builds on diffusion here as convection heat transfer builds on conduction.

1. [Diffusion](diffusion.md) is a species crossing a solid wall or a fluid at rest: Fick's law, what sets the concentration at a surface, evaporation into a still gas, and diffusion with a chemical reaction.
2. [Convection mass transfer](convection.md) is a species passing between a surface and a fluid flowing over it: the mass transfer coefficient, the correlations for plates, tubes, spheres and packed beds, and the cooling of a wet surface by its own evaporation.

## What to know first

From [heat transfer](../../heat_transfer/theory/index.md): conduction through a wall as a thermal resistance, the convection coefficient and the boundary layer it comes from, and how a Nusselt number correlation is used. From [thermodynamics](../../thermo/theory/index.md): the ideal gas law, and the saturation pressure of a liquid at a temperature.

In kiloJoule, `kj.diffusion` gives the diffusion coefficients of pairs of gases, and `kj.realfluid` the saturated states of water and other fluids: see [Heat-transfer properties](../../../../docs/heat-transfer-properties.md). Air and water vapor as a working fluid, with its humidity, wet-bulb temperature and cooling towers, is the topic [Moist air](../../thermo/theory/moist-air.md) in thermodynamics, which draws on this subject.
