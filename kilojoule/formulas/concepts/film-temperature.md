---
title: Film temperature
summary: The average of the surface temperature and the fluid's, at which most convection correlations ask for the fluid's properties.
group: Convection
symbol: T_f
terms: [film temperature]
formulas: [heat_transfer.film_temperature]
builds_on: [boundary-layer]
---

# Film temperature

## Why it's needed

A fluid's viscosity, conductivity and density change with temperature, and across a [boundary layer](boundary-layer.md) the temperature runs from the surface's to the free stream's. A correlation takes one value of each property, so it has to say at which temperature to look them up.

Most take the film temperature, halfway between the two:

$$
T_f = \frac{T_s + T_\infty}{2}
$$

## What else a correlation may ask for

The film temperature is a convention, and it isn't the only one. Read each formula's note:

- some external-flow correlations take the properties at the free-stream temperature $T_\infty$ and correct for the surface with a ratio of viscosities or Prandtl numbers;
- for flow in a tube, properties are taken at the mean temperature of the fluid, averaged between inlet and outlet;
- in free convection the expansion coefficient of a gas is $1/T_f$ with $T_f$ in kelvins.

When the surface temperature is what's being solved for, the film temperature isn't known at the start. Guess it, solve, and repeat with the new value: one or two rounds are usually enough, because properties change slowly with temperature.
