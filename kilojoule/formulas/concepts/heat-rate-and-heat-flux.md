---
title: Heat rate and heat flux
summary: The heat rate is the energy that crosses a surface as heat in each unit of time, in watts. The heat flux is that rate for each unit of area, in W/m², so the two differ by the area the heat crosses.
group: Foundations
symbol: q
terms: [heat flux, heat rate, heat transfer rate, rate of heat transfer]
builds_on: [work-and-heat]
---

# Heat rate and heat flux

## One idea, four quantities

[Heat](work-and-heat.md) is energy on its way from something hotter to something colder. Heat transfer asks how fast it goes, and the answer is given as a total or for each unit of length, area or volume:

| Symbol | Name | Units | It's the heat |
|---|---|---|---|
| $Q$ | heat | J | transferred in a whole process |
| $q$ | heat rate | W | crossing a surface in each second |
| $q'$ | heat rate per unit length | W/m | from each metre of a pipe, a wire or a rod |
| $q''$ | heat flux | W/m² | crossing each square metre of a surface |

A fifth, $\dot{q}$ in W/m³, is the rate at which heat is [generated](heat-generation.md) in each unit of volume. Thermodynamics writes the heat rate as $\dot{Q}$ and heat transfer as $q$. They're the same thing.

## From one to another

The flux is a local quantity, which can differ from point to point of a surface. The rate is its total over the surface:

$$
q = \int_A q'' dA
$$

When the flux is uniform this is $q = q'' A$, and for a long cylinder $q = q' L$. The heat transferred in a time is the rate added up over that time.

Which one stays the same depends on the shape. In steady conduction through a plane wall, the rate and the flux are both the same at every depth. Through the wall of a pipe the rate is the same at every radius, but the flux falls on the way out, because the same heat crosses a larger and larger area. So a flux always comes with the surface it's for: the inside of a tube or its outside.

![A quarter of a pipe's wall, cut across the pipe's axis, with heat flowing outward through it: the arrows are close together where they cross the inner surface at r_1 and spread apart at the outer one at r_2, the same heat rate over a larger area](figures/pipe_wall_flux.svg)

## Direction and sign

Heat flows from the higher temperature to the lower one, and a flux has a direction: it's a vector, and $q''$ at a surface is its part normal to the surface. Each formula says which way it counts as positive. [Newton's law of cooling](convection-coefficient.md) gives a positive $q$ when the surface is hotter than the fluid, and [Fourier's law](fouriers-law.md) a positive flux in the direction in which the temperature falls. The energy balances of thermodynamics count heat into the system as positive.

## Where the values come from

An [energy balance](conservation-of-energy.md) says how much heat there must be. A rate equation, one for each of the [modes](modes-of-heat-transfer.md), gives the flux from the temperatures. Most problems need both.
