---
title: Film and dropwise condensation
summary: The two ways a vapor condenses on a cold surface. In film condensation the liquid covers the surface in a film that heat must conduct across. In dropwise condensation it forms drops that run off and leave the surface bare, and the heat transfer is about ten times higher.
group: Phase change
terms: [film condensation, dropwise condensation, condensate film]
applies_to: [phase=film condensation, phase=dropwise condensation]
formulas: [heat_transfer.nusselt_film_condensation, heat_transfer.dropwise_condensation]
builds_on: [latent-heat, saturation-and-quality, convection-coefficient, thermal-resistance]
---

# Film and dropwise condensation

## A vapor on a cold surface

A vapor condenses on a surface that is colder than its [saturation temperature](saturation-and-quality.md) $T_\mathrm{sat}$. Each kilogram that condenses gives its [latent heat](latent-heat.md) to the surface. What the liquid, the condensate, does next decides the rate: it either wets the surface and spreads into a film, or it doesn't and beads into drops.

## Film condensation

A liquid that wets the surface covers it with a film that gravity drains. The outer face of the film, where the vapor condenses, is at $T_\mathrm{sat}$, and the wall is at $T_s$. The heat released has to conduct through the liquid between them, so the film is the [thermal resistance](thermal-resistance.md), and the local [convection coefficient](convection-coefficient.md) is about $k_l/\delta$ for a film of thickness $\delta$.

![Film condensation on a vertical plate: the film of condensate thickens as it runs down](../heat_transfer/figures/film_condensation.svg)

The film gains liquid all the way down, so it thickens, as $x^{1/4}$ from the top, and the coefficient falls. A colder wall condenses more and makes a thicker film, so the coefficient also falls as $T_\mathrm{sat} - T_s$ grows. [Nusselt's analysis](../heat_transfer/nusselt_film_condensation.toml) gives both for a smooth laminar film. Far enough down a tall surface the film ripples and then turns turbulent, which raise the coefficient. A [film Reynolds number](../heat_transfer/film_condensation_reynolds_number.toml), built on the flow of condensate for each metre of the surface's width, says where: ripples from about 30, turbulence from about 1800.

## Dropwise condensation

On a surface the liquid doesn't wet, the condensate forms drops. They grow, merge and roll off, sweeping the surface clear for new ones. Much of the surface has almost no liquid on it, and the coefficient is about ten times that of a film ([Dropwise condensation](../heat_transfer/dropwise_condensation.toml)).

It's hard to keep. Coatings that stop wetting wear off and surfaces oxidize, so condensers are designed for film condensation.

![A cold vertical wall with vapor beside it, twice: in film condensation a film of liquid covers the wall and thickens downward, and the temperature rises across it from T_s at the wall to T_sat at its face; in dropwise condensation separate drops of several sizes sit on the wall with bare wall between them, and a large one runs down](figures/condensation_modes.svg)

## What to watch for

A gas that doesn't condense, such as air that has leaked into a steam condenser, collects at the surface, and the vapor has to diffuse through it. Even a little cuts the rate greatly. The formulas here are for a pure vapor.

Take the liquid's properties at the [film temperature](film-temperature.md), here $(T_\mathrm{sat} + T_s)/2$, and $h_{fg}$ and the vapor's density at $T_\mathrm{sat}$.
