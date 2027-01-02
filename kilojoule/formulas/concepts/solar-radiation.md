---
title: Solar radiation
summary: The radiation the sun sends to the earth, about 1360 W/m² outside the atmosphere and at much shorter wavelengths than surfaces at ordinary temperatures emit. A surface absorbs it according to its solar absorptivity, which can be far from its emissivity.
group: Radiation
symbol: G_S
terms: [solar radiation, solar constant, solar irradiation, solar irradiance, solar absorptivity, beam radiation, beam irradiance, diffuse radiation, diffuse irradiance, zenith angle, sky temperature, solar collector]
applies_to: [radiation=solar]
formulas: [heat_transfer.solar_irradiation, heat_transfer.solar_zenith_angle, heat_transfer.tilted_surface_irradiance]
builds_on: [blackbody, emissivity-and-absorptivity]
---

# Solar radiation

## A source at 5800 K

The sun radiates nearly as a [blackbody](blackbody.md) at about 5800 K. Its spectrum peaks near 0.5 μm, and about 98 percent of its energy is at wavelengths shorter than 3 μm. Surfaces at ordinary temperatures emit almost nothing there: their radiation is at longer wavelengths. So sunlight and the radiation a surface gives off hardly overlap, and they can be handled as two separate bands.

## How much arrives

Outside the atmosphere, a surface that faces the sun at the earth's mean distance receives the solar constant $S_c$, about 1360 W/m². The formulas take 1368 W/m² unless given another value, and recent measurements give 1361 W/m². The flux itself varies by 3.3 percent either way through the year, as the earth's distance from the sun changes. A surface turned away from the rays receives less, in proportion to the cosine of the angle between its normal and the rays: the [extraterrestrial solar irradiation](../heat_transfer/solar_irradiation.toml).

The atmosphere absorbs and scatters part of it. On a clear day with the sun high, about 1000 W/m² reaches the ground. Most of that is beam radiation, straight from the sun, and the rest is diffuse radiation, scattered by the sky and arriving from all of it.

## Where the sun is

![The sun's zenith angle on a horizontal surface, and its angle of incidence on a tilted one](../heat_transfer/figures/sun_angles.svg)

The [zenith angle](../heat_transfer/solar_zenith_angle.toml) $\theta_z$ is the angle of the rays from the vertical, and the [angle of incidence](../heat_transfer/solar_incidence_angle.toml) $\theta$ is their angle from a surface's normal. The first follows from the latitude, the day of the year and the time of day, and the second from those and the way the surface faces. A [tilted surface](../heat_transfer/tilted_surface_irradiance.toml) receives the beam at its own angle, the part of the sky's diffuse radiation it can see, and what the ground reflects onto it.

## What a surface does with it

A surface absorbs the fraction $\alpha_S$ of the sunlight that reaches it, its solar absorptivity, and emits according to its [emissivity](emissivity-and-absorptivity.md) $\varepsilon$. Because the two bands are separate, the two numbers can be very different:

| Surface | $\alpha_S$ | $\varepsilon$ |
|---|---|---|
| White paint | 0.2 to 0.3 | 0.9 |
| Black paint | 0.95 to 0.98 | 0.9 |
| Polished aluminum | 0.1 to 0.2 | 0.03 |

White paint stays cool in the sun, and bare polished metal gets hot, because it can't radiate away the little it absorbs. While absorbing sunlight, a surface outdoors also exchanges long-wavelength radiation with the sky, which when it's clear acts as a blackbody well below the air temperature: the [effective sky temperature](../heat_transfer/sky_temperature.toml).
