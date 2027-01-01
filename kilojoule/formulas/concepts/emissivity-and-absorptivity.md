---
title: Emissivity, absorptivity and gray surfaces
summary: Emissivity is what a real surface emits as a fraction of what a blackbody at its temperature would, and absorptivity is the fraction it absorbs of the radiation that falls on it. For a gray surface the two are equal, which lets one number describe the surface.
group: Radiation
symbol: epsilon
terms: [emissivity, absorptivity, reflectivity, transmissivity, absorptance, reflectance, transmittance, gray surface, diffuse surface, opaque surface, "Kirchhoff's law", selective surface, spectrally selective]
applies_to: [radiation=surface properties]
formulas: [heat_transfer.surface_emissive_power, heat_transfer.radiation_property_balance]
builds_on: [blackbody]
---

# Emissivity, absorptivity and gray surfaces

## What a surface emits

A real surface emits less than a [blackbody](blackbody.md) at the same temperature. Its emissivity $\varepsilon$, between 0 and 1, is the fraction it manages, so [its emissive power](../heat_transfer/surface_emissive_power.toml) is

$$
E = \varepsilon \sigma T^4
$$

The value a heat balance needs is the total hemispherical emissivity, which counts every wavelength and every direction. It depends on the material, on the temperature and, most of all, on the state of the surface:

| Surface, near room temperature | $\varepsilon$ |
|---|---|
| Polished metals | 0.02 to 0.1 |
| Oxidized metals | 0.3 to 0.9 |
| Paint of any color, brick, concrete, glass, wood | 0.85 to 0.95 |

## What becomes of the radiation that arrives

![Radiation falling on a layer is partly reflected, partly absorbed and partly transmitted, and an opaque surface sends out what it emits and what it reflects](../heat_transfer/figures/surface_radiation.svg)

Of the radiation that falls on a surface, a fraction $\rho$ is reflected, a fraction $\alpha$ absorbed and a fraction $\tau$ transmitted. These are the reflectivity, the absorptivity and the transmissivity (or reflectance, absorptance and transmittance), and [they add to one](../heat_transfer/radiation_property_balance.toml). An opaque surface transmits nothing, so it reflects whatever it doesn't absorb: $\rho = 1 - \alpha$. With the emissivity, these are the surface properties that radiation formulas ask for.

## Kirchhoff's law and the gray surface

Emitting and absorbing are two sides of one property. Kirchhoff's law says that at any one wavelength, and in any one direction, a surface absorbs the same fraction it emits. A diffuse surface is one that emits and reflects equally in all directions, and for it the law is simply $\alpha_\lambda = \varepsilon_\lambda$ at each wavelength.

Over all wavelengths together, $\alpha$ still depends on where the radiation comes from, because a surface can treat short and long wavelengths differently. A gray surface is one whose emissivity is the same at every wavelength that matters. Then $\alpha = \varepsilon$ whatever the source. The enclosure formulas assume surfaces that are opaque, diffuse and gray, so that one number, $\varepsilon$, says how each emits, absorbs and reflects.

## Where gray fails

Sunlight is the common exception. [Solar radiation](solar-radiation.md) arrives at short wavelengths, and a surface at ordinary temperatures emits at long ones. White paint absorbs about 20 percent of sunlight and still has an emissivity of about 0.9. So a surface in the sun needs two numbers: a solar absorptivity $\alpha_S$ for what it takes in, and $\varepsilon$ for what it gives off, as in the [net radiative flux](../heat_transfer/net_radiative_flux.toml). A selective surface is made to have them far apart.
