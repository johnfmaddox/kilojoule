---
title: Conduction, convection and radiation
summary: The three ways heat moves. Conduction carries it through matter that stays in place, convection carries it between a surface and a fluid flowing past, and radiation carries it as electromagnetic waves, which need no matter at all.
group: Foundations
terms: [modes of heat transfer, mode of heat transfer, heat transfer mode, radiation heat transfer coefficient, radiation coefficient]
applies_to: [heat_transfer.mode=conduction, heat_transfer.mode=convection, heat_transfer.mode=radiation]
formulas: [heat_transfer.fourier_law, heat_transfer.newton_cooling, heat_transfer.small_surface_radiation_exchange]
builds_on: [heat-rate-and-heat-flux]
---

# Conduction, convection and radiation

## Three mechanisms

Heat flows wherever there's a temperature difference, and it has three ways to go. Each has a rate equation, which gives the [heat flux](heat-rate-and-heat-flux.md) from the temperatures.

![The three rate laws: conduction through a solid, convection from a surface to a fluid, and radiation between a surface and its surroundings](../heat_transfer/figures/rate_laws.svg)

## What carries the heat

| Mode | What carries the heat | Rate equation |
|---|---|---|
| Conduction | the motion of atoms, molecules and free electrons, passed from each to its neighbor in a solid or a fluid at rest | [Fourier's law](fouriers-law.md): $q''_ x = -k \frac{dT}{dx}$ |
| Convection | conduction into a fluid at a surface, and then the fluid's own motion, which carries the heat away | [Newton's law of cooling](convection-coefficient.md): $q'' = h(T_s - T_\infty)$ |
| Radiation | electromagnetic waves, which every surface emits because of its temperature | for a small surface in large surroundings, $q'' = \varepsilon \sigma (T_s^4 - T_{\mathrm{sur}}^4)$ |

## How they differ

Conduction needs a material and depends on one property of it, the thermal conductivity $k$. Convection needs a moving fluid, and everything about the flow is gathered into the [convection coefficient](convection-coefficient.md) $h$, which isn't a property and has to be found for each case. Radiation needs nothing between the surfaces: it crosses a vacuum, and it's how the sun heats the earth. It depends on the surface's [emissivity](emissivity-and-absorptivity.md) $\varepsilon$ and on what the surface can see.

Conduction and convection go as the temperature difference. Radiation goes as the difference of the fourth powers of the absolute temperatures, with $\sigma$ the constant of the [Stefan–Boltzmann law](blackbody.md). So it dominates in furnaces and flames. It isn't negligible at room temperature either, where it's about as large as free convection in air.

## Acting together

Real problems have more than one mode. They act in series where heat passes from one to the next, as in conduction through a wall and then convection from its surface. They act in parallel where two of them leave the same surface, as convection and radiation do. An [energy balance](conservation-of-energy.md) on the surface joins them.

To put radiation in a circuit of [thermal resistances](thermal-resistance.md) beside convection, it's written the same way, $q_{\mathrm{rad}} = h_r A_s (T_s - T_{\mathrm{sur}})$, with a [radiation heat transfer coefficient](../heat_transfer/radiation_coefficient.toml) $h_r$. For a surface near room temperature with a high emissivity, $h_r$ is 5 to 6 W/m²·K. Unlike $h$, it rises steeply with temperature.

A formula's `mode` says which of the three it describes.
