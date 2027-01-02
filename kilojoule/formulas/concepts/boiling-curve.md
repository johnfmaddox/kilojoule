---
title: The boiling curve
summary: The heat flux from a surface to a boiling liquid, plotted against how far the surface is above the saturation temperature. It climbs steeply in nucleate boiling to a peak, the critical heat flux, falls, and rises again in film boiling.
group: Phase change
terms: [boiling curve, nucleate boiling, critical heat flux, film boiling, pool boiling, transition boiling, minimum heat flux, Leidenfrost point, wall superheat]
applies_to: [phase=pool boiling]
formulas: [heat_transfer.rohsenow_nucleate_boiling, heat_transfer.critical_heat_flux, heat_transfer.minimum_heat_flux]
builds_on: [latent-heat, saturation-and-quality, convection-coefficient, heat-rate-and-heat-flux]
---

# The boiling curve

## Pool boiling and the excess temperature

Pool boiling is boiling at a heated surface under a pool of liquid that is otherwise at rest. Nothing pumps the liquid: the bubbles and buoyancy do all the stirring. Boiling in a liquid that is pumped past the surface is [flow boiling](flow-boiling.md).

What drives it is the excess temperature, $\Delta T_e = T_s - T_\mathrm{sat}$: how far the surface is above the liquid's [saturation temperature](saturation-and-quality.md). It's also called the wall superheat. The boiling curve is the surface [heat flux](heat-rate-and-heat-flux.md) $q''_ s$ plotted against it.

![The boiling curve of water at 1 atm: heat flux against excess temperature, through free convection, nucleate, transition and film boiling](../heat_transfer/figures/boiling_curve.svg)

## Four regimes

As the surface is made hotter, boiling passes through four regimes. The temperatures here are for water at atmospheric pressure.

| Regime | $\Delta T_e$, water at 1 atm | What happens at the surface |
|---|---|---|
| Free convection | below about 5 K | No bubbles. Warmed liquid rises and evaporates at the top of the pool |
| Nucleate boiling | 5 to 30 K | Bubbles grow from [small cavities](nucleation-sites.md) in the surface and stir the liquid against it. The flux climbs as about $\Delta T_e^3$ |
| Transition boiling | 30 to 120 K | Vapor blankets part of the surface, on and off. The flux falls as the surface gets hotter |
| Film boiling | above about 120 K | A steady film of vapor keeps the liquid off the surface. Heat crosses it by conduction and radiation |

![Four panels of a heated surface under a pool of liquid as it gets hotter: free convection, with plumes of warm liquid and no bubbles; nucleate boiling, with separate bubbles and columns of vapor leaving the surface; transition boiling, with patches of a vapor blanket and liquid touching the surface between them; and film boiling, with an unbroken wavy film of vapor that sheds large bubbles from its crests](figures/boiling_regimes.svg)

## The two turning points

The peak is the critical heat flux $q''_ {\max}$, a little over 1 MW/m² for water at 1 atm. So much vapor is leaving that liquid can no longer reach the surface ([Critical heat flux](../heat_transfer/critical_heat_flux.toml)). The low point is the minimum heat flux $q''_ {\min}$, at the Leidenfrost point, where the vapor film is only just stable ([Minimum heat flux](../heat_transfer/minimum_heat_flux.toml)). A water drop that skates about on a very hot pan is riding on such a film.

## Why the peak matters

Where the surface temperature is what's controlled, as when a hot fluid heats the other side of the wall, the whole curve can be followed. Where the heat flux is what's controlled, as with an electric heater or a nuclear fuel rod, it can't. Raise the flux a little past $q''_ {\max}$ and the only place on the curve with that flux is far to the right, in film boiling. The surface temperature jumps, by about a thousand kelvins for water at 1 atm, and that can melt the surface. Boilers are run in nucleate boiling, where the [convection coefficient](convection-coefficient.md) is largest, with a margin below the critical heat flux.

[Rohsenow's correlation](../heat_transfer/rohsenow_nucleate_boiling.toml) gives the nucleate part of the curve, and [Boiling and condensation](../heat_transfer/theory/boiling-condensation.md) has the rest.
