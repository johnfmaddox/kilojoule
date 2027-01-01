---
title: Jakob number
summary: The ratio of sensible heat to latent heat in boiling or condensation, c_p ΔT/h_fg. It compares the energy that heats or cools the fluid at the surface with the energy of the phase change, and it is usually much less than 1.
group: Dimensionless groups
symbol: Ja
terms: [Jakob number]
formulas: [heat_transfer.jakob_number]
builds_on: [latent-heat, specific-heats, dimensionless-groups]
---

# Jakob number

## What it compares

When a liquid boils at a hot surface, or a vapor condenses on a cold one, most of the energy exchanged is [latent heat](latent-heat.md). Some is sensible heat: the fluid next to the surface is also heated above the saturation temperature, or cooled below it. The Jakob number is the ratio of the two:

$$
\mathrm{Ja} = \frac{c_p \Delta T}{h_{fg}}
$$

$\Delta T$ is the difference between the surface temperature and the saturation temperature: $T_s - T_\mathrm{sat}$ in boiling, $T_\mathrm{sat} - T_s$ in condensation. $c_p$ is the [specific heat](specific-heats.md) of the phase that is heated or cooled. That's the liquid in nucleate boiling and in a film of condensate, and the vapor in film boiling.

## Typical values

It's small in most problems. For water at 1 atm and a surface 10 K from saturation, $c_p$ = 4.22 kJ/kg·K and $h_{fg}$ = 2257 kJ/kg give

$$
\mathrm{Ja} = \frac{4.22 \times 10}{2257} = 0.019
$$

The sensible heat is 2 percent of the latent heat. Refrigerants have smaller latent heats: for R-134a at 1 atm, the same 10 K gives 0.06. Only a large temperature difference gives a large Jakob number, as in film boiling, where the surface is hundreds of kelvins above saturation.

## How it's used

As a correction: a film of condensate gives up its latent heat and a little sensible heat, and the modified latent heat that counts both is $h'_ {fg} = h_{fg} (1 + 0.68 \mathrm{Ja})$ ([Modified latent heat of condensation](../heat_transfer/condensation_modified_latent_heat.toml)).

As a check: Nusselt's analysis of laminar [film condensation](film-condensation.md) is good to 3 percent while Ja is no more than 0.1 and the liquid's Prandtl number is between 1 and 100.

Inside a correlation: in Rohsenow's for [nucleate boiling](boiling-curve.md), the heat flux goes as the cube of $c_{p,l} \Delta T_e/h_{fg}$, which is a Jakob number ([Rohsenow](../heat_transfer/rohsenow_nucleate_boiling.toml)).

## The Stefan number

Melting and freezing have the same ratio, with the latent heat of fusion in place of $h_{fg}$. There it's called the Stefan number: see [Melting and freezing](melting-and-freezing.md).
