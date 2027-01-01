---
title: Mass transfer coefficient
summary: The flux of a species between a surface and a fluid flowing over it, for each unit of concentration difference between them, in m/s. It is the mass transfer counterpart of the convection coefficient.
group: Mass transfer
symbol: h_m
terms: [mass transfer coefficient, convection mass transfer coefficient, convection mass transfer, concentration boundary layer]
applies_to: [mass_transfer.mode=convection]
formulas: [mass_transfer.convection_mass_transfer_rate, mass_transfer.convection_mass_transfer_rate_mass]
builds_on: [convection-coefficient, species-concentration, ficks-law, boundary-layer]
---

# Mass transfer coefficient

## Convection mass transfer

When a fluid flows over a surface that gives off a species, as air does over water, the species [diffuses](ficks-law.md) from the surface into the fluid and the flow carries it away. This is convection mass transfer, and the formulas marked as convection are for it. Its rate is written as Newton's law of cooling is for the [convection coefficient](convection-coefficient.md) $h$:

$$
N_A = h_m A_s (C_{A,s} - C_{A,\infty}) \qquad n_A = h_m A_s (\rho_{A,s} - \rho_{A,\infty})
$$

The first is in kmol/s, with [molar concentrations](species-concentration.md). The second is in kg/s, with mass densities. The mass transfer coefficient $h_m$, in m/s, is the same in both. Like $h$, it is defined by its rate equation, and all of the physics of the flow is inside it.

## The concentration boundary layer

![Air flowing over a wet plate, with the vapor's concentration boundary layer growing along it](../mass_transfer/figures/wet_plate.svg)

The fluid against the surface has the concentration $C_{A,s}$, and the fluid far from it has $C_{A,\infty}$. The change takes place in a concentration [boundary layer](boundary-layer.md) of thickness $\delta_c$. At the surface itself the fluid is at rest, so the species crosses by diffusion alone, and roughly $h_m \approx D_{AB}/\delta_c$. So $h_m$ is not a property of the fluid. It depends on the flow and the shape, as $h$ does.

## The two concentrations

Both are concentrations in the fluid. At a wet surface, or a solid one that sublimes (passes straight to vapor), the vapor is saturated at the surface temperature, so $\rho_{A,s}$ is the density of saturated vapor at $T_s$. In the stream the concentration follows from the humidity, and it's zero in a dry gas.

## Finding it

$h_m$ comes from a correlation, as a [Sherwood number](sherwood-number.md), or from the heat transfer coefficient of the same surface by the [heat and mass transfer analogy](heat-and-mass-transfer-analogy.md). For water vapor in air near room temperature and 1 atm, $h_m$ in m/s is about a thousandth of $h$ in W/m²·K.

Some fields define the coefficient with another driving difference: of mass fractions, of humidity ratios or of partial pressures. It then has other units, kg/m²·s for the first two. And the correlations are for low rates of mass transfer, where the species leaving the surface doesn't disturb the flow over it.
