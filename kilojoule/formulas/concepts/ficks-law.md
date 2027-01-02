---
title: Fick's law and diffusion
summary: Diffusion is the movement of a species through a mixture by the random motion of molecules, from where it is concentrated to where it isn't. Fick's law gives its flux as a diffusion coefficient times the concentration gradient.
group: Mass transfer
symbol: D_AB
terms: ["Fick's law", diffusion coefficient, binary diffusion coefficient, mass diffusivity, diffusion resistance, species diffusion]
applies_to: [mass_transfer.mode=diffusion]
formulas: [mass_transfer.plane_wall_diffusion]
builds_on: [species-concentration, fouriers-law]
---

# Fick's law and diffusion

## Diffusion

Molecules are always in random motion. Where a species is more concentrated on one side of a plane than on the other, more of its molecules cross from that side than come back, so there is a net flow from high concentration to low. That is diffusion: mass transfer by molecular motion alone, with no flow of the fluid needed. It goes on in gases, liquids and solids, and it's the counterpart of heat conduction.

Formulas marked as diffusion are for a species crossing a medium at rest, a wall or a still layer of fluid. Where a moving fluid carries the species away, the transfer is by convection, and a [mass transfer coefficient](mass-transfer-coefficient.md) describes it.

## Fick's law

For a species A in a medium B at rest, the molar flux of A, in kmol/m²·s, is proportional to the gradient of its [molar concentration](species-concentration.md):

$$
N''_A = -D_{AB} \frac{dC_A}{dx}
$$

The minus sign says that A moves down its gradient. On a mass basis the flux is in kg/m²·s and the mass density $\rho_A$ takes the place of $C_A$. The law has the form of [Fourier's law](fouriers-law.md), so steady diffusion through a wall goes as conduction does: [the rate through a plane wall](../mass_transfer/plane_wall_diffusion.toml) is $D_{AB} A (C_{A,1} - C_{A,2})/L$, and $L/(D_{AB} A)$ is the wall's diffusion resistance.

![A species diffusing through a wall of thickness L, from the concentration at one face down to the concentration at the other](../mass_transfer/figures/diffusion_wall.svg)

## The diffusion coefficient

$D_{AB}$, in m²/s, belongs to the pair of species, at a temperature and pressure. It has the units of the [thermal diffusivity](thermal-diffusivity.md) and of the kinematic viscosity, and does for a species what they do for heat and for momentum.

| Diffusion in | $D_{AB}$, m²/s |
|---|---|
| Gases at 1 atm | $10^{-5}$ to $10^{-4}$ |
| Liquids | about $10^{-9}$ |
| Solids | $10^{-10}$ and far smaller |

Water vapor in air at 25 °C and 1 atm has $2.5 \times 10^{-5}$ m²/s. In a gas it varies as $T^{3/2}/p$, by kinetic theory, and the [scaling formula](../mass_transfer/mass_diffusivity_scaling.toml) moves a value to other conditions. kiloJoule looks it up for pairs of gases: see [Heat-transfer properties](../../../docs/heat-transfer-properties.md).

## When the mixture itself moves

Fick's law gives the flux relative to the mixture. If diffusion sets the mixture moving, that motion carries A as well. It does when a liquid evaporates into a still gas, because the gas can't enter the liquid to take the vapor's place. The effect is small while A is dilute, and [evaporation in a column](../mass_transfer/stefan_tube_evaporation.toml) allows for it.
