---
title: Lewis number
summary: The ratio of a mixture's thermal diffusivity to the diffusion coefficient of a species in it. It relates heat transfer to mass transfer where both go on at once, as in evaporation.
group: Dimensionless groups
symbol: Le
terms: [Lewis number, Lewis relation]
formulas: [mass_transfer.lewis_number]
builds_on: [thermal-diffusivity, ficks-law, schmidt-number, prandtl-number]
---

# Lewis number

## What it compares

Conduction spreads heat through a fluid, at a rate set by the [thermal diffusivity](thermal-diffusivity.md) $\alpha$. [Diffusion](ficks-law.md) spreads a species through it, at a rate set by the diffusion coefficient $D_{AB}$. The Lewis number is the ratio of the two:

$$
\mathrm{Le} = \frac{\alpha}{D_{AB}} = \frac{\mathrm{Sc}}{\mathrm{Pr}}
$$

It completes a set of three. The [Prandtl number](prandtl-number.md) compares momentum with heat, the [Schmidt number](schmidt-number.md) compares momentum with a species, and the Lewis number compares heat with a species. Over a surface that both heats a fluid and gives off a species, it sets the thermal boundary layer against the concentration one: roughly $\delta_t/\delta_c \approx \mathrm{Le}^{1/3}$.

## Where it's used

Where heat and a species are transferred together, the [heat and mass transfer analogy](heat-and-mass-transfer-analogy.md) ties the convection coefficient $h$ to the mass transfer coefficient $h_m$ through it:

$$
\frac{h}{h_m} = \rho c_p \mathrm{Le}^{2/3}
$$

So the Lewis number is in the formulas for any wet surface in a gas stream: [evaporative cooling](../mass_transfer/evaporative_cooling_partial_pressure.toml), the wet-bulb temperature, cooling towers.

## Near 1 for water vapor in air

For water vapor in air at room temperature the Lewis number is about 0.9, and $\mathrm{Le}^{2/3}$ is closer still to 1. Taking it as exactly 1 gives the Lewis relation, $h/h_m = \rho c_p$. With it, the heat a wet surface exchanges with the air by convection and the latent heat the vapor carries add up to one coefficient times a single difference of enthalpy, which is how cooling towers and wet cooling coils are analysed.

For other species the approximation can be poor. In air at 25 °C the Lewis number is 0.28 for hydrogen and 1.3 for carbon dioxide.

Some books define the Lewis number the other way up, as $D_{AB}/\alpha$. Check which is meant before using a value from a table.
