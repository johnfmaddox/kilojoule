---
title: Mean temperature
summary: The one temperature that stands for the fluid crossing a section of a tube or duct, also called the bulk or mixing-cup temperature. It's the temperature the fluid would have if it were collected there and mixed.
group: Convection
symbol: T_m
terms: [mean temperature, bulk temperature, mixing-cup temperature, mean fluid temperature]
formulas: [heat_transfer.tube_energy_balance]
builds_on: [internal-and-external-flow, mass-flow-rate, conservation-of-energy]
---

# Mean temperature

## One temperature for a cross section

Fluid flowing through a heated tube isn't at one temperature. At any section it's hottest at the wall and coolest at the centre, and there is no [free stream](internal-and-external-flow.md) whose temperature could serve as a reference. The mean temperature $T_m$ is the single value that stands for the section. Catch the fluid passing through in a cup, stir it, and read the thermometer: that is $T_m$, which is why it's also called the mixing-cup or bulk temperature.

It is defined so that the flow carries energy through the section at the rate $\dot{m} c_p T_m$:

$$
\dot{m} c_p T_m = \int_{A_c} \rho u c_p T dA_c
$$

$u$ and $T$ are the local velocity and temperature, $\rho$ and $c_p$ the fluid's density and specific heat, $A_c$ the cross-sectional area and $\dot{m}$ the [mass flow rate](mass-flow-rate.md). The average is weighted by velocity, so the fast fluid at the centre counts for more than the slow fluid at the wall.

## What it's used for

**The energy balance.** The heat the fluid takes up between two sections is $q = \dot{m} c_p (T_{m,o} - T_{m,i})$, the [tube's energy balance](../heat_transfer/tube_energy_balance.toml).

**The convection coefficient.** Inside a tube, Newton's law of cooling is written with it: $q_s'' = h (T_s - T_m)$. It plays the part that $T_\infty$ plays in external flow, with one difference: it changes along the tube as the fluid gains or loses heat. With a uniform heat flux at the wall it [rises in a straight line](../heat_transfer/isoflux_tube_mean_temperature.toml). With a uniform wall temperature it [approaches the wall's exponentially](../heat_transfer/isothermal_surface_outlet_temperature.toml).

**The properties.** Correlations for flow in tubes take the fluid's properties at the mean temperature. For a whole tube that is the average of the inlet and outlet values, $(T_{m,i} + T_{m,o})/2$. When the outlet temperature is what's being solved for, guess it, solve, and repeat.

## What it isn't

It isn't the [film temperature](film-temperature.md), which averages the surface and the free stream and belongs to external flow and free convection. It isn't the temperature at the centreline, which in a heated flow is the coolest in the section. And it's a mean over a cross section at one moment, not over time: a surface whose temperature swings through a daily cycle has a mean temperature in another sense of the word.
