---
title: Shock waves
summary: A very thin surface in a supersonic flow across which the gas slows suddenly and its pressure, temperature and density jump up, with a loss of stagnation pressure. A normal shock stands square to the flow, and an oblique shock at an angle to it.
group: Fluid flow
terms: [shock wave, shock, normal shock, oblique shock, bow shock, detached shock, attached shock, weak shock, strong shock]
formulas: [fluids.normal_shock, fluids.oblique_shock_deflection]
builds_on: [mach-number, stagnation-properties, entropy]
---

# Shock waves

## A jump in a supersonic flow

A [supersonic](mach-number.md) flow gets no warning of what lies ahead. When it has to slow down, or turn into itself, it does so all at once, in a shock wave: a layer in which the gas slows and its pressure, temperature and density rise. The layer is only a few mean free paths thick, a mean free path being the distance a molecule travels between collisions. At the scale of a duct or a body, a shock is a surface.

## What balances across it

A shock is too thin for heat transfer, or for friction on a wall, to count. So the mass, the momentum and the energy that enter at state 1, ahead of the shock, leave at state 2, behind it:

$$
\rho_1 V_1 = \rho_2 V_2 \qquad p_1 + \rho_1 V_1^2 = p_2 + \rho_2 V_2^2 \qquad h_1 + \frac{V_1^2}{2} = h_2 + \frac{V_2^2}{2}
$$

![A control volume around a normal shock: what enters at 1 leaves at 2](../fluids/figures/shock_control_volume.svg)

Here $\rho$ is the density, $V$ the velocity, $p$ the pressure and $h$ the enthalpy. For an ideal gas the three have one solution besides no change at all, so the Mach number ahead, $\mathrm{Ma}_ 1$, fixes everything behind. Air crossing a normal shock at Mach 2 leaves at Mach 0.58, at 4.5 times the pressure and 1.69 times the absolute temperature.

## What is lost

The energy balance keeps the [stagnation temperature](stagnation-properties.md) the same. The stagnation pressure falls, though, because the jump is irreversible and the [entropy](entropy.md) rises. A normal shock just above Mach 1 costs little, under 1 percent of the stagnation pressure at Mach 1.2, and a faster one a great deal: 28 percent at Mach 2. The second law is also why a shock only ever slows a supersonic flow: the reverse jump would lower the entropy.

![What a normal shock in air does, against the Mach number ahead of it: the pressure, density and temperature rise, and the stagnation pressure falls](figures/shock_ratios.svg)

## Normal and oblique

A normal shock stands square to the flow and leaves it subsonic, as inside a nozzle whose back pressure is too high.

An oblique shock stands at an angle $\beta$ to the flow and turns it through an angle $\theta$, as on a wedge or a ramp. Only the velocity normal to the shock changes, so it's a normal shock for the Mach number $\mathrm{Ma}_ 1 \sin \beta$. Two shocks can make a given turn: the weak shock, which is the one seen on a wedge and usually leaves the flow supersonic, and the strong shock, which needs a high pressure behind it. Up to a largest turn, 23 degrees at Mach 2 in air, the shock is attached to the body's tip. A steeper wedge, or a blunt body, has a detached shock: a curved bow shock that stands ahead of it.

A turn the other way makes no shock. The flow speeds up through an [expansion fan](../fluids/prandtl_meyer_angle.toml), without loss.
