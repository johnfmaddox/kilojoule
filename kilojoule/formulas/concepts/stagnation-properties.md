---
title: Stagnation properties
summary: The temperature and pressure a flowing fluid reaches where it is brought to rest, as at the stagnation point on the nose of a body, with no heat transfer and, for the pressure, no losses. They stand for the flow's whole energy, kinetic energy included.
group: Fluid flow
terms: [stagnation temperature, stagnation pressure, stagnation properties, stagnation property, stagnation state, stagnation enthalpy, stagnation value, static temperature]
formulas: [fluids.stagnation_temperature, fluids.isentropic_flow_ratio]
builds_on: [conservation-of-energy, mach-number, reversible-and-isentropic-processes, bernoulli-equation]
---

# Stagnation properties

## Static and stagnation

A moving fluid has kinetic energy as well as [enthalpy](enthalpy.md). Where it's brought to rest, the kinetic energy turns into enthalpy, and the temperature and pressure rise. That happens at a [stagnation point](bernoulli-equation.md), the point on the front of a body where the flow divides.

![A flow brought to rest at the nose of a body, where it has its stagnation temperature and pressure; a supersonic flow passes through a shock first](../fluids/figures/stagnation_state.svg)

The values the fluid reaches there are its stagnation, or total, temperature $T_0$ and pressure $p_0$. The values of the moving fluid itself, which an instrument carried along with it would read, are the static temperature $T$ and static pressure $p$.

## Stagnation temperature

With no heat transfer and no work, the [energy balance](conservation-of-energy.md) of a steady flow keeps the sum of enthalpy and kinetic energy, $h + V^2/2$, the same. That sum is the stagnation enthalpy. For an ideal gas with a constant specific heat $c_p$ it gives

$$
T_0 = T + \frac{V^2}{2 c_p} \qquad \frac{T_0}{T} = 1 + \frac{\gamma - 1}{2} \mathrm{Ma}^2
$$

with $\mathrm{Ma}$ the [Mach number](mach-number.md) and $\gamma$ the ratio of specific heats. Air at 300 m/s is 45 K colder than its stagnation temperature. Nothing is assumed about losses: friction or a shock leaves $T_0$ as it was, and only heat transfer or work changes it.

## Stagnation pressure

The pressure reached depends on how the fluid is stopped, so $p_0$ is defined for stopping it without losses, [isentropically](reversible-and-isentropic-processes.md):

$$
\frac{p_0}{p} = \left( 1 + \frac{\gamma - 1}{2} \mathrm{Ma}^2 \right)^{\gamma/(\gamma - 1)}
$$

For a liquid, or a gas below about Mach 0.3, this is [Bernoulli's equation](bernoulli-equation.md): $p_0 = p + \rho V^2/2$, the static pressure plus the dynamic pressure. A [Pitot tube](../fluids/pitot_tube.toml) measures $p_0$, and with the static pressure it gives the speed.

## What they're for

$T$ and $p$ change from place to place as the flow speeds up and slows down. $T_0$ and $p_0$ belong to the flow as a whole. In a tank that feeds a nozzle the gas is at rest, so the tank's temperature and pressure are the flow's stagnation values. Along the flow, $T_0$ stays the same if there's no heat transfer, and $p_0$ stays the same only if there are no losses either. A fall in $p_0$ is therefore the measure of a loss, whether across a [shock wave](shock-waves.md) or along a duct with friction.

The two sets differ more and more as the speed rises. For air at Mach 1, $T_0/T$ is 1.2 and $p_0/p$ is 1.89; at Mach 2 they are 1.8 and 7.8. Check which one a formula asks for.
