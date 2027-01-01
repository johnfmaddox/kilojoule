---
title: Viscosity
summary: A fluid's resistance to being sheared. It is the shear stress needed for each unit of velocity gradient between neighboring layers of the fluid, and the cause of all friction in a flow.
group: Fluid flow
symbol: mu
terms: [viscosity, dynamic viscosity, kinematic viscosity, Newtonian fluid, "Newton's law of viscosity", shear stress, viscous]
formulas: [fluids.couette_shear_stress]
builds_on: []
---

# Viscosity

## What it is

Put a thin layer of fluid between a fixed plate and a plate that slides over it at the speed $V$. The fluid against each plate moves with that plate (the [no-slip condition](no-slip-condition.md)), so across the gap $h$ the fluid's layers slide over one another. Keeping the plate moving takes a force on each unit of its area, the shear stress $\tau$, in proportion to the velocity gradient:

$$
\tau = \mu \frac{du}{dy} = \mu \frac{V}{h}
$$

This is [Newton's law of viscosity](../fluids/couette_shear_stress.toml), and $\mu$ is the dynamic viscosity, in Pa·s. A fluid that follows it, with a $\mu$ that doesn't depend on how fast it is sheared, is a Newtonian fluid. Air, water and oils are Newtonian. Paint, blood and polymer melts aren't.

## Dynamic and kinematic

The kinematic viscosity is the dynamic viscosity over the density, $\nu = \mu/\rho$, in m²/s. It is a diffusivity: it says how fast a difference in velocity spreads through the fluid, as the [thermal diffusivity](thermal-diffusivity.md) does for a difference in temperature. Forces ask for $\mu$. The [Reynolds number](reynolds-number.md) and the growth of a [boundary layer](boundary-layer.md) ask for $\nu$.

| Fluid at 20 °C, 1 atm | $\mu$, Pa·s | $\nu$, m²/s |
|---|---|---|
| Air | $1.8 \times 10^{-5}$ | $1.5 \times 10^{-5}$ |
| Water | $1.0 \times 10^{-3}$ | $1.0 \times 10^{-6}$ |
| SAE 30 engine oil | 0.33 | $3.7 \times 10^{-4}$ |
| Glycerin | 1.4 | $1.1 \times 10^{-3}$ |

Water is 55 times as viscous as air, yet its kinematic viscosity is 15 times smaller, because it is so much denser.

## How it changes

Viscosity depends strongly on temperature, and in opposite ways. A liquid's falls as it warms: water's halves between 20 °C and 55 °C, and an engine oil's falls many times over. A gas's rises slowly with temperature. Pressure hardly changes $\mu$, but a gas's $\nu$ falls as pressure raises its density. So look properties up at the temperature the formula asks for, often the [film temperature](film-temperature.md).

## What it does in a flow

Viscosity is why a fluid sticks to a wall, why the flow in a pipe needs a pressure difference to drive it, and why a body in a stream has friction drag. It also damps disturbances, which is what keeps a flow [laminar](laminar-and-turbulent-flow.md) at a low Reynolds number. Far from any wall its effect is often small enough to leave out, and the flow is treated as having no friction, as in [Bernoulli's equation](bernoulli-equation.md).
