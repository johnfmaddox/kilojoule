---
title: Bernoulli's equation
summary: Along a streamline of a steady flow of constant density without friction, pressure, speed and height trade off against one another. Where the fluid speeds up or climbs, its pressure falls.
group: Fluid flow
terms: ["Bernoulli's equation", Bernoulli equation, dynamic pressure, static pressure, stagnation point, pressure coefficient, "Torricelli's law"]
formulas: [fluids.bernoulli, fluids.pressure_coefficient, fluids.torricelli]
builds_on: [streamlines-and-stream-function, conservation-of-energy, hydrostatic-pressure]
---

# Bernoulli's equation

## The equation

Follow the fluid along a [streamline](streamlines-and-stream-function.md). If the flow is steady, the density constant and friction negligible, then

$$
p + \frac{1}{2} \rho V^2 + \rho g z = \mathrm{constant}
$$

along it, where $p$ is the pressure, $V$ the speed and $z$ the height. Each term is an energy for a unit volume of fluid: the work that pressure can do, the kinetic energy and the potential energy. With no friction to take any away, their sum is kept ([conservation of energy](conservation-of-energy.md)). With no motion it reduces to [hydrostatic pressure](hydrostatic-pressure.md). The [formula](../fluids/bernoulli.toml) writes it between two points.

![Two points on a streamline, each with its pressure, speed and height](../fluids/figures/streamline.svg)

## Static, dynamic and stagnation pressure

The pressure $p$ that moves with the fluid is called the static pressure. The term $\rho V^2/2$ is the dynamic pressure: the rise in pressure when the fluid is brought to rest without loss. That happens at a stagnation point, the point on the front of a body where the flow divides and the velocity is zero. The pressure there is the sum of the two, the [stagnation pressure](stagnation-properties.md), and a [Pitot tube](../fluids/pitot_tube.toml) measures a speed by it.

The [pressure coefficient](../fluids/pressure_coefficient.toml) is a pressure difference made dimensionless with the dynamic pressure of the undisturbed stream. Where Bernoulli's equation holds it is $C_p = 1 - (V/V_\infty)^2$: 1 at a stagnation point, and negative wherever the flow is faster than that stream.

## When it holds

It has four conditions, and each one rules out common cases.

| Condition | So it doesn't hold |
|---|---|
| Steady flow | while a valve opens or a tank sloshes |
| Constant density | in a gas above a [Mach number](mach-number.md) of about 0.3 |
| No friction, and no pump or turbine between the points | along a long pipe, through a [boundary layer](boundary-layer.md) or a wake, across a machine |
| Both points on one streamline | between streamlines of a flow that has [vorticity](vorticity-and-circulation.md) |

Where friction or a machine matters, the energy balance of a pipe system adds a [head loss](head-and-head-loss.md) and a pump's head to it.

## What it explains

A flow that narrows speeds up, by [conservation of mass](conservation-of-mass.md), so its pressure drops: this is how a [venturi or an orifice meter](../fluids/obstruction_flow_meter.toml), a narrowing put in a pipe, measures a flow. A liquid leaves an opening in a tank at the speed of a body that has fallen from the surface, $V = \sqrt{2 g h}$, which is [Torricelli's law](../fluids/torricelli.toml). And the pressure is low where the flow over a body is fast, which is how the pressure on a wing is found from the speed of the flow past it.
