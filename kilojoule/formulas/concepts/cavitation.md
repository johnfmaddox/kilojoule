---
title: Cavitation and NPSH
summary: Cavitation is a liquid boiling where the pressure in a flow falls to its vapor pressure, and the collapse of the bubbles where the pressure recovers. The net positive suction head, NPSH, is the margin a pump's inlet has against it.
group: Fluid flow
symbol: NPSH
terms: [cavitation, cavitating, net positive suction head, NPSH, cavitation number]
formulas: [fluids.npsh_available, fluids.cavitation_number]
builds_on: [bernoulli-equation, head-and-head-loss, saturation-and-quality, hydrostatic-pressure]
---

# Cavitation and NPSH

## Boiling without heat

A liquid boils when its pressure falls to its vapor pressure $p_v$, the [saturation pressure](saturation-and-quality.md) at its temperature. For water at 20 °C that's 2.34 kPa, about 2 percent of an atmosphere. A flow can get there with no heating at all. By [Bernoulli's equation](bernoulli-equation.md) the pressure falls wherever a liquid speeds up: just inside the inlet of a pump, over the back of a propeller blade, in the throat of a valve or a venturi. Where it reaches $p_v$, bubbles of vapor form, starting from tiny pockets of gas in the liquid or on a surface ([nucleation](nucleation.md)). That is cavitation.

## Why it matters

The bubbles are carried on to where the pressure is higher, and there they collapse, each in an instant and with a sharp local blow. Against a surface, millions of these blows pit the metal. A cavitating pump sounds as if it were pumping gravel, it vibrates, and as vapor fills its passages its head and flow fall away. So a pump is chosen and placed to keep cavitation out.

## A pump's margin: NPSH

For a pump the margin is written as a [head](head-and-head-loss.md). The net positive suction head available is the head of the liquid at the pump's inlet, pressure and velocity together, above the head of its vapor pressure:

$$
\mathrm{NPSH} = \frac{p_{in} - p_v}{\rho g} + \frac{V_{in}^2}{2 g}
$$

The pressures are absolute. The pump's maker gives the NPSH it requires, found by test, which rises with the flow rate. The [NPSH available](../fluids/npsh_available.toml) from the system has to exceed it. To raise it: set the pump lower, below the supply tank if need be, shorten or widen the suction pipe to cut its head loss, or keep the liquid cool. The atmosphere's pressure is worth about 10.3 m of water, so no pump can lift cold water more than about 10 m by suction.

![A pump drawing from a tank below it: the lift and the suction line's losses take from the head at its inlet](../fluids/figures/suction_line.svg)

## The cavitation number

For the flow around a body, a propeller or a hydrofoil, the margin is written without dimensions as the [cavitation number](../fluids/cavitation_number.toml):

$$
\sigma_c = \frac{p - p_v}{\frac{1}{2} \rho V^2}
$$

$p$ and $V$ are the pressure and speed of the flow that approaches. The lower the number, the nearer the flow is to cavitating, and two flows of one shape at the same number cavitate alike.
