---
title: Specific energy and critical depth
summary: In open-channel flow, where a liquid flows with a free surface, the specific energy is the flow's head measured from the channel bed, its depth plus its velocity head. The critical depth is the depth at which a given flow has the least specific energy, and it divides subcritical flow from supercritical.
group: Fluid flow
symbol: E_s
terms: [specific energy, critical depth, hydraulic jump, subcritical, supercritical, alternate depths, conjugate depths, normal depth, open channel]
applies_to: [flow=open channel]
formulas: [fluids.specific_energy, fluids.critical_depth, fluids.hydraulic_jump]
builds_on: [froude-number, head-and-head-loss, bernoulli-equation, conservation-of-mass]
---

# Specific energy and critical depth

## The energy of a flow with a free surface

In open-channel flow a liquid runs with its surface open to the air: a river, a canal, a gutter, a sewer that isn't full. The pressure at the surface is atmospheric all along, so gravity drives the flow, and the depth is free to change. The specific energy is the flow's [head](head-and-head-loss.md) measured from the channel bed, its depth plus its velocity head:

$$
E_s = y + \frac{V^2}{2 g} = y + \frac{q^2}{2 g y^2}
$$

The second form is for a rectangular channel, where $q = V y$ is the flow rate for each metre of width.

## Two depths for one energy

![Depth against specific energy for one flow rate per width: a curve with a subcritical branch above the critical depth and a supercritical branch below it](../fluids/figures/specific_energy.svg)

For one flow rate, the same specific energy fits two depths, the alternate depths. On the upper branch the flow is deep and slow, and its energy is mostly depth: it's subcritical, with a [Froude number](froude-number.md) below 1. On the lower branch it's shallow and fast, and its energy is mostly velocity head: it's supercritical, with a Froude number above 1. A sluice gate, a plate lowered into the flow that lets the water out underneath, takes a flow from the upper branch to the lower at nearly the same energy.

## The critical depth

The two branches meet where the specific energy is least, at the critical depth. For a rectangular channel [it is](../fluids/critical_depth.toml) $y_c = (q^2/g)^{1/3}$. There the Froude number is 1, the velocity is $\sqrt{g y_c}$ and the specific energy is $1.5 y_c$. A flow passes through the critical depth where it changes from subcritical to supercritical, as over the crest of a weir, a low wall across the channel. Depth and flow rate are tied together there, which is why a weir can measure a flow.

It isn't the normal depth. The normal depth is the depth of steady uniform flow, which the channel's slope and roughness set through [Manning's equation](../fluids/manning.toml). The critical depth depends only on the flow rate for each metre of width. If the normal depth is the greater of the two, a long channel carries subcritical flow, and if it's the smaller, supercritical.

## The hydraulic jump

A supercritical flow returns to subcritical in a hydraulic jump: the surface rises abruptly in a turbulent roller that dissipates energy, half of it or more in a strong jump. Mechanical energy isn't conserved across it, so the depths before and after, the conjugate depths, come from a momentum balance:

$$
\frac{y_2}{y_1} = \frac{1}{2}\left(\sqrt{1 + 8 \mathrm{Fr}_1^2} - 1\right)
$$

$y_1$ and $\mathrm{Fr}_ 1$ are the depth and the Froude number before the [jump](../fluids/hydraulic_jump.toml), and $y_2$ is the depth after it.
