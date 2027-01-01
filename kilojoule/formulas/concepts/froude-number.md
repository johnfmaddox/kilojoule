---
title: Froude number
summary: The ratio of a flow's speed to the speed of a gravity wave on its surface, which sets inertia against gravity. In an open channel it says whether the flow is subcritical, below 1, or supercritical, above 1.
group: Dimensionless groups
symbol: Fr
terms: [Froude number]
formulas: [fluids.froude_number]
builds_on: [dimensionless-groups]
---

# Froude number

## What it compares

Where a liquid has a free surface, one open to the air, gravity shapes the flow: it pulls the surface level, and it carries waves along it. The Froude number sets the flow's inertia against gravity:

$$
\mathrm{Fr} = \frac{V}{\sqrt{g L}}
$$

$V$ is the flow's speed, $g$ the gravitational acceleration and $L$ a length. In an open channel the length is the depth $y$, and then the bottom of the fraction has a meaning of its own: $\sqrt{g y}$ is the speed at which a small wave travels over still water of that depth. So the Froude number of a channel is the speed of the flow over the speed of a wave on it.

## What it tells you

| $\mathrm{Fr}$ | The flow is | A small wave heading upstream |
|---|---|---|
| Below 1 | subcritical: deep and slow | makes headway |
| 1 | critical | just holds its place |
| Above 1 | supercritical: shallow and fast | is swept downstream |

The difference decides how a channel behaves. A subcritical flow feels what is downstream of it, so a gate or a weir, a low wall across the channel, backs the water up behind it. A supercritical flow can't be warned of anything ahead, and it's set by what is upstream. A flow is critical at its [critical depth](specific-energy-and-critical-depth.md), and a supercritical flow returns to a subcritical one only through a hydraulic jump.

The [Mach number](mach-number.md) plays the same part in a gas: it's the flow's speed over the speed of a sound wave, and subsonic and supersonic flow stand to each other as subcritical and supercritical do.

## Models of ships and spillways

A ship makes waves, and the drag of making them depends on the Froude number built on the hull's length. So a model is towed at the ship's Froude number: a model a hundredth of the length runs at a tenth of the speed. Models of spillways and harbours are scaled the same way. The [Reynolds number](reynolds-number.md) can't be matched at the same time in the same fluid, so a model's friction is worked out separately.

## Two definitions

Liquid and vapor flowing together along a level tube have a Froude number too, built on the tube's diameter $D$: at a low one, gravity lays the liquid along the bottom. The formulas for [two-phase flow](two-phase-flow.md) and flow boiling define it as $V^2/(g D)$, the square of the number on this page. Both forms are in use, so check a formula's note for the one it means.
