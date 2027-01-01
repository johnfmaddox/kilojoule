---
title: Laminar and turbulent flow
summary: The two ways a fluid flows, in smooth layers or with chaotic mixing. The Reynolds number says which, and friction and heat transfer differ greatly between them.
group: Fluid flow
terms: [laminar flow, turbulent flow, turbulence, laminar and turbulent, transition to turbulence]
applies_to: [regime=laminar, regime=turbulent, regime=transition]
builds_on: [reynolds-number, viscosity]
---

# Laminar and turbulent flow

## Two regimes

In laminar flow the fluid moves in smooth layers that slide over one another. Momentum and heat cross the layers only by molecular diffusion: [viscosity](viscosity.md) and conduction.

In turbulent flow the motion is unsteady and irregular, full of eddies of many sizes. The eddies carry fast fluid toward the wall and slow fluid away from it, and they carry heat the same way, far faster than diffusion does. Only the average velocity is steady.

## What decides

The [Reynolds number](reynolds-number.md). Below a critical value, viscosity damps any disturbance. Above it, disturbances grow. The critical value depends on the geometry and on how disturbed the flow already is:

| Flow | Turns turbulent at about |
|---|---|
| In a tube | $\mathrm{Re}_ D = 2300$, fully turbulent by 4000 to 10 000 |
| Along a smooth flat plate | $\mathrm{Re}_ x = 5 \times 10^5$ |
| Free convection on a vertical plate | $\mathrm{Ra}_ x = 10^9$ |

Between the two lies a transition range, where the flow is sometimes one and sometimes the other and predictions are least certain.

## Why it matters

Turbulent mixing makes the profile of velocity across the flow flatter, with a much steeper gradient at the wall. So the friction is higher, and the heat transfer is too, often several times over. A turbulent [boundary layer](boundary-layer.md) also stays attached longer on a curved body, which is why a golf ball has dimples.

Laminar flows can often be solved exactly, and their formulas are laws. Turbulent flows can't be, and their formulas are correlations, fitted to measurements. A formula's `regime` says which it's for, and using one in the wrong regime is the most common mistake in choosing a correlation, so check the Reynolds number first.
