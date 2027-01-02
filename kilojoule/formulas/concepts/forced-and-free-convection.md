---
title: Forced and free convection
summary: The two ways a fluid comes to move past a surface. In forced convection a fan, a pump or the wind drives it. In free, or natural, convection it moves only because heating changes its density. Mixed convection is both at once.
group: Convection
terms: [forced convection, free convection, natural convection, mixed convection]
applies_to: [convection=forced, convection=free, convection=mixed]
builds_on: [convection-coefficient, buoyancy]
---

# Forced and free convection

## What moves the fluid

Convection, the heat transfer between a surface and a fluid, needs the fluid to move. What sets it moving divides the subject in two.

In **forced convection** something outside the heat transfer drives the flow: a fan, a pump, the wind, or the motion of a vehicle through the air. The velocity is known before the heat transfer is worked out.

In **free convection**, also called natural convection, nothing drives the flow but the heating itself. Fluid next to a hot surface warms and expands, becomes lighter than the fluid around it, and rises by [buoyancy](buoyancy.md). Fluid next to a cold surface sinks. The velocity isn't given. It is part of the answer, and it grows with the temperature difference.

## What changes between them

| | Forced | Free |
|---|---|---|
| The velocity | given | a result of the heating |
| The group that sets the flow | [Reynolds number](reynolds-number.md) | [Rayleigh number](rayleigh-number.md) |
| A correlation's form | $\mathrm{Nu} = f(\mathrm{Re}, \mathrm{Pr})$ | $\mathrm{Nu} = f(\mathrm{Ra}, \mathrm{Pr})$ |
| Typical $h$ in a gas, W/m²·K | 25 to 250 | 2 to 25 |
| Typical $h$ in a liquid, W/m²·K | 100 to 20 000 | 50 to 1000 |

Free convection moves the fluid slowly, so its [convection coefficients](convection-coefficient.md) are the smallest there are. In a gas, radiation from the same surface is often as large. There is a second difference. In forced convection $h$ hardly depends on the temperature difference, so the heat rate is proportional to it. In free convection a larger difference also drives a faster flow, so $h$ itself rises, as $\Delta T^{1/4}$ while the flow is [laminar](laminar-and-turbulent-flow.md), and the heat rate grows faster than the difference does.

## Mixed convection

Gravity doesn't switch off when a fan is on, so buoyancy is always present. Whether it matters is decided by the ratio $\mathrm{Gr}_ L/\mathrm{Re}_ L^2$, where the [Grashof number](rayleigh-number.md) $\mathrm{Gr}_ L$ measures the buoyancy:

- much less than 1: the forced flow dominates, and forced-convection formulas apply;
- much more than 1: buoyancy dominates, and free-convection formulas apply;
- near 1: both count. This is mixed convection.

![Forced flow together with free convection at a hot surface: assisting, opposing and transverse](../heat_transfer/figures/mixed_convection.svg)

In mixed convection the direction matters. Buoyancy may push the same way as the forced flow (assisting), against it (opposing), or across it (transverse). The [mixed convection](../heat_transfer/mixed_convection.toml) formula combines the two Nusselt numbers for each case. The topic pages are [External](../heat_transfer/theory/external-convection.md) and [Internal forced convection](../heat_transfer/theory/internal-convection.md), and [Free and mixed convection](../heat_transfer/theory/free-convection.md).
