---
title: Heat and momentum analogy
summary: The link between the friction on a surface and the heat transfer from it, which exists because one boundary layer carries both. The Reynolds analogy and the Chilton–Colburn analogy turn a friction coefficient into a convection coefficient.
group: Convection
terms: [Reynolds analogy, Chilton–Colburn analogy, Chilton-Colburn analogy, Colburn analogy, heat and momentum analogy]
formulas: [heat_transfer.reynolds_analogy, heat_transfer.chilton_colburn_analogy]
builds_on: [boundary-layer, stanton-number, prandtl-number]
---

# Heat and momentum analogy

## One boundary layer, two transfers

A surface in a flow slows the fluid next to it, and if it's hotter than the fluid it also warms it. Both happen in the same [boundary layer](boundary-layer.md), by the same motion: whatever brings fast fluid toward the wall brings cool fluid with it. The equation for the velocity in the layer and the equation for the temperature have the same form, and when the [Prandtl number](prandtl-number.md) is 1 and the pressure doesn't change along the surface, they are the same equation. The velocity and temperature profiles then have the same shape, so the shear stress at the wall and the heat flux there are tied together.

## The two analogies

The friction is measured by the [friction coefficient](../fluids/skin_friction_coefficient.toml) $C_f$, the shear stress at the wall over $\rho V^2/2$, and the heat transfer by the [Stanton number](stanton-number.md) $\mathrm{St}$. The [Reynolds analogy](../heat_transfer/reynolds_analogy.toml) is the result for a Prandtl number of 1: $\mathrm{St} = C_f/2$. The [Chilton–Colburn analogy](../heat_transfer/chilton_colburn_analogy.toml) corrects it for other fluids, with a Prandtl number from 0.6 to 60:

$$
\mathrm{St} \mathrm{Pr}^{2/3} = \frac{C_f}{2}
$$

The left side is the Colburn j factor, $j_H$. For turbulent flow in a tube, where $C_f$ is a quarter of the Darcy [friction factor](friction-factor.md) $f$, the same relation reads $j_H = f/8$.

## Where it holds

In laminar flow the analogy needs a constant pressure along the surface, which means a flat plate. In turbulent flow it is less sensitive to a pressure gradient, and it serves in tubes as well.

It counts only friction. The drag on a blunt body such as a cylinder or a sphere is mostly pressure drag, from the wake behind it, and that part has no counterpart in heat transfer. Use the analogy with the friction coefficient of a surface, never with the [drag coefficient](drag-and-lift.md) of a whole body.

## What it's for

- A friction coefficient or a pressure drop, which is easy to measure, gives an estimate of the [convection coefficient](convection-coefficient.md).
- It explains a rule of design: anything that raises the heat transfer from a surface, such as roughness or a higher speed, raises the friction too.
- The same reasoning ties heat transfer to mass transfer, with the Schmidt number in place of the Prandtl number: the [heat and mass transfer analogy](heat-and-mass-transfer-analogy.md).
