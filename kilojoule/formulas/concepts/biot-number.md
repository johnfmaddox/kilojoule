---
title: Biot number
summary: The ratio of the resistance to conduction inside a solid to the resistance to convection at its surface, h L/k with the solid's conductivity. A small one means the solid is nearly at one temperature throughout.
group: Dimensionless groups
symbol: Bi
terms: [Biot number]
formulas: [heat_transfer.biot_number]
builds_on: [thermal-resistance, convection-coefficient, fouriers-law, dimensionless-groups]
---

# Biot number

## What it compares

Heat leaving a hot solid for a cooler fluid crosses two [thermal resistances](thermal-resistance.md) in turn: conduction from the inside of the solid to its surface, and convection from the surface to the fluid. The Biot number is the first over the second:

$$
\mathrm{Bi} = \frac{h L_c}{k} = \frac{L_c/(kA)}{1/(hA)}
$$

$h$ is the [convection coefficient](convection-coefficient.md), $k$ the [thermal conductivity](fouriers-law.md) of the solid, and $L_c$ a [characteristic length](characteristic-length.md) of the solid. The area $A$ cancels. Temperature differences divide as the resistances do, so the Biot number is also about the size of the temperature difference inside the solid compared with the difference between its surface and the fluid.

## What it tells you

| Biot number | Inside the solid | What to use |
|---|---|---|
| Below 0.1 | nearly one temperature | [lumped capacitance](lumped-capacitance.md) |
| Around 1 | the temperature varies with position as much as it differs from the fluid's | solutions in position and time: see [Transient conduction](../heat_transfer/theory/transient-conduction.md) |
| Much larger than 1 | the surface is nearly at the fluid's temperature | the same solutions, with the surface held at $T_\infty$ |

At a small Biot number convection is the bottleneck, and heat that reaches the surface so slowly has time to even out inside. At a large one conduction is the bottleneck, and the value of $h$ hardly matters.

![The temperature across a wall cooling from both faces, at one moment, for Biot numbers of 0.1, 1 and 10: the smallest leaves the wall at nearly one temperature](figures/biot_profiles.svg)

## Which length

The length depends on what the number is for. To test whether a body can be lumped, it's the volume over the surface area, $L_c = V/A_s$: the half-thickness $L$ of a wall cooled on both faces, $r_o/2$ for a long cylinder and $r_o/3$ for a sphere. The solutions for a wall, cylinder or sphere that isn't lumped use $L$ or the full radius $r_o$. Each formula says which it expects.

The same group turns up with other lengths: on a fin's thickness, to check that the fin is at one temperature across it, and on the grid spacing in the [finite-difference method](finite-difference-method.md).

## Not the Nusselt number

The [Nusselt number](nusselt-number.md) is also written $hL/k$. Its $k$ is the fluid's, and it's a way of reporting an unknown $h$. The Biot number's $k$ is the solid's, and $h$ is already known.
