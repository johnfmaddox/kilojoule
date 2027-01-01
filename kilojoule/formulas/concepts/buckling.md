---
title: Buckling
summary: The sudden sideways bending of a slender member in compression, at a load far below what would crush it. It is a loss of stability, set by the member's stiffness and length and not by its strength.
group: Solid mechanics
symbol: P_cr
terms: [buckling, critical load, slenderness ratio]
applies_to: [solids.loading=buckling]
formulas: [solids.euler_buckling_load, solids.slenderness_ratio]
builds_on: [second-moment-of-area, hookes-law]
---

# Buckling

## A different kind of failure

Press on the ends of a plastic ruler and it doesn't crush. It bows out sideways, all at once, at a small force. Nothing in the material has failed: take the force off and the ruler is straight again. The straight shape has stopped being stable. This is buckling, and for a slender member in compression it comes long before the [stress](stress.md) reaches the material's [strength](strength-and-factor-of-safety.md).

## The critical load

Picture the member bent a little to one side. The compressive force, now off the bent axis, bends it further. The member's stiffness in bending pushes it back. Below a certain force the stiffness wins and the member returns to straight. Above it the force wins and the deflection grows. The force at the balance is the critical load. For a column with pinned ends it is the [Euler buckling load](../solids/euler_buckling_load.toml):

$$
P_{cr} = \frac{\pi^2 E I}{L^2}
$$

The material enters only through its modulus of elasticity $E$: a column of high-strength steel buckles at the same load as one of mild steel. The load falls with the square of the length. And the section enters through its smallest [second moment of area](second-moment-of-area.md), since the column bends the easiest way it can.

![Columns with four kinds of ends and their buckled shapes](../solids/figures/column_end_conditions.svg)

## Ends, and slenderness

How the ends are held changes the buckled shape. An effective length $KL$, the length of the pinned column that buckles at the same load, takes its place in the formula: $K$ is 0.5 with both ends built in and 2 with one end free.

Dividing the load by the area gives a critical stress that depends on one ratio, the [slenderness ratio](../solids/slenderness_ratio.toml) $KL/r$, with $r$ the section's radius of gyration. A long, thin column has a high ratio and buckles elastically, as Euler's formula says. A short, thick one reaches the yield strength first. Between them the two failures mix, and an empirical curve such as [Johnson's](../solids/johnson_column.toml) joins them.

![Critical stress of a column against its slenderness ratio](../solids/figures/column_curve.svg)

## Why the margin is larger

The critical load is for a perfectly straight column loaded exactly along its axis. A real one is a little crooked and its load a little off center, so it bends from the start and fails below the ideal load. Failure is sudden and complete, with no warning. Columns are given larger factors of safety than members in tension for both reasons.
