---
title: Statically indeterminate members
summary: A member or structure with more supports or parts than equilibrium needs, so that statics alone can't give its forces. The missing equations come from how the parts deform and the fact that they must still fit together.
group: Solid mechanics
symbol: R
terms: [statically indeterminate, compatibility]
formulas: [solids.fixed_bar_reaction, solids.parallel_members_load]
builds_on: [internal-forces, hookes-law]
---

# Statically indeterminate members

## More unknowns than equations

Equilibrium gives a fixed number of equations: three for a body in a plane. A beam on a pin and a roller has three unknown reactions, and statics finds them. Build both ends of the beam into walls and there are more unknowns than equations. Any set of reactions that balances the load satisfies statics, and there are endlessly many. Such a member is statically indeterminate, and the extra supports are called redundant.

The same happens inside a structure: two rods of different materials that share one load, or a bar held between two walls with a force along it.

![Two members side by side that share a load, and a bar held at both ends with a force along it](../solids/figures/indeterminate_bars.svg)

## The missing equation is about fit

The real reactions are the ones for which the deformed parts still fit together and fit the supports. This condition is called compatibility. A bar held between two walls can't change its total length. Two rods joined to the same rigid plate stretch by the same amount. A beam's deflection is zero at a support.

Solving such a problem takes three kinds of statement together:

1. **Equilibrium**, from statics.
2. **Compatibility**, a statement about deformations.
3. **How force and deformation are related** for each part, from [Hooke's law](hookes-law.md): a bar stretches by $PL/(AE)$.

Put the third into the second and the result is an extra equation in the forces.

## What follows

- **Stiffer parts take more load.** Two members side by side [share a load](../solids/parallel_members_load.toml) in proportion to their stiffnesses, $AE$ for bars of equal length.
- **Temperature causes stress.** A free bar that warms just gets longer. One held between walls can't, and the walls press on it: see [thermal expansion](thermal-expansion.md). The same goes for a support that settles or a part made a little too long.
- **The material now matters.** In a determinate member the forces don't depend on the modulus of elasticity or the section. Here they do.

A common way to work a problem is [superposition](superposition.md): take away the redundant support, find the deflection there from the loads, and then find the force that brings that point back. In kiloJoule, [`kj.beams`](../../../docs/beams.md) solves beams with any supports this way, by one set of linear equations.
