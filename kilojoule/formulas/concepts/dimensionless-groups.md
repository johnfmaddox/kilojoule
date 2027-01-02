---
title: Dimensionless groups
summary: Combinations of a problem's quantities in which the units cancel, such as the Reynolds number. A few of them stand for all the variables of a problem, and two cases with the same values behave alike whatever their size, speed and fluid.
group: Foundations
terms: [dimensionless group, dimensionless number, dimensionless parameter, dimensional analysis, dynamic similarity, Buckingham pi theorem]
formulas: [fluids.buckingham_pi_theorem]
---

# Dimensionless groups

## What one is

A dimensionless group is a combination of the quantities in a problem whose units cancel. The best known is the [Reynolds number](reynolds-number.md), $\rho V L/\mu$: a density, a velocity, a length and a viscosity, multiplied and divided so that nothing is left but a number. Its value is the same in any system of units.

Most groups are the ratio of two effects that compete in the problem, and the value says which one wins. A flow with a Reynolds number well below 1 is ruled by viscosity, and one with a Reynolds number of a million by inertia.

## Why problems are written with them

The drag on a sphere depends on its diameter, its speed, and the fluid's density and viscosity. That's four variables, and a table of results would need four dimensions. Written without dimensions, the same results are one curve: a [drag coefficient](drag-and-lift.md) against a Reynolds number.

The same is true of any problem. A relation among $n$ quantities whose units are built from $k$ basic dimensions (mass, length, time, temperature) can be written among $n - k$ dimensionless groups. This is the [Buckingham pi theorem](../fluids/buckingham_pi_theorem.toml), and finding the groups is called dimensional analysis, which kiloJoule can do from a list of a problem's variables ([Dimensional analysis](../../../docs/dimensional.md)).

## Similarity

Two cases of the same shape with the same values of the groups are similar: they have the same pattern of flow and temperature, and the same dimensionless results. So a model in a wind tunnel can stand in for an aircraft, and a [correlation](laws-models-and-correlations.md) fitted to measurements in air can be used for water, as long as the groups stay inside the range that was measured.

## The groups you'll meet

| Group | Compares | Where |
|---|---|---|
| [Reynolds number](reynolds-number.md), Re | inertia with viscous forces | every forced flow |
| [Prandtl number](prandtl-number.md), Pr | how fast momentum diffuses with how fast heat does | convection |
| [Nusselt number](nusselt-number.md), Nu | convection with conduction across the same fluid | convection |
| [Grashof and Rayleigh numbers](rayleigh-number.md), Gr and Ra | buoyancy with viscous forces | free convection |
| [Biot number](biot-number.md), Bi | the resistance to conduction inside a solid with the resistance at its surface | transient conduction |
| [Fourier number](fourier-number.md), Fo | the time passed with the time heat takes to diffuse through a body | transient conduction |
| [Mach number](mach-number.md), Ma | the flow's speed with the speed of sound | compressible flow |
| [Froude number](froude-number.md), Fr | inertia with gravity | open channels |
| [Schmidt](schmidt-number.md) and [Sherwood](sherwood-number.md) numbers, Sc and Sh | what Pr and Nu compare, with a species diffusing in place of heat | mass transfer |
| [Lewis number](lewis-number.md), Le | how fast heat diffuses with how fast a species does | heat and mass transfer together |

The [Peclet](peclet-number.md), [Stanton](stanton-number.md) and [Jakob](jakob-number.md) numbers have pages of their own too. A group's subscript says which length it's built on, and two values built on different lengths can't be compared.
