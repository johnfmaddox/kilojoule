---
title: Conduction shape factor
summary: A length S that holds everything about the geometry of a two- or three-dimensional conduction problem, so that the steady heat rate between two surfaces at fixed temperatures is q = S k times their temperature difference.
group: Conduction
symbol: S
terms: [conduction shape factor]
formulas: [heat_transfer.shape_factor_heat_rate, heat_transfer.conduction_shape_factor, heat_transfer.shape_factor_resistance]
builds_on: [thermal-resistance, fouriers-law]
---

# Conduction shape factor

## What it is

Think of a hot pipe buried in the ground. Heat spreads from it in every direction and bends toward the surface, so no wall formula fits. But if the pipe is at one temperature $T_1$ and the ground's surface at another, $T_2$, with a steady state and a constant [thermal conductivity](fouriers-law.md) $k$ between them, the pattern of the heat flow depends only on the geometry. Doubling $k$ or the temperature difference doubles the heat rate and changes nothing else. So the heat rate can be written

$$
q = S k (T_1 - T_2)
$$

and the conduction shape factor $S$, in metres, is the part that depends on the geometry alone.

![Standard arrangements with known shape factors: buried spheres and cylinders, cylinders in solids, edges and corners of walls, a square channel](../heat_transfer/figures/shape_factors.svg)

## The walls are special cases

One-dimensional walls have shape factors too: $A/L$ for a plane wall, $2\pi L/\ln(r_2/r_1)$ for a cylindrical one and $4\pi r_1 r_2/(r_2 - r_1)$ for a spherical one. In general a shape factor is a [thermal resistance](thermal-resistance.md) written another way,

$$
R_t = \frac{1}{S k}
$$

so a two-dimensional part of a problem goes into a circuit like any other: the soil around a buried pipe in series with the pipe's insulation and the convection inside it.

## Using one

Find the arrangement in the [catalog](../heat_transfer/conduction_shape_factor.toml) and check its conditions. Both surfaces have to be at uniform temperatures. The dimensions have to be as the figure shows them: a cylinder much longer than its diameter, a buried object deep enough. $k$ is the conductivity of the medium between the surfaces. Some of the formulas are exact solutions, and others are fits good to a few percent.

An object deep inside a large medium, with nothing else near it, is handled the same way through a [dimensionless conduction heat rate](../heat_transfer/infinite_medium_conduction.toml). For an arrangement that isn't in the catalog, the [finite-difference method](finite-difference-method.md) solves the temperature field directly. [Conduction in two and three dimensions](../heat_transfer/theory/multidimensional-conduction.md) has an example of both.

In older books on radiation, "shape factor" means something else: the [view factor](view-factor.md) between two surfaces.
