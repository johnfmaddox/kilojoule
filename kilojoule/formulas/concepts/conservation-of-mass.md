---
title: Conservation of mass
summary: Mass is neither created nor destroyed, so the mass inside a region changes only by what flows in and out. In steady flow, the mass flow rate in equals the mass flow rate out.
group: Foundations
terms: [conservation of mass, continuity equation, continuity, mass balance, incompressible]
formulas: [fluids.continuity_incompressible, fluids.continuity_incompressible_polar]
builds_on: [system-and-control-volume, steady-state]
---

# Conservation of mass

## The principle

A fixed quantity of matter keeps its mass whatever happens to it. Most problems look instead at a region that fluid flows through, a [control volume](system-and-control-volume.md), and there the principle is a balance. The mass inside changes at the rate at which mass flows in, less the rate at which it flows out:

$$
\frac{dm_{\mathrm{cv}}}{dt} = \sum \dot{m}_{\mathrm{in}} - \sum \dot{m}_{\mathrm{out}}
$$

Each $\dot{m}$ is a [mass flow rate](mass-flow-rate.md), in kg/s: the density times the mean velocity times the area of the opening, $\rho V A$.

## Steady flow

In a [steady](steady-state.md) flow nothing builds up inside, so what flows in flows out. For a duct with one inlet and one outlet,

$$
\rho_1 V_1 A_1 = \rho_2 V_2 A_2
$$

This is the continuity equation in its most used form. It is the first equation of almost every flow problem, because it ties the velocities at different sections together before any force or energy is considered.

## Incompressible flow

A flow is called incompressible when its density stays the same throughout. Liquids flow that way, and so do gases at speeds below about a third of the speed of sound, as long as they aren't heated much. The densities then cancel, and the volume flow rate is conserved as well: $V_1 A_1 = V_2 A_2$. Where a duct narrows, the flow speeds up in proportion. A gas that is heated, or that moves fast enough to be compressed, keeps its mass flow rate but not its volume flow rate.

## At a point

Applied to a vanishingly small region, the same balance becomes a condition on the velocity field. For a plane flow of constant density with velocity components $u$ and $v$,

$$
\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0
$$

The two terms are the rates at which a fluid element stretches along $x$ and along $y$: what it gains one way it must lose the other, so that its volume stays the same. This is [continuity at a point](../fluids/continuity_incompressible.toml). A velocity field that satisfies it has a [stream function](streamlines-and-stream-function.md).
