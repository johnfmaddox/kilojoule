---
title: No-slip condition
summary: A fluid in contact with a solid surface has the surface's velocity. It sticks to the surface and doesn't slide along it, so at a wall at rest the fluid is at rest.
group: Fluid flow
terms: [no-slip condition, no slip]
builds_on: [viscosity]
---

# No-slip condition

## What it says

The layer of fluid that touches a solid surface moves with the surface. Against a pipe wall or a wing seen from the wing, its velocity is zero. Against a sliding plate or a turning shaft, it is the plate's or the shaft's. This is an observation, not something derived: it holds for ordinary liquids and gases on every kind of surface, rough or smooth.

Two conditions meet at a wall, and only one of them is this. That no fluid passes through the wall is true of any fluid. That none slides along it is the no-slip condition, and it is the work of [viscosity](viscosity.md).

![The velocity above a wall in a real fluid, zero at the wall and rising to the stream's speed, beside that in a fluid with no viscosity, which slips along the wall at the stream's speed](figures/no_slip_profile.svg)

## What follows from it

A little way from the wall the fluid moves at the speed of the stream, and at the wall it doesn't move, so near every surface there is a layer in which the velocity changes steeply: the [boundary layer](boundary-layer.md). The velocity gradient at the wall, times the viscosity, is the shear stress on the wall, which is the friction in a pipe and the friction drag on a body.

Heat transfer rests on it too. The fluid at the wall is at rest, so heat can leave the wall only by conduction through that fluid, and the [convection coefficient](convection-coefficient.md) is set by how thin the layer next to the wall is.

A model that leaves viscosity out, such as [potential flow](../fluids/theory/potential-flow.md), lets the fluid slide along a surface. That is why it gives the pressure on a body well and its friction not at all.

![Velocity profiles of laminar flows between walls: zero at each fixed wall, and the plate's speed at a sliding plate](../fluids/figures/laminar_flows.svg)

## Where it fails

In a gas so thin, or a passage so small, that the distance a molecule travels between collisions, its mean free path, is no longer tiny beside the size of the flow, the gas does slide along the wall. The [Knudsen number](../fluids/knudsen_number.toml) says when: slip begins to show at about 0.001. Flows in micrometer channels and at very high altitude are the usual cases.
