---
title: Vorticity and circulation
summary: Vorticity is the local spin of a fluid, twice the rate at which a small element of it turns. Circulation is the vorticity added up over the area inside a closed curve. A flow with no vorticity anywhere is called irrotational.
group: Fluid flow
terms: [vorticity, circulation, irrotational, free vortex, Kutta-Joukowski, Kutta–Joukowski]
applies_to: [flow=kinematics]
formulas: [fluids.vorticity, fluids.circulation]
builds_on: [viscosity]
---

# Vorticity and circulation

## The motion of a fluid element

Kinematics describes how a fluid moves, before asking what forces move it. A formula marked `kinematics` works on a velocity field: it gives the acceleration, the vorticity, the stream function or another quantity found from the field and its derivatives. Follow a small square of fluid for a moment. It is carried along, and meanwhile it can stretch, shear and turn. Each of these has a rate, found from the derivatives of the velocity, and vorticity is the measure of the turning.

![A fluid element moves, stretches, shears and turns](../fluids/figures/fluid_element.svg)

## Vorticity

In a plane flow with velocity components $u$ and $v$, the [vorticity](../fluids/vorticity.toml) is

$$
\omega_z = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}
$$

It is twice the rate at which the element turns, counted positive counterclockwise, and it is the curl of the velocity. It describes the fluid's own spin, not the shape of its path. A shear flow along straight lines has vorticity, because its faster layers overtake its slower ones. A free vortex, whose speed falls as $1/r$ around a center, has none outside that center: its fluid goes around in circles without turning, as a cabin on a Ferris wheel does. A fluid that spins like a solid body has the vorticity $2\Omega$ everywhere, twice its rate of rotation.

## Circulation

The [circulation](../fluids/circulation.toml) $\Gamma$ around a closed curve is the velocity's component along the curve, added up around it, counterclockwise. It equals the vorticity added up over the area inside, so it measures the total spin that the curve holds. It is zero around any curve in a flow without vorticity, unless the curve goes around a vortex or a body. The lift on a body in a stream is in proportion to the circulation around it, $\rho U \Gamma$ for each unit of the body's length across the stream: the [Kutta–Joukowski theorem](../fluids/kutta_joukowski_lift.toml).

## Irrotational flow

A flow with no vorticity anywhere is irrotational. Such a flow has a [velocity potential](streamlines-and-stream-function.md), which makes it far easier to solve. Most flows start that way: a uniform stream has none. Vorticity is made at solid surfaces, where [viscosity](viscosity.md) holds the fluid to the wall, and it stays in the boundary layers and wakes that the surfaces shed. Outside those, the flow remains irrotational.
