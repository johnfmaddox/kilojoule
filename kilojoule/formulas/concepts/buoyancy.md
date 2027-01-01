---
title: Buoyancy
summary: The upward force of a fluid on a body in it, equal to the weight of the fluid the body displaces. It exists because pressure rises with depth, so the fluid pushes harder on the underside of the body than on its top.
group: Fluid flow
symbol: F_B
terms: [buoyancy, buoyant force, "Archimedes' principle", center of buoyancy, metacenter, metacentric height]
formulas: [fluids.buoyant_force, fluids.metacentric_height]
builds_on: [hydrostatic-pressure]
---

# Buoyancy

## Archimedes' principle

In a fluid at rest the pressure rises with depth ([hydrostatic pressure](hydrostatic-pressure.md)). The underside of a body in the fluid is deeper than its top, so the fluid pushes up on it harder than it pushes down. Added up over the whole surface, the difference is an upward force, the [buoyant force](../fluids/buoyant_force.toml), equal to the weight of the fluid that the body displaces:

$$
F_B = \rho g V_d
$$

Here $\rho$ is the density of the fluid, not of the body, and $V_d$ is the volume of fluid displaced. The force acts through the center of that volume, called the center of buoyancy. It doesn't depend on what the body is made of, or on how deep it is in a fluid of constant density.

![A floating body with its buoyant force, center of buoyancy, center of gravity and metacenter](../fluids/figures/floating_body.svg)

## Sink, float or hover

Compare the buoyant force with the body's weight. A body denser than the fluid sinks, and what it seems to weigh in the fluid is its weight less the buoyant force. A body less dense than the fluid rises to the surface and floats, with just enough of it under the surface to displace its own weight. The fraction under the surface is then the body's density over the fluid's: about nine tenths for ice in water. The difference of the two densities is what drives a settling particle or a rising bubble, which is why it appears in the formula for a particle's [terminal velocity](../fluids/terminal_velocity.toml), the steady speed at which it settles.

## Floating upright

A floating body is stable if, when it tilts a little, the buoyant force moves sideways far enough to turn it back. The point where the line of the shifted force crosses the body's centerline is the metacenter. The body rights itself when the metacenter is above the center of gravity, that is, when the [metacentric height](../fluids/metacentric_height.toml) is positive. A wide waterline gives a high metacenter. A body that is wholly under the surface, such as a submarine or a balloon, is stable only with its center of gravity below its center of buoyancy.

## Buoyancy inside a fluid

The same force acts on a parcel of the fluid itself that is lighter than what surrounds it. Fluid warmed at a hot surface expands and rises, and cooler fluid takes its place. This flow is [free convection](forced-and-free-convection.md), and the [Grashof and Rayleigh numbers](rayleigh-number.md) measure buoyancy against the viscous forces that oppose it.
