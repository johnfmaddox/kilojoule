---
title: Streamlines and the stream function
summary: A streamline is a line that has the direction of the flow at each of its points. The stream function is constant along each streamline, and the velocity potential is its partner in a flow without vorticity, called a potential flow.
group: Fluid flow
symbol: psi
terms: [streamline, stream function, velocity potential, potential flow, pathline, streakline]
applies_to: [flow=potential]
formulas: [fluids.streamline_slope, fluids.stream_function, fluids.velocity_potential]
builds_on: [conservation-of-mass, vorticity-and-circulation]
---

# Streamlines and the stream function

## Streamlines

A streamline is a line drawn in a flow so that the velocity at each of its points lies along it. With velocity components $u$ and $v$, its [slope](../fluids/streamline_slope.toml) is $dy/dx = v/u$. No fluid crosses a streamline, so two of them bound the flow between them as the walls of a channel would. Where they draw together the fluid has to speed up.

In a steady flow, a streamline is also the path that a particle follows, called a pathline, and the line that a thread of dye marks, called a streakline. In a flow that changes with time the three differ.

![Two streamlines that draw together, with the flow between them equal to the difference of their stream functions](../fluids/figures/stream_function_flow.svg)

## The stream function

For a plane flow of constant density, one function of position can stand for both components of the velocity. The [stream function](../fluids/stream_function.toml) $\psi$ is defined by

$$
u = \frac{\partial \psi}{\partial y}, \qquad v = -\frac{\partial \psi}{\partial x}
$$

Any velocity made this way [conserves mass](conservation-of-mass.md), whatever the function is. $\psi$ keeps one value along each streamline, so its contours are a picture of the flow. And the difference of its values on two streamlines is the volume [flow rate between them](../fluids/stream_function_flow_rate.toml), for each unit of depth.

## The velocity potential, and potential flow

A flow whose fluid doesn't turn as it moves, one with no [vorticity](vorticity-and-circulation.md), has a second function. The velocity is the gradient of the [velocity potential](../fluids/velocity_potential.toml) $\phi$: $u = \partial\phi/\partial x$ and $v = \partial\phi/\partial y$. Lines of constant $\phi$ cross the streamlines at right angles.

A flow of constant density that has a potential is called a potential flow. Its potential satisfies [Laplace's equation](../fluids/laplace_equation.toml), which is linear, so simple potential flows can be added to make others. A formula marked `potential` assumes such a flow: no friction and no vorticity. That describes the flow around a body outside its [boundary layer](boundary-layer.md) and wake. The topic page is [Potential flow](../fluids/theory/potential-flow.md).
