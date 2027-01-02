---
title: Boundary layer
summary: The thin layer of fluid against a surface in which the velocity, and the temperature, change from the surface's values to the free stream's.
group: Fluid flow
symbol: delta
terms: [boundary layer, velocity boundary layer, thermal boundary layer]
builds_on: [no-slip-condition, viscosity]
---

# Boundary layer

## Where the fluid feels the surface

Fluid touching a surface doesn't slide along it: it has the surface's velocity, which for a surface at rest is zero. This is the [no-slip condition](no-slip-condition.md). A little way out, the fluid moves at the free-stream velocity. The layer in between, where [viscosity](viscosity.md) slows the fluid, is the velocity boundary layer. Its thickness $\delta$ is usually taken as the distance at which the velocity reaches 99 percent of the free stream's.

![A boundary layer growing along a flat plate](../heat_transfer/figures/flat_plate.svg)

Outside the layer, the surface might as well not be there, and the flow can be treated as having no viscosity at all. Inside it are the whole of the friction on the surface and, as below, the whole of the resistance to heat transfer. That split, due to Prandtl in 1904, is what makes most flow problems solvable.

## The thermal boundary layer

When the surface and the fluid are at different temperatures, the same thing happens to the temperature. The fluid at the surface is at $T_s$, the fluid far away is at $T_\infty$, and the change takes place in a thermal boundary layer of thickness $\delta_t$. The [Prandtl number](prandtl-number.md) sets $\delta_t$ against $\delta$.

At the surface itself the fluid is at rest, so heat leaves the surface by conduction through the fluid. The thinner the thermal layer, the steeper the temperature gradient there and the larger the [convection coefficient](convection-coefficient.md): roughly $h \approx k/\delta_t$.

## How it grows

Along a flat plate the layer starts with no thickness at the leading edge and grows downstream, as $x^{1/2}$ while it's laminar. So the friction and the heat transfer are greatest at the leading edge and fall along the plate. Where the [Reynolds number](reynolds-number.md) on $x$ reaches about $5 \times 10^5$ the layer turns [turbulent](laminar-and-turbulent-flow.md): it thickens faster, but the mixing brings fast, free-stream fluid close to the surface, and both friction and heat transfer jump.

On a curved body the layer may not stay attached. Where the pressure rises along the surface, on the back of a cylinder for example, the slow fluid near the wall is brought to rest and the layer separates, leaving a wake.

In a tube the layers from the walls grow until they meet at the centre. From there on the flow is [fully developed](fully-developed-flow.md).
