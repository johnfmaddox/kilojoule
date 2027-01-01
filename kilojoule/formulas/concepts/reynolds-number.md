---
title: Reynolds number
summary: The ratio of inertia to viscous forces in a flow. A small one means smooth, laminar flow; a large one, turbulence.
group: Dimensionless groups
symbol: Re
terms: [Reynolds number]
formulas: [fluids.reynolds_number]
builds_on: [viscosity, dimensionless-groups]
---

# Reynolds number

## What it compares

A moving fluid has inertia: it tends to keep going. It also has [viscosity](viscosity.md), which smooths out differences in velocity. The Reynolds number is the ratio of the two effects:

$$
\mathrm{Re}_L = \frac{\rho V L}{\mu} = \frac{V L}{\nu}
$$

$V$ is a velocity that characterizes the flow, $L$ a length, $\rho$ the density, $\mu$ the dynamic viscosity and $\nu = \mu/\rho$ the kinematic viscosity. The number has no units, so it's the same in any system of units.

## Which length and which velocity

The subscript says which length the number is built on, and the choice is a convention for each kind of flow:

| Flow | Length | Velocity |
|---|---|---|
| Along a flat plate | distance from the leading edge, $x$, or the plate's length $L$ | free stream |
| Across a cylinder or sphere | diameter $D$ | free stream |
| In a tube | diameter $D$ | mean over the cross section |
| In a duct that isn't round | hydraulic diameter $D_h$ | mean over the cross section |

A correlation always says which one it means. Two Reynolds numbers built on different lengths can't be compared.

## What it tells you

At a small Reynolds number viscosity wins: a disturbance is damped out and the flow is laminar, in smooth layers. At a large one inertia wins: disturbances grow and the flow turns [turbulent](laminar-and-turbulent-flow.md). The change comes at a critical value that depends on the geometry: about 2300 in a tube, about $5 \times 10^5$ along a smooth flat plate.

Two flows of the same shape with the same Reynolds number have the same pattern, whatever the fluid, size and speed. That's why a model in a wind tunnel can stand in for the real thing, and why drag coefficients, friction factors and Nusselt numbers are all reported as functions of it.
