---
title: Drag and lift
summary: The force of a flow on a body, split into drag along the flow and lift across it. Each is reported as a coefficient, the force over the flow's dynamic pressure times an area of the body.
group: Fluid flow
terms: [drag coefficient, lift coefficient, drag force, lift force, form drag, pressure drag, friction drag, skin friction coefficient, skin friction, friction coefficient, drag crisis, induced drag, planform area, angle of attack, stall]
formulas: [fluids.drag_coefficient, fluids.lift_coefficient, fluids.skin_friction_coefficient]
builds_on: [boundary-layer, reynolds-number, bernoulli-equation, dimensionless-groups]
---

# Drag and lift

## Two forces, two coefficients

A flow acts on a body's surface in two ways: pressure pushes on it, and shear stress, the friction of the fluid sliding past, drags along it. Added up over the surface, the force has a part along the free stream, the undisturbed flow far from the body, which is the drag $F_D$, and a part across it, the lift $F_L$. Both are reported without dimensions, as the force over the dynamic pressure $\rho V^2/2$ times an area:

$$
C_D = \frac{F_D}{\frac{1}{2} \rho V^2 A_f} \qquad C_L = \frac{F_L}{\frac{1}{2} \rho V^2 A_p}
$$

Which area is a convention: the frontal area $A_f$ for a blunt body, the outline it shows the flow, and the planform area $A_p$ for a wing, its outline seen from above.

## Friction drag and form drag

Friction drag is the shear stress at the wall, added up. At one place it's the skin friction coefficient $C_f = \tau_s/(\rho V^2/2)$, which the [boundary layer](boundary-layer.md) sets, and which in a pipe is called the Fanning [friction factor](friction-factor.md). Form drag, or pressure drag, comes from the wake, the slow, eddying fluid behind a body where the boundary layer has separated: the pressure there is lower than on the front.

| Body | Its drag is mostly | $C_D$ |
|---|---|---|
| Flat plate along the flow | friction | a few thousandths, on the plate's area |
| Streamlined body | both | about 0.04 |
| Sphere | form | 0.4 to 0.5 |
| Long cylinder across the flow | form | 1 to 1.2 |
| Long flat plate across the flow | form | 2.0 |

![A streamlined body and a flat plate across the stream, of the same height: the flow stays attached to the streamlined body and leaves a thin wake, but separates at the plate's edges and leaves a wide wake with eddies in it](figures/wakes.svg)

## The Reynolds number and the drag crisis

For one shape, $C_D$ depends on the [Reynolds number](reynolds-number.md).

![Drag coefficients of a smooth sphere and a smooth cylinder against the Reynolds number](../fluids/figures/drag_curves.svg)

In creeping flow, at Reynolds numbers below about 1, the drag is all viscous: for a sphere $C_D = 24/\mathrm{Re}_ D$, which is [Stokes' law](../fluids/stokes_drag.toml). From about $10^3$ to $2 \times 10^5$ the wake is set and $C_D$ hardly changes, which is the range of the table. Then the boundary layer turns [turbulent](laminar-and-turbulent-flow.md) before it separates and holds on farther around the body. The wake narrows, and $C_D$ drops to a fraction of its value: the drag crisis. A body with sharp edges has none, because its edges fix where the flow separates.

## Lift and its price

A wing meets the flow at an angle of attack, the angle between the free stream and the line from its leading edge to its trailing edge. The flow speeds up over the top, where the pressure falls, and leaves turned downward. $C_L$ rises by [about 0.11 for each degree](../fluids/airfoil_lift_coefficient.toml), up to 1.2 to 1.6. There the flow separates from the upper surface and the lift falls away: the wing stalls. A wing of finite span also trails a vortex from each tip, and the energy in them is paid for as [induced drag](../fluids/induced_drag_coefficient.toml), which grows as $C_L^2$.
