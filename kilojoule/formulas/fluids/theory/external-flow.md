---
title: "External flow: drag, lift and boundary layers"
summary: The forces on a body that a fluid flows around, and the boundary layers they come from. Friction on flat plates, the drag of cylinders, spheres and bluff bodies, the lift of wings, and the pressure drop across tube banks.
builds_on: [drag-and-lift, boundary-layer, reynolds-number, laminar-and-turbulent-flow, internal-and-external-flow, bernoulli-equation]
---

# External flow: drag, lift and boundary layers

## Two ways a flow pushes on a body

A fluid flowing past a body acts on its surface through shear stress, which drags along the surface, and through pressure, which pushes on it. The part of the total force along the flow is the [drag](../../concepts/drag-and-lift.md), and the part across it is the lift. Both kinds of stress are set in the [boundary layer](../../concepts/boundary-layer.md), the thin layer against the surface where the fluid is slowed. On a slender body the layer stays attached, and the drag is nearly all friction. On a blunt one it separates and leaves a wide wake of slow, eddying fluid at low pressure, and the drag is nearly all the difference in pressure between front and back. So the shape decides which formulas apply, and the [Reynolds number](../../concepts/reynolds-number.md) decides the state of the boundary layer.

## A flat plate: friction alone

A thin plate along the flow has no front or back for pressure to act on, so its drag is friction. The boundary layer starts at the leading edge and thickens downstream, and the wall shear stress falls as it does. Where the Reynolds number on the distance from the edge passes about $5 \times 10^5$ the layer turns [turbulent](../../concepts/laminar-and-turbulent-flow.md), and the shear stress jumps. The formulas give a local friction coefficient $C_{f,x}$, for the stress at one place, and an average one over the length for the drag:

$$
F_D = \overline{C}_{f,L} \frac{\rho V^2}{2} L w
$$

for one side of a plate of length $L$ and width $w$. $V$ is the free-stream velocity, which the plate formulas write as $u_\infty$.

## Cylinders and spheres: the wake decides

On a blunt body the boundary layer can't follow the surface around the back, where the pressure rises. It separates, and the wake behind carries most of the drag. The drag coefficient then depends on where the layer separates, and so on the Reynolds number.

![Drag coefficients of a smooth sphere and a smooth cylinder against the Reynolds number](../figures/drag_curves.svg)

At very low Reynolds numbers the flow creeps around the body and $C_D$ falls as the Reynolds number rises. Over a wide middle range it's nearly constant. At a few hundred thousand the layer turns turbulent before it separates, holds on farther around the body, and $C_D$ drops sharply. Behind a cylinder the wake isn't steady: vortices shed from each side in turn, at a [frequency](../cylinder_vortex_shedding.toml) that can shake a structure.

## Wings: lift

A wing is shaped to keep its boundary layer attached while it turns the flow. Tilted at an angle of attack, it makes the flow faster over its upper surface than under its lower one, and the difference in pressure is lift.

![An airfoil at an angle of attack with its lift and drag, and a wing's planform with its span and area](../figures/wing.svg)

The lift coefficient rises in proportion to the angle until the flow separates from the upper surface and the wing stalls. A wing of finite span pays for its lift with an induced drag, which is least for a long, slender wing.

## Choosing a formula

| The body | Start with | Also |
|---|---|---|
| Any body: between a coefficient and a force | [Drag coefficient](../drag_coefficient.toml) | [lift coefficient](../lift_coefficient.toml), [friction coefficient](../skin_friction_coefficient.toml) |
| Flat plate, laminar over its whole length ($\mathrm{Re}_ L$ below about $5 \times 10^5$) | [Laminar, average friction](../flat_plate_laminar_friction_average.toml) | [local](../flat_plate_laminar_friction_local.toml), [layer thickness](../flat_plate_laminar_boundary_layer.toml) |
| Flat plate, turbulent over part of it | [Mixed boundary layer, average friction](../flat_plate_mixed_friction_average.toml) | [turbulent, local](../flat_plate_turbulent_friction_local.toml), [layer thickness](../flat_plate_turbulent_boundary_layer.toml), [rough plate](../rough_plate_friction.toml) |
| The velocity close to the wall under a turbulent layer | [Logarithmic law of the wall](../log_law_of_the_wall.toml) | the [friction velocity](../friction_velocity.toml) and the [distance in wall units](../wall_coordinate.toml) it is written in, the [viscous sublayer](../viscous_sublayer.toml), and [one formula for the whole layer](../spalding_law_of_the_wall.toml) |
| Sphere | [Sphere drag](../sphere_drag_coefficient.toml) | [Stokes' law](../stokes_drag.toml) in creeping flow |
| A sphere that falls or rises | [Terminal velocity](../terminal_velocity.toml) | [Stokes settling velocity](../stokes_settling_velocity.toml) for fine particles |
| Circular cylinder across the flow | [Cylinder drag](../cylinder_drag_coefficient.toml) | [vortex shedding frequency](../cylinder_vortex_shedding.toml), [elliptical cylinder](../khan_elliptical_cylinder_drag.toml) |
| Plate, disk, cube or other sharp-edged shape | [Bluff bodies](../bluff_body_drag_coefficient.toml) | |
| Wing | [Airfoil lift](../airfoil_lift_coefficient.toml) | [induced drag](../induced_drag_coefficient.toml) |
| Bank of tubes | [Tube bank pressure drop](../tube_bank_pressure_drop.toml) | its [maximum velocity](../tube_bank_maximum_velocity.toml), [friction factor](../tube_bank_friction_factor.toml) and [pitch correction](../tube_bank_pitch_correction.toml), a [compact exchanger core](../compact_core_pressure_drop.toml) |

Check which area a coefficient is built on: the frontal area for a blunt body, the planform area for a wing, the wetted area of one side for a plate. The sphere and cylinder formulas stop short of the drop in drag at a few hundred thousand, the drag crisis, and each warns outside its range. A plate's friction formulas give the drag of one side.

## Example: the wind on a lamp post

A lamp post is a steel tube 120 mm in diameter and 8 m tall. Wind at 10 °C blows across it at 20 m/s. How hard does the wind push on it, and how often does it shed vortices?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
air = kj.realfluid.Properties("air")
T_air = Quantity(10, "degC")
p_atm = Quantity(1, "atm")
D = Quantity(120, "mm")
L = Quantity(8, "m")
V_w = Quantity(20, "m/s")
```

The Reynolds number on the diameter gives the drag coefficient. The definition of the coefficient, solved for the force, then gives the drag on the post's frontal area, its diameter times its height.

```python
%%kilojoule
rho_air = air.rho(T=T_air, p=p_atm)
nu_air = air.nu(T=T_air, p=p_atm)
Re_D = kj.formulas.reynolds_number(V=V_w, D=D, nu=nu_air)
C_D = kj.formulas.cylinder_drag_coefficient(Re_D=Re_D)
A_f = (D*L).to("m^2")
F_D = kj.formulas.drag_coefficient.solved_for("F_D")(C_D=C_D, A_f=A_f, rho=rho_air, V=V_w).to("N")
f_s = kj.formulas.cylinder_vortex_shedding(Re_D=Re_D, V=V_w, D=D)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \rho }\left( T = T_{\mathrm{air}}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \rho }\left( T = 10\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(1.24{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0012}}}\right)\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \nu_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \nu }\left( T = T_{\mathrm{air}}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \nu }\left( T = 10\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(1.4{\color{gray}{20}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.071}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Reynolds number:
>
> $$
> \begin{aligned}
>   Re_{D} &=  \frac{  V_{w}  \cdot  D  }{ \nu_{\mathrm{air}} } \\
>     &= \frac{  20\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  120\ \mathrm{mm}  }{ 1.4{\color{gray}{20}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= \left(1.6{\color{gray}{90}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.085}}}\right)\times 10^{5}
> \end{aligned}
> $$
>
> where $V_{w}$ is the velocity, $D$ is the characteristic length (diameter), and $\nu_{\mathrm{air}}$ is the kinematic viscosity. For a tube, $V$ is the mean velocity and $D$ the diameter (the hydraulic diameter for other ducts); across a cylinder or sphere, $V$ is the free-stream velocity.
>
> Drag coefficient of a circular cylinder (White, 2006):<sup>†</sup>
>
> $$
> \begin{aligned}
>   C_{D} &=  1 + \frac{ 10 }{ {Re_{D}}^{\frac{ 2 }{ 3 }} } \\
>     &= 1 + \frac{ 10 }{ {\left(1.6{\color{gray}{90}}\times 10^{5} \right)}^{\frac{ 2 }{ 3 }} } \\
>     &= 1.003{\color{gray}{27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00011}}}
> \end{aligned}
> $$
>
> where $C_{D}$ is the drag coefficient, on the frontal area $D\thinspace L$; and $Re_{D}$ is the Reynolds number on the diameter. A curve fit of the measured drag: 1.10 at $\mathrm{Re}$ of 1000 and 1.00 at 100 000, where measured values run up to about 1.2. Above 200 000 the drag crisis takes it down to about 0.3. A cylinder of finite length has less drag, since flow passes around its ends.
>
> $$
> \begin{aligned}
>   A_{f} &=   D  \cdot  L \\
>     &= 120\ \mathrm{mm}  \cdot  8\ \mathrm{m} \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= 0.96\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> Drag coefficient, solved for $F_D$:
>
> $$
> \begin{aligned}
>   F_{D} &=  \frac{    A_{f}  \cdot  C_{D}   \cdot  {V_{w}}^{2}   \cdot  \rho_{\mathrm{air}}  }{ 2 } \\
>     &= \frac{    0.96\ \mathrm{m}^{2}  \cdot  1.003{\color{gray}{27}}   \cdot  {\left(20\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}   \cdot  1.24{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}  }{ 2 } \cdot \left( \frac{ 1\ \mathrm{N} }{ 1\ \mathrm{kg} \cdot \mathrm{m}/\mathrm{s}^{2} } \right) \\
>     &= \left(240{\color{gray}{.26}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \mathrm{N}
> \end{aligned}
> $$
>
> where $F_{D}$ is the drag force, $A_{f}$ is the frontal area, $C_{D}$ is the drag coefficient, $V_{w}$ is the free-stream velocity, and $\rho_{\mathrm{air}}$ is the fluid density. $A_f$ is the object's frontal area, its projection normal to the flow ($D\thinspace L$ for a cylinder in cross flow, $\pi\thinspace D^{2}/4$ for a sphere); $V$ is the free-stream velocity.
>
> Vortex shedding frequency of a cylinder (White, 2006):<sup>‡</sup>
>
> $$
> \begin{aligned}
>   f_{s} &=  \frac{   0.198  \cdot  \left(  1 - \frac{ 19.7 }{ Re_{D} }  \right)   \cdot  V_{w}  }{ D } \\
>     &= \frac{   0.198  \cdot  \left(  1 - \frac{ 19.7 }{ 1.6{\color{gray}{90}}\times 10^{5} }  \right)   \cdot  20\ \frac{\mathrm{m}}{\mathrm{s}}  }{ 120\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{Hz} \cdot \mathrm{mm} \cdot \mathrm{s} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(32.996{\color{gray}{15}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00019}}}\right)\ \mathrm{Hz}
> \end{aligned}
> $$
>
> where $f_{s}$ is the shedding frequency, of the pair of vortices; and $D$ is the diameter of the cylinder. A Strouhal number of about 0.2. The cylinder feels a sideways force at this frequency and a drag ripple at twice it; a structure whose natural frequency is near it can be shaken apart.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> No published uncertainty was found for Drag coefficient of a circular cylinder.</small><br>
> <small><sup>‡</sup> No published uncertainty was found for Vortex shedding frequency of a cylinder.</small>
<!-- kj:end -->

At a Reynolds number of $1.7 \times 10^5$ a cylinder's drag coefficient is close to 1, so the wind pushes on the post with about 240 N, the weight of 24 kg. The post is also just short of the drag crisis, the sharp drop in the coefficient. A rougher surface or a little more wind would take it past, so a drag worked out with a coefficient of 1 is on the safe side. Vortices leave each side 33 times a second, and a designer would check that the post has no natural frequency near that.

## Where to go from here

- The heat transfer from the same shapes, through the same boundary layers: [External forced convection](../../heat_transfer/theory/external-convection.md).
- The layer next to the wall in wall units, with kiloJoule's tool for it: [The velocity near a wall](../../../../docs/wall.md).
- The flow outside the boundary layer, and how circulation gives lift: [Potential flow](potential-flow.md).
- Boundary layers that meet and fill a pipe: [Flow in pipes and ducts](pipe-flow.md).
- Bodies in flows fast enough for shock waves: [Compressible flow](compressible.md).
- kiloJoule's panel method, which finds the pressure and the lift on an airfoil of any shape: [Flow fields and potential flow](../../../../docs/flow.md).
