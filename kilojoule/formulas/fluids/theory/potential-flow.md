---
title: Potential flow
summary: The flow of a fluid without friction and without vorticity. A uniform stream, sources, vortices and doublets add up to the flow around a half body, an oval, a cylinder and a wing, and give the pressure on them and their lift, but not their drag.
builds_on: [streamlines-and-stream-function, vorticity-and-circulation, bernoulli-equation, boundary-layer, drag-and-lift]
---

# Potential flow

## A flow without friction or turning

At a high [Reynolds number](../../concepts/reynolds-number.md), viscosity acts only in the thin [boundary layer](../../concepts/boundary-layer.md) on a body and in its wake, the disturbed flow that trails behind it. Everywhere else the fluid moves as if it had no friction. A stream that arrives without [vorticity](../../concepts/vorticity-and-circulation.md), as a uniform stream does, then can't acquire any. Such a flow is called irrotational, and its velocity is the gradient of one function, the [velocity potential](../../concepts/streamlines-and-stream-function.md) $\phi$. With constant density, conservation of mass turns into Laplace's equation for it:

$$
\frac{\partial^2 \phi}{\partial x^2} + \frac{\partial^2 \phi}{\partial y^2} = 0
$$

A flow that obeys it is a potential flow. In a plane potential flow the stream function $\psi$, which is constant along each streamline, obeys the same equation.

## Simple flows that add

Laplace's equation is linear: the sum of two solutions is a solution too. So a complicated flow can be built by adding simple ones, and their velocities add with them. Four simple flows do most of the work.

| Flow | Stream function | What the fluid does |
|---|---|---|
| Uniform stream of speed $U$ | $U y$ | moves at one velocity everywhere |
| Line source of strength $m$ | $m \theta / 2\pi$ | leaves a point along rays, at the speed $m / 2\pi r$ |
| Free vortex of circulation $\Gamma$ | $-(\Gamma / 2\pi) \ln r$ | circles a point, at the speed $\Gamma / 2\pi r$ |
| Doublet of strength $K$ | $-K \sin\theta / r$ | leaves a point and returns to it: a source and a sink brought together |

A sink is a source of negative strength. Here $r$ and $\theta$ are the distance and the angle from the point.

## Bodies made of streamlines

No fluid crosses a streamline, and a fluid without friction slides freely along a wall. So any streamline of a potential flow can be replaced by a solid surface, and the flow outside it stays as it was. This is how a body appears in the sum. A source in a uniform stream pushes the stream aside. The two velocities cancel at a stagnation point ahead of the source, and the streamline through that point parts the stream's fluid from the source's: it is the surface of a half body. A sink placed downstream takes the source's fluid back and closes the body into an oval. A doublet in a stream makes a circular cylinder.

![A uniform stream and a source make the flow around a half body, which begins at the stagnation point a distance b ahead of the source](../figures/half_body.svg)

## Pressure, lift and what is missing

With the velocity known, [Bernoulli's equation](../../concepts/bernoulli-equation.md) gives the pressure on the body. Written as a pressure coefficient, the pressure above the stream's over the stream's dynamic pressure $\rho U^2/2$, it is $C_p = 1 - (V/U)^2$ where the speed is $V$ in a stream of speed $U$. On a cylinder the pressures on the front and on the back come out equal, so a potential flow has no [drag](../../concepts/drag-and-lift.md). In a real flow the boundary layer breaks away from the back and leaves a wake at low pressure, and that is most of the drag. Lift does come out. A vortex added at the cylinder's center gives the flow a circulation $\Gamma$, a net turning around the body, and the force across the stream is then $\rho U \Gamma$ for each unit of the body's length: the Kutta–Joukowski theorem.

![Potential flow around a cylinder without circulation, and with a clockwise circulation, which gives it lift](../figures/cylinder_flow.svg)

## Choosing a formula

| The flow | Formulas |
|---|---|
| A uniform stream | [stream function](../uniform_flow_stream_function.toml), [potential](../uniform_flow_potential.toml) |
| A line source or sink | [velocity](../source_velocity.toml), [stream function](../source_stream_function.toml), [potential](../source_potential.toml) |
| A free vortex | [velocity](../vortex_velocity.toml), [stream function](../vortex_stream_function.toml), [potential](../vortex_potential.toml) |
| A doublet | [stream function](../doublet_stream_function.toml), [potential](../doublet_potential.toml) |
| A flow in a corner, or toward a wall | [stream function](../corner_flow_stream_function.toml), [potential](../corner_flow_potential.toml) |
| A stream that meets a rounded nose | Half body: [stagnation point](../rankine_half_body_stagnation.toml), [surface](../rankine_half_body_surface.toml), [speed](../rankine_half_body_speed.toml) |
| A stream around a closed oval | Rankine oval: [half length](../rankine_oval_half_length.toml), [half width](../rankine_oval_half_width.toml) |
| A stream around a circular cylinder | [stream function](../cylinder_stream_function.toml), [velocity on the surface](../cylinder_surface_velocity.toml), [pressure on the surface](../cylinder_pressure_coefficient.toml), [radius from the doublet](../doublet_cylinder_radius.toml) |
| A cylinder with circulation, or any body that lifts | [Kutta–Joukowski lift](../kutta_joukowski_lift.toml), [stagnation points](../cylinder_stagnation_angle.toml), [lift coefficient from the circulation](../circulation_lift_coefficient.toml) |
| A stream around a sphere | [velocity on the surface](../sphere_surface_velocity.toml), [pressure on the surface](../sphere_pressure_coefficient.toml), [point source](../point_source_velocity.toml) |
| A vortex near a wall | [Vortex beside a wall](../vortex_near_wall_speed.toml) |
| A body of any outline | [source panel](../source_panel_velocity.toml), [vortex panel](../vortex_panel_velocity.toml) |

These formulas are for a plane flow, so a source's strength, a circulation and a lift are each for a unit of depth. Mind the signs: angles are measured from the downstream direction, and a circulation is positive counterclockwise, so a body that is lifted toward $+y$ by a stream along $+x$ has a negative one. Trust the results where a real flow follows the surface: over the front of a body, and around a streamlined shape. Behind a blunt body the real flow breaks away from the surface, and the measured values of [External flow](external-flow.md) take over.

## Example: wind over the edge of a plateau

Level ground rises smoothly to a plateau 60 m higher. The rise has about the shape of the upper half of a half body, with the ground ahead of it as the streamline that leads to the stagnation point. A steady wind of 15 m/s blows from the plain toward the plateau. How far ahead of the source does the slope begin? At the point of the slope straight above the source, how fast is the wind, and how much lower is the pressure than in the wind far away at the same height?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
air = kj.realfluid.Properties("air")
U = Quantity(15, "m/s")
H_plateau = Quantity(60, "m")
theta_1 = Quantity(90, "deg")
T_air = Quantity(10, "degC")
p_atm = Quantity(1, "atm")
```

Far downstream the half body's full width is $m/U$, and the plateau's height is half of that, which gives the source's strength. The three half-body formulas then give the start of the slope, the point on it at 90 degrees from the downstream direction, and the speed there. Bernoulli's equation, written as a pressure coefficient, turns the speed into a pressure.

```python
%%kilojoule
m_s = 2*U*H_plateau
b = kj.formulas.rankine_half_body_stagnation(m=m_s, U=U)
r_1 = kj.formulas.rankine_half_body_surface(m=m_s, U=U, theta=theta_1)
V_1 = kj.formulas.rankine_half_body_speed(U=U, b=b, r=r_1, theta=theta_1)
C_p = 1 - (V_1/U)**2
rho_air = air.rho(T=T_air, p=p_atm)
Delta_p = (C_p*rho_air*U**2/2).to("Pa")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   m_{s} &=    2  \cdot  U   \cdot  H_{\mathrm{plateau}} \\
>     &=   2  \cdot  15\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  60\ \mathrm{m} \\
>     &= 1800\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Half body: distance to the stagnation point:
>
> $$
> \begin{aligned}
>   b &=  \frac{ m_{s} }{   2  \cdot  \pi   \cdot  U  } \\
>     &= \frac{ 1800\ \frac{\mathrm{m}^{2}}{\mathrm{s}} }{   2  \cdot   3.1416    \cdot  15\ \frac{\mathrm{m}}{\mathrm{s}}  } \\
>     &= 19.099\ \mathrm{m}
> \end{aligned}
> $$
>
> where $b$ is the distance from the source to the stagnation point, $m_{s}$ is the strength of the source, and $U$ is the speed of the stream. The streamline through this point divides the stream from the source's fluid and can be taken for the surface of a body that goes on downstream without end. Far downstream the body's full width is $m/U$, or $2\thinspace\pi\thinspace b$: the source's flow moving at the stream's speed.
>
> Half body: surface:
>
> $$
> \begin{aligned}
>   r_{1} &=  \frac{  m_{s}  \cdot  \left(  \pi - \frac{ \theta_{1} }{ \mathrm{rad}_{1} }  \right)  }{    2  \cdot  \pi   \cdot  U   \cdot  \mathrm{ sin }\left( \theta_{1} \right)  } \\
>     &= \frac{  1800\ \frac{\mathrm{m}^{2}}{\mathrm{s}}  \cdot  \left(   3.1416  - \frac{ 90\ \mathrm{deg} \cdot \left( \frac{ 1\ \mathrm{rad} }{ 57.29578\ \mathrm{deg} } \right) }{ 1\ \mathrm{rad} }  \right)  }{    2  \cdot   3.1416    \cdot  15\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  \mathrm{ sin }\left( 90\ \mathrm{deg} \right)  } \\
>     &= 30.0\ \mathrm{m}
> \end{aligned}
> $$
>
> where $r_{1}$ is the distance from the source to the surface; and $\theta_{1}$ is the angle around the source, from the downstream direction. The streamline on which the stream function is $m/2$. At 90 degrees the half width is $\pi\thinspace b/2$, a quarter of $m/U$, and it approaches $m/(2\thinspace U)$ far downstream.
>
> Half body: speed of the flow:
>
> $$
> \begin{aligned}
>   V_{1} &=   U  \cdot  \sqrt{1 +  \frac{  2  \cdot  b  }{ r_{1} }  \cdot  \mathrm{ cos }\left( \theta_{1} \right)  + {\left(\frac{ b }{ r_{1} }\right)}^{2}} \\
>     &=  15\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \sqrt{1 +  \frac{  2  \cdot  19.099\ \mathrm{m}  }{ 30.0\ \mathrm{m} }  \cdot  \mathrm{ cos }\left( 90\ \mathrm{deg} \right)  + {\left(\frac{ 19.099\ \mathrm{m} }{ 30.0\ \mathrm{m} }\right)}^{2}} \\
>     &= 17.782\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $V_{1}$ is the speed at the point and $r_{1}$ is the distance from the source. With Bernoulli's equation it gives the pressure. On the surface the speed rises from zero at the nose to its largest, $1.26\thinspace U$, at 63 degrees from the downstream direction, and falls back to $U$ far downstream.
>
> $$
> \begin{aligned}
>   C_{p} &=   1 - {\left(\frac{ V_{1} }{ U }\right)}^{2} \\
>     &=  1 - {\left(\frac{ 17.782\ \frac{\mathrm{m}}{\mathrm{s}} }{ 15\ \frac{\mathrm{m}}{\mathrm{s}} }\right)}^{2} \\
>     &= -0.40528
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \rho }\left( T = T_{\mathrm{air}}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \rho }\left( T = 10\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(1.24{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0012}}}\right)\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}p &=  \frac{   C_{p}  \cdot  \rho_{\mathrm{air}}   \cdot  {U}^{2}  }{ 2 } \\
>     &= \frac{   -0.40528  \cdot  1.24{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}   \cdot  {\left(15\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{ 2 } \cdot \left( \frac{ 1\ \mathrm{Pa} }{ 1\ \mathrm{kg}/\left(\mathrm{m} \cdot \mathrm{s}^{2}\right) } \right) \\
>     &= \left(-56.8{\color{gray}{68}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.057}}}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
<!-- kj:end -->

The slope begins 19 m ahead of the source, and the point straight above the source is 30 m up, halfway to the plateau. The wind there blows at 17.8 m/s, 19 percent faster than over the plain, so the pressure is 57 Pa lower than in the undisturbed wind at that height: 0.41 of the wind's dynamic pressure. The speed formula's note says where the wind is fastest, a little farther up the slope, at 1.26 times its speed over the plain.

## Where to go from here

- What a real fluid does on the same shapes, with boundary layers, separation and drag: [External flow](external-flow.md).
- The velocity fields, stream functions and potentials this topic builds on: [Flow fields](kinematics.md).
- These flows as objects that add, with pictures, and a panel method for a body of any shape: [Flow fields and potential flow](../../../../docs/flow.md).
