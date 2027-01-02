---
title: "Flow fields: velocity, acceleration and vorticity"
summary: A flow described point by point, by its velocity field. From the field come the acceleration of the fluid, whether it conserves mass, how it stretches, shears and turns, its streamlines and, through Euler's equation, its pressure.
builds_on: [streamlines-and-stream-function, vorticity-and-circulation, conservation-of-mass, steady-state]
---

# Flow fields: velocity, acceleration and vorticity

## A velocity at every point

The balances of the first topics look at a flow from outside: what crosses the boundary of a region. This topic looks inside. A flow is described by its velocity field, the velocity $V$ of the fluid at each point, with components $u$ along $x$ and $v$ along $y$. The field says what happens at a place, and not what becomes of one bit of fluid as it passes through. A flow is [steady](../../concepts/steady-state.md) when the field doesn't change with time. The lines that follow the direction of the velocity are its streamlines. Everything else on this page comes from the field by taking derivatives. The study of motion by itself, before any force is asked about, is called kinematics.

![The velocity at a point of a streamline, with its components u and v](../figures/velocity_field.svg)

## The acceleration of a particle

Newton's second law holds for a particle of fluid, not for a place, so the acceleration has to follow the particle. Its velocity changes for two reasons. The field itself may change with time, and the particle moves on to a place where the velocity is different:

$$
a_x = \frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} + v \frac{\partial u}{\partial y}
$$

The first term is the local acceleration, which a steady flow doesn't have. The other two are the convective acceleration. They are why the water in a steady flow still speeds up through a nozzle: each particle moves into faster fluid.

## What a fluid element does

Follow a small square of fluid for a moment. It moves, and on the way it may stretch, shear and turn. The derivatives of the velocity give the rate of each. The two rates of stretching, $\partial u/\partial x$ and $\partial v/\partial y$, add up to the rate at which the element's volume grows, and in a flow of constant density that sum has to be zero: this is continuity, [conservation of mass](../../concepts/conservation-of-mass.md) at a point. The rate of shearing, times the [viscosity](../../concepts/viscosity.md), is the shear stress. The rate of turning is half the [vorticity](../../concepts/vorticity-and-circulation.md), and a flow with no vorticity anywhere is called irrotational.

![A fluid element moves, stretches, shears and turns](../figures/fluid_element.svg)

## Two functions that stand for the velocity

Carrying two components is clumsy, and each of two conditions lets one function stand for both. A flow of constant density that satisfies continuity has a [stream function](../../concepts/streamlines-and-stream-function.md) $\psi$. It is constant along each streamline, and its difference between two streamlines is the flow that passes between them. A flow without vorticity has a velocity potential $\phi$, whose gradient is the velocity. A flow with both is a potential flow, the subject of the next topic, and both functions then satisfy the same equation, [Laplace's](../laplace_equation.toml).

## From the motion to the pressure

None of this has asked what drives the flow. Euler's equation does, for a fluid without friction: the pressure falls in the direction the fluid accelerates, $\rho a_x = -\partial p/\partial x$. So a velocity field gives its own pressure field. Followed along a streamline of a steady flow of constant density, Euler's equation becomes [Bernoulli's equation](../../concepts/bernoulli-equation.md). Added up around a closed curve, the pressure and the momentum that the flow carries through the curve give the force on a body inside it.

## Choosing a formula

| You want | Formula |
|---|---|
| The acceleration of the fluid | [Acceleration of a fluid particle](../material_acceleration.toml), and in [polar coordinates](../material_acceleration_polar.toml) |
| To check that a velocity field conserves mass | [Continuity](../continuity_incompressible.toml), and in [polar coordinates](../continuity_incompressible_polar.toml) |
| Whether the fluid turns, and how fast | [Vorticity](../vorticity.toml), and in [polar coordinates](../vorticity_polar.toml) |
| How fast an element shears | [Rate of shearing strain](../shear_strain_rate.toml) |
| The direction of the flow at a point | [Slope of a streamline](../streamline_slope.toml) |
| A stream function for a velocity field | [Stream function](../stream_function.toml), and in [polar coordinates](../stream_function_polar.toml) |
| The flow between two streamlines | [Flow rate between two streamlines](../stream_function_flow_rate.toml) |
| A potential for a flow without vorticity | [Velocity potential](../velocity_potential.toml), in [polar coordinates](../velocity_potential_polar.toml), and [Laplace's equation](../laplace_equation.toml) |
| The turning added up inside a closed curve | [Circulation](../circulation.toml) |
| The pressure that goes with a velocity field | [Euler's equation](../euler_equation.toml) |
| The force on a body from the flow around it | [Force on a body from the flow through a control surface](../control_volume_force.toml) |

Most of these relate derivatives of a field, so they are applied to a function of $x$ and $y$ and not to a few numbers. kiloJoule's [flow field](../../../../docs/flow.md) does that for a velocity you give it. Check the conditions first: only a field that satisfies continuity has a stream function, and only one without vorticity has a potential. Vorticity is the turning of the fluid itself, which a curved path doesn't show: a flow along straight lines can have it, and a flow in circles can be free of it.

## Example: a stream that meets a wall

A stream of air blows straight at a wall and divides. Outside the thin boundary layer on the wall, the flow near the dividing point is $u = b x$ and $v = -b y$, with $x$ along the wall, $y$ out from it and $b$ = 5 s⁻¹. How does the air accelerate? Does the field conserve mass, and does the air turn? At the point 200 mm along the wall and 100 mm out from it, which way does the air move, and how much of it passes between that point and the wall?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
x = kj.Variable("m", name="x")
y = kj.Variable("m", name="y")
b = Quantity(5, "1/s")
flow = kj.flow.Field(kj.vector([b*x, -b*y]), kj.Cartesian(x, y))
there = flow.at(x=Quantity(200, "mm"), y=Quantity(100, "mm"))
wall = flow.at(x=Quantity(200, "mm"), y=Quantity(0, "mm"))
```

A flow field takes the velocity and works out the rest with the formulas of this page. Its steps for the acceleration show the formula and what each term comes to:

```python
%%kilojoule
flow.steps("acceleration")
```

<!-- kj:output -->
> [!example] Output
>
> The velocity, with its components along x and y:
>
> $$
> \begin{aligned}
>   \boldsymbol{V} &=  \begin{pmatrix}u \\
> v\end{pmatrix}  = \begin{pmatrix}5 x\\ 
> - 5 y\end{pmatrix}\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> **Acceleration**
>
> The flow is steady, so a particle accelerates only by moving to where the velocity differs:
>
> Acceleration of a fluid particle:
>
> $$
> \begin{aligned}
>   a_x &= \frac{ \partial u }{ \partial t } +  u  \cdot  \frac{ \partial u }{ \partial x }  +  v  \cdot  \frac{ \partial u }{ \partial y } 
> \end{aligned}
> $$
>
> where $a_x$ is $x$ component of the acceleration, $u$ is $x$ component of the velocity, $t$ is the time, $x$ is the position along $x$, $v$ is $y$ component of the velocity, and $y$ is the position along $y$. The first term is the local acceleration, the change of the velocity with time at one place, which a steady flow doesn't have. The others are the convective acceleration: the particle moves to where the velocity is different, so a steady flow still accelerates through a nozzle. The $y$ component has $v$ in place of $u$ in each derivative: $a_y = \partial v/\partial t + u\ \partial v/\partial x + v\ \partial v/\partial y$.
>
> $$
> \begin{aligned}
>   a_{x} &=   u  \cdot  \frac{ \mathrm{d} u }{ \mathrm{d} x }  +  v  \cdot  \frac{ \mathrm{d} u }{ \mathrm{d} y } \\
>     &=  5 x\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \frac{ \mathrm{d} u }{ \mathrm{d} x }  + \left(  - 5 y\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \frac{ \mathrm{d} u }{ \mathrm{d} y }  \right) \\
>     &= 25 x\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{y} &=   u  \cdot  \frac{ \mathrm{d} v }{ \mathrm{d} x }  +  v  \cdot  \frac{ \mathrm{d} v }{ \mathrm{d} y } \\
>     &=  5 x\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \frac{ \mathrm{d} v }{ \mathrm{d} x }  + \left(  - 5 y\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \frac{ \mathrm{d} v }{ \mathrm{d} y }  \right) \\
>     &= 25 y\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
<!-- kj:end -->

The other results are read from the field, over the whole flow and at the point. The wall is itself a streamline, so the flow between it and the point is the difference of the stream function.

```python
%%kilojoule
div_V = flow.divergence
omega_z = flow.vorticity
psi = flow.psi
u_1 = there.V[0]
v_1 = there.V[1]
slope = kj.formulas.streamline_slope(u=u_1, v=v_1)
a_1 = there.acceleration
q = there.psi - wall.psi
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{div}_{V} &=  \underset{ flow }{ divergence }  = 0.0\ \frac{1}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \omega_{z} &=  \underset{ flow }{ vorticity }  = 0.0\ \frac{1}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \psi &=  \underset{ flow }{ psi }  = 5 x y\ \frac{\mathrm{m}^{2}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   u_{1} &=  {\underset{ there }{ V }}_{ 0 }  = 1.0\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{1} &=  {\underset{ there }{ V }}_{ 1 }  = -0.5\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> Slope of a streamline:
>
> $$
> \begin{aligned}
>   \mathrm{slope} &=  \frac{ v_{1} }{ u_{1} } \\
>     &= \frac{ -0.5\ \frac{\mathrm{m}}{\mathrm{s}} }{ 1.0\ \frac{\mathrm{m}}{\mathrm{s}} } \\
>     &= -0.5
> \end{aligned}
> $$
>
> where $\mathrm{slope}$ is the slope of the streamline, $\mathrm{d} y/\mathrm{d} x$; $v_{1}$ is $y$ component of the velocity; and $u_{1}$ is $x$ component of the velocity. A streamline has the velocity's direction at each of its points. Integrating this equation gives the streamlines of a flow; in a steady flow they are also the paths of the particles and the streaks of dye.
>
> $$
> \begin{aligned}
>   \boldsymbol{a}_{1} &=  \underset{ there }{ acceleration }  = \begin{pmatrix}5.0\\ 
> 2.5\end{pmatrix}\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=   \underset{ there }{ psi } - \underset{ wall }{ psi } \\
>     &=  0.1\ \frac{\mathrm{m}^{2}}{\mathrm{s}} - 0.0\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \\
>     &= 0.1\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

The flow is steady, yet the air accelerates, straight away from the dividing point and faster the farther out it is. By Euler's equation the pressure is then highest at the dividing point, which is a stagnation point. The divergence and the vorticity are both zero, so the field conserves mass and the air doesn't turn, and it has the stream function $5xy$, whose contours are hyperbolas. At the point, the air moves along the wall at 1.0 m/s and toward it at 0.5 m/s, and 0.1 m²/s passes between there and the wall for each meter of depth: the 1.0 m/s along the wall times the gap of 0.1 m.

## Where to go from here

- Flows with no vorticity, added together to make the flow around a body: [Potential flow](potential-flow.md).
- Euler's equation along a streamline, and the balances over a whole region: [Basic relations and dimensionless groups](basics.md).
- Where the vorticity of a real flow is: the boundary layers and wakes of [External flow](external-flow.md).
- The tool used above, with streamlines, pressure fields and pictures: [Flow fields and potential flow](../../../../docs/flow.md).
