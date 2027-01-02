---
title: Motion along a curved path
summary: On a curved path the position, velocity and acceleration are vectors. The velocity is always tangent to the path. The acceleration is not, because turning is itself an acceleration. Rectangular, normal and tangential, and polar components describe the same two vectors.
---

# Motion along a curved path

## Position is a vector now

On a curved path one number no longer says where the particle is. Its position is a vector $\mathbf{r}$ from a fixed origin, and the velocity and the acceleration are the rates of change of vectors:

$$
\mathbf{v} = \frac{\mathrm{d}\mathbf{r}}{\mathrm{d}t} \qquad \mathbf{a} = \frac{\mathrm{d}\mathbf{v}}{\mathrm{d}t}
$$

A vector changes when its size changes, and also when its direction changes. The second way is what is new here, and every surprise of this topic comes from it.

## The velocity is tangent to the path

Over a short time the particle moves along a short piece of its path, so its velocity points along the path: at every point the velocity is tangent to the path, in the direction of travel. Its size is the speed, the rate at which distance along the path is covered.

With fixed $x$ and $y$ axes, the motion along each axis is a motion along a line, and everything of [that topic](line.md) holds for each: $v_x = \mathrm{d}x/\mathrm{d}t$ and $a_x = \mathrm{d}v_x/\mathrm{d}t$, and the same for $y$. These rectangular components suit a motion whose two directions don't affect each other, as a [projectile's](projectiles.md).

![The velocity of a particle on a curved path, tangent to the path, with its x and y components](../figures/velocity_components.svg)

## Along the path and across it

At each point of the path take one direction along the velocity, the tangential direction, and one at right angles to it toward the inside of the curve, the normal direction. The acceleration then splits into two parts with separate meanings:

$$
a_t = \frac{\mathrm{d}v}{\mathrm{d}t} \qquad a_n = \frac{v^2}{\rho}
$$

The tangential part is the rate of change of the speed. The normal part is there whenever the path curves, at a constant speed too: it is the acceleration that turns the velocity. It always points toward the center of curvature, and it grows with the square of the speed. $\rho$ is the radius of curvature, the radius of the circle that fits the path best at that point. On a circle it is the circle's radius. On a straight line it is infinite, and the normal part is zero.

![The acceleration of a particle on a curved path, as a part along the path and a part toward the center of curvature](../figures/path_normal_tangential.svg)

## Along a turning line and across it

Some particles are located most simply by their distance $r$ from a fixed point and the angle $\theta$ of the line to them: the end of a telescoping arm, a satellite, a bead on a turning rod. Take one direction along that line, the radial direction, and one at right angles to it the way the angle grows, the transverse direction:

$$
v_r = \dot{r} \qquad v_\theta = r \dot{\theta} \qquad a_r = \ddot{r} - r \dot{\theta}^2 \qquad a_\theta = r \ddot{\theta} + 2 \dot{r} \dot{\theta}
$$

A dot is a rate of change with time, and two dots the rate of change of that rate. Two of the terms are not obvious. The term $r\dot{\theta}^2$ is the acceleration toward the fixed point that turning takes, the same as $v^2/\rho$ on a circle. The term $2\dot{r}\dot{\theta}$ is the Coriolis term, and it is there only while the particle moves in or out along a line that turns.

![The velocity of a particle in polar components, along the line from the fixed point and across it](../figures/path_polar_components.svg)

## One vector, three descriptions

The three sets of components describe one velocity and one acceleration. The size of the acceleration is the same from any of them:

$$
a = \sqrt{a_x^2 + a_y^2} = \sqrt{a_t^2 + a_n^2} = \sqrt{a_r^2 + a_\theta^2}
$$

So the choice among them is a matter of which makes the givens simple. A car on a road of known shape is given by its speed and the road's radius: normal and tangential. A point of a mechanism is given by an arm's length and angle: polar. A position given by two functions of time is already in rectangular components.

## Choosing a formula

| You want | Formula |
|---|---|
| The velocity or the acceleration, from a position vector known as a function of time | [Velocity of a particle on a curved path](../particle_velocity_vector.toml), [Acceleration of a particle on a curved path](../particle_acceleration_vector.toml) |
| The speed, or the direction of travel, from the velocity's components | [Speed from the velocity's components](../speed_from_components.toml), [Direction of the velocity](../velocity_direction.toml) |
| The part of the acceleration that changes the speed | [Tangential acceleration](../tangential_acceleration.toml) |
| The part that turns the velocity | [Normal acceleration](../normal_acceleration.toml) |
| The whole acceleration from those two parts | [Acceleration from its normal and tangential components](../acceleration_from_normal_and_tangential.toml) |
| The radius of curvature of a path given as a curve $y(x)$ | [Radius of curvature of a path](../path_radius_of_curvature.toml) |
| The velocity along and across a turning line | [Radial velocity](../radial_velocity.toml), [Transverse velocity](../transverse_velocity.toml) |
| The acceleration along and across a turning line | [Radial acceleration](../radial_acceleration.toml), [Transverse acceleration](../transverse_acceleration.toml) |

The polar formulas write $\omega$ for the turning rate $\dot{\theta}$ and $\alpha$ for its rate of change $\ddot{\theta}$. A constant speed doesn't mean no acceleration: check for the normal part whenever the path curves. kiloJoule's [path](../../../../docs/dynamics.md) takes a position as a function of time, in rectangular or polar form, and gives the velocity and the acceleration in all three sets of components.

## Example: braking in a curve

A car enters a curve at 25 m/s and brakes, losing speed at 2 m/s². At that point the road follows $y = x^2/(240\ \mathrm{m})$, with $x$ measured from the lowest point of the curve, where the car is. What is the size of the car's acceleration?

The road is level at its lowest point, so the slope there is zero, and the rate at which the slope changes is $1/(120\ \mathrm{m})$. That gives the radius of curvature. The braking is the tangential part of the acceleration, negative since the speed falls, and the curve adds the normal part.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("dynamics")
-->

```python
%%kilojoule
v_1 = Quantity(25, "m/s")
a_t = Quantity(-2, "m/s^2")
rho = kj.formulas.path_radius_of_curvature(slope=0, bend=Quantity(1, "1/m")/120)
a_n = kj.formulas.normal_acceleration(v=v_1, rho=rho)
a_1 = kj.formulas.acceleration_from_normal_and_tangential(a_t=a_t, a_n=a_n)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{1} &=  25\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{t} &=  -2\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> Radius of curvature of a path:
>
> $$
> \begin{aligned}
>   \rho &=  \frac{ {\left(1 + {0}^{2}\right)}^{1.5} }{  \left| \frac{ 1\ \frac{1}{\mathrm{m}} }{ 120 } \right| }  = 120.0\ \mathrm{m} 
> \end{aligned}
> $$
>
> where $\rho$ is the radius of curvature. It is the radius of the circle that fits the path best at the point. Where the slope doesn't change the path is straight there and the radius is infinite.
>
> Normal acceleration:
>
> $$
> \begin{aligned}
>   a_{n} &=  \frac{ {v_{1}}^{2} }{ \rho } \\
>     &= \frac{ {\left(25\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} }{ 120.0\ \mathrm{m} } \\
>     &= 5.2083\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> where $a_{n}$ is the normal acceleration, toward the center of curvature; $v_{1}$ is the speed; and $\rho$ is the radius of curvature of the path. It is there whenever the path curves, at a constant speed too, since the velocity is changing direction. It always points to the inside of the curve. On a circle the radius of curvature is the circle's radius; on a straight path it is infinite and this component is zero.
>
> Acceleration from its normal and tangential components:
>
> $$
> \begin{aligned}
>   a_{1} &=  \sqrt{{a_{t}}^{2} + {a_{n}}^{2}} \\
>     &= \sqrt{{\left(-2\ \frac{\mathrm{m}}{\mathrm{s}^{2}} \right)}^{2} + {\left(5.2083\ \frac{\mathrm{m}}{\mathrm{s}^{2}} \right)}^{2}} \\
>     &= 5.5791\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> where $a_{1}$ is the size of the acceleration, $a_{t}$ is the tangential acceleration, and $a_{n}$ is the normal acceleration.
<!-- kj:end -->

The acceleration is 5.6 m/s², nearly three times what the brakes alone give, and most of it is sideways. That is what the tires have to supply, and why braking hard in a curve can use up the grip that a straight road would leave to spare. At twice the speed the normal part would be four times as large.

## Where to go from here

- Rectangular components at work, with gravity along one of them: [Projectiles](projectiles.md).
- The velocity of one moving particle as seen from another: [Relative and constrained motion](relative-constrained.md).
- A path given as a function of time, drawn with its velocity and acceleration: [Particles in motion](../../../../docs/dynamics.md).
