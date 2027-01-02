---
title: Motion along a line
summary: A particle on a straight path has one coordinate, its position. Its velocity and acceleration are the first and second rates of change of that position, and any one of the three, with values to start from, gives the other two.
---

# Motion along a line

## One coordinate, and a sign

When a particle moves along a straight line, one number says where it is: its position $s$, the distance from a fixed point of the line, the origin, counted positive to one side and negative to the other. Which side is positive is a choice. Make it once, mark it on the sketch and keep it, because every sign that follows refers to it.

![A particle on a line, with its position from the origin O, its velocity and its acceleration](../figures/rectilinear_motion.svg)

## Velocity and acceleration

The velocity is how fast the position changes, and the acceleration is how fast the velocity changes:

$$
v = \frac{\mathrm{d}s}{\mathrm{d}t} \qquad a = \frac{\mathrm{d}v}{\mathrm{d}t}
$$

On a plot of position against time the velocity is the slope, and on a plot of velocity against time the acceleration is the slope. Both carry a sign. A positive velocity means the particle moves toward the positive side. A positive acceleration means the velocity is growing toward that side, which is not the same as speeding up: a particle with a negative velocity and a positive acceleration is slowing down. The particle speeds up while the two have the same sign, and slows while they differ. The speed is the size of the velocity, without its sign.

## Displacement and distance

The displacement over an interval of time is the change of position, $\Delta s$: where the particle ended less where it began. The distance traveled, $s_T$, is the length of path it covered, which is larger whenever the particle turned around on the way. A particle that goes 4 m forward and 4 m back has a displacement of zero and has traveled 8 m. The average velocity is the displacement over the time, and the average speed is the distance over the time. To find a distance, find the instants at which the velocity is zero, and add the sizes of the displacements between them.

![A particle that turns around: its displacement is less than the distance it travels](../figures/displacement_and_distance.svg)

## From the acceleration back to the position

Problems often start from the other end: forces give the acceleration, and the motion is wanted. Then the derivatives are undone by integrating, and each integration needs one known value to start from, a velocity at some instant and a position at some instant. How to integrate depends on what the acceleration is known as a function of.

| The acceleration is given as | Integrate | To get |
|---|---|---|
| a function of time | $\mathrm{d}v = a\ \mathrm{d}t$, then $\mathrm{d}s = v\ \mathrm{d}t$ | the velocity, then the position, at each time |
| a function of position | $v\ \mathrm{d}v = a\ \mathrm{d}s$ | the velocity at each position |
| a function of velocity | $\mathrm{d}t = \mathrm{d}v/a$, or $\mathrm{d}s = v\ \mathrm{d}v/a$ | the time, or the position, at each velocity |
| a constant | done once and for all, below | |

The relation $a\ \mathrm{d}s = v\ \mathrm{d}v$ is the two definitions with the time removed. It is the one to reach for when time is neither given nor asked for. A spring's force depends on position, and so does gravity far from the earth.

## Constant acceleration

When the acceleration doesn't change, the integrals give three relations:

$$
v = v_0 + a_c t \qquad s = s_0 + v_0 t + \tfrac{1}{2} a_c t^2 \qquad v^2 = v_0^2 + 2 a_c \left(s - s_0\right)
$$

The velocity is a straight line against time, and the position a parabola. Each relation leaves one quantity out, and the choice among them is by what the problem doesn't mention: the third has no time in it. They hold only while the acceleration is constant. Free fall near the ground without air drag is such a motion, and so is braking at a steady rate. A motion in stages, such as a driver who reacts and then brakes, is solved one stage at a time, and the end of one stage gives the starting values of the next.

![At a constant acceleration the velocity is a straight line against time, and the position a parabola](../figures/constant_acceleration_graphs.svg)

## Choosing a formula

| You want | Formula |
|---|---|
| The velocity, from a position known as a function of time | [Velocity of a particle](../particle_velocity.toml) |
| The acceleration, from a velocity known as a function of time | [Acceleration of a particle](../particle_acceleration.toml) |
| The velocity at a position, when the acceleration depends on position | [Acceleration, velocity and position without time](../acceleration_from_position.toml) |
| The velocity at a time, at a constant acceleration | [Constant acceleration: velocity at a time](../constant_acceleration_velocity.toml) |
| The position at a time, at a constant acceleration | [Constant acceleration: position at a time](../constant_acceleration_position.toml) |
| A stopping distance, or the velocity at a position, with no time | [Constant acceleration: velocity at a position](../constant_acceleration_speed.toml) |
| An average over an interval | [Average velocity](../average_velocity.toml), [Average speed](../average_speed.toml), [Average acceleration](../average_acceleration.toml) |

Ask first whether the acceleration is constant. If it is, the three relations do everything. If it isn't, they are wrong however well the numbers fit them, and the motion is found by differentiating or integrating. kiloJoule's [motion along a line](../../../../docs/dynamics.md) does either for a position, a velocity or an acceleration given as a function of time, or an acceleration given as a function of position or of velocity, and finds the stops, the displacement and the distance.

## Example: stopping behind a truck

A car travels at 25 m/s when its driver sees a stopped truck 75 m ahead. The driver takes 1 s to react, and the car then brakes at a constant 7 m/s². Does the car stop in time, and how long does the stop take?

The motion has two stages. While the driver reacts, the velocity is constant. Then the acceleration is constant, and negative, since the position is measured the way the car moves. The end of the first stage is the start of the second.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("dynamics")
-->

```python
%%kilojoule
v_0 = Quantity(25, "m/s")
t_r = Quantity(1, "s")
a_c = Quantity(-7, "m/s^2")
s_r = v_0*t_r
s_stop = kj.formulas.constant_acceleration_speed(s_0=s_r, v=Quantity(0, "m/s"), v_0=v_0, a_c=a_c)
t_b = kj.formulas.constant_acceleration_velocity.solved_for("t")(v=Quantity(0, "m/s"), v_0=v_0, a_c=a_c)
t_stop = t_r + t_b
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{0} &=  25\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t_{r} &=  1\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{c} &=  -7\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{r} &=   v_{0}  \cdot  t_{r} \\
>     &=  25\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  1\ \mathrm{s} \\
>     &= 25\ \mathrm{m}
> \end{aligned}
> $$
>
> Constant acceleration: velocity at a position:
>
> $$
> \begin{aligned}
>   s_{\mathrm{stop}} &=  s_{r} + \frac{  {0\ \frac{\mathrm{m}}{\mathrm{s}}}^{2} - {v_{0}}^{2}  }{  2  \cdot  a_{c}  } \\
>     &= 25\ \mathrm{m} + \frac{  {\left(0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} - {\left(25\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{  2  \cdot  \left( -7\ \frac{\mathrm{m}}{\mathrm{s}^{2}} \right)  } \\
>     &= 69.643\ \mathrm{m}
> \end{aligned}
> $$
>
> where $s_{\mathrm{stop}}$ is the position where the velocity is $v$, $s_{r}$ is the position where the velocity is $v_{0}$, $v_{0}$ is the velocity at $s_{0}$, and $a_{c}$ is the constant acceleration. It comes from the relation without time, integrated over the position with a constant acceleration. Solved for the velocity it has two roots, one each way along the line. With $v = 0$ it gives the distance a braking car needs.
>
> Constant acceleration: velocity at a time, solved for $t$:
>
> $$
> \begin{aligned}
>   t_{b} &=  \frac{  0\ \frac{\mathrm{m}}{\mathrm{s}} - v_{0}  }{ a_{c} } \\
>     &= \frac{  0\ \frac{\mathrm{m}}{\mathrm{s}} - 25\ \frac{\mathrm{m}}{\mathrm{s}}  }{ -7\ \frac{\mathrm{m}}{\mathrm{s}^{2}} } \\
>     &= 3.5714\ \mathrm{s}
> \end{aligned}
> $$
>
> where $t_{b}$ is the time and $v_{0}$ is the velocity at $t = 0$. The velocity plotted against time is a straight line whose slope is the acceleration. In free fall near the ground the acceleration is $g$, downward.
>
> $$
> \begin{aligned}
>   t_{\mathrm{stop}} &=  t_{r} + t_{b} \\
>     &= 1\ \mathrm{s} + 3.5714\ \mathrm{s} \\
>     &= 4.5714\ \mathrm{s}
> \end{aligned}
> $$
<!-- kj:end -->

The car stops 69.6 m from where the driver first saw the truck, 5.4 m short of it, and 4.6 s after. Of that distance 25 m is covered before the brakes are touched. The braking distance grows with the square of the speed: at 30 m/s the same driver and brakes need 94 m, and the car hits the truck.

The tool gives the braking stage from its acceleration and its starting values, with the time at which the velocity is zero:

```python
braking = kj.dynamics.Motion(a=a_c, v_0=v_0, s_0=s_r)
```

```python
%%kilojoule
t_b = braking.stops()[0]
s_stop = braking.at(t_b).s
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   t_{b} &=  {\mathrm{ \underset{ braking }{ stops } }\left(  \right)}_{ 0 }  = 3.5714\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{\mathrm{stop}} &=  \underset{ braking.at(\verb!t_b!) }{ s }  = 69.643\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

## Where to go from here

- The same relations along a path that curves, where the speed takes the place of the velocity: [Motion along a curved path](curved-paths.md).
- Constant acceleration used twice, once in each direction: [Projectiles](projectiles.md).
- A motion given as a function of time, with its plots, stops and distance traveled: [Particles in motion](../../../../docs/dynamics.md).
- Derivatives and integrals of a function of time in a notebook: [Solving equations](../../../../docs/solver.md).
