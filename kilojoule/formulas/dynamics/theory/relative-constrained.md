---
title: Relative and constrained motion
summary: Two particles at once. The motion of one as seen from the other is the difference of their motions, a vector equation that closes a triangle. Particles joined by a rope can't move freely, and the rope's fixed length ties their velocities and their accelerations together.
---

# Relative and constrained motion

## Seen from a moving particle

A passenger in one car watches another car. What the passenger sees is not the other car's motion over the road but the difference between the two. With both positions measured from a fixed origin, the position of B is the position of A plus the position of B as seen from A:

$$
\mathbf{r}_B = \mathbf{r}_A + \mathbf{r}_{B/A}
$$

The subscript $B/A$ reads "B as seen from A", or "B relative to A". Taking the rate of change of each term gives the same relation for the velocities, and again for the accelerations:

$$
\mathbf{v}_B = \mathbf{v}_A + \mathbf{v}_{B/A} \qquad \mathbf{a}_B = \mathbf{a}_A + \mathbf{a}_{B/A}
$$

Seen the other way, every arrow turns around: $\mathbf{v}_ {A/B} = -\mathbf{v}_ {B/A}$.

![Two particles, the position of each from a fixed origin, and the position of B as seen from A](../figures/relative_motion.svg)

## The triangle

These are vector equations, so the three velocities are the sides of a triangle. In a plane a vector equation is two equations, one for each component, and it gives two unknowns: two sizes, two directions, or one of each. Draw the triangle first, since it shows which sides and angles are known. Then solve it by components, or by the laws of sines and cosines.

The same triangle answers many questions. A boat's velocity over the ground is the water's velocity plus the boat's velocity through the water. An airplane's is the wind's plus its own through the air. Rain that falls straight down streaks backward across the window of a moving car, because the car sees the rain's velocity less its own.

![The velocity of B is the velocity of A plus the velocity of B as seen from A: the three arrows close a triangle](../figures/relative_velocity_triangle.svg)

## An observer that doesn't turn

The three relations hold for an observer who moves with A and keeps looking in fixed directions. The axes the observer measures along move, and don't turn. A passenger in a car that is rounding a curve turns with the car, and sees more than these relations say: the turning of the observer adds terms of its own to the velocity and to the acceleration. So before subtracting two motions, check that the one doing the seeing only translates, that is, moves without turning.

## Particles joined by a rope

Two blocks joined by a rope over pulleys can't move independently. The rope doesn't stretch and stays taut, so its length is constant, and that one fact ties the two motions together. The method has three steps.

1. Locate each particle by a coordinate measured from a fixed line, along the particle's own direction of motion.
2. Write the rope's length as the sum of its straight parts, in those coordinates. The parts wrapped on the pulleys and any fixed lengths are constants.
3. Take the rate of change of that equation. The constants drop out, and what is left relates the velocities. Do it again for the accelerations.

For the arrangement in the figure, two parts of the rope change length with block A and one with block B:

$$
2 s_A + s_B = l \qquad 2 v_A + v_B = 0 \qquad 2 a_A + a_B = 0
$$

The sign says that when A moves the way $s_A$ is measured, B moves against the way $s_B$ is measured. The factor says that B moves twice as fast as A. Each arrangement has its own equation, found by counting the parts of the rope that change with each particle.

![Two blocks joined by a rope over pulleys, each located from a fixed line along its own direction of motion](../figures/rope_and_pulleys.svg)

## Choosing a formula

| You want | Formula |
|---|---|
| Where one particle is, as seen from another | [Relative position](../relative_position.toml) |
| How fast and which way it moves, as seen from another | [Relative velocity](../relative_velocity.toml) |
| Its acceleration, as seen from another | [Relative acceleration](../relative_acceleration.toml) |
| The velocities or accelerations of particles tied together by a rope | [Particles joined by a rope](../rope_constraint.toml) |

These four are equations to write and solve, not results to read off, so they are shown and not computed. In a kiloJoule notebook set up for dynamics, a velocity is kept for each point, `v["A"]`, and `v["B", "A"]` is the velocity of B as seen from A: it comes from the two points' velocities when both are known, and can be given when they aren't. A vector equation among them goes in a cell that solves. See [Starting a notebook](../../../../docs/setup.md).

## Example: a ferry across a river

A river 110 m wide flows at 2 m/s. A ferry that makes 5 m/s through the water has to land at the point straight across from where it starts. Which way must it head, how fast does it cross, and how long does the crossing take?

Take $x$ downstream and $y$ straight across. The ferry's velocity over the ground, $v_F$, has to point along $y$. It is the water's velocity, $v_W$ along $x$, plus the ferry's velocity through the water, of size $v_{F/W}$ at an unknown angle $\theta_F$ upstream of straight across. The $x$ components have to cancel, and the $y$ component is the speed of the crossing. Those are the two equations of the triangle, and the cell solves them for the two unknowns.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("dynamics")
-->

```python
%%kilojoule --solve
v_W = Quantity(2, "m/s")
v_FW = Quantity(5, "m/s")
v_FW*sin(theta_F) == v_W
v_F == v_FW*cos(theta_F)
heading = theta_F.to("deg")
t_c = Quantity(110, "m")/v_F
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{W} &=  2\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{\mathrm{FW}} &=  5\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>    v_{\mathrm{FW}}  \cdot  \mathrm{ sin }\left( \theta_{F} \right)  &= v_{W}
> \end{aligned}
> $$
>
> **Solved** line 4 for $\theta_{F}$, numerically:
>
> $$
> \begin{aligned}
>   \theta_{F} &= 0.41152\ \mathrm{rad}
> \end{aligned}
> $$
>
> **Checked** line 4 by putting the solution back in. Each side is worked out by itself, and $\checkmark$ means they agree:
>
> $$
> \begin{aligned}
>    v_{\mathrm{FW}}  \cdot  \mathrm{ sin }\left( \theta_{F} \right)  &= v_{W} \\
>    5\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \mathrm{ sin }\left( 0.41152\ \mathrm{rad} \right)  &= 2\ \frac{\mathrm{m}}{\mathrm{s}} \\
>   2.0\ \frac{\mathrm{m}}{\mathrm{s}} &= 2\ \frac{\mathrm{m}}{\mathrm{s}} \quad \checkmark
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{F} &=  v_{\mathrm{FW}}  \cdot  \mathrm{ cos }\left( \theta_{F} \right) 
> \end{aligned}
> $$
>
> **Solved** line 5 for $v_{F}$, symbolically:
>
> $$
> \begin{aligned}
>   v_{F} &= v_{\mathrm{FW}} \cdot 0.91652 \\
>     &= 5\ \frac{\mathrm{m}}{\mathrm{s}} \cdot 0.91652 \\
>     &= 4.5826\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{heading} &=  \theta_{F}  = 0.41152\ \mathrm{rad} \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad} } \right) = 23.578\ \mathrm{deg}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t_{c} &=  \frac{ 110\ \mathrm{m} }{ v_{F} } \\
>     &= \frac{ 110\ \mathrm{m} }{ 4.5826\ \frac{\mathrm{m}}{\mathrm{s}} } \\
>     &= 24.004\ \mathrm{s}
> \end{aligned}
> $$
<!-- kj:end -->

The ferry heads 23.6° upstream of straight across, and crosses at 4.6 m/s in 24 s. Part of its speed through the water is spent holding it against the current, so it crosses more slowly than it would in still water. If the river ran faster than the ferry, the first equation would have no solution: the triangle couldn't close, and the ferry couldn't land straight across however it headed.

The rope of the figure ties two blocks in the same way that the triangle ties the velocities: one equation, so one unknown. Block A moves at 3 m/s the way its position is measured. Write the rope's length, and take its rate of change:

```python
%%kilojoule --solve
v_A = Quantity(3, "m/s")
kj.d(2*s_A + s_B == l)/kj.d(t)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{A} &=  3\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> The rate of change of $2  \cdot  s_{A}  + s_{B} = l$:
>
> $$
> \begin{aligned}
>    2  \cdot  v_{A}  + v_{B} &= 0
> \end{aligned}
> $$
>
> **Solved** line 3 for $v_{B}$, symbolically:
>
> $$
> \begin{aligned}
>   v_{B} &= - 2 \cdot v_{A} \\
>     &= - 2 \cdot 3\ \frac{\mathrm{m}}{\mathrm{s}} \\
>     &= -6.0\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

Block B moves at 6 m/s against the way its position is measured.

## Where to go from here

- The velocity and acceleration of a single particle, which these relations combine: [Motion along a curved path](curved-paths.md).
- Vectors kept for each point of a notebook, and one point as seen from another: [Starting a notebook](../../../../docs/setup.md).
- Two paths and the motion of one as seen from the other, worked out as functions of time: [Particles in motion](../../../../docs/dynamics.md).
- Equations with unknowns, and how a cell solves them: [Solving equations](../../../../docs/solver.md).
