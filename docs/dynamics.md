---
title: Particles in motion
status: draft
updated: 2026-12-31
---

# Particles in motion

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("dynamics", quiet=True)
-->

`kj.dynamics` has tools for the motion of a particle, along a line, along a curved path and in flight, and [`kj.setup("dynamics")`](setup.md#the-dynamics-preset) gives a notebook the names the subject uses: `t`, `s`, `v`, `a`, and vectors written with unit vectors. The relations are in the formula set [Dynamics](formulas/dynamics.md), each with its figure, so a problem can be worked by hand in a `%%kilojoule` cell, with a tool to check it or to draw it.

## Along a line

`kj.dynamics.Motion` is a particle on a straight path whose position, velocity or acceleration is known as a function of time (or, [below](#from-where-it-is-or-how-fast-it-moves), of where it is or how fast it moves). Give one, and it finds the other two:

```python
%%kilojoule
t = kj.Variable("s")
s_t = Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t
```

```python
slider = kj.dynamics.Motion(s=s_t, time=t)
slider.plot(until=Quantity(4, "s"));
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/dynamics-1.png)
<!-- kj:end -->

![A particle on a line: its position s from the origin O, its velocity and its acceleration](../kilojoule/formulas/dynamics/figures/rectilinear_motion.svg)

The dotted lines mark the instants the particle stops, where the velocity is zero and the position turns back. The three are functions of the time, and each shows as one in a `%%kilojoule` cell:

```python
%%kilojoule
v_t = slider.v
a_t = slider.a
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{t} &=  \underset{ slider }{ v }  = \left( 3 t^{2} - 12 t + 9 \right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{t} &=  \underset{ slider }{ a }  = \left( 6 t - 12 \right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

| Given | |
| --- | --- |
| `s=` | the position, an expression of the time |
| `v=`, with `s_0=` | in its place, the velocity, and the position at the start |
| `a=`, with `v_0=` and `s_0=` | in its place, the acceleration, and the velocity and the position at the start |
| `t_0=` | the time the motion starts (default: zero) |
| `time=` | the variable the expression is written with. A constant, such as a steady acceleration, needs none |

| Result | What it is |
| --- | --- |
| `s`, `v`, `a` | the position, velocity and acceleration, as expressions of the time |
| `at(t)` | the three at one time |
| `stops()` | the instants the velocity is zero, from the start on |
| `displacement(t_1, t_2)`, `distance(t_1, t_2)` | the change in position, and the length of the path, which counts both ways for a particle that turns back |
| `average_velocity(t_1, t_2)`, `average_speed(t_1, t_2)` | each over the time taken |
| `plot(until=...)` | the three graphs, one above another |
| `steps()`, `formulas` | how the other two are reached, and the library's formulas behind them |

```python
%%kilojoule
t_stop = slider.stops()
Delta_s_04 = slider.displacement(Quantity(0, "s"), Quantity(4, "s"))
s_T = slider.distance(Quantity(0, "s"), Quantity(4, "s"))
v_sp = slider.average_speed(Quantity(0, "s"), Quantity(4, "s"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   t_{\mathrm{stop}} &=  \mathrm{ \underset{ slider }{ stops } }\left(  \right)  = \left[ 1.0\ \mathrm{s}, 3.0\ \mathrm{s} \right] 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}s_{04} &=  \mathrm{ \underset{ slider }{ displacement } }\left( 0\ \mathrm{s}, 4\ \mathrm{s} \right)  = 4.0\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{T} &=  \mathrm{ \underset{ slider }{ distance } }\left( 0\ \mathrm{s}, 4\ \mathrm{s} \right)  = 12.0\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{\mathrm{sp}} &=  \mathrm{ \underset{ slider }{ \verb!average_speed! } }\left( 0\ \mathrm{s}, 4\ \mathrm{s} \right)  = 3.0\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

The particle ends 4 m from where it began and has travelled 12 m: 4 m out, 4 m back and 4 m out again.

### From an acceleration

With the acceleration given, the velocity and the position are its integrals from the start, so it needs where the particle starts and how fast. A line that ends in the tool shows the steps:

```python
%%kilojoule
car = kj.dynamics.Motion(a=Quantity(6, "m/s^3")*t - Quantity(4, "m/s^2"), v_0=Quantity(2, "m/s"), s_0=Quantity(1, "m"), time=t)
car
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{car} &=  \mathrm{ \underset{ dynamics }{ Motion } }\left( \mathrm{ a } =   6\ \frac{\mathrm{m}}{\mathrm{s}^{3}}  \cdot  t  - 4\ \frac{\mathrm{m}}{\mathrm{s}^{2}} , \mathrm{ \verb!v_0! } = 2\ \frac{\mathrm{m}}{\mathrm{s}}, \mathrm{ \verb!s_0! } = 1\ \mathrm{m}, \mathrm{ time } = t \right)  =  Motion(from its acceleration, a function of t)  
> \end{aligned}
> $$
>
> **Motion along a line.** The velocity is the rate at which the position changes, and the acceleration is the rate at which the velocity changes:
>
> Velocity of a particle:
>
> $$
> \begin{aligned}
>   v &= \frac{ \mathrm{d} s }{ \mathrm{d} t }
> \end{aligned}
> $$
>
> where $v$ is the velocity; $s$ is the position along the line, from a fixed origin; and $t$ is the time. The velocity is the slope of the position plotted against time. It is positive while the particle moves the way $s$ is measured, and negative the other way; its size is the speed.
>
> Acceleration of a particle:
>
> $$
> \begin{aligned}
>   a &= \frac{ \mathrm{d} v }{ \mathrm{d} t }
> \end{aligned}
> $$
>
> where $a$ is the acceleration, $v$ is the velocity, and $t$ is the time. The acceleration is the slope of the velocity plotted against time. With the same sign as the velocity the particle speeds up, and with the other sign it slows down.
>
> The velocity is its value at the start plus what the acceleration adds up to since: its integral over the time, less that integral's value at the start.
>
> $$
> \begin{aligned}
>   \Delta{}v &=  \int a \thinspace\mathrm{d} t  = \int \left( 6 t - 4 \right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}} \thinspace\mathrm{d} t = \left( 3 t^{2} - 4 t \right)\ \frac{\mathrm{m}}{\mathrm{s}}\quad \left( t\ \text{in}\ \mathrm{s} \right)
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v &=   v_{0} + \Delta{}v - \left. \Delta{}v \right|_{ t = t_{0} } \\
>     &=  2\ \frac{\mathrm{m}}{\mathrm{s}} + \Delta{}v\left( t \right) - \left. \Delta{}v\left( t \right) \right|_{ t = 0.0\ \mathrm{s} } \\
>     &= \left( 3 t^{2} - 4 t + 2 \right)\ \frac{\mathrm{m}}{\mathrm{s}}\quad \left( t\ \text{in}\ \mathrm{s} \right)
> \end{aligned}
> $$
>
> The position is its value at the start plus what the velocity adds up to since: its integral over the time, less that integral's value at the start.
>
> $$
> \begin{aligned}
>   \Delta{}s &=  \int v \thinspace\mathrm{d} t  = \int v\left( t \right) \thinspace\mathrm{d} t = \left( t^{3} - 2 t^{2} + 2 t \right)\ \mathrm{m}\quad \left( t\ \text{in}\ \mathrm{s} \right)
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s &=   s_{0} + \Delta{}s - \left. \Delta{}s \right|_{ t = t_{0} } \\
>     &=  1\ \mathrm{m} + \Delta{}s\left( t \right) - \left. \Delta{}s\left( t \right) \right|_{ t = 0.0\ \mathrm{s} } \\
>     &= \left( t^{3} - 2 t^{2} + 2 t + 1 \right)\ \mathrm{m}\quad \left( t\ \text{in}\ \mathrm{s} \right)
> \end{aligned}
> $$
<!-- kj:end -->

A constant acceleration is a quantity, with no variable to name:

```python
%%kilojoule
brake = kj.dynamics.Motion(a=Quantity(-2.5, "m/s^2"), v_0=Quantity(12, "m/s"), s_0=Quantity(0, "m"))
t_b = brake.stops()[0]
s_b = brake.at(t_b).s
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{brake} &=  \mathrm{ \underset{ dynamics }{ Motion } }\left( \mathrm{ a } = -2.5\ \frac{\mathrm{m}}{\mathrm{s}^{2}}, \mathrm{ \verb!v_0! } = 12\ \frac{\mathrm{m}}{\mathrm{s}}, \mathrm{ \verb!s_0! } = 0\ \mathrm{m} \right)  =  Motion(from its acceleration, a function of t)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t_{b} &=  {\mathrm{ \underset{ brake }{ stops } }\left(  \right)}_{ 0 }  = 4.8\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{b} &=  \underset{ brake.at(\verb!t_b!) }{ s }  = \left(28{\color{gray}{.80}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.65}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

- **A velocity that isn't a polynomial of the time** can be zero any number of times, so `stops()` then needs `until=`, the last time to look at.
- **A turn about a fixed axis** is the same motion with an angle, an angular velocity and an angular acceleration: `kj.dynamics.Motion(a=Quantity(4, "rad/s^2"), v_0=Quantity(0, "rad/s"), s_0=Quantity(0, "rad"))`.
- **An uncertainty** in what is given, or in a starting value, is followed into the three and into every value read from them.

### From where it is, or how fast it moves

Forces often give an acceleration that isn't known as a function of time. A spring's depends on where the particle is, and drag depends on how fast it moves. Write the acceleration with that variable, and say which it is with `position=` or `velocity=` in place of `time=`. Here a mass on a spring is let go 200 mm from where it would rest:

```python
x = kj.Variable("m", name="x")
mass = kj.dynamics.Motion(a=-Quantity(4, "1/s^2")*x, position=x,
                          s_0=Quantity(200, "mm"), v_0=Quantity(0, "m/s"))
mass.plot(until=Quantity(4, "s"));
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/dynamics-6.png)
<!-- kj:end -->

`at` takes a position or a velocity in place of a time, and gives the instant the particle first has it. The mass passes through its rest position at

```python
%%kilojoule
middle = mass.at(s=Quantity(0, "m"))
t_m = middle.t
v_m = middle.v
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{middle} &=  \mathrm{ \underset{ mass }{ at } }\left( \mathrm{ s } = 0\ \mathrm{m} \right)  =  State(t=0.7854 s, s=0 mm, v=-400 mm/s, a=0 mm/s²)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t_{m} &=  \underset{ middle }{ t }  = 0.7854\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{m} &=  \underset{ middle }{ v }  = -400.0\ \frac{\mathrm{mm}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

A stone that falls from rest with a drag that grows as the square of its speed:

```python
w = kj.Variable("m/s", name="w")
stone = kj.dynamics.Motion(a=Quantity(9.81, "m/s^2", exact=True) - Quantity(0.02, "1/m", exact=True)*w**2, velocity=w,
                           s_0=Quantity(0, "m"), v_0=Quantity(0, "m/s"))
```

```python
%%kilojoule
stone.steps(Quantity(2, "s"))
```

<!-- kj:output -->
> [!example] Output
>
> **Motion along a line.** The acceleration is known as a function of the velocity:
>
> $$a = 9.81 - 0.02 w^{2}\ \frac{\mathrm{m}}{\mathrm{s}^{2}}$$
>
> Acceleration of a particle:
>
> $$
> \begin{aligned}
>   a &= \frac{ \mathrm{d} v }{ \mathrm{d} t }
> \end{aligned}
> $$
>
> where $a$ is the acceleration, $v$ is the velocity, and $t$ is the time. The acceleration is the slope of the velocity plotted against time. With the same sign as the velocity the particle speeds up, and with the other sign it slows down.
>
> The position and the velocity are found from it numerically: from the start, each short step of time changes the position by the velocity times the step and the velocity by the acceleration times the step, with steps short enough that their error is left out of the digits shown.
>
> At the time asked for it gives
>
> | Result | |
> | --- | --- |
> | time, $t_1$ | 2 s |
> | position, $s_1$ | 17.489 m |
> | velocity, $v_1$ | 15.71 m/s |
>
> The time is the integral of dv/a from the start to there, and the change in position that of v dv/a, which check it:
>
> $$
> \begin{aligned}
>   t_{\mathrm{check}} &=  t_{0} + \int_{ v_{0} }^{ v_{1} } \frac{ 1 }{ a } \thinspace\mathrm{d} w \\
>     &= 0.0\ \mathrm{s} + \int_{ 0\ \frac{\mathrm{m}}{\mathrm{s}} }^{ 15.71\ \frac{\mathrm{m}}{\mathrm{s}} } \frac{ 1 }{ \left( 9.81 - 0.02 w^{2} \right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}} } \thinspace\mathrm{d} w \\
>     &= 2.0\ \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{\mathrm{check}} &=  s_{0} + \int_{ v_{0} }^{ v_{1} } \frac{ w }{ a } \thinspace\mathrm{d} w \\
>     &= 0\ \mathrm{m} + \int_{ 0\ \frac{\mathrm{m}}{\mathrm{s}} }^{ 15.71\ \frac{\mathrm{m}}{\mathrm{s}} } \frac{ w }{ \left( 9.81 - 0.02 w^{2} \right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}} } \thinspace\mathrm{d} w \\
>     &= 17.489\ \mathrm{m}
> \end{aligned}
> $$
<!-- kj:end -->

- **The motion is integrated numerically** from its start, since few of these have a formula for the position in terms of time. `.s`, `.v` and `.a` are functions of time all the same, and `kj.at(mass.v, t=...)` gives one's value.
- **`steps(t)` checks the solution** at a time by another route: the integrals that leave time out, done from the start to where the particle is then.
- **A velocity known as a function of position** is given the same way: `kj.dynamics.Motion(v=Quantity(2, "1/s")*x, position=x, s_0=Quantity(1, "m"))`.
- **`at(s=...)` looks for the first time** and stops looking after a while if the particle never gets there. `until=` says how far to look. `stops()` always needs it here.
- **An uncertainty**, in the start or in the function itself, is followed by integrating again with each uncertain value raised and lowered.

### From a graph

A graph made of straight pieces is given by its corners. The slopes of the pieces and the areas under them give the other two exactly. A car speeds up for 10 s, holds 15 m/s for 20 s, and stops in 15 s:

```python
trip = kj.dynamics.Motion.from_graph(t=Quantity([0, 10, 30, 45], "s"), v=Quantity([0, 15, 15, 0], "m/s"),
                                     s_0=Quantity(0, "m"))
trip.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/dynamics-9.png)
<!-- kj:end -->

```python
%%kilojoule
trip
```

<!-- kj:output -->
> [!example] Output
>
> **Motion along a line.** The velocity is a graph of straight pieces. Over each straight piece the acceleration is its slope, and the change in position is the area under it, a trapezoid:
>
> $$
> \begin{aligned}
>   a_{12} &=  \frac{  v_{2} - v_{1}  }{  t_{2} - t_{1}  } \\
>     &= \frac{  15\ \frac{\mathrm{m}}{\mathrm{s}} - 0\ \frac{\mathrm{m}}{\mathrm{s}}  }{  10\ \mathrm{s} - 0\ \mathrm{s}  } \\
>     &= 1.5\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{2} &=  s_{1} +  \frac{ v_{1} + v_{2} }{ 2 }  \cdot  \left(  t_{2} - t_{1}  \right) \\
>     &= 0\ \mathrm{m} +  \frac{ 0\ \frac{\mathrm{m}}{\mathrm{s}} + 15\ \frac{\mathrm{m}}{\mathrm{s}} }{ 2 }  \cdot  \left(  10\ \mathrm{s} - 0\ \mathrm{s}  \right) \\
>     &= 75.0\ \mathrm{m}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{23} &=  \frac{  v_{3} - v_{2}  }{  t_{3} - t_{2}  } \\
>     &= \frac{  15\ \frac{\mathrm{m}}{\mathrm{s}} - 15\ \frac{\mathrm{m}}{\mathrm{s}}  }{  30\ \mathrm{s} - 10\ \mathrm{s}  } \\
>     &= 0.0\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{3} &=  s_{2} +  \frac{ v_{2} + v_{3} }{ 2 }  \cdot  \left(  t_{3} - t_{2}  \right) \\
>     &= 75.0\ \mathrm{m} +  \frac{ 15\ \frac{\mathrm{m}}{\mathrm{s}} + 15\ \frac{\mathrm{m}}{\mathrm{s}} }{ 2 }  \cdot  \left(  30\ \mathrm{s} - 10\ \mathrm{s}  \right) \\
>     &= 375.0\ \mathrm{m}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{34} &=  \frac{  v_{4} - v_{3}  }{  t_{4} - t_{3}  } \\
>     &= \frac{  0\ \frac{\mathrm{m}}{\mathrm{s}} - 15\ \frac{\mathrm{m}}{\mathrm{s}}  }{  45\ \mathrm{s} - 30\ \mathrm{s}  } \\
>     &= -1.0\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{4} &=  s_{3} +  \frac{ v_{3} + v_{4} }{ 2 }  \cdot  \left(  t_{4} - t_{3}  \right) \\
>     &= 375.0\ \mathrm{m} +  \frac{ 15\ \frac{\mathrm{m}}{\mathrm{s}} + 0\ \frac{\mathrm{m}}{\mathrm{s}} }{ 2 }  \cdot  \left(  45\ \mathrm{s} - 30\ \mathrm{s}  \right) \\
>     &= 487.5\ \mathrm{m}
> \end{aligned}
> $$
<!-- kj:end -->

It is a `Motion`, so `at`, `stops`, `distance` and the averages work as above. **A step in an acceleration** is two corners at one time: `t=Quantity([0, 2, 2, 5], "s"), a=Quantity([3, 3, -2, -2], "m/s^2")`.

### From measurements

`Motion.from_data` gives the velocity and the acceleration from a position measured at a number of times, by central differences:

```python
%%kilojoule
run = kj.dynamics.Motion.from_data(t=Quantity([0, 0.1, 0.2, 0.3, 0.4], "s", exact=True),
                                   s=Quantity([0, 5, 20, 45, 80], "mm", uncertainty=0.5))  #[hide]
v_r = run.v
a_r = run.a
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{r} &=  \underset{ run }{ v }  = \begin{pmatrix}10{\color{gray}{0.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.5}}} & 20{\color{gray}{0.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.5}}} & 30{\color{gray}{0.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.5}}}\end{pmatrix}\ \frac{\mathrm{mm}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{r} &=  \underset{ run }{ a }  = \begin{pmatrix}\left(1{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.12}}}\right)\times 10^{3} & \left(1{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.12}}}\right)\times 10^{3} & \left(1{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.12}}}\right)\times 10^{3}\end{pmatrix}\ \frac{\mathrm{mm}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

The results are for the times `run.t_mid`, all but the first and the last. Look at the uncertainties: half a millimeter in each position makes the first velocity uncertain by 3.5 percent and the acceleration, which is a difference of differences, by 12. Measuring more often with the same instrument makes both worse, not better. `run.steps()` shows how it's done.

## Along a curved path

`kj.dynamics.Path` is a particle whose position vector is known as a function of time. Its velocity and acceleration are the position's rates, as vectors:

```python
%%kilojoule
r_t = kj.vector([Quantity(2, "m/s")*t, Quantity(1, "m/s^2")*t**2])
```

```python
hook = kj.dynamics.Path(r_t, time=t)
hook.plot(until=Quantity(3, "s"));
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/dynamics-12.png)
<!-- kj:end -->

The velocity has one arrowhead and the acceleration two. The velocity is along the path; the acceleration points to the side the path curves toward.

```python
%%kilojoule
v_hook = hook.v
a_hook = hook.a
speed = hook.speed
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \boldsymbol{v}_{\mathrm{hook}} &=  \underset{ hook }{ v }  = \left\lbrace 2.0\thinspace\mathbf{i} + 2 t\thinspace\mathbf{j} \right\rbrace\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{a}_{\mathrm{hook}} &=  \underset{ hook }{ a }  = 2.0\thinspace\mathbf{j}\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{speed} &=  \underset{ hook }{ speed }  = 2.0 \left(t^{2} + 1\right)^{0.5}\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

![A particle on a curved path: its velocity along the tangent, and its acceleration in parts along the tangent and toward the center of curvature](../kilojoule/formulas/dynamics/figures/path_normal_tangential.svg)

Along the path the acceleration has a part that changes the speed and a part that turns the velocity. At one time:

```python
%%kilojoule
point = hook.at(Quantity(1, "s"))
a_t = point.a_t
a_n = point.a_n
rho = point.rho
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{point} &=  \mathrm{ \underset{ hook }{ at } }\left( 1\ \mathrm{s} \right)  =  PathPoint(t=1 s, speed=2.8284 m/s)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{t} &=  \underset{ point }{ \verb!a_t! }  = 1.4142\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{n} &=  \underset{ point }{ \verb!a_n! }  = 1.4142\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho &=  \underset{ point }{ rho }  = 5.6569\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

| Result | What it is |
| --- | --- |
| `r`, `v`, `a` | the position, velocity and acceleration vectors, as expressions of the time |
| `speed` | the size of the velocity |
| `a_t`, `a_n` | the acceleration's part along the path, positive while the particle speeds up, and its part toward the center of curvature |
| `rho` | the radius of curvature of the path |
| `distance`, `theta` | in a plane: the distance from the origin, and the angle of the line to the particle |
| `v_r`, `v_theta`, `a_r`, `a_theta` | in a plane: the velocity's and the acceleration's parts along that line and across it |
| `at(t)` | all of these at one time |
| `relative_to(other)` | this particle's path as seen from another's |
| `plot(until=...)` | the path, with the velocity and the acceleration at some instants (`at=[...]` chooses them) |
| `steps()`, `steps(t)`, `formulas` | how they are reached, at a time too, and the library's formulas behind them |

### In polar coordinates

![A particle located by its distance r from a fixed point and the angle of that line: the velocity's parts along the line and across it](../kilojoule/formulas/dynamics/figures/path_polar_components.svg)

`Path.polar` takes the distance from the origin and the angle of the line to the particle, each a function of time:

```python
%%kilojoule
spiral = kj.dynamics.Path.polar(r=Quantity(0.1, "m") + Quantity(0.05, "m/s")*t, theta=Quantity(2, "rad/s")*t, time=t)
there = spiral.at(Quantity(1.5, "s"))
v_r = there.v_r
v_theta = there.v_theta
a_r = there.a_r
a_theta = there.a_theta
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{spiral} &=  \mathrm{ \underset{ dynamics.Path }{ polar } }\left( \mathrm{ r } = 0.1\ \mathrm{m} +  0.05\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  t , \mathrm{ theta } =  2\ \frac{\mathrm{rad}}{\mathrm{s}}  \cdot  t , \mathrm{ time } = t \right)  =  Path(2 components, a function of t)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{there} &=  \mathrm{ \underset{ spiral }{ at } }\left( 1.5\ \mathrm{s} \right)  =  PathPoint(t=1.5 s, speed=0.35355 m/s)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{r} &=  \underset{ there }{ \verb!v_r! }  = \left(0.05{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{\theta} &=  \underset{ there }{ \verb!v_theta! }  = \left(0{\color{gray}{.35}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.11}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{r} &=  \underset{ there }{ \verb!a_r! }  = \left(-0{\color{gray}{.70}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.23}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{\theta} &=  \underset{ there }{ \verb!a_theta! }  = \left(0.2{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.023}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

The radial acceleration is negative though the distance grows steadily: the line turns, and that alone pulls the acceleration toward the origin. The transverse acceleration is the Coriolis term, twice the distance's rate times the line's.

### One particle seen from another

```python
%%kilojoule
car = kj.dynamics.Path(kj.vector([Quantity(3, "m/s")*t, Quantity(0, "m")]), time=t)
truck = kj.dynamics.Path(kj.vector([Quantity(1, "m"), Quantity(2, "m/s")*t]), time=t)
v_rel = truck.relative_to(car).v
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{car} &=  \mathrm{ \underset{ dynamics }{ Path } }\left( \left\lbrace 3\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  t\thinspace\mathbf{i} + 0\ \mathrm{m}\thinspace\mathbf{j} \right\rbrace , \mathrm{ time } = t \right) \\
>     &= \mathrm{ \underset{ dynamics }{ Path } }\left( 3 t\thinspace\mathbf{i}\ \mathrm{m}, \mathrm{ time } = t \right) \\
>     &=  Path(2 components, a function of t) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{truck} &=  \mathrm{ \underset{ dynamics }{ Path } }\left( \left\lbrace 1\ \mathrm{m}\thinspace\mathbf{i} + 2\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  t\thinspace\mathbf{j} \right\rbrace , \mathrm{ time } = t \right) \\
>     &= \mathrm{ \underset{ dynamics }{ Path } }\left( \left\lbrace 1\thinspace\mathbf{i} + 2 t\thinspace\mathbf{j} \right\rbrace\ \mathrm{m}, \mathrm{ time } = t \right) \\
>     &=  Path(2 components, a function of t) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{v}_{\mathrm{rel}} &=  \underset{ truck.\verb!relative_to!(car) }{ v }  = \left\lbrace -3.0\thinspace\mathbf{i} + 2.0\thinspace\mathbf{j} \right\rbrace\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

### A road of known shape

`kj.dynamics.Curve` is a path given by its shape, y as a function of x. The shape gives the direction and the radius of curvature at each place, and with the speed there, the velocity and the acceleration. A car brakes at 2 m/s² as it passes the bottom of a dip at 25 m/s:

```python
x = kj.Variable("m", name="x")
road = kj.dynamics.Curve(x**2/Quantity(240, "m"), x=x)
bottom = road.at(Quantity(0, "m"), speed=Quantity(25, "m/s"), a_t=Quantity(-2, "m/s^2"))
road.plot(Quantity(-80, "m"), Quantity(80, "m"), bottom);
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/dynamics-17.png)
<!-- kj:end -->

```python
%%kilojoule
bottom
```

<!-- kj:output -->
> [!example] Output
>
> **A particle on a curve of known shape.** The slope of the curve and the rate at which it changes, its first and second derivatives at this place, are
>
> | Result | |
> | --- | --- |
> | slope, dy/dx | 0 |
> | its rate of change, d²y/dx² | 0.0083333 1/m |
>
> Radius of curvature of a path:
>
> $$
> \begin{aligned}
>   \rho &=  \frac{ {\left(1 + {\mathrm{slope}}^{2}\right)}^{1.5} }{  \left| \mathrm{bend} \right| } \\
>     &= \frac{ {\left(1 + {0.0}^{2}\right)}^{1.5} }{  \left| 0.0083333\ \frac{1}{\mathrm{m}} \right| } \\
>     &= 120.0\ \mathrm{m}
> \end{aligned}
> $$
>
> where $\rho$ is the radius of curvature, $\mathrm{slope}$ is the slope of the path, and $\mathrm{bend}$ is the rate at which the slope changes along $x$. It is the radius of the circle that fits the path best at the point. Where the slope doesn't change the path is straight there and the radius is infinite.
>
> Normal acceleration:
>
> $$
> \begin{aligned}
>   a_{n} &=  \frac{ {\mathrm{speed}}^{2} }{ \rho } \\
>     &= \frac{ {\left(25\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} }{ 120.0\ \mathrm{m} } \\
>     &= 5.2083\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> where $a_{n}$ is the normal acceleration, toward the center of curvature; $\mathrm{speed}$ is the speed; and $\rho$ is the radius of curvature of the path. It is there whenever the path curves, at a constant speed too, since the velocity is changing direction. It always points to the inside of the curve. On a circle the radius of curvature is the circle's radius; on a straight path it is infinite and this component is zero.
>
> Acceleration from its normal and tangential components:
>
> $$
> \begin{aligned}
>   a &=  \sqrt{{a_{t}}^{2} + {a_{n}}^{2}} \\
>     &= \sqrt{{\left(-2\ \frac{\mathrm{m}}{\mathrm{s}^{2}} \right)}^{2} + {\left(5.2083\ \frac{\mathrm{m}}{\mathrm{s}^{2}} \right)}^{2}} \\
>     &= 5.5791\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> where $a$ is the size of the acceleration, $a_{t}$ is the tangential acceleration, and $a_{n}$ is the normal acceleration.
<!-- kj:end -->

- `bottom.v` and `bottom.a` are vectors, `bottom.a_n` the part toward the center of curvature, `bottom.rho` the radius and `bottom.angle` the road's angle above the horizontal.
- **A steady speed** needs no `a_t`. `backward=True` is for a particle moving toward smaller x.

## Particles tied together

A rope, a rod or a surface ties the positions of two particles together by an equation. The rate of change of that equation ties their velocities, and its second rate of change their accelerations. Write the equation once, and take its derivative on a line of its own:

![Two blocks joined by a rope over pulleys, each located from a fixed line along its own direction of motion](../kilojoule/formulas/dynamics/figures/rope_and_pulleys.svg)

```python
%%kilojoule --solve
v_A = Quantity(3, "m/s")
a_A = Quantity(-2, "m/s^2")
kj.d(2*s_A + s_B == l)/kj.d(t)
kj.d(2*s_A + s_B == l, 2)/kj.d(t)**2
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
> $$
> \begin{aligned}
>   a_{A} &=  -2\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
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
> **Solved** line 4 for $v_{B}$, symbolically:
>
> $$
> \begin{aligned}
>   v_{B} &= - 2 \cdot v_{A} \\
>     &= - 2 \cdot 3\ \frac{\mathrm{m}}{\mathrm{s}} \\
>     &= -6.0\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> The second rate of change of $2  \cdot  s_{A}  + s_{B} = l$:
>
> $$
> \begin{aligned}
>    2  \cdot  a_{A}  + a_{B} &= 0
> \end{aligned}
> $$
>
> **Solved** line 5 for $a_{B}$, symbolically:
>
> $$
> \begin{aligned}
>   a_{B} &= - 2 \cdot a_{A} \\
>     &= - 2 \cdot \left( -2\ \frac{\mathrm{m}}{\mathrm{s}^{2}} \right) \\
>     &= 4.0\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
<!-- kj:end -->

- **The names say what changes with time.** The rate of a position `s_A` is the velocity `v_A`, that of a velocity `v_A` the acceleration `a_A`, and that of an angle `theta_2` the angular velocity `omega_2`, whose own rate is `alpha_2`. This is under `kj.setup("dynamics")`.
- **A coordinate** `x_B`, `y_B` or `z_B` has the rate `xdot_B`, shown as $\dot{x}_ B$, and the second rate `xddot_B`.
- **Every other name is a constant**: the rope's length `l`, a radius `r_2`, a height `h`. Say that one varies with `varying=`, and its rate is shown with a dot: `kj.d(L**2 == x_B**2 + h**2, varying=L)/kj.d(t)` has `Ldot` in it.
- **Nothing has to have a value for the derivative**: the rope's length isn't needed to relate the velocities.
- **The equation** can have sums, products, quotients, powers, square roots, sines, cosines, tangents, exponentials and logarithms.

## A projectile

`kj.dynamics.Projectile` is a particle in flight under gravity alone. Give its launch speed and angle:

```python
shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
shot.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/dynamics-20.png)
<!-- kj:end -->

![A projectile: its launch speed and angle, the height of its peak and its range over level ground](../kilojoule/formulas/dynamics/figures/projectile_path.svg)

The results are read from it:

```python
%%kilojoule
R = shot.range
t_f = shot.time_of_flight
h = shot.peak_height
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   R &=  \underset{ shot }{ range }  = 35.324\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t_{f} &=  \underset{ shot }{ \verb!time_of_flight! }  = 2.0394\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h &=  \underset{ shot }{ \verb!peak_height! }  = 5.0986\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

| Given | |
| --- | --- |
| `v_0=`, `angle=` | the launch speed, and the launch angle above the horizontal (negative for a launch downward) |
| `y_0=` | the height it is launched from, above the ground it lands on (default: the ground) |
| `g=` | the gravitational acceleration (default: standard gravity, 9.80665 m/s²) |
| `range=` | in place of the speed or the angle: the horizontal distance to where it lands |
| `target=(x, y)` | in place of the speed or the angle: a point its path passes |
| `path=` | `"low"` or `"high"`: which of the two angles that reach a point |

| Result | What it is |
| --- | --- |
| `v_0`, `angle`, `y_0`, `g` | the launch, as given or found |
| `angles` | both launch angles that reach the point given, low and then high |
| `range`, `time_of_flight` | where and when it lands |
| `peak_height`, `peak` | the greatest height above the ground, and the instant it is there |
| `impact`, `impact_speed`, `impact_angle` | the instant it lands, and how it is moving then |
| `at(t=...)`, `at(x=...)` | the projectile at an instant |
| `plot()` | the path, with the velocity at the launch, the peak and the landing |
| `steps()`, `formulas` | how the results are reached, and the library's formulas behind them |

The ground is level, at y = 0, and the launch is at x = 0. A value with units is a quantity: a plain number for the speed is an error, not a guess at its units.

### From a height

```python
cliff = kj.dynamics.Projectile(v_0=Quantity(15, "m/s"), angle=Quantity(20, "deg"), y_0=Quantity(30, "m"))
cliff.plot()
cliff
```

<!-- kj:output -->
> [!example] Output
>
> **Projectile(v_0=15 m/s, angle=20 deg, y_0=30 m)**
>
> | launch speed | 15 m/s |
> | --- | --- |
> | launch angle | 20 deg |
> | time of flight | 3.0514 s |
> | range | 43.01 m |
> | peak height | 31.342 m |
> | impact speed | 28.52 m/s |
> | impact angle | -60.381 deg |
>
> ![What the cell draws](_static/guides/dynamics-22.png)
<!-- kj:end -->

### Aiming

A launch speed reaches a point by two paths, a low one and a high one. With `range=` or `target=` in place of the angle, the tool finds both:

```python
%%kilojoule
lob = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), range=Quantity(30, "m"), path="high")
theta = lob.angle
theta_low = lob.angles[0]
t_f = lob.time_of_flight
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{lob} &=  \mathrm{ \underset{ dynamics }{ Projectile } }\left( \mathrm{ \verb!v_0! } = 20\ \frac{\mathrm{m}}{\mathrm{s}}, \mathrm{ range } = 30\ \mathrm{m}, \mathrm{ path } = high \right)  =  Projectile(v_0=20 m/s, angle=66.325 deg, y_0=0 m)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta &=  \underset{ lob }{ angle }  = 66.325\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta_{\mathrm{low}} &=  {\underset{ lob }{ angles }}_{ 0 }  = 23.675\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t_{f} &=  \underset{ lob }{ \verb!time_of_flight! }  = 3.7356\ \mathrm{s} 
> \end{aligned}
> $$
<!-- kj:end -->

With the angle given, it finds the speed:

```python
%%kilojoule
pass_ = kj.dynamics.Projectile(angle=Quantity(40, "deg"), target=(Quantity(25, "m"), Quantity(4, "m")), y_0=Quantity(1.5, "m"))
v_0 = pass_.v_0
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{pass}_{} &=  \mathrm{ \underset{ dynamics }{ Projectile } }\left( \mathrm{ angle } = 40\ \mathrm{deg}, \mathrm{ target } = \left( 25\ \mathrm{m}, 4\ \mathrm{m} \right), \mathrm{ \verb!y_0! } = 1.5\ \mathrm{m} \right)  =  Projectile(v_0=16.812 m/s, angle=40 deg, y_0=1.5 m)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{0} &=  \underset{ pass\_ }{ \verb!v_0! }  = \left(16.8{\color{gray}{12}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.026}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

A point the launch can't reach is an error that says how far it gets:

<!-- kj:raises -->
```python
kj.dynamics.Projectile(v_0=Quantity(5, "m/s"), range=Quantity(30, "m"))
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> ValueError: at 5 m/s the projectile can't reach a point 30 m away and 0 m above its launch: the farthest it gets at that height is 2.5493 m
> ```
<!-- kj:end -->

### At an instant

```python
%%kilojoule
then = shot.at(t=Quantity(1.2, "s"))
r_1 = then.position
v_1 = then.velocity
speed = then.speed
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{then} &=  \mathrm{ \underset{ shot }{ at } }\left( \mathrm{ t } = 1.2\ \mathrm{s} \right)  =  Instant(t=1.2 s, x=20.785 m, y=4.9392 m, speed=17.411 m/s)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{r}_{1} &=  \underset{ then }{ position }  = \left\lbrace\left( 20{\color{gray}{.78}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.98}}} \right)\thinspace\mathbf{i} + \left( 4{\color{gray}{.94}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.10}}} \right)\thinspace\mathbf{j} \right\rbrace\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{v}_{1} &=  \underset{ then }{ velocity }  = \left\lbrace 17.321\thinspace\mathbf{i} - \left( 1{\color{gray}{.77}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.55}}} \right)\thinspace\mathbf{j} \right\rbrace\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{speed} &=  \underset{ then }{ speed }  = \left(17.4{\color{gray}{11}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.056}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

`at(x=...)` takes a horizontal distance in place of the time.

### The steps

A line of a `%%kilojoule` cell that ends in the tool shows how its results are reached, with the library's formulas. `cliff.steps()` gives the same in a plain cell, and `cliff.steps().source` the lines themselves, to copy and change:

```python
%%kilojoule
cliff
```

<!-- kj:output -->
> [!example] Output
>
> **A projectile.** Nothing acts on it but gravity, so its horizontal velocity stays what it was at launch, and vertically it has the constant acceleration g downward.
>
> The horizontal velocity, which it keeps:
>
> $$
> \begin{aligned}
>   v_{x} &=   v_{0}  \cdot  \mathrm{ cos }\left( \theta \right) \\
>     &=  15\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \mathrm{ cos }\left( 20\ \mathrm{deg} \right) \\
>     &= 14.095\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> It lands when its height is the ground's, which is the later of the two times at which the height's equation gives zero:
>
> $$
> \begin{aligned}
>   t_{f} &=  \mathrm{ \underset{ formulas.\verb!projectile_height! }{ evaluate } }\left( t, \mathrm{ y } = 0\ \mathrm{m}, \mathrm{ \verb!y_0! } = y_{0}, \mathrm{ \verb!v_0! } = v_{0}, \mathrm{ theta } = \theta, \mathrm{ g } = g \right)  = \mathrm{ \underset{ formulas.\verb!projectile_height! }{ evaluate } }\left( t, \mathrm{ y } = 0\ \mathrm{m}, \mathrm{ \verb!y_0! } = 30\ \mathrm{m}, \mathrm{ \verb!v_0! } = 15\ \frac{\mathrm{m}}{\mathrm{s}}, \mathrm{ theta } = 20\ \mathrm{deg}, \mathrm{ g } = 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}} \right) = 3.0514\ \mathrm{s}
> \end{aligned}
> $$
>
> By then it has covered the distance
>
> Projectile: horizontal position:
>
> $$
> \begin{aligned}
>   R &=  x_{0} +   v_{0}  \cdot  \mathrm{ cos }\left( \theta \right)   \cdot  t_{f} \\
>     &= 0\ \mathrm{m} +   15\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \mathrm{ cos }\left( 20\ \mathrm{deg} \right)   \cdot  3.0514\ \mathrm{s} \\
>     &= 43.01\ \mathrm{m}
> \end{aligned}
> $$
>
> where $R$ is the horizontal position at time $t$, $v_{0}$ is the launch speed, $\theta$ is the launch angle above the horizontal, $t_{f}$ is the time since launch, and $x_{0} = 0\ \mathrm{m}$ (its default). Nothing pushes a projectile sideways, so its horizontal velocity stays what it was at launch.
>
> Its vertical velocity is zero at the peak, which is above the launch by
>
> Projectile: height of the peak:
>
> $$
> \begin{aligned}
>   h_{\mathrm{rise}} &=  \frac{  {v_{0}}^{2}  \cdot  {\mathrm{ sin }\left( \theta \right)}^{2}  }{  2  \cdot  g  } \\
>     &= \frac{  {\left(15\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  \cdot  {\left(\mathrm{ sin }\left( 20\ \mathrm{deg} \right) \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \\
>     &= 1.3419\ \mathrm{m}
> \end{aligned}
> $$
>
> where $h_{\mathrm{rise}}$ is the height of the peak above the launch point and $g$ is the gravitational acceleration. At the peak the vertical velocity is zero, and the speed is the launch speed times the cosine of the launch angle.
>
> and so above the ground by
>
> $$
> \begin{aligned}
>   h &=  y_{0} + h_{\mathrm{rise}} \\
>     &= 30\ \mathrm{m} + 1.3419\ \mathrm{m} \\
>     &= 31.342\ \mathrm{m}
> \end{aligned}
> $$
>
> It lands with the vertical velocity
>
> Projectile: vertical velocity:
>
> $$
> \begin{aligned}
>   v_{\mathrm{yf}} &=    v_{0}  \cdot  \mathrm{ sin }\left( \theta \right)  -  g  \cdot  t_{f} \\
>     &=   15\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \mathrm{ sin }\left( 20\ \mathrm{deg} \right)  -  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  3.0514\ \mathrm{s} \\
>     &= -24.794\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $v_{\mathrm{yf}}$ is the vertical velocity at time $t$, positive upward. It is zero at the peak. The horizontal velocity is constant, the launch speed times the cosine of the launch angle.
>
> and so with the speed and the direction
>
> Speed from the velocity's components:
>
> $$
> \begin{aligned}
>   v_{f} &=  \sqrt{{v_{x}}^{2} + {v_{\mathrm{yf}}}^{2} + {v_{z}}^{2}} \\
>     &= \sqrt{{\left(14.095\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} + {\left(-24.794\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} + {\left(0.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}} \\
>     &= 28.52\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $v_{f}$ is the speed, $v_{x}$ is $x$ component of the velocity, $v_{\mathrm{yf}}$ is $y$ component of the velocity, and $v_{z} = 0\ \mathrm{m/s}$ (its default). The same relation gives the size of any vector from its components, an acceleration's among them.
>
> Direction of the velocity:
>
> $$
> \begin{aligned}
>   \theta_{f} &=  \mathrm{ tan }^{-1}\left( \frac{ v_{\mathrm{yf}} }{ v_{x} } \right) \\
>     &= \mathrm{ tan }^{-1}\left( \frac{ -24.794\ \frac{\mathrm{m}}{\mathrm{s}} }{ 14.095\ \frac{\mathrm{m}}{\mathrm{s}} } \right) \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad} } \right) \\
>     &= -60.381\ \mathrm{deg}
> \end{aligned}
> $$
>
> where $\theta_{f}$ is the angle of the velocity above the $x$ axis. The velocity is tangent to the path, so this is also the slope angle of the path. The arctangent gives an angle between -90 and 90 degrees: add 180 degrees for a velocity whose $x$ component is negative.
<!-- kj:end -->

### Uncertainty

A value given with an uncertainty is followed into every result:

```python
%%kilojoule
tee = kj.dynamics.Projectile(v_0=Quantity(20.0, "m/s", uncertainty=0.5), angle=Quantity(30.0, "deg", uncertainty=1.0))
R = tee.range
h = tee.peak_height
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{tee} &=  \mathrm{ \underset{ dynamics }{ Projectile } }\left( \mathrm{ \verb!v_0! } = 20{\color{gray}{.0}}\ \frac{\mathrm{m}}{\mathrm{s}}, \mathrm{ angle } = 3{\color{gray}{0}}\ \mathrm{deg} \right)  =  Projectile(v_0=20 m/s, angle=30 deg, y_0=0 m)  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   R &=  \underset{ tee }{ range }  = \left(3{\color{gray}{5.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.9}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h &=  \underset{ tee }{ \verb!peak_height! }  = \left(5{\color{gray}{.10}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.40}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

## By hand

The same flight, written as it is on paper: it lands when what it has risen and the height it started from equal what it has fallen. The solver finds the time, and the distance follows:

```python
%%kilojoule --solve
g = Quantity(9.81, "m/s^2")
v_0 = Quantity(15, "m/s")
theta_0 = Quantity(20, "deg")
y_0 = Quantity(30, "m")
y_0 + v_0*sin(theta_0)*t_land == g*t_land**2/2
x_land = v_0*cos(theta_0)*t_land
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   g &=  \left(9.81{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{0} &=  15\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta_{0} &=  20\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{0} &=  30\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{0} +   v_{0}  \cdot  \mathrm{ sin }\left( \theta_{0} \right)   \cdot  t_{\mathrm{land}}  &= \frac{  g  \cdot  {t_{\mathrm{land}}}^{2}  }{ 2 }
> \end{aligned}
> $$
>
> **Solved** line 6 for $t_{\mathrm{land}}$, symbolically (also $t_{\mathrm{land}} = -2.0048\ \mathrm{s}$, outside the bounds ($t_{\mathrm{land}}$ is a time, positive; declare bounds with Unknown(..., bounds=(low, high)) to change that)):
>
> $$
> \begin{aligned}
>   t_{\mathrm{land}} &= \frac{v_{0} \cdot 0.34202}{g} + \frac{\sqrt{2 \cdot y_{0} \cdot g + v_{0}^{2} \cdot 0.34202^{2}}}{g} \\
>     &= \frac{\left( 15\ \frac{\mathrm{m}}{\mathrm{s}} \right) \cdot \left( 0.34202 \right)}{9.81\ \frac{\mathrm{m}}{\mathrm{s}^{2}}} + \frac{\sqrt{2 \cdot 30\ \mathrm{m} \cdot 9.81\ \frac{\mathrm{m}}{\mathrm{s}^{2}} + \left( 15\ \frac{\mathrm{m}}{\mathrm{s}} \right)^{2} \cdot \left( 0.34202 \right)^{2}}}{9.81\ \frac{\mathrm{m}}{\mathrm{s}^{2}}} \\
>     &= \left(3.05{\color{gray}{08}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0011}}}\right)\ \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   x_{\mathrm{land}} &=    v_{0}  \cdot  \mathrm{ cos }\left( \theta_{0} \right)   \cdot  t_{\mathrm{land}} \\
>     &=   15\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \mathrm{ cos }\left( 20\ \mathrm{deg} \right)   \cdot  3.05{\color{gray}{08}}\ \mathrm{s} \\
>     &= \left(43.0{\color{gray}{02}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.015}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
<!-- kj:end -->

Each relation is also a formula of the library, with its figure: `kj.formulas.projectile_height`, `projectile_trajectory`, `projectile_range` and the rest of [the projectile page](formulas/dynamics-projectiles.md).

## Not here yet

- A projectile landing on a slope, or with air resistance.
- An acceleration that depends on two of the time, the position and the velocity at once, as a damped spring's does: write its [differential equation](solver.md#differential-equations) in a cell that solves.
- The uncertainty of a path drawn as a band.
