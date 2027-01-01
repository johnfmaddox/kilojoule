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

`kj.dynamics` has tools for the motion of a particle, and [`kj.setup("dynamics")`](setup.md#the-dynamics-preset) gives a notebook the names the subject uses: `t`, `s`, `v`, `a`, and vectors written with unit vectors. The relations are in the formula set [Dynamics](formulas/dynamics.md), each with its figure, so a problem can be worked by hand in a `%%kilojoule` cell, with a tool to check it or to draw it.

## A projectile

`kj.dynamics.Projectile` is a particle in flight under gravity alone. Give its launch speed and angle:

```python
shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
shot.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/dynamics-1.png)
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
> ![What the cell draws](_static/guides/dynamics-3.png)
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
>   r_{1} &=  \underset{ then }{ position }  = \left( \left( 20{\color{gray}{.78}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.98}}} \right)\thinspace\mathbf{i} + \left( 4{\color{gray}{.94}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.10}}} \right)\thinspace\mathbf{j} \right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{1} &=  \underset{ then }{ velocity }  = \left( 17.321\thinspace\mathbf{i} - \left( 1{\color{gray}{.77}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.55}}} \right)\thinspace\mathbf{j} \right)\ \frac{\mathrm{m}}{\mathrm{s}} 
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
> $$
> \begin{aligned}
>   R &=  x_{0} +   v_{0}  \cdot  \mathrm{ cos }\left( \theta \right)   \cdot  t_{f} \\
>     &= 0\ \mathrm{m} +   15\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \mathrm{ cos }\left( 20\ \mathrm{deg} \right)   \cdot  3.0514\ \mathrm{s} \\
>     &= 43.01\ \mathrm{m}
> \end{aligned}
> $$
>
> Projectile: horizontal position. Nothing pushes a projectile sideways, so its horizontal velocity stays what it was at launch.
>
> Its vertical velocity is zero at the peak, which is above the launch by
>
> $$
> \begin{aligned}
>   h_{\mathrm{rise}} &=  \frac{  {v_{0}}^{2}  \cdot  {\mathrm{ sin }\left( \theta \right)}^{2}  }{  2  \cdot  g  } \\
>     &= \frac{  {\left(15\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  \cdot  {\left(\mathrm{ sin }\left( 20\ \mathrm{deg} \right) \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \\
>     &= 1.3419\ \mathrm{m}
> \end{aligned}
> $$
>
> Projectile: height of the peak. At the peak the vertical velocity is zero, and the speed is the launch speed times the cosine of the launch angle.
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
> $$
> \begin{aligned}
>   v_{\mathrm{yf}} &=    v_{0}  \cdot  \mathrm{ sin }\left( \theta \right)  -  g  \cdot  t_{f} \\
>     &=   15\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  \mathrm{ sin }\left( 20\ \mathrm{deg} \right)  -  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  3.0514\ \mathrm{s} \\
>     &= -24.794\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Projectile: vertical velocity. It is zero at the peak. The horizontal velocity is constant, the launch speed times the cosine of the launch angle.
>
> and so with the speed and the direction
>
> $$
> \begin{aligned}
>   v_{f} &=  \sqrt{{v_{x}}^{2} + {v_{\mathrm{yf}}}^{2} + {v_{z}}^{2}} \\
>     &= \sqrt{{\left(14.095\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} + {\left(-24.794\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} + {\left(0.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}} \\
>     &= 28.52\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Speed from the velocity's components. The same relation gives the size of any vector from its components, an acceleration's among them.
>
> $$
> \begin{aligned}
>   \theta_{f} &=  \mathrm{ tan }^{-1}\left( \frac{ v_{\mathrm{yf}} }{ v_{x} } \right) \\
>     &= \mathrm{ tan }^{-1}\left( \frac{ -24.794\ \frac{\mathrm{m}}{\mathrm{s}} }{ 14.095\ \frac{\mathrm{m}}{\mathrm{s}} } \right) \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad} } \right) \\
>     &= -60.381\ \mathrm{deg}
> \end{aligned}
> $$
>
> Direction of the velocity. The velocity is tangent to the path, so this is also the slope angle of the path. The arctangent gives an angle between -90 and 90 degrees: add 180 degrees for a velocity whose $x$ component is negative.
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
- `Motion`, for a particle along a line from its position, velocity or acceleration, and `Path`, for a curved path in its components.
- The uncertainty of a path drawn as a band.
