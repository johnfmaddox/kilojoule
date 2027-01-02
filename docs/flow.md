---
title: Flow fields and potential flow
status: draft
updated: 2026-12-31
---

# Flow fields and potential flow

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
kj.setup('fluids')
-->

`kj.flow.Field` is the velocity of a flow in a plane. Give it a velocity, a stream function or a velocity potential, and it finds the others, with the vorticity, the acceleration, the stagnation points, the streamlines and the pressure, and draws the flow.

```python
%%kilojoule
x = kj.Variable('m')
y = kj.Variable('m')
xy = kj.Cartesian(x, y)
U_0 = Quantity(8.0, 'm/s')
b = Quantity(3.0, '1/s')
V = kj.vector([U_0 + b*x, -b*y])
```

```python
flow = kj.flow.Field(V, xy)
flow.plot(x=(0, 10), y=(-5, 5), vectors=True);
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/flow-1.png)
<!-- kj:end -->

`import kilojoule as kj`, `from kilojoule.symbols import *` and `kj.setup('fluids')` come first, as in any notebook. The streamlines are drawn with the same flow between each two, so they are closer where the flow is faster. The results are read from the field. In a [`%%kilojoule` cell](calculations.md) each one shows as a function of x and y:

```python
%%kilojoule
psi = flow.psi
phi = flow.phi
omega_z = flow.vorticity
a = flow.acceleration
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \psi &=  \underset{ flow }{ psi }  = y \left(3 x + 8\right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \phi &=  \underset{ flow }{ phi }  = \left( 0.5 x \left(3 x + 16\right) - 1.5 y^{2} \right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}} 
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
>   \boldsymbol{a} &=  \underset{ flow }{ acceleration }  = \begin{pmatrix}9 x + 24\\ 
> 9 y\end{pmatrix}\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

The potential flows of the second half of this page add up to the flow around a body:

```python
nose = kj.flow.uniform(Quantity(10.0, 'm/s')) + kj.flow.source(Quantity(4.0, 'm^2/s'))
nose.plot(x=(-0.4, 0.8), y=(-0.4, 0.4));
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/flow-3.png)
<!-- kj:end -->

Every relation used is a formula of [the library](formulas.md) too, with its figure: `flow.formulas` lists the ones a field's results rest on.

## A field

| Given | The field |
| --- | --- |
| `kj.flow.Field(V, xy)` | from a velocity, a vector of two components |
| `kj.flow.Field(psi=..., coordinates=xy)` | from a stream function |
| `kj.flow.Field(phi=..., coordinates=xy)` | from a velocity potential |
| `kj.flow.Field(V, kj.Cylindrical(r, theta))` | in polar coordinates: the components are along r and around the origin |
| `kj.flow.Field(V, xy, time=t)` | a flow that changes with time |

> [!note] Units
>
> An input that has units is a quantity: `Quantity(10, 'm/s')`, and `Quantity(30, 'deg')` for an angle, since 30 could be in degrees or in radians. A plain number there is an error, except 0, which is the same in any units. The ranges of a window, as in `plot(x=(0, 10), y=(-5, 5))`, may be numbers: they're in the coordinates' units, like the plot's axes.

The coordinates are [variables](matrices.md#vector-calculus). In a `%%kilojoule` cell `x = kj.Variable('m')` takes its name from the line. In plain Python give it: `kj.Variable('m', name='x')`.

![The velocity at a point of a streamline, with its components u and v](../kilojoule/formulas/fluids/figures/velocity_field.svg)

| Result | What it is |
| --- | --- |
| `V`, `u`, `v`, `speed` | the velocity, its components and its magnitude (`V_r`, `V_theta` in polar coordinates) |
| `divergence`, `is_incompressible` | ∇·V, and whether it is zero everywhere, as a flow of constant density needs |
| `vorticity`, `rotation`, `is_irrotational` | the vorticity, half of it, and whether it is zero everywhere |
| `psi` | the stream function, for a flow with no divergence |
| `phi` | the velocity potential, for a flow with no vorticity |
| `acceleration` | the acceleration of a fluid particle, a vector |
| `strain_rate`, `shear_strain_rate` | the rates at which a fluid element stretches and shears |
| `at(x=..., y=...)` | all of these at one point |
| `at(field, x=..., y=...)` | one field of the flow, such as its pressure, at one point |
| `stagnation_points()` | where the velocity is zero |
| `streamline(x=..., y=...)` | the streamline through a point |
| `pathline(t, x=..., y=...)`, `streakline(t, x=..., y=...)` | a particle's path, and a line of dye, in a flow that changes with time |
| `flow_rate(a, b)` | the flow between two points, for a unit of depth |
| `circulation(radius=...)` | the circulation around a circle, or a polygon |
| `pressure(rho, ...)`, `pressure_coefficient(V_ref)` | the pressure field |
| `force(rho, radius)` | the force on what is inside a circle |
| `polar()`, `cartesian()` | the same flow in the other coordinates |
| `plot(x=..., y=...)` | the picture |
| `steps()`, `formulas` | how the results are reached, and the library's formulas behind them |

A flow whose velocity has a divergence has no stream function, and one with vorticity has no potential. Asking for one says why:

<!-- kj:raises -->
```python
kj.flow.Field(psi=Quantity(1.5, '1/s')*y**2, coordinates=xy).phi
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> ValueError: this flow has no velocity potential: its vorticity, -3 1/s, isn't zero
> ```
<!-- kj:end -->

### At a point

```python
there = flow.at(x=Quantity(2.0, 'm'), y=Quantity(1.0, 'm'))
print(there)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> at x = 2 m, y = 1 m:
>   u = (14.00 ± 0.21) m/s
>   v = (-3.00 ± 0.18) m/s
>   speed = (14.32 ± 0.22) m/s
>   vorticity = 0 1/s
>   a_x = (42.0 ± 1.3) m/s²
>   a_y = (9.00 ± 0.61) m/s²
>   psi = (14.00 ± 0.82) m²/s
>   phi = (20.50 ± 0.82) m²/s
> ```
<!-- kj:end -->

`there.V`, `there.speed`, `there.acceleration`, `there.psi` and the others are quantities.

### The steps

In a `%%kilojoule` cell, a line that ends in a field shows how its results are reached: the lines that find them by hand. `flow.steps('psi')` shows one of them, `'psi'`, `'vorticity'`, `'phi'`, `'acceleration'` or `'strain'`.

```python
%%kilojoule
flow.steps('psi')
```

<!-- kj:output -->
> [!example] Output
>
> The velocity, with its components along x and y:
>
> $$
> \begin{aligned}
>   \boldsymbol{V} &=  \begin{pmatrix}u \\
> v\end{pmatrix}  = \begin{pmatrix}3.0 x + 8.0\\ 
> - 3.0 y\end{pmatrix}\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> **The stream function**
>
> A flow of constant density conserves mass where its velocity has no divergence:
>
> Continuity of a flow of constant density:
>
> $$
> \begin{aligned}
>   \frac{ \partial u }{ \partial x } + \frac{ \partial v }{ \partial y } &= 0
> \end{aligned}
> $$
>
> where $u$ is $x$ component of the velocity, $x$ is the position along $x$, $v$ is $y$ component of the velocity, and $y$ is the position along $y$. The left side is the rate at which a fluid element's volume grows, for a unit of its volume: the sum of the rates at which it stretches along $x$ and along $y$. A velocity field that satisfies it has a stream function.
>
> $$
> \begin{aligned}
>   \mathrm{div}_{V} &=  \nabla \cdot \boldsymbol{V}  = 0.0\ \frac{1}{\mathrm{s}} 
> \end{aligned}
> $$
>
> It is zero, so a stream function exists, whose derivatives are the velocity's components:
>
> Stream function:
>
> $$
> \begin{aligned}
>   u &= \frac{ \partial \psi }{ \partial y }
> \end{aligned}
> $$
>
> where $u$ is $x$ component of the velocity, $\psi$ is the stream function, and $y$ is the position along $y$. With $v = -\partial\psi/\partial x$ for the $y$ component, the velocity it gives conserves mass whatever the function is. It is constant along each streamline, and its difference between two streamlines is the volume flow rate between them for a unit of depth.
>
> $$
> \begin{aligned}
>   v &= -\frac{ \partial \psi }{ \partial x }
> \end{aligned}
> $$
>
> Integrating the first over y, with x held, gives it up to a function of x alone, f:
>
> $$
> \begin{aligned}
>   \psi_{1} &=  \int u \thinspace\mathrm{d} y  = \int \left( 3.0 x + 8.0 \right)\ \frac{\mathrm{m}}{\mathrm{s}} \thinspace\mathrm{d} y = y \left(3.0 x + 8.0\right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> The second then gives that function's slope:
>
> $$
> \begin{aligned}
>   f' &=   -v - \frac{ \partial \psi_{1} }{ \partial x } \\
>     &=  -\left( - 3.0 y\ \frac{\mathrm{m}}{\mathrm{s}} \right) - \frac{ \partial \psi_{1} }{ \partial x } \\
>     &= 0\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> It is zero, so f is a constant, which is taken as zero: a stream function or a potential is known up to a constant.
>
> $$
> \begin{aligned}
>   \psi &=  \psi_{1}  = y \left(3.0 x + 8.0\right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

`print(flow.steps('psi').source)` gives the lines themselves, to copy into a cell of your own.

The integral in them is one this page added to kiloJoule: `kj.Integral(u, y)` of a field of x and y is its antiderivative in y with x held. `np.arctan2(y, x)` of two variables is the angle of the point, which a source's stream function needs.

![Streamlines are lines of constant stream function, and the flow between two of them is the difference of their values](../kilojoule/formulas/fluids/figures/stream_function_flow.svg)

### Streamlines

The streamline through a point has the stream function's value there. Where the equation can be solved for one coordinate, `equation` gives it, and `points` follows the line through a window for a plot:

```python
line = flow.streamline(x=Quantity(2.0, 'm'), y=Quantity(1.0, 'm'))
```

```python
%%kilojoule
psi_1 = line.psi
y_1 = line.equation[0]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \psi_{1} &=  \underset{ line }{ psi }  = \left(14{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.82}}}\right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{1} &=  {\underset{ line }{ equation }}_{ 0 }  = \frac{14}{3 x + 8}\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

`flow.plot(..., through={'x': ..., 'y': ...})` draws it in the picture.

> [!note] How a streamline is followed
>
> A streamline's points are found by following the velocity's direction from the starting point, both ways, with a Runge-Kutta method of order 5(4) that keeps its error under a relative tolerance of 1e-8. It stops where the line leaves the window, reaches a stagnation point or closes on itself. A pathline and a streakline follow particles through the changing velocity the same way.

In a steady flow the streamlines are also the paths of the particles. In a flow that changes with time they differ:

```python
t = kj.Variable('s', name='t')
waving = kj.flow.Field(kj.vector([Quantity(1.0, 'm/s'), Quantity(1.0, 'm/s')*np.sin(Quantity(2.0, '1/s')*t)]), xy, time=t)
times = (Quantity(0, 's'), Quantity(3, 's'))
path = waving.pathline(times, x=Quantity(0, 'm'), y=Quantity(0, 'm'))
streak = waving.streakline(times, x=Quantity(0, 'm'), y=Quantity(0, 'm'))
plt.plot(path.x, path.y, label='the path of the particle that starts at the origin')
plt.plot(streak.x, streak.y, '--', label='dye let out at the origin, seen at 3 s')
plt.legend();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/flow-8.png)
<!-- kj:end -->

### Pressure

For a steady flow without friction, of constant density:

- **With no vorticity,** Bernoulli's equation holds between any two points: `flow.pressure(rho, V_ref=U)` is the pressure above the pressure where the speed is `U`, and `flow.pressure_coefficient(U)` is `1 - (V/U)²`.
- **With vorticity,** Bernoulli's equation holds only along each streamline. The pressure is found from Euler's equation instead, by integrating `∇p = -ρa`, and needs a point where it is known: `flow.pressure(rho, at={'x': ..., 'y': ...})`. A flow that no pressure field can drive says so.

Each of these is a field, a function of the flow's coordinates. `flow.at(p, x=..., y=...)` gives its value at one point.

```python
%%kilojoule
omega = Quantity(3.0, '1/s')
rho_w = Quantity(1000.0, 'kg/m^3')
turning = kj.flow.Field(kj.vector([-omega*y, omega*x]), xy)
p_gage = turning.pressure(rho_w, at={'x': Quantity(0, 'm'), 'y': Quantity(0, 'm')})
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \omega &=  \left(3.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \frac{1}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{w} &=  \left(1000.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{turning} &=  \mathrm{ \underset{ flow }{ Field } }\left( \begin{pmatrix} -\omega  \cdot  y  \\
> \omega  \cdot  x \end{pmatrix}, xy \right) \\
>     &= \mathrm{ \underset{ flow }{ Field } }\left( \begin{pmatrix}- 3.0 y\\ 
> 3.0 x\end{pmatrix}\ \frac{\mathrm{m}}{\mathrm{s}}, \text{Cartesian coordinates}\ \left( x,\ y \right) \right) \\
>     &=  Field(a velocity field of x, y) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{\mathrm{gage}} &=  \mathrm{ \underset{ turning }{ pressure } }\left( \rho_{w}, \mathrm{ at } = \left\lbrace\mathtt{'x'}: 0\ \mathrm{m}, \mathtt{'y'}: 0\ \mathrm{m} \right\rbrace\right)  = \mathrm{ \underset{ turning }{ pressure } }\left( 1000.0\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}, \mathrm{ at } = \left\lbrace\mathtt{'x'}: 0\ \mathrm{m}, \mathtt{'y'}: 0\ \mathrm{m} \right\rbrace\right) = 4500 \left(x^{2} + y^{2}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
<!-- kj:end -->

`flow.plot(..., color=flow.pressure(rho, V_ref=U))` shows a pressure, or any field, as filled contours behind the streamlines; `color='speed'` and `color='vorticity'` are two it knows by name.

## Potential flows

A flow of constant density with no vorticity has a potential that satisfies Laplace's equation. The equation is linear, so such flows add, and a few simple ones make the flow around a body.

| | The flow | Stream function |
| --- | --- | --- |
| `kj.flow.uniform(U, angle)` | a uniform stream | `U (y cos α − x sin α)` |
| `kj.flow.source(m, at=(x_0, y_0))` | a line source of strength `m` (m²/s) | `m θ/(2π)` |
| `kj.flow.sink(m, at=...)` | a source of strength `−m` | |
| `kj.flow.vortex(Gamma, at=...)` | a free vortex of circulation `Γ`, positive counterclockwise | `−(Γ/2π) ln r` |
| `kj.flow.doublet(K, at=..., angle=...)` | a doublet of strength `K` (m³/s) | `−K sin θ/r` |
| `kj.flow.corner(A, n)` | the flow in a corner of angle `π/n` | `A (r/r_ref)ⁿ sin nθ` |

Each is a field of `kj.Cartesian(x, y)` with x and y in meters, unless you give it `coordinates=`. `r` and `θ` are measured from where it is.

![A line source: streamlines leave it along rays, and the lines of constant potential are circles](../kilojoule/formulas/fluids/figures/line_source.svg)
![A free vortex: the streamlines are circles, and the lines of constant potential are rays](../kilojoule/formulas/fluids/figures/line_vortex.svg)

A sum is a field like any other, and `flow.W` is its complex potential, `φ + iψ`, as a function of `x + iy`. A wall is made with an image: a vortex beside a wall is that vortex and one of the opposite turn as far behind the wall.

```python
height = Quantity(1.0, 'm')
turn = Quantity(10.0, 'm^2/s')
pair = kj.flow.vortex(turn, at=(Quantity(0, 'm'), height)) + kj.flow.vortex(-turn, at=(Quantity(0, 'm'), -height))
pair.plot(x=(-4, 4), y=(0, 4));
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/flow-10.png)
<!-- kj:end -->

### A half body

`kj.flow.HalfBody(U, m)` is a uniform stream and a source. The streamline through the stagnation point divides the stream from the source's fluid, and is the surface of a body that goes on downstream without end.

![A uniform stream and a source make the flow around a half body, which begins at the stagnation point a distance b ahead of the source](../kilojoule/formulas/fluids/figures/half_body.svg)

```python
%%kilojoule
nose = kj.flow.HalfBody(U=Quantity(10.0, 'm/s'), m=Quantity(4.0, 'm^2/s'))
nose
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{nose} &=  \mathrm{ \underset{ flow }{ HalfBody } }\left( \mathrm{ U } = 10.0\ \frac{\mathrm{m}}{\mathrm{s}}, \mathrm{ m } = 4.0\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \right)  =  HalfBody(U=10 m/s, m=4 m²/s)  
> \end{aligned}
> $$
>
> **A half body.** A uniform stream along x and a source at the origin add to the flow around it:
>
> Uniform stream: stream function:
>
> $$
> \begin{aligned}
>   \psi &=  U  \cdot  \left(   y  \cdot  \mathrm{ cos }\left( \alpha \right)  -  x  \cdot  \mathrm{ sin }\left( \alpha \right)   \right) 
> \end{aligned}
> $$
>
> where $\psi$ is the stream function, $U$ is the speed of the stream, $y$ is the position along $y$, $\alpha$ is the angle of the stream above the $x$ axis, and $x$ is the position along $x$. Along $x$ it is $U\thinspace y$: the streamlines are evenly spaced lines along the stream.
>
> Line source: stream function:
>
> $$
> \begin{aligned}
>   \psi &= \frac{  m  \cdot  \theta  }{   2  \cdot  \pi   \cdot  \mathrm{rad}_{1}  }
> \end{aligned}
> $$
>
> where $\psi$ is the stream function; $m$ is the strength of the source, the volume flow rate from it for a unit of depth; negative for a sink; and $\theta$ is the angle around the source, from the $x$ axis. The streamlines are rays from the source. Going once around the source the stream function rises by $m$, the flow that leaves it, so the angle is kept between -180 and 180 degrees and the function has a step along the negative $x$ axis.
>
> $$
> \begin{aligned}
>   \psi &=  \psi_{1} + \psi_{2} \\
>     &= 10.0 y\ \frac{\mathrm{m}^{2}}{\mathrm{s}} + 0.63662 \operatorname{atan}_{2}{\left(y,x \right)}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \\
>     &= \left( 10.0 y + 0.63662 \operatorname{atan}_{2}{\left(y,x \right)} \right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Ahead of the source its velocity, m/(2 pi r), is against the stream's. The two cancel at the stagnation point, a distance b ahead of the source:
>
> Half body: distance to the stagnation point:
>
> $$
> \begin{aligned}
>   b &=  \frac{ m }{   2  \cdot  \pi   \cdot  U  } \\
>     &= \frac{ 4.0\ \frac{\mathrm{m}^{2}}{\mathrm{s}} }{   2  \cdot   3.1416    \cdot  10.0\ \frac{\mathrm{m}}{\mathrm{s}}  } \\
>     &= \left(0.063{\color{gray}{66}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00097}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $b$ is the distance from the source to the stagnation point, $m$ is the strength of the source, and $U$ is the speed of the stream. The streamline through this point divides the stream from the source's fluid and can be taken for the surface of a body that goes on downstream without end. Far downstream the body's full width is $m/U$, or $2\thinspace\pi\thinspace b$: the source's flow moving at the stream's speed.
>
> The angle there is 180 degrees, so on the streamline through that point, the body's surface, the stream function is half the source's strength:
>
> $$
> \begin{aligned}
>   \psi_{s} &=  \frac{ m }{ 2 } \\
>     &= \frac{ 4.0\ \frac{\mathrm{m}^{2}}{\mathrm{s}} }{ 2 } \\
>     &= \left(2.0{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.028}}}\right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Setting the stream function to that value gives the surface:
>
> Half body: surface:
>
> $$
> \begin{aligned}
>   r &= \frac{  m  \cdot  \left(  \pi - \frac{ \theta }{ \mathrm{rad}_{1} }  \right)  }{    2  \cdot  \pi   \cdot  U   \cdot  \mathrm{ sin }\left( \theta \right)  }
> \end{aligned}
> $$
>
> where $r$ is the distance from the source to the surface; $m$ is the strength of the source; $\theta$ is the angle around the source, from the downstream direction; and $U$ is the speed of the stream. The streamline on which the stream function is $m/2$. At 90 degrees the half width is $\pi\thinspace b/2$, a quarter of $m/U$, and it approaches $m/(2\thinspace U)$ far downstream.
>
> Far downstream the source's fluid moves at the stream's speed, which takes the width
>
> $$
> \begin{aligned}
>   w &=  \frac{ m }{ U } \\
>     &= \frac{ 4.0\ \frac{\mathrm{m}^{2}}{\mathrm{s}} }{ 10.0\ \frac{\mathrm{m}}{\mathrm{s}} } \\
>     &= \left(0.40{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0061}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
<!-- kj:end -->

`nose.b`, `nose.width` and `nose.surface(theta)` are its dimensions, and it has every result of a field.

### An oval

`kj.flow.Oval(U, m, a)` adds a sink of the same strength a distance `2a` behind the source. All the source's fluid goes to the sink, and the body is closed: `oval.length`, `oval.width`.

![A uniform stream, a source and a sink of the same strength make the flow around an oval](../kilojoule/formulas/fluids/figures/rankine_oval.svg)

### A cylinder, and lift

`kj.flow.Cylinder(U, R, Gamma)` is a uniform stream and a doublet, which is the flow around a circular cylinder, and a vortex at its center, which gives it a circulation and a lift.

```python
cylinder = kj.flow.Cylinder(U=Quantity(10.0, 'm/s'), R=Quantity(2.0, 'm'), Gamma=Quantity(-150.0, 'm^2/s'))
cylinder.plot(x=(-6, 6), y=(-4.5, 4.5));
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/flow-12.png)
<!-- kj:end -->

```python
%%kilojoule
rho_air = Quantity(1.20, 'kg/m^3')
F_L = cylinder.lift(rho_air)
F = cylinder.force(rho_air, Quantity(3.0, 'm'))
V_top = cylinder.surface_velocity(Quantity(90, 'deg'))
theta_s = cylinder.stagnation_angle
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{air}} &=  \left(1.20{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   F_{L} &=  \mathrm{ \underset{ cylinder }{ lift } }\left( \rho_{\mathrm{air}} \right)  = \mathrm{ \underset{ cylinder }{ lift } }\left( 1.20\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} \right) = \left(18{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 13}}}\right)\ \frac{\mathrm{N}}{\mathrm{m}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{F} &=  \mathrm{ \underset{ cylinder }{ force } }\left( \rho_{\mathrm{air}}, 3.0\ \mathrm{m} \right)  = \mathrm{ \underset{ cylinder }{ force } }\left( 1.20\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}, 3.0\ \mathrm{m} \right) = \begin{pmatrix}0.0\\ 
> 18{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 13}}}\end{pmatrix}\ \frac{\mathrm{N}}{\mathrm{m}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   V_{\mathrm{top}} &=  \mathrm{ \underset{ cylinder }{ \verb!surface_velocity! } }\left( 90\ \mathrm{deg} \right)  = \left(-31{\color{gray}{.94}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.36}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta_{s} &=  \underset{ cylinder }{ \verb!stagnation_angle! }  = \left(-3{\color{gray}{6.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.2}}}\right)\ \mathrm{deg} 
> \end{aligned}
> $$
<!-- kj:end -->

`lift` is the Kutta-Joukowski theorem. `force` works for any potential flow: it is the momentum balance of the fluid inside a circle, the pressure on the circle and the momentum carried through it, integrated around it numerically. It finds the same lift, and no drag, as a potential flow must.

### Uncertainty

A value given with [an uncertainty](uncertainty.md) is followed into every result. A stagnation point moves by how far the uncertain velocity moves the place where it is zero, and a dividing streamline moves across the flow by the change of the flow between it and the point that holds it. The picture shows both: error bars on a stagnation point, and a band along the body.

```python
unsure = kj.flow.HalfBody(U=Quantity(10.0, 'm/s', uncertainty=1.0), m=Quantity(4.0, 'm^2/s', uncertainty=0.4))
unsure.plot(x=(-0.4, 0.8), y=(-0.4, 0.4), streamlines=13);
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/flow-14.png)
<!-- kj:end -->

These are first-order estimates, as a function's values are with [Monte Carlo](uncertainty.md) on too.

## A body of any shape: the panel method

`kj.flow.Panels(x, y, U=..., alpha=...)` finds the potential flow around a body given by the corners of its outline. `kj.flow.naca4('2412', chord=...)` gives the outline of a NACA four-digit airfoil.

![A body's outline as straight panels, and the distances and the angle that give the velocity one panel's source or vortex puts at a point](../kilojoule/formulas/fluids/figures/panel_method.svg)

```python
x_w, y_w = kj.flow.naca4('2412', n=160, chord=Quantity(1, 'm'))
wing = kj.flow.Panels(x_w, y_w, U=Quantity(40.0, 'm/s'), alpha=Quantity(4.0, 'deg', uncertainty=0.5))
wing.plot(color='pressure');
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/flow-15.png)
<!-- kj:end -->

```python
wing.plot_pressure();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/flow-16.png)
<!-- kj:end -->

```python
%%kilojoule
C_l = wing.C_l
C_m = wing.C_m
Gamma_w = wing.circulation
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   C_{l} &=  \underset{ wing }{ \verb!C_l! }  = 0.7{\color{gray}{37}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.060}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{m} &=  \underset{ wing }{ \verb!C_m! }  = -0.059{\color{gray}{80}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00070}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Gamma_{w} &=  \underset{ wing }{ circulation }  = \left(-1{\color{gray}{4.7}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.2}}}\right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

> [!note] What the panel method does
>
> The outline is a polygon of straight panels. Each carries a source of even strength along it, a strength of its own, and for a body that lifts every panel also carries a vortex of one strength, the same for all. The strengths solve as many linear equations: no flow crosses the middle of each panel, and the speeds on the two panels at the trailing edge are equal, so that the flow leaves the edge smoothly (the Kutta condition). `wing.steps()` shows this with the library's formulas for a panel's velocity.
>
> The answers improve with more panels: this section's lift changes by under 1 % from 160 panels to 240. It is a potential flow, with no boundary layer, no separation and no stall.

- **The first corner is the trailing edge** of a body that lifts. A blunt body, a cylinder or an oval, has none: give `lifting=False`, and it has no circulation.
- **Results:** `C_l` (from the circulation), `C_l_pressure` and `C_d_pressure` (the pressures added up: a check), `C_m` about the quarter chord, `circulation`, `lift(rho)`, and `x`, `y`, `V_t` and `C_p` at the middle of each panel. `velocity(x, y)` is the velocity anywhere.

## Not here yet

- Flows in three dimensions, and flows with an axis of symmetry: the library has the formulas for a sphere and a point source, and no field for them.
- Stream functions and potentials in symbols for the strengths: a field's functions have the numbers in them.
- A boundary layer on a panel solution, which would give a drag and a stall.
