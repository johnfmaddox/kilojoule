---
title: The velocity near a wall
status: draft
updated: 2026-12-31
---

# The velocity near a wall

`kj.wall` has the law of the wall, the one relation between distance and velocity that every turbulent flow has next to a smooth wall: the wall's scales, the velocity at a distance, the distance that is at a value of y⁺, and the velocity across a pipe.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
kj.setup('fluids')
-->

```python
rho, mu = Quantity(1.2, 'kg/m^3'), Quantity(18, 'uPa*s')
wall = kj.wall.Wall.of_plate(U=Quantity(20, 'm/s'), x=Quantity(1.5, 'm'), rho=rho, mu=mu)
wall.plot(y=Quantity([0.05, 2], 'mm'));
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/wall-1.png)
<!-- kj:end -->

The plot's lower axis is the distance from the wall in wall units, and its upper axis the same distance in millimeters for this wall. The results are read from the wall. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
u_tau = wall.u_tau
y_1 = wall.y(1)
u = wall.u(Quantity(2, 'mm'))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   u_{\tau} &=  \underset{ wall }{ \verb!u_tau! }  = \left(0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0049}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.061_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{1} &=  \mathrm{ \underset{ wall }{ y } }\left( 1 \right)  = \left(0.01{\color{#CC5F14}{8}}{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00080}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0014_{\mathrm{corr}}}}}\right)\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   u &=  \mathrm{ \underset{ wall }{ u } }\left( 2\ \mathrm{mm} \right)  = \left(1{\color{#CC5F14}{3.1}}{\color{gray}{19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.064}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.1_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

Every relation these tools use is a formula of [the formula library](formulas.md), with its figure and its source, and `wall.formulas` lists them.

## A wall

A `Wall` is a smooth wall with the shear stress a turbulent flow puts on it, and the fluid's density and viscosity. It is made one of three ways:

| Call | Where the shear stress is from |
| --- | --- |
| `kj.wall.Wall(tau_w, rho, mu)` | given |
| `kj.wall.Wall.of_plate(U=, x=, rho=, mu=)` | the local friction coefficient of a flat plate's turbulent boundary layer, a distance `x` from its leading edge |
| `kj.wall.Wall.of_pipe(V=, D=, rho=, mu=)` | the friction factor of a smooth pipe |

| Result | What it is |
| --- | --- |
| `tau_w` | the shear stress on the wall |
| `u_tau` | the friction velocity: the shear stress as a velocity |
| `viscous_length` | the kinematic viscosity over the friction velocity, the distance that is 1 in wall units |
| `sublayer_thickness` | the distance at which y⁺ is 5 |

## Distances and velocities

![The law of the wall: velocity against distance from a smooth wall, both in wall units, through the viscous sublayer, the buffer layer and the logarithmic layer](../kilojoule/formulas/fluids/figures/law_of_the_wall.svg)

| Call | What it gives |
| --- | --- |
| `wall.y_plus(y)` | a distance from the wall in wall units |
| `wall.y(y_plus)` | the distance that is at a value of y⁺ |
| `wall.u(y)` | the mean velocity at a distance |
| `wall.u_plus(y_plus)` | the velocity in wall units at a value of y⁺ |
| `wall.layer(y)` | the layer a distance is in: the viscous sublayer (to y⁺ of 5), the buffer layer (to 30) or the logarithmic layer |

The velocity is by Spalding's formula, which is the sublayer's line next to the wall and the logarithmic law far from it, with a smooth passage through the buffer layer between them.

`wall.y` is what a mesh for a simulation needs. A mesh that resolves the wall has its first cell center at a y⁺ of about 1, and one that uses a wall function has it at 30 or more:

```python
%%kilojoule
y_first = wall.y(1)
y_function = wall.y(30)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   y_{\mathrm{first}} &=  \mathrm{ \underset{ wall }{ y } }\left( 1 \right)  = \left(0.01{\color{#CC5F14}{8}}{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00080}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0014_{\mathrm{corr}}}}}\right)\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{\mathrm{function}} &=  \mathrm{ \underset{ wall }{ y } }\left( 30 \right)  = \left(0.5{\color{gray}{58}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.024}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.042_{\mathrm{corr}}}}}\right)\ \mathrm{mm} 
> \end{aligned}
> $$
<!-- kj:end -->

A line that ends in the wall shows how its scales are worked out. `wall.steps(y)` adds the velocity at a distance, by the law that holds in its layer:

```python
%%kilojoule
wall.steps(Quantity(2, 'mm'))
```

<!-- kj:output -->
> [!example] Output
>
> **The wall's scales.** Next to a wall, a turbulent flow's velocity depends on the wall's shear stress, the density and the viscosity alone.
>
> $$
> \begin{aligned}
>   \nu &=  \frac{ \mu }{ \rho } \\
>     &= \frac{ 18\ \mathrm{μPa} \cdot \mathrm{s} }{ 1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 1\ \mathrm{kg} }{ 10^{6}\ \mathrm{m} \cdot \mathrm{μPa} \cdot \mathrm{s}^{2} } \right) \\
>     &= \left(1.5{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.071}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> The shear stress on a flat plate, from the local friction coefficient of its turbulent boundary layer:
>
> $$
> \begin{aligned}
>   Re_{x} &=  \frac{  U  \cdot  x  }{ \nu } \\
>     &= \frac{  20\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  1.5\ \mathrm{m}  }{ 1.5{\color{gray}{00}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \\
>     &= \left(2{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.12}}}\right)\times 10^{6}
> \end{aligned}
> $$
>
> Flat plate, turbulent, local friction coefficient (Schlichting and Gersten, 2000):<sup>†</sup>
>
> $$
> \begin{aligned}
>   C_{f} &=   0.0592  \cdot  {Re_{x}}^{\frac{ -1 }{ 5 }} \\
>     &=  0.0592  \cdot  {\left(2{\color{gray}{.00}}\times 10^{6} \right)}^{\frac{ -1 }{ 5 }} \\
>     &= 0.003{\color{#CC5F14}{2}}{\color{gray}{52}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000039}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.00049_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $C_{f}$ is the local friction coefficient and $Re_{x}$ is the local Reynolds number. Properties at the film temperature, $T_{f} = (T_{s} + T_{\infty})/2$. $x$ is measured from the leading edge; the wall shear stress is $\tau_{s} = C_{f,x}\thinspace\rho\thinspace u_{\infty}^{2}/2$.
>
> $$
> \begin{aligned}
>   \tau_{w} &=  \frac{   C_{f}  \cdot  \rho   \cdot  {U}^{2}  }{ 2 } \\
>     &= \frac{   0.003{\color{#CC5F14}{2}}{\color{gray}{52}}  \cdot  1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}   \cdot  {\left(20\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{ 2 } \cdot \left( \frac{ 1\ \mathrm{Pa} }{ 1\ \mathrm{kg}/\left(\mathrm{m} \cdot \mathrm{s}^{2}\right) } \right) \\
>     &= \left(0{\color{#CC5F14}{.7}}{\color{gray}{80}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.030}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.12_{\mathrm{corr}}}}}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
>
> The shear stress as a velocity is the friction velocity, and the kinematic viscosity over it is the viscous length, which distances from the wall are counted in:
>
> Friction velocity:
>
> $$
> \begin{aligned}
>   u_{\tau} &=  \sqrt{\frac{ \tau_{w} }{ \rho }} \\
>     &= \sqrt{\frac{ 0{\color{#CC5F14}{.7}}{\color{gray}{80}}\ \mathrm{Pa} }{ 1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 1\ \mathrm{kg} }{ 1\ \mathrm{m} \cdot \mathrm{Pa} \cdot \mathrm{s}^{2} } \right)} \\
>     &= \left(0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0049}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.061_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $\tau_{w}$ is the shear stress on the wall and $\rho$ is the density of the fluid. It is a few percent of the stream's velocity. With the kinematic viscosity it makes the viscous length, $\nu/u_\tau$, the scale of distances from the wall.
>
> $$
> \begin{aligned}
>   \delta_{\nu} &=  \frac{ \nu }{ u_{\tau} } \\
>     &= \frac{ 1.5{\color{gray}{00}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} }{ 0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\ \frac{\mathrm{m}}{\mathrm{s}} } \cdot \left( \frac{ 10^{6}\ \mathrm{μm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(1{\color{#CC5F14}{8}}{\color{gray}{.60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.79}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.4_{\mathrm{corr}}}}}\right)\ \mathrm{μm}
> \end{aligned}
> $$
>
> The viscous sublayer reaches to 5 of those lengths, and the logarithmic layer starts at about 30. A mesh that resolves the wall has its first cell center at about 1:
>
> $$
> \begin{aligned}
>   y_{1} &=  \delta_{\nu}  = 1{\color{#CC5F14}{8}}{\color{gray}{.60}}\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{mm} }{ 1000\ \mathrm{μm} } \right) = \left(0.01{\color{#CC5F14}{8}}{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00079}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0014_{\mathrm{corr}}}}}\right)\ \mathrm{mm}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{5} &=   5  \cdot  \delta_{\nu} \\
>     &= 5  \cdot  1{\color{#CC5F14}{8}}{\color{gray}{.60}}\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{mm} }{ 1000\ \mathrm{μm} } \right) \\
>     &= \left(0.09{\color{gray}{30}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0040}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0070_{\mathrm{corr}}}}}\right)\ \mathrm{mm}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{30} &=   30  \cdot  \delta_{\nu} \\
>     &= 30  \cdot  1{\color{#CC5F14}{8}}{\color{gray}{.60}}\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{mm} }{ 1000\ \mathrm{μm} } \right) \\
>     &= \left(0.5{\color{gray}{58}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.024}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.042_{\mathrm{corr}}}}}\right)\ \mathrm{mm}
> \end{aligned}
> $$
>
> **The velocity at a distance.** The distance in wall units:
>
> Distance from a wall in wall units:
>
> $$
> \begin{aligned}
>   y_{\mathrm{plus}} &=  \frac{  y  \cdot  u_{\tau}  }{ \nu } \\
>     &= \frac{  2\ \mathrm{mm}  \cdot  0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\ \frac{\mathrm{m}}{\mathrm{s}}  }{ 1.5{\color{gray}{00}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= 10{\color{gray}{7.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.6}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 8.1_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $y_{\mathrm{plus}}$ is the distance from the wall in wall units, $y$ is the distance from the wall, and $\nu$ is the kinematic viscosity. The viscous sublayer reaches to about 5, and the logarithmic layer starts at about 30. A mesh that resolves the wall has its first cell center at about 1; one that uses a wall function has it at 30 or more.
>
> It is in the logarithmic layer, where the turbulent stresses carry the wall's shear stress:
>
> Logarithmic law of the wall (White, 2006):<sup>‡</sup>
>
> $$
> \begin{aligned}
>   u_{\mathrm{plus}} &=  \frac{ \mathrm{ ln }\left( y_{\mathrm{plus}} \right) }{ \kappa } + B \\
>     &= \frac{ \mathrm{ ln }\left( 10{\color{gray}{7.5}} \right) }{ 0.41 } + 5.0 \\
>     &= 16{\color{gray}{.41}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.10}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.18_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $u_{\mathrm{plus}}$ is the velocity over the friction velocity. It holds from about 30 wall units out to a fifth or so of the boundary layer's thickness or the pipe's radius, and is the basis of the wall functions of turbulence models. The constants are fitted to measurements and differ a little between authors.
>
> $$
> \begin{aligned}
>   u &=   u_{\mathrm{plus}}  \cdot  u_{\tau} \\
>     &=  16{\color{gray}{.41}}  \cdot  0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\ \frac{\mathrm{m}}{\mathrm{s}} \\
>     &= \left(1{\color{#CC5F14}{3.2}}{\color{gray}{33}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.062}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.1_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Spalding's formula, which `Wall.u` uses in every layer, gives 13.119 m/s.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Flat plate, turbulent, local friction coefficient: ±15 % (Schlichting and Gersten, 2000).</small><br>
> <small><sup>‡</sup> No published uncertainty was found for Logarithmic law of the wall.</small>
<!-- kj:end -->

A value given with [an uncertainty](uncertainty.md) is followed into every result, and so is the friction correlation's own, which is most of a velocity's here.

## Across a pipe

![Velocity across a pipe at one flow rate: a laminar flow's parabola and a turbulent flow's blunt profile](../kilojoule/formulas/fluids/figures/turbulent_pipe_profile.svg)

A `PipeProfile` is the mean velocity across a smooth pipe in turbulent flow, two ways. By the law of the wall, carried from the wall to the axis, with the friction velocity whose profile adds up to the pipe's mean velocity. And by the power law that stands in for it, the velocity as the distance from the wall to the power 1/n, with the same mean velocity.

```python
water = dict(rho=Quantity(998, 'kg/m^3'), mu=Quantity(1, 'mPa*s'))
profile = kj.wall.PipeProfile(V=Quantity(2, 'm/s'), D=Quantity(10, 'cm'), **water)
profile.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/wall-5.png)
<!-- kj:end -->

Results: `Re`, `u_tau`, `f` (the friction factor that goes with that friction velocity), `U_max` and `U_max_power` (the velocity on the axis by each law), and `wall`, the pipe's `Wall`. `profile.u(r)` is the velocity at a radius by the law of the wall, and `profile.u(r, law='power')` by the power law.

```python
%%kilojoule
f = profile.f
U_max = profile.U_max
u_mid = profile.u(Quantity(2.5, 'cm'))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   f &=  \underset{ profile }{ f }  = 0.016753 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   U_{\mathrm{max}} &=  \underset{ profile }{ \verb!U_max! }  = 2.339\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   u_{\mathrm{mid}} &=  \mathrm{ \underset{ profile }{ u } }\left( 2.5\ \mathrm{cm} \right)  = \left(2.18{\color{gray}{43}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0051}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

The friction factor here is what the law of the wall gives by itself. It is a few percent above the measured one, which [`kj.pipes`](pipes.md) uses: Prandtl adjusted the constants of this same derivation to fit the measurements. The power law's exponent `n` is 7 unless given; it suits Reynolds numbers near 100,000 and rises slowly with the Reynolds number.

## Not here yet

- Rough walls, whose logarithmic law is shifted by the roughness.
- The outer part of a boundary layer, where the velocity rises above the logarithmic law.
- Walls with heat transfer: the temperature's law of the wall.
