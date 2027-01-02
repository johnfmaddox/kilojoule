---
title: Stress and strain at a point
status: draft
updated: 2026-12-31
---

# Stress and strain at a point

`kj.stress` works with the stress at one point of a loaded part. From the stresses on a small element there, a `State` finds the principal stresses and their directions, the largest shear stress, the stresses on an element turned to any angle, and the von Mises and Tresca stresses that say how near the material is to yielding. A `Strain` does the same for strains, from three values or from the readings of a strain rosette.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
state = kj.stress.State(sigma_x=Quantity(80, 'MPa'), sigma_y=Quantity(-40, 'MPa'), tau_xy=Quantity(25, 'MPa'))
state.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/stress-1.png)
<!-- kj:end -->

The results are read from the state. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
sigma_1 = state.sigma_1
sigma_3 = state.sigma_3
theta_p = state.theta_p
tau_abs = state.tau_abs
sigma_vm = state.von_mises
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \sigma_{1} &=  \underset{ state }{ \verb!sigma_1! }  = 85.0\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma_{3} &=  \underset{ state }{ \verb!sigma_3! }  = -45.0\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta_{p} &=  \underset{ state }{ \verb!theta_p! }  = 11.31\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{abs}} &=  \underset{ state }{ \verb!tau_abs! }  = 65.0\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{vm}} &=  \underset{ state }{ \verb!von_mises! }  = 114.35\ \mathrm{MPa} 
> \end{aligned}
> $$
<!-- kj:end -->

| Part | What it is |
| --- | --- |
| [`State`](#the-element-and-its-signs) | the stress at a point, in a plane or in three dimensions |
| [`state.turned(theta)`](#turning-the-element) | the same state on an element turned about z |
| [`state.safety_factor(...)`](#how-near-to-failure) | the factor of safety by a failure criterion |
| [`Strain`](#strain-and-strain-rosettes) | the strain at a point of a surface, and the stress that goes with it |

Every relation used is a formula of [the library](formulas.md) too, with its figure and its source: `state.formulas` lists the ones a state rests on.

## The element and its signs

![The stresses on a small cube of material: a normal stress on each face, and the shear stresses in the x-y plane](../kilojoule/formulas/solids/figures/stress_element.svg)

A normal stress is positive in tension. A shear stress is positive when it acts along the second axis of its name on the face whose outward normal is along the first: `tau_xy` is the stress along y on the x face. Every stress comes with its units, and a stress left out is zero.

| Given | The state |
| --- | --- |
| `sigma_x`, `sigma_y`, `tau_xy` | plane stress: nothing acts on the z faces |
| those and `sigma_z` | a normal stress along z too, as the pressure on a vessel's wall. z is still a principal direction |
| all six, with `tau_yz` and `tau_zx` | any state in three dimensions |

## Principal stresses and Mohr's circle

As the element turns about z, the normal and the shear stress on its x face trace a circle: Mohr's circle. Its center is the average normal stress, its radius the largest in-plane shear stress, and the two points where it crosses the axis are the principal stresses, on planes that carry no shear.

![Mohr's circle for plane stress: its center is the average normal stress, its radius the largest in-plane shear stress, and its ends on the axis the principal stresses](../kilojoule/formulas/solids/figures/mohr_circle.svg)

| Result | What it is |
| --- | --- |
| `sigma_1`, `sigma_2`, `sigma_3` | the three principal stresses, largest first. In plane stress the zero stress along z is one of them |
| `principal` | the two in the x-y plane, the larger first |
| `theta_p` | the angle from x, counterclockwise, to the direction of the larger in-plane principal stress |
| `sigma_avg`, `tau_max` | the circle's center and its radius, the largest in-plane shear stress |
| `theta_s` | the angle from x to the normal of a plane of that shear stress, 45° from `theta_p` |
| `tau_abs` | the largest shear stress on any plane, `(sigma_1 - sigma_3)/2` |
| `von_mises`, `tresca`, `mean`, `octahedral` | the von Mises and Tresca stresses, the mean normal stress and the octahedral shear stress |
| `directions` | the unit vectors of `sigma_1`, `sigma_2` and `sigma_3`, one to a row |

In `plot()` the shear axis points down. A point X of the circle is then the x face's stresses, Y the y face's, and turning the element counterclockwise by an angle turns the diameter XY counterclockwise by twice that angle. The thin circles are the other two of the state's three, with the stress along z.

The largest shear stress of all isn't always in the plane. When the two in-plane principal stresses have the same sign, it is half the larger one, on a plane tilted out of the x-y plane:

```python
wall = kj.stress.State(sigma_x=Quantity(120, 'MPa'), sigma_y=Quantity(60, 'MPa'))
```

```python
%%kilojoule
tau_max = wall.tau_max
tau_abs = wall.tau_abs
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{max}} &=  \underset{ wall }{ \verb!tau_max! }  = 30.0\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{abs}} &=  \underset{ wall }{ \verb!tau_abs! }  = 60.0\ \mathrm{MPa} 
> \end{aligned}
> $$
<!-- kj:end -->

## Turning the element

![A plane stress element, and the same point's stresses on an element turned through an angle](../kilojoule/formulas/solids/figures/stress_transformation.svg)

`state.turned(theta)` is the same state on an element turned counterclockwise by `theta`. Its `sigma_x`, `sigma_y` and `tau_xy` are along the turned axes, and it is a state like any other.

```python
weld = state.turned(Quantity(30, 'deg'))
```

```python
%%kilojoule
sigma_n = weld.sigma_x
tau_n = weld.tau_xy
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \sigma_{n} &=  \underset{ weld }{ \verb!sigma_x! }  = 71.651\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \tau_{n} &=  \underset{ weld }{ \verb!tau_xy! }  = -39.462\ \mathrm{MPa} 
> \end{aligned}
> $$
<!-- kj:end -->

Turned by `theta_p`, the element carries the principal stresses and no shear.

## Showing the steps

A line of a `%%kilojoule` cell that ends in a state shows how its results are reached, with the library's formulas:

```python
%%kilojoule
state
```

<!-- kj:output -->
> [!example] Output
>
> **Stress at a point.** On planes turned about z, the normal and the shear stress trace Mohr's circle. Its center is the average normal stress, and its radius the largest in-plane shear stress:
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{avg}} &=  \frac{ \sigma_{x} + \sigma_{y} }{ 2 } \\
>     &= \frac{ 80\ \mathrm{MPa} + \left( -40\ \mathrm{MPa} \right) }{ 2 } \\
>     &= 20.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> Largest in-plane shear stress:
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{max}} &=  \sqrt{{\left(\frac{  \sigma_{x} - \sigma_{y}  }{ 2 }\right)}^{2} + {\tau_{xy}}^{2}} \\
>     &= \sqrt{{\left(\frac{  80\ \mathrm{MPa} - \left( -40\ \mathrm{MPa} \right)  }{ 2 }\right)}^{2} + {\left(25\ \mathrm{MPa} \right)}^{2}} \\
>     &= 65.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{x}$ is the normal stress on the $x$ face, $\sigma_{y}$ is the normal stress on the $y$ face, and $\tau_{xy}$ is the shear stress on the $x$ face along $y$. Its planes are at 45 degrees to the principal planes and carry the average normal stress, $(\sigma_x + \sigma_y)/2$, as well. It is half the difference of the two in-plane principal stresses.
>
> The principal stresses are the ends of the circle on the axis of normal stress, on planes that carry no shear stress:
>
> Principal stresses in plane stress, for which = maximum:
>
> $$
> \begin{aligned}
>   \sigma_{p1} &=  \frac{ \sigma_{x} + \sigma_{y} }{ 2 } + \sqrt{{\left(\frac{  \sigma_{x} - \sigma_{y}  }{ 2 }\right)}^{2} + {\tau_{xy}}^{2}} \\
>     &= \frac{ 80\ \mathrm{MPa} + \left( -40\ \mathrm{MPa} \right) }{ 2 } + \sqrt{{\left(\frac{  80\ \mathrm{MPa} - \left( -40\ \mathrm{MPa} \right)  }{ 2 }\right)}^{2} + {\left(25\ \mathrm{MPa} \right)}^{2}} \\
>     &= 85.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{p1}$ is the principal stress. They act on planes at right angles that carry no shear stress. The third principal stress of plane stress is zero, and can lie between these two or outside them.
>
> Principal stresses in plane stress, for which = minimum:
>
> $$
> \begin{aligned}
>   \sigma_{p2} &=   \frac{ \sigma_{x} + \sigma_{y} }{ 2 } - \sqrt{{\left(\frac{  \sigma_{x} - \sigma_{y}  }{ 2 }\right)}^{2} + {\tau_{xy}}^{2}} \\
>     &=  \frac{ 80\ \mathrm{MPa} + \left( -40\ \mathrm{MPa} \right) }{ 2 } - \sqrt{{\left(\frac{  80\ \mathrm{MPa} - \left( -40\ \mathrm{MPa} \right)  }{ 2 }\right)}^{2} + {\left(25\ \mathrm{MPa} \right)}^{2}} \\
>     &= -45.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{p2}$ is the principal stress. They act on planes at right angles that carry no shear stress. The third principal stress of plane stress is zero, and can lie between these two or outside them.
>
> One of the two principal directions, from the x axis:
>
> Direction of the principal planes:
>
> $$
> \begin{aligned}
>   \theta_{p} &=  \frac{ \mathrm{ tan }^{-1}\left( \frac{  2  \cdot  \tau_{xy}  }{  \sigma_{x} - \sigma_{y}  } \right) }{ 2 } \\
>     &= \frac{ \mathrm{ tan }^{-1}\left( \frac{  2  \cdot  25\ \mathrm{MPa}  }{  80\ \mathrm{MPa} - \left( -40\ \mathrm{MPa} \right)  } \right) }{ 2 } \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad} } \right) \\
>     &= 11.31\ \mathrm{deg}
> \end{aligned}
> $$
>
> where $\theta_{p}$ is the angle of a principal plane's normal from the $x$ axis. The other principal plane is at right angles to it, and the planes of largest shear stress are at 45 degrees to both.
>
> Since the stress along x is the larger one, this is the direction of the larger principal stress.
>
> The stress normal to the plane is zero, which is the third principal stress. In order, the three are
>
> | Result | |
> | --- | --- |
> | sigma_1 | 85 MPa |
> | sigma_2 | 0 MPa |
> | sigma_3 | -45 MPa |
>
> The largest shear stress on any plane is half the difference of the largest and the smallest:
>
> Absolute maximum shear stress:
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{abs}} &=  \frac{  \sigma_{1} - \sigma_{3}  }{ 2 } \\
>     &= \frac{  85.0\ \mathrm{MPa} - \left( -45.0\ \mathrm{MPa} \right)  }{ 2 } \\
>     &= 65.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{1}$ is the largest principal stress and $\sigma_{3}$ is the smallest principal stress. In plane stress the principal stress normal to the plane is zero and counts as one of the three: when the two in-plane ones have the same sign, the largest shear stress is half the larger of them, on a plane tilted out of the $x$-$y$ plane.
>
> The von Mises stress is the stress of a tension test that distorts the material as much, and the Tresca stress the one with the same largest shear stress. A ductile material yields when they reach its yield strength:
>
> Von Mises stress (von Mises, 1913), for state = principal:
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{vm}} &=  \sqrt{\frac{ {\left( \sigma_{1} - \sigma_{2} \right)}^{2} + {\left( \sigma_{2} - \sigma_{3} \right)}^{2} + {\left( \sigma_{3} - \sigma_{1} \right)}^{2} }{ 2 }} \\
>     &= \sqrt{\frac{ {\left( 85.0\ \mathrm{MPa} - 0.0\ \mathrm{MPa} \right)}^{2} + {\left( 0.0\ \mathrm{MPa} - \left( -45.0\ \mathrm{MPa} \right) \right)}^{2} + {\left( -45.0\ \mathrm{MPa} - 85.0\ \mathrm{MPa} \right)}^{2} }{ 2 }} \\
>     &= 114.35\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{1}$ is a principal stress, $\sigma_{2}$ is a second principal stress, and $\sigma_{3}$ is the third principal stress. A ductile material yields when it reaches the yield strength of a tension test. A stress equal in all directions adds nothing to it. In pure shear it is $\sqrt{3}$ times the shear stress, so yield in shear is at 0.577 of the yield strength.
>
> Tresca stress (Tresca, 1864):
>
> $$
> \begin{aligned}
>   \sigma_{T} &=   \sigma_{1} - \sigma_{3} \\
>     &=  85.0\ \mathrm{MPa} - \left( -45.0\ \mathrm{MPa} \right) \\
>     &= 130.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> A ductile material yields when it reaches the yield strength of a tension test, which is when the largest shear stress reaches half the yield strength. It is never below the von Mises stress, and at most 15 % above it.
<!-- kj:end -->

`state.steps()` gives the same anywhere, and `print(state.steps().source)` the lines themselves, to copy into a cell of your own. A state in three dimensions shows the three invariants of its stress matrix, whose eigenvalues the principal stresses are.

## How near to failure

![Failure criteria in the plane of two principal stresses: the distortion energy ellipse around the maximum shear stress hexagon for a ductile material, and the Coulomb-Mohr lines for a brittle one](../kilojoule/formulas/solids/figures/yield_surfaces.svg)

`state.safety_factor(...)` is the factor by which the loads can grow before the material yields or breaks:

| Criterion | Strengths | For |
| --- | --- | --- |
| `'distortion energy'` | `S_y` | ductile materials. The default with a yield strength: the yield strength over the von Mises stress |
| `'maximum shear stress'` | `S_y` | ductile materials, a little on the safe side: the yield strength over the Tresca stress |
| `'Coulomb-Mohr'` | `S_ut`, `S_uc` | brittle materials, stronger in compression than in tension. The default with both ultimate strengths |
| `'maximum normal stress'` | `S_ut`, and `S_uc` if it differs | brittle materials, each principal stress on its own |

```python
%%kilojoule
n_yield = state.safety_factor(S_y=Quantity(250, 'MPa'))
n_tresca = state.safety_factor(S_y=Quantity(250, 'MPa'), criterion='maximum shear stress')
n_brittle = state.safety_factor(S_ut=Quantity(200, 'MPa'), S_uc=Quantity(700, 'MPa'))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   n_{\mathrm{yield}} &=  \mathrm{ \underset{ state }{ \verb!safety_factor! } }\left( \mathrm{ \verb!S_y! } = 250\ \mathrm{MPa} \right)  = 2.1863 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   n_{\mathrm{tresca}} &=  \mathrm{ \underset{ state }{ \verb!safety_factor! } }\left( \mathrm{ \verb!S_y! } = 250\ \mathrm{MPa}, \mathrm{ criterion } = maximum shear stress \right)  = 1.9231 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   n_{\mathrm{brittle}} &=  \mathrm{ \underset{ state }{ \verb!safety_factor! } }\left( \mathrm{ \verb!S_ut! } = 200\ \mathrm{MPa}, \mathrm{ \verb!S_uc! } = 700\ \mathrm{MPa} \right)  = 2.0438 
> \end{aligned}
> $$
<!-- kj:end -->

## Strain and strain rosettes

A `Strain` is the strain at a point of a surface: the normal strains along x and y and the shear strain between them, which have no units. `epsilon_1`, `epsilon_2`, `theta_p` and `gamma_max` are its principal strains, their direction and the largest shear strain, and `turned(theta)` and `plot()` work as a state's do.

A strain gauge reads the normal strain along its own direction, so three gauges in three directions give the three strains of the point. `Strain.from_rosette` takes the readings of a rectangular rosette, at 0°, 45° and 90°, or of a delta rosette, at 0°, 60° and 120°:

![Strain rosettes: three gauges at 0, 45 and 90 degrees, and at 0, 60 and 120 degrees](../kilojoule/formulas/solids/figures/strain_rosette.svg)

```python
gauges = kj.stress.Strain.from_rosette(60e-6, 135e-6, 264e-6, rosette='rectangular')
```

```python
%%kilojoule
epsilon_1 = gauges.epsilon_1
epsilon_2 = gauges.epsilon_2
theta_p = gauges.theta_p
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \epsilon_{1} &=  \underset{ gauges }{ \verb!epsilon_1! }  = 0.00026751 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon_{2} &=  \underset{ gauges }{ \verb!epsilon_2! }  = 5.6487\times 10^{-5} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta_{p} &=  \underset{ gauges }{ \verb!theta_p! }  = -82.587\ \mathrm{deg} 
> \end{aligned}
> $$
<!-- kj:end -->

`strain.stress(E=, nu=)` is the state of plane stress that causes the strain at a free surface of an isotropic elastic material, and `state.strain(E=, nu=)` goes the other way, by the generalized Hooke's law:

```python
surface = gauges.stress(E=Quantity(200, 'GPa'), nu=0.3)
```

```python
%%kilojoule
sigma_1 = surface.sigma_1
sigma_3 = surface.sigma_3
sigma_vm = surface.von_mises
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \sigma_{1} &=  \underset{ surface }{ \verb!sigma_1! }  = 62.518\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma_{3} &=  \underset{ surface }{ \verb!sigma_3! }  = 0.0\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{vm}} &=  \underset{ surface }{ \verb!von_mises! }  = 54.156\ \mathrm{MPa} 
> \end{aligned}
> $$
<!-- kj:end -->

## Uncertainty

A stress given with an uncertainty is followed into every result, as in any calculation ([Uncertainty](uncertainty.md)):

```python
measured = kj.stress.State(sigma_x=Quantity(80, 'MPa', uncertainty=4), sigma_y=Quantity(-40, 'MPa', uncertainty=4),
                           tau_xy=Quantity(25, 'MPa', uncertainty=2))
```

```python
%%kilojoule
sigma_1 = measured.sigma_1
theta_p = measured.theta_p
n = measured.safety_factor(S_y=Quantity(250, 'MPa', uncertainty=10))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \sigma_{1} &=  \underset{ measured }{ \verb!sigma_1! }  = \left(8{\color{gray}{5.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.9}}}\right)\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta_{p} &=  \underset{ measured }{ \verb!theta_p! }  = \left(11{\color{gray}{.31}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.94}}}\right)\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   n &=  \mathrm{ \underset{ measured }{ \verb!safety_factor! } }\left( \mathrm{ \verb!S_y! } = 2{\color{gray}{.5}}\times 10^{2}\ \mathrm{MPa} \right)  = 2{\color{gray}{.19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.13}}} 
> \end{aligned}
> $$
<!-- kj:end -->

## Not here yet

- The uncertainty of a state isn't drawn on Mohr's circle.
- Strains in three dimensions, and materials that aren't isotropic.
- Fatigue under a stress that changes its direction as well as its size. The library has the criteria for one stress component: `kj.formulas.fatigue_safety_factor`.
