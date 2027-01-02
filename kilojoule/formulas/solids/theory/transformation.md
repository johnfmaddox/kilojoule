---
title: Stress and strain at a point
summary: The stress at a point looks different on every plane through it. How the stresses change as the plane turns, the planes on which the normal stress and the shear stress are largest, Mohr's circle, and the same for strain, with the rosettes that measure it.
builds_on: [stress, strain, principal-stresses, plane-stress-and-plane-strain, hookes-law]
---

# Stress and strain at a point

## More than one number

The formulas for bars, shafts and beams give the [stress](../../concepts/stress.md) on a cross-section. That isn't the whole story of the point. A bar in pure tension has shear stress on every tilted plane through it, and a shaft in pure torsion has tension on planes at 45 degrees. A material fails on whichever plane is worst for it, not on the one the analysis happened to cut.

To describe the stress at a point, take a small square element there with its sides along $x$ and $y$. Its faces carry the normal stresses $\sigma_x$ and $\sigma_y$ and a shear stress $\tau_{xy}$. These three numbers fix the stresses on every other plane. Most points of interest are on a free surface, where nothing acts across the thickness: that is [plane stress](../../concepts/plane-stress-and-plane-strain.md).

![The stresses on a small cube of material](../figures/stress_element.svg)

## Turning the element

Cut the element along a plane at an angle $\theta$ and balance the forces on the wedge that is left. The result is the pair of transformation equations, which give the normal and the shear stress on the tilted plane from $\sigma_x$, $\sigma_y$, $\tau_{xy}$ and $2\theta$. They are statics and nothing more. The state of stress hasn't changed, only the directions it is described in.

One thing stays the same as the element turns: the sum of the two normal stresses.

![A plane stress element, and the same point's stresses on an element turned through an angle](../figures/stress_transformation.svg)

## Principal stresses and the largest shear stress

As the element turns, the normal stress on a face goes through a largest and a smallest value. These are the [principal stresses](../../concepts/principal-stresses.md). They act on two planes at right angles, the principal planes, and on those planes the shear stress is zero.

At 45 degrees to the principal planes the shear stress is largest. It is half the difference of the two principal stresses, and the normal stress on those planes is their average.

## Mohr's circle

All of this fits in one picture. Plot the normal stress on a plane against its shear stress, for every angle, and the points trace a circle. The center is at the average normal stress. The radius is the largest in-plane shear stress. The circle crosses the axis at the two principal stresses, and an angle $\theta$ on the element is $2\theta$ around the circle.

![Mohr's circle for plane stress, with its center, its radius and the principal stresses](../figures/mohr_circle.svg)

The circle is quick to sketch, and it checks a calculation at a glance.

## The third direction

Every point has three principal stresses, $\sigma_1 \ge \sigma_2 \ge \sigma_3$, and a Mohr's circle for each pair. The largest shear stress of all is the radius of the biggest circle, $(\sigma_1 - \sigma_3)/2$.

In plane stress the third principal stress is zero, and it has to take its place in the order. When the two in-plane principal stresses have opposite signs, zero lies between them, and the in-plane shear stress is the largest. When they have the same sign, zero is at one end, and the largest shear stress is half the larger principal stress, on planes tilted out of the surface. Forgetting this is a common mistake.

![The three Mohr's circles of a state of stress, with the largest shear stress as the radius of the outer one](../figures/mohr_circles_3d.svg)

## Strain, and measuring it

[Strain](../../concepts/strain.md) at a point transforms the same way, with half the shear strain in the place of the shear stress. It has principal strains and a Mohr's circle of its own.

This matters because strain is what can be measured. A strain gauge reads the normal strain along its own direction. Three gauges at known angles, a rosette, give three readings, enough to find $\epsilon_x$, $\epsilon_y$ and $\gamma_{xy}$. [Hooke's law](../../concepts/hookes-law.md) for plane stress then turns the strains into stresses.

![Strain rosettes: three gauges at 0, 45 and 90 degrees, and at 0, 60 and 120 degrees](../figures/strain_rosette.svg)

## Choosing a formula

| The question | Formula |
|---|---|
| Stresses on a plane at an angle | [Normal stress](../plane_stress_normal.toml) and [shear stress](../plane_stress_shear.toml) on a turned plane |
| Largest and smallest normal stress in the plane | [Principal stresses](../principal_stresses.toml), [direction of the principal planes](../principal_angle.toml) |
| Largest shear stress in the plane | [Largest in-plane shear stress](../maximum_in_plane_shear_stress.toml) |
| Largest shear stress on any plane | [Absolute maximum shear stress](../absolute_maximum_shear_stress.toml) |
| The part of a stress that only changes volume | [Mean normal stress](../mean_normal_stress.toml), [octahedral shear stress](../octahedral_shear_stress.toml) |
| Strains along another direction | [Normal strain](../plane_strain_normal.toml) and [shear strain](../plane_strain_shear.toml) on turned axes |
| Principal strains and the largest shear strain | [Principal strains](../principal_strains.toml), [largest in-plane shear strain](../maximum_in_plane_shear_strain.toml) |
| Strains from the three gauges of a rosette | [Strain rosette](../strain_rosette.toml) |

Signs carry the meaning here. Tension is positive. A positive $\tau_{xy}$ acts in the $+y$ direction on the face whose outward normal is $+x$. Angles are positive counterclockwise. The [`kj.stress`](../../../../docs/stress.md) tool does the whole analysis from one element, in two or three dimensions, and draws the circle.

## Example: a point on a tank's nozzle

At a point on the surface of a fitting, a stress analysis gives $\sigma_x = 90$ MPa, $\sigma_y = 30$ MPa and $\tau_{xy} = 40$ MPa. Find the principal stresses and their direction, the largest in-plane shear stress, and the largest shear stress on any plane.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
sigma_x = Quantity(90, "MPa")
sigma_y = Quantity(30, "MPa")
tau_xy = Quantity(40, "MPa")
sigma_3 = Quantity(0, "MPa")
```

The surface is free, so the point is in plane stress, and the stress across the thickness is zero.

```python
%%kilojoule
sigma_1 = kj.formulas.principal_stresses(which="maximum", sigma_x=sigma_x, sigma_y=sigma_y, tau_xy=tau_xy).to("MPa")
sigma_2 = kj.formulas.principal_stresses(which="minimum", sigma_x=sigma_x, sigma_y=sigma_y, tau_xy=tau_xy).to("MPa")
theta_p = kj.formulas.principal_angle(sigma_x=sigma_x, sigma_y=sigma_y, tau_xy=tau_xy).to("deg")
tau_max = kj.formulas.maximum_in_plane_shear_stress(sigma_x=sigma_x, sigma_y=sigma_y, tau_xy=tau_xy).to("MPa")
tau_abs = kj.formulas.absolute_maximum_shear_stress(sigma_1=sigma_1, sigma_3=sigma_3).to("MPa")
```

<!-- kj:output -->
> [!example] Output
>
> Principal stresses in plane stress, for which = maximum:
>
> $$
> \begin{aligned}
>   \sigma_{1} &=  \frac{ \sigma_{x} + \sigma_{y} }{ 2 } + \sqrt{{\left(\frac{  \sigma_{x} - \sigma_{y}  }{ 2 }\right)}^{2} + {\tau_{xy}}^{2}} \\
>     &= \frac{ 90\ \mathrm{MPa} + 30\ \mathrm{MPa} }{ 2 } + \sqrt{{\left(\frac{  90\ \mathrm{MPa} - 30\ \mathrm{MPa}  }{ 2 }\right)}^{2} + {\left(40\ \mathrm{MPa} \right)}^{2}} \\
>     &= 110.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{1}$ is the principal stress, $\sigma_{x}$ is the normal stress on the $x$ face, $\sigma_{y}$ is the normal stress on the $y$ face, and $\tau_{xy}$ is the shear stress on the $x$ face along $y$. They act on planes at right angles that carry no shear stress. The third principal stress of plane stress is zero, and can lie between these two or outside them.
>
> Principal stresses in plane stress, for which = minimum:
>
> $$
> \begin{aligned}
>   \sigma_{2} &=   \frac{ \sigma_{x} + \sigma_{y} }{ 2 } - \sqrt{{\left(\frac{  \sigma_{x} - \sigma_{y}  }{ 2 }\right)}^{2} + {\tau_{xy}}^{2}} \\
>     &=  \frac{ 90\ \mathrm{MPa} + 30\ \mathrm{MPa} }{ 2 } - \sqrt{{\left(\frac{  90\ \mathrm{MPa} - 30\ \mathrm{MPa}  }{ 2 }\right)}^{2} + {\left(40\ \mathrm{MPa} \right)}^{2}} \\
>     &= 10.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{2}$ is the principal stress. They act on planes at right angles that carry no shear stress. The third principal stress of plane stress is zero, and can lie between these two or outside them.
>
> Direction of the principal planes:
>
> $$
> \begin{aligned}
>   \theta_{p} &=  \frac{ \mathrm{ tan }^{-1}\left( \frac{  2  \cdot  \tau_{xy}  }{  \sigma_{x} - \sigma_{y}  } \right) }{ 2 } \\
>     &= \frac{ \mathrm{ tan }^{-1}\left( \frac{  2  \cdot  40\ \mathrm{MPa}  }{  90\ \mathrm{MPa} - 30\ \mathrm{MPa}  } \right) }{ 2 } \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad} } \right) \\
>     &= 26.565\ \mathrm{deg}
> \end{aligned}
> $$
>
> where $\theta_{p}$ is the angle of a principal plane's normal from the $x$ axis. The other principal plane is at right angles to it, and the planes of largest shear stress are at 45 degrees to both.
>
> Largest in-plane shear stress:
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{max}} &=  \sqrt{{\left(\frac{  \sigma_{x} - \sigma_{y}  }{ 2 }\right)}^{2} + {\tau_{xy}}^{2}} \\
>     &= \sqrt{{\left(\frac{  90\ \mathrm{MPa} - 30\ \mathrm{MPa}  }{ 2 }\right)}^{2} + {\left(40\ \mathrm{MPa} \right)}^{2}} \\
>     &= 50.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> Its planes are at 45 degrees to the principal planes and carry the average normal stress, $(\sigma_x + \sigma_y)/2$, as well. It is half the difference of the two in-plane principal stresses.
>
> Absolute maximum shear stress:
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{abs}} &=  \frac{  \sigma_{1} - \sigma_{3}  }{ 2 } \\
>     &= \frac{  110.0\ \mathrm{MPa} - 0\ \mathrm{MPa}  }{ 2 } \\
>     &= 55.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{1}$ is the largest principal stress and $\sigma_{3}$ is the smallest principal stress. In plane stress the principal stress normal to the plane is zero and counts as one of the three: when the two in-plane ones have the same sign, the largest shear stress is half the larger of them, on a plane tilted out of the $x$-$y$ plane.
<!-- kj:end -->

The circle has its center at 60 MPa and a radius of 50 MPa, so the principal stresses are 110 MPa and 10 MPa, on planes turned 26.6 degrees from the element. Their sum is 120 MPa, the same as $\sigma_x + \sigma_y$, which is the check.

Both in-plane principal stresses are tension, so the zero stress across the thickness is the smallest of the three. The largest shear stress at the point is then 55 MPa, half of 110 MPa, and not the 50 MPa of the in-plane circle. A yield check with the in-plane value would have been on the unsafe side.

## Where to go from here

- Turning a state of stress into a verdict on yielding or fracture: [Failure criteria](failure.md).
- Where two stresses at a point come from in practice, a shaft that is bent and twisted or the wall of a tank: [Failure criteria](failure.md) and [Pressure vessels, cylinders and disks](vessels.md).
- The same transformation for a section's second moments of area, with its own principal axes: [Properties of sections](sections.md).
