---
title: Pressure vessels, cylinders and disks
summary: Round parts loaded by pressure or by their own spin. The stresses in the thin wall of a tank or a pipe, in the thick wall of a gun barrel or a hydraulic cylinder, between a hub and the shaft it is shrunk onto, and in a spinning disk.
builds_on: [stress, plane-stress-and-plane-strain, principal-stresses, yield-criteria]
---

# Pressure vessels, cylinders and disks

## Thin walls

A tank or a pipe whose wall is thin beside its radius, a tenth of it or less, carries pressure the way a balloon does: by tension in the wall. The stress is close to uniform through the thickness, and a free-body diagram is enough to find it. No deformation needs to be considered.

Cut a cylinder lengthwise and balance half of it. The pressure on the cut's projected area pushes the halves apart, and the wall on each side holds them together. That gives the hoop stress, around the cylinder:

$$
\sigma_h = \frac{p r}{t}
$$

Cut the cylinder across and balance the end. The pressure on the end is carried by the whole ring of the wall, which gives the axial stress, along the cylinder, $pr/(2t)$.

![A thin-walled cylinder and sphere under pressure](../figures/thin_vessels.svg)

## Twice as much around as along

The hoop stress is twice the axial stress. That is why a sausage splits along its length when it is cooked, and a pipe that freezes bursts lengthwise. A lengthwise seam in a tank is loaded twice as hard as a seam around it.

A sphere has the same stress in every direction in its wall, $pr/(2t)$, half the hoop stress of a cylinder of the same radius and thickness. It is the best shape for holding pressure and the hardest to make.

The wall is in [plane stress](../../concepts/plane-stress-and-plane-strain.md), with the hoop and axial stresses as its two [principal stresses](../../concepts/principal-stresses.md). The pressure itself acts on the inside surface as a third, but it is small beside the other two when the wall is thin.

## Thick walls

When the wall isn't thin, the stress is no longer uniform through it, and how the wall deforms has to be considered. The result is Lamé's solution. The hoop stress is largest at the bore and falls toward the outside. The radial stress is compression, equal to the pressure at the bore and zero at a free outer surface.

![A thick-walled cylinder under pressure inside and outside, with the radial and hoop stresses through its wall](../figures/thick_cylinder.svg)

A consequence is that making the wall thicker has a limit. The outer material does less and less, and the hoop stress at the bore can never be less than the pressure, however thick the wall. For very high pressures, the bore is put into compression beforehand, by shrinking one cylinder onto another.

## Press and shrink fits

A hub bored slightly smaller than its shaft is forced on, or heated, slipped on and left to cool. The two then press on each other with a contact pressure, and the hub is a thick cylinder under internal pressure while the shaft is one under external pressure. The pressure follows from the condition that the two must fit: the hub's bore grows and the shaft shrinks by amounts that add up to the interference. Friction under that pressure lets the joint carry torque with no key.

![A hub shrunk onto a shaft, with the interference before assembly and the pressure between them](../figures/press_fit.svg)

## Spinning rings and disks

A flywheel, a turbine disk or a grinding wheel is loaded by its own inertia. Every piece of it needs a force toward the center to keep it on its circle, and the material supplies that force as stress. In a thin ring the hoop stress is $\rho\omega^2 r^2$: the density times the square of the rim's speed. It doesn't depend on the ring's section, so adding material doesn't help. Only a lower speed or a stronger, lighter material does.

A solid disk is stressed most at its center. A small hole at the center doubles the stress there.

## Choosing a formula

| The question | Formula |
|---|---|
| Stress around a thin cylinder | [Hoop stress](../thin_cylinder_hoop_stress.toml) |
| Stress along a thin cylinder with closed ends | [Axial stress](../thin_cylinder_axial_stress.toml) |
| Stress in a thin sphere | [Thin-walled sphere](../thin_sphere_stress.toml) |
| Radial or hoop stress at a radius of a thick cylinder | [Stresses in a thick-walled cylinder](../thick_cylinder_stress.toml) |
| Stress along a thick cylinder with closed ends | [Axial stress in a thick-walled cylinder](../thick_cylinder_axial_stress.toml) |
| Contact pressure of a press or shrink fit | [Press fit pressure](../press_fit_pressure.toml) |
| Hoop stress in a thin spinning ring | [Spinning ring](../rotating_ring_stress.toml) |
| Largest stress in a spinning disk, solid or with a bore | [Spinning disk](../rotating_disk_stress.toml) |

Use the thin-wall formulas when the radius is at least ten times the thickness. Below that they underestimate the stress at the bore, and the thick-wall formulas are needed. The pressure is the gauge pressure, the pressure inside above the pressure outside. These formulas give the stresses away from the ends, nozzles and supports, where the wall bends locally.

## Example: a compressed-air tank

A cylindrical air tank has an inner radius of 300 mm and a wall 6 mm thick, with hemispherical ends of the same thickness. It holds air at a gauge pressure of 1200 kPa. Its steel has a yield strength of 250 MPa. Find the stresses in the wall of the cylinder and of the ends, and the factor of safety against yielding.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
p_tank = Quantity(1200, "kPa")
r_tank = Quantity(300, "mm")
t_wall = Quantity(6, "mm")
S_y = Quantity(250, "MPa")
tau_xy = Quantity(0, "MPa")
```

The radius is fifty times the thickness, so the wall is thin. The hoop and axial stresses are principal stresses, with no shear stress on an element lined up with the cylinder.

```python
%%kilojoule
sigma_h = kj.formulas.thin_cylinder_hoop_stress(p=p_tank, r=r_tank, t=t_wall).to("MPa")
sigma_a = kj.formulas.thin_cylinder_axial_stress(p=p_tank, r=r_tank, t=t_wall).to("MPa")
sigma_vm = kj.formulas.von_mises_stress(state="plane stress", sigma_x=sigma_h, sigma_y=sigma_a, tau_xy=tau_xy).to("MPa")
n_tank = kj.formulas.factor_of_safety(S=S_y, sigma=sigma_vm)
sigma_end = kj.formulas.thin_sphere_stress(p=p_tank, r=r_tank, t=t_wall).to("MPa")
```

<!-- kj:output -->
> [!example] Output
>
> Hoop stress in a thin-walled cylinder:
>
> $$
> \begin{aligned}
>   \sigma_{h} &=  \frac{  p_{\mathrm{tank}}  \cdot  r_{\mathrm{tank}}  }{ t_{\mathrm{wall}} } \\
>     &= \frac{  1200\ \mathrm{kPa}  \cdot  300\ \mathrm{mm}  }{ 6\ \mathrm{mm} } \cdot \left( \frac{ 1\ \mathrm{MPa} }{ 1000\ \mathrm{kPa} } \right) \\
>     &= 60.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{h}$ is the hoop stress; $p_{\mathrm{tank}}$ is the pressure inside, above the pressure outside; $r_{\mathrm{tank}}$ is the inner radius; and $t_{\mathrm{wall}}$ is the thickness of the wall. It is twice the stress along the cylinder, which is why a pipe splits lengthwise.
>
> Axial stress in a thin-walled cylinder:
>
> $$
> \begin{aligned}
>   \sigma_{a} &=  \frac{  p_{\mathrm{tank}}  \cdot  r_{\mathrm{tank}}  }{  2  \cdot  t_{\mathrm{wall}}  } \\
>     &= \frac{  1200\ \mathrm{kPa}  \cdot  300\ \mathrm{mm}  }{  2  \cdot  6\ \mathrm{mm}  } \cdot \left( \frac{ 1\ \mathrm{MPa} }{ 1000\ \mathrm{kPa} } \right) \\
>     &= 30.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{a}$ is the axial stress. The pressure on the closed ends pulls on the wall. A pipe whose ends are free to slide in their seals has none.
>
> Von Mises stress (von Mises, 1913), for state = plane stress:
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{vm}} &=  \sqrt{ {\sigma_{h}}^{2} -  \sigma_{h}  \cdot  \sigma_{a}   + {\sigma_{a}}^{2} +  3  \cdot  {\tau_{xy}}^{2} } \\
>     &= \sqrt{ {\left(60.0\ \mathrm{MPa} \right)}^{2} -  60.0\ \mathrm{MPa}  \cdot  30.0\ \mathrm{MPa}   + {\left(30.0\ \mathrm{MPa} \right)}^{2} +  3  \cdot  {\left(0\ \mathrm{MPa} \right)}^{2} } \\
>     &= 51.962\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{h}$ is the normal stress along $x$, $\sigma_{a}$ is the normal stress along $y$, and $\tau_{xy}$ is the shear stress between $x$ and $y$. A ductile material yields when it reaches the yield strength of a tension test. A stress equal in all directions adds nothing to it. In pure shear it is $\sqrt{3}$ times the shear stress, so yield in shear is at 0.577 of the yield strength.
>
> Factor of safety:
>
> $$
> \begin{aligned}
>   n_{\mathrm{tank}} &=  \frac{ S_{y} }{ \sigma_{\mathrm{vm}} } \\
>     &= \frac{ 250\ \mathrm{MPa} }{ 51.962\ \mathrm{MPa} } \\
>     &= 4.8113
> \end{aligned}
> $$
>
> where $S_{y}$ is the strength of the material and $\sigma_{\mathrm{vm}}$ is the stress the part carries. The allowable stress is the strength over the factor chosen. The margin of safety is $n - 1$.
>
> Stress in a thin-walled sphere:
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{end}} &=  \frac{  p_{\mathrm{tank}}  \cdot  r_{\mathrm{tank}}  }{  2  \cdot  t_{\mathrm{wall}}  } \\
>     &= \frac{  1200\ \mathrm{kPa}  \cdot  300\ \mathrm{mm}  }{  2  \cdot  6\ \mathrm{mm}  } \cdot \left( \frac{ 1\ \mathrm{MPa} }{ 1000\ \mathrm{kPa} } \right) \\
>     &= 30.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{\mathrm{end}}$ is the stress in the wall. Half the hoop stress of a cylinder of the same radius and wall, which is why a sphere holds a given pressure with the least material.
<!-- kj:end -->

The hoop stress is 60 MPa and the axial stress 30 MPa. The von Mises stress is 52 MPa, less than the hoop stress alone, because a tension in the second direction holds back the shear that causes yielding. The factor of safety against yielding is 4.8. The hemispherical ends are at 30 MPa in every direction, half the cylinder's hoop stress, which is why the ends of a tank can be thinner than its shell.

## Where to go from here

- The two wall stresses as a state of stress, with its circle: [Stress and strain at a point](transformation.md).
- A flat end or cover, which carries pressure by bending and needs far more thickness: [Contact, springs and plates](contact-springs-plates.md).
- A tank that is filled and emptied many times, and a flaw in its weld: [Fatigue](fatigue.md) and [Stress concentration and fracture](fracture.md).
- The pressure in the fluid inside: [Fluid statics](../../fluids/theory/statics.md).
