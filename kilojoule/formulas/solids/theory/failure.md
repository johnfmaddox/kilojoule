---
title: Failure criteria
summary: Rules that say when a part under stresses in several directions yields or breaks, from strengths measured in a simple tension test. Ductile and brittle materials fail in different ways and need different rules.
builds_on: [principal-stresses, strength-and-factor-of-safety, yield-criteria]
---

# Failure criteria

## One test, many states of stress

A tension test loads a material in one direction and gives its [yield strength and ultimate strength](../../concepts/strength-and-factor-of-safety.md). A real part is seldom loaded that simply. A shaft is bent and twisted at once. A tank's wall is pulled in two directions. There is no test for every combination, so a rule is needed that says which combinations are as severe as the tension test at failure. That rule is a failure criterion.

A criterion is written in the [principal stresses](../../concepts/principal-stresses.md), since they describe the state of stress without reference to any axes. The right criterion depends on how the material fails.

## Ductile materials yield

A ductile metal fails by yielding, and yielding is driven by shear. A stress that is equal in all directions doesn't cause it. Two [yield criteria](../../concepts/yield-criteria.md) follow from this.

- **Maximum shear stress (Tresca).** Yielding starts when the largest shear stress reaches its value at yield in the tension test. The equivalent stress is $\sigma_1 - \sigma_3$.
- **Distortion energy (von Mises).** Yielding starts when the energy that distorts the material's shape reaches its value at yield in the tension test. The equivalent stress is the von Mises stress, which takes all three differences of the principal stresses.

In each case the equivalent stress is compared with $S_y$, and their ratio is the factor of safety. The two agree in simple tension and differ by at most 15 %, in pure shear. Experiments lie closer to von Mises. Tresca is simpler and always on the safe side.

![Failure criteria in the plane of two principal stresses: the distortion energy ellipse, the maximum shear stress hexagon, and the Coulomb-Mohr lines](../figures/yield_surfaces.svg)

## Brittle materials break

A brittle material, such as cast iron, doesn't yield. It breaks, across the plane of the largest tension, and it is several times stronger in compression than in tension. Its criterion uses both strengths, $S_{ut}$ and $S_{uc}$.

When all the principal stresses are tension, the largest one is compared with $S_{ut}$. When they are mixed, the Coulomb-Mohr criterion joins the tension and the compression strengths with a straight line, so that a compression in one direction lowers the tension the material can take in another.

A stress concentration counts in full for a brittle material, because there is no yielding to relieve it.

## Shafts: bending with torsion

The commonest combined state in a machine is on the surface of a round shaft that carries a bending moment $M$ and a torque $T$. The bending stress $\sigma$ and the torsional shear stress $\tau$ act at the same point, and the von Mises stress there is $\sqrt{\sigma^2 + 3\tau^2}$. Both stresses go as one over the cube of the diameter, so the criterion can be solved for the diameter that gives a chosen factor of safety.

![A round shaft under a bending moment and a torque, and the stresses on an element at its surface](../figures/shaft_bending_torsion.svg)

## Using a criterion

1. Find the stresses at the critical point from each load, and add those of the same kind.
2. Find the equivalent stress for the material: von Mises or Tresca if it is ductile, Coulomb-Mohr if it is brittle.
3. Compare with the strength.

These criteria are for a load applied once and slowly. A load that repeats is the subject of [fatigue](../../concepts/fatigue.md), and a part with a crack is the subject of fracture mechanics.

## Choosing a formula

| The question | Formula |
|---|---|
| Equivalent stress of a ductile material, distortion energy | [Von Mises stress](../von_mises_stress.toml) |
| Equivalent stress of a ductile material, maximum shear stress | [Tresca stress](../tresca_stress.toml) |
| Factor of safety against yielding | [Factor of safety](../factor_of_safety.toml), with the equivalent stress |
| Factor of safety of a brittle material | [Brittle Coulomb-Mohr criterion](../brittle_coulomb_mohr.toml) |
| Diameter of a shaft under bending and torsion | [Shaft diameter](../shaft_diameter.toml) |
| The energy behind the von Mises criterion | [Distortion energy density](../distortion_energy_density.toml) |

The von Mises formula has three forms: from principal stresses, from the stresses on a plane stress element, and from all six stresses of a general state. Pick with `state`. For Tresca and Coulomb-Mohr, order all three principal stresses first, with the zero of plane stress among them. The [`kj.stress`](../../../../docs/stress.md) tool gives the factor of safety by any of these criteria from one state of stress.

## Example: a shaft that is bent and twisted

A solid shaft 30 mm in diameter carries a bending moment of 400 N·m and a torque of 300 N·m at its critical section. Its steel has a yield strength of 350 MPa. Find the factor of safety against yielding by the distortion energy criterion, and the diameter that would give a factor of safety of 3.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
M_shaft = Quantity(400, "N*m")
T_shaft = Quantity(300, "N*m")
d_shaft = Quantity(30, "mm")
S_y = Quantity(350, "MPa")
sigma_y = Quantity(0, "MPa")
n_design = 3
```

At the top of the shaft the bending stress is largest, and the torsional shear stress acts on the same element. There is no stress around the shaft, so $\sigma_y$ is zero.

```python
%%kilojoule
I_shaft = kj.formulas.second_moment_of_area(shape="circle", d=d_shaft).to("mm^4")
c_shaft = d_shaft/2
sigma_x = kj.formulas.maximum_bending_stress(M=M_shaft, c=c_shaft, I=I_shaft).to("MPa")
tau_xy = kj.formulas.solid_shaft_shear_stress(T=T_shaft, d=d_shaft).to("MPa")
sigma_vm = kj.formulas.von_mises_stress(state="plane stress", sigma_x=sigma_x, sigma_y=sigma_y, tau_xy=tau_xy).to("MPa")
n_shaft = kj.formulas.factor_of_safety(S=S_y, sigma=sigma_vm)
d_design = kj.formulas.shaft_diameter(criterion="distortion energy", n=n_design, S_y=S_y, M=M_shaft, T=T_shaft).to("mm")
```

<!-- kj:output -->
> [!example] Output
>
> Second moment of area, for shape = circle:
>
> $$
> \begin{aligned}
>   I_{\mathrm{shaft}} &=  \frac{  \pi  \cdot  {d_{\mathrm{shaft}}}^{4}  }{ 64 } \\
>     &= \frac{   3.1416   \cdot  {\left(30\ \mathrm{mm} \right)}^{4}  }{ 64 } \\
>     &= 3.9761\times 10^{4}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{\mathrm{shaft}}$ is the second moment of area about the centroidal axis and $d_{\mathrm{shaft}}$ is the diameter. It measures how far the area lies from the axis, and with the modulus of elasticity it is a beam's stiffness in bending. Each is about the centroidal axis parallel to the width $b$, or any diameter of a round shape.
>
> $$
> \begin{aligned}
>   c_{\mathrm{shaft}} &=  \frac{ d_{\mathrm{shaft}} }{ 2 } \\
>     &= \frac{ 30\ \mathrm{mm} }{ 2 } \\
>     &= 15.0\ \mathrm{mm}
> \end{aligned}
> $$
>
> Largest bending stress:
>
> $$
> \begin{aligned}
>   \sigma_{x} &=  \frac{  M_{\mathrm{shaft}}  \cdot  c_{\mathrm{shaft}}  }{ I_{\mathrm{shaft}} } \\
>     &= \frac{  400\ \mathrm{m} \cdot \mathrm{N}  \cdot  15.0\ \mathrm{mm}  }{ 3.9761\times 10^{4}\ \mathrm{mm}^{4} } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{m} \cdot \mathrm{N}/\mathrm{mm}^{3} } \right) \\
>     &= 150.9\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{x}$ is the largest normal stress, $M_{\mathrm{shaft}}$ is the bending moment at the section, $c_{\mathrm{shaft}}$ is the distance from the neutral axis to the farthest fiber, and $I_{\mathrm{shaft}}$ is the second moment of area of the section about its neutral axis. It is the moment over the section modulus, $S = I/c$.
>
> Largest shear stress in a solid round shaft:
>
> $$
> \begin{aligned}
>   \tau_{xy} &=  \frac{  16  \cdot  T_{\mathrm{shaft}}  }{  \pi  \cdot  {d_{\mathrm{shaft}}}^{3}  } \\
>     &= \frac{  16  \cdot  300\ \mathrm{m} \cdot \mathrm{N}  }{   3.1416   \cdot  {\left(30\ \mathrm{mm} \right)}^{3}  } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{m} \cdot \mathrm{N}/\mathrm{mm}^{3} } \right) \\
>     &= 56.588\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\tau_{xy}$ is the largest shear stress, $T_{\mathrm{shaft}}$ is the torque on the section, and $d_{\mathrm{shaft}}$ is the diameter of the shaft.
>
> Von Mises stress (von Mises, 1913), for state = plane stress:
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{vm}} &=  \sqrt{ {\sigma_{x}}^{2} -  \sigma_{x}  \cdot  \sigma_{y}   + {\sigma_{y}}^{2} +  3  \cdot  {\tau_{xy}}^{2} } \\
>     &= \sqrt{ {\left(150.9\ \mathrm{MPa} \right)}^{2} -  150.9\ \mathrm{MPa}  \cdot  0\ \mathrm{MPa}   + {\left(0\ \mathrm{MPa} \right)}^{2} +  3  \cdot  {\left(56.588\ \mathrm{MPa} \right)}^{2} } \\
>     &= 179.94\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{x}$ is the normal stress along $x$, $\sigma_{y}$ is the normal stress along $y$, and $\tau_{xy}$ is the shear stress between $x$ and $y$. A ductile material yields when it reaches the yield strength of a tension test. A stress equal in all directions adds nothing to it. In pure shear it is $\sqrt{3}$ times the shear stress, so yield in shear is at 0.577 of the yield strength.
>
> Factor of safety:
>
> $$
> \begin{aligned}
>   n_{\mathrm{shaft}} &=  \frac{ S_{y} }{ \sigma_{\mathrm{vm}} } \\
>     &= \frac{ 350\ \mathrm{MPa} }{ 179.94\ \mathrm{MPa} } \\
>     &= 1.9451
> \end{aligned}
> $$
>
> where $S_{y}$ is the strength of the material and $\sigma_{\mathrm{vm}}$ is the stress the part carries. The allowable stress is the strength over the factor chosen. The margin of safety is $n - 1$.
>
> Diameter of a shaft under bending and torsion, for criterion = distortion energy:
>
> $$
> \begin{aligned}
>   d_{\mathrm{design}} &=  {\left( \frac{  16  \cdot  n_{\mathrm{design}}  }{  \pi  \cdot  S_{y}  }  \cdot  \sqrt{ 4  \cdot  {M_{\mathrm{shaft}}}^{2}  +  3  \cdot  {T_{\mathrm{shaft}}}^{2} } \right)}^{\frac{ 1 }{ 3 }} \\
>     &= {\left( \frac{  16  \cdot   3   }{   3.1416   \cdot  350\ \mathrm{MPa}  }  \cdot  \sqrt{ 4  \cdot  {\left(400\ \mathrm{m} \cdot \mathrm{N} \right)}^{2}  +  3  \cdot  {\left(300\ \mathrm{m} \cdot \mathrm{N} \right)}^{2} } \right)}^{\frac{ 1 }{ 3 }} \cdot \left( \frac{ 10\ \mathrm{MPa}^{1/3} \cdot \mathrm{mm} }{ 1\ \mathrm{m}^{1/3} \cdot \mathrm{N}^{1/3} } \right) \\
>     &= 34.662\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $d_{\mathrm{design}}$ is the diameter of the shaft, $n_{\mathrm{design}}$ is the factor of safety, $S_{y}$ is the yield strength, $M_{\mathrm{shaft}}$ is the bending moment, and $T_{\mathrm{shaft}}$ is the torque. At the surface the bending stress is $32\thinspace M/(\pi\thinspace d^{3})$ and the torsional shear stress $16\thinspace T/(\pi\thinspace d^{3})$. The von Mises stress there is $16/(\pi\thinspace d^{3})\thinspace\sqrt{4\thinspace M^{2} + 3\thinspace T^{2}}$.
<!-- kj:end -->

Bending gives 151 MPa and torsion 57 MPa. The von Mises stress is 180 MPa, not much above the bending stress alone: the two combine as the root of a sum of squares, so the smaller one adds little. The factor of safety is 1.9. To raise it to 3, the stresses must fall by the ratio 1.9 to 3, and since they go as one over the cube of the diameter, the shaft has to grow only to 35 mm.

## Where to go from here

- The same shaft when it turns, so that the bending stress reverses every revolution: [Fatigue](fatigue.md).
- Stress raised by a shoulder or a keyway at the critical section, and a part that already has a crack: [Stress concentration and fracture](fracture.md).
- The two wall stresses of a pressure vessel, combined by the same criteria: [Pressure vessels, cylinders and disks](vessels.md).
