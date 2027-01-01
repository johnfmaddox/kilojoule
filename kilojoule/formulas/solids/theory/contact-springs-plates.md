---
title: Contact, springs and plates
summary: Three kinds of part that the formulas for bars and beams don't cover. Curved bodies pressed together, which touch over a tiny area at very high pressure. Coil springs, which are long wires in torsion. And round plates, which bend in two directions at once.
builds_on: [stress, hookes-law, yield-criteria]
---

# Contact, springs and plates

## Curved bodies pressed together

A ball resting on a flat surface would touch it at a single point if both were rigid, and the [stress](../../concepts/stress.md) there would have no limit. Real bodies flatten where they meet. A small contact patch forms, and the load is spread over it. This is the contact of ball and roller bearings, of gear teeth, of a wheel on a rail and of a cam on its follower.

Hertz worked out the elastic solution. Two spheres touch over a circle, and two parallel cylinders over a long strip. The pressure over the patch is highest at its center and falls to zero at its edge. Two features set contact apart from the rest of the subject.

- **The pressure is very high.** Thousands of megapascals is usual, well above the yield strength in simple compression. The material stands it because it is squeezed from all sides, and such a state causes little of the shear that makes a metal yield.
- **It isn't linear.** As the load grows, so does the patch, so the pressure grows more slowly than the load: as its cube root for spheres, and its square root for cylinders. Superposition doesn't apply.

![Two spheres, and two parallel cylinders, pressed together, with the contact patch and the pressure over it](../figures/hertz_contact.svg)

## Two numbers for two bodies

The formulas for any pair of bodies use two combined quantities. The effective radius joins the two radii of curvature, and for a ball on a flat is just the ball's radius. The contact modulus joins the two materials' elastic constants, and for two bodies of the same material is a little over half the modulus of elasticity.

The largest shear stress isn't at the surface. It lies a short way below, at a depth of about half the patch's radius, and it is about a third of the peak pressure. That is where yielding starts, and where the cracks start that make a bearing's surface flake after many cycles.

## Coil springs

Pull or push on a helical spring along its axis and each turn of the wire is twisted. A coil spring is a long wire in torsion, wound up to save space. The torque in the wire is the force times the coil's mean radius, so the formulas of [torsion](torsion.md) apply, with two results.

The spring rate, the force for each unit of deflection, is $G d^4/(8 D^3 N_a)$, with the wire diameter $d$, the mean coil diameter $D$ and the number of active coils $N_a$. The fourth power on the wire diameter makes it the strongest lever: a wire 19 % thicker doubles the rate.

The shear stress is the torsional stress $8FD/(\pi d^3)$ times a factor a little above 1. The factor covers the direct shear of the force and the curvature of the wire, which raises the stress on the inside of the coil. The Wahl factor includes both, and depends only on the spring index $D/d$.

![A helical compression spring of round wire under a force, and the wire's section](../figures/helical_spring.svg)

## Round plates

A flat cover on a tank, a diaphragm or a piston head carries pressure by bending, as a beam does, but in two directions at once. Bending in one direction stiffens the plate in the other through Poisson's ratio, and the plate's counterpart of $EI$ is its flexural rigidity, $Et^3/(12(1-\nu^2))$.

How the edge is held matters as much as for a beam. A clamped edge can't turn, and the largest stress is at the edge. A simply supported edge is free to turn, the largest stress is at the center, and the deflection is about four times as large.

![A round plate under uniform pressure with its edge clamped, and with its edge simply supported](../figures/circular_plate.svg)

A flat plate is a poor way to hold pressure. The stress goes as the square of the ratio of radius to thickness, where in a thin shell it goes as the first power. The formulas hold while the deflection is small beside the thickness. Beyond that the plate starts to carry load by stretching, like a membrane, and is stiffer than they say.

## Choosing a formula

| The question | Formula |
|---|---|
| The two materials as one modulus | [Contact modulus](../contact_modulus.toml) |
| The two curvatures as one radius | [Effective radius](../effective_contact_radius.toml) |
| Ball on ball, ball on flat, or ball in socket | [Contact radius](../hertz_sphere_contact_radius.toml) and [peak pressure](../hertz_sphere_contact_pressure.toml) of two spheres |
| Roller on roller or on a flat, gear teeth | [Contact half-width](../hertz_cylinder_contact_width.toml) and [peak pressure](../hertz_cylinder_contact_pressure.toml) of two cylinders |
| Stiffness of a coil spring | [Rate of a helical spring](../helical_spring_rate.toml) |
| Stress in a coil spring | [Shear stress in a helical spring](../helical_spring_shear_stress.toml) |
| Deflection and stress of a round plate under pressure | [Deflection](../circular_plate_deflection.toml) and [largest stress](../circular_plate_stress.toml), with the [flexural rigidity](../plate_flexural_rigidity.toml) |

For a flat surface, the radius is infinite and the effective radius is the other body's. For a ball in a socket, the socket's radius counts as negative. Hertz's solution assumes smooth surfaces with no friction, a patch that is small beside the bodies, and elastic behavior. For a spring, use the Wahl factor when the load repeats, and count only the coils that are free to deflect.

## Example: a steel ball on a steel plate

A steel ball 10 mm in diameter is pressed onto a flat steel plate with a force of 50 N, about the weight of 5 kg. Both have a modulus of elasticity of 200 GPa and a Poisson's ratio of 0.3. Find the size of the contact patch and the peak pressure.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
F_ball = Quantity(50, "N")
R_ball = Quantity(5, "mm")
E_steel = Quantity(200, "GPa")
nu_steel = 0.3
```

The plate is flat, so the effective radius is the ball's own. The contact modulus combines the two bodies, here of the same steel.

```python
%%kilojoule
E_star = kj.formulas.contact_modulus(nu_1=nu_steel, E_1=E_steel, nu_2=nu_steel, E_2=E_steel).to("GPa")
a_contact = kj.formulas.hertz_sphere_contact_radius(F=F_ball, R=R_ball, E_star=E_star).to("mm")
p_0 = kj.formulas.hertz_sphere_contact_pressure(F=F_ball, E_star=E_star, R=R_ball).to("MPa")
A_contact = (pi*a_contact**2).to("mm^2")
p_mean = (F_ball/A_contact).to("MPa")
```

<!-- kj:output -->
> [!example] Output
>
> Contact modulus (Johnson, 1985):
>
> $$
> \begin{aligned}
>   E_{\mathrm{star}} &=  \frac{ 1 }{ \frac{  1 - {\nu_{\mathrm{steel}}}^{2}  }{ E_{\mathrm{steel}} } + \frac{  1 - {\nu_{\mathrm{steel}}}^{2}  }{ E_{\mathrm{steel}} } } \\
>     &= \frac{ 1 }{ \frac{  1 - { 0.3 }^{2}  }{ 200\ \mathrm{GPa} } + \frac{  1 - { 0.3 }^{2}  }{ 200\ \mathrm{GPa} } } \\
>     &= 109.89\ \mathrm{GPa}
> \end{aligned}
> $$
>
> where $E_{\mathrm{star}}$ is the contact modulus of the two materials, $\nu_{\mathrm{steel}}$ is Poisson's ratio of body 1, $E_{\mathrm{steel}}$ is the modulus of elasticity of body 1, $\nu_{\mathrm{steel}}$ is Poisson's ratio of body 2, and $E_{\mathrm{steel}}$ is the modulus of elasticity of body 2. For two bodies of one material it is $E/(2\thinspace (1 - \nu^{2}))$.
>
> Contact radius of two spheres (Hertz, 1882; Johnson, 1985):
>
> $$
> \begin{aligned}
>   a_{\mathrm{contact}} &=  {\left(\frac{   3  \cdot  F_{\mathrm{ball}}   \cdot  R_{\mathrm{ball}}  }{  4  \cdot  E_{\mathrm{star}}  }\right)}^{\frac{ 1 }{ 3 }} \\
>     &= {\left(\frac{   3  \cdot  50\ \mathrm{N}   \cdot  5\ \mathrm{mm}  }{  4  \cdot  109.89\ \mathrm{GPa}  }\right)}^{\frac{ 1 }{ 3 }} \cdot \left( \frac{ 1\ \mathrm{GPa}^{1/3} \cdot \mathrm{mm}^{2/3} }{ 10\ \mathrm{N}^{1/3} } \right) \\
>     &= 0.11949\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $a_{\mathrm{contact}}$ is the radius of the contact patch, $F_{\mathrm{ball}}$ is the force pressing the spheres together, and $R_{\mathrm{ball}}$ is the effective radius: $1/R = 1/R_{1} + 1/R_{2}$. The two centers come nearer by $a^{2}/R$.
>
> Contact pressure of two spheres (Hertz, 1882; Johnson, 1985):
>
> $$
> \begin{aligned}
>   p_{0} &=  {\left(\frac{   6  \cdot  F_{\mathrm{ball}}   \cdot  {E_{\mathrm{star}}}^{2}  }{  {\pi}^{3}  \cdot  {R_{\mathrm{ball}}}^{2}  }\right)}^{\frac{ 1 }{ 3 }} \\
>     &= {\left(\frac{   6  \cdot  50\ \mathrm{N}   \cdot  {\left(109.89\ \mathrm{GPa} \right)}^{2}  }{  { 3.1416 }^{3}  \cdot  {\left(5\ \mathrm{mm} \right)}^{2}  }\right)}^{\frac{ 1 }{ 3 }} \cdot \left( \frac{ 100\ \mathrm{MPa} }{ 1\ \mathrm{GPa}^{2/3} \cdot \mathrm{N}^{1/3}/\mathrm{mm}^{2/3} } \right) \\
>     &= 1671.9\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $p_{0}$ is the largest contact pressure. It is 1.5 times the average pressure, $F/(\pi\thinspace a^{2})$, and grows only with the cube root of the force. The largest shear stress is under the surface, about $0.31\thinspace p_0$ at a depth of 0.48 a for a Poisson's ratio of 0.3, and that is where yielding and contact fatigue start.
>
> $$
> \begin{aligned}
>   A_{\mathrm{contact}} &=   \pi  \cdot  {a_{\mathrm{contact}}}^{2} \\
>     &=   3.1416   \cdot  {\left(0.11949\ \mathrm{mm} \right)}^{2} \\
>     &= 0.044859\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{\mathrm{mean}} &=  \frac{ F_{\mathrm{ball}} }{ A_{\mathrm{contact}} } \\
>     &= \frac{ 50\ \mathrm{N} }{ 0.044859\ \mathrm{mm}^{2} } \cdot \left( \frac{ 1\ \mathrm{MPa} }{ 1\ \mathrm{N}/\mathrm{mm}^{2} } \right) \\
>     &= 1114.6\ \mathrm{MPa}
> \end{aligned}
> $$
<!-- kj:end -->

The patch is a circle a quarter of a millimeter across. Over it the pressure averages 1100 MPa and peaks at 1700 MPa: a load a hand can apply gives a stress several times the yield strength of ordinary steel. That is why the balls and races of a bearing are made of hardened steel and polished, and why a plate of soft steel would be left with a dent.

## Where to go from here

- The torsion of a wire or shaft, which a coil spring is built on: [Torsion](torsion.md).
- Bending in one direction, which a plate extends to two: [Bending and shear in beams](bending.md) and [Deflection of beams](deflection.md).
- Cracks that start below a contact surface under rolling loads: [Fatigue](fatigue.md).
- Shells, which hold pressure by tension and not by bending: [Pressure vessels, cylinders and disks](vessels.md).
