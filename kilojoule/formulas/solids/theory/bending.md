---
title: Bending and shear in beams
summary: The stresses in a member that is loaded across its length. A bending moment puts one side of the section in tension and the other in compression, a shear force puts it in shear, and the shape of the section decides how large both are.
builds_on: [internal-forces, stress, second-moment-of-area, hookes-law]
---

# Bending and shear in beams

## How a beam bends

A beam carries loads across its length, and each section of it carries a [shear force and a bending moment](../../concepts/internal-forces.md). Start with the moment. Bend a beam so that it sags and its top gets shorter and its bottom longer. Somewhere between is a layer whose length doesn't change, the neutral surface, and the line where it crosses a section is the neutral axis.

Cross-sections stay flat and turn a little toward each other. So the [strain](../../concepts/strain.md) of a fiber is in proportion to its distance $y$ from the neutral axis, and the beam's axis bends to a curvature $\kappa$, one over its radius. Nothing about the material has been used yet: this is geometry.

![A length of a bent beam, its neutral axis curved, the fibers above shortened and those below lengthened](../figures/beam_curvature.svg)

## The flexure formula

With [Hooke's law](../../concepts/hookes-law.md) the stress is also in proportion to $y$. Two conditions of balance then fix everything. The stresses have no net force along the beam, which puts the neutral axis through the centroid of the section. And their moments add up to $M$, which gives the flexure formula:

$$
\sigma = -\frac{M y}{I}
$$

$I$ is the [second moment of area](../../concepts/second-moment-of-area.md) of the section about the neutral axis. With $y$ measured upward and a moment that makes the beam sag counted positive, the top is in compression. The largest stress is at the fiber farthest from the neutral axis, a distance $c$ away, and is $Mc/I$, or $M/S$ with the section modulus $S = I/c$.

![A beam's section under a bending moment, with the stress growing in proportion to the distance from the neutral axis](../figures/beam_bending_stress.svg)

The same balance gives the curvature, $\kappa = M/(EI)$, which is where the deflection of a beam comes from.

## Shear stress in a beam

The shear force is carried by shear stress on the section, and it isn't uniform. It must be zero at the top and bottom, where the surface is free. Its value at a level comes from the balance of the piece of the beam beyond that level, along the beam:

$$
\tau = \frac{V Q}{I t}
$$

$Q$ is the first moment, about the neutral axis, of the area beyond the level, and $t$ is the width there. In a rectangle the stress follows a parabola and peaks at the neutral axis at 1.5 times the average $V/A$.

![The shear stress across a rectangular section, largest at the neutral axis](../figures/beam_shear_stress.svg)

In a long beam the shear stress is small beside the bending stress. It matters in short, deep beams, in timber, which is weak in shear along the grain, and in beams built up from pieces, where the product $VQ/I$, the shear flow, is the force on each unit of length of a joint that the nails, bolts or glue must carry.

## Beyond the simple case

The flexure formula is for a straight beam of one material, bent about a principal axis of its section. Each of those conditions can be relaxed.

- **A moment about another axis:** resolve it along the two principal axes and add the two stresses. The neutral axis then isn't along the moment.
- **An axial force as well:** add $P/A$. The neutral axis moves off the centroid.
- **Two materials:** widen the stiffer material by the ratio of the moduli, and treat the transformed section as one material.
- **A sharply curved beam**, such as a hook: the stress is no longer in proportion to $y$, and it peaks at the inside of the curve.

## Past yield

The flexure formula holds until the outer fibers yield. The beam isn't finished then. More of the section yields as the moment grows, until all of it is at the yield strength, half in tension and half in compression. That limit is the plastic moment, and for a rectangle it is 1.5 times the moment at first yield.

![The stress across a rectangular section as the moment grows: elastic, partly yielded and fully plastic](../figures/plastic_bending.svg)

## Choosing a formula

| The question | Formula |
|---|---|
| Bending stress at a distance from the neutral axis | [Flexure formula](../flexure_formula.toml) |
| Largest bending stress in a section | [Largest bending stress](../maximum_bending_stress.toml), with the [section modulus](../section_modulus.toml) |
| Curvature and strain of a bent beam | [Moment-curvature relation](../bending_curvature.toml), [strain in a bent beam](../bending_strain.toml) |
| Shear stress at a level of the section | [Shear formula](../transverse_shear_stress.toml), with the [first moment of area](../first_moment_of_area.toml) |
| Largest shear stress in a rectangle, a circle or a thin tube | [Largest shear stress in a section](../maximum_transverse_shear_stress.toml), [across a rectangle](../rectangular_section_shear_stress.toml) |
| Force on the fasteners of a built-up beam | [Shear flow](../shear_flow.toml), [fastener spacing](../fastener_spacing.toml) |
| Bending with an axial force | [Axial force and bending moment](../combined_axial_bending_stress.toml) |
| Moment not about a principal axis | [Bending about two axes](../unsymmetric_bending_stress.toml), [direction of the neutral axis](../neutral_axis_angle.toml) |
| Beam of two materials | [Modular ratio](../modular_ratio.toml), [stress in a composite beam](../transformed_section_stress.toml) |
| Hook or sharply curved bar | [Neutral axis](../curved_beam_neutral_radius.toml) and [stress in a curved beam](../curved_beam_stress.toml) |
| Moment that yields the whole section | [Plastic moment](../plastic_moment.toml), [plastic section modulus](../plastic_section_modulus.toml) |

First find where the bending moment is largest, from the moment diagram. The largest bending stress and the largest shear stress are at different places: the first at the outer fibers where $M$ peaks, the second at the neutral axis where $V$ peaks. For a section that isn't symmetric about the neutral axis, such as a tee, the top and bottom fibers are at different distances and have different stresses.

## Example: a timber floor joist

A floor joist of timber, 50 mm wide and 200 mm deep, spans 4 m between simple supports and carries a uniform load of 2 kN/m. Find the largest bending stress and the largest shear stress.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
w_joist = Quantity(2, "kN/m")
L_joist = Quantity(4, "m")
b_joist = Quantity(50, "mm")
h_joist = Quantity(200, "mm")
```

The moment is largest at midspan, and the shear force is largest at the supports, where it equals the reaction, half the total load. The neutral axis is at mid-depth.

```python
%%kilojoule
M_max = kj.formulas.beam_maximum_moment(support="simply supported", load="uniform load", w=w_joist, L=L_joist).to("kN*m")
I_joist = kj.formulas.second_moment_of_area(shape="rectangle", b=b_joist, h=h_joist).to("mm^4")
c_joist = h_joist/2
sigma_max = kj.formulas.maximum_bending_stress(M=M_max, c=c_joist, I=I_joist).to("MPa")
V_max = (w_joist*L_joist/2).to("kN")
A_joist = (b_joist*h_joist).to("mm^2")
tau_max = kj.formulas.maximum_transverse_shear_stress(section="rectangle", V=V_max, A=A_joist).to("MPa")
```

<!-- kj:output -->
> [!example] Output
>
> Largest bending moment in a beam (Timoshenko, 1955), for support = simply supported, load = uniform load:
>
> $$
> \begin{aligned}
>   M_{\mathrm{max}} &=  \frac{  w_{\mathrm{joist}}  \cdot  {L_{\mathrm{joist}}}^{2}  }{ 8 } \\
>     &= \frac{  2\ \frac{\mathrm{kN}}{\mathrm{m}}  \cdot  {\left(4\ \mathrm{m} \right)}^{2}  }{ 8 } \\
>     &= 4.0\ \mathrm{kN} \cdot \mathrm{m}
> \end{aligned}
> $$
>
> where $M_{\mathrm{max}}$ is the largest bending moment, $w_{\mathrm{joist}}$ is the load for a unit of length, and $L_{\mathrm{joist}}$ is the length of the beam. A cantilever's is at its built-in end; a simply supported beam's is at its middle; a built-in beam's and a propped cantilever's are at the built-in ends.
>
> Second moment of area, for shape = rectangle:
>
> $$
> \begin{aligned}
>   I_{\mathrm{joist}} &=  \frac{  b_{\mathrm{joist}}  \cdot  {h_{\mathrm{joist}}}^{3}  }{ 12 } \\
>     &= \frac{  50\ \mathrm{mm}  \cdot  {\left(200\ \mathrm{mm} \right)}^{3}  }{ 12 } \\
>     &= 3.3333\times 10^{7}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{\mathrm{joist}}$ is the second moment of area about the centroidal axis; $b_{\mathrm{joist}}$ is width, parallel to the axis; and $h_{\mathrm{joist}}$ is height, across the axis. It measures how far the area lies from the axis, and with the modulus of elasticity it is a beam's stiffness in bending. Each is about the centroidal axis parallel to the width $b$, or any diameter of a round shape.
>
> $$
> \begin{aligned}
>   c_{\mathrm{joist}} &=  \frac{ h_{\mathrm{joist}} }{ 2 } \\
>     &= \frac{ 200\ \mathrm{mm} }{ 2 } \\
>     &= 100.0\ \mathrm{mm}
> \end{aligned}
> $$
>
> Largest bending stress:
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{max}} &=  \frac{  M_{\mathrm{max}}  \cdot  c_{\mathrm{joist}}  }{ I_{\mathrm{joist}} } \\
>     &= \frac{  4.0\ \mathrm{kN} \cdot \mathrm{m}  \cdot  100.0\ \mathrm{mm}  }{ 3.3333\times 10^{7}\ \mathrm{mm}^{4} } \cdot \left( \frac{ 10^{6}\ \mathrm{MPa} }{ 1\ \mathrm{kN} \cdot \mathrm{m}/\mathrm{mm}^{3} } \right) \\
>     &= 12.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{\mathrm{max}}$ is the largest normal stress, $M_{\mathrm{max}}$ is the bending moment at the section, $c_{\mathrm{joist}}$ is the distance from the neutral axis to the farthest fiber, and $I_{\mathrm{joist}}$ is the second moment of area of the section about its neutral axis. It is the moment over the section modulus, $S = I/c$.
>
> $$
> \begin{aligned}
>   V_{\mathrm{max}} &=  \frac{  w_{\mathrm{joist}}  \cdot  L_{\mathrm{joist}}  }{ 2 } \\
>     &= \frac{  2\ \frac{\mathrm{kN}}{\mathrm{m}}  \cdot  4\ \mathrm{m}  }{ 2 } \\
>     &= 4.0\ \mathrm{kN}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{\mathrm{joist}} &=   b_{\mathrm{joist}}  \cdot  h_{\mathrm{joist}} \\
>     &=  50\ \mathrm{mm}  \cdot  200\ \mathrm{mm} \\
>     &= 10000\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> Largest shear stress in a beam's section:
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{max}} &=  \frac{  1.5  \cdot  V_{\mathrm{max}}  }{ A_{\mathrm{joist}} } \\
>     &= \frac{  1.5  \cdot  4.0\ \mathrm{kN}  }{ 10000\ \mathrm{mm}^{2} } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{kN}/\mathrm{mm}^{2} } \right) \\
>     &= 0.6\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\tau_{\mathrm{max}}$ is the largest shear stress, $V_{\mathrm{max}}$ is the shear force at the section, $A_{\mathrm{joist}}$ is the cross-sectional area, and $C = 1.5$ for section = rectangle. A rectangle has 3/2 of the average, a solid circle 4/3 and a thin-walled round tube 2. In an I-beam the web carries nearly all of the shear, and $V$ over the web's area is close.
<!-- kj:end -->

The bending stress reaches 12 MPa at the top and bottom of the midspan section, and the shear stress only 0.6 MPa at the neutral axis over the supports: a twentieth as much. That ratio is typical of a slender beam, here twenty times as long as it is deep. Timber is much weaker in shear along the grain than in bending, though, so the shear check is not always idle. Laid flat, 200 mm wide and 50 mm deep, the same joist would have a quarter of the section modulus and four times the bending stress.

## Where to go from here

- How far the joist sags: [Deflection of beams](deflection.md).
- $I$, $S$ and $Q$ for sections built from simple shapes: [Properties of sections](sections.md).
- Bending stress and shear stress at one point, combined: [Stress and strain at a point](transformation.md).
- Whole beams, with their diagrams drawn: the [`kj.beams`](../../../../docs/beams.md) tool.
