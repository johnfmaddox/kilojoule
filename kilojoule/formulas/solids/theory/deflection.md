---
title: Deflection of beams
summary: How far a loaded beam moves, and the shape it takes. The bending moment sets the curvature at every point, two integrations turn curvature into deflection, and tables and superposition give the common cases without the calculus.
builds_on: [internal-forces, second-moment-of-area, hookes-law, superposition, statically-indeterminate]
---

# Deflection of beams

## The elastic curve

A beam that is strong enough can still move too much. A floor that sags cracks the ceiling below, and a machine shaft that bows puts its gears out of line. So the deflection is checked as well as the stress.

The bent shape of a beam's axis is called the elastic curve. Bending theory gives its curvature at each point, $\kappa = M/(EI)$: the [bending moment](../../concepts/internal-forces.md) over the beam's stiffness in bending. For the small slopes of real beams the curvature is the second derivative of the deflection $v$, which gives the equation of the elastic curve:

$$
\frac{d^2 v}{dx^2} = \frac{M}{EI}
$$

![A length of a bent beam with its neutral axis curved to a radius](../figures/beam_curvature.svg)

## From load to deflection

Integrate the equation once for the slope and again for the deflection. Each integration brings a constant, and the supports fix them: the deflection is zero at a pin or a roller, and at a built-in end the slope is zero too.

This is the end of a chain in which each quantity is the rate of change of the next: the deflection, the slope, the bending moment, the shear force and the distributed load. Read in one direction it is four integrations from the load to the deflection. Read in the other it explains the shapes of the diagrams: where the shear force is zero the moment peaks, and where the moment is zero the curve changes from sagging to hogging.

![A beam's distributed load, shear force and bending moment in their positive senses](../figures/beam_sign_convention.svg)

## Tables and superposition

The integrations have been done for the common beams and loads, and the results are in tables such as the formulas below: the deflection at any point, the largest deflection, the slope at the ends.

The equation is linear, so the deflections of separate loads add. A beam with a uniform load and a point load deflects by the sum of the table's values for each. This is [superposition](../../concepts/superposition.md), and with it a short table covers most beams met in practice.

![A simply supported beam with a force at its middle, a force anywhere, a uniform load and a moment at one end](../figures/simply_supported_beams.svg)

## Beams with extra supports

A beam built in at both ends, or built in at one end and propped at the other, has more reactions than statics can find. It is [statically indeterminate](../../concepts/statically-indeterminate.md), and deflection supplies the missing equations: the deflection at a support is zero. In practice, take the extra support away, find the deflection there from the loads, and then find the force that pushes the point back.

The extra supports make a beam much stiffer. A beam built in at both ends under a uniform load deflects a fifth as much as the same beam on simple supports.

![A beam built in at both ends, and one built in at one end and propped at the other](../figures/fixed_beams.svg)

## What sets the deflection

Every entry in the tables has the same form: a number, times the load, times a power of the span, over $EI$. Three things follow.

- **Span counts most.** The deflection goes as the cube of the span under a point load and the fourth power under a uniform load. Ten percent more span is nearly fifty percent more sag.
- **Depth counts next.** $I$ goes as the cube of the depth.
- **Strength doesn't count.** Only the modulus $E$ enters, and all steels have nearly the same. A stronger steel makes a beam no stiffer.

Limits on deflection are usually given as a fraction of the span.

## Choosing a formula

| The question | Formula |
|---|---|
| Largest deflection of a cantilever, a simply supported, a built-in or a propped beam | [Largest deflection of a beam](../beam_maximum_deflection.toml) |
| Slope at the end of a beam | [Slope at the end of a beam](../beam_end_slope.toml) |
| Largest bending moment, for the stress check | [Largest bending moment in a beam](../beam_maximum_moment.toml) |
| Deflection at any point of a cantilever | [Deflection of a cantilever](../cantilever_beam_deflection.toml) |
| Deflection at any point of a simply supported beam | [Deflection of a simply supported beam](../simply_supported_beam_deflection.toml) |
| Deflection at any point of a beam built in at both ends | [Deflection of a beam built in at both ends](../fixed_beam_deflection.toml) |
| Deflection at any point of a propped cantilever | [Deflection of a propped cantilever](../propped_cantilever_deflection.toml) |
| The relations behind the tables | [Equation of the elastic curve](../elastic_curve_equation.toml), [shear force and bending moment](../moment_shear_relation.toml), [load and shear force](../shear_load_relation.toml) |

The tables give sizes: a downward load gives a downward deflection, and the formulas return it as a positive number. Measure $x$ from the end the formula names. For a load or a set of supports that isn't in the tables, or for several loads at once, [`kj.beams`](../../../../docs/beams.md) solves the beam as a whole.

## Example: will the joist sag too much?

The timber joist of [Bending and shear in beams](bending.md) is 50 mm wide and 200 mm deep, spans 4 m on simple supports and carries 2 kN/m. Its timber has a modulus of elasticity of 12 GPa. The floor is to deflect no more than 1/360 of the span. Does the joist pass, and if not, would a joist 250 mm deep?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
w_joist = Quantity(2, "kN/m")
L_joist = Quantity(4, "m")
b_joist = Quantity(50, "mm")
h_joist = Quantity(200, "mm")
h_deep = Quantity(250, "mm")
E_timber = Quantity(12, "GPa")
```

The largest deflection of a simply supported beam under a uniform load is at midspan.

```python
%%kilojoule
delta_allow = (L_joist/360).to("mm")
I_joist = kj.formulas.second_moment_of_area(shape="rectangle", b=b_joist, h=h_joist).to("mm^4")
delta_max = kj.formulas.beam_maximum_deflection(support="simply supported", load="uniform load", w=w_joist, L=L_joist, E=E_timber, I=I_joist).to("mm")
I_deep = kj.formulas.second_moment_of_area(shape="rectangle", b=b_joist, h=h_deep).to("mm^4")
delta_deep = kj.formulas.beam_maximum_deflection(support="simply supported", load="uniform load", w=w_joist, L=L_joist, E=E_timber, I=I_deep).to("mm")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{allow}} &=  \frac{ L_{\mathrm{joist}} }{ 360 } \\
>     &= \frac{ 4\ \mathrm{m} }{ 360 } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= 11.111\ \mathrm{mm}
> \end{aligned}
> $$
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
> Largest deflection of a beam (Timoshenko, 1955), for support = simply supported, load = uniform load:
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{max}} &=  \frac{   5  \cdot  w_{\mathrm{joist}}   \cdot  {L_{\mathrm{joist}}}^{4}  }{   384  \cdot  E_{\mathrm{timber}}   \cdot  I_{\mathrm{joist}}  } \\
>     &= \frac{   5  \cdot  2\ \frac{\mathrm{kN}}{\mathrm{m}}   \cdot  {\left(4\ \mathrm{m} \right)}^{4}  }{   384  \cdot  12\ \mathrm{GPa}   \cdot  3.3333\times 10^{7}\ \mathrm{mm}^{4}  } \cdot \left( \frac{ 10^{9}\ \mathrm{GPa} \cdot \mathrm{mm}^{5} }{ 1\ \mathrm{kN} \cdot \mathrm{m}^{3} } \right) \\
>     &= 16.667\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $\delta_{\mathrm{max}}$ is the largest deflection, $w_{\mathrm{joist}}$ is the load for a unit of length, $L_{\mathrm{joist}}$ is the length of the beam, $E_{\mathrm{timber}}$ is the modulus of elasticity (Young's modulus), and $I_{\mathrm{joist}}$ is the second moment of area of the section about its neutral axis. A cantilever's is at its free end; a simply supported or built-in beam's is at its middle; the propped cantilever's is at 0.579 of its length from the built-in end.
>
> Second moment of area, for shape = rectangle:
>
> $$
> \begin{aligned}
>   I_{\mathrm{deep}} &=  \frac{  b_{\mathrm{joist}}  \cdot  {h_{\mathrm{deep}}}^{3}  }{ 12 } \\
>     &= \frac{  50\ \mathrm{mm}  \cdot  {\left(250\ \mathrm{mm} \right)}^{3}  }{ 12 } \\
>     &= 6.5104\times 10^{7}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{\mathrm{deep}}$ is the second moment of area about the centroidal axis; and $h_{\mathrm{deep}}$ is height, across the axis. It measures how far the area lies from the axis, and with the modulus of elasticity it is a beam's stiffness in bending. Each is about the centroidal axis parallel to the width $b$, or any diameter of a round shape.
>
> Largest deflection of a beam (Timoshenko, 1955), for support = simply supported, load = uniform load:
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{deep}} &=  \frac{   5  \cdot  w_{\mathrm{joist}}   \cdot  {L_{\mathrm{joist}}}^{4}  }{   384  \cdot  E_{\mathrm{timber}}   \cdot  I_{\mathrm{deep}}  } \\
>     &= \frac{   5  \cdot  2\ \frac{\mathrm{kN}}{\mathrm{m}}   \cdot  {\left(4\ \mathrm{m} \right)}^{4}  }{   384  \cdot  12\ \mathrm{GPa}   \cdot  6.5104\times 10^{7}\ \mathrm{mm}^{4}  } \cdot \left( \frac{ 10^{9}\ \mathrm{GPa} \cdot \mathrm{mm}^{5} }{ 1\ \mathrm{kN} \cdot \mathrm{m}^{3} } \right) \\
>     &= 8.5333\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $\delta_{\mathrm{deep}}$ is the largest deflection and $I_{\mathrm{deep}}$ is the second moment of area of the section about its neutral axis. A cantilever's is at its free end; a simply supported or built-in beam's is at its middle; the propped cantilever's is at 0.579 of its length from the built-in end.
<!-- kj:end -->

The joist sags 16.7 mm, half as much again as the 11.1 mm allowed, though its bending stress of 12 MPa was acceptable. Deflection governs, as it often does for timber floors. The deeper joist has nearly twice the second moment of area for a quarter more timber, and sags 8.5 mm, which passes.

## Where to go from here

- Where $EI$ comes from, and the section that gives the most of it: [Properties of sections](sections.md).
- Deflections from the energy stored in the beam, which also handles frames and curved members: [Energy methods and impact](energy.md).
- A member in compression whose sideways deflection feeds on itself: [Columns and buckling](columns.md).
- A round plate, which bends in two directions at once: [Contact, springs and plates](contact-springs-plates.md).
