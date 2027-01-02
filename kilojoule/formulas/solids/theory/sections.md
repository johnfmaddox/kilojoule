---
title: Properties of sections
summary: The numbers that describe the shape of a cross-section, apart from what it is made of. The second moment of area, the section modulus and the radius of gyration say how well a section resists bending, twisting and buckling.
builds_on: [second-moment-of-area]
---

# Properties of sections

## Why the shape matters

Lay a ruler flat between two books and press on it: it bends easily. Turn it on edge and it hardly moves. The material and the area of the section are the same, so something else about the section decides its stiffness. That something is how far the area lies from the axis the section bends about.

Every formula for bending, torsion and buckling has one factor for the material, such as $E$, and one for the shape of the section. This topic is about the second. A section's properties depend on its geometry alone.

## Second moment of area

The [second moment of area](../../concepts/second-moment-of-area.md) about an axis is the sum of each piece of the section's area times the square of its distance from that axis:

$$
I = \int y^2 \thinspace dA
$$

Its units are a length to the fourth power. For a rectangle of width $b$ and depth $h$, about the axis through its centroid and parallel to the width, it is $bh^3/12$. The cube on the depth explains the ruler: on edge, its depth is perhaps ten times its depth when flat, and its $I$ a hundred times as large for the same area.

![Sections and the dimensions their second moments of area are written with](../figures/section_shapes.svg)

In bending, $I$ is taken about the neutral axis, which passes through the centroid of the section, the center of its area. So the centroid has to be found first.

## Sections made of parts

Most real sections, a tee, an I, a channel, are a few rectangles joined together. Their $I$ comes from the parts in three steps.

1. Find the centroid of the whole: the average of the parts' centroids, weighted by their areas.
2. Shift each part's own $I$, about its own centroid, to the centroid of the whole. The parallel axis theorem says it grows by the part's area times the square of the distance moved: $I = I_c + A d^2$.
3. Add the parts. A hole counts as a part with negative area.

The $Ad^2$ terms are often the larger share. In an I-section nearly all of $I$ comes from the two flanges, through their distance from the neutral axis, and the thin web only holds them apart. That is the most stiffness for the least material.

![A section's centroidal axis and a parallel axis a distance away](../figures/parallel_axis.svg)

## Section modulus, radius of gyration, and the polar moment

Three more properties come from $I$.

- The **section modulus**, $S = I/c$, divides by the distance to the farthest fiber. The largest bending stress is then $M/S$, so $S$ is the one number that ranks sections by strength in bending. A section that isn't symmetric has two, one for the top and one for the bottom.
- The **radius of gyration**, $r = \sqrt{I/A}$, is a length: the distance at which all the area would have the same $I$. It measures a column's slenderness.
- The **polar second moment**, $J$, takes distances from the center of the section and not from an axis. It is what a round shaft resists torsion with, and equals the sum of the $I$ about two axes at right angles.

## Principal axes

About which axis through the centroid is $I$ largest? For a section with an axis of symmetry, that axis and the one at right angles to it are the answer: one has the largest $I$ and the other the smallest. These are the principal axes. An angle section, or a Z, has no symmetry, and its principal axes are tilted. They matter because a beam bends straight down under a vertical load only when the load is along a principal axis, and a column buckles about the axis with the smallest $I$.

![An angle section with its centroidal axes and its principal axes, turned from them](../figures/principal_axes.svg)

## Choosing a formula

| The question | Formula |
|---|---|
| $I$ of a rectangle, circle, tube, triangle, half circle, I-section or box | [Second moment of area](../second_moment_of_area.toml) |
| $I$ about an axis that doesn't pass through the centroid | [Parallel axis theorem](../parallel_axis_theorem.toml) |
| $J$ of a round section, for torsion | [Polar second moment of area](../polar_second_moment.toml) |
| Section modulus from $I$, or of a common shape | [Section modulus](../section_modulus.toml), [of common shapes](../elastic_section_modulus.toml) |
| Radius of gyration, for a column | [Radius of gyration](../radius_of_gyration.toml) |
| $Q$ for the shear formula | [First moment of area](../first_moment_of_area.toml) |
| Largest and smallest $I$ of an unsymmetric section, and their axes | [Principal second moments](../principal_second_moments.toml), [direction of the principal axes](../principal_axes_angle.toml) |

Every $I$ belongs to an axis: say which. The tables give it about the centroidal axis drawn in the figure. Only values about the same axis may be added, which is what the parallel axis theorem arranges. Section moduli can't be added at all. Find the total $I$ first, then divide by $c$.

## Example: a T-section

A tee is made of a flange 100 mm wide and 20 mm thick on top of a web 20 mm thick and 100 mm deep. Find its centroid, its second moment of area about the horizontal axis through the centroid, and its section moduli.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
b_web = Quantity(20, "mm")
h_web = Quantity(100, "mm")
b_flange = Quantity(100, "mm")
h_flange = Quantity(20, "mm")
y_web = Quantity(50, "mm")
y_flange = Quantity(110, "mm")
h_tee = Quantity(120, "mm")
```

Heights are measured from the bottom of the web, so the web's own centroid is at 50 mm and the flange's at 110 mm. Each part's second moment is shifted to the centroid of the whole and the two are added.

```python
%%kilojoule
A_web = b_web*h_web
A_flange = b_flange*h_flange
y_bar = (A_web*y_web + A_flange*y_flange)/(A_web + A_flange)
I_web_c = kj.formulas.second_moment_of_area(shape="rectangle", b=b_web, h=h_web).to("mm^4")
d_web = y_bar - y_web
I_web = kj.formulas.parallel_axis_theorem(I_c=I_web_c, A=A_web, d=d_web).to("mm^4")
I_flange_c = kj.formulas.second_moment_of_area(shape="rectangle", b=b_flange, h=h_flange).to("mm^4")
d_flange = y_flange - y_bar
I_flange = kj.formulas.parallel_axis_theorem(I_c=I_flange_c, A=A_flange, d=d_flange).to("mm^4")
I_x = I_web + I_flange
c_bottom = y_bar
c_top = h_tee - y_bar
S_bottom = kj.formulas.section_modulus(I=I_x, c=c_bottom).to("mm^3")
S_top = kj.formulas.section_modulus(I=I_x, c=c_top).to("mm^3")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   A_{\mathrm{web}} &=   b_{\mathrm{web}}  \cdot  h_{\mathrm{web}} \\
>     &=  20\ \mathrm{mm}  \cdot  100\ \mathrm{mm} \\
>     &= 2000\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{\mathrm{flange}} &=   b_{\mathrm{flange}}  \cdot  h_{\mathrm{flange}} \\
>     &=  100\ \mathrm{mm}  \cdot  20\ \mathrm{mm} \\
>     &= 2000\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \overline{y} &=  \frac{  A_{\mathrm{web}}  \cdot  y_{\mathrm{web}}  +  A_{\mathrm{flange}}  \cdot  y_{\mathrm{flange}}  }{ A_{\mathrm{web}} + A_{\mathrm{flange}} } \\
>     &= \frac{  2000\ \mathrm{mm}^{2}  \cdot  50\ \mathrm{mm}  +  2000\ \mathrm{mm}^{2}  \cdot  110\ \mathrm{mm}  }{ 2000\ \mathrm{mm}^{2} + 2000\ \mathrm{mm}^{2} } \\
>     &= 80.0\ \mathrm{mm}
> \end{aligned}
> $$
>
> Second moment of area, for shape = rectangle:
>
> $$
> \begin{aligned}
>   I_{\mathrm{web},c} &=  \frac{  b_{\mathrm{web}}  \cdot  {h_{\mathrm{web}}}^{3}  }{ 12 } \\
>     &= \frac{  20\ \mathrm{mm}  \cdot  {\left(100\ \mathrm{mm} \right)}^{3}  }{ 12 } \\
>     &= 1.6667\times 10^{6}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{\mathrm{web},c}$ is the second moment of area about the centroidal axis; $b_{\mathrm{web}}$ is width, parallel to the axis; and $h_{\mathrm{web}}$ is height, across the axis. It measures how far the area lies from the axis, and with the modulus of elasticity it is a beam's stiffness in bending. Each is about the centroidal axis parallel to the width $b$, or any diameter of a round shape.
>
> $$
> \begin{aligned}
>   d_{\mathrm{web}} &=   \overline{y} - y_{\mathrm{web}} \\
>     &=  80.0\ \mathrm{mm} - 50\ \mathrm{mm} \\
>     &= 30.0\ \mathrm{mm}
> \end{aligned}
> $$
>
> Parallel axis theorem:
>
> $$
> \begin{aligned}
>   I_{\mathrm{web}} &=  I_{\mathrm{web},c} +  A_{\mathrm{web}}  \cdot  {d_{\mathrm{web}}}^{2} \\
>     &= 1.6667\times 10^{6}\ \mathrm{mm}^{4} +  2000\ \mathrm{mm}^{2}  \cdot  {\left(30.0\ \mathrm{mm} \right)}^{2} \\
>     &= 3.4667\times 10^{6}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{\mathrm{web}}$ is the second moment of area about the axis, $I_{\mathrm{web},c}$ is the second moment of area about the parallel axis through the centroid, $A_{\mathrm{web}}$ is the area, and $d_{\mathrm{web}}$ is the distance between the two axes. The centroidal axis has the smallest second moment of area of all the axes parallel to it.
>
> Second moment of area, for shape = rectangle:
>
> $$
> \begin{aligned}
>   I_{\mathrm{flange},c} &=  \frac{  b_{\mathrm{flange}}  \cdot  {h_{\mathrm{flange}}}^{3}  }{ 12 } \\
>     &= \frac{  100\ \mathrm{mm}  \cdot  {\left(20\ \mathrm{mm} \right)}^{3}  }{ 12 } \\
>     &= 6.6667\times 10^{4}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{\mathrm{flange},c}$ is the second moment of area about the centroidal axis; $b_{\mathrm{flange}}$ is width, parallel to the axis; and $h_{\mathrm{flange}}$ is height, across the axis. It measures how far the area lies from the axis, and with the modulus of elasticity it is a beam's stiffness in bending. Each is about the centroidal axis parallel to the width $b$, or any diameter of a round shape.
>
> $$
> \begin{aligned}
>   d_{\mathrm{flange}} &=   y_{\mathrm{flange}} - \overline{y} \\
>     &=  110\ \mathrm{mm} - 80.0\ \mathrm{mm} \\
>     &= 30.0\ \mathrm{mm}
> \end{aligned}
> $$
>
> Parallel axis theorem:
>
> $$
> \begin{aligned}
>   I_{\mathrm{flange}} &=  I_{\mathrm{flange},c} +  A_{\mathrm{flange}}  \cdot  {d_{\mathrm{flange}}}^{2} \\
>     &= 6.6667\times 10^{4}\ \mathrm{mm}^{4} +  2000\ \mathrm{mm}^{2}  \cdot  {\left(30.0\ \mathrm{mm} \right)}^{2} \\
>     &= 1.8667\times 10^{6}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{\mathrm{flange}}$ is the second moment of area about the axis, $I_{\mathrm{flange},c}$ is the second moment of area about the parallel axis through the centroid, $A_{\mathrm{flange}}$ is the area, and $d_{\mathrm{flange}}$ is the distance between the two axes. The centroidal axis has the smallest second moment of area of all the axes parallel to it.
>
> $$
> \begin{aligned}
>   I_{x} &=  I_{\mathrm{web}} + I_{\mathrm{flange}} \\
>     &= 3.4667\times 10^{6}\ \mathrm{mm}^{4} + 1.8667\times 10^{6}\ \mathrm{mm}^{4} \\
>     &= 5.3333\times 10^{6}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{\mathrm{bottom}} &=  \overline{y}  = 80.0\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{\mathrm{top}} &=   h_{\mathrm{tee}} - \overline{y} \\
>     &=  120\ \mathrm{mm} - 80.0\ \mathrm{mm} \\
>     &= 40.0\ \mathrm{mm}
> \end{aligned}
> $$
>
> Section modulus:
>
> $$
> \begin{aligned}
>   S_{\mathrm{bottom}} &=  \frac{ I_{x} }{ c_{\mathrm{bottom}} } \\
>     &= \frac{ 5.3333\times 10^{6}\ \mathrm{mm}^{4} }{ 80.0\ \mathrm{mm} } \\
>     &= 6.6667\times 10^{4}\ \mathrm{mm}^{3}
> \end{aligned}
> $$
>
> where $S_{\mathrm{bottom}}$ is the elastic section modulus, $I_{x}$ is the second moment of area of the section about its neutral axis, and $c_{\mathrm{bottom}}$ is the distance from the neutral axis to the farthest fiber. The largest bending stress is the moment over it. A section that isn't symmetric about the neutral axis has two, one for each side.
>
> Section modulus:
>
> $$
> \begin{aligned}
>   S_{\mathrm{top}} &=  \frac{ I_{x} }{ c_{\mathrm{top}} } \\
>     &= \frac{ 5.3333\times 10^{6}\ \mathrm{mm}^{4} }{ 40.0\ \mathrm{mm} } \\
>     &= 1.3333\times 10^{5}\ \mathrm{mm}^{3}
> \end{aligned}
> $$
>
> where $S_{\mathrm{top}}$ is the elastic section modulus and $c_{\mathrm{top}}$ is the distance from the neutral axis to the farthest fiber. The largest bending stress is the moment over it. A section that isn't symmetric about the neutral axis has two, one for each side.
<!-- kj:end -->

The centroid is 80 mm above the bottom, pulled toward the flange, which has half the area in a sixth of the depth. The second moment of area is 5.33 million mm⁴, and two thirds of it is the two $Ad^2$ terms. Because the centroid is nearer the top, the bottom of the web is the farther fiber: its section modulus is half the top's, so the bending stress at the bottom is twice the stress at the top. A tee suits a material that is weaker in tension than in compression, such as cast iron, when the flange is put on the tension side.

In kiloJoule, `kj.sections.tee` gives all of this in one line, with the section drawn: see [Properties of sections](../../../../docs/sections.md).

## Where to go from here

- What $I$ and $S$ are for: [Bending and shear in beams](bending.md) and [Deflection of beams](deflection.md).
- $J$ at work: [Torsion](torsion.md).
- The radius of gyration at work: [Columns and buckling](columns.md).
