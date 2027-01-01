---
title: Properties of sections
status: draft
updated: 2026-12-31
---

# Properties of sections

`kj.sections` finds what a beam's, a shaft's or a column's section contributes to its strength and stiffness: the area, the centroid, the second moments of area, the section moduli, the radii of gyration, and the first moment of area that the shear formula takes. A section is one shape, or shapes added and taken away.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
tee = kj.sections.tee(b=Quantity(150, 'mm'), h=Quantity(200, 'mm'), t_w=Quantity(12, 'mm'), t_f=Quantity(20, 'mm'))
tee.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/sections-1.png)
<!-- kj:end -->

The results are read from the section. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
A = tee.A
c_bottom = tee.c_bottom
I_x = tee.I_x
S_x = tee.S_x
r_y = tee.r_y
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   A &=  \underset{ tee }{ A }  = 5160.0\ \mathrm{mm}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{\mathrm{bottom}} &=  \underset{ tee }{ \verb!c_bottom! }  = 148.14\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   I_{x} &=  \underset{ tee }{ \verb!I_x! }  = 1.849\times 10^{7}\ \mathrm{mm}^{4} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   S_{x} &=  \underset{ tee }{ \verb!S_x! }  = 1.2482\times 10^{5}\ \mathrm{mm}^{3} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   r_{y} &=  \underset{ tee }{ \verb!r_y! }  = 33.093\ \mathrm{mm} 
> \end{aligned}
> $$
<!-- kj:end -->

## The shapes

![Sections and the dimensions their second moments of area are written with, each about the centroidal axis drawn](../kilojoule/formulas/solids/figures/section_shapes.svg)

Each dimension comes with its units, and the results are in the units of the first one given.

| Shape | What it is |
| --- | --- |
| `rectangle(b, h)` | a solid rectangle, `b` across and `h` high |
| `circle(d)` | a solid circle |
| `tube(d_o, d_i)` or `tube(d_o, t=)` | a round tube, from its inner diameter or its wall |
| `triangle(b, h, apex=)` | a triangle with its base across; `apex` is how far along the base its top corner is, half way unless given |
| `semicircle(r)` | a half circle, its straight edge down |
| `I(b, h, t_w, t_f)` | an I-section with equal flanges, its web upright |
| `channel(b, h, t_w, t_f)` | a channel, its web at the left |
| `tee(b, h, t_w, t_f)` | a tee, its flange on top |
| `angle(b, h, t)` | an angle, one leg across the bottom and one up the left side |
| `box(b, h, t)` | a rectangular tube |
| `polygon(points)` | any section with straight sides, from its corners in order |

## What a section gives

| Result | What it is |
| --- | --- |
| `A` | the area |
| `centroid` | where the centroid is, `(x, y)`, in the coordinates the parts were placed in |
| `I_x`, `I_y`, `I_xy` | the second moments of area about the horizontal and the vertical axis through the centroid, and the product of inertia |
| `I_1`, `I_2`, `theta_p` | the principal second moments of area, and the angle from x to the axis of the larger |
| `J` | the polar second moment of area, `I_x + I_y`. It is the torsion constant of a round section only |
| `c_top`, `c_bottom`, `c_left`, `c_right`, `c` | the distances from the centroid to the farthest fibers; `c` is the larger of the top's and the bottom's |
| `S_x`, `S_top`, `S_bottom`, `S_y` | the elastic section moduli. `S_x` is the smaller of the top's and the bottom's, which sets the largest stress |
| `Z_x`, `shape_factor` | the plastic section modulus, and how much more moment the section carries fully yielded than at first yield |
| `r_x`, `r_y`, `r_min` | the radii of gyration; a column buckles about the axis of `r_min` |
| `Q(y)`, `width_at(y)` | the first moment of the area beyond a cut at the height `y` from the centroid, and the width of the material there: the Q and the t of the shear formula |
| `about(y)` | the second moment of area about a horizontal axis at another height, by the parallel axis theorem |
| `width`, `height` | the section's whole width and height |

The second moments of area are about the axes through the whole section's own centroid, which is where a beam's neutral axis is.

## Sections made of parts

![A section's centroidal axis and a parallel axis a distance away](../kilojoule/formulas/solids/figures/parallel_axis.svg)

Every shape starts with its centroid at the origin. `.at(x=, y=)` puts its centroid somewhere else, `+` joins sections, and `-` takes one out of another, as a hole:

```python
beam = kj.sections.I(b=Quantity(100, 'mm'), h=Quantity(200, 'mm'), t_w=Quantity(6, 'mm'), t_f=Quantity(10, 'mm'))
plate = kj.sections.rectangle(Quantity(100, 'mm'), Quantity(12, 'mm'))
covered = beam + plate.at(y=Quantity(106, 'mm'))                       # a cover plate welded on top
drilled = covered - kj.sections.circle(Quantity(18, 'mm')).at(y=Quantity(-60, 'mm'))   # a hole through the web
drilled.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/sections-3.png)
<!-- kj:end -->

```python
%%kilojoule
I_beam = beam.I_x
I_covered = covered.I_x
ybar = covered.centroid[1]
I_drilled = drilled.I_x
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   I_{\mathrm{beam}} &=  \underset{ beam }{ \verb!I_x! }  = 2.0983\times 10^{7}\ \mathrm{mm}^{4} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   I_{\mathrm{covered}} &=  \underset{ covered }{ \verb!I_x! }  = 3.07\times 10^{7}\ \mathrm{mm}^{4} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \overline{y} &=  {\underset{ covered }{ centroid }}_{ 1 }  = 29.72\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   I_{\mathrm{drilled}} &=  \underset{ drilled }{ \verb!I_x! }  = 2.8517\times 10^{7}\ \mathrm{mm}^{4} 
> \end{aligned}
> $$
<!-- kj:end -->

## Showing the steps

A line of a `%%kilojoule` cell that ends in a section shows the table a textbook sets up: each part's area, the height of its centroid, and its own second moment of area, then the centroid of the whole and the parallel axis theorem for each part.

```python
%%kilojoule
tee
```

<!-- kj:output -->
> [!example] Output
>
> **A section in parts.** The section is cut into simple parts. Each has its own area, the height of its own centroid above the bottom of the section, and its own second moment of area about the axis through that centroid:
>
> Part 1, a rectangle, with its centroid at the height y_1:
>
> $$
> \begin{aligned}
>   A_{1} &=   b_{1}  \cdot  h_{1} \\
>     &=  12.0\ \mathrm{mm}  \cdot  180.0\ \mathrm{mm} \\
>     &= 2160.0\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> Second moment of area, for shape = rectangle:
>
> $$
> \begin{aligned}
>   I_{x1} &=  \frac{  b_{1}  \cdot  {h_{1}}^{3}  }{ 12 } \\
>     &= \frac{  12.0\ \mathrm{mm}  \cdot  {\left(180.0\ \mathrm{mm} \right)}^{3}  }{ 12 } \\
>     &= 5.832\times 10^{6}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{x1}$ is the second moment of area about the centroidal axis; $b_{1}$ is width, parallel to the axis; and $h_{1}$ is height, across the axis. It measures how far the area lies from the axis, and with the modulus of elasticity it is a beam's stiffness in bending. Each is about the centroidal axis parallel to the width $b$, or any diameter of a round shape.
>
> Part 2, a rectangle, with its centroid at the height y_2:
>
> $$
> \begin{aligned}
>   A_{2} &=   b_{2}  \cdot  h_{2} \\
>     &=  150.0\ \mathrm{mm}  \cdot  20.0\ \mathrm{mm} \\
>     &= 3000.0\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> Second moment of area, for shape = rectangle:
>
> $$
> \begin{aligned}
>   I_{x2} &=  \frac{  b_{2}  \cdot  {h_{2}}^{3}  }{ 12 } \\
>     &= \frac{  150.0\ \mathrm{mm}  \cdot  {\left(20.0\ \mathrm{mm} \right)}^{3}  }{ 12 } \\
>     &= 1\times 10^{5}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{x2}$ is the second moment of area about the centroidal axis; $b_{2}$ is width, parallel to the axis; and $h_{2}$ is height, across the axis. It measures how far the area lies from the axis, and with the modulus of elasticity it is a beam's stiffness in bending. Each is about the centroidal axis parallel to the width $b$, or any diameter of a round shape.
>
> The area is the sum of the parts', and the centroid is at the height where their first moments balance:
>
> $$
> \begin{aligned}
>   A &=  A_{1} + A_{2} \\
>     &= 2160.0\ \mathrm{mm}^{2} + 3000.0\ \mathrm{mm}^{2} \\
>     &= 5160.0\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \overline{y} &=  \frac{  A_{1}  \cdot  y_{1}  +  A_{2}  \cdot  y_{2}  }{ A } \\
>     &= \frac{  2160.0\ \mathrm{mm}^{2}  \cdot  90.0\ \mathrm{mm}  +  3000.0\ \mathrm{mm}^{2}  \cdot  190.0\ \mathrm{mm}  }{ 5160.0\ \mathrm{mm}^{2} } \\
>     &= 148.14\ \mathrm{mm}
> \end{aligned}
> $$
>
> Each part's second moment of area is moved from its own centroid to the section's by the parallel axis theorem, and they add:
>
> Parallel axis theorem and Parallel axis theorem:
>
> $$
> \begin{aligned}
>   I_{x} &=  I_{x1} +  A_{1}  \cdot  {\left( y_{1} - \overline{y} \right)}^{2}  + I_{x2} +  A_{2}  \cdot  {\left( y_{2} - \overline{y} \right)}^{2} \\
>     &= 5.832\times 10^{6}\ \mathrm{mm}^{4} +  2160.0\ \mathrm{mm}^{2}  \cdot  {\left( 90.0\ \mathrm{mm} - 148.14\ \mathrm{mm} \right)}^{2}  + 1\times 10^{5}\ \mathrm{mm}^{4} +  3000.0\ \mathrm{mm}^{2}  \cdot  {\left( 190.0\ \mathrm{mm} - 148.14\ \mathrm{mm} \right)}^{2} \\
>     &= 1.849\times 10^{7}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> Parallel axis theorem: $I_{x1}$ is the second moment of area about the parallel axis through the centroid and $A_{1}$ is the area. The centroidal axis has the smallest second moment of area of all the axes parallel to it.
>
> Parallel axis theorem: $I_{x2}$ is the second moment of area about the parallel axis through the centroid and $A_{2}$ is the area. The centroidal axis has the smallest second moment of area of all the axes parallel to it.
>
> The fiber farthest from the centroidal axis is at the distance c, which gives the section modulus, and the area gives the radius of gyration:
>
> | Result | |
> | --- | --- |
> | c | 148.14 mm |
>
> Section modulus:
>
> $$
> \begin{aligned}
>   S_{x} &=  \frac{ I_{x} }{ c } \\
>     &= \frac{ 1.849\times 10^{7}\ \mathrm{mm}^{4} }{ 148.14\ \mathrm{mm} } \\
>     &= 1.2482\times 10^{5}\ \mathrm{mm}^{3}
> \end{aligned}
> $$
>
> where $S_{x}$ is the elastic section modulus, $I_{x}$ is the second moment of area of the section about its neutral axis, and $c$ is the distance from the neutral axis to the farthest fiber. The largest bending stress is the moment over it. A section that isn't symmetric about the neutral axis has two, one for each side.
>
> Radius of gyration of a section:
>
> $$
> \begin{aligned}
>   r_{x} &=  \sqrt{\frac{ I_{x} }{ A }} \\
>     &= \sqrt{\frac{ 1.849\times 10^{7}\ \mathrm{mm}^{4} }{ 5160.0\ \mathrm{mm}^{2} }} \\
>     &= 59.861\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $r_{x}$ is the radius of gyration, $I_{x}$ is the second moment of area about the axis, and $A$ is the cross-sectional area. A column buckles about the axis with the least radius of gyration. A rectangle's is its side across the axis over the square root of 12, and a solid circle's is $d/4$.
<!-- kj:end -->

`tee.steps()` gives the same anywhere, and `print(tee.steps().source)` the lines themselves. The steps are for the horizontal axis; the other results come from the same sums.

## The shear formula

The shear stress at a cut across a beam's section is `V Q/(I t)`. `Q(y)` is the first moment, about the neutral axis, of the area beyond a cut at the height `y` from the centroid, and `width_at(y)` the width of the material there:

![The shear stress across a rectangular section, largest at the neutral axis, and the area beyond the cut that its first moment is taken of](../kilojoule/formulas/solids/figures/beam_shear_stress.svg)

```python
%%kilojoule
V = Quantity(40, 'kN')
y = Quantity(0, 'mm')
Q = tee.Q(y)
t = tee.width_at(y)
tau = kj.formulas.transverse_shear_stress(V=V, Q=Q, I=tee.I_x, t=t).to('MPa')
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   V &=  40\ \mathrm{kN} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y &=  0\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Q &=  \mathrm{ \underset{ tee }{ Q } }\left( y \right)  = \mathrm{ \underset{ tee }{ Q } }\left( 0\ \mathrm{mm} \right) = 1.3167\times 10^{5}\ \mathrm{mm}^{3}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t &=  \mathrm{ \underset{ tee }{ \verb!width_at! } }\left( y \right)  = \mathrm{ \underset{ tee }{ \verb!width_at! } }\left( 0\ \mathrm{mm} \right) = 12.0\ \mathrm{mm}
> \end{aligned}
> $$
>
> Shear formula (Timoshenko, 1955):
>
> $$
> \begin{aligned}
>   \tau &=  \frac{  V  \cdot  Q  }{  \underset{ tee }{ \verb!I_x! }  \cdot  t  } \\
>     &= \frac{  40\ \mathrm{kN}  \cdot  1.3167\times 10^{5}\ \mathrm{mm}^{3}  }{  1.849\times 10^{7}\ \mathrm{mm}^{4}  \cdot  12.0\ \mathrm{mm}  } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{kN}/\mathrm{mm}^{2} } \right) \\
>     &= 23.737\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\tau$ is the shear stress at the cut; $V$ is the shear force at the section; $Q$ is the first moment, about the neutral axis, of the area beyond the cut; $\underset{ tee }{ \verb!I_x! }$ is the second moment of area of the section about its neutral axis; and $t$ is the width of the section at the cut. It is zero at the top and bottom of the section and largest at the neutral axis for most sections. The same stress acts along the beam, between its layers.
<!-- kj:end -->

## Axes that aren't principal

A section without an axis of symmetry along x or y has a product of inertia, and its principal axes are turned. `plot()` draws them dashed, 1 for the larger second moment of area:

```python
angle = kj.sections.angle(b=Quantity(100, 'mm'), h=Quantity(150, 'mm'), t=Quantity(10, 'mm'))
angle.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/sections-7.png)
<!-- kj:end -->

```python
%%kilojoule
I_xy = angle.I_xy
I_1 = angle.I_1
I_2 = angle.I_2
theta_p = angle.theta_p
r_min = angle.r_min
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   I_{xy} &=  \underset{ angle }{ \verb!I_xy! }  = -1.9688\times 10^{6}\ \mathrm{mm}^{4} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   I_{1} &=  \underset{ angle }{ \verb!I_1! }  = 6.452\times 10^{6}\ \mathrm{mm}^{4} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   I_{2} &=  \underset{ angle }{ \verb!I_2! }  = 1.1505\times 10^{6}\ \mathrm{mm}^{4} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta_{p} &=  \underset{ angle }{ \verb!theta_p! }  = 23.981\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   r_{\mathrm{min}} &=  \underset{ angle }{ \verb!r_min! }  = 21.894\ \mathrm{mm} 
> \end{aligned}
> $$
<!-- kj:end -->

## Uncertainty

A dimension given with an uncertainty is followed into every result. The second moment of area of a rectangle goes as the cube of its height, so 1 % on the height is 3 % on it:

```python
sawn = kj.sections.rectangle(Quantity(60, 'mm'), Quantity(120, 'mm', uncertainty=1.2))
```

```python
%%kilojoule
I_x = sawn.I_x
S_x = sawn.S_x
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   I_{x} &=  \underset{ sawn }{ \verb!I_x! }  = \left(8{\color{gray}{.64}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.26}}}\right)\times 10^{6}\ \mathrm{mm}^{4} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   S_{x} &=  \underset{ sawn }{ \verb!S_x! }  = \left(1.4{\color{gray}{40}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.029}}}\right)\times 10^{5}\ \mathrm{mm}^{3} 
> \end{aligned}
> $$
<!-- kj:end -->

## Not here yet

- Fillets and rounded corners, and tables of rolled steel shapes.
- The torsion constant and the shear center of a section that isn't round. The library has a rectangle's and a thin-walled tube's: `kj.formulas.rectangular_bar_torsion_constant`, `kj.formulas.thin_walled_tube_twist`.
- The plastic modulus about the vertical axis, and sections of two materials. For a composite beam see `kj.formulas.transformed_section_stress`.
