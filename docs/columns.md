---
title: Columns
status: draft
updated: 2027-01-01
---

# Columns

`kj.columns.Column` is a straight member in compression. It finds how slender the column is, which of Euler's and Johnson's formulas that calls for, and the load that brings it down. It also finds the stress when the load is off the axis.

<!-- kj:setup
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
pipe = kj.sections.tube(Quantity(60, 'mm'), Quantity(50, 'mm'))
column = kj.columns.Column(Quantity(3, 'm'), section=pipe, E=Quantity(200, 'GPa'), S_y=Quantity(250, 'MPa'))
column.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/columns-1.png)
<!-- kj:end -->

The picture shows the column with its ends, straight and buckled, and where it is on the curve of critical stress. [Columns and buckling](formulas/solids-columns.md) explains both curves.

The results are read from the column. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
lambda_s = column.slenderness
P_cr = column.P_cr
sigma_cr = column.sigma_cr
P_allow = column.allowable_load(2)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \lambda_{s} &=  \underset{ column }{ slenderness }  = 153.64 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   P_{\mathrm{cr}} &=  \underset{ column }{ \verb!P_cr! }  = 72.24\ \mathrm{kN} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{cr}} &=  \underset{ column }{ \verb!sigma_cr! }  = 83.617\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   P_{\mathrm{allow}} &=  \mathrm{ \underset{ column }{ \verb!allowable_load! } }\left( 2 \right)  = 36.12\ \mathrm{kN} 
> \end{aligned}
> $$
<!-- kj:end -->

## Making a column

A column needs its length, its section and its stiffness. Its loads are compressive, and positive.

| Given as | What it is |
| --- | --- |
| `L` | the length between the ends |
| `section=` | a [section](sections.md), or in its place `A=` with `I=`, the smallest second moment of area |
| `E=` | the modulus of elasticity |
| `S_y=` | the yield strength, which decides between the two formulas |
| `material=` | a [solid](heat-transfer-properties.md) that has both, in place of `E=` and `S_y=` |
| `ends=` | `"pinned-pinned"` (the default), `"fixed-fixed"`, `"fixed-pinned"` or `"fixed-free"` |
| `K=` | an effective length factor, in place of the ideal one of those ends |

![Columns with four kinds of ends and their buckled shapes, each with its effective length factor](../kilojoule/formulas/solids/figures/column_end_conditions.svg)

Real built-in ends give a little, so design codes use larger factors than the ideal ones. Give theirs as `K=`, such as `ends="fixed-fixed", K=0.65`.

Without a yield strength, Euler's formula is used whatever the slenderness. It gives a short column more than it can carry, so give `S_y=` unless you know the column is long.

## What a column gives

| Result | What it is |
| --- | --- |
| `P_cr`, `sigma_cr` | the critical load, which the column fails at, and the average stress then |
| `slenderness`, `transition_slenderness` | the slenderness ratio, and the one that divides long columns from shorter ones |
| `kind` | `"long"`, where Euler's formula holds, or `"intermediate"`, where Johnson's does |
| `r`, `K`, `L_e` | the radius of gyration, the effective length factor and the effective length |
| `P_E`, `P_y` | Euler's load, and the load that would bring a very short column to yield |
| `axis` | the axis the column bends about when it buckles |
| `allowable_load(n)` | the load it may carry with a factor of safety |
| `safety_factor(P)` | the factor of safety under a load |
| `stress(P, e)`, `yield_load(e)` | for a load off the axis: the largest stress, and the load that brings it to yield |

## Showing the steps

In a `%%kilojoule` cell, a line that ends in a column shows how its critical load is reached. This one is shorter, so Johnson's formula applies:

```python
strut = kj.columns.Column(Quantity(2, 'm'), section=pipe, E=Quantity(200, 'GPa'), S_y=Quantity(250, 'MPa'))
```

```python
%%kilojoule
strut
```

<!-- kj:output -->
> [!example] Output
>
> **How slender the column is.** The least radius of gyration of the section, with the effective length of a column with pinned-pinned ends, gives the slenderness ratio:
>
> Radius of gyration of a section:
>
> $$
> \begin{aligned}
>   r &=  \sqrt{\frac{ I }{ A }} \\
>     &= \sqrt{\frac{ 3.2938\times 10^{5}\ \mathrm{mm}^{4} }{ 863.94\ \mathrm{mm}^{2} }} \\
>     &= 19.526\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $r$ is the radius of gyration, $I$ is the second moment of area about the axis, and $A$ is the cross-sectional area. A column buckles about the axis with the least radius of gyration. A rectangle's is its side across the axis over the square root of 12, and a solid circle's is $d/4$.
>
> Effective length factor of a column (Timoshenko and Gere, 1961):
>
> $$
> \begin{aligned}
>   K &=  1  = 1.0 
> \end{aligned}
> $$
>
> where $K$ is the effective length factor and $K_{e} = 1$ for ends = pinned-pinned. The effective length is the distance between the points of the buckled shape where it changes the way it curves. Real built-in ends give a little, so design codes use somewhat larger values: 0.65 and 0.80 in place of 0.5 and 0.7, and 2.1 for 2.
>
> Slenderness ratio:
>
> $$
> \begin{aligned}
>   \lambda_{s} &=  \frac{  K  \cdot  L  }{ r } \\
>     &= \frac{  1.0  \cdot  2\ \mathrm{m}  }{ 19.526\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= 102.43
> \end{aligned}
> $$
>
> where $K$ is the effective length factor of the column's ends, $L$ is the length of the column, and $r$ is the least radius of gyration of the section.
>
> **Which formula.** Euler's curve and Johnson's parabola meet at the slenderness ratio
>
> Slenderness ratio between short and long columns (Johnson et al., 1893):
>
> $$
> \begin{aligned}
>   \lambda_{t} &=  \sqrt{\frac{   2  \cdot  {\pi}^{2}   \cdot  E  }{ S_{y} }} \\
>     &= \sqrt{\frac{   2  \cdot  { 3.1416 }^{2}   \cdot  200\ \mathrm{GPa}  }{ 250\ \mathrm{MPa} }} \cdot \left( \frac{ 31.62278\ \mathrm{MPa}^{0.5} }{ 1\ \mathrm{GPa}^{0.5} } \right) \\
>     &= 125.66
> \end{aligned}
> $$
>
> where $\lambda_{t}$ is the slenderness ratio at the transition, $E$ is the modulus of elasticity (Young's modulus), and $S_{y}$ is the yield strength. A column more slender than this follows Euler's formula, and a shorter one Johnson's. About 126 for a steel with a yield strength of 250 MPa.
>
> The column is less slender than that, so it yields in part before it buckles, and Johnson's formula gives its critical stress:
>
> Johnson column formula (Johnson et al., 1893):
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{cr}} &=   S_{y} - \frac{ {\left(\frac{   S_{y}  \cdot  K   \cdot  L  }{   2  \cdot  \pi   \cdot  r  }\right)}^{2} }{ E } \\
>     &=  250\ \mathrm{MPa} - \frac{ {\left(\frac{   250\ \mathrm{MPa}  \cdot  1.0   \cdot  2\ \mathrm{m}  }{   2  \cdot   3.1416    \cdot  19.526\ \mathrm{mm}  }\right)}^{2} }{ 200\ \mathrm{GPa} } \cdot \left( \frac{ 1000\ \mathrm{GPa} \cdot \mathrm{mm}^{2} }{ 1\ \mathrm{MPa} \cdot \mathrm{m}^{2} } \right) \\
>     &= 166.95\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{\mathrm{cr}}$ is the critical stress. A fit to tests of columns that yield in part before they buckle. It meets Euler's curve, with the same slope, where the critical stress is half the yield strength.
>
> The critical load is that stress over the whole area:
>
> $$
> \begin{aligned}
>   P_{\mathrm{cr}} &=   \sigma_{\mathrm{cr}}  \cdot  A \\
>     &= 166.95\ \mathrm{MPa}  \cdot  863.94\ \mathrm{mm}^{2} \cdot \left( \frac{ 1\ \mathrm{kN} }{ 1000\ \mathrm{MPa} \cdot \mathrm{mm}^{2} } \right) \\
>     &= 144.23\ \mathrm{kN}
> \end{aligned}
> $$
<!-- kj:end -->

`strut.steps().source` has these lines as text, to copy into a cell of your own.

## A column braced in one direction

A column bends about the weakest axis of its section. Braces along its height can stop that, and then the other axis may be the one that fails. Give the length between the braces as `L_y=`, for bending about the section's y axis. Both axes are checked, and the one with the larger slenderness ratio decides. This post is 6 m tall and braced every 1.5 m:

```python
post = kj.columns.Column(Quantity(6, 'm'), L_y=Quantity(1500, 'mm'), E=Quantity(200, 'GPa'), S_y=Quantity(250, 'MPa'),
                         section=kj.sections.I(b=Quantity(100, 'mm'), h=Quantity(200, 'mm'), t_w=Quantity(6, 'mm'), t_f=Quantity(10, 'mm')))
print(post.table())
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> Column(6 m, pinned-pinned)
> buckles about = the x axis
> effective length = 6 m
> radius of gyration = 82.538 mm
> slenderness ratio = 72.694
> transition slenderness ratio = 125.66
> formula = Johnson
> critical stress = 208.17 MPa
> critical load = 641.17 kN
> ```
<!-- kj:end -->

`ends_y=` and `K_y=` do the same for the ends.

## A load off the axis

A load a distance `e` off the axis bends the column from the start, and the stress grows faster than the load. The [secant formula](formulas/solids-columns.md#loads-off-the-axis) gives the largest stress:

```python
%%kilojoule
e = Quantity(10, 'mm')
sigma_max = column.stress(Quantity(20, 'kN'), e)
P_yield = column.yield_load(e)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   e &=  10\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{max}} &=  \mathrm{ \underset{ column }{ stress } }\left( 20\ \mathrm{kN}, e \right)  = \mathrm{ \underset{ column }{ stress } }\left( 20\ \mathrm{kN}, 10\ \mathrm{mm} \right) = 50.039\ \mathrm{MPa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   P_{\mathrm{yield}} &=  \mathrm{ \underset{ column }{ \verb!yield_load! } }\left( e \right)  = \mathrm{ \underset{ column }{ \verb!yield_load! } }\left( 10\ \mathrm{mm} \right) = 51.272\ \mathrm{kN}
> \end{aligned}
> $$
<!-- kj:end -->

Put a factor of safety on the load at yield, and not on the stress.

![A column loaded off its axis, which bends from the start](../kilojoule/formulas/solids/figures/eccentric_column.svg)

## Uncertainty

A value given with an uncertainty is followed into every result:

```python
%%kilojoule
E_steel = Quantity(200, 'GPa', uncertainty=5)
measured = kj.columns.Column(Quantity(3, 'm'), section=pipe, E=E_steel, S_y=Quantity(250, 'MPa')).P_cr
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   E_{\mathrm{steel}} &=  \left(20{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5}}}\right)\ \mathrm{GPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{measured} &=  \underset{ columns.Column(Quantity(3, 'm'), section = pipe, E = \verb!E_steel!, \verb!S_y! = Quantity(250, 'MPa')) }{ \verb!P_cr! }  = \left(7{\color{gray}{2.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.8}}}\right)\ \mathrm{kN} 
> \end{aligned}
> $$
<!-- kj:end -->

See [Uncertainty](uncertainty.md) for how the two are combined.

## Not here yet

- Columns whose section changes along their length.
- A column that carries loads across it as well as along it.
- The curves of steel, aluminum and timber design codes.
