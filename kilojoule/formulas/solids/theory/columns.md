---
title: Columns and buckling
summary: Slender members in compression, which fail by bowing sideways at a load far below what would crush them. Euler's critical load, how the ends and the slenderness change it, shorter columns that yield first, and loads that are off the axis.
builds_on: [buckling, second-moment-of-area, strength-and-factor-of-safety]
---

# Columns and buckling

## Stability, not strength

A short block in compression fails when the [stress](../../concepts/stress.md) $P/A$ reaches the material's strength. A long, thin member doesn't get that far. At a much smaller load it suddenly bows sideways and collapses. This is [buckling](../../concepts/buckling.md), and it is a failure of stability: the straight shape stops being the one the member returns to.

The difference shows in what helps. A stronger material doesn't make a slender column carry more. A stiffer material does, and so does a section with its area farther from the center, a shorter length, or better-held ends.

## Euler's load

Take a straight column with pinned ends and imagine it bent slightly. The load, acting on the bent shape, bends it further. The column's stiffness in bending straightens it. They are in balance at one load, the critical load, found by Euler:

$$
P_{cr} = \frac{\pi^2 E I}{L^2}
$$

Below it the column is stable. At it, the column can stay in a bent shape, and any more load brings it down. The formula has the modulus $E$ and no strength. It has the [second moment of area](../../concepts/second-moment-of-area.md) $I$, and the smallest one of the section, because the column bends about its weakest axis. And the load falls with the square of the length: a column twice as long carries a quarter as much.

## The ends

How the ends are held changes the shape the column buckles into. Each case is reduced to the pinned one by an effective length $KL$: the length of the pinned column that would buckle at the same load. Ends that are built in, and can't turn, halve the effective length and raise the load four times. A flagpole, built in at the base and free at the top, has an effective length of twice its height.

![Columns with four kinds of ends and their buckled shapes, each with its effective length factor](../figures/column_end_conditions.svg)

Real ends are never perfectly built in, and design codes use somewhat larger factors than the ideal ones.

## Slenderness, and shorter columns

Divide Euler's load by the area and the critical stress depends on a single number, the slenderness ratio $KL/r$, where $r = \sqrt{I/A}$ is the section's radius of gyration. The critical stress falls as one over its square.

For a small enough slenderness ratio, Euler's critical stress is above the yield strength, which can't be: the column yields first. Even before that, real columns fall short of Euler's curve, because yielding starts at the most stressed fibers as soon as the column bends at all. Johnson's formula covers this range with a parabola that starts at the yield strength for a very short column and meets Euler's curve at half the yield strength. The slenderness ratio at that point divides long columns from intermediate ones.

![Critical stress of a column against its slenderness ratio: Euler's curve and Johnson's parabola](../figures/column_curve.svg)

## Loads off the axis

A column whose load is off its axis by a distance $e$ bends from the first newton. There is no sudden buckling. The deflection and the stress grow faster and faster as the load nears the critical load. The secant formula gives the largest stress, and the column fails when that reaches the yield strength.

Every real column is a little crooked and its load a little off center, so this is the more realistic picture. It is also why columns are given generous factors of safety.

![A column loaded off its axis, which bends from the start](../figures/eccentric_column.svg)

## Choosing a formula

| The question | Formula |
|---|---|
| Critical load of a long column | [Euler buckling load](../euler_buckling_load.toml) |
| Effective length factor for the ends | [Effective length factor](../effective_length_factor.toml) |
| How slender the column is | [Slenderness ratio](../slenderness_ratio.toml), with the [radius of gyration](../radius_of_gyration.toml) |
| Is the column long or intermediate? | [Slenderness ratio between short and long columns](../transition_slenderness.toml) |
| Critical stress of a long column | [Critical stress of a slender column](../critical_buckling_stress.toml) |
| Critical stress of an intermediate column | [Johnson column formula](../johnson_column.toml) |
| Largest stress with the load off the axis | [Secant formula](../secant_formula.toml) |

Find the slenderness ratio first and compare it with the transition value. Above it, use Euler. Below it, use Johnson. Use the smallest radius of gyration of the section, unless the column is braced in that direction, in which case check both axes, each with its own length. The critical load is where the column fails: divide it by the factor of safety for the load it may carry.

## Example: a pipe column

A steel pipe with an outer diameter of 60 mm and an inner diameter of 50 mm stands 3 m tall with pinned ends. The steel has a modulus of elasticity of 200 GPa and a yield strength of 250 MPa. Find the load at which it buckles.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
d_o = Quantity(60, "mm")
d_i = Quantity(50, "mm")
L_col = Quantity(3, "m")
E_steel = Quantity(200, "GPa")
S_y = Quantity(250, "MPa")
```

A pipe has the same second moment of area about every axis through its center. The slenderness ratio decides which formula applies.

```python
%%kilojoule
A_col = (pi*(d_o**2 - d_i**2)/4).to("mm^2")
I_col = kj.formulas.second_moment_of_area(shape="hollow circle", d_o=d_o, d_i=d_i).to("mm^4")
r_col = kj.formulas.radius_of_gyration(I=I_col, A=A_col).to("mm")
K_col = kj.formulas.effective_length_factor(ends="pinned-pinned")
lambda_col = kj.formulas.slenderness_ratio(K=K_col, L=L_col, r=r_col)
lambda_t = kj.formulas.transition_slenderness(E=E_steel, S_y=S_y)
P_cr = kj.formulas.euler_buckling_load(E=E_steel, I=I_col, K=K_col, L=L_col).to("kN")
sigma_cr = (P_cr/A_col).to("MPa")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   A_{\mathrm{col}} &=  \frac{  \pi  \cdot  \left(  {d_{o}}^{2} - {d_{i}}^{2}  \right)  }{ 4 } \\
>     &= \frac{   3.1416   \cdot  \left(  {\left(60\ \mathrm{mm} \right)}^{2} - {\left(50\ \mathrm{mm} \right)}^{2}  \right)  }{ 4 } \\
>     &= 863.94\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> Second moment of area, for shape = hollow circle:
>
> $$
> \begin{aligned}
>   I_{\mathrm{col}} &=  \frac{  \pi  \cdot  \left(  {d_{o}}^{4} - {d_{i}}^{4}  \right)  }{ 64 } \\
>     &= \frac{   3.1416   \cdot  \left(  {\left(60\ \mathrm{mm} \right)}^{4} - {\left(50\ \mathrm{mm} \right)}^{4}  \right)  }{ 64 } \\
>     &= 3.2938\times 10^{5}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $I_{\mathrm{col}}$ is the second moment of area about the centroidal axis, $d_{o}$ is the outer diameter, and $d_{i}$ is the inner diameter. It measures how far the area lies from the axis, and with the modulus of elasticity it is a beam's stiffness in bending. Each is about the centroidal axis parallel to the width $b$, or any diameter of a round shape.
>
> Radius of gyration of a section:
>
> $$
> \begin{aligned}
>   r_{\mathrm{col}} &=  \sqrt{\frac{ I_{\mathrm{col}} }{ A_{\mathrm{col}} }} \\
>     &= \sqrt{\frac{ 3.2938\times 10^{5}\ \mathrm{mm}^{4} }{ 863.94\ \mathrm{mm}^{2} }} \\
>     &= 19.526\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $r_{\mathrm{col}}$ is the radius of gyration, $I_{\mathrm{col}}$ is the second moment of area about the axis, and $A_{\mathrm{col}}$ is the cross-sectional area. A column buckles about the axis with the least radius of gyration. A rectangle's is its side across the axis over the square root of 12, and a solid circle's is $d/4$.
>
> Effective length factor of a column (Timoshenko and Gere, 1961):
>
> $$
> \begin{aligned}
>   K_{\mathrm{col}} &=  1  = 1.0 
> \end{aligned}
> $$
>
> where $K_{\mathrm{col}}$ is the effective length factor and $K_{e} = 1$ for ends = pinned-pinned. The effective length is the distance between the points of the buckled shape where it changes the way it curves. Real built-in ends give a little, so design codes use somewhat larger values: 0.65 and 0.80 in place of 0.5 and 0.7, and 2.1 for 2.
>
> Slenderness ratio:
>
> $$
> \begin{aligned}
>   \lambda_{\mathrm{col}} &=  \frac{  K_{\mathrm{col}}  \cdot  L_{\mathrm{col}}  }{ r_{\mathrm{col}} } \\
>     &= \frac{  1.0  \cdot  3\ \mathrm{m}  }{ 19.526\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= 153.64
> \end{aligned}
> $$
>
> where $K_{\mathrm{col}}$ is the effective length factor of the column's ends, $L_{\mathrm{col}}$ is the length of the column, and $r_{\mathrm{col}}$ is the least radius of gyration of the section.
>
> Slenderness ratio between short and long columns (Johnson et al., 1893):
>
> $$
> \begin{aligned}
>   \lambda_{t} &=  \sqrt{\frac{   2  \cdot  {\pi}^{2}   \cdot  E_{\mathrm{steel}}  }{ S_{y} }} \\
>     &= \sqrt{\frac{   2  \cdot  { 3.1416 }^{2}   \cdot  200\ \mathrm{GPa}  }{ 250\ \mathrm{MPa} }} \cdot \left( \frac{ 31.62278\ \mathrm{MPa}^{0.5} }{ 1\ \mathrm{GPa}^{0.5} } \right) \\
>     &= 125.66
> \end{aligned}
> $$
>
> where $\lambda_{t}$ is the slenderness ratio at the transition, $E_{\mathrm{steel}}$ is the modulus of elasticity (Young's modulus), and $S_{y}$ is the yield strength. A column more slender than this follows Euler's formula, and a shorter one Johnson's. About 126 for a steel with a yield strength of 250 MPa.
>
> Euler buckling load (Euler, 1744; Timoshenko and Gere, 1961):
>
> $$
> \begin{aligned}
>   P_{\mathrm{cr}} &=  \frac{   {\pi}^{2}  \cdot  E_{\mathrm{steel}}   \cdot  I_{\mathrm{col}}  }{ {\left( K_{\mathrm{col}}  \cdot  L_{\mathrm{col}} \right)}^{2} } \\
>     &= \frac{   { 3.1416 }^{2}  \cdot  200\ \mathrm{GPa}   \cdot  3.2938\times 10^{5}\ \mathrm{mm}^{4}  }{ {\left( 1.0  \cdot  3\ \mathrm{m} \right)}^{2} } \cdot \left( \frac{ 1\ \mathrm{kN} \cdot \mathrm{m}^{2} }{ 10^{6}\ \mathrm{GPa} \cdot \mathrm{mm}^{4} } \right) \\
>     &= 72.24\ \mathrm{kN}
> \end{aligned}
> $$
>
> where $P_{\mathrm{cr}}$ is the critical load and $I_{\mathrm{col}}$ is the smallest second moment of area of the section. The column buckles about the axis with the smallest second moment of area. The load doesn't depend on the material's strength, only on its stiffness.
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{cr}} &=  \frac{ P_{\mathrm{cr}} }{ A_{\mathrm{col}} } \\
>     &= \frac{ 72.24\ \mathrm{kN} }{ 863.94\ \mathrm{mm}^{2} } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{kN}/\mathrm{mm}^{2} } \right) \\
>     &= 83.617\ \mathrm{MPa}
> \end{aligned}
> $$
<!-- kj:end -->

The slenderness ratio is 154, above the transition value of 126, so the column is long and Euler's formula applies. It buckles at 72 kN. The stress is then 84 MPa, a third of the yield strength: the same pipe as a short strut could carry 216 kN before yielding. A solid bar of the same area would have a radius of gyration of 8 mm in place of 20 mm, and would buckle at about a sixth of the load. Moving material away from the axis is what makes a tube a good column.

## Where to go from here

- A column worked from its section and its ends, with its place on the curve drawn: the [`kj.columns`](../../../../docs/columns.md) tool.
- The radius of gyration and the smallest second moment of area of a section: [Properties of sections](sections.md).
- The bending that the secant formula adds to the compression: [Bending and shear in beams](bending.md).
- Short members in compression, where $P/A$ is enough: [Axial loading](axial.md).
