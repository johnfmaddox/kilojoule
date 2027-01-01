---
title: Axial loading
summary: Bars that are pulled or pushed along their length. How far they stretch, what a change of temperature does to them, and how a load is shared when there are more bars or supports than statics can sort out.
builds_on: [stress, strain, hookes-law, statically-indeterminate, thermal-expansion]
---

# Axial loading

## A bar is a spring

A straight bar with a force $P$ along its axis has the [stress](../../concepts/stress.md) $P/A$ over its section. By [Hooke's law](../../concepts/hookes-law.md) the strain is $P/(AE)$, the same all along the bar, so a bar of length $L$ changes its length by

$$
\delta = \frac{PL}{AE}
$$

The stretch is in proportion to the force, as for a spring, and the bar's stiffness is $AE/L$. A long, thin bar of a soft material is the most flexible.

Where the force, the section or the material changes along the bar, split it into segments, find the force in each by cutting it there, and add the segments' stretches. Where they change smoothly, as in a tapered bar or a bar that hangs under its own weight, the sum becomes an integral, and the formulas below give its result.

![A tapered round bar under an axial force, and a bar that hangs under its own weight](../figures/bar_cases.svg)

## Stress on other planes

$P/A$ is the stress on a section cut square across the bar. Cut at an angle and the same force gives both a normal and a shear stress on the cut. The shear stress is largest on planes at 45 degrees, where it is half of $P/A$. A ductile bar in tension yields by sliding on those planes, which is why its fracture surface is partly at an angle to the axis.

![The normal and the shear stress on a plane cut at an angle through a bar in tension](../figures/inclined_plane.svg)

## Bars that statics can't solve

Two bars side by side under one load, or one bar held between two walls with a force partway along it, have more unknown forces than equilibrium has equations. They are [statically indeterminate](../../concepts/statically-indeterminate.md). The extra equation says that the parts must still fit after they deform: bars joined to the same rigid plate stretch equally, and a bar between fixed walls keeps its total length.

The result has a simple form. Bars side by side share the load in proportion to their stiffnesses, so the stiffer one carries more. A bar between two walls passes more of the force to the nearer wall.

![Two members side by side that share a load, and a bar held at both ends with a force along it](../figures/indeterminate_bars.svg)

## Temperature

A bar that warms by $\Delta T$ and is free to grow lengthens by $\alpha\thinspace\Delta T\thinspace L$, with no stress. This is [thermal expansion](../../concepts/thermal-expansion.md). Hold it between rigid walls and it can't grow. The walls push back with the force that would shorten it by the same amount, and the stress is $E\alpha\thinspace\Delta T$ in compression, whatever the bar's length or section. For steel that is about 2.4 MPa for each kelvin, so 40 K is enough for nearly 100 MPa.

![A bar that warms: free at one end it lengthens, and held between walls it is compressed](../figures/thermal_bar.svg)

Real supports give a little, so the real stress is less. Two materials joined together restrain each other the same way when the temperature changes, even with no outside support.

## Choosing a formula

| The question | Formula |
|---|---|
| Change of length of a uniform bar | [Axial deformation](../axial_deformation.toml) |
| Force for each unit of stretch | [Axial stiffness](../axial_stiffness.toml) |
| Stretch of a bar whose diameter tapers | [Tapered round bar](../tapered_bar_deformation.toml) |
| Stretch of a bar or cable under its own weight | [Bar under its own weight](../hanging_bar_deformation.toml) |
| Stresses on a plane at an angle to the section | [Normal stress](../inclined_plane_normal_stress.toml) and [shear stress on an inclined plane](../inclined_plane_shear_stress.toml) |
| Share of a load taken by each of two members side by side | [Load shared by two members](../parallel_members_load.toml) |
| Reactions of a bar held at both ends | [Bar held at both ends](../fixed_bar_reaction.toml) |
| Growth of a free bar that warms | [Thermal deformation](../thermal_deformation.toml) |
| Stress in a bar that warms but can't grow | [Thermal stress](../thermal_stress.toml) |

The force in $PL/(AE)$ is the internal force in that segment, found from a free-body diagram, not the load applied at some joint. Count stretch and tension as positive and the signs look after themselves. These formulas are for straight bars loaded along the axis through the centroid of the section: a load off that axis bends the bar too, and a slender bar in compression may [buckle](../../concepts/buckling.md) first.

## Example: a steel post inside an aluminum tube

A steel post stands inside an aluminum tube of the same length, 300 mm, and a rigid cap rests on both. The post has a section of 1000 mm² and the tube 2000 mm². A force of 200 kN presses on the cap. Steel has a modulus of elasticity of 200 GPa and aluminum 70 GPa. How is the force shared, and how much does the pair shorten?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
P_cap = Quantity(200, "kN")
L_post = Quantity(300, "mm")
A_s = Quantity(1000, "mm^2")
E_s = Quantity(200, "GPa")
A_a = Quantity(2000, "mm^2")
E_a = Quantity(70, "GPa")
```

Equilibrium says only that the two forces add up to 200 kN. The cap is rigid, so both parts shorten by the same amount, and that gives the share of each.

```python
%%kilojoule
P_s = kj.formulas.parallel_members_load(P=P_cap, A_1=A_s, E_1=E_s, A_2=A_a, E_2=E_a).to("kN")
P_a = P_cap - P_s
sigma_s = kj.formulas.normal_stress(P=P_s, A=A_s).to("MPa")
sigma_a = kj.formulas.normal_stress(P=P_a, A=A_a).to("MPa")
delta_s = kj.formulas.axial_deformation(P=P_s, L=L_post, A=A_s, E=E_s).to("mm")
delta_a = kj.formulas.axial_deformation(P=P_a, L=L_post, A=A_a, E=E_a).to("mm")
```

<!-- kj:output -->
> [!example] Output
>
> Load shared by two members side by side:
>
> $$
> \begin{aligned}
>   P_{s} &=  \frac{   P_{\mathrm{cap}}  \cdot  A_{s}   \cdot  E_{s}  }{  A_{s}  \cdot  E_{s}  +  A_{a}  \cdot  E_{a}  } \\
>     &= \frac{   200\ \mathrm{kN}  \cdot  1000\ \mathrm{mm}^{2}   \cdot  200\ \mathrm{GPa}  }{  1000\ \mathrm{mm}^{2}  \cdot  200\ \mathrm{GPa}  +  2000\ \mathrm{mm}^{2}  \cdot  70\ \mathrm{GPa}  } \\
>     &= 117.65\ \mathrm{kN}
> \end{aligned}
> $$
>
> where $P_{s}$ is the force in member 1, $P_{\mathrm{cap}}$ is the whole force, $A_{s}$ is the area of member 1, $E_{s}$ is the modulus of elasticity of member 1, $A_{a}$ is the area of member 2, and $E_{a}$ is the modulus of elasticity of member 2. Each member takes the load in proportion to its stiffness, A $E/L$, and the lengths are the same. Statics alone can't split the load: the equal change of length is the extra condition.
>
> $$
> \begin{aligned}
>   P_{a} &=   P_{\mathrm{cap}} - P_{s} \\
>     &=  200\ \mathrm{kN} - 117.65\ \mathrm{kN} \\
>     &= 82.353\ \mathrm{kN}
> \end{aligned}
> $$
>
> Normal stress:
>
> $$
> \begin{aligned}
>   \sigma_{s} &=  \frac{ P_{s} }{ A_{s} } \\
>     &= \frac{ 117.65\ \mathrm{kN} }{ 1000\ \mathrm{mm}^{2} } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{kN}/\mathrm{mm}^{2} } \right) \\
>     &= 117.65\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{s}$ is the normal stress on the section; $P_{s}$ is the force normal to the section, positive in tension; and $A_{s}$ is the cross-sectional area. It is the stress everywhere on the section when the force acts through the section's centroid and the section is away from the ends, holes and changes of shape. Tension is positive.
>
> Normal stress:
>
> $$
> \begin{aligned}
>   \sigma_{a} &=  \frac{ P_{a} }{ A_{a} } \\
>     &= \frac{ 82.353\ \mathrm{kN} }{ 2000\ \mathrm{mm}^{2} } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{kN}/\mathrm{mm}^{2} } \right) \\
>     &= 41.176\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{a}$ is the normal stress on the section; $P_{a}$ is the force normal to the section, positive in tension; and $A_{a}$ is the cross-sectional area. It is the stress everywhere on the section when the force acts through the section's centroid and the section is away from the ends, holes and changes of shape. Tension is positive.
>
> Axial deformation:
>
> $$
> \begin{aligned}
>   \delta_{s} &=  \frac{  P_{s}  \cdot  L_{\mathrm{post}}  }{  A_{s}  \cdot  E_{s}  } \\
>     &= \frac{  117.65\ \mathrm{kN}  \cdot  300\ \mathrm{mm}  }{  1000\ \mathrm{mm}^{2}  \cdot  200\ \mathrm{GPa}  } \cdot \left( \frac{ 1\ \mathrm{GPa} \cdot \mathrm{mm}^{2} }{ 1\ \mathrm{kN} } \right) \\
>     &= 0.17647\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $\delta_{s}$ is the change of length, positive when the member lengthens; $P_{s}$ is the axial force, positive in tension; $L_{\mathrm{post}}$ is the length of the member; and $E_{s}$ is the modulus of elasticity (Young's modulus). For a member in parts, each with its own force, section or material, add the changes of the parts.
>
> Axial deformation:
>
> $$
> \begin{aligned}
>   \delta_{a} &=  \frac{  P_{a}  \cdot  L_{\mathrm{post}}  }{  A_{a}  \cdot  E_{a}  } \\
>     &= \frac{  82.353\ \mathrm{kN}  \cdot  300\ \mathrm{mm}  }{  2000\ \mathrm{mm}^{2}  \cdot  70\ \mathrm{GPa}  } \cdot \left( \frac{ 1\ \mathrm{GPa} \cdot \mathrm{mm}^{2} }{ 1\ \mathrm{kN} } \right) \\
>     &= 0.17647\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $\delta_{a}$ is the change of length, positive when the member lengthens; $P_{a}$ is the axial force, positive in tension; and $E_{a}$ is the modulus of elasticity (Young's modulus). For a member in parts, each with its own force, section or material, add the changes of the parts.
<!-- kj:end -->

The steel post has half the area of the tube and still takes 118 kN of the 200 kN, because its stiffness $AE$ is the larger. Its stress, 118 MPa, is nearly three times the aluminum's 41 MPa: with equal strains, the stresses are in the ratio of the moduli, 200 to 70. Both shorten by 0.18 mm, as they must, and finding the same value twice is the check on the solution.

## Where to go from here

- The same three steps, equilibrium, fit and Hooke's law, for a beam with too many supports: [Deflection of beams](deflection.md).
- A bar in compression that is long for its thickness: [Columns and buckling](columns.md).
- Stretch found from the energy stored, and the effect of a load that arrives suddenly: [Energy methods and impact](energy.md).
