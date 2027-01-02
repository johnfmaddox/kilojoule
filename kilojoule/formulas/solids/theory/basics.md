---
title: Stress, strain and material behavior
summary: The two quantities that the rest of solid mechanics is written in, and the law that joins them. Stress is force for each unit of area, strain is deformation for each unit of length, and a tension test shows how a material ties one to the other.
builds_on: [stress, strain, hookes-law, strength-and-factor-of-safety]
---

# Stress, strain and material behavior

## Stress: force over area

A thick rod holds more than a thin one of the same steel, so the force in a part doesn't say how hard the material is working. The force on each unit of area does. That is [stress](../../concepts/stress.md), in pascals, and in practice megapascals.

A force straight across a section gives a normal stress, $\sigma = P/A$: tension when it pulls, compression when it pushes. A force along a section gives a shear stress, $\tau = V/A$, which tries to slide one side past the other. A pin that joins two plates is loaded this way, and where the pin presses on the side of its hole the plate feels a bearing stress. All three are averages over an area, and they are the first check on any connection.

![A pin in single shear and in double shear, and the bearing stress where it presses on a plate](../figures/pin_shear.svg)

## Strain: deformation over length

A long rod stretches more than a short one under the same stress, so the stretch doesn't describe the material either. The stretch of each unit of length does. That is [strain](../../concepts/strain.md), $\epsilon = \delta/L$, a ratio with no units. Shear has its own strain, $\gamma$, the small angle by which a right angle in the material changes.

A rod that is pulled also gets thinner. The sideways strain is a fixed fraction of the lengthwise one, Poisson's ratio $\nu$, about 0.3 for metals.

![A bar in tension with the stress over a section and the stretch of its length](../figures/axial_bar.svg)

## The tension test

Pull a specimen in a testing machine and plot stress against strain. The curve is the material's signature.

It starts as a straight line. Here the material is elastic: it springs back when the load comes off, and stress is in proportion to strain. This is [Hooke's law](../../concepts/hookes-law.md), $\sigma = E\epsilon$, and the slope $E$ is the modulus of elasticity, about 200 GPa for steel and 70 GPa for aluminum. It measures stiffness.

The line ends at the [yield strength](../../concepts/strength-and-factor-of-safety.md), $S_y$. Beyond it the material deforms for good. The curve then rises more slowly to its highest point, the ultimate strength $S_{ut}$, and the specimen breaks soon after. A ductile material stretches a great deal between yield and fracture. A brittle one breaks with almost none.

![A stress-strain curve of a ductile metal with the elastic slope, the yield strength and the ultimate strength](../figures/stress_strain_curve.svg)

The stresses on the curve are counted on the specimen's first area. The true stress, on the area it has at that moment, is higher, and matters only for large strains such as those of metal forming.

## The elastic constants

Shear has its own Hooke's law, $\tau = G\gamma$, with the shear modulus $G$. For a material that is the same in every direction, $G$ follows from $E$ and $\nu$, so two constants describe it completely.

With stresses in more than one direction, each strain gets a part from every stress. A tension along $x$ stretches the material along $x$ and shrinks it along $y$ and $z$. The generalized Hooke's law adds these parts up. A change of temperature adds a strain of its own, the thermal strain $\alpha\thinspace\Delta T$, with no stress at all.

## Energy and safety

The work done in stretching an elastic material is stored in it. For each unit of volume it is the area under the stress-strain curve, the [strain energy](../../concepts/strain-energy.md) density.

A design keeps the stress below the strength by a margin, the factor of safety $n = S/\sigma$. For a ductile part $S$ is usually the yield strength, since a part that has yielded no longer has its shape.

## Choosing a formula

| The question | Formula |
|---|---|
| Stress in a bar pulled or pushed along its axis | [Normal stress](../normal_stress.toml) |
| Shear stress in a pin, a bolt or a glued joint | [Average shear stress](../direct_shear_stress.toml) |
| Stress where a pin presses on its hole | [Bearing stress](../bearing_stress.toml) |
| Strain from a change of length, or of an angle | [Normal strain](../normal_strain.toml), [shear strain](../shear_strain.toml) |
| Stress from strain, in one direction | [Hooke's law](../hookes_law.toml), [in shear](../hookes_law_shear.toml) |
| Strain with stresses in three directions | [Generalized Hooke's law](../generalized_hookes_law.toml), [volumetric strain](../volumetric_strain.toml) |
| Stresses at a surface from two measured strains | [Plane stress from measured strains](../plane_stress_from_strains.toml) |
| One elastic constant from two others | [Shear modulus](../shear_modulus.toml), [bulk modulus](../elastic_bulk_modulus.toml), [Poisson's ratio](../poisson_ratio.toml) |
| Strain from a change of temperature | [Thermal strain](../thermal_strain.toml) |
| Margin against failure | [Factor of safety](../factor_of_safety.toml) |
| Energy stored in each unit of volume | [Strain energy density](../strain_energy_density.toml), [modulus of resilience](../modulus_of_resilience.toml) |
| Large strains, past yield | [True stress](../true_stress.toml), [true strain](../true_strain.toml), [Ramberg-Osgood curve](../ramberg_osgood.toml) |

Use the area that the force actually acts on. A pin that passes through three plates is cut in two places, double shear, so each section carries half the force. Bearing stress uses the pin's diameter times the plate's thickness, not the curved surface of the hole. And every formula with $E$ in it holds only up to the yield strength.

## Example: a tie rod and its pin

A steel tie rod 20 mm in diameter and 2 m long carries a tension of 60 kN. At each end a pin of the same diameter passes through a fork, so the pin is in double shear. The steel has a modulus of elasticity of 200 GPa and a yield strength of 250 MPa. Find the stress in the rod, its factor of safety against yielding, how far it stretches, and the shear stress in the pin.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
P_rod = Quantity(60, "kN")
d_rod = Quantity(20, "mm")
L_rod = Quantity(2, "m")
d_pin = Quantity(20, "mm")
E_steel = Quantity(200, "GPa")
S_y = Quantity(250, "MPa")
```

The rod's section is a circle. The strain follows from Hooke's law, and the stretch is the strain times the length, which is what the formula for axial deformation gives in one step. Each of the pin's two sheared sections carries half of the force.

```python
%%kilojoule
A_rod = (pi*d_rod**2/4).to("mm^2")
sigma_rod = kj.formulas.normal_stress(P=P_rod, A=A_rod).to("MPa")
n_rod = kj.formulas.factor_of_safety(S=S_y, sigma=sigma_rod)
epsilon_rod = (sigma_rod/E_steel).to("mm/m")
delta_rod = kj.formulas.axial_deformation(P=P_rod, L=L_rod, A=A_rod, E=E_steel).to("mm")
A_pin = (pi*d_pin**2/4).to("mm^2")
V_pin = P_rod/2
tau_pin = kj.formulas.direct_shear_stress(V=V_pin, A=A_pin).to("MPa")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   A_{\mathrm{rod}} &=  \frac{  \pi  \cdot  {d_{\mathrm{rod}}}^{2}  }{ 4 } \\
>     &= \frac{   3.1416   \cdot  {\left(20\ \mathrm{mm} \right)}^{2}  }{ 4 } \\
>     &= 314.16\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> Normal stress:
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{rod}} &=  \frac{ P_{\mathrm{rod}} }{ A_{\mathrm{rod}} } \\
>     &= \frac{ 60\ \mathrm{kN} }{ 314.16\ \mathrm{mm}^{2} } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{kN}/\mathrm{mm}^{2} } \right) \\
>     &= 190.99\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{\mathrm{rod}}$ is the normal stress on the section; $P_{\mathrm{rod}}$ is the force normal to the section, positive in tension; and $A_{\mathrm{rod}}$ is the cross-sectional area. It is the stress everywhere on the section when the force acts through the section's centroid and the section is away from the ends, holes and changes of shape. Tension is positive.
>
> Factor of safety:
>
> $$
> \begin{aligned}
>   n_{\mathrm{rod}} &=  \frac{ S_{y} }{ \sigma_{\mathrm{rod}} } \\
>     &= \frac{ 250\ \mathrm{MPa} }{ 190.99\ \mathrm{MPa} } \\
>     &= 1.309
> \end{aligned}
> $$
>
> where $S_{y}$ is the strength of the material and $\sigma_{\mathrm{rod}}$ is the stress the part carries. The allowable stress is the strength over the factor chosen. The margin of safety is $n - 1$.
>
> $$
> \begin{aligned}
>   \epsilon_{\mathrm{rod}} &=  \frac{ \sigma_{\mathrm{rod}} }{ E_{\mathrm{steel}} } \\
>     &= \frac{ 190.99\ \mathrm{MPa} }{ 200\ \mathrm{GPa} } \cdot \left( \frac{ 1\ \mathrm{mm}/\mathrm{m} }{ 1\ \mathrm{MPa}/\mathrm{GPa} } \right) \\
>     &= 0.95493\ \frac{\mathrm{mm}}{\mathrm{m}}
> \end{aligned}
> $$
>
> Axial deformation:
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{rod}} &=  \frac{  P_{\mathrm{rod}}  \cdot  L_{\mathrm{rod}}  }{  A_{\mathrm{rod}}  \cdot  E_{\mathrm{steel}}  } \\
>     &= \frac{  60\ \mathrm{kN}  \cdot  2\ \mathrm{m}  }{  314.16\ \mathrm{mm}^{2}  \cdot  200\ \mathrm{GPa}  } \cdot \left( \frac{ 1000\ \mathrm{GPa} \cdot \mathrm{mm}^{3} }{ 1\ \mathrm{kN} \cdot \mathrm{m} } \right) \\
>     &= 1.9099\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $\delta_{\mathrm{rod}}$ is the change of length, positive when the member lengthens; $P_{\mathrm{rod}}$ is the axial force, positive in tension; $L_{\mathrm{rod}}$ is the length of the member; and $E_{\mathrm{steel}}$ is the modulus of elasticity (Young's modulus). For a member in parts, each with its own force, section or material, add the changes of the parts.
>
> $$
> \begin{aligned}
>   A_{\mathrm{pin}} &=  \frac{  \pi  \cdot  {d_{\mathrm{pin}}}^{2}  }{ 4 } \\
>     &= \frac{   3.1416   \cdot  {\left(20\ \mathrm{mm} \right)}^{2}  }{ 4 } \\
>     &= 314.16\ \mathrm{mm}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   V_{\mathrm{pin}} &=  \frac{ P_{\mathrm{rod}} }{ 2 } \\
>     &= \frac{ 60\ \mathrm{kN} }{ 2 } \\
>     &= 30.0\ \mathrm{kN}
> \end{aligned}
> $$
>
> Average shear stress:
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{pin}} &=  \frac{ V_{\mathrm{pin}} }{ A_{\mathrm{pin}} } \\
>     &= \frac{ 30.0\ \mathrm{kN} }{ 314.16\ \mathrm{mm}^{2} } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{kN}/\mathrm{mm}^{2} } \right) \\
>     &= 95.493\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\tau_{\mathrm{pin}}$ is the average shear stress on the section, $V_{\mathrm{pin}}$ is the force along the section, and $A_{\mathrm{pin}}$ is the area of the section sheared. A pin in double shear is cut at two sections, each carrying half the load, $V = F/2$. The stress is an average: it isn't uniform over the section.
<!-- kj:end -->

The rod is at 191 MPa, which leaves a factor of safety of only 1.3 against yielding. It stretches 1.9 mm, just under a thousandth of its length: strains in metals are small, and a part is usually near yield before its deformation is easy to see. The pin has the rod's diameter and two sheared sections, so its shear stress is half the rod's stress, 95 MPa. That isn't a margin of two, though. A ductile steel yields in shear at a little over half its tensile yield strength, about 144 MPa here, so the pin's factor of safety is about 1.5. A connection has to be checked in its own right.

## Where to go from here

- Bars with several segments, with a changing section, or held so that statics can't find the forces: [Axial loading](axial.md).
- Why a bar in pure tension has shear stress on a tilted plane, and how a ductile part yields: [Stress and strain at a point](transformation.md) and [Failure criteria](failure.md).
- The rise of stress at a hole or a shoulder, which $P/A$ leaves out: [Stress concentration and fracture](fracture.md).
