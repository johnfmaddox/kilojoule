---
title: Stress concentration and fracture
summary: What holes, notches and cracks do to a part. A change of shape raises the stress locally by a factor. A crack is the extreme case, handled by the stress intensity factor and the material's fracture toughness, and under repeated load it grows at a rate that can be predicted.
builds_on: [stress-concentration, fracture-toughness, plane-stress-and-plane-strain, fatigue]
---

# Stress concentration and fracture

## Holes and notches

The formulas for bars, shafts and beams assume a section that doesn't change. Real parts have holes for bolts, shoulders for bearings, grooves and keyways. At each of these the force has to flow around the change of shape, and it crowds at the edge. The local stress is several times what the simple formula gives. This is [stress concentration](../../concepts/stress-concentration.md).

The stress concentration factor $K_t$ is the ratio of the peak stress to a nominal stress. It depends on the shape alone. A small round hole in a wide plate in tension gives 3, exactly, at the two points of the hole's edge that lie across the load.

![A plate with a round hole in tension, with the stress at the hole's edge three times the stress far from it](../figures/plate_with_hole.svg)

The effect is local: a hole's width away, the stress is back near its nominal value. Whether it matters depends on the material and the load. A ductile part under a steady load yields a little at the peak and carries on. A brittle part breaks there, and any part under a repeated load starts a crack there.

## From a notch to a crack

For an elliptical hole with its long axis across the load, the factor is $1 + 2a/b$, where $a$ is the half-length across the load and $b$ the half-width along it. Flatten the ellipse and the factor grows without limit. A crack is the end of that road: infinitely sharp, with a stress at its tip that an elastic calculation makes infinite.

![An elliptical hole in a plate in tension, with its semi-axes and the radius of its tip](../figures/elliptical_hole.svg)

So a peak stress can't be the measure for a crack. Something else is needed, and Griffith found it by asking about energy: a crack grows when the strain energy released by its growth is enough to create the new surfaces.

## Stress intensity and toughness

Near the tip of any crack that is pulled open, the stress field has one shape, and only its strength varies. That strength is the [stress intensity factor](../../concepts/fracture-toughness.md):

$$
K_I = Y \sigma \sqrt{\pi a}
$$

with the stress $\sigma$ on the part away from the crack, the crack length $a$, and a geometry factor $Y$ near 1. It combines load and crack size into one number.

The crack runs when $K_I$ reaches the material's fracture toughness $K_{Ic}$. That gives three kinds of answer: the stress a cracked part can carry, the crack a part can tolerate, and the toughness a material must have. Strong materials tend to have low toughness, so a high-strength part can be broken by a crack too small to see.

![A crack through a plate in tension: in the middle of a wide plate, at an edge, and in a plate of finite width](../figures/crack_geometries.svg)

## Thick or thin

The material at the very tip of a crack yields, in a small plastic zone, and that is what keeps the real stress finite. The theory holds while the zone is small beside the crack and the part.

The zone's size depends on thickness. In a thin sheet, in [plane stress](../../concepts/plane-stress-and-plane-strain.md), the zone is larger and the sheet resists the crack better. In a thick plate, in plane strain, the material around the tip holds it in, the zone is a third the size, and the toughness is at its lowest. That lowest value is the property $K_{Ic}$, and a test specimen has to be thick enough to reach it.

![The stress ahead of a crack tip, cut off by a plastic zone at the yield strength](../figures/crack_tip.svg)

## Cracks that grow

Under a load that repeats, a crack grows while $K_I$ is still far below the toughness. The growth in each cycle depends on the range of the stress intensity factor, $\Delta K$, and over a wide middle range it follows a power law, the Paris law. Since $\Delta K$ rises as the crack lengthens, the growth speeds up, and most of the life is spent while the crack is short.

![Growth of a fatigue crack for each cycle against the range of the stress intensity factor, on logarithmic axes](../figures/crack_growth.svg)

Integrating the law from the crack size an inspection can find to the critical size gives the number of cycles left. This is the basis of inspecting aircraft at set intervals: assume a crack just too small to detect, and inspect again before it could grow to failure.

## Choosing a formula

| The question | Formula |
|---|---|
| Peak stress from a nominal stress | [Stress concentration factor](../stress_concentration_factor.toml) |
| Stress around a round hole, at any point | [Stress around a round hole](../circular_hole_stress.toml) |
| Factor of a hole in a plate of finite width | [Hole in a plate of finite width](../finite_width_hole_factor.toml) |
| Factor of an elliptical hole | [Elliptical hole](../elliptical_hole_factor.toml) |
| How severely a crack is loaded | [Stress intensity factor](../stress_intensity_factor.toml), with a [geometry factor](../center_crack_geometry_factor.toml) |
| Stress at which a crack in a brittle solid runs | [Griffith's fracture stress](../griffith_fracture_stress.toml), [energy release rate](../energy_release_rate.toml) |
| Size of the yielded zone at the tip | [Plastic zone at a crack tip](../crack_tip_plastic_zone.toml) |
| Is the part thick enough for plane strain? | [Thickness for plane strain](../plane_strain_thickness.toml) |
| Crack growth in each cycle, and cycles to grow a crack | [Paris law](../paris_law.toml), [fatigue life of a growing crack](../paris_life.toml) |

Check what the nominal stress of a stress concentration factor is based on: the whole section or the section left at the hole. For a crack, $a$ is the whole length of an edge crack and half the length of a crack inside the part. The units of $K_I$ are a stress times the square root of a length, and mixing millimeters with meters there is an easy mistake, which kiloJoule's units prevent.

## Example: a crack at the edge of a plate

A wide plate of a high-strength aluminum alloy carries a tension of 150 MPa. An inspection finds a crack 5 mm long at its edge. The alloy has a fracture toughness of 30 MPa√m and a yield strength of 500 MPa, and the geometry factor of an edge crack is 1.12. Is the plate safe, and how long would the crack have to be to break it?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
sigma_plate = Quantity(150, "MPa")
a_crack = Quantity(5, "mm")
K_Ic = Quantity(30, "MPa*m**0.5")
S_y = Quantity(500, "MPa")
Y_edge = 1.12
```

Compare the stress intensity factor with the toughness. Setting the two equal and solving for the crack length gives the critical size.

```python
%%kilojoule
K_I = kj.formulas.stress_intensity_factor(Y=Y_edge, sigma=sigma_plate, a=a_crack).to("MPa*m**0.5")
n_crack = K_Ic/K_I
a_c = ((K_Ic/(Y_edge*sigma_plate))**2/pi).to("mm")
r_y = kj.formulas.crack_tip_plastic_zone(state="plane strain", K_I=K_I, S_y=S_y).to("mm")
```

<!-- kj:output -->
> [!example] Output
>
> Stress intensity factor (Irwin, 1957):
>
> $$
> \begin{aligned}
>   K_{I} &=    Y_{\mathrm{edge}}  \cdot  \sigma_{\mathrm{plate}}   \cdot  \sqrt{ \pi  \cdot  a_{\mathrm{crack}} } \\
>     &= 1.12   \cdot  150\ \mathrm{MPa}   \cdot  \sqrt{  3.1416   \cdot  5\ \mathrm{mm} } \cdot \left( \frac{ 1\ \mathrm{m}^{0.5} }{ 31.62278\ \mathrm{mm}^{0.5} } \right) \\
>     &= 21.056\ \mathrm{MPa} \cdot \mathrm{m}^{0.5}
> \end{aligned}
> $$
>
> where $Y_{\mathrm{edge}}$ is the geometry factor; $\sigma_{\mathrm{plate}}$ is the stress across the crack, far from it; and $a_{\mathrm{crack}}$ is the length of an edge crack, or half the length of a crack inside the part. The crack grows fast when it reaches the material's fracture toughness. The geometry factor is 1 for a through crack of length $2a$ in a wide plate, and 1.12 for an edge crack of depth $a$.
>
> $$
> \begin{aligned}
>   n_{\mathrm{crack}} &=  \frac{ K_{\mathrm{Ic}} }{ K_{I} } \\
>     &= \frac{ 30\ \mathrm{MPa} \cdot \mathrm{m}^{0.5} }{ 21.056\ \mathrm{MPa} \cdot \mathrm{m}^{0.5} } \\
>     &= 1.4248
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{c} &=  \frac{ {\left(\frac{ K_{\mathrm{Ic}} }{  Y_{\mathrm{edge}}  \cdot  \sigma_{\mathrm{plate}}  }\right)}^{2} }{ \pi } \\
>     &= \frac{ {\left(\frac{ 30\ \mathrm{MPa} \cdot \mathrm{m}^{0.5} }{   1.12   \cdot  150\ \mathrm{MPa}  }\right)}^{2} }{  3.1416  } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= 10.15\ \mathrm{mm}
> \end{aligned}
> $$
>
> Plastic zone at a crack tip (Irwin, 1960):
>
> $$
> \begin{aligned}
>   r_{y} &=   0.05305164769729845  \cdot  {\left(\frac{ K_{I} }{ S_{y} }\right)}^{2} \\
>     &= 0.05305164769729845  \cdot  {\left(\frac{ 21.056\ \mathrm{MPa} \cdot \mathrm{m}^{0.5} }{ 500\ \mathrm{MPa} }\right)}^{2} \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= 0.09408\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $r_{y}$ is the distance to the yield strength, $S_{y}$ is the yield strength, and $C = 0.0530516$ for state = plane strain. The constant is $1/(2\thinspace\pi)$ in plane stress and $1/(6\thinspace\pi)$ in plane strain, where the material around the tip holds it back. The zone extends about twice this distance, and linear elastic fracture mechanics holds while it is small against the crack and the part.
<!-- kj:end -->

The stress intensity factor is 21 MPa√m, against a toughness of 30, so the plate holds with a factor of safety of 1.4 on load. The crack would have to reach 10 mm to break it: the margin on crack length is 2, the square of the margin on load. The plate is at less than a third of its yield strength, and by a check on stress alone it would have looked safe with a crack of any length. The plastic zone is a tenth of a millimeter, tiny beside the crack, so the elastic analysis is sound.

## Where to go from here

- How a crack starts at a notch in the first place: [Fatigue](fatigue.md).
- Failure of a part with no crack, by yielding or by brittle fracture: [Failure criteria](failure.md).
- The energy that a growing crack releases: [Energy methods and impact](energy.md).
