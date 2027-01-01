---
title: Torsion
summary: Shafts that are twisted by a torque. The shear stress in a round shaft and the angle it twists through, the power a turning shaft carries, and what changes when the section isn't round.
builds_on: [stress, strain, hookes-law, second-moment-of-area]
---

# Torsion

## How a round shaft twists

Hold one end of a round shaft and turn the other. Each cross-section turns as a rigid disk, a little more than the one before it. Sections stay flat and round, and a line along the surface becomes a gentle spiral.

A small square on the surface is sheared into a rhombus, so the material is in shear. The [shear strain](../../concepts/strain.md) is zero at the axis, where nothing moves relative to its neighbor, and grows in proportion to the distance from it. By [Hooke's law](../../concepts/hookes-law.md) the shear stress does the same.

![A round shaft twisted by a torque, with the shear stress growing from zero at the axis to its largest at the surface](../figures/shaft_torsion.svg)

## The torsion formula

The shear stresses over the section, each times its distance from the axis, must add up to the torque $T$. That gives the stress at a radius $r$:

$$
\tau = \frac{T r}{J}
$$

$J$ is the polar [second moment of area](../../concepts/second-moment-of-area.md) of the section, $\pi d^4/32$ for a solid shaft. The stress is largest at the surface, $16T/(\pi d^3)$. It falls with the cube of the diameter, so a shaft 26 % larger in diameter has half the stress.

The material near the axis is lightly stressed and far from the axis, so it adds little. A hollow shaft puts its material where it works, and carries a given torque with much less weight.

## Angle of twist

The sections along the shaft turn through a total angle

$$
\phi = \frac{T L}{G J}
$$

the same form as $PL/(AE)$ for a bar, with the shear modulus $G$ and $J$ in the places of $E$ and $A$. The product $GJ$ is the shaft's stiffness in torsion. Shafts are often sized for stiffness, not strength: too much twist spoils the timing of a machine or lets it vibrate. A shaft made of several segments twists by the sum of its segments' angles.

## Power

A shaft that turns at an angular speed $\omega$ under a torque $T$ carries the power $P = T\omega$. For a given power, a faster shaft has less torque and can be thinner, which is why a gearbox goes between a fast motor and a slow, heavily loaded machine.

## Sections that aren't round

Only round sections stay flat when twisted. Any other section warps out of its plane, and the torsion formula doesn't hold. In a rectangular bar the shear stress is largest at the middle of the long sides and zero at the corners.

Thin-walled sections come in two kinds, and the difference is large. In a closed tube of any shape the shear stress runs around the wall, and the tube is stiff and strong in torsion. Slit the tube lengthwise and it becomes an open section, like an angle or a channel, which resists torsion only by shear across its small thickness. Its stiffness drops by hundreds of times.

![A closed thin-walled tube in torsion, with the shear flow around the wall and the area its median line encloses](../figures/thin_walled_tube.svg)

## Choosing a formula

| The question | Formula |
|---|---|
| Shear stress at any radius of a round shaft | [Torsion formula](../torsion_shear_stress.toml) |
| Largest shear stress in a solid or a hollow round shaft | [Solid shaft](../solid_shaft_shear_stress.toml), [hollow shaft](../hollow_shaft_shear_stress.toml) |
| $J$ of a round section | [Polar second moment of area](../polar_second_moment.toml) |
| Angle a shaft twists through | [Angle of twist](../angle_of_twist.toml) |
| Torque for each unit of twist | [Torsional stiffness](../torsional_stiffness.toml) |
| Power from torque and speed | [Power carried by a shaft](../shaft_power_torque.toml) |
| Closed thin-walled tube of any shape | [Shear stress](../thin_walled_tube_shear_stress.toml), [twist](../thin_walled_tube_twist.toml) |
| Solid rectangular bar | [Largest shear stress](../rectangular_bar_torsion_stress.toml), [torsion constant](../rectangular_bar_torsion_constant.toml) |
| Thin open section, such as a strip, an angle or a channel | [Thin open section](../thin_open_section_shear_stress.toml) |

The torque in these formulas is the internal torque at the section, from a free-body diagram of the shaft cut there. Angles come out in radians. Speeds in revolutions per minute have to become radians per second before $P = T\omega$ is used, which kiloJoule's units do. And a shaft that carries pulleys or gears is bent as well as twisted: see [Failure criteria](failure.md) for the two together.

## Example: a drive shaft

A solid steel shaft 40 mm in diameter and 1.5 m long carries 75 kW at 1200 revolutions per minute. The shear modulus of steel is 80 GPa. Find the torque, the largest shear stress, and the angle the shaft twists through.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
P_shaft = Quantity(75, "kW")
omega = Quantity(1200, "rpm")
d_shaft = Quantity(40, "mm")
L_shaft = Quantity(1500, "mm")
G_steel = Quantity(80, "GPa")
```

The torque is the power divided by the angular speed. The stress and the twist follow from it.

```python
%%kilojoule
T_shaft = (P_shaft/omega).to("N*m")
tau_max = kj.formulas.solid_shaft_shear_stress(T=T_shaft, d=d_shaft).to("MPa")
J_shaft = kj.formulas.polar_second_moment(shape="circle", d=d_shaft).to("mm^4")
phi = kj.formulas.angle_of_twist(T=T_shaft, L=L_shaft, G=G_steel, J=J_shaft).to("deg")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{\mathrm{shaft}} &=  \frac{ P_{\mathrm{shaft}} }{ \omega } \\
>     &= \frac{ 75\ \mathrm{kW} }{ 1200\ \mathrm{rpm} } \cdot \left( \frac{ 9549.297\ \mathrm{m} \cdot \mathrm{N} \cdot \mathrm{rpm} }{ 1\ \mathrm{kW} } \right) \\
>     &= 596.83\ \mathrm{m} \cdot \mathrm{N}
> \end{aligned}
> $$
>
> Largest shear stress in a solid round shaft:
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{max}} &=  \frac{  16  \cdot  T_{\mathrm{shaft}}  }{  \pi  \cdot  {d_{\mathrm{shaft}}}^{3}  } \\
>     &= \frac{  16  \cdot  596.83\ \mathrm{m} \cdot \mathrm{N}  }{   3.1416   \cdot  {\left(40\ \mathrm{mm} \right)}^{3}  } \cdot \left( \frac{ 1000\ \mathrm{MPa} }{ 1\ \mathrm{m} \cdot \mathrm{N}/\mathrm{mm}^{3} } \right) \\
>     &= 47.494\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\tau_{\mathrm{max}}$ is the largest shear stress, $T_{\mathrm{shaft}}$ is the torque on the section, and $d_{\mathrm{shaft}}$ is the diameter of the shaft.
>
> Polar second moment of area, for shape = circle:
>
> $$
> \begin{aligned}
>   J_{\mathrm{shaft}} &=  \frac{  \pi  \cdot  {d_{\mathrm{shaft}}}^{4}  }{ 32 } \\
>     &= \frac{   3.1416   \cdot  {\left(40\ \mathrm{mm} \right)}^{4}  }{ 32 } \\
>     &= 2.5133\times 10^{5}\ \mathrm{mm}^{4}
> \end{aligned}
> $$
>
> where $J_{\mathrm{shaft}}$ is the polar second moment of area of the section and $d_{\mathrm{shaft}}$ is the diameter. It is the sum of the second moments of area about two diameters at right angles. For a section that isn't round, the angle of twist needs the torsion constant instead, which is smaller.
>
> Angle of twist (Timoshenko, 1955):
>
> $$
> \begin{aligned}
>   \phi &=  \frac{  T_{\mathrm{shaft}}  \cdot  L_{\mathrm{shaft}}  }{  G_{\mathrm{steel}}  \cdot  J_{\mathrm{shaft}}  } \\
>     &= \frac{  596.83\ \mathrm{m} \cdot \mathrm{N}  \cdot  1500\ \mathrm{mm}  }{  80\ \mathrm{GPa}  \cdot  2.5133\times 10^{5}\ \mathrm{mm}^{4}  } \cdot \left( \frac{ 57.29578\ \mathrm{deg} \cdot \mathrm{GPa} \cdot \mathrm{mm}^{3} }{ 1\ \mathrm{m} \cdot \mathrm{N} } \right) \\
>     &= 2.5511\ \mathrm{deg}
> \end{aligned}
> $$
>
> where $L_{\mathrm{shaft}}$ is the length of the member and $G_{\mathrm{steel}}$ is the shear modulus (modulus of rigidity). For a shaft in parts, each with its own torque, section or material, add the angles of the parts.
<!-- kj:end -->

The shaft carries 597 N·m. The largest shear stress is 47 MPa, low for steel, and the shaft twists 2.6 degrees over its length. Whether that is acceptable depends on the machine. Where two ends of a shaft must stay in step, the limit on twist is far tighter than the limit on stress, and then stiffness, not strength, sets the diameter. Since the twist goes as one over the fourth power of the diameter, a shaft of 50 mm would twist less than half as much.

## Where to go from here

- The matching formulas for a member loaded across its axis: [Bending and shear in beams](bending.md).
- A shaft under bending and torsion together, and its diameter for a factor of safety: [Failure criteria](failure.md).
- A coil spring, which is a long wire in torsion: [Contact, springs and plates](contact-springs-plates.md).
- A shaft under a torque that varies, where a keyway or a shoulder starts a crack: [Fatigue](fatigue.md).
