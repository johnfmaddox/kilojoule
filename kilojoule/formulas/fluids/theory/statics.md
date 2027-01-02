---
title: Fluid statics
summary: A fluid at rest, where pressure is the only force between its parts. How pressure grows with depth, what it does to walls, gates and floating bodies, and what surface tension adds at a small scale.
builds_on: [hydrostatic-pressure, buoyancy, surface-tension, ideal-gas]
---

# Fluid statics

## Pressure in a fluid at rest

A fluid at rest carries no shear, so its parts push on one another with pressure alone. Pressure acts at right angles to any surface, and at a point it is the same in every direction. Each layer of fluid holds up the weight of what lies above it, so the pressure rises with depth. This is [hydrostatic pressure](../../concepts/hydrostatic-pressure.md), and in a fluid of constant density $\rho$ it is

$$
p = p_0 + \rho g h
$$

at a depth $h$ below a surface where the pressure is $p_0$. The shape of the container doesn't enter. Two points at one level in a connected fluid at rest have the same pressure, which is how a manometer, a U-shaped tube of liquid, turns a difference in pressure into a difference in the height of its two columns.

![A tank of liquid with the pressure at a depth h, and a U-tube manometer](../figures/hydrostatics.svg)

## Forces on surfaces

The force of the fluid on a wall or a gate is the pressure added up over its area. On a flat surface of any shape and tilt, the sum comes to the pressure at the surface's centroid, the center of its area, times that area. The force doesn't act at the centroid, though. The pressure is greater on the deeper part of the surface, so the force acts lower down, at a point called the center of pressure. Knowing where it acts matters as much as knowing how large it is: it sets the moment on a gate's hinge.

![A tilted flat surface under a liquid, with the force on it below the centroid](../figures/submerged_surface.svg)

## Bodies in a fluid

On a body in a fluid, the pressure underneath is higher than the pressure on top. The difference is an upward force equal to the weight of the fluid the body displaces, whatever the body is made of. This is [buoyancy](../../concepts/buoyancy.md). A body that is lighter than the fluid it displaces floats, with just enough of it under the surface to displace its own weight. Whether it floats upright is a separate question. It depends on how broad the body is at the waterline and on how high its center of gravity is, through a length called the metacentric height.

## Small scales, moving tanks and the atmosphere

Three more cases belong here. At the scale of millimeters, [surface tension](../../concepts/surface-tension.md) competes with weight: it raises the pressure inside a drop and draws a liquid up a narrow tube. A liquid in a tank that accelerates or spins steadily moves as a rigid body, still without shear, so the same balance holds with the acceleration combined with gravity, and the liquid's surface tilts or dishes. And a gas can be compressed, so through the height of the atmosphere the density falls along with the pressure. The standard atmosphere combines the hydrostatic balance with the [ideal gas](../../concepts/ideal-gas.md) law and a standard profile of temperature.

## Choosing a formula

| The question | Formula |
|---|---|
| Pressure at a depth | [Hydrostatic pressure](../hydrostatic_pressure.toml) |
| Pressure difference from the reading of a U-tube | [U-tube manometer](../manometer_pressure_difference.toml) |
| Force on a flat wall, gate or window | [Hydrostatic force on a plane surface](../hydrostatic_force.toml) |
| Where that force acts | [Center of pressure](../center_of_pressure.toml) |
| Upward force on a body in a fluid, or how deep a body floats | [Buoyant force](../buoyant_force.toml) |
| Does a floating body right itself? | [Metacentric height](../metacentric_height.toml) |
| Pressure inside a drop or a bubble | [Pressure across a curved interface (Young–Laplace)](../young_laplace.toml) |
| Rise of a liquid in a narrow tube | [Capillary rise](../capillary_rise.toml) |
| Surface of a liquid in a tank that accelerates, or that spins | [Accelerating tank](../accelerating_free_surface.toml), [rotating tank](../rotating_free_surface.toml) |
| Pressure and temperature of the air at an altitude | [Standard atmosphere: pressure](../standard_atmosphere_pressure.toml), [temperature](../standard_atmosphere_temperature.toml) |

Decide first whether the pressures are absolute or gauge, which means measured from the atmosphere's, and keep to one. The force on a wall with air on its other side comes from gauge pressures, since the atmosphere pushes on both sides. Depths are measured straight down, but the center of pressure is measured along the surface. On a curved surface, find the horizontal and the vertical parts of the force separately, as the force formula's instructions say.

## Example: a gate in a reservoir wall

A vertical rectangular gate in the wall of a reservoir is 2 m wide and 1.5 m high, and its top edge is 3 m below the water's surface. The water is at 15 °C, and there is air on the gate's other side. How large is the force of the water on the gate, and where does it act?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
w_gate = Quantity(2.00, "m")
H_gate = Quantity(1.50, "m")
h_top = Quantity(3.00, "m")
T_w = Quantity(15, "degC")
p_atm = Quantity(1, "atm")
p_0 = Quantity(0, "kPa")
```

The atmosphere pushes on the water's surface and on the gate's dry side alike, so gauge pressures give the net force. The gate's centroid is at its middle. For a rectangle of width $w$ and height $H$, the second moment of area about the centroid is $w H^3/12$.

```python
%%kilojoule
rho_w = water.rho(T=T_w, p=p_atm)
A_gate = w_gate*H_gate
h_c = h_top + H_gate/2
p_c = kj.formulas.hydrostatic_pressure(p_0=p_0, rho=rho_w, h=h_c).to("kPa")
F_gate = kj.formulas.hydrostatic_force(rho=rho_w, h_c=h_c, A=A_gate).to("kN")
I_c = w_gate*H_gate**3/12
y_p = kj.formulas.center_of_pressure(y_c=h_c, I_c=I_c, A=A_gate)
Delta_y = (y_p - h_c).to("mm")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho_{w} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{w}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 15\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(999.10{\color{gray}{26}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{\mathrm{gate}} &=   w_{\mathrm{gate}}  \cdot  H_{\mathrm{gate}} \\
>     &=  2.00\ \mathrm{m}  \cdot  1.50\ \mathrm{m} \\
>     &= \left(3.0{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.014}}}\right)\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{c} &=  h_{\mathrm{top}} + \frac{ H_{\mathrm{gate}} }{ 2 } \\
>     &= 3.00\ \mathrm{m} + \frac{ 1.50\ \mathrm{m} }{ 2 } \\
>     &= \left(3.75{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0063}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydrostatic pressure:
>
> $$
> \begin{aligned}
>   p_{c} &=  p_{0} +   \rho_{w}  \cdot  g   \cdot  h_{c} \\
>     &= 0\ \mathrm{kPa} +   999.10{\color{gray}{26}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  3.75{\color{gray}{00}}\ \mathrm{m} \\
>     &= \left(36.7{\color{gray}{42}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.062}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $p_{c}$ is the pressure at the depth $h$; $p_{0}$ is the pressure at the free surface, or at the reference level; $\rho_{w}$ is the density of the fluid; $h_{c}$ is the depth below the free surface or reference level; and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). Pressure rises by $\rho\thinspace g$ for each unit of depth, whatever the shape of the container, and is the same at all points at one level in a connected fluid at rest. A manometer or a stack of layers is this applied leg by leg.
>
> Hydrostatic force on a plane surface:
>
> $$
> \begin{aligned}
>   F_{\mathrm{gate}} &=   \left( p_{0} +   \rho_{w}  \cdot  g   \cdot  h_{c}  \right)  \cdot  A_{\mathrm{gate}} \\
>     &=  \left( 0\ \mathrm{Pa} +   999.10{\color{gray}{26}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  3.75{\color{gray}{00}}\ \mathrm{m}  \right)  \cdot  3.0{\color{gray}{00}}\ \mathrm{m}^{2} \\
>     &= \left(110{\color{gray}{.23}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.61}}}\right)\ \mathrm{kN}
> \end{aligned}
> $$
>
> where $F_{\mathrm{gate}}$ is the force on the surface, normal to it; $h_{c}$ is the depth of the surface's centroid below the free surface; $A_{\mathrm{gate}}$ is the area of the surface; $p_0 = 0\ \mathrm{Pa}$ (its default); and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). It acts below the centroid, at the center of pressure, because the pressure grows with depth.
>
> $$
> \begin{aligned}
>   I_{c} &=  \frac{  w_{\mathrm{gate}}  \cdot  {H_{\mathrm{gate}}}^{3}  }{ 12 } \\
>     &= \frac{  2.00\ \mathrm{m}  \cdot  {\left(1.50\ \mathrm{m} \right)}^{3}  }{ 12 } \\
>     &= \left(0.56{\color{gray}{25}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0066}}}\right)\ \mathrm{m}^{4}
> \end{aligned}
> $$
>
> Center of pressure on a plane surface:
>
> $$
> \begin{aligned}
>   y_{p} &=  h_{c} + \frac{ I_{c} }{  h_{c}  \cdot  A_{\mathrm{gate}}  } \\
>     &= 3.75{\color{gray}{00}}\ \mathrm{m} + \frac{ 0.56{\color{gray}{25}}\ \mathrm{m}^{4} }{  3.75{\color{gray}{00}}\ \mathrm{m}  \cdot  3.0{\color{gray}{00}}\ \mathrm{m}^{2}  } \\
>     &= \left(3.80{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0064}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $y_{p}$ is the distance of the center of pressure from the free surface, along the surface's plane; $h_{c}$ is the distance of the centroid from the free surface, along the surface's plane; and $I_{c}$ is the second moment of the surface's area about the horizontal axis through its centroid. Always below the centroid, by less the deeper the surface. For a vertical rectangle with its top at the surface it's two thirds of the way down.
>
> $$
> \begin{aligned}
>   \Delta{}y &=   y_{p} - h_{c} \\
>     &=  3.80{\color{gray}{00}}\ \mathrm{m} \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) - 3.75{\color{gray}{00}}\ \mathrm{m} \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(50{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.35}}}\right)\ \mathrm{mm}
> \end{aligned}
> $$
<!-- kj:end -->

The water pushes on the gate with 110 kN, the weight of about 11 tonnes: the 36.7 kPa at the gate's middle, over its 3 m². The force acts 3.80 m below the surface, 50 mm below the gate's middle, because the pressure is greater on the lower half of the gate. The nearer a gate is to the surface, the larger that offset: with its top edge at the surface it would be 250 mm, a sixth of the gate's height.

## Where to go from here

- The same pressure balance along a moving fluid, where speed enters: [Basic relations and dimensionless groups](basics.md).
- A free surface in a flow, where depth and speed trade off: [Open-channel flow](open-channel.md).
- Buoyancy in a fluid that is heated from a surface, which drives a flow: [Free and mixed convection](../../heat_transfer/theory/free-convection.md) in heat transfer.
