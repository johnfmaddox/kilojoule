---
title: Open channels
status: draft
updated: 2026-12-31
---

# Open channels

`kj.channels` has the tools for a liquid that flows with a free surface: the normal and critical depths of a channel, the flow at any depth, a hydraulic jump, and the water surface where the depth changes gradually along the channel.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
kj.setup('fluids')
-->

```python
canal = kj.channels.Channel(kj.channels.Trapezoid(b=Quantity(6, 'm'), z=2), Q=Quantity(11, 'm^3/s'), n=0.025,
                            slope=0.0016)
backwater = canal.profile(Quantity(1.6, 'm'))
backwater.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/channels-1.png)
<!-- kj:end -->

A dam holds the water 1.6 m deep in this canal, and the plot is the surface upstream of it. The results are read from the channel and from the profile. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
y_n = canal.normal_depth
y_c = canal.critical_depth
L = backwater.length
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   y_{n} &=  \underset{ canal }{ \verb!normal_depth! }  = 1.0157\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{c} &=  \underset{ canal }{ \verb!critical_depth! }  = 0.64864\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   L &=  \underset{ backwater }{ length }  = \left(-8{\color{gray}{22}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 41}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

Every relation these tools use is a formula of [the formula library](formulas.md), with its figure and its source, and each result's `formulas` lists the ones it used. `print(canal.table())` gives a channel's depths as text.

## A section

![A trapezoidal channel, with its bed width, side slope and surface width, and a pipe flowing partly full, with the angle its surface subtends](../kilojoule/formulas/fluids/figures/channel_sections.svg)

A channel's cross-section is one of four shapes:

| Section | What it is |
| --- | --- |
| `kj.channels.Rectangle(b)` | a flat bed of width `b` between vertical walls |
| `kj.channels.Trapezoid(b, z)` | a flat bed with sloping sides, which go out `z` for a unit they rise |
| `kj.channels.Triangle(z)` | two sloping sides that meet at the bottom |
| `kj.channels.Circle(D)` | a round pipe that flows partly full |

Each has `area(y)`, `wetted_perimeter(y)`, `top_width(y)`, `hydraulic_radius(y)` and `hydraulic_depth(y)` at a depth. `plot_section` draws a channel's section with the water in it, at its normal depth unless a depth is given:

```python
canal.plot_section();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/channels-3.png)
<!-- kj:end -->

## Normal and critical depths

A `Channel` is a section, a flow rate, Manning's roughness coefficient `n` (with lengths in meters) and the bed's slope, its drop for a unit of length.

| Result | What it is |
| --- | --- |
| `normal_depth` | the depth of uniform flow, where the bed's slope supplies just the head that friction uses |
| `critical_depth` | the depth at which the Froude number is 1 |
| `critical_slope` | the slope at which the two would be the same |
| `minimum_specific_energy` | the specific energy at the critical depth |
| `kind` | `'mild'` (the normal depth is the higher), `'steep'`, `'critical'`, `'horizontal'` or `'adverse'` |

A line that ends in the channel shows how the two depths are found. Neither has a closed form in a section that isn't a rectangle, and the steps say so and check each depth with the library's formulas:

```python
%%kilojoule
canal
```

<!-- kj:output -->
> [!example] Output
>
> **Uniform flow.** Where the depth stays the same along a channel, the bed's slope supplies just the head that friction uses, and Manning's equation gives the velocity from the depth:
>
> $$
> \begin{aligned}
>   V &=   \frac{ k_{n} }{ n }  \cdot  {R_h}^{\frac{ 2 }{ 3 }}   \cdot  \sqrt{S_0} 
> \end{aligned}
> $$
>
> Manning's equation, from Chow (1959). In uniform flow the bed's slope supplies just the head that friction uses, and the depth, the normal depth, stays the same along the channel. $n$ is about 0.010 for glass or plastic, 0.012 for finished concrete, 0.014 for unfinished concrete, 0.013 for cast iron, 0.022 for corrugated metal and clean earth, 0.030 for clean natural streams and 0.05 or more for weedy ones. Uncertainty: none published was found.
>
> The area and the hydraulic radius both change with the depth, so the depth that carries a flow rate, the normal depth, has no closed form. It was found by Brent's method, which closes in on the depth where the flow rate by Manning's equation is the one given:
>
> | Result | |
> | --- | --- |
> | normal depth | 1.0157 m |
>
> At that depth the flow rate comes back:
>
> $$
> \begin{aligned}
>   A_{n} &=   \left( b +  z  \cdot  y_{n}  \right)  \cdot  y_{n} \\
>     &=  \left( 6\ \mathrm{m} +  2.0  \cdot  1.0157\ \mathrm{m}  \right)  \cdot  1.0157\ \mathrm{m} \\
>     &= 8.1571\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> Flow area of a channel section. section = trapezoid: $A = \left( b +  z  \cdot  y  \right)  \cdot  y$. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$.
>
> $$
> \begin{aligned}
>   P_{n} &=  b +   2  \cdot  y_{n}   \cdot  \sqrt{1 + {z}^{2}} \\
>     &= 6\ \mathrm{m} +   2  \cdot  1.0157\ \mathrm{m}   \cdot  \sqrt{1 + {2.0}^{2}} \\
>     &= 10.542\ \mathrm{m}
> \end{aligned}
> $$
>
> Wetted perimeter of a channel section. section = trapezoid: $P = b +   2  \cdot  y   \cdot  \sqrt{1 + {z}^{2}}$. The free surface isn't counted: it doesn't resist the flow. A rectangle is a trapezoid with $z = 0$, and a triangle one with $b = 0$.
>
> $$
> \begin{aligned}
>   R_{n} &=  \frac{ A_{n} }{ P_{n} } \\
>     &= \frac{ 8.1571\ \mathrm{m}^{2} }{ 10.542\ \mathrm{m} } \\
>     &= 0.77376\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic radius. A quarter of the hydraulic diameter. The free surface is not part of the wetted perimeter. For a wide channel it is nearly the depth; for a rectangular one of width $b$ and depth $y$, $b\thinspace y/(b + 2\thinspace y)$.
>
> $$
> \begin{aligned}
>   V_{n} &=    \frac{ k_{n} }{ n }  \cdot  {R_{n}}^{\frac{ 2 }{ 3 }}   \cdot  \sqrt{S_{0}} \\
>     &=   \frac{ 1.0\ \frac{\mathrm{m}^{0.333333}}{\mathrm{s}} }{ 0.025 }  \cdot  {\left(0.77376\ \mathrm{m} \right)}^{\frac{ 2 }{ 3 }}   \cdot  \sqrt{0.0016} \\
>     &= 1.3485\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Manning's equation, from Chow (1959). In uniform flow the bed's slope supplies just the head that friction uses, and the depth, the normal depth, stays the same along the channel. $n$ is about 0.010 for glass or plastic, 0.012 for finished concrete, 0.014 for unfinished concrete, 0.013 for cast iron, 0.022 for corrugated metal and clean earth, 0.030 for clean natural streams and 0.05 or more for weedy ones. Uncertainty: none published was found.
>
> $$
> \begin{aligned}
>   \dot{V}_{n} &=   V_{n}  \cdot  A_{n} \\
>     &=  1.3485\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  8.1571\ \mathrm{m}^{2} \\
>     &= 11.0\ \frac{\mathrm{m}^{3}}{\mathrm{s}}
> \end{aligned}
> $$
>
> **Critical flow.** The flow is critical where its Froude number is 1, which is where its specific energy is least for the flow rate:
>
> $$
> \begin{aligned}
>   \dot{V} &= \sqrt{\frac{  g  \cdot  {A}^{3}  }{ B }}
> \end{aligned}
> $$
>
> Critical flow in a channel of any section. It is where the specific energy is least for the flow rate, and where a small wave can just hold its place against the flow. In a rectangular channel it gives the critical depth in closed form; in any other the area and the surface's width change with the depth, and the critical depth is found numerically.
>
> The area and the width of the surface change with the depth, so the critical depth was found by Brent's method too:
>
> | Result | |
> | --- | --- |
> | critical depth | 0.64864 m |
>
> At that depth the flow rate comes back:
>
> $$
> \begin{aligned}
>   A_{c} &=   \left( b +  z  \cdot  y_{c}  \right)  \cdot  y_{c} \\
>     &=  \left( 6\ \mathrm{m} +  2.0  \cdot  0.64864\ \mathrm{m}  \right)  \cdot  0.64864\ \mathrm{m} \\
>     &= 4.7333\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> Flow area of a channel section. section = trapezoid: $A = \left( b +  z  \cdot  y  \right)  \cdot  y$. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$.
>
> $$
> \begin{aligned}
>   B_{c} &=  b +   2  \cdot  z   \cdot  y_{c} \\
>     &= 6\ \mathrm{m} +   2  \cdot  2.0   \cdot  0.64864\ \mathrm{m} \\
>     &= 8.5945\ \mathrm{m}
> \end{aligned}
> $$
>
> Surface width of a channel section. section = trapezoid: $B = b +   2  \cdot  z   \cdot  y$. It is the rate at which the flow area grows with the depth, which is why it is in the Froude number of a channel that isn't rectangular.
>
> $$
> \begin{aligned}
>   \dot{V}_{c} &=  \sqrt{\frac{  g  \cdot  {A_{c}}^{3}  }{ B_{c} }} \\
>     &= \sqrt{\frac{  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  {\left(4.7333\ \mathrm{m}^{2} \right)}^{3}  }{ 8.5945\ \mathrm{m} }} \\
>     &= 11.0\ \frac{\mathrm{m}^{3}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Critical flow in a channel of any section. It is where the specific energy is least for the flow rate, and where a small wave can just hold its place against the flow. In a rectangular channel it gives the critical depth in closed form; in any other the area and the surface's width change with the depth, and the critical depth is found numerically.
>
> The normal depth is above the critical depth, so uniform flow is subcritical: the slope is mild.
<!-- kj:end -->

A bed that is level (`slope=0`, the default) or that rises (a negative slope) has no normal depth.

## The flow at a depth

`canal.at(y)` is the flow at a depth: `A`, `P` (the wetted perimeter), `B` (the surface's width), `R_h`, `V`, `Fr`, `E` (the specific energy), `S_f` (the friction slope), `M` (the momentum function) and `regime`.

```python
%%kilojoule
canal.at(Quantity(1.6, 'm'))
```

<!-- kj:output -->
> [!example] Output
>
> **The flow at a depth.** The section's area, wetted perimeter and surface width at the depth:
>
> $$
> \begin{aligned}
>   A_{s} &=   \left( b +  z  \cdot  y  \right)  \cdot  y \\
>     &=  \left( 6\ \mathrm{m} +  2.0  \cdot  1.6\ \mathrm{m}  \right)  \cdot  1.6\ \mathrm{m} \\
>     &= \left(14{\color{gray}{.72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.70}}}\right)\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> Flow area of a channel section. section = trapezoid: $A = \left( b +  z  \cdot  y  \right)  \cdot  y$. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$.
>
> $$
> \begin{aligned}
>   P_{s} &=  b +   2  \cdot  y   \cdot  \sqrt{1 + {z}^{2}} \\
>     &= 6\ \mathrm{m} +   2  \cdot  1.6\ \mathrm{m}   \cdot  \sqrt{1 + {2.0}^{2}} \\
>     &= \left(13{\color{gray}{.16}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.25}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Wetted perimeter of a channel section. section = trapezoid: $P = b +   2  \cdot  y   \cdot  \sqrt{1 + {z}^{2}}$. The free surface isn't counted: it doesn't resist the flow. A rectangle is a trapezoid with $z = 0$, and a triangle one with $b = 0$.
>
> $$
> \begin{aligned}
>   B_{s} &=  b +   2  \cdot  z   \cdot  y \\
>     &= 6\ \mathrm{m} +   2  \cdot  2.0   \cdot  1.6\ \mathrm{m} \\
>     &= \left(12{\color{gray}{.40}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.23}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Surface width of a channel section. section = trapezoid: $B = b +   2  \cdot  z   \cdot  y$. It is the rate at which the flow area grows with the depth, which is why it is in the Froude number of a channel that isn't rectangular.
>
> $$
> \begin{aligned}
>   R_{h} &=  \frac{ A_{s} }{ P_{s} } \\
>     &= \frac{ 14{\color{gray}{.72}}\ \mathrm{m}^{2} }{ 13{\color{gray}{.16}}\ \mathrm{m} } \\
>     &= \left(1.1{\color{gray}{19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.032}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic radius. A quarter of the hydraulic diameter. The free surface is not part of the wetted perimeter. For a wide channel it is nearly the depth; for a rectangular one of width $b$ and depth $y$, $b\thinspace y/(b + 2\thinspace y)$.
>
> $$
> \begin{aligned}
>   V &=  \frac{ \dot{V} }{ A_{s} } \\
>     &= \frac{ 11\ \frac{\mathrm{m}^{3}}{\mathrm{s}} }{ 14{\color{gray}{.72}}\ \mathrm{m}^{2} } \\
>     &= \left(0.7{\color{gray}{47}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.036}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> The Froude number compares the velocity with the speed of a small wave, which goes as the hydraulic depth, the area over the surface's width:
>
> $$
> \begin{aligned}
>   y_{h} &=  \frac{ A_{s} }{ B_{s} } \\
>     &= \frac{ 14{\color{gray}{.72}}\ \mathrm{m}^{2} }{ 12{\color{gray}{.40}}\ \mathrm{m} } \\
>     &= \left(1.1{\color{gray}{87}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.035}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic depth. It is the length in the Froude number of a channel of any section: a small wave travels at the square root of $g$ times it.
>
> $$
> \begin{aligned}
>   Fr &=  \frac{ V }{ \sqrt{ g  \cdot  y_{h} } } \\
>     &= \frac{ 0.7{\color{gray}{47}}\ \frac{\mathrm{m}}{\mathrm{s}} }{ \sqrt{ 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  1.1{\color{gray}{87}}\ \mathrm{m} } } \\
>     &= 0.2{\color{gray}{19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.014}}}
> \end{aligned}
> $$
>
> Froude number. In an open channel, with the depth as the length: below 1 the flow is subcritical (tranquil), and waves can travel upstream; above 1 it is supercritical (rapid). Ship models are run at the ship's Froude number.
>
> It is below 1: the flow is subcritical. The specific energy is the head above the bed, and the friction slope is the slope a uniform flow at this depth would need:
>
> $$
> \begin{aligned}
>   E_{s} &=  y + \frac{ {\dot{V}}^{2} }{   2  \cdot  g   \cdot  {A_{s}}^{2}  } \\
>     &= 1.6\ \mathrm{m} + \frac{ {\left(11\ \frac{\mathrm{m}^{3}}{\mathrm{s}} \right)}^{2} }{   2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  {\left(14{\color{gray}{.72}}\ \mathrm{m}^{2} \right)}^{2}  } \\
>     &= \left(1.6{\color{gray}{28}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.054}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Specific energy in a channel of any section. Two depths have each specific energy above the least: a deep slow one and a shallow fast one, the alternate depths. A flow that loses no head, under a gate or over a smooth step, passes from one to the other.
>
> $$
> \begin{aligned}
>   S_{f} &=  {\left(\frac{  n  \cdot  \dot{V}  }{   k_{n}  \cdot  A_{s}   \cdot  {R_{h}}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \\
>     &= {\left(\frac{  0.025  \cdot  11\ \frac{\mathrm{m}^{3}}{\mathrm{s}}  }{   1.0\ \frac{\mathrm{m}^{0.333333}}{\mathrm{s}}  \cdot  14{\color{gray}{.72}}\ \mathrm{m}^{2}   \cdot  {\left(1.1{\color{gray}{19}}\ \mathrm{m} \right)}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \\
>     &= 0.0003{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000040}}}
> \end{aligned}
> $$
>
> Friction slope (Manning), from Chow (1959). It is the slope a uniform flow at this depth and flow rate would need. Where the depth changes gradually, friction is taken to act as in that uniform flow. Uncertainty: none published was found.
<!-- kj:end -->

Two depths have each specific energy above the least: a deep slow one and a shallow fast one. `alternate_depth(y)` gives the other, and `canal.plot(depths=...)` draws the specific energy against the depth with depths marked on it:

```python
shallow = Quantity(0.4, 'm')
deep = canal.alternate_depth(shallow)
canal.plot(depths=[shallow, deep]);
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/channels-6.png)
<!-- kj:end -->

## A hydraulic jump

![A hydraulic jump from a shallow fast flow to a deep slow one](../kilojoule/formulas/fluids/figures/hydraulic_jump.svg)

A supercritical flow jumps to a subcritical one and loses head in the jump. The momentum function is the same on both sides, which gives the depth after it: in closed form in a rectangle, and numerically in any other section. `sequent_depth(y)` is that depth, and `jump(y_1)` is the jump, with `y_2`, `Fr_1`, `Fr_2`, `V_1`, `V_2`, `head_loss`, `kind` (how strong it is, by the Froude number before it) and, with a density, `power`.

```python
flume = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, 'm')), Q=Quantity(12, 'm^3/s'), n=0.013, slope=0.0008)
jump = flume.jump(Quantity(0.4, 'm'), rho=Quantity(998, 'kg/m^3'))
jump.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/channels-7.png)
<!-- kj:end -->

A line that ends in the jump shows its steps:

```python
%%kilojoule
jump
```

<!-- kj:output -->
> [!example] Output
>
> **A hydraulic jump.** A supercritical flow jumps to a subcritical one, and loses head in the turbulence of the jump. No force but the pressure acts along a short jump, so the flow's momentum function is the same on both sides:
>
> $$
> \begin{aligned}
>   M &= \frac{ {\dot{V}}^{2} }{  g  \cdot  A  } +  A  \cdot  \bar{y} 
> \end{aligned}
> $$
>
> Momentum function of a channel flow. Across a short jump on a level bed no force acts along the channel but the pressure, so the function is the same before and after. The two depths that share a value are the sequent depths. In a rectangular channel the depth of the area's centroid is half the depth, and the equal functions give the jump's depth ratio in closed form.
>
> Before the jump:
>
> $$
> \begin{aligned}
>   A_{1} &=   \left( b +  z  \cdot  y_{1}  \right)  \cdot  y_{1} \\
>     &=  \left( 4\ \mathrm{m} +  0  \cdot  0.4\ \mathrm{m}  \right)  \cdot  0.4\ \mathrm{m} \\
>     &= \left(1{\color{gray}{.60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.23}}}\right)\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> Flow area of a channel section. section = trapezoid: $A = \left( b +  z  \cdot  y  \right)  \cdot  y$. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$.
>
> $$
> \begin{aligned}
>   B_{1} &=  b +   2  \cdot  z   \cdot  y_{1} \\
>     &= 4\ \mathrm{m} +   2  \cdot  0   \cdot  0.4\ \mathrm{m} \\
>     &= 4.0\ \mathrm{m}
> \end{aligned}
> $$
>
> Surface width of a channel section. section = trapezoid: $B = b +   2  \cdot  z   \cdot  y$. It is the rate at which the flow area grows with the depth, which is why it is in the Froude number of a channel that isn't rectangular.
>
> $$
> \begin{aligned}
>   V_{1} &=  \frac{ \dot{V} }{ A_{1} } \\
>     &= \frac{ 12\ \frac{\mathrm{m}^{3}}{\mathrm{s}} }{ 1{\color{gray}{.60}}\ \mathrm{m}^{2} } \\
>     &= \left({\color{gray}{7.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.1}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{h1} &=  \frac{ A_{1} }{ B_{1} } \\
>     &= \frac{ 1{\color{gray}{.60}}\ \mathrm{m}^{2} }{ 4.0\ \mathrm{m} } \\
>     &= \left(0.4{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic depth. It is the length in the Froude number of a channel of any section: a small wave travels at the square root of $g$ times it.
>
> $$
> \begin{aligned}
>   Fr_{1} &=  \frac{ V_{1} }{ \sqrt{ g  \cdot  y_{h1} } } \\
>     &= \frac{ {\color{gray}{7.5}}\ \frac{\mathrm{m}}{\mathrm{s}} }{ \sqrt{ 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  0.4\ \mathrm{m} } } \\
>     &= 3{\color{gray}{.79}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.81}}}
> \end{aligned}
> $$
>
> Froude number. In an open channel, with the depth as the length: below 1 the flow is subcritical (tranquil), and waves can travel upstream; above 1 it is supercritical (rapid). Ship models are run at the ship's Froude number.
>
> In a rectangular channel the momentum balance has a closed form for the depth after the jump:
>
> $$
> \begin{aligned}
>   y_{2} &=   \frac{ y_{1} }{ 2 }  \cdot  \left(  \sqrt{1 +  8  \cdot  {Fr_{1}}^{2} } - 1  \right) \\
>     &=  \frac{ 0.4\ \mathrm{m} }{ 2 }  \cdot  \left(  \sqrt{1 +  8  \cdot  {3{\color{gray}{.79}}}^{2} } - 1  \right) \\
>     &= \left(1{\color{gray}{.95}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.18}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic jump, depth after. A supercritical flow can jump abruptly to a subcritical one, with a turbulent roller that dissipates energy; the momentum equation across it gives the two depths, the conjugate depths. Spillways end in a jump to protect the river bed.
>
> and the head lost follows from the two depths:
>
> $$
> \begin{aligned}
>   h_{L} &=  \frac{ {\left( y_{2} - y_{1} \right)}^{3} }{   4  \cdot  y_{1}   \cdot  y_{2}  } \\
>     &= \frac{ {\left( 1{\color{gray}{.95}}\ \mathrm{m} - 0.4\ \mathrm{m} \right)}^{3} }{   4  \cdot  0.4\ \mathrm{m}   \cdot  1{\color{gray}{.95}}\ \mathrm{m}  } \\
>     &= \left(1{\color{gray}{.20}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.61}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic jump, head loss. The drop in specific energy across the jump. A jump from a Froude number of 4.5 to 9 is steady and dissipates 45 to 70% of the incoming energy.
>
> The power the jump dissipates is the flow's weight rate times the head lost:
>
> $$
> \begin{aligned}
>   \dot{W} &=  \frac{    \rho  \cdot  g   \cdot  \dot{V}   \cdot  h_{L}  }{ 1 } \\
>     &= \frac{    998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  12\ \frac{\mathrm{m}^{3}}{\mathrm{s}}   \cdot  1{\color{gray}{.20}}\ \mathrm{m}  }{ 1 } \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{kg} \cdot \mathrm{m}^{2}/\mathrm{s}^{3} } \right) \\
>     &= \left(1{\color{gray}{40}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 72}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> Pump power from its head. $\rho\thinspace g\thinspace\dot{V}\thinspace h$ is the power given to the fluid. For a turbine the shaft gets $\eta$ times that.
<!-- kj:end -->

## Water surface profiles

![Water surface profiles on a mild slope and on a steep one: the surface stays in the zone between the normal and critical depths that it starts in](../kilojoule/formulas/fluids/figures/gvf_profiles.svg)

Where the depth changes gradually along a channel, it changes as the bed's slope less the friction slope, over 1 less the Froude number squared. The normal and critical depths divide the flow into three zones, and a surface stays in the zone it starts in. A profile's name is its slope's letter (M for mild, S for steep, C, H and A for critical, horizontal and adverse) and its zone's number: 1 above both depths, 2 between them, 3 below both.

`canal.profile(y)` follows the surface from a place where the depth is `y`:

| Call | What it follows |
| --- | --- |
| `canal.profile(y)` | the way the flow is controlled (upstream where it is subcritical, downstream where it is supercritical) to where the profile ends: within 1 % of the normal depth, which a profile only approaches, or at the critical depth |
| `canal.profile(y, to=y_2)` | to another depth of the same zone |
| `canal.profile(y, length=L)` | over a length, positive downstream and negative upstream |

Results: `kind`, `length` (negative upstream), `y_start`, `y_end`, `direction`, and `x` and `y`, the positions along the channel and the depth at each. `profile.at(x)` is the depth at a position.

```python
%%kilojoule
y_200 = backwater.at(Quantity(-200, 'm'))
y_far = canal.profile(Quantity(1.6, 'm'), length=Quantity(-2, 'km')).y_end
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   y_{200} &=  \mathrm{ \underset{ backwater }{ at } }\left( -200\ \mathrm{m} \right)  = \left(1.3{\color{gray}{48}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.047}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   y_{\mathrm{far}} &=  \underset{ canal.profile(Quantity(1.6, 'm'), length = Quantity(-2, 'km')) }{ \verb!y_end! }  = \left(1.015662{\color{gray}{54}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00000056}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

The distance between two depths is an integral over the depth, which is evaluated by adaptive quadrature. A line that ends in a profile shows the same worked by hand, by the direct step method: the depths divided into steps, with the first step in full and a table of them all.

![Two sections a step apart: the energy line falls by the friction slope, the bed by its own, and the specific energy changes by the difference](../kilojoule/formulas/fluids/figures/direct_step.svg)

```python
%%kilojoule
backwater
```

<!-- kj:output -->
> [!example] Output
>
> **Gradually varied flow.** Where the depth changes slowly along a channel, the pressure is hydrostatic and friction acts as it would in uniform flow at the local depth. The energy balance then gives the slope of the water surface:
>
> $$
> \begin{aligned}
>   \frac{dy}{dx} &= \frac{  S_0 - S_f  }{  1 - {\mathrm{Fr}}^{2}  }
> \end{aligned}
> $$
>
> Gradually varied flow, from Chow (1959). The depth is steady where the bed's slope is the friction slope, at the normal depth, and changes without limit where the Froude number is 1, at the critical depth. Those two depths divide the flow into three zones, and a surface stays in the zone it starts in: above both depths (zone 1), between them (zone 2), or below both (zone 3). The slope is mild $(M)$ where the normal depth is the higher, and steep $(S)$ where the critical depth is.
>
> $$
> \begin{aligned}
>   S_f &= {\left(\frac{  n  \cdot  \dot{V}  }{   k_{n}  \cdot  A   \cdot  {R_h}^{\frac{ 2 }{ 3 }}  }\right)}^{2}
> \end{aligned}
> $$
>
> Friction slope (Manning), from Chow (1959). It is the slope a uniform flow at this depth and flow rate would need. Where the depth changes gradually, friction is taken to act as in that uniform flow. Uncertainty: none published was found.
>
> **The profile.** The depth given, 1.6 m, is above the normal depth, which is above the critical depth: an M1 profile, the backwater behind a dam or a weir on a mild slope. The flow is subcritical, and the depth falls toward the normal depth upstream.
>
> **How it was found.** The distance between two depths is the integral of dx/dy between them, which was evaluated by adaptive quadrature, from each of the profile's points to the next. By hand, the direct step method does the same in a few steps: across a step the specific energy changes by the bed's fall less friction's, with the friction slope taken as the mean of the two ends':
>
> $$
> \begin{aligned}
>   \Delta x &= \frac{  E_2 - E_1  }{  S_0 - \bar{S}_f  }
> \end{aligned}
> $$
>
> Direct step method, from Chow (1959). It is the energy balance across a short reach, with the friction slope taken as the mean of the two ends'. Divide the range of depths into steps, work each, and add the lengths; more steps follow the curve of the surface more closely. A negative length is upstream.
>
> The first of 8 steps, in full:
>
> $$
> \begin{aligned}
>   A_{1} &=   \left( b +  z  \cdot  y_{1}  \right)  \cdot  y_{1} \\
>     &=  \left( 6\ \mathrm{m} +  2.0  \cdot  1.6\ \mathrm{m}  \right)  \cdot  1.6\ \mathrm{m} \\
>     &= \left(14{\color{gray}{.72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.70}}}\right)\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> Flow area of a channel section. section = trapezoid: $A = \left( b +  z  \cdot  y  \right)  \cdot  y$. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$.
>
> $$
> \begin{aligned}
>   P_{1} &=  b +   2  \cdot  y_{1}   \cdot  \sqrt{1 + {z}^{2}} \\
>     &= 6\ \mathrm{m} +   2  \cdot  1.6\ \mathrm{m}   \cdot  \sqrt{1 + {2.0}^{2}} \\
>     &= \left(13{\color{gray}{.16}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.25}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Wetted perimeter of a channel section. section = trapezoid: $P = b +   2  \cdot  y   \cdot  \sqrt{1 + {z}^{2}}$. The free surface isn't counted: it doesn't resist the flow. A rectangle is a trapezoid with $z = 0$, and a triangle one with $b = 0$.
>
> $$
> \begin{aligned}
>   R_{1} &=  \frac{ A_{1} }{ P_{1} } \\
>     &= \frac{ 14{\color{gray}{.72}}\ \mathrm{m}^{2} }{ 13{\color{gray}{.16}}\ \mathrm{m} } \\
>     &= \left(1.1{\color{gray}{19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.032}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic radius. A quarter of the hydraulic diameter. The free surface is not part of the wetted perimeter. For a wide channel it is nearly the depth; for a rectangular one of width $b$ and depth $y$, $b\thinspace y/(b + 2\thinspace y)$.
>
> $$
> \begin{aligned}
>   E_{1} &=  y_{1} + \frac{ {\dot{V}}^{2} }{   2  \cdot  g   \cdot  {A_{1}}^{2}  } \\
>     &= 1.6\ \mathrm{m} + \frac{ {\left(11\ \frac{\mathrm{m}^{3}}{\mathrm{s}} \right)}^{2} }{   2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  {\left(14{\color{gray}{.72}}\ \mathrm{m}^{2} \right)}^{2}  } \\
>     &= \left(1.6{\color{gray}{28}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.054}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Specific energy in a channel of any section. Two depths have each specific energy above the least: a deep slow one and a shallow fast one, the alternate depths. A flow that loses no head, under a gate or over a smooth step, passes from one to the other.
>
> $$
> \begin{aligned}
>   S_{f1} &=  {\left(\frac{  n  \cdot  \dot{V}  }{   k_{n}  \cdot  A_{1}   \cdot  {R_{1}}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \\
>     &= {\left(\frac{  0.025  \cdot  11\ \frac{\mathrm{m}^{3}}{\mathrm{s}}  }{   1.0\ \frac{\mathrm{m}^{0.333333}}{\mathrm{s}}  \cdot  14{\color{gray}{.72}}\ \mathrm{m}^{2}   \cdot  {\left(1.1{\color{gray}{19}}\ \mathrm{m} \right)}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \\
>     &= 0.0003{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000040}}}
> \end{aligned}
> $$
>
> Friction slope (Manning), from Chow (1959). It is the slope a uniform flow at this depth and flow rate would need. Where the depth changes gradually, friction is taken to act as in that uniform flow. Uncertainty: none published was found.
>
> $$
> \begin{aligned}
>   A_{2} &=   \left( b +  z  \cdot  y_{2}  \right)  \cdot  y_{2} \\
>     &=  \left( 6\ \mathrm{m} +  2.0  \cdot  1.5282\ \mathrm{m}  \right)  \cdot  1.5282\ \mathrm{m} \\
>     &= 13.84\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> Flow area of a channel section. section = trapezoid: $A = \left( b +  z  \cdot  y  \right)  \cdot  y$. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$.
>
> $$
> \begin{aligned}
>   P_{2} &=  b +   2  \cdot  y_{2}   \cdot  \sqrt{1 + {z}^{2}} \\
>     &= 6\ \mathrm{m} +   2  \cdot  1.5282\ \mathrm{m}   \cdot  \sqrt{1 + {2.0}^{2}} \\
>     &= 12.834\ \mathrm{m}
> \end{aligned}
> $$
>
> Wetted perimeter of a channel section. section = trapezoid: $P = b +   2  \cdot  y   \cdot  \sqrt{1 + {z}^{2}}$. The free surface isn't counted: it doesn't resist the flow. A rectangle is a trapezoid with $z = 0$, and a triangle one with $b = 0$.
>
> $$
> \begin{aligned}
>   R_{2} &=  \frac{ A_{2} }{ P_{2} } \\
>     &= \frac{ 13.84\ \mathrm{m}^{2} }{ 12.834\ \mathrm{m} } \\
>     &= 1.0784\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic radius. A quarter of the hydraulic diameter. The free surface is not part of the wetted perimeter. For a wide channel it is nearly the depth; for a rectangular one of width $b$ and depth $y$, $b\thinspace y/(b + 2\thinspace y)$.
>
> $$
> \begin{aligned}
>   E_{2} &=  y_{2} + \frac{ {\dot{V}}^{2} }{   2  \cdot  g   \cdot  {A_{2}}^{2}  } \\
>     &= 1.5282\ \mathrm{m} + \frac{ {\left(11\ \frac{\mathrm{m}^{3}}{\mathrm{s}} \right)}^{2} }{   2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  {\left(13.84\ \mathrm{m}^{2} \right)}^{2}  } \\
>     &= 1.5604\ \mathrm{m}
> \end{aligned}
> $$
>
> Specific energy in a channel of any section. Two depths have each specific energy above the least: a deep slow one and a shallow fast one, the alternate depths. A flow that loses no head, under a gate or over a smooth step, passes from one to the other.
>
> $$
> \begin{aligned}
>   S_{f2} &=  {\left(\frac{  n  \cdot  \dot{V}  }{   k_{n}  \cdot  A_{2}   \cdot  {R_{2}}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \\
>     &= {\left(\frac{  0.025  \cdot  11\ \frac{\mathrm{m}^{3}}{\mathrm{s}}  }{   1.0\ \frac{\mathrm{m}^{0.333333}}{\mathrm{s}}  \cdot  13.84\ \mathrm{m}^{2}   \cdot  {\left(1.0784\ \mathrm{m} \right)}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \\
>     &= 0.00035701
> \end{aligned}
> $$
>
> Friction slope (Manning), from Chow (1959). It is the slope a uniform flow at this depth and flow rate would need. Where the depth changes gradually, friction is taken to act as in that uniform flow. Uncertainty: none published was found.
>
> $$
> \begin{aligned}
>   S_{f,\mathrm{mean}} &=  \frac{ S_{f1} + S_{f2} }{ 2 } \\
>     &= \frac{ 0.0003{\color{gray}{00}} + 0.00035701 }{ 2 } \\
>     &= 0.0003{\color{gray}{29}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000020}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}x &=  \frac{  E_{2} - E_{1}  }{  S_{0} - S_{f,\mathrm{mean}}  } \\
>     &= \frac{  1.5604\ \mathrm{m} - 1.6{\color{gray}{28}}\ \mathrm{m}  }{  0.0016 - 0.0003{\color{gray}{29}}  } \\
>     &= \left(-{\color{gray}{54}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 42}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> Direct step method, from Chow (1959). It is the energy balance across a short reach, with the friction slope taken as the mean of the two ends'. Divide the range of depths into steps, work each, and add the lengths; more steps follow the curve of the surface more closely. A negative length is upstream.
>
> Every step, with distances positive downstream:
>
> | y (m) | A (m²) | R_h (m) | V (m/s) | E (m) | S_f | mean S_f | Δx (m) | x (m) |
> | --- | --- | --- | --- | --- | --- | --- | --- | --- |
> | 1.6 | 14.72 | 1.119 | 0.7473 | 1.6285 | 0.0003005 |  |  | 0 |
> | 1.528 | 13.84 | 1.078 | 0.7948 | 1.5604 | 0.000357 | 0.0003287 | -53.52 | -53.52 |
> | 1.456 | 12.98 | 1.037 | 0.8474 | 1.4931 | 0.0004273 | 0.0003922 | -55.78 | -109.3 |
> | 1.385 | 12.14 | 0.9959 | 0.9059 | 1.4265 | 0.0005157 | 0.0004715 | -58.97 | -168.26 |
> | 1.313 | 11.32 | 0.954 | 0.9713 | 1.361 | 0.0006279 | 0.0005718 | -63.71 | -231.98 |
> | 1.241 | 10.53 | 0.9114 | 1.045 | 1.2968 | 0.0007721 | 0.0007 | -71.35 | -303.33 |
> | 1.169 | 9.751 | 0.8683 | 1.128 | 1.2342 | 0.0009601 | 0.0008661 | -85.24 | -388.56 |
> | 1.098 | 8.995 | 0.8246 | 1.223 | 1.1738 | 0.001209 | 0.001084 | -117.2 | -505.73 |
> | 1.026 | 8.26 | 0.7801 | 1.332 | 1.1163 | 0.001544 | 0.001376 | -257.4 | -763.1 |
>
> The steps add up to -763.1 m. The integral gives -821.56 m, which the steps are within 7.1 % of; more steps bring the two together.
<!-- kj:end -->

`backwater.steps(20)` divides it into more steps, which brings the hand method nearer the integral.

A value given with [an uncertainty](uncertainty.md) is followed into every result, and the plot draws how far the profile's end may be:

```python
rough = kj.channels.Channel(kj.channels.Trapezoid(b=Quantity(6, 'm'), z=2), Q=Quantity(11, 'm^3/s'),
                            n=Quantity(0.025, '', uncertainty=0.002), slope=0.0016)
rough.profile(Quantity(1.6, 'm'), to=Quantity(1.1, 'm')).plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/channels-11.png)
<!-- kj:end -->

On a steep slope a flow that starts above the normal depth speeds up toward it:

```python
chute = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, 'm')), Q=Quantity(12, 'm^3/s'), n=0.013, slope=0.02)
chute.profile(chute.critical_depth*0.98).plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/channels-12.png)
<!-- kj:end -->

## Not here yet

- Where a jump stands between a supercritical profile and a subcritical one. `sequent_depth` and two profiles give it by hand.
- Gates and weirs as the controls of a profile. Their flow rates are formulas (`sluice_gate_flow_rate`, `weir_flow_rate`).
- Channels whose section or slope changes along them, and sections with a main channel and flood plains.
- Flow that changes with time.
