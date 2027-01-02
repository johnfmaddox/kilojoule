---
title: Open-channel flow
summary: Liquid flowing with a free surface, in rivers, canals and pipes that aren't full. Uniform flow by Manning's equation, specific energy and critical depth, hydraulic jumps, and the gates and weirs that control and measure a flow.
builds_on: [specific-energy-and-critical-depth, froude-number, head-and-head-loss, hydraulic-diameter, bernoulli-equation, conservation-of-mass]
---

# Open-channel flow

## A free surface changes the problem

In a full pipe the walls fix the flow's cross section, and a pressure difference can drive the flow. In an open channel the liquid has a free surface, open to the air and at atmospheric pressure all the way along. No pressure difference can be applied, so gravity drives the flow down the slope of the bed. And the cross section isn't fixed: the depth $y$ is free to change, and finding it is most of the problem.

![Uniform flow in an open channel, seen along the channel with its depth, velocity and bed slope, and in cross section with its area and wetted perimeter](../figures/open_channel.svg)

The length that stands for the size of the flow is the hydraulic radius $R_h$, the area of the flow over its wetted perimeter, the part of the boundary where liquid touches a wall. The free surface isn't counted.

## Uniform flow: slope against friction

In a long, straight channel the flow settles to a depth at which the weight of the water pulling it down the slope just balances the friction of the bed and sides. Nothing then changes along the channel. This is uniform flow, and its depth is the normal depth. [Manning's equation](../manning.toml) gives its mean velocity:

$$
V = \frac{1}{n} R_h^{2/3} S_0^{1/2}
$$

in SI units, with $R_h$ in metres and $V$ in metres per second. $S_0$ is the slope of the bed, its drop for each unit of length, and $n$ is a roughness coefficient chosen for the surface: about 0.012 for finished concrete, 0.03 for a clean natural stream. The flow is nearly always turbulent and fully rough, which is why there's no Reynolds number in it.

## Fast or slow: the Froude number

A small wave on water of depth $y$ travels at the speed $\sqrt{g y}$. The [Froude number](../../concepts/froude-number.md) is the flow's speed over that, $\mathrm{Fr} = V/\sqrt{g y}$. Below 1 the flow is subcritical: deep and slow, and a wave can travel upstream, so what happens downstream sets the depth. Above 1 it's supercritical: shallow and fast, and nothing downstream can be felt.

![Depth against specific energy for one flow rate per width: the subcritical branch above the critical depth and the supercritical branch below it](../figures/specific_energy.svg)

The figure plots depth against [specific energy](../../concepts/specific-energy-and-critical-depth.md), the depth plus the velocity head $V^2/2g$, for one flow rate. The same energy fits two depths, one of each kind. The branches meet at the critical depth, where the Froude number is 1 and the specific energy is least.

## Jumps, gates and weirs

A flow goes from subcritical to supercritical smoothly, under a sluice gate, a plate that lets the water out beneath it, or over the crest of a weir, a low wall across the channel. It comes back abruptly, in a [hydraulic jump](../hydraulic_jump.toml): a standing, churning step in the surface that dissipates energy. Because energy is lost there, the depth after a jump comes from a momentum balance, not from the specific energy.

Gates and weirs also measure. A weir makes the flow pass from subcritical to supercritical over its crest, and that ties the flow rate to the depth just upstream. A reading of that one depth gives the flow rate.

## Choosing a formula

| You want | Start with | Also |
|---|---|---|
| The velocity or flow rate of uniform flow, or its normal depth | [Manning's equation](../manning.toml) | [hydraulic radius](../hydraulic_radius.toml) |
| Whether a flow is subcritical or supercritical | [Froude number](../froude_number.toml) | [critical depth](../critical_depth.toml) |
| The depth after a smooth bump or a narrowing | [Specific energy](../specific_energy.toml) | [critical depth](../critical_depth.toml), the least energy the flow can have |
| The depth after a hydraulic jump | [Hydraulic jump](../hydraulic_jump.toml) | its [head loss](../hydraulic_jump_head_loss.toml) |
| A channel that isn't rectangular: a trapezoid, a triangle, a pipe that flows partly full | the section's [flow area](../channel_flow_area.toml), [wetted perimeter](../channel_wetted_perimeter.toml) and [surface width](../channel_top_width.toml) | its [hydraulic depth](../hydraulic_depth.toml), the [angle of a pipe's water surface](../circular_section_angle.toml) |
| Critical flow, or the specific energy, in such a section | [Critical flow in any section](../critical_flow.toml) | [specific energy in any section](../specific_energy_section.toml), the [momentum function](../momentum_function.toml), which a jump keeps |
| How the depth changes along a channel | [Gradually varied flow](../gradually_varied_flow.toml) | the [direct step method](../direct_step.toml), the [friction slope](../friction_slope_manning.toml) |
| The flow rate from the head over a weir | [Weir](../weir_flow_rate.toml) | |
| The flow rate under a gate | [Sluice gate](../sluice_gate_flow_rate.toml) | |

The specific energy, critical depth and jump formulas of the first rows are for a rectangular channel, and work with $q$, the flow rate for each unit of width. A channel of another shape takes the formulas for any section. Manning's $n$ is a judgement, so a result is no better than the choice of it. And unless the channel is very wide, the hydraulic radius is well short of the depth.

## Example: a concrete canal

A rectangular canal of finished concrete is 3 m wide and falls 1 m in each kilometre. Water runs in it 1 m deep, in uniform flow. How much does it carry, and is the flow subcritical or supercritical?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
b = Quantity(3, "m")
y_n = Quantity(1, "m")
S_0 = 0.001
n_c = 0.012
```

The area and the wetted perimeter give the hydraulic radius, and Manning's equation the velocity. The Froude number then says which kind of flow this is, and the critical depth and the specific energy place it on the specific-energy curve.

```python
%%kilojoule
A_c = (b*y_n).to("m^2")
P_w = (b + 2*y_n).to("m")
R_h = kj.formulas.hydraulic_radius(A=A_c, P_w=P_w)
V_n = kj.formulas.manning(n=n_c, R_h=R_h, S_0=S_0)
Vdot_c = (V_n*A_c).to("m^3/s")
Fr_n = kj.formulas.froude_number(V=V_n, L=y_n)
q_c = (Vdot_c/b).to("m^2/s")
y_c = kj.formulas.critical_depth(q=q_c)
E_s = kj.formulas.specific_energy(y=y_n, q=q_c)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   A_{c} &=   b  \cdot  y_{n} \\
>     &=  3\ \mathrm{m}  \cdot  1\ \mathrm{m} \\
>     &= 3\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   P_{w} &=  b +  2  \cdot  y_{n} \\
>     &= 3\ \mathrm{m} +  2  \cdot  1\ \mathrm{m} \\
>     &= 5\ \mathrm{m}
> \end{aligned}
> $$
>
> Hydraulic radius:
>
> $$
> \begin{aligned}
>   R_{h} &=  \frac{ A_{c} }{ P_{w} } \\
>     &= \frac{ 3\ \mathrm{m}^{2} }{ 5\ \mathrm{m} } \\
>     &= 0.6\ \mathrm{m}
> \end{aligned}
> $$
>
> where $A_{c}$ is the cross-sectional area of the flow and $P_{w}$ is the wetted perimeter. A quarter of the hydraulic diameter. The free surface is not part of the wetted perimeter. For a wide channel it is nearly the depth; for a rectangular one of width $b$ and depth $y$, $b\thinspace y/(b + 2\thinspace y)$.
>
> Manning's equation (Chow, 1959):<sup>†</sup>
>
> $$
> \begin{aligned}
>   V_{n} &=    \frac{ k_{n} }{ n_{c} }  \cdot  {R_{h}}^{\frac{ 2 }{ 3 }}   \cdot  \sqrt{S_{0}} \\
>     &=   \frac{ 1.0\ \frac{\mathrm{m}^{1/3}}{\mathrm{s}} }{  0.012  }  \cdot  {\left(0.6\ \mathrm{m} \right)}^{\frac{ 2 }{ 3 }}   \cdot  \sqrt{ 0.001 } \\
>     &= 1.8746\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $V_{n}$ is the mean velocity; $n_{c}$ is Manning's roughness coefficient; and $S_{0}$ is the slope of the channel bed, the drop per length. In uniform flow the bed's slope supplies just the head that friction uses, and the depth, the normal depth, stays the same along the channel. $n$ is about 0.010 for glass or plastic, 0.012 for finished concrete, 0.014 for unfinished concrete, 0.013 for cast iron, 0.022 for corrugated metal and clean earth, 0.030 for clean natural streams and 0.05 or more for weedy ones.
>
> $$
> \begin{aligned}
>   \dot{V}_{c} &=   V_{n}  \cdot  A_{c} \\
>     &=  1.8746\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  3\ \mathrm{m}^{2} \\
>     &= 5.6239\ \frac{\mathrm{m}^{3}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Froude number:
>
> $$
> \begin{aligned}
>   Fr_{n} &=  \frac{ V_{n} }{ \sqrt{ g  \cdot  y_{n} } } \\
>     &= \frac{ 1.8746\ \frac{\mathrm{m}}{\mathrm{s}} }{ \sqrt{ 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  1\ \mathrm{m} } } \\
>     &= 0.59863
> \end{aligned}
> $$
>
> where $V_{n}$ is the velocity, $y_{n}$ is the characteristic length, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). In an open channel, with the depth as the length: below 1 the flow is subcritical (tranquil), and waves can travel upstream; above 1 it is supercritical (rapid). Ship models are run at the ship's Froude number.
>
> $$
> \begin{aligned}
>   q_{c} &=  \frac{ \dot{V}_{c} }{ b } \\
>     &= \frac{ 5.6239\ \frac{\mathrm{m}^{3}}{\mathrm{s}} }{ 3\ \mathrm{m} } \\
>     &= 1.8746\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Critical depth of a rectangular channel:
>
> $$
> \begin{aligned}
>   y_{c} &=  {\left(\frac{ {q_{c}}^{2} }{ g }\right)}^{\frac{ 1 }{ 3 }} \\
>     &= {\left(\frac{ {\left(1.8746\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \right)}^{2} }{ 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}} }\right)}^{\frac{ 1 }{ 3 }} \\
>     &= 0.7103\ \mathrm{m}
> \end{aligned}
> $$
>
> where $y_{c}$ is the critical depth, $q_{c}$ is the flow rate per width of channel, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). Deeper than this the flow is subcritical, shallower supercritical. At the critical depth the velocity is $\sqrt{g\thinspace y_c}$, the speed of a small wave, and the specific energy is $1.5\thinspace y_c$. Flow passes through it over a weir's crest and at a free overfall.
>
> Specific energy of open-channel flow:
>
> $$
> \begin{aligned}
>   E_{s} &=  y_{n} + \frac{ {q_{c}}^{2} }{   2  \cdot  g   \cdot  {y_{n}}^{2}  } \\
>     &= 1\ \mathrm{m} + \frac{ {\left(1.8746\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \right)}^{2} }{   2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  {\left(1\ \mathrm{m} \right)}^{2}  } \\
>     &= 1.1792\ \mathrm{m}
> \end{aligned}
> $$
>
> where $E_{s}$ is the specific energy, $y_{n}$ is the depth of the flow, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). For one flow rate and one specific energy there are two possible depths, one subcritical and one supercritical (the alternate depths). Over a smooth bump or through a smooth contraction with no losses the specific energy changes by the bump's height, which gives the new depth.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> No published uncertainty was found for Manning's equation.</small>
<!-- kj:end -->

The canal carries 5.6 m³/s at 1.9 m/s. The Froude number is 0.60, so the flow is subcritical, and its depth of 1 m is above the critical depth of 0.71 m, as it has to be. The specific energy, 1.18 m, is only 0.11 m more than the least this flow can have, 1.5 times the critical depth. So a smooth step up in the bed of more than about 0.11 m would be too much for the flow as it is, and the water upstream would back up to get over it.

## Where to go from here

- The concepts behind the last two sections: [Froude number](../../concepts/froude-number.md) and [Specific energy and critical depth](../../concepts/specific-energy-and-critical-depth.md).
- kiloJoule's channel objects, which find normal and critical depths, jumps and the water surface along a channel of any section: [Open channels](../../../../docs/channels.md).
- The same balance of gravity and friction in a pipe that runs full: [Flow in pipes and ducts](pipe-flow.md).
- The meters of closed pipes: [Pumps, turbines and flow meters](pumps-meters.md).
- The gas that behaves the same way, with the Mach number for the Froude number and a shock wave for the jump: [Compressible flow](compressible.md).
