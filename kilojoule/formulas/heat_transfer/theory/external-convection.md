---
title: External forced convection
summary: "Heat transfer between a surface and a fluid that a fan, a pump or the wind drives past its outside: plates, cylinders, spheres, tube banks, packed beds and jets."
builds_on: [convection-coefficient, boundary-layer, reynolds-number, prandtl-number, nusselt-number, film-temperature]
---

# External forced convection

## What sets the heat transfer

In external flow the fluid passes over the outside of a body, and far from the body it doesn't know the body is there. It arrives at the free-stream velocity $V$ and temperature $T_\infty$. At the surface it's at rest and at the surface temperature $T_s$. All of the change happens in a thin [boundary layer](../../concepts/boundary-layer.md) against the surface, and the heat has to cross that layer by conduction.

So the [convection coefficient](../../concepts/convection-coefficient.md) $h$ is large where the boundary layer is thin, and small where it's thick. Everything on this page follows from how the layer grows over a given shape:

- on a **flat plate** it starts at the leading edge and thickens steadily, so $h$ falls with distance $x$, then jumps where the layer turns turbulent;
- on a **cylinder or sphere** it starts at the front stagnation point, thickens around the body and separates, leaving a wake behind;
- in a **tube bank** or a **packed bed** each body sits in the disturbed flow of those ahead of it, which thins the layers and raises $h$;
- under an **impinging jet** the layer is thinnest of all, at the stagnation point where the jet meets the surface.

![A circular cylinder in a cross flow](../figures/cylinder_crossflow.svg)

## From a correlation to a heat rate

No formula gives $h$ directly. Experiments and boundary-layer solutions are reported without dimensions, as a [Nusselt number](../../concepts/nusselt-number.md) that depends on a [Reynolds number](../../concepts/reynolds-number.md) and a [Prandtl number](../../concepts/prandtl-number.md):

$$
\overline{\mathrm{Nu}}_L = \frac{\overline{h} L}{k} = f(\mathrm{Re}_L, \mathrm{Pr})
$$

$L$ is the body's characteristic length: the plate's length, the cylinder's or sphere's diameter. A subscript says which length a group is built on, and a bar says the value is the average over the surface. Every problem then goes the same way:

1. Find the fluid's properties, usually at the [film temperature](../../concepts/film-temperature.md), halfway between $T_s$ and $T_\infty$.
2. Work out the Reynolds number, and from it whether the flow is [laminar or turbulent](../../concepts/laminar-and-turbulent-flow.md).
3. Choose the correlation for the shape and that range, and get the Nusselt number.
4. Turn it into $\overline{h}$, and use [Newton's law of cooling](../newton_cooling.toml) for the heat rate.

## Choosing a formula

| The surface | Start with | Also |
|---|---|---|
| Flat plate, laminar over its whole length ($\mathrm{Re}_ L$ below about $5 \times 10^5$) | [Flat plate, laminar, average](../flat_plate_laminar_average.toml) | [local](../flat_plate_laminar_local.toml), [Churchill–Ozoe](../churchill_ozoe_flat_plate.toml) for any Pr |
| Flat plate, turbulent over part of it | [Flat plate, mixed boundary layer](../flat_plate_mixed_average.toml) | [turbulent, local](../flat_plate_turbulent_local.toml), [Lienhard](../lienhard_flat_plate_average.toml) through transition |
| Flat plate heated only after a starting length | [Unheated starting length](../unheated_starting_length_average.toml) | |
| Circular cylinder in cross flow | [Churchill–Bernstein](../churchill_bernstein.toml) | [Hilpert](../hilpert.toml), [Zukauskas](../zukauskas.toml) |
| Cylinder of another cross section | [Noncircular cylinder](../noncircular_cylinder.toml) | [elliptical](../khan_elliptical_cylinder.toml) |
| Sphere | [Whitaker](../whitaker_sphere.toml) | [Ranz–Marshall](../ranz_marshall.toml) for drops |
| Bank of tubes | [Zukauskas, tube bank](../zukauskas_tube_bank.toml) | its [outlet temperature](../tube_bank_outlet_temperature.toml) and [heat rate](../tube_bank_heat_rate.toml) |
| Packed bed of spheres | [Packed bed](../packed_bed.toml) | |
| Impinging jet | [Martin, single round nozzle](../martin_round_nozzle.toml) | the slot, array and stagnation-point formulas below |

A correlation is a fit to measurements. It holds over the range its authors measured, and even there it's good to perhaps 10 to 25 percent. Each formula states its range and warns when a value is outside it, and where the source reports how well it fits, a result carries that as its uncertainty.

## Example: a steam pipe in the wind

A steam pipe 60 mm in diameter runs across a roof. Its surface is at 120 °C, and wind at 10 °C blows across it at 8 m/s. How fast does each metre of pipe lose heat by convection?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
air = kj.realfluid.Properties("air")
D = Quantity(60, "mm")
T_s = Quantity(120, "degC")
T_inf = Quantity(10, "degC")
V = Quantity(8, "m/s")
p_atm = Quantity(1, "atm")
```

The properties come at the film temperature. The Reynolds number then chooses the correlation. Churchill–Bernstein covers every Reynolds number a cylinder is likely to see, so it needs no check of the range first.

```python
%%kilojoule
T_f = kj.formulas.film_temperature(T_s=T_s, T_inf=T_inf)
nu_air = air.nu(T=T_f, p=p_atm)
k_air = air.k(T=T_f, p=p_atm)
Pr_air = air.Pr(T=T_f, p=p_atm)
Re_D = (V*D/nu_air).to("")
Nubar_D = kj.formulas.churchill_bernstein(Re_D=Re_D, Pr=Pr_air)
h_bar = (Nubar_D*k_air/D).to("W/m^2/K")
qprime = (h_bar*pi*D*(T_s - T_inf)).to("W/m")
```

<!-- kj:output -->
> [!example] Output
>
> Film temperature:
>
> $$
> \begin{aligned}
>   T_{f} &=  \frac{ T_{s} + T_{\infty} }{ 2 } \\
>     &= \frac{ 120\ \mathrm{{}^{\circ}C} + 10\ \mathrm{{}^{\circ}C} }{ 2 } \\
>     &= 338.15\ \mathrm{K}
> \end{aligned}
> $$
>
> where $T_{s}$ is the surface temperature and $T_{\infty}$ is the free-stream temperature.
>
> $$
> \begin{aligned}
>   \nu_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \nu }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \nu }\left( T = 338.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = \left(1.9{\color{gray}{47}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.097}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   k_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ k }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ k }\left( T = 338.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = \left(0.02{\color{gray}{92}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0015}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Pr_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ Pr }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ Pr }\left( T = 338.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = 0.7{\color{gray}{03}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.050}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re_{D} &=  \frac{  V  \cdot  D  }{ \nu_{\mathrm{air}} } \\
>     &= \frac{ 8\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  60\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) }{ 1.9{\color{gray}{47}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \\
>     &= \left(2{\color{gray}{.46}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.12}}}\right)\times 10^{4}
> \end{aligned}
> $$
>
> Churchill–Bernstein (Churchill and Bernstein, 1977):<sup>†</sup>
>
> $$
> \begin{aligned}
>   \overline{Nu}_{D} &=  0.3 +  \frac{   0.62  \cdot  {Re_{D}}^{\frac{ 1 }{ 2 }}   \cdot  {Pr_{\mathrm{air}}}^{\frac{ 1 }{ 3 }}  }{ {\left(1 + {\left(\frac{ 0.4 }{ Pr_{\mathrm{air}} }\right)}^{\frac{ 2 }{ 3 }}\right)}^{\frac{ 1 }{ 4 }} }  \cdot  {\left(1 + {\left(\frac{ Re_{D} }{ 282000 }\right)}^{\frac{ 5 }{ 8 }}\right)}^{\frac{ 4 }{ 5 }} \\
>     &= 0.3 +  \frac{   0.62  \cdot  {\left(2{\color{gray}{.46}}\times 10^{4} \right)}^{\frac{ 1 }{ 2 }}   \cdot  {0.7{\color{gray}{03}}}^{\frac{ 1 }{ 3 }}  }{ {\left(1 + {\left(\frac{ 0.4 }{ 0.7{\color{gray}{03}} }\right)}^{\frac{ 2 }{ 3 }}\right)}^{\frac{ 1 }{ 4 }} }  \cdot  {\left(1 + {\left(\frac{ 2{\color{gray}{.46}}\times 10^{4} }{ 282000 }\right)}^{\frac{ 5 }{ 8 }}\right)}^{\frac{ 4 }{ 5 }} \\
>     &= 8{\color{gray}{9.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.0}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 8.9_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $\overline{Nu}_ {D}$ is the average Nusselt number, $Re_{D}$ is the Reynolds number, and $Pr_{\mathrm{air}}$ is the Prandtl number. Properties at the film temperature, $T_{f} = (T_{s} + T_{\infty})/2$.
>
> $$
> \begin{aligned}
>   \overline{h} &=  \frac{  \overline{Nu}_{D}  \cdot  k_{\mathrm{air}}  }{ D } \\
>     &= \frac{  8{\color{gray}{9.2}}  \cdot  0.02{\color{gray}{92}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 60\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(4{\color{gray}{3.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.4}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 4.3_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {q}' &=     \overline{h}  \cdot  \pi   \cdot  D   \cdot  \left(  T_{s} - T_{\infty}  \right) \\
>     &= 4{\color{gray}{3.4}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot   3.1416    \cdot  60\ \mathrm{mm}   \cdot  \left(  120\ \mathrm{{}^{\circ}C} - 10\ \mathrm{{}^{\circ}C}  \right) \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= \left(8{\color{gray}{99}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 28}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 90_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{W}}{\mathrm{m}}
> \end{aligned}
> $$
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Churchill–Bernstein: ±10 % (Lienhard V and Lienhard IV, 2024, p. 392).</small>
<!-- kj:end -->

The Reynolds number is in the tens of thousands: the boundary layer on the front of the pipe is laminar and separates near the widest point. The line over the correlation names its source, and its footnote says how closely it fits the data at this Reynolds number, which is why the heat rate is shown with an uncertainty.

## Where to go from here

- The same boundary-layer ideas inside a tube, where the layers meet and fill it: [Internal forced convection](internal-convection.md).
- When nothing drives the flow but the heating itself: [Free and mixed convection](free-convection.md).
- The drag on the same shapes, from the same boundary layers: [External flow](../../fluids/theory/external-flow.md) in fluid mechanics.
