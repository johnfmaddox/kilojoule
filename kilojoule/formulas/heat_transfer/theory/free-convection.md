---
title: Free and mixed convection
summary: Heat transfer when the fluid moves only because heating or cooling changes its density. Plates, cylinders, spheres, channels between plates and enclosed layers of fluid, and what to do when a forced flow is present as well.
builds_on: [forced-and-free-convection, rayleigh-number, buoyancy, boundary-layer, nusselt-number, film-temperature]
---

# Free and mixed convection

## A flow driven by buoyancy

![Free convection from a hot vertical plate in still fluid: the boundary layer thickens as it rises](../figures/vertical_plate_free_convection.svg)

In [free convection](../../concepts/forced-and-free-convection.md) nothing pushes the fluid. Air next to a hot plate warms, expands, and becomes lighter than the air around it, and [buoyancy](../../concepts/buoyancy.md) lifts it. Cooler air moves in to replace it, and a [boundary layer](../../concepts/boundary-layer.md) of rising fluid forms on the plate, thin at the bottom and thicker toward the top. The velocity in it is zero at the wall and zero again in the still fluid outside, with a peak in between. A cold plate does the same upside down. The formulas assume that the surrounding fluid is at rest, which they call quiescent: a draft from a door or a fan changes the answer.

## The Rayleigh number replaces the Reynolds number

No velocity is given, so no Reynolds number can be formed. The temperature difference drives the flow, and the group that measures how hard is the [Rayleigh number](../../concepts/rayleigh-number.md):

$$
\mathrm{Ra}_L = \frac{g \beta (T_s - T_\infty) L^3}{\nu \alpha}
$$

$g$ is the acceleration of gravity, $L$ a length that stands for the surface's size, $\nu$ the fluid's kinematic viscosity, $\alpha$ its thermal diffusivity and $\beta$ its thermal expansion coefficient, which for an ideal gas is one over the absolute temperature. Correlations give the [Nusselt number](../../concepts/nusselt-number.md) from $\mathrm{Ra}_ L$ and the [Prandtl number](../../concepts/prandtl-number.md). While the boundary layer is [laminar](../../concepts/laminar-and-turbulent-flow.md), the Nusselt number rises as $\mathrm{Ra}_ L^{1/4}$. On a vertical plate the layer turns turbulent where the Rayleigh number reaches about $10^9$, and beyond that the Nusselt number rises as $\mathrm{Ra}_ L^{1/3}$. Buoyant flows are slow, so the coefficients are small, and for a surface in air radiation is often as large as the convection.

## Which way the surface faces

![Free convection from a horizontal plate: a hot surface facing up sends a plume up from its middle, a hot surface facing down sends the fluid out past its edges](../figures/horizontal_plate_free_convection.svg)

Gravity gives free convection a direction, so the same plate transfers heat differently as it is turned. Above a hot plate facing up the warmed fluid breaks away as plumes, which carries heat off well. Under a hot plate facing down the light fluid is trapped against the surface and can only creep out to the edges, and the heat transfer is much poorer. A cold surface behaves as the mirror image: facing down, it acts like a hot one facing up. A tilted plate falls between, driven by the part of gravity that acts along it.

## Enclosures and channels

When the fluid is shut in between a hot wall and a cold one, it circulates, rising at one and sinking at the other. The Rayleigh number is then built on the gap between the walls and their temperature difference, and the Nusselt number compares the heat flow with pure conduction across the gap. A horizontal layer heated from below doesn't move at all until the Rayleigh number passes 1708, so its Nusselt number is 1 up to there. Heated from above, it never moves. Between vertical plates open at the top and bottom, such as the fins of a heat sink, the boundary layers of facing plates merge if the gap is small. Closer plates give more surface but less flow, and one spacing gives the most heat transfer.

## When a forced flow is present too

A fan doesn't switch gravity off. The ratio $\mathrm{Gr}_ L/\mathrm{Re}_ L^2$ compares the buoyancy with the forced flow: $\mathrm{Re}_ L$ is the forced flow's [Reynolds number](../../concepts/reynolds-number.md), and the [Grashof number](../grashof_number.toml) $\mathrm{Gr}_ L$ is the Rayleigh number over the Prandtl number. Much less than 1, buoyancy can be ignored, and much more than 1, the forced flow can. Near 1 both count, and the [mixed convection](../mixed_convection.toml) formula combines the forced and the free Nusselt numbers: it adds their cubes where buoyancy helps the flow or acts across it, and subtracts them where it opposes the flow.

## Choosing a formula

| The surface | Start with | Also |
|---|---|---|
| Vertical plate | [Churchill–Chu](../churchill_chu_vertical_plate.toml) | its [laminar form](../churchill_chu_vertical_plate_laminar.toml), the [power laws](../vertical_plate_free_convection.toml), [uniform heat flux](../isoflux_vertical_plate_temperature.toml) |
| Tilted plate | [Inclined plate](../inclined_plate_free_convection.toml) | |
| Horizontal plate, facing up or down | [Horizontal plate](../horizontal_plate_free_convection.toml) | |
| Long horizontal cylinder | [Churchill–Chu, cylinder](../churchill_chu_horizontal_cylinder.toml) | [Morgan](../morgan.toml) |
| Sphere | [Churchill, sphere](../churchill_sphere_free_convection.toml) | |
| Channel between vertical plates | [Bar-Cohen–Rohsenow](../bar_cohen_rohsenow.toml) | the [best spacing](../bar_cohen_rohsenow_spacing.toml), [Elenbaas](../elenbaas.toml), a [tilted channel](../azevedo_sparrow.toml) |
| Horizontal layer heated from below | [Globe–Dropkin](../globe_dropkin.toml) | |
| Vertical cavity, one side hot | [Catton](../catton_vertical_cavity.toml) | [MacGregor–Emery](../macgregor_emery_tall_cavity.toml) for tall cavities, and at [high Rayleigh numbers](../macgregor_emery_cavity.toml) |
| Tilted cavity | [Hollands](../hollands_inclined_cavity.toml) | [past the critical tilt](../inclined_cavity.toml), the [critical angle](../inclined_cavity_critical_angle.toml) |
| Gap between concentric cylinders or spheres | [Raithby–Hollands](../raithby_hollands_concentric.toml) | its [length scale](../raithby_hollands_length_scale.toml), the [heat rate across the gap](../concentric_gap_heat_rate.toml) |
| Forced flow as well | [Mixed convection](../mixed_convection.toml) | |

The length in the [Rayleigh number](../rayleigh_number.toml) differs from one formula to the next: a plate's height, a cylinder's diameter, a horizontal plate's area over its perimeter, an enclosure's gap. Properties are taken at the [film temperature](../../concepts/film-temperature.md), and a gas's $\beta$ is one over that temperature in kelvins. Most of these formulas are for a surface at a uniform temperature.

## Example: a steam pipe on a still day

A steam pipe 60 mm in diameter runs across a roof. Its surface is at 120 °C and the air is at 10 °C. On a day with no wind, how fast does each metre of pipe lose heat by convection?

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
p_atm = Quantity(1, "atm")
```

The properties come at the film temperature, and air's expansion coefficient is one over it. The Rayleigh number is built on the pipe's diameter. Churchill and Chu's correlation for a horizontal cylinder covers every Rayleigh number a pipe is likely to have.

```python
%%kilojoule
T_f = kj.formulas.film_temperature(T_s=T_s, T_inf=T_inf)
beta_air = (1/T_f).to("1/K")
nu_air = air.nu(T=T_f, p=p_atm)
alpha_air = air.alpha(T=T_f, p=p_atm)
k_air = air.k(T=T_f, p=p_atm)
Pr_air = air.Pr(T=T_f, p=p_atm)
Ra_D = kj.formulas.rayleigh_number(beta=beta_air, T_s=T_s, T_inf=T_inf, L=D, nu=nu_air, alpha=alpha_air)
Nubar_D = kj.formulas.churchill_chu_horizontal_cylinder(Ra_D=Ra_D, Pr=Pr_air)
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
>   \beta_{\mathrm{air}} &=  \frac{ 1 }{ T_{f} } \\
>     &= \frac{ 1 }{ 338.15\ \mathrm{K} } \\
>     &= 0.0029573\ \frac{1}{\mathrm{K}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \nu_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \nu }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \nu }\left( T = 338.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = \left(1.9{\color{gray}{47}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.097}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \alpha_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \alpha }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \alpha }\left( T = 338.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = \left(2{\color{gray}{.77}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.14}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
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
> Rayleigh number:
>
> $$
> \begin{aligned}
>   Ra_{D} &=  \frac{    g  \cdot  \beta_{\mathrm{air}}   \cdot   \left|  T_{s} - T_{\infty}  \right|   \cdot  {D}^{3}  }{  \nu_{\mathrm{air}}  \cdot  \alpha_{\mathrm{air}}  } \\
>     &= \frac{    9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  0.0029573\ \frac{1}{\mathrm{K}}   \cdot   \left|  120\ \mathrm{{}^{\circ}C} - 10\ \mathrm{{}^{\circ}C}  \right|   \cdot  {\left(60\ \mathrm{mm} \right)}^{3}  }{  1.9{\color{gray}{47}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}  \cdot  2{\color{gray}{.77}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}  } \cdot \left( \frac{ 1\ \mathrm{m}^{3} }{ 10^{9}\ \mathrm{mm}^{3} } \right) \\
>     &= \left(1.2{\color{gray}{77}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.091}}}\right)\times 10^{6}
> \end{aligned}
> $$
>
> where $\beta_{\mathrm{air}}$ is the volumetric thermal expansion coefficient, $T_{\infty}$ is the fluid temperature, $D$ is the characteristic length, $\nu_{\mathrm{air}}$ is the kinematic viscosity, and $\alpha_{\mathrm{air}}$ is the thermal diffusivity. Properties at the film temperature, $T_{f} = (T_{s} + T_{\infty})/2$. For an ideal gas $\beta = 1/T_{f}$, in absolute temperature.
>
> Churchill–Chu, horizontal cylinder (Churchill and Chu, 1975b):<sup>†</sup>
>
> $$
> \begin{aligned}
>   \overline{Nu}_{D} &=  {\left(0.6 + \frac{  0.387  \cdot  {Ra_{D}}^{\frac{ 1 }{ 6 }}  }{ {\left(1 + {\left(\frac{ 0.559 }{ Pr_{\mathrm{air}} }\right)}^{\frac{ 9 }{ 16 }}\right)}^{\frac{ 8 }{ 27 }} }\right)}^{2} \\
>     &= {\left(0.6 + \frac{  0.387  \cdot  {\left(1.2{\color{gray}{77}}\times 10^{6} \right)}^{\frac{ 1 }{ 6 }}  }{ {\left(1 + {\left(\frac{ 0.559 }{ 0.7{\color{gray}{03}} }\right)}^{\frac{ 9 }{ 16 }}\right)}^{\frac{ 8 }{ 27 }} }\right)}^{2} \\
>     &= 15{\color{gray}{.55}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.35}}}
> \end{aligned}
> $$
>
> where $\overline{Nu}_ {D}$ is the average Nusselt number and $Pr_{\mathrm{air}}$ is the Prandtl number. Properties at the film temperature, $T_{f} = (T_{s} + T_{\infty})/2$; the Rayleigh number uses the diameter $D$.
>
> $$
> \begin{aligned}
>   \overline{h} &=  \frac{  \overline{Nu}_{D}  \cdot  k_{\mathrm{air}}  }{ D } \\
>     &= \frac{  15{\color{gray}{.55}}  \cdot  0.02{\color{gray}{92}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 60\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(7{\color{gray}{.56}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.23}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {q}' &=     \overline{h}  \cdot  \pi   \cdot  D   \cdot  \left(  T_{s} - T_{\infty}  \right) \\
>     &= 7{\color{gray}{.56}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot   3.1416    \cdot  60\ \mathrm{mm}   \cdot  \left(  120\ \mathrm{{}^{\circ}C} - 10\ \mathrm{{}^{\circ}C}  \right) \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= \left(15{\color{gray}{6.8}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.8}}}\right)\ \frac{\mathrm{W}}{\mathrm{m}}
> \end{aligned}
> $$
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> No published uncertainty was found for Churchill–Chu, horizontal cylinder.</small>
<!-- kj:end -->

The coefficient is 7.6 W/m²·K, and each metre of pipe loses about 157 W. The example in [External forced convection](external-convection.md) has the same pipe in a wind of 8 m/s, where the coefficient is 43 W/m²·K and the loss nearly six times as large. With that wind $\mathrm{Gr}_ D/\mathrm{Re}_ D^2$ is about 0.003, so leaving buoyancy out there was right. In still air it is radiation that can't be left out: from a pipe with a dull surface at this temperature it is about as large as the convection, and the two add.

## Where to go from here

- The same pipe in a wind, and every other flow that something drives: [External forced convection](external-convection.md).
- Radiation, which for a surface in still air is usually as large as the free convection: [Radiation](radiation.md).
- Plates cooled from both sides by free convection, as the fins of a heat sink are: [Fins](fins.md).
