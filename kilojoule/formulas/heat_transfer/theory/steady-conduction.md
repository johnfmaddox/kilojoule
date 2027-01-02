---
title: Steady conduction
summary: Conduction that doesn't change with time, in one direction, through plane, cylindrical and spherical walls, across joints and in solids that generate heat. Thermal resistances turn most of these problems into a circuit.
builds_on: [fouriers-law, thermal-resistance, contact-resistance, heat-generation, steady-state, convection-coefficient]
---

# Steady conduction

## Two statements hold all of it

Conduction is heat transfer through a material that isn't moving: each part passes energy to the cooler part next to it. [Fourier's law](../../concepts/fouriers-law.md) gives the rate. The heat flux, in W/m², is proportional to the temperature gradient, and the constant is the material's thermal conductivity $k$:

$$
q''_x = -k \frac{dT}{dx}
$$

The second statement is an energy balance. In [steady state](../../concepts/steady-state.md) no temperature changes with time, so no energy is being stored: whatever heat enters a layer of the material leaves it. This page is about conduction in one direction, where the temperature depends on one coordinate only: $x$ through a flat wall, or the radius $r$ in a tube or a spherical shell.

## A wall is a resistance

Take a plane wall with no heat generated in it. The same heat rate $q$ crosses every plane, and every plane has the same area, so the gradient is the same everywhere and the temperature falls in a straight line from $T_1$ to $T_2$. In a cylindrical or spherical wall the same $q$ crosses an area that grows with the radius. The gradient flattens outward, and the temperature follows $\ln r$ in a cylinder and $1/r$ in a sphere.

![A plane wall, a cylindrical wall and a spherical wall, each with its two surfaces at different temperatures](../figures/conduction_walls.svg)

In all three the heat rate is proportional to the temperature difference. The ratio is the wall's [thermal resistance](../../concepts/thermal-resistance.md) $R_t$, in K/W: $q = (T_1 - T_2)/R_t$, with $R_t = L/(kA)$ for a plane wall of thickness $L$ and area $A$.

## Resistances make a circuit

A real wall has layers, a fluid on each side and joints between its parts. Each is a resistance: $L/(kA)$ for a layer, $1/(hA)$ for convection at a surface with a [convection coefficient](../../concepts/convection-coefficient.md) $h$, and a [contact resistance](../../concepts/contact-resistance.md) where two solids meet. The same heat passes through all of them in turn, so they add. For one layer between two fluids:

$$
q = \frac{T_{\infty,1} - T_{\infty,2}}{R_\mathrm{tot}} \qquad R_\mathrm{tot} = \frac{1}{h_1 A} + \frac{L}{kA} + \frac{1}{h_2 A}
$$

With $q$ known, the temperature at any point is the temperature at one end less $q$ times the resistance up to that point. The largest resistance controls the heat rate, so that's the one worth changing. There's one surprise. Insulation on a thin wire or a small tube adds conduction resistance, but it also adds outer surface. Until its outer radius passes a [critical radius](../critical_insulation_radius.toml), the insulation's $k$ over the $h$ on its surface, more insulation means more heat loss.

## Heat generated inside

An electric current, a chemical reaction or nuclear fission releases heat inside a solid. This is [heat generation](../../concepts/heat-generation.md), $\dot{q}$ in W/m³. Now the heat rate isn't the same through every plane. Each layer adds its share, and the flux grows toward the cooled surface, so one resistance can't stand for the solid. The temperature profile is a parabola with its peak where no heat crosses: the midplane of a wall cooled on both faces, the axis of a rod, the center of a sphere.

Such a problem goes in two steps. All the heat generated must leave through the surface, and that balance gives the surface temperature without the solid's $k$. The profile inside then gives how far the peak is above it.

## Conductivity that has to be modeled

Some materials have no single tabulated $k$. A composite, a packed powder or a liquid filled with particles conducts as a mixture, and its effective conductivity lies between two bounds: the two materials as layers along the heat flow, and as layers across it. Where it falls between them depends on which material is continuous.

![Four mixtures of two materials: layers along the heat flow, layers across it, spheres in a matrix, and mixed grains](../figures/composite_media.svg)

Two other cases are on this page. In a solid, electrons and vibrations of the atoms carry the heat, and a film not much thicker than the distance they travel between collisions conducts less well than the bulk material. And in living tissue the blood carries heat away all through the volume, which the bioheat equation describes.

## Choosing a formula

| Your problem | Start with | Also |
|---|---|---|
| The flux from a known temperature gradient | [Fourier's law](../fourier_law.toml) | |
| A wall with both surface temperatures known | [Wall conduction heat rate](../wall_conduction_heat_rate.toml) | the temperature inside a [plane wall](../plane_wall_temperature.toml) or a [cylindrical or spherical one](../radial_wall_temperature.toml) |
| Layers, fluids and joints in series | [Wall conduction resistance](../wall_conduction_resistance.toml) for each layer, then [Heat rate across a thermal resistance](../resistance_heat_rate.toml) | [convection resistance](../convection_resistance.toml), [contact resistance](../contact_resistance.toml) |
| A joint whose resistance wasn't measured | [Contact conductance of rough surfaces](../contact_conductance.toml) | [gap conductance](../gap_conductance.toml), [asperity slope](../asperity_slope.toml) |
| Insulation on a wire or a small tube | [Critical insulation radius](../critical_insulation_radius.toml) | |
| A solid with heat generation | [Surface temperature with heat generation](../generation_surface_temperature.toml) | the temperature inside a [plane wall](../plane_wall_generation_temperature.toml) or a [rod or sphere](../radial_generation_temperature.toml) |
| A composite, porous or filled material | [Parallel and series bounds](../effective_conductivity_bounds.toml) | [Maxwell](../maxwell_effective_conductivity.toml), [Bruggeman](../bruggeman_effective_conductivity.toml), [Hamilton and Crosser](../hamilton_crosser.toml), [geometric mean](../geometric_mean_conductivity.toml) |
| A very thin film | [Thermal conductivity of a thin film](../thin_film_conductivity.toml) | |
| Tissue with blood flowing through it | [Bioheat equation, temperature](../bioheat_temperature.toml) | its [surface heat flux](../bioheat_surface_heat_flux.toml), [equilibrium temperature](../bioheat_equilibrium_temperature.toml) and [perfusion parameter](../bioheat_perfusion_parameter.toml) |

These formulas take $k$ as constant, so look it up at the mean temperature of its layer. A cylindrical wall's resistance takes its two radii, and the convection resistance at its surface takes that surface's area, $2\pi r L$. A contact resistance is tabulated for a unit of area: divide it by the joint's area. And a resistance stands only for a layer with no heat generation and heat flowing one way. Where the heat spreads sideways, as around a buried pipe, the wall formulas don't apply.

## Example: an insulated hot-water pipe

A copper pipe carries water at 60 °C through a basement where the air is at 20 °C. The pipe is 28 mm in outside diameter with a 1 mm wall, and it's covered with a 20 mm sleeve of sponge rubber, the foam sold as pipe insulation. On the outside of the sleeve the coefficient for convection and radiation together is 8 W/m²·K. Take the pipe's inner surface to be at the water's temperature. How much heat does each metre of pipe lose, and how warm is the outside of the sleeve?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
copper = kj.solid.Properties("copper")
foam = kj.solid.Properties("sponge rubber")
r_1 = Quantity(13, "mm")
r_2 = Quantity(14, "mm")
r_3 = Quantity(34, "mm")
L_pipe = Quantity(1, "m")
T_1 = Quantity(60, "degC")
T_inf = Quantity(20, "degC")
T_ins = Quantity(42, "degC")
h_o = Quantity(8, "W/m^2/K")
```

Three resistances are in series: the copper wall, the insulation, and convection and radiation from the outer surface. Each conductivity is looked up at its layer's temperature. For the insulation that's 42 °C, a first estimate of its mean temperature, to be checked against the result.

```python
%%kilojoule
k_cu = copper.k(T_1)
k_ins = foam.k(T_ins)
R_pipe = kj.formulas.wall_conduction_resistance(k=k_cu, L=L_pipe, r_1=r_1, r_2=r_2, geometry="cylindrical wall")
R_ins = kj.formulas.wall_conduction_resistance(k=k_ins, L=L_pipe, r_1=r_2, r_2=r_3, geometry="cylindrical wall")
R_conv = kj.formulas.convection_resistance(h=h_o, A_s=2*pi*r_3*L_pipe)
R_tot = R_pipe + R_ins + R_conv
q_loss = kj.formulas.resistance_heat_rate(T_1=T_1, T_2=T_inf, R_tot=R_tot).to("W")
T_3 = (T_inf + q_loss*R_conv).to("degC")
r_cr = kj.formulas.critical_insulation_radius(k=k_ins, h=h_o, geometry="cylindrical wall").to("mm")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   k_{\mathrm{cu}} &=  \underset{ \mathrm{copper} }{ k }\left( T_{1} \right)  = \underset{ \mathrm{copper} }{ k }\left( 60\ \mathrm{{}^{\circ}C} \right) = \left(3{\color{gray}{95}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 12}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   k_{\mathrm{ins}} &=  \underset{ \mathrm{foam} }{ k }\left( T_{\mathrm{ins}} \right)  = \underset{ \mathrm{foam} }{ k }\left( 42\ \mathrm{{}^{\circ}C} \right) = \left(0.03{\color{gray}{63}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0036}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
>
> Wall conduction resistance (Carslaw and Jaeger, 1959), for geometry = cylindrical wall:
>
> $$
> \begin{aligned}
>   R_{\mathrm{pipe}} &=  \frac{ \mathrm{ ln }\left( \frac{ r_{2} }{ r_{1} } \right) }{    2  \cdot  \pi   \cdot  L_{\mathrm{pipe}}   \cdot  k_{\mathrm{cu}}  } \\
>     &= \frac{ \mathrm{ ln }\left( \frac{ 14\ \mathrm{mm} }{ 13\ \mathrm{mm} } \right) }{    2  \cdot   3.1416    \cdot  1\ \mathrm{m}   \cdot  3{\color{gray}{95}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  } \\
>     &= \left(2.9{\color{gray}{83}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.090}}}\right)\times 10^{-5}\ \frac{\mathrm{K}}{\mathrm{W}}
> \end{aligned}
> $$
>
> where $R_{\mathrm{pipe}}$ is the conduction resistance of the wall, $r_{2}$ is the outer radius, $r_{1}$ is the inner radius, $L_{\mathrm{pipe}}$ is the thickness of a plane wall; length of a cylindrical wall, and $k_{\mathrm{cu}}$ is the thermal conductivity. Resistances in series add; in parallel their reciprocals add. `resistance_heat_rate` gives the heat rate across them.
>
> Wall conduction resistance (Carslaw and Jaeger, 1959), for geometry = cylindrical wall:
>
> $$
> \begin{aligned}
>   R_{\mathrm{ins}} &=  \frac{ \mathrm{ ln }\left( \frac{ r_{3} }{ r_{2} } \right) }{    2  \cdot  \pi   \cdot  L_{\mathrm{pipe}}   \cdot  k_{\mathrm{ins}}  } \\
>     &= \frac{ \mathrm{ ln }\left( \frac{ 34\ \mathrm{mm} }{ 14\ \mathrm{mm} } \right) }{    2  \cdot   3.1416    \cdot  1\ \mathrm{m}   \cdot  0.03{\color{gray}{63}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  } \\
>     &= \left(3{\color{gray}{.89}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.39}}}\right)\ \frac{\mathrm{K}}{\mathrm{W}}
> \end{aligned}
> $$
>
> where $R_{\mathrm{ins}}$ is the conduction resistance of the wall, $r_{3}$ is the outer radius, $r_{2}$ is the inner radius, and $k_{\mathrm{ins}}$ is the thermal conductivity. Resistances in series add; in parallel their reciprocals add. `resistance_heat_rate` gives the heat rate across them.
>
> Convection resistance:
>
> $$
> \begin{aligned}
>   R_{\mathrm{conv}} &=  \frac{ 1 }{  h_{o}  \cdot     2  \cdot  \pi   \cdot  r_{3}   \cdot  L_{\mathrm{pipe}}   } \\
>     &= \frac{ 1 }{  8\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot     2  \cdot   3.1416    \cdot  34\ \mathrm{mm}   \cdot  1\ \mathrm{m}   } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= 0.58513\ \frac{\mathrm{K}}{\mathrm{W}}
> \end{aligned}
> $$
>
> where $h_{o}$ is the convection heat transfer coefficient. Radiation from the surface is a resistance $1/(h_{r}\thinspace A_{s})$ in parallel with it.
>
> $$
> \begin{aligned}
>   R_{\mathrm{tot}} &=  R_{\mathrm{pipe}} + R_{\mathrm{ins}} + R_{\mathrm{conv}} \\
>     &= 2.9{\color{gray}{83}}\times 10^{-5}\ \frac{\mathrm{K}}{\mathrm{W}} + 3{\color{gray}{.89}}\ \frac{\mathrm{K}}{\mathrm{W}} + 0.58513\ \frac{\mathrm{K}}{\mathrm{W}} \\
>     &= \left(4{\color{gray}{.47}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.39}}}\right)\ \frac{\mathrm{K}}{\mathrm{W}}
> \end{aligned}
> $$
>
> Heat rate across a thermal resistance:
>
> $$
> \begin{aligned}
>   q_{\mathrm{loss}} &=  \frac{  T_{1} - T_{\infty}  }{ R_{\mathrm{tot}} } \\
>     &= \frac{  60\ \mathrm{{}^{\circ}C} - 20\ \mathrm{{}^{\circ}C}  }{ 4{\color{gray}{.47}}\ \frac{\mathrm{K}}{\mathrm{W}} } \\
>     &= \left(8{\color{gray}{.95}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.79}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{\mathrm{loss}}$ is the heat rate from $T_{1}$ to $T_{2}$, $T_{1}$ is the temperature at one end of the resistance, $T_{\infty}$ is the temperature at the other end, and $R_{\mathrm{tot}}$ is the total thermal resistance between them. For resistances in series $R_\mathrm{tot}$ is their sum; for a wall with fluids on both sides, $T_{1}$ and $T_{2}$ are the fluid temperatures. $1/R_\mathrm{tot} = U\thinspace A$.
>
> $$
> \begin{aligned}
>   T_{3} &=  T_{\infty} +  q_{\mathrm{loss}}  \cdot  R_{\mathrm{conv}} \\
>     &= 20\ \mathrm{{}^{\circ}C} +  8{\color{gray}{.95}}\ \mathrm{W}  \cdot  0.58513\ \frac{\mathrm{K}}{\mathrm{W}} \\
>     &= \left(25{\color{gray}{.23}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.46}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> Critical insulation radius (Carslaw and Jaeger, 1959), for geometry = cylindrical wall:
>
> $$
> \begin{aligned}
>   r_{\mathrm{cr}} &=  \frac{ k_{\mathrm{ins}} }{ h_{o} } \\
>     &= \frac{ 0.03{\color{gray}{63}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)} }{ 8\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(4{\color{gray}{.54}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.45}}}\right)\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $r_{\mathrm{cr}}$ is the critical outer radius of the insulation, $k_{\mathrm{ins}}$ is the thermal conductivity of the insulation, and $h_{o}$ is the convection coefficient on the outer surface. Insulation on a tube smaller than $r_\mathrm{cr}$ increases the heat rate until its outer radius passes $r_\mathrm{cr}$; for typical insulation in air $r_\mathrm{cr}$ is a few millimeters.
<!-- kj:end -->

Each metre of pipe loses about 9 W, and the outside of the sleeve is at 25 °C, which puts the insulation's mean temperature close to the 42 °C assumed. The insulation is 87 percent of the total resistance, and the copper wall, a hundred thousand times smaller, could have been left out. The critical radius is less than the pipe's own 14 mm, so insulation lowers the loss here from its first millimetre: without the sleeve, and with the same coefficient on the bare pipe, the circuit gives 28 W. The uncertainty on the heat rate comes from the foam's conductivity.

## Where to go from here

- Adding surface to lower the convection resistance: [Fins](fins.md).
- Heat that spreads in more than one direction, around a buried pipe or under a small source: [Conduction in two and three dimensions](multidimensional-conduction.md).
- What happens before the steady state is reached: [Transient conduction](transient-conduction.md).
- Where the conductivities come from: [Heat-transfer properties](../../../../docs/heat-transfer-properties.md).
