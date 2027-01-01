---
title: Transient conduction
summary: Conduction while temperatures are still changing. Bodies that heat or cool as one lump, walls, cylinders and spheres with temperature differences inside them, thick bodies that respond only near the surface, periodic heating, and melting and freezing.
builds_on: [biot-number, fourier-number, lumped-capacitance, semi-infinite-solid, thermal-diffusivity, melting-and-freezing, steady-state]
---

# Transient conduction

## Two questions, two numbers

A solid at one temperature, $T_i$, is suddenly put into a fluid at another, $T_\infty$. From then on its temperature changes with time, and perhaps from place to place inside it, until it reaches the fluid's. Two questions sort out every problem of this kind.

How uneven is the temperature inside the solid? The [Biot number](../../concepts/biot-number.md) answers: $\mathrm{Bi} = hL/k$, the resistance to conduction inside the solid over the resistance to convection at its surface. $h$ is the convection coefficient, $k$ the solid's conductivity and $L$ a length that measures its size. And how far along is the process? The [Fourier number](../../concepts/fourier-number.md) answers: $\mathrm{Fo} = \alpha t/L^2$, the time $t$ set against the time heat takes to diffuse across the solid, where $\alpha$ is its [thermal diffusivity](../../concepts/thermal-diffusivity.md).

![A plane wall of thickness 2L, a long cylinder and a sphere of radius r_o, each in a fluid at T_inf](../figures/symmetric_solids.svg)

The solutions are written for the fraction of the first temperature difference that remains, $\theta^* = (T - T_\infty)/(T_i - T_\infty)$, which starts at 1 and ends at 0.

## A small Biot number: one temperature

Below a Biot number of about 0.1, conduction inside the solid keeps up easily, and at each moment the solid is practically at one temperature. This is the [lumped capacitance](../../concepts/lumped-capacitance.md) approximation. An energy balance on the whole solid gives an exponential,

$$
\theta^* = e^{-t/\tau_t} \qquad \tau_t = \frac{\rho V c_p}{hA_s}
$$

The time constant $\tau_t$ is the energy the solid stores for each degree, its density $\rho$ times its volume $V$ times its specific heat $c_p$, times the resistance to convection at its surface of area $A_s$. The shape doesn't matter, only the volume and the surface area, and the length in the Biot number for this test is $V/A_s$. The same balance extends to a surface that radiates, a coefficient that changes with temperature, and heat generated in the solid.

## A larger Biot number: the inside lags

When the Biot number isn't small, the surface runs ahead of the center, and the temperature depends on position as well as time. For a plane wall, a long cylinder and a sphere the exact solution is an infinite series whose terms die away one after another. Once the Fourier number passes about 0.2, only the first is left. At the midplane or the center it's

$$
\theta^*_o = C_1 e^{-\zeta_1^2 \mathrm{Fo}}
$$

where $\zeta_1$ and $C_1$ depend only on the Biot number and the shape, and a factor that depends on position gives the temperature anywhere else. Here the length in both numbers is the wall's half-thickness $L$ or the radius $r_o$. A short cylinder, a bar or a brick cools through more than one pair of faces, and its $\theta^*$ is the product of the solutions for each direction.

## Early times and thick bodies

While the Fourier number is below about 0.2, the change at the surface hasn't reached the middle, and the body's thickness can't matter yet. The body behaves as a [semi-infinite solid](../../concepts/semi-infinite-solid.md), with one surface and no end to its depth. Depth $x$ and time then count only in the combination $x/(2\sqrt{\alpha t})$, and the solutions are written with the error function. The change has got in to a depth of about $2.3\sqrt{\alpha t}$, and the heat flux into a surface held at a fixed temperature falls as $1/\sqrt{t}$.

![A semi-infinite solid at T_i whose surface is suddenly held at a temperature, given a heat flux, or exposed to a fluid](../figures/semi_infinite_solid.svg)

The same picture covers two bodies brought into contact, whose interface goes at once to a temperature set by the thermal effusivity $\sqrt{k\rho c_p}$ of each, and a surface heated and cooled in a cycle, which is felt only down to a depth that grows with the square root of the cycle's period.

## Melting and freezing

Cool the surface of a liquid below its melting temperature, and a solid layer grows from it. The front between solid and liquid can advance only as fast as the latent heat released there is conducted away through the layer, so the layer's own thickness slows it. The Stefan number, $c_p \Delta T/h_{sf}$, compares the heat taken out of the layer in cooling it below the melting temperature with the latent heat $h_{sf}$. Under a surface held at a fixed temperature the thickness grows as $\sqrt{t}$, as a penetration depth does, and when the Stefan number is small a balance of latent heat against steady conduction through the layer is all it takes. [Melting and freezing](../../concepts/melting-and-freezing.md) has the details.

## Choosing a formula

| Your problem | Start with | Also |
|---|---|---|
| A body with a Biot number below 0.1 | [Lumped capacitance, temperature](../lumped_capacitance_temperature.toml) | its [time constant](../lumped_time_constant.toml) and [heat transferred](../lumped_capacitance_heat_transfer.toml); with [radiation](../lumped_radiation_time.toml), a [coefficient that varies](../variable_h_lumped_temperature.toml), or [surface heating and generation](../general_lumped_temperature.toml) |
| A plane wall, long cylinder or sphere, at a Fourier number above 0.2 | [First eigenvalue](../one_term_eigenvalue.toml), then [center temperature](../one_term_center_temperature.toml) | the [temperature elsewhere](../one_term_temperature.toml), the [heat transferred](../one_term_heat_transfer.toml) |
| The same at any time | [Exact series, temperature](../exact_series_temperature.toml) | [heat transferred](../exact_series_heat_transfer.toml) |
| A short cylinder, a bar or a brick | [Product solution](../product_solution_temperature.toml) | |
| A thick body, or any body early on | [Semi-infinite solid, temperature](../semi_infinite_solid_temperature.toml) | its [surface heat flux](../semi_infinite_surface_heat_flux.toml) and [penetration depth](../penetration_depth.toml); a [surface temperature that rises steadily](../semi_infinite_ramp_temperature.toml), an [energy pulse](../semi_infinite_energy_pulse_temperature.toml), a [spherical cavity](../spherical_cavity_temperature.toml) |
| Two bodies brought into contact | [Contact temperature](../contact_temperature.toml) | [Thermal effusivity](../thermal_effusivity.toml) |
| A surface heated and cooled in a cycle | [Periodic heating, temperature](../periodic_heating_temperature.toml) | its [surface heat flux](../periodic_heating_surface_heat_flux.toml); a [periodic heat flux](../periodic_flux_temperature.toml) |
| The heat flux at a surface over the whole process | [Constant surface temperature or heat flux](../transient_surface_heat_flux.toml) | |
| A layer that freezes or melts | [Stefan number](../stefan_number.toml), [growth constant](../stefan_growth_constant.toml), then the [front's position](../phase_change_front.toml) | the [Neumann solution](../neumann_growth_constant.toml); the [quasi-steady time](../quasi_steady_phase_change_time.toml) with convection at the surface |
| Any other shape | [Finite-difference node, transient](../finite_difference_node_transient.toml) | [Conduction on a grid](../../../../docs/conduction.md) |

The length in the Biot number isn't the same everywhere: $V/A_s$ to test whether a body can be lumped, the half-thickness or the radius in the one-term and series solutions. A wall insulated on one face is half of a wall twice as thick. Check that the Fourier number is above 0.2 before trusting a one-term result. All of these take constant properties, a constant $h$ and a fluid temperature that changes once and stays, so look the properties up at a temperature in the middle of the process.

## Example: quenching a steel shaft

A long shaft of 304 stainless steel, 100 mm in diameter, comes out of a furnace at 400 °C and goes into an oil bath at 50 °C, where the convection coefficient is 500 W/m²·K. What are the temperatures on its axis and at its surface after 5 minutes?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
steel = kj.solid.Properties("stainless steel 304")
r_o = Quantity(50, "mm")
r_axis = Quantity(0, "mm")
T_i = Quantity(400, "degC")
T_inf = Quantity(50, "degC")
T_mean = Quantity(225, "degC")
h_bar = Quantity(500, "W/m^2/K")
t_q = Quantity(300, "s")
```

The Biot number decides the method, and the Fourier number says whether one term of the series is enough. The same one-term formula then gives the temperature at both radii. The steel's properties are taken at 225 °C, midway between the two temperatures.

```python
%%kilojoule
k_st = steel.k(T_mean)
alpha_st = steel.alpha(T_mean)
Bi = kj.formulas.biot_number(h=h_bar, L_c=r_o, k=k_st)
Fo = kj.formulas.fourier_number(alpha=alpha_st, t=t_q, L_c=r_o)
zeta_1 = kj.formulas.one_term_eigenvalue(Bi=Bi, geometry="cylinder")
T_axis = kj.formulas.one_term_temperature(zeta_1=zeta_1, Fo=Fo, r=r_axis, r_o=r_o, T_i=T_i, T_inf=T_inf, geometry="cylinder").to("degC")
T_surface = kj.formulas.one_term_temperature(zeta_1=zeta_1, Fo=Fo, r=r_o, r_o=r_o, T_i=T_i, T_inf=T_inf, geometry="cylinder").to("degC")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   k_{\mathrm{st}} &=  \underset{ \mathrm{steel} }{ k }\left( T_{\mathrm{mean}} \right)  = \underset{ \mathrm{steel} }{ k }\left( 225\ \mathrm{{}^{\circ}C} \right) = \left(18{\color{gray}{.37}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.73}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \alpha_{\mathrm{st}} &=  \underset{ \mathrm{steel} }{ \alpha }\left( T_{\mathrm{mean}} \right)  = \underset{ \mathrm{steel} }{ \alpha }\left( 225\ \mathrm{{}^{\circ}C} \right) = \left(4{\color{gray}{.42}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.29}}}\right)\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Biot number:
>
> $$
> \begin{aligned}
>   Bi &=  \frac{  \overline{h}  \cdot  r_{o}  }{ k_{\mathrm{st}} } \\
>     &= \frac{  500\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  50\ \mathrm{mm}  }{ 18{\color{gray}{.37}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)} } \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= 1.3{\color{gray}{61}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.055}}}
> \end{aligned}
> $$
>
> where $\overline{h}$ is the convection coefficient, $r_{o}$ is the characteristic length, and $k_{\mathrm{st}}$ is the thermal conductivity of the solid. For the lumped capacitance method $L_{c} = V/A_{s}$, and the method holds when $\mathrm{Bi} < 0.1$. For the one-term solutions $L_{c}$ is the half-thickness $L$ of a plane wall or the radius $r_{o}$ of a cylinder or sphere.
>
> Fourier number:
>
> $$
> \begin{aligned}
>   Fo &=  \frac{  \alpha_{\mathrm{st}}  \cdot  t_{q}  }{ {r_{o}}^{2} } \\
>     &= \frac{  4{\color{gray}{.42}}\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}  \cdot  300\ \mathrm{s}  }{ {\left(50\ \mathrm{mm} \right)}^{2} } \cdot \left( \frac{ 10^{6}\ \mathrm{mm}^{2} }{ 1\ \mathrm{m}^{2} } \right) \\
>     &= 0.5{\color{gray}{30}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.034}}}
> \end{aligned}
> $$
>
> where $\alpha_{\mathrm{st}}$ is the thermal diffusivity and $t_{q}$ is the time. The one-term solutions hold for $\mathrm{Fo} > 0.2$, with $L_{c}$ the half-thickness of a plane wall or the radius of a cylinder or sphere.
>
> One-term solution, first eigenvalue (Carslaw and Jaeger, 1959; Schneider, 1955):
>
> $$
> \begin{aligned}
>   \zeta_{1} &=  \mathrm{ \underset{ formulas }{ \verb!one_term_eigenvalue! } }\left( \mathrm{ Bi } = Bi, \mathrm{ geometry } = cylinder \right)  = \mathrm{ \underset{ formulas }{ \verb!one_term_eigenvalue! } }\left( \mathrm{ Bi } = 1.3{\color{gray}{61}}, \mathrm{ geometry } = cylinder \right) = 1.4{\color{gray}{08}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.020}}}
> \end{aligned}
> $$
>
> where $\zeta_{1}$ is the first eigenvalue; $Bi$ is the Biot number, $h\thinspace L/k$ or $h\thinspace r_{o}/k$; and $\zeta_1  \cdot  J_{1}\left( \zeta_1 \right) = \mathrm{Bi}  \cdot  J_{0}\left( \zeta_1 \right)$ for geometry = cylinder. $\zeta_1$ rises from 0 at $\mathrm{Bi} = 0$ to $\pi/2$ (plane wall), 2.4048 (cylinder) or $\pi$ (sphere) as $\mathrm{Bi}$ grows without bound. The equations are $\zeta_1\thinspace\tan(\zeta_1) = \mathrm{Bi}$, $\zeta_1\thinspace J_{1}(\zeta_1)/J_{0}(\zeta_1) = \mathrm{Bi}$ and $1 - \zeta_1\thinspace\cot(\zeta_1) = \mathrm{Bi}$, rearranged so they have no poles.
>
> One-term solution, temperature (Carslaw and Jaeger, 1959; Schneider, 1955), for geometry = cylinder:
>
> $$
> \begin{aligned}
>   T_{\mathrm{axis}} &=  T_{\infty} +    \left(  T_{i} - T_{\infty}  \right)  \cdot  \frac{  \frac{ 2 }{ \zeta_{1} }  \cdot  J_{1}\left( \zeta_{1} \right)  }{ {J_{0}\left( \zeta_{1} \right)}^{2} + {J_{1}\left( \zeta_{1} \right)}^{2} }   \cdot  \mathrm{ exp }\left(  -{\zeta_{1}}^{2}  \cdot  Fo  \right)   \cdot  J_{0}\left( \frac{  \zeta_{1}  \cdot  r_{\mathrm{axis}}  }{ r_{o} } \right) \\
>     &= 50\ \mathrm{{}^{\circ}C} +    \left(  400\ \mathrm{{}^{\circ}C} - 50\ \mathrm{{}^{\circ}C}  \right)  \cdot  \frac{  \frac{ 2 }{ 1.4{\color{gray}{08}} }  \cdot  J_{1}\left( 1.4{\color{gray}{08}} \right)  }{ {J_{0}\left( 1.4{\color{gray}{08}} \right)}^{2} + {J_{1}\left( 1.4{\color{gray}{08}} \right)}^{2} }   \cdot  \mathrm{ exp }\left(  -\left( {1.4{\color{gray}{08}}}^{2} \right)  \cdot  0.5{\color{gray}{30}}  \right)   \cdot  J_{0}\left( \frac{  1.4{\color{gray}{08}}  \cdot  0\ \mathrm{mm}  }{ 50\ \mathrm{mm} } \right) \\
>     &= \left(20{\color{gray}{4.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.7}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> where $T_{\mathrm{axis}}$ is the temperature at $x$ (or $r$) and time $t$; $T_{\infty}$ is the fluid temperature; $T_{i}$ is the initial temperature; $\zeta_{1}$ is the first eigenvalue, from $\mathrm{Bi}$; $Fo$ is the Fourier number, $\alpha\thinspace t/L^{2}$ or $\alpha\thinspace t/r_{o}^{2}$; $r_{o}$ is the radius of the cylinder or sphere; and $r_{\mathrm{axis}}$ is the distance from the center (the axis of a cylinder). At the center of a sphere ($r = 0$) $\sin(\zeta_1\thinspace r/r_{o})/(\zeta_1\thinspace r/r_{o})$ is 1: use `one_term_center_temperature` there.
>
> One-term solution, temperature (Carslaw and Jaeger, 1959; Schneider, 1955), for geometry = cylinder:
>
> $$
> \begin{aligned}
>   T_{\mathrm{surface}} &=  T_{\infty} +    \left(  T_{i} - T_{\infty}  \right)  \cdot  \frac{  \frac{ 2 }{ \zeta_{1} }  \cdot  J_{1}\left( \zeta_{1} \right)  }{ {J_{0}\left( \zeta_{1} \right)}^{2} + {J_{1}\left( \zeta_{1} \right)}^{2} }   \cdot  \mathrm{ exp }\left(  -{\zeta_{1}}^{2}  \cdot  Fo  \right)   \cdot  J_{0}\left( \frac{  \zeta_{1}  \cdot  r_{o}  }{ r_{o} } \right) \\
>     &= 50\ \mathrm{{}^{\circ}C} +    \left(  400\ \mathrm{{}^{\circ}C} - 50\ \mathrm{{}^{\circ}C}  \right)  \cdot  \frac{  \frac{ 2 }{ 1.4{\color{gray}{08}} }  \cdot  J_{1}\left( 1.4{\color{gray}{08}} \right)  }{ {J_{0}\left( 1.4{\color{gray}{08}} \right)}^{2} + {J_{1}\left( 1.4{\color{gray}{08}} \right)}^{2} }   \cdot  \mathrm{ exp }\left(  -\left( {1.4{\color{gray}{08}}}^{2} \right)  \cdot  0.5{\color{gray}{30}}  \right)   \cdot  J_{0}\left( \frac{  1.4{\color{gray}{08}}  \cdot  50\ \mathrm{mm}  }{ 50\ \mathrm{mm} } \right) \\
>     &= \left(13{\color{gray}{6.8}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.7}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> where $T_{\mathrm{surface}}$ is the temperature at $x$ (or $r$) and time $t$, and $r_{o}$ is the distance from the center (the axis of a cylinder). At the center of a sphere ($r = 0$) $\sin(\zeta_1\thinspace r/r_{o})/(\zeta_1\thinspace r/r_{o})$ is 1: use `one_term_center_temperature` there.
<!-- kj:end -->

The Biot number is 1.4, far above 0.1. Conduction inside the steel is as much of a bottleneck as convection to the oil, and the shaft can't be lumped. The Fourier number, 0.53, is above 0.2, so one term of the series is enough. After 5 minutes the axis is at 204 °C and the surface at 137 °C. A lumped calculation would have put the whole shaft at 133 °C, colder than any part of it really is, because it lets heat reach the surface with no resistance on the way.

## Where to go from here

- What every transient ends as: [Steady conduction](steady-conduction.md).
- Shapes with no exact solution, marched in time on a grid: [Conduction on a grid](../../../../docs/conduction.md).
- The same equation with concentration in place of temperature: [Diffusion](../../mass_transfer/theory/diffusion.md) in mass transfer.
