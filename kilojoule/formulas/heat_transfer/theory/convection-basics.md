---
title: Convection basics
summary: How heat passes between a surface and a fluid moving past it, and how every convection problem is set up. Newton's law of cooling defines the convection coefficient, dimensionless groups carry the correlations for it, and an analogy ties it to friction.
builds_on: [convection-coefficient, boundary-layer, forced-and-free-convection, nusselt-number, reynolds-number, prandtl-number, heat-and-momentum-analogy]
---

# Convection basics

## Conduction into a fluid that moves

Convection is heat transfer between a surface and a fluid moving past it. Two things happen together. Right at the surface the fluid is at rest, by the [no-slip condition](../../concepts/no-slip-condition.md), so heat crosses into it by conduction alone. A little further out the fluid is moving and carries that heat away with it, which is called advection. The motion keeps bringing fresh fluid close to the surface, so the temperature gradient there stays steep, and far more heat gets through than still fluid would conduct.

![A boundary layer growing along a flat plate, laminar at first and then turbulent](../figures/flat_plate.svg)

All of this happens in the thin [boundary layer](../../concepts/boundary-layer.md) against the surface, where the fluid's velocity and temperature change from the surface's values to the stream's. The thinner that layer, the faster the heat transfer.

## Newton's law of cooling

What goes on in the boundary layer is folded into one number, the [convection coefficient](../../concepts/convection-coefficient.md) $h$, in W/m²·K. [Newton's law of cooling](../newton_cooling.toml) defines it:

$$
q = h A_s (T_s - T_\infty)
$$

$q$ is the heat rate from a surface of area $A_s$ at temperature $T_s$ to a fluid at $T_\infty$. The law is a definition and not a law of nature: it moves the whole difficulty into finding $h$. Read as a temperature difference over a resistance, it also makes convection a [thermal resistance](../../concepts/thermal-resistance.md), the [convection resistance](../convection_resistance.toml) $1/(h A_s)$, which joins the conduction resistances of a wall in one circuit.

## What the coefficient depends on

$h$ isn't a property of the fluid. It depends on the fluid's properties, on how fast and in what manner the fluid moves, and on the shape and size of the surface. Three questions sort every problem, and each formula says which answers it is for. What drives the flow: a fan, a pump or the wind, which is [forced convection](../../concepts/forced-and-free-convection.md), or only the [buoyancy](../../concepts/buoyancy.md) of the heated fluid, which is free convection? Is the flow [laminar or turbulent](../../concepts/laminar-and-turbulent-flow.md)? And does the fluid pass over the outside of a body or through a passage, which is [external or internal flow](../../concepts/internal-and-external-flow.md)? Forced flow, turbulence and liquids give large coefficients. Free convection in a gas gives the smallest.

## The groups that correlations are written in

Measurements of $h$ are reported [without dimensions](../../concepts/dimensionless-groups.md), so that one curve serves every fluid, size and speed. The dimensionless coefficient is the Nusselt number, and it depends on the few other groups that describe the flow and the fluid:

| Group | Definition | What it says |
|---|---|---|
| [Nusselt number](../../concepts/nusselt-number.md) | $\mathrm{Nu}_ L = hL/k$ | the coefficient, against conduction through still fluid |
| [Reynolds number](../../concepts/reynolds-number.md) | $\mathrm{Re}_ L = VL/\nu$ | how hard a forced flow is driven, and whether it is turbulent |
| [Prandtl number](../../concepts/prandtl-number.md) | $\mathrm{Pr} = \nu/\alpha$ | the fluid: how fast it spreads momentum against heat |
| [Rayleigh number](../../concepts/rayleigh-number.md) | $\mathrm{Ra}_ L = g \beta \Delta T L^3/(\nu \alpha)$ | how hard buoyancy drives a free flow |
| [Peclet number](../../concepts/peclet-number.md) | $\mathrm{Pe}_ L = \mathrm{Re}_ L \mathrm{Pr}$ | heat carried by the flow, against heat conducted |
| [Stanton number](../../concepts/stanton-number.md) | $\mathrm{St} = h/(\rho V c_p)$ | the coefficient, against the heat the stream can carry |

In forced convection the Nusselt number is a function of the Reynolds and Prandtl numbers. In free convection the Rayleigh number takes the Reynolds number's place.

## Friction and heat transfer go together

The boundary layer that slows the fluid is the one that carries the heat, so a surface's friction and its heat transfer are linked. The [Chilton–Colburn analogy](../chilton_colburn_analogy.toml) states the link:

$$
\mathrm{St} \mathrm{Pr}^{2/3} = \frac{C_f}{2}
$$

$C_f$ is the friction coefficient, the shear stress at the wall divided by $\rho V^2/2$. The left side is the [Colburn j factor](../colburn_j_factor.toml), and with a Prandtl number of 1 the relation is the [Reynolds analogy](../reynolds_analogy.toml). A measured friction then gives a convection coefficient with no heat-transfer experiment at all. The [analogy](../../concepts/heat-and-momentum-analogy.md) holds where the drag is friction alone, as on a flat plate or in turbulent flow through a tube. It fails for a blunt body such as a cylinder, whose drag comes mostly from the pressure on it and not from friction.

## Choosing a formula

| You have | You want | Use |
|---|---|---|
| $h$, the area and both temperatures | the heat rate | [Newton's law of cooling](../newton_cooling.toml) |
| $h$ and the area | convection as a resistance in a circuit | [Convection resistance](../convection_resistance.toml) |
| the surface's and the fluid's temperatures | the temperature for the properties, in external flow and free convection | [Film temperature](../film_temperature.toml) |
| a Nusselt number from a correlation | $h$ | [Nusselt number](../nusselt_number.toml), solved for $h$ |
| a j factor, as data for compact heat exchangers and packed beds give | $h$ | [Colburn j factor](../colburn_j_factor.toml) or [Stanton number](../stanton_number.toml) |
| a friction coefficient | $h$ | [Chilton–Colburn analogy](../chilton_colburn_analogy.toml), or the [Reynolds analogy](../reynolds_analogy.toml) when Pr is near 1 |
| the fluid's properties | its Prandtl or Peclet number | [Prandtl number](../prandtl_number.toml), [Peclet number](../peclet_number.toml) |

The correlations that give a Nusselt number are on the three pages that follow, one for each kind of flow. In every group the conductivity, viscosity and diffusivity are the fluid's, and the length is the one the correlation was built on. Use the analogy only for $0.6 \le \mathrm{Pr} \le 60$, only where there is no pressure drag, and in laminar flow only on a flat plate.

## Example: a heat loss from a measured drag

A thin flat plate, 300 mm long in the direction of flow and 1 m wide, is held at 75 °C in a wind tunnel. Air at 25 °C flows along both of its faces at 20 m/s, and a force balance reads a total friction drag of 0.301 N. How fast does the plate lose heat?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
air = kj.realfluid.Properties("air")
L = Quantity(300, "mm")
W_p = Quantity(1, "m")
V = Quantity(20, "m/s")
T_s = Quantity(75, "degC")
T_inf = Quantity(25, "degC")
F_D = Quantity(0.301, "N")
p_atm = Quantity(1, "atm")
```

The drag over the area is the shear stress, and that gives the friction coefficient. The analogy turns it into a Stanton number, which holds $h$. The properties come at the film temperature.

```python
%%kilojoule
T_f = kj.formulas.film_temperature(T_s=T_s, T_inf=T_inf)
rho_air = air.rho(T=T_f, p=p_atm)
c_p_air = air.c_p(T=T_f, p=p_atm)
Pr_air = air.Pr(T=T_f, p=p_atm)
A_s = (2*L*W_p).to("m^2")
C_f = kj.formulas.skin_friction_coefficient(tau_s=F_D/A_s, rho=rho_air, V=V)
St = kj.formulas.chilton_colburn_analogy(C_f=C_f, Pr=Pr_air)
h_bar = (St*rho_air*V*c_p_air).to("W/m^2/K")
q_conv = kj.formulas.newton_cooling(h=h_bar, A_s=A_s, T_s=T_s, T_inf=T_inf)
```

<!-- kj:output -->
> [!example] Output
>
> Film temperature:
>
> $$
> \begin{aligned}
>   T_{f} &=  \frac{ T_{s} + T_{\infty} }{ 2 } \\
>     &= \frac{ 75\ \mathrm{{}^{\circ}C} + 25\ \mathrm{{}^{\circ}C} }{ 2 } \\
>     &= 323.15\ \mathrm{K}
> \end{aligned}
> $$
>
> where $T_{s}$ is the surface temperature and $T_{\infty}$ is the free-stream temperature.
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \rho }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \rho }\left( T = 323.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = \left(1.09{\color{gray}{25}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0011}}}\right)\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{p,\mathrm{air}} &=  \underset{ \mathrm{air} }{ c_{p} }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ c_{p} }\left( T = 323.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = \left(10{\color{gray}{07}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 10}}}\right)\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Pr_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ Pr }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ Pr }\left( T = 323.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = 0.7{\color{gray}{04}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.050}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{s} &=    2  \cdot  L   \cdot  W_{p} \\
>     &= 2  \cdot  300\ \mathrm{mm}   \cdot  1\ \mathrm{m} \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= 0.6\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> Friction coefficient:
>
> $$
> \begin{aligned}
>   C_{f} &=  \frac{ \frac{ F_{D} }{ A_{s} } }{ \frac{  \rho_{\mathrm{air}}  \cdot  {V}^{2}  }{ 2 } } \\
>     &= \frac{ \frac{ 0.301\ \mathrm{N} }{ 0.6\ \mathrm{m}^{2} } }{ \frac{  1.09{\color{gray}{25}}\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}  \cdot  {\left(20\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{ 2 } } \cdot \left( \frac{ 1\ \mathrm{kg} \cdot \mathrm{m} }{ 1\ \mathrm{N} \cdot \mathrm{s}^{2} } \right) \\
>     &= 0.00229{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000049}}}
> \end{aligned}
> $$
>
> where $\rho_{\mathrm{air}}$ is the fluid density and $V$ is the velocity. $V$ is the free-stream velocity $u_{\infty}$ for external flow, or the mean velocity $u_{m}$ for internal flow, where $C_f$ is a quarter of the Darcy friction factor ($C_f = f/4$).
>
> Chilton–Colburn analogy (Colburn, 1933; Chilton and Colburn, 1934):
>
> $$
> \begin{aligned}
>   St &=   \frac{ C_{f} }{ 2 }  \cdot  {Pr_{\mathrm{air}}}^{\frac{ -2 }{ 3 }} \\
>     &=  \frac{ 0.00229{\color{gray}{60}} }{ 2 }  \cdot  {0.7{\color{gray}{04}}}^{\frac{ -2 }{ 3 }} \\
>     &= 0.0014{\color{gray}{50}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000069}}}
> \end{aligned}
> $$
>
> where $St$ is the Stanton number and $Pr_{\mathrm{air}}$ is the Prandtl number. $\mathrm{St}\thinspace\mathrm{Pr}^{2/3}$ is the Colburn $j$ factor $j_{H}$. Local or average values may be used, the same in both $\mathrm{St}$ and $C_f$.
>
> $$
> \begin{aligned}
>   \overline{h} &=     St  \cdot  \rho_{\mathrm{air}}   \cdot  V   \cdot  c_{p,\mathrm{air}} \\
>     &= 0.0014{\color{gray}{50}}  \cdot  1.09{\color{gray}{25}}\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}   \cdot  20\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  10{\color{gray}{07}}\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)} \cdot \left( \frac{ 1\ \mathrm{W} }{ 1\ \mathrm{J}/\mathrm{s} } \right) \\
>     &= \left(3{\color{gray}{1.9}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.5}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> Newton's law of cooling:
>
> $$
> \begin{aligned}
>   q_{\mathrm{conv}} &=    \overline{h}  \cdot  A_{s}   \cdot  \left(  T_{s} - T_{\infty}  \right) \\
>     &=   3{\color{gray}{1.9}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  0.6\ \mathrm{m}^{2}   \cdot  \left(  75\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(9{\color{gray}{58}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 45}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{\mathrm{conv}}$ is the heat transfer rate, $\overline{h}$ is the convection heat transfer coefficient, $A_{s}$ is the surface area, and $T_{\infty}$ is the fluid temperature. $h$ is the average coefficient over $A_{s}$; $q$ is positive from the surface to the fluid.
<!-- kj:end -->

The coefficient is about 32 W/m²·K, an ordinary value for forced convection in a gas, and the plate loses a little under 1 kW. No temperature gradient or heat flux was measured to find it: the drag was enough. The laminar flat-plate correlation of [External forced convection](external-convection.md) gives the same coefficient for this plate, as it should, since that correlation and the plate's friction law come from one solution of the boundary layer. The uncertainty of the result is almost all from how well the air's Prandtl number is known.

## Where to go from here

- The correlations for a flow over the outside of a body: [External forced convection](external-convection.md).
- For a flow through a tube or duct: [Internal forced convection](internal-convection.md).
- When buoyancy alone moves the fluid: [Free and mixed convection](free-convection.md).
- The friction coefficients that the analogy starts from: [External flow](../../fluids/theory/external-flow.md) in fluid mechanics.
