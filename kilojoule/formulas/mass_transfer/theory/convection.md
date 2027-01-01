---
title: Convection mass transfer
summary: The transfer of a species between a surface and a fluid flowing over it, as when water evaporates into a stream of air. The mass transfer coefficient, the Sherwood, Schmidt and Lewis numbers, the analogy with heat transfer, and evaporative cooling.
builds_on: [mass-transfer-coefficient, species-concentration, boundary-layer, sherwood-number, schmidt-number, heat-and-mass-transfer-analogy, lewis-number]
---

# Convection mass transfer

## A concentration boundary layer

Air blows over a wet surface. Against the water the air is saturated: it holds as much vapor as it can at the water's temperature. Far from the water it holds whatever vapor it arrived with. The change takes place in a thin concentration [boundary layer](../../concepts/boundary-layer.md), of thickness $\delta_c$, just as the velocity and the temperature change in layers of their own. At the surface itself the air is at rest, so the vapor leaves the surface by [diffusion](../../concepts/ficks-law.md), and the flow then carries it off. The thinner the layer, the steeper the concentration gradient at the surface and the faster the evaporation.

![Air flowing over a wet plate, with the vapor's boundary layer, the evaporation from the surface and the heat drawn to it](../figures/wet_plate.svg)

[The rate](../convection_mass_transfer_rate_mass.toml) is written as Newton's law of cooling is, with a [mass transfer coefficient](../../concepts/mass-transfer-coefficient.md) $h_m$, in m/s, and the vapor's mass density $\rho_A$ in place of the temperature:

$$
n_A = \overline{h}_m A_s (\rho_{A,s} - \rho_{A,\infty})
$$

$n_A$ is the rate in kg/s. On a molar basis the same equation has $N_A$ in kmol/s and the [molar concentrations](../../concepts/species-concentration.md) $C_A$, with the same $h_m$.

## The analogy with heat transfer

The equation for a species' concentration in a boundary layer has the same form as the one for temperature, with the diffusion coefficient $D_{AB}$ where the thermal diffusivity $\alpha$ was. So for the same shape and flow the two have the same solution, and every convection heat transfer correlation is also a mass transfer correlation: the [heat and mass transfer analogy](../../concepts/heat-and-mass-transfer-analogy.md). The [Sherwood number](../../concepts/sherwood-number.md) takes the place of the Nusselt number, and the [Schmidt number](../../concepts/schmidt-number.md) $\mathrm{Sc} = \nu/D_{AB}$ the place of the Prandtl number:

$$
\overline{\mathrm{Sh}}_L = \frac{\overline{h}_m L}{D_{AB}} = f(\mathrm{Re}_L, \mathrm{Sc})
$$

A problem then goes as a heat transfer problem does: the properties at the [film temperature](../../concepts/film-temperature.md), the Reynolds number to tell laminar flow from turbulent, the correlation for the shape, and $\overline{h}_ m$ from the Sherwood number. When the surface's heat transfer coefficient $h$ is already known, the analogy [gives](../heat_mass_transfer_analogy.toml) $h_m$ directly: $h/h_m = \rho c_p \mathrm{Le}^{2/3}$, where $\mathrm{Le} = \alpha/D_{AB}$ is the [Lewis number](../../concepts/lewis-number.md).

## The concentrations at the surface and in the stream

The vapor at a wet surface is saturated at the surface temperature. So $\rho_{A,s}$ is the density of saturated vapor at $T_s$, and on a molar basis $C_{A,s} = p_{A,\mathrm{sat}}/(R_u T_s)$, with $R_u$ the universal gas constant. In the stream, the vapor's density follows from the humidity. The [relative humidity](../../concepts/humidity.md) is the vapor's partial pressure as a fraction of the saturation pressure at the same temperature, so $\rho_{A,\infty}$ is the relative humidity times the density of saturated vapor at $T_\infty$, and zero in a dry gas. Take care that the first is at the surface's temperature and the second at the stream's. Near room temperature the density of saturated water vapor rises by about three quarters for every 10 °C, so a small error in $T_s$ is a large one in the rate.

## Evaporation cools the surface

Evaporation takes the latent heat of vaporization $h_{fg}$ for every kilogram. If nothing else heats a wet surface, it cools below the air's temperature until the heat convected to it from the air just supplies the evaporation:

$$
h (T_\infty - T_s) = h_{fg} h_m (\rho_{A,\mathrm{sat}}(T_s) - \rho_{A,\infty})
$$

Only the ratio $h_m/h$ is in [this balance](../evaporative_cooling.toml), and the analogy gives that ratio from the fluid's properties alone. So the temperature the surface settles at depends on the air's temperature and humidity and hardly at all on its speed. A thermometer with a wet wick reads this temperature, the wet-bulb temperature, and so measures humidity. It's also why an evaporative cooler, a cooling tower and sweating all work best in dry air.

## Choosing a formula

| The situation | Start with | Also |
|---|---|---|
| Any surface, once $\overline{h}_ m$ is known | [Rate equation, mass](../convection_mass_transfer_rate_mass.toml) | [molar](../convection_mass_transfer_rate.toml) |
| Flat plate, laminar over its whole length | [Flat plate, laminar](../flat_plate_laminar_sherwood.toml) | |
| Flat plate, turbulent over part of it | [Flat plate, mixed boundary layer](../flat_plate_mixed_average_sherwood.toml) | [turbulent, local](../flat_plate_turbulent_local_sherwood.toml) |
| Drop or sphere | [Ranz–Marshall](../ranz_marshall_sherwood.toml) | |
| Inside a tube with a wet or subliming wall | [Tube flow, fully developed](../tube_flow_sherwood.toml) | the [mean vapor density](../tube_flow_outlet_density.toml) along it and its [log mean difference](../log_mean_density_difference.toml) |
| Packed bed | [Packed bed of spheres](../packed_bed_mass_transfer.toml) | the [j factor](../colburn_j_factor_mass.toml) it gives |
| Free convection | [Free convection](../free_convection_sherwood.toml) | its [Grashof number](../mass_grashof_number.toml) |
| A surface whose $h$ or friction coefficient is known | [Heat and mass transfer analogy](../heat_mass_transfer_analogy.toml) | [Chilton–Colburn](../chilton_colburn_mass_analogy.toml) |
| A wet surface cooled by its own evaporation | [Evaporative cooling](../evaporative_cooling.toml) | [with partial pressures](../evaporative_cooling_partial_pressure.toml) |
| Water falling over a bank of tubes in rising air | [Wetted tube bank](../mizushina_evaporative_mass_transfer.toml) | |

The groups themselves are the [Schmidt](../schmidt_number.toml), [Sherwood](../sherwood_number.toml) and [Lewis](../lewis_number.toml) numbers and the [mass transfer Stanton number](../mass_transfer_stanton_number.toml). Every formula here assumes a low rate of mass transfer: the vapor is dilute, so it doesn't disturb the flow, and the mixture's properties are close to the gas's own. The diffusion coefficient has to be for the pair of species at the film temperature and the pressure.

## Example: a tray of warm water in an air stream

A heater holds the water in a shallow tray at 30 °C. Room air at 20 °C, 1 atm and 50 percent relative humidity blows along the tray at 2 m/s. The tray is 500 mm long in the direction of the flow and 400 mm wide. How fast does the water evaporate, and how much of the heater's power goes into the evaporation?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
air = kj.realfluid.Properties("air")
water = kj.realfluid.Properties("water")
vapor = kj.diffusion.Properties("H2O", "air")
L = Quantity(500, "mm")
A_s = (L*Quantity(400, "mm")).to("m^2")
T_s = Quantity(30, "degC")
T_inf = Quantity(20, "degC")
phi_inf = 0.5
V = Quantity(2, "m/s")
p_atm = Quantity(1, "atm")
```

First the coefficient. The vapor is dilute, so the air's own viscosity serves for the mixture. The Reynolds number says which flat-plate correlation applies.

```python
%%kilojoule
T_f = kj.formulas.film_temperature(T_s=T_s, T_inf=T_inf)
nu_air = air.nu(T=T_f, p=p_atm)
D_AB = vapor.D_AB(T=T_f, p=p_atm)
Sc = kj.formulas.schmidt_number(nu=nu_air, D_AB=D_AB)
Re_L = (V*L/nu_air).to("")
Shbar_L = kj.formulas.flat_plate_laminar_sherwood(Re_x=Re_L, Sc=Sc, extent="average")
hbar_m = (Shbar_L*D_AB/L).to("m/s")
```

<!-- kj:output -->
> [!example] Output
>
> Film temperature:
>
> $$
> \begin{aligned}
>   T_{f} &=  \frac{ T_{s} + T_{\infty} }{ 2 } \\
>     &= \frac{ 30\ \mathrm{{}^{\circ}C} + 20\ \mathrm{{}^{\circ}C} }{ 2 } \\
>     &= 298.15\ \mathrm{K}
> \end{aligned}
> $$
>
> where $T_{s}$ is the surface temperature and $T_{\infty}$ is the free-stream temperature.
>
> $$
> \begin{aligned}
>   \nu_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \nu }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{air} }{ \nu }\left( T = 298.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = \left(1.5{\color{gray}{58}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.078}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   D_{\mathrm{AB}} &=  \underset{ \mathrm{vapor} }{ D_{\mathrm{AB}} }\left( T = T_{f}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{vapor} }{ D_{\mathrm{AB}} }\left( T = 298.15\ \mathrm{K}, p = 1\ \mathrm{atm} \right) = \left(2{\color{gray}{.51}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.25}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Schmidt number:
>
> $$
> \begin{aligned}
>   Sc &=  \frac{ \nu_{\mathrm{air}} }{ D_{\mathrm{AB}} } \\
>     &= \frac{ 1.5{\color{gray}{58}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} }{ 2{\color{gray}{.51}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \\
>     &= 0.6{\color{gray}{22}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.070}}}
> \end{aligned}
> $$
>
> where $\nu_{\mathrm{air}}$ is the kinematic viscosity and $D_{\mathrm{AB}}$ is the binary diffusion coefficient. $D_{AB}$ is the binary diffusion coefficient of species A in B; $\nu$ is the kinematic viscosity of the mixture.
>
> $$
> \begin{aligned}
>   Re_{L} &=  \frac{  V  \cdot  L  }{ \nu_{\mathrm{air}} } \\
>     &= \frac{ 2\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  500\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) }{ 1.5{\color{gray}{58}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \\
>     &= \left(6{\color{gray}{.42}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.32}}}\right)\times 10^{4}
> \end{aligned}
> $$
>
> Flat plate, laminar, Sherwood number (Pohlhausen, 1921), for extent = average:
>
> $$
> \begin{aligned}
>   \overline{Sh}_{L} &=    0.664  \cdot  {Re_{L}}^{\frac{ 1 }{ 2 }}   \cdot  {Sc}^{\frac{ 1 }{ 3 }} \\
>     &=   0.664  \cdot  {\left(6{\color{gray}{.42}}\times 10^{4} \right)}^{\frac{ 1 }{ 2 }}   \cdot  {0.6{\color{gray}{22}}}^{\frac{ 1 }{ 3 }} \\
>     &= 14{\color{gray}{3.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.0}}}
> \end{aligned}
> $$
>
> where $\overline{Sh}_ {L}$ is the Sherwood number, local at $x$ or average from the leading edge to $x$; and $Re_{L}$ is the Reynolds number at $x$. Properties at the film temperature. $x$ is measured from the leading edge; for the average, $x$ is the length over which $\mathrm{Sh}_ x$ is averaged ($L$ for the plate).
>
> $$
> \begin{aligned}
>   \overline{h}_{m} &=  \frac{  \overline{Sh}_{L}  \cdot  D_{\mathrm{AB}}  }{ L } \\
>     &= \frac{  14{\color{gray}{3.6}}  \cdot  2{\color{gray}{.51}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}  }{ 500\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(0.007{\color{gray}{20}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00048}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

Then the rate. The vapor at the surface is saturated at the water's temperature, and the vapor in the room is at half the saturated density at the room's.

```python
%%kilojoule
rho_A_s = water.rho(T=T_s, x=1)
rho_A_inf = phi_inf*water.rho(T=T_inf, x=1)
n_A = kj.formulas.convection_mass_transfer_rate_mass(h_m=hbar_m, A_s=A_s, rho_A_s=rho_A_s, rho_A_inf=rho_A_inf).to("kg/h")
h_fg = water.h(T=T_s, x=1) - water.h(T=T_s, x=0)
q_evap = (n_A*h_fg).to("W")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho_{A,s} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{s}, x = 1 \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 30\ \mathrm{{}^{\circ}C}, x = 1 \right) = \left(0.03041{\color{gray}{52}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000091}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{A,\infty} &=   \phi_{\infty}  \cdot  \underset{ \mathrm{water} }{ \rho }\left( T = T_{\infty}, x = 1 \right) \\
>     &=   0.5   \cdot  \underset{ \mathrm{water} }{ \rho }\left( T = 20\ \mathrm{{}^{\circ}C}, x = 1 \right) \\
>     &= \left(0.00865{\color{gray}{70}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000026}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> Convection mass transfer rate equation, mass:
>
> $$
> \begin{aligned}
>   n_{A} &=    \overline{h}_{m}  \cdot  A_{s}   \cdot  \left(  \rho_{A,s} - \rho_{A,\infty}  \right) \\
>     &= 0.007{\color{gray}{20}}\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  0.2\ \mathrm{m}^{2}   \cdot  \left(  0.03041{\color{gray}{52}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} - 0.00865{\color{gray}{70}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \right) \cdot \left( \frac{ 3600\ \mathrm{s} }{ 1\ \mathrm{h} } \right) \\
>     &= \left(0.11{\color{gray}{27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0075}}}\right)\ \frac{\mathrm{kg}}{\mathrm{h}}
> \end{aligned}
> $$
>
> where $n_{A}$ is the mass rate of species transfer, $\overline{h}_ {m}$ is the convection mass transfer coefficient, $A_{s}$ is the surface area, $\rho_{A,s}$ is the mass density of A at the surface, and $\rho_{A,\infty}$ is the mass density of A in the free stream. $h_m$ is the average coefficient over $A_{s}$; the rate is positive from the surface to the fluid. `convection_mass_transfer_rate` is the same on a molar basis.
>
> $$
> \begin{aligned}
>   h_{fg} &=   \underset{ \mathrm{water} }{ h }\left( T = T_{s}, x = 1 \right) - \underset{ \mathrm{water} }{ h }\left( T = T_{s}, x = 0 \right) \\
>     &=  \underset{ \mathrm{water} }{ h }\left( T = 30\ \mathrm{{}^{\circ}C}, x = 1 \right) - \underset{ \mathrm{water} }{ h }\left( T = 30\ \mathrm{{}^{\circ}C}, x = 0 \right) \\
>     &= \left(2.42{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0049}}}\right)\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{evap}} &=   n_{A}  \cdot  h_{fg} \\
>     &= 0.11{\color{gray}{27}}\ \frac{\mathrm{kg}}{\mathrm{h}}  \cdot  2.42{\color{gray}{98}}\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}} \cdot \left( \frac{ 1\ \mathrm{W} }{ 3600\ \mathrm{J}/\mathrm{h} } \right) \\
>     &= \left(7{\color{gray}{6.1}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.1}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
<!-- kj:end -->

The Reynolds number is well below $5 \times 10^5$, so the boundary layer is laminar over the whole tray and the laminar correlation is the right one. The tray loses a little over 0.1 kg of water an hour, and evaporating it takes about 76 W, or 380 W for each square metre of water. Compare the heat the air takes by convection: by the analogy, $\overline{h} = \overline{h}_ m \rho c_p \mathrm{Le}^{2/3}$ is about 8 W/m²·K here, which over the 10 °C difference is only about 16 W. Of the heat that leaves the water's surface, most goes into evaporation. The uncertainty shown is almost all the diffusion coefficient's.

## Where to go from here

- What happens inside the boundary layer, and in a fluid at rest: [Diffusion](diffusion.md).
- The heat transfer correlations these formulas are the counterparts of: [External forced convection](../../heat_transfer/theory/external-convection.md) and [Internal forced convection](../../heat_transfer/theory/internal-convection.md).
- Air and water vapor as a working fluid, with the wet-bulb temperature and cooling towers: [Moist air](../../thermo/theory/moist-air.md) in thermodynamics, and the guide to [Humid air](../../../../docs/humid-air.md) in kiloJoule.
