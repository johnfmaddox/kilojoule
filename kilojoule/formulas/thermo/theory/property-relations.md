---
title: Property relations and equations of state
summary: How the properties of a real substance are tied to one another. Exact relations such as the Clapeyron equation give what can't be measured from what can, the compressibility factor says how far a gas is from ideal, and cubic and virial equations of state model its pressure, volume and temperature.
builds_on: [equations-of-state, saturation-and-quality, ideal-gas, state-and-properties, specific-heats, latent-heat]
---

# Property relations and equations of state

## From what can be measured

Pressure, temperature, volume and mass can be measured directly, and so can the heat it takes to warm a substance, its [specific heat](../../concepts/specific-heats.md). Internal energy, enthalpy and entropy can't: no instrument reads them. Every table of properties is calculated from measurements of the first kind, and the equations on this page are the kind that do it.

They come in two sorts. A property relation is exact: it follows from the first and second laws, and it holds for any substance. An [equation of state](../../concepts/equations-of-state.md) is a model, a formula for the pressure of one class of substances in terms of volume and temperature, and only as good as its fit to them. The [ideal gas](../../concepts/ideal-gas.md) law is the simplest, and the others exist because real gases depart from it.

## Relations that hold for any substance

The most used is the Clapeyron equation. Where two phases are in equilibrium, each temperature has one pressure, and the slope of that curve, $(dP/dT)_ {sat}$, fixes the [latent heat](../../concepts/latent-heat.md) of the change from one phase to the other: $h_{fg} = T v_{fg} (dP/dT)_ {sat}$, where $v_{fg}$ is the change in specific volume.

![Pressure against temperature for a pure substance, with its three phases and the slope of the saturation curve](../figures/phase_diagram.svg)

So an enthalpy of vaporization comes from pressures, temperatures and volumes alone. With the vapor taken as an ideal gas and the liquid's volume neglected, it becomes the Clausius–Clapeyron equation: the logarithm of the [saturation pressure](../../concepts/saturation-and-quality.md) is a straight line in $1/T$. Relations of the same kind give the difference between the two specific heats, and the Joule–Thomson coefficient, which says whether a fluid cools or warms as a valve drops its pressure. They are written with two properties that can be measured, the volume expansivity $\beta$ and the isothermal compressibility $\kappa_T$: the fraction by which the volume changes for each degree and for each unit of pressure.

## How far from an ideal gas

An ideal gas is one whose molecules take up no room and don't attract one another. Real molecules do both, and the compressibility factor $Z = p v/(R T)$ measures the result. It is 1 for an ideal gas. At moderate pressures attraction draws the molecules together and $Z$ falls below 1. At very high pressures the molecules' own volume takes over and $Z$ rises above 1. What makes $Z$ useful is the principle of corresponding states. Divide the pressure and the temperature by their values at the [critical point](../../concepts/saturation-and-quality.md), where liquid and vapor stop being different, to get the reduced pressure $p_r = p/p_c$ and the reduced temperature $T_r = T/T_c$. Nearly all gases then fall on the same curves.

![The compressibility factor against reduced pressure at several reduced temperatures](../figures/compressibility_chart.svg)

## Equations of state for real fluids

Van der Waals mended the ideal gas law with two constants, one for each of its faults:

$$
p = \frac{R T}{v - b} - \frac{a}{v^2}
$$

The constant $b$ is the volume the molecules themselves take up, and $a$ measures their attraction, which lowers the pressure. Both follow from the critical temperature and pressure. The equation is a cubic in $v$, so it describes liquid and vapor at once: below the critical temperature it can have three roots, of which the smallest is the liquid's volume and the largest the vapor's. Later equations keep this form and improve the attraction term. Redlich and Kwong made it depend on temperature. Soave, and then Peng and Robinson, fitted that dependence with a third constant, the acentric factor $\omega$, which measures how far a fluid's saturation curve lies from that of a simple fluid such as argon. The virial equation is a series in the density instead, reliable at low and moderate pressures.

## Choosing a formula

| You want | Use | Note |
|---|---|---|
| A latent heat from saturation pressures and volumes | [Clapeyron equation](../clapeyron.toml) | exact, for any two phases |
| A saturation pressure at another temperature, such as a boiling point at altitude | [Clausius–Clapeyron equation](../clausius_clapeyron.toml) | low pressure, a modest range of temperature |
| How far a gas is from ideal, from a measured $p$, $v$ and $T$ | [Compressibility factor](../compressibility_factor.toml) | |
| $Z$ of a gas from its reduced temperature and pressure | [Pitzer's virial correlation](../pitzer_virial.toml) | where $Z$ is above about 0.75 |
| The pressure of a dense gas or a liquid, above all a hydrocarbon | [Peng–Robinson](../peng_robinson.toml) or [Soave–Redlich–Kwong](../soave_redlich_kwong.toml) | not for water or other strongly polar fluids |
| A gas with only $T_c$ and $p_c$ known | [Redlich–Kwong](../redlich_kwong.toml) | [van der Waals](../van_der_waals.toml) is for teaching |
| The temperature change across a valve | [Joule–Thomson coefficient](../joule_thomson_coefficient.toml) | zero for an ideal gas |
| $c_p - c_v$ of a liquid or a solid | [Difference of the specific heats](../specific_heat_difference.toml) | |
| How many properties fix a state | [Gibbs phase rule](../gibbs_phase_rule.toml) | |

The cubic equations give the pressure from the temperature and the volume. Going the other way, to a volume from a pressure, means solving the cubic, and below the critical temperature there can be three answers to choose from. $R$ is the gas constant of the particular gas, and every temperature is absolute. For a fluid that kiloJoule has properties for, its own lookups are more accurate than any of these models, which are for understanding, for quick estimates, and for substances without tables.

## Example: how much gas a pipeline holds

A pipeline carries natural gas, taken here as methane, at 7 MPa and 15 °C. How dense is the gas, and how wrong is the ideal gas law?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")
-->

```python
methane = kj.realfluid.Properties("methane")
T_1 = Quantity(15, "degC").to("K")
p_1 = Quantity(7, "MPa")
R_CH4, T_c, p_c = methane.R, methane.T_critical, methane.p_critical
```

The first two lines find the acentric factor from its definition, which uses the saturation pressure at a reduced temperature of 0.7. The virial correlation then gives $Z$, and $Z$ corrects the ideal-gas density. The last three lines check the result against kiloJoule's own properties of methane, and try the Peng–Robinson equation at the true volume, showing its result only.

```python
%%kilojoule
p_sat = methane.p(T=0.7*T_c, x=1)
omega_CH4 = -log10(p_sat/p_c) - 1
T_r = (T_1/T_c).to("")
p_r = (p_1/p_c).to("")
Z_virial = kj.formulas.pitzer_virial(T_r=T_r, p_r=p_r, omega=omega_CH4)
rho_ideal = (p_1/(R_CH4*T_1)).to("kg/m^3")
rho_virial = rho_ideal/Z_virial
v_1 = methane.v(T=T_1, p=p_1)
Z_1 = kj.formulas.compressibility_factor(p=p_1, v=v_1, R=R_CH4, T=T_1)
p_PR = kj.formulas.peng_robinson(R=R_CH4, T=T_1, v=v_1, T_c=T_c, p_c=p_c, omega=omega_CH4)  #[show=ru]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   p_{\mathrm{sat}} &=  \underset{ \mathrm{methane} }{ p }\left( T =  0.7  \cdot  T_{c} , x = 1 \right) \\
>     &= \underset{ \mathrm{methane} }{ p }\left( T =  0.7  \cdot  190.56\ \mathrm{K} , x = 1 \right) \\
>     &= \left(44{\color{gray}{8.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.2}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \omega_{\mathrm{CH4}} &=   -\mathrm{ log10 }\left( \frac{ p_{\mathrm{sat}} }{ p_{c} } \right) - 1 \\
>     &=  -\left( \mathrm{ log10 }\left( \frac{ 44{\color{gray}{8.0}}\ \mathrm{kPa} }{ 4599.2\ \mathrm{kPa} } \right) \right) - 1 \\
>     &= 0.01{\color{gray}{14}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0022}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{r} &=  \frac{ T_{1} }{ T_{c} } \\
>     &= \frac{ 288.15\ \mathrm{K} }{ 190.56\ \mathrm{K} } \\
>     &= 1.5121
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{r} &=  \frac{ p_{1} }{ p_{c} } \\
>     &= \frac{ 7\ \mathrm{MPa} \cdot \left( \frac{ 1000\ \mathrm{kPa} }{ 1\ \mathrm{MPa} } \right) }{ 4599.2\ \mathrm{kPa} } \\
>     &= 1.522
> \end{aligned}
> $$
>
> Compressibility factor from the second virial coefficient (Pitzer) (Smith et al., 2018):<sup>†</sup>
>
> $$
> \begin{aligned}
>   Z_{\mathrm{virial}} &=  1 + \frac{  \left(  0.083 - \frac{ 0.422 }{ {T_{r}}^{1.6} }  +  \omega_{\mathrm{CH4}}  \cdot  \left(  0.139 - \frac{ 0.172 }{ {T_{r}}^{4.2} }  \right)  \right)  \cdot  p_{r}  }{ T_{r} } \\
>     &= 1 + \frac{  \left(  0.083 - \frac{ 0.422 }{ {1.5121}^{1.6} }  +  0.01{\color{gray}{14}}  \cdot  \left(  0.139 - \frac{ 0.172 }{ {1.5121}^{4.2} }  \right)  \right)  \cdot  1.522  }{ 1.5121 } \\
>     &= 0.865{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00024}}}
> \end{aligned}
> $$
>
> where $Z_{\mathrm{virial}}$ is the compressibility factor; $T_{r}$ is the reduced temperature, $T/T_{c}$; $\omega_{\mathrm{CH4}}$ is the acentric factor; and $p_{r}$ is the reduced pressure, $p/p_{c}$. The virial equation cut off after its second term, with the coefficient generalized in the Pitzer form: a simple-fluid part and a correction in proportion to the acentric factor. Good where the gas's reduced volume is above about 2, roughly where $Z$ is above 0.75; nearer the critical point use a cubic equation or tables.
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{ideal}} &=  \frac{ p_{1} }{  R_{\mathrm{CH4}}  \cdot  T_{1}  } \\
>     &= \frac{ 7\ \mathrm{MPa} }{  0.51827\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{CH}_{4}}\right)}  \cdot  288.15\ \mathrm{K}  } \cdot \left( \frac{ 1000\ \mathrm{kJ} }{ 1\ \mathrm{MPa} \cdot \mathrm{m}^{3} } \right) \\
>     &= 46.873\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{virial}} &=  \frac{ \rho_{\mathrm{ideal}} }{ Z_{\mathrm{virial}} } \\
>     &= \frac{ 46.873\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} }{ 0.865{\color{gray}{60}} } \\
>     &= \left(54.1{\color{gray}{51}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.015}}}\right)\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{1} &=  \underset{ \mathrm{methane} }{ v }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{methane} }{ v }\left( T = 288.15\ \mathrm{K}, p = 7\ \mathrm{MPa} \right) = \left(0.01858{\color{gray}{90}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000056}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{CH}_{4}}}
> \end{aligned}
> $$
>
> Compressibility factor:
>
> $$
> \begin{aligned}
>   Z_{1} &=  \frac{  p_{1}  \cdot  v_{1}  }{  R_{\mathrm{CH4}}  \cdot  T_{1}  } \\
>     &= \frac{  7\ \mathrm{MPa}  \cdot  0.01858{\color{gray}{90}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{CH}_{4}}}  }{  0.51827\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{CH}_{4}}\right)}  \cdot  288.15\ \mathrm{K}  } \cdot \left( \frac{ 1000\ \mathrm{kJ} }{ 1\ \mathrm{MPa} \cdot \mathrm{m}^{3} } \right) \\
>     &= 0.871{\color{gray}{32}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00026}}}
> \end{aligned}
> $$
>
> where $p_{1}$ is the pressure, $v_{1}$ is the specific volume, $R_{\mathrm{CH4}}$ is the gas constant of the gas, and $T_{1}$ is the temperature. It is 1 for an ideal gas. By the principle of corresponding states, gases at the same reduced temperature $T/T_{c}$ and reduced pressure $p/p_{c}$ have nearly the same $Z$, which is the generalized compressibility chart. A gas is ideal within a few percent when the reduced pressure is much less than 1, or the reduced temperature above 2 at reduced pressures up to a few.
>
> Peng-Robinson equation of state (Peng and Robinson, 1976):
>
> $$
> \begin{aligned}
>   p_{\mathrm{PR}} &=  \left(684{\color{gray}{4.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.8}}}\right)\ \mathrm{kPa} 
> \end{aligned}
> $$
>
> where $p_{\mathrm{PR}}$ is the pressure. Like Soave's, with a different volume term that gives better liquid densities (a critical compressibility factor of 0.307 against 0.333). The usual first choice for hydrocarbons and other nonpolar or slightly polar fluids; not accurate for water or strongly polar ones.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> No published uncertainty was found for Compressibility factor from the second virial coefficient (Pitzer).</small>
<!-- kj:end -->

The ideal gas law puts the density at 46.9 kg/m³. The true value, the reciprocal of $v_1$, is 53.8 kg/m³, so the pipeline holds 15 percent more gas than an ideal-gas calculation says. The virial correlation gets within 1 percent of it, at 54.2 kg/m³, from nothing but the critical point and one saturation pressure. The Peng–Robinson equation, given the true volume, returns 6.84 MPa where the pressure is 7 MPa, about 2 percent low. The reduced temperature here is 1.5, well above the critical point, and a reduced pressure above 1 is still enough to take the gas this far from ideal.

## Where to go from here

- The gas these models correct, and its processes: [Ideal gases](ideal-gases.md).
- Saturation pressure at work in air conditioning: [Moist air and cooling towers](moist-air.md).
- Where the latent heat and the reduced pressure turn up in heat transfer: [Boiling and condensation](../../heat_transfer/theory/boiling-condensation.md).
- kiloJoule's own property lookups, from reference equations of state: [Substances](../../../../docs/substances.md).
