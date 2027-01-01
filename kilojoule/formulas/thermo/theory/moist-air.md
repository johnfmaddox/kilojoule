---
title: Moist air and cooling towers
summary: Air with water vapor in it. How its moisture is measured, how its enthalpy counts both the warmth of the air and the vapor it carries, and how that one enthalpy drives wet coils, evaporative coolers, energy recovery wheels and cooling towers.
builds_on: [humidity, saturation-and-quality, ideal-gas, enthalpy, latent-heat, lewis-number, effectiveness-ntu]
---

# Moist air and cooling towers

## Dry air and water vapor

The air around us is a mixture of dry air and a little water vapor. At atmospheric pressure each behaves as an [ideal gas](../../concepts/ideal-gas.md) at its own [partial pressure](../../concepts/species-concentration.md), the pressure it would have with the space to itself. Through a coil, a duct or a tower the dry air passes unchanged while water joins or leaves it, so everything is counted for each kilogram of dry air. The [humidity ratio](../../concepts/humidity.md) $\omega$ is the mass of vapor that kilogram carries. It follows from the vapor's partial pressure $p_v$ and the total pressure $p$, as $\omega = 0.622 p_v/(p - p_v)$, where 0.622 is the ratio of the molar masses of water and dry air.

The vapor's pressure can't pass the [saturation pressure](../../concepts/saturation-and-quality.md) of water at the air's temperature, $p_g$. The relative humidity $\phi = p_v/p_g$ says how close the air is to that limit, and air at the limit is called saturated.

![Humidity ratio against temperature at several relative humidities, at one atmosphere](../figures/psychrometric_chart.svg)

## Sensible and latent heat

The enthalpy of moist air, for each kilogram of dry air, has a part for the air and a part for the vapor:

$$
h = c_{pa} (T - T_{ref}) + \omega \left[ h_{g0} + c_{pv} (T - T_{ref}) \right]
$$

Here $T_{ref}$ is 0 °C and $h_{g0}$, about 2501 kJ/kg, is the enthalpy of vaporization of water there. A change of temperature changes the sensible heat, the part a thermometer shows. A change of humidity ratio changes the [latent heat](../../concepts/latent-heat.md), the energy that went into evaporating the water. Because $h_{g0}$ is so large, a little moisture counts for a lot: 0.004 kg of vapor in a kilogram of dry air holds as much energy as a 10 °C rise in temperature. Every air-conditioning process is then three balances: one on the dry air, one on the water, and one on energy with this enthalpy.

## The wet-bulb temperature

Pass air over water in an insulated duct and some water evaporates. The heat to evaporate it comes from the air, so the air cools as it grows more humid, until it is saturated. The temperature it ends at is the adiabatic saturation temperature, and for air and water it's very nearly what a thermometer with a wet wick reads: the wet-bulb temperature. Two thermometers, one dry and one wet, therefore measure humidity. The wet-bulb temperature is also a limit. Evaporation can cool water down toward the wet-bulb temperature of the air and no further, which is why a cooling tower can deliver water colder than the air around it, and why it does best in dry weather.

## One driving force for heat and vapor

At a wet surface two things happen at once. Heat moves by convection, driven by a difference of temperature. Vapor moves by mass transfer, driven by a difference of humidity ratio, and carries its latent heat with it. For air and water vapor the [Lewis number](../../concepts/lewis-number.md) is close to 1: heat and vapor diffuse at nearly the same rate. Merkel showed that the two then add up to one coefficient times one difference, $q'' = K (h_{s,w} - h_a)$: the enthalpy of saturated air at the water's temperature, less the enthalpy of the air.

With enthalpy in the place of temperature, a cooling tower becomes a heat exchanger, and the methods of [effectiveness and NTU](../../concepts/effectiveness-ntu.md) carry over. The Merkel number is the tower's number of transfer units. The same idea handles a cooling coil cold enough to condense vapor, and the wet tubes of an evaporative cooler.

![A counterflow cooling tower: warm water falls through fill while air rises through it](../figures/cooling_tower.svg)

## Choosing a formula

| The problem | Start with | Also |
|---|---|---|
| The state of moist air from its vapor pressure | [Humidity ratio](../humidity_ratio.toml), [Relative humidity](../relative_humidity.toml) | [enthalpy](../moist_air_enthalpy.toml), [specific volume](../moist_air_specific_volume.toml) |
| Humidity from dry-bulb and wet-bulb readings | [Adiabatic saturation](../adiabatic_saturation.toml) | |
| Two streams of air that mix | [Adiabatic mixing](../adiabatic_mixing.toml) | once for the enthalpy, once for the humidity ratio |
| A cold surface in humid air | [Condensation rate](../wet_surface_condensation_rate.toml) | [energy balance of the surface](../cooling_coil_surface_balance.toml) |
| A wet surface that gives heat to air | [Enthalpy potential](../enthalpy_potential_heat_flux.toml) | [water film of an evaporative cooler](../evaporative_cooler_film_balance.toml) |
| The size of cooling tower a duty needs | [Merkel number](../merkel_number.toml) | |
| What a cooling tower of a given size removes | [Cooling tower heat rate](../cooling_tower_heat_rate.toml) | with its [capacity ratio](../cooling_tower_capacity_ratio.toml) |
| An energy recovery ventilator, which passes heat and moisture from exhaust air to fresh air | [Sensible](../energy_recovery_sensible_effectiveness.toml), [latent](../energy_recovery_latent_effectiveness.toml) and [total](../energy_recovery_total_effectiveness.toml) effectiveness | |

Enthalpy and specific volume here are for each kilogram of dry air, not of mixture, so the flow to multiply them by is the flow of dry air. The humidity ratio depends on the total pressure: at altitude, give the pressure there. The enthalpy formula puts its zero at dry air and liquid water at 0 °C, so don't mix its values with enthalpies that have another zero.

## Example: humidity from two thermometers

A sling psychrometer, a dry thermometer and a wet one whirled through the air, reads a dry-bulb temperature of 30 °C and a wet-bulb temperature of 20 °C at a pressure of 1 atm. What are the humidity ratio, the relative humidity and the enthalpy of the air?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("humid air")
-->

```python
water = kj.realfluid.Properties("water")
humid_air = kj.humidair.Properties()
T_db = Quantity(30, "degC")
T_wb = Quantity(20, "degC")
p_atm = Quantity(1, "atm")
```

At the wet bulb the air is saturated, so its humidity ratio there follows from the saturation pressure of water. Adiabatic saturation then gives the humidity ratio of the air itself, and from that come the vapor's partial pressure, the relative humidity and the enthalpy. Water's properties are looked up with a quality `x` of 0 for saturated liquid and 1 for saturated vapor. The last line is a check, from kiloJoule's own humid-air properties.

```python
%%kilojoule
p_g2 = water.p(T=T_wb, x=1)
omega_2 = kj.formulas.humidity_ratio(p_v=p_g2, p=p_atm)
h_f2 = water.h(T=T_wb, x=0)
h_fg2 = water.h(T=T_wb, x=1) - h_f2
h_g1 = water.h(T=T_db, x=1)
omega_1 = kj.formulas.adiabatic_saturation(T_1=T_db, T_2=T_wb, omega_2=omega_2, h_fg2=h_fg2, h_g1=h_g1, h_f2=h_f2)
p_v1 = kj.formulas.humidity_ratio.solved_for("p_v")(omega=omega_1, p=p_atm)
p_g1 = water.p(T=T_db, x=1)
phi_1 = kj.formulas.relative_humidity(p_v=p_v1, p_g=p_g1)
h_1 = kj.formulas.moist_air_enthalpy(T=T_db, omega=omega_1)
phi_check = humid_air.relative_humidity(T=T_db, T_wb=T_wb)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   p_{g2} &=  \underset{ \mathrm{water} }{ p }\left( T = T_{\mathrm{wb}}, x = 1 \right)  = \underset{ \mathrm{water} }{ p }\left( T = 20\ \mathrm{{}^{\circ}C}, x = 1 \right) = \left(2.339{\color{gray}{32}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00058}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> Humidity ratio from the vapor pressure:
>
> $$
> \begin{aligned}
>   \omega_{2} &=  \frac{  0.622  \cdot  p_{g2}  }{  p_{\mathrm{atm}} - p_{g2}  } \\
>     &= \frac{  0.622  \cdot  2.339{\color{gray}{32}}\ \mathrm{kPa}  }{  1\ \mathrm{atm} - 2.339{\color{gray}{32}}\ \mathrm{kPa} \cdot \left( \frac{ 1\ \mathrm{atm} }{ 101.325\ \mathrm{kPa} } \right)  } \cdot \left( \frac{ 1\ \mathrm{atm} }{ 101.325\ \mathrm{kPa} } \right) \\
>     &= 0.01469{\color{gray}{97}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000038}}}
> \end{aligned}
> $$
>
> where $\omega_{2}$ is the humidity ratio, mass of water vapor per mass of dry air; $p_{g2}$ is the partial pressure of the water vapor; and $p_{\mathrm{atm}}$ is the total pressure. 0.622 is the ratio of the molar masses of water and dry air. Both are treated as ideal gases, which is accurate to a fraction of a percent at atmospheric conditions.
>
> $$
> \begin{aligned}
>   h_{f2} &=  \underset{ \mathrm{water} }{ h }\left( T = T_{\mathrm{wb}}, x = 0 \right)  = \underset{ \mathrm{water} }{ h }\left( T = 20\ \mathrm{{}^{\circ}C}, x = 0 \right) = \left(83{\color{gray}{.91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.17}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{\mathrm{fg2}} &=   \underset{ \mathrm{water} }{ h }\left( T = T_{\mathrm{wb}}, x = 1 \right) - h_{f2} \\
>     &=  \underset{ \mathrm{water} }{ h }\left( T = 20\ \mathrm{{}^{\circ}C}, x = 1 \right) - 83{\color{gray}{.91}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} \\
>     &= \left(245{\color{gray}{3.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.9}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{g1} &=  \underset{ \mathrm{water} }{ h }\left( T = T_{\mathrm{db}}, x = 1 \right)  = \underset{ \mathrm{water} }{ h }\left( T = 30\ \mathrm{{}^{\circ}C}, x = 1 \right) = \left(255{\color{gray}{5.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.1}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> Humidity ratio from adiabatic saturation:
>
> $$
> \begin{aligned}
>   \omega_{1} &=  \frac{  c_{\mathrm{pa}}  \cdot  \left(  T_{\mathrm{wb}} - T_{\mathrm{db}}  \right)  +  \omega_{2}  \cdot  h_{\mathrm{fg2}}  }{  h_{g1} - h_{f2}  } \\
>     &= \frac{  1.006\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}  \cdot  \left(  20\ \mathrm{{}^{\circ}C} - 30\ \mathrm{{}^{\circ}C}  \right)  +  0.01469{\color{gray}{97}}  \cdot  245{\color{gray}{3.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  }{  255{\color{gray}{5.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 83{\color{gray}{.91}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  } \\
>     &= 0.01052{\color{gray}{18}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000090}}}
> \end{aligned}
> $$
>
> where $\omega_{1}$ is the humidity ratio of the air, $T_{\mathrm{wb}}$ is the adiabatic saturation (wet-bulb) temperature, $T_{\mathrm{db}}$ is the dry-bulb temperature of the air, $\omega_{2}$ is the humidity ratio of saturated air at the wet-bulb temperature, $h_{\mathrm{fg2}}$ is the enthalpy of vaporization of water at the wet-bulb temperature, $h_{g1}$ is the enthalpy of saturated water vapor at the dry-bulb temperature, $h_{f2}$ is the enthalpy of saturated liquid water at the wet-bulb temperature, and $c_{pa} = 1.006 kJ/K/kg$ (its default). Air passed over water in an insulated duct until it is saturated cools to its adiabatic saturation temperature, giving up sensible heat to evaporate the water. For air and water at atmospheric pressure this is very nearly the reading of a wet-bulb thermometer.
>
> Humidity ratio from the vapor pressure, solved for $p_v$:
>
> $$
> \begin{aligned}
>   p_{v1} &=  \frac{  \omega_{1}  \cdot  p_{\mathrm{atm}}  }{ 0.622 + \omega_{1} } \\
>     &= \frac{  0.01052{\color{gray}{18}}  \cdot  1\ \mathrm{atm}  }{ 0.622 + 0.01052{\color{gray}{18}} } \cdot \left( \frac{ 101.325\ \mathrm{kPa} }{ 1\ \mathrm{atm} } \right) \\
>     &= \left(1.68{\color{gray}{55}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0014}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $p_{v1}$ is the partial pressure of the water vapor; and $\omega_{1}$ is the humidity ratio, mass of water vapor per mass of dry air. 0.622 is the ratio of the molar masses of water and dry air. Both are treated as ideal gases, which is accurate to a fraction of a percent at atmospheric conditions.
>
> $$
> \begin{aligned}
>   p_{g1} &=  \underset{ \mathrm{water} }{ p }\left( T = T_{\mathrm{db}}, x = 1 \right)  = \underset{ \mathrm{water} }{ p }\left( T = 30\ \mathrm{{}^{\circ}C}, x = 1 \right) = \left(4.24{\color{gray}{70}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0011}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> Relative humidity:
>
> $$
> \begin{aligned}
>   \phi_{1} &=  \frac{ p_{v1} }{ p_{g1} } \\
>     &= \frac{ 1.68{\color{gray}{55}}\ \mathrm{kPa} }{ 4.24{\color{gray}{70}}\ \mathrm{kPa} } \\
>     &= 0.396{\color{gray}{87}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00030}}}
> \end{aligned}
> $$
>
> where $p_{g1}$ is the saturation pressure of water at the air's temperature. At 1 the air is saturated and can hold no more vapor at that temperature. The dew point is the temperature at which the vapor's partial pressure is the saturation pressure: cool the air to it and water condenses.
>
> Enthalpy of moist air (ASHRAE, 2021):
>
> $$
> \begin{aligned}
>   h_{1} &=   c_{\mathrm{pa}}  \cdot  \left(  T_{\mathrm{db}} - T_{\mathrm{ref}}  \right)  +  \omega_{1}  \cdot  \left( h_{g0} +  c_{\mathrm{pv}}  \cdot  \left(  T_{\mathrm{db}} - T_{\mathrm{ref}}  \right)  \right) \\
>     &=  1.006\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}  \cdot  \left(  30\ \mathrm{{}^{\circ}C} - 273.15\ \mathrm{K}  \right)  +  0.01052{\color{gray}{18}}  \cdot  \left( 2501.0\ \frac{\mathrm{kJ}}{\mathrm{kg}} +  1.86\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}  \cdot  \left(  30\ \mathrm{{}^{\circ}C} - 273.15\ \mathrm{K}  \right)  \right) \\
>     &= \left(57.0{\color{gray}{82}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.023}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> where $h_{1}$ is the enthalpy per unit mass of dry air, zero for dry air and liquid water at 0 ${}^{\circ}\mathrm{C}$; and $T_{\mathrm{db}}$ is the dry-bulb temperature. The dry air's sensible enthalpy plus, for each unit of vapor, the enthalpy of vaporization at 0 ${}^{\circ}\mathrm{C}$ and the vapor's sensible enthalpy. It is the quantity on the slanted lines of a psychrometric chart and nearly constant along lines of constant wet-bulb temperature.
>
> $$
> \begin{aligned}
>   \phi_{\mathrm{check}} &=  \underset{ \verb!humid_air! }{ \mathrm{relative\ humidity} }\left( T = T_{\mathrm{db}}, T_{\mathrm{wb}} = T_{\mathrm{wb}} \right)  = \underset{ \verb!humid_air! }{ \phi }\left( T = 30\ \mathrm{{}^{\circ}C}, T_{\mathrm{wb}} = 20\ \mathrm{{}^{\circ}C} \right) = 0.39{\color{gray}{71}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0020}}}
> \end{aligned}
> $$
<!-- kj:end -->

The air holds 10.5 g of water vapor for each kilogram of dry air, at a relative humidity of 40 percent. kiloJoule's humid-air lookup, which doesn't treat the gases as ideal, gives the same 0.397 from the same two readings. Of the enthalpy of 57 kJ/kg, about 30 is the warmth of the air above 0 °C and about 27 is carried by the vapor: nearly half of the energy is in 1 percent of the mass.

## Where to go from here

- kiloJoule's own properties of humid air and its psychrometric chart, which do all of this in one lookup: [Humid air](../../../../docs/humid-air.md).
- Cooling towers, cooling coils, evaporative condensers and enthalpy wheels as ready-made tools: [Heat exchangers](../../../../docs/exchangers.md).
- The effectiveness and NTU methods that the tower and wheel formulas borrow: [Heat exchangers](../../heat_transfer/theory/heat-exchangers.md) in heat transfer.
- Evaporation from a wet surface, and why heat and vapor move alike: [Convection mass transfer](../../mass_transfer/theory/convection.md).
