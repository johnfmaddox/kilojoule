---
title: Humidity
summary: How much water vapor air holds. The humidity ratio is the mass of vapor for each kilogram of dry air, and the relative humidity is the vapor's partial pressure over the most it could be at that temperature. The dew-point and wet-bulb temperatures follow from them.
group: Thermodynamics
symbol: omega
terms: [humidity ratio, relative humidity, specific humidity, dew point, wet bulb temperature, wet bulb, dry bulb temperature, dry bulb, moist air, humid air, saturated air, adiabatic saturation, psychrometric chart, psychrometrics]
applies_to: [topic=psychrometrics]
formulas: [thermo.humidity_ratio, thermo.relative_humidity, thermo.adiabatic_saturation]
builds_on: [saturation-and-quality, ideal-gas, species-concentration, latent-heat]
---

# Humidity

## Dry air and water vapor

Moist air, or humid air, is dry air with some water vapor mixed in, and psychrometrics is the study of it. At atmospheric pressure both parts behave as [ideal gases](ideal-gas.md), each at its own [partial pressure](species-concentration.md): $p_a$ for the dry air and $p_v$ for the vapor, adding up to the total pressure $p$.

The vapor's partial pressure has a ceiling, the [saturation pressure](saturation-and-quality.md) of water at the air's temperature, $p_g$. Air at the ceiling is saturated air. Any more vapor, or any cooling, and water condenses out as fog or dew. The top curve of the chart is that ceiling.

![Humidity ratio against temperature at several relative humidities, at one atmosphere](../thermo/figures/psychrometric_chart.svg)

## Two measures

The humidity ratio says how much water is there, as mass of vapor for each unit mass of dry air. It's also called the specific or absolute humidity:

$$
\omega = \frac{m_v}{m_a} = 0.622 \frac{p_v}{p - p_v}
$$

The relative humidity says how close the air is to saturation: $\phi = p_v/p_g$, from 0 for dry air to 1, or 100 percent, for saturated air. The two behave differently. Warm some air without adding water and $\omega$ stays the same, but $\phi$ falls, because $p_g$ rises steeply with temperature. Air at 30 °C and 50 percent relative humidity holds about 13 g of vapor for each kilogram of dry air, and air at 10 °C and 50 percent holds less than 4 g.

## Three temperatures

| Temperature | What it is |
|---|---|
| Dry-bulb, $T$ | the air's temperature, as an ordinary thermometer reads it |
| Dew point, $T_{dp}$ | where condensation starts as the air is cooled at constant pressure: the saturation temperature of water at $p_v$ |
| Wet-bulb, $T_{wb}$ | what a thermometer with a wet wick reads in a stream of the air, very nearly the adiabatic saturation temperature: where the air would end up if it evaporated water into itself until saturated |

The dew point is never above the wet-bulb temperature, and the wet-bulb never above the dry-bulb. The three are equal only for saturated air. The dry-bulb temperature and any one measure of the moisture, with the pressure, fix the state of the air, and a psychrometric chart is a plot of those states.

## For each kilogram of dry air

Water comes and goes as air is cooled, dried or humidified, and the dry air doesn't. So the enthalpy and volume of moist air are given for each kilogram of dry air, and that's the flow rate to multiply them by. Relative humidity is not a fraction of the air that is water: even saturated air at room temperature is only about 2 percent water by mass.
