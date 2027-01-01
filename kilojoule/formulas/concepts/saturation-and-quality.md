---
title: Saturation and quality
summary: A liquid and its vapor exist together only at saturation, where each pressure has one temperature. Between saturated liquid and saturated vapor, the quality x is the fraction of the mass that is vapor.
group: Thermodynamics
symbol: x
terms: [saturation temperature, saturation pressure, saturated liquid, saturated vapor, saturated mixture, saturation curve, vapor quality, steam quality, vapor mass fraction, critical point, triple point, superheated vapor, compressed liquid, subcooled liquid, boiling point]
builds_on: [state-and-properties]
---

# Saturation and quality

## One temperature for each pressure

Heat a liquid at constant pressure and its temperature rises until it starts to boil. From then on the temperature stays where it is until the last of the liquid is gone. That temperature is the saturation temperature at that pressure, or the boiling point, and the pressure is the saturation pressure at that temperature, also called the liquid's vapor pressure. For water:

| Saturation pressure | Saturation temperature |
|---|---|
| 3.17 kPa | 25 °C |
| 50 kPa | 81.3 °C |
| 101.325 kPa (1 atm) | 100 °C |
| 1 MPa | 179.9 °C |

Liquid at the point of boiling is a saturated liquid, and vapor at the point of condensing is a saturated vapor. Colder than saturation at its pressure, a liquid is compressed, or subcooled. Hotter than saturation, a vapor is superheated.

## The saturation curve

![Pressure against temperature for a pure substance, with its solid, liquid and vapor regions](../thermo/figures/phase_diagram.svg)

On a plot of pressure against temperature, saturation is a curve with liquid on one side and vapor on the other. It starts at the triple point, the one state where solid, liquid and vapor exist together. It ends at the critical point. Above the critical temperature and pressure there's no boundary between liquid and vapor, and no boiling. For water the triple point is at 0.01 °C and 0.61 kPa, and the critical point at 373.95 °C and 22.06 MPa.

## Quality

At saturation the temperature follows from the pressure, so the two together don't say how much of the substance has boiled. The quality does:

$$
x = \frac{m_{vapor}}{m_{liquid} + m_{vapor}}
$$

It runs from 0 for saturated liquid to 1 for saturated vapor, and it has no meaning for a compressed liquid or a superheated vapor. A property of the mixture is the average of the two phases, weighted by mass. With $f$ for the saturated liquid, $g$ for the saturated vapor and $fg$ for the difference between them, $v = v_f + x v_{fg}$ and $h = h_f + x h_{fg}$. The difference $h_{fg}$ is the [latent heat](latent-heat.md) of vaporization.

![Water on temperature and specific volume axes: the saturation dome, a line of constant pressure through the liquid, the mixture and the vapor, and a state in the mixture placed by its quality](figures/saturation_dome.svg)

## Mix-ups to avoid

Quality is a fraction by mass. The fraction by volume, the void fraction of a [two-phase flow](two-phase-flow.md), is far larger at low pressure, because the vapor is so much less dense. Saturated air is a different use of the word: [humid air](humidity.md) is saturated when the vapor in it is at its saturation pressure.
