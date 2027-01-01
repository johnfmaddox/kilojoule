---
title: Radiation
summary: Heat transfer by the electromagnetic waves that every surface emits because of its temperature. What a blackbody and a real surface emit, how much of it one surface sends to another, the exchange among the surfaces of an enclosure, and radiation from the sun and through gases.
builds_on: [blackbody, emissivity-and-absorptivity, view-factor, radiosity-and-irradiation, thermal-resistance, solar-radiation]
---

# Radiation

## Every surface radiates

Every surface sends out electromagnetic waves because of its temperature, and absorbs part of what other surfaces send it. The difference between the two is heat transfer by radiation. Unlike conduction and convection, it needs nothing between the surfaces, and it works across a vacuum.

The most any surface can emit is what a [blackbody](../../concepts/blackbody.md) does, and that depends on its temperature alone:

$$
E_b = \sigma T^4
$$

This is the [Stefan–Boltzmann law](../blackbody_emissive_power.toml). $E_b$ is the emissive power, in W/m², and $T$ is the absolute temperature. The fourth power is why radiation rules in furnaces and is easy to overlook, wrongly, at room temperature. It's also why every temperature in a radiation formula has to be in kelvins.

## Wavelength matters

![The spectral emissive power of a blackbody at four temperatures: the hotter the surface, the more it emits and the shorter the wavelength of the peak](../figures/blackbody_spectrum.svg)

Thermal radiation is spread over a range of wavelengths, and the range moves with temperature. A surface at room temperature emits in the infrared, around 10 μm. The sun, at about 5800 K, emits mostly in the visible and the near infrared, below 3 μm. The [Planck distribution](../planck_distribution.toml) gives the whole curve, and [Wien's displacement law](../wien_displacement.toml) its peak.

This matters because surfaces treat wavelengths differently. White paint reflects sunlight and absorbs the infrared. So [solar radiation](../../concepts/solar-radiation.md) is handled apart from the exchange among surfaces at ordinary temperatures.

## Real surfaces

A real surface emits a fraction of what a blackbody would, its [emissivity](../../concepts/emissivity-and-absorptivity.md) $\varepsilon$. Of the radiation that falls on it, called its irradiation, it absorbs a fraction, its absorptivity $\alpha$, and if it's opaque it reflects the rest.

Most of the formulas here take surfaces as gray and diffuse. Gray means that $\varepsilon$ is the same at all the wavelengths involved, and then $\alpha = \varepsilon$. Diffuse means that the surface emits and reflects equally in all directions. One number then describes the surface, and it ranges from a few hundredths for polished metal to above 0.9 for paint, brick and most things that aren't bare metal.

## Who sees whom

Radiation travels in straight lines, so two surfaces exchange heat only as far as they can see each other. The [view factor](../../concepts/view-factor.md) $F_{ij}$ is the fraction of the radiation leaving surface $i$ that lands on surface $j$. It's a matter of geometry alone, and many of the formulas on this page are view factors for one arrangement or another. Two rules give the ones no formula covers. One is reciprocity, $A_i F_{ij} = A_j F_{ji}$. The other is that the view factors from a surface of an enclosure, a set of surfaces that together close off a space, add to one.

## An enclosure is a circuit

![Two surfaces that form an enclosure and the network of resistances between them, with a reradiating surface as a third node](../figures/radiation_networks.svg)

What leaves a gray surface is partly emitted and partly reflected, and the total is its [radiosity](../../concepts/radiosity-and-irradiation.md) $J$. Written with radiosities, the exchange becomes a circuit like one of [thermal resistances](../../concepts/thermal-resistance.md). Each surface has a surface resistance, $(1 - \varepsilon)/(\varepsilon A)$, between its blackbody emissive power and its radiosity. Each pair of surfaces has a space resistance, $1/(A_i F_{ij})$, between their radiosities. The formulas for two surfaces, for a shield between them and for an insulated wall are this circuit solved once and for all. The insulated wall is called a reradiating surface, because it gives back all that it receives.

## Choosing a formula

| The situation | Start with | Also |
|---|---|---|
| What a surface emits, in all or at some wavelengths | [Blackbody emissive power](../blackbody_emissive_power.toml) | [band fraction](../blackbody_band_fraction.toml), [a real surface](../surface_emissive_power.toml), [a surface with two bands](../two_band_total_emissivity.toml) |
| A surface with a known irradiation, such as sunlight | [Net radiative flux from a surface](../net_radiative_flux.toml) | [radiosity](../radiosity.toml) |
| A small object in a large room, or outdoors | [Exchange with large surroundings](../small_surface_radiation_exchange.toml) | [radiation coefficient](../radiation_coefficient.toml), to add it to convection |
| The view factor between two surfaces | [two-dimensional](../view_factor_2d.toml) or [three-dimensional](../view_factor_3d.toml) geometries | [one surface inside another](../view_factor_enclosed_surface.toml), [crossed strings](../crossed_strings.toml), [reciprocity](../view_factor_reciprocity.toml) |
| Two surfaces that see only each other: parallel planes, concentric cylinders or spheres | [Two-surface enclosure](../two_surface_enclosure.toml) | [radiation shields](../radiation_shield.toml), [black surfaces](../blackbody_exchange.toml) |
| Two surfaces joined by an insulated wall | [Enclosure with a reradiating surface](../reradiating_surface_enclosure.toml) | |
| An opening into a cavity | [Apparent emissivity of a cavity](../cavity_apparent_emissivity.toml) | [its view factor to itself](../cavity_view_factor.toml) |
| Three or more surfaces | the enclosure tool in [Radiation in an enclosure](../../../../docs/radiation.md) | the [surface](../surface_radiative_resistance.toml) and [space](../space_radiative_resistance.toml) resistances |
| Sunlight on a surface | [Extraterrestrial solar irradiation](../solar_irradiation.toml), [zenith angle](../solar_zenith_angle.toml) | [a tilted surface](../tilted_surface_irradiance.toml), [sky temperature](../sky_temperature.toml), [a solar collector](../collector_useful_gain.toml) |
| A hot gas that absorbs and emits, such as combustion products | [Exchange between a gas and its enclosure](../gas_radiation_exchange.toml) | [mean beam length](../mean_beam_length.toml), [Beer's law](../beer_law.toml) |

Use absolute temperatures. Check that the view factors from each surface add to one. Don't use a gray surface's $\alpha = \varepsilon$ for sunlight: use its solar absorptivity. And take care over the emissivity, which depends on the finish, the oxide and the dirt on a surface far more than on the metal under them. It's usually the least certain number in the problem.

## Example: a heater and a workpiece in a furnace

A disk-shaped radiant heater 500 mm in diameter faces a stainless steel disk of the same size, 250 mm away, in a furnace whose side wall is well insulated. The heater, of oxidized Haynes alloy 25, is at 1200 K, and the steel, oxidized too, is at 700 K. How much heat does the steel receive by radiation?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
heater = kj.solid.Surface("Haynes alloy 25, oxidized")
steel = kj.solid.Surface("stainless steel 347, oxidized")
r_o = Quantity(250, "mm")
L = Quantity(250, "mm")
T_1 = Quantity(1200, "K")
T_2 = Quantity(700, "K")
```

The heater is surface 1, the steel surface 2, and the insulated wall the reradiating surface R. The emissivities come from kiloJoule's table of real surfaces. The view factor between the disks comes from its formula, and each disk's view factor to the wall is what's left of one. The three-surface circuit then gives the net rate. The last line is what the same two surfaces would exchange as infinite parallel planes, to compare.

```python
%%kilojoule
epsilon_1 = heater.emissivity(T_1)
epsilon_2 = steel.emissivity(T_2)
A_1 = (pi*r_o**2).to("m^2")
F_12 = kj.formulas.view_factor_3d(r_i=r_o, r_j=r_o, L=L, geometry="coaxial parallel disks")
F_1R = 1 - F_12
q_1 = kj.formulas.reradiating_surface_enclosure(T_1=T_1, T_2=T_2, epsilon_1=epsilon_1, epsilon_2=epsilon_2, A_1=A_1, A_2=A_1, F_12=F_12, F_1R=F_1R, F_2R=F_1R).to("kW")
q_planes = kj.formulas.two_surface_enclosure(T_1=T_1, T_2=T_2, epsilon_1=epsilon_1, epsilon_2=epsilon_2, A_1=A_1, geometry="parallel planes").to("kW")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \epsilon_{1} &=  \underset{ \mathrm{heater} }{ \epsilon_{n} }\left( T_{1} \right)  = \underset{ \mathrm{heater} }{ \epsilon_{n} }\left( 1200\ \mathrm{K} \right) = 0.8{\color{gray}{70}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.044}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \epsilon_{2} &=  \underset{ \mathrm{steel} }{ \epsilon_{n} }\left( T_{2} \right)  = \underset{ \mathrm{steel} }{ \epsilon_{n} }\left( 700\ \mathrm{K} \right) = 0.8{\color{gray}{90}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.045}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{1} &=   \pi  \cdot  {r_{o}}^{2} \\
>     &= 3.1416   \cdot  {\left(250\ \mathrm{mm} \right)}^{2} \cdot \left( \frac{ 1\ \mathrm{m}^{2} }{ 10^{6}\ \mathrm{mm}^{2} } \right) \\
>     &= 0.19635\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> View factor, three-dimensional geometries (Hamilton and Morgan, 1952; Howell, 2010), for geometry = coaxial parallel disks:
>
> $$
> \begin{aligned}
>   F_{12} &=  \frac{  1 + \frac{ 1 + {\left(\frac{ r_{o} }{ L }\right)}^{2} }{ {\left(\frac{ r_{o} }{ L }\right)}^{2} } - \sqrt{ {\left(1 + \frac{ 1 + {\left(\frac{ r_{o} }{ L }\right)}^{2} }{ {\left(\frac{ r_{o} }{ L }\right)}^{2} }\right)}^{2} -  4  \cdot  {\left(\frac{ r_{o} }{ r_{o} }\right)}^{2}  }  }{ 2 } \\
>     &= \frac{  1 + \frac{ 1 + {\left(\frac{ 250\ \mathrm{mm} }{ 250\ \mathrm{mm} }\right)}^{2} }{ {\left(\frac{ 250\ \mathrm{mm} }{ 250\ \mathrm{mm} }\right)}^{2} } - \sqrt{ {\left(1 + \frac{ 1 + {\left(\frac{ 250\ \mathrm{mm} }{ 250\ \mathrm{mm} }\right)}^{2} }{ {\left(\frac{ 250\ \mathrm{mm} }{ 250\ \mathrm{mm} }\right)}^{2} }\right)}^{2} -  4  \cdot  {\left(\frac{ 250\ \mathrm{mm} }{ 250\ \mathrm{mm} }\right)}^{2}  }  }{ 2 } \\
>     &= 0.38197
> \end{aligned}
> $$
>
> where $F_{12}$ is the view factor from surface $i$ to surface $j$, $r_{o}$ is the radius of disk $j$, $L$ is the distance between the rectangles or the disks, and $r_{o}$ is the radius of disk $i$. Lengths need only be in the same units; the view factor is a ratio. $F_{\mathrm{ji}}$ follows by reciprocity, and the summation rule gives others: the end of a cylinder to its side is 1 minus the disk-to-disk factor.
>
> $$
> \begin{aligned}
>   F_{1R} &=   1 - F_{12} \\
>     &=  1 - 0.38197 \\
>     &= 0.61803
> \end{aligned}
> $$
>
> Enclosure with a reradiating surface (Siegel and Howell, 1968):
>
> $$
> \begin{aligned}
>   q_{1} &=  \frac{  \sigma  \cdot  \left(  {T_{1}}^{4} - {T_{2}}^{4}  \right)  }{ \frac{  1 - \epsilon_{1}  }{  \epsilon_{1}  \cdot  A_{1}  } + \frac{ 1 }{  A_{1}  \cdot  F_{12}  + \frac{ 1 }{ \frac{ 1 }{  A_{1}  \cdot  F_{1R}  } + \frac{ 1 }{  A_{1}  \cdot  F_{1R}  } } } + \frac{  1 - \epsilon_{2}  }{  \epsilon_{2}  \cdot  A_{1}  } } \\
>     &= \frac{  5.6704\times 10^{-8}\ \frac{\mathrm{W}}{\left(\mathrm{K}^{4} \cdot \mathrm{m}^{2}\right)}  \cdot  \left(  {\left(1200\ \mathrm{K} \right)}^{4} - {\left(700\ \mathrm{K} \right)}^{4}  \right)  }{ \frac{  1 - 0.8{\color{gray}{70}}  }{  0.8{\color{gray}{70}}  \cdot  0.19635\ \mathrm{m}^{2}  } + \frac{ 1 }{  0.19635\ \mathrm{m}^{2}  \cdot  0.38197  + \frac{ 1 }{ \frac{ 1 }{  0.19635\ \mathrm{m}^{2}  \cdot  0.61803  } + \frac{ 1 }{  0.19635\ \mathrm{m}^{2}  \cdot  0.61803  } } } + \frac{  1 - 0.8{\color{gray}{90}}  }{  0.8{\color{gray}{90}}  \cdot  0.19635\ \mathrm{m}^{2}  } } \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) \\
>     &= \left(11{\color{gray}{.87}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.55}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> where $q_{1}$ is the net radiation leaving surface 1, $T_{1}$ is the temperature of surface 1, $T_{2}$ is the temperature of surface 2, $\epsilon_{1}$ is the emissivity of surface 1, $A_{1}$ is the area of surface 1, $F_{12}$ is the view factor from 1 to 2, $F_{1R}$ is the view factor from 1 to the reradiating surface, $A_{1}$ is the area of surface 2, $F_{1R}$ is the view factor from 2 to the reradiating surface, and $\epsilon_{2}$ is the emissivity of surface 2. $q_{2} = -q_1$. The reradiating surface's radiosity, and so its temperature, lies between $J_{1}$ and $J_{2}$ as its two space resistances divide the difference. Its emissivity doesn't matter.
>
> Two-surface enclosure (Siegel and Howell, 1968), for geometry = parallel planes:
>
> $$
> \begin{aligned}
>   q_{\mathrm{planes}} &=  \frac{   A_{1}  \cdot  \sigma   \cdot  \left(  {T_{1}}^{4} - {T_{2}}^{4}  \right)  }{  \frac{ 1 }{ \epsilon_{1} } + \frac{ 1 }{ \epsilon_{2} } - 1  } \\
>     &= \frac{   0.19635\ \mathrm{m}^{2}  \cdot  5.6704\times 10^{-8}\ \frac{\mathrm{W}}{\left(\mathrm{K}^{4} \cdot \mathrm{m}^{2}\right)}   \cdot  \left(  {\left(1200\ \mathrm{K} \right)}^{4} - {\left(700\ \mathrm{K} \right)}^{4}  \right)  }{  \frac{ 1 }{ 0.8{\color{gray}{70}} } + \frac{ 1 }{ 0.8{\color{gray}{90}} } - 1  } \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) \\
>     &= \left(1{\color{gray}{6.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.0}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> where $q_{\mathrm{planes}}$ is the net radiation from surface 1 to surface 2. Its three resistances are in series: $(1 - \varepsilon_1)/(\varepsilon_1\thinspace A_{1})$, $1/(A_{1}\thinspace F_{12})$ and $(1 - \varepsilon_2)/(\varepsilon_2\thinspace A_{2})$. Surface 1 is the inner one of the cylinders and spheres; for parallel planes $A_{1}$ is either's area.
<!-- kj:end -->

Only 38 percent of what leaves the heater goes straight to the steel, yet the steel receives 11.9 kW, about three quarters of the 16 kW that infinite planes would exchange. The insulated wall keeps nothing: all that lands on it leaves again, and much of that reaches the steel. The size is reasonable, since a blackbody as large as the heater emits 23 kW at 1200 K. The ± on each rate comes from the two emissivities, which the table gives to about 5 percent.

## Where to go from here

- Enclosures of three or more surfaces, and view factors between flat polygons: [Radiation in an enclosure](../../../../docs/radiation.md).
- Emissivities and solar absorptivities of real surfaces: [Heat-transfer properties](../../../../docs/heat-transfer-properties.md).
- The convection that usually acts beside radiation, and is about as large at room temperature: [Free and mixed convection](free-convection.md).
- A body that cools by radiation over time: [Transient conduction](transient-conduction.md).
