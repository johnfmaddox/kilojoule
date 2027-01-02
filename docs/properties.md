---
title: Properties of substances
---

# Properties of substances

Nearly every engineering calculation needs a number that describes a material: how dense water is, how much energy it takes to warm air, how well copper conducts heat. These numbers are *properties*. This page introduces what a property is, why its value depends on the state a substance is in, and which of kiloJoule's property models to use. The pages after it in this section cover each model in full.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
-->

## A property belongs to a state

A property has no single value. Water's density is about 998 kg/m³ at room conditions and less than 1 kg/m³ as steam. What fixes the value is the *state* of the substance: the condition it is in, described by quantities such as its temperature and its pressure.

For a simple substance, two independent properties fix the state, and with it every other property. So a property lookup is a question with two givens: the density *at* this temperature *and* this pressure. That is how every lookup in kiloJoule is written. Open the substance by its name, then ask for a property with the two values you know:

```python
water = kj.realfluid.Properties("water")
```

```python
%%kilojoule
T_1 = Quantity(20, "degC")
p_1 = Quantity(1, "atm")
rho_1 = water.density(temperature=T_1, pressure=p_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{1} &=  20\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{1} &=  1\ \mathrm{atm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{1} &=  \underset{ \mathrm{water} }{ \mathrm{density} }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
<!-- kj:end -->

The output shows the state that was asked for, under the property's name. A lookup at the wrong pressure is there to be seen. See [State and properties](formulas/concepts/state-and-properties.md) for the idea, and [State and process tables](tables.md) for keeping the states of a problem in one table.

## Liquid, vapor, and the two together

Heat water at a fixed pressure and its temperature rises until it starts to boil. From there the temperature holds still while liquid turns to vapor. During boiling, temperature and pressure are tied to each other, so the two of them no longer fix the state: a pot that has just started to boil and one that has nearly boiled dry are at the same temperature and pressure.

In that region a second property is needed, and the usual one is the *quality*: the fraction of the mass that is vapor, from 0 for liquid about to boil to 1 for vapor about to condense. The energy it takes to boil a kilogram of water at 80 °C is the difference between the two ends:

```python
%%kilojoule
T_f = Quantity(80, "degC")
h_f = water.specific_enthalpy(temperature=T_f, quality=0)
h_g = water.specific_enthalpy(temperature=T_f, quality=1)
h_fg = h_g - h_f
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{f} &=  80\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{f} &=  \underset{ \mathrm{water} }{ \mathrm{specific\ enthalpy} }\left( T = T_{f}, x = 0 \right)  = \underset{ \mathrm{water} }{ h }\left( T = 80\ \mathrm{{}^{\circ}C}, x = 0 \right) = \left(335{\color{gray}{.01}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.67}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{g} &=  \underset{ \mathrm{water} }{ \mathrm{specific\ enthalpy} }\left( T = T_{f}, x = 1 \right)  = \underset{ \mathrm{water} }{ h }\left( T = 80\ \mathrm{{}^{\circ}C}, x = 1 \right) = \left(264{\color{gray}{3.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.3}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{fg} &=   h_{g} - h_{f} \\
>     &=  264{\color{gray}{3.0}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 335{\color{gray}{.01}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} \\
>     &= \left(230{\color{gray}{8.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.6}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
<!-- kj:end -->

See [Saturation and quality](formulas/concepts/saturation-and-quality.md), and [Property diagrams](property-diagrams.md) to see the liquid, vapor and two-phase regions drawn.

## Which model to use

A property value comes from a model: an equation fitted to measurements. kiloJoule has several, and they are asked the same way. The difference is what each one covers.

| The substance is | Use | What it covers |
| --- | --- | --- |
| a fluid that may be liquid, vapor or both: water, a refrigerant, carbon dioxide | `kj.realfluid.Properties("water")` | An equation of state fitted across liquid and vapor. The most accurate choice, and the one to use near boiling or at high pressure. |
| a gas well away from condensing: air, combustion products | `kj.idealgas.Properties("air")` | The ideal gas law, with specific heats that vary with temperature. Simpler, and right at low pressure. |
| air with water vapor in it | `kj.humidair.Properties()` | What a psychrometric chart gives: humidity, dew point and wet-bulb temperature ([Humid air](humid-air.md)). |
| a solid: a metal, an insulation, a building material | `kj.solid.Properties("copper")` | Conductivity, specific heat and density at a temperature, and the emissivity of a surface ([Heat-transfer properties](heat-transfer-properties.md)). |

The first two can disagree, and the size of the disagreement is the reason to know which you are using. Steam at 400 °C and 3 MPa, by both:

```python
steam = kj.realfluid.Properties("water")
vapor = kj.idealgas.Properties("water")
```

```python
%%kilojoule
T_2 = Quantity(400, "degC")
p_2 = Quantity(3, "MPa")
rho_real = steam.density(temperature=T_2, pressure=p_2)
rho_ideal = vapor.density(temperature=T_2, pressure=p_2)
difference = ((rho_real - rho_ideal)/rho_real).to("percent")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{2} &=  400\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{2} &=  3\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{real}} &=  \underset{ \mathrm{steam} }{ \mathrm{density} }\left( T = T_{2}, p = p_{2} \right)  = \underset{ \mathrm{steam} }{ \rho }\left( T = 400\ \mathrm{{}^{\circ}C}, p = 3\ \mathrm{MPa} \right) = \left(10.06{\color{gray}{25}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0050}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{ideal}} &=  \underset{ \mathrm{vapor} }{ \mathrm{density} }\left( T = T_{2}, p = p_{2} \right)  = \underset{ \mathrm{vapor} }{ \rho }\left( T = 400\ \mathrm{{}^{\circ}C}, p = 3\ \mathrm{MPa} \right) = 9.6564\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{difference} &=  \frac{  \rho_{\mathrm{real}} - \rho_{\mathrm{ideal}}  }{ \rho_{\mathrm{real}} } \\
>     &= \frac{  10.06{\color{gray}{25}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} - 9.6564\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  }{ 10.06{\color{gray}{25}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 100\ \verb!%! }{ 1 } \right) \\
>     &= \left(4.0{\color{gray}{35}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.048}}}\right)\ \verb!%!
> \end{aligned}
> $$
<!-- kj:end -->

They differ by 4 %. At this pressure the molecules are close enough to attract one another, which the ideal gas law leaves out. At atmospheric pressure the two agree closely. See [Ideal gas](formulas/concepts/ideal-gas.md) and [Equations of state](formulas/concepts/equations-of-state.md).

## Where the values come from

Every value has a published source: CoolProp's equations of state for the real fluids, NASA's fits for the ideal gases, and handbooks and standards for the solids. Each source says how well it agrees with measurements, and a property comes with that uncertainty, so a result calculated from it carries the doubt in its data as well as in your measurements ([Uncertainty](uncertainty.md#properties)). `kj.Sources()` at the end of a notebook lists the sources it used ([Sources](sources.md)).

## The pages in this section

| To do this | Read |
| --- | --- |
| Name a substance, by its name, formula or CAS number, and make mixtures | [Substances](substances.md) |
| Keep a problem's states in a table and calculate with its columns | [State and process tables](tables.md) |
| Draw a cycle on a $T$-$s$ or $p$-$h$ diagram | [Property diagrams](property-diagrams.md) |
| Work with air and water vapor | [Humid air](humid-air.md) |
| Look up a solid, a liquid or a surface for a heat transfer problem | [Heat-transfer properties](heat-transfer-properties.md) |
| Find enthalpies of formation and heating values | [Combustion tables](combustion-tables.md) |
| Know what zero a property is measured from | [Property conventions](conventions.md) |
| Find a property's full name and its symbol | [Property names](property-names.md) |
