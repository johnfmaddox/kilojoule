---
title: Humid air
updated: 2026-12-27
---

# Humid air

Humid air is dry air with water vapor in it. `kj.humidair` gives its properties the way a psychrometric chart does: from the temperature and one measure of the moisture, at a pressure. The `"humid air"` preset sets up a states table with the columns these problems use.

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("humid air")
humid_air = kj.humidair.Properties()
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule set up for humid air: kSI units, T in °C, states and processes tables empty.
> ```
<!-- kj:end -->

- The preset's units are kSI with temperatures in °C. `kj.setup("humid air", units="USCS")` gives psi, Btu and °F.
- The pressure is 1 atm unless you give another: `kj.humidair.Properties(pressure=Quantity(85, "kPa"))`, or `pressure=` in one lookup. A plain number is read in the unit system's units: `T=25` is 25 °C in a °C system.

## Looking up a property

A lookup takes two things that fix the state: usually the temperature, and one of the relative humidity, the humidity ratio, the wet-bulb temperature or the dew point.

```python
T_1 = Quantity(30, "degC")
rel_hum_1 = 0.5
```

```python
%%kilojoule
omega_1 = humid_air.humidity_ratio(temperature=T_1, relative_humidity=rel_hum_1)
h_1 = humid_air.specific_enthalpy(temperature=T_1, relative_humidity=rel_hum_1)
T_wb_1 = humid_air.wet_bulb_temperature(temperature=T_1, relative_humidity=rel_hum_1)
T_dp_1 = humid_air.dew_point_temperature(temperature=T_1, relative_humidity=rel_hum_1)
v_1 = humid_air.specific_volume(temperature=T_1, relative_humidity=rel_hum_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \omega_{1} &=  \underset{ \verb!humid_air! }{ \mathrm{humidity\ ratio} }\left( T = T_{1}, \phi = \phi_{1} \right)  = \underset{ \verb!humid_air! }{ \omega }\left( T = 30\ \mathrm{{}^{\circ}C}, \phi =  0.5  \right) = \left(0.0133{\color{gray}{73}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000067}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{1} &=  \underset{ \verb!humid_air! }{ \mathrm{specific\ enthalpy} }\left( T = T_{1}, \phi = \phi_{1} \right)  = \underset{ \verb!humid_air! }{ h }\left( T = 30\ \mathrm{{}^{\circ}C}, \phi =  0.5  \right) = \left(64{\color{gray}{.36}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.64}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{wb},1} &=  \underset{ \verb!humid_air! }{ \mathrm{wet\ bulb\ temperature} }\left( T = T_{1}, \phi = \phi_{1} \right)  = \underset{ \verb!humid_air! }{ T_{\mathrm{wb}} }\left( T = 30\ \mathrm{{}^{\circ}C}, \phi =  0.5  \right) = \left(22{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.10}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{dp},1} &=  \underset{ \verb!humid_air! }{ \mathrm{dew\ point\ temperature} }\left( T = T_{1}, \phi = \phi_{1} \right)  = \underset{ \verb!humid_air! }{ T_{\mathrm{dp}} }\left( T = 30\ \mathrm{{}^{\circ}C}, \phi =  0.5  \right) = \left(18{\color{gray}{.45}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.10}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{1} &=  \underset{ \verb!humid_air! }{ \mathrm{specific\ volume} }\left( T = T_{1}, \phi = \phi_{1} \right)  = \underset{ \verb!humid_air! }{ v }\left( T = 30\ \mathrm{{}^{\circ}C}, \phi =  0.5  \right) = \left(0.87{\color{gray}{70}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0018}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
<!-- kj:end -->

| Property | Short name | Full name | As an argument |
| --- | --- | --- | --- |
| dry-bulb temperature | `T` | `temperature` | `T=` |
| relative humidity, as a fraction | `rel_hum`, `phi` | `relative_humidity` | `rel_hum=` |
| humidity ratio | `omega`, `w` | `humidity_ratio` | `omega=` |
| wet-bulb temperature | `T_wb` | `wet_bulb_temperature` | `T_wb=` |
| dew-point temperature | `T_dp` | `dew_point_temperature` | `T_dp=` |
| specific enthalpy | `h` | `specific_enthalpy` | `h=` |
| specific volume | `v` | `specific_volume` | `v=` |
| specific entropy | `s` | `specific_entropy` | |
| specific heat at constant pressure | `c_p` | `isobaric_specific_heat` | |
| thermal conductivity, viscosity | `k`, `mu` | `thermal_conductivity`, `dynamic_viscosity` | |

- **Per kilogram of dry air.** The enthalpy, volume and entropy are per kg of dry air, which is the amount that stays the same as water is added or removed. The units say so: kJ/kg with a small *a*. `h_ha`, `v_ha` and `s_ha` are per kg of the mixture.
- **Give each value with its units.** The relative humidity is the exception: a fraction, `0.5`, or `Quantity(50, "percent")`.
- **The humidity ratio is kg of water per kg of dry air**, and a value you type needs those units: `Quantity(0.012, "kg_water/kg_dry_air")`. One that came from a lookup or the table already has them.
- **Any two that fix the state work.** A lookup can go the other way, to the temperature from an enthalpy and a humidity ratio:

```python
%%kilojoule
T_2 = humid_air.temperature(specific_enthalpy=h_1, humidity_ratio=Quantity(0.008, "kg_water/kg_dry_air"))
rel_hum_2 = humid_air.relative_humidity(temperature=T_2, humidity_ratio=Quantity(0.008, "kg_water/kg_dry_air"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{2} &=  \underset{ \verb!humid_air! }{ \mathrm{temperature} }\left( h = h_{1}, \omega = 0.008\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \right)  = \underset{ \verb!humid_air! }{ T }\left( h = 64{\color{gray}{.36}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}, \omega = 0.008\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \right) = \left(4{\color{gray}{3.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.6}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \phi_{2} &=  \underset{ \verb!humid_air! }{ \mathrm{relative\ humidity} }\left( T = T_{2}, \omega = 0.008\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \right)  = \underset{ \verb!humid_air! }{ \phi }\left( T = 4{\color{gray}{3.4}}\ \mathrm{{}^{\circ}C}, \omega = 0.008\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \right) = 0.1{\color{gray}{45}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.016}}}
> \end{aligned}
> $$
<!-- kj:end -->

## States in the table

The [states table](tables.md) works for humid air as it does for any substance: give a state two properties and its pressure, and `fix` looks up the rest. Here air is cooled and dried, from 32 °C and 60% relative humidity to 14 °C and 95%:

```python
pressure[1] = pressure[2] = Quantity(1, "atm")
temperature[1], relative_humidity[1] = Quantity(32, "degC"), 0.6
kj.states.fix(1, humid_air)
temperature[2], relative_humidity[2] = Quantity(14, "degC"), 0.95
kj.states.fix(2, humid_air)
kj.states.display();
```

<!-- kj:output -->
> [!example] Output
>
> **State Properties**
>
> |   | substance | $T$ [°C] | $p$ [kPa] | $v$ [m³/kg] | $h$ [kJ/kg] | $s$ [kJ/K/kg] | $y$ [] | $c_{v}$ [kJ/K/kg] | $c_{p}$ [kJ/K/kg] | $k$ [W/K/m] | $T_{\mathrm{wb}}$ [°C] | $T_{\mathrm{dp}}$ [°C] | $\phi$ [] | $\omega$ [ $\mathrm{kg}_ {\mathrm{w}}/\mathrm{kg}_ {\mathrm{a}}$ ] |
> | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
> | 1 | humid air | 32.00 | 101.3 | 0.8893 | 78.56 | 0.2764 | 0.02831 | 0.7440 | 1.041 | 0.0267 | 25.55 | 23.26 | 0.6000 | 0.018120 |
> | 2 | humid air | 14.00 | 101.3 | 0.8255 | 38.09 | 0.1385 | 0.01505 | 0.7309 | 1.024 | 0.0254 | 13.52 | 13.21 | 0.9500 | 0.009505 |
<!-- kj:end -->

The columns are the names you calculate with. The water removed and the heat removed, for each kilogram of dry air:

```python
water = kj.realfluid.Properties("water")
```

```python
%%kilojoule
Delta_omega = humidity_ratio[1] - humidity_ratio[2]
h_f = water.specific_enthalpy(temperature=temperature[2], quality=0)
q_out = specific_enthalpy[1] - specific_enthalpy[2] - Delta_omega*h_f
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \Delta{}\omega &=   {\omega}_{ 1 } - {\omega}_{ 2 } \\
>     &=  0.0181{\color{gray}{20}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} - 0.0095{\color{gray}{05}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}} \\
>     &= \left(0.0086{\color{gray}{15}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000043}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{f} &=  \underset{ \mathrm{water} }{ \mathrm{specific\ enthalpy} }\left( T = {T}_{ 2 }, x = 0 \right)  = \underset{ \mathrm{water} }{ h }\left( T = 14.0\ \mathrm{{}^{\circ}C}, x = 0 \right) = \left(58{\color{gray}{.79}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.12}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{out}} &=    {h}_{ 1 } - {h}_{ 2 }  -  \Delta{}\omega  \cdot  h_{f} \\
>     &=   78{\color{gray}{.56}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} - 38{\color{gray}{.09}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}  -  0.0086{\color{gray}{15}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}  \cdot  58{\color{gray}{.79}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} \\
>     &= \left(39{\color{gray}{.97}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.40}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
<!-- kj:end -->

## The psychrometric chart

`psychrometric_chart()` draws the chart, and states and processes go on it as they do on any [property diagram](property-diagrams.md).

```python
chart = humid_air.psychrometric_chart()
for state in [1, 2]:
    chart.plot_state(kj.states[state])
chart.plot_process(kj.states[1], kj.states[2], path="straight");
```

<!-- kj:output -->
> [!example] Output
>
> ![Humidity Ratio-Temperature Diagram for humidair](_static/guides/humid-air-6.png)
>
> *Humidity Ratio-Temperature Diagram for humidair*
<!-- kj:end -->

## Where enthalpy is zero

Dry air's enthalpy and entropy are zero at 0 °C and 1 atm, and water's are the steam tables', as ASHRAE's charts have them. So the enthalpy of liquid water from `kj.realfluid` goes into the same balance as the humid air's, as `h_f` does above. [Property conventions](conventions.md) says how to choose another zero.

## From here

- [State and process tables](tables.md): fixing states and tabulating processes.
- [Property diagrams](property-diagrams.md): the calls a chart takes.
- [Units and quantities](units.md#units-of-a-substance): why kg of water and kg of dry air don't cancel.
