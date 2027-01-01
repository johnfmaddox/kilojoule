---
title: Units and quantities
updated: 2026-12-31
---

# Units and quantities

Every value in a kiloJoule notebook is a *quantity*: a number with its units. The units go through each calculation with the number, so a result arrives in the right units, a conversion is never forgotten, and units that can't be combined stop the calculation at the line with the mistake. The quantities come from the [Pint](https://pint.readthedocs.io) library, with kiloJoule's own rules for temperatures and for substances.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
-->

## Writing a quantity

`Quantity(value, units)` makes one. `from kilojoule.symbols import *` gives the name, along with `qty`, a short form that takes the same arguments.

```python
p_1 = Quantity(250, "kPa")
Vdot = Quantity(12, "ft^3/min")
k_wall = qty(0.72, "W/m/K")          # the same thing, shorter
L = qty("15 cm")                     # the number and its units as one text
```

The units are text, written as you'd say them:

| Written | Means |
| --- | --- |
| `"kPa"`, `"MW"`, `"mm"`, `"µm"` or `"um"` | SI units with their prefixes |
| `"kJ/kg/K"`, `"kJ/(kg*K)"` | a quotient, either way |
| `"m^3"`, `"m**3"`, `"1/s"` | powers and reciprocals |
| `"N*m"`, `"N m"` | a product |
| `"psi"`, `"ft"`, `"lbm"`, `"Btu"`, `"hp"`, `"degR"` | US customary units (`"lbm"` and `"lb"` are the pound mass, `"lbf"` the pound force) |
| `"atm"`, `"bar"`, `"mmHg"`, `"inHg"` | other pressures |
| `"percent"`, `"%"`, `"deg"`, `"rpm"` | a fraction, an angle, a speed of rotation |
| `"kWh"`, `"cfm"`, `"gal/min"`, `"USD"` | energy on a bill, air and water flows, and money (`"USD/kWh"`) |
| `"degC"`, `"degF"`, `"K"`, `"degR"`, `"delta_degC"` | temperatures ([below](#temperatures)) |

A unit kiloJoule doesn't know is an error that says so:

<!-- kj:raises -->
```python
Quantity(30, "psig")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> UndefinedUnitError: 'psig' is not defined in the unit registry
> ```
<!-- kj:end -->

## Calculating

Arithmetic keeps the units. Values in different units of the same kind go together, converted to the units of the first. The units of a product or a quotient are whatever its factors give:

```python
%%kilojoule
L_total = Quantity(15, "cm") + Quantity(2, "in")
A = Quantity(0.4, "m")*Quantity(0.25, "m")
m = Quantity(1.2, "kg/m^3")*A*Quantity(3, "m")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   L_{\mathrm{total}} &=  15\ \mathrm{cm} + 2\ \mathrm{in} \\
>     &= 15\ \mathrm{cm} + 2\ \mathrm{in} \cdot \left( \frac{ 2.54\ \mathrm{cm} }{ 1\ \mathrm{in} } \right) \\
>     &= 20.08\ \mathrm{cm}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A &=   0.4\ \mathrm{m}  \cdot  0.25\ \mathrm{m}   = \left(0.1{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.014}}}\right)\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   m &=    1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  A   \cdot  3\ \mathrm{m} \\
>     &=   1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  0.1{\color{gray}{00}}\ \mathrm{m}^{2}   \cdot  3\ \mathrm{m} \\
>     &= \left(0.3{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.054}}}\right)\ \mathrm{kg}
> \end{aligned}
> $$
<!-- kj:end -->

Units that can't go together are an error on the line that tried:

<!-- kj:raises -->
```python
Quantity(15, "cm") + Quantity(3, "s")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> DimensionalityError: Cannot convert from 'centimeter' ([length]) to 'second' ([time])
> ```
<!-- kj:end -->

The math functions that come with `from kilojoule.symbols import *` (`sqrt`, `exp`, `ln`, `log10`, `sin`, `cos` and the rest) take quantities. A root keeps its units. An exponential or a logarithm needs a pure number, so give it a ratio:

```python
%%kilojoule
D = sqrt(4*A/pi)
r_p = ln(Quantity(800, "kPa")/Quantity(100, "kPa"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   D &=  \sqrt{\frac{  4  \cdot  A  }{ \pi }} \\
>     &= \sqrt{\frac{  4  \cdot  0.1{\color{gray}{00}}\ \mathrm{m}^{2}  }{  3.1416  }} \\
>     &= \left(0.3{\color{gray}{57}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.026}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   r_{p} &=  \mathrm{ ln }\left( \frac{ 800\ \mathrm{kPa} }{ 100\ \mathrm{kPa} } \right)  = 2.0794 
> \end{aligned}
> $$
<!-- kj:end -->

## Converting

`.to(units)` converts. In a `%%kilojoule` cell the conversion is shown as a factor equal to one, so the reader sees where the number changed. Convert at the end of the line that needs it:

```python
%%kilojoule
Vel = (Vdot/A).to("m/s")
A_cm = A.to("cm^2")
eta = (Quantity(3.2, "kW")/Quantity(4.1, "kW")).to("percent")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{Vel} &=  \frac{ \dot{V} }{ A } \\
>     &= \frac{ 12\ \frac{\mathrm{ft}^{3}}{\mathrm{min}} }{ 0.1{\color{gray}{00}}\ \mathrm{m}^{2} } \cdot \left( \frac{ 1\ \mathrm{m}/\mathrm{s} }{ 2118.88\ \mathrm{ft}^{3}/\left(\mathrm{m}^{2} \cdot \mathrm{min}\right) } \right) \\
>     &= \left(0.05{\color{gray}{66}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0081}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{\mathrm{cm}} &=  A  = 0.1{\color{gray}{00}}\ \mathrm{m}^{2} \cdot \left( \frac{ 10000\ \mathrm{cm}^{2} }{ 1\ \mathrm{m}^{2} } \right) = \left(1{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.14}}}\right)\times 10^{3}\ \mathrm{cm}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \eta &=  \frac{ 3.2\ \mathrm{kW} }{ 4.1\ \mathrm{kW} } \\
>     &= \frac{ 3.2\ \mathrm{kW} }{ 4.1\ \mathrm{kW} } \cdot \left( \frac{ 100\ \verb!%! }{ 1 } \right) \\
>     &= \left(7{\color{gray}{8.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.8}}}\right)\ \verb!%!
> \end{aligned}
> $$
<!-- kj:end -->

- **A lowercase `n` in the show letters** turns the factors off: `display={"show": "Snr"}` for a notebook, `%%kilojoule --show Snr` for a cell, and `#[show=snr]` or `#[factors=off]` for one line ([Stages in detail](calculations.md#stages-in-detail)). The value is then shown converted, with no factor.
- **A quantity's number alone** is `x.magnitude`, in the units it has, or `x.to("kPa").magnitude` in units you name. A pure number is `float(x)`. Use them where something outside kiloJoule needs a plain number, such as a plotting call.
- **Comparisons convert too:** `Quantity(5, "ft") > Quantity(1, "m")` is `True`.

## Temperatures

A temperature can mean a point on a scale or a difference between two points, and the two convert differently: 25 °C is 298.15 K, while a rise of 25 °C is a rise of 25 K. kiloJoule keeps them apart.

| Kind | Units | Written |
| --- | --- | --- |
| a temperature | °C, °F | `Quantity(25, "degC")` |
| an absolute temperature | K, °R | `Quantity(298.15, "K")`, or `T.to("K")` |
| a temperature difference | Δ°C, Δ°F | `Quantity(10, "delta_degC")`, or one temperature minus another |

```python
T_1 = Quantity(25, "degC")
T_2 = Quantity(180, "degC")
c_p = Quantity(1.005, "kJ/kg/K")
```

```python
%%kilojoule
Delta_T = T_2 - T_1
q = c_p*(T_2 - T_1)
T_3 = T_2 + Quantity(10, "delta_degC")
T_ratio = T_2.to("K")/T_1.to("K")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \Delta{}T &=   T_{2} - T_{1} \\
>     &=  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C} \\
>     &= 155\ \mathrm{\Delta {}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=   c_{p}  \cdot  \left(  T_{2} - T_{1}  \right) \\
>     &=  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}  \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(155.7{\color{gray}{75}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.088}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{3} &=  T_{2} + 10\ \mathrm{\Delta {}^{\circ}C} \\
>     &= 180\ \mathrm{{}^{\circ}C} + 10\ \mathrm{\Delta {}^{\circ}C} \\
>     &= 190\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{ratio}} &=  \frac{ T_{2} }{ T_{1} } \\
>     &= \frac{ 453.15\ \mathrm{K} }{ 298.15\ \mathrm{K} } \\
>     &= 1.5199
> \end{aligned}
> $$
<!-- kj:end -->

- **One temperature minus another is a difference.** It cancels against the K of a specific heat, so `c_p*(T_2 - T_1)` is in kJ/kg.
- **A temperature plus or minus a difference is a temperature.**
- **Multiplying or dividing a temperature needs an absolute one.** `T_2/T_1` with both in °C has no single meaning, so it's an error. Write `T_2.to("K")/T_1.to("K")`. The same goes for an average: `(T_1.to("K") + T_2.to("K"))/2`.

<!-- kj:raises -->
```python
%%kilojoule
T_ratio = T_2/T_1
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{\mathrm{ratio}} &=  \frac{ T_{2} }{ T_{1} } \\
>     &= \frac{ 180\ \mathrm{{}^{\circ}C} }{ 25\ \mathrm{{}^{\circ}C} } \\
>     &= ??
> \end{aligned}
> $$
>
> ```text
> Traceback, your own code only: %%kilojoule --traceback shows all of it
>
> Cell In[11], line 2
> ----> 2 T_ratio = T_2/T_1
>                   ^^^^^^^
>
> OffsetUnitCalculusError: Ambiguous operation with offset unit (degree_Celsius, degree_Celsius). See https://pint.readthedocs.io/en/stable/user/nonmult.html for guidance.
> A temperature in °C or °F is in an offset unit, which can't be multiplied, divided or raised to a power. Use T.to('K') (or 'degR') for the absolute temperature, or subtract two temperatures for a difference. Temperatures in a kiloJoule table, or from a property object, are already absolute.
> ```
<!-- kj:end -->

- **Temperatures from the states table and from property lookups are absolute**, and are shown in the unit `kj.setup(..., T="degC")` names. So `temperature[2]/temperature[1]` and `temperature[1]*(pressure[2]/pressure[1])**0.286` work as written, and the stage with values shows the K that was used ([State and process tables](tables.md)).
- **A value in K taken from a temperature in °C is ambiguous.** In `T_1 - x` with `x` in K, `x` could be a temperature or a difference, and the two give different answers. kiloJoule raises `AmbiguousTemperatureError` and asks which: write a difference in `delta_degC`, or make both absolute with `.to("K")`.

## Angles

An angle is a quantity in `rad`, `deg` or `turn` (a revolution), and an angular speed in `rad/s`, `deg/s` or `rpm`. A radian is a length divided by a length, so it has no place in the units of a speed or a power. kiloJoule drops it from a product or a quotient with another unit, which gives the units a hand calculation writes:

```python
%%kilojoule
omega = Quantity(12, "rad/s")
alpha = Quantity(4, "rad/s^2")
r = Quantity(0.15, "m")
v = omega*r
a_t = alpha*r
a_n = omega**2*r
period = 2*pi/omega
theta = alpha*Quantity(3, "s")**2/2
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \omega &=  12\ \frac{\mathrm{rad}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \alpha &=  4\ \frac{\mathrm{rad}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   r &=  \left(0.15{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v &=   \omega  \cdot  r \\
>     &=  12\ \frac{\mathrm{rad}}{\mathrm{s}}  \cdot  0.15\ \mathrm{m} \\
>     &= \left(1.8{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.068}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{t} &=   \alpha  \cdot  r \\
>     &=  4\ \frac{\mathrm{rad}}{\mathrm{s}^{2}}  \cdot  0.15\ \mathrm{m} \\
>     &= \left(0.6{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.023}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   a_{n} &=   {\omega}^{2}  \cdot  r \\
>     &=  {\left(12\ \frac{\mathrm{rad}}{\mathrm{s}} \right)}^{2}  \cdot  0.15\ \mathrm{m} \\
>     &= \left(21{\color{gray}{.60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.81}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}^{2}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{period} &=  \frac{  2  \cdot  \pi  }{ \omega } \\
>     &= \frac{  2  \cdot   3.1416   }{ 12\ \frac{\mathrm{rad}}{\mathrm{s}} } \\
>     &= 0.5236\ \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta &=  \frac{  \alpha  \cdot  {3\ \mathrm{s}}^{2}  }{ 2 } \\
>     &= \frac{  4\ \frac{\mathrm{rad}}{\mathrm{s}^{2}}  \cdot  {\left(3\ \mathrm{s} \right)}^{2}  }{ 2 } \\
>     &= 18.0\ \mathrm{rad}
> \end{aligned}
> $$
<!-- kj:end -->

- **An angle alone or with time keeps its unit:** `rad`, `rad/s`, `rad/s^2`, as `theta` does above.
- **Degrees, revolutions and rpm are converted to radians first**, and the factor is shown, so an arc length or a rim speed comes out right whatever the angle was typed in:

```python
%%kilojoule
arc = Quantity(30, "deg")*r
v_rim = Quantity(1200, "rpm")*r
P_shaft = (Quantity(10, "N*m")*Quantity(1200, "rpm")).to("kW")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{arc} &=   30\ \mathrm{deg}  \cdot  r \\
>     &= 30\ \mathrm{deg}  \cdot  0.15\ \mathrm{m} \cdot \left( \frac{ 1 }{ 57.29578\ \mathrm{deg} } \right) \\
>     &= \left(0.07{\color{gray}{85}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0030}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{\mathrm{rim}} &=   1200\ \mathrm{rpm}  \cdot  r \\
>     &= 1200\ \mathrm{rpm}  \cdot  0.15\ \mathrm{m} \cdot \left( \frac{ 1 }{ 9.549297\ \mathrm{rpm} \cdot \mathrm{s} } \right) \\
>     &= \left(18{\color{gray}{.85}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.71}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   P_{\mathrm{shaft}} &=   10\ \mathrm{m} \cdot \mathrm{N}  \cdot  1200\ \mathrm{rpm} \\
>     &= 10\ \mathrm{m} \cdot \mathrm{N}  \cdot  1200\ \mathrm{rpm} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 9549.297\ \mathrm{m} \cdot \mathrm{N} \cdot \mathrm{rpm} } \right) \\
>     &= 1.2566\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

- **Units you type or ask for are kept.** A torsional stiffness typed as `Quantity(500, "N*m/rad")` stays in N·m/rad, and `.to("N*m/rad")` gives it back after a calculation. The rule is for the result of a product, a quotient or a power.
- **An angular speed from a speed and a radius** is in 1/s, since nothing in `v/r` says it is an angle. Convert it to say so: `(v/r).to("rad/s")`.

### Frequency

A frequency in Hz counts cycles per second. Converted to an angular speed, each cycle is 2π radians, and the factor is shown:

```python
%%kilojoule
f = Quantity(50, "Hz")
omega_f = f.to("rad/s")
n = f.to("rpm")
tau = (1/f).to("ms")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   f &=  50\ \mathrm{Hz} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \omega_{f} &=  f  = 50\ \mathrm{Hz} \cdot \left( \frac{ 6.283185\ \mathrm{rad}/\mathrm{s} }{ 1\ \mathrm{Hz} } \right) = 314.16\ \frac{\mathrm{rad}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   n &=  f  = 50\ \mathrm{Hz} \cdot \left( \frac{ 60\ \mathrm{rpm} }{ 1\ \mathrm{Hz} } \right) = 3000.0\ \mathrm{rpm}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \tau &=  \frac{ 1 }{ f } \\
>     &= \frac{ 1 }{ 50\ \mathrm{Hz} } \cdot \left( \frac{ 1000\ \mathrm{Hz} \cdot \mathrm{ms} }{ 1 } \right) \\
>     &= 20.0\ \mathrm{ms}
> \end{aligned}
> $$
<!-- kj:end -->

> [!warning] Convert, don't multiply
>
> Write `f.to("rad/s")` for ω = 2πf. The product `2*pi*f` is still in Hz, so converting it to rad/s multiplies by 2π a second time. The factor in the output shows it.

Between Hz and 1/s nothing changes: `(1/period).to("Hz")` is the number it was.

## Pure numbers

A ratio of two quantities in the same units is a pure number. It's still a quantity, with no units, and it converts to a percent:

```python
%%kilojoule
x = Quantity(1.2, "kg")/Quantity(4.8, "kg")
x_percent = x.to("percent")
theta = Quantity(30, "deg")
F_x = Quantity(200, "N")*cos(theta)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   x &=  \frac{ 1.2\ \mathrm{kg} }{ 4.8\ \mathrm{kg} }  = 0.2{\color{gray}{50}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.012}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   x_{\mathrm{percent}} &=  x  = 0.2{\color{gray}{50}} \cdot \left( \frac{ 100\ \verb!%! }{ 1 } \right) = \left(2{\color{gray}{5.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.2}}}\right)\ \verb!%!
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta &=  30\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   F_{x} &=   200\ \mathrm{N}  \cdot  \mathrm{ cos }\left( \theta \right) \\
>     &=  200\ \mathrm{N}  \cdot  \mathrm{ cos }\left( 30\ \mathrm{deg} \right) \\
>     &= 173.21\ \mathrm{N}
> \end{aligned}
> $$
<!-- kj:end -->

## Several values at once

A quantity can hold a list of numbers with one unit. Calculations then work on every value, which is how a plot's curve or a table of cases is made:

```python
%%kilojoule
T_s = Quantity([40, 60, 80], "degC")
h = Quantity(25, "W/m^2/K")
q_flux = h*(T_s - Quantity(20, "degC"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{s} &=  \begin{pmatrix}40 & 60 & 80\end{pmatrix}\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h &=  25\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{flux}} &=   h  \cdot  \left(  T_{s} - 20\ \mathrm{{}^{\circ}C}  \right) \\
>     &=  25\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  \left(  \begin{pmatrix}40 & 60 & 80\end{pmatrix}\ \mathrm{{}^{\circ}C} - 20\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \begin{pmatrix}500 & 1000 & 1500\end{pmatrix}\ \frac{\mathrm{W}}{\mathrm{m}^{2}}
> \end{aligned}
> $$
<!-- kj:end -->

## Units of a substance

A property of a substance has that substance in its units: water's enthalpy is in kJ per kg of water, and humid air's in kJ per kg of dry air. The label is the small letter after kg in an output. It keeps amounts of different things apart: a kilogram of dry air and a kilogram of water vapor don't cancel, so a humidity ratio stays kg of water per kg of dry air. A plain kg or kmol takes on the substance of what it's multiplied by. [Substances](substances.md#units-of-a-substance) has the rules.

## Constants

`kj.constants` has the constants a course uses, each with its units:

```python
%%kilojoule
g = kj.constants.gravity
sigma = kj.constants.stefan_boltzmann
R_u = kj.constants.universal_gas_constant
rho_w = kj.constants.density_water
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   g &=  \underset{ constants }{ gravity }  = 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma &=  \underset{ constants }{ \verb!stefan_boltzmann! }  = 5.6704\times 10^{-8}\ \frac{\mathrm{W}}{\left(\mathrm{K}^{4} \cdot \mathrm{m}^{2}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \overline{R} &=  \underset{ constants }{ \verb!universal_gas_constant! }  = 8.3145\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kmol}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{H_2O}} &=  \underset{ constants }{ \verb!density_water! }  = 999.97\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} 
> \end{aligned}
> $$
<!-- kj:end -->

## From here

- [Calculations with `%%kilojoule`](calculations.md): how a calculation is shown.
- [Setting up a notebook](setup.md): the unit system a notebook's tables and properties use.
- [Substances](substances.md): property lookups, which answer in the notebook's units.
