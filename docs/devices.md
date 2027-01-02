---
title: Compressors, turbines, pumps and other devices
status: draft
updated: 2026-12-31
---

# Compressors, turbines, pumps and other devices

`kj.devices` has seven steady-flow devices: a `Compressor`, a `Turbine`, a `Pump`, a `Fan`, a `Nozzle`, a `Diffuser` and a `Valve`. You say what the fluid is as it enters and what is known of the device (its outlet pressure, its efficiency), and it finds the outlet state, and the work and the power or the velocity.

```python
import kilojoule as kj
from kilojoule.symbols import *

r134a = kj.realfluid.Properties('R134a')
compressor = kj.devices.Compressor(r134a)
compressor.inlet(p=Quantity(200, 'kPa'), x=1)
compressor.solve(p_out=Quantity(1, 'MPa'), efficiency=0.8, m_dot=Quantity(0.05, 'kg/s'))
```

The results are read from the device. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
T_out = compressor.T_out.to('degC')
h_out = compressor.h_out
w_in = compressor.w_in
Wdot_in = compressor.power_in
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{\mathrm{out}} &=  \underset{ compressor }{ \verb!T_out! }  = \left(53.3{\color{gray}{97}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.073}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{\mathrm{out}} &=  \underset{ compressor }{ \verb!h_out! }  = \left(43{\color{gray}{4.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.4}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   w_{\mathrm{in}} &=  \underset{ compressor }{ \verb!w_in! }  = \left(41{\color{gray}{.91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.47}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{in}} &=  \underset{ compressor }{ \verb!power_in! }  = \left(2{\color{gray}{.10}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \mathrm{kW} 
> \end{aligned}
> $$
<!-- kj:end -->

These are the calculations a thermodynamics problem works a line at a time, and each device shows them that way ([below](#showing-the-steps)). The device is for what comes after: the same lines for every machine in a cycle, an outlet that goes straight into a [heat exchanger](exchangers.md), and a design to change and solve again.

> [!note] The efficiency is yours to give
>
> There are no maps of a particular machine here. The efficiency comes from the maker's data or the problem's statement, and it stays what you gave when the flow or the pressures change.

## The inlet

The fluid is a property object, `kj.realfluid.Properties('R134a')` or `kj.idealgas.Properties('Air')`. `inlet(...)` takes any two of its properties that fix the state:

| Given | For |
| --- | --- |
| `T=`, `p=` | a gas, a superheated vapor or a compressed liquid |
| `p=`, `x=1` or `T=`, `x=1` | saturated vapor, as it leaves an evaporator |
| `p=`, `x=0` | saturated liquid, as it leaves a condenser |
| `p=`, `h=` | a state another device or an exchanger found |

`s`, `v`, `rho` and `u` work too. Each input that has units is given as a quantity, as `Quantity(200, 'kPa')`; a plain number there is an error, here and in `solve`. The device then has `p_in`, `T_in`, `h_in` and `s_in`.

## A compressor

![An adiabatic compressor: the work it takes raises the fluid's pressure and its enthalpy](../kilojoule/formulas/thermo/figures/adiabatic_compressor.svg)

An adiabatic compressor takes the least work when the compression is isentropic: the outlet then has the inlet's entropy. A real one takes more, and its isentropic efficiency is the isentropic work over the work it takes.

![Actual and isentropic paths between two pressures on enthalpy-entropy axes: an expansion and a compression](../kilojoule/formulas/thermo/figures/isentropic_efficiencies.svg)

`compressor.solve(...)` takes the outlet pressure and one more fact:

| Given | Finds |
| --- | --- |
| `p_out=` or `pressure_ratio=` | the pressure it compresses to |
| `efficiency=` | the outlet state, from the isentropic efficiency |
| `T_out=` or `h_out=` | the efficiency, from a measured outlet |
| `m_dot=` | the power too |

| Result | What it is |
| --- | --- |
| `p_out`, `T_out`, `h_out`, `s_out` | the outlet state |
| `h_out_s`, `T_out_s` | where an isentropic compression would end |
| `w_in`, `w_in_s` | the work it takes for a unit mass, and the isentropic work |
| `power_in` | the power it takes, with `m_dot=` |
| `x_out` | the quality at the outlet, `None` when it leaves as one phase |
| `efficiency`, `pressure_ratio` | given or found |
| `entropy_generated` | the entropy it generates for a unit mass, `s_out - s_in` |
| `table()`, `steps()`, `formulas` | the solution as text, its steps, and the library's formulas behind it |

### Showing the steps

In a `%%kilojoule` cell, a line that ends in a solved device shows its steps: the lines that find the same by hand, with the property lookups and the library's formulas. The stages follow the cell's [show letters](calculations.md), and `#[show=r]` on the line shows results only.

```python
%%kilojoule
compressor
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   h_{i} &=  \underset{ \mathrm{fluid} }{ h }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( p = 200\ \mathrm{kPa}, x =  1.0  \right) = \left(39{\color{gray}{2.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.9}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{i} &=  \underset{ \mathrm{fluid} }{ s }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ s }\left( p = 200\ \mathrm{kPa}, x =  1.0  \right) = \left(1.7{\color{gray}{33}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.017}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{R134a}}\right)}
> \end{aligned}
> $$
>
> An isentropic compression to the outlet pressure would end with the inlet's entropy:
>
> $$
> \begin{aligned}
>   h_{e,s} &=  \underset{ \mathrm{fluid} }{ h }\left( p = p_{e}, s = s_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( p = 1\ \mathrm{MPa}, s = 1.7{\color{gray}{33}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{R134a}}\right)} \right) = \left(42{\color{gray}{6.1}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.3}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}
> \end{aligned}
> $$
>
> The efficiency is the isentropic work over the work the compressor takes, which gives the outlet's enthalpy:
>
> Isentropic efficiency, compressor:
>
> $$
> \begin{aligned}
>   \eta_{c} &= \frac{  h_{e,s} - h_{i}  }{  h_{e} - h_{i}  }
> \end{aligned}
> $$
>
> where $\eta_{c}$ is the isentropic compressor efficiency, $h_{e,s}$ is the specific enthalpy at the exit pressure and the inlet entropy, $h_{i}$ is the specific enthalpy at the inlet, and $h_{e}$ is the specific enthalpy at the exit. A pump's efficiency has the same form.
>
> $$
> \begin{aligned}
>   h_{e} &=  h_{i} + \frac{  h_{e,s} - h_{i}  }{ \eta_{c} } \\
>     &= 39{\color{gray}{2.6}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} + \frac{  42{\color{gray}{6.1}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} - 39{\color{gray}{2.6}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}  }{  0.8  } \\
>     &= \left(43{\color{gray}{4.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.4}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{e} &=  \underset{ \mathrm{fluid} }{ T }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ T }\left( h = 43{\color{gray}{4.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}, p = 1\ \mathrm{MPa} \right) = \left(53.3{\color{gray}{97}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.073}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> With no heat transfer and no change of kinetic or potential energy, the work it takes is the rise in enthalpy:
>
> $$
> \begin{aligned}
>   w_{\mathrm{in}} &=   h_{e} - h_{i} \\
>     &=  43{\color{gray}{4.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} - 39{\color{gray}{2.6}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} \\
>     &= \left(41{\color{gray}{.91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.47}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{in}} &=   \dot{m}  \cdot  w_{\mathrm{in}} \\
>     &= 0.05\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  41{\color{gray}{.91}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= \left(2{\color{gray}{.10}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

`compressor.steps()` gives the same anywhere, and `print(compressor.steps().source)` the lines themselves, to copy into a cell of your own and change.

### From a measured outlet

Given the outlet's temperature in place of the efficiency, the compressor finds the efficiency. Air enters at 27 °C and 100 kPa, and leaves a compressor with a pressure ratio of 8 at 320 °C:

```python
air = kj.idealgas.Properties('Air')
tested = kj.devices.Compressor(air)
tested.inlet(T=Quantity(27, 'degC'), p=Quantity(100, 'kPa'))
tested.solve(pressure_ratio=8, T_out=Quantity(320, 'degC'))
```

```python
%%kilojoule
eta_c = tested.efficiency
T_out_s = tested.T_out_s
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \eta_{c} &=  \underset{ tested }{ efficiency }  =  0.81499  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{out},s} &=  \underset{ tested }{ \verb!T_out_s! }  = \left(266.881{\color{gray}{46}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00022}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
<!-- kj:end -->

An outlet colder than the isentropic one would need an efficiency above 1, and `solve` raises an error that says so.

## A turbine

![An adiabatic turbine: the fluid's pressure and its enthalpy drop, and the difference leaves as work](../kilojoule/formulas/thermo/figures/adiabatic_turbine.svg)

An adiabatic turbine gives the most work when the expansion is isentropic, the left-hand path of the enthalpy-entropy figure above, and its isentropic efficiency is the work it gives over that. Here is the turbine of a steam power plant, taking steam at 8 MPa and 450 °C down to a condenser at 10 kPa:

```python
water = kj.realfluid.Properties('Water')
turbine = kj.devices.Turbine(water)
turbine.inlet(T=Quantity(450, 'degC'), p=Quantity(8, 'MPa'))
turbine.solve(p_out=Quantity(10, 'kPa'), efficiency=0.87, m_dot=Quantity(20, 'kg/s'))
```

```python
%%kilojoule
turbine
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   h_{i} &=  \underset{ \mathrm{fluid} }{ h }\left( T = T_{i}, p = p_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( T = 450\ \mathrm{{}^{\circ}C}, p = 8\ \mathrm{MPa} \right) = \left(327{\color{gray}{3.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 6.5}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{i} &=  \underset{ \mathrm{fluid} }{ s }\left( T = T_{i}, p = p_{i} \right)  = \underset{ \mathrm{fluid} }{ s }\left( T = 450\ \mathrm{{}^{\circ}C}, p = 8\ \mathrm{MPa} \right) = \left(6.5{\color{gray}{58}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.013}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}
> \end{aligned}
> $$
>
> An isentropic expansion to the outlet pressure would end with the inlet's entropy:
>
> $$
> \begin{aligned}
>   h_{e,s} &=  \underset{ \mathrm{fluid} }{ h }\left( p = p_{e}, s = s_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( p = 10\ \mathrm{kPa}, s = 6.5{\color{gray}{58}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)} \right) = \left(207{\color{gray}{6.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.2}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> The efficiency is the work the turbine gives over the isentropic work, which gives the outlet's enthalpy:
>
> Isentropic efficiency, turbine:
>
> $$
> \begin{aligned}
>   \eta_{t} &= \frac{  h_{i} - h_{e}  }{  h_{i} - h_{e,s}  }
> \end{aligned}
> $$
>
> where $\eta_{t}$ is the isentropic turbine efficiency, $h_{i}$ is the specific enthalpy at the inlet, $h_{e}$ is the specific enthalpy at the exit, and $h_{e,s}$ is the specific enthalpy at the exit pressure and the inlet entropy.
>
> $$
> \begin{aligned}
>   h_{e} &=   h_{i} -  \eta_{t}  \cdot  \left(  h_{i} - h_{e,s}  \right) \\
>     &=  327{\color{gray}{3.3}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} -   0.87   \cdot  \left(  327{\color{gray}{3.3}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 207{\color{gray}{6.4}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  \right) \\
>     &= \left(223{\color{gray}{2.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.5}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{e} &=  \underset{ \mathrm{fluid} }{ T }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ T }\left( h = 223{\color{gray}{2.0}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}, p = 10\ \mathrm{kPa} \right) = \left(45.80{\color{gray}{63}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0049}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   x_{e} &=  \underset{ \mathrm{fluid} }{ x }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ x }\left( h = 223{\color{gray}{2.0}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}, p = 10\ \mathrm{kPa} \right) = 0.8529{\color{gray}{09}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000011}}}
> \end{aligned}
> $$
>
> With no heat transfer and no change of kinetic or potential energy, the work it gives is the drop in enthalpy:
>
> $$
> \begin{aligned}
>   w_{\mathrm{out}} &=   h_{i} - h_{e} \\
>     &=  327{\color{gray}{3.3}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 223{\color{gray}{2.0}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} \\
>     &= \left(104{\color{gray}{1.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.1}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{out}} &=   \dot{m}  \cdot  w_{\mathrm{out}} \\
>     &= 20\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  104{\color{gray}{1.3}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= \left(208{\color{gray}{26}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 42}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

It is solved as a compressor is, with these differences:

- **`pressure_ratio=`** is the inlet pressure over the outlet's.
- **`x_out=`** rates a turbine that leaves a mixture of liquid and vapor, where the temperature says nothing of how wet it is; `T_out=` and `h_out=` work as for a compressor.
- **`w_out`, `w_out_s` and `power_out`** are what the turbine gives.
- **`x_out`** is the quality at the outlet, `None` when it leaves as one phase.

## A pump

![A pump: the work it takes raises a liquid's pressure, and its enthalpy a little](../kilojoule/formulas/thermo/figures/liquid_pump.svg)

A pump is solved as a compressor is: an isentropic pump would leave the liquid with the entropy it entered with, and the efficiency is that pump's work over the work this one takes. Here is the feed pump of the same power plant, taking saturated liquid from the condenser at 10 kPa to 8 MPa:

```python
pump = kj.devices.Pump(water)
pump.inlet(p=Quantity(10, 'kPa'), x=0)
pump.solve(p_out=Quantity(8, 'MPa'), efficiency=0.85, m_dot=Quantity(20, 'kg/s'))
```

```python
%%kilojoule
pump
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{i} &=  \underset{ \mathrm{fluid} }{ v }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ v }\left( p = 10\ \mathrm{kPa}, x =  0.0  \right) = \left(0.0010102{\color{gray}{71}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000000030}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{i} &=  \underset{ \mathrm{fluid} }{ h }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( p = 10\ \mathrm{kPa}, x =  0.0  \right) = \left(191{\color{gray}{.81}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.38}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{i} &=  \underset{ \mathrm{fluid} }{ s }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ s }\left( p = 10\ \mathrm{kPa}, x =  0.0  \right) = \left(0.64{\color{gray}{92}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0013}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}p &=   p_{e} - p_{i} \\
>     &=  8000.0\ \mathrm{kPa} - 10\ \mathrm{kPa} \\
>     &= 7990.0\ \mathrm{kPa}
> \end{aligned}
> $$
>
> An isentropic pump would leave the liquid with the entropy it entered with:
>
> $$
> \begin{aligned}
>   h_{e,s} &=  \underset{ \mathrm{fluid} }{ h }\left( p = p_{e}, s = s_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( p = 8000.0\ \mathrm{kPa}, s = 0.64{\color{gray}{92}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)} \right) = \left(199{\color{gray}{.86}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.40}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> The efficiency is the isentropic work over the work the pump takes, as a compressor's is, which gives the outlet's enthalpy:
>
> Isentropic efficiency, compressor:
>
> $$
> \begin{aligned}
>   \eta_{c} &= \frac{  h_{e,s} - h_{i}  }{  h_{e} - h_{i}  }
> \end{aligned}
> $$
>
> where $\eta_{c}$ is the isentropic compressor efficiency, $h_{e,s}$ is the specific enthalpy at the exit pressure and the inlet entropy, $h_{i}$ is the specific enthalpy at the inlet, and $h_{e}$ is the specific enthalpy at the exit. A pump's efficiency has the same form.
>
> $$
> \begin{aligned}
>   h_{e} &=  h_{i} + \frac{  h_{e,s} - h_{i}  }{ \eta_{p} } \\
>     &= 191{\color{gray}{.81}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} + \frac{  199{\color{gray}{.86}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 191{\color{gray}{.81}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}  }{  0.85  } \\
>     &= \left(201{\color{gray}{.29}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.40}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{e} &=  \underset{ \mathrm{fluid} }{ T }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ T }\left( h = 201{\color{gray}{.29}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}, p = 8000.0\ \mathrm{kPa} \right) = \left(46.41{\color{gray}{27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0049}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> With no heat transfer, the work it takes is the rise in enthalpy:
>
> $$
> \begin{aligned}
>   w_{\mathrm{in}} &=   h_{e} - h_{i} \\
>     &=  201{\color{gray}{.29}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} - 191{\color{gray}{.81}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} \\
>     &= \left(9.4{\color{gray}{80}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.019}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   H &=  \frac{  v_{i}  \cdot  \Delta{}p  }{ g } \\
>     &= \frac{  0.0010102{\color{gray}{71}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}  \cdot  7990.0\ \mathrm{kPa}  }{ 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}} } \cdot \left( \frac{ 1000\ \mathrm{kg} }{ 1\ \mathrm{kPa} \cdot \mathrm{m} \cdot \mathrm{s}^{2} } \right) \\
>     &= \left(823.1{\color{gray}{22}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.025}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{in}} &=   \dot{m}  \cdot  w_{\mathrm{in}} \\
>     &= 20\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  9.4{\color{gray}{80}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= \left(189{\color{gray}{.61}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.38}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

`solve` takes `p_out=` or `pressure_rise=`, the `efficiency=`, and `m_dot=` or `V_dot=` for the power. The pump has `w_in`, `w_in_s`, `head`, `pressure_rise` and `power_in`, and the outlet state as a compressor does.

### The liquid as incompressible

By hand, a pump is usually worked another way. A liquid hardly changes volume as its pressure rises, so its isentropic work is close to its specific volume times the pressure rise, $v \Delta p$, and there is no entropy to look up. `incompressible=True` solves the pump that way:

```python
by_hand = kj.devices.Pump(water, incompressible=True)
by_hand.inlet(p=Quantity(10, 'kPa'), x=0)
by_hand.solve(p_out=Quantity(8, 'MPa'), efficiency=0.85, m_dot=Quantity(20, 'kg/s'))
```

```python
%%kilojoule
by_hand
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{i} &=  \underset{ \mathrm{fluid} }{ v }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ v }\left( p = 10\ \mathrm{kPa}, x =  0.0  \right) = \left(0.0010102{\color{gray}{71}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000000030}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{i} &=  \underset{ \mathrm{fluid} }{ h }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( p = 10\ \mathrm{kPa}, x =  0.0  \right) = \left(191{\color{gray}{.81}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.38}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}p &=   p_{e} - p_{i} \\
>     &=  8000.0\ \mathrm{kPa} - 10\ \mathrm{kPa} \\
>     &= 7990.0\ \mathrm{kPa}
> \end{aligned}
> $$
>
> A liquid hardly changes volume, so the isentropic work is its specific volume times the pressure rise. The efficiency is that work over the work the pump takes:
>
> Isentropic efficiency, pump:
>
> $$
> \begin{aligned}
>   \eta_{p} &= \frac{  v  \cdot  \left(  p_{e} - p_{i}  \right)  }{  h_{e} - h_{i}  }
> \end{aligned}
> $$
>
> where $\eta_{p}$ is the isentropic pump efficiency, $v$ is the specific volume of the liquid, $p_{e}$ is the pressure at the exit, $p_{i}$ is the pressure at the inlet, $h_{e}$ is the specific enthalpy at the exit, and $h_{i}$ is the specific enthalpy at the inlet. The specific volume is taken as constant, at its value at the inlet.
>
> $$
> \begin{aligned}
>   w_{\mathrm{in}} &=  \frac{  v_{i}  \cdot  \Delta{}p  }{ \eta_{p} } \\
>     &= \frac{  0.0010102{\color{gray}{71}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}  \cdot  7990.0\ \mathrm{kPa}  }{  0.85  } \cdot \left( \frac{ 1\ \mathrm{kJ} }{ 1\ \mathrm{kPa} \cdot \mathrm{m}^{3} } \right) \\
>     &= \left(9.496{\color{gray}{55}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00029}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> With no heat transfer, the work it takes is the rise in enthalpy:
>
> $$
> \begin{aligned}
>   h_{e} &=  h_{i} + w_{\mathrm{in}} \\
>     &= 191{\color{gray}{.81}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} + 9.496{\color{gray}{55}}\ \frac{\mathrm{kJ}}{\mathrm{kg}} \\
>     &= \left(201{\color{gray}{.30}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.38}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{e} &=  \underset{ \mathrm{fluid} }{ T }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ T }\left( h = 201{\color{gray}{.30}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}, p = 8000.0\ \mathrm{kPa} \right) = \left(46.41{\color{gray}{66}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0067}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   H &=  \frac{  v_{i}  \cdot  \Delta{}p  }{ g } \\
>     &= \frac{  0.0010102{\color{gray}{71}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{w}}}  \cdot  7990.0\ \mathrm{kPa}  }{ 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}} } \cdot \left( \frac{ 1000\ \mathrm{kg} }{ 1\ \mathrm{kPa} \cdot \mathrm{m} \cdot \mathrm{s}^{2} } \right) \\
>     &= \left(823.1{\color{gray}{22}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.025}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{in}} &=   \dot{m}  \cdot  w_{\mathrm{in}} \\
>     &= 20\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  9.496{\color{gray}{55}}\ \frac{\mathrm{kJ}}{\mathrm{kg}} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1\ \mathrm{kJ}/\mathrm{s} } \right) \\
>     &= \left(189.93{\color{gray}{10}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0057}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

The two differ by 0.2 % here. The ± of a pump solved this way carries the uncertainty of its inputs, not the error of taking the liquid as incompressible, so it can be far smaller than that difference. Which one a pump uses is said in any of four places, and the nearest one decides:

| Where | How | For |
| --- | --- | --- |
| the call | `kj.devices.Pump(water, incompressible=True)`, or `pump.solve(..., incompressible=True)` | one pump, or one solution of it |
| the cell | `%%kilojoule --incompressible`, or `--no-incompressible` | the pumps a cell solves |
| the notebook | `kj.setup('thermo', devices={'incompressible': True})` | every pump in the notebook |
| the course | `incompressible = true` under `[profiles.<name>.devices]` in the course's [`kilojoule.toml`](settings.md) | every notebook that names the profile |

- **Looked up is the default.** `pump.incompressible` says which way a solved pump went, and its steps and its table show it.
- **A pump made with a density** has no properties to look up, and always takes the liquid as incompressible.
- **A fluid that can't be looked up from its entropy** is taken as incompressible, with a warning. Asked for the lookup by name, with `incompressible=False`, the pump raises the lookup's error.
- **Compressors and turbines always look theirs up.** A gas's or a vapor's volume changes too much for the shortcut.

A pump made with a density in place of a fluid finds the work, the head and the power from a pressure rise, with no outlet state. That is the pump for a stream's [pressure drop through an exchanger](exchangers.md#pressure-drop-and-pumping-power):

```python
passage = kj.exchangers.Passage(D=Quantity(16, 'mm'), L=Quantity(3, 'm'), tubes=20, tube_passes=2)
passage.solve(m_dot=Quantity(4, 'kg/s'), rho=Quantity(990, 'kg/m^3'), mu=Quantity(6e-4, 'Pa*s'))

circulator = kj.devices.Pump(rho=Quantity(990, 'kg/m^3'))
circulator.solve(pressure_rise=passage.pressure_drop, efficiency=0.7, m_dot=Quantity(4, 'kg/s'))
```

```python
%%kilojoule
Delta_p = circulator.pressure_rise
H = circulator.head
Wdot_in = circulator.power_in.to('W')
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \Delta{}p &=  \underset{ circulator }{ \verb!pressure_rise! }  = \left(1{\color{#CC5F14}{5.455}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 2.3_{\mathrm{corr}}}}}\right)\ \mathrm{kPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   H &=  \underset{ circulator }{ head }  = \left(1{\color{#CC5F14}{.5919}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.24_{\mathrm{corr}}}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{in}} &=  \underset{ circulator }{ \verb!power_in! }  = 0.0{\color{#CC5F14}{89207}}\ \mathrm{kW} \cdot \left( \frac{ 1000\ \mathrm{W} }{ 1\ \mathrm{kW} } \right) = \left({\color{#CC5F14}{89.207}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 13_{\mathrm{corr}}}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
<!-- kj:end -->

## A fan

A fan raises air's pressure so little that the air's density hardly changes. The power it gives the air is the volume flow rate times the pressure rise, and the power it takes is that over its efficiency. All of that power ends up in the air, which warms a little.

![A fan in a duct: it raises the air's pressure, and the power it takes warms the air](../kilojoule/formulas/thermo/figures/fan_in_duct.svg)

```python
fan = kj.devices.Fan(rho=Quantity(1.2, 'kg/m^3'), c_p=Quantity(1.006, 'kJ/kg/K'))
fan.solve(pressure_rise=Quantity(500, 'Pa'), efficiency=0.6, V_dot=Quantity(2, 'm^3/s'))
```

```python
%%kilojoule
fan
```

<!-- kj:output -->
> [!example] Output
>
> The power the fan gives the air is the volume flow rate times the pressure rise, and the power it takes is that over its efficiency:
>
> Pumping power:
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{air}} &=   \Delta{}p  \cdot  \dot{V} \\
>     &= 500\ \mathrm{Pa}  \cdot  2\ \frac{\mathrm{m}^{3}}{\mathrm{s}} \cdot \left( \frac{ 1\ \mathrm{W} }{ 1\ \mathrm{m}^{3} \cdot \mathrm{Pa}/\mathrm{s} } \right) \\
>     &= 1000.0\ \mathrm{W}
> \end{aligned}
> $$
>
> where $\Delta{}p$ is the pressure drop and $\dot{V}$ is the volume flow rate. $\dot{V} = \dot{m}/\rho$. Divide by the pump's efficiency for the shaft power.
>
> $$
> \begin{aligned}
>   \dot{W}_{\mathrm{in}} &=  \frac{ \dot{W}_{\mathrm{air}} }{ \eta_{f} } \\
>     &= \frac{ 1000.0\ \mathrm{W} }{  0.6  } \\
>     &= 1666.7\ \mathrm{W}
> \end{aligned}
> $$
>
> All of that power ends up in the air, which warms by:
>
> Temperature rise of air through a fan:
>
> $$
> \begin{aligned}
>   \Delta{}T &=  \frac{ \Delta{}p }{   \rho  \cdot  c_{p}   \cdot  \eta_{f}  } \\
>     &= \frac{ 500\ \mathrm{Pa} }{   1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  1.006\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot   0.6   } \cdot \left( \frac{ 1\ \mathrm{kJ} }{ 1000\ \mathrm{m}^{3} \cdot \mathrm{Pa} } \right) \\
>     &= \left(0.6{\color{gray}{90}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.033}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
>
> where $\Delta{}T$ is the temperature rise of the air, $\Delta{}p$ is the pressure rise across the fan, $\rho$ is the density of the air, $c_{p}$ is the specific heat of the air, and $\eta_{f}$ is the efficiency of the fan. The steady-flow energy balance (`steady_flow_energy`) for an adiabatic fan: the work for a unit mass of air, $\Delta p/(\rho\thinspace\eta)$, is its rise in enthalpy, $c_{p}\thinspace\Delta T$. The part of the work that raises the pressure becomes heat too, further along the duct, as friction brings the pressure back down. Air near room conditions warms by about 1 K for each kPa of pressure rise at an efficiency of 0.8.
<!-- kj:end -->

- **`V_dot=` or `m_dot=`** gives the flow rate; the fan has both afterward, with `air_power`, `power_in`, `w_in` and `temperature_rise`.
- **The pressure rise and the efficiency go together:** the total pressure rise with the total efficiency, or the static with the static.
- **`c_p=` is for the temperature rise.** Leave it out for the power alone.
- **A motor in the air stream** adds its losses to the air: use the fan's efficiency times the motor's.

## A nozzle

A nozzle drops a fluid's pressure to speed it up: with no heat transfer and no work, the enthalpy it loses becomes kinetic energy. Its isentropic efficiency is the drop in enthalpy over the drop of an isentropic expansion to the same outlet pressure.

![An adiabatic nozzle: enthalpy turned into kinetic energy](../kilojoule/formulas/thermo/figures/adiabatic_nozzle.svg)

```python
nozzle = kj.devices.Nozzle(air)
nozzle.inlet(T=Quantity(500, 'K'), p=Quantity(300, 'kPa'))
nozzle.solve(p_out=Quantity(200, 'kPa'), efficiency=0.95, m_dot=Quantity(2, 'kg/s'))
```

```python
%%kilojoule
nozzle
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   h_{i} &=  \underset{ \mathrm{fluid} }{ h }\left( T = T_{i}, p = p_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( T = 500\ \mathrm{K}, p = 300\ \mathrm{kPa} \right) = \left(23{\color{gray}{0.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.0}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{i} &=  \underset{ \mathrm{fluid} }{ s }\left( T = T_{i}, p = p_{i} \right)  = \underset{ \mathrm{fluid} }{ s }\left( T = 500\ \mathrm{K}, p = 300\ \mathrm{kPa} \right) = \left(0.30{\color{gray}{13}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0030}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}
> \end{aligned}
> $$
>
> An isentropic expansion to the outlet pressure would end with the inlet's entropy:
>
> $$
> \begin{aligned}
>   h_{e,s} &=  \underset{ \mathrm{fluid} }{ h }\left( p = p_{e}, s = s_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( p = 200\ \mathrm{kPa}, s = 0.30{\color{gray}{13}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)} \right) = \left(17{\color{gray}{5.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.5}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> The efficiency is the drop in enthalpy over the drop of the isentropic expansion, which gives the outlet's enthalpy:
>
> Isentropic efficiency, nozzle:
>
> $$
> \begin{aligned}
>   \eta_{N} &= \frac{  h_{i} - h_{e}  }{  h_{i} - h_{e,s}  }
> \end{aligned}
> $$
>
> where $\eta_{N}$ is the isentropic nozzle efficiency, $h_{i}$ is the specific enthalpy at the inlet, $h_{e}$ is the specific enthalpy at the exit, and $h_{e,s}$ is the specific enthalpy at the exit pressure and the inlet entropy. The enthalpy drops equal the kinetic energy gains when the inlet velocity is negligible.
>
> $$
> \begin{aligned}
>   h_{e} &=   h_{i} -  \eta_{N}  \cdot  \left(  h_{i} - h_{e,s}  \right) \\
>     &=  23{\color{gray}{0.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} -   0.95   \cdot  \left(  23{\color{gray}{0.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} - 17{\color{gray}{5.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}  \right) \\
>     &= \left(17{\color{gray}{7.9}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.5}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> With no heat transfer and no work, the drop in enthalpy becomes kinetic energy:
>
> Exit velocity of a nozzle:
>
> $$
> \begin{aligned}
>   \mathrm{Vel}_{e} &=  \sqrt{{\mathrm{Vel}_{i}}^{2} +  2  \cdot  \left(  h_{i} - h_{e}  \right) } \\
>     &= \sqrt{{\left(0.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} + 2  \cdot  \left(  23{\color{gray}{0.2}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} - 17{\color{gray}{7.9}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}  \right) \cdot \left( \frac{ 1000\ \mathrm{m}^{2}/\mathrm{s}^{2} }{ 1\ \mathrm{kJ}/\mathrm{kg} } \right)} \\
>     &= \left(32{\color{gray}{3.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.6}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $\mathrm{Vel}_ {e}$ is the velocity at the exit, $\mathrm{Vel}_ {i}$ is the velocity at the inlet, $h_{i}$ is the specific enthalpy at the inlet, and $h_{e}$ is the specific enthalpy at the exit. The steady-flow energy balance with no heat, work or height change. One $\mathrm{kJ/kg}$ is 1000 $\mathrm{m^{2}/s^{2}}$: a drop of 1 $\mathrm{kJ/kg}$ from rest gives 44.7 $\mathrm{m/s}$.
>
> $$
> \begin{aligned}
>   T_{e} &=  \underset{ \mathrm{fluid} }{ T }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ T }\left( h = 17{\color{gray}{7.9}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}, p = 200\ \mathrm{kPa} \right) = \left(449.00{\color{gray}{36}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0017}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
>
> The flow area the outlet needs:
>
> $$
> \begin{aligned}
>   v_{e} &=  \underset{ \mathrm{fluid} }{ v }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ v }\left( h = 17{\color{gray}{7.9}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}, p = 200\ \mathrm{kPa} \right) = \left(0.64443{\color{gray}{52}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000024}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{e} &=  \frac{  \dot{m}  \cdot  v_{e}  }{ \mathrm{Vel}_{e} } \\
>     &= \frac{  2\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  0.64443{\color{gray}{52}}\ \frac{\mathrm{m}^{3}}{\mathrm{kg}_{\mathrm{a}}}  }{ 32{\color{gray}{3.3}}\ \frac{\mathrm{m}}{\mathrm{s}} } \cdot \left( \frac{ 10000\ \mathrm{cm}^{2} }{ 1\ \mathrm{m}^{2} } \right) \\
>     &= \left(39{\color{gray}{.86}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.20}}}\right)\ \mathrm{cm}^{2}
> \end{aligned}
> $$
<!-- kj:end -->

- **`V_in=`** is the velocity the fluid arrives with; left out, it is taken as negligible.
- **`V_out=`** in place of the efficiency finds the efficiency from a measured velocity.
- **`m_dot=`** gives the flow area the outlet needs, `A_out`.
- **The nozzle has** `V_out`, `V_out_s` (what an isentropic nozzle would give), the outlet state, and `x_out` for a vapor that leaves wet.

> [!warning] The nozzle's shape is not looked at
>
> A nozzle that only narrows can't bring a gas past the speed of sound, however low the pressure it discharges to: the flow chokes, and the pressure at its outlet stays above the surroundings'. Give `p_out` as the pressure at the nozzle's outlet, and check the outlet's Mach number where it may be near 1.
>
> [`kj.compressible.Nozzle`](compressible.md#a-nozzle) is the one for that. From the throat's and the exit's areas and the pressure outside, it finds whether the flow chokes, how much passes, and where a shock stands. It takes the gas as ideal with constant specific heats, and the flow as free of losses except across a shock.

## A diffuser

A diffuser does the opposite: the fluid slows down, and the kinetic energy it gives up becomes enthalpy and a higher pressure.

![An adiabatic diffuser: the fluid slows down, and its kinetic energy becomes enthalpy and a higher pressure](../kilojoule/formulas/thermo/figures/adiabatic_diffuser.svg)

The energy balance gives the outlet's enthalpy whatever the losses. What friction costs is pressure: the efficiency is the enthalpy rise an isentropic diffuser needs to reach the outlet pressure, over the actual rise. Air at 60 kPa and 250 K enters a diffuser at 220 m/s:

```python
diffuser = kj.devices.Diffuser(air)
diffuser.inlet(T=Quantity(250, 'K'), p=Quantity(60, 'kPa'))
diffuser.solve(V_in=Quantity(220, 'm/s'), efficiency=0.9)
```

```python
%%kilojoule
diffuser
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   h_{i} &=  \underset{ \mathrm{fluid} }{ h }\left( T = T_{i}, p = p_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( T = 250\ \mathrm{K}, p = 60\ \mathrm{kPa} \right) = \left(-22{\color{gray}{.95}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.48}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{i} &=  \underset{ \mathrm{fluid} }{ s }\left( T = T_{i}, p = p_{i} \right)  = \underset{ \mathrm{fluid} }{ s }\left( T = 250\ \mathrm{K}, p = 60\ \mathrm{kPa} \right) = \left(0.062{\color{gray}{42}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00062}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}
> \end{aligned}
> $$
>
> With no heat transfer and no work, the kinetic energy the fluid gives up becomes enthalpy:
>
> $$
> \begin{aligned}
>   h_{e} &=  h_{i} + \frac{  {\mathrm{Vel}_{i}}^{2} - {\mathrm{Vel}_{e}}^{2}  }{ 2 } \\
>     &= -22{\color{gray}{.95}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} + \frac{  {\left(220\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} - {\left(0.0\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{ 2 } \cdot \left( \frac{ 1\ \mathrm{kJ}/\mathrm{kg} }{ 1000\ \mathrm{m}^{2}/\mathrm{s}^{2} } \right) \\
>     &= \left(1{\color{gray}{.25}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.48}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> The efficiency is the enthalpy rise an isentropic diffuser needs to reach the outlet pressure, over the actual rise. That isentropic rise, with the inlet's entropy, gives the pressure:
>
> Isentropic efficiency, diffuser:
>
> $$
> \begin{aligned}
>   \eta_{D} &= \frac{  h_{e,s} - h_{i}  }{  h_{e} - h_{i}  }
> \end{aligned}
> $$
>
> where $\eta_{D}$ is the isentropic diffuser efficiency, $h_{e,s}$ is the specific enthalpy at the exit pressure and the inlet entropy, $h_{i}$ is the specific enthalpy at the inlet, and $h_{e}$ is the specific enthalpy at the exit. The energy balance fixes the actual rise, $h_{e} - h_{i}$, as the kinetic energy the fluid gives up, whatever the losses; friction shows as a lower exit pressure than an isentropic diffuser would reach. It has the form of a compressor's efficiency, with the fluid's own kinetic energy in place of the work.
>
> $$
> \begin{aligned}
>   h_{e,s} &=  h_{i} +  \eta_{D}  \cdot  \left(  h_{e} - h_{i}  \right) \\
>     &= -22{\color{gray}{.95}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} +   0.9   \cdot  \left(  1{\color{gray}{.25}}\ \frac{\mathrm{kJ}}{\mathrm{kg}} - \left( -22{\color{gray}{.95}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}} \right)  \right) \\
>     &= \left(-1{\color{gray}{.17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.48}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{e} &=  \underset{ \mathrm{fluid} }{ p }\left( h = h_{e,s}, s = s_{i} \right)  = \underset{ \mathrm{fluid} }{ p }\left( h = -1{\color{gray}{.17}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{a}}}, s = 0.062{\color{gray}{42}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)} \right) = \left(80{\color{gray}{.27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.22}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{e} &=  \underset{ \mathrm{fluid} }{ T }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ T }\left( h = 1{\color{gray}{.25}}\ \frac{\mathrm{kJ}}{\mathrm{kg}}, p = 80{\color{gray}{.27}}\ \mathrm{kPa} \right) = \left(274{\color{gray}{.12}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
<!-- kj:end -->

- **`V_out=`** is the velocity the fluid leaves with; left out, it is taken as negligible.
- **`p_out=`** in place of the efficiency finds the efficiency from a measured pressure.
- **The diffuser has** the outlet state, `pressure_rise`, and `p_out_s`, the pressure an isentropic diffuser would reach.
- **Other definitions of a diffuser's efficiency are in use,** such as the rise in pressure over the ideal rise. Check which one a source means before using its number here.

## A valve

A throttling valve drops a fluid's pressure with no work and no heat transfer, so the fluid leaves with the enthalpy it entered with.

![A throttling valve in a pipe: the pressure drops across it, and the enthalpy at the exit is the enthalpy at the inlet](../kilojoule/formulas/thermo/figures/throttling_valve.svg)

A liquid that leaves below its saturation pressure flashes: part of it evaporates, and the mixture leaves colder. That is how a refrigerator's expansion valve makes its cold:

```python
valve = kj.devices.Valve(r134a)
valve.inlet(p=Quantity(1, 'MPa'), x=0)
valve.solve(p_out=Quantity(200, 'kPa'))
```

```python
%%kilojoule
valve
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   h_{i} &=  \underset{ \mathrm{fluid} }{ h }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ h }\left( p = 1\ \mathrm{MPa}, x =  0.0  \right) = \left(25{\color{gray}{5.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.6}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{i} &=  \underset{ \mathrm{fluid} }{ s }\left( p = p_{i}, x = x_{i} \right)  = \underset{ \mathrm{fluid} }{ s }\left( p = 1\ \mathrm{MPa}, x =  0.0  \right) = \left(1.1{\color{gray}{88}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.012}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{R134a}}\right)}
> \end{aligned}
> $$
>
> A valve does no work and is too small to exchange much heat, so the enthalpy stays the same:
>
> Throttling valve:
>
> $$
> \begin{aligned}
>   h_{e} &=  h_{i}  = \left(25{\color{gray}{5.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.6}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} = \left(25{\color{gray}{5.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.6}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> where $h_{e}$ is the specific enthalpy at the exit and $h_{i}$ is the specific enthalpy at the inlet. The steady-flow energy balance (`steady_flow_energy`) with no heat transfer, no work and no change of kinetic or potential energy. An ideal gas leaves at the temperature it entered at, since its enthalpy depends on temperature alone. A real fluid's temperature changes, by its Joule-Thomson coefficient (`joule_thomson_coefficient`). A liquid that leaves below its saturation pressure flashes: part of it evaporates and the mixture leaves colder, which is how a refrigerator's expansion valve works. The process is irreversible, and the fluid's entropy rises.
>
> $$
> \begin{aligned}
>   T_{e} &=  \underset{ \mathrm{fluid} }{ T }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ T }\left( h = 25{\color{gray}{5.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}}, p = 200\ \mathrm{kPa} \right) = \left(-10.07{\color{gray}{63}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0051}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   x_{e} &=  \underset{ \mathrm{fluid} }{ x }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ x }\left( h = 25{\color{gray}{5.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}}, p = 200\ \mathrm{kPa} \right) = 0.3344{\color{gray}{28}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000054}}}
> \end{aligned}
> $$
>
> The entropy it generates, for a unit mass:
>
> $$
> \begin{aligned}
>   s_{e} &=  \underset{ \mathrm{fluid} }{ s }\left( h = h_{e}, p = p_{e} \right)  = \underset{ \mathrm{fluid} }{ s }\left( h = 25{\color{gray}{5.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}}, p = 200\ \mathrm{kPa} \right) = \left(1.2{\color{gray}{12}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.012}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{R134a}}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   s_{\mathrm{gen}} &=   s_{e} - s_{i} \\
>     &=  1.2{\color{gray}{12}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{R134a}}\right)} - 1.1{\color{gray}{88}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{R134a}}\right)} \\
>     &= \left(0.024{\color{gray}{57}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00025}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{R134a}}\right)}
> \end{aligned}
> $$
<!-- kj:end -->

`solve` takes `p_out=` or `pressure_drop=`. The valve has the outlet state, `x_out` (the quality at the outlet, `None` for one phase), `temperature_change`, `pressure_drop` and `entropy_generated`. An ideal gas leaves at the temperature it entered at, since its enthalpy depends on temperature alone.

## In a cycle

The devices take a state's values and give the next state's, so they chain with each other, with the [states table](tables.md) and with the heat exchangers. Here is a refrigerator: the compressor above, a condenser that leaves saturated liquid, the valve, and an evaporator that leaves saturated vapor.

```python
kj.setup('thermo')
from kilojoule.symbols import *

kj.states.fix(1, r134a, pressure=Quantity(200, 'kPa'), quality=1)
compressor = kj.devices.Compressor(r134a).inlet(p=p[1], h=h[1])
compressor.solve(p_out=Quantity(1, 'MPa'), efficiency=0.8, m_dot=Quantity(0.05, 'kg/s'))
kj.states.fix(2, r134a, pressure=compressor.p_out, specific_enthalpy=compressor.h_out)
kj.states.fix(3, r134a, pressure=p[2], quality=0)
valve = kj.devices.Valve(r134a).inlet(p=p[3], h=h[3]).solve(p_out=p[1])
kj.states.fix(4, r134a, pressure=valve.p_out, specific_enthalpy=valve.h_out)
```

```python
%%kilojoule
w[1, 2] = -compressor.w_in
q[2, 3] = h[3] - h[2]
q[4, 1] = h[1] - h[4]
COP = q[4, 1]/(-w[1, 2])
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {w}_{ 1\to{}2 } &=  -\underset{ compressor }{ \verb!w_in! }  = -\left( 41{\color{gray}{.91}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} \right) = \left(-41{\color{gray}{.91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.45}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {q}_{ 2\to{}3 } &=   {h}_{ 3 } - {h}_{ 2 } \\
>     &=  25{\color{gray}{5.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} - 43{\color{gray}{4.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} \\
>     &= \left(-17{\color{gray}{9.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.8}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {q}_{ 4\to{}1 } &=   {h}_{ 1 } - {h}_{ 4 } \\
>     &=  39{\color{gray}{2.6}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} - 25{\color{gray}{5.5}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} \\
>     &= \left(13{\color{gray}{7.1}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.4}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{COP} &=  \frac{ {q}_{ 4\to{}1 } }{ -{w}_{ 1\to{}2 } } \\
>     &= \frac{ 13{\color{gray}{7.1}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} }{ -\left( -41{\color{gray}{.91}}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}} \right) } \\
>     &= 3.27{\color{gray}{17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0023}}}
> \end{aligned}
> $$
<!-- kj:end -->

- **A device writes nothing to the tables.** You pass a state's values in (`p[1]`, `h[1]`) and put the outlet's in the next state with `kj.states.fix`, so every entry of the table has a line of yours behind it.
- **Work in the processes table is work done by the fluid,** so a compressor's or a pump's is `-w_in`.

The condenser itself can be sized as a heat exchanger. The compressor's outlet is its hot stream's inlet, and the valve takes whatever the condenser leaves:

```python
condenser = kj.exchangers.HeatExchanger('counterflow')
condenser.hot(fluid=r134a, m_dot=Quantity(0.050, 'kg/s'), p=compressor.p_out, h_in=compressor.h_out, x_out=0)
condenser.cold(fluid=water, m_dot=Quantity(0.400, 'kg/s'), p=Quantity(1, 'atm'), T_in=Quantity(20, 'degC'))
condenser.solve()
```

```python
%%kilojoule
Qdot_cond = condenser.q.to('kW')
UA = condenser.UA
T_water_out = condenser.cold.T_out.to('degC')
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{Q}_{\mathrm{cond}} &=  \underset{ condenser }{ q }  = 8{\color{gray}{.95}}\times 10^{3}\ \mathrm{W} \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{W} } \right) = \left(8{\color{gray}{.95}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.14}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{UA} &=  \underset{ condenser }{ UA }  = \left(52{\color{gray}{4.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 9.3}}}\right)\ \frac{\mathrm{W}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{water},\mathrm{out}} &=  \underset{ condenser.cold }{ \verb!T_out! }  = 298.5{\color{gray}{01}}\ \mathrm{K} = \left(25.3{\color{gray}{51}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.082}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
<!-- kj:end -->

## The formulas behind them

Every relation these devices use is a formula of the library too, with its source and its assumptions. A solved device names the ones it used (`compressor.formulas`), and `kj.Sources()` at the end of a notebook lists their sources with the rest.

| The device | Its formulas |
| --- | --- |
| `Compressor` | `compressor_isentropic_efficiency`, and `steady_flow_energy` for the work |
| `Turbine` | `turbine_isentropic_efficiency`, and `steady_flow_energy` for the work |
| `Pump` | `compressor_isentropic_efficiency`, which a pump's has the form of, and `steady_flow_energy` |
| `Pump`, the liquid as incompressible | `pump_isentropic_efficiency`, `steady_flow_energy`, and `pump_power` from the head |
| `Fan` | `pumping_power`, and `fan_temperature_rise` |
| `Nozzle` | `nozzle_isentropic_efficiency` and `nozzle_exit_velocity` |
| `Diffuser` | `diffuser_isentropic_efficiency`, and `steady_flow_energy` |
| `Valve` | `throttling_valve` |

The library also has `pump_affinity_laws` for a pump or a fan at another speed, and `npsh_available` for a pump's inlet.
