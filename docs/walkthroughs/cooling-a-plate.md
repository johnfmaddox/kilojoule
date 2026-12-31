---
title: Heat lost from a warm plate
---

# Heat lost from a warm plate

Air at 20.0 °C and 1 atm blows along a flat plate 0.500 m long, at a speed measured as 2.0 ± 0.1 m/s. The plate is held at 80.0 °C, and 0.500 m² of it faces the air. How fast does the plate lose heat, and how well is that known?

```python setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")

air = kj.realfluid.Properties("air")
L = Quantity(0.500, "m")      # along the flow
A_s = Quantity(0.500, "m^2")  # facing the air
T_s = Quantity(80.0, "degC")
T_inf = Quantity(20.0, "degC")
V = Quantity("2.0 ± 0.1 m/s")
p_atm = Quantity(1, "atm")
```

## Start from what's asked

The heat rate is Newton's law of cooling. Everything in it is given except the heat transfer coefficient, so say that $\overline{h}$ is unknown and write the law anyway. kiloJoule shows each name that has no value yet in gray, with an orange dot ahead of it.

```python
h_bar = Unknown("W/m^2/K")
Qdot_conv = (h_bar*A_s*(T_s - T_inf)).to("W")
```

## Get the coefficient from a Nusselt number

In convection, $\overline{h}$ comes out of a Nusselt number, by its definition. It has to be known before the law can use it, so the definition goes above the law. Two more names are now unknown: the Nusselt number and the air's conductivity.

```python above Qdot_conv
Nu_L == h_bar*L/k_air
```

## Choose a correlation

A Nusselt number comes from a correlation for the geometry, here flow along a flat plate. Take the one for laminar flow, and check that choice once the Reynolds number is known. The formula library has it, and it asks for a Reynolds number and a Prandtl number.

```python above Nu_L ==
Nu_L = kj.formulas.flat_plate_laminar_average(Re_L=Re_L, Pr=Pr_air)
```

## Work out the Reynolds number

The Reynolds number needs the air's speed, the plate's length and the air's kinematic viscosity. The first two are given. The viscosity joins the list of properties to look up.

```python above Nu_L = kj
Re_L = (V*L/nu_air).to("")
```

## Look up the air's properties

Three properties of air are missing. The correlation says to take them at the film temperature, halfway between the plate's and the air's. With those lines in place nothing is unknown: kiloJoule works down the cell, solves the Nusselt number's definition for $\overline{h}$, and gives the heat rate.

```python below h_bar = Unknown
T_f = T_inf + (T_s - T_inf)/2
k_air = air.k(T=T_f, p=p_atm)
Pr_air = air.Pr(T=T_f, p=p_atm)
nu_air = air.nu(T=T_f, p=p_atm)
```

## Check the choice

The Reynolds number is 5.6 × 10⁴. Flow along a plate turns turbulent near 5 × 10⁵, so the laminar correlation was the right one.

## Say how well it's known

Every value here has had its uncertainty with it all along, the small gray ±: the speed's was measured, a typed number has what rounding it loses, and the air's properties have what their sources report. That is why each result stops at the digits it does, and why the last ones are gray: they're the uncertain ones. The plate loses 235 ± 10 W. The budget says what that ± is made of: most of it is the air's conductivity, and a third is the speed.

```python
Qdot_conv.uncertainty_budget()
```

## Cite the sources

A solution someone else will check says where its numbers came from. One more line lists the correlation, the papers behind the air's properties, and the software.

```python
kj.Sources()
```
