---
title: The ideas behind a calculation
---

# The ideas behind a calculation

An engineering calculation is an argument. It has to convince someone else, a grader, a reviewer, or you in two years, that a number is right. Four ideas make that possible, and they are the same in every branch of engineering and science. This page introduces each one from the beginning, with a small example, and points to the guide that covers it in full.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC", quiet=True)
-->

## A result has to show where it came from

A bare answer, "the motor needs 11.8 kW", can't be checked. To check it a reader needs three things: the relation that was used, the values that went into it, and the result. Written by hand that is three lines: the equation in symbols, the same equation with each symbol replaced by its number and units, and the answer. The first line shows the reasoning. The second shows the data. A mistake in either is there to be seen.

An elevator motor lifts 800 kg through 30 m in 20 s. The power that takes is the weight times the height, over the time:

```python
%%kilojoule
m = Quantity(800, "kg")
g = kj.constants.gravity
z = Quantity(30, "m")
t = Quantity(20, "s")
Wdot = (m*g*z/t).to("kW")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   m &=  800\ \mathrm{kg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   g &=  \underset{ constants }{ gravity }  = 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   z &=  30\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t &=  20\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{W} &=  \frac{   m  \cdot  g   \cdot  z  }{ t } \\
>     &= \frac{   800\ \mathrm{kg}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  30\ \mathrm{m}  }{ 20\ \mathrm{s} } \cdot \left( \frac{ 1\ \mathrm{kW} }{ 1000\ \mathrm{kg} \cdot \mathrm{m}^{2}/\mathrm{s}^{3} } \right) \\
>     &= 11.768\ \mathrm{kW}
> \end{aligned}
> $$
<!-- kj:end -->

Each line of the cell is shown as it would be written out. Nothing was typed twice, so the numbers in the second line of $\dot{W}$ are the ones the result was calculated from. That is the whole of [Calculations with `%%kilojoule`](calculations.md): write the step once, as code, and the written form follows from it.

## A number needs its units

"The pipe is 40 long" says nothing until it says 40 what. A physical value is a *quantity*: a number together with a unit. The unit is part of the value, which is why 1 inch and 25.4 mm are the same length.

Behind a unit is a *dimension*: the kind of thing being measured. Meters, feet and miles are all units of the dimension length. Seconds and hours are units of time. A speed has the dimensions of length divided by time, in any units.

Dimensions give a rule that every correct equation obeys: **the terms that are added, subtracted or set equal must have the same dimensions.** A length can be added to a length, and never to a time. The rule is called dimensional homogeneity, and it is the cheapest check there is. An equation that breaks it is wrong, whatever the numbers say.

kiloJoule applies the rule on every line. Units of the same dimension are converted for you, and the conversion is shown as the factor it is. Units of different dimensions stop the calculation:

<!-- kj:raises -->
```python
height = Quantity(30, "m") + Quantity(20, "s")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> DimensionalityError: Cannot convert from 'meter' ([length]) to 'second' ([time])
> ```
<!-- kj:end -->

The message names both units and their dimensions. Most wrong equations in a homework problem, a dropped area or a radius used for a diameter squared, change the dimensions of a result, so most of them are caught this way, on the line where they happen. See [Units and quantities](units.md).

## No measured value is exact

A length read from a ruler is good to about a millimeter. A temperature from a thermocouple is good to a degree or so. The honest way to write a measurement is with how far off it might be: 100.0 m ± 0.5 m. That range is its *uncertainty*.

Uncertainty doesn't stay with the input. A result calculated from uncertain values is uncertain too, by an amount that depends on how strongly the result depends on each of them. A sprinter covers a measured 100 m in a hand-timed 12.4 s:

```python
%%kilojoule
d = Quantity(100.0, "m", uncertainty=0.5)
t_run = Quantity(12.4, "s", uncertainty=0.2)
V = (d/t_run).to("km/hr")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   d &=  \left(100{\color{gray}{.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.5}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t_{\mathrm{run}} &=  \left(12{\color{gray}{.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.2}}}\right)\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   V &=  \frac{ d }{ t_{\mathrm{run}} } \\
>     &= \frac{ 100{\color{gray}{.0}}\ \mathrm{m} }{ 12{\color{gray}{.4}}\ \mathrm{s} } \cdot \left( \frac{ 3.6\ \mathrm{km}/\mathrm{h} }{ 1\ \mathrm{m}/\mathrm{s} } \right) \\
>     &= \left(29{\color{gray}{.03}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.49}}}\right)\ \frac{\mathrm{km}}{\mathrm{h}}
> \end{aligned}
> $$
<!-- kj:end -->

The speed comes with its own ±, and the digits that the uncertainty reaches are shown in gray. They are the digits you shouldn't lean on. Writing a result to the right number of significant figures is a rough version of the same idea: it says how far the number can be trusted.

A result can also say where its uncertainty comes from:

```python
V.uncertainty_budget()
```

<!-- kj:output -->
> [!example] Output
>
> | Cause | Uncertainty | Share | From |
> |:--|--:|--:|:--|
> | t_run | 0.47 km/h | 91.2% | given |
> | d | 0.15 km/h | 8.8% | given |
<!-- kj:end -->

The stopwatch accounts for nearly all of it. A better tape measure would not improve this result, and a better timer would. That question, which measurement is worth improving, is the reason to carry uncertainty through a calculation at all. See [Uncertainty](uncertainty.md), and [How uncertainty is calculated](uncertainty-theory.md) for the method.

## A problem is a set of equations

Most problems don't hand you the formula for the answer. They give you relations, such as a balance of mass or of energy, and values for some of the quantities in them. The quantities with no value are the *unknowns*. As a rule, a problem can be solved when it has as many independent equations as unknowns.

By hand, the work is algebra: rearranging the equations until each unknown stands alone. That step takes time, and it is where sign errors come from. It also hides the physics, since the rearranged formula looks nothing like the balance it came from.

With a solver you state the equations as they come from the problem and say what is unknown. A tap mixes hot water at 60 °C with cold at 15 °C to fill a bath with 12 kg/min at 40 °C. Two flow rates are unknown, and there are two balances, one of mass and one of energy:

<!-- kj:setup
mdot = Quantity(12, "kg/min")
T_h = Quantity(60, "degC")
T_c = Quantity(15, "degC")
T_mix = Quantity(40, "degC")
-->

```python
%%kilojoule --solve
mdot_h = Unknown("kg/min")
mdot_c = Unknown("kg/min")
mdot_h + mdot_c == mdot
mdot_h*(T_h - T_mix) == mdot_c*(T_mix - T_c)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{m}_{h} &=  {?}\ \frac{\mathrm{kg}}{\mathrm{min}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{c} &=  {?}\ \frac{\mathrm{kg}}{\mathrm{min}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{h} + \dot{m}_{c} &= \dot{m}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>    \dot{m}_{h}  \cdot  \left(  T_{h} - T_{\mathrm{mix}}  \right)  &=  \dot{m}_{c}  \cdot  \left(  T_{\mathrm{mix}} - T_{c}  \right) 
> \end{aligned}
> $$
>
> **Solved** lines 4 and 5 for $\dot{m}_ {c}$, $\dot{m}_ {h}$, symbolically:
>
> $$
> \begin{aligned}
>   \dot{m}_{c} &= \frac{\dot{m} \cdot T_{h} - \dot{m} \cdot T_{\mathrm{mix}}}{T_{h} - T_{c}} \\
>     &= \frac{12\ \frac{\mathrm{kg}}{\mathrm{min}} \cdot 60\ \mathrm{{}^{\circ}C} - 12\ \frac{\mathrm{kg}}{\mathrm{min}} \cdot 40\ \mathrm{{}^{\circ}C}}{60\ \mathrm{{}^{\circ}C} - 15\ \mathrm{{}^{\circ}C}} \\
>     &= 5.3333\ \frac{\mathrm{kg}}{\mathrm{min}} \\
>   \dot{m}_{h} &= \frac{\dot{m} \cdot T_{\mathrm{mix}} - \dot{m} \cdot T_{c}}{T_{h} - T_{c}} \\
>     &= \frac{12\ \frac{\mathrm{kg}}{\mathrm{min}} \cdot 40\ \mathrm{{}^{\circ}C} - 12\ \frac{\mathrm{kg}}{\mathrm{min}} \cdot 15\ \mathrm{{}^{\circ}C}}{60\ \mathrm{{}^{\circ}C} - 15\ \mathrm{{}^{\circ}C}} \\
>     &= 6.6667\ \frac{\mathrm{kg}}{\mathrm{min}}
> \end{aligned}
> $$
<!-- kj:end -->

The equations stay on the page as the balances they are. The solver says which lines it solved and shows the algebra it did, first in symbols and then with the numbers.

Some relations describe a rate of change, not a value: a body cools faster the hotter it is. That is a *differential equation*, and its unknown is a function, the temperature at every time, not one number. It is stated the same way, with the derivative written as itself, and the solver gives the function. See [Solving equations](solver.md).

## Where each idea goes from here

| The idea | The guide | For advanced work |
| --- | --- | --- |
| A result shows where it came from | [Calculations with `%%kilojoule`](calculations.md) | [Equations and text](equations.md): numbered equations, footnotes, text with values |
| A number needs its units | [Units and quantities](units.md) | [Dimensional analysis](dimensional.md): the groups a problem's variables form |
| No measured value is exact | [Uncertainty](uncertainty.md) | [How uncertainty is calculated](uncertainty-theory.md), with Monte Carlo trials |
| A problem is a set of equations | [Solving equations](solver.md) | [Differential equations](solver.md#differential-equations), [integrals](solver.md#integrals), [matrices and vectors](matrices.md) |

The physics that the equations come from has pages of its own: [Formulas and theory](formulas/index.md) introduces each subject, and [Concepts](formulas/concepts/index.md) explains the ideas the formulas share. Words these pages use are in the [Glossary](glossary.md).
