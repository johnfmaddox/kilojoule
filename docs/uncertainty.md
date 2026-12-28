---
title: Uncertainty
updated: 2026-12-27
---

# Uncertainty

A value in a kiloJoule notebook has an uncertainty, unless it's exact: a length typed as `2.50` is known to about ±0.01, and a conductivity from a handbook to a few percent. kiloJoule carries those through every calculation, so a result knows how well it's known. The number itself doesn't change: each value is the plain number it always was, every calculation gives the same result, and the uncertainty travels beside it.

By default the uncertainty isn't shown. What you see is each value to its last certain digit, which is what significant figures are for. One setting shows the ± as well.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC", quiet=True)
-->

## A value and its uncertainty

A number typed with a decimal point is uncertain in its last digit. One typed without a decimal point is exact:

| Written | Is |
| --- | --- |
| `Quantity(2.5, "m")` | 2.5 m ± 0.1 m |
| `Quantity(2.50, "m")` | 2.50 m ± 0.01 m |
| `Quantity(300., "K")` | 300 K ± 1 K |
| `Quantity(1.5e3, "Pa")` | 1500 Pa ± 100 Pa |
| `Quantity(300, "K")`, `Quantity(1e-3, "m")` | exact: no decimal point |
| `Quantity("2.50 m")` | 2.50 m ± 0.01 m: text says as much as a number |
| `Quantity([1.0, 2.25], "m")` | each number has its own: ±0.1 m and ±0.01 m |

So the digits you type say how well you know the number, as they do on paper. Write `25` for a count or a value that is what it is by definition, and `25.0` for one read to a tenth.

Only a number written out in `Quantity(...)` has digits to read. A name or an expression is exact unless you say otherwise: `Quantity(L_0, "m")`, `Quantity(1/3, "")` and `2.5*kj.ureg.m` have no uncertainty.

To give an uncertainty yourself, or to say a value has none:

```python
L = Quantity(2.5, "m", uncertainty=0.02)             # in the value's units
k = Quantity(0.72, "W/m/K", uncertainty="5 %")       # of the value
T_s = Quantity(25.0, "degC", uncertainty=Quantity(0.5, "K"))
D = Quantity("12.70 ± 0.05 mm")                      # or "12.70(5) mm"
g = Quantity(9.81, "m/s^2", exact=True)              # exact, whatever its digits
n = Quantity(2.5, "").exact()                        # the same, of a value you have
V = Quantity(20.0, "mph").plus_minus(2.5)            # Pint's way: in place of any it had
```

A temperature's uncertainty is a difference: `T_s` above is 25.0 °C ± 0.5 Δ°C. For an array, one uncertainty goes with every element, or give one for each; either way each element's is its own.

> [!note] What the ± means
>
> kiloJoule takes each uncertainty as it's given and combines them as the root of the sum of their squares. It doesn't know whether yours is a standard deviation or a 95 % interval, so give them all the same way. Property sources mostly state expanded uncertainties (about 95 %), and a typed digit is a bound, so a result's ± is closest to a 95 % interval.

## How it's carried

Arithmetic carries the uncertainty by the usual first-order rules, the ones Pint and the `uncertainties` package use: absolute uncertainties add in quadrature in a sum, relative ones in a product, and a power multiplies the relative uncertainty.

The examples on this page show each result's uncertainty, which one setting turns on ([Showing it](#showing-it)):

```python
kj.params["display.uncertainty"] = "results"
```

```python
%%kilojoule
L = Quantity(2.50, "m")
W = Quantity(0.5, "m")
A = L*W
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   L &=  \left(2.50\,{\color{gray}{{\scriptstyle \pm\,0.01}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   W &=  \left(0.5\,{\color{gray}{{\scriptstyle \pm\,0.1}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A &=   L  \cdot  W  \\
>     &=  2.50\ \mathrm{m}  \cdot  0.5\ \mathrm{m} \\
>     &= \left(1.3\,{\color{gray}{{\scriptstyle \pm\,0.3}}}\right)\ \mathrm{m}^{2}
> \end{aligned}
> $$
<!-- kj:end -->

Everything else goes by the **method of sequential perturbations**: the function is evaluated again with each input raised by its uncertainty and again with it lowered, and half of the difference is that input's part of the result's uncertainty. That covers numpy's functions (`sqrt`, `exp`, `log`, `sum`, `interp` ...), the special functions, property lookups, the formula library and the solver. No library that supplies properties carries an uncertainty through, and this way none has to.

```python
%%kilojoule
m = sqrt(Quantity(25.0, "W/m^2/K")*Quantity(0.040, "m")/(Quantity(180., "W/m/K")*Quantity(1.0e-4, "m^2")))
theta = exp(-m*Quantity(0.100, "m"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   m &=  \sqrt{\frac{  25.0\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  0.040\ \mathrm{m}  }{  180\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  0.00010\ \mathrm{m}^{2}  }}  = \left(7.5\,{\color{gray}{{\scriptstyle \pm\,0.4}}}\right)\ \frac{1}{\mathrm{m}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta &=  \mathrm{ exp }\left(  -m  \cdot  0.100\ \mathrm{m}  \right) \\
>     &= \mathrm{ exp }\left(  -\left( 7.5\ \frac{1}{\mathrm{m}} \right)  \cdot  0.100\ \mathrm{m}  \right)\\
>     &= 0.47\,{\color{gray}{{\scriptstyle \pm\,0.02}}}
> \end{aligned}
> $$
<!-- kj:end -->

kiloJoule knows what two values have in common. `x - x` is exactly zero, and `2*x - x` is as uncertain as `x`, not more:

```python
x = Quantity(10.0, "m", uncertainty=1.0)
print(x - x, "|", 2*x - x, "|", (3*x).uncertainty)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0 m | (10 ± 1) m | 3 m
> ```
<!-- kj:end -->

A function of your own that's written with quantities needs nothing. One that takes a value's number out (`x.magnitude`, `float(x)`), or calls another library, loses the uncertainty there. `kj.propagate` gives it back, by the same sequential perturbation:

```python
import scipy.special

J_2 = kj.propagate(lambda x: scipy.special.jv(2, x.magnitude))
print(J_2(Quantity(1.50, "")).uncertainty)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.0024848
> ```
<!-- kj:end -->

## Showing it

Three settings say what's shown. They're display settings, so they go in `kj.setup(display={...})`, `kj.params`, a profile, or the `[display]` section of your own `kilojoule.toml`.

| Setting | Values | What it does |
| --- | --- | --- |
| `display.uncertainty` | `"none"` (default), `"results"`, `"all"` | where the ± is shown: nowhere; on a value typed in and on a calculation's result; or on every number, the ones substituted into a calculation too |
| `display.uncertainty_form` | `"absolute"` (default), `"relative"` | (2.50 ± 0.01) m, or 2.50 m ± 0.40 % |
| `display.uncertainty_digits` | `1` (default), `2` | significant digits of the uncertainty; the value is rounded to the same place |
| `display.significant_figures` | `"auto"` (default), or 1 to 15 | `"auto"` shows a value to its last certain digit, whether or not the ± is shown, and an exact value with 5 figures; a number shows every value with that many |

One cell with each setting, and last with the uncertainty set as the value is ([The style](#the-style)):

![The same three lines shown with no uncertainty, with each result's, with every number's, as percentages, and without the gray, small style](_static/guides/uncertainty-shown.png)

A line's [marker](calculations.md#markers) says otherwise for that line: `#[uncertainty=none]`, `#[uncertainty=results]`, `#[uncertainty=all]`, `#[uncertainty=absolute]`, `#[uncertainty=relative]` (one of each kind can go together), and `#[sigfigs=4]` or `#[sigfigs=auto]`.

With nothing set, a calculation shows each value to its last certain digit and no more:

```python
kj.params["display.uncertainty"] = "none"       # the default
```

```python
%%kilojoule
q_flux = Quantity(0.72, "W/m/K")*(Quantity(22.5, "degC") - Quantity(4.0, "degC"))/Quantity(0.250, "m")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q_{\mathrm{flux}} &=  \frac{  0.72\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  \left(  22.5\ \mathrm{{}^{\circ}C} - 4.0\ \mathrm{{}^{\circ}C}  \right)  }{ 0.250\ \mathrm{m} }  = 53.3\ \frac{\mathrm{W}}{\mathrm{m}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

With every number's uncertainty, in percent:

```python
%%kilojoule
q_flux = Quantity(0.72, "W/m/K")*(Quantity(22.5, "degC") - Quantity(4.0, "degC"))/Quantity(0.250, "m")  #[uncertainty=all uncertainty=relative]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q_{\mathrm{flux}} &=  \frac{  0.72\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}\ {\color{gray}{{\scriptstyle \pm\,1.4\,\%}}}  \cdot  \left(  \left(22.5\,{\color{gray}{{\scriptstyle \pm\,0.1}}}\right)\ \mathrm{{}^{\circ}C} - \left(4.0\,{\color{gray}{{\scriptstyle \pm\,0.1}}}\right)\ \mathrm{{}^{\circ}C}  \right)  }{ 0.250\ \mathrm{m}\ {\color{gray}{{\scriptstyle \pm\,0.40\,\%}}} }  = 53.3\ \frac{\mathrm{W}}{\mathrm{m}^{2}}\ {\color{gray}{{\scriptstyle \pm\,1.6\,\%}}} 
> \end{aligned}
> $$
<!-- kj:end -->

A temperature in °C or °F is always shown with its uncertainty in degrees: a percentage of 25 °C would mislead. To show more figures than the uncertainty allows, or fewer, give a number:

```python
%%kilojoule
q_flux = Quantity(0.72, "W/m/K")*(Quantity(22.5, "degC") - Quantity(4.0, "degC"))/Quantity(0.250, "m")  #[sigfigs=4]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q_{\mathrm{flux}} &=  \frac{  0.72\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  \left(  22.5\ \mathrm{{}^{\circ}C} - 4.0\ \mathrm{{}^{\circ}C}  \right)  }{ 0.25\ \mathrm{m} }  = 53.28\ \frac{\mathrm{W}}{\mathrm{m}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

Printing a value follows the same settings (`print(L)`), and a format of your own is used as it is (`f"{L:.4f~P}"`). The states table shows each entry to its last certain digit too, and never more decimals than the column has.

### The style

The ± and what follows it are drawn in the `uncertainty` style, gray and small by default, so the value is what's read first. It's a [style](styles.md) like the others:

```python
kj.params["styles.uncertainty"] = None                                # as the value is set
kj.params["styles.uncertainty"] = kj.Style(size="smaller")            # smaller, in the value's color
kj.params["styles.uncertainty"] = {"color": "blue", "size": "small"}
```

<!-- kj:setup
kj.params["styles.uncertainty"] = kj.Style(color="gray", size="small")
-->

A style's `size` is `"small"` (an exponent's size) or `"smaller"`; its color is any color a style takes.

### More figures than are certain

A set number of figures shows digits the uncertainty says nothing sure about. Give them a style, and they're there to read while the certain ones stand out:

<!-- kj:skip -->
```python
kj.setup("heat transfer", display={"significant_figures": 5}, styles={"uncertain_digits": {"color": "gray"}})
```

A heat rate of 442.46 W ± 100 W is then $4{\color{gray}{42.46}}\ \mathrm{W}$, and an exact value is unchanged. The tables of states do the same. The style is none by default, and with `"auto"` figures there are no such digits to style.

## Properties

A value from a property object has the uncertainty its source reports: the paper behind the equation of state, the correlation or the table. Where the source states none, kiloJoule uses an estimate of its own and says so.

```python
kj.params.update(display={"uncertainty": "results", "uncertainty_form": "relative"})
```

```python
%%kilojoule
water = kj.realfluid.Properties("Water")
T_1 = Quantity(300, "degC")
p_1 = Quantity(1000, "kPa")
rho_1 = water.rho(T=T_1, p=p_1)
mu_1 = water.mu(T=T_1, p=p_1)
k_Cu = kj.solid.Properties("copper").k(T=Quantity(300, "K"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{water} &=  \mathrm{ \underset{ realfluid }{ Properties } }\left( Water \right)  =  <realfluid.Properties: water (H2O), CoolProp Water>  
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{1} &=  300\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{1} &=  1000\ \mathrm{kPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{1} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 300\ \mathrm{{}^{\circ}C}, p = 1000\ \mathrm{kPa} \right) = 3.876\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}\ {\color{gray}{{\scriptstyle \pm\,0.050\,\%}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu_{1} &=  \underset{ \mathrm{water} }{ \mu }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ \mu }\left( T = 300\ \mathrm{{}^{\circ}C}, p = 1000\ \mathrm{kPa} \right) = 2.02\times 10^{-5}\ \mathrm{Pa} \cdot \mathrm{s}\ {\color{gray}{{\scriptstyle \pm\,2.0\,\%}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   k_{\mathrm{Cu}} &=  \underset{ \mathrm{solid.Properties("copper")} }{ k }\left( T = 300\ \mathrm{K} \right)  = 4.0\times 10^{2}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}\ {\color{gray}{{\scriptstyle \pm\,3.0\,\%}}} 
> \end{aligned}
> $$
<!-- kj:end -->

`uncertainty_budget()` says where a value's uncertainty comes from, the largest part first, and what each figure rests on:

```python
air = kj.idealgas.Properties("Air")
Pr = water.Pr(T=T_1, p=p_1)
Pr.uncertainty_budget()
```

<!-- kj:output -->
> [!example] Output
>
> | Cause | Uncertainty | Share | From |
> |:--|--:|--:|:--|
> | viscosity of water | 0.019  | 49.8% | 2 % for viscosity, Huber et al. (2009) |
> | thermal conductivity of water | 0.019  | 49.8% | 2 % for thermal conductivity, Huber et al. (2012) |
> | heat capacity of water | 0.0019  | 0.5% | 0.2 % for heat capacity, Wagner and Pruß (2002), as quoted elsewhere |
<!-- kj:end -->

```python
air.cp(T=Quantity(400, "K")).uncertainty_budget()
```

<!-- kj:output -->
> [!example] Output
>
> | Cause | Uncertainty | Share | From |
> |:--|--:|--:|:--|
> | heat capacity of air | 10 J/K/kg_a | 100.0% | kiloJoule's estimate, 1 % for heat capacity: NASA Glenn (2002) states none |
<!-- kj:end -->

`kj.Sources()` lists each estimate under **Estimated uncertainties**, so a notebook's last cell says which of its numbers rest on one.

What goes into a property's uncertainty:

- **Its inputs'.** The lookup is evaluated again with each uncertain input raised and lowered.
- **Its source's**, at that state: the density of water at 25 °C and 1 atm is known to 0.0001 %, and at 300 °C and 1 MPa to 0.05 %.
- **What's shared.** Every density of water is off the same way, so `rho_1*v_1` is exactly 1. Two enthalpies from one equation of state are off the same way too: `h_1 - h_2` is uncertain by the heat capacity's share *of the difference*, not by the two enthalpies' uncertainties added.

> [!note] Enthalpy, internal energy and entropy
>
> These have an arbitrary zero, so a source states no uncertainty for them. kiloJoule takes theirs as the source's figure for heat capacity (the middle of the figures it states), of the value measured from the zero: CoolProp's own reference state for a real fluid, and 25 °C for an ideal gas, which leaves an enthalpy of formation out. A difference of two is then uncertain by that fraction of itself, wherever the zero is. One enthalpy's own uncertainty still depends on its zero, as the enthalpy does.

[Uncertainty data](uncertainty-data.md) lists every figure: for each source, where it was read (the source itself, its abstract, or another publication quoting it), and each figure with the property, phase and range it's stated for, then kiloJoule's own estimates. The figures were collected in one pass and spot-checked, so check one against its source before a result depends on it. They're in the package, in `kilojoule/_uncertainty/data/reported.json`.

Not covered: the critical region, where sources say only that uncertainties are much larger; `kj.Mixture` and the humid-air and ideal-gas models' own error (an ideal gas isn't uncertain in how ideal it is); the molar masses and the constants, which are exact here; and the correlations of the formula library, which have an accuracy of their own that isn't followed yet.

## The solver, formulas and tables

A value the [solver](solver.md) finds has the uncertainty its equations' values give it, the same as the calculation written out would have:

```python
kj.params["display.uncertainty_form"] = "absolute"
```

```python
%%kilojoule --solve
h_bar = Quantity(25.0, "W/m^2/K")
A_s = Quantity(2.00, "m^2")
T_inf = Quantity(20.0, "degC")
q = Quantity(1500., "W")
q == h_bar*A_s*(T_surface - T_inf)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \overline{h} &=  \left(25.0\,{\color{gray}{{\scriptstyle \pm\,0.1}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{s} &=  \left(2.00\,{\color{gray}{{\scriptstyle \pm\,0.01}}}\right)\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\infty} &=  \left(20.0\,{\color{gray}{{\scriptstyle \pm\,0.1}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=  \left(1500\,{\color{gray}{{\scriptstyle \pm\,1}}}\right)\ \mathrm{W} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=   \overline{h}  \cdot  A_{s}   \cdot  \left(  T_{\mathrm{surface}} - T_{\infty}  \right)  \\
>   1500\ \mathrm{W} &=   25.0\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  2.00\ \mathrm{m}^{2}   \cdot  \left(  50.0\ \mathrm{{}^{\circ}C} - 20.0\ \mathrm{{}^{\circ}C}  \right)  \\
>   \left(1500\,{\color{gray}{{\scriptstyle \pm\,1}}}\right)\ \mathrm{W} &= \left(1500\,{\color{gray}{{\scriptstyle \pm\,1}}}\right)\ \mathrm{W} \quad \checkmark
> \end{aligned}
> $$
>
> **Solved** line 6 for $T_{\mathrm{surface}}$, symbolically:
>
> $$
> \begin{aligned}
>   T_{\mathrm{surface}} &= \left(50.0\,{\color{gray}{{\scriptstyle \pm\,0.2}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
<!-- kj:end -->

A [formula](formulas.md) carries it whichever symbol it's asked for, a root found numerically included. A design the [optimizer](optimizer.md) picks is exact: it's a choice, not a measurement.

## Reading it

```python
A = Quantity(2.50, "m")*Quantity(0.5, "m")
print(A.uncertainty, "|", A.relative_uncertainty, "|", A.is_exact, "|", A.magnitude)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.25005 m² | 0.20003999600079977 | False | 1.25
> ```
<!-- kj:end -->

| | |
| --- | --- |
| `x.uncertainty` | the uncertainty, a quantity in the value's units (zero for an exact value) |
| `x.relative_uncertainty` | the same as a fraction of the value |
| `x.is_exact` | whether it has none |
| `x.exact()` | the same value with none |
| `x.plus_minus(u)` | the same value with the uncertainty `u`, in place of any it had |
| `x.uncertainty_budget()` | what it comes from |
| `x.magnitude` | the number, as always: a plain `float` |

## Turning it off

| Setting | What it does |
| --- | --- |
| `uncertainty.typed` | `"last digit"` (default): 2.5 is ±0.1. `"half digit"`: ±0.05. `"exact"`: a typed number has none |
| `uncertainty.properties` | `False`: a property value has only its inputs' uncertainty |
| `uncertainty.track` | `False`: nothing is followed, and every value is exact |

These change what a result's uncertainty is, so they go in a notebook's `kj.setup(uncertainty={...})` or in a profile, where a reader can see them, and not in your own `kilojoule.toml`. For five figures on every value, as before, set `display.significant_figures = 5`.
