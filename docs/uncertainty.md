---
title: Uncertainty
updated: 2026-12-31
---

# Uncertainty

A value in a kiloJoule notebook has an uncertainty, unless it's exact: a length typed as `2.50` is known to about ±0.006, and a conductivity from a handbook to a few percent. kiloJoule carries those through every calculation, so a result knows how well it's known. The number itself doesn't change: each value is the plain number it always was, every calculation gives the same result, and the uncertainty travels beside it.

Each result is shown with its ±, and rounded where the ± is, which is what significant figures are for. One setting [leaves the ± out](#showing-it) and keeps the rounding.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC", quiet=True)
-->

## A value and its uncertainty

A number typed with a decimal point is taken as rounded to its last digit, so it's uncertain by about half of that digit either way. One typed without a decimal point is exact:

| Written | Is |
| --- | --- |
| `Quantity(2.5, "m")` | 2.50 m ± 0.06 m |
| `Quantity(2.50, "m")` | 2.500 m ± 0.006 m |
| `Quantity(300., "K")` | 300.0 K ± 0.6 K |
| `Quantity(1.5e3, "Pa")` | 1500 Pa ± 60 Pa |
| `Quantity(300, "K")`, `Quantity(1e-3, "m")` | exact: no decimal point |
| `Quantity("2.50 m")` | 2.500 m ± 0.006 m: text says as much as a number |
| `Quantity([1.0, 2.25], "m")` | each number has its own: ±0.06 m and ±0.006 m |

So the digits you type say how well you know the number, as they do on paper. Write `25` for a count or a value that is what it is by definition, and `25.0` for one read to a tenth.

Only a number written out in `Quantity(...)` has digits to read. A name or an expression is exact unless you say otherwise: `Quantity(L_0, "m")`, `Quantity(1/3, "")` and `2.5*kj.ureg.m` have no uncertainty.

To give an uncertainty yourself, or to say a value has none:

```python
L = Quantity(2.5, "m", uncertainty=0.02)             # in the value's units
k = Quantity(0.72, "W/m/K", uncertainty="5 %")       # of the value
T_s = Quantity(25.0, "degC", uncertainty=Quantity(0.5, "K"))
D = Quantity("12.70 ± 0.05 mm")                      # as text
T_m = Quantity(25.0, "degC", standard_uncertainty=0.2)   # one standard deviation
G = Quantity("6.67430(15)e-11 m^3/kg/s^2")           # the same, 0.00015e-11, as CODATA writes it
g = Quantity(9.81, "m/s^2", exact=True)              # exact, whatever its digits
n = Quantity(2.5, "").exact()                        # the same, of a value you have
V = Quantity(20.0, "mph").plus_minus(2.5)            # Pint's way: in place of any it had
```

A temperature's uncertainty is a difference: `T_s` above is 25.0 °C ± 0.5 Δ°C. For an array, one uncertainty goes with every element, or give one for each; either way each element's is its own.

A value that can be farther off one way than the other takes its two sides, `uncertainty=(+0.05, -0.02)`. [Monte Carlo](#monte-carlo) follows those.

> [!note] What the ± means
>
> Every ± is a 95 % interval: where the true value is, 95 times in 100. That's how property sources and instrument makers mostly state theirs, and how a result's is given.
>
> Some uncertainties come as a **standard uncertainty** instead, which is one standard deviation: the scatter of repeated readings, a fit's standard error, a physical constant's. Give one as `standard_uncertainty=` (or `x.plus_minus(0.2, standard=True)`), and kiloJoule converts it. The ± is 1.96 times as large, so `T_m` above is 25.00 °C ± 0.39 °C. `T_m.standard_uncertainty` gives the 0.2 back.
>
> Digits in parentheses are a standard uncertainty too, in units of the last digit, as the GUM, NIST and CODATA write one. So `"12.70(5) mm"` is 12.70 mm ± 0.10 mm, and `"12.70 ± 0.05 mm"` is ±0.05 mm.

## How it's carried

Arithmetic carries the uncertainty by the usual first-order rules, the ones Pint and the `uncertainties` package use: absolute uncertainties add in quadrature in a sum, relative ones in a product, and a power multiplies the relative uncertainty.

[How uncertainty is calculated](uncertainty-theory.md) has the equations behind this page, their sources, the assumptions they rest on and how they were checked.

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
>   L &=  \left(2.50{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   W &=  \left(0.5{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A &=   L  \cdot  W \\
>     &=  2.50\ \mathrm{m}  \cdot  0.5\ \mathrm{m} \\
>     &= \left(1{\color{gray}{.25}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.14}}}\right)\ \mathrm{m}^{2}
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
>   m &=  \sqrt{\frac{  25.0\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  0.040\ \mathrm{m}  }{  180\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  0.00010\ \mathrm{m}^{2}  }}  = \left(7{\color{gray}{.45}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.22}}}\right)\ \frac{1}{\mathrm{m}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta &=  \mathrm{ exp }\left(  -m  \cdot  0.100\ \mathrm{m}  \right) \\
>     &= \mathrm{ exp }\left(  -\left( 7{\color{gray}{.45}}\ \frac{1}{\mathrm{m}} \right)  \cdot  0.100\ \mathrm{m}  \right) \\
>     &= 0.4{\color{gray}{75}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.011}}}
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
> 0.0014059
> ```
<!-- kj:end -->

## Showing it

Where the ± is shown is in the show letters ([Stages in detail](calculations.md#stages-in-detail)), with a `u` after the stage whose values have it:

| Letters | What's shown |
| --- | --- |
| `SNru` (the default) | the ± on each result: a calculation's, and a value typed in or printed |
| `SNr` | no uncertainty |
| `SNuru` | the ± on the values substituted into a calculation too |
| `SNruU` | the ± on each result, then how it's calculated from the uncertainties of the values on its line ([How it's propagated](#how-its-propagated)) |

The three are separate: `nu`, `ru` and `U` can each be there or not. The letters are a line's `#[show=snru]`, a cell's `%%kilojoule --show SNru`, or the `display.show` setting, in `kj.setup(display={"show": "SNr"})`, `kj.params`, a profile, or the `[display]` section of your own `kilojoule.toml`. The nearest one decides, so a line with letters of its own and no `u` shows no ±.

The keyword `uncertainty` says the same in words, and leaves the rest of what a line shows as it is ([In words](calculations.md#in-words)): `hide`, or any of `terms` (`nu`), `result` (`ru`) and `details` (`U`), separated by commas.

| Where | In letters | In words |
| --- | --- | --- |
| a line | `#[show=SNruU]` | `#[uncertainty=result,details]` |
| a cell | `%%kilojoule --show SNruU` | `%%kilojoule --uncertainty result,details` |
| a notebook | `display={"show": "SNruU"}` | `display={"uncertainty": "result,details"}` |

More display settings say how it's written:

| Setting | Values | What it does |
| --- | --- | --- |
| `display.uncertainty_form` | `"absolute"` (default), `"relative"` | (2.50 ± 0.01) m, or 2.50 m ± 0.40 % |
| `display.uncertainty_digits` | `2` (default), `1` | significant digits of the uncertainty; the value is rounded to the same place |
| `display.correlation_label` | `"corr"` (default), or a word of yours | what's under a [correlation's](#correlations) ±; `""` for nothing |
| `display.digit_style` | `"matched"` (default), or one of five others | how the uncertain digits and the ± are colored ([Coloring the digits](#coloring-the-digits)) |
| `display.significant_figures` | `"auto"` (default), or 1 to 15 | `"auto"` rounds a value where its uncertainty is rounded, whether or not the ± is shown, and shows an exact value with 5 figures; a number shows every value with that many |

A line's [marker](calculations.md#markers) says how its own values are written: `#[uncertainty=relative]` or `#[uncertainty=absolute]`, and `#[sigfigs=4]` or `#[sigfigs=auto]`. `#[uncertainty=relative]` on a line that shows no ± shows its result's.

Two digits is what the GUM, the international guide to uncertainty, gives as the most to report (clause 7.2.6). So a calculated value ends with two digits that are uncertain, and those are enough to check a hand calculation against. A number that was typed has one digit of its own: 22.5 is 22.50 ± 0.06. One given with its uncertainty keeps the digits it was given with.

With nothing set, a calculation's result has its ±, and the values substituted are rounded where theirs are:

```python
%%kilojoule
q_flux = Quantity(0.72, "W/m/K")*(Quantity(22.5, "degC") - Quantity(4.0, "degC"))/Quantity(0.250, "m")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q_{\mathrm{flux}} &=  \frac{  0.72\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  \left(  22.5\ \mathrm{{}^{\circ}C} - 4.0\ \mathrm{{}^{\circ}C}  \right)  }{ 0.250\ \mathrm{m} }  = \left(53{\color{gray}{.28}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.49}}}\right)\ \frac{\mathrm{W}}{\mathrm{m}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

Without the ±, for a line, and `display={"uncertainty": "hide"}` for a notebook:

```python
%%kilojoule
q_flux = Quantity(0.72, "W/m/K")*(Quantity(22.5, "degC") - Quantity(4.0, "degC"))/Quantity(0.250, "m")  #[uncertainty=hide]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q_{\mathrm{flux}} &=  \frac{  0.72\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  \left(  22.5\ \mathrm{{}^{\circ}C} - 4.0\ \mathrm{{}^{\circ}C}  \right)  }{ 0.250\ \mathrm{m} }  = 53{\color{gray}{.28}}\ \frac{\mathrm{W}}{\mathrm{m}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

With every number's uncertainty, in percent:

```python
%%kilojoule
q_flux = Quantity(0.72, "W/m/K")*(Quantity(22.5, "degC") - Quantity(4.0, "degC"))/Quantity(0.250, "m")  #[show=snuru uncertainty=relative]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q_{\mathrm{flux}} &=  \frac{  0.72{\color{gray}{0}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}\ {\color{gray}{{\scriptstyle \pm\thinspace 0.79\thinspace\verb!%!}}}  \cdot  \left(  \left(22.5{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C} - \left(4.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C}  \right)  }{ 0.250{\color{gray}{0}}\ \mathrm{m}\ {\color{gray}{{\scriptstyle \pm\thinspace 0.23\thinspace\verb!%!}}} }  = 53{\color{gray}{.28}}\ \frac{\mathrm{W}}{\mathrm{m}^{2}}\ {\color{gray}{{\scriptstyle \pm\thinspace 0.93\thinspace\verb!%!}}} 
> \end{aligned}
> $$
<!-- kj:end -->

A temperature in °C or °F is always shown with its uncertainty in degrees: a percentage of 25 °C would mislead. To show more figures than the uncertainty allows, or fewer, give a number. The ± is then written no finer than the value's last digit, and left out where it's too small to show there: a thermal efficiency of 28.971 ± 0.002 % to three figures is 29.0 %.

```python
%%kilojoule
q_flux = Quantity(0.72, "W/m/K")*(Quantity(22.5, "degC") - Quantity(4.0, "degC"))/Quantity(0.250, "m")  #[sigfigs=4]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q_{\mathrm{flux}} &=  \frac{  0.72\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  \left(  22.5\ \mathrm{{}^{\circ}C} - 4.0\ \mathrm{{}^{\circ}C}  \right)  }{ 0.25\ \mathrm{m} }  = \left(53{\color{gray}{.28}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.49}}}\right)\ \frac{\mathrm{W}}{\mathrm{m}^{2}} 
> \end{aligned}
> $$
<!-- kj:end -->

Printing a value follows the same settings (`print(L)`), and a format of your own is used as it is (`f"{L:.4f~P}"`). A five is rounded up, as by hand: 318.15 K to one decimal is 318.2 K, wherever kiloJoule shows it: in a calculation, a table, a solution or a plot's label. Python's own format gives 318.1.

### In tables

The tables of states and processes round each entry where its uncertainty is, with no more decimals than its column has, and [color its digits](#coloring-the-digits). They leave the ± out, since a wide table is easier to read without it. To show it, for a course or a notebook:

<!-- kj:skip -->
```python
kj.setup("thermo", display={"table_uncertainty": True})
```

or in one table, whatever the setting:

<!-- kj:skip -->
```python
kj.states.display(uncertainty=True)
```

|   | $T$ [K] | $p$ [kPa] | $h$ [kJ/kg] |
| --- | --- | --- | --- |
| 1 | 573 ± 2 | 2000 ± 50 | 3024.2 ± 7.8 |
| 2 | 318.2 ± 0.1 | 9.595 ± 0.049 | 2462.7 ± 5.5 |

An entry with its ± is rounded where the ± is, so entries in a column can have different decimals. Decimals you ask for (`decimals=`, or a column's own) are kept. `display.uncertainty_form` makes each ± a percentage here too, except in °C and °F, and a correlation's own is marked, as in 345 ± 13 ± 86<sub>corr</sub>. An exact entry has none.

`display.uncertainty`, `--uncertainty` and `#[uncertainty=...]` are for calculations, and don't change a table.

### Coloring the digits

A value's last digits are the ones its uncertainty reaches, and they're drawn in gray, whether or not the ± is shown. Where a [correlation](#correlations) adds uncertainty of its own, the digits that only it reaches are orange, and so is its ±. So in 114.86 ± 0.19 ± 29:

| Part | Color | Why |
| --- | --- | --- |
| 1 | black | nothing reaches it |
| 14 | orange, like the ± 29 | only the correlation's uncertainty reaches these |
| .86 | gray, like the ± 0.19 | the inputs' uncertainty reaches these |

<!-- kj:setup
Re_D, Pr = Quantity(5.00e4, ""), Quantity(0.705, "")
k_air, D = Quantity(0.0263, "W/m/K"), Quantity(0.0200, "m")
-->

```python
%%kilojoule --uncertainty result
Nubar_D = kj.formulas.dittus_boelter(Re_D=Re_D, Pr=Pr, process="heating")
hbar = Nubar_D*k_air/D  #[uncertainty=hide]
```

<!-- kj:output -->
> [!example] Output
>
> Dittus–Boelter (Dittus and Boelter, 1930; Winterton, 1998):<sup>†</sup>
>
> $$
> \begin{aligned}
>   \overline{Nu}_{D} &=    0.023  \cdot  {Re_{D}}^{\frac{ 4 }{ 5 }}   \cdot  {Pr}^{0.4} \\
>     &=   0.023  \cdot  {\left(5.00\times 10^{4} \right)}^{\frac{ 4 }{ 5 }}   \cdot  {0.705}^{0.4} \\
>     &= 1{\color{#CC5F14}{14}}{\color{gray}{.86}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.11}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 29_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $\overline{Nu}_ {D}$ is the Nusselt number, $Re_{D}$ is the Reynolds number, $Pr$ is the Prandtl number, and $n = 0.4$ for process = heating. Properties at the mean temperature $T_{m}$.
>
> $$
> \begin{aligned}
>   \overline{h} &=  \frac{  \overline{Nu}_{D}  \cdot  k_{\mathrm{air}}  }{ D } \\
>     &= \frac{  1{\color{#CC5F14}{14}}{\color{gray}{.86}}  \cdot  0.0263\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 0.0200\ \mathrm{m} } \\
>     &= 1{\color{#CC5F14}{51}}{\color{gray}{.04}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Dittus–Boelter: ±25 % (Lienhard V and Lienhard IV, 2024, p. 369).</small>
<!-- kj:end -->

A digit is colored from the place of the uncertainty's first digit on: the 0.19 starts in the tenths, so the tenths and everything after them are its digits. An exact value has none. With a set number of figures, as in `display={"significant_figures": 5}`, the digits after those two are colored too, so 442.46 W ± 11 W is $4{\color{gray}{42.46}}\ \mathrm{W}$. The tables of states show the same colors, and the same underlines.

This is the digit style `matched`, one of six:

| Digit style | The digits | Each ± |
| --- | --- | --- |
| `matched` (default) | the color of the ± that reaches them | the inputs' gray, a correlation's orange |
| `correlation` | orange where only a correlation's ± reaches them | the inputs' gray, a correlation's orange |
| `plus-minus` | plain | the inputs' gray, a correlation's orange |
| `fade` | lighter the less certain they are, in two grays | gray |
| `underline` | underlined where only a correlation's ± reaches them | gray |
| `plain` | plain | gray |

The gray and the orange are equally light, so they look the same in a grayscale print. `underline` tells the digits apart with no color at all, and [`display.no_color`](styles.md#without-color) takes the colors out of the whole notebook.

Two colors after the name replace its own, the inputs' and then the correlation's: `matched,blue,#CC5F14`. A color is one that a [style](styles.md#a-style) takes. For `fade` they're the digits' colors, and for `underline` and `plain` those of the ±.

It's chosen for a course, a notebook, a cell or a line, and the nearest one decides:

| Where | How |
| --- | --- |
| a course | `digit_style = "plain"` in the `[display]` section of the course's profile ([Settings files](settings.md)) |
| a notebook | `kj.setup(..., display={"digit_style": "plain"})` |
| a cell | `%%kilojoule --digit-style plain` |
| a line | `#[digit_style=plain]` at its end, or on a line of its own above it |

Your own `kilojoule.toml` can have it too, for every notebook you open. In one cell, the digits underlined, and on its last line plain:

```python
%%kilojoule --digit-style underline
hbar = Nubar_D*k_air/D
hbar_2 = 2*hbar  #[digit_style=plain]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \overline{h} &=  \frac{  \overline{Nu}_{D}  \cdot  k_{\mathrm{air}}  }{ D } \\
>     &= \frac{  1\underline{14}.86  \cdot  0.0263\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 0.0200\ \mathrm{m} } \\
>     &= \left(1\underline{51}.04\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.56}}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 38_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \overline{h}_{2} &=   2  \cdot  \overline{h} \\
>     &=  2  \cdot  151.04\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} \\
>     &= \left(302.1\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.1}}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 76_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
<!-- kj:end -->

For a look none of the six has, each part is a [style](styles.md) by role: `styles.uncertain_digits`, `styles.uncertainty` (the inputs' ±, or the only one), `styles.correlation_digits` and `styles.correlation_uncertainty`. They're `"auto"`, which is as the digit style has them. One you set is used in its place, for that part alone, unless a cell or a line names a digit style:

```python
kj.params["styles.uncertainty"] = None                        # the ± as the value is set
kj.params["styles.uncertainty"] = kj.Style(size="smaller")    # smaller still, in the value's color
kj.params["styles.uncertainty"] = "auto"                      # as the digit style has it
```

To keep the colors in the notebook and have the PDF or the web page in black, export it in another style: `export_pdf(style="report")` ([A plainer look](exporting.md#a-plainer-look)).

### How it's propagated

A capital `U` in a line's show letters ([Stages in detail](calculations.md#stages-in-detail)) writes out, after the result, how its uncertainty is calculated from the uncertainties of the values on its line:

```python
%%kilojoule
k_b = Quantity(0.72, "W/m/K")
L_b = Quantity(0.250, "m")
T_hot = Quantity(22.5, "degC")
T_cold = Quantity(4.0, "degC")
q_b = k_b*(T_hot - T_cold)/L_b   #[show=snruU]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   k_{b} &=  \left(0.72{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   L_{b} &=  \left(0.250{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0006}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{hot}} &=  \left(22.5{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{cold}} &=  \left(4.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{b} &=  \frac{  k_{b}  \cdot  \left(  T_{\mathrm{hot}} - T_{\mathrm{cold}}  \right)  }{ L_{b} } \\
>     &= \frac{  0.72\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  \left(  22.5\ \mathrm{{}^{\circ}C} - 4.0\ \mathrm{{}^{\circ}C}  \right)  }{ 0.250\ \mathrm{m} } \\
>     &= \left(53{\color{gray}{.28}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.49}}}\right)\ \frac{\mathrm{W}}{\mathrm{m}^{2}}\\
>   u_{q_{b}} &= \Big[ \left( \frac{\partial q_{b}}{\partial k_{b}}\thinspace u_{k_{b}} \right)^{2} + \left( \frac{\partial q_{b}}{\partial T_{\mathrm{hot}}}\thinspace u_{T_{\mathrm{hot}}} \right)^{2} + \left( \frac{\partial q_{b}}{\partial T_{\mathrm{cold}}}\thinspace u_{T_{\mathrm{cold}}} \right)^{2} \\
>     &\qquad + \left( \frac{\partial q_{b}}{\partial L_{b}}\thinspace u_{L_{b}} \right)^{2} \Big]^{1/2} \\
>     &= \Big[ \left( \frac{T_{\mathrm{hot}} - T_{\mathrm{cold}}}{L_{b}} \cdot u_{k_{b}} \right)^{2} + \left( \frac{k_{b}}{L_{b}} \cdot u_{T_{\mathrm{hot}}} \right)^{2} + \left( - \frac{k_{b}}{L_{b}} \cdot u_{T_{\mathrm{cold}}} \right)^{2} \\
>     &\qquad + \left( - \frac{k_{b} \cdot \left(T_{\mathrm{hot}} - T_{\mathrm{cold}}\right)}{L_{b}^{2}} \cdot u_{L_{b}} \right)^{2} \Big]^{1/2} \\
>     &= \Big[ \left( 74\ \frac{\mathrm{K}}{\mathrm{m}} \cdot 0.0057\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)} \right)^{2} + \left( 2.88\ \frac{\mathrm{W}}{\left(\mathrm{\Delta {}^{\circ}C} \cdot \mathrm{m}^{2}\right)} \cdot 0.057\ \mathrm{\Delta {}^{\circ}C} \right)^{2} \\
>     &\qquad + \left( -2.88\ \frac{\mathrm{W}}{\left(\mathrm{\Delta {}^{\circ}C} \cdot \mathrm{m}^{2}\right)} \cdot 0.057\ \mathrm{\Delta {}^{\circ}C} \right)^{2} + \left( -213\ \frac{\mathrm{W}}{\mathrm{m}^{3}} \cdot 0.00057\ \mathrm{m} \right)^{2} \Big]^{1/2} \\
>     &= 0.49\ \frac{\mathrm{W}}{\mathrm{m}^{2}}
> \end{aligned}
> $$
<!-- kj:end -->

After the result come four forms of one formula:

1. **The formula,** with each partial derivative named. $u_k$ is the uncertainty of $k$.
2. **The partial derivatives written out,** in the line's own names.
3. **The numbers:** each derivative's value, with its units, times the uncertainty of its input.
4. **The uncertainty,** as the ± writes it.

What goes into it:

- **The inputs are the names and table entries the line reads** that have an uncertainty, each with the uncertainty it has by then, whatever that came from. The formula is for one line: `uncertainty_budget()` follows a value's uncertainty back through every line to its causes.
- **Something uncertain on the line itself has a term of its own:** a number typed in the line, or the source of a property looked up on it, as in $u_{\mu,\thinspace\text{viscosity of water}}$.
- **Two inputs that share a cause have their covariance,** $2\thinspace\frac{\partial f}{\partial a}\frac{\partial f}{\partial b}\thinspace u(a, b)$. Two enthalpies from one equation of state are off the same way, so their difference is better known than the two uncertainties added in quadrature say:

```python
%%kilojoule
water = kj.realfluid.Properties("Water")   #[hide]
p_sat = Quantity(200, "kPa")
h_vapor = water.h(p=p_sat, x=1)   #[show=sr]
h_liquid = water.h(p=p_sat, x=0)   #[show=sr]
h_evap = h_vapor - h_liquid   #[show=sruU]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   p_{\mathrm{sat}} &=  200\ \mathrm{kPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{\mathrm{vapor}} &=  \underset{ \mathrm{water} }{ h }\left( p = p_{\mathrm{sat}}, x = 1 \right)  = 2.70{\color{gray}{62}}\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{\mathrm{liquid}} &=  \underset{ \mathrm{water} }{ h }\left( p = p_{\mathrm{sat}}, x = 0 \right)  = 5.0{\color{gray}{47}}\times 10^{5}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{\mathrm{evap}} &=   h_{\mathrm{vapor}} - h_{\mathrm{liquid}}   = \left(2.20{\color{gray}{15}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0044}}}\right)\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}} \\
>   u_{h_{\mathrm{evap}}} &= \Big[ \left( \frac{\partial h_{\mathrm{evap}}}{\partial h_{\mathrm{vapor}}}\thinspace u_{h_{\mathrm{vapor}}} \right)^{2} + \left( \frac{\partial h_{\mathrm{evap}}}{\partial h_{\mathrm{liquid}}}\thinspace u_{h_{\mathrm{liquid}}} \right)^{2} + 2\thinspace\frac{\partial h_{\mathrm{evap}}}{\partial h_{\mathrm{vapor}}}\thinspace\frac{\partial h_{\mathrm{evap}}}{\partial h_{\mathrm{liquid}}}\thinspace u\left( h_{\mathrm{vapor}},\thinspace h_{\mathrm{liquid}} \right) \Big]^{1/2} \\
>     &= \Big[ \left( u_{h_{\mathrm{vapor}}} \right)^{2} + \left( -u_{h_{\mathrm{liquid}}} \right)^{2} - 2 \cdot u\left( h_{\mathrm{vapor}},\thinspace h_{\mathrm{liquid}} \right) \Big]^{1/2} \\
>     &= \Big[ \left( 5400\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}} \right)^{2} + \left( -1 \cdot 1000\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}} \right)^{2} \\
>     &\qquad + 2 \cdot 1 \cdot \left( -1 \right) \cdot 5.5\times 10^{6}\ \frac{\mathrm{J}^{2}}{\mathrm{kg}_{\mathrm{w}}^{2}} \Big]^{1/2} \\
>     &= 4400\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
<!-- kj:end -->

- **The derivatives are written out where the line can be read with a symbol for each name:** arithmetic and the functions kiloJoule knows. A property lookup, or a formula from the library, leaves that form out and keeps the other three.
- **Each number is found the way every calculation's uncertainty is** ([How it's carried](#how-its-carried)), so the terms add up to the uncertainty the result already has.
- **Up to three terms are under a root sign.** More are in brackets raised to the one-half, over as many lines as they need.
- **An exact result, an array, and a value typed in** have nothing written out. Neither does a value the solver finds, an `==` line, nor a result whose uncertainty is found by [Monte Carlo](#monte-carlo), which has no formula to write.

`%%kilojoule --show SNruU` writes it out for every line of a cell, and `kj.setup(..., display={"show": "SNruU"})` for a notebook. With no `u` after the `r`, as in `#[show=snrU]`, the calculation follows a result shown without its ±.

### Where the estimate is poor

An uncertainty is calculated as if the result changed evenly with each input, as a straight line does. That's a good estimate for most calculations. It's a poor one where the result curves a lot over its inputs' uncertainties, or jumps, and a cell that shows such a ± says so. Here the flow may be laminar or turbulent, and a turbulent flow's friction factor is well above a laminar one's:

<!-- kj:warns -->
```python
%%kilojoule --uncertainty result
Re_pipe = Quantity(2300, "", uncertainty=200)
f_pipe = kj.formulas.moody_friction_factor(Re_D=Re_pipe, epsilon=Quantity(0, "mm"), D=Quantity(50, "mm"))
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> Cell In[18], line 3: UncertaintyWarning: The uncertainty of f_pipe, ± 0.0078, is a poor estimate. It takes f_pipe to change evenly over the uncertainties of what it's calculated from, and there it curves or jumps: with those values raised and lowered by their uncertainties, it averages about 0.038, not 0.028. Monte Carlo doesn't take that: kj.setup(..., uncertainty={"monte_carlo": True}).
>   f_pipe = kj.formulas.moody_friction_factor(Re_D=Re_pipe, epsilon=Quantity(0, "mm"), D=Quantity(50, "mm"))
> ```
>
> $$
> \begin{aligned}
>   Re_{\mathrm{pipe}} &=  \left(2{\color{gray}{.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.2}}}\right)\times 10^{3} 
> \end{aligned}
> $$
>
> Moody friction factor (Moody, 1944; Colebrook, 1939), for $\mathrm{Re}_ D \le \mathrm{Re}_ {cr}$:
>
> $$
> \begin{aligned}
>   f_{\mathrm{pipe}} &=  \frac{ 64 }{ Re_{\mathrm{pipe}} } \\
>     &= \frac{ 64 }{ 2{\color{gray}{.3}}\times 10^{3} } \\
>     &= 0.02{\color{gray}{78}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0078}}}
> \end{aligned}
> $$
>
> where $f_{\mathrm{pipe}}$ is the Darcy friction factor, $Re_{\mathrm{pipe}}$ is the Reynolds number, and $\mathrm{Re}_ {cr} = 2300$ (its default). Laminar, $f = 64/\mathrm{Re}_ D$, up to the critical Reynolds number $\mathrm{Re}_ {cr}$ (2300 unless given); Colebrook above, implicit in $f$ (kiloJoule solves it numerically). Haaland is an explicit approximation within about 2 %.
<!-- kj:end -->

The warning compares the result with the average of what it would be with its inputs raised and lowered by their uncertainties. For a straight line the two are the same. It's given when they differ by a third of the ± or more: the range the result really covers is then off to one side of the ± by about that much. The usual reasons are:

- **a jump:** a correlation that changes form at a transition, or a property at a phase boundary;
- **the top or bottom of a curve:** a small change either way moves the result the same way, and the ± is close to zero;
- **an input that's very uncertain:** `0.1` typed with one digit is 0.1 ± 0.1, and its reciprocal could be anything from 5 up. Type the digits you know, as in `0.100`, or give the input's uncertainty.

[Monte Carlo](#monte-carlo) finds the range of such a result. To see what a jump does, you can also calculate the result at each end of the input's range, as in `Re = 2100` and `Re = 2500`, and report both.

A ± is checked where it's shown: with a line's result, in a table, in the solver's report, by `print`, or by your own code that reads `.uncertainty`. With the ± hidden, as it is unless you ask for it, nothing is said. You're told once: results calculated from one you were told of say nothing more.

| Where | How to turn it off |
| --- | --- |
| a notebook | `kj.setup(..., uncertainty={"check": "off"})` |
| a cell | `%%kilojoule --check-uncertainty off` |
| a line | `#[check_uncertainty=off]` |

`warn` in place of `off` turns it back on for a cell or a line.

> [!note] What it can miss
>
> A jump just beyond the input's uncertainty; two independent inputs that are each very uncertain and are multiplied together; an input that can only change one way, such as a temperature at the end of a property's range; and what's calculated from the solution of a differential equation, or from a function's derivative or integral. [How uncertainty is calculated](uncertainty-theory.md#where-its-a-poor-estimate) has the method.

### Monte Carlo

Monte Carlo finds an uncertainty without taking the result to change evenly. Each uncertain value is drawn at random from its uncertainty 10,000 times, and the calculation is done with every draw. The middle 95 % of the results is the result's interval. Turn it on for a notebook, before anything is calculated:

<!-- kj:skip -->
```python
kj.setup("heat transfer", uncertainty={"monte_carlo": True})
```

Here it is for one cell, with the pipe from above:

```python
%%kilojoule --uncertainty result,monte-carlo
Re_mc = Quantity(2300, "", uncertainty=200)
f_mc = kj.formulas.moody_friction_factor(Re_D=Re_mc, epsilon=Quantity(0, "mm"), D=Quantity(50, "mm"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   Re_{\mathrm{mc}} &=  \left(2{\color{gray}{.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.2}}}\right)\times 10^{3} 
> \end{aligned}
> $$
>
> Moody friction factor (Moody, 1944; Colebrook, 1939), for $\mathrm{Re}_ D \le \mathrm{Re}_ {cr}$:
>
> $$
> \begin{aligned}
>   f_{\mathrm{mc}} &=  \frac{ 64 }{ Re_{\mathrm{mc}} } \\
>     &= \frac{ 64 }{ 2{\color{gray}{.3}}\times 10^{3} } \\
>     &= 0.02{\color{gray}{78}}\ {\color{gray}{{\scriptstyle (0.0279\ \mathrm{to}\ 0.0472)}}}
> \end{aligned}
> $$
>
> where $f_{\mathrm{mc}}$ is the Darcy friction factor, $Re_{\mathrm{mc}}$ is the Reynolds number, and $\mathrm{Re}_ {cr} = 2300$ (its default). Laminar, $f = 64/\mathrm{Re}_ D$, up to the critical Reynolds number $\mathrm{Re}_ {cr}$ (2300 unless given); Colebrook above, implicit in $f$ (kiloJoule solves it numerically). Haaland is an explicit approximation within about 2 %.
<!-- kj:end -->

An interval that isn't even about its value is written by its two ends in place of a ±. This one leaves its value out: at 2300 the friction factor is the lowest it can be, since a lower Reynolds number raises the laminar one, and past 2300 the flow is turbulent. The factor is somewhere from 0.028 to 0.047, and 0.0278 alone would mislead.

A result that curves has more room on one side:

```python
%%kilojoule --uncertainty result,monte-carlo
h_mc = Quantity(25, "W/m^2/K", uncertainty=8)
A_mc = Quantity(0.50, "m^2")
R_mc = 1/(h_mc*A_mc)
q_mc = Quantity(40, "K")/R_mc
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   h_{\mathrm{mc}} &=  \left(2{\color{gray}{5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{\mathrm{mc}} &=  \left(0.50{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   R_{\mathrm{mc}} &=  \frac{ 1 }{  h_{\mathrm{mc}}  \cdot  A_{\mathrm{mc}}  } \\
>     &= \frac{ 1 }{  2{\color{gray}{5}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  0.50\ \mathrm{m}^{2}  } \\
>     &= 0.0{\color{gray}{80}}\ {\color{gray}{{\scriptstyle (0.061\ \mathrm{to}\ 0.118)}}}\ \frac{\mathrm{K}}{\mathrm{W}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{mc}} &=  \frac{ 40\ \mathrm{K} }{ R_{\mathrm{mc}} } \\
>     &= \frac{ 40\ \mathrm{K} }{ 0.0{\color{gray}{80}}\ \frac{\mathrm{K}}{\mathrm{W}} } \\
>     &= \left({\color{gray}{5.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.6}}}\right)\times 10^{2}\ \mathrm{W}
> \end{aligned}
> $$
<!-- kj:end -->

`q_mc` has a ±, since it's proportional to `h_mc` and the draws go with the values: every trial of `R_mc` has the same draw of `h_mc`. The numbers behind a result can be read:

```python
low, high = R_mc.interval
print(f"{low:.3f~P} to {high:.3f~P}")
print(R_mc.uncertainty)
print(R_mc.trials.magnitude[:4])
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.061 K/W to 0.118 K/W
> 0.028528 K/W
> [0.05906714 0.04914126 0.0664698  0.09003831]
> ```
<!-- kj:end -->

| | |
| --- | --- |
| `x.interval` | the two ends of its interval, whichever way it was found |
| `x.trials` | its value in every trial |
| `x.uncertainty` | half the width of the interval, for a Monte Carlo value |

**When an interval is written by its ends.** When the middle of the interval is a tenth of its half-width or more from the value. A ± would then be wrong in its second digit at both ends. On a [plot](#on-a-plot), error bars and bands reach the same ends.

**An uncertainty that isn't even.** A value that can be farther off one way than the other is given by its two sides, the lower one with a minus sign:

```python
%%kilojoule --uncertainty result,monte-carlo
t_gap = Quantity(0.20, "mm", uncertainty=(+0.05, -0.02))
k_gap = Quantity(0.026, "W/m/K", exact=True)
R_gap = (t_gap/k_gap).to("m^2*K/W")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   t_{\mathrm{gap}} &=  0.2{\color{gray}{0}}\ {\color{gray}{{\scriptstyle (0.18\ \mathrm{to}\ 0.25)}}}\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   k_{\mathrm{gap}} &=  0.026\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   R_{\mathrm{gap}} &=  \frac{ t_{\mathrm{gap}} }{ k_{\mathrm{gap}} } \\
>     &= \frac{ 0.2{\color{gray}{0}}\ \mathrm{mm} }{ 0.026\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)} } \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= 0.00{\color{gray}{77}}\ {\color{gray}{{\scriptstyle (0.0069\ \mathrm{to}\ 0.0096)}}}\ \frac{\mathrm{K} \cdot \mathrm{m}^{2}}{\mathrm{W}}
> \end{aligned}
> $$
<!-- kj:end -->

The gap is as likely to be wider than 0.20 mm as narrower, and 95 % of the time it's between the two sides, 0.18 mm and 0.25 mm, with as much chance beyond one as beyond the other. Either side can be the longer one. Each is a number in the value's units, text (`("+2 %", "-1 %")`, `("+0.05 mm", "-20 um")`) or a quantity, in either order, and `x.plus_minus((+0.05, -0.02))` takes the two as well. For an array, the two sides go with each element.

Two numbers don't say how the chance is spread between them, so kiloJoule takes a shape for it: a lognormal distribution measured from a lowest value, 0.167 mm for this gap ([how it's calculated](uncertainty-theory.md#12-monte-carlo)). Uneven sides aren't to be added by hand, the upper ones as a root of the sum of their squares and the lower ones the same way. That keeps a sum as lopsided as each of its terms, and a sum of many terms is nearly even, about a value that has moved toward the longer side.

First order can't follow an uneven uncertainty. Without Monte Carlo the value is taken as ± half of the two sides together, and a warning says so:

<!-- kj:warns -->
```python
%%kilojoule --uncertainty result
t_first = Quantity(0.20, "mm", uncertainty=(+0.05, -0.02))
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> Cell In[23], line 2: UncertaintyWarning: An uncertainty that isn't even, +0.05 and -0.02 mm, is followed by Monte Carlo only. Here it's taken as ± 0.035 mm, half of the two together. To follow it: kj.setup(..., uncertainty={"monte_carlo": True}).
>   t_first = Quantity(0.20, "mm", uncertainty=(+0.05, -0.02))
> ```
>
> $$
> \begin{aligned}
>   t_{\mathrm{first}} &=  \left(0.2{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.035}}}\right)\ \mathrm{mm} 
> \end{aligned}
> $$
<!-- kj:end -->

**Where to turn it on.** Each of these wins over the ones above it:

| Where | How |
| --- | --- |
| a course | `monte_carlo = true` in the `[uncertainty]` section |
| a notebook | `kj.setup(..., uncertainty={"monte_carlo": True})` |
| a cell | `%%kilojoule --uncertainty monte-carlo`, or `first-order` for one without it |
| a line | `#[uncertainty=monte-carlo]`, or `#[uncertainty=first-order]` |

> [!tip] Turn it on for the whole notebook
>
> A cell or a line starts from the values it uses. One calculated earlier without Monte Carlo has only its ±, so its draws are even about it, and a curve on that earlier line is lost.

**What a ± means here.** Monte Carlo takes the ± of every input as the interval that holds 95 % of a normal distribution, and gives a result's the same way. Give one that's a standard uncertainty as `standard_uncertainty=`.

**How steady it is.** The same notebook gives the same digits each time it's run. With 10,000 trials, an interval's ends are within a few percent of its half-width of where many more trials would put them. `uncertainty.trials` sets how many: 100,000 is steadier by about a factor of three, and takes up to ten times as long. [How uncertainty is calculated](uncertainty-theory.md#12-monte-carlo) has the method.

> [!note] What it leaves to first order
>
> - **A differential equation's solution, and what's calculated from it.** The equation isn't solved again in each trial.
> - **A [function's](#functions-derivatives-and-integrals) value at a point, its derivative and its integral,** and what's calculated from those.
> - **The results of a [heat exchanger tool](exchangers.md#uncertainty), of [conduction on a grid](conduction.md#uncertainty), and [the view factor between two polygons](radiation.md#uncertainty),** which would take working them out again in each trial.
> - **The budget's rows.** `x.uncertainty_budget()` lists what each cause does to first order, so its rows don't add up to a Monte Carlo interval.
>
> A warning says where it's one of the first three. A trial can also have no value, such as the square root of a negative draw. Those are left out, and a warning says how many there were.

## Properties

A value from a property object has the uncertainty its source reports: the paper behind the equation of state, the correlation or the table. Where the source states none, kiloJoule uses an estimate of its own and says so.

```python
kj.params.update(display={"show": "SNru", "uncertainty_form": "relative"})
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
>   \rho_{1} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 300\ \mathrm{{}^{\circ}C}, p = 1000\ \mathrm{kPa} \right) = 3.87{\color{gray}{62}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}\ {\color{gray}{{\scriptstyle \pm\thinspace 0.050\thinspace\verb!%!}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu_{1} &=  \underset{ \mathrm{water} }{ \mu }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ \mu }\left( T = 300\ \mathrm{{}^{\circ}C}, p = 1000\ \mathrm{kPa} \right) = 2.0{\color{gray}{21}}\times 10^{-5}\ \mathrm{Pa} \cdot \mathrm{s}\ {\color{gray}{{\scriptstyle \pm\thinspace 2.0\thinspace\verb!%!}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   k_{\mathrm{Cu}} &=  \underset{ \mathrm{solid.Properties("copper")} }{ k }\left( T = 300\ \mathrm{K} \right)  = 3{\color{gray}{98}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}\ {\color{gray}{{\scriptstyle \pm\thinspace 3.0\thinspace\verb!%!}}} 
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

> [!note] Saturated states
>
> - A quality typed as `0.0` or `1.0` is exact: it names saturated liquid or saturated vapor, and isn't a measurement. A relative humidity of `0.0` or `1.0` is exact the same way: dry air, or saturated air. Any other is uncertain as it's typed, and so is one given an `uncertainty=`.
> - Near saturation a temperature and a pressure depend on each other, so the two don't fix the state. If a lookup's temperature and pressure are within their uncertainty of saturation, kiloJoule warns that the state could be liquid or vapor, and gives the uncertainty of the phase that the two values are in. For a saturated state, give one of them and the quality.
> - Where liquid and vapor are both present, a temperature and a pressure fix each other along the vapor-pressure curve. Whichever of the two a lookup is given, the other has the uncertainty that comes through it: the given value's own, and that of the fluid's vapor-pressure equation. This holds whether the second input is the quality, an enthalpy, an entropy or a specific volume.

[Uncertainty data](uncertainty-data.md) lists every figure: for each source, where it was read (the source itself, its abstract, or another publication quoting it), and each figure with the property, phase and range it's stated for, then kiloJoule's own estimates. The figures were collected in one pass and spot-checked, so check one against its source before a result depends on it. They're in the package, in `kilojoule/_uncertainty/data/reported.json`.

Not covered: the critical region, where sources say only that uncertainties are much larger; `kj.Mixture` and the humid-air and ideal-gas models' own error (an ideal gas isn't uncertain in how ideal it is); and the molar masses and the constants, which are exact here. How accurate a correlation of the formula library is has a [section of its own](#correlations).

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
>   \overline{h} &=  \left(25.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{s} &=  \left(2.00{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \mathrm{m}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\infty} &=  \left(20.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=  \left(1500{\color{gray}{.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.6}}}\right)\ \mathrm{W} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q &=   \overline{h}  \cdot  A_{s}   \cdot  \left(  T_{\mathrm{surface}} - T_{\infty}  \right) 
> \end{aligned}
> $$
>
> **Solved** line 6 for $T_{\mathrm{surface}}$, symbolically:
>
> $$
> \begin{aligned}
>   T_{\mathrm{surface}} &= \frac{q}{\overline{h} \cdot A_{s}} + T_{\infty} \\
>     &= \frac{1500\ \mathrm{W}}{25.0\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)} \cdot 2.00\ \mathrm{m}^{2}} + 20.0\ \mathrm{{}^{\circ}C} \\
>     &= \left(50{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.12}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
<!-- kj:end -->

A [formula](formulas.md) carries it whichever symbol it's asked for, a root found numerically included. A design the [optimizer](optimizer.md) picks is exact: it's a choice, not a measurement. What's calculated at that design, the objective included, has the uncertainty of the values it's calculated from.

## Correlations

A correlation is a fit to measurements, and the measurements scatter about it. A Nusselt number from one is uncertain by 10 to 40 % however well the Reynolds number is known, and that's often most of a result's uncertainty. So a formula of the library that's a correlation adds the scatter its source states. A law, a definition or an exact solution adds nothing: its result has the uncertainty of the values put in it.

The correlations' part is shown by itself, as a second ± labelled *corr*, after the part that comes from everything else:

```python
%%kilojoule --uncertainty result
Re_D = Quantity(5.00e4, "")
Pr = Quantity(0.705, "")
Nubar_D = kj.formulas.dittus_boelter(Re_D=Re_D, Pr=Pr, process="heating")
hbar = Nubar_D*Quantity(0.0263, "W/m/K")/Quantity(0.0200, "m")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   Re_{D} &=  \left(5.00{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\times 10^{4} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Pr &=  0.705{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0006}}} 
> \end{aligned}
> $$
>
> Dittus–Boelter (Dittus and Boelter, 1930; Winterton, 1998):<sup>†</sup>
>
> $$
> \begin{aligned}
>   \overline{Nu}_{D} &=    0.023  \cdot  {Re_{D}}^{\frac{ 4 }{ 5 }}   \cdot  {Pr}^{0.4} \\
>     &=   0.023  \cdot  {\left(5.00\times 10^{4} \right)}^{\frac{ 4 }{ 5 }}   \cdot  {0.705}^{0.4} \\
>     &= 1{\color{#CC5F14}{14}}{\color{gray}{.86}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.11}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 29_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $\overline{Nu}_ {D}$ is the Nusselt number, $Re_{D}$ is the Reynolds number, $Pr$ is the Prandtl number, and $n = 0.4$ for process = heating. Properties at the mean temperature $T_{m}$.
>
> $$
> \begin{aligned}
>   \overline{h} &=  \frac{  \overline{Nu}_{D}  \cdot  0.0263\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 0.0200\ \mathrm{m} } \\
>     &= \frac{  1{\color{#CC5F14}{14}}{\color{gray}{.86}}  \cdot  0.0263\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 0.0200\ \mathrm{m} } \\
>     &= \left(1{\color{#CC5F14}{51}}{\color{gray}{.04}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.56}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 38_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Dittus–Boelter: ±25 % (Lienhard V and Lienhard IV, 2024, p. 369).</small>
<!-- kj:end -->

The first ± says what better measurements could improve. The second says what the correlation costs, and only a better correlation, or a measurement in its place, improves that. The [colors](#coloring-the-digits) show which digits each one reaches: gray for the first, orange for those only the second does.

**The value is rounded by the first ± alone,** whether or not the ± is shown. The correlation's part is often a hundred times larger, and rounding by it would drop the digits that say how the result follows from its inputs. So a value has the same digits as with `"off"`, and with exact inputs it has five figures. The second ± has two digits of its own.

**The two stay apart through a calculation.** Every later result has both, each carried by itself, and a result with no correlation behind it has one. Several correlations in one result, such as a friction factor and two Nusselt numbers, share the second ±, as the root of the sum of their squares, and the budget below has a row for each. With `U` in a line's show letters, each part has a formula of its own, $u_{h}$ and $u_{h,\thinspace\mathrm{corr}}$.

| | |
| --- | --- |
| `x.input_uncertainty` | the first ± |
| `x.correlation_uncertainty` | the second |
| `x.uncertainty` | the whole: the root of the sum of their squares |

The budget names the correlation and what its source states:

```python
hbar.uncertainty_budget()
```

<!-- kj:output -->
> [!example] Output
>
> | Cause | Uncertainty | Share | From |
> |:--|--:|--:|:--|
> | Dittus–Boelter | 38 W/K/m² | 100.0% | within 25 % (Lienhard V and Lienhard IV (2024)) |
> | a typed value | 0.43 W/K/m² | 0.0% | the last digit typed |
> | a typed value | 0.32 W/K/m² | 0.0% | the last digit typed |
> | Re_D | 0.14 W/K/m² | 0.0% | the last digit typed |
> | Pr | 0.048 W/K/m² | 0.0% | the last digit typed |
<!-- kj:end -->

Two values from one correlation are off by the same fraction in the same direction, so a ratio of them loses that part, and has no second ±: an increase of a coefficient by a factor of 2.3 is known better than either coefficient. That's right for two flows alike. For two at opposite ends of the correlation's range, whose errors may differ, the ratio is less certain than its ± says.

### How accurate each one is

A formula shown on its own, `kj.formulas.dittus_boelter`, says what's known of its accuracy, and a calculation that uses it has the figure and its source as a footnote. [Uncertainty data](uncertainty-data.md#correlations) lists every correlation in the library. Sources state a figure in different ways ("90 % of the data within 20 %", a mean deviation, a standard deviation), and kiloJoule brings each to the interval that would hold about 95 % of the data.

For about half of the correlations no published figure was found. Those add nothing, and say so: the footnote reads *No published uncertainty was found for* the correlation, and [`kj.Sources()`](sources.md) lists the ones a notebook used. A result calculated with one is less certain than its ± says.

To give a figure of your own, multiply by an uncertain 1:

```python
scatter = Quantity(1, "", uncertainty="20 %")
Nubar_mine = scatter*kj.formulas.hilpert(Re_D=2.0e4, Pr=0.700)
print(Nubar_mine.relative_uncertainty)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.2
> ```
<!-- kj:end -->

In a formula file of your own, the [`uncertainty` field](formulas.md#a-correlations-uncertainty) states it.

### Showing them together, or leaving them out

`uncertainty.correlations` has three choices:

| Choice | What it does |
| --- | --- |
| `"separate"` (default) | calculated, and shown as a ± of its own; the value is rounded by the other one |
| `"combined"` | calculated, and shown in one ± with everything else; the value is rounded by the whole |
| `"off"` | not calculated: a correlation is taken as exact, and results have the digits their inputs support |

Like the digit style, it's chosen for a course, a notebook, a cell or a line, and the nearest one decides:

| Where | How |
| --- | --- |
| a course | `correlations = "off"` in the `[uncertainty]` section of the course's profile |
| a notebook | `kj.setup(..., uncertainty={"correlations": "off"})` |
| a cell | `%%kilojoule --correlations off` |
| a line | `#[correlations=off]` |

```python
%%kilojoule --uncertainty result --correlations combined
hbar = Nubar_D*Quantity(0.0263, "W/m/K")/Quantity(0.0200, "m")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \overline{h} &=  \frac{  \overline{Nu}_{D}  \cdot  0.0263\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 0.0200\ \mathrm{m} } \\
>     &= \frac{  1{\color{gray}{15}}  \cdot  0.0263\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 0.0200\ \mathrm{m} } \\
>     &= \left(1{\color{gray}{51}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 38}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
<!-- kj:end -->

`"off"` is about what a line calculates: a Nusselt number found with it on keeps its correlation's part, and brings it to a later line that has it off. `"separate"` and `"combined"` are only how a value is written, so either can be chosen for any line.

## Functions, derivatives and integrals

A value that's a function of a [variable](solver.md#differential-equations) keeps, for each uncertain number in it, how it changes with that number. So its value at a point, its derivative and its integral have their uncertainty too. The point's own uncertainty, and a limit's, are counted with it:

```python
%%kilojoule
x = kj.Variable("m")
T_b = Quantity(100.0, "degC")
m_fin = Quantity(2.50, "1/m")
L = Quantity(0.200, "m")
T = T_inf + (T_b - T_inf)*exp(-m_fin*x)
T_L = kj.at(T, x=L)
slope = kj.at(kj.d(T)/kj.d(x), x=L)
area = kj.Integral(T - T_inf, (x, 0*L, L))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   x &=  \text{variable}\ \left[ \mathrm{m} \right] 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{b} &=  \left(100.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   m_{\mathrm{fin}} &=  \left(2.50{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{1}{\mathrm{m}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   L &=  \left(0.200{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0006}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T &=  T_{\infty} +  \left(  T_{b} - T_{\infty}  \right)  \cdot  \mathrm{ exp }\left(  -m_{\mathrm{fin}}  \cdot  x  \right) \\
>     &= 20.0\ \mathrm{{}^{\circ}C} +  \left(  100.0\ \mathrm{{}^{\circ}C} - 20.0\ \mathrm{{}^{\circ}C}  \right)  \cdot  \mathrm{ exp }\left(  -\left( 2.50\ \frac{1}{\mathrm{m}} \right)  \cdot  x  \right) \\
>     &= \left( 20.0 + 80.0 e^{- 2.5 x} \right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{L} &=  \left. T \right|_{ x = L }  = \left. \left( 20.0 + 80.0 e^{- 2.5 x} \right)\ \mathrm{{}^{\circ}C} \right|_{ x = 0.200\ \mathrm{m} } = \left(68.5{\color{gray}{22}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.097}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{slope} &=  \left. \frac{ \mathrm{d} T }{ \mathrm{d} x } \right|_{ x = L } \\
>     &= \left. \frac{ \mathrm{d} T }{ \mathrm{d} x } \right|_{ x = 0.200\ \mathrm{m} } \\
>     &= \left(-121{\color{gray}{.31}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.25}}}\right)\ \frac{\mathrm{K}}{\mathrm{m}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{area} &=  \int_{  0  \cdot  L  }^{ L } \left(  T - T_{\infty}  \right) \thinspace\mathrm{d} x \\
>     &= \int_{  0  \cdot  0.200\ \mathrm{m}  }^{ 0.200\ \mathrm{m} } \left(  \left( 20.0 + 80.0 e^{- 2.5 x} \right)\ \mathrm{{}^{\circ}C} - 20.0\ \mathrm{{}^{\circ}C}  \right) \thinspace\mathrm{d} x \\
>     &= \left(12.5{\color{gray}{91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.031}}}\right)\ \mathrm{\Delta {}^{\circ}C} \cdot \mathrm{m}
> \end{aligned}
> $$
<!-- kj:end -->

These follow the same rules as arithmetic does: a derivative changes by the derivative of the change, and an integral by its integral. A gradient, a divergence and the other [operators on fields](matrices.md#vector-calculus) are derivatives, and carry it the same way. A function a [formula](formulas.md) gives (`function_of`) has the uncertainty of the values it was given.

## Differential equations

A function the solver finds from a [differential equation](solver.md#differential-equations) has the uncertainty of the values in its equations and conditions:

```python
%%kilojoule --solve
M = Quantity(2.0, "kg")
c_p = Quantity(0.90, "kJ/kg/K")
UA = Quantity(10.0, "W/K")
T_i = Quantity(90.0, "degC")
t = kj.Variable("min")
T_block = Unknown("degC", of=t)
M*c_p*kj.d(T_block)/kj.d(t) == -UA*(T_block - T_inf)
T_block(Quantity(0, "min")) == T_i
T_10 = T_block(Quantity(10, "min"))
rate = kj.at(kj.d(T_block)/kj.d(t), t=Quantity(10, "min"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   M &=  \left(2.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{kg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{p} &=  \left(0.90{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{UA} &=  \left(10.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \frac{\mathrm{W}}{\mathrm{K}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{i} &=  \left(90.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t &=  \text{variable}\ \left[ \mathrm{min} \right] 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{block}} &=  f\left( t \right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>     M  \cdot  c_{p}   \cdot  \frac{ \mathrm{d} T_{\mathrm{block}} }{ \mathrm{d} t }  &=  -\mathrm{UA}  \cdot  \left(  T_{\mathrm{block}} - T_{\infty}  \right) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{block}}\left( 0\ \mathrm{min} \right) &= T_{i}
> \end{aligned}
> $$
>
> **Solved** lines 8 and 9 for $T_{\mathrm{block}}$, symbolically:
>
> $$
> \begin{gathered}
>   \begin{aligned}
>     \int \frac{ \mathrm{d} T_{\mathrm{block}} }{ T_{\mathrm{block}} - T_{\infty} } &= - \int \frac{\mathrm{UA}}{M \cdot c_{p}} \thinspace\mathrm{d} t \qquad \text{(separating the variables)} \\
>     &= - \frac{\mathrm{UA}}{M \cdot c_{p}} \int \thinspace\mathrm{d} t \qquad \text{(moving the constants out of the integral)}
>   \end{aligned} \\
>   \ln{\left(T_{\mathrm{block}} - T_{\infty} \right)} = - \frac{\mathrm{UA} \cdot t}{M \cdot c_{p}} + C \qquad \text{(integrating)} \\
>   T_{\mathrm{block}}\left( t \right) = C_{1} \cdot e^{- \frac{\mathrm{UA} \cdot t}{M \cdot c_{p}}} + T_{\infty} \qquad \text{(general solution)} \\
>   T_{\mathrm{block}}\left( 0\ \mathrm{min} \right) = T_{i} \qquad \text{(initial condition: known temperature, line 9)} \\
>   C_{1} + T_{\infty} = T_{i} \qquad \text{(from the general solution)} \\
>   C_{1} = T_{i} - T_{\infty} \qquad \text{(solving for the constant)} \\
>   \begin{aligned}
>     T_{\mathrm{block}}\left( t \right) &= \left(T_{i} - T_{\infty}\right) \cdot e^{- \frac{\mathrm{UA} \cdot t}{M \cdot c_{p}}} + T_{\infty} \qquad \text{(putting the constant in)} \\
>     &= \left( 20.0 + 70.0 e^{- 0.33333 t} \right)\ \mathrm{{}^{\circ}C}\quad \left( t\ \text{in}\ \mathrm{min} \right)
>   \end{aligned}
> \end{gathered}
> $$
>
> **Checked** line 9 by putting the solution back in. Each side is worked out by itself, and $\checkmark$ means they agree:
>
> $$
> \begin{aligned}
>   T_{\mathrm{block}}\left( 0\ \mathrm{min} \right) &= T_{i} \\
>   T_{\mathrm{block}}\left( 0\ \mathrm{min} \right) &= 90.0\ \mathrm{{}^{\circ}C} \\
>   \left(90.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C} &= \left(90.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{{}^{\circ}C} \quad \checkmark
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{10} &=  T_{\mathrm{block}}\left( 10\ \mathrm{min} \right)  = \left(22{\color{gray}{.50}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.25}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{rate} &=  \left. \frac{ \mathrm{d} T_{\mathrm{block}} }{ \mathrm{d} t } \right|_{ t = 10\ \mathrm{min} }  = \left(-0.8{\color{gray}{32}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.057}}}\right)\ \frac{\mathrm{K}}{\mathrm{min}} 
> \end{aligned}
> $$
<!-- kj:end -->

This is by sequential perturbation: the equations are solved again, numerically, with each uncertain value raised and then lowered, and half the difference of the two solutions is that value's part. It's the same whether the solution itself is in closed form or numeric. Where the solution can't change with a value, as at a boundary whose temperature is given exactly, the two differ by rounding only, and that isn't counted. An unknown found along with the function (a time constant, a heat rate) gets its uncertainty the same way. A cell that solves a differential equation takes a little longer for it: about a tenth of a second for each uncertain value.

An unknown [fitted to measurements](solver.md#fitting-unknowns-to-measurements) has, besides, the uncertainty that the scatter of the measurements about the solution leaves it. Unknowns fitted together share it, and so does the solved function, so a value read from the solution has what the fit gives it. The digits the measurements are typed with aren't counted again.

If the equations can't be solved again for one of the values, the solution and its values at a point are shown with no ±, since one with a part missing would be too small. A warning at the equation's line names the value. The usual reason is a symbolic solution that ran out of time, as on a busy computer: run the cell again, or give the solver longer with [`solver.time_limit`](solver.md#how-it-solves).

## Matrices and vectors

`kj.matrix` and `kj.vector` keep the uncertainty of each element, and what the elements share: a spring's stiffness that's in four places of a stiffness matrix is one uncertain number, not four. `@`, `kj.inv`, `kj.det`, `kj.dot`, `kj.cross`, `kj.norm`, [index notation](matrices.md#index-notation) and a matrix equation the solver solves all carry it:

```python
%%kilojoule --solve
k_1 = Quantity(2.0, "kN/mm")
k_2 = Quantity(1.0, "kN/mm")
F_2 = Quantity(3.0, "kN")
K = kj.matrix([[k_1 + k_2, -k_2], [-k_2, k_2]])
F = kj.vector([Quantity(0, "kN"), F_2])
K @ d == F
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   k_{1} &=  \left(2.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \frac{\mathrm{kN}}{\mathrm{mm}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   k_{2} &=  \left(1.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \frac{\mathrm{kN}}{\mathrm{mm}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   F_{2} &=  \left(3.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{kN} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{K} &=  \begin{pmatrix}k_{1} + k_{2} & -k_{2} \\
> -k_{2} & k_{2}\end{pmatrix} \\
>     &= \begin{pmatrix}3.0{\color{gray}{00}} & -1.0{\color{gray}{00}}\\ 
> -1.0{\color{gray}{00}} & 1.0{\color{gray}{00}}\end{pmatrix}\ \frac{\mathrm{kN}}{\mathrm{mm}} \\
>     &= \begin{pmatrix}3.0{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.080}}} & -1.0{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.057}}}\\ 
> -1.0{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.057}}} & 1.0{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.057}}}\end{pmatrix}\ \frac{\mathrm{kN}}{\mathrm{mm}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{F} &=  \begin{pmatrix}0\ \mathrm{kN} \\
> F_{2}\end{pmatrix}  = \begin{pmatrix}0.0\\ 
> 3.0\end{pmatrix}\ \mathrm{kN} = \begin{pmatrix}0.0\\ 
> 3.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\end{pmatrix}\ \mathrm{kN}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>    \boldsymbol{K} \thinspace\boldsymbol{d}  &= \boldsymbol{F}
> \end{aligned}
> $$
>
> **Solved** line 7 for $\boldsymbol{d}$, as a linear system:
>
> $$
> \begin{aligned}
>   \boldsymbol{d} &= \begin{pmatrix}1.5{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.051}}}\\ 
> 4{\color{gray}{.50}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.19}}}\end{pmatrix}\ \mathrm{mm}
> \end{aligned}
> $$
>
> **Checked** line 7 by putting the solution back in. Each side is worked out by itself, and $\checkmark$ means they agree:
>
> $$
> \begin{aligned}
>    \boldsymbol{K} \thinspace\boldsymbol{d}  &= \boldsymbol{F} \\
>    \begin{pmatrix}3.0{\color{gray}{00}} & -1.0{\color{gray}{00}}\\ 
> -1.0{\color{gray}{00}} & 1.0{\color{gray}{00}}\end{pmatrix}\ \frac{\mathrm{kN}}{\mathrm{mm}} \thinspace\begin{pmatrix}1.5{\color{gray}{00}}\\ 
> 4{\color{gray}{.50}}\end{pmatrix}\ \mathrm{mm}  &= \begin{pmatrix}0.0\\ 
> 3.0\end{pmatrix}\ \mathrm{kN} \\
>   \begin{pmatrix}-4.4409\times 10^{-16}\\ 
> 3.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\end{pmatrix}\ \mathrm{kN} &= \begin{pmatrix}0.0\\ 
> 3.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\end{pmatrix}\ \mathrm{kN} \quad \checkmark
> \end{aligned}
> $$
<!-- kj:end -->

An array made from a list of numbers, `Quantity([[3.0, -1.0], [-1.0, 1.0]], "kN/mm")`, has an uncertainty for each number on its own. The same functions work on it, with larger results where the elements really are the same quantity.

## Complex numbers

An uncertainty isn't followed through a [complex number](solver.md#complex-solutions). A complex value calculated from uncertain ones is shown with no ±, and so is everything calculated from it, its size and its real part included. A warning gives the line where that starts.

A function of a variable does keep it in its parts. With uncertain `U` and `R`, the stream function `psi = W.imag` of a complex potential, and its value at a point, have their ±, while the potential's own value there has none. So where the uncertainty matters, take the real part, the imaginary part or the size of the function first, and its value after: `kj.at(W.imag, z=z_1)`, not `kj.at(W, z=z_1).imag`.

## Values that are uncertain together

Two values calculated from the same number share its uncertainty, and kiloJoule follows that by itself. Some values come with their correlation already worked out instead: the intercept and slope of a fitted line, or two results from a report that gives their covariance. `kj.correlated` takes the values with a covariance matrix, or with their uncertainties and a correlation matrix, and gives them back as quantities that carry it:

```python
intercept, slope = kj.correlated([1.02, 0.498], uncertainties=[0.02, 0.001], correlation=[[1, -0.75], [-0.75, 1]])
apart = kj.correlated([1.02, 0.498], uncertainties=[0.02, 0.001])
print("together:", (intercept + slope*20).uncertainty, "| as if independent:", (apart[0] + apart[1]*20).uncertainty)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> together: 0.014142 | as if independent: 0.028284
> ```
<!-- kj:end -->

`uncertainties=` takes each value's ±, and `standard_uncertainties=` takes standard deviations. A covariance matrix, `kj.correlated(values, covariance)`, is always of standard deviations, as a fit or a report gives it, and is converted: a value's ± is 1.96 times the root of its place on the diagonal. The covariance is in the values' units, as numbers. Give `units="m"`, or a list of units, for values that have them.

## Calibrations

An instrument's calibration turns its reading into the value the reading stands for, and the calibration is itself uncertain: an offset known to so much, and a scale known to so many percent. `kj.Calibration` holds the two and applies them. Every value it gives depends on the same offset and scale, so what two readings of one instrument share is known:

```python
thermometer = kj.Calibration("linear", [0.0, 1.000], uncertainties=[0.2, 0.005],
                             reading_units="degC", units="degC", name="thermometer")
```

```python
%%kilojoule
T_hot = thermometer(Quantity(80, "degC"))
T_cold = thermometer(Quantity(20, "degC"))
Delta_T = T_hot - T_cold
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{\mathrm{hot}} &=  \mathrm{ thermometer }\left( 80\ \mathrm{{}^{\circ}C} \right)  = \left(80{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.45}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{\mathrm{cold}} &=  \mathrm{ thermometer }\left( 20\ \mathrm{{}^{\circ}C} \right)  = \left(20{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.22}}}\right)\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}T &=   T_{\mathrm{hot}} - T_{\mathrm{cold}} \\
>     &=  80{\color{gray}{.00}}\ \mathrm{{}^{\circ}C} - 20{\color{gray}{.00}}\ \mathrm{{}^{\circ}C} \\
>     &= \left(60{\color{gray}{.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.3}}}\right)\ \mathrm{\Delta {}^{\circ}C}
> \end{aligned}
> $$
<!-- kj:end -->

The offset's ±0.2 is in both temperatures and cancels in their difference. What's left is the scale's 0.5 % of the difference. Two thermometers, each with a calibration of its own, would give the difference the uncertainties of both.

The coefficients are listed lowest order first: for a line, the offset and then the scale. They are numbers for a reading in `reading_units` and a value in `units`, so a reading in °C is used as its number of degrees. A reading in other units is converted first.

| Form | The value for a reading $x$ |
| --- | --- |
| `"linear"` | offset + scale · $x$ |
| `"quadratic"`, `"cubic"`, or a polynomial's order, `4` | $c_0 + c_1 x + c_2 x^2 + \ldots$ |
| `"log"` | offset + scale · $\ln x$ |
| a function `f(x, *coefficients)` | whatever it calculates, written with arithmetic and numpy's functions |

The coefficients' uncertainty is given one of three ways: `uncertainties=[...]` (or `standard_uncertainties=[...]`), one for each, for coefficients that are independent; `covariance=...` or `uncertainties=` with `correlation=`, for those that aren't; or as quantities that already have an uncertainty, which they keep.

`repeatability=` adds an uncertainty that each reading has on its own, which doesn't cancel between two readings: a number in the value's units, or `"0.1 %"` of the value.

### From calibration data

`kj.Calibration.fit` fits a form to readings and their reference values by least squares. The coefficients have the covariance of the fit, so a value has the uncertainty of the fitted curve where it's read: least in the middle of the calibration points, and growing outside them. These are the eleven points of the thermometer calibration in the GUM (H.3):

```python
readings = Quantity([21.521, 22.012, 22.512, 23.003, 23.507, 23.999, 24.513, 25.002, 25.503, 26.010, 26.511], "degC")
corrections = Quantity([-0.171, -0.169, -0.166, -0.159, -0.164, -0.165, -0.156, -0.157, -0.159, -0.161, -0.160], "delta_degC")
correction = kj.Calibration.fit("linear", readings, corrections, name="thermometer")
for T_read in (Quantity(20, "degC"), Quantity(24, "degC"), Quantity(30, "degC")):
    found = correction(T_read)
    print(f"{found.magnitude:.4f} ± {found.uncertainty.magnitude:.4f} °C")
print(f"scatter of the points about the line: {correction.scatter:.4f} °C")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> -0.1712 ± 0.0065 °C
> -0.1625 ± 0.0024 °C
> -0.1494 ± 0.0094 °C
> scatter of the points about the line: 0.0035 °C
> ```
<!-- kj:end -->

The GUM gives the corrections at 20 °C and 30 °C standard uncertainties of 0.0029 °C and 0.0041 °C. The ± here is 2.26 times those: the interval that holds 95 % for a line through eleven points, by Student's t distribution. It would be 1.96 times for many points.

The covariance comes from how far the points scatter about the fit, whatever digits the data were typed with. `sigma=` gives each reference value's ± instead, as a number or one for each point, or `sigma="own"` uses the uncertainties the reference values have. `repeatability="scatter"` gives each later reading the points' scatter as an uncertainty of its own. A function of your own needs `start=[...]`, a first guess of its coefficients.

## On a plot

Plot quantities, not their magnitudes, and the uncertainty is drawn: error bars on points, and a band along a curve. It works with Matplotlib's own `plot` and `scatter`, and on kiloJoule's [property diagrams](property-diagrams.md#error-bars).

```python
import numpy as np
import matplotlib.pyplot as plt

mdot = Quantity(0.50, "kg/s", uncertainty=0.03)
rho = Quantity(998, "kg/m^3")

def pressure_drop(D):
    """Pressure drop in 30 m of pipe with a friction factor of 0.02"""
    return (0.02*Quantity(30, "m")/D*8*mdot**2/(np.pi**2*rho*D**4)).to("kPa")

D_range = Quantity(np.linspace(20, 40, 101), "mm")
D_test = Quantity([22, 26, 30, 36], "mm", uncertainty=0.3)
dp_test = Quantity([25, 9.6, 5.1, 1.9], "kPa", uncertainty=[2.5, 1, 0.6, 0.4])

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(D_range, pressure_drop(D_range), label="calculated")
ax.plot(D_test, dp_test, "o", label="measured")
ax.set_xlabel("Inside diameter (mm)")
ax.set_ylabel("Pressure drop (kPa)")
ax.legend();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/uncertainty-33.png)
<!-- kj:end -->

- **A line with markers** is a set of points. Each gets error bars, one uncertainty long each way.
- **A line without markers** is a curve. Its points aren't uncertain one by one: the flow rate above moves the whole curve up or down, and the band is how far. An error that moves a point *along* the curve doesn't widen it.
- **Both are the whole uncertainty.** Where a value came through a [correlation](#correlations), its bar or band includes the correlation's own, unless that's off.
- **Bars lean** where one value of a point follows the other. A point calculated from its own x value, such as `ax.plot(D_1, pressure_drop(D_1), "o")`, has a bar along the curve, for the diameter's part, and an upright one for the rest.

How they're drawn is the setting `display.error_bars`, for a notebook (`kj.setup(..., display={"error_bars": "cross"})`), or `error_bars=` in one call to `plot` or `scatter`:

| `error_bars` | What's drawn |
| --- | --- |
| `"leaning"` | bars along the ways a point can move (the default). Where its two values have nothing in common, that's a level bar and an upright one |
| `"cross"` | always a level bar and an upright one, each the whole uncertainty of its value |
| `"ellipse"` | an ellipse around the point |
| `"hide"` | no error bars, and no bands. In a call, `False` does the same |

The bars are gray, so the points stand out. The setting `display.error_bar_style`, or `error_bar_style=` in one call, changes how they look with Matplotlib's keywords `color`, `linewidth`, `linestyle` and `alpha`. A keyword that isn't given stays as it was:

```python
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(D_test, dp_test, "o", error_bar_style={"color": "match", "linewidth": 2})
ax.set_xlabel("Inside diameter (mm)")
ax.set_ylabel("Pressure drop (kPa)");
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/uncertainty-34.png)
<!-- kj:end -->

`"match"` is the points' own color. A band always has its curve's color, lighter, so that it's clear whose it is.

An exact value has none, and neither has a plain number: `x.magnitude` leaves the uncertainty out. Bar charts and plots in three dimensions don't show it. [How uncertainty is calculated](uncertainty-theory.md#11-whats-reported) has the equations.

## Reading it

```python
A = Quantity(2.50, "m")*Quantity(0.5, "m")
print(A.uncertainty, "|", A.relative_uncertainty, "|", A.is_exact, "|", A.magnitude)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.14148 m² | 0.11318120285957974 | False | 1.25
> ```
<!-- kj:end -->

| | |
| --- | --- |
| `x.uncertainty` | the uncertainty, a quantity in the value's units (zero for an exact value) |
| `x.relative_uncertainty` | the same as a fraction of the value |
| `x.input_uncertainty`, `x.correlation_uncertainty` | the parts of it from the inputs and from [correlations](#correlations) |
| `x.interval` | the two ends of the range the uncertainty gives |
| `x.is_exact` | whether it has none |
| `x.exact()` | the same value with none |
| `x.plus_minus(u)` | the same value with the uncertainty `u`, in place of any it had; `(+a, -b)` for its two sides |
| `x.uncertainty_budget()` | what it comes from |
| `#[show=snru]` | on a line of a `%%kilojoule` cell: its result with the ± |
| `#[show=snruU]` | and then how the result's uncertainty is calculated from its inputs' |
| `x.magnitude` | the number, as always: a plain `float` |

## Turning it off

Uncertainty can be turned off for a course, a notebook, a cell or a line. What's calculated with it off is exact: it has no uncertainty, and is shown to five figures as an exact value is.

| Where | How |
| --- | --- |
| a course | `track = false` in the `[uncertainty]` section of the course's profile or `kilojoule.toml` ([Settings files](settings.md)) |
| a notebook | `kj.setup(..., uncertainty={"track": False})` |
| a cell | `%%kilojoule --no-uncertainty` |
| a line | `#[uncertainty=off]` at its end, or on a line of its own above it |

Each level can be turned back on inside one that's off: `%%kilojoule --uncertainty` for a cell in a notebook that has it off, and `#[uncertainty=on]` for a line in a cell that has it off. A value keeps the uncertainty it was calculated with, so a later line that uses an exact value gets nothing from it, and a value that already has an uncertainty brings it to a line calculated with tracking on.

```python
%%kilojoule --uncertainty result
L_wall = Quantity(2.50, "m")
W_wall = Quantity(0.5, "m")  #[uncertainty=off]
A_wall = L_wall*W_wall
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   L_{\mathrm{wall}} &=  \left(2.50{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   W_{\mathrm{wall}} &=  0.5\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{\mathrm{wall}} &=   L_{\mathrm{wall}}  \cdot  W_{\mathrm{wall}} \\
>     &=  2.50\ \mathrm{m}  \cdot  0.5\ \mathrm{m} \\
>     &= \left(1.25{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0028}}}\right)\ \mathrm{m}^{2}
> \end{aligned}
> $$
<!-- kj:end -->

`#[uncertainty=off]` is not `#[uncertainty=hide]`: `hide` takes the ± off a line whose uncertainty is still calculated and carried on, and `off` doesn't calculate it.

### The ones that take time

Most uncertainties cost little: a rule of arithmetic, or two more evaluations of a function. Three kinds take solving again, twice for each uncertain value: the solution of a [differential equation](#differential-equations), a function a formula gives, and the tools that take longest: [a heat exchanger tool](exchangers.md#uncertainty) that looks properties up along the way, [a grid's temperatures in time](conduction.md#uncertainty), and [the view factor between two polygons](radiation.md#uncertainty). `quick` leaves those out and keeps the rest:

| Where | How |
| --- | --- |
| a course | `slow = false` in the `[uncertainty]` section |
| a notebook | `kj.setup(..., uncertainty={"slow": False})` |
| a cell | `%%kilojoule --uncertainty quick` |
| a line | `#[uncertainty=quick]` on the line that completes the equations, which is where they're solved |

A function solved with `quick` is exact, and so are its values. `%%kilojoule --uncertainty` and `#[uncertainty=on]` turn the slow ones back on for a cell or a line.

### What else can be set

| Setting | What it does |
| --- | --- |
| `uncertainty.typed` | `"GUM"` (default): 2.5 is ±0.057, as the GUM has a rounded number. `"last digit"`: ±0.1. `"half digit"`: ±0.05. `"exact"`: a typed number has none |
| `uncertainty.properties` | `False`: a property value has only its inputs' uncertainty |
| `uncertainty.correlations` | `"off"`: a [correlation](#correlations) adds none of its own. `"combined"`: it does, and it's shown in one ± with the rest |
| `uncertainty.monte_carlo` | `True`: uncertainties are found by [Monte Carlo](#monte-carlo) |
| `uncertainty.trials` | how many times Monte Carlo draws each value, `10000` by default |
| `uncertainty.level` | the part of its distribution a ± holds, `0.95` by default. What's converted is converted to it, as are the figures of [property sources](#properties) and [correlations](#correlations), and Monte Carlo draws by it. One you give with `uncertainty=` or a ± is taken as it is |
| `uncertainty.check` | `"off"`: nothing is said where the [estimate is poor](#where-the-estimate-is-poor) |
| `uncertainty.track` | `False`: nothing is followed, and every value is exact |
| `uncertainty.slow` | `False`: the uncertainties that take solving again aren't found |

With `"GUM"`, a typed number is taken to be rounded, so its true value is equally likely to be anywhere within half of its last digit either way. The *Guide to the expression of uncertainty in measurement* (the GUM) gives that a standard uncertainty of the digit divided by √12, 0.29 of it. A ± is 1.96 times a standard uncertainty, so it's 0.57 of the digit. That's a little more than the half digit a rounded number can be off by, since the factor is for a normal distribution. It's what makes a result right: the uncertainties of several typed numbers combine as their standard uncertainties do.

All but `uncertainty.check` change what a result's uncertainty is, so they go in a notebook's `kj.setup(uncertainty={...})` or in a profile, where a reader can see them, and not in your own `kilojoule.toml`. For five figures on every value, as in kiloJoule 0.6, set `display.significant_figures = 5`.
