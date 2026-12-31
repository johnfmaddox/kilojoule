---
title: Your first notebook
updated: 2026-12-31
---

# Your first notebook

This page builds one small notebook from an empty one. The problem: how long does an electric kettle take to bring a liter of water to a boil, and what does that cost?

Along the way it uses what every kiloJoule notebook uses: values with units, a property lookup, calculations that show their work, and a name whose value comes later.

You need kiloJoule on your computer ([Installing kiloJoule](install.md)). Type each cell or copy it, and run it with **Shift+Enter**.

> [!tip] Without installing
>
> The [site that runs in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html) can make this notebook too. It's slower: the first cell takes about a minute, and so does the first property of water in step 3. The export in step 9 needs kiloJoule on a computer ([In a browser](lite.md)).

## 1. Start a notebook

Make a new, empty notebook:

- **JupyterLab or Jupyter Notebook:** choose **File**, **New**, **Notebook**, and the kernel **Python 3 (ipykernel)**.
- **VS Code:** press Ctrl+Shift+P, choose **Create: New Jupyter Notebook**, then click **Select Kernel** and pick the Python that has kiloJoule.

A kiloJoule notebook starts with the same three lines. Put them in the first cell and run it:

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule set up for thermo: kSI units, T in °C, states and processes tables empty.
> ```
<!-- kj:end -->

The first line brings in kiloJoule, as `kj`. The second brings in the names you calculate with, such as `Quantity` and `sqrt`. The third says what kind of notebook this is: `"thermo"` works in kJ and kPa, and `T="degC"` shows temperatures in °C. It answers with one line, so you know it ran. [Setting up a notebook](setup.md) has the other choices.

## 2. Say what's known

A value is a number with its units, made with `Quantity`. Put what the problem gives in the next cell:

```python
V = Quantity(1.0, "L")         # water in the kettle
T_1 = Quantity(20, "degC")     # from the tap
T_2 = Quantity(100, "degC")    # boiling
p_atm = Quantity(1, "atm")
```

This is an ordinary cell of Python, so running it shows nothing. The text after each `#` is a comment, for whoever reads the code.

Units are written as you'd say them: `"kg/s"`, `"kJ/kg/K"`, `"W/m^2"`. Any units will do, and they don't have to match the notebook's: kiloJoule converts as it calculates.

## 3. Look up a property

The water's density and specific heat aren't given, so look them up. Open the substance by name:

```python
water = kj.realfluid.Properties("water")
```

Then ask for each property at the state you know, here the tap water's temperature and pressure. Start this cell with `%%kilojoule`, which shows each line as an equation:

```python
%%kilojoule
rho = water.density(T=T_1, p=p_atm)
c_p = water.isobaric_specific_heat(temperature=T_1, pressure=p_atm)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho &=  \underset{ \mathrm{water} }{ \mathrm{density} }\left( T = T_{1}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{p} &=  \underset{ \mathrm{water} }{ \mathrm{isobaric\ specific\ heat} }\left( T = T_{1}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ c_{p} }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(4.18{\color{gray}{41}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0042}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}
> \end{aligned}
> $$
<!-- kj:end -->

Each lookup shows the substance, the state it was asked for, and the value that came back. The small gray ± after a value is its uncertainty: here, how well the density and the specific heat of water are known. The digits it reaches are gray too. kiloJoule carries it into every result, and [Uncertainty](uncertainty.md) says where it comes from and how to hide it.

- **Names become symbols.** `rho` is shown as ρ, and `c_p` and `T_1` with their subscripts ([Names and symbols](names.md)).
- **The small w under kg** says these are kilograms of water. A property carries its substance, which keeps a problem with two substances straight ([Substances](substances.md#units-of-a-substance)).

## 4. Calculate

Now the calculation itself: the water's mass, and the heat that warms it.

```python
%%kilojoule
m_w = (rho*V).to("kg")
Q = m_w*c_p*(T_2 - T_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   m_{w} &=   \rho  \cdot  V \\
>     &= 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  1.0\ \mathrm{l} \cdot \left( \frac{ 1\ \mathrm{m}^{3} }{ 1000\ \mathrm{l} } \right) \\
>     &= \left(0.9{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.056}}}\right)\ \mathrm{kg}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Q &=    m_{w}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>     &=   0.9{\color{gray}{98}}\ \mathrm{kg}  \cdot  4.18{\color{gray}{41}}\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}   \cdot  \left(  100\ \mathrm{{}^{\circ}C} - 20\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(3{\color{gray}{34}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 19}}}\right)\ \mathrm{kJ}
> \end{aligned}
> $$
<!-- kj:end -->

Each line is shown three ways: in symbols, with its numbers and units, and as its result. Nothing was typed twice, so the numbers on the page are the numbers that were calculated.

`.to("kg")` asks for the result in kilograms. The liters became cubic meters on the way, and the factor that did it is in the equation.

## 5. Use a value before you have it

The time to heat the water is the heat divided by the kettle's power. Write that line now, before the power has a value:

```python
%%kilojoule
t = (Q/Wdot_e).to("min")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu t}}} &=  \frac{ Q }{ {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu \dot{W}_{e}}}} } 
> \end{aligned}
> $$
>
> **Unknowns**
>
> - ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu \dot{W}_ {e}}}}$ isn't defined; used on line 2; units kW from its name
> - ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu t}}}$ (line 2) depends on ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu \dot{W}_ {e}}}}$; units min
<!-- kj:end -->

In a plain cell this would be an error. In a `%%kilojoule` cell, `Wdot_e` is an *unknown*: it's gray, with an orange dot ahead of it, and the cell lists what's missing. So you can write a solution in the order you think of it, and fill in values as you find them.

The kettle's label says 1500 W. Give the power its value in a new cell:

```python
Wdot_e = Quantity(1500, "W")
```

Then run the cell with the time again:

```python
%%kilojoule
t = (Q/Wdot_e).to("min")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   t &=  \frac{ Q }{ \dot{W}_{e} } \\
>     &= \frac{ 3{\color{gray}{34}}\ \mathrm{kJ} }{ 1500\ \mathrm{W} } \cdot \left( \frac{ 1\ \mathrm{min} \cdot \mathrm{W} }{ 0.06\ \mathrm{kJ} } \right) \\
>     &= \left(3{\color{gray}{.71}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.21}}}\right)\ \mathrm{min}
> \end{aligned}
> $$
<!-- kj:end -->

## 6. Add words

A string on a line of its own is shown as text, so a cell can explain itself. With a `t` in front of the quotes, the text can quote values: `{cost}` is the value of `cost`, and `{cost:.2}` is that value to 2 significant figures.

```python
%%kilojoule
"#### Cost"
price = Quantity(0.15, "USD/kWh")
cost = (Q*price).to("USD")
t"Boiling the water takes {t:.2} and costs {cost:.2}."
```

<!-- kj:output -->
> [!example] Output
>
> **Cost**
>
> $$
> \begin{aligned}
>   \mathrm{price} &=  \left(0.15{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{\mathrm{USD}}{\mathrm{kWh}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{cost} &=   Q  \cdot  \mathrm{price} \\
>     &= 3{\color{gray}{34}}\ \mathrm{kJ}  \cdot  0.15\ \frac{\mathrm{USD}}{\mathrm{kWh}} \cdot \left( \frac{ 1\ \mathrm{kWh} }{ 3600\ \mathrm{kJ} } \right) \\
>     &= \left(0.013{\color{gray}{92}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00095}}}\right)\ \mathrm{USD}
> \end{aligned}
> $$
>
> Boiling the water takes $\left(3{\color{gray}{.7}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.21}}}\right)\ \mathrm{min}$ and costs $\left(0.014\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00095}}}\right)\ \mathrm{USD}$.
<!-- kj:end -->

## 7. See a mistake caught

Units are checked on every line. Adding a mass to an energy means nothing, so it's an error, and the error names the line:

<!-- kj:raises -->
```python
%%kilojoule
total = Q + m_w
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu \mathrm{total}}}} &=  Q + m_{w} \\
>     &= 3{\color{gray}{34}}\ \mathrm{kJ} + 0.9{\color{gray}{98}}\ \mathrm{kg} \\
>     &= ??
> \end{aligned}
> $$
>
> ```text
> Traceback, your own code only: %%kilojoule --traceback shows all of it
>
> Cell In[11], line 2
> ----> 2 total = Q + m_w
>                 ^^^^^^^
>
> DimensionalityError: Cannot convert from 'kilojoule' ([mass] * [length] ** 2 / [time] ** 2) to 'kilogram' ([mass])
> ```
<!-- kj:end -->

A wrong conversion is caught the same way: `Q.to("kg")` is an error, and `Q.to("Btu")` isn't.

## 8. Change a value

The notebook is the solution, so a new question is a changed value. Fill the kettle to 1.7 L: change the first line of the cell in step 2 to `V = Quantity(1.7, "L")`, then run everything again.

- **JupyterLab:** **Kernel**, **Restart Kernel and Run All Cells**.
- **Jupyter Notebook:** **Kernel**, **Restart & Run All**.
- **VS Code:** **Restart**, then **Run All**, in the notebook's toolbar.

Every equation follows: the time is now 6.3 min, and the cost 0.024 USD. Running from the top is also the check that a notebook is finished: it shows what anyone else who opens it will see.

## 9. Sum it up, and save it

`kj.Summary()` lists the notebook's values in one place. The semicolon keeps the notebook from also printing what the call returns:

```python
kj.Summary();
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}{ Q }&={ \left(3{\color{gray}{34}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 19}}}\right)\ \mathrm{kJ} }&{ T_{1} }&={ 20\ \mathrm{{}^{\circ}C} }&{ T_{2} }&={ 100\ \mathrm{{}^{\circ}C} } \\
> { V }&={ \left(1.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{l} }&{ \dot{W}_{e} }&={ 1500\ \mathrm{W} }&{ c_{p} }&={ \left(4.18{\color{gray}{41}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0042}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)} } \\
> { \mathrm{cost} }&={ \left(0.013{\color{gray}{92}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00095}}}\right)\ \mathrm{USD} }&{ m_{w} }&={ \left(0.9{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.056}}}\right)\ \mathrm{kg} }&{ p_{\mathrm{atm}} }&={ 1\ \mathrm{atm} } \\
> { \mathrm{price} }&={ \left(0.15{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{\mathrm{USD}}{\mathrm{kWh}} }&{ \rho }&={ \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} }&{ t }&={ \left(3{\color{gray}{.71}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.21}}}\right)\ \mathrm{min} }\end{aligned}
> $$
<!-- kj:end -->

To hand the notebook to someone who doesn't have Jupyter, save it, then export it as a web page:

<!-- kj:skip -->
```python
from kilojoule.export import export_html
export_html()
```

This writes an `.html` file beside the notebook, with the calculations and without the code. `export_pdf()` makes a PDF, and needs LaTeX on your computer ([Exporting a notebook](exporting.md)).

## From here

- [Calculations with `%%kilojoule`](calculations.md): everything a cell can show, with its flags and markers.
- [Units and quantities](units.md): conversions, temperatures, and units of your own.
- [State and process tables](tables.md): the states of a problem in one table, as a cycle needs.
- [Solving equations](solver.md): state the equations and let kiloJoule find the unknowns.
- [Formulas](formulas.md): more than 500 formulas, searched by words, with their ranges and sources.
