<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/logo/kilojoule-banner-centered-dark.png">
    <img alt="kiloJoule: calculations that show their work" src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/logo/kilojoule-banner-centered.png" width="375">
  </picture>
</h1>

kiloJoule is a Python package for engineering and science calculations in Jupyter notebooks. You write each step as ordinary Python. kiloJoule keeps the units, looks up the property data, and typesets the step with its numbers in it, the way you'd write it out by hand. The result is a calculation someone else can check: every number has its units, its significant figures and its source.

![PyPI - Version](https://img.shields.io/pypi/v/kilojoule)
![PyPI - License](https://img.shields.io/pypi/l/kilojoule)
[![Tests](https://github.com/johnfmaddox/kilojoule/actions/workflows/tests.yml/badge.svg)](https://github.com/johnfmaddox/kilojoule/actions/workflows/tests.yml)

**[Try it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb)**, with nothing to install.

**Teaching a course?** [kiloJoule for instructors](https://kilojoule.readthedocs.io/en/latest/instructors.html) shows how one solution notebook makes the student version, the worksheet, the rubric and an exam with other numbers on every copy. For everyone else, [Where to start](https://kilojoule.readthedocs.io/en/latest/start.html) has a short reading path for students, engineers, newcomers to engineering and researchers.

A notebook starts with three lines, then says what's known:

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")

water = kj.realfluid.Properties("water")
mdot = Quantity(12, "kg/s")
T_1, p_1 = Quantity(400, "degC"), Quantity(3, "MPa")
p_2 = Quantity(10, "kPa")
eta_t = 0.85
```

A cell that starts with `%%kilojoule` then shows each calculation: the equation in symbols, the numbers and units that went into it, and the result.

```python
%%kilojoule
h_1 = water.specific_enthalpy(temperature=T_1, pressure=p_1)
s_1 = water.specific_entropy(temperature=T_1, pressure=p_1)
h_2s = water.specific_enthalpy(pressure=p_2, specific_entropy=s_1)
Wdot_t = (eta_t*mdot*(h_1 - h_2s)).to("MW")
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/turbine.png" width="708" alt="What the cell shows: the enthalpy and entropy of water at 400 °C and 3 MPa, the enthalpy after an ideal expansion to 10 kPa, and the turbine's power as an equation, then with its numbers and a conversion factor, then its result, 10.594 MW, its last two digits gray">

The cell is the solution. Nothing is typed twice, so the numbers on the page are the numbers that were calculated: change a value, run the notebook again, and the write-up follows.

## Good practice, built in

A calculation that someone else has to check, grade or build on needs more than the right number. kiloJoule does on every line what a careful engineer does by hand:

- **Every step shows its work.** The equation in symbols, then the numbers that went into it with their units, then the result: the layout a hand calculation is taught in and a reviewer expects.
- **Units are checked.** Every number has its units, a conversion is shown as the factor it is, and units that don't agree stop the calculation on the line with the mistake.
- **Digits mean something.** Each value carries its uncertainty, so a result is shown to the figures that mean something, with the uncertain ones in gray, and it can say where its uncertainty comes from.
- **Every value has a source.** Properties and formulas come from published references, and the notebook lists the ones it used.
- **Formulas stay in their range.** A correlation used outside the conditions it was fitted for gives a warning, and so does a property outside what its data covers.
- **Results are checked.** The solver tests its answer against your equations. Where it solves them numerically, it shows each one with the numbers in and both sides agreeing, and an equation that should hold and doesn't shows the difference.
- **The report comes from the calculation.** One line turns the notebook into a PDF or a web page, with the code left out for a clean report or included so a reader can check it. The report is made from the code that ran, so it can't disagree with the numbers.

## Watch a solution develop

A solution rarely starts at its first line. This one starts from what's asked, the heat a warm plate loses to a breeze, and works back to what's known. Each step adds lines to the cell, and kiloJoule shows what is still unknown until the last pieces go in. At the end it says how well the answer is known, and where its numbers came from.

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/walkthroughs/cooling-a-plate.gif" alt="A walkthrough in eight steps. The solving cell starts as Newton's law of cooling with the heat transfer coefficient unknown. Then the Nusselt number's definition, a correlation for a flat plate, the Reynolds number and the air's properties are added above it, each step marking what is still unknown. At the fifth step everything is known, the coefficient is solved for, and the heat rate is 235 ± 10 W. The last steps check the choice of correlation, show what that uncertainty comes from, and list the sources of the correlation, the air's properties and the software.">

The [documentation](https://kilojoule.readthedocs.io/en/latest/#watch-a-solution-develop) has this one to step through at your own pace.

## What it does

The [documentation](https://kilojoule.readthedocs.io/en/latest/) and its [tour](https://kilojoule.readthedocs.io/en/latest/tour.html) show each of these with its output.

### Solves the equations you write

Declare what's unknown and state the equations with `==`. kiloJoule finds which equations to combine, solves them with algebra where it can and numerically where it can't, and checks the result. Here a plate in the sun loses heat to the air by convection and to the sky by radiation, and `--solve numeric` asks for a numerical solution:

```python
%%kilojoule --solve numeric
T_s = Unknown("degC", bounds=(0, 200))
q_rad = epsilon*sigma*(T_s.to("K")**4 - T_sky.to("K")**4)
q_sun == h*(T_s - T_air) + q_rad
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/solve.png" width="729" alt="What the cell shows: the two equations in symbols, the solution, a radiative flux of 382.42 W/m² and a surface temperature of 59.798 °C, then each equation with its numbers and a check that both sides are 800 W/m²">

Matrix equations and vector calculus are written the same way.

### Solves differential equations

An unknown can be a function. Write its derivative as `kj.d(T_c)/kj.d(t)` and give the conditions it meets. kiloJoule solves the equation in symbols when it has such a solution, and shows the steps; otherwise it solves it numerically. Here coffee at 88 °C cools in a 22 °C room:

```python
%%kilojoule --solve
t = kj.Variable("min")
T_c = Unknown("degC", of=t)
tau*kj.d(T_c)/kj.d(t) == -(T_c - T_room)
T_c(t=Quantity(0, "min")) == Quantity(88, "degC")
T_30 = T_c(Quantity(30, "min")).to("degC")
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/ode.png" width="729" alt="What the cell shows: the differential equation and its initial condition, then the steps of the solution: separating the variables, integrating, the general solution, the initial condition and the constant it gives, and the temperature as a function of time, 22.0 + 66.0 e^(-0.028571 t) °C. The initial condition is checked, and the temperature at 30 minutes is 50.009 °C">

### Knows the formulas, their ranges and their sources

`kj.formulas` has more than 800 formulas: the laws, definitions and correlations of heat transfer, fluid flow, solid mechanics, thermodynamics and mass transfer. Search them by words and by what applies. In a calculation, a formula shows as its equation, warns when a value is outside its range, and names its source:

```python
%%kilojoule
Re_D = (V*D/air.kinematic_viscosity(temperature=T_f, pressure=p_atm)).to("")
Pr = air.prandtl_number(temperature=T_f, pressure=p_atm)
Nu_D = kj.formulas.churchill_bernstein(Re_D=Re_D, Pr=Pr)
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/formulas.png" width="770" alt="What the cell shows: the Reynolds number, 7.91 × 10³, and the Prandtl number of air from its properties, then the Churchill-Bernstein correlation as an equation, with its numbers, and its result, a Nusselt number of 47.0, with a line naming Churchill and Bernstein (1977)">

### Carries the uncertainty

You state how well you know a number, or its digits say so, and a property comes with the uncertainty its source reports. Every calculation carries those through, so each result has its ±, a 95 % interval, and stops at its second uncertain digit, with the uncertain ones in gray. Here heat is conducted through a stainless steel wall, and the temperatures of its two faces were measured:

```python
steel = kj.solid.Properties("stainless steel 304")
```

```python
%%kilojoule
L = Quantity("3.00 ± 0.05 mm")
T_i = Quantity(85.0, "degC", uncertainty=0.1)
T_o = Quantity(82.5, "degC", uncertainty=0.1)
k = steel.thermal_conductivity(temperature=T_i)
q_flux = (k*(T_i - T_o)/L).to("kW/m^2")
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/uncertainty.png" width="588" alt="What the cell shows: the wall's thickness, 3.00 ± 0.05 mm, the two temperatures, 85.0 ± 0.1 °C and 82.5 ± 0.1 °C, the thermal conductivity of the steel from its properties, 16.33 ± 0.65 W/(K·m), and the heat flux as an equation, with its numbers and a conversion factor, and its result, 13.61 ± 0.97 kW/m², the digits each uncertainty reaches in gray">

A result can say what its uncertainty comes from:

```python
q_flux.uncertainty_budget()
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/budget.png" width="714" alt="A table of what the heat flux's uncertainty comes from: the inner temperature, 0.55 kW/m² and 31.6 % of the whole, as given; the thermal conductivity of stainless steel 304, 0.54 kW/m² and 31.5 %, from the 4 % reported by Touloukian (1966); the outer temperature, 0.54 kW/m² and 31.5 %; and the thickness, 0.23 kW/m² and 5.5 %, as given">

Nearly two thirds of it is the two temperature readings: each is good to 0.1 °C, but they are only 2.5 °C apart. The solver, the formulas and solved differential equations carry uncertainty too, and [How uncertainty is calculated](https://kilojoule.readthedocs.io/en/latest/uncertainty-theory.html) has the method and its references.

### Cites its sources

kiloJoule records the source of every property and formula as it's used. At the end of a notebook, one line lists them, each with what it was used for, along with the software and its versions:

```python
kj.Sources()
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/sources.png" width="800" alt="What the cell shows after the formula example: under Equations and correlations, Churchill and Bernstein (1977) with its journal and DOI, used for Churchill-Bernstein; under Properties, the two papers behind air's properties, each with the properties it was used for; under Software, kiloJoule and the libraries the example used, CoolProp and Pint, with their versions">

### Optimizes a design

Name a design variable and the result to make smallest or largest. This is the thickness of insulation that costs least over ten years:

```python
%%kilojoule
L_ins = kj.Design("mm", bounds=(20, 300))
cost = (price_ins*L_ins + price_heat*t_life*k_ins*Delta_T/L_ins).to("USD/m^2")
kj.minimize(cost)   #[plot]
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/optimize-1.png" width="400" alt="The plot the cell draws: cost against insulation thickness, falling steeply from 20 mm, with the optimum starred at 145 mm and rising slowly to 300 mm">

The cell also shows how it got there: the cost as a formula, its derivative, and where that's zero.

### And more

- **Units in every number.** Units from different systems go into one calculation, and the conversion is shown as a factor. Units that can't be combined are an error on the line with the mistake.
- **Properties by name.** 137 fluids from CoolProp, NASA's fits for more than a thousand ideal gases, humid air, more than 150 solids and more than 60 surfaces, all asked for the same way and all from public sources.
- **States in a table.** Two properties fix a state, and the table feeds the calculations and the property diagrams.
- **Figures in one style.** `kj.figures` draws schematics with labels that take their values from the calculation.
- **Tools for teaching.** Student versions, printed worksheets, rubrics that score correct answers, and problem banks, all made from the solution notebook.
- **Extensions for VS Code and JupyterLab** that search the formulas beside the notebook and insert the one you pick. JupyterLab's comes with `pip install kilojoule`.

## Get started

To try kiloJoule first, [open it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb): Python runs in the page, so the first cell takes about a minute.

To use it for your own work, install it. kiloJoule needs Python 3.14 or later.

```bash
pip install kilojoule
```

Then start a Jupyter notebook with the three lines at the top of this page, and write a `%%kilojoule` cell (`%%kj` for short). The [documentation](https://kilojoule.readthedocs.io/en/latest/) has [the steps to install it](https://kilojoule.readthedocs.io/en/latest/install.html) on a computer with no Python yet, [a first notebook](https://kilojoule.readthedocs.io/en/latest/first-notebook.html) to work through, and a guide to each part.

## License

kiloJoule is free and open source, under the [MIT license](https://github.com/johnfmaddox/kilojoule/blob/main/LICENSE.txt). The Latin Modern fonts it bundles keep their own, the [GUST Font License](https://github.com/johnfmaddox/kilojoule/blob/main/kilojoule/font_data/GUST-FONT-LICENSE.TXT).
