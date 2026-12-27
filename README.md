<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/logo/kilojoule-logo-dark.png">
    <img alt="kiloJoule" src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/logo/kilojoule-logo.png" width="300">
  </picture>
</h1>

**Calculations that show their work.**

kiloJoule is a Python package for engineering and science calculations in Jupyter notebooks. You write each step as ordinary Python. kiloJoule keeps the units, looks up the property data, and typesets the step with its numbers in it, the way you'd write it out by hand.

![PyPI - Version](https://img.shields.io/pypi/v/kilojoule)
![PyPI - License](https://img.shields.io/pypi/l/kilojoule)
[![Tests](https://github.com/johnfmaddox/kilojoule/actions/workflows/tests.yml/badge.svg)](https://github.com/johnfmaddox/kilojoule/actions/workflows/tests.yml)

**[Try it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb)**, with nothing to install.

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

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/turbine.png" width="644" alt="What the cell shows: the enthalpy and entropy of water at 400 °C and 3 MPa, the enthalpy after an ideal expansion to 10 kPa, and the turbine's power as an equation, then with its numbers and a conversion factor, then its result, 10.594 MW">

The cell is the solution. Nothing is typed twice, so the numbers on the page are the numbers that were calculated: change a value, run the notebook again, and the write-up follows.

## Watch a solution develop

A solution rarely starts at its first line. This one starts from what's asked, the heat a warm plate loses to a breeze, and works back to what's known. Each step adds lines to the cell, and kiloJoule shows what is still unknown until the last pieces go in.

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/walkthroughs/cooling-a-plate.gif" alt="An animation in six steps. The solving cell starts as Newton's law of cooling with the heat transfer coefficient unknown. Then the Nusselt number's definition, a correlation for a flat plate, the Reynolds number and the air's properties are added above it, each step marking what is still unknown. At the fifth step everything is known, the coefficient is solved for, and the heat rate is 234.81 W.">

The [documentation](https://kilojoule.readthedocs.io/en/latest/#watch-a-solution-develop) has this one to step through at your own pace.

## What it does

The [documentation](https://kilojoule.readthedocs.io/en/latest/) shows each of these with its output.

### Solves the equations you write

Declare what's unknown and state the equations with `==`. kiloJoule finds which equations to combine, solves them with algebra where it can and numerically where it can't, and checks the result. Here a plate in the sun loses heat to the air by convection and to the sky by radiation, and `--solve numeric` asks for a numerical solution:

```python
%%kilojoule --solve numeric
T_s = Unknown("degC", bounds=(0, 200))
q_rad = epsilon*sigma*(T_s.to("K")**4 - T_sky.to("K")**4)
q_sun == h*(T_s - T_air) + q_rad
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/solve.png" width="510" alt="What the cell shows: the two equations with the unknown surface temperature marked, then with their numbers, a check that both sides are 800 W/m², and the solution: a radiative flux of 382.42 W/m² and a surface temperature of 59.798 °C">

Differential equations, matrix equations and vector calculus are written the same way.

### Knows the formulas, their ranges and their sources

`kj.formulas` has more than 500 formulas: the laws, definitions and correlations of heat transfer, fluid flow, thermodynamics and mass transfer. Search them by words and by what applies. In a calculation, a formula shows as its equation, warns when a value is outside its range, and names its source:

```python
%%kilojoule
Re_D = (V*D/air.kinematic_viscosity(temperature=T_f, pressure=p_atm)).to("")
Pr = air.prandtl_number(temperature=T_f, pressure=p_atm)
Nu_D = kj.formulas.churchill_bernstein(Re_D=Re_D, Pr=Pr)
```

<img src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/front/formulas.png" width="769" alt="What the cell shows: the Reynolds number, 7908, and the Prandtl number of air from its properties, then the Churchill-Bernstein correlation as an equation, with its numbers, and its result, a Nusselt number of 46.98, with a line naming Churchill and Bernstein (1977)">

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
- **Sources cited.** `kj.Sources()` lists the references behind every property and formula a notebook used.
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
