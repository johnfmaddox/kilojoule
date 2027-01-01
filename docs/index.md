# kiloJoule

::::{container} kj-banner
```{image} _static/logo/kilojoule-banner-centered.svg
:alt: "kiloJoule: calculations that show their work"
:class: only-light
```
```{image} _static/logo/kilojoule-banner-centered-dark.svg
:alt: "kiloJoule: calculations that show their work"
:class: only-dark
```
::::

:::{container} kj-lead
kiloJoule is a Python package for engineering and science calculations in Jupyter notebooks. You write each step as ordinary Python. kiloJoule keeps the units, looks up the property data, and typesets the step with its numbers in it, the way you'd write it out by hand. The result is a calculation someone else can check: every number has its units, its significant figures and its source.
:::

:::{container} kj-links
[Get started](#get-started) [Try it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb) [What it does](#what-it-does) [Good practice](#good-practice-built-in) [Source on GitHub](https://github.com/johnfmaddox/kilojoule)
:::

A notebook starts with three lines, then says what's known:

```{literalinclude} front/turbine.py
:language: python
:start-after: "# %% show: setup-turbine"
:end-before: "# %% show: turbine"
```

A cell that starts with `%%kilojoule` then shows each calculation: the equation in symbols, the numbers and units that went into it, and the result.

```{literalinclude} front/turbine.py
:language: python
:start-after: "# %% show: turbine"
```

::::{container} kj-output
```{include} front/out/turbine.md
```
::::

The cell is the solution. Nothing is typed twice, so the numbers on the page are the numbers that were calculated: change a value, run the notebook again, and the write-up follows. Each property lookup shows the state it was asked for, and a unit conversion shows as the factor it is.

## Good practice, built in

A calculation that someone else has to check, grade or build on needs more than the right number. kiloJoule does on every line what a careful engineer does by hand:

- **Every step shows its work.** The equation in symbols, then the numbers that went into it with their units, then the result: the layout a hand calculation is taught in and a reviewer expects ([Calculations](calculations.md)).
- **Units are checked.** Every number has its units, a conversion is shown as the factor it is, and units that don't agree stop the calculation on the line with the mistake ([Units](#units-in-every-number)).
- **Digits mean something.** Each value carries its uncertainty, so a result is shown to the figures that mean something, with the uncertain ones in gray, and it can say where its uncertainty comes from ([Uncertainty](#uncertainty-carried-through)).
- **Every value has a source.** Properties and formulas come from published references, and the notebook lists the ones it used ([Sources](#sources-cited)).
- **Formulas stay in their range.** A correlation used outside the conditions it was fitted for gives a warning, and so does a property outside what its data covers ([Formulas](#formulas-with-their-ranges-and-sources)).
- **Results are checked.** The solver tests its answer against your equations. Where it solves them numerically, it shows each one with the numbers in and both sides agreeing, and an equation that should hold and doesn't shows the difference ([Solving equations](#equations-solved-as-written)).
- **The report comes from the calculation.** One line turns the notebook into a PDF or a web page, with the code left out for a clean report or included so a reader can check it. The report is made from the code that ran, so it can't disagree with the numbers ([Exporting](exporting.md)).

## Watch a solution develop

A solution rarely starts at its first line. This one starts from what's asked, the heat a warm plate loses to a breeze, and works back to what's known. Each step adds lines to the cell, and kiloJoule shows what is still unknown until the last pieces go in. At the end it says how well the answer is known, and where its numbers came from. It plays by itself while it's in view. Press any of its buttons to take over, or **Contents** to go to a step:

<iframe class="kj-walkthrough" src="_static/walkthroughs/cooling-a-plate.html?play&loop&tall=1480" title="Walkthrough: heat lost from a warm plate, in eight steps" loading="lazy" style="width: 100%; height: 820px; border: 1px solid #d9dee4; border-radius: 6px;"></iframe>

Every step was run: the frame shows what kiloJoule gave for the cell at that step. [Walkthroughs](walkthroughs.md) says how one is written.

## What it does

:::{container} kj-topics
- [Units in every number](#units-in-every-number)
  Mixed units convert in the open, and units that don't match are an error.
- [Properties by name](#properties-by-name)
  Fluids, gases, humid air and solids, all asked for the same way.
- [States in a table](#states-in-a-table-cycles-on-a-diagram)
  Two properties fix a state. The table feeds the calculations and the diagrams.
- [Equations solved as written](#equations-solved-as-written)
  Say what's unknown and state the equations.
- [Differential equations](#differential-equations)
  A derivative in an equation, and the solution is a function.
- [Formulas with their sources](#formulas-with-their-ranges-and-sources)
  More than 500 formulas that know their range and where they come from.
- [Uncertainty carried through](#uncertainty-carried-through)
  Each result knows how well it's known, and which of its digits are certain.
- [Designs optimized](#designs-optimized)
  Name a design variable and what to make smallest or largest.
- [Sources cited](#sources-cited)
  The references behind every value a notebook used.
- [Tools for teaching](#tools-for-teaching)
  Student versions, worksheets, rubrics and problem banks from one notebook.
:::

### Units in every number

Every value is a quantity: a number with its units, from the [Pint](https://pint.readthedocs.io) library. Units from different systems go into one calculation, and the conversion is shown as a factor. Units that can't be combined raise an error on the line with the mistake, so they never reach the answer.

```{literalinclude} front/units.py
:language: python
:start-after: "# %% show: units"
```

::::{container} kj-output
```{include} front/out/units.md
```
::::

### Properties by name

Open a substance by its name, then ask for a property with the values you know. The call is the same for every kind of substance.

```{literalinclude} front/properties.py
:language: python
:start-after: "# %% show: setup-properties"
:end-before: "# %% show: properties"
```

```{literalinclude} front/properties.py
:language: python
:start-after: "# %% show: properties"
```

::::{container} kj-output
```{include} front/out/properties.md
```
::::

Every value comes from a public source:

- **Fluids:** 137 fluids from [CoolProp](http://www.coolprop.org)'s equations of state, as liquid, vapor or a mixture of the two, and liquids CoolProp doesn't have, such as glycols and engine oils.
- **Ideal gases:** NASA's fits for more than a thousand gases, with air and the products of combustion among them.
- **Humid air:** the properties a psychrometric chart gives.
- **Solids:** the conductivity, specific heat and density of more than 150 solids, and the emissivity of more than 60 surfaces.
- **Diffusion:** the diffusion coefficients of 64 pairs of gases.

See [Substances](substances.md) and [Heat-transfer properties](heat-transfer-properties.md).

### States in a table, cycles on a diagram

A notebook keeps its states in one table. Give two properties of a state, and `fix` looks up the rest. Here are the four states of a steam power cycle:

```{literalinclude} front/cycle.py
:language: python
:start-after: "# %% show: cycle-states"
:end-before: "# %% show: cycle-efficiency"
```

::::{container} kj-output
```{include} front/out/cycle-states.md
```
::::

The table's columns are the names you calculate with:

```{literalinclude} front/cycle.py
:language: python
:start-after: "# %% show: cycle-efficiency"
:end-before: "# %% show: cycle-diagram"
```

::::{container} kj-output
```{include} front/out/cycle-efficiency.md
```
::::

Its states go onto a property diagram as they are:

```{literalinclude} front/cycle.py
:language: python
:start-after: "# %% show: cycle-diagram"
```

::::{container} kj-output
```{include} front/out/cycle-diagram.md
```
::::

See [State and process tables](tables.md).

### Equations solved as written

Declare what's unknown and state the equations with `==`, in the order you think of them. kiloJoule finds which equations to combine, solves them with algebra where it can and numerically where it can't, and checks the result.

A plate in the sun absorbs 800 W/m². It loses heat to the air by convection and to the sky by radiation, so its temperature is in the equations to the first power and to the fourth. `--solve numeric` asks for a numerical solution; plain `--solve` tries algebra first:

```{literalinclude} front/solve.py
:language: python
:start-after: "# %% show: solve"
:end-before: "# %% show: ode"
```

::::{container} kj-output
```{include} front/out/solve.md
```
::::

Matrix equations, index notation and vector calculus are written the same way. See [Solving equations](solver.md) and [Matrices and vectors](matrices.md).

### Differential equations

An unknown can be a function. Declare it with what it's a function of, write its derivative as `kj.d(T_c)/kj.d(t)`, and give the conditions it meets. kiloJoule solves an equation in symbols when it has such a solution, and shows the steps; otherwise it solves it numerically. Initial-value and boundary-value problems, and systems of equations, are written the same way.

Coffee at 88 °C cools in a 22 °C room:

```{literalinclude} front/solve.py
:language: python
:start-after: "# %% show: ode"
```

::::{container} kj-output
```{include} front/out/ode.md
```
::::

The solved function is used like any other: evaluated at a time, differentiated or integrated. See [Solving equations](solver.md).

### Formulas with their ranges and sources

`kj.formulas` has more than 800 formulas: the laws, definitions and correlations of heat transfer, fluid flow, solid mechanics, thermodynamics and mass transfer. Search by words, and narrow the list by what applies:

```{literalinclude} front/formulas.py
:language: python
:start-after: "# %% show: search-formulas"
:end-before: "# %% show: formulas"
```

::::{container} kj-output
```{include} front/out/search-formulas.md
```
::::

In a calculation, a formula shows as its equation, warns when a value is outside its range, and names its source:

```{literalinclude} front/formulas.py
:language: python
:start-after: "# %% show: formulas"
:end-before: "# %% show: sources"
```

::::{container} kj-output
```{include} front/out/formulas.md
```
::::

See [Formulas](formulas.md), and [Formulas and theory](formulas/index.md) for every formula, with an introduction to each topic and a page for each concept they share.

### Uncertainty carried through

No measured value is exact, and a result is only as good as what went into it. A kiloJoule value carries its uncertainty: you state how well you know a number, or its digits say so, and a property comes with the uncertainty its source reports. Every calculation carries those through, and the solver, the formulas and solved differential equations do too.

Each result has its ±, a 95 % interval, and stops at its second uncertain digit, with the uncertain ones in gray. Here heat is conducted through a stainless steel wall, and the temperatures of its two faces were measured:

```{literalinclude} front/uncertainty.py
:language: python
:start-after: "# %% show: setup-uncertainty"
:end-before: "# %% show: uncertainty"
```

```{literalinclude} front/uncertainty.py
:language: python
:start-after: "# %% show: uncertainty"
:end-before: "# %% show: budget"
```

::::{container} kj-output
```{include} front/out/uncertainty.md
```
::::

The thickness and the temperatures were given with their uncertainties, and the conductivity has the 4 % its source reports. A result can say what its uncertainty comes from:

```{literalinclude} front/uncertainty.py
:language: python
:start-after: "# %% show: budget"
```

::::{container} kj-output
```{include} front/out/budget.md
```
::::

Nearly two thirds of it is the two temperature readings: each is good to 0.1 °C, but they are only 2.5 °C apart. A better thermometer would improve this result more than a better value of the conductivity. See [Uncertainty](uncertainty.md), and [How uncertainty is calculated](uncertainty-theory.md) for the method and its references.

### Designs optimized

Name a design variable and the result to make smallest or largest. kiloJoule searches for the best value, with calculus when the problem allows it, and shows how it got there. This is the thickness of insulation that costs least over ten years, counting the insulation and the heat lost through it:

```{literalinclude} front/optimize.py
:language: python
:start-after: "# %% show: optimize"
```

::::{container} kj-output
```{include} front/out/optimize.md
```
::::

It can also aim at a target value, or trade one goal off against another. See [Optimizing a design](optimizer.md).

### Sources cited

A result is only as trustworthy as the data behind it, and a report has to say where its values came from. kiloJoule records the source of every property and formula as it's used, and `kj.Sources()` at the end of a notebook lists them, each with what it was used for, along with the software and its versions. After the formula example above:

```{literalinclude} front/formulas.py
:language: python
:start-after: "# %% show: sources"
```

::::{container} kj-output
```{include} front/out/sources.md
```
::::

See [Sources](sources.md).

### Figures in one style

`kj.figures` draws schematics in one style: cut solids by material, fluids, arrows for heat and for flow, dimensions, and labels that take their values from the calculation. See [Figures](figures.md).

:::{container} kj-picture
![The figure style's arrows, materials, fluids, labels and plot colors](_static/figures/style-card.svg)
:::

### Tools for teaching

kiloJoule is made for courses as well as for calculations. The solution notebook is the one source for what a class needs:

- **Student versions and worksheets.** The notebook and the printed worksheet a student gets are made from the solution, with the cells you marked ([Student versions](assignments.md)).
- **Rubrics.** Points are written beside the steps they grade, and the score sheet fills in the points for correct answers ([Grading rubrics](rubrics.md), [Grading from a folder](grading.md)).
- **Problem banks.** Problems are kept with their topics and history, and a problem can go out with different numbers for each student ([Problem banks](problems.md)).
- **Course files.** Students get the course's files with git and one command, and check their homework before turning it in ([Course files](course-files.md), [Checking and turning in homework](homework.md)).

### In VS Code and JupyterLab

kiloJoule's extensions for VS Code and JupyterLab search the formulas beside the notebook and insert the one you pick, with each argument a part to fill in and Tab to go to the next. They have more than 20 snippets to start from, for plots, property diagrams, tables, and solver and optimizer cells, a gallery of parts for schematics and cycle diagrams, a list of every substance and material to look up a state of, and steps that check a homework notebook's answers and make the files to turn in. See [The VS Code extension](editor.md) and [The JupyterLab extension](jupyterlab.md).

:::{container} kj-picture
![The Formulas view beside a notebook in VS Code: a search for "cylinder cross flow", and the Churchill-Bernstein correlation inserted and calculated](../vscode/images/formulas.png)
:::

JupyterLab's comes with kiloJoule: `pip install kilojoule` puts it in JupyterLab 4 and Jupyter Notebook 7, with nothing more to install. Its formulas and snippets are in [the site that runs in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb) too: click **kJ** at the right.

:::{container} kj-picture
![The Formulas view beside a notebook in JupyterLab: the same search, and the Churchill-Bernstein correlation inserted and calculated to a Nusselt number of 46.98](../jupyterlab/images/formulas.png)
:::

## Get started

To try kiloJoule with nothing to install, [open it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb). Python itself runs in the page, so the first cell takes about a minute, and the notebooks there are yours to change. See [In a browser](lite.md) for what works there.

To use it for your own work, install it. kiloJoule needs Python 3.14 or later.

```bash
pip install kilojoule
```

[Installing kiloJoule](install.md) has the steps for a computer with no Python on it yet, and says what the optional features need.

In a Jupyter notebook, in JupyterLab, VS Code or any other editor, start with:

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo")
```

`setup` takes a preset, such as `"thermo"`, `"heat transfer"`, `"fluids"` or `"humid air"`, that chooses the units and the columns of the states table. Then write a `%%kilojoule` cell like the ones above. `%%kj` is a short form of the same thing. [Your first notebook](first-notebook.md) works one small problem from an empty notebook to a finished one. [Setting up a notebook](setup.md) and [Calculations with `%%kilojoule`](calculations.md) then say what each part does.

kiloJoule is free and open source, under the MIT license. Its code is on [GitHub](https://github.com/johnfmaddox/kilojoule), where questions and bug reports are welcome.

## Guides

```{toctree}
:maxdepth: 1
:caption: Start here

Installing kiloJoule <install>
Your first notebook <first-notebook>
Setting up a notebook <setup>
Calculations with %%kilojoule <calculations>
Units and quantities <units>
Uncertainty <uncertainty>
Names and symbols <names>
Nomenclature <nomenclature>
Equations and text <equations>
```

```{toctree}
:maxdepth: 1
:caption: Calculating

State and process tables <tables>
Solving equations <solver>
Matrices and vectors <matrices>
Optimizing a design <optimizer>
Formulas <formulas>
Conduction on a grid <conduction>
Radiation in an enclosure <radiation>
Heat exchangers <exchangers>
Compressors, turbines, pumps and other devices <devices>
Flow fields and potential flow <flow>
Compressible flow <compressible>
Pipe systems <pipes>
Open channels <channels>
Liquids that aren't Newtonian <rheology>
The velocity near a wall <wall>
Dimensional analysis <dimensional>
Stress and strain at a point <stress>
Properties of sections <sections>
Beams <beams>
Sources <sources>
How uncertainty is calculated <uncertainty-theory>
Uncertainty data <uncertainty-data>
Figures <figures>
Styles by role <styles>
```

```{toctree}
:maxdepth: 1
:caption: Formulas and theory

Overview <formulas/index>
Thermodynamics <formulas/thermo>
Fluid mechanics <formulas/fluids>
Heat transfer <formulas/heat_transfer>
Mass transfer <formulas/mass_transfer>
Solid mechanics <formulas/solids>
Concepts <formulas/concepts/index>
Textbooks <formulas/textbooks>
```

```{toctree}
:maxdepth: 1
:caption: Properties

Substances <substances>
Humid air <humid-air>
Property diagrams <property-diagrams>
Heat-transfer properties <heat-transfer-properties>
Combustion tables <combustion-tables>
Property conventions <conventions>
Property names <property-names>
```

```{toctree}
:maxdepth: 1
:caption: Teaching a course

Student versions <assignments>
Grading rubrics <rubrics>
Grading from a folder <grading>
Problem banks <problems>
Conceptual questions <questions>
Walkthroughs <walkthroughs>
Course files <course-files>
Checking and turning in homework <homework>
```

```{toctree}
:maxdepth: 1
:caption: Setting up

VS Code extension <editor>
VS Code tour <vscode-tour>
JupyterLab extension <jupyterlab>
In a browser <lite>
The kilojoule command <command-line>
Settings files <settings>
Exporting a notebook <exporting>
Migrating notebooks <migrating>
```

```{toctree}
:maxdepth: 1
:caption: Reference

Reference <reference/index>
Changelog <changelog>
```

```{toctree}
:maxdepth: 1
:caption: Project

Authors <authors>
License <license>
```
