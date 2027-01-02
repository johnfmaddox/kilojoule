---
title: A tour of kiloJoule
---

# A tour of kiloJoule

:::{container} kj-lead
The [front page](index.md) shows what every calculation gets: its work shown, its units checked, its uncertainty carried and its equations solved. This page goes on from there, through the property data, the tables and diagrams, the formulas, the optimizer and the tools around a notebook. Every example here was run, and shows what kiloJoule gave.
:::

:::{container} kj-topics
- [Properties by name](#properties-by-name)
  Fluids, gases, humid air and solids, all asked for the same way.
- [States in a table](#states-in-a-table-cycles-on-a-diagram)
  Two properties fix a state. The table feeds the calculations and the diagrams.
- [Formulas with their sources](#formulas-with-their-ranges-and-sources)
  More than 800 formulas that know their range and where they come from.
- [Designs optimized](#designs-optimized)
  Name a design variable and what to make smallest or largest.
- [Sources cited](#sources-cited)
  The references behind every value a notebook used.
- [Figures in one style](#figures-in-one-style)
  Schematics whose labels take their values from the calculation.
- [Tools for teaching](#tools-for-teaching)
  Student versions, worksheets, rubrics and problem banks from one notebook.
- [In VS Code and JupyterLab](#in-vs-code-and-jupyterlab)
  Search the formulas beside the notebook and insert the one you pick.
:::

## A property in a calculation

Steam enters a turbine at 400 °C and 3 MPa, and leaves at 10 kPa. A notebook starts with three lines, then says what's known:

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


## Properties by name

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

## States in a table, cycles on a diagram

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

## Formulas with their ranges and sources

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

## Designs optimized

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

## Sources cited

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

## Figures in one style

`kj.figures` draws schematics in one style: cut solids by material, fluids, arrows for heat and for flow, dimensions, and labels that take their values from the calculation. See [Figures](figures.md).

:::{container} kj-picture
![The figure style's arrows, materials, fluids, labels and plot colors](_static/figures/style-card.svg)
:::

## Tools for teaching

kiloJoule is made for courses as well as for calculations. The solution notebook is the one source for what a class needs:

- **Student versions and worksheets.** The notebook and the printed worksheet a student gets are made from the solution, with the cells you marked ([Student versions](assignments.md)).
- **Rubrics.** Points are written beside the steps they grade, and the score sheet fills in the points for correct answers ([Grading rubrics](rubrics.md), [Grading from a folder](grading.md)).
- **Problem banks.** Problems are kept with their topics and history, and a problem can go out with different numbers for each student ([Problem banks](problems.md)).
- **Course files.** Students get the course's files with git and one command, and check their homework before turning it in ([Course files](course-files.md), [Checking and turning in homework](homework.md)).

## In VS Code and JupyterLab

kiloJoule's extensions for VS Code and JupyterLab search the formulas beside the notebook and insert the one you pick, with each argument a part to fill in and Tab to go to the next. They have more than 20 snippets to start from, for plots, property diagrams, tables, and solver and optimizer cells, a gallery of parts for schematics and cycle diagrams, a list of every substance and material to look up a state of, and steps that check a homework notebook's answers and make the files to turn in. See [The VS Code extension](editor.md) and [The JupyterLab extension](jupyterlab.md).

:::{container} kj-picture
![The Formulas view beside a notebook in VS Code: a search for "cylinder cross flow", and the Churchill-Bernstein correlation inserted and calculated](../vscode/images/formulas.png)
:::

JupyterLab's comes with kiloJoule: `pip install kilojoule` puts it in JupyterLab 4 and Jupyter Notebook 7, with nothing more to install. Its formulas and snippets are in [the site that runs in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb) too: click **kJ** at the right.

:::{container} kj-picture
![The Formulas view beside a notebook in JupyterLab: the same search, and the Churchill-Bernstein correlation inserted and calculated to a Nusselt number of 46.98](../jupyterlab/images/formulas.png)
:::

## From here

- [Where to start](start.md) has a short reading path for students, instructors, engineers, newcomers and researchers.
- [Your first notebook](first-notebook.md) works one small problem from an empty notebook to a finished one.
- [Try it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb) with nothing to install.
