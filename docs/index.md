---
hide-toc: true
---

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

:::{container} kj-lead kj-center kj-landing
Write an engineering calculation as ordinary Python in a Jupyter notebook. kiloJoule shows it the way you'd write it out by hand: the equation, the numbers with their units, and the result.
:::

:::{container} kj-links kj-center
[Get started](#get-started) [Try it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb) [For instructors](instructors.md) [Source on GitHub](https://github.com/johnfmaddox/kilojoule)
:::

A car of 1,500 kg moving at 65 mph brakes to a stop in 45 m. How much energy do the brakes take away, and what is the average force?

::::::{container} kj-pair
:::::{container} kj-code
```{literalinclude} front/hero.py
:language: python
:start-after: "# %% show: hero"
```
:::::
:::::{container} kj-output
```{include} front/out/hero.md
```
:::::
::::::

The cell on the left is the whole solution. Nothing is typed twice, so the numbers a reader sees are the numbers that were calculated: change a value, run the notebook again, and the write-up follows.

## What every calculation gets

Four things hold for any calculation, whatever the subject. They are what kiloJoule is for, and the place to start whether your work is a homework problem, a lab report, a design study or a thesis. [The ideas behind a calculation](ideas.md) introduces each of them from the beginning.

:::{container} kj-topics kj-four
- [Its work is shown](#its-work-is-shown)
  The equation in symbols, then with its numbers, then the result.
- [Its units are checked](#units-in-every-number)
  Mixed units convert in the open, and units that don't agree are an error.
- [Its uncertainty is carried](#uncertainty-carried-through)
  Each result knows how well it's known, and which of its digits mean something.
- [Its equations are solved](#equations-solved-as-written)
  Say what's unknown and state the equations, algebraic or differential.
:::

### Its work is shown

The example above is the whole idea. Each line of a `%%kilojoule` cell is shown three ways: the equation in symbols, the same equation with the numbers and units that went into it, and the result. That is the layout a hand calculation is taught in, and the one a grader or a reviewer expects to check.

The names you type become the symbols you'd write: `KE` stays KE, `Wdot_t` is shown as $\dot{W}_ t$ and `eta_c` as $\eta_c$. A unit conversion is shown as the factor it is, so nobody has to take it on trust. See [Calculations with `%%kilojoule`](calculations.md) and [Names and symbols](names.md).

### Units in every number

Every value is a quantity: a number with its units. Units from different systems go into one calculation, and the conversion is shown as a factor. Units that can't be combined, such as a length added to a time, raise an error on the line with the mistake, so they never reach the answer.

Water flows at 8 ft/s in a pipe 0.75 inch across. The flow rate in liters per minute:

::::::{container} kj-pair
:::::{container} kj-code
```{literalinclude} front/units.py
:language: python
:start-after: "# %% show: units"
```
:::::
:::::{container} kj-output
```{include} front/out/units.md
```
:::::
::::::

See [Units and quantities](units.md).

### Uncertainty carried through

No measured value is exact, and a result is only as good as what went into it. A kiloJoule value carries its uncertainty: you state how well you know a number, or its digits say so, and a property comes with the uncertainty its source reports. Every calculation carries those through.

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

A result can say what its uncertainty comes from:

```{literalinclude} front/uncertainty.py
:language: python
:start-after: "# %% show: budget"
```

::::{container} kj-output
```{include} front/out/budget.md
```
::::

Nearly two thirds of it is the two temperature readings: each is good to 0.1 °C, but they are only 2.5 °C apart. A better thermometer would improve this result more than a better value of the conductivity. See [Uncertainty](uncertainty.md), and [How uncertainty is calculated](uncertainty-theory.md) for the method and its references.

### Equations solved as written

Declare what's unknown and state the equations with `==`, in the order you think of them. kiloJoule finds which equations to combine, solves them with algebra where it can and numerically where it can't, and checks the result.

A plate in the sun absorbs 800 W/m². It loses heat to the air by convection and to the sky by radiation, so its temperature is in the equations to the first power and to the fourth:

```{literalinclude} front/solve.py
:language: python
:start-after: "# %% show: solve"
:end-before: "# %% show: ode"
```

::::{container} kj-output
```{include} front/out/solve.md
```
::::

An unknown can also be a function. Declare it with what it's a function of, write its derivative as `kj.d(T_c)/kj.d(t)`, and give the conditions it meets. Where an equation has a solution in symbols, kiloJoule finds it and shows the steps. Coffee at 88 °C cools in a 22 °C room:

```{literalinclude} front/solve.py
:language: python
:start-after: "# %% show: ode"
```

::::{container} kj-output
```{include} front/out/ode.md
```
::::

Boundary-value problems, systems of equations, integrals, fields that vary in space and time, and matrix equations are written the same way. See [Solving equations](solver.md) and [Matrices and vectors](matrices.md).

## Where to start

kiloJoule is written for students in an undergraduate engineering course, and it is meant to be useful well past one. Pick the line that fits you. Each leads to a short reading path on [Where to start](start.md).

:::{container} kj-paths kj-four
- **Students**
  Your course uses kiloJoule, or you want your homework to read like a worked example.
  [Start as a student](start.md#students)
- **Engineers and scientists**
  Calculations you can hand to a reviewer: units checked, sources cited, and a report made from the code that ran.
  [Start as a professional](start.md#engineers-and-scientists)
- **New to engineering**
  You know some Python, and the subject is new. Every formula comes with the idea behind it.
  [Start from the ideas](start.md#new-to-engineering)
- **Graduate students and researchers**
  Differential and integral equations solved with their steps, index notation, and uncertainty by Monte Carlo.
  [Start with the advanced tools](start.md#graduate-students-and-researchers)
:::

:::{container} kj-band
**Teaching a course?** kiloJoule began in thermodynamics and heat transfer classrooms, and it comes with the tools to run one: student versions, worksheets, rubrics, problem banks, exams with different numbers for each student, and step-by-step walkthroughs, all made from the solution notebook. [See kiloJoule for instructors](instructors.md)
:::

## The subjects it knows

The four features above belong to no one subject. On top of them kiloJoule has the property data, the formulas and the tools of the thermal and fluid sciences, of solid mechanics and of dynamics, each formula with the range it holds over and the source it comes from. More branches of engineering are being added.

:::{container} kj-topics
- [Thermodynamics](formulas/thermo.md)
  Properties of 137 fluids and more than a thousand gases, states in a table, cycles on a diagram, mixtures and combustion.
- [Fluid mechanics](formulas/fluids.md)
  Pipe systems and pumps, open channels, compressible flow, potential flow, and dimensional analysis.
- [Heat transfer](formulas/heat_transfer.md)
  Conduction, convection and radiation, heat exchangers, fins, and transient conduction solved exactly or on a grid.
- [Mass transfer](formulas/mass_transfer.md)
  Diffusion and convective mass transfer, with diffusion coefficients for 64 pairs of gases.
- [Solid mechanics](formulas/solids.md)
  Stress and strain at a point, the properties of a section, beams on any supports, torsion, columns, and when a part yields or fatigues.
- [Dynamics](formulas/dynamics.md)
  The motion of a particle along a line and on a curved path, projectiles, relative motion, and particles tied together by a rope.
:::

Each subject has an introduction to its physics, a page for every topic with a worked example, and a page for each concept the formulas share, so a formula you meet in a notebook leads back to the idea behind it. See [Formulas and theory](formulas/index.md).

A steam power cycle, from four states in a table to its efficiency and its diagram:

```{literalinclude} front/cycle.py
:language: python
:start-after: "# %% show: cycle-diagram"
```

::::{container} kj-output
```{include} front/out/cycle-diagram.md
```
::::

[A tour of kiloJoule](tour.md#states-in-a-table-cycles-on-a-diagram) builds this cycle line by line.

## Watch a solution develop

A solution rarely starts at its first line. This one starts from what's asked, the heat a warm plate loses to a breeze, and works back to what's known. Each step adds lines to the cell, and kiloJoule shows what is still unknown until the last pieces go in. It plays by itself while it's in view. Press any of its buttons to take over, or **Contents** to go to a step:

<iframe class="kj-walkthrough" src="_static/walkthroughs/cooling-a-plate.html?play&loop&tall=1480" title="Walkthrough: heat lost from a warm plate, in eight steps" loading="lazy" style="width: 100%; height: 820px; border: 1px solid #d9dee4; border-radius: 6px;"></iframe>

Every step was run: the frame shows what kiloJoule gave for the cell at that step. [Walkthroughs](walkthroughs.md) says how one is written.

## More of what it does

[A tour of kiloJoule](tour.md) shows each of these with an example that was run.

:::{container} kj-topics
- [Properties by name](tour.md#properties-by-name)
  Fluids, gases, humid air and solids, all asked for the same way.
- [States in a table](tour.md#states-in-a-table-cycles-on-a-diagram)
  Two properties fix a state. The table feeds the calculations and the diagrams.
- [Formulas with their sources](tour.md#formulas-with-their-ranges-and-sources)
  More than 800 formulas that know their range and where they come from.
- [Designs optimized](tour.md#designs-optimized)
  Name a design variable and what to make smallest or largest.
- [Sources cited](tour.md#sources-cited)
  The references behind every value a notebook used.
- [Figures in one style](tour.md#figures-in-one-style)
  Schematics whose labels take their values from the calculation.
- [Reports from the notebook](exporting.md)
  A PDF or a web page in one line, with the code shown or left out.
- [In VS Code and JupyterLab](tour.md#in-vs-code-and-jupyterlab)
  Search the formulas beside the notebook and insert the one you pick.
:::

## Good practice, built in

A calculation that someone else has to check, grade or build on needs more than the right number. kiloJoule does on every line what a careful engineer does by hand:

- **Every step shows its work.** The equation in symbols, then the numbers that went into it with their units, then the result ([Calculations](calculations.md)).
- **Units are checked.** Every number has its units, a conversion is shown as the factor it is, and units that don't agree stop the calculation on the line with the mistake ([Units](units.md)).
- **Digits mean something.** Each value carries its uncertainty, so a result is shown to the figures that mean something, and it can say where its uncertainty comes from ([Uncertainty](uncertainty.md)).
- **Every value has a source.** Properties and formulas come from published references, and the notebook lists the ones it used ([Sources](sources.md)).
- **Formulas stay in their range.** A correlation used outside the conditions it was fitted for gives a warning, and so does a property outside what its data covers ([Formulas](formulas.md)).
- **Results are checked.** The solver tests its answer against your equations, and an equation that should hold and doesn't shows the difference ([Solving equations](solver.md)).
- **The report comes from the calculation.** One line turns the notebook into a PDF or a web page. The report is made from the code that ran, so it can't disagree with the numbers ([Exporting](exporting.md)).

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

`setup` takes a preset, such as `"thermo"`, `"heat transfer"`, `"fluids"` or `"humid air"`, that chooses the units and the columns of the states table. Then write a `%%kilojoule` cell like the ones above. `%%kj` is a short form of the same thing. [Your first notebook](first-notebook.md) works one small problem from an empty notebook to a finished one, and [Where to start](start.md) says what to read after it.

kiloJoule is free and open source, under the MIT license. Its code is on [GitHub](https://github.com/johnfmaddox/kilojoule), where questions and bug reports are welcome.

```{toctree}
:maxdepth: 1
:caption: Start here

Where to start <start>
A tour of kiloJoule <tour>
Installing kiloJoule <install>
Your first notebook <first-notebook>
kiloJoule for instructors <instructors>
```

```{toctree}
:maxdepth: 1
:caption: Every calculation

The ideas behind a calculation <ideas>
Setting up a notebook <setup>
Calculations with %%kilojoule <calculations>
Units and quantities <units>
Uncertainty <uncertainty>
Solving equations <solver>
Names and symbols <names>
Nomenclature <nomenclature>
Equations and text <equations>
Sources <sources>
Exporting a notebook <exporting>
```

```{toctree}
:maxdepth: 1
:caption: More mathematics

Matrices and vectors <matrices>
Optimizing a design <optimizer>
Dimensional analysis <dimensional>
How uncertainty is calculated <uncertainty-theory>
Uncertainty data <uncertainty-data>
```

```{toctree}
:maxdepth: 1
:caption: Properties

Properties of substances <properties>
Substances <substances>
State and process tables <tables>
Property diagrams <property-diagrams>
Humid air <humid-air>
Heat-transfer properties <heat-transfer-properties>
Combustion tables <combustion-tables>
Property conventions <conventions>
Property names <property-names>
```

```{toctree}
:maxdepth: 1
:caption: Thermal and fluid tools

Choosing a tool <tools>
Formulas <formulas>
Compressors, turbines, pumps and other devices <devices>
Heat exchangers <exchangers>
Conduction on a grid <conduction>
Radiation in an enclosure <radiation>
Pipe systems <pipes>
Open channels <channels>
Compressible flow <compressible>
Flow fields and potential flow <flow>
Liquids that aren't Newtonian <rheology>
The velocity near a wall <wall>
```

```{toctree}
:maxdepth: 1
:caption: Solid mechanics tools

Stress and strain at a point <stress>
Properties of sections <sections>
Beams <beams>
Columns <columns>
```

```{toctree}
:maxdepth: 1
:caption: Dynamics tools

Particles in motion <dynamics>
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
Dynamics <formulas/dynamics>
Concepts <formulas/concepts/index>
Textbooks <formulas/textbooks>
```

```{toctree}
:maxdepth: 1
:caption: Figures

Figures <figures>
Styles by role <styles>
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
Migrating notebooks <migrating>
```

```{toctree}
:maxdepth: 1
:caption: Reference

Reference <reference/index>
Glossary <glossary>
Changelog <changelog>
```

```{toctree}
:maxdepth: 1
:caption: Project

Authors <authors>
License <license>
```
