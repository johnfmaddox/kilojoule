---
title: Glossary
---

# Glossary

:::{container} kj-lead
The words these pages use for kiloJoule's own parts, and for the ideas every calculation shares, each in a sentence or two. The guides and the reference link here the first time a section uses one of them.
:::

The physics has pages of its own: see [Concepts](formulas/concepts/index.md) for terms such as the Reynolds number, enthalpy or a boundary layer.

## Calculations

### Notebook
<!-- kj:terms Jupyter notebook -->

A document made of cells, some holding text and some holding code, in which each code cell shows what it gives right under it. kiloJoule is written for Jupyter notebooks, which open in JupyterLab, VS Code and other programs. See [Installing kiloJoule](install.md).

### Cell
<!-- kj:terms -->

One block of a notebook. A code cell runs when you press Shift+Enter, and what it shows appears below it. A cell whose first line is `%%kilojoule` is one kiloJoule shows the work of. See [Calculations with `%%kilojoule`](calculations.md).

### Cell magic
<!-- kj:terms cell magic, magic line -->

A first line that starts with `%%` and changes how the rest of the cell is run. `%%kilojoule`, or `%%kj` for short, has each line of the cell shown as a worked calculation. See [Calculations with `%%kilojoule`](calculations.md).

### Preset
<!-- kj:terms preset -->

The first argument of `kj.setup`, such as `"thermo"` or `"heat transfer"`. It names the subject a notebook is about, and with that the units values are shown in and the columns of the states table. See [Setting up a notebook](setup.md#presets).

### Marker
<!-- kj:terms markers -->

A comment that starts with a bracket, `#[...]`, at the end of a line or just above it. It changes how that one line is shown: boxed, hidden, with more digits, or as a step of a walkthrough. See [Markers](calculations.md#markers).

### Symbol
<!-- kj:terms -->

The letter a quantity goes by in an equation, such as $T$ for temperature or $\dot{m}$ for a mass flow rate. kiloJoule makes the symbol from the name you type: `mdot_1` is shown as $\dot{m}_ 1$. See [Names and symbols](names.md).

### Nomenclature
<!-- kj:terms nomenclature -->

The list of which symbol stands for which quantity. Textbooks differ, so a course can set its own. See [Nomenclature](nomenclature.md).

### Significant figures
<!-- kj:terms significant figures, significant digits -->

The digits of a number that carry meaning. Writing 2.50 m claims more than writing 2.5 m. kiloJoule shows a result to the digits its uncertainty supports, with the uncertain ones in gray. See [Showing it](uncertainty.md#showing-it).

### Settings file
<!-- kj:terms settings file -->

A file named `kilojoule.toml` in a notebook's folder, or a folder above it, that holds the settings for every notebook under it: units, symbols and the look of the output. See [Settings files](settings.md).

## Units

### Quantity
<!-- kj:terms quantity -->

A number together with its units, such as 25 °C or 3.2 kJ/kg. Every value in a kiloJoule calculation is a quantity, so the units go through the arithmetic with the number. See [Units and quantities](units.md).

### Unit
<!-- kj:terms -->

The standard amount a quantity is counted in: a meter, a second, a kilojoule. The same quantity can be written in different units, as 1 inch is 25.4 mm. See [Units and quantities](units.md).

### Dimension
<!-- kj:terms dimensionality, dimensionally consistent -->

What kind of thing a quantity measures, whatever its units: length, mass, time, temperature. A speed has the dimensions of length over time in any unit system. Two quantities can be added only if their dimensions are the same, which is the check that catches a wrong equation. See [Calculating](units.md#calculating).

### Unit system
<!-- kj:terms unit system, system of units -->

A set of units that go together. SI uses pascals and joules. kSI is SI in the sizes thermodynamics tables use: kPa, kJ and kJ/kg. USCS, the United States customary system, uses psi and Btu. A notebook shows its results in one system, whatever units its values were given in. See [Units and temperature](setup.md#units-and-temperature).

### Conversion factor
<!-- kj:terms conversion factor -->

A ratio of two equal amounts in different units, such as 1 kJ per 1000 J. Multiplying by it changes the units and not the amount. kiloJoule shows each one it uses, so a conversion is never hidden. See [Converting](units.md#converting).

### Absolute temperature
<!-- kj:terms absolute temperature -->

A temperature measured from absolute zero, in kelvin or degrees Rankine. Formulas that multiply or divide by a temperature need it: twice 20 °C isn't 40 °C, but twice 293.15 K is 586.3 K. See [Temperatures](units.md#temperatures).

### Temperature difference
<!-- kj:terms temperature difference -->

The size of the step between two temperatures. A difference converts differently from a temperature: 25 °C is 298.15 K, but a rise of 25 °C is a rise of 25 K. kiloJoule keeps the two apart. See [Temperatures](units.md#temperatures).

## Uncertainty

### Uncertainty
<!-- kj:terms -->

How far a value might be from the true one. A length measured with a ruler as 2.5 m might be off by a few centimeters, and any result calculated from it inherits that doubt. In kiloJoule a value's ± is the interval that holds the true value 95 times in 100. See [Uncertainty](uncertainty.md).

### Standard uncertainty
<!-- kj:terms standard uncertainty -->

An uncertainty stated as one standard deviation: the typical scatter of repeated readings. It is smaller than the ± kiloJoule shows, which is 1.96 times as large. See [A value and its uncertainty](uncertainty.md#a-value-and-its-uncertainty).

### Expanded uncertainty
<!-- kj:terms expanded uncertainty -->

A standard uncertainty multiplied up to cover a stated share of cases. kiloJoule's ± is an expanded uncertainty that covers 95 %. See [How uncertainty is calculated](uncertainty-theory.md).

### Relative uncertainty
<!-- kj:terms relative uncertainty -->

An uncertainty as a fraction of its value: ±0.05 m on 2.5 m is 2 %. It lets you compare how well two different quantities are known.

### Propagation of uncertainty
<!-- kj:terms propagation of uncertainty, law of propagation -->

Working out the uncertainty of a result from the uncertainties of what went into it. Each input's uncertainty is scaled by how strongly the result depends on that input, and the pieces are combined. See [How it's carried](uncertainty.md#how-its-carried).

### Uncertainty budget
<!-- kj:terms uncertainty budget -->

A table of where a result's uncertainty comes from: each cause, and the share of the total it accounts for. It shows which measurement is worth improving. See [Properties](uncertainty.md#properties).

### Monte Carlo
<!-- kj:terms Monte Carlo -->

Finding a result's uncertainty by trial: the calculation is run thousands of times with each input drawn at random from its range, and the spread of the answers is the uncertainty. It holds where the usual estimate is poor. See [Monte Carlo](uncertainty.md#monte-carlo).

### Exact value
<!-- kj:terms exact value -->

A value with no uncertainty: a count, a defined constant, or a number typed without a decimal point. See [A value and its uncertainty](uncertainty.md#a-value-and-its-uncertainty).

## Solving

### Unknown
<!-- kj:terms unknowns -->

A quantity whose value isn't given and is to be found from the equations. Declare one with `Unknown("degC")`, naming the units to report it in. See [Solving equations](solver.md).

### Solver
<!-- kj:terms -->

The part of kiloJoule that finds the unknowns. It works out which equations to combine, solves them, and checks the answer against the equations as you wrote them. See [Solving equations](solver.md).

### Symbolic solution
<!-- kj:terms symbolic solution, solved in symbols, symbolically -->

A solution found by algebra or calculus, as a formula, before any numbers go in. It shows how the answer depends on each input. See [How it solves](solver.md#how-it-solves).

### Numerical solution
<!-- kj:terms numerical solution, numerically -->

A solution found by trying values and improving them until the equations hold, for equations algebra can't rearrange. It gives numbers, not a formula. See [How it solves](solver.md#how-it-solves).

### Independent variable
<!-- kj:terms independent variable -->

The quantity a function depends on, such as time or position. In a derivative or an integral, `t`, `x`, `y`, `z` and `r` are variables [without being declared](solver.md#variables-without-a-declaration). Declare any other with `kj.Variable("s")`. See [Differential equations](solver.md#differential-equations).

### Differential equation
<!-- kj:terms differential equation, ordinary differential equation -->

An equation that contains the rate of change of its unknown, such as a cooling rate that depends on the temperature. Its solution is a function, not a number. See [Differential equations](solver.md#differential-equations).

### Partial differential equation
<!-- kj:terms partial differential equation -->

A differential equation whose unknown depends on more than one variable, such as a temperature that varies with both position and time. See [Partial differential equations](solver.md#partial-differential-equations).

### Initial condition
<!-- kj:terms initial condition -->

The value of an unknown function at the starting time, which picks one solution of a differential equation out of the many it has. See [What a condition says](solver.md#what-a-condition-says).

### Boundary condition
<!-- kj:terms boundary condition -->

What is known at the edge of the region a differential equation holds over: a wall's temperature, or the heat crossing it. See [What a condition says](solver.md#what-a-condition-says).

### Initial-value problem
<!-- kj:terms initial-value problem, initial value problem -->

A differential equation with all of its conditions given at one point, usually the starting time.

### Boundary-value problem
<!-- kj:terms boundary-value problem, boundary value problem -->

A differential equation with conditions given at two or more points, such as the two faces of a wall.

### Integral equation
<!-- kj:terms integral equation -->

An equation with its unknown inside an integral. See [Integral equations](solver.md#integral-equations).

### Design variable
<!-- kj:terms design variable -->

A quantity you are free to choose, such as an insulation thickness. The optimizer tries values of it to make a result smallest, largest or closest to a target. See [Design variables](optimizer.md#design-variables).

### Least squares
<!-- kj:terms least squares -->

Choosing unknowns so that a model comes as close as it can to a set of measurements: the values that make the sum of the squared differences smallest. See [Fitting unknowns to measurements](solver.md#fitting-unknowns-to-measurements).

## Properties and formulas

### Substance
<!-- kj:terms substance -->

A material whose properties kiloJoule can look up: a fluid such as water, a gas such as air, a solid such as copper. See [Substances](substances.md).

### Property
<!-- kj:terms -->

A characteristic of a substance that has a value at a given state, such as its density or its thermal conductivity. See [Substances](substances.md).

### State
<!-- kj:terms -->

The condition a substance is in, fixed by its properties. For a simple substance two independent properties, such as temperature and pressure, fix all the others. See [State and process tables](tables.md).

### States table
<!-- kj:terms states table, state table -->

The table a notebook keeps its states in: a row for each state and a column for each property. Its entries are the names you calculate with, such as `h[1]`. See [State and process tables](tables.md).

### Processes table
<!-- kj:terms processes table, process table -->

The table of what happens between states: the heat and work of each process. See [Processes](tables.md#processes).

### Real fluid
<!-- kj:terms real fluid -->

A fluid described by an equation of state fitted to measurements, which holds for its liquid, its vapor and mixtures of the two. Contrast an ideal gas, whose simpler equation holds at low pressure. See [Substances](substances.md).

### Property diagram
<!-- kj:terms property diagram -->

A plot with one property on each axis, such as temperature against entropy, on which the states of a cycle are points and its processes are lines. See [Property diagrams](property-diagrams.md).

### Formula
<!-- kj:terms -->

An equation from the library: a law, a definition or a correlation, with the range it holds over and the source it comes from. See [Formulas](formulas.md).

### Formula set
<!-- kj:terms formula set -->

A folder of formulas on one subject, such as heat transfer. kiloJoule has one for each subject it covers, and a course can add its own. See [Adding formulas](formulas.md#adding-formulas).

## Teaching

### Solution notebook
<!-- kj:terms solution notebook -->

The instructor's worked solution to a problem. The student version, the worksheet and the rubric are made from it. See [kiloJoule for instructors](instructors.md).

### Student version
<!-- kj:terms student version -->

The copy of a problem students get: the statement and the cells the instructor marked, with places for the answers. See [Student versions](assignments.md).

### Worksheet
<!-- kj:terms worksheet -->

A printable copy of a problem, with a page of space for each part's hand work. See [The worksheet](assignments.md#the-worksheet).

### Rubric
<!-- kj:terms rubric -->

The list of what a problem's points are given for, step by step. See [Grading rubrics](rubrics.md).

### Problem bank
<!-- kj:terms problem bank -->

A folder of problems that can be searched and drawn from, each with a permanent ID. See [Problem banks](problems.md).

### Walkthrough
<!-- kj:terms walkthrough -->

A solution played a step at a time, each step adding lines to the cell and showing what they give. See [Walkthroughs](walkthroughs.md).

### Snippet
<!-- kj:terms snippet -->

A ready-made piece of a notebook to start from, such as a property diagram or a solver cell, inserted from the editor extension. See [The VS Code extension](editor.md#starting-from-a-snippet).
