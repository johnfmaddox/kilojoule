---
title: Where to start
---

# Where to start

:::{container} kj-lead
kiloJoule is one library with several kinds of reader. Find the heading that fits you and follow its steps in order. Each is a short path through the guides, and every path begins with the same four ideas: a calculation shows its work, checks its units, carries its uncertainty and solves its equations.
:::

:::{container} kj-paths
- **Students**
  Your course uses kiloJoule, or you want your homework to read like a worked example.
  [Go to the path](#students)
- **Instructors**
  You teach a course and want its assignments, rubrics and exams to come from one notebook.
  [Go to the path](#instructors)
- **Engineers and scientists**
  You need calculations that stand up to a review.
  [Go to the path](#engineers-and-scientists)
- **New to engineering**
  You have a technical background, and the subject is new.
  [Go to the path](#new-to-engineering)
- **Graduate students and researchers**
  Your problems are differential equations, integrals and fields.
  [Go to the path](#graduate-students-and-researchers)
:::

If you would rather look before you read, [A tour of kiloJoule](tour.md) shows what each part does, and [the site that runs in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb) lets you change an example with nothing to install.

## Students

You write the calculation, and kiloJoule writes it out: the equation in symbols, the numbers with their units, and the result. That is the form your instructor's solutions are in, and the form a grader looks for. Units that don't agree stop on the line with the mistake, which catches the most common error in a homework problem before anyone else sees it.

1. **[Installing kiloJoule](install.md).** Python, kiloJoule and a program to write notebooks in. If your course hands out its files, [Course files](course-files.md) has the one command that brings them up to date.
2. **[Your first notebook](first-notebook.md).** One small problem, from an empty notebook to a finished one. Work it yourself as you read.
3. **[Calculations with `%%kilojoule`](calculations.md).** What each line of a cell shows, and what to do when a line fails.
4. **[Units and quantities](units.md).** Writing a value with its units, converting, and why a temperature and a temperature difference convert differently.
5. **[Names and symbols](names.md).** How the names you type become subscripts, Greek letters and dots, so `mdot_1` reads as $\dot{m}_ 1$.
6. **The extension for your editor:** [VS Code](editor.md) or [JupyterLab](jupyterlab.md). It searches the formulas beside your notebook and inserts the one you pick, and it checks a homework notebook before you turn it in ([Checking and turning in homework](homework.md)).

When a formula in your course is new to you, look it up in [Formulas and theory](formulas/index.md). Each topic starts with the physics and a worked example, and each formula links to a page for every concept it uses, so you can follow the links back until the ground is familiar.

Next, as your course reaches them: [State and process tables](tables.md) for thermodynamics, [Solving equations](solver.md) when there are more unknowns than you can isolate by hand, and [Uncertainty](uncertainty.md) for a lab report.

## Instructors

kiloJoule was written to teach with. The solution notebook is the one source for what a class needs: the student version, the printed worksheet, the rubric, the posted solution, and an exam with different numbers for each student. [kiloJoule for instructors](instructors.md) makes the case and shows the workflow. Read that first.

Then, to try it on one assignment:

1. **[Your first notebook](first-notebook.md).** Write one solution the way a student would.
2. **[Student versions](assignments.md).** Mark what students keep, and make their copy and the worksheet from your solution.
3. **[Grading rubrics](rubrics.md).** Write the points beside the steps they grade.
4. **[Nomenclature](nomenclature.md).** Set the symbols to match your textbook, once for the whole course.
5. **[Course files](course-files.md)** and **[Checking and turning in homework](homework.md).** How students get the files and hand work back.

## Engineers and scientists

A calculation that goes to a client, a reviewer or your own files two years from now has to say where every number came from. kiloJoule keeps that record as you work, and the report is made from the code that ran.

1. **[A tour of kiloJoule](tour.md).** What there is, each part with an example.
2. **[Units and quantities](units.md).** Mixed unit systems in one calculation, with each conversion shown.
3. **[Uncertainty](uncertainty.md).** Stating how well a number is known, and reading a result's [uncertainty budget](uncertainty.md#properties) to see which input is worth measuring better.
4. **[Substances](substances.md)** and **[Formulas](formulas.md).** Property data and more than 800 formulas, each with its range and its source. A formula used outside its range warns you.
5. **[Solving equations](solver.md)** and **[Optimizing a design](optimizer.md).** State the equations and what's unknown, or name a design variable and what to make smallest.
6. **[Sources](sources.md)** and **[Exporting a notebook](exporting.md).** The list of references a notebook used, and a PDF or web page in the plain black type of a report.

Everything a `%%kilojoule` cell does can be called from plain Python too, inside a function or a loop: see [In plain Python](solver.md#in-plain-python) and the [Reference](reference/index.md).

## New to engineering

You don't need an engineering course behind you to use kiloJoule, or to read its pages. The guides explain a term where it first appears, and the formula pages are written as a small textbook: each topic opens with the physics in plain words, and each concept has a page of its own.

1. **[Try it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb).** Change a number in an example and run it again. Nothing to install.
2. **[Your first notebook](first-notebook.md).** Heating a kettle of water, which needs no background.
3. **[The ideas behind a calculation](ideas.md).** Why work is shown, what a dimension is, why no measurement is exact, and what it means to solve a problem. Start here if the vocabulary is new.
4. **[Units and quantities](units.md).** Writing a value with its units, and converting it.
5. **[Names and symbols](names.md).** The notation engineers write by hand, and how to type it.
6. **[Concepts](formulas/concepts/index.md).** The ideas the formulas share, one to a page, from energy balances to the Reynolds number. Start with the group called Foundations.
7. **[Formulas and theory](formulas/index.md).** Pick a subject and read its introduction. Each topic ends with a worked example you can copy into a notebook.

When a page uses a word you don't know, follow its link. The concept pages say what each idea builds on, so there is always a way back to something familiar.

## Graduate students and researchers

The parts of kiloJoule made for advanced work are the ones that treat an equation as mathematics. A derivative or an integral is written as itself, solved in symbols where a solution exists, and shown with its steps.

1. **[Differential equations](solver.md#differential-equations).** Initial-value and boundary-value problems and [systems](solver.md#systems), solved in symbols with [the steps](solver.md#the-steps) or numerically.
2. **[Partial differential equations](solver.md#partial-differential-equations).** Fields that vary in space and time, with exact solutions where the geometry allows one.
3. **[Integrals](solver.md#integrals)** and **[integral equations](solver.md#integral-equations).** An integral in an equation, and an unknown inside an integral.
4. **[Fitting unknowns to measurements](solver.md#fitting-unknowns-to-measurements).** A parameter of a model found from data, with its uncertainty.
5. **[Matrices and vectors](matrices.md).** Matrix equations, [index notation](matrices.md#index-notation) with the summation convention, and [vector calculus](matrices.md#vector-calculus).
6. **[How uncertainty is calculated](uncertainty-theory.md).** The propagation law and its references, [Monte Carlo](uncertainty.md#monte-carlo) trials where the linear estimate is poor, and values that are uncertain together.
7. **[Equations and text](equations.md)** and **[Exporting a notebook](exporting.md).** Numbered equations, footnotes and raw LaTeX, and a `"publication"` style for a paper or a thesis.

To add the formulas of your own field, with their ranges and citations, see [Adding formulas](formulas.md#adding-formulas). [Sources](sources.md) lists what a notebook used, as a reference list or as BibTeX.
