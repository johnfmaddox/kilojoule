---
title: kiloJoule for instructors
hide-toc: true
---

# kiloJoule for instructors

:::{container} kj-lead kj-landing
Write the solution once. kiloJoule makes what the class needs from it: the student's notebook, the printed worksheet, the rubric, the posted solution, and an exam with different numbers on every copy.
:::

:::{container} kj-links
[Try it on one assignment](#try-it-on-one-assignment) [Thermal and fluid courses](#made-for-thermal-and-fluid-courses) [Any other course](#and-for-any-other-course) [The teaching guides](#the-teaching-guides)
:::

kiloJoule grew up in thermodynamics and heat transfer classrooms, where the same problem is typed four times: once to solve it, once for the handout, once for the key and once for the rubric. Each copy drifts from the others. Here the solution notebook is the only copy, and the rest is generated from it.

:::{container} kj-picture kj-plain
![One solution notebook, written once with a mark on what students keep, makes the student notebook, the printed worksheet, the answer checks, the rubric and score sheet, the exam versions, the posted solution and the walkthrough](_static/figures/one-notebook.svg)
:::

## Why teach with it

:::{container} kj-topics kj-four
- [Solutions read like the board](#solutions-that-read-like-the-board)
  Equation, numbers with units, result: the form you teach, on every line.
- [One source for the course](#one-notebook-everything-the-class-needs)
  Handouts, keys and rubrics come from the solution, so they can't disagree.
- [Grading follows the method](#grading-that-follows-the-method)
  Points sit beside the steps they grade, and correct answers score themselves.
- [Every student's own exam](#exams-with-other-numbers-on-every-copy)
  Other numbers on each copy, drawn from ranges you set, each with its key.
:::

## Solutions that read like the board

Students learn a method from worked examples, and a worked example is only as good as its layout. A `%%kilojoule` cell shows each step as the equation in symbols, then with its numbers and units, then the result. That is how a solution is written on the board, so the examples you post, the homework students write and the key you grade against all have one form.

A steam turbine, as a student would write it:

```{literalinclude} front/turbine.py
:language: python
:start-after: "# %% show: turbine"
```

::::{container} kj-output
```{include} front/out/turbine.md
```
::::

Three things in that output do work for a course:

- **The state each property was asked for is on the page.** A lookup at the wrong pressure is a mistake anyone can see, in the student's own work and in yours.
- **Units stop mistakes where they happen.** Adding a pressure to a temperature, or leaving kJ and J mixed, is an error on that line, with the units of both sides in the message. Students meet the mistake when they make it, not when the homework comes back.
- **The symbols are your course's.** `Wdot_t` is shown as $\dot{W}_ t$. A course sets its own nomenclature once, so a notebook shows $k$ or $\gamma$ for the ratio of specific heats, whichever your textbook uses ([Nomenclature](nomenclature.md)).

## One notebook, everything the class needs

Mark the cells students keep. Everything else in the solution is instructor content until you say otherwise, so a solution can't reach students by being left unmarked.

| What the class needs | How it's made from the solution | Guide |
| --- | --- | --- |
| The student's notebook | The problem statement and the cells you marked, with a cell in each part that asks for its answers in the units you want | [Student versions](assignments.md) |
| Answer checks | A locked cell after each part tells students whether each answer is right to three figures, without giving the answer away | [Check cells](assignments.md#check-cells) |
| A printed worksheet | The statement and a work page for each part, with an answer line for each result and room sized to the part | [The worksheet](assignments.md#the-worksheet) |
| The rubric | Points written beside the steps they grade, collected into a rubric with each step's equation and value | [Grading rubrics](rubrics.md) |
| A whole assignment or exam | Several problems built together, with numbered copies and a key | [An assignment](assignments.md#an-assignment) |
| The posted solution | A PDF or a web page of the notebook, with the code shown or left out | [Exporting a notebook](exporting.md) |
| A walkthrough | The solution played a step at a time, as a page, a PDF and a GIF | [Walkthroughs](walkthroughs.md) |

Change a given value in the solution, build again, and every one of these follows.

## Grading that follows the method

A rubric is written where the work is. A mark on a line of the solution gives it points, and the rubric lists each graded step with its equation and its value, so a grader checks the method and can follow a student's early slip through the later steps.

- **Answers score themselves.** The answers to every scored item are kept with the rubric, and a class's notebooks are scored against them.
- **Hand work is still welcome.** The worksheet's pages are labelled, so a stack of scans that comes back out of order, upside down and with blank backs is sorted into each student's pages, part by part ([Hand work](assignments.md#hand-work)).
- **Grade a class from one folder.** Sort the scans, mark on a tablet, fill the score sheet, and return to each student a PDF of their scored rubric with their marked work behind it. Each step says whether it's done or out of date ([Grading from a folder](grading.md)).

## Exams with other numbers on every copy

A problem can carry ranges on its given values. kiloJoule draws versions from those ranges and runs the solution for each, and a check says whether the ranges are good before an exam is built.

- **Versions A to D,** dealt in printing order so neighbors differ, or **a copy of its own for every student**, each with its key ([Versions and drawn problems](assignments.md#versions-and-drawn-problems)).
- **Problem banks.** Problems are kept with their topics, their history and a permanent ID, and searched by geometry, formula or kind. An exam can draw its problems from a bank ([Problem banks](problems.md)).
- **Conceptual questions.** Multiple choice, fill in the blank, matching, short responses and sketches, written once with their answers. The scorer settles most answers itself and lists each different answer it can't settle once, however many students gave it ([Conceptual questions](questions.md)).

## Teach the process, not only the answer

A finished solution hides the order it was worked out in. A walkthrough plays a solution the way you'd build it in class: start from what's asked, add a step, and see what is still unknown. It is made from the solution notebook, so it is always the current solution, and you can record your own narration over it with no more than a microphone.

<iframe class="kj-walkthrough" src="_static/walkthroughs/air-compressor-Walkthrough.html?tall=1480" title="Walkthrough: an air compressor, a step at a time" loading="lazy" style="width: 100%; height: 760px; border: 1px solid #d9dee4; border-radius: 6px;"></iframe>

Each topic in [Formulas and theory](formulas/index.md) opens with the physics, a table for choosing among its formulas and a worked example, and plays as slides. They are written to assign as reading.

## Made for thermal and fluid courses

The universal parts of kiloJoule serve any course. The thermal and fluid sciences have the most built on top of them: the data and formulas a thermodynamics, fluid mechanics or heat transfer course would otherwise take from the back of the book.

- **Property data with its sources.** 137 fluids as liquid, vapor or a mixture of the two, more than a thousand ideal gases, humid air, more than 150 solids and more than 60 surfaces, all asked for the same way, each with the uncertainty its source reports ([Substances](substances.md)).
- **States in a table, cycles on a diagram.** Two properties fix a state, and the table feeds the calculations and a $T$-$s$, $p$-$h$ or psychrometric diagram ([State and process tables](tables.md), [Property diagrams](property-diagrams.md)).
- **More than 800 formulas,** over 600 of them for heat transfer and fluid flow. Each knows the range it holds over and warns outside it, which teaches the habit of checking a correlation's limits ([Formulas](formulas.md)).
- **Your textbook's equation numbers.** Name the course's textbook in the notebook's first lines, and a formula is cited with the book's equation number beside its original source ([Textbooks](formulas.md#textbooks)).
- **The tools of the courses.** Heat exchangers, compressors and turbines, conduction on a grid, radiation in an enclosure, pipe systems and pumps, open channels and compressible flow, each showing its steps ([Heat exchangers](exchangers.md), [Pipe systems](pipes.md), [Compressible flow](compressible.md)).
- **Reading that goes with the formulas.** An introduction to each topic and a page for each concept, linked from every formula that uses it ([Formulas and theory](formulas/index.md)).

## And for any other course

Nothing in the teaching tools is tied to one subject. A statics problem, a circuits lab and a chemistry assignment use the same student versions, worksheets, rubrics and problem banks.

- **What every calculation gets** doesn't depend on the subject: shown work, checked units, carried uncertainty and a solver ([front page](index.md#what-every-calculation-gets)).
- **Lab courses get uncertainty for free.** A measured value is written with its ±, every result carries it, and a result can list what its uncertainty comes from, which is most of a lab report's error analysis ([Uncertainty](uncertainty.md)).
- **Your course's formulas.** A formula set is a folder of plain text files: the equation, its range, its source, and a figure. Yours are searched, shown and cited like the built-in ones ([Adding formulas](formulas.md#adding-formulas)).
- **Your course's symbols and settings.** One settings file in the course folder sets the nomenclature, the units and the look of every notebook in it ([Settings files](settings.md)).
- **Code that isn't Python.** A walkthrough can step through a script in any language, so it serves a course taught with other software too ([Walkthroughs](walkthroughs.md)).

The library itself is growing past the thermal and fluid sciences: solid mechanics has its formulas, its theory pages and its tools for stress, sections and beams, and more branches of engineering are being added.

## What it asks of students

- **It's free.** kiloJoule is open source under the MIT license, and so is everything it needs.
- **One install, or none.** Students install it with one command, and work in VS Code, JupyterLab or Jupyter Notebook ([Installing kiloJoule](install.md)). Or they open [the site that runs in a browser](lite.md), with nothing to install.
- **Course files with one command.** Hand out the course as a git repository. Students bring it up to date with one command that never overwrites their work ([Course files](course-files.md)).
- **Homework checked before it's turned in.** Two commands run a student's notebook from the top in a clean session and make the files to hand in, so "it worked on my computer" stops being a grading problem ([Checking and turning in homework](homework.md)).
- **Help beside the notebook.** The extensions for VS Code and JupyterLab search the formulas, insert the one a student picks, and look up a substance's properties ([The VS Code extension](editor.md), [The JupyterLab extension](jupyterlab.md)).

## Try it on one assignment

You don't have to move a course to find out whether this suits it. Take one homework problem you already have:

1. **Solve it in a notebook.** [Your first notebook](first-notebook.md) shows the form, and [Installing kiloJoule](install.md) gets you set up.
2. **Mark what students keep** and the lines that calculate each answer ([Student versions](assignments.md)).
3. **Build the student version and the worksheet,** and read them as a student would.
4. **Write the points beside the steps** and build the rubric ([Grading rubrics](rubrics.md)).
5. **Hand it out,** and have students check their notebooks before they turn them in ([Checking and turning in homework](homework.md)).

If that goes well, [Problem banks](problems.md) and [Course files](course-files.md) are the next step toward a course.

## The teaching guides

- [Student versions](assignments.md): what students get, answer checks, worksheets, assignments and versions
- [Grading rubrics](rubrics.md): points beside the steps, and grading a class
- [Grading from a folder](grading.md): from scans and notebooks to a PDF for each student
- [Problem banks](problems.md): problems you can search and draw from, with versions
- [Conceptual questions](questions.md): questions with their answers, and a scorer
- [Walkthroughs](walkthroughs.md): a solution played a step at a time, with narration
- [Course files](course-files.md): handing out a course with git
- [Checking and turning in homework](homework.md): what students run before they hand work in
- [Nomenclature](nomenclature.md): a course's own symbols
- [Adding formulas](formulas.md#adding-formulas): a course's own formula set

Questions about using kiloJoule in a course are welcome on [GitHub](https://github.com/johnfmaddox/kilojoule).
