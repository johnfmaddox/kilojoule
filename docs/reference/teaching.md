---
title: Exporting, homework and teaching
updated: 2026-12-27
---

# Exporting, homework and teaching

Turning a notebook into a document, checking answers, and the tools a course is built and graded with.

Most of what's on this page is also a command for a terminal: `kilojoule homework check`, `kilojoule assignments build`, `kilojoule grading run`. [The `kilojoule` command](../command-line.md) lists them. The functions here do the same from Python.

## Exporting

These are imported from `kilojoule.export`. See [Exporting a notebook](../exporting.md).

| Name | What it does |
| --- | --- |
| `export_html()` | writes the notebook as a web page |
| `export_pdf()` | writes the notebook as a PDF, typeset by LaTeX |

```{eval-rst}
.. autofunction:: kilojoule.export.export_html

.. autofunction:: kilojoule.export.export_pdf
```

## Checking answers

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.check_solutions()` | checks a notebook's answers against the solution's, and shows which are right | [Check cells](../assignments.md#check-cells) |
| `kj.store_solutions()` | stores the answers' hashes, from the solution notebook | [The answers and their hashes](../assignments.md#the-answers-and-their-hashes) |
| `kj.name_and_date()` | shows a name with the date and time | |

```{eval-rst}
.. autofunction:: kilojoule.check_solutions

.. autofunction:: kilojoule.store_solutions

.. autofunction:: kilojoule.name_and_date
```

## Homework

See [Checking and turning in homework](../homework.md).

| Name | What it does |
| --- | --- |
| `kilojoule.homework.check()` | runs a copy of a notebook from the top and checks its answers |
| `kilojoule.homework.export()` | does the same, then makes the files to turn in |
| `kilojoule.homework.turn_in()` | opens the folder of files to turn in, and the page to upload them to |

```{eval-rst}
.. autofunction:: kilojoule.homework.check

.. autofunction:: kilojoule.homework.export

.. autofunction:: kilojoule.homework.turn_in
```

## Course files

See [Course files](../course-files.md).

| Name | What it does |
| --- | --- |
| `kilojoule.course.update()` | brings a course folder up to date with the instructor's copy |
| `kilojoule.course.status()` | how a course folder stands since its last update |
| `kilojoule.course.build()` | builds what a course file lists |
| `kilojoule.course.publish()` | publishes it to the students' repository |

```{eval-rst}
.. autofunction:: kilojoule.course.update

.. autofunction:: kilojoule.course.status

.. autofunction:: kilojoule.course.build

.. autofunction:: kilojoule.course.publish
```

## Student versions and worksheets

See [Student versions](../assignments.md).

| Name | What it does |
| --- | --- |
| `kilojoule.assignments.export_student()` | writes the student version of a solution notebook |
| `kilojoule.assignments.export_worksheet()` | writes its printed worksheet |
| `kilojoule.assignments.build_problem()` | makes a problem folder's student, solution and instructor files |
| `kilojoule.assignments.build_assignment()` | builds an assignment of several problems from its file |
| `kilojoule.assignments.sort_scans()` | sorts scanned worksheets by their QR codes, one PDF per student |

```{eval-rst}
.. autofunction:: kilojoule.assignments.export_student

.. autofunction:: kilojoule.assignments.export_worksheet

.. autofunction:: kilojoule.assignments.build_problem

.. autofunction:: kilojoule.assignments.build_assignment

.. autofunction:: kilojoule.assignments.sort_scans
```

## Rubrics and grading

See [Grading rubrics](../rubrics.md) and [Grading from a folder](../grading.md).

| Name | What it does |
| --- | --- |
| `kilojoule.rubric.export_rubric()` | writes a notebook's rubric, from the points marked beside its steps |
| `kilojoule.rubric.render_rubric()` | renders a rubric as a PDF |
| `kilojoule.rubric.combine_rubrics()` | combines problems' rubrics into an assignment's |
| `kilojoule.rubric.write_score_sheet()` | writes a blank score sheet for a class |
| `kilojoule.rubric.fill_rubrics()` | writes each student's rubric, scored from the sheet |
| `kilojoule.grading.new_grading()` | starts a folder an assignment is graded in |
| `kilojoule.grading.run()` | does one step of grading |
| `kilojoule.grading.status()` | how each step stands |

```{eval-rst}
.. autofunction:: kilojoule.rubric.export_rubric

.. autofunction:: kilojoule.rubric.render_rubric

.. autofunction:: kilojoule.rubric.combine_rubrics

.. autofunction:: kilojoule.rubric.write_score_sheet

.. autofunction:: kilojoule.rubric.fill_rubrics

.. autofunction:: kilojoule.grading.new_grading

.. autofunction:: kilojoule.grading.run

.. autofunction:: kilojoule.grading.status
```

## Walkthroughs

See [Walkthroughs](../walkthroughs.md).

| Name | What it does |
| --- | --- |
| `kilojoule.walkthrough.build()` | makes the page that plays a solution, from a marked notebook or a Markdown file |
| `kilojoule.walkthrough.themes()` | the colors it can have, by name |

```{eval-rst}
.. autofunction:: kilojoule.walkthrough.build

.. autofunction:: kilojoule.walkthrough.themes
```

## Problem banks

See [Problem banks](../problems.md).

| Name | What it does |
| --- | --- |
| `kj.problems.search()` | the problems that match some words |
| `kj.problems.browse()` | a search with buttons and lists, in a notebook |
| `kj.problems.get()` | a problem by its ID |
| `kj.problems.all()` | every problem in every bank |
| `kj.problems.banks()` | the banks, by their prefix |

```{eval-rst}
.. autofunction:: kilojoule.problems.search

.. autofunction:: kilojoule.problems.browse

.. autofunction:: kilojoule.problems.get

.. autofunction:: kilojoule.problems.all

.. autofunction:: kilojoule.problems.banks

.. autoclass:: kilojoule.problems.Problem
   :members: uses, last_used, file, notebook

.. autoclass:: kilojoule.problems.ProblemList
   :members: search, where, unused
```

## Conceptual questions

See [Conceptual questions](../questions.md).

| Name | What it does |
| --- | --- |
| `kilojoule.questions.read_questions()` | reads a question file, and says what's wrong with it |
| `kilojoule.questions.write_student()` | writes the copy students get |
| `kilojoule.questions.write_key()` | writes the answer key |
| `kilojoule.questions.score()` | scores a class's responses |
| `kilojoule.questions.score_file()` | does the same from a CSV, and writes the scores and the review list |

```{eval-rst}
.. autofunction:: kilojoule.questions.read_questions

.. autofunction:: kilojoule.questions.write_student

.. autofunction:: kilojoule.questions.write_key

.. autofunction:: kilojoule.questions.score

.. autofunction:: kilojoule.questions.score_file
```
