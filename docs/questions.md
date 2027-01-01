# Conceptual questions

Multiple choice, select all that apply, fill in the blank, tables, matching, short responses, essays and drawings, written once in a Markdown file with the answers in place. From that file you get the copy students see, the answer key, and a scorer that settles most answers itself. What it can't settle goes on one short list, each different answer once, however many students gave it.

```
kilojoule questions new "Convection concepts.md"        # a starter, with one question of each type
kilojoule questions check "Convection concepts.md"      # lists the questions, and what's wrong with them
kilojoule questions student "Convection concepts.md"    # Convection concepts-Student.md
kilojoule questions key "Convection concepts.md"        # Convection concepts-Key.md
```

## A question

A question is a heading with its type in brackets. Everything below it, to the next heading, is the question.

```markdown
---
title: Convection concepts
---

## 1. Boundary layer growth [choice, 2 points]

How does the local heat transfer coefficient change along a laminar boundary layer?

- [ ] It increases
- [x] It decreases
- [ ] It stays the same

> [!feedback]
> The layer thickens downstream, so the temperature gradient at the wall falls.
```

- **The number** is what's before the title: `1.`, `Question 1` or `(a)`. Without one, questions are numbered in order. An `id=` [in the comment](#options) gives another name.
- **The type and the points** are in brackets, `[choice, 2 points]`. Without points, `[choice]`, a question is worth 1 point, or what its rubric adds up to.
- **Headings without a type** and the text under them are for students: instructions, a passage the next questions are about.
- **`> [!answer]` and `> [!feedback]`** callouts, and `<!-- comments -->`, never reach students. Feedback is on the key.
- Figures, tables and math are ordinary Markdown.

### Options

What only kiloJoule needs to know goes in a comment after the brackets, in brackets of its own, where it doesn't show in a Markdown reader:

```markdown
## 6. Why fins are thin [short, 3 points] <!--[id=M2-06 lines=4]-->
```

| Option | For | What it does |
| --- | --- | --- |
| `id=M2-06` | any type | the question's name in the response file, in place of its number |
| `credit=all` | `select`, `blank`, `table`, `match` | points only for a fully right answer |
| `bank`, `extra="..."` | `blank`, `table` | a [word bank](#blanks-and-tables), and wrong answers added to it |
| `auto` | `short` | settles the full answers from the [phrases found](#short-responses-and-essays) |
| `lines=4` | `short`, `essay`, `draw` | the space to answer in, on paper |
| `words=250` | `short`, `essay` | about how long an answer is to be |
| `x=0..1`, `y=20..80`, `xlabel="..."`, `ylabel="..."` | `draw` | the [axes](#drawings) to draw on |

## The types

| Type | What students do | How it's scored |
| --- | --- | --- |
| [`choice`](#choice-and-select) | pick one | automatically |
| [`select`](#choice-and-select) | pick all that apply | automatically |
| [`blank`](#blanks-and-tables) | fill in words or numbers | automatically; an answer not in the key is listed to look at |
| [`table`](#blanks-and-tables) | fill in a table's cells | as `blank` |
| [`match`](#matching) | pair two lists | automatically |
| [`short`](#short-responses-and-essays) | write a few sentences | by a person, with suggested points from the phrases found; `auto` settles the full answers |
| [`essay`](#short-responses-and-essays) | write a page | by a person, from the rubric |
| [`draw`](#drawings) | draw on a figure or axes | automatically from the curve's points; a drawing on paper by a person |

To make a question quicker to grade, move it up the list: a blank with choices or a word bank never needs a person, and neither does a table with a word bank.

### Choice and select

Tick the right choices, `- [x]`. A `choice` question has exactly one, and a `select` question one or more. True or false is a `choice` with two.

A `select` question gives each right choice an equal share, and takes one away for each wrong choice, never below zero, so picking everything earns nothing extra. `<!--[credit=all]-->` after the heading's brackets gives points only for exactly the right choices.

### Blanks and tables

Write each answer where the blank goes, between `{{` and `}}`:

```markdown
## 3. Transition [blank, 3 points]

Near the leading edge the flow is {{laminar; streamline}}. It becomes turbulent at a Reynolds number
of about {{5e5 +- 10%}}, where the coefficient {{[x] increases; decreases; stays the same}}.
```

| Between the braces | Right answers |
| --- | --- |
| `laminar; streamline` | any of these words. Case, hyphens, a leading "the" or "a", and end punctuation don't matter |
| `[x] increases; decreases` | the ticked one. Students see the choices, in the order written |
| `5e5 +- 10%` | a number within 10%. `±` works too, and without a tolerance it's 1% |
| `300 K +- 5` | 295 K to 305 K, in any units: 26.85 degC is right |
| `0.3..0.5 m` | a number in the range |
| `"3 m"` | in quotes, these words, not a number |

A `table` is a Markdown table with blanks in its cells. The points are shared equally among a question's blanks. `credit=all` gives them only when every one is right.

`bank` turns the answers into a word bank under the question, in alphabetical order with letters, and `extra="..."` adds wrong ones: `[table, 4 points] <!--[bank extra="buoyancy to viscous forces"]-->`.

Braces inside `$...$` and `` `code` `` aren't blanks.

### Matching

```markdown
## 5. Flow and length [match, 3 points]

- Flow along a flat plate => distance from the leading edge
- Flow across a cylinder => outside diameter
- Flow in a rectangular duct => hydraulic diameter
- => wall thickness
```

Students get the left side in order, and the right side in alphabetical order with letters. A line with nothing on the left adds a wrong match. Two lines can have the same match.

### Short responses and essays

The rubric goes in an answer callout, a line for each thing to look for with its points. Anything else in the callout is a model answer, for the key.

```markdown
## 6. Why fins are thin [short, 3 points] <!--[lines=4]-->

Explain why many thin fins transfer more heat than a few thick ones of the same volume.

> [!answer]
> Thin fins have more surface area for the same volume.
> - [2] More surface area for the same volume {{surface area; more area}}
> - [1] The temperature drop along a thin fin is still small {{efficiency; close to the base}}
```

The phrases in `{{ }}` are what the scorer looks for. It suggests points from those it finds, and a person decides: a phrase can be there in a sentence that's wrong. `auto` accepts an answer without a person when every line's phrases are found, for questions where the words are enough.

`lines=4` leaves lines to write on, and `words=250` says how long the answer should be.

### Drawings

Give a figure to draw on, or have axes made: `x=` and `y=` are their ends.

```markdown
## 8. Temperature profile [draw, 3 points] <!--[x=0..1 y=20..80 xlabel="y/δ" ylabel="temperature (°C)"]-->

Draw the air's temperature from a wall at 80 °C to the edge of the thermal boundary layer.

> [!answer]
> - [1] Starts at the wall's temperature {{through (0, 80)}}
> - [1] Falls all the way across, steepest at the wall {{falling 0..0.8; below (0.5, 50)}}
> - [1] Reaches the air's temperature at the edge {{through (1, 20)}}
```

A drawing with axes can be answered with the curve's points, `0 80; 0.25 50; 0.5 32; 1 20`, and each rubric line is then checked on the straight lines between them:

- `through (x, y)`: passes near the point, within 5% of each axis, or `through (0, 80) +- (0.05, 3)`.
- `above (x, y)`, `below (x, y)`: passes over or under it.
- `rising a..b`, `falling a..b`, `level a..b`: does so over that part of the x axis.

A line can ask for several, and needs them all. A line without a check is for a person, and so is a drawing on paper: write `on paper` as the answer, and each student's drawing gets its own line on the list to look at. One question takes one curve.

> [!tip]
> Often a `choice` question with four sketched curves, or a `blank` asking for the letter of a point marked on a plot, tests the same idea and needs no grading.

## Scoring a class

Whatever way students answer, the answers go into one CSV file: a row for each student and a column for each answer.

```
kilojoule questions responses "Convection concepts.md" --students copies.txt
kilojoule questions score "Convection concepts.md" "Convection concepts-Responses.csv"
```

`responses` writes the empty file, with the names or copy numbers in `copies.txt`, one per line. Its columns are the questions' numbers, `1`, `2`, and for a question with several answers `3.1`, `3.2`, as they're numbered on the student copy. Choices are typed as letters (`B`, `A C D`) or words.

`score` writes two files beside it:

- **`...-Scores.csv`**: each student's points by question, the total, and how many of their answers are still to be looked at. Until that's 0, the total counts the suggested points. Points have two decimals, a half rounded up: an eighth of a point is 0.13. A question never gives more than it's worth.
- **`...-Review.csv`**: the answers to look at, with the points suggested and why: `spelled like laminar`, `not in the key`, `no units`, `found: ...`. An answer several students gave is there once.

Type points into the review list's `points` column and run `score` again. They're used for everyone who gave that answer, and kept however often you run it. An answer you should have accepted all along can go into the question's key instead.

> [!warning]
> The review list has no names, except beside a drawing on paper (`on paper (Doe, Jane)`). The other two files have them, unless you use copy numbers. Keep them with the course's student records.

## In Python

```python
from kilojoule import questions

quiz = questions.read_questions("Convection concepts.md")
result = questions.score(quiz, {"11254": {"1": "B", "2": "A B D"}})
print(result.report())
result.points["11254"]      # {'1': 2.0, '2': 3.0, ...}
```

## Not built yet

- Quizzes in Canvas from the same file.
- A printed answer sheet that's scored from the scan.
- Answering, and drawing, in a notebook.
- Questions in a [problem bank](problems.md), and in an [assignment file](assignments.md#an-assignment) with its problems.

For now the student copy is a Markdown file, and the answers are typed or pasted into the response file.
