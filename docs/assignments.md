---
title: Student versions
status: draft
updated: 2026-12-23
---

# Student versions

Write the solution notebook once, and generate the notebook students get from it. The student version keeps the problem statement and the cells you mark for students, and asks for each part's answers in a cell of its own. Everything else is removed.

```python
from kilojoule.assignments import export_student
export_student()          # this notebook -> student/<name>.ipynb, beside it
```

`export_student()` reads the notebook **as saved on disk**, like `export_pdf()` and `export_rubric()`, so save it first. It reports which cells it kept and why, and the files it copied.

## What students get

**Removed unless kept.** A new cell is instructor content until you mark it, so a solution can't reach students by being left unmarked.

Kept without a mark, and read-only for students:

- **The title**, the cell with the notebook's first heading.
- **The Given and Find sections**: every Markdown cell from a `Given`, `Find` or `Problem Statement` heading to the next heading at its level or above. A subheading such as `### Properties` stays in the section.
- **Each part's heading cell**, one that starts with a heading like `### (a) Determine the power output`.
- **A question's heading cell**, one that starts with a heading like `## Question 2` or `## Problem 2`.

Code cells are never kept without a mark, even in the Given section.

### Marking what to keep

```python
%%showcalc
#[student]
# Pan wall thickness
t = Quantity(5, 'mm')
```

```python
import kilojoule as kj                     #[student]
from kilojoule.symbols import *            #[student]
kj.setup("heat transfer", profile="me325") #[student]
kj.set_latex({'Rprime': r"R'"})            # not marked: removed
```

```markdown
<!--[student]-->
### Summary of Results
```

| Marker | Where | Keeps |
| --- | --- | --- |
| `#[student]` | alone on a code cell's first line (after a `%%` magic line) | the whole cell |
| `#[student]` | at the end of a statement, or on its own line above one | that statement, with the comment lines directly above it |
| `<!--[student]-->` | on a Markdown cell's first line | the whole cell |
| `locked`, as in `#[student locked]` | with any of these | the cell, read-only for students |

- A cell that mixes student and instructor lines needs no split. Mark its student statements, and the student version holds only those, in order.
- A statement-level marker can end a `#=` line too.
- Check cells (`kj.check_solutions(…)`) are usually `#[student locked]`, so students run them but can't change them.
- `student` and `locked` aren't display options, so `%%showcalc` and the rubric ignore them.

### What's cleaned from kept cells

- Rubric items (`#[3]`, `#[-]`, `#[+]`), `student` markers and `find` markers are removed. A marker that also sets display options keeps them: `#[3 box]` becomes `#[box]`. A rubric item on a kept line is reported, since it may give part of the answer away.
- Markdown comments are removed, hidden points (`<!--[20]-->`) and grader notes included. A comment inside a code fence stays.
- Outputs and execution counts are cleared. Cell metadata is dropped, except tags and the locks.
- A kept cell that calls `store_solutions()` is reported: it would write the answers. So is a `find` marker on a kept line, whose answer students would get.

## Answers and scaffolds

Mark the line that calculates each answer a part asks for with `find`, alone or with the rubric item's points:

```python
%%showcalc
Wdot_T = mdot*(h[1] - h[2])   #[5 find]
eta_T = Wdot_T/Wdot_s         #[find]
```

The student version gets a cell in that part with a placeholder for each answer, in place of the part's first removed code cell:

```python
%%showcalc
Wdot_T = ...   # [kJ/s]
eta_T = ...    # []
```

- **The target is written as in the solution**: `Wdot_T`, `T[2]`, `states[3, 'h']`.
- **The units are those of the value when the solution ran**, which `%%showcalc` saves with the cell's output. Run the solution and save it before you export. An answer with no saved units (the solution wasn't run, or the line isn't in a `%%showcalc` cell) gets no unit comment, with a warning. To ask for MW rather than kJ/s, convert in the solution: `(mdot*(h[1] - h[2])).to('MW')`.
- **Each part's answers share one cell**, in order. A part runs from its heading to the next part or question heading. `@c` files an answer under part (c), as it does a rubric item (`#[5 find @c]`). Answers before any part heading get a cell of their own, after the problem statement.
- **Where it goes:** in place of the part's first removed code cell, or after its last kept cell if none of its code is removed.
- **An answer that kept code already assigns gets none.**
- The export's report lists each scaffold: `add  scaffold for part (a) in place of cell 7: Wdot_T`.

### `x = ...` in `%%showcalc`

`x = ...` is a placeholder: the answer still to do.

- It's shown as the target equal to a highlighted ?, in the units of its unit comment (`# [MW]`; `# []` is dimensionless), else those of its name or its table column (`h_2`, `T[2]`). The unit comment isn't shown.
- The cell's list of unknowns says it's still to do. A later line that uses it is an unknown that depends on it, so the student version runs from the top without errors before any work is done.
- It's bound to nothing: a value it held from an earlier run is removed, as for any unknown. In a plain cell, or with `%%showcalc --strict`, it's Python's `x = ...`, which binds `Ellipsis`.

## The worksheet

A printable copy of the problem, with a work page for each part, made from the same solution notebook:

```python
from kilojoule.assignments import export_worksheet
export_worksheet()        # this notebook -> <name>-Worksheet.tex, .pdf and .json, beside it
```

```
python -m kilojoule.assignments worksheet "ME321-Fa26-Exam1-P1.ipynb"
python -m kilojoule.assignments worksheet Exams/ --no-pdf      # the .tex and page maps only
```

Run the solution and save it first: the states table and the answer lines' units come from its outputs.

- **The statement page**: the title, the Given section with its figures and tables, the outputs of the Given section's kept code cells (the states table, a calculation's given values) without their code, and the Find section. Without a Find section, the parts' questions are listed instead.
- **A work page for each part**: the part's label, question and points at the top, and at the bottom of its last page an answer line for each `find` answer, in the units of the student version's scaffold: $\dot{W}_T = \underline{\qquad\qquad}\ [\mathrm{kW}]$.
- **More pages for a part**: `pages=2` in the part heading's marker, as in `### (b) Exergy destroyed <!--[15 pages=2]-->`.
- **Laid out by hand**: a raw cell with format `text/latex` in the Given section replaces the generated Given in the worksheet, for a `wrapfigure`, say. Raw cells aren't shown in the notebook.
- **The page map**, `<name>-Worksheet.json`, lists each page's label, part and page within the part. The same label is each page's footer and its PDF page label: `Statement`, `(a)`, `(b) 1/2`, `(b) 2/2`. In a notebook with several questions, labels start with the question: `Q2 (a)`.
- Figures that are attachments or embedded images are written to `<name>-Worksheet-files/`. Figures that are files are used where they are.
- It needs pandoc and a LaTeX engine (xelatex, lualatex or pdflatex), as rubrics and `export_pdf()` do.

### The course's look

The layout is kiloJoule's `kjworksheet.sty`: plain pages with the label in the footer. A course's profile can load a style of its own first and add to the preamble, under `[profiles.<name>.worksheet]` in its `kilojoule.toml`:

```toml
[profiles.me321.worksheet]
style = "engrpaper"
preamble = '''
\courseinfo[prefix=ME/AER, number=321, id=ME/AER 321]
\moduleinfo[number=1, title=Exergy and Gas Power Cycles]
'''
```

With `engrpaper`, the statement is its `\problemstatementgivenfind`, every page is on its grid, and the page label is its center footer. The profile is the one the notebook's `setup(..., profile=...)` names; `export_worksheet(profile=..., style=..., preamble=...)` and `--profile`/`--style` override it. A problem's worksheet has no problem number, course or term: the assignment adds those.

## Files beside it

The student version is written to `student/<name>.ipynb`, with the files it needs at the same relative paths, so the `student` folder can be handed out as it is:

- Figures and links a kept Markdown cell shows (`![…](attachments/pan.png)`, `<img src="…">`). Figures only removed cells show are left behind, so a solution sketch doesn't leak.
- `.solution_hashes`, if kept code calls `check_solutions()`. Run the solution first, so the hashes are current.
- Anything else the kept code reads: `export_student(include=["data.csv"])`.

The student version records the solution it came from and a fingerprint of its cells. `export_student()` replaces its own output freely, but not a file it didn't write (a CoCalc copy, say) or one edited since it wrote it, unless you pass `overwrite=True`.

## From a terminal

```
python -m kilojoule.assignments student "ME325 HW1.ipynb"
python -m kilojoule.assignments student Homework/ --dry-run        # every solution under a folder
python -m kilojoule.assignments student "ME325 HW1.ipynb" --run    # and run it from the top
python -m kilojoule.assignments student "HW1.ipynb" -o handout/ --include data.csv --overwrite
```

- A folder stands for every notebook under it, outside `student` folders.
- `--run` runs each student version from the top in a fresh kernel, in a copy of its folder, and lists the errors. It checks that the kept cells work without the removed ones, with the scaffolds' placeholders as unknowns. The `Name = 'Jane Doe'` placeholder's error is expected and doesn't count as a failure.
- `--dry-run` only reports. `-q` lists only the output path and warnings.

## Notebooks marked with nbgrader

CoCalc's nbgrader metadata marks the opposite way: what to remove. `export_student()` refuses a notebook that still has it. Convert it first with [the migrate tool](migrating.md):

```
python -m kilojoule.migrate --write "ME325 HW1.ipynb"
```

- Each cell CoCalc kept gets `#[student]` (`<!--[student]-->` in Markdown), with `locked` added for a locked or graded cell, unless it's part of the problem statement.
- A cell with hidden tests gets `#[student locked]` on each statement outside the `BEGIN HIDDEN TESTS` … `END HIDDEN TESTS` region.
- Cells marked `remove` lose their metadata and stay removed.
- Some cells are left with their metadata and listed, to convert by hand: a statement cell marked `remove` (move it out of the Given or Find section, or delete it), an nbgrader `solution` cell with more than nbgrader's stub in it, and a raw cell students kept.

Checked on 2026-12-23 against the CoCalc copies in the course folders: of 137 solution notebooks with nbgrader metadata and a CoCalc copy, the export keeps the same cells as CoCalc's copy in 93. In the other 43, the differences are cells added to the solution, retagged or edited after the copy was made. One notebook has part headings marked `remove`, left for conversion by hand. Of the 1,339 kept cells in notebooks with the same number of cells, 1,240 have the same text as CoCalc's; the rest differ because the solution was edited after its copy was made, or the copy was edited without the solution.

## Coming next

The rest of [roadmap feature 20](roadmap.md#20-student-versions-worksheets-and-hand-work):

- An assignment file that builds the whole assignment.
- Hand work placed beside each part's code when the notebook is exported.
