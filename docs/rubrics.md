# Grading rubrics from notebooks

Write a problem's grading rubric into its solution notebook, then generate the rubric file from it: no copying LaTeX out of cell outputs.

```python
from kilojoule.export import export_rubric
export_rubric(pdf=True)   # writes <notebook>-Rubric.md (and .pdf) next to the notebook
```

`export_rubric()` reads the notebook **as saved on disk**, like `export_pdf()`, so save first. It prints the parts and total, plus anything to check: points that don't add up, duplicate or skipped part letters, and cells edited since they last ran.

## Markers

A marker is a bracket at the start of a comment.

| Marker   | Meaning                                                         |
| -------- | --------------------------------------------------------------- |
| `[3]`    | a 3-point item (`[1.5]` and `[3 pts]` work too)                 |
| `[-]`    | listed in the rubric with no points                             |
| `[+]`    | added to the previous item instead of starting a new one        |
| `[3 sr]` | how this line's equation appears in the rubric (letters below)  |
| `[3 @c]` | filed under part (c), wherever the cell is                      |

Options combine, e.g. `[2 r @c]`. Text after the bracket is the item's label, or a note.

Ordinary comments are never mistaken for markers: unit comments such as `# [kPa]`, `# [1/s]` and `# []` are not markers.

## Where markers go

Markers never show in the notebook. What a marker is attached to decides where its content appears:

| Marker placement                                    | Notebook shows    | Rubric gets   |
| --------------------------------------------------- | ----------------- | ------------- |
| end of a calculation line `x = …  #[3]`             | the calculation   | the equation  |
| end of a string line `"text"  #[2]`                 | the text          | the text      |
| end of a Markdown line `text <!--[2]-->`            | the text          | the text      |
| its own line `#[2] text` or `<!--[2] text-->`       | nothing           | the text      |
| no marker                                           | as always         | nothing       |

Calculations without a marker are left out of the rubric.

### Code cells

```python
%%showcalc --no-progression
"### Diffuser\n"
#[3] Diffuser exit temperature
T[1] = T[0].to('K') + V_aircraft**2/(2*c_p_air)
p[1] = p[0]*(T[1].to('K')/T[0].to('K'))**(k_air/(k_air-1))   #[2 r]
p[2] = p[1]*r_p
T['2s'] = T[1].to('K')*(p[2]/p[1])**((k_air-1)/k_air)        #[4] Compressor exit temperature
T[2] = T[1].to('K') + (T['2s']-T[1].to('K'))/eta_compressor  #[+]
#[+] Accept $T_2$ between 600 and 605 K
```

- A marker at the end of a line applies to that statement.
- A marker on its own line applies to the statement directly below it. Plain comment lines in between are fine.
- An own-line marker stands alone, as a rubric-only item, if a blank line, another marker line or the end of the cell comes first. It also stands alone if the statement below has its own marker.
- `[+]` on its own line never attaches forward: its text is added to the previous item. Use it for grader notes.
- Only `%%showcalc` cells can put equations in the rubric. In other code cells a marker contributes just its text.

### Markdown cells

```markdown
## (h) [10 points] Draw the process for states 7–11 on the psychrometric chart.
<!--
[3] 7→8 at constant ω
[3] Mixing line 8–11 with state 9 on it
[4] All states labeled
-->
- Use the balanced reaction <!--[2]-->
```

- Each marker line inside a comment is a rubric-only item. Other lines in the comment are ignored.
- A marker at the end of a line puts that line's text in the rubric. Any text in the marker itself is added as a rubric-only note.
- Markdown markers never attach to the next line.

> [!NOTE]
> Hidden `<!--[…]-->` comments in Markdown cells stay in the notebook's source, so they reach students if those cells are in the student version. Keep grader notes in solution cells, which aren't.

## Equations

By default a rubric equation looks the way its `%%showcalc` cell displays it. `--no-progression` shows *symbolic = result*. The default shows *symbolic = numbers substituted = result*, with any repeated step skipped. Expressions long enough that `%%showcalc` splits them over several lines are split the same way in the rubric.

To change it, use letters for the stages: `s` (symbolic), `n` (numbers substituted), `r` (result).

- `#[3 s]` shows the equation only, for "correct equation" credit.
- `#[2 r]` shows the result only.
- `%%showcalc --rubric sr` sets the default for every marked line in that cell.

The letters affect only the rubric, never the notebook.

## Structure and points

The rubric follows the notebook's Markdown headings:

- The first heading is the problem title. Override it with `export_rubric(title=...)`.
- A heading that starts with a label like `(a)` starts a part.
  - Its points come from `[20 points]` (or `[20]`) right after the label, which students see.
  - Or from a hidden `<!--[20]-->` at the end of the heading, which students don't. Text in that marker, as in `<!--[20] Temperatures and pressures-->`, replaces the question text as the part's rubric title.
  - If the heading gives no points, the part is worth the sum of its items.
- Other headings start sections. A section with no parts, like `# Summary`, is dropped. A heading below a part's level (a `###` under a `##` part) stays inside the part.
- Items belong to the most recent part heading, so a part can span any number of cells. Use `@c` to file an item somewhere else.

## Files

`export_rubric()` writes `<notebook>-Rubric.md` next to the notebook. Each problem gets its own rubric:

- **It's self-contained.** Its front matter holds the problem title and source notebook, with no course, term or problem number. It renders on its own and moves with the problem when you copy it to another assignment.
- **The notebook is the source of truth.** Regenerate the rubric rather than editing it. `export_rubric()` won't replace a rubric it didn't write, or one with scores typed into it, unless you pass `overwrite=True`.
- **It's a blank template.** To grade, copy it and type scores into the copy, e.g. `[1.5 / 2]` or `( 18 / 20 )` on a part. The totals add up when the copy renders.

### Assignment rubric

List the problem rubrics in a short assignment file:

```markdown
---
title: ME321 - Fall 2026 - Final Exam
author: student_name
rubrics:
  - ME321-26Fa-FinalExam-P1/ME321-26Fa-FinalExam-P1-Rubric.md
  - ME321-26Fa-FinalExam-P2/ME321-26Fa-FinalExam-P2-Rubric.md
---
```

Paths are relative to this file. Each problem becomes `## Problem N: <title>`, numbered in list order, with a score table and total on the first page. Any text below the front matter goes before the problems. A problem without a notebook can have a hand-written rubric in the same format, listed the same way.

- **Render it** with `render_rubric("Exam-Rubric.md")`. The problems are read as it renders, so the result is always current.
- **Combine it** into one self-contained file to copy per student with `combine_rubrics("Exam-Rubric.md", output="Exam-Rubric-Combined.md")`.

## Rendering

kilojoule ships the pandoc filter and LaTeX template (`kilojoule/rubric/pandoc/`), so there's nothing to set up beyond having `pandoc` and `pdflatex` installed.

```python
from kilojoule.rubric import render_rubric, combine_rubrics
render_rubric("ME321-26Fa-FinalExam-P1-Rubric.md")
render_rubric("Grading/Smith-P1.md", author="Smith, Pat")   # a copy with scores typed in
```

From a terminal:

```
python -m kilojoule.rubric export  ME321-26Fa-FinalExam-P1.ipynb --pdf
python -m kilojoule.rubric render  ME321-26Fa-FinalExam-P1-Rubric.md --author "Smith, Pat"
python -m kilojoule.rubric combine ME321-26Fa-FinalExam-Rubric.md -o Combined.md
```

## How it works

When a `%%showcalc` cell with markers runs, it stores each marked item, including every stage of its equation's LaTeX, in its output's metadata. That data is saved with the notebook. `export_rubric()` reads it back in cell order, along with the markers and headings in Markdown cells.

Run inside the notebook, `export_rubric()` also uses this session's results for cells whose saved source matches. That way a cell you ran but haven't saved yet still contributes current values.
