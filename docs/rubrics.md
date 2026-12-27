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
| `[student]` | kept in the student version, not a rubric item ([Student versions](assignments.md)) |
| `[5 find]`, `[find]` | the line calculates one of its part's answers: the student version asks for it ([Student versions](assignments.md#answers-and-scaffolds)) |
| `[15 pages=2]` | on a part heading: the part gets 2 work pages on the worksheet ([The worksheet](assignments.md#the-worksheet)) |
| `[3 manual]` | never scored automatically: its points are for the method, which a value can't show |
| `[3 tol=5%]` | a value within 5% of the solution's counts as correct when scoring automatically, for one read from a chart |

Options combine, e.g. `[2 r @c]`. Text after the bracket is the item's label, or a note.

Ordinary comments are never mistaken for markers: unit comments such as `# [kPa]`, `# [1/s]` and `# []` are not markers. A comment that starts like a marker but has a word kilojoule doesn't know, such as `#[3 bxo]`, is an ordinary comment too, and kilojoule warns about it when the cell runs and when the rubric is exported.

### Display options

More options in the same bracket change how a line looks in the notebook: `hide`, `box`, `emph`, `show=sr`, `passes=8`, `factors=off`, an equation label (`eq:first-law`) and raw LaTeX (`tex.after="…"`). They are for any notebook, with a rubric or without one, and [Calculations with `%%kilojoule`](calculations.md#markers) lists them. A marker can hold display options alone, or after a rubric item's options, and options alone make no rubric item:

```python
%%kilojoule
#[show=sr]
temperature[2] = temperature[1]*(pressure[2]/pressure[1])**((k-1)/k)
Wdot_c = mdot*c_p*(temperature[2] - temperature[1])   #[3 show=r box] Compressor power
check = helper(temperature[2])              #[hide]
```

- `show=` also sets how the line appears in the rubric, unless something more specific does (see [Equations](#equations)).
- A hidden calculation with a rubric marker still puts its equation in the rubric. A rubric marker on an inner loop's line makes an item of the whole statement.
- A rubric item gets the LaTeX a `tex.` option gives: `tex.before` and `tex.after` frame whatever stages the rubric shows, and `tex.symbolic` is its `s` stage.

What a rubric can be made of is in [Equations and text](equations.md): [shown equations](equations.md#shown-equations) (`#=` lines and `kj.Equation(…)`), [checked equations](equations.md#checked-equations) (`==`), [equation labels](equations.md#equation-labels) and [text with live values](equations.md#text-with-live-values). A rubric marker on any of them makes it an item.

## Where markers go

Markers never show in the notebook. What a marker is attached to decides where its content appears:

| Marker placement                                    | Notebook shows    | Rubric gets   |
| --------------------------------------------------- | ----------------- | ------------- |
| end of a calculation line `x = …  #[3]`             | the calculation   | the equation  |
| end of a `#=` line, or on its own line above one    | the equation      | the equation  |
| end of a `kj.Equation(…)` line                        | the equation      | the equation  |
| end of a string line `"text"  #[2]`                 | the text          | the text      |
| end of a `kj.Summary(…)` or `Quantities(…)` line       | the values        | the values    |
| end of a Markdown line `text <!--[2]-->`            | the text          | the text      |
| its own line `#[2] text` or `<!--[2] text-->`       | nothing           | the text      |
| no marker                                           | as always         | nothing       |

Calculations without a marker are left out of the rubric.

### Code cells

```python
%%kilojoule --no-progression
"### Diffuser\n"
#[3] Diffuser exit temperature
temperature[1] = temperature[0].to('K') + V_aircraft**2/(2*c_p_air)
pressure[1] = pressure[0]*(temperature[1].to('K')/temperature[0].to('K'))**(k_air/(k_air-1))   #[2 r]
pressure[2] = pressure[1]*r_p
temperature['2s'] = temperature[1].to('K')*(pressure[2]/pressure[1])**((k_air-1)/k_air)        #[4] Compressor exit temperature
temperature[2] = temperature[1].to('K') + (temperature['2s']-temperature[1].to('K'))/eta_compressor  #[+]
#[+] Accept $T_2$ between 600 and 605 K
```

- A marker at the end of a line applies to that statement.
- A marker on its own line applies to the statement directly below it. Plain comment lines in between are fine.
- An own-line marker stands alone, as a rubric-only item, if a blank line, another marker line or the end of the cell comes first. It also stands alone if the statement below has its own marker.
- `[+]` on its own line never attaches forward: its text is added to the previous item. Use it for grader notes.
- Only `%%kilojoule` cells can put equations in the rubric. In other code cells a marker contributes just its text.
- A marker on an `if` line puts what the statement showed in the rubric, on one line: the condition that decided the branch ("Since $Re = 27483 \ge 2300$:") and the branch's equations and text. A marker on a line inside the `if` does the same.
- A marker on a `for` or `while` line puts the loop's lines in the rubric, below the item's label: each equation once with the loop variable's range, then the lines of the passes shown in the notebook.

A marked `kj.Summary(…)` or `Quantities(…)` line in a `%%kilojoule` cell puts its `symbol = value` block in the rubric, in the same columns. Boxes from `style="box"` are left out, and so are the state tables a `kj.Summary()` with no list of variables includes.

```python
%%kilojoule
kj.Summary([f'T[{i}]' for i in range(1, 6)], n_col=6)  #[-] Engine temperatures
kj.Summary(['F_net', 'mdot_fuel', 'AF'])  #[-]
```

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
> The student version made by `export_student()` removes every Markdown comment from the cells it keeps, so hidden points and grader notes don't reach students ([Student versions](assignments.md)). A copy made another way, such as CoCalc's, keeps them.

## Equations

By default a rubric equation looks the way its `%%kilojoule` cell displays it. `--no-progression` shows *symbolic = result*. The default shows *symbolic = numbers substituted = result*, with any repeated step skipped. Expressions long enough that `%%kilojoule` splits them over several lines are split the same way in the rubric.

To change it, use letters for the stages: `s` (symbolic), `n` (numbers substituted), `r` (result).

- `#[3 s]` shows the equation only, for "correct equation" credit.
- `#[2 r]` shows the result only.
- `%%kilojoule --rubric sr` sets the default for every marked line in that cell.
- `set_rubric_display("sr")` sets the default for the whole notebook:

  ```python
  from kilojoule.rubric import set_rubric_display
  set_rubric_display("sr")
  ```

  Put it in an early cell. It applies to `%%kilojoule` cells run after it, so re-run them before `export_rubric()`. `set_rubric_display()` with no letters goes back to matching each cell.

The most specific setting wins: a marker's letters, then the cell's `--rubric`, then `set_rubric_display()`, then the line's own display (its `show=` letters, else the cell's). The letters affect only the rubric, never the notebook; `show=` affects both.

## Structure and points

The rubric follows the notebook's Markdown headings:

- The first heading is the problem title. Override it with `export_rubric(title=...)`.
- A heading that starts with a label like `(a)` starts a part.
  - Its points come from `[20 points]` (or `[20]`) right after the label, which students see.
  - Or from a hidden `<!--[20]-->` at the end of the heading, which students don't. Text in that marker, as in `<!--[20] Temperatures and pressures-->`, replaces the question text as the part's rubric title.
  - If the heading gives no points, the part is worth the sum of its items.
- Other headings start sections. A section with no parts, like `# Summary`, is dropped. Items in it are listed at the top of the rubric, before the first part, which suits an answer summary. Use `@a` to file them under a part instead. A heading below a part's level (a `###` under a `##` part) stays inside the part.
- Items belong to the most recent part heading, so a part can span any number of cells. Use `@c` to file an item somewhere else.

## Files

`export_rubric()` writes `<notebook>-Rubric.md` next to the notebook, or in `Instructor/Rubric/` for a source in a [problem folder](assignments.md#problem-folders). Each problem gets its own rubric:

- **It's self-contained.** Its front matter holds the problem title and source notebook, with no course, term or problem number. It renders on its own and moves with the problem when you copy it to another assignment.
- **The notebook is the source of truth.** Regenerate the rubric rather than editing it. `export_rubric()` won't replace a rubric it didn't write, or one with scores typed into it, unless you pass `overwrite=True`.
- **It's a blank template.** To grade, copy it and type scores into the copy, e.g. `[1.5 / 2]` or `( 18 / 20 )` on a part. The totals add up when the copy renders. To score a part as a whole, put `-` in its items' slots (`[- / 4]`); to score a whole problem, put a score line such as `( 83 / 90 )` above its first part, and `-` in its parts' and items' slots.

### Assignment rubric

An assignment's rubric comes from its [assignment file](assignments.md#an-assignment), which lists the problems' notebooks:

```markdown
---
title: ME321 - Fall 2026 - Final Exam
author: student_name
problems:
  - ME321-26Fa-FinalExam-P1/ME321-26Fa-FinalExam-P1.ipynb
  - ME321-26Fa-FinalExam-P2/ME321-26Fa-FinalExam-P2.ipynb
---
```

Paths are relative to this file. A notebook's rubric is `<notebook>-Rubric.md` beside it (in `Instructor/Rubric/` for a problem folder's source), as `export_rubric()` writes it (`kilojoule assignments build` writes them all). Each problem becomes `## Problem N: <title>`, numbered in list order, with a score table and total on the first page. Any text below the front matter goes before the problems. A problem without a notebook can have a hand-written rubric in the same format, listed by its `.md` path.

> [!note]
> Before 2026-12-23 the list was `rubrics:`, of rubric files. A file that still has it gets an error saying how to convert it: rename the key to `problems:`, and list each notebook in place of the `-Rubric.md` beside it.

- **Render it** with `render_rubric("Exam-Rubric.md")`. The problems are read as it renders, so the result is always current.
- **Combine it** into one self-contained file to copy per student with `combine_rubrics("Exam-Rubric.md", output="Exam-Rubric-Combined.md")`. Pass `author="Smith, Pat"` to write a student's copy with their name in place of `student_name`.

## Rendering

kilojoule ships the pandoc filter and LaTeX template (`kilojoule/rubric/pandoc/`), so there's nothing to set up beyond having `pandoc` and `pdflatex` installed.

```python
from kilojoule.rubric import render_rubric, combine_rubrics
render_rubric("ME321-26Fa-FinalExam-P1-Rubric.md")
render_rubric("Grading/Smith-P1.md", author="Smith, Pat")   # a copy with scores typed in
```

From a terminal:

```
kilojoule rubric export  ME321-26Fa-FinalExam-P1.ipynb --pdf
kilojoule rubric render  ME321-26Fa-FinalExam-P1-Rubric.md --author "Smith, Pat"
kilojoule rubric combine ME321-26Fa-FinalExam-Rubric.md -o Combined.md
kilojoule rubric combine ME321-26Fa-FinalExam-Rubric.md -o Grading/Smith.md --author "Smith, Pat"
kilojoule rubric sheet   ME321-26Fa-FinalExam-Rubric.md --students names.txt -o Scores.xlsx --codes Codes.csv
kilojoule rubric fill    ME321-26Fa-FinalExam-Rubric.md Scores.xlsx -o "Graded/{student}-Rubric.md" --codes Codes.csv --pdf --totals Totals.csv
```

## Grading a class

Grade one problem at a time for the whole class, enter scores in one spreadsheet, and let kilojoule write each student's rubric and the PDF to return.

[Grading from a folder](grading.md) does all of this a step at a time, with a command or a button for each. The functions it uses are below, for a class whose files are arranged another way.

```python
from kilojoule.rubric import (build_grading_packets, write_score_sheet,
                              fill_rubrics, split_grading_packets)

# 1. one PDF per problem with every student's work on it, to mark on a tablet
build_grading_packets(students, ["P1", "P2"], "Packets",
                      paper="Paper_Submissions/{student}*.pdf",
                      code="Code_PDFs/{student}-{problem}-code.pdf",
                      title_pages=1, paper_pages=[4, 5])

# 2. a score sheet and a mistake-codes file to fill in while marking
write_score_sheet("Exam-Rubric.md", students, "Scores.xlsx",
                  codes="Codes.csv", key="Scores-Key.pdf")

# 3. each student's scored rubric, and a gradebook file
result = fill_rubrics("Exam-Rubric.md", "Scores.xlsx", "Rubrics_Graded/{student}-Rubric.md",
                      codes="Codes.csv", pdf=True, totals="Totals.csv")
print(result.report())

# 4. each student's PDF to return: scored rubric, then their marked work
split_grading_packets("Packets", "Return/{student}.pdf", marked_dir="Packets_Marked",
                      prepend="Rubrics_Graded/{student}-Rubric.pdf")
```

`students` is a list of names, such as `["Doe, Jane", "Roe, Rick"]`. File patterns use `{student}` and `{problem}`, and may use wildcards.

For an assignment built with its worksheet (`kilojoule assignments build`), put each student's hand work beside their code first, and build the packets from those PDFs:

```python
from kilojoule.rubric import combine_handwork, build_grading_packets

# each student's notebook for each problem, exported with their scan's pages before each part
combine_handwork(students, ["P1", "P2"], notebook="Submissions/{student}/{problem}.ipynb",
                 handwork="Paper_Submissions/{student}*.pdf", output="Combined/{student}-{problem}.pdf")
build_grading_packets(students, ["P1", "P2"], "Packets", combined="Combined/{student}-{problem}.pdf")
```

Several are exported at once, one for every two of the computer's processors, up to 6; `jobs=2` does fewer. See [hand work](assignments.md#hand-work) for how the scan's pages are matched to parts.

### Grading numbered copies

An exam printed as [numbered copies](assignments.md#numbered-copies) is graded by number, so whoever grades doesn't see names. Everything above works with the copy numbers in place of the names:

```python
from kilojoule.assignments import sort_scans
from kilojoule.rubric import (read_covers, combine_handwork, build_grading_packets, write_score_sheet,
                              fill_rubrics, split_grading_packets, link_scores)

# 1. sort the class's stack by copy: Sorted/<number>.pdf, Sorted/covers.pdf and covers.csv
sort_scans("Scans/", maps="Exam-Worksheet.json", output="Sorted")
# 2. type each student's name into covers.csv from covers.pdf
copies = read_covers("Sorted/covers.csv")            # {"11254": "Doe, Jane", ...}

# 3. grade by number: {student} is the copy number from here on
combine_handwork(None, ["P1", "P2"], notebook="Submissions/{name}*{problem}*.ipynb",
                 handwork="Sorted/{student}.pdf", output="Combined/{student}-{problem}.pdf", copies=copies)
build_grading_packets(list(copies), ["P1", "P2"], "Packets", combined="Combined/{student}-{problem}.pdf")
write_score_sheet("Exam-Rubric.md", list(copies), "Scores.xlsx", codes="Codes.csv")
fill_rubrics("Exam-Rubric.md", "Scores.xlsx", "Rubrics_Graded/{student}-Rubric.md", pdf=True, totals="Totals.csv")
split_grading_packets("Packets", "Return/{student}.pdf", marked_dir="Packets_Marked",
                      prepend="Rubrics_Graded/{student}-Rubric.pdf")

# 4. join the numbers to the names
link_scores(copies, totals="Totals.csv", output="Totals-Names.csv",
            files={"Return/{student}.pdf": "Return_Named/{name}.pdf"}, covers_pdf="Sorted/covers.pdf")
```

- **The covers stay out.** `sort_scans()` leaves each copy's cover, where the student wrote their name, out of `<number>.pdf` and puts it in `covers.pdf`. Type the names into `covers.csv` (a `copy` and a `name` column) from it. `read_covers()` checks the list: each number's check digit, no copy listed twice, no name given to two copies, and (unless `require_names=False`) a name for every copy. Keep both files with the course's FERPA files.
- **The notebook loses the name.** A student's notebook names them, in its `Name = '...'` cell and what that cell shows. With `copies=`, `combine_handwork()` finds each notebook by `{name}` and exports a copy of it with the name replaced by `Copy 11254`, in every cell's text and output (as typed in the notebook, and as on the cover, also as `First Last` for `Last, First`). The copy is written beside the notebook under a name without theirs and deleted after. A cell where a part of the name is still found (`by J. Doe`) is listed, to check before the packets go to a grader.
- **The number the student typed** (`Copy = 48217`, which a numbered exam's notebook asks for) is checked against the cover's: a notebook with no number typed in, or another copy's number, is listed. A notebook the pattern doesn't find by name (a student filed under another name) is found by the number typed in it, and listed. The combined PDF, the packets, the score sheet and the rubrics are all by number.
- **Linking** comes after grading: `link_scores()` writes the totals by name (a `name` column, then `copy`, the problems and the total, sorted by name, for the gradebook), and copies each file to return to one named for the student, with their cover first when `covers_pdf=` is given. It lists copies with scores and no name, and students with no scores.
- **Sorting again keeps the names** already typed into `covers.csv`.
- From a terminal: `kilojoule rubric sheet Exam-Rubric.md --students Sorted/covers.csv -o Scores.xlsx` (the copy numbers, names typed in or not), and `kilojoule rubric link Sorted/covers.csv --totals Totals.csv -o Totals-Names.csv --file "Return/{student}.pdf=Return_Named/{name}.pdf" --covers-pdf Sorted/covers.pdf`.

#### Copies with different versions

When an assignment [deals versions or draws problems](assignments.md#versions-and-drawn-problems), each copy is graded by its own rubric. The functions are the same; the packets and the hand work need to know what was dealt:

```python
combine_handwork(None, ["P1", "P2"], notebook="Submissions/{name}*{problem}*.ipynb", handwork="Sorted/{student}.pdf",
                 output="Combined/{student}-{problem}.pdf", copies=copies, dealt="Exam-Rubric.md")
build_grading_packets(list(copies), ["P1", "P2"], "Packets", combined="Combined/{student}-{problem}.pdf",
                      dealt="Exam-Rubric.md")
```

- **`dealt=`** takes the assignment file or its page map. `"P1"` is whichever problem 1 a copy has; a problem's ID or name gives a packet of only the copies dealt it.
- **Packets are ordered by version**, with the version in each page's header, so all of version B is marked against one page of `<name>-Key.pdf`. `by_version=False` keeps the order of the list. With `versions: unique`, the key's tables at the front have a row for each copy.
- **The score sheet** has one set of rows for a problem's versions, since only the values differ. A number drawn from several problems has each one's rows, `P1-1`, `P1-2` …, and a copy is scored on the rows of the one it got; a score anywhere else is an error.
- **`fill_rubrics()`** fills in each copy's own rubric, with its version's values. The totals' "possible" row is blank where the copies' points differ.
- **`combine_rubrics("Exam-Rubric.md", copy="48217")`** gives one copy's rubric. Without `copy=`, a number drawn from several has them all, as `## Problem 1 (2 of 3): <title>`.
- **A notebook of the wrong version** (a student opened a neighbor's) is listed when the hand work is combined.
- **Correct answers are scored** against each copy's own version. Check the notebooks with `dealt=`, then score as usual:

  ```python
  check_submissions(None, notebook="Submissions/{name}*{problem}*.ipynb", copies=copies, dealt="Exam-Rubric.md")
  score_checks("Exam-Rubric.md", "Scores.xlsx")
  ```

  - **Only the problems a copy was dealt are checked,** with its version's `Student/` files. `problems` may be left out (every problem dealt, each by its notebook's name), or give names, IDs or `"P1"`. With `dealt=`, `build_grading_packets(checks="Checks/{student}-{problem}-Checks.pdf")` finds the Checks pages whichever of these names the packets use.
  - **Points go in the rows of the problem the copy has** (`P1-2.a.1`). The report and the Checks pages name the version, and a Checks page's items show that version's values. The score sheet's and the summary's item text has the first version's.
  - **A notebook of the wrong version** is still compared with the copy's own version, so most of it stays blank. It's listed, and noted on its Checks page and on the problem's row in the sheet.
  - **`summary.csv`** has a `by version` column (`A 6/7, B 0/6, C 7/7`). An item everyone with one version misses usually means an error in that version's solution.

### Checking the notebooks

`check_submissions()` runs each student's notebook for each problem and collects the values it ends with, so the answers it got right can be scored without a person (roadmap feature 23): `score_checks()` then puts their points in the score sheet ([Scoring correct answers](#scoring-correct-answers)).

```python
from kilojoule.rubric import check_submissions

result = check_submissions(students, ["Fin/"], notebook="Submissions/{student}/{problem}.ipynb", output="Checks")
print(result.report())
```

- **Each notebook runs from the top** in a kernel of its own (the notebook's, or `kernel_name=`), in a temporary copy of its folder, and goes on past errors. A cell that takes longer than `timeout=` seconds (60) is stopped, and the run goes on. Cells that export the notebook (`export_html`, `export_pdf`) aren't run.
- **A problem given by its folder** gives its name for `{problem}`, and its `Student/` files (data files, `.solution_hashes`) are copied in beside each notebook first. A problem given by name is used as it is.
- **What's collected:** each name bound to a quantity, a number or an array of numbers, and each entry of the states, processes and other quantity tables, named as code writes it (`temperature[2]`, `temperature['2s']`, `specific_heat_transfer[2, 3]`), with its value in base units and the units it was shown in. Names starting with `_`, modules, functions and what `from kilojoule.symbols import *` gave unchanged are left out.
- **`Checks/<student>-<problem>.json`** holds them, with the errors each cell raised (a cell stopped at the time limit as `Timeout`) and the cells not run. Values a cell after an error would have set are missing, so look at that work.
- **Checking again** runs only notebooks that are new or changed since their check was written; `again=True` runs them all.
- **Numbered copies:** give the copy numbers as `students`. When the notebooks are named for the students, give `copies=read_covers("Sorted/covers.csv")` and use `{name}` in the pattern. Each notebook is found and its typed number checked as [`combine_handwork()` does](#grading-numbered-copies), and the check and its Checks page are by number: the student's name is replaced in the errors, and the page leaves out the notebook's file name. (The check's `.json` still says which file it read.)
- **Copies with different versions:** `dealt=` gives each copy's own problems ([above](#copies-with-different-versions)).
- This runs students' code on your computer, as nbgrader does, in its own process. The kernel needs this kiloJoule (the last cell imports `kilojoule.rubric._collect`).
- From a terminal: `kilojoule rubric check --students names.txt --problem Fin/ --notebook "Submissions/{student}/{problem}.ipynb" -o Checks` (`--timeout`, `--kernel`, `--again`). For numbered copies, `--copies covers.csv --dealt Exam-Rubric.md` in place of `--students` and `--problem`.

### Scoring correct answers

`score_checks()` compares each student's check with the problem's answers (`Instructor/<name>-Answers.toml`, written by the build from the rubric items' values) and puts the points of every item answered correctly into the [score sheet](#score-sheet). Make the sheet first, from the same rubric.

```python
from kilojoule.rubric import score_checks

result = score_checks("Fin/Instructor/Rubric/Fin-Rubric.md", "Scores.xlsx", checks="Checks")
print(result.report())
```

Each value an item records is compared with the student's:

| Result | When |
| --- | --- |
| correct | The student's value of the same name (`hbar_i`, `temperature[2]`, however the index is written) agrees at the answers' 3 significant figures, rounded in base units as `check_solution()` rounds, with the same dimensions. Any units do: 0.00729 kW/(m²·K) is 7.29 W/(m²·K). `tol=5%` on the item's marker widens this. |
| renamed | Not correct under its name, but a value of the same dimensions under another name agrees. |
| close | The value of the same name is within 2%, or agrees apart from a slip: its sign, a factor of 1000, 273.15 (°C for K), or its units dropped (a plain number equal to the value in the solution's units or in base units). |
| wrong, missing | Something else, or no such name. |

- **An item is correct when all its values are**, and only an item correct under its own names is scored: its full points, green, with a comment saying what matched. Renamed and close values are never scored; [the grader's note](#the-graders-note) lists them. An item marked `manual` is never scored, and items with no values (`#=` lines, text, Markdown items) are graded by hand as before.
- **Nothing loses points automatically.** An item that isn't correct stays blank, and [a blank is not full credit](#entering-scores): once a problem has scores, `fill_rubrics()` lists every item still to score.
- **Only blank item cells are filled,** and none under a part or problem you've scored. Parts and problems aren't filled; they add up from their items.
- **Your number wins.** Type over an automatic score to change it. For a mistake code to take points off an item scored automatically, clear its cell: `fill_rubrics()` lists a code whose items all have numbers.
- **Checking again** refreshes the cells it filled: one no longer correct is cleared, and so is one under a part or problem you've scored since. A cell you typed a number in is left alone.
- **The rubric's problems:** a problem's rubric in its folder (`Instructor/Rubric/`) or an assignment file listing the problems' notebooks names them. Otherwise give `problems=[folder, ...]` in the rubric's order.
- **Close** is 2% unless `close="5%"` or a `kilojoule.toml` says otherwise:

  ```toml
  [grading]
  close = "5%"
  ```

- Close the sheet in Excel first. From a terminal: `kilojoule rubric score Fin/Instructor/Rubric/Fin-Rubric.md Scores.xlsx --checks Checks` (`--problem`, repeatable; `--close`; `--no-notes`).

#### The grader's note

What checking found, for the grader to read before marking, in three places:

- **A Checks page** per student and problem, `Checks/<student>-<problem>-Checks.pdf`. By part, it lists the items scored with the student's values, items correct but marked `manual`, values found under another name, close values with what's off, values not matched or not found, each beside the solution's; and at the top, the cells that raised errors, since what they would have set is missing. `build_grading_packets(..., checks="Checks/{student}-{problem}-Checks.pdf")` puts it first in each student's section, and `split_grading_packets()` leaves it out of what goes back to them.
- **The score sheet's comments.** Every item checked gets one on its cell: what matched for a score, what was found for a blank. A problem whose notebook raised errors gets one on its row listing them. A comment you wrote on a blank cell is kept, and that cell is left for you.
- **`Checks/summary.csv`**: an item per row, a student per column (`correct`, `manual`, `renamed`, `close`, `wrong` or `missing`), and how many students got each item. An item nearly everyone misses usually means an error in the rubric or the problem, not the class.

`notes=False` (`--no-notes`) writes the comments only.

### Grading packets

`build_grading_packets()` writes `<problem>-Grading.pdf` for each problem. Each one holds every student's paper pages for that problem, then their notebook PDF for it.

- Each packet starts with a contents page: a section per student, with Paper and Code under it and their page numbers. Every line links to its pages, and the bookmarks (the PDF reader's contents panel) have the same sections.
- With `combined=` in place of `paper=` and `code=`, each student's section lists their combined PDF's parts, from its bookmarks: `Hand work`, `Notebook`, `Hand work (a)`, `(a) …`, `Hand work (b)`, and so on.
- Every page is stamped at the top with the student's name and the problem.
- `paper_pages` gives the pages each problem takes in the printed exam. A scan with a different page count is flagged, and all its pages go in every problem's packet.
- A student with nothing for a problem gets a page saying so.
- `checks="Checks/{student}-{problem}-Checks.pdf"` puts each student's Checks page first in their section ([the grader's note](#the-graders-note)), stamped "for the grader"; it isn't returned to them.

Mark the packets, then export them with the marks into a folder. `split_grading_packets()` finds each marked copy by name (`P1-Grading.pdf`, or a name starting with it, such as `P1-Grading_annotated.pdf`). It refuses a copy with pages added or removed, since those pages can't be matched to students.

### Score sheet

The sheet is an Excel workbook with a row for each problem, part and item, and a column for each student:

| id         | points | item                                                               | Doe, Jane | Roe, Rick | Poe, Ann |
| ---------- | ------ | ------------------------------------------------------------------ | --------- | --------- | -------- |
| `P1`       | 90     | **Problem 1: …**                                                   |           | 83        |          |
| `P1 codes` |        | *Mistake codes*                                                    | C         |           |          |
| `P1.a`     | 20     | **(a) Determine temperature and pressure…**                        |           |           | 18       |
| `P1.a.1`   | 4      | State 1:                                                           | 3         |           |          |
|            |        | *Diffuser Exit Temperature: T₁ = T₀+V_aircraft²/(2·c_p,air) = 308.13 K* |           |           |          |
|            |        | *Diffuser Exit Pressure: p₁ = p₀·(T₁/T₀)^(k_air/(k_air-1)) = 105.86 kPa* |           |           |          |
| `P1.a.2`   | 3      | State 2                                                            | 3         |           | -        |
| `P1.a.3`   | 4      | State 3                                                            |           |           |          |
| …          |        |                                                                    |           |           |          |
| `P1.h`     | 10     | **(h) Draw the process…**                                          | 7         |           | 10       |

- **Problems and parts stand out.** A problem is a dark band and a part a light one, in bold, as are their scores; items are indented below their part. Student names are turned 90° so the columns stay narrow, and the id, points and item columns and the names stay in view as you scroll.
- **White cells are the ones to fill in.** The shaded cells, on the further lines of an item's text, take no entries.
- **The item column is plain text.** A spreadsheet can't show LaTeX, so math is written out (`T₁ = T₀+V²/(2·c_p) = 308.13 K`). An item's first line is on its row, and each further line is in smaller italics on a row of its own below, with no id. `key="Scores-Key.pdf"` also renders the full rubric with each row's id next to its item.
- **Save the sheet before running `fill_rubrics()`**, which reads it as last saved.
- **Leave the `id`, `points` and `item` columns as they are.** `fill_rubrics()` refuses a sheet whose rows or points no longer match the rubric, so scores can't land on the wrong items.

#### Entering scores

Score each student at whatever level suits their work:

- **Item by item**, like Doe above. A part or problem left blank is the sum of the scores under it.
- **A part or a whole problem at once**, like Poe's part (a) or Roe's problem. A score with nothing else entered under it stands for everything under it. Those items get `-` in the rubric, a dash in the PDF. Typing `-` in their cells, as for Poe's `P1.a.2`, is optional.
- **Both.** A score entered along with scores under it is checked against them: they have to add up to it, with none left out.
- **With mistake codes.** An item left blank that a code in the problem's `codes` row takes points off gets full credit less the code's points, like Doe's `P1.a.3` with code C below. A number entered for the item, or for a part or problem above it, is its score whatever the codes say, but the code's comment is still listed.

**A blank is not full credit.** Once anything is entered for a problem, every item in it needs a score in one of these ways. `fill_rubrics()` lists every blank, every score that doesn't add up and every entry it can't use, for all students at once, and writes nothing until they're fixed.

**A problem with nothing entered isn't graded yet.** Its part of the student's rubric is left blank, and their total in the report and the totals file waits for it. So you can grade one problem at a time across the class, and a student with no submission causes no errors.

### Mistake codes

Each code in `Codes.csv` takes points off and adds a comment to the student's rubric:

| code | item   | points | comment                                   |
| ---- | ------ | ------ | ----------------------------------------- |
| A    | P1.b.2 | -1     | Used the inlet mass flow for exit momentum |
| C    | P1.a.3 | -2     | Wrong sign on $Q_{out}$                    |
| C    | P1.a.4 | -1     |                                           |
| Z    | P1.k   | all    | No attempt                                |

- Write the code on the student's work as you mark it, and in their `codes` cell. Leave blank the items it takes points off, so their scores come from the code.
- `points` is what the code adds to the item's score, starting from full credit; scores stay between 0 and the item's points. `all` means no credit, and can name a whole part or problem.
- Several lines with the same code apply it to several items. The comment is listed once, under the first.
- Codes belong to the problem their items are in, so each problem can have its own `A`.

The sheet is the record of the grades. To change a grade, fix it there and run `fill_rubrics()` again. It replaces the rubrics it wrote, but not one written or edited some other way.

Grading packets need the `pypdf` package and score sheets need `openpyxl`: `pip install kilojoule[grading]` installs both.

## How it works

When a `%%kilojoule` cell with markers runs, it stores each marked item, including every stage of its equation's LaTeX, in its output's metadata. That data is saved with the notebook. `export_rubric()` reads it back in cell order, along with the markers and headings in Markdown cells.

Each item also stores what its line assigned: each target as the solution writes it (`temperature[2]`, `Wdot_T`) and its value, in base units and in the units it's shown in. An `if`'s item stores what its branch assigned, a marked `kj.Summary([...])` the quantities it lists, and a `[+]` line adds its values to the item before it. Text, `#=` lines, `==` checks and loops store none: their items are graded by hand. A value is the one the line left, even if the cell assigns the name again later. The build writes them in plain text, as [the answers](assignments.md#the-answers-and-their-hashes) in `Instructor/<name>-Answers.toml`, and hashes the `find` answers for students.

Run inside the notebook, `export_rubric()` also uses this session's results for cells whose saved source matches. That way a cell you ran but haven't saved yet still contributes current values.
