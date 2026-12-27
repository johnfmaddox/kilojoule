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
%%kilojoule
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
- A build writes the check cells itself ([check cells](#check-cells)). One written by hand (`kj.check_solutions(…)`) is usually `#[student locked]`, so students run it but can't change it.
- `student` and `locked` aren't display options, so `%%kilojoule` and the rubric ignore them.

### What's cleaned from kept cells

- Rubric items (`#[3]`, `#[-]`, `#[+]`), `student` markers and `find` markers are removed. A marker that also sets display options keeps them: `#[3 box]` becomes `#[box]`. A rubric item on a kept line is reported, since it may give part of the answer away.
- Markdown comments are removed, hidden points (`<!--[20]-->`) and grader notes included. A comment inside a code fence stays.
- Outputs and execution counts are cleared. Cell metadata is dropped, except tags and the locks.
- An image a kept Markdown cell shows from outside the solution's folder (`../attachments/schematic.jpg`) is embedded in the student version's cell as an attachment, so the student version needs no other folder. Files inside the solution's folder are copied beside it.
- A kept cell that calls `store_solutions()` is reported: it would write the answers. So is a `find` marker on a kept line, whose answer students would get.

## Answers and scaffolds

Mark the line that calculates each answer a part asks for with `find`, alone or with the rubric item's points:

```python
%%kilojoule
Wdot_T = mdot*(h[1] - h[2])   #[5 find]
eta_T = Wdot_T/Wdot_s         #[find]
```

The student version gets a cell in that part with a placeholder for each answer, in place of the part's first removed code cell:

```python
%%kilojoule
Wdot_T = ...   # [kJ/s]
eta_T = ...    # []
```

- **The target is written as in the solution**: `Wdot_T`, `T[2]`, `states[3, 'h']`.
- **In a loop's or an `if`'s body**, `find` marks the assignment on its line, and the units are those the value has when the loop is done: `h_bar = (Nu*k/D).to('W/m^2/K')  #[find]` inside a `while` that iterates on the properties.
- **The units are those the Find section declares** (`T_o = Unknown('degC')`), as students see them asked for; else **those of the value when the solution ran**, which `%%kilojoule` saves with the cell's output. Run the solution and save it before you export. An answer with no saved units (the solution wasn't run, or the line isn't in a `%%kilojoule` cell) gets no unit comment, with a warning. To ask for MW rather than kJ/s, convert in the solution: `(mdot*(h[1] - h[2])).to('MW')`.
- **Each part's answers share one cell**, in order. A part runs from its heading to the next part or question heading. `@c` files an answer under part (c), as it does a rubric item (`#[5 find @c]`). Answers before any part heading get a cell of their own, after the problem statement.
- **Where it goes:** in place of the part's first removed code cell, or after its last kept cell if none of its code is removed.
- **An answer that kept code already assigns gets none**, though declaring it `Unknown(...)` in a kept Find section doesn't count: that names the answer, and the student still calculates it. A kept `%%kilojoule` cell with `h_bar = ...  # [W/m^2/K]` is the scaffold, written by hand; the worksheet still gets the answer's line.
- The export's report lists each scaffold: `add  scaffold for part (a) in place of cell 7: Wdot_T`.

### Check cells

A build whose checks are `find` (the default, except for numbered copies and problems that are only for exams, whose default is `none`) puts a locked cell after each part's scaffold that checks the part's answers against the hash file (roadmap D86):

```python
# Check your answers: each is compared with the solution's, to 3 significant figures
kj.check_solutions(["Wdot_T", "T[2]"])
```

- Students run it but can't change or delete it. It shows each answer with ✓ (correct), a mark for its first figure right, or ✗; an answer not calculated yet shows as `??` with ✗.
- It names kiloJoule as the notebook's kept code imports it (`import kilojoule as kj`), or imports `check_solutions` itself.
- A part whose answers kept code assigns (a hand-written scaffold) gets its check after its last kept code cell.
- If kept code already calls `check_solutions()`, none are added, and the export says so: the hand-written cells can go.
- `export_student(checks="find")` (`student --checks find`) adds them outside a build; by default it adds none. The export's report lists them: `add  check for part (a) after its scaffold: Wdot_T`.

### The answers and their hashes

Building a problem or an assignment writes two kinds of file from the solution as saved (roadmap feature 23, D137, D146), so run and save it first:

- **The hash file**, `.solution_hashes`, holds the `find` answers' hashes only. It goes beside the student version, where the [check cells](#check-cells) check a student's answers against it, and beside the solution handed out (`Solution/`). Entries a solution's own `store_solutions()` cell wrote are kept in it too.
- **The answers**, `Instructor/<name>-Answers.toml` (beside the rubric, outside a problem folder), hold every scored rubric item in plain text: its number in the rubric (`a.3`, the score sheet's `P1.a.3`), its points and label, `manual` and `tol=`, which values are `find` answers, and each value its line assigned, in the units the solution shows. It's never handed out. Grading reads it to score answers automatically ([roadmap feature 23](roadmap.md#23-scoring-answers-automatically)).

```toml
["a.2"]
points = 4
label = "Power"
find = ["Wdot"]
value.Wdot = "1000 kJ/s"  # 1e+06 kg*m**2/s**3

["b.1"]
points = 2
label = "Read from the chart"
tol = "5%"
value.T = "25 degC"  # 298.15 K
```

For an exam, `checks: none` in the assignment file (or `build --checks none`) leaves the students' hash file out, so the answers can't be checked during the exam; it's the default when the assignment prints numbered copies, and for a problem whose `problem.toml` says only `kind = ["exam"]`; it's `checks: find` otherwise. What you say, in the file or with `--checks`, goes before these. The answers are written either way, and so is the solution's hash file, which students get only with the solution.

A hash of a value rounded to 3 figures can be undone by trying every 3-figure number, so the hash file hides the answers only from a student who doesn't try. That's why it holds only the answers students are asked for.

A notebook saved before kiloJoule recorded values has none to hash: the build says so. Run it and save it (or `build --execute`), then build again.

### `x = ...` in `%%kilojoule`

`x = ...` is a placeholder: the answer still to do.

- It's shown as the target, marked as an unknown, equal to a ?, in the units of its unit comment (`# [MW]`; `# []` is dimensionless), else those of its name or its table column (`h_2`, `T[2]`). The unit comment isn't shown.
- The cell's list of unknowns says it's still to do. A later line that uses it is an unknown that depends on it, so the student version runs from the top without errors before any work is done.
- It's bound to nothing: a value it held from an earlier run is removed, as for any unknown. In a plain cell, or with `%%kilojoule --strict`, it's Python's `x = ...`, which binds `Ellipsis`.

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

Run the solution and save it first: the states table, a figure drawn by code and the answer lines' units come from its outputs. A Given cell that was never run gets a warning.

- **The statement page**: the title, the Given section with its figures and tables, the outputs of the Given section's kept code cells (the states table, a calculation's given values) without their code (an empty states table left out, given values unnumbered), and the Find section. The title cell's byline, a paragraph all in italics (`*Jane Doe<br>University of Kentucky*`), isn't part of it. Without a Find section, the parts' questions are listed instead, and with no parts either, there's no Find.
- **Homework without a Given section**: the statement is headed **Problem**, and holds the question cells (`## Question 3` and the text under it, each headed by its question when there are several) and the kept Markdown cells before the first part (`## Challenge Problem`). A heading alone, such as `### Summary of Results`, is left out.
- **A work page for each part**: the part's label, question and points at the top, and at the bottom of its last page an answer line for each `find` answer, in the units of the student version's scaffold: $\dot{W}_T = \underline{\qquad\qquad}\ [\mathrm{kW}]$.
- **More pages for a part**: `pages=2` in the part heading's marker, as in `### (b) Exergy destroyed <!--[15 pages=2]-->`.
- **Parts sharing a page**: `space=1/2` in the part heading's marker gives the part half a page (`1/3`, `1/4`, `2/3` and so on, too), as in `### (a) Mass flow rate <!--[5 space=1/2]-->`. Parts in a row with `space=` share a page, as many as fit; a part with a share and none beside it gets the whole page. A dashed line runs between the parts, and each part's answer lines are at the bottom of its share. The page's label lists its parts, `(a), (b)`, and the map has each part's own label (`(a)`) and where it is on the page, which LaTeX records as the page goes out, along with where the page code is. `pages=` and `space=` don't go together.
- **Laid out by hand**: a raw cell with format `text/latex` in the Given section replaces the generated Given in the worksheet, for a `wrapfigure` (`wrapfig` is loaded), say. Raw cells aren't shown in the notebook, and a figure's path is used as written, relative to the notebook's folder.
- **The page map**, `<name>-Worksheet.json`, lists each page's label, kind (`statement`, `work` or `extra`), part, page within the part, and QR code; a shared page lists its `parts`. The same label is each page's footer and its PDF page label: `Statement`, `(a)`, `(b) 1/2`, `(b) 2/2`. In a notebook with several questions, labels start with the question's number as its heading gives it (`## Question 3` gives `Q3 Work`, `Q3 (a)`), or its place if the heading has none. The map is made from the labels LaTeX writes as each page goes out, so a statement that runs to a second page, or a part whose question doesn't fit its page, is in the map as it printed, with a warning.
- Figures that are attachments or embedded images are written to `<name>-Worksheet-files/`, or to `Worksheet-files/` in a problem folder's `Instructor/Rubric/` (a short name keeps their paths short of Windows' 260 characters). Figures that are files are used where they are.
- It needs pandoc and a LaTeX engine (xelatex, lualatex or pdflatex), as rubrics and `export_pdf()` do.

### QR codes and extra-work sheets

Every page has a QR code in its bottom right corner, so a printed worksheet scanned back in can be put in order and matched to its parts even when its page labels are lost.

- **The page code** reads `KJ1/K7Q2MX/3`: the format, the worksheet's **key**, and the page's number in the map. The key is six characters hashed from the worksheet's LaTeX. A worksheet written again unchanged has the same key; any change to it gives a new one, so scans of an old printing are never matched against a new page map. The map has the key and each page's code; the student version carries the key with the map.
- **Extra-work sheets**: `export_worksheet(extra=2)` (`--extra 2`) adds two sheets at the end, headed "Extra work" with a box for the part they continue (and the problem, in an assignment). Their code is `KJ1X/<key>`, the same on each. When hand work is placed, an extra sheet goes after the page before it, so students put it behind the part it continues; a sheet of their own paper can go there too, once [scans are sorted](#sorting-scans).
- **Size and place**: 12 mm, 5 mm from the paper's edges, on a white square, so the grid doesn't touch it. Scan at 200 dpi or more; the codes read at 150 dpi in testing.
- **Turning them off**: `codes=False` (`--no-codes`). They need TeX's `qrcode` package (in TeX Live and MiKTeX); without it the worksheet has no codes, with a warning.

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

With `engrpaper`, the statement is its `\problemstatementgivenfind`, every page is on its grid, and the page label is its center footer. Without it, the label is at the left of the footer and the title at the right. The profile is the one the notebook's `setup(..., profile=...)` names; `export_worksheet(profile=..., style=..., preamble=...)` and `--profile`/`--style` override it. A problem's worksheet has no problem number, course or term: the assignment adds those.

## An assignment

An exam or homework set is a short assignment file that lists its problems' notebooks. One command builds everything from it:

```markdown
---
title: ME321 - Fall 2026 - Exam 1
date: October 1, 2026
author: student_name
problems:
  - ME321-26Fa-Exam1-P1/ME321-26Fa-Exam1-P1.ipynb
  - ME321-26Fa-Exam1-P2/ME321-26Fa-Exam1-P2.ipynb
  - ME321-26Fa-Exam1-P3-Rubric.md
appendix:
  - ../ME321-Exam1-Resources.pdf
extra: 2
copies: 45
---

Closed book. Show your work on the pages provided.
```

```
python -m kilojoule.assignments build ME321-26Fa-Exam1-Rubric.md
```

```python
from kilojoule.assignments import build_assignment
build_assignment("ME321-26Fa-Exam1-Rubric.md")
```

Paths are relative to the file. A path is a problem's notebook, its [folder](#problem-folders), or a hand-written rubric for a problem without a notebook. A problem in a [bank](problems.md) can be listed by its ID, and copies can get different problems and versions: see [versions and drawn problems](#versions-and-drawn-problems). Run and save each notebook first. For each notebook, `build` writes:

- its student version, in the `student` folder beside it, as `export_student()` does;
- its rubric, `<notebook>-Rubric.md` beside it, as `export_rubric()` does. A rubric kiloJoule didn't write, or one with scores typed in, is kept, with a warning; `--overwrite` replaces it.

Beside the assignment file, named after it less any `-Rubric` (`ME321-26Fa-Exam1`):

- **`<name>-Worksheet.pdf`** (and `.tex`): a cover page, then each problem's statement and work pages, numbered in list order, then the appendix PDFs as they are.
  - The cover has the title, the date, a line for the student's name, the text below the front matter, and a table of the problems with their points and the total, from the rubrics.
  - Page labels start with the problem: `Cover`, `P1 Statement`, `P1 (a)`, `P2 (b) 1/2`, `Appendix` (`Appendix 2` with several).
  - With `engrpaper`, each problem's number goes in `\probleminfo[number=…]`, so it's in the header. The cover and the appendix pages are off the grid.
  - Every page has its QR code; `extra: 2` adds two extra-work sheets after the last problem, before the appendix (`--extra` overrides it), and `codes: false` leaves the codes out.
- **`<name>-Worksheet.json`**: the page map, with each page's problem (`kind` is `cover`, `statement`, `work`, `extra` or `appendix`), its QR code and the worksheet's key, the list of problems with their points, and the numbered copies' numbers.
- **`<name>-Copies.pdf`** (and `.tex`), with `copies: 45` (`--copies 45`): the [numbered copies](#numbered-copies) to print.
- **`<name>-Rubric.pdf`**: the assignment's rubric, as `render_rubric()` renders the same file.

A problem without a notebook is listed by its hand-written rubric (`P3` above). It's numbered and in the rubric, but it has no student version or pages in the worksheet.

The style and preamble come from the file's `profile:` if it has one, else from the profile the first notebook's `setup()` names. `--no-pdf` writes the `.tex`, the page map (assuming each statement takes one page) and the Markdown rubrics only. `--run` runs each student version and reports its errors.

> [!note]
> The text below the front matter is on the cover page and at the top of the rubric, so keep grading notes out of it.

### Numbered copies

For an exam, `copies: 45` (or `--copies 45`) writes `<name>-Copies.pdf`: 45 copies of the worksheet, one after the other, to print as one job. Each is the same exam with a number of its own, so pages can be graded without names and linked back to the student afterwards.

- **The number** is five digits: four random and a check digit (Damm's), so a misread or miswritten number fails its check instead of naming another copy. The numbers aren't in printing order and aren't tied to the roster, so a grader learns nothing from one.
- **Every page** has the copy code (`KJ1C/<key>/<number>`) at its top right, with the number printed below it, besides its page code. On engrpaper, the course in the header moves left to make room.
- **The cover** has the number in large print, the name line, and a note to write the name on that page only.
- **The notebook asks for the number.** Each problem's student version gets a cell `Copy = 0  # your exam's copy number…` with `check_copy(Copy)`, after its `Name = …` cell or else before its first code cell. `check_copy()` refuses 0 and a number whose check digit is wrong, so a mistyped number is caught during the exam, and shows `Copy 48217`. When grading, the number typed is checked against the cover's, and finds a notebook the name doesn't.
- **The numbers are kept.** They're in the page map, and a build with the worksheet unchanged (the same key) gives the same numbers, adding new ones when more copies are asked for, so copies already printed stay valid. A build without `copies:` keeps them in the map. A worksheet that's changed gets a new key and new numbers.
- **Names** aren't printed: students write theirs on the cover, and [sorting the scans](#sorting-scans) puts the covers in a PDF of their own, with a list of the numbers for the names to be typed in.
- **With a roster**, `build_assignment(roster="…/roster.csv")` (`--roster FILE`) makes a copy for each name, with the name printed on its cover, for an exam handed out by name. The roster is a text file with a name a line, or a CSV file (its `name` or `student` column, as Canvas exports it). The copies' PDF and the list of numbers and names (`<name>-Copies.csv`) go beside the roster, not with the course's files, and the copies' `.tex` is deleted.
- Copies need the QR codes, so `codes: false` and `copies:` together are an error. Compiling takes about a second a page with engrpaper, whose grid needs two passes (8 minutes for 45 copies of 11 pages), and under a second a copy without it.

### Versions and drawn problems

Neighbors can get different numbers, or different problems. `versions:` deals versions of the problems with [varied givens](problems.md#versions-of-a-problem), and `draw:` picks problems from a list:

```yaml
problems:
  - HT-0142                       # by its ID in a problem bank
  - problem: HT-0117              # version C, for everybody
    version: C
  - draw: 1                       # one of these on each copy
    from: [HT-0150, HT-0151, HT-0163]
  - draw: 2                       # two problems of the bank with these facets
    where: {geometry: tube bank, kind: exam}
versions: 4
copies: 45
```

- **`versions: 4`** deals versions A to D in turn, in printing order, so copies next to each other in the stack differ. A list picks the letters (`versions: [B, C, D]` keeps version A, the one in the bank, off the exam), and `versions: unique` gives every copy a [different exam](#a-different-exam-for-every-student). `--versions` overrides it. A copy has one letter, printed on its cover beside its number, for all its problems; one with no varied givens is the same on every copy.
- **`draw: 2`** makes two problem numbers. The problems it draws from are split between them, so no copy gets one twice, and each is used about equally often, never on two copies in a row when there's a choice. The draw comes from the assignment's name and the course's salt, so building again deals the same, and asking for more copies adds to it.
- **`from:`** lists IDs or paths; **`where:`** searches the banks as [`kj.problems.search()`](problems.md#searching) does. A search can find more problems as the bank grows, which changes the deal, so list the IDs for an exam once you've chosen.
- **A version that isn't built**, or whose source changed since, is drawn and run first. `python -m kilojoule.problems check ID --versions 4` beforehand shows whether the ranges are good.
- **Without `copies:`** everybody has the same: `version:` picks one version and `draw:` one draw. More than one version needs copies.

`build` reports what it dealt, and warns when two versions came out with the same values, when a version's text or figure still shows version A's value, and when the problems a number is drawn from have different points. It writes, besides the files above:

- **`<name>-Key.pdf`**, for graders: a page for each problem and version, with its given values and answers, then what each copy was dealt. It has the answers, so never hand it out. There are no names in it.
- **`<name>-Worksheet.pdf`** is the first copy's exam, to look over.
- **`<name>-Worksheet.json`** also lists every problem and version dealt (`choices`), each copy's (`dealt`), and the page lists of copies whose pages differ from the worksheet's.
- **`<name>-Problems/<ID>/`**, for a problem listed by its ID: its student version, rubric and answers for this assignment, with version B's in `Versions/B/`. In the bank, only the versions made are added, in the problem's `Versions/`. A problem listed by path keeps its files in its own folder.

#### A different exam for every student

`versions: unique` deals each copy values of its own, so no two exams are the same:

```yaml
problems:
  - HT-0117
  - HT-0142
versions: unique
copies: 45
```

```
python -m kilojoule.assignments build Exam1-Rubric.md                              # 45 copies, by number
python -m kilojoule.assignments build Exam1-Rubric.md --roster ferpa/roster.csv    # one for each student, by name
```

- **What's different:** each copy's problems get values no other copy has. If a problem runs out (its ranges give 18 sets of values and there are 45 copies), some copies share its values but differ in another problem, and the build says so. It stops if two whole exams would be the same: vary more givens, or give them wider ranges or smaller steps. A problem with no varied givens is the same on every copy, which the build lists too.
- **Different givens can have the same answer**, when a given cancels out of a part. The build lists the answers that copies share.
- **Version A isn't dealt**, since it's the one in the bank.
- **A folder to hand out for each copy**, `<name>-Handouts/48217/`, has that copy's exam as a PDF and its notebooks, with the copy number typed in (in a folder for each problem when there are several). With a roster, the folders are named for the students and go beside the roster. `handouts: true` (`--handouts`) makes them for any numbered copies, and `handouts: false` (`--no-handouts`) leaves them out.
- **For homework**, add `checks: find`: each folder then has the check cells and its own version's hashes.
- **Adding a copy later** (`copies: 46`, or a name added to the roster) leaves the copies already printed as they are, with their numbers, as long as the problems haven't changed. A student who leaves the roster keeps a copy, so nobody else's changes.
- **The key** starts with tables of every copy's values and answers, a row a copy, in the order of the copy numbers. Each copy's [filled rubric](rubrics.md#copies-with-different-versions) has its own values, and correct answers are scored automatically against the copy's own version.
- **The first build runs every version**, several at once, and draws its figures: about 8 minutes for 20 copies of two problems with their PDFs. Later builds run only what's new or changed.
- **The same exam built again next term deals the same values.** They come from each problem's ID, the version's letter and the course's [salt](problems.md#building-a-version), so give a new term's exam other problems, or its course folder a new salt.

A set number of versions is quicker to grade by hand, since a grader compares many copies with one page of the key; unique exams suit problems whose answers are mostly scored automatically.

#### Sorting and grading them

The scans sort as before, each copy by its own pages. Grading them by version is in [rubrics](rubrics.md#copies-with-different-versions).

> [!warning]
> Changing the problems, the versions or a statement gives the worksheet a new key and new copy numbers, and the build replaces the page map. After printing, don't build again with a change, or first save a copy of `<name>-Worksheet.json`: the printed copies sort and grade with that one.

## Hand work

A student does their hand work on the worksheet: on a tablet, annotating the PDF, or on paper, then scanned. When they export their notebook, the hand work goes beside the code, each part's pages just before that part's heading:

```python
from kilojoule.export import export_html, export_pdf
export_pdf(handwork="HW3-Worksheet-annotated.pdf")
export_html(handwork="HW3-Worksheet-scan.pdf")
```

- **The page map says which part each page is.** The student version carries its worksheet's map in its metadata, so the student needs no other file. The worksheet's PDF, when it's beside the solution, is copied beside the student version, for students to print. Export the worksheet before the student version, or use `build`, which does them in that order; `export_worksheet()` warns when a student version beside the solution carries another map.
- **An assignment's worksheet**, given to one of its problems' notebooks, is matched by the assignment's own map (`*-Worksheet.json`), looked for in the folders above the notebook, when its labels name the problems or its pages are as many as the assignment's. Publishing a course puts that map beside the worksheet as `.<name>-Worksheet.json`.
- **Matching pages to the map**: by the hand-work PDF's page labels first (an annotated copy of the worksheet usually keeps them, so pages may be missing or out of order), else by position when it has the worksheet's page count, or that count less the appendix (a scan handed in without it). Anything else goes at the start, whole, with a warning.
- **Where pages go**: the statement's pages (and, for the first problem of an assignment, the cover) at the start; each part's pages before its heading; a `Work` page before its question; an extra-work sheet after the page before it. A page parts share is cut between them, halfway between one part's answers and the next part's heading, each piece reaching 4 mm past the cut, and each part's piece goes before its heading. In an assignment, each problem's notebook takes only its own problem's pages, so the whole scan can be given to each.
- **Only the writing**: `crop=True` shows only the pieces of each page with writing on them, in the text just before the part, and leaves out the empty space between them. An answer's line is kept whole, with its label and units, when something is written on it. It works for a PDF written on and for a scan, which is first lined up with the worksheet.
- **Without the grid**: `remove_background=True` leaves out what the worksheet has printed, except the answers' lines that were used. It's for pages written on in a PDF. A scan keeps its background.
- **Both compare the pages with the worksheet's PDF**, beside the notebook (as `build` puts it) or beside the page map. A page is shown whole, with a warning, when there's no writing on it, when it can't be lined up, or when it's a sheet of the student's own. Look over a page in light pencil: marks too faint to tell from the paper can be left out. They need `pypdfium2`.
- **Grading** (`combine_handwork()`) always takes the whole pages, so the grader sees everything that was handed in.
- **Ink saved as annotations**, as many tablet apps save it, is drawn into the pages. A warning says so if a note can't be drawn.
- **In the PDF**, whole pages are included as they are (pdfpages), each block bookmarked: `Hand work`, `Hand work (a)`. The notebook's own headings keep their numbers.
- **In the HTML**, each page is an image (JPEG, about 300 KB a page). Turning pages into images needs `pypdfium2` (`pip install pypdfium2`) or `pdftoppm` (poppler's, or the one in TeX Live).
- Both need `pypdf` (`pip install kilojoule[grading]`). `page_map=` gives the map's `.json` when the notebook doesn't carry it, such as a solution notebook.

### Sorting scans

Pages scanned on paper lose the worksheet's page labels, and come back out of order, upside down, with blank backs and with sheets of the student's own. `sort_scans()` reads each page's QR code and writes each student's pages in the worksheet's order, labeled as the worksheet's pages are, so `export_pdf(handwork=...)` and grading take the result as they would an annotated copy:

```python
from kilojoule.assignments import sort_scans
result = sort_scans(["Scans/Doe.pdf", "Scans/Roe.pdf"], maps="Homework/")
print(result.report())
```

```
python -m kilojoule.assignments scan Scans/ --map Homework/
python -m kilojoule.assignments scan stack.pdf --map "HW3-Worksheet.json" --stack -o sorted/
```

- **The maps** are found by the key in the codes: give the page maps (`<name>-Worksheet.json`), student versions (which carry their maps), or folders to look for maps in. Maps written before the codes (step 7) have no key, so export those worksheets again.
- **One scan, one student**, by default; the sorted PDF has the scan's name, in `sorted/` beside the scans (`output=` or `-o` for another folder). With `stack=True` (`--stack`), a scan is a class's stack, each student's pages together: a new student starts where a page comes again or the worksheet changes (with the unread pages just before it, when they're as many as the pages before the one that came again, so a first page whose code didn't read stays with its student), and the PDFs are numbered `-01`, `-02`, …. A scan holding two worksheets is split by worksheet either way.
- **Pages the student added** (an extra-work sheet, a sheet of their own, a page whose code didn't read) follow the coded page before them in the scan, labeled after it: `(b) +1`, `(b) +2`, or `+1` before any coded page. Hand-work placement puts such a page with the page it follows. A page scanned twice is kept, as an added page after the first.
- **A page whose code didn't read** is taken for a missing page when it fills a gap exactly: one unread page between pages 2 and 4, with page 3 missing, is page 3. Before the first coded page and after the last, it fills the missing statement or work pages next to it. The report lists each such guess.
- **Turned pages** are turned upright, from the direction of their code; a page with no code read is turned like the coded pages on both sides of it.
- **Pages parts share** are cut between the parts, each piece reaching 4 mm past the cut and labeled with its part's label (`(a)`, `(b)`), so hand-work placement puts each before its part. The page code's corners say how the scan scaled, shifted and turned the page, so the cut follows the dashed line even on a crooked scan. A shared page whose code didn't read is kept whole, and the report says so; hand-work placement then cuts it where the map says, which is right for an unscaled scan.
- **Blank pages** with no code (the backs of a two-sided scan) are left out, when less than 0.02% of the page inside a 4% border is dark (`blank=`). The report lists them.
- **The report** (`result.report()`, and `scan-report.txt` beside the sorted PDFs) lists for each student the pages missing (statement, work and cover pages; the appendix isn't expected back), the guesses, the added pages and the extra-work sheets, whose part the grader should check.
- **Numbered copies**: when the pages have copy codes, all the scans together are one stack, in any order. Each copy's pages are written to `<number>.pdf`, without the cover, and the covers to `covers.pdf` (each labeled with its number), with `covers.csv` listing the numbers and an empty `name` column to type the names into from the covers, for [grading by number](rubrics.md#grading-numbered-copies). Keep both with the course's FERPA files, out of grading packets. A page whose copy code didn't read (or failed its check) goes with the pages scanned next to it, with the one before unless that copy has the page already and the one after doesn't, and the report lists it to check against the number printed on it. Pages with no copy anywhere near go to `no-copy.pdf`. The report also lists copies printed but not scanned.
- **Reading**: each page is rendered at 200 dpi (`dpi=`, `--dpi`), and a page with no code read is tried again at 300 dpi. Needs `zxing-cpp` and `pypdf`, and `pypdfium2` or `pdftoppm` to render: `pip install kilojoule[scan]`. `--dry-run` (`write=False`) reports without writing.

To grade, `combine_handwork()` does this for every student and problem, and `build_grading_packets(combined=...)` builds the packets from the results: see [grading a class](rubrics.md#grading-a-class).

## Files beside it

The student version is written to `student/<name>.ipynb` (`Student/<name>.ipynb` in a [problem folder](#problem-folders)), with the files it needs at the same relative paths, so the folder can be handed out as it is:

- Figures and links a kept Markdown cell shows (`![…](attachments/pan.png)`, `<img src="…">`). Figures only removed cells show are left behind, so a solution sketch doesn't leak.
- Files kept code names in a string, such as `pd.read_csv('Tables/air.csv')`, when they're files beside the solution.
- `.solution_hashes`: the `find` answers' hashes, written by `build` ([the answers and their hashes](#the-answers-and-their-hashes)), and by `export_student()` alone, outside a problem folder, a copy of the solution's own `.solution_hashes` if kept code calls `check_solutions()`. Run the solution first, so the hashes are current.
- Anything else the kept code reads: `export_student(include=["data.csv"])`.

The student version records the solution it came from and a fingerprint of its cells. `export_student()` replaces its own output freely, but not a file it didn't write (a CoCalc copy, say) or one edited since it wrote it, unless you pass `overwrite=True`.

## Problem folders

A problem can live in a folder of its own, in one layout everywhere: in a problem bank, in a course folder and in a student's copy of the course (roadmap D145). The source is at the top, and `build` writes a folder from it for each reader:

```
Cylinder in Crossflow/
├── Cylinder in Crossflow.ipynb                the source, which you edit
├── problem.toml, Figures/, Tables/ ...        its files
├── Student/                                   what students get (generated)
│   ├── Cylinder in Crossflow.ipynb            the student version
│   ├── Cylinder in Crossflow.md               it as Markdown
│   ├── Cylinder in Crossflow-Worksheet.pdf
│   └── .solution_hashes, Figures/ ...         the find answers' hashes, what it shows or reads
├── Solution/                                  the solution handed out (generated)
│   ├── Cylinder in Crossflow-Solution.ipynb   the source less its rubric and grading content
│   ├── Cylinder in Crossflow-Solution.md, .pdf, .html
│   ├── Cylinder in Crossflow-Worksheet.pdf
│   └── .solution_hashes, Figures/, Tables/ ...  what it needs
└── Instructor/                                only yours (generated)
    ├── Cylinder in Crossflow.md               the source as Markdown, markers and all
    ├── Cylinder in Crossflow-Answers.toml     every rubric item's answers, in plain text
    └── Rubric/
        └── Cylinder in Crossflow-Rubric.md, -Worksheet.tex, -Worksheet.json
```

Students get `Student/`, and `Solution/` when solutions are handed out; never the source or `Instructor/`. An `Instructor` folder (or a `problem.toml`) beside a notebook is what puts it in the layout: the first build makes one.

One command makes all of it, whatever the problem is for: a worked example, a homework problem, or an old exam problem used again as an example (D124):

```
python -m kilojoule.assignments build "Cylinder in Crossflow"
python -m kilojoule.assignments build "Cylinder in Crossflow" --execute    # run the source first
```

```python
from kilojoule.assignments import build_problem
build_problem("Cylinder in Crossflow")
```

It writes:

- **`Student/`**: the student version with the files it shows or reads, the worksheet's PDF, and the `find` answers' [hash file](#the-answers-and-their-hashes) (left out with `--checks none`, and for a problem that's only for exams).
- **`Solution/`**: the solution handed out. It's the source with its outputs, less what's only for grading: rubric, `find` and `student` markers (display options such as `#[box]` stay), rubric-only lines such as `#[+] Accept 600-605 K`, Markdown comments (hidden points and grader notes), cells that write answers or build (`store_solutions()`, `export_rubric()`, ...), and the rubric's record in the outputs' metadata. Beside it: its PDF and HTML, the worksheet's PDF, the hash file, and the files it shows, includes or names in code (`Figures/`, `Tables/`, ...).
- **`Instructor/`**: the [answers](#the-answers-and-their-hashes), and in `Rubric/` the rubric (if the notebook has rubric markers) and the worksheet's LaTeX and page map.
- **Markdown** of each notebook, beside it (D147): `Student/<name>.md`, `Solution/<name>-Solution.md` and `Instructor/<name>.md`, the last with every marker, to read without Jupyter. Outputs come out as display math, HTML and images (in `Markdown_files/` beside each, short, so a long title doesn't make the paths long); raw LaTeX cells are left out.

`--no-pdf` skips the worksheet's PDF, `--no-exports` the solution's PDF and HTML, `--run` runs the student version and reports its errors. `--execute` runs the source in its folder and saves it with its outputs, as Jupyter would: its kernel gets the notebook's path in `KILOJOULE_NOTEBOOK`, so a `kj.export_html()` cell works there too. `export_student()`, `export_worksheet()` and `export_rubric()` follow the layout by themselves for a source in it. In an assignment file, list the source (`Fin/Fin.ipynb`) or its folder (`Fin`); its rubric is `Fin/Instructor/Rubric/Fin-Rubric.md`.

To move a problem you already have into the layout:

```
python -m kilojoule.assignments layout "Ex7.3-Tube Bank/Jupyter/Ex7.3 Tube Bank.ipynb" --dry-run
python -m kilojoule.assignments layout "Ex7.3-Tube Bank/Jupyter/Ex7.3 Tube Bank.ipynb"
python -m kilojoule.assignments build "Ex7.3-Tube Bank"
```

The problem's folder is the notebook's, or its parent's when the notebook is in a `Jupyter` folder (`--folder` gives another). The notebook goes to the folder's top with the files beside it; the folder's other files stay where they are. What was made from the notebook (its `student` folder, worksheet, rubric and exports) is removed, for `build` to make again, and an `Instructor` folder is made. Links in the notebook's Markdown are rewritten to where their files went. A code cell that names a file by a path that no longer works is listed for you to check. A folder with other notebooks in it is refused: give the problem a folder of its own first.

A folder in the older layout, with its source in `Solution/<name>-Solution.ipynb`, moves the same way: `layout FOLDER` moves the source and its files up to the top, in place of the copies the older build put there, and removes the rest of what was generated. A file at the top that differs from `Solution/`'s copy is listed, and replaced by it.

`--version B` builds version B of the problem, its varied givens drawn, in `Versions/B/`: see [versions of a problem](problems.md#versions-of-a-problem).

What students get, and when, is listed in the course file: see [publishing a course](course-files.md#publishing-a-course).

Each build leaves a small record of the files it was made from (`Instructor/.kilojoule-build.json`, or `.<name>-Build.json` beside an assignment file), so kiloJoule can say what's out of date without building it. It's never published:

```python
from kilojoule.assignments import assignment_status, problem_status
print(problem_status("Homework/Fin"))            # Fin: out of date (sketch.png changed)
print(assignment_status("Homework/HW 7.md"))
```

In VS Code, [the instructor's extension](editor.md#building-and-publishing) shows this, and builds with a click. `python -m kilojoule.course build` builds [everything a course file lists](course-files.md#building-whats-out-of-date).

## From a terminal

```
python -m kilojoule.assignments student "ME325 HW1.ipynb"
python -m kilojoule.assignments student Homework/ --dry-run        # every solution under a folder
python -m kilojoule.assignments student "ME325 HW1.ipynb" --run    # and run it from the top
python -m kilojoule.assignments student "HW1.ipynb" -o handout/ --include data.csv --overwrite
```

- A folder stands for every notebook under it, outside `student` folders and less the student versions of problem folders.
- `--run` runs each student version from the top in a fresh kernel, in a copy of its folder, and lists the errors. It checks that the kept cells work without the removed ones, with the scaffolds' placeholders as unknowns. Two errors are expected and don't count as failures: the `Name = 'Jane Doe'` placeholder's, and an export cell's (`export_html()` can't find its notebook when no editor runs it).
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

- Each course's notebook pass: the migrate rule, `#[student]` marks and `find` markers in place of hand-written scaffolds.
