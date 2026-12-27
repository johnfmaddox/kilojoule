# Problem banks

A problem bank is a folder of problems you can search, sort and draw from, whatever course or term they're used in. Each problem is a [problem folder](assignments.md#problem-folders) with its source notebook at the top, and is registered by a `problem.toml` beside it that gives it an ID: the bank's prefix and a number, `HT-0142`. The ID stays the same when the problem's title or folder changes, and a number is never given twice, so an assignment, a gradebook or a note can name a problem for good.

```python
import kilojoule as kj
kj.problems.search("cylinder", kind="exam")
kj.problems.search(geometry="tube bank", formula="zukauskas")
kj.problems.get("HT-0142").folder
```

```
python -m kilojoule.problems search cylinder --kind exam
python -m kilojoule.problems search --where geometry="tube bank"
python -m kilojoule.problems show HT-0142
```

A problem can have [versions](#versions-of-a-problem) with other given values, drawn from ranges you mark on its givens. Assignments that draw problems from a bank are coming next ([roadmap feature 22](roadmap.md#22-problem-bank-and-varied-versions)).

## A bank

A bank is a folder with a `bank.toml`. Its problem folders can be nested in folders of its own, by topic or however you like:

```
heat-transfer/
├── bank.toml
├── External Convection/
│   ├── Cylinder in Crossflow/
│   │   ├── Cylinder in Crossflow.ipynb
│   │   ├── problem.toml
│   │   └── Student/, Solution/, Instructor/   (built)
│   └── Tube Bank/ ...
└── Internal Convection/ ...
```

`bank.toml` gives the bank's prefix, two to four capital letters, and the facets its problems may use, with their values:

```toml
schema = 1
prefix = "HT"
title = "Heat transfer"
description = "Problems for ME 325 and ME 590"
last = 142   # the highest number given so far, kept by `new`
exclude = ["Old Examples"]   # folders in it that aren't part of it (optional)
authors = ["Jane Doe"]       # its problems' authors, copyright and license,
copyright = "2026 Jane Doe"  # unless a problem gives its own (optional)
license = "CC-BY-4.0"

[applies_to]
geometry = ["circular cylinder", "flat plate", "tube bank", "circular tube"]
flow = ["external", "internal"]
convection = ["forced", "free"]
```

Each bank needs a prefix of its own. `exclude` lists folders in the bank, relative to it, that aren't part of it: their problem folders aren't the bank's, and `validate` doesn't ask for their IDs. Private banks are git repositories by topic (heat transfer, thermodynamics, fluids), so one problem can serve several courses.

## A problem

`problem.toml` sits with the source, since it's yours: publishing a problem to students never copies it (they get its `Student/` and `Solution/` folders only).

```toml
schema = 1
id = "HT-0142"
title = "Cylinder in Crossflow"
description = "Drag and heat loss of a pipe in an airstream"
kind = ["example", "exam"]
topics = ["external convection", "drag"]
minutes = 20
derived_from = "HT-0140"
formulas = ["heat_transfer.churchill_bernstein", "heat_transfer.hilpert"]

[applies_to]
geometry = "circular cylinder"
flow = "external"
convection = "forced"
```

- **`id`**: the bank's prefix and the problem's number.
- **`title`**, **`description`**: for lists and search. Give the problem's own title, not a course's numbering ("Cylinder in Crossflow", not "Example 7.2").
- **`kind`**: what it suits, `example`, `homework` or `exam`, for search. A problem that's only for exams, `kind = ["exam"]`, is built without answer checks for students, unless you ask for them ([more](assignments.md#the-answers-and-their-hashes)). To use an old exam problem as homework or an example, add that: `kind = ["exam", "homework"]`. Nothing else in the build depends on it.
- **`topics`**: free words to search by. **`minutes`**: about how long it takes a student.
- **`derived_from`**: the problem this one is a variant of (other unknowns, another geometry). Search lists a variant right after its problem.
- **`formulas`**: the library formulas the solution calls, written by `python -m kilojoule.assignments build`, so you can find every problem that uses a correlation.
- **`[applies_to]`**: the problem's facets, a value or a list of values, from those the bank's `bank.toml` lists.
- **`[vary]`** and **`require`**: the givens its [versions](#versions-of-a-problem) vary, and what each version must pass.

### Giving a problem its ID

```
python -m kilojoule.problems new "heat-transfer/External Convection/Cylinder in Crossflow" --kind example
python -m kilojoule.problems new heat-transfer/Internal*/*      # several, in order
```

`new` writes `problem.toml` with the bank's next number, the title from the solution's first heading (without "Example 7.2:" and the like; `--title` gives another), the formulas its solution calls, and an empty `[applies_to]` to fill in. It keeps the number in `bank.toml` (`last`), so a deleted problem's number isn't given again. The bank is the nearest folder above with a `bank.toml` (`--bank` gives another). A problem that has an ID keeps it; `--renumber` gives it a new one, for a folder copied with its `problem.toml`. A notebook not yet in the problem layout moves in with `python -m kilojoule.assignments layout`.

From Python: `kj.problems.new_problem(folder, kind=["example"])`.

### Authors, license, provenance and uses

A problem's file also says who wrote it, on what terms it may be shared, where it came from, and each time it was used or handed out:

```toml
authors = ["Jane Doe"]
copyright = "2026 Jane Doe"
license = "CC-BY-4.0"

[provenance]
origin = "adapted"
source = "Bergman et al. (2011), Example 7.4"

[[used]]
course = "ME321"
term = "Spring 2023"
assignment = "Exam 1"
kind = "exam"

[[used]]
course = "ME321"
term = "Summer 2026"
assignment = "Exam 1"
kind = "exam"
date = 2026-06-12
solutions = true
```

- **`authors`**, **`copyright`**, **`license`**: who wrote it, and the terms it may be shared on: an [SPDX identifier](https://spdx.org/licenses/) such as `CC-BY-4.0`, or `All rights reserved`. A bank's `bank.toml` can give all three for its problems; a problem's own override the bank's, and `show` marks the ones it inherits.
- **`[provenance]`**: where it came from. `origin` is `original` (its authors wrote it), `adapted` (from a source, changed), `copied` (from a source as it is) or `unknown`. `source` cites what it's from, and `reference` (a [kiloJoule reference](sources.md) key), `url` and `note` say more. An adapted or copied problem needs a source, unless `derived_from` names it.
- **`[[used]]`**: one table each time the problem was used. `course` and `term` are needed; `term` can be written `sp23`, `Su26`, `2023sp` or `Spring 2023`. `assignment` says what it was in (`Exam 1`, `Exam 1, P2`, `HW 3`), and `kind` what that was (`example`, `homework`, `exam`, `quiz`, `project`, `practice`). `version` is the version handed out, `date` the day, `instructor` who used it if not its author. `solutions = true` says its solution was handed out too, and `public = true` that it was posted publicly (a public repository or web page), not only to the class.

Record a use from a terminal, for one problem or several:

```
python -m kilojoule.problems used HT-0142 HT-0150 --course ME321 --term sp23 --as "Exam 1" --kind exam
python -m kilojoule.problems used HT-0142 --course ME321 --term su26 --as "Exam 1" --kind exam --date 2026-06-12 --solutions
```

`used` adds a `[[used]]` table to the problem's file, written the long way (`term = "Spring 2023"`), and skips a use the file has already (the same course, term, assignment and version). Options `--version`, `--public`, `--instructor` and `--note` fill in the rest. From Python: `kj.problems.record_use("HT-0142", "ME321", "sp23", "Exam 1", kind="exam")`.

## Where banks are found

Where formula sets are, in this order:

1. kiloJoule's own (none yet; Module 0's practice problems will be);
2. installed packages that declare a `kilojoule.problems` entry point;
3. `problems/` in your own settings folder (`%APPDATA%\kilojoule` on Windows, `~/.config/kilojoule` elsewhere);
4. `problems/` beside a `kilojoule.toml` in the working folder or a folder above it (a course's);
5. wherever a `kilojoule.toml` lists them, yours or a course's, each path relative to the file:

```toml
[problems]
banks = ["~/Banks/heat-transfer", "../Banks/thermodynamics"]
```

Each place is a bank itself, or a folder of banks, one in each folder with a `bank.toml`. `python -m kilojoule.problems banks` lists the banks found and the places looked in. After adding or editing a problem in a running notebook, `kj.problems.reload()` reads the banks again.

## Searching

`kj.problems.search(text, **conditions)` finds the problems with every word of `text` in their ID, title, description, topics, kind, facets, or the names of the formulas they use, then keeps those meeting every condition:

- a facet: `geometry="tube bank"`, or a list, any of whose values will do: `flow=["internal", "external"]`;
- `kind="exam"`, `topic="drag"`, `formula="zukauskas"` (the set's name optional), `bank="HT"`, `derived_from="HT-0140"`;
- `author="Jane Doe"`, `license="CC-BY-4.0"`, `origin="original"`;
- `course="ME321"` or `term="sp23"`: used in that course or term; `public=False`: never posted publicly.

`.unused(since="fa25", course="ME321")` keeps the problems not used in that course in Fall 2025 or after, and `.unused()` those never used: for an exam, problems students haven't seen lately. When any problem in a list has been used, the table shows when it was last used.

The result is a table in Jupyter and in a terminal, narrowed further with `.search(...)` and `.where(...)`; `.ids()` gives the IDs. `kj.problems.all()` lists every problem, `kj.problems.variants("HT-0140")` those derived from one, and `kj.problems.get("HT-0142")` one problem: its `folder`, `notebook` (the source), `bank` and the fields of its `problem.toml`. `get` forgives case and missing zeros (`ht-142`).

From a terminal:

```
python -m kilojoule.problems list [--bank HT]
python -m kilojoule.problems search WORDS... [--where FACET=VALUE]... [--kind KIND]
python -m kilojoule.problems search --kind exam --unused-since fa25 --course ME321
python -m kilojoule.problems show HT-0142
```

`--unused-since ever` lists problems never used.

### Browsing with widgets

```python
kj.problems.browse()
kj.problems.browse("cylinder", kind="exam", unused="fa25")
```

**`kj.problems.browse()`** searches the same way with widgets, for choosing an assignment's problems:

- **A search box** that narrows the list as you type.
- **A drop-down for each thing that would narrow the list:** bank, kind, topic, each facet the banks list, and the courses the problems were used in. Each value shows how many problems it leaves; "any" takes the choice away.
- **Not used since:** a term (`fa25`) keeps the problems not used in it or after; `never` (or `ever`, as on the command line) those never used.
- **The list of problems found,** variants after the problem they're derived from. Pick one to see what its `problem.toml` says and its statement under **Problem** (its figures named, not shown). **Table** shows the search's table.
- **Add to assignment** gathers problems for an assignment file: **Assignment** gives its `problems:` lines, each problem's source notebook (`Fin/Fin.ipynb`) relative to the working folder, with their minutes added up. **Take it out** and **Empty the assignment** undo it. Clear keeps the assignment.
- **Find them** is the search as a line of code, and **Use it** the line that gets the problem picked, `kj.problems.get("HT-0142")`. Each box has a **Copy** button.

It needs ipywidgets: `pip install "kilojoule[widgets]"`. Without it, `browse()` warns and shows the search's table instead. Open the notebook in the folder the assignment file will be in, or pass `relative_to=` its folder, so the paths are right.

## Versions of a problem

A **version** is one set of given values for a problem, named by a letter: `A` is the notebook as written, and `B`, `C` … are drawn from ranges you give (roadmap D129–D132). Each version is built like any problem, so it gets its own student version, worksheet, rubric, answers and solution.

### Which givens vary

Mark a given's line with the values it can take, in the line's units:

```python
D = Quantity(25, 'mm')          #[vary=20..40 step=5]
V = Quantity(15, 'm/s')         #[vary=5,10,15,20]
T_s = Quantity(100, 'degC')     #[vary=60..120]
air = kj.realfluid.Properties('Air')   #[vary=Air,Nitrogen]
```

- **A range with a step** takes the values from one end to the other, written to the step's decimals (`0.1..0.3 step=0.05` gives `0.10`, `0.15` …). **Without a step**, a value anywhere in the range is drawn and rounded to 2 significant figures.
- **A list** takes one of its values, numbers or text, as written.
- **The line still runs as written:** its value is version A's, and needn't be in the list. The line sets one name and holds one number (or, for text, one string): `Quantity(20 + 273.15, 'K')` can't be varied.
- The marker can share a rubric item's brackets (`#[3 vary=1..2]`). `%%kilojoule` ignores it, and the student version and solution leave it out.

`problem.toml` can say the same in a `[vary]` table, and more:

```toml
require = ["T_s > T_inf + 20 delta_degC"]   # each version must pass these

[vary]
T_inf = "15..25 step=5"                     # as a marker says it
V = [5, 10, 15, 20]
h = { range = "10..1000", distribution = "log" }          # log-uniform, 2 significant figures
fluid = { values = ["Air", "Nitrogen"], weights = [3, 1], labels = { Nitrogen = "nitrogen" } }

[[vary.sets]]                               # values that go together
names = ["material", "epsilon"]
values = [["Aluminum", 0.09], ["Steel", 0.6], ["Brick", 0.93]]
labels = { Aluminum = "polished aluminum", Steel = "oxidized steel", Brick = "red brick" }
```

- **`weights`** make some values likelier than others (a weight of 0 leaves one out). **`labels`** say how the statement writes a text value.
- **`[[vary.sets]]`** draws a row: the givens in `names` take its values together.
- **A given is varied in one place:** a marker or `problem.toml`, not both. The line `problem.toml` varies is the first that sets the name to a literal.
- **`require`** lines are Python, with a number followed by units read as a quantity (`20 delta_degC`).

### The statement

A version is a copy of the source with the drawn values written in: the given lines' literals, and the statement's values that you mark. In Markdown, put `<!--[given D]-->` right after the `$…$` span or the word that shows D's value:

```markdown
Coffee at $85^\circ\mathrm{C}$<!--[given T_0]--> fills the mug with $0.35\ \mathrm{kg}$<!--[given m]--> of
Air<!--[given fluid]-->.
```

In a raw LaTeX cell, `%[given D]` after the value does the same. The number in the span that equals version A's value is replaced, so `$D = 25\ \mathrm{mm}$` becomes `$D = 30\ \mathrm{mm}$`; for text, the label or value just before the marker. The comments don't show in Jupyter, the worksheet or the exports, and you still see version A's values when you edit.

The build warns when version A's value of a varied given is still in a version's Markdown or raw text, which catches a value left unmarked. A different quantity can have the same number (a 25 mm pipe in a room at 25 °C), so read the warning as a place to check.

### Drawings

A figure the notebook's code draws from the givens follows them: draw it in a kept (`#[student]`) code cell of the Given section, and it's in each version's notebook and worksheet, to scale if the code draws it so.

An SVG drawing keeps version A's values in its labels, like the statement, and each version gets its own copy with its values written in:

- **A label that names the given** needs no marking: `$T_\infty$ = 20 °C` is `T_inf`'s when `T_inf` is 20 in version A. A percentage is the given times 100 (`$\phi$ = 70%` for `phi = 0.70`).
- **Any other label** (`2.0 mm deep`, or a fluid's name) is marked with the ID `given-b`, for the given `b`: `gid="given-b"` on the text in matplotlib (`ax.text(..., gid="given-b")`), or the Object ID in Inkscape's Object Properties, or the `id` in the SVG file. `given-b-u_m` marks a label showing both values, and a number tells apart two labels of one given (`given-b-2`), since an SVG's IDs are unique.

The label is drawn again in its font, size and color. Only labels change: the drawing's proportions stay version A's.

A notebook usually embeds the drawing's PNG, and a worksheet laid out by hand includes its PDF. Keep the SVG with the same name beside them (in the problem's folder, for an embedded picture), and [Inkscape](https://inkscape.org) makes the version's PNG and PDF from the filled SVG, about 6 seconds a drawing. Only the computer that builds versions needs it. Without it, the build warns that they still show version A's values, and finishes them once it's installed.

The build warns when a drawing still shows version A's value of a varied given in a label it can't tell is the given's, and when a label names a given but shows another number (`D = 2.5 cm` where the line says 25 mm). A drawing with no SVG can't be read or changed, so check that a PNG alone shows no varied value. Changing a drawing makes the versions that show it out of date.

### Building a version

```
python -m kilojoule.assignments build "Coffee in a Travel Mug" --version B
```

draws version B, writes the copy to `Versions/B/` (with the folder's other files: figures, data), runs it, and builds that folder as a problem folder: `Versions/B/Student/`, `Solution/` and `Instructor/`. `Versions/B/version.toml` records the problem's ID, the values drawn, the source's hash, and any draws rejected and why. `--version A` is refused: version A is the problem folder itself.

**The draw is seeded** by the problem's ID, the letter, and a salt (roadmap D131), so version B is the same every time it's built, on any computer with the salt. The salt is a file, `.kilojoule-salt`, found in the problem's folder or a folder above it:

```
python -m kilojoule.problems salt Courses/HT        # makes Courses/HT/.kilojoule-salt
```

Keep it out of anything published, since anyone with the notebook and the salt can draw the same versions. Without one, the build warns and draws without it. Copy it along with a bank you share, so others build the same versions.

**Checking a draw** (D132): each draw is run from the top in a fresh kernel, as `build --execute` runs a source, and drawn again (up to 20 times) when:

- a cell raises an error (one the source's saved outputs show too doesn't count);
- a library formula is used out of its range (the note `%%kilojoule` shows under the line, or the warning outside it), or a property is looked up beyond its model's range;
- the solver doesn't solve: a block it couldn't solve, or a `find` answer left unknown;
- a `find` answer isn't finite, or breaks its kind's sign, as the solver's default bounds have it: an absolute temperature, pressure, specific volume, density, mass, length, area, volume, time or amount that isn't positive, or a quality (`x`) outside 0 to 1. A difference (`delta_degC`, a name starting with `Delta`) can be negative;
- a `require` line fails.

A draw with every value the same as version A's is drawn again without running. If all 20 draws are rejected, the build stops and says why.

### Checking the ranges

```
python -m kilojoule.problems check HT-0003 --versions 10
```

draws versions B, C … as `build --version` would, in a scratch folder, and reports:

```
Versions: 6 of 6 drawn (8 draws run)
  version B: T_0 = 85, T_inf = 15, m = 0.45
  ...
  version F: T_0 = 95, T_inf = 25, m = 0.3 (2 draws rejected)
  version F has the same values as version D
Rejected draws:
  a require line failed: 2
    T_1 < T_0 - 2 delta_degC
    given ranges: T_0: rejected at 70, below 85, the smallest that passed
Each given varied alone:
  T_0: changes an answer
  T_inf: changes an answer
  m: changes an answer
```

It lists the rejected draws by cause, with a few of the messages, and names a given whose rejected values all lie beyond those that passed (or, for text, values that never passed), which points at the range to narrow. Then it varies each given alone from version A and compares the `find` answers with the source's saved ones: a given that changes no answer is listed, since its version would be the same problem. That needs the source run and saved. `--no-sensitivity` skips it, and `--kernel` and `--timeout` set how the versions run. Each run takes a few seconds, for the kernel's start.

Two letters can draw the same values when the ranges are narrow; the check lists them. A solution that reads a chart by eye can only vary the givens that reading doesn't depend on, unless the reading becomes a library lookup.

From Python: `kj.problems.make_version(folder, "B")`, `kj.problems.check_versions("HT-0003", 10)` and `kj.problems.read_plan(folder)` (the varied givens).

A course file publishes a version per offering with `vary: offering` (see [publishing a course](course-files.md#publishing-a-course)), and an assignment file deals versions to an exam's numbered copies (see [versions and drawn problems](assignments.md#versions-and-drawn-problems)), or gives every student [an exam of their own](assignments.md#a-different-exam-for-every-student).

## Checking the banks

```
python -m kilojoule.problems validate
```

lists every problem in the banks' files: a file that isn't valid TOML, a missing or malformed ID, an ID another problem has (the second is skipped until it's renumbered), an ID with another bank's prefix, a kind or facet the bank doesn't list, a `derived_from` no bank has, fields kiloJoule doesn't know, two banks with one prefix, and problem folders with no `problem.toml`. It checks the authors, license, provenance and uses too: an origin it doesn't know, an adapted or copied problem with no source, a use with no course or a term it can't read, a kind, date or `true`/`false` it can't read, and a use given twice. Loading the banks in a notebook warns about the same things (`ProblemFileWarning`), skipping only what can't be used.

`validate --strict` also lists the problems that give no authors, license or provenance (nor does their bank), and the adapted or copied problems that were posted publicly, whose sources' terms you'll want to check.
