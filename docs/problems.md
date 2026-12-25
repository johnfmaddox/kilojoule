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

Varied versions of a problem, and assignments that draw problems from a bank, are coming next ([roadmap feature 22](roadmap.md#22-problem-bank-and-varied-versions)).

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
- **`kind`**: what it suits, `example`, `homework` or `exam`, for search. The build doesn't depend on it: any problem builds the same way.
- **`topics`**: free words to search by. **`minutes`**: about how long it takes a student.
- **`derived_from`**: the problem this one is a variant of (other unknowns, another geometry). Search lists a variant right after its problem.
- **`formulas`**: the library formulas the solution calls, written by `python -m kilojoule.assignments build`, so you can find every problem that uses a correlation.
- **`[applies_to]`**: the problem's facets, a value or a list of values, from those the bank's `bank.toml` lists.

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

## Checking the banks

```
python -m kilojoule.problems validate
```

lists every problem in the banks' files: a file that isn't valid TOML, a missing or malformed ID, an ID another problem has (the second is skipped until it's renumbered), an ID with another bank's prefix, a kind or facet the bank doesn't list, a `derived_from` no bank has, fields kiloJoule doesn't know, two banks with one prefix, and problem folders with no `problem.toml`. It checks the authors, license, provenance and uses too: an origin it doesn't know, an adapted or copied problem with no source, a use with no course or a term it can't read, a kind, date or `true`/`false` it can't read, and a use given twice. Loading the banks in a notebook warns about the same things (`ProblemFileWarning`), skipping only what can't be used.

`validate --strict` also lists the problems that give no authors, license or provenance (nor does their bank), and the adapted or copied problems that were posted publicly, whose sources' terms you'll want to check.
