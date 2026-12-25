# Problem banks

A problem bank is a folder of problems you can search, sort and draw from, whatever course or term they're used in. Each problem is a [problem folder](assignments.md#problem-folders) with its solution notebook in `Solution/`, and is registered by a `Solution/problem.toml` that gives it an ID: the bank's prefix and a number, `HT-0142`. The ID stays the same when the problem's title or folder changes, and a number is never given twice, so an assignment, a gradebook or a note can name a problem for good.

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
│   │   └── Solution/
│   │       ├── Cylinder in Crossflow-Solution.ipynb
│   │       └── problem.toml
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

[applies_to]
geometry = ["circular cylinder", "flat plate", "tube bank", "circular tube"]
flow = ["external", "internal"]
convection = ["forced", "free"]
```

Each bank needs a prefix of its own. `exclude` lists folders in the bank, relative to it, that aren't part of it: their problem folders aren't the bank's, and `validate` doesn't ask for their IDs. Private banks are git repositories by topic (heat transfer, thermodynamics, fluids), so one problem can serve several courses.

## A problem

`Solution/problem.toml` sits with the solution, since it's yours: publishing a problem to students never copies it.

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

`new` writes `Solution/problem.toml` with the bank's next number, the title from the solution's first heading (without "Example 7.2:" and the like; `--title` gives another), the formulas its solution calls, and an empty `[applies_to]` to fill in. It keeps the number in `bank.toml` (`last`), so a deleted problem's number isn't given again. The bank is the nearest folder above with a `bank.toml` (`--bank` gives another). A problem that has an ID keeps it; `--renumber` gives it a new one, for a folder copied with its `problem.toml`. A notebook not yet in the problem layout moves in with `python -m kilojoule.assignments layout`.

From Python: `kj.problems.new_problem(folder, kind=["example"])`.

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
- `kind="exam"`, `topic="drag"`, `formula="zukauskas"` (the set's name optional), `bank="HT"`, `derived_from="HT-0140"`.

The result is a table in Jupyter and in a terminal, narrowed further with `.search(...)` and `.where(...)`; `.ids()` gives the IDs. `kj.problems.all()` lists every problem, `kj.problems.variants("HT-0140")` those derived from one, and `kj.problems.get("HT-0142")` one problem: its `folder`, `solution`, `bank` and the fields of its `problem.toml`. `get` forgives case and missing zeros (`ht-142`).

From a terminal:

```
python -m kilojoule.problems list [--bank HT]
python -m kilojoule.problems search WORDS... [--where FACET=VALUE]... [--kind KIND]
python -m kilojoule.problems show HT-0142
```

## Checking the banks

```
python -m kilojoule.problems validate
```

lists every problem in the banks' files: a file that isn't valid TOML, a missing or malformed ID, an ID another problem has (the second is skipped until it's renumbered), an ID with another bank's prefix, a kind or facet the bank doesn't list, a `derived_from` no bank has, fields kiloJoule doesn't know, two banks with one prefix, and problem folders with no `problem.toml`. Loading the banks in a notebook warns about the same things (`ProblemFileWarning`), skipping only what can't be used.
