# The `kilojoule` command

What kiloJoule does outside a notebook is one command, `kilojoule`, followed by what to do:

```bash
kilojoule course update                    # get a course's latest files
kilojoule homework export "HW1.1a.ipynb"   # make the files to turn in
kilojoule migrate --write "Ex13.1 Mass Fractions.ipynb"
```

`kj` is short for `kilojoule`: `kj course update` is the first of these. `kilojoule` alone lists what it can do. `--help` after any part of a command says what comes next: `kilojoule homework --help`, `kilojoule homework export --help`.

## The commands

For a course's students:

| Command | What it does | Its steps |
|---|---|---|
| [`kilojoule course`](course-files.md) | Gets a course's latest files | `update` |
| [`kilojoule homework`](homework.md) | Checks a homework notebook, and makes the files to turn in | `check`, `export`, `turn-in` |
| [`kilojoule settings`](settings.md) | Shows the settings files a notebook reads, and what's wrong with them | `files`, `check`, `schema` |

For its instructor:

| Command | What it does | Its steps |
|---|---|---|
| [`kilojoule assignments`](assignments.md) | Makes what students get from solution notebooks, and sorts scans | `student`, `worksheet`, `build`, `layout`, `scan` |
| [`kilojoule course`](course-files.md#publishing-a-course) | Builds and publishes what a course file lists | `build`, `publish`, `versions` |
| [`kilojoule problems`](problems.md) | Finds, numbers and checks the problems in a bank | `list`, `search`, `show`, `new`, `used`, `validate`, `banks`, `check`, `salt` |
| [`kilojoule questions`](questions.md) | Checks, hands out and scores conceptual questions | `new`, `check`, `student`, `key`, `responses`, `score` |
| [`kilojoule rubric`](rubrics.md) | Writes, combines and renders grading rubrics | `export`, `render`, `combine`, `sheet`, `fill`, `link`, `check`, `score` |
| [`kilojoule walkthrough`](walkthroughs.md) | Makes a page that plays a solution, a step at a time | none: it takes the notebooks or Markdown files |
| [`kilojoule grading`](grading.md) | Grades an assignment from a folder, step by step | `new`, `status`, `sort`, `check`, `sheet`, `score`, `combine`, `packets`, `fill`, `return`, `link` |

For anyone's notebooks and formulas:

| Command | What it does | Its steps |
|---|---|---|
| [`kilojoule migrate`](migrating.md) | Rewrites notebooks written for an older kiloJoule | none: it takes the notebooks |
| [`kilojoule formulas`](formulas.md#pages-for-a-set) | Checks formula sets, or writes their docs | `validate`, `docs` |

The [VS Code](editor.md) and [JupyterLab](jupyterlab.md) extensions run the students' commands from their Homework view, and VS Code's instructor extension runs the builds and the grading steps.

## If the command isn't found

Installing kiloJoule puts `kilojoule` among that Python's programs. A terminal finds it when that Python's environment is the one in use:

- **In a course folder set up with uv:** `uv run kilojoule course update`. uv uses the folder's environment without your activating it. `uv run kj course update` is the same.
- **In an environment you've activated** (a virtual environment, or conda's): `kilojoule course update`.
- **Anywhere else,** ask a Python that has kiloJoule: `python -m kilojoule course update` is the same command.
