# Checking and turning in homework

Before you turn a notebook in, it should run from the top without an error, and be saved as something anyone can open. Two commands do that for you:

```bash
uv run kilojoule homework check "HW1.1a.ipynb"
uv run kilojoule homework export "HW1.1a.ipynb"
```

Run them in a terminal in the notebook's folder. In VS Code, the [Homework view](editor.md#checking-and-turning-in-homework) runs them for you.

They read the file, so save the notebook first. They run a copy of it, in a fresh kernel, and never change yours.

## Checking

`check` runs the copy from the top, as **Restart and Run All** does, and says what it found:

```text
HW1.1a.ipynb
  1 cell stopped with an error:
    cell [7] (t_all = t_air + t_wall): NameError: name 't_wall' is not defined
  Answers: 1 of 4 right
    mdot   0.07455 kg/s  right
    Vdot   0.06269 m³/s  close: the first figure is right; check the rounding and units
    t_air  312 s         not right
    t_all                still to do
```

- **A cell's number**, `[7]`, is the one beside it after **Restart and Run All**. If a cell runs in your notebook but stops here, it uses something you've since changed or deleted, or a cell further down.
- **The answers** are the ones `kj.check_solutions()` checks in the notebook, all in one list.

## Making the files to turn in

`export` checks the same way, then fills a folder named `Submission` beside the notebook:

- the notebook, as it ran
- a copy anyone can open: a PDF, `HW1.1a.pdf`, or a page, `HW1.1a.html`, with its pictures inside it. Your course says which, and it makes that one

Upload what your course asks for. Errors and wrong answers don't stop it: it says what they are, and you decide.

A PDF needs LaTeX on your computer (MiKTeX on Windows, MacTeX on a Mac, TeX Live on Linux). If it isn't there, it says so before running anything.

| Option | What it does |
|---|---|
| `--handwork "pages.pdf"` | puts in your hand work: the worksheet's PDF, written on or scanned. Each part's pages go with that part |
| `--crop` | shows only the parts of your hand work's pages with writing on them, not the empty space |
| `--remove-background` | leaves out the worksheet's grid and print, if you wrote on its PDF (not from a scan) |
| `--format html`, `pdf` or `both` | makes that, whatever the course takes |
| `--code` | shows the cells' code in the page |
| `--export-style report` | prints it all in black, for a report ([A plainer look](exporting.md#a-plainer-look)) |
| `--timeout 600` | lets a cell take longer than 300 seconds |

## A whole assignment

Give the assignment's folder instead of a notebook:

```bash
uv run kilojoule homework export "Homework 3" --handwork "HW3 pages.pdf"
```

Every notebook in it that you've started goes in one `Homework 3/Submission` folder. The ones you haven't are left out, and it says so. Hand work on the assignment's worksheet is divided between its problems.

## Turning it in

```bash
uv run kilojoule homework turn-in "Homework 3"
```

opens the `Submission` folder and the web page your course takes homework on, such as the assignment's on Canvas. Upload the files there, signed in as yourself. kiloJoule sends nothing itself, and never needs your password or a key.

Give it what you gave `export`: the notebook, or the assignment's folder. If a notebook has changed since its files were made, it stops and says so, so you don't turn in old work. `--no-open` only prints where the files are and where they go.

## In Python

`kilojoule.homework.check(path)` and `export(path, handwork=..., format=...)` do the same and return what they found. `status(path)` says what was last done with a notebook and whether it has changed since, without running anything. It reads a small file they keep in the notebook's `.ipynb_checkpoints` folder.

## What a course takes

An instructor chooses in the course's `kilojoule.toml`, beside the profiles its notebooks use:

```toml
[homework]
format = "pdf"        # "html" (the default), "pdf" or "both"
turn_in = "https://canvas.example.edu/courses/123/assignments"

[homework.pages]
"Homework 3" = "https://canvas.example.edu/courses/123/assignments/456"
```

`turn_in` is where homework is turned in, and `[homework.pages]` gives an assignment a page of its own, by the name of its folder or notebook in the students' files. `turn-in` opens the assignment's page if there is one, and the course's otherwise. Without either, students aren't offered the step.

The nearest file that says, in the notebook's folder or one above it, is the one used. For a PDF, students need LaTeX, and pandoc too. List `pypandoc-binary` in the course's `pyproject.toml`, and `uv sync` brings pandoc.

> [!note] For instructors
>
> The answers come from the `.solution_hashes` file beside the notebook, which [student versions](assignments.md) have. A cell that calls `export_html()` or `export_pdf()` is skipped, as is one tagged `skip-execution`. The notebooks turned in are ones [`check_submissions`](rubrics.md) can read. For an assignment's hand work to be divided, its problems need the assignment's page map: [`publish`](course-files.md) puts it beside the worksheet, as `.<name>-Worksheet.json`.
