# Grading from a folder

Grade an assignment one step at a time, from students' scans and notebooks to a PDF for each to get back. The work stays in one folder, and every step says whether it's done, out of date, or has something to look at.

The steps are buttons in [VS Code](editor.md#grading), or commands you type in the folder:

```bash
python -m kilojoule.grading new "../../ME325/Exams/Exam 1/Exam 1.md"   # start: write grading.toml
python -m kilojoule.grading                                            # how each step stands
python -m kilojoule.grading sort                                       # do one
```

They use the functions in [Grading rubrics](rubrics.md#grading-a-class), where each is explained and has more options.

> **Student records.** The folder holds names, work and scores. Keep it apart from the course's files, and out of any git repository. The status says so if it's in one.

## The folder

`new` writes a `grading.toml` that says what's graded:

```toml
assignment = "../../ME325/Exams/Exam 1/Exam 1.md"
students = "Roster.csv"
```

| Key | What it is |
| --- | --- |
| `assignment` | an [assignment file](assignments.md#an-assignment), or a problem's folder; build it first |
| `students` | the class list: names one a line, or a CSV file with a `name` column. Without one, the students are those with a folder in `Submissions` or a scan |
| `notebooks` | where each student's notebooks are, `Submissions/{student}/*{problem}*.ipynb` unless you say. `false` if there aren't any |
| `scans` | the folder of scanned worksheets, `Scans` unless you say |
| `stack` | `true` if a scan holds several students' worksheets, for worksheets that aren't numbered copies |
| `timeout` | the seconds a cell may take when a notebook is checked, 60 unless you say |

Put the scans and notebooks in it. Reading scans and writing packets need `pip install "kilojoule[grading,scan]"`. A scan that isn't of [numbered copies](assignments.md#numbered-copies) is named for its student: `Doe, Jane.pdf`.

## Get it ready

| Step | What it does | Makes |
| --- | --- | --- |
| `sort` | reads the code on each scanned page, and puts each student's pages in order | `Sorted/` |
| *names* | for numbered copies, by hand: type the name on each cover in `covers.pdf` beside its number in `covers.csv` | |
| `check` | runs each student's notebook and collects its values. It runs their code on your computer | `Checks/` |
| `sheet` | makes the score sheet, a file for mistake codes, and the rubric to read beside them | `Scores.xlsx`, `Codes.csv`, `Scores-Key.pdf` |
| `score` | enters full points for answers that agree with the solution, in green. It takes nothing off, and never changes an entry of yours | |
| `combine` | makes a PDF of each student's work on each problem: their notebook, with their scanned pages before each part | `Combined/` |
| `packets` | makes a PDF for each problem, with every student's work on it | `Packets/` |

- **Only what's new is done again.** When a notebook comes in late, or a student is added to the class list, run the steps again. `check` and `combine` do the new work, and `sheet` adds a column and leaves the scores there as they are. `--again` does them all.
- **`combine` makes several PDFs at once**, one for every two of the computer's processors, up to 6, and each student's is there as soon as it's done. Six take about 2 GB of memory. If the computer gets too slow to use, `combine --jobs 2` does fewer at once. If you stop it, run it again: it goes on from there.
- **A PDF a student exported themselves** beside their notebook, with their hand work in it, goes in as it is when there's no scan of theirs.
- **Close `Scores.xlsx`** in Excel before `sheet` and `score`, which write in it.
- **Sorting again keeps the names** already typed.

## Mark

- **The packets:** write on the ones in `Packets` and save them there. Or mark copies on a tablet, and put them in `Packets_Marked`. Don't add or remove pages: they're matched to students by their number.
- **The scores:** enter them in `Scores.xlsx`, as in [Entering scores](rubrics.md#entering-scores). The status counts the students finished on each problem.

> **Marked packets are never built again.** Once one has marks, `packets` stops, since a new one could put its pages in another place. For work that comes after that, mark it by itself. To start over, move `Packets` and `Packets_Marked` somewhere else.

## Give it back

| Step | What it does | Makes |
| --- | --- | --- |
| `fill` | writes each student's rubric with their scores and comments, and everyone's totals | `Rubrics_Graded/`, `Totals.csv` |
| `return` | takes the marked packets apart: each student's rubric, then their marked work | `Return/` |
| `link` | for numbered copies, joins the numbers to the names, with each student's cover first | `Totals-Names.csv`, `Return_Named/` |

If you change a score, run them again: the status says they're out of date.

## In Python

```python
from kilojoule.grading import new_grading, run, status

new_grading("Exam 1.md", "../../Records/Exam 1", students="Roster.csv")
print(run("sort", "../../Records/Exam 1").report())
for step in status("../../Records/Exam 1"):
    print(step.label, step.state, step.note)
```

What each step was made from is kept in `.kilojoule-grading.json` in the folder. A file counts as changed when what's in it has, whatever its date.
