# Course files

A course can hand out its files as a git repository. Students clone it once, set it up with `uv sync`, and from then on bring it up to date with one command, run in the course folder:

```bash
uv run python -m kilojoule.course update
```

or in a notebook:

```python
from kilojoule.course import update
update()
```

Students run and edit the notebooks in place, so a plain `git pull` of the instructor's later changes could stop with an error. `update()` never loses their work:

| The file was changed by | What happens |
| --- | --- |
| the student only | it stays as the student left it |
| the instructor only | it is updated |
| both | it is updated, and the student's version is kept beside it as `name (mine).ipynb` (`name (mine 2).ipynb` if that exists) |
| the instructor, after the student deleted it | it comes back |

The same goes for a file the student created where the instructor has since added one with the same name. Commits a student made are turned back into changes in their files, and those files are then treated as above.

When the course's `pyproject.toml`, `uv.lock` or `requirements.txt` changed, the summary says to run `uv sync` and restart running notebooks. `uv run ...` syncs by itself, so a student who starts Jupyter with `uv run jupyter lab` gets the new versions the next time they start it.

git must be installed. A folder that isn't a clone, or has no upstream branch, raises `kilojoule.course.CourseUpdateError` with what to do.

## Publishing a course

The instructor fills the course's repository from a **course file**: Markdown whose front matter lists what students get and when, in the format of an [assignment file](assignments.md#an-assignment). Its text becomes the repository's README (roadmap D125):

```markdown
---
title: ME 325 Elements of Heat Transfer, Spring 2027
repo: https://github.com/someone/ME325-2027sp
solutions: true                  # the default for every entry
contents:
  .:                             # the repository's top
    - ../tools/student-repo/pyproject.toml
    - ../tools/student-repo/.gitignore
    - kilojoule.toml
  Examples:
    - Examples/External Flow/Cylinder in Crossflow
    - path: Exams/2026sp/Exam 2 P1
      title: Ex8.5 Submerged Pipe
  Homework:
    - path: Homework/HW7.1
      release: 2027-02-16
      solutions: 2027-02-24      # solutions after the due date
---
Welcome to ME 325. Start with Module 0's Getting Set Up guide.
```

```
python -m kilojoule.course publish ME325-2027sp.md
python -m kilojoule.course publish ME325-2027sp.md --dry-run --on 2027-03-01   # what that date releases
python -m kilojoule.course publish ME325-2027sp.md --to ../try-it                # into another folder, to look
```

- **`contents:`** maps each folder of the repository to a list of entries. An entry is a path, relative to the course file, or a mapping with `path:` and any of `title:` (its name in the repository), `release:`, `solutions:` and `exclude:` (names or patterns left out, such as `"*.tex"`). `release:`, `solutions:` and `exclude:` at the top are the defaults.
- **A problem folder** ([its layout](assignments.md#problem-folders)) publishes its `Student/` folder: the student version, its Markdown, the worksheet and what they need. Once its `solutions:` date has come (or with `solutions: true`), also its `Solution/` folder: the solution handed out, its Markdown, PDF and HTML and the files it needs. Never the source or `Instructor/`. Build it first: publishing warns about a problem whose student version is missing or older than its source.
- **An assignment file** (one listing `problems:`) publishes as a folder with the assignment's worksheet and a folder for each problem.
- **Anything else**, a file or a folder, is copied as it is (less `.ipynb_checkpoints`, LaTeX's build files and the like). Problem folders inside a folder publish as problems, in their places, so one entry can hand out a whole module of examples with the entry's `solutions:`.
- **Dates:** an entry waits until its `release:` date. `solutions:` is `true`, `false` or a date. Leave the dates out to hand everything out at once.

Publishing writes into a local clone of the repository: `clone:` in the front matter, or else a folder beside the course file named after `repo:`. It runs `uv lock` when `pyproject.toml` changed (if uv is installed), commits what changed and stops: push it yourself, after a look. A list of what it wrote, `.kilojoule-published.json`, lets it remove files that are no longer listed, and keeps it from replacing a file someone changed in the clone (`--overwrite` does). It commits only the files it manages. Before you push, read its **Check** list: it names files that mention your home folder (a saved output, such as a warning, from a run on your computer: run the notebook again with `build --execute`, or remove it) and paths over 160 characters, which Windows may refuse in a student's clone, as its limit is 260 with the folder they clone into. Publishing needs PyYAML (`pip install kilojoule[course]`); students don't.

> [!note]
> A public repository keeps every solution it ever had in its history. With one repository per offering (`ME325-2027sp`), each term starts clean, but a homework problem used again stays answered in last term's repository. Hold its solutions back (`solutions: false`) when you mean to reuse it.
