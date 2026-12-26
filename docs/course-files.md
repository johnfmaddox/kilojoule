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

In VS Code, [kiloJoule's extension](editor.md#checking-and-turning-in-homework) runs both, and says when they're needed.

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
- **An assignment file** (one listing `problems:`) publishes as a folder with the assignment's worksheet and a folder for each problem. With `versions: unique`, it's each copy's [folder to hand out](assignments.md#a-different-exam-for-every-student), `Copy 48217/`; folders named for students are never published.
- **Anything else**, a file or a folder, is copied as it is (less `.ipynb_checkpoints`, LaTeX's build files and the like). Problem folders inside a folder publish as problems, in their places, so one entry can hand out a whole module of examples with the entry's `solutions:`.
- **Dates:** an entry waits until its `release:` date. `solutions:` is `true`, `false` or a date. Leave the dates out to hand everything out at once.
- **Versions** ([of a problem with varied givens](problems.md#versions-of-a-problem)): `version: C` publishes version C, from the problem's `Versions/C/`, under the problem's own name. `vary: offering` publishes the offering's version, whose letter (B to Z) comes from the repository's name, so each term's repository has its own numbers and last term's posted solutions don't answer this term's homework. At the top of the front matter, either is the default for every problem; `vary: offering` passes over problems with no varied givens, and `vary: none` on an entry turns it off. An assignment file says its own versions ([versions and drawn problems](assignments.md#versions-and-drawn-problems)): every problem and version it deals is published, the versions in a folder each, `Version B/<problem>/`, so students open the one on their cover.

Publishing writes into a local clone of the repository: `clone:` in the front matter, or else a folder beside the course file named after `repo:`. It runs `uv lock` when `pyproject.toml` changed (if uv is installed), commits what changed and stops: push it yourself, after a look. A list of what it wrote, `.kilojoule-published.json`, lets it remove files that are no longer listed, and keeps it from replacing a file someone changed in the clone (`--overwrite` does). It commits only the files it manages. Before you push, read its **Check** list: it names files that mention your home folder (a saved output, such as a warning, from a run on your computer: run the notebook again with `build --execute`, or remove it) and paths over 160 characters, which Windows may refuse in a student's clone, as its limit is 260 with the folder they clone into. Publishing needs PyYAML (`pip install kilojoule[course]`); students don't.

### Building what's out of date

Publishing copies what's built, so build first:

```
python -m kilojoule.course build ME325-2027sp.md --dry-run   # list what's out of date, and why
python -m kilojoule.course build ME325-2027sp.md
```

It builds each problem, version and assignment the course file lists, released or not, that isn't built or whose files have changed since. An assignment comes after its problems. If one can't be built, it goes on to the next, says so at the end, and exits with an error. `--all` builds everything again. `--no-pdf` and `--no-exports` skip the slow parts while you're trying things out, and what they leave out counts as out of date.

It doesn't run your notebooks. A build uses the outputs each one was saved with, so run and save it first, or use `python -m kilojoule.assignments build FOLDER --execute`.

`python -m kilojoule.settings check ME325-2027sp.md` finds mistakes in a course file or an assignment file, each with its line. [The instructor's VS Code extension](editor.md#building-and-publishing) underlines them as you write, and has a button for each step from here to pushing.

### Versions

A version has to be built before it's published, and publishing never puts version A in its place: it skips a version that isn't built and says so, and warns about one whose source changed since it was drawn. To list the versions a course file names, and build those that aren't built or are out of date:

```
python -m kilojoule.course versions ME325-2027sp.md
python -m kilojoule.course versions ME325-2027sp.md --build
```

The report of `publish` lists the versions it handed out.

> [!note]
> A public repository keeps every solution it ever had in its history. With one repository per offering (`ME325-2027sp`), each term starts clean, but a homework problem used again stays answered in last term's repository. Hold its solutions back (`solutions: false`) when you mean to reuse it, or give it varied givens and publish each term's version (`vary: offering`).
