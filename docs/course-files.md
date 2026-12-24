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
