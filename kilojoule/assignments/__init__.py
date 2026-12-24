"""What students get, made from the solution notebook (roadmap feature 20)

::

    from kilojoule.assignments import export_student
    export_student()                    # this notebook -> student/<name>.ipynb

    python -m kilojoule.assignments student "ME325 HW1.ipynb" --run
    python -m kilojoule.assignments student Homework/ --dry-run
    python -m kilojoule.assignments worksheet "ME325 HW1.ipynb"

The student version keeps the problem statement and the cells and
statements marked ``#[student]``, and gets a scaffold cell for each
part's answers, marked ``#[find]`` in the solution; everything else is
removed. The worksheet is the problem statement with a work page for
each part, as LaTeX and PDF, with a page map. See ``docs/assignments.md``.
"""

from ._student import (
    GENERATED_BY,
    CellReport,
    EditedByHandError,
    NbgraderMetadataError,
    Scaffold,
    StudentExport,
    StudentVersion,
    export_student,
    student_notebook,
)
from ._run import RunError, run_notebook
from ._worksheet import WorkPart, WorksheetExport, export_worksheet

__all__ = [
    "GENERATED_BY",
    "CellReport",
    "EditedByHandError",
    "NbgraderMetadataError",
    "RunError",
    "Scaffold",
    "StudentExport",
    "StudentVersion",
    "WorkPart",
    "WorksheetExport",
    "export_student",
    "export_worksheet",
    "run_notebook",
    "student_notebook",
]
