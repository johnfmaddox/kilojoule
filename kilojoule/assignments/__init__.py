"""What students get, made from the solution notebook (roadmap feature 20)

::

    from kilojoule.assignments import export_student
    export_student()                    # this notebook -> student/<name>.ipynb

    python -m kilojoule.assignments student "ME325 HW1.ipynb" --run
    python -m kilojoule.assignments student Homework/ --dry-run

The student version keeps the problem statement and the cells and
statements marked ``#[student]``; everything else is removed. See
``docs/assignments.md``.
"""

from ._student import (
    GENERATED_BY,
    CellReport,
    EditedByHandError,
    NbgraderMetadataError,
    StudentExport,
    export_student,
    student_notebook,
)
from ._run import RunError, run_notebook

__all__ = [
    "GENERATED_BY",
    "CellReport",
    "EditedByHandError",
    "NbgraderMetadataError",
    "RunError",
    "StudentExport",
    "export_student",
    "run_notebook",
    "student_notebook",
]
