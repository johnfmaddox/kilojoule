"""The problem folder's layout (roadmap feature 21)

A problem is a folder that is the same in a problem bank, in a course
folder and in a student's copy of the course::

    Cylinder in Crossflow/
        Cylinder in Crossflow.ipynb                student version (generated)
        Cylinder in Crossflow-Worksheet.pdf        (generated)
        .solution_hashes, Figures/ ...             (copied from Solution/)
        Solution/
            Cylinder in Crossflow-Solution.ipynb   the source
            Cylinder in Crossflow-Solution.pdf     (generated)
            Cylinder in Crossflow-Solution.html    (generated)
            Cylinder in Crossflow-Rubric.md, -Worksheet.tex, .json, Figures/ ...

``Solution/`` holds the source and everything only the instructor has;
the top level is generated from it. Students get the top level, and the
``-Solution`` notebook, PDF and HTML when solutions are handed out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

#: the folder that holds a problem's source
SOLUTION_FOLDER = "Solution"
#: what ends the solution notebook's name
SOLUTION_SUFFIX = "-Solution"


def layout_name(notebook) -> Optional[str]:
    """The problem's name when `notebook` is a solution in the layout
    (``<problem>/Solution/<name>-Solution.ipynb``), else ``None``"""
    path = Path(notebook)
    if path.parent.name != SOLUTION_FOLDER or not path.stem.endswith(SOLUTION_SUFFIX):
        return None
    name = path.stem[: -len(SOLUTION_SUFFIX)]
    return name or None


def student_path(notebook) -> Optional[Path]:
    """Where the layout puts the student version of solution `notebook`
    (``None`` if it isn't in the layout)"""
    name = layout_name(notebook)
    if name is None:
        return None
    return Path(notebook).parent.parent / f"{name}.ipynb"


def generated_by_layout(notebook) -> bool:
    """Whether `notebook` is the student version of a problem in the
    layout (a solution beside it, in ``Solution/``, has its name)"""
    path = Path(notebook)
    return (path.parent / SOLUTION_FOLDER / f"{path.stem}{SOLUTION_SUFFIX}.ipynb").is_file()
