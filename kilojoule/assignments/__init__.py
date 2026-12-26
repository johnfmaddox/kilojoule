"""What students get, made from the solution notebook (roadmap feature 20)

::

    from kilojoule.assignments import export_student
    export_student()                    # this notebook -> student/<name>.ipynb

    python -m kilojoule.assignments student "ME325 HW1.ipynb" --run
    python -m kilojoule.assignments student Homework/ --dry-run
    python -m kilojoule.assignments worksheet "ME325 HW1.ipynb"
    python -m kilojoule.assignments build ME321-26Fa-Exam1.md
    python -m kilojoule.assignments build "Cylinder in Crossflow"   # a problem folder: Student/, Solution/, Instructor/
    python -m kilojoule.assignments layout "HW1/ME325 HW1.ipynb"     # into a problem folder's layout
    python -m kilojoule.assignments scan Scans/ --map Homework/

The student version keeps the problem statement and the cells and
statements marked ``#[student]``, and gets a scaffold cell for each
part's answers, marked ``#[find]`` in the solution; everything else is
removed. The worksheet is the problem statement with a work page for
each part, as LaTeX and PDF, with a page map. An assignment file lists
problem notebooks, and ``build`` makes all of it for each, plus one
worksheet with a cover page and the assignment's rubric. ``scan`` sorts
scanned worksheets by their QR codes, one PDF per student. See
``docs/assignments.md``.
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
from ._dealt import Choice, Deal, Dealt, Hand, plan_deal, read_dealt
from ._assignment import AssignmentBuild, Problem, build_assignment, read_roster
from ._copies import check_copy, copy_numbers, valid_copy_number
from ._layout import (INSTRUCTOR_FOLDER, RUBRIC_FOLDER, SOLUTION_FOLDER, SOLUTION_SUFFIX, STUDENT_FOLDER, in_layout,
                      source_of)
from ._markdown import MarkdownExport, export_markdown, notebook_markdown
from ._solution import SolutionExport, export_solution, solution_notebook
from ._problem import ProblemBuild, ProblemFolder, build_problem, find_problem, is_problem
from ._record import BuildStatus, assignment_status, problem_status
from ._relayout import Relayout, move_into_layout
from ._run import RunError, run_notebook
from ._scan import PageMap, ScanPage, ScanSort, SortedScan, load_maps, read_scan, sort_scans
from ._worksheet import WorkPart, WorksheetExport, export_worksheet

__all__ = [
    "AssignmentBuild",
    "Choice",
    "Deal",
    "Dealt",
    "Hand",
    "GENERATED_BY",
    "CellReport",
    "EditedByHandError",
    "NbgraderMetadataError",
    "PageMap",
    "Problem",
    "ProblemBuild",
    "ProblemFolder",
    "INSTRUCTOR_FOLDER",
    "MarkdownExport",
    "RUBRIC_FOLDER",
    "SOLUTION_FOLDER",
    "SOLUTION_SUFFIX",
    "STUDENT_FOLDER",
    "SolutionExport",
    "Relayout",
    "RunError",
    "Scaffold",
    "ScanPage",
    "ScanSort",
    "SortedScan",
    "StudentExport",
    "StudentVersion",
    "WorkPart",
    "WorksheetExport",
    "build_assignment",
    "check_copy",
    "copy_numbers",
    "build_problem",
    "problem_status",
    "assignment_status",
    "BuildStatus",
    "export_student",
    "export_worksheet",
    "find_problem",
    "is_problem",
    "in_layout",
    "source_of",
    "export_markdown",
    "export_solution",
    "notebook_markdown",
    "solution_notebook",
    "load_maps",
    "move_into_layout",
    "plan_deal",
    "read_dealt",
    "read_roster",
    "read_scan",
    "run_notebook",
    "sort_scans",
    "student_notebook",
    "valid_copy_number",
]
