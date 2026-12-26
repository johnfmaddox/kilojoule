"""Grading an assignment, step by step (roadmap feature 24, step 5)

:mod:`kilojoule.rubric` and :func:`kilojoule.assignments.sort_scans` have
the parts: sorting scans, running notebooks, the score sheet, packets,
scored rubrics. Here they work from one folder, whose ``grading.toml``
says what's graded and where students' work is::

    assignment = "../../Courses/ME325/Exams/Exam 1/Exam 1.md"
    students = "Roster.csv"

Each step is a command, run in that folder (docs/grading.md)::

    python -m kilojoule.grading new "../../Courses/ME325/Exams/Exam 1/Exam 1.md"
    python -m kilojoule.grading               # how each step stands
    python -m kilojoule.grading sort          # the scans, by their codes
    python -m kilojoule.grading check         # run the notebooks
    python -m kilojoule.grading sheet         # Scores.xlsx
    python -m kilojoule.grading score         # what's answered correctly
    python -m kilojoule.grading combine       # hand work beside the code
    python -m kilojoule.grading packets       # a PDF per problem to mark
    python -m kilojoule.grading fill          # scored rubrics
    python -m kilojoule.grading return        # each student's PDF
    python -m kilojoule.grading link          # copy numbers to names

or in Python, ``run("sort", "Exam 1")`` and so on. What each step made,
and from what, is kept in ``.kilojoule-grading.json`` there, so a step
says when it's out of date and does only what's new.

The folder holds student records: keep it apart from the course's files,
and out of any repository.
"""

from ._folder import GRADING_FILE, RECORD, Done, Grading, GradingError, find_grading, new_grading, read_grading
from ._status import Step, status
from ._steps import STEPS, run

__all__ = ["Done", "Grading", "GradingError", "GRADING_FILE", "RECORD", "STEPS", "Step", "find_grading", "new_grading",
           "read_grading", "run", "status"]
