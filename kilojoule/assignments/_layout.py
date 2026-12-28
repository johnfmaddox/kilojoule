"""The problem folder's layout (roadmap feature 21; D145)

A problem is a folder that is the same in a problem bank, in a course
folder and in a student's copy of the course. The source is at its top,
and ``build`` writes three folders from it, one for each reader::

    Cylinder in Crossflow/
        Cylinder in Crossflow.ipynb                the source, which you edit
        problem.toml, Figures/, data.csv ...       its files
        Student/                                   what students get (generated)
            Cylinder in Crossflow.ipynb            the student version
            Cylinder in Crossflow.md               it as Markdown
            Cylinder in Crossflow-Worksheet.pdf
            .solution_hashes, Figures/ ...         the find answers' hashes, what it shows
        Solution/                                  the solution handed out (generated)
            Cylinder in Crossflow-Solution.ipynb   the source without rubric or grading content
            Cylinder in Crossflow-Solution.md, .pdf, .html
            Cylinder in Crossflow-Worksheet.pdf
            .solution_hashes, Figures/, Tables/ ...
        Instructor/                                only the instructor's (generated)
            Cylinder in Crossflow.md               the source as Markdown, markers and all
            Cylinder in Crossflow-Answers.toml     every rubric item's answers, in plain text
            Rubric/
                Cylinder in Crossflow-Rubric.md, -Worksheet.tex, -Worksheet.json

A notebook is in the layout when an ``Instructor`` folder or a
``problem.toml`` is beside it: ``build`` makes the first. A notebook that
isn't keeps the older defaults (a ``student`` folder beside it, its
rubric and worksheet beside it).
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Optional

#: what students get
STUDENT_FOLDER = "Student"
#: the solution handed out
SOLUTION_FOLDER = "Solution"
#: what only the instructor has
INSTRUCTOR_FOLDER = "Instructor"
#: the rubric and the worksheet's source, in ``Instructor/``
RUBRIC_FOLDER = "Rubric"
#: the folders ``build`` writes
GENERATED_FOLDERS = (STUDENT_FOLDER, SOLUTION_FOLDER, INSTRUCTOR_FOLDER)
#: what ends the handed-out solution's name
SOLUTION_SUFFIX = "-Solution"
#: a problem bank's file for a problem (feature 22)
PROBLEM_FILE = "problem.toml"


def in_layout(notebook: str | Path) -> bool:
    """Whether source `notebook` is in a problem folder's layout: an
    ``Instructor`` folder or a ``problem.toml`` is beside it"""
    folder = Path(notebook).parent
    return (folder / INSTRUCTOR_FOLDER).is_dir() or (folder / PROBLEM_FILE).is_file()


def default_checks(notebook: str | Path) -> str:
    """What students can check in the problem of source `notebook` when
    nobody says: ``"none"`` if its ``problem.toml`` says it's only for
    exams (``kind = ["exam"]``), else ``"find"`` (D207). A version's is
    its problem's: the copy in ``Versions/B/`` has no ``problem.toml``

    :raises ValueError: if the file can't be read, so an exam problem
        doesn't get checks because of a typing mistake in it
    """
    folder = Path(notebook).resolve().parent
    if folder.parent.name == "Versions" and not (folder / PROBLEM_FILE).is_file():
        folder = folder.parent.parent
    file = folder / PROBLEM_FILE
    if not file.is_file():
        return "find"
    try:
        kind = tomllib.loads(file.read_text(encoding="utf-8")).get("kind")
    except (OSError, ValueError) as error:
        raise ValueError(f"{file} can't be read, so whether it's an exam problem, without answer checks, isn't known: "
                         f"{error}; correct it, or say which with --checks") from error
    kinds = [kind] if isinstance(kind, str) else kind if isinstance(kind, list) else []
    return "none" if kinds and all(k == "exam" for k in kinds) else "find"


def student_path(notebook: str | Path) -> Path:
    """``Student/<name>.ipynb`` beside source `notebook`"""
    path = Path(notebook)
    return path.parent / STUDENT_FOLDER / path.name


def solution_path(notebook: str | Path) -> Path:
    """``Solution/<name>-Solution.ipynb`` beside source `notebook`"""
    path = Path(notebook)
    return path.parent / SOLUTION_FOLDER / f"{path.stem}{SOLUTION_SUFFIX}.ipynb"


def instructor_folder(notebook: str | Path) -> Path:
    """``Instructor/`` beside source `notebook`"""
    return Path(notebook).parent / INSTRUCTOR_FOLDER


def rubric_folder(notebook: Path) -> Path:
    """``Instructor/Rubric/`` beside source `notebook`"""
    return instructor_folder(notebook) / RUBRIC_FOLDER


def rubric_path(notebook: str | Path) -> Path:
    """Where source `notebook`'s rubric goes: ``Instructor/Rubric/<name>-Rubric.md``
    in the layout, else ``<name>-Rubric.md`` beside it"""
    path = Path(notebook)
    folder = rubric_folder(path) if in_layout(path) else path.parent
    return folder / f"{path.stem}-Rubric.md"


def worksheet_folder(notebook: str | Path) -> Path:
    """Where source `notebook`'s worksheet source and page map go:
    ``Instructor/Rubric/`` in the layout, else beside it"""
    path = Path(notebook)
    return rubric_folder(path) if in_layout(path) else path.parent


def answers_path(notebook: str | Path) -> Path:
    """``Instructor/<name>-Answers.toml`` beside source `notebook`"""
    path = Path(notebook)
    return instructor_folder(path) / f"{path.stem}-Answers.toml"


def source_of(notebook: str | Path) -> Optional[Path]:
    """The source a notebook in a generated folder was made from
    (``Student/<name>.ipynb`` or ``Solution/<name>-Solution.ipynb`` ->
    ``<name>.ipynb``), if it's there, else ``None``"""
    path = Path(notebook)
    folder = path.parent
    if folder.name.lower() not in {f.lower() for f in GENERATED_FOLDERS}:
        return None
    stem = path.stem
    if folder.name.lower() == SOLUTION_FOLDER.lower() and stem.endswith(SOLUTION_SUFFIX):
        stem = stem[: -len(SOLUTION_SUFFIX)]
    source = folder.parent / f"{stem}{path.suffix}"
    return source if source.is_file() and in_layout(source) else None


def generated_by_layout(notebook: Path) -> bool:
    """Whether `notebook` is one ``build`` wrote from a source beside its folder"""
    return source_of(notebook) is not None
