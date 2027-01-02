"""Render rubric Markdown to PDF with pandoc, and combine problem rubrics
into one assignment rubric"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from ._frontmatter import (
    front_matter_items,
    front_matter_value,
    front_matter_with,
    front_matter_without,
    split_front_matter,
)
from typing import Any

#: pandoc defaults file (with the rubric.lua filter and rubric.latex
#: template next to it) that every rubric is rendered with
DEFAULTS_FILE = Path(__file__).with_name("pandoc") / "rubric.yaml"

#: what an entry of an assignment's ``problems:`` may say besides a path
#: or an ID: ``problem:`` with ``version:``, or ``draw:``
#: with ``from:`` or ``where:``
ENTRY_OPTIONS = ("problem", "version", "draw", "from", "where")

# a score typed in: a number, or "-" (a score above stands for it)
_SCORED_ITEM_RE = re.compile(r"^\s*[-*+]\s*\[\s*(?:\d+(?:\.\d+)?|-)\s*/\s*\d", re.M)
_SCORED_HEADING_RE = re.compile(r"\(\s*(?:\d+(?:\.\d+)?|-)\s*/\s*\d")
_PROBLEM_HEADING_RE = re.compile(r"^#{1,2}\s+\S", re.M)
_PROBLEM_HEADING_LINE_RE = re.compile(r"^#{1,2}\s+\S.*$\n?", re.M)


def has_scores(text: str) -> bool:
    """Whether any score has been typed into a rubric (``[1.5 / 2]``,
    ``( 12 / 15 )``)"""
    _, body = split_front_matter(text)
    return bool(_SCORED_ITEM_RE.search(body) or _SCORED_HEADING_RE.search(body))


def check_overwrite(path: str | Path, overwrite: bool = False) -> None:
    """Refuse to replace a rubric kilojoule didn't write, or one with scores
    typed into it, unless `overwrite`

    :raises FileExistsError: explaining why, and how to get past it
    """
    path = Path(path)
    if overwrite or not path.exists():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    generated = str(front_matter_value(split_front_matter(text)[0], "generated-by") or "")
    if not generated.startswith("kilojoule"):
        raise FileExistsError(
            f"{path.name} already exists and wasn't written by kilojoule. Rename it, "
            "or pass overwrite=True (--overwrite) to replace it."
        )
    if has_scores(text):
        raise FileExistsError(
            f"{path.name} has scores typed into it. Grade in a copy under another name, "
            "or pass overwrite=True (--overwrite) to replace it."
        )


def is_assignment(front: str) -> bool:
    """Whether front matter is an assignment file's: it lists ``problems:``
    (or ``rubrics:``, which :func:`problem_entries` refuses, saying what
    to write)"""
    return front_matter_value(front, "problems") is not None or front_matter_value(front, "rubrics") is not None


def problem_entries(manifest: str | Path, front: str | None = None) -> list:
    """The ``problems:`` an assignment file lists, as written: a path or an
    ID, or a dict for an entry with options (:data:`ENTRY_OPTIONS`)

    :raises ValueError: for a ``rubrics:`` list, saying how to
        convert it, for no problems, or an entry that can't be read
    """
    manifest = Path(manifest)
    if front is None:
        front = split_front_matter(manifest.read_text(encoding="utf-8"))[0]
    if front_matter_value(front, "rubrics") is not None:
        raise ValueError(
            f"{manifest.name} lists `rubrics:`, where an assignment file has `problems:`: list each problem's "
            "notebook (its rubric, <notebook>-Rubric.md, is found beside it) or, for a problem without one, "
            "its hand-written rubric. Change `rubrics:` to `problems:` and each `…-Rubric.md` whose notebook "
            "is beside it to that `.ipynb`.")
    try:
        entries = front_matter_items(front, "problems", ENTRY_OPTIONS)
    except ValueError as e:
        raise ValueError(f"{manifest.name}: {e}") from None
    if not entries:
        raise ValueError(f"{manifest.name} has no `problems:` list in its front matter")
    return entries


def rubric_for(entry: str, base: str | Path | None = None) -> str:
    """The rubric of a ``problems:`` entry, relative to the assignment
    file's folder `base`: a notebook's is ``<notebook>-Rubric.md`` beside
    it, or ``Instructor/Rubric/<name>-Rubric.md`` for a source in a
    problem folder's layout; anything else is a rubric"""
    from ..assignments._layout import rubric_path  # not at the top: assignments imports this module

    path = Path(entry)
    if path.suffix.lower() == ".ipynb":
        notebook = Path(base) / path if base is not None else path
        rel = rubric_path(notebook).relative_to(notebook.parent)  # Instructor/Rubric/<name>-Rubric.md
        return (path.parent / rel).as_posix()
    return entry


def problem_rubrics(manifest: Path, copy: str | None = None) -> list:
    """The rubric files of an assignment file's problems, in order (those
    of numbered copy `copy`, when its copies differ)"""
    from ..assignments._dealt import rubric_items

    return [choice.rubric for *_, choice in rubric_items(manifest, copy)]


def combine_rubrics(manifest: str | Path, output: str | Path | None = None, overwrite: bool = False,
                    author: str | None = None, copy: str | int | None = None, deal: Any = None) -> str:
    """Combine problem rubrics into one assignment rubric

    The `manifest` is an assignment file: Markdown whose front matter
    lists the problems, in order, under ``problems:`` (paths relative to
    the manifest). A notebook's rubric is ``<notebook>-Rubric.md`` beside
    it (:func:`export_rubric`'s); a problem without a notebook is listed
    by its hand-written rubric::

        ---
        title: ME321 - Fall 2026 - Final Exam
        author: student_name
        problems:
          - P1/ME321-26Fa-FinalExam-P1.ipynb
          - P2/ME321-26Fa-FinalExam-P2-Rubric.md
        ---

    Each problem becomes ``## Problem N: <its title>`` (a rubric that
    already has its own ``#``/``##`` problem heading is included as is).
    Any text in the manifest's body goes before the problems.

    When its numbered copies have different versions or problems, `copy` gives a copy's own rubric: its problems, with its
    versions' values. Without it, each problem is in the first version
    dealt, and a number drawn from several has them all, as ``## Problem
    1 (2 of 3): <title>``.

    :param manifest: path to the manifest
    :param output: also write the combined rubric here: a single
        self-contained file to copy per student for typing in scores (default:
        just return the text)
    :param overwrite: replace `output` even if it has scores typed in
    :param author: student name for the header, such as ``"Last, First"``,
        written in place of the manifest's ``author: student_name`` (default:
        keep the manifest's ``author``)
    :param copy: a numbered copy's number
    :param deal: the assignment's deal, while it's being built
    :returns: the combined rubric's text
    """
    from ..assignments._dealt import rubric_items

    manifest = Path(manifest).resolve()
    front, body = split_front_matter(manifest.read_text(encoding="utf-8"))
    problems = []
    for n, k, several, choice in rubric_items(manifest, copy, deal):
        path, entry = choice.rubric, choice.entry
        if not path.exists():
            if choice.source is not None:
                raise FileNotFoundError(
                    f"{manifest.name} lists {entry}, whose rubric {path.name} isn't beside it: export it from "
                    "the notebook (export_rubric(), or kilojoule assignments build)")
            raise FileNotFoundError(f"{manifest.name} lists {entry}, which doesn't exist ({path})")
        problem_front, problem_body = split_front_matter(path.read_text(encoding="utf-8"))
        title = front_matter_value(problem_front, "title")
        if isinstance(title, list):
            title = title[0] if title else None
        problem_body = problem_body.strip("\n")
        number = f"{n}" if several == 1 else f"{n} ({k} of {several})"
        if several > 1:  # its own heading would start another problem
            problem_body = _PROBLEM_HEADING_LINE_RE.sub("", problem_body).strip("\n")
        if several == 1 and _PROBLEM_HEADING_RE.search(problem_body):
            problems.append(problem_body)
        else:
            problems.append(f"## Problem {number}: {title or path.stem}\n\n{problem_body}")
    for key in ("problems", "appendix", "profile", "versions"):
        front = front_matter_without(front, key)
    if author:
        front = front_matter_with(front, "author", author)
    front = front.rstrip("\n")
    front = "\n".join(line for line in front.split("\n") if not line.startswith("generated-by:"))
    lines = ["---", front, "generated-by: kilojoule.combine_rubrics", "---", ""]
    if body.strip():
        lines += [body.strip("\n"), ""]
    text = "\n".join(lines) + "\n" + "\n\n".join(problems) + "\n"
    if output is not None:
        output = Path(output)
        check_overwrite(output, overwrite)
        output.write_text(text, encoding="utf-8", newline="\n")
    return text


def render_rubric(path: str | Path, output: str | Path | None = None, author: str | None = None,
                  engine: str | None = None) -> tuple[Path, list[str]]:
    """Render a rubric Markdown file to PDF

    Works on any rubric: a problem rubric from :func:`export_rubric`, an
    assignment manifest (combined on the fly, see :func:`combine_rubrics`),
    a combined rubric, or a copy with scores typed in. The totals are added up when it renders. Needs ``pandoc`` and ``pdflatex`` on ``PATH``.

    For a problem's blank rubric, and for a student's copy of it::

        from kilojoule.rubric import render_rubric
        pdf, warnings = render_rubric("HW 3.2 Cooling a plate-Rubric.md")
        pdf.name    # 'HW 3.2 Cooling a plate-Rubric.pdf', written beside it
        render_rubric("Rubrics_Graded/Roe, Rick-Rubric.md", author="Roe, Rick")    # with the scores typed into it

    :param path: the rubric ``.md`` file
    :param output: PDF path (default: `path` with ``.pdf``)
    :param author: student name for the header, such as ``"Last, First"``
        (default: the file's ``author``, if any)
    :param engine: LaTeX engine for pandoc (default: pdflatex)
    :returns: the PDF's path, and the warnings: the rubric checks reported
        while rendering (points that don't add up, unscored items)
    :raises RuntimeError: if pandoc is missing or the render fails
    """
    path = Path(path).resolve()
    output = Path(output).resolve() if output else path.with_suffix(".pdf")
    text = path.read_text(encoding="utf-8")
    if is_assignment(split_front_matter(text)[0]):
        text = combine_rubrics(path)
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise RuntimeError(
            "Rendering a rubric needs pandoc, which isn't installed or isn't on PATH "
            "(https://pandoc.org/installing.html)."
        )
    cmd = [pandoc, "--defaults", str(DEFAULTS_FILE), "-o", str(output), "--resource-path", str(path.parent)]
    if author:
        cmd += ["--metadata", f"author={author}"]
    if engine:
        cmd += [f"--pdf-engine={engine}"]
    proc = subprocess.run(
        cmd, input=text, capture_output=True, text=True, encoding="utf-8",
        errors="replace", cwd=str(path.parent),
    )
    messages = [line for line in proc.stderr.splitlines() if line.strip()]
    if proc.returncode != 0:
        raise RuntimeError(f"pandoc couldn't render {path.name}:\n" + "\n".join(messages[-25:]))
    warnings = [line.split("rubric: ", 1)[-1] for line in messages if "rubric: " in line]
    return output, warnings
