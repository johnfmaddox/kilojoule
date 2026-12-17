"""Render rubric Markdown to PDF with pandoc, and combine problem rubrics
into one assignment rubric"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from ._frontmatter import (
    front_matter_value,
    front_matter_with,
    front_matter_without,
    split_front_matter,
)

#: pandoc defaults file (with the rubric.lua filter and rubric.latex
#: template next to it) that every rubric is rendered with
DEFAULTS_FILE = Path(__file__).with_name("pandoc") / "rubric.yaml"

# a score typed in: a number, or "-" (a score above stands for it)
_SCORED_ITEM_RE = re.compile(r"^\s*[-*+]\s*\[\s*(?:\d+(?:\.\d+)?|-)\s*/\s*\d", re.M)
_SCORED_HEADING_RE = re.compile(r"\(\s*(?:\d+(?:\.\d+)?|-)\s*/\s*\d")
_PROBLEM_HEADING_RE = re.compile(r"^#{1,2}\s+\S", re.M)


def has_scores(text):
    """Whether any score has been typed into a rubric (``[1.5 / 2]``,
    ``( 12 / 15 )``)"""
    _, body = split_front_matter(text)
    return bool(_SCORED_ITEM_RE.search(body) or _SCORED_HEADING_RE.search(body))


def check_overwrite(path, overwrite=False):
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


def combine_rubrics(manifest, output=None, overwrite=False, author=None):
    """Combine problem rubrics into one assignment rubric

    The `manifest` is a Markdown file whose front matter lists the problem
    rubrics, in order, under ``rubrics:`` (paths relative to the manifest)::

        ---
        title: ME321 - Fall 2026 - Final Exam
        author: student_name
        rubrics:
          - P1/ME321-26Fa-FinalExam-P1-Rubric.md
          - P2/ME321-26Fa-FinalExam-P2-Rubric.md
        ---

    Each problem becomes ``## Problem N: <its title>`` (a rubric that
    already has its own ``#``/``##`` problem heading is included as is).
    Any text in the manifest's body goes before the problems.

    :param manifest: path to the manifest
    :param output: also write the combined rubric here -- a single
        self-contained file to copy per student for typing in scores
        (Default value = None, just return the text)
    :param overwrite: replace `output` even if it has scores typed in
        (Default value = False)
    :param author: student name for the header, e.g. ``"Last, First"``,
        written in place of the manifest's ``author: student_name``
        (Default value = None, keep the manifest's ``author``)
    :returns: the combined rubric's text
    """
    manifest = Path(manifest).resolve()
    front, body = split_front_matter(manifest.read_text(encoding="utf-8"))
    entries = front_matter_value(front, "rubrics")
    if isinstance(entries, str):
        entries = [entries]
    if not entries:
        raise ValueError(f"{manifest.name} has no 'rubrics:' list of problem rubric files in its front matter")
    problems = []
    for n, entry in enumerate(entries, start=1):
        path = (manifest.parent / entry).resolve()
        if not path.exists():
            raise FileNotFoundError(f"{manifest.name} lists {entry}, which doesn't exist ({path})")
        problem_front, problem_body = split_front_matter(path.read_text(encoding="utf-8"))
        title = front_matter_value(problem_front, "title")
        if isinstance(title, list):
            title = title[0] if title else None
        problem_body = problem_body.strip("\n")
        if _PROBLEM_HEADING_RE.search(problem_body):
            problems.append(problem_body)
        else:
            problems.append(f"## Problem {n}: {title or path.stem}\n\n{problem_body}")
    front = front_matter_without(front, "rubrics")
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


def render_rubric(path, output=None, author=None, engine=None):
    """Render a rubric Markdown file to PDF

    Works on any rubric: a problem rubric from :func:`export_rubric`, an
    assignment manifest (combined on the fly, see :func:`combine_rubrics`),
    a combined rubric, or a copy with scores typed in -- the totals are
    added up when it renders. Needs ``pandoc`` and ``pdflatex`` on ``PATH``.

    :param path: the rubric ``.md`` file
    :param output: PDF path (Default value = None, `path` with ``.pdf``)
    :param author: student name for the header, e.g. ``"Last, First"``
        (Default value = None, use the file's ``author``, if any)
    :param engine: LaTeX engine for pandoc (Default value = None, pdflatex)
    :returns: ``(pdf_path, warnings)`` -- warnings are the rubric checks
        reported while rendering (points that don't add up, unscored items)
    :raises RuntimeError: if pandoc is missing or the render fails
    """
    path = Path(path).resolve()
    output = Path(output).resolve() if output else path.with_suffix(".pdf")
    text = path.read_text(encoding="utf-8")
    if front_matter_value(split_front_matter(text)[0], "rubrics") is not None:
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
