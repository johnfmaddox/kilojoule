"""
    rubric
    ~~~~~~
    Grading rubrics written into a problem's notebook.

    Mark the calculations and other items to grade with rubric markers --
    ``#[3] label`` at the end of a ``%%showcalc`` line, ``#[2] note`` on its
    own line, ``<!--[2] note-->`` in Markdown -- then run
    :func:`export_rubric` to write ``<notebook>-Rubric.md`` next to the
    notebook. That file renders on its own (:func:`render_rubric`), moves
    with the problem, and combines with other problems' rubrics into one
    assignment rubric (:func:`combine_rubrics`). See ``docs/rubrics.md`` for
    the marker syntax.

    From a terminal::

        python -m kilojoule.rubric export  Problem.ipynb [--pdf]
        python -m kilojoule.rubric render  Some-Rubric.md [--author "Last, First"]
        python -m kilojoule.rubric combine Assignment-Rubric.md [-o Combined.md]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from . import _markers
from ._markers import DISPLAY_LETTERS, Marker, normalize_display, parse_marker
from ._notebook import GENERATED_BY, RubricBuild, build_rubric, fmt_points
from ._render import DEFAULTS_FILE, check_overwrite, combine_rubrics, has_scores, render_rubric

__all__ = [
    "export_rubric",
    "write_rubric",
    "render_rubric",
    "combine_rubrics",
    "parse_marker",
    "Marker",
    "RubricExport",
    "DISPLAY_LETTERS",
    "DEFAULTS_FILE",
]


@dataclass
class RubricExport:
    """What :func:`write_rubric` produced

    :ivar notebook: the notebook read
    :ivar saved: when the notebook was last saved
    :ivar markdown: the rubric ``.md`` written
    :ivar pdf: the rendered PDF, or ``None``
    :ivar build: the :class:`~kilojoule.rubric._notebook.RubricBuild`
        (title, parts, total, warnings)
    :ivar render_warnings: rubric checks reported while rendering the PDF
    """

    notebook: Path
    saved: datetime
    markdown: Path
    pdf: Optional[Path]
    build: RubricBuild
    render_warnings: List[str]

    def report(self):
        """A short human-readable summary, as printed by :func:`export_rubric`"""
        files = self.markdown.name + (f" and {self.pdf.name}" if self.pdf else "")
        lines = [
            f"Wrote {files} from {self.notebook.name} (saved {self.saved:%Y-%m-%d %H:%M})",
            f"  {self.build.title}: {fmt_points(self.build.total)} points",
        ]
        if self.build.parts:
            lines.append("  " + "  ".join(f"({label}) {fmt_points(pts)}" for label, pts in self.build.parts))
        # (rubric.lua's render-time checks repeat these for a blank rubric,
        # so self.render_warnings isn't printed too)
        if self.build.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.build.warnings]
        return "\n".join(lines)


def write_rubric(notebook, output=None, pdf=False, overwrite=False, title=None, session_runs=None):
    """Write a notebook's rubric file (see :func:`export_rubric`) and return
    what was done instead of printing it

    :param notebook: path to the saved ``.ipynb``
    :param session_runs: rubric data from ``%%showcalc`` cells run in the
        current kernel, preferred over the saved outputs (Default value =
        None, use only what's saved)
    :returns: a :class:`RubricExport`
    """
    notebook = Path(notebook).resolve()
    output = Path(output) if output else notebook.with_name(f"{notebook.stem}-Rubric.md")
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    build = build_rubric(nb, notebook.name, title=title, session_runs=session_runs)
    check_overwrite(output, overwrite)
    output.write_text(build.markdown, encoding="utf-8", newline="\n")
    pdf_path, render_warnings = (render_rubric(output) if pdf else (None, []))
    return RubricExport(
        notebook=notebook,
        saved=datetime.fromtimestamp(notebook.stat().st_mtime),
        markdown=output,
        pdf=pdf_path,
        build=build,
        render_warnings=render_warnings,
    )


def export_rubric(filename=None, pdf=False, output=None, overwrite=False, title=None):
    """Write this notebook's rubric to ``<notebook>-Rubric.md`` next to it

    Reads the notebook *as saved on disk* (like :func:`~kilojoule.export.export_pdf`),
    so save it first. Calculations come from the ``%%showcalc`` cells'
    saved results -- or, for cells run in this kernel whose source matches
    the saved notebook, from this session's results. The file is a blank
    rubric: copy it to type in a student's scores (``[1.5 / 2]``), and
    render the copy with :func:`render_rubric`.

    Prints what it wrote and anything to check (points that don't add up,
    duplicate or skipped part letters, cells edited since they last ran).

    :param filename: notebook to read (Default value = None, the current notebook)
    :param pdf: also render the rubric to PDF (Default value = False)
    :param output: where to write the ``.md`` (Default value = None, next to the notebook)
    :param overwrite: replace the ``.md`` even if kilojoule didn't write it
        or it has scores typed in (Default value = False, refuse with an
        explanation instead)
    :param title: problem title (Default value = None, the notebook's first heading)
    """
    from ..export import get_notebook_path

    result = write_rubric(
        get_notebook_path(filename),
        output=output,
        pdf=pdf,
        overwrite=overwrite,
        title=title,
        session_runs=_markers.SESSION_RUNS,
    )
    print(result.report())
