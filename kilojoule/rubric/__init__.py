"""
    rubric
    ~~~~~~
    Grading rubrics written into a problem's notebook.

    Mark the calculations and other items to grade with rubric markers --
    ``#[3] label`` at the end of a ``%%kilojoule`` line, ``#[2] note`` on its
    own line, ``<!--[2] note-->`` in Markdown -- then run
    :func:`export_rubric` to write ``<notebook>-Rubric.md`` next to the
    notebook. That file renders on its own (:func:`render_rubric`), moves
    with the problem, and combines with other problems' rubrics into one
    assignment rubric (:func:`combine_rubrics`). See ``docs/rubrics.md`` for
    the marker syntax.

    To grade a class: :func:`combine_handwork` puts each student's hand
    work beside their notebook's code, :func:`build_grading_packets` gathers every student's
    work on a problem into one PDF to mark, :func:`write_score_sheet` makes a
    spreadsheet of rubric items by students to enter scores and mistake
    codes in, :func:`fill_rubrics` writes each student's scored rubric from
    it, and :func:`split_grading_packets` makes each student's PDF to return.
    Numbered exam copies are graded by number, and :func:`link_scores`
    joins the numbers to the names afterwards (:func:`read_covers`).
    :func:`check_submissions` runs each student's notebook and collects
    its values, and :func:`score_checks` scores the items answered
    correctly in the score sheet.

    From a terminal::

        kilojoule rubric export  Problem.ipynb [--pdf]
        kilojoule rubric render  Some-Rubric.md [--author "Last, First"]
        kilojoule rubric combine Assignment-Rubric.md [-o Combined.md]
        kilojoule rubric sheet   Assignment-Rubric.md --students names.txt -o Scores.xlsx
        kilojoule rubric fill    Assignment-Rubric.md Scores.xlsx -o "Graded/{student}.md"
        kilojoule rubric link    covers.csv --totals Totals.csv -o Totals-Names.csv
        kilojoule rubric check   --students names.txt --problem Fin -o Checks
        kilojoule rubric score   Fin/Instructor/Rubric/Fin-Rubric.md Scores.xlsx
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .. import _markers
from .._markers import DISPLAY_LETTERS, Marker, normalize_display, parse_marker
from ._notebook import GENERATED_BY, RubricBuild, build_rubric, fmt_points
from ._render import DEFAULTS_FILE, check_overwrite, combine_rubrics, has_scores, render_rubric
from ._scores import FillResult, Progress, add_students, fill_rubrics, score_rows, sheet_progress, write_score_sheet
from ._packets import PacketResult, build_grading_packets, combine_handwork, split_grading_packets
from ._anonymous import LinkResult, anonymized_notebook, link_scores, notebook_copy, read_covers
from ._check import CheckResult, check_submissions, read_check
from ._autoscore import ItemMatch, ScoreResult, TargetMatch, match_items, score_checks

__all__ = [
    "export_rubric",
    "set_rubric_display",
    "write_rubric",
    "render_rubric",
    "combine_rubrics",
    "write_score_sheet",
    "add_students",
    "sheet_progress",
    "score_rows",
    "fill_rubrics",
    "FillResult",
    "build_grading_packets",
    "combine_handwork",
    "split_grading_packets",
    "PacketResult",
    "read_covers",
    "link_scores",
    "anonymized_notebook",
    "notebook_copy",
    "LinkResult",
    "check_submissions",
    "read_check",
    "CheckResult",
    "score_checks",
    "match_items",
    "ScoreResult",
    "ItemMatch",
    "TargetMatch",
    "parse_marker",
    "Marker",
    "RubricExport",
    "DISPLAY_LETTERS",
    "DEFAULTS_FILE",
]


def set_rubric_display(letters: str | None = None) -> None:
    """Set how marked calculations appear in the rubric for the whole
    notebook, e.g. ``set_rubric_display("sr")``

    Applies to every ``%%kilojoule`` cell run afterward, so call it near the
    top of the notebook and re-run the cells before :func:`export_rubric`.
    A cell's ``--rubric`` flag and a marker's own letters (``#[3 s]``) still
    take precedence.

    :param letters: any combination of ``s`` (symbolic), ``n`` (numbers
        substituted), ``r`` (result) (Default value = None: go back to
        matching each cell's own display)
    :raises ValueError: for letters other than ``s``, ``n``, ``r``
    """
    _markers.default_display = normalize_display(letters) if letters else None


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

    def report(self) -> str:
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


def write_rubric(notebook: str | Path, output: str | Path | None = None, pdf: bool = False, overwrite: bool = False,
                 title: str | None = None, session_runs: dict[str, list[dict]] | None = None) -> RubricExport:
    """Write a notebook's rubric file (see :func:`export_rubric`) and return
    what was done instead of printing it

    :param notebook: path to the saved ``.ipynb``
    :param session_runs: rubric data from ``%%kilojoule`` cells run in the
        current kernel, preferred over the saved outputs (Default value =
        None, use only what's saved)
    :returns: a :class:`RubricExport`
    """
    notebook = Path(notebook).resolve()
    if output:
        output = Path(output)
    else:
        from ..assignments._layout import rubric_path  # Instructor/Rubric/ in a problem folder's layout

        output = rubric_path(notebook)
        output.parent.mkdir(parents=True, exist_ok=True)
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


def export_rubric(filename: str | Path | None = None, pdf: bool = False, output: str | Path | None = None,
                  overwrite: bool = False, title: str | None = None) -> None:
    """Write this notebook's rubric to ``<notebook>-Rubric.md`` next to it,
    or in ``Instructor/Rubric/`` for a source in a problem folder's layout

    It reads the notebook as saved on disk, as
    :func:`~kilojoule.export.export_pdf` does, so save it first. The
    calculations come from the ``%%kilojoule`` cells' saved results. The
    file is a blank
    rubric: copy it to type in a student's scores (``[1.5 / 2]``), and
    render the copy with :func:`render_rubric`.

    Prints what it wrote and anything to check (points that don't add up,
    duplicate or skipped part letters, cells edited since they last ran).

    For a solution notebook whose steps are marked with points::

        from kilojoule.rubric import export_rubric
        export_rubric("HW 3.2 Cooling a plate.ipynb")    # writes HW 3.2 Cooling a plate-Rubric.md, and prints:
        #   Cooling a plate: 10 points
        #   (a) 8  (b) 2

    :param filename: notebook to read (default: the current notebook)
    :param pdf: also render the rubric to PDF
    :param output: where to write the ``.md`` (default: next to the notebook,
        or in ``Instructor/Rubric/``)
    :param overwrite: replace the ``.md`` even if kiloJoule didn't write it or
        it has scores typed in (default: refuse with an explanation instead)
    :param title: problem title (default: the notebook's first heading)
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
