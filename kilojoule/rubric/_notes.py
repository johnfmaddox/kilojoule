"""The grader's note (roadmap feature 23, D141): what checking a
student's notebook found, for the grader to read before marking

:func:`score_checks <kilojoule.rubric._autoscore.score_checks>` writes,
in the checks folder:

- **a Checks page per student and problem**, ``<student>-<problem>-Checks.pdf``,
  listing by part the items scored with the student's values, values
  found under another name, close values with what's off, values not
  matched, and the cells that raised errors.
  :func:`build_grading_packets` puts it first in each student's section
  (``checks=``), and :func:`split_grading_packets` leaves it out of what
  goes back to the student;
- **``summary.csv``**: items by students, each cell ``correct``,
  ``renamed``, ``close``, ``wrong``, ``missing`` or ``manual``, so an item
  nearly everyone misses (often a rubric or problem error) stands out.

The score sheet's comments say the same, item by item.
"""

from __future__ import annotations

import csv
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    import types
    from ._autoscore import ItemMatch
    from ._check import Check
    from ._scores import Row

#: a Checks page's name: ``<student>-<problem>-Checks.pdf``
NOTE_SUFFIX = "-Checks.pdf"
SUMMARY = "summary.csv"
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

#: what each result is called on the page, in the order they're listed
HEADINGS = {
    "correct": "Scored",
    "manual": "Correct, scored by hand (manual)",
    "renamed": "Found under another name",
    "close": "Close",
    "wrong": "Not matched",
    "missing": "Not found",
}
_MARK = {"correct": "✓", "manual": "✓", "renamed": "↷", "close": "≈", "wrong": "✗", "missing": "–"}

# letter paper, in inches, and the text's layout
_PAGE = (8.5, 11.0)
_MARGIN = 0.75
_LINE = 0.19  # inches a line of body text takes
_LABEL = 64  # characters of an item's label shown


def note_path(folder: str | Path, student: str, problem: str) -> Path:
    """Where a student's Checks page for a problem goes"""
    return Path(folder) / _UNSAFE.sub("_", f"{student}-{problem}{NOTE_SUFFIX}")


def result_kind(item: ItemMatch) -> str:
    """An item's result as the note and the summary give it"""
    return "manual" if item.correct and item.manual else item.kind


def _lines(student, problem, items, check, labels, version="", wrong="") -> List[tuple]:
    """The page's lines, as (style, text): ``title``, ``subtitle``,
    ``part``, ``heading``, ``item``, ``more`` or ``gap``"""
    lines = [("title", f"Checks: {student}"), ("subtitle", " · ".join(
        [f"{problem}, {version}" if version else problem]
        + ([] if check.anonymous else [Path(check.notebook).name])))]
    scored = sum(i.points for i in items if i.scored)
    possible = sum(i.points for i in items)
    lines.append(("subtitle", f"Scored automatically: {scored:g} of the {possible:g} points checked "
                              f"({sum(1 for i in items if i.scored)} of {len(items)} items)"))
    if wrong:
        lines += [("gap", ""), ("part", wrong)]
    if check.errors:
        lines += [("gap", ""), ("part", "Errors: values set after these cells are missing; look at that work")]
        for e in check.errors:
            lines.append(("item", f"Cell {e.cell} ({e.first_line}): {e.name}: {e.value}".rstrip(": ")))
    if check.skipped_cells:
        lines.append(("subtitle", f"Not run (they export or build): cell{'s' if len(check.skipped_cells) > 1 else ''} "
                                  f"{', '.join(map(str, check.skipped_cells))}"))
    parts = {}
    for item in items:
        parts.setdefault(item.row.rsplit(".", 1)[0], []).append(item)
    for part, part_items in parts.items():
        lines += [("gap", ""), ("part", labels.get(part, part))]
        for kind, heading in HEADINGS.items():
            chosen = [i for i in part_items if result_kind(i) == kind]
            if not chosen:
                continue
            lines.append(("heading", heading))
            for item in chosen:
                label = labels.get(item.row, "")
                if len(label) > _LABEL:  # a find item's label is its whole calculation
                    label = label[:_LABEL - 1].rstrip() + "…"
                head = f"{_MARK[kind]} {item.item} [{item.points:g}]" + (f" {label}" if label else "")
                lines.append(("item", head))
                for target in item.targets:
                    lines.append(("more", target.text()))
    return lines


def write_note(path: str | Path, student: str, problem: str, items: list[ItemMatch], check: Check,
               labels: dict[str, str], version: str = "", wrong: str = "") -> Path:
    """Write a student's Checks page for a problem (one page or more)

    :param version: which problem and version the copy was dealt
        (``version B``), if the copies differ
    :param wrong: a line saying the notebook is another version's
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    styles = {
        "title": dict(size=15, weight="bold"), "subtitle": dict(size=9.5, color="0.35"),
        "part": dict(size=11, weight="bold"), "heading": dict(size=9.5, style="italic", color="0.3"),
        "item": dict(size=9.5), "more": dict(size=8.5, color="0.25"), "gap": dict(size=6),
    }
    indent = {"title": 0, "subtitle": 0, "part": 0, "heading": 0.15, "item": 0.3, "more": 0.55, "gap": 0}
    lead = {"title": 1.6, "subtitle": 1.0, "part": 1.3, "heading": 1.1, "item": 1.0, "more": 0.95, "gap": 0.5}
    wrapped = []
    for style, text in _lines(student, problem, items, check, labels, version, wrong):
        # characters a line holds: DejaVu Sans averages about 0.55 em a character, bold 0.62
        em = styles[style]["size"] * (0.62 if styles[style].get("weight") == "bold" else 0.55)
        width = max(20, int((_PAGE[0] - 2 * _MARGIN - indent[style]) * 72 / em))
        for k, piece in enumerate(textwrap.wrap(text, width) or [""]):
            wrapped.append((style, ("    " if k else "") + piece))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # TrueType fonts, so the page's text can be searched and copied
    with matplotlib.rc_context({"pdf.fonttype": 42}), \
            PdfPages(path, metadata={"Title": f"Checks: {student}, {problem}", "Creator": "kiloJoule"}) as pdf:
        y, fig = None, None
        for style, text in wrapped:
            step = lead[style] * _LINE
            if fig is None or y - step < _MARGIN:
                if fig is not None:
                    pdf.savefig(fig)
                fig = Figure(figsize=_PAGE)
                y = _PAGE[1] - _MARGIN
                if style == "gap":
                    continue
            y -= step
            if text:
                fig.text((_MARGIN + indent[style]) / _PAGE[0], y / _PAGE[1], text, va="baseline",
                         family="DejaVu Sans", **styles[style])
        if fig is not None:
            pdf.savefig(fig)
    return path


def _letter(text) -> str:
    """The letter of ``HT-0142 version B``, or ``""``"""
    return text.rpartition("version ")[2] if "version " in text else ""


def write_summary(path: str | Path, matches: dict[str, Any], rows: list[Row | types.SimpleNamespace],
                  versions: dict[str, Any] | None = None) -> Path:
    """``summary.csv``: a row per valued item, a column per student, with
    each item's count of students correct

    :param matches: student -> problem -> its :class:`ItemMatch` list
    :param rows: the score sheet's rows (``score_rows``), for the order and labels
    :param versions: for copies that differ, student -> problem ->
        ``version B``: adds each item's count by version, since an item
        everyone with one version misses is usually that version's error
        (left out when every student has a version of their own)
    """
    versions = versions or {}
    pairs = [(n, text) for problems in versions.values() for n, text in problems.items() if _letter(text)]
    if len(set(pairs)) == len(pairs):
        versions = {}  # one student each: nothing to compare
    results: Dict[str, Dict[str, str]] = {}
    for student, problems in matches.items():
        for items in problems.values():
            for item in items:
                results.setdefault(item.row, {})[student] = result_kind(item)
    students = list(matches)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        by_version = ["by version"] if versions else []
        out.writerow(["id", "points", "item", "correct", *by_version, *students])
        for row in rows:
            if row.id not in results:
                continue
            got = results[row.id]
            checked = [s for s in students if s in got]
            right = [s for s in checked if got[s] in ("correct", "manual")]
            if versions:
                dealt = {s: _letter(versions.get(s, {}).get(row.problem, "")) for s in checked}
                found = sorted(set(dealt.values()) - {""}, key=lambda v: (len(v), v))
                by_version = [", ".join(f"{v} {sum(dealt[s] == v for s in right)}/"
                                        f"{sum(d == v for d in dealt.values())}" for v in found)]
            out.writerow([row.id, f"{row.points:g}", row.label, f"{len(right)}/{len(checked)}", *by_version,
                          *(got.get(s, "") for s in students)])
    return path
