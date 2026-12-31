"""Scoring correct answers automatically

:func:`check_submissions` collects what each student's notebook ends
with into ``Checks/<student>-<problem>.json``. :func:`score_checks` then
compares it with the problem's answers (``Instructor/<name>-Answers.toml``)
and puts the points of each item answered correctly into the score
sheet's blank cells.

**Matching**, for each value a rubric item records (a *target*):

- **correct:** the student's value of the same name agrees at the
  answers' significant figures, rounded in base units as
  ``check_solution`` rounds them (or within the item's ``tol=``), with
  the same dimensions;
- **renamed:** not correct by its name, but a value of the same
  dimensions under another name agrees;
- **close:** the value of the same name is within ``grading.close`` (2%)
  or agrees apart from a typical slip: its sign, a factor of 1000, a
  273.15 offset (°C for K), or its units dropped (a plain number equal to
  the value in the solution's units, or in base units);
- **wrong:** the name holds something else; **missing:** no such name.

An item is correct when all its targets are.

**Scoring**: an item correct by its own names gets its full
points, unless it's ``manual``. Renamed and close values are never
scored. Nothing takes points off: an item that isn't correct stays
blank. Scores go into blank item cells only, with a green fill and a
comment saying what matched, and never under a part or problem a grader
scored. Checking again refreshes the cells it filled (a grader's own
number in one is left alone) and clears those no longer correct.

**The grader's note**: every other item checked gets a comment on
its blank cell saying what was found, a problem whose notebook raised
errors gets one on its row, and each student's Checks page and the
class's ``summary.csv`` are written beside the checks (``_notes.py``).

**Copies with different versions or problems**: each copy is
compared with the answers of the problem and version it was dealt, from
the assignment's page map, and scored on that problem's rows (``P1-2``
for the second problem number 1 is drawn from).
"""

from __future__ import annotations

import ast
import functools
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .._uncertainty import _digits

#: a share: how far off a value may be and still be listed as close
CLOSE = 0.02
#: the author of an automatic score's comment, which marks the cell as filled here
AUTHOR = "kiloJoule"
#: an automatic score's fill (Excel's "good" green)
FILL = "C6EFCE"
_OFFSET = 273.15


# ---------------------------------------------------------------- matching


@dataclass
class TargetMatch:
    """How one of an item's values compares with the student's

    :ivar target: the name the solution gives it (``T[2]``)
    :ivar kind: ``correct``, ``renamed``, ``close``, ``wrong`` or ``missing``
    :ivar solution: the solution's value, as text in its units
    :ivar found: the student's name it was compared under (their own for
        ``correct``, ``close`` and ``wrong``, another for ``renamed``)
    :ivar value: the student's value, as text in the solution's units
    :ivar slip: for ``close``, what's off (``"1.5% off"``, ``"its sign"``)
    :ivar also: other names the value was found under (``renamed``)
    """

    target: str
    kind: str
    solution: str
    found: str = ""
    value: str = ""
    slip: str = ""
    also: List[str] = field(default_factory=list)

    def text(self) -> str:
        """One line for a comment or a report"""
        if self.kind == "correct":
            return f"{self.target} = {self.value} (solution {self.solution})"
        if self.kind == "renamed":
            more = f" (also {', '.join(self.also)})" if self.also else ""
            return f"{self.target}: found as {self.found} = {self.value}{more}; solution {self.solution}"
        if self.kind == "close":
            return f"{self.target} = {self.value}, close: {self.slip}; solution {self.solution}"
        if self.kind == "wrong":
            return f"{self.target} = {self.value}; solution {self.solution}"
        return f"{self.target}: not found; solution {self.solution}"


@dataclass
class ItemMatch:
    """How a rubric item's values compare with a student's

    :ivar row: the score sheet's row (``P1.a.3``)
    :ivar item: the item's ID in its problem's rubric (``a.3``)
    """

    row: str
    item: str
    points: float
    label: str
    manual: bool
    targets: List[TargetMatch]

    @property
    def correct(self) -> bool:
        """Whether every value is correct under its own name"""
        return bool(self.targets) and all(t.kind == "correct" for t in self.targets)

    @property
    def scored(self) -> bool:
        """Whether the item gets its points automatically"""
        return self.correct and not self.manual

    @property
    def kind(self) -> str:
        """The item's result: its targets' least correct kind"""
        order = ("missing", "wrong", "close", "renamed", "correct")
        return min((t.kind for t in self.targets), key=order.index) if self.targets else "missing"

    def comment(self) -> str:
        """The score cell's comment"""
        if self.scored:
            head = "Scored automatically"
        elif self.correct:
            head = "Correct, but marked manual: score it by hand"
        else:
            head = "Checked automatically, not scored"
        return "\n".join([f"{AUTHOR}: {head}", *(t.text() for t in self.targets)])


def canonical(name: str) -> str:
    """A name as both the solution and the checker may write it, for
    comparing: ``T['2']``, ``T[2]`` -> ``T[2]``; ``q['2-3']``,
    ``q[2, 3]`` -> ``q[2,3]``"""
    try:
        node = ast.parse(name.strip(), mode="eval").body
    except SyntaxError:
        return name.replace(" ", "")
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        index = node.slice
        elements = index.elts if isinstance(index, ast.Tuple) else [index]
        parts = [str(e.value) if isinstance(e, ast.Constant) else ast.unparse(e) for e in elements]
        if len(parts) == 1 and "-" in parts[0] and not parts[0].startswith("-"):
            parts = parts[0].split("-")  # a process, q['2-3']
        return f"{node.value.id}[{','.join(p.strip() for p in parts)}]"
    return ast.unparse(node)


@functools.lru_cache(maxsize=256)
def _dimensionality(base_units: str):
    from ..units import Quantity

    try:
        return str(Quantity(1, base_units or "").dimensionality)
    except Exception:
        return f"?{base_units}"


def _usable(record) -> bool:
    return isinstance(record, dict) and "base" in record and not record.get("too_large")


def _array(record):
    import numpy as np

    return np.asarray(record["base"], dtype=float)


def _agrees(student, solution, sigfigs: int, tol: Optional[float]) -> bool:
    """Whether two arrays of base magnitudes agree: at `sigfigs`, rounded as
    ``check_solution`` rounds them, or within `tol` (a share)"""
    import numpy as np

    from ..solution_hash import default_machine_zero, hashq

    if student.shape != solution.shape:
        return False
    if tol is not None:
        return bool(np.all(np.abs(student - solution) <= tol * np.abs(solution) + default_machine_zero))
    # most values are far apart: only those within 1% are rounded and compared
    if not np.allclose(student, solution, rtol=0.01, atol=2 * default_machine_zero):
        return False
    return all(hashq(float(s), sigfigs=sigfigs, verbose=False)[0] == hashq(float(x), sigfigs=sigfigs, verbose=False)[0]
               for s, x in zip(student.flat, solution.flat))


def _value_text(record) -> str:
    """A record's value as text, in the units it was shown in (``7.29 W/Δ°C/m²``)"""
    import numpy as np

    from ..units import Quantity

    magnitude, units = _array(record), ""
    try:
        quantity = Quantity(magnitude, record.get("base_units") or "")
        if record.get("units"):
            quantity = quantity.to(record["units"])
        magnitude, units = np.asarray(quantity.magnitude, dtype=float), f"{quantity.units:~P}"
    except Exception:
        units = record.get("base_units") or ""
    if magnitude.ndim == 0:
        text = _digits.as_text(float(magnitude), 4)
    else:
        flat = [_digits.as_text(x, 4) for x in magnitude.flat]
        text = "[" + ", ".join(flat[:3]) + (", …" if len(flat) > 3 else "") + "]"
    return f"{text} {units}".strip()


def _shown_magnitude(record):
    """The solution's magnitude in the units it shows (for a value with
    its units dropped), or ``None``"""
    import numpy as np

    from ..units import Quantity

    units = record.get("units") or ""
    if not units:
        return None
    try:
        return np.asarray(Quantity(_array(record), record.get("base_units") or "").to(units).magnitude, dtype=float)
    except Exception:
        return None


def _slip(student_record, solution_record, sigfigs, tol, close) -> str:
    """What's off in a value close to the solution's, or ``""``"""
    import numpy as np

    s, x = _array(student_record), _array(solution_record)
    if s.shape != x.shape:
        return ""
    student_dims = _dimensionality(student_record.get("base_units") or "")
    solution_dims = _dimensionality(solution_record.get("base_units") or "")
    if student_dims != solution_dims:
        if student_dims == _dimensionality("") and solution_record.get("base_units"):
            shown = _shown_magnitude(solution_record)
            if (shown is not None and _agrees(s, shown, sigfigs, tol)) or _agrees(s, x, sigfigs, tol):
                return "its units dropped"
        return ""
    if np.any(x != 0) and _agrees(-s, x, sigfigs, tol):
        return "its sign"
    if _agrees(s * 1000, x, sigfigs, tol) or _agrees(s / 1000, x, sigfigs, tol):
        return "a factor of 1000"
    if solution_record.get("base_units") == "K" and (
            _agrees(s + _OFFSET, x, sigfigs, tol) or _agrees(s - _OFFSET, x, sigfigs, tol)):
        return "273.15 off (°C for K)"
    s, x = s.reshape(-1), x.reshape(-1)
    nonzero = x != 0
    if np.any(nonzero) and np.all(s[~nonzero] == 0):
        off = float(np.max(np.abs(s[nonzero] - x[nonzero]) / np.abs(x[nonzero])))
        if off <= close:
            return f"{_digits.to_places(100*off, 1)}% off"
    return ""


def match_target(target: str, solution_record: dict, values: Dict[str, dict], sigfigs: int = 3,
                 tol: Optional[float] = None, close: float = CLOSE) -> TargetMatch:
    """How a student's `values` (a check's, name -> record) compare with one
    of an item's values"""
    solution = _value_text(solution_record)
    key = canonical(target)
    own = next(((name, record) for name, record in values.items() if canonical(name) == key), None)
    dims = _dimensionality(solution_record.get("base_units") or "")
    x = _array(solution_record)

    def agrees(record):
        return (_usable(record) and _dimensionality(record.get("base_units") or "") == dims
                and _agrees(_array(record), x, sigfigs, tol))

    if own is not None and agrees(own[1]):
        return TargetMatch(target, "correct", solution, own[0], _value_text(own[1]))
    renamed = [name for name, record in values.items() if canonical(name) != key and agrees(record)]
    if renamed:
        return TargetMatch(target, "renamed", solution, renamed[0], _value_text(values[renamed[0]]),
                           also=renamed[1:4])
    if own is None:
        return TargetMatch(target, "missing", solution)
    name, record = own
    if not _usable(record):
        what = "an array too large to compare" if isinstance(record, dict) and record.get("too_large") else "not a number"
        return TargetMatch(target, "wrong", solution, name, what)
    slip = _slip(record, solution_record, sigfigs, tol, close)
    return TargetMatch(target, "close" if slip else "wrong", solution, name, _value_text(record), slip)


def match_items(answers: Dict[str, dict], values: Dict[str, dict], problem: int | str = 1,
                sigfigs: int = 3, close: float = CLOSE) -> List[ItemMatch]:
    """Each valued item of a problem's answers (:func:`read_answers`)
    compared with a student's values (a check's)"""
    from ..display._records import value_record

    matches = []
    for item, entry in answers.items():
        targets = []
        for target, value in entry["values"].items():
            record = value_record(value)
            if record is None:
                continue
            targets.append(match_target(target, record, values, sigfigs, entry.get("tol"), close))
        if targets:
            matches.append(ItemMatch(f"P{problem}.{item}", item, float(entry["points"] or 0),
                                     entry.get("label", ""), bool(entry.get("manual")), targets))
    return matches


# ---------------------------------------------------------------- the problems


def close_setting(start: Path | None = None) -> float:
    """``[grading] close`` from the ``kilojoule.toml`` files (a share,
    ``0.02``, or a percentage, ``"2%"``), else :data:`CLOSE`"""
    import tomllib

    from .._params import definition_files
    from .._markers import parse_tol

    for path in definition_files(start):
        try:
            data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        value = (data.get("grading") or {}).get("close")
        if value is None:
            continue
        share = parse_tol(value) if isinstance(value, str) else float(value)
        if share is None or not 0 < share < 1:
            raise ValueError(f"{path}: [grading] close should be a share or a percentage, as in 0.02 or \"2%\"")
        return share
    return CLOSE


def _close(value) -> Optional[float]:
    from .._markers import parse_tol

    if value is None:
        return None
    share = parse_tol(value) if isinstance(value, str) else float(value)
    if share is None or not 0 < share < 1:
        raise ValueError(f"close={value!r}: give a share or a percentage, as in 0.02 or \"2%\"")
    return share


def rubric_problems(rubric: str | Path) -> list:
    """Each problem of a rubric, by the score sheet's number: its
    :class:`~kilojoule.assignments._problem.ProblemFolder`, or ``None`` for
    a problem not in a problem folder (a hand-written rubric)"""
    from ..assignments._dealt import assigned_problem, rubric_items
    from ..assignments._problem import find_problem
    from ._frontmatter import split_front_matter
    from ._render import is_assignment

    rubric = Path(rubric).resolve()
    front = split_front_matter(rubric.read_text(encoding="utf-8"))[0]
    if is_assignment(front):
        return [assigned_problem(choice) for *_, choice in rubric_items(rubric)]
    if rubric.parent.name == "Rubric" and rubric.parent.parent.name == "Instructor":
        try:
            return [find_problem(rubric.parents[2])]
        except (ValueError, FileNotFoundError):
            pass
    return [None]


# ---------------------------------------------------------------- the sheet


@dataclass
class ScoreResult:
    """What :func:`score_checks` did

    :ivar matches: student -> problem number (``"1-2"`` for the second
        problem number 1 is drawn from) -> its items' matches
    :ivar versions: for copies that differ, student -> problem number ->
        which it was dealt (``version B``, ``HT-0142 version B``)
    :ivar filled: cells scored that were blank
    :ivar kept: cells scored before that still are
    :ivar cleared: cells scored before that no longer are, now blank
    :ivar notes: the Checks pages written
    :ivar summary: ``summary.csv``, if written
    """

    scores: Path
    matches: Dict[str, Dict[int, List[ItemMatch]]]
    filled: int = 0
    kept: int = 0
    cleared: int = 0
    warnings: List[str] = field(default_factory=list)
    notes: List[Path] = field(default_factory=list)
    summary: Optional[Path] = None
    versions: Dict[str, Dict[int, str]] = field(default_factory=dict)

    def report(self) -> str:
        """A short summary, as printed by the command line"""
        lines = [f"Scored {self.filled} items automatically in {self.scores.name}"
                 + (f" ({self.kept} scored before" if self.kept else "")
                 + (f"{', ' if self.kept else ' ('}{self.cleared} cleared" if self.cleared else "")
                 + (")" if self.kept or self.cleared else "")]
        width = max((len(s) for s in self.matches), default=0)
        for student, problems in self.matches.items():
            parts = []
            for n, items in problems.items():
                counts = {}
                for item in items:
                    kind = "manual" if item.correct and item.manual else item.kind
                    counts[kind] = counts.get(kind, 0) + 1
                said = [f"{counts.get('correct', 0)} of {len(items)} scored"]
                said += [f"{counts[k]} {k}" for k in ("manual", "renamed", "close", "wrong", "missing") if k in counts]
                dealt = self.versions.get(student, {}).get(n)
                parts.append(f"P{n}" + (f" ({dealt})" if dealt else "") + ": " + ", ".join(said))
            lines.append(f"  {student:<{width}}  " + ("; ".join(parts) or "no check"))
        if self.summary is not None:
            pages = f"{len(self.notes)} Checks page{'s' if len(self.notes) != 1 else ''} and " if self.notes else ""
            lines.append(f"Wrote {pages}{self.summary.name} in {self.summary.parent.name}")
        if self.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _ours(cell) -> bool:
    return cell.comment is not None and cell.comment.author == AUTHOR


def _comment(text: str):
    """An Excel comment by :data:`AUTHOR`, sized to its text"""
    from openpyxl.comments import Comment

    lines = sum(1 + len(line) // 60 for line in text.splitlines())
    return Comment(text, AUTHOR, width=360, height=min(400, 24 + 15 * lines))


def _same_number(value, points) -> bool:
    try:
        return abs(float(value) - points) < 1e-9
    except (TypeError, ValueError):
        return False


def _dealt_answers(dealt, students, answers_of) -> dict:
    """What each numbered copy is compared with, when the copies' versions
    or problems differ: ``{copy: [(number, check names, items,
    choice)]}``, with the sheet's numbers (``"1-2"``)

    A check may be named for the problem, its ID or its number (``P1``),
    as the notebooks, packets and checks were.
    """
    answers, compared = {}, {}
    for student in students:
        if student not in dealt.hands:
            continue  # listed with the copies' rubrics
        compared[student] = []
        hand = dealt.hand(student)
        for choice in hand.choices:
            if choice.source is None:  # a hand-written rubric
                continue
            n = dealt.row(choice)
            if choice not in answers:
                text = dealt.text(choice)
                answers[choice] = answers_of(n, choice.answers, f"P{n}" + (f" ({text})" if text else ""))
            if answers[choice] is not None:
                compared[student].append((n, hand.names(choice), answers[choice], choice))
    return compared


def score_checks(rubric: str | Path, scores: str | Path, checks: str | Path = "Checks",
                 problems: list[str | Path] | None = None, close: str | None = None, notes: bool = True) -> ScoreResult:
    """Score the items each student answered correctly, in the score sheet

    For each student column of `scores` and each problem of `rubric`,
    reads the student's check (:func:`check_submissions`) and the
    problem's answers, matches them (see the module's description), and
    puts the full points of each item correct under its own names into
    its cell, if it's blank and no part or problem above it has a score:
    green, with a comment saying what matched. Every other item checked
    gets a comment saying what was found, and a problem whose notebook
    raised errors gets one listing them. Run it again after checking
    again: it refreshes its own cells and comments.

    When an assignment's copies differ (``versions:``, ``draw:``), each
    copy is compared with the answers of its own problem and version.

    :param rubric: the rubric the score sheet was made from: a problem's
        (``Instructor/Rubric/<name>-Rubric.md``) or an assignment file
    :param scores: the score sheet ``.xlsx`` (closed in Excel)
    :param checks: the folder of checks (Default value = "Checks")
    :param problems: each problem's folder or name, in the rubric's order,
        when the rubric doesn't say (``None`` for one not scored; not
        for copies that differ) (Default value = None, from the rubric)
    :param close: how far off a value may be and still be listed as
        close: a share or a percentage (Default value = None,
        ``[grading] close`` in ``kilojoule.toml``, else 2%)
    :param notes: also write the grader's note in `checks`: a Checks page
        for each student and problem (``<student>-<problem>-Checks.pdf``,
        for :func:`build_grading_packets`'s ``checks=``) and
        ``summary.csv``, items by students (Default value = True)
    """
    from ..assignments._dealt import read_dealt
    from ..assignments._layout import answers_path
    from . import _xlsx
    from ._answers import SIGFIGS, read_answers
    from ._check import _problem_name, check_path, read_check
    from ._notes import SUMMARY, note_path, write_note, write_summary
    from ._scores import _copies_rubrics, read_score_sheet, rubric_text, score_rows

    dealt = read_dealt(rubric)
    if dealt is not None and problems is not None:
        raise ValueError(f"problems= isn't for {Path(rubric).name}, whose copies have different versions or problems: "
                         f"{dealt.map.name} says which each has")
    scores = _xlsx.check_suffix(scores)
    close = _close(close)
    if close is None:
        close = close_setting(scores.parent)
    rows = score_rows(rubric_text(rubric))
    sheet = read_score_sheet(scores, rows)
    by_id = {r.id: r for r in rows}
    warnings = []

    def answers_of(n, path, what):
        """The items of an answers file that agree with the sheet's rows;
        ``None``, with a warning, if there's no file"""
        if path is None or not Path(path).is_file():
            warnings.append(f"{what}: no answers file{f' ({Path(path).name})' if path else ''}; build the problem, "
                            "with point markers on the lines whose values are scored")
            return None
        items = read_answers(path)
        for item_id, entry in list(items.items()):
            row = by_id.get(f"P{n}.{item_id}")
            if row is None or row.points is None or abs(row.points - float(entry["points"] or 0)) > 1e-9:
                warnings.append(f"P{n}.{item_id}{what.removeprefix(f'P{n}')}: the answers file and the rubric differ "
                                f"(build the problem again, then make the score sheet from its rubric)")
                del items[item_id]
        return items

    own = {}
    # what each student is compared with: (number, the names its check may have, items, version)
    if dealt is not None:
        # each copy's own rubric has its version's values in its labels; also lists columns that aren't copies
        own = _copies_rubrics(rubric, rows, sheet, warnings)
        compared = _dealt_answers(dealt, sheet.students, answers_of)
    else:
        if problems is None:
            folders = rubric_problems(rubric)
            named = [(f.name, f.answers) if f is not None else None for f in folders]
        else:
            named = []
            for p in problems:
                name, student_folder = _problem_name(p) if p is not None else (None, None)
                named.append(None if name is None else
                             (name, student_folder and answers_path(student_folder.parent / f"{name}.ipynb")))
        everyone = []
        for n in sorted({r.problem for r in rows}):
            if n <= len(named) and named[n - 1] is not None:
                name, path = named[n - 1]
                items = answers_of(n, path, f"P{n}")
                if items is not None:
                    everyone.append((n, [name], items, None))
        compared = {student: everyone for student in sheet.students}

    # match
    matches, read, versions = {}, {}, {}
    for student, answers in compared.items():
        matches[student] = {}
        for n, names, items, choice in answers:
            found = [(name, p) for name in names if (p := check_path(checks, student, name)).is_file()]
            if not found:
                warnings.append(f"{student}, P{n}: no check ({check_path(checks, student, names[0]).name}); "
                                "run check first")
                continue
            name, path = max(found, key=lambda f: f[1].stat().st_mtime)  # the last one checked
            check = read_check(path)
            if check.failed:
                warnings.append(f"{student}, P{n}: the check failed: {check.failed}")
                continue
            matches[student][n] = match_items(items, check.values, n, SIGFIGS, close)
            wrong = ""
            if choice is not None:
                versions.setdefault(student, {})[n] = dealt.text(choice)
                if check.version and choice.varied and check.version != choice.version:
                    wrong = (f"The notebook is version {check.version}'s, but the copy is version {choice.version}: "
                             "its numbers are the other version's")
                    warnings.append(f"{student}, P{n}: {wrong[0].lower()}{wrong[1:]}")
            read[student, n] = (name, check, wrong)
    result = ScoreResult(scores, matches, warnings=warnings, versions=versions)

    # the grader's note: a Checks page per student and problem, and the class's summary
    if notes:
        labels = {student: {r.id: r.label for r in own_rows} for student, (_, own_rows) in own.items()}
        everyones = {r.id: r.label for r in rows}
        for (student, n), (name, check, wrong) in read.items():
            result.notes.append(write_note(note_path(checks, student, name), student, name, matches[student][n],
                                           check, labels.get(student, everyones),
                                           versions.get(student, {}).get(n, ""), wrong))
        result.summary = write_summary(Path(checks) / SUMMARY, matches, rows, versions)

    # the sheet
    openpyxl = _xlsx._openpyxl()
    from openpyxl.styles import PatternFill

    wb = openpyxl.load_workbook(scores)
    ws = wb[_xlsx.SHEET_NAME] if _xlsx.SHEET_NAME in wb.sheetnames else wb.active
    header = [_xlsx._text(c.value) for c in ws[1]]
    columns = {name: i + 1 for i, name in enumerate(header) if i >= 3 and name}
    row_of = {}
    for r in range(2, ws.max_row + 1):
        row_id = _xlsx._text(ws.cell(row=r, column=1).value)
        if row_id:
            row_of[row_id] = r
    green = PatternFill("solid", start_color=FILL, end_color=FILL)

    def above_scored(row_id, column):
        parent = row_id.rsplit(".", 1)[0]
        while True:
            if not _blank(ws.cell(row=row_of[parent], column=column).value):
                return True
            if "." not in parent:
                return False
            parent = parent.rsplit(".", 1)[0]

    for student, problems_matched in matches.items():
        column = columns.get(student)
        if column is None:
            continue
        for n, items in problems_matched.items():
            by_row = {m.row: m for m in items}
            for row_id, r in row_of.items():
                if not row_id.startswith(f"P{n}.") or row_id.count(".") != 2:
                    continue
                cell, match = ws.cell(row=r, column=column), by_row.get(row_id)
                points = by_id[row_id].points if row_id in by_id else None
                scored_here = _ours(cell) and points is not None and _same_number(cell.value, points)
                if not scored_here and not (_blank(cell.value) and (cell.comment is None or _ours(cell))):
                    continue  # a grader's entry or comment: theirs
                if match is not None and match.scored and not above_scored(row_id, column):
                    if scored_here:
                        result.kept += 1
                    else:
                        cell.value, cell.fill = _xlsx._number(match.points), green
                        result.filled += 1
                    cell.comment = _comment(match.comment())
                    continue
                if scored_here:  # no longer correct, or a grader has scored above it
                    cell.value, cell.fill = None, PatternFill()
                    result.cleared += 1
                cell.comment = _comment(match.comment()) if match is not None else None
            # errors, and a notebook of the wrong version, on the problem's row
            cell = ws.cell(row=row_of[f"P{n}"], column=column) if f"P{n}" in row_of else None
            if cell is not None and (cell.comment is None or _ours(cell)):
                _, check, wrong = read[student, n]
                said = [wrong] if wrong else []
                if check.errors:
                    said += ["Values set after these cells are missing; look at that work",
                             *(f"Cell {e.cell} ({e.first_line}): {e.name}: {e.value}" for e in check.errors)]
                cell.comment = _comment("\n".join([f"{AUTHOR}: {said[0][0].lower()}{said[0][1:]}", *said[1:]])) \
                    if said else None
    try:
        wb.save(scores)
    except PermissionError as err:
        raise PermissionError(f"Can't write {scores.name}. If it's open in Excel, close it first.") from err
    return result
