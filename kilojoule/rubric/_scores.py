"""Score sheets: grade a whole class in one Excel workbook, then fill in each
student's rubric from it

The sheet has a row for each problem, part and item, a ``codes`` row per
problem for mistake codes, and a column for each student. A problem counts as
graded for a student once anything is entered for it. Then every item needs a
score: one entered for it, one entered for a part or problem above it (which
stands for everything under it, shown as ``-``), or full credit less what the
mistake codes entered take off it. A score entered along with scores under it
must equal their sum. See ``docs/rubrics.md``.
"""

from __future__ import annotations

import csv
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from . import _xlsx
from ._frontmatter import front_matter_value, front_matter_with, split_front_matter
from ._notebook import fmt_points
from ._plaintext import text_with_math
from ._render import combine_rubrics, is_assignment, render_rubric

FILLED_BY = "kilojoule.fill_rubrics"
SHEET_COLUMNS = ("id", "points", "item")
CODES_COLUMNS = ("code", "item", "points", "comment")
#: in a score sheet or a rubric: no score of its own, since a score for the
#: part or problem above it stands for it
COVERED = "-"
_DASHES = (COVERED, "–", "—")  # en and em dashes too, e.g. pasted from elsewhere
_MAX_ERRORS = 40
_UNUSABLE = object()  # an entry that isn't a number or "-"

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*$")
_PART_RE = re.compile(r"^\((\w+)\)\s*\(\s*(?:-|[\d.]*)[_\s]*/\s*([\d.]+)\s*[A-Za-z]*\s*\)\s*(.*)$")
_ITEM_RE = re.compile(r"^ ?[-*+]\s*\[\s*(?:-|[\d.]*)\s*/\s*([\d.]+)\s*\]\s*(.*)$")
_LIST_LINE_RE = re.compile(r"^ {0,3}(?:[-*+]|\d+[.)])(?:\s|$)")
_SCORE_LINE_RE = re.compile(r"^\s*\(\s*[\d.]*[_\s]*/\s*([\d.]+)\s*[A-Za-z]*\s*\)\s*$")
_FENCE_RE = re.compile(r"^ {0,3}(?:`{3,}|~{3,})")
# the awarded-points slot in "[ / 4]" and "( / 10 )"
_ITEM_SLOT_RE = re.compile(r"\[\s*(?:-|[\d.]*)\s*/")
_PAREN_SLOT_RE = re.compile(r"\(\s*(?:-|[\d.]*)[_\s]*/")
_CODE_SPLIT_RE = re.compile(r"[\s,;]+")
_PROBLEM_ID_RE = re.compile(r"^P(\d+(?:-\d+)?)(?:\.|$)")
#: a problem that's one of those its number is drawn from:
#: "Problem 1 (2 of 3): Title", which the sheet calls P1-2
_DRAWN_RE = re.compile(r"^Problem\s+(\d+)\s+\((\d+) of \d+\)")


# ---------------------------------------------------------------- rubric rows
@dataclass
class Row:
    """One row of a score sheet

    :ivar id: ``P1`` (a problem), ``P1 codes`` (its mistake codes), ``P1.a``
        (a part) or ``P1.a.3`` (the part's third item)
    :ivar points: points possible (``None`` for a codes row)
    :ivar label: the row's text in the sheet, as plain text: the problem or
        part title, or the first line of the item
    :ivar kind: ``"score"``, or ``"codes"`` for a problem's mistake codes
    :ivar problem: problem number, or ``"1-2"`` for the second of the
        problems number 1 is drawn from
    :ivar children: ids of the rows scored under this one: a problem's
        parts, or a part's items
    :ivar details: the item's further lines, as plain text, shown below it
    """

    id: str
    points: Optional[float]
    label: str
    kind: str
    problem: Union[int, str]
    line: Optional[int] = None  # body line holding the score slot or heading
    after: Optional[int] = None  # body line where this row's comments go
    children: List[str] = field(default_factory=list)
    details: List[str] = field(default_factory=list)


@dataclass
class _Part:
    label: str
    title: str
    possible: float
    line: int
    items: list = field(default_factory=list)  # (line, possible, text)


@dataclass
class _Problem:
    title: str
    line: Optional[int]
    explicit: bool
    parts: list = field(default_factory=list)
    score_line: Optional[int] = None
    score_possible: Optional[float] = None


def _item_end(lines, i):
    """Index just past the item starting on line `i` (its continuation lines)"""
    j = i + 1
    while j < len(lines) and lines[j].strip() and not _LIST_LINE_RE.match(lines[j]) \
            and not _HEADING_RE.match(lines[j]):
        j += 1
    return j


def _parse(body):
    """The rubric's problems, parts and items, read the way ``rubric.lua``
    reads them"""
    lines = body.split("\n")
    problems = [_Problem(title="", line=None, explicit=False)]
    problem, part, in_fence = problems[0], None, False
    for i, line in enumerate(lines):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            level, content = len(heading.group(1)), heading.group(2)
            m = _PART_RE.match(content)
            if m:
                part = _Part(m.group(1), m.group(3).strip(), float(m.group(2)), i)
                problem.parts.append(part)
            elif level <= 2:
                part = None
                problem = _Problem(title=content.strip(), line=i, explicit=True)
                problems.append(problem)
            else:
                part = None  # a section banner ends the part, as in rubric.lua
            continue
        m = _ITEM_RE.match(line)
        if m:
            if part is not None:
                part.items.append((i, float(m.group(1)), m.group(2)))
            continue
        m = _SCORE_LINE_RE.match(line)
        if m and not problem.parts and problem.score_line is None:
            problem.score_line, problem.score_possible = i, float(m.group(1))
    if len(problems) > 1 and not problems[0].parts:
        problems.pop(0)
    return lines, problems


def score_rows(text: str) -> list[Row]:
    """The score-sheet rows for a rubric's text (a problem rubric or a
    combined assignment rubric), in rubric order

    :raises ValueError: if two parts of a problem share a label
    """
    front, body = split_front_matter(text)
    lines, problems = _parse(body)
    rows, seen, n = [], set(), 0
    count = 0
    for pr in problems:
        drawn = _DRAWN_RE.match(pr.title)
        if drawn:
            count = int(drawn.group(1))
            n = f"{count}-{drawn.group(2)}"
        else:
            count += 1
            n = count
        title = text_with_math(pr.title or str(front_matter_value(front, "title") or f"Problem {n}"))
        if pr.parts:
            possible = sum(p.possible for p in pr.parts)
        elif pr.score_line is not None:
            possible = pr.score_possible
        else:
            continue  # no point value: nothing to score
        # the problem's score goes on its score line, or on one added under its heading
        line = pr.score_line if pr.score_line is not None else pr.line
        problem = Row(f"P{n}", possible, title, "score", n, line=line, after=None if line is None else line + 1)
        rows += [problem, Row(f"P{n} codes", None, "Mistake codes", "codes", n)]
        for part in pr.parts:
            pid = f"P{n}.{part.label}"
            if pid in seen:
                raise ValueError(f"Problem {n} has two parts labeled ({part.label})")
            seen.add(pid)
            label = f"({part.label}) {text_with_math(part.title)}"
            part_row = Row(pid, part.possible, label, "score", n, line=part.line, after=part.line + 1)
            problem.children.append(pid)
            rows.append(part_row)
            for k, (line, possible, first) in enumerate(part.items, start=1):
                end = _item_end(lines, line)
                details = [text_with_math(text) for text in lines[line + 1:end] if text.strip()]
                part_row.children.append(f"{pid}.{k}")
                rows.append(Row(f"{pid}.{k}", possible, text_with_math(first), "score", n,
                                line=line, after=end, details=details))
    return rows


def keyed_text(text: str, rows: list[Row]) -> str:
    """`text` with each row's id shown in its item or part heading, so a
    rendered copy can be read alongside the score sheet"""
    front, body = split_front_matter(text)
    prefix = text[: len(text) - len(body)]
    lines = body.split("\n")
    for r in rows:
        if r.line is None or r.kind == "codes":
            continue
        line = lines[r.line]
        if r.id.count(".") == 2:
            lines[r.line] = re.sub(r"(\[\s*[\d.]*\s*/\s*[\d.]+\s*\])", rf"\1 `{r.id}`", line, count=1)
        elif r.id.count(".") == 1:
            lines[r.line] = re.sub(r"(\(\w+\)\s*\([^)]*/[^)]*\))", rf"\1 `{r.id}`", line, count=1)
        else:  # a problem: on its heading, which may be above its score line
            i = r.line
            while i >= 0 and not re.match(r"^ {0,3}#{1,2}\s", lines[i]):
                i -= 1
            if i >= 0:
                lines[i] = f"{lines[i].rstrip()} `{r.id}`"
    return prefix + "\n".join(lines)


def rubric_text(rubric: str | Path) -> str:
    """A rubric file's text, combining an assignment manifest's problems"""
    rubric = Path(rubric)
    text = rubric.read_text(encoding="utf-8")
    if is_assignment(split_front_matter(text)[0]):
        text = combine_rubrics(rubric)
    return text


# ---------------------------------------------------------------- the sheet
def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [row for row in csv.reader(f)]


def _cell(row, i):
    return row[i].strip() if i < len(row) else ""


def _sheet_has_entries(path):
    table = _xlsx.read_table(path)
    return any(_cell(row, i) for row in table[1:] for i in range(len(SHEET_COLUMNS), len(row)))


def write_score_sheet(rubric: str | Path, students: Sequence[str], output: str | Path, codes: str | Path | None = None,
                      key: str | Path | None = None, overwrite: bool = False) -> list:
    """Write a blank score sheet for grading a class against `rubric`

    An Excel workbook with a row for each problem, part and item, in rubric
    order, and a ``codes`` row under each problem for its mistake codes; and
    a column for each student. Enter scores in it, then make each student's
    rubric with :func:`fill_rubrics`, which says what has to be entered.
    Columns ``id``, ``points`` and ``item`` identify the rows; leave them as
    they are.

    ``item`` is the rubric's text, with its math as plain text
    (``T₁ = T₀+V²/(2·c_p) = 308.13 K``), since a spreadsheet can't show
    LaTeX. An item's first line is on its row, and each further line is on
    a row of its own below, with no id; those rows take no entries. Problems
    and parts are shaded bands; white cells are the ones to fill in.

    For a class of two and one problem's rubric::

        from kilojoule.rubric import write_score_sheet
        students = ["Doe, Jane", "Roe, Rick"]
        rows = write_score_sheet("HW 3.2 Cooling a plate-Rubric.md", students, "Scores.xlsx", codes="Codes.csv")
        [row.id for row in rows]    # ['P1', 'P1 codes', 'P1.a', 'P1.a.1', 'P1.a.2', 'P1.a.3', 'P1.b', 'P1.b.1']

    :param rubric: a problem rubric, or an assignment rubric listing several
        (see :func:`combine_rubrics`)
    :param students: student names, such as ``["Doe, Jane", ...]``; each becomes
        a column
    :param output: the ``.xlsx`` to write
    :param codes: also start a mistake-codes file here, with just its header
        row, if it doesn't exist yet
    :param key: also render the rubric to this PDF with each row's id next to
        its item, to read alongside the sheet; needs pandoc
    :param overwrite: replace `output` even if scores have been entered in it
    :returns: the rows written (:class:`Row`)
    :raises FileExistsError: if `output` already has scores entered
    """
    output = _xlsx.check_suffix(output)
    text = rubric_text(rubric)
    rows = score_rows(text)
    students = [str(s).strip() for s in students]
    duplicates = sorted({s for s in students if students.count(s) > 1})
    if duplicates:
        raise ValueError(f"Students listed more than once: {', '.join(duplicates)}")
    if output.exists() and not overwrite and _sheet_has_entries(output):
        raise FileExistsError(
            f"{output.name} already has scores entered. Pass overwrite=True (--overwrite) "
            "to replace it with a blank sheet."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    _xlsx.write_sheet(output, rows, students)
    if codes is not None and not Path(codes).exists():
        Path(codes).parent.mkdir(parents=True, exist_ok=True)
        with open(codes, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(CODES_COLUMNS)
    if key is not None:
        key = Path(key).resolve()
        key.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".md", dir=key.parent, delete=False, encoding="utf-8", newline="\n"
        ) as f:
            f.write(keyed_text(text, rows))
        try:
            render_rubric(f.name, output=key)
        finally:
            Path(f.name).unlink()
    return rows


def add_students(rubric: Path, students: list[str], scores: Path) -> List[str]:
    """Add a column to a score sheet for each of `students` it doesn't
    have, such as one who turned their work in late, and leave the scores
    entered in it as they are

    :param rubric: the rubric the sheet was made from
    :param students: student names; those with a column are passed over
    :param scores: the score sheet ``.xlsx`` (closed in Excel)
    :returns: the students added
    :raises ValueError: if the sheet doesn't match the rubric
    """
    scores = _xlsx.check_suffix(scores)
    have = set(read_score_sheet(scores, score_rows(rubric_text(rubric))).students)
    new = [s for s in dict.fromkeys(str(s).strip() for s in students) if s not in have]
    if new:
        _xlsx.add_students(scores, new)
    return new


@dataclass
class Progress:
    """How far grading has come, from a score sheet (:func:`sheet_progress`)

    :ivar students: the sheet's student columns
    :ivar finished: problem label (``P1``) -> the students whose every item has a score
    :ivar started: problem label -> those with something entered and something still to fix
    :ivar of: problem label -> how many students have the problem
    """

    students: List[str]
    finished: Dict[str, List[str]] = field(default_factory=dict)
    started: Dict[str, List[str]] = field(default_factory=dict)
    of: Dict[str, int] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        """Whether every problem of every student has its scores"""
        return bool(self.students) and all(len(self.finished[p]) == n for p, n in self.of.items())

    def __str__(self):
        return ", ".join(f"{p}: {len(self.finished[p])} of {n}" for p, n in self.of.items())


def sheet_progress(rubric: Path, scores: Path, codes: str | Path | None = None) -> Progress:
    """How many students have all their scores for each problem, in a score
    sheet as last saved. A problem with only some of its scores, such as
    the ones :func:`score_checks` entered, isn't finished.

    :raises ValueError: if the sheet or the codes can't be read
    """
    rows = score_rows(rubric_text(rubric))
    sheet = read_score_sheet(scores, rows)
    code_book = read_codes(codes, rows) if codes and Path(codes).exists() else {}
    own = _copies_rubrics(rubric, rows, sheet, [])
    result = Progress(sheet.students)
    for r in rows:
        label = f"P{_number(r.problem)}"
        for kept in (result.finished, result.started):
            kept.setdefault(label, [])
        result.of.setdefault(label, 0)
    for student in sheet.students:
        mine = own[student][1] if student in own else rows
        for n in dict.fromkeys(r.problem for r in mine):
            label, errors = f"P{_number(n)}", []
            _, totals, _ = _grade(student, [r for r in mine if r.problem == n], sheet.entries[student], code_book, None,
                                  [], errors)
            result.of[label] += 1
            if errors:
                result.started[label].append(student)
            elif totals[n] is not None:
                result.finished[label].append(student)
    return result


@dataclass
class _Sheet:
    students: List[str]
    entries: Dict[str, Dict[str, str]]  # student -> row id -> what was entered


def read_score_sheet(path: Path, rows: list[Row]) -> _Sheet:
    """Read a score sheet, checking that its rows still match the rubric's

    :raises ValueError: if the sheet's rows or points differ from `rows`,
        or something is entered on a row with no id (an item's further text)
    """
    path = _xlsx.check_suffix(path)
    table = [row for row in _xlsx.read_table(path) if any(row)]
    if not table or [c.lower() for c in table[0][:3]] != list(SHEET_COLUMNS):
        raise ValueError(f"{path.name} isn't a score sheet: its first row should start with id, points, item")
    header = table[0]
    columns = [(i, header[i]) for i in range(len(SHEET_COLUMNS), len(header)) if header[i]]
    names = [name for _, name in columns]
    duplicates = sorted({s for s in names if names.count(s) > 1})
    if duplicates:
        raise ValueError(f"{path.name} lists these students more than once: {', '.join(duplicates)}")
    sheet_rows, entries, above = [], {name: {} for name in names}, "the first row"
    for r in table[1:]:
        row_id = _cell(r, 0)
        if not row_id:
            entered = [name for i, name in columns if _cell(r, i)]
            if entered:
                raise ValueError(
                    f"{path.name}: something is entered for {', '.join(entered)} on a line of "
                    f"{above}'s text, which has no id. Move it to the {above} row."
                )
            continue
        above = row_id
        sheet_rows.append((row_id, _cell(r, 1)))
        for i, name in columns:
            entries[name][row_id] = _cell(r, i)
    _check_rows(path, sheet_rows, rows)
    return _Sheet(names, entries)


def _check_rows(path, sheet_rows, rows):
    def same(points_text, points):
        try:
            return abs(float(points_text) - points) < 1e-9
        except ValueError:
            return False

    problems = []
    sheet_ids = [i for i, _ in sheet_rows]
    rubric_ids = [r.id for r in rows]
    missing = [i for i in rubric_ids if i not in sheet_ids]
    extra = [i for i in sheet_ids if i not in rubric_ids]
    if missing:
        problems.append("rows in the rubric but not the sheet: " + ", ".join(missing))
    if extra:
        problems.append("rows in the sheet but not the rubric: " + ", ".join(extra))
    if not missing and not extra:
        if sheet_ids != rubric_ids:
            problems.append("the rows are in a different order than the rubric's")
        points = dict(sheet_rows)
        problems += [
            f"{r.id} is worth {points[r.id] or '?'} in the sheet but {fmt_points(r.points)} in the rubric"
            for r in rows if r.kind == "score" and not same(points[r.id], r.points)
        ]
    if problems:
        raise ValueError(
            f"{Path(path).name} doesn't match the rubric, which must have changed since the sheet "
            "was made, so scores could land on the wrong items:\n  - " + "\n  - ".join(problems)
            + "\nEdit the sheet's rows to match, or make a new sheet and copy the scores across."
        )


# ---------------------------------------------------------------- codes
@dataclass
class Code:
    """A mistake code: a comment, and points taken off one or more rows

    :ivar effects: ``(target, rows, points)`` -- `points` is added to each
        row's score (negative takes points off), or ``None`` for no credit
    """

    code: str
    problem: int
    comment: str = ""
    effects: list = field(default_factory=list)


def read_codes(path: str | Path, rows: list[Row]) -> dict[tuple[int, str], Code]:
    """Read a mistake-codes file: columns ``code``, ``item``, ``points``,
    ``comment``

    `item` is an item's id (``P1.b.2``, or a part or problem with no items
    under it), or for ``points`` of ``all`` (no credit) also a part or
    problem (``P1.b``, ``P1``), meaning all of its items. `points` is what
    the code adds to the score, e.g. ``-2``. Several lines with the same
    code apply it to several items. Codes belong to the problem their items
    are in, so each problem can have its own ``A``.

    :returns: ``{(problem, CODE): Code}``
    :raises ValueError: for a line that names no row or has no usable points
    """
    path = Path(path)
    table = [row for row in _read_csv(path) if any(c.strip() for c in row)]
    if not table:
        return {}
    header = [c.strip().lower() for c in table[0]]
    if [c for c in CODES_COLUMNS[:3] if c not in header]:
        raise ValueError(f"{path.name} should have the columns {', '.join(CODES_COLUMNS)} in its first row")
    col = {name: header.index(name) for name in CODES_COLUMNS if name in header}
    scored = [r for r in rows if r.kind == "score" and not r.children]  # the items
    codes = {}
    for line_no, row in enumerate(table[1:], start=2):
        code = _cell(row, col["code"])
        if not code:
            continue
        where = f"{path.name} line {line_no} (code {code})"
        target = _cell(row, col["item"])
        targets = [r for r in scored if r.id == target] or \
                  [r for r in scored if r.id.startswith(target + ".")] if target else []
        m = _PROBLEM_ID_RE.match(target)
        if not targets or not m:
            raise ValueError(f"{where}: no item, part or problem '{target}' in the rubric")
        points_text = _cell(row, col["points"])
        if points_text.lower() == "all":
            points = None
        else:
            try:
                points = float(points_text)
            except ValueError:
                raise ValueError(
                    f"{where}: points should be a number such as -2, or 'all' for no credit, "
                    f"not '{points_text}'"
                ) from None
            if len(targets) > 1:
                raise ValueError(
                    f"{where}: {target} has {len(targets)} items to score, so points can't be "
                    "taken off it as a whole. Name one item, use one line per item, or use "
                    "'all' for no credit."
                )
        problem = targets[0].problem
        entry = codes.setdefault((problem, code.upper()), Code(code, problem))
        entry.effects.append((target, targets, points))
        comment = _cell(row, col["comment"]) if "comment" in col else ""
        if comment and not entry.comment:
            entry.comment = comment
    return codes


# ---------------------------------------------------------------- filling in
@dataclass
class StudentScores:
    """One student's results from :func:`fill_rubrics`

    :ivar problems: ``{problem number: (awarded or None if not graded, possible)}``
    """

    student: str
    rubric: Optional[Path]
    pdf: Optional[Path]
    problems: Dict[int, tuple]
    render_warnings: List[str] = field(default_factory=list)

    @property
    def graded(self) -> bool:
        return all(awarded is not None for awarded, _ in self.problems.values())

    @property
    def total(self) -> float | None:
        return sum(a for a, _ in self.problems.values()) if self.graded else None

    @property
    def possible(self) -> float:
        return sum(p for _, p in self.problems.values())


@dataclass
class FillResult:
    """What :func:`fill_rubrics` did"""

    scores: Path
    students: List[StudentScores]
    totals: Optional[Path]
    warnings: List[str]

    def report(self) -> str:
        """A short summary, as printed by the command line"""
        made = "rubrics and PDFs" if any(s.pdf for s in self.students) else "rubrics"
        lines = [f"Filled {len(self.students)} {made} from {self.scores.name}"]
        width = max((len(s.student) for s in self.students), default=0)
        for s in self.students:
            if s.graded:
                lines.append(f"  {s.student:<{width}}  {fmt_points(s.total)} / {fmt_points(s.possible)}")
            else:
                left = [f"P{n}" for n, (a, _) in s.problems.items() if a is None]
                lines.append(f"  {s.student:<{width}}  not graded: {', '.join(left)}")
        if self.totals:
            lines.append(f"Wrote {self.totals.name}")
        if self.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)


def _parent(row_id):
    """``P1.a`` for ``P1.a.3``, ``P1`` for ``P1.a``, ``None`` for ``P1``"""
    return row_id.rsplit(".", 1)[0] if "." in row_id else None


def _listed(ids):
    return ", ".join(ids)


def _grade(student, rows, entered, codes, codes_name, warnings, errors):
    """One student's scores, from what's entered for them in the sheet

    A problem with nothing entered isn't graded yet. In one with anything
    entered, every item needs a score: entered for it; or ``-``, when a
    score entered above it has nothing else entered under it; or full
    credit less what the codes entered take off it. A score entered along
    with scores under it must equal their sum. Whatever doesn't add up is
    appended to `errors`.

    :returns: ``(shown, totals, applied)``: what goes in each row's score
        slot in the rubric (a number, or ``-``), ``{problem: score, or None
        if not graded}``, and ``{problem: [(Code, change, no credit)]}``
    """
    by_id = {r.id: r for r in rows}
    shown, totals, applied = {}, {}, {}
    for n in dict.fromkeys(r.problem for r in rows):
        totals[n] = None
        scored = [r for r in rows if r.problem == n and r.kind == "score"]
        tokens = [t for t in _CODE_SPLIT_RE.split(entered.get(f"P{n} codes", "")) if t]
        texts = {r.id: entered.get(r.id, "") for r in scored}
        if not tokens and not any(texts.values()):
            continue  # not graded yet
        errors_before = len(errors)

        # what was entered: a number, "-", nothing (None), or something unusable
        value = {}
        for r in scored:
            text = texts[r.id]
            if not text or text in _DASHES:
                value[r.id] = COVERED if text else None
                continue
            try:
                value[r.id] = float(text)
            except ValueError:
                errors.append(f"{student}, {r.id}: '{text}' isn't a number or {COVERED}")
                value[r.id] = _UNUSABLE  # a score of some kind, to check the rest against
                continue
            if value[r.id] > r.points + 1e-9:
                warnings.append(f"{student}, {r.id}: {text} is more than the {fmt_points(r.points)} possible")
            elif value[r.id] < 0:
                warnings.append(f"{student}, {r.id}: {text} is negative")

        def numbers_under(r):
            return any(isinstance(value[c], float) or value[c] is _UNUSABLE or numbers_under(by_id[c])
                       for c in r.children)

        # a score with nothing else entered under it stands for everything under it
        covered = set()

        def cover(r):
            for c in r.children:
                covered.add(c)
                cover(by_id[c])

        for r in scored:  # rubric order: a problem, then its parts, then their items
            if r.id not in covered and isinstance(value[r.id], float) and not numbers_under(r):
                cover(r)

        # codes take points off the items left blank (full credit to start)
        applied[n], from_codes = [], {}
        for token in tokens:
            code = codes.get((n, token.upper()))
            if code is None:
                where = f"in {codes_name}" if codes_name else "(no codes file was given)"
                errors.append(f"{student}, P{n}: no code '{token}' for problem {n} {where}")
                continue
            if any(c is code for c, _, _ in applied[n]):
                continue
            change, no_credit = 0.0, False  # what the code actually did, for its comment
            for _, targets, points in code.effects:
                for r in targets:
                    if value[r.id] is not None or r.id in covered:
                        continue  # a score entered, for the item or above it, is the score
                    before = from_codes.get(r.id, r.points)
                    from_codes[r.id] = 0.0 if points is None else min(r.points, max(0.0, before + points))
                    change += from_codes[r.id] - before
                    no_credit = no_credit or points is None
            applied[n].append((code, change, no_credit))
            hit = [r for _, targets, _ in code.effects for r in targets]
            if hit and all(isinstance(value[r.id], float) for r in hit):
                warnings.append(
                    f"{student}, P{n}: code {code.code} takes nothing off: every item it applies to "
                    f"({_listed([r.id for r in hit])}) has a score entered, which is the score (an "
                    "automatic score too). Clear an item's cell for the code to apply to it.")

        # add up, checking every item is accounted for
        gaps = {}  # nearest row above with a score (or None) -> [(id, what's entered)]

        def scored_above(row_id):
            p = _parent(row_id)
            while p is not None and not isinstance(value[p], float):
                p = _parent(p)
            return p

        def resolve(r):
            """r's score, ``-`` if a score above stands for it, or None if
            it can't be worked out"""
            v = value[r.id]
            if v is _UNUSABLE:
                return None  # already reported
            if r.id in covered:
                shown[r.id] = COVERED
                for c in r.children:
                    resolve(by_id[c])
                return COVERED
            if v == COVERED or (v is None and not r.children and r.id not in from_codes):
                gaps.setdefault(scored_above(r.id), []).append((r.id, v))
                return None
            if v is None and not r.children:
                shown[r.id] = from_codes[r.id]
                return shown[r.id]
            under = [(c, resolve(by_id[c])) for c in r.children]
            complete = all(isinstance(s, float) for _, s in under)
            if v is None:
                return sum(s for _, s in under) if complete else None
            shown[r.id] = v
            total = sum(s for _, s in under) if complete else None
            if r.children and complete and abs(total - v) > 1e-9:
                errors.append(
                    f"{student}, {r.id}: {fmt_points(v)} is entered, but its {'items' if '.' in r.id else 'parts'} "
                    f"add up to {fmt_points(total)} ("
                    + " + ".join(f"{fmt_points(s)} for {c}" for c, s in under) + ")"
                )
            return v

        total = resolve(by_id[f"P{n}"])
        for above, gap in gaps.items():
            blank = [i for i, v in gap if v is None]
            dashed = [i for i, v in gap if v == COVERED]
            said = []
            if blank:
                said.append(f"nothing entered for {_listed(blank)}")
            if dashed:
                said.append(f"{COVERED} entered for {_listed(dashed)}")
            said = "; ".join(said)
            if above is not None:
                v = fmt_points(value[above])
                errors.append(f"{student}, {above}: {v} is entered, and so are scores under it, which then "
                              f"have to add up to {v}, with none left out. {said[0].upper()}{said[1:]}.")
            elif blank and any(_parent(i) for i in blank):
                errors.append(f"{student}, P{n}: {said}. Enter a score for each, or one for a part or "
                              "problem above them, which then stands for all of its items.")
            elif blank:
                errors.append(f"{student}, P{n}: {said}. Enter a score for each.")
            else:
                errors.append(f"{student}, P{n}: {said}, but no part or problem above "
                              f"{'it' if len(dashed) == 1 else 'them'} has a score to stand for "
                              f"{'it' if len(dashed) == 1 else 'them'}.")
        if len(errors) == errors_before:
            totals[n] = total
    return shown, totals, applied


def _comment(code, change, no_credit):
    text = f"*{code.code}:* {code.comment}".rstrip()
    if no_credit:
        return f"{text} (no credit)"
    if abs(change) > 1e-9:
        return f"{text} (${'+' if change > 0 else ''}{fmt_points(change)}$)"
    return text


def _filled_text(text, rows, shown, applied, student):
    """The rubric's text with a student's scores, and their codes' comments"""
    front, body = split_front_matter(text)
    lines = body.split("\n")
    by_id = {r.id: r for r in rows}
    inserts = []  # (line index, order, new lines)
    for row_id, value in shown.items():
        r = by_id[row_id]
        mark = value if value == COVERED else fmt_points(value)
        line = "" if r.line is None else lines[r.line]
        if row_id.count(".") == 2:  # an item: "- [ / 4]"
            lines[r.line] = _ITEM_SLOT_RE.sub(f"[{mark} /", line, count=1)
        elif row_id.count(".") == 1:  # a part: "(h) ( / 10 )"
            lines[r.line] = re.sub(r"(\(\w+\)\s*)" + _PAREN_SLOT_RE.pattern, rf"\g<1>( {mark} /", line, count=1)
        elif _SCORE_LINE_RE.match(line):  # a problem's score line
            lines[r.line] = _PAREN_SLOT_RE.sub(f"( {mark} /", line, count=1)
        else:  # a problem without one: add one under its heading (at the top if it has none)
            score_line = f"( {mark} / {fmt_points(r.points)} )"
            inserts.append((0 if r.line is None else r.line + 1, -1, ["", score_line, ""]))
    for n, codes in applied.items():
        for order, (code, change, no_credit) in enumerate(codes):
            comment = _comment(code, change, no_credit)
            target, targets, _ = code.effects[0]
            row = by_id[target]
            if row.id.count(".") == 2:  # under the item, in its list
                inserts.append((row.after, order, [f"- {comment}"]))
            else:  # under the part's or problem's heading or score line
                inserts.append((0 if row.after is None else row.after, order, ["", comment, ""]))
    for index, _, new in sorted(inserts, key=lambda x: (x[0], x[1]), reverse=True):
        lines[index:index] = new
    front = front_matter_with(front, "author", student)
    front = front_matter_with(front, "generated-by", FILLED_BY)
    return "---\n" + front.rstrip("\n") + "\n---\n" + "\n".join(lines)


def _number(problem) -> int:
    """The number of a problem: 1 for ``1`` and for ``"1-2"``"""
    return int(str(problem).partition("-")[0])


def _copies_rubrics(rubric, rows, sheet, errors) -> dict:
    """Each numbered copy's own rubric, when the copies' versions or
    problems differ: ``{copy: (text, rows)}``, its rows named as the
    sheet's are (``P1-2`` for the second problem number 1 is drawn from);
    ``{}`` when every copy has the same

    Adds to `errors` a student column that isn't a copy, a version whose
    rubric's rows aren't the sheet's, and scores entered for a problem the
    copy doesn't have.
    """
    from ..assignments._dealt import read_dealt

    if not is_assignment(split_front_matter(Path(rubric).read_text(encoding="utf-8"))[0]):
        return {}
    dealt = read_dealt(rubric)
    if dealt is None:
        return {}
    ids = {r.id: r for r in rows}
    built, own = {}, {}
    for student in sheet.students:
        if student not in dealt.hands:
            errors.append(f"{student} isn't a copy in {dealt.map.name}, which says which versions and problems each "
                          "copy has: name the columns by copy number")
            continue
        hand = dealt.hand(student)
        if hand.choices not in built:
            text = combine_rubrics(rubric, copy=student)
            own_rows = score_rows(text)
            names = {c.number: dealt.row(c) for c in hand.choices}
            for r in own_rows:
                n = names[r.problem]
                r.id = re.sub(r"^P\d+", f"P{n}", r.id)
                r.children = [re.sub(r"^P\d+", f"P{n}", c) for c in r.children]
                r.problem = n
            built[hand.choices] = (text, own_rows)
        text, own_rows = built[hand.choices]
        differ = [r.id for r in own_rows if r.id not in ids or r.points != ids[r.id].points]
        have = {r.problem for r in own_rows}
        differ += [r.id for r in rows if r.problem in have and r.id not in {o.id for o in own_rows}]
        if differ:
            errors.append(f"{student}: its version's rubric doesn't have the sheet's rows ({_listed(differ[:6])}): "
                          "build the assignment again, then make the score sheet from it")
            continue
        others = [i for i, v in sheet.entries[student].items() if v and ids[i].problem not in have]
        if others:
            errors.append(f"{student}: scores are entered for {_listed(others[:6])}, but that copy has "
                          + ", ".join(f"P{names} ({c.label})" for names, c in
                                      zip(dict.fromkeys(r.problem for r in own_rows), hand.choices)))
        own[student] = (text, own_rows)
    return own


def _output_path(pattern, student):
    return Path(str(pattern).replace("{student}", student))


def fill_rubrics(rubric: str | Path, scores: str | Path, output: str | Path, codes: str | Path | None = None,
                 pdf: bool = False, totals: str | Path | None = None, overwrite: bool = False) -> FillResult:
    """Write each student's rubric, scored from a score sheet

    For each student column in `scores` (see :func:`write_score_sheet`), a
    problem with nothing entered isn't graded yet, and is left blank. In a
    problem with anything entered, every item needs a score, from one of:

    - a number entered for it;
    - a number entered for a part or problem above it, with nothing else
      entered under that: it stands for all of them, and they get ``-``
      (which may also be entered for them);
    - the problem's mistake codes (see :func:`read_codes`): an item left
      blank that a code entered takes points off gets full credit less what
      the codes take off. A number entered for it or above it is its score,
      whatever the codes say.

    A number entered along with numbers under it must be their sum. Each
    code's comment is listed under the item it applies to.

    The sheet is the record of the grades: fix a score there and run this
    again, rather than editing the rubrics it writes.

    When the rubric is an assignment whose numbered copies have different
    versions or problems, each copy's rubric has its own
    problems, with its versions' values, as its page map says.

    Once the scores are entered in ``Scores.xlsx`` and it's saved::

        from kilojoule.rubric import fill_rubrics
        result = fill_rubrics("HW 3.2 Cooling a plate-Rubric.md", "Scores.xlsx",
                              "Rubrics_Graded/{student}-Rubric.md", totals="Totals.csv")
        print(result.report())    # each student's total, such as "Roe, Rick  8.5 / 10"

    :param rubric: the rubric the sheet was made from
    :param scores: the score sheet ``.xlsx`` (as last saved)
    :param output: where to write each rubric, with ``{student}`` in it, such as ``"Rubrics_Graded/{student}-Rubric.md"``
    :param codes: the mistake-codes ``.csv`` (default: no codes)
    :param pdf: also render each rubric to PDF
    :param totals: also write a ``.csv`` of each student's problem scores and
        total, for a gradebook; a student's total is left blank until every
        problem is graded
    :param overwrite: replace rubrics that this function didn't write
        (default: refuse)
    :returns: a :class:`FillResult`
    :raises ValueError: if the sheet doesn't match the rubric, or a graded
        problem has an item with no score, scores that don't add up, or an
        entry or code that can't be used; nothing is written, and the message
        lists every one
    :raises FileExistsError: if a rubric to be written exists and wasn't
        written by this function
    """
    if "{student}" not in str(output):
        raise ValueError("output needs {student} in it, so each student gets their own rubric")
    text = rubric_text(rubric)
    rows = score_rows(text)
    scores = Path(scores)
    sheet = read_score_sheet(scores, rows)
    code_book = read_codes(codes, rows) if codes else {}
    codes_name = Path(codes).name if codes else None

    paths = {s: _output_path(output, s) for s in sheet.students}
    if not overwrite:
        for path in paths.values():
            if path.exists():
                written_by = front_matter_value(
                    split_front_matter(path.read_text(encoding="utf-8", errors="replace"))[0], "generated-by")
                if written_by != FILLED_BY:
                    raise FileExistsError(
                        f"{path.name} exists and wasn't written by fill_rubrics, so it may hold scores "
                        "typed in by hand. Move it, or pass overwrite=True (--overwrite) to replace it."
                    )

    # grade everyone before writing anything, so every entry to fix is listed at once
    warnings, errors, grades = [], [], {}
    own = _copies_rubrics(rubric, rows, sheet, errors)
    for student in sheet.students:
        grades[student] = _grade(student, own[student][1] if student in own else rows, sheet.entries[student], code_book, codes_name, warnings, errors)
    if errors:
        listed = errors[:_MAX_ERRORS]
        more = f"\n  - and {len(errors) - len(listed)} more" if len(errors) > len(listed) else ""
        raise ValueError(
            f"{scores.name} has entries to fix before rubrics can be filled in (none were written):\n  - "
            + "\n  - ".join(listed) + more
        )

    results = []
    worth: Dict[int, set] = {}  # by number: more than one, if the problems it's drawn from differ
    for r in rows:
        if r.id == f"P{r.problem}":
            worth.setdefault(_number(r.problem), set()).add(r.points)
    possible = {n: next(iter(points)) if len(points) == 1 else None for n, points in worth.items()}
    for student in sheet.students:
        student_text, student_rows = own.get(student, (text, rows))
        shown, problem_scores, applied = grades[student]
        path = paths[student]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_filled_text(student_text, student_rows, shown, applied, student), encoding="utf-8", newline="\n")
        problems = {_number(r.problem): (problem_scores[r.problem], r.points) for r in student_rows
                    if r.id == f"P{r.problem}"}
        result = StudentScores(student, path, None, problems)
        if pdf:
            result.pdf, result.render_warnings = render_rubric(path)
        results.append(result)

    totals_path = None
    if totals is not None:
        totals_path = Path(totals)
        totals_path.parent.mkdir(parents=True, exist_ok=True)
        with open(totals_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["student", *[f"P{n}" for n in possible], "total"])
            # blank where the copies' differ (drawn problems with different points)
            writer.writerow(["possible", *["" if p is None else fmt_points(p) for p in possible.values()],
                             "" if None in possible.values() else fmt_points(sum(possible.values()))])
            for s in results:
                cells = ["" if a is None else fmt_points(a) for a, _ in s.problems.values()]
                writer.writerow([s.student, *cells, "" if s.total is None else fmt_points(s.total)])
    return FillResult(scores, results, totals_path, warnings)
