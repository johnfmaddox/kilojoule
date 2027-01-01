"""An assignment built from its problems

The assignment file is Markdown whose front matter lists the problems'
notebooks, and appendix PDFs; the text below it is the cover page's::

    ---
    title: ME321 - Fall 2026 - Exam 1
    date: October 1, 2026
    author: student_name
    problems:
      - ME321-26Fa-Exam1-P1/ME321-26Fa-Exam1-P1.ipynb
      - ME321-26Fa-Exam1-P2/ME321-26Fa-Exam1-P2.ipynb
    appendix:
      - ../ME321-Exam1-Resources.pdf
    extra: 2
    copies: 40
    ---

    Instructions for the cover page.

:func:`build_assignment` writes, for each notebook, its student version
(a ``student`` folder beside it, ``Student/`` for a source in a problem
folder's layout) and its rubric (``<notebook>-Rubric.md`` beside it, or
in ``Instructor/Rubric/``), and beside the assignment file the worksheet of the whole
assignment (a cover page, each problem's statement and work pages, the
appendix), its page map and the assignment's rubric. The same file is
what :func:`kilojoule.rubric.render_rubric` reads.

Every page has its QR code, and ``extra: N`` adds N
extra-work sheets after the last problem, before the appendix;
``codes: false`` leaves the codes out. ``copies: N`` also writes
``<name>-Copies.pdf``, N numbered copies of the worksheet to print
(:mod:`kilojoule.assignments._copies`).

A problem can be listed by its ID in a problem bank, ``draw:`` takes
some of a list or of a search, and ``versions: 4`` deals versions of the
problems to the numbered copies (:mod:`kilojoule.assignments._dealt`). The
copies then differ: each has its own body and, in the page map, what it was
dealt; there's a rubric for each problem and version, and ``<name>-Key.pdf``
has the values and answers of each. ``versions: unique`` gives every copy a
different exam, and a folder to hand out, with its pages and its notebooks
(:mod:`kilojoule.assignments._handouts`).

Each problem gets its answers: the instructor's
``<notebook>-Answers.toml`` beside its rubric (``Instructor/`` in the
layout), with every scored rubric item's values in plain text, and the
students' ``.solution_hashes`` in the student folder, with the ``find``
answers' hashes. ``checks: none`` leaves the students' file out, as for
an exam; it's the default for numbered copies and for a problem whose
``problem.toml`` says only ``kind = ["exam"]``, and
``checks: find`` otherwise.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..rubric._frontmatter import front_matter_value, split_front_matter
from ._copies import copies_latex, copy_numbers
from ._dealt import UNIQUE, Choice, Deal, Hand, assignment_name, choice_record, plan_deal, relative
from ._handouts import HANDOUTS_SUFFIX, write_handouts
from ._layout import default_checks
from ._record import assignment_record, sha256
from ._student import NO_HASHES, EditedByHandError, NbgraderMetadataError, StudentExport, export_student
from ._worksheet import (
    _inline_latex,
    _pandoc_latex,
    _profile,
    compile_worksheet,
    extra_info,
    extra_labels,
    extra_latex,
    latex_head,
    page_info,
    page_map,
    predicted_labels,
    problem_latex,
    with_codes,
    worksheet_content,
)

#: ``generated_by`` in the assignment's page map
GENERATED_BY = "kilojoule.build_assignment"


@dataclass
class Problem:
    """A problem of an assignment

    :ivar number: its number, from 1
    :ivar entry: its line in ``problems:``, as written
    :ivar notebook: its notebook (its version's), or ``None`` for one
        listed by a hand-written rubric
    :ivar rubric: its rubric file
    :ivar title: its title
    :ivar points: its points, from its rubric (``None`` if it has none)
    :ivar student: its student version, if one was written
    :ivar choice: what the copies that have it were dealt: its ID and
        version (a :class:`~kilojoule.assignments._dealt.Choice`)
    :ivar values: a version's varied givens, name -> ``(value, units)``
    """

    number: int
    entry: str
    notebook: Optional[Path]
    rubric: Path
    title: str = ""
    points: Optional[float] = None
    student: Optional[StudentExport] = None
    choice: Optional[Choice] = None
    values: Dict[str, Tuple[str, str]] = field(default_factory=dict)


@dataclass
class AssignmentBuild:
    """The result of :func:`build_assignment`

    :ivar manifest: the assignment file
    :ivar problems: a :class:`Problem` for each problem of the worksheet
    :ivar choices: with ``versions:`` or ``draw:``, a :class:`Problem` for
        each problem and version the copies were dealt (else `problems`)
    :ivar deal: what each copy gets, a
        :class:`~kilojoule.assignments._dealt.Deal`
    :ivar answer_key: ``<name>-Key.pdf``, each version's values and
        answers, when copies differ
    :ivar tex: the worksheet's LaTeX file
    :ivar pdf: the worksheet, or ``None`` if it wasn't compiled
    :ivar map: its page map, ``<name>-Worksheet.json``
    :ivar pages: the page map's entries
    :ivar rubric: the assignment's rubric PDF, or ``None``
    :ivar warnings: problems to look at
    :ivar files: figures written beside the worksheet
    :ivar key: the worksheet's key, in its pages' QR codes (``None``
        without codes)
    :ivar copies: the numbered copies' numbers, in printing order
    :ivar copies_pdf: the numbered copies, ``<name>-Copies.pdf`` (beside
        the roster, with one), or ``None``
    :ivar copies_list: with a roster, the list of copy numbers and names
    :ivar handouts: the folder with a folder for each copy: its pages and
        its notebooks (beside the roster, with one), or ``None``
    """

    manifest: Path
    problems: List[Problem]
    tex: Path
    pdf: Optional[Path]
    map: Path
    pages: List[dict]
    rubric: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)
    files: List[Path] = field(default_factory=list)
    key: Optional[str] = None
    copies: List[str] = field(default_factory=list)
    copies_pdf: Optional[Path] = None
    copies_list: Optional[Path] = None
    choices: List[Problem] = field(default_factory=list)
    deal: Optional[Deal] = None
    answer_key: Optional[Path] = None
    handouts: Optional[Path] = None

    def report(self) -> str:
        out = [f"{self.manifest.name}: {len(self.problems)} problem" + ("" if len(self.problems) == 1 else "s")]
        for p in self.choices or self.problems:
            if self.deal is not None and self.deal.unique and p.choice.varied:
                same = [c for c in self.deal.choices if (c.number, c.entry) == (p.number, p.entry)]
                if p.choice != same[0]:
                    continue
                if len(same) > 1:  # a line for the problem, not one for each student
                    points = "" if p.points is None else f" ({_fmt(p.points)} points)"
                    names = f"P{p.number}, {p.choice.id}" if p.choice.id else f"P{p.number}"
                    out.append(f"  {names}: {p.title}{points}: {len(same)} versions, {same[0].version} to "
                               f"{same[-1].version}, in Versions/")
                    continue
            student = f", student version {p.student.path.parent.name}/{p.student.path.name}" if p.student else ""
            points = "" if p.points is None else f" ({_fmt(p.points)} points)"
            name = f"P{p.number}" if self.deal is None else self.deal.name(p.choice)
            values = ", ".join(f"{n} = {v} {u}".rstrip() for n, (v, u) in p.values.items())
            out.append(f"  {name}: {p.title}{points}: rubric {p.rubric.name}{student}"
                       + (f"; {values}" if values and self.deal is not None and self.deal.dealt else ""))
        out.append(f"wrote {self.tex.name}" + (f" and {self.pdf.name}" if self.pdf else "")
                   + f", {self.map.name}" + (f", {self.rubric.name}" if self.rubric else "")
                   + (f"; QR codes with key {self.key}" if self.key else ""))
        if self.copies:
            where = f": {self.copies_pdf}" if self.copies_pdf else " (not compiled)"
            out.append(f"{len(self.copies)} numbered copies{where}"
                       + (f"; numbers and names in {self.copies_list}" if self.copies_list else ""))
            if self.deal is not None and self.deal.dealt:
                out.append("  " + self._dealt())
        if self.answer_key:
            out.append(f"values and answers by version: {self.answer_key.name}")
        if self.handouts:
            out.append(f"a folder to hand out for each copy: {self.handouts}")
        for page in self.pages:
            out.append(f"  page {page['page']:2d}  {page['label']}")
        for w in self.warnings:
            out.append(f"  warning: {w}")
        return "\n".join(out)

    def _dealt(self) -> str:
        """How many copies got each version, and each problem drawn"""
        from collections import Counter

        said = []
        if self.deal.unique:
            said.append("every copy's exam is different")
        elif len(self.deal.letters) > 1:
            counts = Counter(hand.version for hand in self.deal.hands)
            said.append("versions dealt: " + ", ".join(f"{v} to {counts[v]}" for v in self.deal.letters if counts[v]))
        for slot in self.deal.slots:
            if len(slot.options) > 1:
                counts = Counter(hand.choices[slot.number - 1].entry for hand in self.deal.hands)
                said.append(f"P{slot.number} drawn: " + ", ".join(
                    f"{o.id or o.name} on {counts[o.entry]}" for o in slot.options))
        return "; ".join(said)

    def __str__(self) -> str:
        return self.report()


def _fmt(points) -> str:
    from ..rubric._notebook import fmt_points

    return fmt_points(points)


def _list(value) -> list:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _cover_table(problems: List[Problem]) -> str:
    """The cover page's list of problems and their points"""
    rows = [f"Problem {p.number} & {_inline_latex(p.title)} & {'' if p.points is None else _fmt(p.points)}\\\\"
            for p in problems]
    total = [p.points for p in problems]
    lines = ["\\begin{center}", "\\begin{tabular}{@{}l l r@{}}", "\\toprule", " & & Points\\\\", "\\midrule",
             *rows]
    if len(problems) > 1 and all(t is not None for t in total):
        lines += ["\\midrule", f" & Total & {_fmt(sum(total))}\\\\"]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{center}"]
    return "\n".join(lines)


def _count(front, name: str, what: str) -> int:
    """The file's `name` (``extra:``, ``copies:``), a count of `what`"""
    value = front_matter_value(front, name)
    if value in (None, ""):
        return 0
    try:
        count = int(str(value).strip())
    except ValueError:
        raise ValueError(f"{name}: {value!r} isn't a number of {what}") from None
    if count < 0:
        raise ValueError(f"{name}: {count} can't be negative")
    return count


def _extra(front) -> int:
    """The file's ``extra:``, the number of extra-work sheets"""
    return _count(front, "extra", "extra-work sheets")


def read_roster(path: str | Path) -> List[str]:
    """The names in a roster: a text file, one name a line, or a CSV
    file, its ``name`` or ``student`` column (any case), else its first

    Blank lines, and Canvas's "Points Possible" row, are skipped.
    """
    import csv

    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".csv":
        return [line.strip() for line in text.splitlines() if line.strip()]
    rows = list(csv.reader(text.splitlines()))
    if not rows:
        return []
    header = [h.strip().lower() for h in rows[0]]
    column = next((header.index(h) for h in ("name", "student") if h in header), None)
    if column is None:
        column = 0  # no header: every row is a name
    else:
        rows = rows[1:]
    names = [r[column].strip() for r in rows if len(r) > column and r[column].strip()]
    return [n for n in names if n.lower() != "points possible"]


def _write_copies(latex, numbers, names, folder, base, roster, pdf, engine, pages, warnings, bodies=None) -> tuple:
    """Write the numbered copies' LaTeX beside the worksheet's, compile
    it there (its figures' and appendix's paths are relative to it), and
    with a roster move the PDF beside the roster and write the list of
    numbers and names there (the names stay out of the course's files)

    :param bodies: each copy's own body, when they differ
    :returns: ``(pdf, list, labels, positions)``: the copies' pages'
        labels, one after another, and each copy's positions
    """
    import csv
    import shutil

    tex = folder / f"{base}-Copies.tex"
    tex.write_text(copies_latex(latex, numbers, names, bodies), encoding="utf-8", newline="\n")
    out_pdf = listing = None
    labels, positions = [], []
    if pdf:
        # one pass if that's enough: each page's label is set on the page, so only the PDF's own page labels
        # need a second, and a copy to print doesn't. engrpaper's grid does (compile_worksheet sees to it)
        out_pdf, labels, positions = compile_worksheet(tex, engine, passes=1, positions=True, copies=True)
        if bodies is None and labels and len(labels) != len(numbers) * len(pages):
            warnings.append(f"the copies have {len(labels)} pages, not {len(numbers)} x {len(pages)}: "
                            "a copy's pages may differ from the worksheet's")
    if roster is not None:
        where = Path(roster).resolve().parent
        listing = where / f"{base}-Copies.csv"
        with open(listing, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["copy", "name"])
            writer.writerows(zip(numbers, names))
        if out_pdf is not None:
            out_pdf = Path(shutil.move(str(out_pdf), str(where / out_pdf.name)))
        tex.unlink()  # it has the names
    return out_pdf, listing, labels, positions


def _codes(front) -> bool:
    """The file's ``codes:`` (default yes)"""
    return _yes(front, "codes", True)


def _yes(front, name: str, default: bool) -> bool:
    """The file's `name`, true or false"""
    value = front_matter_value(front, name)
    if value in (None, ""):
        return default
    text = str(value).strip().lower()
    if text in ("true", "yes", "on"):
        return True
    if text in ("false", "no", "off"):
        return False
    raise ValueError(f"{name}: {value!r} should be true or false")


def _appendix_pages(path: Path) -> Optional[int]:
    """How many pages a PDF has, if pypdf is installed"""
    try:
        import pypdf
    except ImportError:
        return None
    try:
        return len(pypdf.PdfReader(path).pages)
    except Exception:
        return None


def build_assignment(manifest: str | Path, pdf: bool = True, overwrite: bool = False, run: bool = False,
                     profile: str | None = None, style: dict | None = None, preamble: str | None = None,
                     engine: str | None = None, codes: bool | None = None, extra: int | None = None,
                     copies: int | None = None, roster: str | Path | None = None, checks: str | None = None,
                     versions: Any = None, handouts: Any = None) -> AssignmentBuild:
    """Build an assignment from its file: the student versions, the
    rubrics, the worksheet with its page map, and the assignment's rubric

    Reads the notebooks as saved on disk, so run and save them first: the
    rubrics and the answer lines' units come from their outputs. A
    version that isn't made yet, or whose source changed since, is made
    first (:func:`kilojoule.problems.make_version`), which runs it.

    For a homework set whose file lists two problems::

        from kilojoule.assignments import build_assignment
        built = build_assignment("HW 3.md")
        print(built.report())    # each problem with its points, the files written and the worksheet's pages
        built.pdf.name           # 'HW 3-Worksheet.pdf', the worksheet to print
        built.rubric.name        # 'HW 3-Rubric.pdf'

    :param manifest: the assignment file (Markdown; see the module's
        docstring)
    :param pdf: compile the worksheet and render the rubric (needs a LaTeX
        engine and pandoc)
    :param overwrite: replace student versions edited by hand, and rubrics
        kiloJoule didn't write or with scores typed in (default: keep them,
        with a warning)
    :param run: run each student version from the top and report its errors
    :param profile: the profile whose ``worksheet`` table gives the style and
        preamble (default: the file's ``profile:``, else the one the first
        notebook's ``setup()`` names)
    :param style: a LaTeX package loaded before kiloJoule's layout (default:
        the profile's)
    :param preamble: LaTeX added to the preamble (default: the profile's)
    :param engine: the LaTeX engine (default: the first found of xelatex,
        lualatex and pdflatex)
    :param codes: print each page's QR code (default: the file's ``codes:``,
        else yes)
    :param extra: how many extra-work sheets to add (default: the file's
        ``extra:``, else none)
    :param copies: how many numbered copies to write, ``<name>-Copies.pdf``
        (default: the file's ``copies:``, else none). A rebuild with the same
        worksheet keeps the numbers already given out.
    :param roster: a list of names (one a line, or a CSV file): a copy for
        each, with the name on its cover. The copies' PDF and the list of
        numbers and names (``<name>-Copies.csv``) are written beside the
        roster, not with the course's files. Built again with names added,
        each student keeps their copy.
    :param checks: ``find`` gives students the hashes of the answers they're
        asked for and a locked cell checking each part's answers, ``none``
        neither (default: the file's ``checks:``, else ``none`` for numbered
        copies and for each problem that's only for exams, and ``find``
        otherwise)
    :param versions: how many versions to deal to the copies, a list of their
        letters, or ``"unique"`` for a different exam on every copy (default:
        the file's ``versions:``, else version A for all)
    :param handouts: write a folder for each copy, ``<name>-Handouts/``: its
        pages and its notebooks (default: the file's ``handouts:``, else only
        with ``versions: unique``)
    :returns: an :class:`AssignmentBuild`
    """
    from ..rubric import write_rubric
    from ..rubric._answers import CHECKS
    from ..rubric._render import combine_rubrics, render_rubric

    manifest = Path(manifest).resolve()
    folder = manifest.parent
    front, body = split_front_matter(manifest.read_text(encoding="utf-8"))
    base = assignment_name(manifest)
    stem = f"{base}-Worksheet"
    warnings: List[str] = []

    extra = _extra(front) if extra is None else int(extra)
    codes = _codes(front) if codes is None else bool(codes)
    names = read_roster(roster) if roster is not None else None
    if names is not None and not names:
        raise ValueError(f"the roster {roster} has no names")
    if names:
        names, warned = _keep_places(names, Path(roster).resolve().parent / f"{base}-Copies.csv",
                                     folder / f"{stem}.json")
        warnings += warned
    copies = len(names) if names else (_count(front, "copies", "copies") if copies is None else int(copies))
    if copies and not codes:
        raise ValueError("numbered copies need the pages' QR codes: leave codes on")
    if checks is None:
        checks = str(front_matter_value(front, "checks") or ("none" if copies else "")).strip().lower() or None
    if checks is not None and checks not in CHECKS:
        raise ValueError(f"checks: {checks!r} isn't one of {', '.join(CHECKS)}")

    # what each copy gets, and the versions of the problems in it
    deal = plan_deal(manifest, copies, versions, front)
    if deal.unique and not copies:
        raise ValueError(f"versions: {UNIQUE} gives each numbered copy a different exam: give copies: too, or a roster")
    if len(deal.letters) > 1 and not copies:
        raise ValueError(f"versions: deals {len(deal.letters)} versions to numbered copies: give copies: too (or "
                         "version: on a problem, for one version for everybody)")
    asked = versions if versions is not None else front_matter_value(front, "versions")
    if asked not in (None, "", [], "1", 1) and not any(c.varied for s in deal.slots for c in s.options):
        warnings.append("versions: but none of the problems has varied givens, so every copy has the same values")
    made = _make_versions(deal)
    while deal.unique:  # a version whose first draw was rejected has other values than it was dealt for
        again = plan_deal(manifest, copies, versions, front)
        if again.letters == deal.letters:
            break
        deal = again
        made += _make_versions(deal)
    warnings += made
    handouts = _yes(front, "handouts", deal.unique) if handouts is None else bool(handouts)
    if handouts and not copies:
        raise ValueError("handouts: are a folder for each numbered copy: give copies: too, or a roster")
    read = {path: sha256(path) for path in [manifest, *(c.notebook for c in deal.choices if c.notebook is not None)]}

    # each problem's rubric (the cover's points come from them)
    problems: List[Problem] = []
    for choice in deal.choices:
        name = deal.name(choice)
        problem = Problem(choice.number, choice.entry, choice.notebook, choice.rubric, choice=choice)
        problems.append(problem)
        if problem.notebook is None:
            warnings.append(f"{name} is listed by its rubric, {choice.entry}: it has no student version or pages in "
                            "the worksheet")
            continue
        try:
            problem.rubric.parent.mkdir(parents=True, exist_ok=True)
            built = write_rubric(problem.notebook, output=problem.rubric, overwrite=overwrite,
                                 title=choice.title or None)
            warnings += [f"{name}: rubric: {w}" for w in built.build.warnings]
        except FileExistsError as e:
            warnings.append(f"{name}: rubric kept as it is: {e}")
    of = {p.choice: p for p in problems}

    # points and titles, from the rubrics
    combine_rubrics(manifest, deal=deal)  # says so if one can't be read
    for problem in problems:
        rubric_front, problem.points = _title_and_points(problem.rubric)
        title = front_matter_value(rubric_front, "title")
        problem.title = (title[0] if isinstance(title, list) and title else title) or problem.rubric.stem
    warnings += _values(deal, of)
    first = [of[c] for c in deal.hands[0].choices]  # the worksheet's: the first copy's

    # the worksheet
    notebooks = [p for p in problems if p.notebook is not None]
    named = front_matter_value(front, "profile") if profile is None else profile
    if named:
        settings = _profile({}, folder, named)
    elif notebooks:
        lead = notebooks[0].notebook
        settings = _profile(json.loads(lead.read_bytes().decode("utf-8")), lead.parent)
    else:
        settings = {}
    style = settings.get("style") if style is None else style
    preamble = settings.get("preamble", "") if preamble is None else preamble
    title = str(front_matter_value(front, "title") or base)
    date = str(front_matter_value(front, "date") or "")

    files: List[Path] = []
    pages_of: Dict[Choice, _Pages] = {}  # each problem's pages
    for problem in notebooks:
        nb = json.loads(problem.notebook.read_bytes().decode("utf-8"))
        ptitle, given, find, parts, problem_warnings, written = worksheet_content(
            nb, folder, stem, problem.notebook.name, problem.notebook.parent)
        problem.title = problem.choice.title or ptitle or problem.title
        warnings += [f"{deal.name(problem.choice)}: {w}" for w in problem_warnings]
        files += [f for f in written if f not in files]
        prefix = f"P{problem.number} "
        lines = ["", f"\\kjproblem{{{problem.number}}}{{{_inline_latex(problem.title)}}}"]
        lines += problem_latex(problem.title, given, find, parts, prefix)
        pages_of[problem.choice] = _Pages(lines, page_info(parts, prefix, problem.number),
                                          predicted_labels(parts, prefix))

    # what follows the problems: extra-work sheets and the appendix
    last = _Pages([""] + extra_latex(extra), extra_info(extra), extra_labels(extra))
    appendix = _list(front_matter_value(front, "appendix"))
    for k, entry in enumerate(appendix, start=1):
        path = (folder / entry).resolve()
        label = "Appendix" if len(appendix) == 1 else f"Appendix {k}"
        if not path.exists():
            warnings.append(f"the appendix {entry} doesn't exist, so it isn't in the worksheet")
            continue
        read[path] = sha256(path)
        last.lines += ["", f"\\kjappendix{{{label}}}{{{Path(os.path.relpath(path, folder)).as_posix()}}}"]
        last.info[label] = {"kind": "appendix", "problem": None, "question": None, "part": None}
        last.labels += [label] * (_appendix_pages(path) or 1)

    instructions = _pandoc_latex(body)

    def pages_for(hand: Hand) -> _Pages:
        """A copy's cover, problems and what follows them"""
        table = _cover_table([of[c] for c in hand.choices])
        version = [f"\\kjversion{{{hand.version}}}"] if hand.version else []
        whole = _Pages(version + [f"\\kjcover{{{_inline_latex(title)}}}{{{_inline_latex(date)}}}{{%\n"
                                  f"{instructions}\n}}{{%\n{table}\n}}"],
                       {"Cover": {"kind": "cover", "problem": None, "question": None, "part": None}}, ["Cover"])
        for part in [pages_of[c] for c in hand.choices if c in pages_of] + [last]:
            whole.lines += part.lines
            whole.info.update(part.info)
            whole.labels += part.labels
        return whole

    whole = pages_for(deal.hands[0])
    tex = folder / f"{stem}.tex"
    also = "\n".join([deal.rules()] + [line for c in deal.choices if c in pages_of
                                       for line in pages_of[c].lines]) if deal.dealt else ""
    map_path = folder / f"{stem}.json"
    head = latex_head(style, preamble, GENERATED_BY)
    digests = _digests(deal, pages_for, head)
    latex, key, code_warnings = with_codes(
        "\n".join(head + whole.lines + ["", "\\end{document}", ""]), codes, also=also,
        key=_key_of_the_same(map_path, digests))
    warnings += code_warnings
    tex.write_text(latex, encoding="utf-8", newline="\n")

    worksheet_pdf, labels, positions = compile_worksheet(tex, engine, positions=True) if pdf else (None, [], {})
    pages, page_warnings = page_map(labels or whole.labels, whole.info, key, positions)
    warnings += page_warnings
    numbers: List[str] = []
    copies_pdf = copies_list = None
    copy_labels: List[str] = []
    previous: dict = {}
    copy_pages: Dict[Hand, List[dict]] = {deal.hands[0]: pages}
    if copies and key is None:
        warnings.append("no numbered copies: they need the pages' QR codes")
    elif key is not None:
        previous = _previous_copies(map_path, key)
        if copies:
            numbers = copy_numbers(copies, keep=previous.get("copies") or [])
            bodies = ["\n".join(pages_for(hand).lines) for hand in deal.hands] if deal.dealt else None
            copies_pdf, copies_list, copy_labels, positions = _write_copies(
                latex, numbers, names, folder, base, roster, pdf, engine, pages, warnings, bodies)
            if deal.dealt:
                copy_pages, page_warnings = _copy_pages(deal, pages_for, copy_labels, positions, key)
                warnings += [w for w in page_warnings if w not in warnings]
        else:
            numbers = list(previous.get("copies") or [])  # keep the numbers of copies printed before
    records = _records(first, problems, deal, folder)
    dealt = _dealt_records(deal, numbers, pages, copy_pages, digests) if copies and numbers and deal.dealt else \
        {k: previous[k] for k in ("dealt", "page_lists") if k in previous and not copies}
    if deal.unique:
        dealt["unique"] = True
    if handouts and numbers and names is None:  # with names, they're the roster's folder's: not the course's
        dealt["handouts"] = f"{base}{HANDOUTS_SUFFIX}"
    map_path.write_text(json.dumps({
        "generated_by": GENERATED_BY,
        "assignment": manifest.name,
        "title": title,
        "key": key,
        "problems": records,
        "pages": pages,
        **({"copies": numbers} if numbers else {}),
        **dealt,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    # what students can check: each problem's own default, if the file doesn't say
    chosen: Dict[Path, str] = {}
    if checks is None:
        for problem in notebooks:
            try:
                chosen[problem.notebook] = default_checks(problem.notebook)
            except ValueError as e:
                chosen[problem.notebook] = "none"
                warnings.append(f"{deal.name(problem.choice)}: no answer checks for students: {e}")
        if len(set(chosen.values())) > 1:
            without = sorted({f"{deal.name(p.choice)} ({p.choice.source.stem})" for p in notebooks if chosen[p.notebook] == "none"})
            warnings.append(f"no answer checks for students in {', '.join(without)}: only for exams, though "
                            "the others have them: checks: find or checks: none in the file says it for all of them")

    # each problem's student version, carrying the page map for its hand work
    for problem in notebooks:
        choice, name = problem.choice, deal.name(problem.choice)
        with_it = next((copy_pages[h] for h in deal.hands if choice in h.choices and h in copy_pages), pages)
        carried = {"file": f"{stem}.pdf", "problem": problem.number, "key": key, "pages": with_it}
        if numbers:
            carried["numbered"] = True  # a numbered exam: the student version asks for the copy number
        if choice.varied and (deal.dealt or choice.version != "A"):
            carried["version"] = choice.version  # to check the copy's against when grading
        its_checks = checks or chosen[problem.notebook]
        try:
            problem.student = export_student(problem.notebook, output=choice.student, overwrite=overwrite,
                                             worksheet=carried, checks=its_checks)
            warnings += [f"{name}: {w}" for w in problem.student.warnings]
        except (EditedByHandError, NbgraderMetadataError, ValueError) as e:
            warnings.append(f"{name}: student version not written: {e}")
        if problem.student is not None:
            # the answers for grading, and the find answers' hashes for students
            from ..rubric._answers import write_answers

            student_folder = problem.student.path.parent
            try:
                made = write_answers(problem.notebook, answers=choice.answers, title=problem.title or "",
                                     hashes=[student_folder] if its_checks == "find" else [],
                                     remove=[student_folder] if its_checks == "none" else [])
                warnings += [f"{name}: answers: {w}" for w in made.warnings]
                if made.hashes and NO_HASHES in problem.student.warnings:
                    # the export looked for the hashes beside the solution, and they've been written from the answers
                    problem.student.warnings.remove(NO_HASHES)
                    warnings.remove(f"{name}: {NO_HASHES}")
            except (OSError, ValueError) as e:
                warnings.append(f"{name}: answers not written: {e}")
        if run and problem.student is not None:
            from ._run import run_notebook

            for error in run_notebook(problem.student.path):
                if not error.expected:
                    warnings.append(f"{name}: student version, run: {error}")

    handed_out = None
    if handouts and numbers:
        handed_out, more = write_handouts(
            folder if roster is None else Path(roster).resolve().parent, base, numbers, deal.hands,
            {p.choice: p.student for p in notebooks}, names, copies_pdf, tuple(copy_labels), checks == "find")
        warnings += more

    rubric_pdf = answer_key = None
    if deal.dealt:
        from ._key import write_key

        answer_key, key_warnings = write_key(folder / f"{base}-Key.tex", title, deal, problems,
                                             numbers if copies else [], pdf=pdf, engine=engine)
        warnings += key_warnings
    if pdf:
        try:
            rubric_pdf, render_warnings = render_rubric(manifest, output=folder / f"{base}-Rubric.pdf")
            warnings += [f"rubric: {w}" for w in render_warnings]
        except RuntimeError as e:
            warnings.append(f"the rubric wasn't rendered: {e}")
    build = AssignmentBuild(manifest, first, tex, worksheet_pdf, map_path, pages, rubric_pdf,
                            _said_once(warnings, deal), files,
                            key, numbers if copies else [], copies_pdf, copies_list, problems, deal, answer_key,
                            handed_out)
    assignment_record(build, read, [] if pdf else ["its PDFs"], chosen)
    return build


@dataclass
class _Pages:
    """Some of a worksheet's pages: their LaTeX, what their labels stand
    for (:func:`page_info`) and the labels they'd have if each part fits"""

    lines: List[str]
    info: dict
    labels: List[str]


def _said_once(warnings: List[str], deal: Deal) -> List[str]:
    """`warnings` with one that's the same for several versions of a
    problem said once: ``P1, HT-0142 A, B, D: ...``, or without the
    letters when it's for all of them"""
    versions: Dict[Tuple[int, str], List[Choice]] = {}
    for choice in deal.choices:
        versions.setdefault((choice.number, choice.entry), []).append(choice)
    prefixes = {f"{deal.name(c)}: ": (key, c) for key, found in versions.items() if len(found) > 1 for c in found}
    said: Dict[Tuple, List[Choice]] = {}
    for warning in warnings:
        prefix = next((p for p in prefixes if warning.startswith(p)), None)
        if prefix is None:
            said.setdefault((None, warning), [])
        else:
            key, choice = prefixes[prefix]
            said.setdefault((key, warning[len(prefix):]), []).append(choice)
    lines = []
    for (key, text), found in said.items():
        if key is None:
            lines.append(text)
            continue
        letters = [c.version for c in versions[key] if c in found]
        every = len(letters) == len(versions[key])
        name = f"P{key[0]}, {found[0].id or found[0].name}"
        lines.append(f"{name}{'' if every else ' ' + ', '.join(letters)}: {text}")
    return lines


def _make_versions(deal: Deal) -> List[str]:
    """Make the versions dealt that aren't made, or whose source changed

    :raises ValueError: if no draw of a version passes its checks
    """
    from ..problems._vary import make_versions, version_state
    from ._problem import find_problem

    warnings: List[str] = []
    wanted = [c for c in deal.choices
              if c.version != "A" and version_state(find_problem(c.source), c.version) != "built"]
    for choice, made in zip(wanted, make_versions([(c.source, c.version) for c in wanted])):
        if not made.ok:
            raise ValueError(f"{deal.name(choice)}: {made.describe()}: kilojoule problems check "
                             f"\"{choice.id or choice.source.parent}\" says which givens' ranges lead to them")
        warnings += [f"{deal.name(choice)}: {w}" for w in made.warnings]
    return warnings


def _values(deal: Deal, of: Dict[Choice, Problem]) -> List[str]:
    """Fill in each version's varied givens; warnings for versions of a
    problem that came out the same, and for problems of one number with
    different points"""
    from ..problems._vary import given_values

    warnings = []
    same: Dict[Tuple, List[Choice]] = {}
    for choice, problem in of.items():
        if choice.varied:
            problem.values = given_values(choice.source, choice.version)
            same.setdefault((choice.number, choice.entry, tuple(problem.values.items())), []).append(choice)
    if deal.unique:
        warnings += _shared(deal, same)
    for (number, *_), found in same.items():
        if len(found) > 1 and not deal.unique:
            warnings.append(f"P{number}: versions {' and '.join(c.version for c in found)} of "
                            f"{found[0].id or found[0].name} came out with the same values: leave one out "
                            "(versions: [A, B, D]), or vary more")
    for slot in deal.slots:
        points = {of[c].points: of[c] for c in of if c.number == slot.number}
        if len(points) > 1:
            warnings.append(f"P{slot.number}'s problems and versions have different points, so the copies' totals "
                            "differ: " + ", ".join(f"{p.choice.label} {'none' if n is None else _fmt(n)}"
                                                   for n, p in points.items()))
    return warnings


def _shared(deal: Deal, same: Dict[Tuple, List[Choice]]) -> List[str]:
    """For a unique assignment, a line for each problem that some copies
    have with the same values: the copies differ in their other problems"""
    lines = []
    for slot in deal.slots:
        for option in slot.options:
            name = f"P{slot.number}, {option.id or option.name}"
            copies = sum(hand.choices[slot.number - 1].entry == option.entry for hand in deal.hands)
            if copies < 2:
                continue
            if not option.varied or slot.version is not None:
                why = "has no varied givens" if not option.varied else f"is version {slot.version} for everybody"
                lines.append(f"{name} {why}, so it's the same on {copies} copies: they differ in their other problems")
                continue
            sets = sum(number == slot.number and entry == option.entry for number, entry, _ in same)
            if sets < copies:
                lines.append(f"{name} has only {sets} different sets of values for {copies} copies, so some share "
                             "them: those differ in their other problems. Wider ranges or smaller steps give more")
    return lines


def _digests(deal: Deal, pages_for, head: List[str]) -> List[str]:
    """For a unique assignment, a hash of each copy's pages: a later
    build that adds copies keeps the key, and so the numbers, of those
    already printed (:func:`_key_of_the_same`)"""
    if not deal.unique:
        return []
    start = "\n".join([*head, deal.rules()])
    return [hashlib.sha256("\n".join([start, *pages_for(hand).lines]).encode("utf-8")).hexdigest()[:16]
            for hand in deal.hands]


def _key_of_the_same(map_path: Path, digests: List[str]) -> Optional[str]:
    """The key of the page map an earlier build wrote, if the copies it
    has are the first of these, unchanged"""
    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
        before = [data["dealt"][number]["digest"] for number in data["copies"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    n = min(len(before), len(digests))
    return data.get("key") if n and before[:n] == digests[:n] else None


def _keep_places(names: List[str], listing: Path, map_path: Path) -> Tuple[List[str], List[str]]:
    """The roster's names in an earlier build's order, new ones last, so
    each student keeps the copy they had; a student no longer in the
    roster keeps a place too, or the others' copies would change

    A list with fewer than half its names still in the roster is another
    class's, and the roster is used as it is.

    :returns: ``(names, warnings)``
    """
    import csv

    try:
        with open(listing, newline="", encoding="utf-8") as f:
            rows = [(r["copy"], r["name"]) for r in csv.DictReader(f)]
        printed = json.loads(map_path.read_text(encoding="utf-8"))["copies"]
    except (OSError, ValueError, KeyError, TypeError):
        return names, []
    if [number for number, _ in rows] != printed[:len(rows)]:
        return names, []  # not this worksheet's
    left, gone = list(names), []
    for number, name in rows:
        if name in left:
            left.remove(name)
        else:
            gone.append(number)
    if 2 * len(gone) >= len(rows):
        return names, []
    warnings = [f"copy {', '.join(gone)}: the student isn't in the roster now; still built, so the other copies "
                f"stay as they are (delete {listing.name} to start over)"] if gone else []
    return [name for _, name in rows] + left, warnings


def _title_and_points(rubric: Path) -> tuple:
    """``(front matter, points)`` of a problem's rubric"""
    from ..rubric._scores import score_rows

    text = rubric.read_text(encoding="utf-8")
    points = next((row.points for row in score_rows(text) if row.id == f"P{row.problem}"), None)
    return split_front_matter(text)[0], points


def _copy_pages(deal: Deal, pages_for, labels: List[str], positions: List[dict], key: str) -> tuple:
    """Each different copy's page map, from the labels and positions LaTeX
    wrote for the copies one after another (or, not compiled, the labels
    they'd have)

    :returns: ``({hand: its entries}, warnings)``
    """
    starts = [i for i, label in enumerate(labels) if label == "Cover"]
    found, warnings = {}, []
    for k, hand in enumerate(deal.hands):
        if hand in found:
            continue
        whole = pages_for(hand)
        mine = whole.labels
        if len(starts) == len(deal.hands):
            mine = labels[starts[k]:(starts + [len(labels)])[k + 1]]
        placed = positions[k] if len(positions) == len(deal.hands) else {}
        found[hand], more = page_map(mine, whole.info, key, placed)
        warnings += [w for w in more if w not in warnings]
    return found, warnings


def _records(first: List[Problem], problems: List[Problem], deal: Deal, folder: Path) -> List[dict]:
    """The page map's ``problems``: the worksheet's, and with versions or
    drawn problems, every one dealt for each number"""
    records = []
    for p in first:
        record = {"number": p.number, "title": p.title, "notebook": relative(p.notebook, folder), "points": p.points}
        if deal.dealt:
            record["choices"] = [
                {**choice_record(c.choice, folder), "title": c.title, "points": c.points,
                 "values": {name: f"{value} {units}".strip() for name, (value, units) in c.values.items()}}
                for c in problems if c.number == p.number]
        records.append(record)
    return records


def _dealt_records(deal: Deal, numbers: List[str], pages: List[dict], copy_pages: Dict[Hand, List[dict]],
                   digests: List[str]) -> dict:
    """The page map's ``dealt``: each copy's version and problems, and for
    one whose pages aren't the worksheet's, which of ``page_lists`` has
    them"""
    lists: List[List[dict]] = []
    dealt = {}
    for k, (number, hand) in enumerate(zip(numbers, deal.hands)):
        entry = {"version": hand.version or None, "problems": [c.label for c in hand.choices]}
        mine = copy_pages.get(hand, pages)
        if mine != pages:
            if mine not in lists:
                lists.append(mine)
            entry["pages"] = lists.index(mine)
        if digests:
            entry["digest"] = digests[k]
        dealt[number] = entry
    return {"dealt": dealt, **({"page_lists": lists} if lists else {})}


def _previous_copies(map_path: Path, key: str) -> dict:
    """The page map an earlier build wrote, with its copies' numbers, if
    its key is `key` (the same worksheet), else ``{}``"""
    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) and data.get("key") == key else {}
