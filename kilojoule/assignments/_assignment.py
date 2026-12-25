"""An assignment built from its problems (roadmap feature 20, step 4, D91)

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

Every page has its QR code (D115-D117), and ``extra: N`` adds N
extra-work sheets after the last problem, before the appendix (D119);
``codes: false`` leaves the codes out. ``copies: N`` also writes
``<name>-Copies.pdf``, N numbered copies of the worksheet to print
(D115-D118, :mod:`kilojoule.assignments._copies`).

Each problem gets its answers (feature 23, D137, D146): the instructor's
``<notebook>-Answers.toml`` beside its rubric (``Instructor/`` in the
layout), with every scored rubric item's values in plain text, and the
students' ``.solution_hashes`` in the student folder, with the ``find``
answers' hashes. ``checks: none`` leaves the students' file out, as for
an exam; it's the default for numbered copies, and ``checks: find``
otherwise.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from ..rubric._frontmatter import front_matter_value, split_front_matter
from ..rubric._render import problem_entries, rubric_for
from ._copies import copies_latex, copy_numbers
from ._student import EditedByHandError, NbgraderMetadataError, StudentExport, export_student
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
    :ivar notebook: its notebook, or ``None`` for one listed by a
        hand-written rubric
    :ivar rubric: its rubric file
    :ivar title: its title
    :ivar points: its points, from its rubric (``None`` if it has none)
    :ivar student: its student version, if one was written
    """

    number: int
    entry: str
    notebook: Optional[Path]
    rubric: Path
    title: str = ""
    points: Optional[float] = None
    student: Optional[StudentExport] = None


@dataclass
class AssignmentBuild:
    """The result of :func:`build_assignment`

    :ivar manifest: the assignment file
    :ivar problems: a :class:`Problem` for each problem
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

    def report(self) -> str:
        out = [f"{self.manifest.name}: {len(self.problems)} problem" + ("" if len(self.problems) == 1 else "s")]
        for p in self.problems:
            student = f", student version {p.student.path.parent.name}/{p.student.path.name}" if p.student else ""
            points = "" if p.points is None else f" ({_fmt(p.points)} points)"
            out.append(f"  P{p.number}: {p.title}{points}: rubric {p.rubric.name}{student}")
        out.append(f"wrote {self.tex.name}" + (f" and {self.pdf.name}" if self.pdf else "")
                   + f", {self.map.name}" + (f", {self.rubric.name}" if self.rubric else "")
                   + (f"; QR codes with key {self.key}" if self.key else ""))
        if self.copies:
            where = f": {self.copies_pdf}" if self.copies_pdf else " (not compiled)"
            out.append(f"{len(self.copies)} numbered copies{where}"
                       + (f"; numbers and names in {self.copies_list}" if self.copies_list else ""))
        for page in self.pages:
            out.append(f"  page {page['page']:2d}  {page['label']}")
        for w in self.warnings:
            out.append(f"  warning: {w}")
        return "\n".join(out)

    def __str__(self) -> str:
        return self.report()


def _fmt(points) -> str:
    from ..rubric._notebook import fmt_points

    return fmt_points(points)


def _base(manifest: Path) -> str:
    """The assignment's name: its file's, less a ``-Rubric``"""
    stem = manifest.stem
    return stem[: -len("-Rubric")] if stem.endswith("-Rubric") else stem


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


def read_roster(path) -> List[str]:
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


def _write_copies(latex, numbers, names, folder, base, roster, pdf, engine, pages, warnings) -> tuple:
    """Write the numbered copies' LaTeX beside the worksheet's, compile
    it there (its figures' and appendix's paths are relative to it), and
    with a roster move the PDF beside the roster and write the list of
    numbers and names there (the names stay out of the course's files)

    :returns: ``(pdf, list)``
    """
    import csv
    import shutil

    tex = folder / f"{base}-Copies.tex"
    tex.write_text(copies_latex(latex, numbers, names), encoding="utf-8", newline="\n")
    out_pdf = listing = None
    if pdf:
        # one pass: each page's label is set on the page, so only the PDF's own page labels need a second,
        # and a copy to print doesn't (engrpaper's grid makes a pass take about 4 s a copy)
        out_pdf, labels = compile_worksheet(tex, engine, passes=1)
        if labels and len(labels) != len(numbers) * len(pages):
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
    return out_pdf, listing


def _codes(front) -> bool:
    """The file's ``codes:`` (default yes)"""
    value = front_matter_value(front, "codes")
    if value in (None, ""):
        return True
    text = str(value).strip().lower()
    if text in ("true", "yes", "on"):
        return True
    if text in ("false", "no", "off"):
        return False
    raise ValueError(f"codes: {value!r} should be true or false")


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


def build_assignment(manifest, pdf=True, overwrite=False, run=False, profile=None, style=None, preamble=None,
                     engine=None, codes=None, extra=None, copies=None, roster=None, checks=None) -> AssignmentBuild:
    """Build an assignment from its file: the student versions, the
    rubrics, the worksheet with its page map, and the assignment's rubric

    Reads the notebooks as saved on disk, so run and save them first: the
    rubrics and the answer lines' units come from their outputs.

    :param manifest: the assignment file (Markdown; see the module's
        docstring)
    :param pdf: compile the worksheet and render the rubric (needs a LaTeX
        engine and pandoc)
    :param overwrite: replace student versions edited by hand, and rubrics
        kiloJoule didn't write or with scores typed in (default: keep
        them, with a warning)
    :param run: run each student version from the top and report its
        errors
    :param profile: the profile whose ``worksheet`` table gives the style
        and preamble (default: the file's ``profile:``, else the one the
        first notebook's ``setup()`` names)
    :param style: a LaTeX package loaded before kiloJoule's layout
        (default: the profile's)
    :param preamble: LaTeX added to the preamble (default: the profile's)
    :param engine: the LaTeX engine (default: the first found of xelatex,
        lualatex and pdflatex)
    :param codes: print each page's QR code (default: the file's
        ``codes:``, else yes)
    :param extra: how many extra-work sheets to add (default: the file's
        ``extra:``, else none)
    :param copies: how many numbered copies to write, ``<name>-Copies.pdf``
        (default: the file's ``copies:``, else none). A rebuild with
        the same worksheet keeps the numbers already given out.
    :param roster: a list of names (one a line, or a CSV file): a copy
        for each, with the name on its cover. The copies' PDF and the
        list of numbers and names (``<name>-Copies.csv``) are written
        beside the roster, not with the course's files.
    :param checks: ``find`` gives students the hashes of the answers
        they're asked for and a locked cell checking each part's answers
        (D86), ``none`` neither (default: the file's
        ``checks:``, else ``none`` for numbered copies and ``find``
        otherwise)
    :returns: an :class:`AssignmentBuild`
    """
    from ..rubric import write_rubric
    from ..rubric._render import combine_rubrics, render_rubric
    from ..rubric._scores import score_rows

    manifest = Path(manifest).resolve()
    folder = manifest.parent
    front, body = split_front_matter(manifest.read_text(encoding="utf-8"))
    entries = problem_entries(manifest, front)
    base = _base(manifest)
    stem = f"{base}-Worksheet"
    warnings: List[str] = []

    # each problem's rubric (the cover's points come from them)
    problems: List[Problem] = []
    for n, entry in enumerate(entries, start=1):
        path = (folder / entry).resolve()
        notebook = path if path.suffix.lower() == ".ipynb" else None
        problem = Problem(n, entry, notebook, (folder / rubric_for(entry)).resolve())
        problems.append(problem)
        if notebook is None:
            warnings.append(f"P{n} is listed by its rubric, {entry}: it has no student version or pages in "
                            "the worksheet")
            continue
        if not notebook.exists():
            raise FileNotFoundError(f"{manifest.name} lists {entry}, which doesn't exist ({notebook})")
        try:
            built = write_rubric(notebook, output=problem.rubric, overwrite=overwrite)
            warnings += [f"P{n}: rubric: {w}" for w in built.build.warnings]
        except FileExistsError as e:
            warnings.append(f"P{n}: rubric kept as it is: {e}")

    # points and titles, from the rubrics
    rubric_text = combine_rubrics(manifest)
    points = {row.problem: row.points for row in score_rows(rubric_text) if row.id == f"P{row.problem}"}
    for problem in problems:
        problem.points = points.get(problem.number)
        rubric_front = split_front_matter(problem.rubric.read_text(encoding="utf-8"))[0]
        title = front_matter_value(rubric_front, "title")
        problem.title = (title[0] if isinstance(title, list) and title else title) or problem.rubric.stem

    # the worksheet
    notebooks = [p for p in problems if p.notebook is not None]
    named = front_matter_value(front, "profile") if profile is None else profile
    if named:
        settings = _profile({}, folder, named)
    elif notebooks:
        first = notebooks[0].notebook
        settings = _profile(json.loads(first.read_bytes().decode("utf-8")), first.parent)
    else:
        settings = {}
    style = settings.get("style") if style is None else style
    preamble = settings.get("preamble", "") if preamble is None else preamble
    title = str(front_matter_value(front, "title") or base)
    date = str(front_matter_value(front, "date") or "")

    lines = latex_head(style, preamble, GENERATED_BY)
    lines.append(f"\\kjcover{{{_inline_latex(title)}}}{{{_inline_latex(date)}}}{{%\n{_pandoc_latex(body)}\n}}"
                 f"{{%\n{_cover_table(problems)}\n}}")
    info = {"Cover": {"kind": "cover", "problem": None, "question": None, "part": None}}
    predicted = ["Cover"]
    files: List[Path] = []
    for problem in notebooks:
        nb = json.loads(problem.notebook.read_bytes().decode("utf-8"))
        ptitle, given, find, parts, problem_warnings, written = worksheet_content(
            nb, folder, stem, problem.notebook.name, problem.notebook.parent)
        problem.title = ptitle or problem.title
        warnings += [f"P{problem.number}: {w}" for w in problem_warnings]
        files += [f for f in written if f not in files]
        prefix = f"P{problem.number} "
        lines += ["", f"\\kjproblem{{{problem.number}}}{{{_inline_latex(problem.title)}}}"]
        lines += problem_latex(problem.title, given, find, parts, prefix)
        info.update(page_info(parts, prefix, problem.number))
        predicted += predicted_labels(parts, prefix)

    extra = _extra(front) if extra is None else int(extra)
    codes = _codes(front) if codes is None else bool(codes)
    names = read_roster(roster) if roster is not None else None
    if names is not None and not names:
        raise ValueError(f"the roster {roster} has no names")
    copies = len(names) if names else (_count(front, "copies", "copies") if copies is None else int(copies))
    if copies and not codes:
        raise ValueError("numbered copies need the pages' QR codes: leave codes on")
    if checks is None:
        checks = str(front_matter_value(front, "checks") or ("none" if copies else "find")).strip().lower()
    from ..rubric._answers import CHECKS

    if checks not in CHECKS:
        raise ValueError(f"checks: {checks!r} isn't one of {', '.join(CHECKS)}")
    lines += [""] + extra_latex(extra)
    info.update(extra_info(extra))
    predicted += extra_labels(extra)

    appendix = _list(front_matter_value(front, "appendix"))
    for k, entry in enumerate(appendix, start=1):
        path = (folder / entry).resolve()
        label = "Appendix" if len(appendix) == 1 else f"Appendix {k}"
        if not path.exists():
            warnings.append(f"the appendix {entry} doesn't exist, so it isn't in the worksheet")
            continue
        relative = Path(os.path.relpath(path, folder)).as_posix()
        lines += ["", f"\\kjappendix{{{label}}}{{{relative}}}"]
        info[label] = {"kind": "appendix", "problem": None, "question": None, "part": None}
        count = _appendix_pages(path)
        predicted += [label] * (count or 1)
    lines += ["", "\\end{document}", ""]
    tex = folder / f"{stem}.tex"
    latex, key, code_warnings = with_codes("\n".join(lines), codes)
    warnings += code_warnings
    tex.write_text(latex, encoding="utf-8", newline="\n")

    worksheet_pdf, labels, positions = compile_worksheet(tex, engine, positions=True) if pdf else (None, [], {})
    pages, page_warnings = page_map(labels or predicted, info, key, positions)
    warnings += page_warnings
    map_path = folder / f"{stem}.json"
    numbers: List[str] = []
    copies_pdf = copies_list = None
    if copies and key is None:
        warnings.append("no numbered copies: they need the pages' QR codes")
    elif key is not None:
        previous = _previous_copies(map_path, key)
        if copies:
            numbers = copy_numbers(copies, keep=previous)
            copies_pdf, copies_list = _write_copies(latex, numbers, names, folder, base, roster, pdf, engine,
                                                    pages, warnings)
        else:
            numbers = previous  # keep the numbers of copies printed before
    map_path.write_text(json.dumps({
        "generated_by": GENERATED_BY,
        "assignment": manifest.name,
        "title": title,
        "key": key,
        "problems": [{"number": p.number, "title": p.title,
                      "notebook": None if p.notebook is None else Path(p.entry).as_posix(),
                      "points": p.points} for p in problems],
        "pages": pages,
        **({"copies": numbers} if numbers else {}),
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    # each problem's student version, carrying the page map for its hand work
    for problem in notebooks:
        n = problem.number
        carried = {"file": f"{stem}.pdf", "problem": n, "key": key, "pages": pages}
        if numbers:
            carried["numbered"] = True  # a numbered exam: the student version asks for the copy number
        try:
            problem.student = export_student(problem.notebook, overwrite=overwrite, worksheet=carried,
                                             checks=checks)
            warnings += [f"P{n}: {w}" for w in problem.student.warnings]
        except (EditedByHandError, NbgraderMetadataError, ValueError) as e:
            warnings.append(f"P{n}: student version not written: {e}")
        if problem.student is not None:
            # the answers for grading, and the find answers' hashes for students (feature 23, D137, D146)
            from ..rubric._answers import ANSWERS_SUFFIX, write_answers
            from ._layout import answers_path, in_layout

            answers = (answers_path(problem.notebook) if in_layout(problem.notebook)
                       else problem.rubric.with_name(problem.notebook.stem + ANSWERS_SUFFIX))
            student_folder = problem.student.path.parent
            try:
                made = write_answers(problem.notebook, answers=answers, title=problem.title or "",
                                     hashes=[student_folder] if checks == "find" else [],
                                     remove=[student_folder] if checks == "none" else [])
                warnings += [f"P{n}: answers: {w}" for w in made.warnings]
            except (OSError, ValueError) as e:
                warnings.append(f"P{n}: answers not written: {e}")
        if run and problem.student is not None:
            from ._run import run_notebook

            for error in run_notebook(problem.student.path):
                if not error.expected:
                    warnings.append(f"P{n}: student version, run: {error}")

    rubric_pdf = None
    if pdf:
        try:
            rubric_pdf, render_warnings = render_rubric(manifest, output=folder / f"{base}-Rubric.pdf")
            warnings += [f"rubric: {w}" for w in render_warnings]
        except RuntimeError as e:
            warnings.append(f"the rubric wasn't rendered: {e}")
    return AssignmentBuild(manifest, problems, tex, worksheet_pdf, map_path, pages, rubric_pdf, warnings, files,
                           key, numbers if copies else [], copies_pdf, copies_list)


def _previous_copies(map_path: Path, key: str) -> List[str]:
    """The copy numbers in the page map an earlier build wrote, if its
    key is `key` (the same worksheet)"""
    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return list(data.get("copies") or []) if data.get("key") == key else []
