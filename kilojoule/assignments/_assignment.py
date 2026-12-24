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
    ---

    Instructions for the cover page.

:func:`build_assignment` writes, for each notebook, its student version
(a ``student`` folder beside it) and its rubric (``<notebook>-Rubric.md``
beside it), and beside the assignment file the worksheet of the whole
assignment (a cover page, each problem's statement and work pages, the
appendix), its page map and the assignment's rubric. The same file is
what :func:`kilojoule.rubric.render_rubric` reads.

Every page has its QR code (D115-D117), and ``extra: N`` adds N
extra-work sheets after the last problem, before the appendix (D119);
``codes: false`` leaves the codes out.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from ..rubric._frontmatter import front_matter_value, split_front_matter
from ..rubric._render import problem_entries, rubric_for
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

    def report(self) -> str:
        out = [f"{self.manifest.name}: {len(self.problems)} problem" + ("" if len(self.problems) == 1 else "s")]
        for p in self.problems:
            student = f", student version {p.student.path.parent.name}/{p.student.path.name}" if p.student else ""
            points = "" if p.points is None else f" ({_fmt(p.points)} points)"
            out.append(f"  P{p.number}: {p.title}{points}: rubric {p.rubric.name}{student}")
        out.append(f"wrote {self.tex.name}" + (f" and {self.pdf.name}" if self.pdf else "")
                   + f", {self.map.name}" + (f", {self.rubric.name}" if self.rubric else "")
                   + (f"; QR codes with key {self.key}" if self.key else ""))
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


def _extra(front) -> int:
    """The file's ``extra:``, the number of extra-work sheets"""
    value = front_matter_value(front, "extra")
    if value in (None, ""):
        return 0
    try:
        count = int(str(value).strip())
    except ValueError:
        raise ValueError(f"extra: {value!r} isn't a number of extra-work sheets") from None
    if count < 0:
        raise ValueError(f"extra: {count} can't be negative")
    return count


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
                     engine=None, codes=None, extra=None) -> AssignmentBuild:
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

    worksheet_pdf, labels = compile_worksheet(tex, engine) if pdf else (None, [])
    pages, page_warnings = page_map(labels or predicted, info, key)
    warnings += page_warnings
    map_path = folder / f"{stem}.json"
    map_path.write_text(json.dumps({
        "generated_by": GENERATED_BY,
        "assignment": manifest.name,
        "title": title,
        "key": key,
        "problems": [{"number": p.number, "title": p.title,
                      "notebook": None if p.notebook is None else Path(p.entry).as_posix(),
                      "points": p.points} for p in problems],
        "pages": pages,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    # each problem's student version, carrying the page map for its hand work
    for problem in notebooks:
        n = problem.number
        carried = {"file": f"{stem}.pdf", "problem": n, "key": key, "pages": pages}
        try:
            problem.student = export_student(problem.notebook, overwrite=overwrite, worksheet=carried)
            warnings += [f"P{n}: {w}" for w in problem.student.warnings]
        except (EditedByHandError, NbgraderMetadataError, ValueError) as e:
            warnings.append(f"P{n}: student version not written: {e}")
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
                           key)
