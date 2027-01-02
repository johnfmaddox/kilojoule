"""The worksheet of a solution notebook

A printable problem statement with a work page for each part, made from
the same solution notebook as the student version:

* **The statement**: the title (the first heading), the Given section's
  Markdown with its figures and tables, the outputs of the Given
  section's kept code cells (the states table) without their code, and
  the Find section (else the parts' questions). A raw cell of format
  ``text/latex`` in the Given section replaces the generated Given.
* **Work pages**: each part starts a page with its label, question
  and points; ``pages=2`` in the part heading's marker gives it more. At
  the bottom of its last page is an answer line for each of its ``find``
  answers, in the units the solution saved. ``space=1/2`` gives a part
  half a page instead, shared with the parts after it that fit: the map says
  where on the page each one is, from the positions LaTeX writes
  (``<name>-Worksheet.positions``), so scans of the page and hand work on it
  can be cut between them.
* **A page map**: ``<name>-Worksheet.json`` lists each page's part
  and its page within the part; every page's footer and PDF page label
  say the same (``(a) 1/2``). The labels are the ones LaTeX writes as
  each page goes out (``<name>-Worksheet.pages``), so a statement that
  runs long, or a part that doesn't fit its page, shows in the map.
* **QR codes**: every page's bottom right corner has its
  page code, ``KJ1/<key>/<page>``, where the key is hashed from the
  worksheet's LaTeX, so scans name the printing they came from. The map
  has the key and each page's code. ``extra=N`` adds extra-work sheets,
  whose code is ``KJ1X/<key>``.

The layout is ``latex/kjworksheet.sty``. A course's profile can load a
style of its own first, and add LaTeX to the preamble::

    [profiles.me321.worksheet]
    style = "engrpaper"
    preamble = '''\\courseinfo[id=ME/AER 321]'''
"""

from __future__ import annotations

import base64
import contextlib
import copy
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, List, Optional

from .._markers import parse_marker
from ._layout import in_layout, student_path, worksheet_folder
from ._student import (
    _COMMENT_RE,
    _PART_RE,
    _clean_markdown,
    _headings,
    _source,
    student_notebook,
)

#: the folder of ``kjworksheet.sty``
LATEX_DIR = Path(__file__).with_name("latex")
#: ``metadata.kilojoule.generated_by`` of the page map
GENERATED_BY = "kilojoule.export_worksheet"
#: the figures' folder of a worksheet in the layout's Instructor/Rubric/
WORKSHEET_FILES = "Worksheet-files"

_IMG_RE = re.compile(r"<img\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"'][^>]*>", re.I)
_FIGURE_RE = re.compile(r"<figure\b.*?</figure>", re.I | re.S)
_TABLE_RE = re.compile(r"<table\b.*?</table>", re.I | re.S)
_VISIBLE_POINTS_RE = re.compile(r"^\s*\[\s*\d+(?:\.\d+)?\s*(?:pts?|points?)?\s*\]\s*", re.I)
_PROFILE_RE = re.compile(r"""\bprofile\s*=\s*["']([^"']+)["']""")
_QUESTION_NUMBER_RE = re.compile(r"^[*_\s]*(?:question|problem)\s*(\d+)", re.I)
#: starts a statement made from question cells, which the layout heads "Problem", not "Given"
PROBLEM_TEXT = "% the problem, from its question cells\n"
_MD_IMAGE_RE = re.compile(r"(!\[[^\]]*\]\()([^)\s]+)")


@dataclass
class WorkPart:
    """A part's work pages

    :ivar label: its label (``"a"``), or ``None`` for a question without
        parts
    :ivar question: its question, as LaTeX
    :ivar points: its points as text (``"10 points"``), or ``""``
    :ivar pages: how many work pages it gets
    :ivar answers: ``(target, units)`` for each answer line, as LaTeX
    :ivar number: the question it's in (1 for the first; the title
        counts as one)
    :ivar shown: the question's number as its heading writes it
        (``Question 3``), for the page label (``None``: `number`)
    :ivar space: its share of a page (``space=1/2``), beside the parts
        after it, or ``None`` for pages of its own
    """

    label: Optional[str]
    question: str
    points: str = ""
    pages: int = 1
    answers: List[tuple] = field(default_factory=list)
    number: int = 1
    shown: Optional[int] = None
    space: Optional[Fraction] = None


@dataclass
class WorksheetExport:
    """The result of :func:`export_worksheet`

    :ivar tex: the worksheet's LaTeX file
    :ivar pdf: its PDF, or ``None`` if it wasn't compiled
    :ivar map: the page map, ``<name>-Worksheet.json``
    :ivar pages: the page map's entries, one for each page (see
        :func:`page_map`)
    :ivar parts: a :class:`WorkPart` for each part
    :ivar warnings: problems to look at
    :ivar files: figures written beside it
    :ivar key: the worksheet's key, in its pages' QR codes (``None``
        without codes)
    """

    tex: Path
    pdf: Optional[Path]
    map: Path
    pages: List[dict]
    parts: List[WorkPart]
    warnings: List[str]
    files: List[Path] = field(default_factory=list)
    key: Optional[str] = None

    def report(self) -> str:
        out = [f"wrote {self.tex}" + (f" and {self.pdf.name}" if self.pdf else "")
               + (f"; QR codes with key {self.key}" if self.key else "")]
        for page in self.pages:
            out.append(f"  page {page['page']:2d}  {page['label']}")
        for w in self.warnings:
            out.append(f"  warning: {w}")
        return "\n".join(out)

    def __str__(self) -> str:
        return self.report()


# ------------------------------------------------------------ Markdown


@functools.lru_cache(maxsize=1024)
def _pandoc_latex(markdown: str) -> str:
    """`markdown` as LaTeX, by pandoc (kept: numbered copies repeat their
    titles)"""
    if not markdown.strip():
        return ""
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise RuntimeError("A worksheet needs pandoc, which isn't installed or isn't on PATH "
                           "(https://pandoc.org/installing.html).")
    proc = subprocess.run(
        [pandoc, "-f", "markdown+tex_math_dollars+raw_tex+raw_attribute+lists_without_preceding_blankline-implicit_figures", "-t", "latex",
         "--wrap=preserve"],
        input=markdown, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"pandoc couldn't convert the problem statement:\n{proc.stderr}")
    # headings in the statement are unnumbered, as the worksheet's own are ("### Find", not "0.0.1 Find")
    latex = re.sub(r"\\((?:sub)*section|(?:sub)?paragraph)\{", r"\\\1*{", proc.stdout.strip())
    return _no_longtables(latex)


def _no_longtables(latex: str) -> str:
    """pandoc's ``longtable`` as a ``tabular``, which works in a box (the
    statement is one on engineering paper)"""
    if "longtable" not in latex:
        return latex
    # a longtable's foot is written before its rows, and its head twice if it has a caption
    rows = r"((?:(?!\\end\{longtable\}).)*?)"
    latex = re.sub(rf"^\\endfirsthead\n{rows}^\\endhead\n", r"\\endhead\n", latex, flags=re.M | re.S)
    latex = re.sub(rf"^\\endhead\n{rows}^\\endlastfoot\n{rows}(?=^\\end\{{longtable\}})", r"\2\1", latex, flags=re.M | re.S)
    latex = re.sub(r"\\begin\{longtable\}\[\]", r"\\begin{center}\\begin{tabular}", latex)
    latex = latex.replace(r"\end{longtable}", r"\end{tabular}\end{center}")
    latex = re.sub(r"^\\end(firsthead|head|foot|lastfoot)\s*$\n?", "", latex, flags=re.M)
    return latex


class _Figures:
    """Figures the statement shows, written beside the worksheet where
    they aren't files already"""

    def __init__(self, folder: Path, stem: str, source: Optional[Path] = None, files: Optional[str] = None):
        self.folder = folder
        self.stem = stem
        #: the folder the figures go in: ``<stem>-files``, or a shorter
        #: name where the worksheet has a folder of its own
        self.files = files or f"{stem}-files"
        #: the notebook's folder, which its figures' paths are relative to
        self.source = source
        self.written: List[Path] = []

    def _relocate(self, src: str) -> str:
        """A figure's path relative to the notebook, made relative to the
        worksheet's folder"""
        if (self.source is None or self.source == self.folder or ":" in src or src.startswith(("/", "#"))
                or Path(src).is_absolute()):
            return src
        return Path(os.path.relpath(self.source / src, self.folder)).as_posix()

    def _write(self, data: bytes, suffix: str) -> str:
        directory = self.folder / self.files
        directory.mkdir(exist_ok=True)
        path = directory / (hashlib.sha1(data).hexdigest()[:12] + suffix)
        if not path.exists():
            path.write_bytes(data)
        if path not in self.written:
            self.written.append(path)
        return path.relative_to(self.folder).as_posix()

    def markdown(self, text: str, attachments: dict) -> str:
        """A Markdown cell's text ready for pandoc: attachments and
        embedded images as files, ``<img>`` as a Markdown image, HTML
        tables and figures as raw LaTeX"""
        from ..export._pdf import html_table_to_latex

        def attachment(src):
            if not src.startswith("attachment:"):
                return src
            name = src[len("attachment:"):]
            bundle = attachments.get(name, {})
            for mime, data in bundle.items():
                if mime.startswith("image/"):
                    suffix = "." + mime.split("/")[1].replace("svg+xml", "svg").replace("jpeg", "jpg")
                    return self._write(base64.b64decode(data), suffix)
            return src

        def data_uri(src):
            match = re.match(r"data:image/(\w+)[^,]*;base64,(.*)", src, re.S)
            if match is None:
                return src
            return self._write(base64.b64decode(match.group(2)), "." + match.group(1).replace("jpeg", "jpg"))

        def figure(match):
            block = match.group(0)
            img = _IMG_RE.search(block)
            if img is None:
                return block
            caption = re.search(r"<figcaption>(.*?)</figcaption>", block, re.S | re.I)
            src = data_uri(attachment(self._relocate(img.group(1))))
            latex = (f"\\begin{{center}}\\includegraphics[width=0.6\\linewidth,height=0.3\\textheight,"
                     f"keepaspectratio]{{{src}}}")
            if caption:
                latex += f"\\captionof{{figure}}{{{caption.group(1).strip()}}}"
            return f"\n\n```{{=latex}}\n{latex}\\end{{center}}\n```\n\n"

        text = _FIGURE_RE.sub(figure, text)
        text = _TABLE_RE.sub(lambda m: f"\n\n```{{=latex}}\n{html_table_to_latex(m.group(0))}\n```\n\n", text)
        text = _MD_IMAGE_RE.sub(lambda m: m.group(1) + data_uri(attachment(self._relocate(m.group(2)))), text)
        text = _IMG_RE.sub(lambda m: f"![]({data_uri(attachment(self._relocate(m.group(1))))})", text)
        return text


def _without_first_heading(text: str) -> str:
    """A cell's Markdown without its first line, when that is a heading"""
    lines = text.split("\n")
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is not None and lines[first].lstrip().startswith("#"):
        del lines[first]
    return "\n".join(lines).strip("\n")


def _joined(pieces) -> str:
    """The Markdown of several cells and outputs as one text. The footnotes of
    each get names of their own, since two cells can both have a ``[^1]``"""
    from ..export._pdf import _NOTE_MARK_RE, markdown_pieces

    texts = []
    for n, text in enumerate(pieces):
        if "[^" in text:
            parts = markdown_pieces(text)
            own = {name for kind, name, _ in parts if kind == "note"}

            def renamed(match, n=n, own=own):
                return f"[^{match.group('name')}-{n}]" if match.group("name") in own else match.group(0)

            text = "\n".join(
                f"[^{name}-{n}]: " + re.sub(r"\n(?=[^\n])", "\n    ", part) + "\n" if kind == "note"
                else _NOTE_MARK_RE.sub(renamed, part) if kind == "text" else part
                for kind, name, part in parts)
        texts.append(text)
    return "\n\n".join(texts)


def _output_markdown(cell) -> str:
    """A kept Given cell's outputs, as Markdown for pandoc: LaTeX and
    Markdown as they are, HTML tables and figures as raw LaTeX, images as
    embedded ones"""
    from ..export._pdf import footnotes_to_latex

    pieces = []
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        if not data:
            continue
        joined = {k: "".join(v) if isinstance(v, list) else v for k, v in data.items()}
        if "text/latex" in joined:
            # given values, unnumbered (kj.Summary()'s)
            latex = re.sub(r"\\(begin|end)\{align\}", r"\\\1{align*}", joined["text/latex"])
            pieces.append(f"```{{=latex}}\n{latex}\n```")
        elif "text/markdown" in joined:
            # a calculation's equations, unnumbered: they're given values
            text = re.sub(r"\\(begin|end)\{align\}", r"\\\1{align*}", footnotes_to_latex(joined["text/markdown"])[0])
            # and one block, not one for each statement
            pieces.append(re.sub(r"\\end\{align\*\}\s*\\begin\{align\*\}", r"\\\\", text))
        elif "text/html" in joined and ("<table" in joined["text/html"] or "<figure" in joined["text/html"]):
            html = joined["text/html"]
            if "<table" in html and "<td" not in html:
                continue  # an empty table (no states yet)
            pieces.append(html)
        else:
            image = next((m for m in ("image/png", "image/jpeg", "image/svg+xml") if m in joined), None)
            if image is not None:
                pieces.append(f'<img src="data:{image};base64,{joined[image].strip()}">')
    return "\n\n".join(pieces)


# ---------------------------------------------------------------- content


def _target_latex(target: str) -> str:
    """An answer's target as LaTeX: ``Wdot_T`` -> ``\\dot{W}_{T}``,
    ``T[2]`` -> ``T_{2}``"""
    import ast

    from ..display import name_to_latex

    try:
        node = ast.parse(target, mode="eval").body
    except SyntaxError:
        return f"\\text{{{target}}}"
    if isinstance(node, ast.Name):
        return name_to_latex(node.id)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if all(isinstance(i, ast.Constant) for i in index):
            text = [str(i.value) for i in index]
            if node.value.id in ("states", "processes") and len(text) == 2:
                # states[3, 'h'] -> h_3
                return f"{name_to_latex(text[1])}_{{{text[0]}}}"
            return f"{name_to_latex(node.value.id)}_{{{','.join(text)}}}"
    return f"\\text{{{target}}}"


def _micro(match) -> str:
    """A unit's micro prefix (``um``, ``μm``) as LaTeX's ``\\mu``"""
    word = match.group(0)
    if word[0] in "µμ":
        return "\\mu " + word[1:]
    if word[0] == "u" and len(word) > 1:
        from ..units import ureg

        try:
            if ureg.parse_units(word) == ureg.parse_units("μ" + word[1:]):
                return "\\mu " + word[1:]
        except Exception:
            pass
    return word


def _units_latex(units: Optional[str]) -> str:
    """Units as a unit comment gives them, as LaTeX (``""`` for none)"""
    if not units:
        return ""
    from ..units import Quantity

    try:
        Quantity(1, units)  # pint would reorder them: kJ/K/kg
        text = units
    except Exception:
        return f"\\text{{{units}}}".replace("%", "\\%")
    # inline, as written: kJ/s, m^3/kg, °C, μm
    text = re.sub(r"[A-Za-zµμ]+", _micro, text)
    # a temperature difference's degree is a degree
    text = re.sub(r"(?:delta_|Δ)(deg[CFR]|°[CFR])", r"\1", text)
    text = text.replace("degC", "°C").replace("degF", "°F").replace("degR", "°R")
    text = text.replace("°C", "{}^{\\circ}C").replace("°F", "{}^{\\circ}F").replace("°R", "{}^{\\circ}R")
    text = re.sub(r"\*\*(-?\d+(?:\.\d+)?)", r"^{\1}", text).replace("*", "\\cdot ")
    # a bare % would start a LaTeX comment and swallow the rest of the line
    text = text.replace("%", "\\%")
    return f"\\mathrm{{{text}}}"


def _part_markers(source: str) -> list:
    """The markers in a Markdown cell's comments"""
    return [mk for mk in (parse_marker(m.group(1).strip()) for m in _COMMENT_RE.finditer(source)) if mk is not None]


def _sections(cells, statement):
    """``(given, find, given_range)``: the indices of the Markdown cells of
    the Given (or Problem Statement) and Find sections, and the range of
    cell indices the Given section spans (for its code cells)"""
    given = [i for i, r in statement.items() if r in ("Given section", "Problem statement section")]
    find = [i for i, r in statement.items() if r == "Find section"]
    if not given:
        return [], find, range(0)
    start = min(given)
    end = next((i for i in range(max(given) + 1, len(cells))
                if cells[i].get("cell_type") == "markdown" and i not in given), len(cells))
    return sorted(given), sorted(find), range(start, end)


def _is_latex(cell):
    meta = cell.get("metadata", {})
    return cell.get("cell_type") == "raw" and "text/latex" in (meta.get("format"), meta.get("raw_mimetype"))


def statement_layout_cells(cells: list[dict[str, Any]]) -> list:
    """The indices of the raw ``text/latex`` cells in the Given section: the
    worksheet's statement, laid out by hand, which replaces the generated
    Given on the worksheet and is left out of the solution's PDF"""
    from ._student import statement_cells

    statement = statement_cells(cells)
    if not any(r in ("Given section", "Problem statement section") for r in statement.values()):
        return []
    _, _, given_range = _sections(cells, statement)
    return [i for i in given_range if _is_latex(cells[i])]


def worksheet_content(nb: dict, folder: Path, stem: str, name: str = "notebook", source: Optional[Path] = None,
                      files: Optional[str] = None) -> tuple[Any, ...]:
    """What a worksheet holds

    :param folder: the worksheet's folder, where figures are written
    :param stem: the worksheet's name, without a suffix
    :param source: the notebook's folder, if not `folder` (its figures'
        paths are made relative to `folder`)
    :param files: the folder in `folder` figures are written to (default:
        ``<stem>-files``)
    :returns: ``(title, given, find, parts, warnings, figures)``: the
        title as text, the Given and Find as LaTeX, a :class:`WorkPart`
        for each part, warnings and the figures written
    """
    from ..export._pdf import share_footnotes

    nb = copy.deepcopy(nb)
    share_footnotes(nb)  # a note can be in a cell the worksheet doesn't have
    cells = nb.get("cells", [])
    version = student_notebook(nb, name)
    warnings = [w for w in version.warnings if "find" in w or "no units saved" in w]
    from ._student import statement_cells

    statement = statement_cells(cells)
    figures = _Figures(folder, stem, source, files)

    # the title
    title_index = next((i for i, r in statement.items() if r == "title"), None)
    title = ""
    intro = ""
    if title_index is not None:
        source = _source(cells[title_index])
        heads = _headings(source)
        title = heads[0][2] if heads else ""
        title = _COMMENT_RE.sub("", title).strip()
        intro = _without_byline(_without_first_heading(_clean_markdown(source)))

    # the Given
    given_cells, find_cells, given_range = _sections(cells, statement)
    raw = [i for i in given_range if _is_latex(cells[i])]
    if raw:
        given = "\n".join(_source(cells[i]) for i in raw)
    else:
        pieces = [figures.markdown(intro, cells[title_index].get("attachments", {}))] if intro else []
        for i in given_range:
            cell = cells[i]
            if i in given_cells:
                text = _clean_markdown(_source(cell))
                if i == given_cells[0]:
                    text = _without_first_heading(text)
                pieces.append(figures.markdown(text, cell.get("attachments", {})))
            elif cell.get("cell_type") == "code" and version.cells[i].kept:
                if _source(cell).strip() and not cell.get("execution_count") and not cell.get("outputs"):
                    warnings.append(f"cell {i + 1}, in the Given section, hasn't been run, so a figure or table it "
                                    "shows isn't in the worksheet: run the notebook and save it")
                pieces.append(figures.markdown(_output_markdown(cell), {}))
        if not given_cells:
            # homework: the problem is in its question cells, or kept Markdown before the first part
            problem = _problem_cells(cells, statement, version, title_index, find_cells)
            many = len(problem) > 1
            for i in problem:
                text = _clean_markdown(_source(cells[i]))
                heads_i = _headings(_source(cells[i]))
                body = _without_first_heading(text)
                if many and heads_i:
                    body = f"**{_COMMENT_RE.sub('', heads_i[0][2]).strip()}**\n\n{body}"
                pieces.append(figures.markdown(body, cells[i].get("attachments", {})))
            if not problem:
                warnings.append("the notebook has no Given section or question cells, so the worksheet's "
                                "statement is only its title")
        given = _pandoc_latex(_joined(p for p in pieces if p.strip()))
        if not given_cells and pieces:
            given = PROBLEM_TEXT + given

    # the parts, by question
    number, heads, shown = 0, [], {}
    for i, cell in enumerate(cells):
        reason = statement.get(i, "")
        if reason in ("title", "question heading"):
            number += 1
            written = _QUESTION_NUMBER_RE.match(_headings(_source(cell))[0][2]) if reason != "title" else None
            if written:
                shown[number] = int(written.group(1))
        if reason.startswith("part "):
            heads.append((number or 1, i))
    rubric_points = _points(nb, name)
    # every find answer, those kept code assigns too (a placeholder in a kept cell)
    from ._student import answer_groups

    answers = {}
    for question, label, found in answer_groups(cells):
        answers.setdefault((question, label), []).extend((_target_latex(t), _units_latex(u)) for t, u in found)
    parts = []
    for n, (question, i) in enumerate(heads):
        source = _clean_markdown(_source(cells[i]))
        heading = _headings(_source(cells[i]))[0][2]
        match = _PART_RE.match(heading)
        label = match.group("label")
        text = _VISIBLE_POINTS_RE.sub("", _COMMENT_RE.sub("", heading[match.end():])).strip()
        body = _without_first_heading(source)
        question_latex = _pandoc_latex(figures.markdown("\n\n".join(p for p in (text, body) if p),
                                                        cells[i].get("attachments", {})))
        markers = _part_markers(_source(cells[i]))
        pages = next((mk.pages for mk in markers if mk.pages), 1)
        space = next((mk.space for mk in markers if mk.space), None)
        points = rubric_points[n] if n < len(rubric_points) else None
        parts.append(WorkPart(label, question_latex, _points_text(points), pages,
                              answers.pop((question, label), []), question, shown.get(question), space))
    # answers before any part, and questions without parts
    for (question, label), found in sorted(answers.items(), key=lambda item: (item[0][0], item[0][1] or "")):
        if label is None:
            at = next((k for k, p in enumerate(parts) if p.number >= question), len(parts))
            parts.insert(at, WorkPart(None, "", "", 1, found, question, shown.get(question)))
    if not parts:
        parts.append(WorkPart(None, "", "", 1, [], 1))

    # the Find
    if find_cells:
        text = _joined(_clean_markdown(_source(cells[i])) for i in find_cells)
        find = _pandoc_latex(figures.markdown(_without_first_heading(text), {}))
    else:
        items = "\n".join(f"\\item[({p.label})] {p.question}" for p in parts if p.label is not None)
        find = f"\\begin{{itemize}}\n{items}\n\\end{{itemize}}" if items else ""
    return title, given, find, parts, warnings, figures.written


def _problem_cells(cells, statement, version, title_index, find_cells) -> list:
    """The cells a notebook without a Given section states its problem
    in: its question cells (``## Question 3`` and the text under it), and
    the kept Markdown cells before its first part (``## Challenge
    Problem``), less the title and the Find section"""
    first_part = next((i for i in range(len(cells)) if statement.get(i, "").startswith("part ")), len(cells))
    found = []
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "markdown" or i == title_index or i in find_cells:
            continue
        reason = statement.get(i, "")
        if not _without_first_heading(_clean_markdown(_source(cell))).strip():
            continue  # a heading alone (### Summary of Results) states nothing
        if reason == "question heading" or (i < first_part and version.cells[i].kept
                                             and not reason.startswith("part ")):
            found.append(i)
    return found


_BYLINE_RE = re.compile(r"^\s*([*_])(?![*_\s]).*(?<![*_\s])\1\s*$", re.S)


def _without_byline(text: str) -> str:
    """The title cell's text less its byline: a paragraph all in italics
    (``*Pat Smith<br>Example University*``)"""
    return "\n\n".join(p for p in re.split(r"\n\s*\n", text) if p.strip() and not _BYLINE_RE.match(p))


def _points(nb, name) -> list:
    """Each part's points, in order, from the rubric's reading of the
    notebook (``None`` where a part has none)"""
    from ..rubric._notebook import build_rubric

    try:
        built = build_rubric(nb, name)
    except Exception:
        return []
    return [points for _, points in built.parts]


def _points_text(points) -> str:
    if not points:
        return ""
    from ..rubric._notebook import fmt_points

    return f"{fmt_points(points)} point" + ("" if points == 1 else "s")


# ------------------------------------------------------------------ LaTeX


def _page_label(part: WorkPart, page: int, questions: int, prefix: str = "") -> str:
    """A work page's label: ``(a)``, ``(b) 1/2``, ``Q2 (a)``, with the
    problem's `prefix` (``P1 ``) in an assignment"""
    question = f"Q{part.shown or part.number} " if questions > 1 else ""
    label = f"({part.label})" if part.label is not None else "Work"
    return prefix + question + label + (f" {page}/{part.pages}" if part.pages > 1 else "")


def page_groups(parts: list[WorkPart]) -> List[list]:
    """The parts as their pages hold them: a part alone, or parts sharing
    a page (``space=``), in order, as many as fit one. A part with a share
    of a page and none beside it gets the page."""
    groups, share = [], None
    for part in parts:
        if part.space is None:
            groups.append([part])
            share = None
        elif share is not None and share + part.space <= 1:
            groups[-1].append(part)
            share += part.space
        else:
            groups.append([part])
            share = part.space
    return groups


def _shared_label(group, questions: int, prefix: str = "") -> str:
    """A shared page's label: its parts' labels (``(a), (b)``), with the
    problem's `prefix` once (``P1 (a), (b)``)"""
    return prefix + ", ".join(_page_label(part, 1, questions) for part in group)


def _group_labels(group, questions: int, prefix: str = "") -> List[str]:
    """The labels of a group's pages (:func:`page_groups`)"""
    if len(group) > 1:
        return [_shared_label(group, questions, prefix)]
    part = group[0]
    return [_page_label(part, page, questions, prefix) for page in range(1, part.pages + 1)]


def _inline_latex(text: str) -> str:
    """A line of Markdown (a title) as LaTeX: as it is without pandoc"""
    if not text or shutil.which("pandoc") is None:
        return text
    return _pandoc_latex(text)


def latex_head(style: str | None = None, preamble: str = "",
               generator: str = "kilojoule.export_worksheet") -> List[str]:
    """The worksheet's LaTeX up to ``\\begin{document}``"""
    lines = [
        f"% Written by {generator}; changes are lost when it's written again.",
        "\\documentclass[11pt]{article}",
    ]
    if style:
        lines.append(f"\\usepackage{{{style}}}")
    lines += ["\\usepackage{geometry}", "\\geometry{margin=0.9in}", "\\usepackage{kjworksheet}"]
    if preamble:
        lines.append(preamble.strip())
    return lines + ["", "\\begin{document}"]


# ------------------------------------------------------------ QR codes

#: the page code's format version: ``KJ1/<key>/<page>``
CODE_VERSION = "KJ1"
_KJWORKSHEET_LINE = "\\usepackage{kjworksheet}"


def worksheet_key(latex: str) -> str:
    """The key of a worksheet whose LaTeX is `latex`: six base-32
    characters (``A``-``Z``, ``2``-``7``) of its SHA-256

    The same LaTeX gives the same key, so a worksheet written again
    unchanged prints the same codes; a change to anything on it gives a
    new key, and scans of the old printing don't match the new map.
    """
    return base64.b32encode(hashlib.sha256(latex.encode("utf-8")).digest()).decode("ascii")[:6]


def page_code(key: str, page: int, kind: Optional[str] = None) -> str:
    """The QR code of a worksheet's `page` (its number in the map), as
    ``kjworksheet.sty`` prints it: ``KJ1/<key>/<page>``, or
    ``KJ1X/<key>`` on an extra-work sheet"""
    if kind == "extra":
        return f"{CODE_VERSION}X/{key}"
    return f"{CODE_VERSION}/{key}/{page}"


def qrcode_available() -> bool:
    """Whether TeX finds ``qrcode.sty`` (assumed so when ``kpsewhich``
    isn't on the path)"""
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return True
    try:
        found = subprocess.run([kpsewhich, "qrcode.sty"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(found.stdout.strip())


def with_codes(latex: str, codes: bool = True, also: str = "", key: Optional[str] = None) -> tuple:
    """`latex` with ``\\kjcodes{key}`` after ``\\usepackage{kjworksheet}``,
    which prints the pages' QR codes

    :param also: text the key is hashed from too: what the copies have
        that this worksheet doesn't (other versions, other problems)
    :param key: the key to use instead: an earlier build's
    :returns: ``(latex, key, warnings)``: the key is ``None`` and the
        LaTeX as it was when `codes` is off or TeX has no ``qrcode.sty``
    """
    if not codes:
        return latex, None, []
    if not qrcode_available():
        return latex, None, ["TeX has no qrcode.sty (the qrcode package), so the pages have no QR codes"]
    key = key or worksheet_key(latex + also)
    assert latex.count(_KJWORKSHEET_LINE) == 1
    latex = latex.replace(_KJWORKSHEET_LINE, f"{_KJWORKSHEET_LINE}\n\\kjcodes{{{key}}}")
    return latex, key, []


def extra_labels(extra: int) -> List[str]:
    """The labels of `extra` extra-work sheets: ``Extra 1``, ..."""
    return [f"Extra {k}" for k in range(1, (extra or 0) + 1)]


def extra_latex(extra: int) -> List[str]:
    """`extra` extra-work sheets, as LaTeX lines"""
    return [f"\\kjextrapage{{{label}}}" for label in extra_labels(extra)]


def extra_info(extra: int) -> dict:
    """What the extra-work sheets' labels stand for (see :func:`page_info`)"""
    return {label: {"kind": "extra", "problem": None, "question": None, "part": None}
            for label in extra_labels(extra)}


def _braced(latex: str) -> str:
    """`latex` as a macro argument's contents: on lines of its own, or
    nothing when it's empty (so the macro can leave its heading out)"""
    return f"%\n{latex}\n" if latex.strip() else ""


def _footnote_marks() -> List[str]:
    """LaTeX lines that give the footnotes after them the marks a notebook's have, from the first one on"""
    from .. import params
    from ..export._pdf import footnote_preamble

    marks = [line for line in footnote_preamble(params["display.note_marks"]).splitlines() if "usepackage" not in line]
    return [*marks, "\\setcounter{footnote}{0}"]


def problem_latex(title: str, given: str, find: str, parts: list[WorkPart], prefix: str = "") -> List[str]:
    """A problem's statement and work pages, as LaTeX lines; `prefix` goes
    before each page label (``P1 `` in an assignment)"""
    from ..export._pdf import FOOTNOTE_RE

    questions = max((p.number for p in parts), default=1)
    name = "Problem" if given.startswith(PROBLEM_TEXT) else "Given"
    lines = [f"\\kjpagelabel{{{prefix}Statement}}", f"\\kjgivenname{{{name}}}",
             f"\\kjstatement{{{_inline_latex(title)}}}{{%\n{given}\n}}{{{_braced(find)}}}", ""]
    if FOOTNOTE_RE.search(given + find):
        lines[:0] = _footnote_marks()
    for group in page_groups(parts):
        if len(group) > 1:
            lines.append(f"\\kjsharedpage{{{_shared_label(group, questions, prefix)}}}")
            for part in group:
                answers = "\n".join(f"\\kjanswer{{{target}}}{{{units}}}" for target, units in part.answers)
                lines.append(
                    f"\\kjworkpart{{{part.label or ''}}}{{{part.question}}}{{{part.points}}}{{{answers}}}"
                    f"{{{float(part.space):.4f}}}{{{_page_label(part, 1, questions, prefix)}}}")
            continue
        part = group[0]
        answers = "\n".join(f"\\kjanswer{{{target}}}{{{units}}}" for target, units in part.answers)
        for page in range(1, part.pages + 1):
            lines.append(
                f"\\kjworkpage{{{part.label or ''}}}{{{part.question}}}{{{part.points}}}{{{answers}}}"
                f"{{{page}}}{{{part.pages}}}{{{_page_label(part, page, questions, prefix)}}}")
    return lines


def worksheet_latex(title: str, given: str, find: str, parts: list[WorkPart], style: str | None = None,
                    preamble: str = "", extra: int = 0) -> str:
    """The worksheet's LaTeX document, with `extra` extra-work sheets at
    the end (its QR codes are added by :func:`with_codes`)"""
    lines = latex_head(style, preamble) + problem_latex(title, given, find, parts) + extra_latex(extra)
    return "\n".join(lines + ["", "\\end{document}", ""])


def page_info(parts: list[WorkPart], prefix: str = "", problem: int | None = None) -> dict:
    """What each of a problem's page labels stands for: ``{label: {"kind",
    "problem", "question", "part", "of"}}``"""
    questions = max((p.number for p in parts), default=1)
    info = {f"{prefix}Statement": {"kind": "statement", "problem": problem, "question": None, "part": None}}
    for group in page_groups(parts):
        if len(group) > 1:
            numbers = {part.number for part in group}
            info[_shared_label(group, questions, prefix)] = {
                "kind": "work", "problem": problem, "question": numbers.pop() if len(numbers) == 1 else None,
                "part": None, "of": [1, 1],
                "parts": [{"label": _page_label(part, 1, questions, prefix), "question": part.number,
                           "part": part.label, "space": str(part.space)} for part in group]}
            continue
        part = group[0]
        for page in range(1, part.pages + 1):
            info[_page_label(part, page, questions, prefix)] = {
                "kind": "work", "problem": problem, "question": part.number, "part": part.label,
                "of": [page, part.pages]}
    return info


def predicted_labels(parts: list[WorkPart], prefix: str = "") -> List[str]:
    """A problem's page labels, one a page, if its statement takes a page
    and each part the pages it asks for (for a worksheet not compiled)"""
    questions = max((p.number for p in parts), default=1)
    return [f"{prefix}Statement"] + [label for group in page_groups(parts)
                                     for label in _group_labels(group, questions, prefix)]


def page_map(labels: list[str], info: dict[str, Any], key: str | None = None,
             positions: dict[str, Any] | None = None) -> tuple:
    """The page map's entries, from the pages' labels in order and what
    each label stands for (:func:`page_info`)

    Each entry is ``{"page", "label", "kind", "problem", "question",
    "part", "of"}``: ``kind`` is ``cover``, ``statement``, ``work``,
    ``extra`` or ``appendix``, and ``of`` is ``[page, pages]`` within the
    part (or the statement, or the appendix PDF). With the worksheet's
    `key`, each entry also has its page's QR ``code`` (:func:`page_code`).

    A page parts share (``space=``) has ``parts``: ``{"label",
    "question", "part", "space"}`` for each, and, with the `positions`
    LaTeX wrote (:func:`read_positions`), ``top`` and ``bottom``: where
    the part is, in PDF points from the paper's top. The entry then has
    the ``paper``'s ``[width, height]`` and the page code's ``[x, y,
    size]`` (``qr``: its top left corner, from the paper's top left), in
    points, to cut scans of the page between its parts.

    :returns: ``(entries, warnings)``; a warning for each part whose work
        took more pages than it was given
    """
    from collections import Counter

    counts = Counter(labels)
    seen = Counter()
    pages, warnings = [], []
    for n, label in enumerate(labels, start=1):
        seen[label] += 1
        data = dict(info.get(label, {"kind": None, "problem": None, "question": None, "part": None}))
        of = data.pop("of", None)
        if of is None or counts[label] > 1:
            of = [seen[label], counts[label]]
        entry = {"page": n, "label": label, "kind": data.get("kind"), "problem": data.get("problem"),
                 "question": data.get("question"), "part": data.get("part"), "of": of}
        if key:
            entry["code"] = page_code(key, n, entry["kind"])
        if data.get("parts"):
            entry["parts"] = _placed_parts(data["parts"], (positions or {}), n, entry)
        pages.append(entry)
    for label, count in counts.items():
        kind = info.get(label, {}).get("kind")
        if kind == "work" and count > 1:
            warnings.append(f"{label} takes {count} pages: its question or answers don't fit one; shorten it "
                            "or give the part more with pages=N")
        elif kind == "statement" and count > 1:
            warnings.append(f"the statement takes {count} pages" + (f" ({label})" if label != "Statement" else ""))
    return pages, warnings


#: TeX's scaled points in a PDF point (a big point)
_SP_PER_BP = 65536 * 72.27 / 72


def read_positions(path: Path) -> dict:
    """What LaTeX wrote of the positions on its pages
    (``<name>.positions``): ``{"paper": (width, height), "size": the
    page code's size, "pages": {page: {"code": (x, y), "top": {label: y},
    "bottom": {label: y}}}}``, in PDF points from the paper's top left
    corner (``{}`` if there's no file); of numbered copies, the first's"""
    return (read_copy_positions(path) or [{}])[0]


def read_copy_positions(path: Path) -> List[dict]:
    """The positions on each numbered copy's pages, in printing order, each
    as :func:`read_positions` gives them: a copy starts where the pages'
    numbers start again"""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found: dict = {"pages": {}}
    copies, last = [found], 0
    for line in text.splitlines():
        words = line.split(" ", 4)
        if words[0] == "paper" and len(words) >= 5:
            found["paper"] = (int(words[1]) / _SP_PER_BP, int(words[2]) / _SP_PER_BP)
            found["size"] = int(words[4].split()[0]) / _SP_PER_BP
            continue
        if len(words) < 4 or not words[0].isdigit() or "paper" not in found:
            continue
        sheet, what = int(words[0]), words[1]
        if sheet < last:
            found = {k: v for k, v in found.items() if k != "pages"} | {"pages": {}}
            copies.append(found)
        last = sheet
        x = int(words[2].rstrip("sp")) / _SP_PER_BP
        y = found["paper"][1] - int(words[3].rstrip("sp")) / _SP_PER_BP
        page = found["pages"].setdefault(sheet, {"top": {}, "bottom": {}})
        if what == "code":
            page.setdefault("code", (x, y))
        elif what in ("top", "bottom") and len(words) == 5:
            page[what].setdefault(words[4], y)
    return copies if "paper" in found else []


def _placed_parts(parts, positions: dict, n: int, entry: dict) -> list:
    """A shared page's ``parts``, with where each one is, and its entry
    with the paper's size and the page code's place"""
    placed = [dict(part) for part in parts]
    page = positions.get("pages", {}).get(n, {})
    if not all(part["label"] in page.get("top", {}) and part["label"] in page.get("bottom", {})
               for part in placed):
        return placed
    for part in placed:
        part["top"] = round(page["top"][part["label"]], 2)
        part["bottom"] = round(page["bottom"][part["label"]], 2)
    entry["paper"] = [round(v, 2) for v in positions["paper"]]
    if "code" in page:
        x, y = page["code"]  # the code's bottom left corner
        size = positions["size"]
        entry["qr"] = [round(x, 2), round(y - size, 2), round(size, 2)]
    return placed


@contextlib.contextmanager
def _texinputs():
    """kiloJoule's LaTeX folder on TeX's search path while compiling"""
    old = os.environ.get("TEXINPUTS")
    # a trailing separator keeps TeX's own search path
    os.environ["TEXINPUTS"] = os.pathsep.join([str(LATEX_DIR), old or ""])
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TEXINPUTS", None)
        else:
            os.environ["TEXINPUTS"] = old


def _places_pictures(aux: Path) -> bool:
    """Whether TikZ noted where pictures go for the next pass"""
    return aux.exists() and "\\pgfsyspdfmark" in aux.read_text(encoding="utf-8", errors="replace")


def compile_worksheet(tex: Path, engine: str | None = None, passes: int = 2, positions: bool = False,
                      copies: bool = False) -> tuple:
    """Compile a worksheet's `tex` (twice, or `passes` times, with
    kiloJoule's LaTeX folder on the search path) and clean up after it

    With ``passes=1`` it's still compiled again if its pages have TikZ
    pictures placed on the page (``remember picture``, as engrpaper's
    grid): they're somewhere else until TeX has read where they go.

    :returns: ``(pdf, labels)``: the PDF and its pages' labels, in order;
        with `positions`, ``(pdf, labels, positions)``, the last from
        :func:`read_positions` (from :func:`read_copy_positions`, a list,
        with `copies`)
    """
    from ..export._pdf import compile_latex, pick_latex_engine

    engine = pick_latex_engine(engine)
    pages = tex.with_suffix(".pages")
    tex.with_suffix(".pdf").unlink(missing_ok=True)
    with _texinputs():
        pdf = compile_latex(tex, engine, passes=passes)
        if passes == 1 and _places_pictures(tex.with_suffix(".aux")):
            pdf = compile_latex(tex, engine, passes=1)
    if not pdf.exists():
        raise RuntimeError(f"{engine} wrote no PDF for {tex.name}: a PDF it includes (an appendix) may be one "
                           f"it can't read. The log is {tex.with_suffix('.log')}")
    labels = pages.read_text(encoding="utf-8", errors="replace").splitlines() if pages.exists() else []
    found = (read_copy_positions if copies else read_positions)(tex.with_suffix(".positions"))
    for suffix in (".aux", ".log", ".out", ".pages", ".positions"):
        tex.with_suffix(suffix).unlink(missing_ok=True)
    return (pdf, labels, found) if positions else (pdf, labels)


def _profile(nb, folder, profile=None) -> dict:
    """The ``worksheet`` table of the notebook's profile (the one its
    ``setup(..., profile=...)`` names, or `profile`), or ``{}``"""
    if profile is None:
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                found = _PROFILE_RE.search(_source(cell))
                if found:
                    profile = found.group(1)
                    break
    if profile is None:
        return {}
    from .._params import find_definition

    try:
        definition, _ = find_definition("profiles", profile, start=folder)
    except Exception:
        return {}
    table = definition.get("worksheet", {}) if isinstance(definition, dict) else {}
    return table if isinstance(table, dict) else {}


def export_worksheet(notebook: str | Path | None = None, output: str | Path | None = None, pdf: bool = True,
                     profile: str | None = None, style: str | dict | None = None, preamble: str | None = None,
                     engine: str | None = None, codes: bool = True, extra: int = 0) -> WorksheetExport:
    r"""Write the worksheet of a solution notebook: ``<name>-Worksheet.tex``,
    its PDF and its page map, ``<name>-Worksheet.json``

    Reads the notebook as saved on disk, so save it first, after running
    it: the answer lines' units and the Given's tables come from its
    outputs.

    For a homework problem with parts (a) and (b), and one sheet more
    for extra work::

        from kilojoule.assignments import export_worksheet
        sheet = export_worksheet("HW 3.2 Cooling a plate.ipynb", extra=1)
        print(sheet.report())    # the files written, and the pages: Statement, (a), (b), Extra 1
        sheet.pdf.name           # 'HW 3.2 Cooling a plate-Worksheet.pdf'

    :param notebook: the solution notebook (default: the notebook this runs
        in)
    :param output: the folder to write in (default: ``Instructor/Rubric/`` for
        a source in a problem folder's layout, else the notebook's)
    :param pdf: compile the PDF (needs a LaTeX engine and pandoc)
    :param profile: the profile whose ``worksheet`` table gives the style and
        preamble (default: the one the notebook's ``setup()`` names)
    :param style: a LaTeX package loaded before kiloJoule's layout, such as
        ``"engrpaper"`` (default: the profile's ``style``, else none)
    :param preamble: LaTeX added to the preamble, such as ``\courseinfo[...]``
        (default: the profile's ``preamble``)
    :param engine: the LaTeX engine (default: the first found of xelatex,
        lualatex and pdflatex)
    :param codes: print each page's QR code (needs TeX's ``qrcode`` package)
    :param extra: how many extra-work sheets to add at the end
    :returns: a :class:`WorksheetExport`
    """
    if notebook is None:
        from ..export import get_notebook_path

        notebook = get_notebook_path()
    source = Path(notebook).resolve()
    nb = json.loads(source.read_bytes().decode("utf-8"))
    folder = Path(output).resolve() if output else worksheet_folder(source)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{source.stem}-Worksheet"
    settings = _profile(nb, source.parent, profile)
    style = settings.get("style") if style is None else style
    preamble = settings.get("preamble", "") if preamble is None else preamble
    if folder != source.parent:
        # raw LaTeX cells name figures relative to the notebook (Instructor/Rubric/ in the layout)
        back = Path(os.path.relpath(source.parent, folder)).as_posix()
        preamble = f"\\graphicspath{{{{{back}/}}}}\n" + (preamble or "")

    # in the layout, Instructor/Rubric/ holds one worksheet: a short name for its figures keeps
    # their paths short (a long title twice could pass Windows' 260 characters)
    short = in_layout(source) and folder == worksheet_folder(source).resolve()
    if short:
        shutil.rmtree(folder / f"{stem}-files", ignore_errors=True)  # one written outside the layout
    title, given, find, parts, warnings, files = worksheet_content(nb, folder, stem, source.name, source.parent,
                                                                   files=WORKSHEET_FILES if short else None)
    tex = folder / f"{stem}.tex"
    latex, key, code_warnings = with_codes(worksheet_latex(title, given, find, parts, style, preamble, extra), codes)
    warnings += code_warnings
    tex.write_text(latex, encoding="utf-8", newline="\n")

    pdf_path, labels, positions = compile_worksheet(tex, engine, positions=True) if pdf else (None, [], {})
    info = {**page_info(parts), **extra_info(extra)}
    pages, page_warnings = page_map(labels or predicted_labels(parts) + extra_labels(extra), info, key, positions)
    warnings += page_warnings
    map_path = folder / f"{stem}.json"
    map_path.write_text(json.dumps({
        "generated_by": GENERATED_BY,
        "notebook": source.name,
        "title": title,
        "key": key,
        "pages": pages,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    warnings += _stale_student(source, pages)
    return WorksheetExport(tex, pdf_path, map_path, pages, parts, warnings, files, key)


def _stale_student(source: Path, pages) -> List[str]:
    """A warning if the student version beside the solution carries
    another page map than `pages` (it places hand work by it)"""
    student = student_path(source) if in_layout(source) else source.parent / "student" / source.name
    if not student.exists():
        return []
    try:
        saved = json.loads(student.read_bytes().decode("utf-8")).get("metadata", {}).get("kilojoule", {})
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []
    carried = saved.get("worksheet", {})
    if carried.get("pages") == pages or carried.get("problem") is not None:
        return []  # current, or an assignment's map (build_assignment's)
    shown = student.relative_to(source.parent).as_posix()
    return [f"{shown} doesn't carry this page map, which it places hand work by: export the "
            "student version again"]
