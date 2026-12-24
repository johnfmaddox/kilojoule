"""Hand work beside the code (roadmap feature 20, step 5, D92)

A student's hand work is the worksheet, annotated on a tablet or printed
and scanned. Its pages are the worksheet's, so the page map says which
part each one belongs to, and :func:`kilojoule.export.export_pdf` and
:func:`kilojoule.export.export_html` place each part's pages just before that
part's heading::

    from kilojoule.export import export_pdf
    export_pdf(handwork="HW3-Worksheet-annotated.pdf")

How the pages are matched to the map, in order:

1. by the hand-work PDF's page labels (``(a)``, ``P1 (b) 1/2``), which an
   annotated copy of the worksheet usually keeps, so pages may be
   missing or out of order; a page labeled ``(b) +1`` (a page the
   student added, as :func:`kilojoule.assignments.sort_scans` labels
   it) goes with the page before it;
2. by position, when it has as many pages as the map, or as many less
   the appendix at its end (a scan handed in without it);
3. otherwise the whole PDF goes at the start, with a warning.

The page map is found in the notebook's metadata (a student version
carries its worksheet's map), else in ``<name>-Worksheet.json`` beside the
notebook, else in an assignment's ``*-Worksheet.json`` in its folder or
the two above it that lists the notebook.

Needs ``pypdf`` (``pip install kilojoule[grading]``); HTML also needs
``pypdfium2`` or poppler's ``pdftoppm`` to turn pages into images.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from ._student import _PART_RE, _headings, _source, statement_cells

#: ``"start"``: before the notebook's first cell
START = "start"
_TOKEN = "KJHANDWORKBLOCK"
_TOKEN_RE = re.compile(rf"^[ \t]*{_TOKEN}(\d+)[ \t]*$", re.M)
#: a page the student added after the page labeled ``base`` (``(b) +1``), or at the start (``+1``)
_ADDED_RE = re.compile(r"^(?:(?P<base>.*) )?\+(?P<n>\d+)$")


@dataclass
class Block:
    """Hand-work pages placed together

    :ivar before: the index of the cell they go before (0 for the start)
    :ivar pages: the hand-work PDF's pages, counting from 0
    :ivar title: their bookmark and caption: ``Hand work (a)``
    :ivar level: the heading level they go under (1 for ``#``)
    """

    before: int
    pages: List[int]
    title: str
    level: int = 1


@dataclass
class Placement:
    """Where a hand-work PDF's pages go in a notebook

    :ivar pdf: the hand-work PDF
    :ivar blocks: its pages, grouped by the cell they go before, in order
    :ivar matched: how pages were matched: ``"labels"``, ``"position"``
        or ``"whole"``
    :ivar warnings: problems to look at
    """

    pdf: Path
    blocks: List[Block]
    matched: str
    warnings: List[str] = field(default_factory=list)


def _pypdf():
    try:
        import pypdf
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Hand work needs the pypdf package: pip install kilojoule[grading]") from e
    return pypdf


# ---------------------------------------------------------------- the map


def _map_lists(data: dict, name: str):
    """``(pages, problem)`` from a page map's JSON, for notebook `name`
    (an assignment's map lists its problems' notebooks)"""
    problem = None
    for entry in data.get("problems", []) or []:
        if entry.get("notebook") and Path(entry["notebook"]).name == name:
            problem = entry.get("number")
    return data.get("pages", []), problem


def find_page_map(notebook: Path, nb: dict, page_map=None):
    """The page map for a notebook's hand work

    :param page_map: a page map's path or its JSON (default: found as the
        module's docstring says)
    :returns: ``(pages, problem, where)``: the map's entries, the
        notebook's problem in an assignment (``None`` for one problem's
        worksheet) and where the map came from; ``([], None, None)`` if
        there's none
    """
    name = notebook.name
    if page_map is not None:
        if isinstance(page_map, (str, Path)):
            data = json.loads(Path(page_map).read_text(encoding="utf-8"))
            where = str(page_map)
        else:
            data, where = page_map, "page_map"
        pages, problem = _map_lists(data, name)
        return pages, data.get("problem", problem), where
    saved = nb.get("metadata", {}).get("kilojoule", {}).get("worksheet")
    if isinstance(saved, dict) and saved.get("pages"):
        return saved["pages"], saved.get("problem"), "the notebook's metadata"
    beside = notebook.with_name(f"{notebook.stem}-Worksheet.json")
    if beside.exists():
        pages, problem = _map_lists(json.loads(beside.read_text(encoding="utf-8")), name)
        return pages, problem, beside.name
    folder = notebook.parent
    for _ in range(3):
        for path in sorted(folder.glob("*-Worksheet.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            pages, problem = _map_lists(data, name)
            if problem is not None:
                return pages, problem, str(path)
        if folder.parent == folder:
            break
        folder = folder.parent
    return [], None, None


# ---------------------------------------------------------- the notebook


def _targets(cells):
    """``(parts, questions)``: the cell index of each part heading, by
    ``(question, label)``, and of each question's first cell"""
    statement = statement_cells(cells)
    parts, questions, number = {}, {}, 0
    for i in range(len(cells)):
        reason = statement.get(i, "")
        if reason in ("title", "question heading"):
            number += 1
            questions.setdefault(number, i)
        if reason.startswith("part "):
            heading = _headings(_source(cells[i]))[0][2]
            match = _PART_RE.match(heading)
            if match:
                parts.setdefault((number or 1, match.group("label")), i)
    return parts, questions


def _level(cells, index) -> int:
    if index >= len(cells):
        return 1
    heads = _headings(_source(cells[index]))
    return heads[0][1] if heads else 1


def place_handwork(notebook, nb: dict, handwork, page_map=None) -> Placement:
    """Where each page of a hand-work PDF goes in a notebook

    :param notebook: the notebook's path (to find its page map)
    :param nb: the notebook's JSON
    :param handwork: the hand-work PDF
    :param page_map: the page map, if not the one found
    :returns: a :class:`Placement`
    """
    pypdf = _pypdf()
    notebook, handwork = Path(notebook), Path(handwork)
    reader = pypdf.PdfReader(str(handwork))
    count = len(reader.pages)
    try:
        labels = list(reader.page_labels)
    except Exception:
        labels = [str(n + 1) for n in range(count)]
    entries, problem, where = find_page_map(notebook, nb, page_map)
    warnings: List[str] = []
    whole = [Block(0, list(range(count)), "Hand work")]
    if not entries:
        warnings.append(f"no page map for {notebook.name}, so all {count} pages of {handwork.name} go at the "
                        "start (export the worksheet, or the student version, again)")
        return Placement(handwork, whole, "whole", warnings)

    map_labels = [e.get("label") for e in entries]
    matched = None
    if labels == map_labels:
        page_entries, matched = list(entries), "position"
    elif labels and all(label in map_labels or _ADDED_RE.match(label) for label in labels):
        page_entries, seen = [], {}
        for label in labels:  # the k-th page labeled (b) 1/2 is the map's k-th
            if label not in map_labels:  # added by the student: with the page before it, as an extra sheet is
                page_entries.append({"label": label, "kind": "extra"})
                continue
            k = seen.get(label, 0)
            seen[label] = k + 1
            same = [e for e in entries if e.get("label") == label]
            page_entries.append(same[min(k, len(same) - 1)])
        matched = "labels"
        missing = [e["label"] for e in entries if e.get("label") not in labels and _ours(e, problem)
                   and e.get("kind") in ("statement", "work")]
        if missing:
            warnings.append(f"{handwork.name} has no page " + ", ".join(missing))
    elif count == len(entries):
        page_entries, matched = list(entries), "position"
    elif count == len(_without_appendix(entries)):
        page_entries, matched = _without_appendix(entries), "position"  # handed in without the appendix
    else:
        warnings.append(f"{handwork.name} has {count} pages and its labels aren't the worksheet's, which has "
                        f"{len(entries)}, so all its pages go at the start")
        return Placement(handwork, whole, "whole", warnings)

    cells = nb.get("cells", [])
    parts, questions = _targets(cells)
    groups: dict = {}
    order: list = []
    last = None  # the block of the page before, or False when that page isn't this notebook's
    for page, entry in enumerate(page_entries):
        kind = entry.get("kind")
        if kind == "extra":  # an extra-work sheet follows the page before it (D119)
            if last is False:
                continue
            if last is not None:
                groups[last].pages.append(page)
                continue
        elif kind == "appendix" or not _ours(entry, problem) or (kind == "cover" and problem not in (None, 1)):
            last = False
            continue
        question, part = entry.get("question"), entry.get("part")
        title = "Hand work"
        if kind == "work" and part is not None and (question or 1, part) in parts:
            before = parts[(question or 1, part)]
            title = f"Hand work ({part})"
        elif kind == "work" and part is None and (question or 1) > 1 and question in questions:
            before = questions[question]
        else:
            before = 0
            if kind == "work":
                warnings.append(f"page {page + 1} ({entry.get('label')}) is for part ({part}), which the notebook "
                                "has no heading for, so it goes at the start")
        if before not in groups:
            groups[before] = Block(before, [], title, _level(cells, before) if before else 1)
            order.append(before)
        groups[before].pages.append(page)
        last = before
    blocks = [groups[b] for b in sorted(order)]
    return Placement(handwork, blocks, matched, warnings)


def _without_appendix(entries) -> list:
    """The map's entries less the appendix pages at its end"""
    end = len(entries)
    while end and entries[end - 1].get("kind") == "appendix":
        end -= 1
    return list(entries[:end])


def _ours(entry, problem) -> bool:
    """Whether a map entry is the notebook's problem's (any, for one
    problem's worksheet)"""
    return problem is None or entry.get("problem") in (None, problem)


def with_placeholders(nb: dict, placement: Placement) -> dict:
    """A copy of `nb` with a Markdown cell holding a placeholder line
    (``KJHANDWORKBLOCK0``) before each block's cell"""
    import copy

    nb = copy.deepcopy(nb)
    cells = nb.setdefault("cells", [])
    for n, block in sorted(enumerate(placement.blocks), key=lambda item: -item[1].before):
        cells.insert(block.before, _cell(nb, n, f"{_TOKEN}{n}"))
    return nb


def _cell(nb: dict, n: int, source: str) -> dict:
    """A Markdown cell, with an id if the notebook's format needs one"""
    cell = {"cell_type": "markdown", "metadata": {}, "source": source}
    if (nb.get("nbformat") or 4, nb.get("nbformat_minor") or 0) >= (4, 5):
        cell["id"] = f"kj-handwork-{n}"
    return cell


# --------------------------------------------------------------------- PDF


def latex_with_handwork(tex: str, placement: Placement, pdf_name: str) -> str:
    """`tex` (nbconvert's, from a notebook with placeholders) with each
    placeholder replaced by ``\\includepdf`` of its pages, bookmarked"""

    def include(pages, command):
        listed = ",".join(str(p + 1) for p in pages)
        return f"\\includepdf[pages={{{listed}}},pagecommand={{\\thispagestyle{{empty}}{command}}}]{{{pdf_name}}}"

    def block(match):
        n = int(match.group(1))
        b = placement.blocks[n]
        level = min(max(b.level, 1), 5)
        # a bookmark of its own, which leaves the section counters alone
        mark = f"\\pdfbookmark[{level}]{{{b.title}}}{{kjhandwork{n}}}"
        latex = include(b.pages[:1], mark)
        if len(b.pages) > 1:
            latex += "\n" + include(b.pages[1:], "")
        return latex

    tex = _TOKEN_RE.sub(block, tex)
    if "\\usepackage{pdfpages}" not in tex:
        # before hyperref, which then makes addtotoc's bookmarks
        anchor = "\\usepackage{hyperref}" if "\\usepackage{hyperref}" in tex else "\\begin{document}"
        tex = tex.replace(anchor, "\\usepackage{pdfpages}\n" + anchor, 1)
    return tex


# -------------------------------------------------------------------- HTML


def page_images(pdf: Path, pages: List[int], dpi: int = 110) -> List[bytes]:
    """`pages` of `pdf` (from 0) as JPEG images (PNG without Pillow), by
    pypdfium2 if it's installed, else ``pdftoppm`` (poppler's or xpdf's)"""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None
    if pdfium is not None:
        import io

        document = pdfium.PdfDocument(str(pdf))
        images = []
        for p in pages:
            image = document[p].render(scale=dpi / 72).to_pil().convert("RGB")
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            images.append(buffer.getvalue())
        return images
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm is None:
        raise RuntimeError("Hand work in HTML needs pypdfium2 (pip install pypdfium2) or poppler's pdftoppm "
                           "to turn its pages into images.")
    images = []
    with tempfile.TemporaryDirectory() as tmp:
        for p in pages:
            folder = Path(tmp) / f"page{p}"
            folder.mkdir()
            # -png in poppler's and xpdf's (TeX Live's) alike; they name the file differently
            subprocess.run([pdftoppm, "-png", "-r", str(dpi), "-f", str(p + 1), "-l", str(p + 1), str(pdf),
                            str(folder / "page")], check=True, capture_output=True)
            images.append(_jpeg(next(folder.glob("*.png")).read_bytes()))
    return images


def _jpeg(png: bytes) -> bytes:
    """A page image as JPEG, which is much smaller for a scan (as it is
    without Pillow)"""
    try:
        import io

        from PIL import Image
    except ImportError:
        return png
    buffer = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def html_cells(nb: dict, placement: Placement, dpi: int = 110) -> dict:
    """A copy of `nb` with a Markdown cell before each block's cell showing
    its pages as images"""
    import copy

    nb = copy.deepcopy(nb)
    cells = nb.setdefault("cells", [])
    for n, block in sorted(enumerate(placement.blocks), key=lambda item: -item[1].before):
        images = page_images(placement.pdf, block.pages, dpi)
        html = [f'<div class="kj-handwork">\n\n<p><strong>{block.title}</strong></p>\n']
        for page, data in zip(block.pages, images):
            mime = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
            html.append(f'<img src="data:{mime};base64,{base64.b64encode(data).decode("ascii")}" '
                        f'alt="{block.title}, page {page + 1}" '
                        'style="width: 100%; max-width: 8.5in; border: 1px solid #ccc; margin: 0.5em 0;">\n')
        html.append("\n</div>")
        cells.insert(block.before, _cell(nb, n, "\n".join(html)))
    return nb


def report(placement: Placement) -> List[str]:
    """What went where, as lines"""
    lines = []
    for block in placement.blocks:
        pages = ", ".join(str(p + 1) for p in block.pages)
        lines.append(f"{block.title}: page{'s' if len(block.pages) > 1 else ''} {pages}")
    return lines
