"""Scanned worksheets sorted by their QR codes (roadmap feature 20, step 8, D121)

Each worksheet page has a QR code, ``KJ1/<key>/<page>``, naming the
worksheet (its key, in the page map) and the page; an extra-work sheet
has ``KJ1X/<key>``. :func:`sort_scans` reads them from scanned PDFs and
writes each student's pages in the map's order, labeled with the map's
page labels, so hand work placement (``export_pdf(handwork=...)``)
takes the result as it is::

    from kilojoule.assignments import sort_scans
    result = sort_scans("Scans/HW3 Doe.pdf", maps="HW3-Worksheet.json")
    print(result.report())

    python -m kilojoule.assignments scan Scans/*.pdf --map Homework/
    python -m kilojoule.assignments scan stack.pdf --map HW3-Worksheet.json --stack

How the pages are sorted:

- **One scan, one student**, unless ``stack=True``: then a scan is a
  class's stack, each student's pages together, and a new student
  starts where a page comes again (or where the worksheet changes).
- **Pages the student added** (an extra-work sheet, a plain sheet, a
  page with no code read) follow the coded page before them, labeled
  after it: ``(b) +1``. A page scanned twice in one student's scan is
  kept, as an added page after the first.
- **A page whose code didn't read** is taken for the missing page when
  it fills a gap exactly (pages 3 and 5 read, one page between, page 4
  missing), and listed as guessed.
- **Turned pages** are turned upright, from the code's direction.
- **Blank pages** (the backs of a two-sided scan) are left out and
  listed.

Needs ``zxing-cpp`` and ``pypdf`` (``pip install kilojoule[scan]``), and
``pypdfium2`` or poppler's ``pdftoppm`` to render the pages.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Union

from ._worksheet import CODE_VERSION

#: a page code, ``KJ1/<key>/<page>``, or an extra-work sheet's, ``KJ1X/<key>``
_CODE_RE = re.compile(rf"^{CODE_VERSION}(?P<extra>X)?/(?P<key>[A-Z2-7]{{6}})(?:/(?P<page>\d+))?$")
#: kinds of map page a student is expected to hand in
_EXPECTED = ("cover", "statement", "work")

PathLike = Union[str, Path]
#: the report :func:`sort_scans` writes beside the sorted PDFs
REPORT = "scan-report.txt"


# ------------------------------------------------------------------ results


@dataclass
class ScanPage:
    """One page of a scanned PDF

    ``kind`` is ``page`` (its page code read), ``extra`` (an extra-work
    sheet's code), ``none`` (no code read) or ``blank``. ``number`` is
    the page's number in the map: read from its code, or guessed when
    ``guessed``.
    """

    file: Path
    index: int  # from 0, in its file
    kind: str
    key: Optional[str] = None
    number: Optional[int] = None
    rotation: int = 0
    guessed: bool = False
    label: Optional[str] = None
    added: bool = False  # follows the coded page before it

    def where(self) -> str:
        return f"{self.file.name} p. {self.index + 1}"


@dataclass
class SortedScan:
    """One student's pages, in the map's order"""

    path: Optional[Path]
    key: Optional[str]
    map: Optional[str]  # where the map came from
    pages: List[ScanPage]
    missing: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class ScanSort:
    """What :func:`sort_scans` did"""

    sorted: List[SortedScan]
    blank: List[ScanPage] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    written: bool = True

    def report(self) -> str:
        lines = []
        for s in self.sorted:
            name = s.path.name if s.path else "(not written)"
            added = sum(p.added for p in s.pages)
            what = f"{len(s.pages)} pages" + (f", {added} added" if added else "")
            sources = sorted({p.file.name for p in s.pages})
            lines.append(f"{name}: {what}, from {', '.join(sources)}" + (f" (key {s.key})" if s.key else ""))
            if s.missing:
                lines.append(f"  missing: {', '.join(s.missing)}")
            for p in s.pages:
                if p.guessed:
                    lines.append(f"  guessed: {p.where()} is {p.label} (its code didn't read; check it)")
                elif p.added and p.kind == "none":
                    lines.append(f"  added: {p.where()} as {p.label} (no code; a page of the student's, "
                                 "or a code that didn't read)")
                elif p.kind == "extra":
                    lines.append(f"  extra sheet: {p.where()} as {p.label} (check the part written on it)")
                elif p.added and p.kind == "page":
                    lines.append(f"  again: {p.where()} as {p.label} (that page was scanned twice)")
            for w in s.warnings:
                lines.append(f"  warning: {w}")
        if self.blank:
            lines.append(f"left out as blank: {', '.join(p.where() for p in self.blank)}")
        lines.extend(f"warning: {w}" for w in self.warnings)
        return "\n".join(lines)


# --------------------------------------------------------------- the maps


def _map_data(path: Path) -> Optional[dict]:
    """A page map from its JSON, or from a student version's metadata"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if path.suffix == ".ipynb":
        data = data.get("metadata", {}).get("kilojoule", {}).get("worksheet")
    return data if isinstance(data, dict) and data.get("key") and data.get("pages") else None


def load_maps(maps) -> Dict[str, tuple]:
    """The page maps in `maps`, by key: ``{key: (pages, where)}``

    :param maps: a page map's path (``<name>-Worksheet.json``), a student
        version (``.ipynb``, which carries its map), a folder (searched
        for ``*-Worksheet.json`` below it), or a list of these
    """
    if isinstance(maps, (str, Path)):
        maps = [maps]
    found: Dict[str, tuple] = {}
    for item in maps:
        item = Path(item)
        paths = sorted(item.rglob("*-Worksheet.json")) if item.is_dir() else [item]
        for path in paths:
            data = _map_data(path)
            if data is not None:
                found.setdefault(data["key"], (data["pages"], str(path)))
    return found


# --------------------------------------------------------------- reading


def _deps():
    try:
        import pypdf
        import zxingcpp
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Reading scans needs zxing-cpp and pypdf: pip install kilojoule[scan]") from e
    return pypdf, zxingcpp


def _render(pdf: Path, dpi: int, pages: Optional[Sequence[int]] = None) -> Iterator:
    """The pages of `pdf` (all, or `pages`, from 0) as grayscale PIL
    images, by pypdfium2 if it's installed, else ``pdftoppm``"""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None
    if pdfium is not None:
        document = pdfium.PdfDocument(str(pdf))
        try:
            for p in range(len(document)) if pages is None else pages:
                yield document[p].render(scale=dpi / 72, grayscale=True).to_pil().convert("L")
        finally:
            document.close()
        return
    from PIL import Image

    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm is None:
        raise RuntimeError("Reading scans needs pypdfium2 (pip install pypdfium2) or poppler's pdftoppm "
                           "to render their pages.")
    with tempfile.TemporaryDirectory() as tmp:
        ranges = [(None, None)] if pages is None else [(p + 1, p + 1) for p in pages]
        for first, last in ranges:
            folder = Path(tmp) / f"r{first}"
            folder.mkdir()
            command = [pdftoppm, "-gray", "-png", "-r", str(dpi)]
            if first is not None:
                command += ["-f", str(first), "-l", str(last)]
            subprocess.run(command + [str(pdf), str(folder / "page")], check=True, capture_output=True)
            # poppler and xpdf (TeX Live's) number the files differently; both sort by page
            for png in sorted(folder.glob("*.png"), key=lambda f: int(re.findall(r"\d+", f.stem)[-1])):
                with Image.open(png) as image:
                    yield image.convert("L")


def _codes(image, zxingcpp, denoise: bool = False) -> list:
    """The kiloJoule codes on a page image: ``[(match, rotation)]``"""
    found = []
    for barcode in zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.QRCode, try_denoise=denoise):
        match = _CODE_RE.match(barcode.text.strip())
        if match:
            found.append((match, int(round(barcode.rotation / 90.0)) * 90 % 360))
    return found


def _ink(image) -> float:
    """The share of an image's inner area (less 4% each side) that's dark"""
    import numpy as np

    pixels = np.asarray(image)
    h, w = pixels.shape[:2]
    inner = pixels[int(0.04 * h):int(0.96 * h), int(0.04 * w):int(0.96 * w)]
    return float((inner < 128).mean()) if inner.size else 0.0


def read_scan(pdf: PathLike, dpi: int = 200, blank: float = 0.0002) -> List[ScanPage]:
    """The pages of a scanned PDF, with the codes read from them

    A page with no code read is read again at 300 dpi; one that still
    has none is ``blank`` if less than `blank` of it is dark.
    """
    _, zxingcpp = _deps()
    pdf = Path(pdf)
    pages, again = [], []
    for index, image in enumerate(_render(pdf, dpi)):
        codes = _codes(image, zxingcpp)
        pages.append(_page(pdf, index, codes))
        if not codes:
            again.append((index, _ink(image)))
    retry = [i for i, ink in again if ink >= blank]
    if retry and dpi < 300:
        for index, image in zip(retry, _render(pdf, 300, retry)):
            codes = _codes(image, zxingcpp, denoise=True)
            if codes:
                pages[index] = _page(pdf, index, codes)
    for index, ink in again:
        if pages[index].kind == "none" and ink < blank:
            pages[index].kind = "blank"
    return pages


def _page(pdf: Path, index: int, codes: list) -> ScanPage:
    """A page from the codes read on it (a page code before an
    extra-work sheet's)"""
    codes = sorted(codes, key=lambda c: c[0].group("extra") is not None)
    if not codes:
        return ScanPage(pdf, index, "none")
    match, rotation = codes[0]
    if match.group("extra"):
        return ScanPage(pdf, index, "extra", match.group("key"), rotation=rotation)
    if match.group("page") is None:
        return ScanPage(pdf, index, "none", rotation=rotation)
    return ScanPage(pdf, index, "page", match.group("key"), int(match.group("page")), rotation)


# ---------------------------------------------------------------- sorting


def _groups(pages: List[ScanPage], stack: bool) -> List[List[ScanPage]]:
    """The scan's pages split by student: where the worksheet changes,
    and in a stack where a page comes again

    The pages with no code read just before the split go with the next
    student when they're as many as that student's pages before the
    page that split it (their first page's code didn't read).
    """
    groups: List[List[ScanPage]] = []
    current: List[ScanPage] = []
    key, seen = None, set()
    for page in pages:
        if page.kind == "blank":
            continue
        if page.key is not None:
            if (key is not None and page.key != key) or (stack and page.number in seen):
                unread = 0
                while unread < len(current) and current[-1 - unread].kind == "none":
                    unread += 1
                moved = current[len(current) - unread:] if unread and page.number == unread + 1 else []
                if len(moved) < len(current):
                    groups.append(current[:len(current) - len(moved)])
                current, seen = list(moved), set()
            key = page.key
            if page.number is not None:
                seen.add(page.number)
        current.append(page)
    if current:
        groups.append(current)
    return groups


def _guess(group: List[ScanPage], entries: dict) -> None:
    """Number the pages with no code read where they fill a gap exactly:
    between pages n and m, m − n − 1 of them and those pages missing; at
    the start, before page m; at the end, the map's next statement or
    work pages"""
    present = {p.number for p in group if p.kind == "page"}
    i = 0
    while i < len(group):
        if group[i].kind != "none":
            i += 1
            continue
        j = i
        while j < len(group) and group[j].kind == "none":
            j += 1
        before = next((p.number for p in reversed(group[:i]) if p.kind == "page"), 0)
        after = next((p.number for p in group[j:] if p.kind == "page"), None)
        run = j - i
        numbers = list(range(before + 1, before + 1 + run))
        fits = (after is not None and after - before - 1 == run) or (
            after is None and all(entries.get(n, {}).get("kind") in _EXPECTED for n in numbers))
        if fits and run and not present & set(numbers) and (before or after is not None):
            for page, n in zip(group[i:j], numbers):
                page.number, page.guessed = n, True
        i = j


def _turn(group: List[ScanPage]) -> None:
    """Turn the pages with no code read like the coded pages on both sides
    of them when those agree, else like most of the group's"""
    from collections import Counter

    read = [i for i, p in enumerate(group) if p.kind in ("page", "extra")]
    common = Counter(group[i].rotation for i in read).most_common(1)
    common = common[0][0] if common else 0
    for i, page in enumerate(group):
        if page.kind in ("page", "extra"):
            continue
        before = next((group[k].rotation for k in reversed(read) if k < i), None)
        after = next((group[k].rotation for k in read if k > i), None)
        sides = {r for r in (before, after) if r is not None}
        page.rotation = sides.pop() if len(sides) == 1 else common


def _arrange(group: List[ScanPage], entries: dict, stack: bool) -> tuple:
    """The group's pages in the map's order, labeled, and the map's pages
    it's missing"""
    _guess(group, entries)
    numbered: Dict[int, ScanPage] = {}
    after: Dict[int, List[ScanPage]] = {}
    _turn(group)
    anchor = 0
    for page in group:
        if page.number is not None and page.number not in numbered:
            numbered[page.number] = page
            anchor = page.number
            continue
        page.added = True
        after.setdefault(anchor, []).append(page)
    order: List[ScanPage] = []
    for number in [0] + sorted(numbered):
        if number:
            page = numbered[number]
            page.label = entries.get(number, {}).get("label") or f"Page {number}"
            order.append(page)
        base = numbered[number].label + " " if number else ""
        for k, page in enumerate(after.get(number, []), start=1):
            page.label = f"{base}+{k}"
            order.append(page)
    missing = [e["label"] for n, e in sorted(entries.items())
               if e.get("kind") in _EXPECTED and n not in numbered]
    return order, missing


def _write(pages: List[ScanPage], path: Path, pypdf, readers: dict) -> None:
    writer = pypdf.PdfWriter()
    for i, page in enumerate(pages):
        if page.file not in readers:
            readers[page.file] = pypdf.PdfReader(str(page.file))
        reader = readers[page.file]
        out = writer.add_page(reader.pages[page.index])
        if page.rotation:
            out.rotate(-page.rotation % 360)
        writer.set_page_label(i, i, prefix=page.label)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer.write(f)


def sort_scans(scans, maps, output: Optional[PathLike] = None, stack: bool = False, dpi: int = 200,
               blank: float = 0.0002, write: bool = True) -> ScanSort:
    """Sort scanned worksheets by their QR codes, one PDF per student

    :param scans: a scanned PDF, or a list of them
    :param maps: the worksheets' page maps: a ``-Worksheet.json``, a
        student version, a folder searched for maps, or a list of these
        (see :func:`load_maps`)
    :param output: the folder to write in (default: ``sorted`` beside the
        first scan); each student's PDF is named after their scan, with
        ``-01``, ``-02`` … for a stack, and the report is written beside
        them (``scan-report.txt``)
    :param stack: each scan is a stack of several students' worksheets,
        each student's pages together (default: one student's)
    :param dpi: the resolution the codes are read at (300 for pages that
        don't read)
    :param blank: the share of a page's area that may be dark for it to
        be left out as blank (when it has no code)
    :param write: ``False`` reads and sorts, but writes nothing
    :returns: a :class:`ScanSort`
    """
    pypdf, _ = _deps()
    scans = [Path(scans)] if isinstance(scans, (str, Path)) else [Path(s) for s in scans]
    if not scans:
        raise ValueError("no scans to sort")
    known = load_maps(maps)
    if not known:
        raise ValueError(f"no page maps with QR keys in {maps}: export the worksheets again")
    output = Path(output) if output is not None else scans[0].parent / "sorted"
    result = ScanSort([], written=write)
    inputs = {s.resolve() for s in scans}
    names: set = set()
    readers: dict = {}
    for scan in scans:
        pages = read_scan(scan, dpi=dpi, blank=blank)
        result.blank.extend(p for p in pages if p.kind == "blank")
        groups = _groups(pages, stack)
        if not groups:
            result.warnings.append(f"{scan.name}: every page is blank")
            continue
        for g, group in enumerate(groups, start=1):
            key = next((p.key for p in group if p.key), None)
            entry = known.get(key)
            warnings = []
            if entry is None:
                order, missing, where = list(group), [], None
                for k, page in enumerate(order, start=1):
                    page.added, page.label = True, f"+{k}"
                warnings.append("no code read on any page, so its pages are as scanned" if key is None else
                                f"worksheet {key} isn't among the maps given, so its pages are as scanned")
            else:
                pages_map, where = entry
                order, missing = _arrange(group, {e["page"]: e for e in pages_map}, stack)
            stem = scan.stem if not stack and len(groups) == 1 else f"{scan.stem}-{g:02d}"
            name = stem
            n = 2
            while name.lower() in names:
                name, n = f"{stem}-{n}", n + 1
            names.add(name.lower())
            path = output / f"{name}.pdf"
            if path.resolve() in inputs:
                raise ValueError(f"{path} is one of the scans; write somewhere else (output=)")
            if write:
                _write(order, path, pypdf, readers)
            result.sorted.append(SortedScan(path if write else None, key, where, order, missing, warnings))
    if write and result.sorted:
        (output / REPORT).write_text(result.report() + "\n", encoding="utf-8")
    return result


def _scan_files(paths: Iterable[Path]) -> List[Path]:
    """The PDFs among `paths`, a folder standing for the PDFs in it"""
    out = []
    for path in paths:
        out.extend(sorted(path.glob("*.pdf")) if path.is_dir() else [path])
    return out
