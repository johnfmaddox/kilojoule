"""Scanned worksheets sorted by their QR codes

Each worksheet page has a QR code, ``KJ1/<key>/<page>``, naming the
worksheet (its key, in the page map) and the page; an extra-work sheet
has ``KJ1X/<key>``. :func:`sort_scans` reads them from scanned PDFs and
writes each student's pages in the map's order, labeled with the map's
page labels, so hand work placement (``export_pdf(handwork=...)``)
takes the result as it is::

    from kilojoule.assignments import sort_scans
    result = sort_scans("Scans/HW3 Doe.pdf", maps="HW3-Worksheet.json")
    print(result.report())

    kilojoule assignments scan Scans/*.pdf --map Homework/
    kilojoule assignments scan stack.pdf --map HW3-Worksheet.json --stack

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
- **Pages parts share** (``space=1/2``) are cut between
  the parts, each piece reaching 4 mm past the cut and labeled with its
  part's label (``(a)``), so hand work placement puts each before its
  part. The cut is placed by the page code's corners, which say how the
  page was scaled, shifted and turned in the scan. A shared page whose
  code didn't read is kept whole, for hand work placement to cut by the
  map alone.
- **Blank pages** (the backs of a two-sided scan) are left out and
  listed.
- **Numbered copies**: when the pages have copy codes,
  ``KJ1C/<key>/<number>``, every scan is one stack in any order, sorted
  by copy into ``<number>.pdf``. A page whose copy code didn't read goes
  with the pages scanned next to it. A copy with other versions or
  problems than the worksheet's is sorted by its own
  page list, from the map. The covers, where students wrote
  their names, go into ``covers.pdf`` instead, with ``covers.csv`` for
  the names to be typed in: keep both where you keep student records.

Needs ``zxing-cpp`` and ``pypdf`` (``pip install kilojoule[scan]``), and
``pypdfium2`` or poppler's ``pdftoppm`` to render the pages.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Union

from ._copies import valid_copy_number
from ._handwork import OVERLAP, crop, page_box, part_regions
from ._worksheet import CODE_VERSION

#: a page code, ``KJ1/<key>/<page>``, an extra-work sheet's, ``KJ1X/<key>``,
#: or a numbered copy's, ``KJ1C/<key>/<number>``
_CODE_RE = re.compile(rf"^{CODE_VERSION}(?P<kind>[XC])?/(?P<key>[A-Z2-7]{{6}})(?:/(?P<page>\d+))?$")
#: the files sort_scans writes for numbered copies' covers
COVERS = "covers.pdf"
COVERS_LIST = "covers.csv"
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
    ``guessed``. ``copy`` is a numbered copy's number, and ``copy_from``
    how it was found: ``code``, or ``neighbors`` when its copy code
    didn't read (``bad`` holds a copy code that failed its check).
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
    copy: Optional[str] = None
    copy_from: Optional[str] = None
    bad: Optional[str] = None
    #: its page code's corners (top left, top right, bottom right, bottom
    #: left of the code), in points from the page's top left as shown
    corners: Optional[list] = None
    #: a part's piece of a shared page: ``(left, top, right, bottom)``, in
    #: points as shown
    piece: Optional[tuple] = None
    #: a shared page kept whole: its code's corners didn't say where to cut
    uncut: bool = False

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
    copy: Optional[str] = None
    cover: Optional[ScanPage] = None


@dataclass
class ScanSort:
    """What :func:`sort_scans` did

    With numbered copies, ``covers`` and ``covers_list`` are the covers'
    PDF and the list of copy numbers for their names, and ``unscanned``
    the copies printed (in the map) but not in the scans.
    """

    sorted: List[SortedScan]
    blank: List[ScanPage] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    written: bool = True
    covers: Optional[Path] = None
    covers_list: Optional[Path] = None
    unscanned: List[str] = field(default_factory=list)

    def report(self) -> str:
        lines = []
        for s in self.sorted:
            name = s.path.name if s.path else "(not written)"
            added = sum(p.added for p in s.pages)
            pieces = sum(p.piece is not None for p in s.pages)
            scanned = len({(p.file, p.index) for p in s.pages})
            what = f"{scanned} pages" + (f", {added} added" if added else "") + (
                f", shared pages cut into {pieces} pieces" if pieces else "")
            sources = sorted({p.file.name for p in s.pages})
            lines.append(f"{name}: {what}, from {', '.join(sources)}" + (f" (key {s.key})" if s.key else ""))
            if s.missing:
                lines.append(f"  missing: {', '.join(s.missing)}")
            for p in ([s.cover] if s.cover else []) + s.pages:
                what = "the cover" if p is s.cover else p.label
                if p.guessed:
                    lines.append(f"  guessed: {p.where()} is {what} (its code didn't read; check it)")
                elif p.added and p.kind == "none":
                    lines.append(f"  added: {p.where()} as {p.label} (no code; a page of the student's, "
                                 "or a code that didn't read)")
                elif p.kind == "extra":
                    lines.append(f"  extra sheet: {p.where()} as {p.label} (check the part written on it)")
                elif p.added and p.kind == "page":
                    lines.append(f"  again: {p.where()} as {p.label} (that page was scanned twice)")
                if p.uncut:
                    lines.append(f"  not cut: {p.where()} ({p.label}) is kept whole, as its code didn't read; "
                                 "hand work placement cuts it where the map says")
                if p.copy_from == "neighbors":
                    bad = f" (it read {p.bad}, which fails its check)" if p.bad else ""
                    lines.append(f"  copy: {what} ({p.where()}) is taken for copy {p.copy} from the pages "
                                 f"scanned next to it{bad}; check the number at its top right")
            if s.copy and s.cover is None:
                lines.append("  no cover")
            for w in s.warnings:
                lines.append(f"  warning: {w}")
        if self.covers or self.covers_list:
            names = [f.name for f in (self.covers, self.covers_list) if f]
            lines.append(f"covers: {' and '.join(names)}, {sum(s.cover is not None for s in self.sorted)} covers: "
                         "type the names into the list, and keep both where you keep student records, out of "
                         "grading packets")
        if self.unscanned:
            lines.append(f"copies printed but not scanned: {len(self.unscanned)} ({', '.join(self.unscanned)})")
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


class PageMap(NamedTuple):
    """A worksheet's page map, as :func:`load_maps` finds it"""

    pages: List[dict]
    where: str
    copies: List[str]
    #: a copy's own pages, where they aren't `pages` (versions, drawn problems)
    copy_pages: Dict[str, List[dict]] = {}

    def pages_of(self, copy: Optional[str]) -> List[dict]:
        """The pages of numbered copy `copy`"""
        return self.copy_pages.get(copy, self.pages)


def load_maps(maps: Path | list[Path]) -> Dict[str, PageMap]:
    """The page maps in `maps`, by key: ``{key: PageMap(pages, where, copies, copy_pages)}``

    :param maps: a page map's path (``<name>-Worksheet.json``), a student
        version (``.ipynb``, which carries its map), a folder (searched
        for ``*-Worksheet.json`` below it), or a list of these
    """
    if isinstance(maps, (str, Path)):
        maps = [maps]
    found: Dict[str, PageMap] = {}
    for item in maps:
        item = Path(item)
        paths = sorted(item.rglob("*-Worksheet.json")) if item.is_dir() else [item]
        for path in paths:
            data = _map_data(path)
            if data is not None:
                lists = data.get("page_lists") or []
                own = {copy: lists[hand["pages"]] for copy, hand in (data.get("dealt") or {}).items()
                       if hand.get("pages") is not None and hand["pages"] < len(lists)}
                found.setdefault(data["key"], PageMap(data["pages"], str(path), list(data.get("copies") or []), own))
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
    """The kiloJoule codes on a page image: ``[(match, rotation,
    corners)]``, the corners in pixels (the code's top left, top right,
    bottom right and bottom left, however it's turned)"""
    found = []
    for barcode in zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.QRCode, try_denoise=denoise):
        match = _CODE_RE.match(barcode.text.strip())
        if match:
            at = barcode.position
            corners = [(float(c.x), float(c.y)) for c in (at.top_left, at.top_right, at.bottom_right, at.bottom_left)]
            found.append((match, int(round(barcode.rotation / 90.0)) * 90 % 360, corners))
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
        pages.append(_page(pdf, index, codes, dpi))
        if not codes:
            again.append((index, _ink(image)))
    retry = [i for i, ink in again if ink >= blank]
    if retry and dpi < 300:
        for index, image in zip(retry, _render(pdf, 300, retry)):
            codes = _codes(image, zxingcpp, denoise=True)
            if codes:
                pages[index] = _page(pdf, index, codes, 300)
    for index, ink in again:
        if pages[index].kind == "none" and ink < blank:
            pages[index].kind = "blank"
    return pages


def _page(pdf: Path, index: int, codes: list, dpi: float = 200) -> ScanPage:
    """A page from the codes read on it (at `dpi`): its page code (or
    extra-work sheet's) and its copy code"""
    page = ScanPage(pdf, index, "none")
    for match, rotation, corners in codes:
        kind, key, number = match.group("kind"), match.group("key"), match.group("page")
        if kind == "C":
            if number is not None and valid_copy_number(number):
                page.copy, page.copy_from = number, "code"
            else:
                page.bad = number
            page.key = page.key or key
            page.rotation = rotation
        elif page.kind == "none" and (kind == "X" or number is not None):
            page.kind, page.key, page.rotation = ("extra" if kind == "X" else "page"), key, rotation
            page.number = None if kind == "X" else int(number)
            page.corners = [(x * 72 / dpi, y * 72 / dpi) for x, y in corners]
    if page.kind == "none" and page.copy is None:
        page.key = None
    return page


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

    read = [i for i, p in enumerate(group) if p.kind in ("page", "extra") or p.copy_from == "code"]
    common = Counter(group[i].rotation for i in read).most_common(1)
    common = common[0][0] if common else 0
    for i, page in enumerate(group):
        if i in read:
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
    return _cut_shared(order, entries), missing


def _cut_shared(order: List[ScanPage], entries: dict) -> List[ScanPage]:
    """`order` with each shared page (``space=``) cut into its parts'
    pieces, where its code's corners say"""
    cut = []
    for page in order:
        entry = None if page.added else entries.get(page.number)
        if not entry or not entry.get("parts"):
            cut.append(page)
            continue
        pieces = scan_pieces(page.corners, entry)
        if pieces is None:
            page.uncut = True
            cut.append(page)
            continue
        cut.extend(replace(page, label=part["label"], piece=piece) for part, piece in pieces)
    return cut


def _similarity(ours, theirs):
    """The turn, scale and shift taking points `ours` to `theirs`, by
    least squares, as a function of ``(x, y)``; ``None`` if the points
    don't fit one (a scale far from 1, or corners out of place)"""
    import numpy as np

    rows, values = [], []
    for (u, v), (x, y) in zip(ours, theirs):
        rows += [[u, -v, 1, 0], [v, u, 0, 1]]
        values += [x, y]
    a, b, tx, ty = np.linalg.lstsq(np.array(rows, float), np.array(values, float), rcond=None)[0]
    scale = float(np.hypot(a, b))
    if not 0.25 < scale < 4:
        return None
    error = max(float(np.hypot(a * u - b * v + tx - x, b * u + a * v + ty - y)) for (u, v), (x, y) in zip(ours, theirs))
    size = max(float(np.hypot(ours[0][0] - ours[2][0], ours[0][1] - ours[2][1])), 1.0)
    if error > 0.1 * size * scale:
        return None
    return lambda u, v: (float(a * u - b * v + tx), float(b * u + a * v + ty))


def scan_pieces(corners: list[tuple[float, float]] | None, entry: dict,
                overlap: float = OVERLAP) -> list[tuple[dict, tuple]] | None:
    """Where a scanned shared page's parts are: ``[(part, (left, top,
    right, bottom))]``, in points on the page as shown, from its page
    code's `corners` (points as shown) and where the map puts the code
    and the parts; ``None`` if they don't say"""
    qr, paper = entry.get("qr"), entry.get("paper")
    if not corners or not qr or not paper or len(corners) != 4:
        return None
    x, y, size = qr
    fit = _similarity([(x, y), (x + size, y), (x + size, y + size), (x, y + size)], corners)
    if fit is None:
        return None
    width, height = paper
    pieces = []
    for part, top, bottom in part_regions(entry, overlap):
        points = [fit(u, v) for u in (0.0, width) for v in (top * height, bottom * height)]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        pieces.append((part, (min(xs), min(ys), max(xs), max(ys))))
    return pieces


def _write(pages: List[ScanPage], path: Path, pypdf, readers: dict) -> None:
    writer = pypdf.PdfWriter()
    for i, page in enumerate(pages):
        if page.file not in readers:
            readers[page.file] = pypdf.PdfReader(str(page.file))
        reader = readers[page.file]
        out = writer.add_page(reader.pages[page.index])
        if page.piece is not None:  # before it's turned: the piece is where the page shows it
            crop(out, page_box(out, *page.piece))
        if page.rotation:
            out.rotate(-page.rotation % 360)
        writer.set_page_label(i, i, prefix=page.label)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer.write(f)


def sort_scans(scans: PathLike | Sequence[PathLike], maps: Any, output: Optional[PathLike] = None, stack: bool = False,
               dpi: int = 200, blank: float = 0.0002, write: bool = True) -> ScanSort:
    """Sort scanned worksheets by their QR codes, one PDF per student::

        from kilojoule.assignments import sort_scans
        result = sort_scans(["Scans/Doe, Jane.pdf", "Scans/Roe, Rick.pdf"], maps="HW 3-Worksheet.json")
        print(result.report())    # each student's PDF, in Scans/sorted, with its pages missing, added or guessed

    :param scans: a scanned PDF, or a list of them
    :param maps: the worksheets' page maps: a ``-Worksheet.json``, a student
        version, a folder searched for maps, or a list of these (see
        :func:`load_maps`)
    :param output: the folder to write in (default: ``sorted`` beside the
        first scan); each student's PDF is named after their scan, with
        ``-01``, ``-02`` … for a stack, and the report is written beside them
        (``scan-report.txt``)
    :param stack: each scan is a stack of several students' worksheets, each
        student's pages together (default: one student's)
    :param dpi: the resolution the codes are read at (300 for pages that don't
        read)
    :param blank: the share of a page's area that may be dark for it to be
        left out as blank (when it has no code)
    :param write: ``False`` reads and sorts, but writes nothing
    :returns: what it did: each student's pages, and the pages it couldn't
        place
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
    scanned = [(scan, read_scan(scan, dpi=dpi, blank=blank)) for scan in scans]
    for _, pages in scanned:
        result.blank.extend(p for p in pages if p.kind == "blank")
    if any(p.copy for _, pages in scanned for p in pages):
        _sort_copies(scanned, known, output, write, inputs, result, pypdf, readers)
        if write and result.sorted:
            (output / REPORT).write_text(result.report() + "\n", encoding="utf-8")
        return result
    for scan, pages in scanned:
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
                order, missing = _arrange(group, {e["page"]: e for e in entry.pages}, stack)
                where = entry.where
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


def _neighbor_copies(pages: List[ScanPage], has: set) -> None:
    """Give the pages of a scan whose copy code didn't read the copy of
    a page scanned next to them: the one before (an added page follows
    the page before it), unless that copy has this page already and the
    one after doesn't (a copy's first page after the last copy's)"""
    for i, page in enumerate(pages):
        if page.copy is not None:
            continue
        before = next((q for q in reversed(pages[:i]) if q.copy_from == "code"), None)
        after = next((q for q in pages[i + 1:] if q.copy_from == "code"), None)
        near = before or after
        if before and after and before.copy != after.copy and page.number is not None:
            if (before.copy, page.number) in has and (after.copy, page.number) not in has:
                near = after
        if near is not None:
            page.copy, page.copy_from = near.copy, "neighbors"
            page.key = page.key or near.key


def _sort_copies(scanned, known, output: Path, write: bool, inputs: set, result: ScanSort, pypdf,
                 readers: dict) -> None:
    """Sort numbered copies: every scan's pages together, by
    copy, each copy's in its map's order, the covers apart"""
    import csv

    has = {(p.copy, p.number) for _, pages in scanned for p in pages if p.copy_from == "code" and p.number}
    groups: Dict[tuple, List[ScanPage]] = {}
    lost: List[ScanPage] = []
    for _, pages in scanned:
        pages = [p for p in pages if p.kind != "blank"]
        _neighbor_copies(pages, has)
        for page in pages:
            if page.copy is None:
                lost.append(page)
            else:
                groups.setdefault((page.key, page.copy), []).append(page)
    covers: List[ScanPage] = []
    printed: Dict[str, List[str]] = {}
    for (key, copy), group in sorted(groups.items(), key=lambda item: (item[0][0] or "", item[0][1])):
        entry = known.get(key)
        warnings: List[str] = []
        if entry is None:
            for k, page in enumerate(group, start=1):
                page.added, page.label = True, f"+{k}"
            order, missing, where, cover = group, [], None, None
            warnings.append(f"worksheet {key} isn't among the maps given, so its pages are as scanned")
        else:
            entries = {e["page"]: e for e in entry.pages_of(copy)}
            order, missing = _arrange(group, entries, False)
            where = entry.where
            printed[key] = entry.copies
            if entry.copies and copy not in entry.copies:
                warnings.append(f"copy {copy} isn't one of those printed for this worksheet")
            is_cover = [not p.added and entries.get(p.number, {}).get("kind") == "cover" for p in order]
            cover_pages = [p for p, c in zip(order, is_cover) if c]
            order = [p for p, c in zip(order, is_cover) if not c]
            cover_labels = {e["label"] for e in entries.values() if e.get("kind") == "cover"}
            missing = [m for m in missing if m not in cover_labels]
            cover = cover_pages[0] if cover_pages else None
            for extra_cover in cover_pages:
                extra_cover.label = copy
                covers.append(extra_cover)
            if len(cover_pages) > 1:
                warnings.append(f"{len(cover_pages)} covers")
        path = output / f"{copy}.pdf"
        if path.resolve() in inputs:
            raise ValueError(f"{path} is one of the scans; write somewhere else (output=)")
        if write:
            _write(order, path, pypdf, readers)
        result.sorted.append(SortedScan(path if write else None, key, where, order, missing, warnings, copy,
                                        cover))
    if lost:
        for k, page in enumerate(lost, start=1):
            page.added, page.label = True, f"+{k}"
        path = output / "no-copy.pdf"
        if write:
            _write(lost, path, pypdf, readers)
        result.sorted.append(SortedScan(path if write else None, None, None, lost, [], [
            "no copy code read on these pages or the pages scanned next to them"]))
    if covers and write:
        _write(covers, output / COVERS, pypdf, readers)
        result.covers = output / COVERS
    if write and any(s.copy for s in result.sorted):
        result.covers_list = output / COVERS_LIST
        named = _names_typed(result.covers_list)
        with open(result.covers_list, "w", newline="", encoding="utf-8") as f:
            listing = csv.writer(f)
            listing.writerow(["copy", "name"])
            found = [s.copy for s in result.sorted if s.copy]
            listing.writerows([c, named.pop(c, "")] for c in found)
            listing.writerows([c, name] for c, name in named.items() if name)  # not in these scans
    seen = {s.copy for s in result.sorted}
    result.unscanned = sorted({c for copies in printed.values() for c in copies} - seen)


def _names_typed(path: Path) -> Dict[str, str]:
    """The names typed into a covers list already there, by copy: sorting
    the scans again keeps them"""
    import csv

    from ..rubric._anonymous import _typed_name

    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            return {(row.get("copy") or "").strip(): _typed_name(row) for row in csv.DictReader(f)}
    except (OSError, UnicodeDecodeError):
        return {}


def _scan_files(paths: Iterable[Path]) -> List[Path]:
    """The PDFs among `paths`, a folder standing for the PDFs in it"""
    out = []
    for path in paths:
        out.extend(sorted(path.glob("*.pdf")) if path.is_dir() else [path])
    return out
