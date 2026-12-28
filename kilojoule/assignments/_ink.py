"""What a student wrote on a worksheet's page (roadmap feature 20, D222)

A page of hand work is compared with the worksheet's own page, as
pictures: what isn't printed there was written. :func:`find_writing`
gives the pieces of the page with writing on them, which
``export_pdf(handwork=..., crop=True)`` shows in place of the page. A scan
is first lined up with the worksheet, by turning, scaling and moving the
worksheet's page until its lines are the scan's.

:func:`flatten` draws a PDF's annotations into its pages. Tablet apps
save ink as annotations, and LaTeX leaves them out of a page it includes.

Needs ``pypdf``, and ``pypdfium2`` to compare pages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pypdf
    import pypdfium2

#: the pictures compared, in dots per inch
DPI = 100
#: blank paper left around the writing, in points
MARGIN = 9.0
#: a stretch without writing at least this high is left out, in points
GAP = 40.0
#: writing this small is dust or a stray dot, in square points
DUST = 1.5

Box = Tuple[float, float, float, float]


@dataclass
class Writing:
    """The writing on a page

    :ivar boxes: the pieces of the page that have it, top to bottom:
        ``(left, top, right, bottom)`` in points from the shown page's top
        left corner, all as wide
    :ivar rows: the printed rows it's on (an answer's line), kept whole:
        boxes too
    :ivar exact: the page is the worksheet's own, not a scan of it
    :ivar why: why the page can't be cropped (``""`` if it can)
    """

    boxes: List[Box] = field(default_factory=list)
    rows: List[Box] = field(default_factory=list)
    exact: bool = False
    why: str = ""


# ------------------------------------------------------------ annotations

#: annotations that aren't drawn on the page: links, and the windows of notes
_NOT_DRAWN = {"/Link", "/Popup"}
_HIDDEN = 2 | 32  # the Hidden and NoView flags


def annotated(page: pypdf.PageObject) -> bool:
    """Whether a pypdf page has annotations that show"""
    return any(True for _ in _shown(page))


def _shown(page):
    annotations = page.get("/Annots")
    for item in (annotations.get_object() if annotations is not None else None) or []:
        a = item.get_object()
        if a is not None and a.get("/Subtype") not in _NOT_DRAWN and not int(a.get("/F", 0)) & _HIDDEN:
            yield a


def flatten(writer: pypdf.PdfWriter, page: pypdf.PageObject, background: bool = True) -> int:
    """Draw a page's annotations into it, and remove them

    :param writer: the ``pypdf.PdfWriter`` the page is in
    :param background: keep what the page had: without it, only the
        annotations are left
    :returns: how many can't be drawn: they have no picture of their own
    """
    from pypdf.generic import ArrayObject, DictionaryObject, NameObject, StreamObject

    draws, forms, left_out = [], {}, 0
    for a in list(_shown(page)):
        form = _appearance(a) or _ink_form(writer, a)
        if form is None:
            left_out += 1
            continue
        name = f"/KjInk{len(forms)}"
        forms[name] = form
        draws.append("q {:.5f} {:.5f} {:.5f} {:.5f} {:.3f} {:.3f} cm {} Do Q".format(*_onto(form, a["/Rect"]), name))
    if "/Annots" in page:
        del page["/Annots"]

    def stream(text):
        s = StreamObject()
        s._data = text.encode("latin-1")
        return writer._add_object(s)

    # its own dictionaries: pages may share them
    resources = DictionaryObject((page.get("/Resources") or DictionaryObject()).get_object())
    drawn = DictionaryObject((resources.get("/XObject") or DictionaryObject()).get_object())
    for name, form in forms.items():
        drawn[NameObject(name)] = form.indirect_reference or writer._add_object(form)
    resources[NameObject("/XObject")] = drawn
    page[NameObject("/Resources")] = resources
    contents = []
    if background and page.get("/Contents") is not None:
        old = page.raw_get("/Contents")
        parts = list(old.get_object()) if isinstance(old.get_object(), ArrayObject) else [old]
        contents = [stream("q\n"), *parts, stream("\nQ\n")]
    page[NameObject("/Contents")] = ArrayObject([*contents, stream("\n".join(draws) + "\n")])
    return left_out


def _appearance(a):
    """An annotation's normal appearance, a form, if it has one"""
    form = (a.get("/AP") or {}).get("/N")
    form = form.get_object() if form is not None else None
    if form is not None and "/BBox" not in form:  # one for each of its states
        form = form.get(a.get("/AS")) if a.get("/AS") in form else None
        form = form.get_object() if form is not None else None
    return form if form is not None and "/BBox" in form else None


def _ink_form(writer, a):
    """A form that draws an ink annotation saved without one"""
    from pypdf.generic import ArrayObject, NameObject, StreamObject

    if a.get("/Subtype") != "/Ink" or not a.get("/InkList"):
        return None
    color = [float(c) for c in a.get("/C") or [0]]
    paint = {1: "G", 3: "RG", 4: "K"}.get(len(color))
    width = float((a.get("/BS") or {}).get("/W", 1))
    text = [" ".join(f"{c:.3f}" for c in color) + f" {paint}" if paint else "0 G", f"{width:.2f} w 1 J 1 j"]
    for stroke in a["/InkList"]:
        v = [float(x) for x in stroke.get_object()]
        points = list(zip(v[::2], v[1::2]))
        if points:
            text.append(" ".join(f"{x:.2f} {y:.2f} {'l' if n else 'm'}" for n, (x, y) in enumerate(points + points[-1:]))
                        + " S")
    form = StreamObject()
    form._data = "\n".join(text).encode("latin-1")
    form.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Form"),
                 NameObject("/BBox"): ArrayObject(a["/Rect"])})
    writer._add_object(form)
    return form


def _onto(form, rect):
    """The matrix that puts a form's box onto its annotation's rectangle
    (PDF 32000-1, 12.5.5)"""
    a, b, c, d, e, f = [float(v) for v in form.get("/Matrix") or (1, 0, 0, 1, 0, 0)]
    x0, y0, x1, y1 = [float(v) for v in form["/BBox"]]
    corners = [(a * x + c * y + e, b * x + d * y + f) for x in (x0, x1) for y in (y0, y1)]
    left, right = min(x for x, _ in corners), max(x for x, _ in corners)
    bottom, top = min(y for _, y in corners), max(y for _, y in corners)
    rect = [float(v) for v in rect]
    u0, u1, v0, v1 = min(rect[::2]), max(rect[::2]), min(rect[1::2]), max(rect[1::2])
    sx = (u1 - u0) / (right - left) if right > left else 1.0
    sy = (v1 - v0) / (top - bottom) if top > bottom else 1.0
    return sx, 0.0, 0.0, sy, u0 - sx * left, v0 - sy * bottom


def only_ink(writer: pypdf.PdfWriter, page: pypdf.PageObject, rows: List[Box]) -> int:
    """Leave only a page's annotations, and what's printed in `rows`

    :returns: how many annotations can't be drawn
    """
    from pypdf.generic import ArrayObject, NameObject, StreamObject

    from ._handwork import page_box

    old = page.raw_get("/Contents") if rows and page.get("/Contents") is not None else None
    left_out = flatten(writer, page, background=False)
    if old is not None:
        clip = StreamObject()
        boxes = [page_box(page, *row) for row in rows]
        clip._data = ("q\n" + "\n".join(f"{float(b.left):.2f} {float(b.bottom):.2f} {float(b.width):.2f} "
                                         f"{float(b.height):.2f} re" for b in boxes) + "\nW n\nq\n").encode("latin-1")
        end = StreamObject()
        end._data = b"\nQ\nQ\n"
        parts = list(old.get_object()) if isinstance(old.get_object(), ArrayObject) else [old]
        page[NameObject("/Contents")] = ArrayObject(
            [writer._add_object(clip), *parts, writer._add_object(end), *page["/Contents"]])
    return left_out


def ink_is_separate(page: pypdfium2.PdfPage, sheet: pypdfium2.PdfPage, dpi: float = DPI) -> bool:
    """Whether a ``pypdfium2`` page is the worksheet's own but for its
    annotations, so all the writing is in them"""
    hand, blank = picture(page, dpi, annotations=False), picture(sheet, dpi)
    if hand.shape != blank.shape or not same_page(hand, blank):
        return False
    return not _without_dust(differs(hand, blank), dpi, True).any()


def ink_picture(page: pypdfium2.PdfPage, sheet: pypdfium2.PdfPage, rows: List[Box], dpi: float = 200) -> np.ndarray:
    """A page written on the worksheet's own as a picture of the writing,
    with what's printed in `rows`, on white"""
    from scipy import ndimage

    hand, blank = picture(page, dpi), picture(sheet, dpi)
    blank = np.pad(blank[:hand.shape[0], :hand.shape[1]],
                   [*((0, max(0, h - b)) for h, b in zip(hand.shape[:2], blank.shape[:2])), (0, 0)], mode="edge")
    ink = _without_dust(differs(hand, blank, 2), dpi, True)
    # and its soft edges, but not the grid beside it
    keep = ink | ndimage.binary_dilation(ink, np.ones((3, 3))) & differs(hand, blank, 0, 12)
    for row in rows:
        left, top, right, bottom = (round(v * dpi / 72) for v in row)
        keep[top:bottom, left:right] = True
    return np.where(keep[..., None], hand, 255).astype(np.uint8)


def add_picture(writer: pypdf.PdfWriter, image: np.ndarray, width: float, height: float) -> pypdf.PageObject:
    """A new page, `width` by `height` points, that is a picture"""
    import zlib

    from pypdf.generic import DictionaryObject, NameObject, NumberObject, StreamObject

    page = writer.add_blank_page(width, height)
    data = StreamObject()
    data._data = zlib.compress(image.tobytes(), 9)
    data.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Image"),
                 NameObject("/Width"): NumberObject(image.shape[1]), NameObject("/Height"): NumberObject(image.shape[0]),
                 NameObject("/ColorSpace"): NameObject("/DeviceRGB"), NameObject("/BitsPerComponent"): NumberObject(8),
                 NameObject("/Filter"): NameObject("/FlateDecode")})
    draw = StreamObject()
    draw._data = f"q {width:.3f} 0 0 {height:.3f} 0 0 cm /KjPage Do Q".encode()
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/KjPage"): writer._add_object(data)})})
    page[NameObject("/Contents")] = writer._add_object(draw)
    return page


# ------------------------------------------------------------ the pictures


def picture(page: pypdfium2.PdfPage, dpi: float = DPI, annotations: bool = True) -> np.ndarray:
    """A pypdfium2 page as it's shown: rows of RGB pixels"""
    image = page.render(scale=dpi / 72, may_draw_forms=annotations, draw_annots=annotations).to_pil()
    return np.asarray(image.convert("RGB")).astype(np.int16)


def differs(page: np.ndarray, sheet: np.ndarray, within: int = 1, by: int = 40) -> np.ndarray:
    """The pixels of `page` that `sheet` hasn't, looking `within` pixels
    around for them: programs draw a line's edges differently"""
    from scipy import ndimage

    size = (2 * within + 1, 2 * within + 1, 1)
    low, high = ndimage.minimum_filter(sheet, size), ndimage.maximum_filter(sheet, size)
    return ((page < low - by) | (page > high + by)).any(axis=2)


def _light(image: np.ndarray) -> np.ndarray:
    """How light each pixel is, 0 to 1, against the paper around it, so a
    photograph's shadow isn't writing"""
    from scipy import ndimage

    gray = image.astype(float) @ (0.299, 0.587, 0.114)
    small = gray[::8, ::8]
    paper = ndimage.gaussian_filter(ndimage.percentile_filter(small, 85, 9), 3)
    paper = np.clip(np.kron(paper, np.ones((8, 8)))[:gray.shape[0], :gray.shape[1]], 40, None)
    return np.clip(gray / paper, 0, 1)


def _warped(image: np.ndarray, matrix, shape) -> np.ndarray:
    """`image` as it lies on the scan: `matrix` (2 by 3) takes the scan's
    ``(row, column, 1)`` to the image's ``(row, column)``"""
    from scipy import ndimage

    return ndimage.affine_transform(image, matrix[:, :2], matrix[:, 2], output_shape=shape, order=1, cval=1.0)


def line_up(scan: np.ndarray, sheet: np.ndarray, dpi: float = DPI) -> np.ndarray | None:
    """The matrix (:func:`_warped`) that lays the worksheet's page on a
    scan of it, both as :func:`_light` gives them; ``None`` if it can't be
    found"""
    from scipy import ndimage

    # 1. a small copy, at every likely turn and size, moved to where it fits best
    step = max(1, round(dpi / 33))
    small = lambda a: ndimage.uniform_filter(a, step)[::step, ::step]  # noqa: E731
    there, blank = 1 - small(scan), small(sheet)
    n = [int(2 ** np.ceil(np.log2(1.3 * max(a, b)))) for a, b in zip(there.shape, blank.shape)]
    edge = lambda a: a - ndimage.uniform_filter(a, 9)  # noqa: E731
    spectrum = np.conj(np.fft.rfft2(edge(there), n))
    best = None
    center = (np.array(sheet.shape) - 1) / 2
    middle = (np.array(scan.shape) - 1) / 2
    fit = min(scan.shape[0] / sheet.shape[0], scan.shape[1] / sheet.shape[1])
    sizes = sorted({1.0, fit, *(fit * k for k in (0.94, 0.955, 0.97, 0.985, 1.015, 1.03))})

    def matrix(turn, size, shift=(0.0, 0.0)):
        c, s = np.cos(turn) / size, np.sin(turn) / size
        linear = np.array([[c, -s], [s, c]])
        return np.column_stack([linear, center - linear @ (middle + shift)])

    def tried(turn, size):
        nonlocal best
        m = matrix(turn, size)
        here = edge(1 - _warped(blank, np.column_stack([m[:, :2], m[:, 2] / step]), there.shape))
        found = np.fft.irfft2(np.fft.rfft2(here, n) * spectrum, n)
        row, column = np.unravel_index(found.argmax(), found.shape)
        value = found[row, column] / (np.linalg.norm(here) + 1e-9)
        if best is None or value > best[0]:
            shift = [-(k - m if k > m // 2 else k) * step for k, m in ((row, n[0]), (column, n[1]))]
            best = (value, turn, size, np.array(shift, float))

    for size in sizes:
        for turn in np.radians(np.arange(-3, 3.1, 0.75)):
            tried(turn, size)
    _, turn, size, _ = best
    for size in (size * 0.9925, size, size * 1.0075):
        for turn_ in turn + np.radians((-0.375, 0, 0.375)):
            tried(turn_, size)
    result = matrix(*best[1:])

    # 2. tile by tile, how far off that is, and the turn, size and shift that take it away
    tile = round(1.1 * dpi)
    window = np.outer(np.hanning(tile), np.hanning(tile))
    for reach in (0.16, 0.08, 0.05):
        here = 1 - _warped(sheet, result, scan.shape)
        at, off, weight = [], [], []
        for r in range(0, scan.shape[0] - tile + 1, tile // 2):
            for c in range(0, scan.shape[1] - tile + 1, tile // 2):
                a, b = here[r:r + tile, c:c + tile], 1 - scan[r:r + tile, c:c + tile]
                if a.std() < 0.02 or b.std() < 0.01:
                    continue
                shift, strength = _shift((a - a.mean()) * window, (b - b.mean()) * window, reach * dpi)
                if strength > 0.25:
                    at.append((r + tile / 2, c + tile / 2))
                    off.append(shift)
                    weight.append(strength)
        if len(at) < 8:
            return None
        at, off, weight = np.array(at), np.array(off), np.array(weight)
        rows = np.column_stack([at, np.ones(len(at))])
        for _ in range(4):
            fitted, *_ = np.linalg.lstsq(rows * weight[:, None], (at - off) * weight[:, None], rcond=None)
            error = np.linalg.norm(rows @ fitted - (at - off), axis=1)
            weight = weight * (error < max(1.0, 2.5 * np.median(error)))
            if np.count_nonzero(weight) < 6:
                return None
        # the scan's point -> the point that is there now -> the sheet's
        result = np.vstack([result]) @ np.vstack([fitted.T, [0, 0, 1]])
    return result


def _shift(a: np.ndarray, b: np.ndarray, reach: float):
    """How far `b` is from `a`, up to `reach` pixels, and how alike they
    then are (0 to 1)"""
    found = np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b), a.shape)
    k = int(np.ceil(reach))
    near = np.roll(found, (k, k), (0, 1))[:2 * k + 1, :2 * k + 1]
    row, column = np.unravel_index(near.argmax(), near.shape)

    def between(line, i):  # a parabola through the best and those beside it
        if 0 < i < len(line) - 1:
            p, q, r = line[i - 1:i + 2]
            if p - 2 * q + r < 0:
                return i + 0.5 * (p - r) / (p - 2 * q + r)
        return i

    shift = np.array([between(near[:, column], row) - k, between(near[row], column) - k])
    return shift, near[row, column] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)


# ------------------------------------------------------------ the writing


def find_writing(page: pypdfium2.PdfPage, sheet: pypdfium2.PdfPage, region: Optional[Tuple[float, float]] = None,
                 numbered: bool = False, dpi: float = DPI) -> Writing:
    """Where a page has writing

    :param page: the page of hand work, a ``pypdfium2`` page
    :param sheet: the worksheet's page it was written on
    :param region: look only at this part of its height, ``(top,
        bottom)`` as shares of it: one part's piece of a shared page
    :param numbered: the page may be a numbered copy's, with a code and a
        number the worksheet hasn't
    """
    scale = 72 / dpi
    hand, blank = picture(page, dpi), picture(sheet, dpi)
    exact = same_page(hand, blank)
    if exact:
        blank = blank[:hand.shape[0], :hand.shape[1]]
        blank = np.pad(blank, [(0, h - b) for h, b in zip(hand.shape, blank.shape)], mode="edge")
        ink, printed = differs(hand, blank), blank.max(axis=2) < 110
    else:
        light, clean = _light(hand), blank.astype(float) @ (0.299, 0.587, 0.114) / 255
        matrix = line_up(light, clean, dpi)
        there = None if matrix is None else _warped(clean, matrix, light.shape)
        if there is None or not _lined_up(light, there, dpi):
            return Writing(why="can't be lined up with the worksheet")
        from scipy import ndimage

        # near what's printed, 0.03 in each side, only what's darker than it; near black print, nothing
        near = 2 * round(0.03 * dpi) + 1
        printed_near = _warped(ndimage.minimum_filter(clean, near), matrix, light.shape)
        smooth = ndimage.gaussian_filter(light, 0.007 * dpi)  # faint pencil, not the scan's grain
        ink = (smooth < 0.88) & (smooth < printed_near - 0.12) & (printed_near > 0.55)
        printed = there < 0.45
    height, width = ink.shape
    if numbered:
        ink[:round(0.95 * dpi), -round(1.3 * dpi):] = False
        ink[:round(0.38 * dpi)] = False  # its header has moved over for the code
    if not exact:  # the scan's edges, and the shadow of the paper's
        edge = round(0.15 * dpi)
        ink[:edge] = ink[-edge:] = False
        ink[:, :edge] = ink[:, -edge:] = False
    if region is not None:
        rows = np.arange(height)
        ink[(rows < region[0] * height) | (rows >= region[1] * height)] = False
    ink = _without_dust(ink, dpi, exact)
    if not ink.any():
        return Writing(exact=exact, why="has no writing")

    bands = _bands(ink.any(axis=1), GAP / scale)
    rows_printed = _printed_rows(printed, dpi)
    pieces, used = [], []
    for top, bottom in bands:
        on = [r for r in rows_printed if r[1] < bottom and r[3] > top and ink[r[1]:r[3], r[0]:r[2]].any()]
        used += on
        columns = np.flatnonzero(ink[top:bottom].any(axis=0))
        left = min([columns[0], *(r[0] for r in on)])
        right = max([columns[-1] + 1, *(r[2] for r in on)])
        first, last = min([top, *(r[1] for r in on)]), max([bottom, *(r[3] for r in on)])
        # the margin stops at a printed row that has no writing, so it doesn't show half of it
        pad = MARGIN / scale
        above = max([r[3] for r in rows_printed if r[3] <= first], default=0)
        below = min([r[1] for r in rows_printed if r[1] >= last], default=height)
        pieces.append([left - pad, max(first - pad, above), right + pad, min(last + pad, below)])
    pieces = _merged(pieces)
    limits = (0, height) if region is None else (region[0] * height, region[1] * height)
    left, right = max(0, min(p[0] for p in pieces)), min(width, max(p[2] for p in pieces))
    points = lambda box: tuple(round(float(v) * scale, 2) for v in box)  # noqa: E731
    boxes = [points((left, max(limits[0], p[1]), right, min(limits[1], p[3]))) for p in pieces]
    return Writing(boxes, [points(r) for r in used], exact)


def same_page(hand: np.ndarray, blank: np.ndarray) -> bool:
    """Whether a page is the worksheet's own, written on, not a scan:
    nearly all that's printed is just where it was"""
    from scipy import ndimage

    if any(abs(a - b) > 2 for a, b in zip(hand.shape[:2], blank.shape[:2])):
        return False
    h, w = (min(a, b) for a, b in zip(hand.shape[:2], blank.shape[:2]))
    strong = blank[:h, :w].min(axis=2) < 170  # not a pale grid, which is hardly different from paper
    if strong.sum() < 200:
        return False
    # a white pixel beside a thin line isn't unlike the line's, so this looks for the line
    dark = ndimage.minimum_filter(hand[:h, :w].min(axis=2), 3) < 200
    return bool(dark[strong].mean() > 0.95 and dark[_far_from(blank[:h, :w].min(axis=2) < 235)].mean() < 0.5)


def _far_from(printed: np.ndarray, by: int = 4) -> np.ndarray:
    """The pixels with nothing printed near them (all, if there are none)"""
    from scipy import ndimage

    far = ~ndimage.binary_dilation(printed, np.ones((3, 3)), iterations=by)
    return far if far.any() else np.ones_like(far)


def _lined_up(light, there, dpi) -> bool:
    """Whether most of what the worksheet has printed in black is dark on
    the scan, just there"""
    from scipy import ndimage

    dark = there < 0.45
    if dark.sum() < 60:
        return False
    size = 2 * max(1, round(0.01 * dpi)) + 1
    found = ndimage.minimum_filter(light, size) < 0.72
    return bool(found[dark].mean() > 0.75 and found[_far_from(there < 0.9)].mean() < 0.4)


def _without_dust(ink: np.ndarray, dpi: float, exact: bool) -> np.ndarray:
    from scipy import ndimage

    joined = ndimage.binary_dilation(ink, np.ones((3, 3)), iterations=max(1, round(0.02 * dpi)))
    label, count = ndimage.label(joined)
    if not count:
        return ink
    sizes = ndimage.sum_labels(ink, label, np.arange(count + 1))
    least = DUST * (dpi / 72) ** 2 * (1 if exact else 3)
    return ink & (sizes >= least)[label]


def _bands(rows: np.ndarray, gap: float) -> List[Tuple[int, int]]:
    """The stretches of `rows` that are true, with those closer than `gap`
    together joined"""
    found: List[List[int]] = []
    for r in np.flatnonzero(rows):
        if found and r - found[-1][1] < gap:
            found[-1][1] = r + 1
        else:
            found.append([r, r + 1])
    return [(int(a), int(b)) for a, b in found]


def _printed_rows(printed: np.ndarray, dpi: float) -> List[Tuple[int, int, int, int]]:
    """The rows of black print in a page's body, as boxes: a heading, an
    answer's line. Not what's in its margins: the header, the page's label
    and its code."""
    body = printed.copy()
    body[:round(0.45 * dpi)] = body[-round(0.45 * dpi):] = False
    body[-round(0.95 * dpi):, -round(0.85 * dpi):] = False
    out = []
    for top, bottom in _bands(body.any(axis=1), 0.03 * dpi):
        columns = np.flatnonzero(body[top:bottom].any(axis=0))
        out.append((int(columns[0]), top, int(columns[-1]) + 1, bottom))
    return out


def _merged(pieces):
    """Pieces that meet, as one"""
    out = []
    for piece in sorted(pieces, key=lambda p: p[1]):
        if out and piece[1] <= out[-1][3]:
            last = out[-1]
            out[-1] = [min(last[0], piece[0]), last[1], max(last[2], piece[2]), max(last[3], piece[3])]
        else:
            out.append(list(piece))
    return out
