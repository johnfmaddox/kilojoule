"""Hand work without the empty space and the worksheet's grid (roadmap
feature 20, D222): made-up worksheets, written on as annotations, as a
flat PDF, and as crooked scans"""

import json
import math
import warnings

import numpy as np
import pytest

pypdf = pytest.importorskip("pypdf")
pdfium = pytest.importorskip("pypdfium2")

from pypdf.generic import (ArrayObject, DictionaryObject, FloatObject, NameObject, NumberObject,  # noqa: E402
                           StreamObject)

from kilojoule.assignments import _handwork as hw  # noqa: E402
from kilojoule.assignments import _ink  # noqa: E402
from test_handwork import _entry, needs_latex  # noqa: E402
from test_worksheet import turbine  # noqa: E402

MAP = [_entry(1, "Statement", "statement"), _entry(2, "(a)", "work", "a"), _entry(3, "(b)", "work", "b")]


def worksheet(path):
    """Three pages with a grid, a heading, and an answer's line near the bottom"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        for title in ("Statement", "(a) The work", "(b) The efficiency"):
            fig = plt.figure(figsize=(8.5, 11))
            ax = fig.add_axes((0, 0, 1, 1))
            ax.set(xlim=(0, 612), ylim=(792, 0))
            ax.axis("off")
            for n in range(37):
                ax.plot([30 + 15 * n] * 2, [30, 762], color="#40d070" if n % 4 == 0 else "#c0f0d0", lw=0.8)
            for n in range(49):
                ax.plot([30, 570], [30 + 15 * n] * 2, color="#40d070" if n % 4 == 0 else "#c0f0d0", lw=0.8)
            box = dict(facecolor="white", edgecolor="none", pad=4)
            ax.text(70, 75, title, size=12, bbox=box)
            ax.text(35, 22, "Turbine", size=13)
            if title != "Statement":
                ax.text(330, 700, r"$\dot{W}$ = ____________________ [kW]", size=12, bbox=box)
            pdf.savefig(fig)
            plt.close(fig)
    return path


def write_on(source, path, pages, appearance=True, kind="/Ink", at=(250, 660)):
    """`source` with squiggles on `pages` as annotations: work near the top,
    and a number on the answer's line"""
    writer = pypdf.PdfWriter(clone_from=str(source))
    top = at[0]
    for n in pages:
        for x0, y0, length in ((100, top, 200), (100, top + 30, 150), (390, at[1] + 36, 50)):
            points = [(x0 + t, 792 - (y0 + 5 * math.sin(t / 3))) for t in range(length)]
            _annotate(writer, writer.pages[n], points, appearance, kind)
    writer.write(str(path))
    return path


def _annotate(writer, page, points, appearance=True, kind="/Ink"):
    xs, ys = zip(*points)
    box = ArrayObject(FloatObject(v) for v in (min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2))
    note = DictionaryObject({
        NameObject("/Type"): NameObject("/Annot"), NameObject("/Subtype"): NameObject(kind), NameObject("/Rect"): box,
        NameObject("/F"): NumberObject(4), NameObject("/C"): ArrayObject(FloatObject(c) for c in (0, 0, 0.8)),
        NameObject("/BS"): DictionaryObject({NameObject("/W"): FloatObject(1.5)}),
        NameObject("/InkList"): ArrayObject([ArrayObject(FloatObject(v) for p in points for v in p)])})
    if appearance:
        form = StreamObject()
        form._data = ("0 0 0.8 RG 1.5 w " + " ".join(f"{x:.1f} {y:.1f} {'l' if i else 'm'}"
                                                    for i, (x, y) in enumerate(points)) + " S").encode()
        form.update({NameObject("/Subtype"): NameObject("/Form"), NameObject("/BBox"): box})
        note[NameObject("/AP")] = DictionaryObject({NameObject("/N"): writer._add_object(form)})
    if "/Annots" not in page:
        page[NameObject("/Annots")] = ArrayObject()
    page["/Annots"].append(writer._add_object(note))


def flat(source, path):
    writer = pypdf.PdfWriter(clone_from=str(source))
    for page in writer.pages:
        _ink.flatten(writer, page)
    writer.write(str(path))
    return path


def scanned(source, path, turn=0.0, size=1.0, shift=(0, 0), paper=235, seed=1):
    """`source` as a crooked, grainy scan"""
    from PIL import Image

    document, images = pdfium.PdfDocument(str(source)), []
    for page in document:
        image = page.render(scale=150 / 72).to_pil().convert("RGB")
        w, h = image.size
        small = image.resize((round(w * size), round(h * size)), Image.LANCZOS)
        small = small.rotate(turn, fillcolor="white", resample=Image.BICUBIC)
        sheet = Image.new("RGB", (w, h), "white")
        sheet.paste(small, shift)
        grain = np.random.default_rng(seed).normal(0, 4, (h, w, 3))
        images.append(Image.fromarray((np.asarray(sheet) * (paper / 255) + grain).clip(0, 255).astype("uint8")))
    images[0].save(path, save_all=True, append_images=images[1:], resolution=150, quality=80)
    document.close()
    return path


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ink")
    sheet = worksheet(folder / "T-Worksheet.pdf")
    return folder, sheet, write_on(sheet, folder / "ink.pdf", [1])


@pytest.fixture
def notebook(tmp_path, made):
    import shutil

    nb = turbine()
    nb["metadata"]["kernelspec"]["display_name"] = "Python 3"
    nb["metadata"]["kilojoule"] = {"worksheet": {"file": "T-Worksheet.pdf", "problem": None, "pages": MAP}}
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(nb))
    shutil.copy(made[1], tmp_path)
    return path, nb


def _pixels(pdf, page=0):
    document = pdfium.PdfDocument(str(pdf))
    try:
        return _ink.picture(document[page], 72)
    finally:
        document.close()


def blue(image):
    return int(((image[..., 2] - image[..., 0]) > 80).sum())


def green(image):
    return int(((image[..., 1] - image[..., 0]) > 30).sum())


# ------------------------------------------------------------ annotations


def test_ink_saved_as_annotations_is_drawn_into_the_pages(made, notebook):
    """LaTeX leaves annotations out of a page it includes"""
    path, nb = notebook
    placement = hw.place_handwork(path, nb, made[2])
    reader = pypdf.PdfReader(str(placement.pdf))
    assert placement.pdf != made[2] and not any(map(_ink.annotated, reader.pages))
    drawn = _pixels(placement.pdf, 1)
    assert blue(drawn) > 500 and np.abs(drawn - _pixels(made[2], 1)).mean() < 0.5
    # nothing to draw: the PDF itself
    assert hw.place_handwork(path, nb, made[1]).pdf == made[1]


def test_ink_without_a_picture_of_its_own_is_drawn_and_a_note_is_said(made, notebook, tmp_path):
    path, nb = notebook
    ink = write_on(made[1], tmp_path / "bare.pdf", [1], appearance=False)
    placement = hw.place_handwork(path, nb, ink)
    assert blue(_pixels(placement.pdf, 1)) > 500 and placement.warnings == []
    notes = write_on(made[1], tmp_path / "notes.pdf", [1], appearance=False, kind="/Text")
    placement = hw.place_handwork(path, nb, notes)
    assert ["page 2 has 3 notes" in w for w in placement.warnings] == [True]


# ------------------------------------------------------------ finding it


def check_found(writing):
    work, answer = writing.boxes
    assert work[1] < 247 and 285 < work[3] < 310 and work[0] < 100
    assert answer[1] < 692 and 700 < answer[3] < 725
    assert answer[2] > 500  # the answer's line is whole, with its units


def test_the_writing_is_found_without_the_space_between(made):
    folder, sheet, ink = made
    hand, blank = pdfium.PdfDocument(str(ink)), pdfium.PdfDocument(str(sheet))
    writing = _ink.find_writing(hand[1], blank[1])
    assert writing.exact and len(writing.rows) >= 1
    check_found(writing)
    assert _ink.find_writing(hand[2], blank[2]).why == "has no writing"
    # one part's piece of a shared page
    (piece,) = _ink.find_writing(hand[1], blank[1], region=(0.6, 1.0)).boxes
    assert piece[1] >= 0.6 * 792
    hand.close(), blank.close()


@pytest.mark.parametrize("turn, size, shift", [(0.9, 1.0, (5, -8)), (-2.2, 0.96, (30, 40)), (0.3, 0.94, (45, 60))])
def test_a_crooked_scan_is_lined_up_first(made, tmp_path, turn, size, shift):
    folder, sheet, ink = made
    scan = scanned(ink, tmp_path / "scan.pdf", turn, size, shift)
    hand, blank = pdfium.PdfDocument(str(scan)), pdfium.PdfDocument(str(sheet))
    writing = _ink.find_writing(hand[1], blank[1])
    assert writing.why == "" and not writing.exact and len(writing.boxes) == 2
    assert _ink.find_writing(hand[2], blank[2]).why == "has no writing"
    hand.close(), blank.close()


def test_a_page_of_something_else_isnt_cropped(made, tmp_path):
    from PIL import Image

    Image.fromarray(np.random.default_rng(2).integers(0, 255, (1100, 850, 3), "uint8")).save(tmp_path / "x.pdf", resolution=100)
    hand, blank = pdfium.PdfDocument(str(tmp_path / "x.pdf")), pdfium.PdfDocument(str(made[1]))
    assert "lined up" in _ink.find_writing(hand[0], blank[1]).why
    hand.close(), blank.close()


# ------------------------------------------------------------ in the notebook


def test_pages_are_cropped_and_the_rest_are_whole(made, notebook):
    path, nb = notebook
    placement = hw.place_handwork(path, nb, made[2], crop=True)
    reader = pypdf.PdfReader(str(placement.pdf))
    start, a, b = placement.blocks
    assert len(start.pages) == 1 and len(a.pages) == 2 and len(b.pages) == 1
    assert set(placement.pieces) == set(a.pages)
    assert all(float(reader.pages[p].mediabox.height) < 100 for p in a.pages)
    assert float(reader.pages[b.pages[0]].mediabox.height) == 792
    assert placement.warnings == ["page 3, (b), has no writing, so it's shown whole"]  # not said of the statement
    html = "".join("".join(c["source"]) for c in hw.html_cells(nb, placement)["cells"])
    assert html.count("Hand work (a), page") == 2 and "8.5in" in html


@pytest.mark.parametrize("app", ["annotations", "flat"])
def test_the_background_is_removed(made, notebook, tmp_path, app):
    path, nb = notebook
    ink = made[2] if app == "annotations" else flat(made[2], tmp_path / "flat.pdf")
    for crop in (False, True):
        placement = hw.place_handwork(path, nb, ink, crop=crop, remove_background=True)
        pictures = [_pixels(placement.pdf, p) for p in placement.blocks[1].pages]
        assert len(pictures) == (2 if crop else 1)
        assert sum(map(green, pictures)) < 5 and sum(map(blue, pictures)) > 500
        assert (pictures[-1].max(axis=2) < 150).sum() > 50  # the answer's label and line
    images = pypdf.PdfReader(str(placement.pdf)).pages[placement.blocks[1].pages[0]].images
    assert len(images) == (0 if app == "annotations" else 1)  # sharp, where it can be


def test_a_scan_keeps_its_background_and_says_so(made, notebook, tmp_path):
    path, nb = notebook
    scan = scanned(made[2], tmp_path / "scan.pdf", 0.8)
    placement = hw.place_handwork(path, nb, scan, crop=True, remove_background=True)
    assert len(placement.blocks[1].pages) == 2
    assert any("not from scans: (a) still has it" in w for w in placement.warnings)


def test_without_the_worksheet_pages_are_whole(made, notebook):
    path, nb = notebook
    path.with_name("T-Worksheet.pdf").unlink()
    placement = hw.place_handwork(path, nb, made[2], crop=True)
    assert not placement.pieces and ["isn't beside the notebook" in w for w in placement.warnings] == [True]
    # a page map given with it, as an export from a copy does
    assert hw.handwork_map(path, nb, made[2]).get("worksheet") is None
    placement = hw.place_handwork(path, nb, made[2], {"pages": MAP, "problem": None, "worksheet": str(made[1])}, crop=True)
    assert placement.pieces


@needs_latex
def test_the_pdf_has_the_pieces_in_its_text(made, notebook, tmp_path):
    from kilojoule.export import export_pdf

    path, nb = notebook
    counts = {}
    for crop in (False, True):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            export_pdf(filename=str(path), handwork=str(made[2]), output=str(tmp_path / "out.pdf"), crop=crop,
                       remove_background=crop)
        reader = pypdf.PdfReader(str(tmp_path / "out.pdf"))
        counts[crop] = len(reader.pages)
        assert sum(blue(_pixels(tmp_path / "out.pdf", n)) for n in range(len(reader.pages))) > 300
    assert counts[True] < counts[False]
    assert not list(tmp_path.glob("*handwork*"))


def test_a_course_says_how_hand_work_is_shown(tmp_path):
    from kilojoule import homework

    (tmp_path / "HW1").mkdir()
    assert homework.course_shows(tmp_path / "HW1") == {"crop": False, "remove_background": False}
    (tmp_path / "kilojoule.toml").write_text("[homework]\ncrop = true\n")
    assert homework.course_shows(tmp_path / "HW1") == {"crop": True, "remove_background": False}
    (tmp_path / "kilojoule.toml").write_text("[homework]\ncrop = 'yes'\n")
    with pytest.raises(homework.HomeworkError, match="true or false"):
        homework.course_shows(tmp_path / "HW1")
