"""Parts sharing a worksheet page (roadmap feature 20, step 11, D89 and
D120): ``space=1/2`` in a part heading's marker, the parts' positions in
the page map, and cutting hand work and scans between them

The scans here are drawn with Pillow, as in test_scan.py; the last tests
print a real worksheet with LaTeX.
"""

import json
import subprocess
from fractions import Fraction

import pytest

pypdf = pytest.importorskip("pypdf")

from kilojoule.assignments import _handwork as hw  # noqa: E402
from kilojoule.assignments import _worksheet as ws  # noqa: E402
from kilojoule.assignments import export_worksheet  # noqa: E402
from kilojoule.rubric._markers import marker_problem, parse_marker, parse_space  # noqa: E402
from test_handwork import _entry, _notebook, _pdf, _placed  # noqa: E402
from test_worksheet import code, md, notebook  # noqa: E402
from test_worksheet_codes import _has_qrcode_sty, needs_latex  # noqa: E402

#: a shared page's parts, where LaTeX put them on a letter page, and its page code
PARTS = [{"label": "(a)", "question": 1, "part": "a", "space": "1/2", "top": 60.0, "bottom": 380.0},
         {"label": "(b)", "question": 1, "part": "b", "space": "1/2", "top": 410.0, "bottom": 730.0}]
SHARED = dict(_entry(2, "(a), (b)", "work"), part=None, parts=PARTS, paper=[612.0, 792.0],
              qr=[556.72, 736.72, 34.02])
MAP = [_entry(1, "Statement", "statement"), SHARED]


def _part(label, space=None, number=1):
    return ws.WorkPart(label, f"Part {label}", "", 1, [], number, None,
                       Fraction(space) if space else None)


def _boxes(path):
    return [[round(float(v)) for v in page.cropbox] for page in pypdf.PdfReader(str(path)).pages]


# --------------------------------------------------------------- markers


def test_space_is_a_marker_option():
    assert parse_marker("[space=1/2]").space == Fraction(1, 2)
    assert parse_marker("[15 space=1/3]").space == Fraction(1, 3)
    assert parse_marker("[space=0.25]").space == Fraction(1, 4)
    assert parse_space("2/3") == Fraction(2, 3) and parse_space("1") is None and parse_space("x") is None
    assert "less than 1" in marker_problem("[space=1]")
    assert "less than 1" in marker_problem("[space=0]")
    assert "repeats" in marker_problem("[space=1/2 space=1/3]")
    assert "can't go together" in marker_problem("[space=1/2 pages=2]")


def test_parts_are_packed_onto_pages_in_order_as_many_as_fit():
    parts = [_part("a", "1/2"), _part("b", "1/2"), _part("c"), _part("d", "1/3"), _part("e", "1/3"),
             _part("f", "1/2"), _part("g", "1/2")]
    assert [[p.label for p in g] for g in ws.page_groups(parts)] == [["a", "b"], ["c"], ["d", "e"], ["f", "g"]]
    # a part with half a page and nothing beside it gets the page
    assert [[p.label for p in g] for g in ws.page_groups([_part("a", "1/2"), _part("b")])] == [["a"], ["b"]]


def test_a_shared_pages_latex_labels_and_map_entry():
    parts = [_part("a", "1/2"), _part("b", "1/2"), _part("c")]
    lines = ws.problem_latex("T", "Given", "", parts, "P1 ")
    assert "\\kjsharedpage{P1 (a), (b)}" in lines
    assert "\\kjworkpart{a}{Part a}{}{}{0.5000}{P1 (a)}" in lines
    assert sum(line.startswith("\\kjworkpage") for line in lines) == 1
    assert ws.predicted_labels(parts, "P1 ") == ["P1 Statement", "P1 (a), (b)", "P1 (c)"]
    info = ws.page_info(parts, "P1 ", 1)["P1 (a), (b)"]
    assert info["kind"] == "work" and info["part"] is None and info["question"] == 1
    assert info["parts"] == [{"label": "P1 (a)", "question": 1, "part": "a", "space": "1/2"},
                             {"label": "P1 (b)", "question": 1, "part": "b", "space": "1/2"}]


def test_positions_go_into_the_map(tmp_path):
    sp = 65536 * 72.27 / 72  # in a PDF point
    path = tmp_path / "W.positions"
    path.write_text("\n".join([
        f"paper {round(612 * sp)} {round(792 * sp)} code {round(34 * sp)}",
        f"2 code {round(550 * sp)} {round(20 * sp)} ",
        f"2 top 1 {round(732 * sp)} P1 (a)",
        f"2 bottom 1 {round(412 * sp)} P1 (a)",
        f"2 top 1 {round(382 * sp)} P1 (b)",
        f"2 bottom 1 {round(62 * sp)} P1 (b)",
        f"5 top 1 {round(10 * sp)} P1 (a)",  # a numbered copy's pages again: the first counts
    ]) + "\n")
    positions = ws.read_positions(path)
    assert positions["paper"] == pytest.approx((612, 792)) and positions["size"] == pytest.approx(34)
    parts = [_part("a", "1/2"), _part("b", "1/2")]
    pages, warnings = ws.page_map(["P1 Statement", "P1 (a), (b)"], ws.page_info(parts, "P1 ", 1), "K7Q2MX",
                                  positions)
    shared = pages[1]
    assert shared["code"] == "KJ1/K7Q2MX/2" and not warnings
    assert [(p["label"], p["top"], p["bottom"]) for p in shared["parts"]] == [
        ("P1 (a)", 60.0, 380.0), ("P1 (b)", 410.0, 730.0)]
    assert shared["paper"] == [612.0, 792.0] and shared["qr"] == [550.0, 738.0, 34.0]
    # without positions (not compiled), the parts and no places
    pages, _ = ws.page_map(["P1 Statement", "P1 (a), (b)"], ws.page_info(parts, "P1 ", 1))
    assert "top" not in pages[1]["parts"][0] and "paper" not in pages[1]
    assert ws.read_positions(tmp_path / "none.positions") == {}


# ------------------------------------------------------------ hand work


def test_part_regions_cut_halfway_between_parts_with_an_overlap():
    (a, a_top, a_bottom), (b, b_top, b_bottom) = hw.part_regions(SHARED, overlap=0)
    assert (a["label"], b["label"]) == ("(a)", "(b)")
    assert (a_top, b_bottom) == (0, 1)
    assert a_bottom == b_top == pytest.approx(395 / 792)
    (_, _, a_bottom), (_, b_top, _) = hw.part_regions(SHARED)
    assert a_bottom == pytest.approx((395 + hw.OVERLAP) / 792) and b_top == pytest.approx((395 - hw.OVERLAP) / 792)
    # by their shares, when the map hasn't their places
    plain = dict(SHARED, parts=[{k: v for k, v in p.items() if k not in ("top", "bottom")} for p in PARTS])
    assert [r[1:] for r in hw.part_regions(plain, overlap=0)] == [(0, 0.5), (0.5, 1)]


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_page_box_turns_a_shown_rectangle_into_the_pages_own_space(rotate):
    """A rectangle drawn on a page, found where pdfium shows it, comes
    back where it was drawn, however the page is turned"""
    import io

    np = pytest.importorskip("numpy")
    pdfium = pytest.importorskip("pypdfium2")
    from pypdf.generic import DecodedStreamObject, NameObject

    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(612, 792)
    drawn = DecodedStreamObject()
    drawn.set_data(b"0 g 100 100 100 200 re f")  # x 100 to 200, y 100 to 300
    page[NameObject("/Contents")] = writer._add_object(drawn)
    if rotate:
        page.rotate(rotate)
    data = io.BytesIO()
    writer.write(data)
    document = pdfium.PdfDocument(data.getvalue())
    try:
        shown = np.asarray(document[0].render(scale=1, grayscale=True).to_pil().convert("L"))
    finally:
        document.close()
    ys, xs = np.nonzero(shown < 128)
    box = hw.page_box(page, xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    assert [round(float(v)) for v in box] == [100, 100, 200, 300]
    assert hw.shown_size(page) == ((792, 612) if rotate % 180 else (612, 792))


def test_hand_work_on_a_shared_page_is_cut_and_each_piece_goes_before_its_part(tmp_path):
    path, nb = _notebook(tmp_path, MAP)
    part_a = next(i for i, c in enumerate(nb["cells"]) if "(a) Power" in "".join(c["source"]))
    part_b = next(i for i, c in enumerate(nb["cells"]) if "(b) Efficiency" in "".join(c["source"]))
    handwork = _pdf(tmp_path / "hw.pdf", 2)  # matched by position
    placement = hw.place_handwork(path, nb, handwork)
    assert placement.matched == "position" and placement.pdf != handwork
    assert _placed(placement) == [(0, [0], "Hand work"), (part_a, [1], "Hand work (a)"),
                                  (part_b, [2], "Hand work (b)")]
    cut = round(395 + hw.OVERLAP)
    assert _boxes(placement.pdf) == [[0, 0, 612, 792], [0, 792 - cut, 612, 792],
                                     [0, 0, 612, 792 - round(395 - hw.OVERLAP)]]
    folder = placement.pdf.parent
    del placement  # the cut copy goes with it
    import gc

    gc.collect()
    assert not folder.exists()


def test_hand_work_labeled_with_the_shared_pages_label_is_cut_too(tmp_path):
    path, nb = _notebook(tmp_path, MAP)
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "hw.pdf", 1, ["(a), (b)"]))
    assert placement.matched == "labels" and [b.title for b in placement.blocks] == ["Hand work (a)", "Hand work (b)"]
    assert any("no page Statement" in w for w in placement.warnings)


def test_pieces_cut_by_the_sorter_go_by_their_labels(tmp_path):
    path, nb = _notebook(tmp_path, MAP)
    handwork = _pdf(tmp_path / "hw.pdf", 4, ["Statement", "(a)", "(b)", "(a), (b) +1"])
    placement = hw.place_handwork(path, nb, handwork)
    assert placement.matched == "labels" and placement.pdf == handwork and not placement.warnings
    assert [(b.pages, b.title) for b in placement.blocks] == [
        ([0], "Hand work"), ([1], "Hand work (a)"), ([2, 3], "Hand work (b)")]


# ---------------------------------------------------------------- scans


def test_scan_pieces_follow_the_page_code(tmp_path):
    x, y, size = SHARED["qr"]
    upright = [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]
    pieces = hw.part_regions(SHARED)
    from kilojoule.assignments._scan import scan_pieces

    # where the code was printed: the map's places
    found = scan_pieces(upright, SHARED)
    assert [p["label"] for p, _ in found] == ["(a)", "(b)"]
    for (_, (left, top, right, bottom)), (_, share_top, share_bottom) in zip(found, pieces):
        assert (left, right) == pytest.approx((0, 612), abs=0.01)
        assert (top, bottom) == pytest.approx((share_top * 792, share_bottom * 792), abs=0.01)
    # upside down: the code's corners turned about the page's middle
    turned = [(612 - u, 792 - v) for u, v in upright]
    (_, a), (_, b) = scan_pieces(turned, SHARED)
    assert a[1] == pytest.approx(792 - pieces[0][2] * 792, abs=0.01) and a[3] == pytest.approx(792, abs=0.01)
    assert b[1] == pytest.approx(0, abs=0.01)
    # shrunk to 90% about the top left: the cut moves up with it
    (_, a), _ = scan_pieces([(0.9 * u, 0.9 * v) for u, v in upright], SHARED)
    assert a[3] == pytest.approx(0.9 * pieces[0][2] * 792, abs=0.01)
    # corners that aren't a square's, or none: not cut
    assert scan_pieces([(0, 0), (10, 0), (300, 300), (0, 10)], SHARED) is None
    assert scan_pieces(None, SHARED) is None


def test_a_scanned_shared_page_is_sorted_into_its_parts_pieces(tmp_path):
    zxingcpp = pytest.importorskip("zxingcpp")
    pytest.importorskip("pypdfium2")
    import numpy as np
    from PIL import Image, ImageDraw

    from kilojoule.assignments import sort_scans

    key = "K7Q2MX"
    # a letter page at 150 dpi: a bar in (a), a bar in (b), and the page code
    dpi = 150
    page = Image.new("L", (1275, 1650), 255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((200, 200 * dpi // 72, 1000, 200 * dpi // 72 + 8), fill=0)  # (a)'s, 200 pt down
    draw.rectangle((200, 600 * dpi // 72, 1000, 600 * dpi // 72 + 8), fill=0)  # (b)'s, 600 pt down
    qr = Image.fromarray(np.asarray(zxingcpp.create_barcode(f"KJ1/{key}/2", zxingcpp.BarcodeFormat.QRCode)
                                    .to_image(scale=4, add_quiet_zones=False)))
    left, top = 1275 - 45 - qr.width, 1650 - 45 - qr.height
    page.paste(qr, (left, top))
    statement = Image.new("L", (1275, 1650), 255)
    statement.paste(Image.fromarray(np.asarray(zxingcpp.create_barcode(
        f"KJ1/{key}/1", zxingcpp.BarcodeFormat.QRCode).to_image(scale=4))), (1000, 1400))
    shared = dict(SHARED, code=f"KJ1/{key}/2",
                  qr=[left * 72 / dpi, top * 72 / dpi, qr.width * 72 / dpi])
    folder = tmp_path / "maps"
    folder.mkdir()
    (folder / "T-Worksheet.json").write_text(json.dumps({"notebook": "T.ipynb", "key": key, "pages": [
        dict(MAP[0], code=f"KJ1/{key}/1"), shared]}))
    # scanned upside down, a little off
    scanned = Image.new("L", page.size, 255)
    scanned.paste(page.rotate(180), (12, -9))
    scan = tmp_path / "Doe.pdf"
    statement.save(scan, save_all=True, append_images=[scanned], resolution=dpi)

    result = sort_scans(scan, folder)
    sorted_pdf = result.sorted[0].path
    assert list(pypdf.PdfReader(str(sorted_pdf)).page_labels) == ["Statement", "(a)", "(b)"]
    assert "shared pages cut into 2 pieces" in result.report()
    reader = pypdf.PdfReader(str(sorted_pdf))
    a, b = reader.pages[1], reader.pages[2]
    assert int(a.get("/Rotate", 0)) == 180 and int(b.get("/Rotate", 0)) == 180

    def bar(down):  # a bar's height in the scan page's own space (turned, and moved 9 px up)
        return 792 - (1650 - down * dpi / 72 - 4 - 9) * 72 / dpi

    def within(page, y):
        return float(page.cropbox.bottom) < y < float(page.cropbox.top)

    assert within(a, bar(200)) and not within(a, bar(600))
    assert within(b, bar(600)) and not within(b, bar(200))


# ------------------------------------------------------------ with LaTeX


def _shared_notebook():
    return notebook(
        md("# Steam turbine\nA power plant."),
        md("## Given\nSteam enters at 400 C."),
        md("## Solution"),
        md("### (a) Power output <!--[10 space=1/2]-->"),
        code("%%kilojoule\nWdot_T = mdot*(h[1] - h[2])  #[10 find]", find=[("Wdot_T", "kW")]),
        md("### (b) Efficiency <!--[15 space=1/2]-->"),
        code("%%kilojoule\neta = 0.8  #[15 find]", find=[("eta", "")]),
    )


@needs_latex
@pytest.mark.skipif(not _has_qrcode_sty(), reason="needs qrcode.sty")
@pytest.mark.parametrize("style", [None, "engrpaper"])
def test_a_printed_shared_page_has_its_parts_places_and_is_cut_where_they_are(tmp_path, style):
    if style and not subprocess.run(["kpsewhich", f"{style}.sty"], capture_output=True, text=True).stdout.strip():
        pytest.skip(f"needs {style}.sty")
    pytest.importorskip("zxingcpp")
    pytest.importorskip("pypdfium2")
    from kilojoule.assignments import read_scan, sort_scans

    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(_shared_notebook()))
    result = export_worksheet(path, style=style)
    assert [p["label"] for p in result.pages] == ["Statement", "(a), (b)"]
    shared = result.pages[1]
    (a, b) = shared["parts"]
    assert 0 < a["top"] < a["bottom"] < b["top"] < b["bottom"] < shared["paper"][1]
    # the page code's corners where the map says, as read from the page
    x, y, size = shared["qr"]
    corners = read_scan(result.pdf, dpi=300)[1].corners
    expected = [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]
    assert all(abs(cx - ex) < 1 and abs(cy - ey) < 1 for (cx, cy), (ex, ey) in zip(corners, expected))
    # the PDF itself, sorted as a scan: the shared page in two pieces, placed before their parts
    sorted_pdf = sort_scans(result.pdf, result.map, output=tmp_path / "sorted").sorted[0].path
    assert list(pypdf.PdfReader(str(sorted_pdf)).page_labels) == ["Statement", "(a)", "(b)"]
    nb = json.loads(path.read_text())
    placement = hw.place_handwork(path, nb, sorted_pdf, result.map)
    assert [b.title for b in placement.blocks] == ["Hand work", "Hand work (a)", "Hand work (b)"]
