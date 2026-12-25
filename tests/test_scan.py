"""Scanned worksheets sorted by their QR codes (roadmap feature 20, step 8,
D119 and D121)

The scans here are made in Python: pages drawn with Pillow, each with the
QR code its worksheet page would have, saved as an image PDF, as a
scanner writes one. The last test prints a real worksheet with LaTeX.
"""

import json
import shutil

import pytest

pypdf = pytest.importorskip("pypdf")
zxingcpp = pytest.importorskip("zxingcpp")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
from PIL import ImageDraw  # noqa: E402

try:
    import pypdfium2  # noqa: F401
except ImportError:  # pragma: no cover - depends on the environment
    if shutil.which("pdftoppm") is None:
        pytest.skip("needs pypdfium2 or pdftoppm to render pages", allow_module_level=True)

from kilojoule.assignments import _handwork as hw  # noqa: E402
from kilojoule.assignments import _scan as sc  # noqa: E402
from kilojoule.assignments import export_worksheet, load_maps, read_scan, sort_scans  # noqa: E402
from kilojoule.assignments.__main__ import main  # noqa: E402
from test_handwork import _entry, _notebook, _placed  # noqa: E402
from test_worksheet import turbine  # noqa: E402
from test_worksheet_codes import _has_qrcode_sty, needs_latex  # noqa: E402

KEY = "K7Q2MX"
MAP = [_entry(1, "Statement", "statement"), _entry(2, "(a)", "work", "a"),
       _entry(3, "(b) 1/2", "work", "b", (1, 2)), _entry(4, "(b) 2/2", "work", "b", (2, 2)),
       _entry(5, "Extra 1", "extra")]
LABELS = [e["label"] for e in MAP]


def _map(folder, key=KEY, name="T"):
    path = folder / f"{name}-Worksheet.json"
    pages = [dict(e, code=f"KJ1X/{key}" if e["kind"] == "extra" else f"KJ1/{key}/{e['page']}") for e in MAP]
    path.write_text(json.dumps({"notebook": f"{name}.ipynb", "key": key, "pages": pages}))
    return path


def _qr(code):
    return Image.fromarray(np.asarray(zxingcpp.create_barcode(code, zxingcpp.BarcodeFormat.QRCode).to_image(scale=4)))


def _sheet(code=None, ink=True, turn=0, copy=None):
    """A letter page at 150 dpi: some writing, `code` in the bottom right
    corner as kjworksheet.sty prints it, and a numbered copy's code
    (`copy`, its whole text) at the top right"""
    page = Image.new("L", (1275, 1650), 255)
    if ink:
        draw = ImageDraw.Draw(page)
        for y in range(200, 1000, 50):
            draw.line((150, y, 1000, y + 8), fill=0, width=3)
    if code:
        qr = _qr(code)
        page.paste(qr, (1275 - 30 - qr.width, 1650 - 30 - qr.height))
    if copy:
        qr = _qr(copy)
        page.paste(qr, (1275 - 30 - qr.width, 30))
    return page.rotate(turn) if turn else page


def _page(n, **kw):
    return _sheet(f"KJ1/{KEY}/{n}", **kw)


def _extra(**kw):
    return _sheet(f"KJ1X/{KEY}", **kw)


def _scan(path, sheets):
    sheets[0].save(path, save_all=True, append_images=sheets[1:], resolution=150)
    return path


def _labels(path):
    return list(pypdf.PdfReader(str(path)).page_labels)


def _turns(path):
    return [int(p.get("/Rotate", 0)) for p in pypdf.PdfReader(str(path)).pages]


# --------------------------------------------------------------- reading


def test_codes_are_read_with_the_pages_direction(tmp_path):
    scan = _scan(tmp_path / "s.pdf", [_page(2), _page(3, turn=180), _extra(), _sheet(), _sheet(ink=False)])
    pages = read_scan(scan)
    assert [(p.kind, p.key, p.number) for p in pages] == [
        ("page", KEY, 2), ("page", KEY, 3), ("extra", KEY, None), ("none", None, None), ("blank", None, None)]
    assert [p.rotation for p in pages[:3]] == [0, 180, 0]


def test_other_qr_codes_are_ignored(tmp_path):
    scan = _scan(tmp_path / "s.pdf", [_sheet("https://example.com"), _sheet("KJ1/lower1/2")])
    assert [p.kind for p in read_scan(scan)] == ["none", "none"]


# --------------------------------------------------------------- the maps


def test_maps_are_found_in_folders_and_student_versions(tmp_path):
    (tmp_path / "hw").mkdir()
    _map(tmp_path / "hw")
    (tmp_path / "hw" / "Old-Worksheet.json").write_text(json.dumps({"pages": MAP}))  # before step 7: no key
    path, nb = _notebook(tmp_path, pages=MAP)
    nb["metadata"]["kilojoule"]["worksheet"]["key"] = "ABCDEF"
    path.write_text(json.dumps(nb))
    found = load_maps([tmp_path / "hw", path])
    assert sorted(found) == ["ABCDEF", KEY]
    assert found[KEY][1].endswith("T-Worksheet.json")


def test_no_maps_with_keys_is_an_error(tmp_path):
    scan = _scan(tmp_path / "s.pdf", [_page(1)])
    with pytest.raises(ValueError, match="no page maps"):
        sort_scans(scan, tmp_path)


# --------------------------------------------------------------- sorting


def test_one_students_scan_is_sorted_into_the_maps_order(tmp_path):
    maps = _map(tmp_path)
    # out of order, (b) 1/2 upside down, a blank back, a plain sheet after (b) 1/2, an extra sheet after (a)
    scan = _scan(tmp_path / "Doe.pdf", [_page(1), _sheet(ink=False), _page(3, turn=180), _sheet(), _page(4),
                                        _page(2), _extra()])
    result = sort_scans(scan, maps)
    (s,) = result.sorted
    assert s.path == tmp_path / "sorted" / "Doe.pdf" and s.key == KEY and not s.missing
    assert _labels(s.path) == ["Statement", "(a)", "(a) +1", "(b) 1/2", "(b) 1/2 +1", "(b) 2/2"]
    assert _turns(s.path) == [0, 0, 0, 180, 0, 0]
    assert [p.index for p in s.pages] == [0, 5, 6, 2, 3, 4]
    assert [p.where() for p in result.blank] == ["Doe.pdf p. 2"]
    report = result.report()
    assert "Doe.pdf: 6 pages, 2 added" in report
    assert "extra sheet: Doe.pdf p. 7 as (a) +1" in report
    assert "added: Doe.pdf p. 4 as (b) 1/2 +1" in report
    assert "left out as blank: Doe.pdf p. 2" in report
    assert (tmp_path / "sorted" / sc.REPORT).read_text(encoding="utf-8") == report + "\n"


def test_a_page_whose_code_didnt_read_fills_its_gap(tmp_path):
    maps = _map(tmp_path)
    scan = _scan(tmp_path / "s.pdf", [_page(1), _page(2), _sheet(), _page(4)])
    (s,) = sort_scans(scan, maps).sorted
    assert _labels(s.path) == ["Statement", "(a)", "(b) 1/2", "(b) 2/2"]
    assert [p.guessed for p in s.pages] == [False, False, True, False]
    assert "guessed: s.pdf p. 3 is (b) 1/2" in sort_scans(scan, maps, write=False).report()


@pytest.mark.parametrize("sheets, labels", [
    # at the start, before page 2
    (lambda: [_sheet(), _page(2), _page(3), _page(4)], ["Statement", "(a)", "(b) 1/2", "(b) 2/2"]),
    # at the end: the next work page
    (lambda: [_page(1), _page(2), _page(3), _sheet()], ["Statement", "(a)", "(b) 1/2", "(b) 2/2"]),
    # two between 1 and 4, but only one page missing: added, not guessed
    (lambda: [_page(1), _sheet(), _sheet(), _page(3), _page(4)], ["Statement", "Statement +1", "Statement +2",
                                                                 "(b) 1/2", "(b) 2/2"]),
    # after the last work page there's only the extra sheet: added
    (lambda: [_page(1), _page(2), _page(3), _page(4), _sheet()], LABELS[:4] + ["(b) 2/2 +1"]),
])
def test_gaps_are_filled_only_exactly(tmp_path, sheets, labels):
    (s,) = sort_scans(_scan(tmp_path / "s.pdf", sheets()), _map(tmp_path)).sorted
    assert _labels(s.path) == labels


def test_a_page_scanned_twice_is_kept(tmp_path):
    scan = _scan(tmp_path / "s.pdf", [_page(1), _page(2), _page(2), _page(3), _page(4)])
    result = sort_scans(scan, _map(tmp_path))
    (s,) = result.sorted
    assert _labels(s.path) == ["Statement", "(a)", "(a) +1", "(b) 1/2", "(b) 2/2"]
    assert "again: s.pdf p. 3 as (a) +1" in result.report()


def test_a_stack_is_split_where_a_page_comes_again(tmp_path):
    scan = _scan(tmp_path / "stack.pdf", [_page(1), _page(2), _page(3), _page(4),
                                          _page(2, turn=180), _page(1, turn=180), _page(4, turn=180),
                                          _page(1), _page(2), _extra(), _page(3)])
    result = sort_scans(scan, _map(tmp_path), stack=True, output=tmp_path / "out")
    assert [s.path.name for s in result.sorted] == ["stack-01.pdf", "stack-02.pdf", "stack-03.pdf"]
    assert [_labels(s.path) for s in result.sorted] == [
        LABELS[:4], ["Statement", "(a)", "(b) 2/2"], ["Statement", "(a)", "(a) +1", "(b) 1/2"]]
    assert [s.missing for s in result.sorted] == [[], ["(b) 1/2"], ["(b) 2/2"]]
    assert _turns(result.sorted[1].path) == [180, 180, 180]
    assert "missing: (b) 1/2" in result.report()


def test_a_students_first_page_that_didnt_read_stays_with_them(tmp_path):
    scan = _scan(tmp_path / "stack.pdf", [_page(1), _page(2), _page(3), _page(4), _sheet(), _page(2), _page(3)])
    result = sort_scans(scan, _map(tmp_path), stack=True)
    assert [_labels(s.path) for s in result.sorted] == [LABELS[:4], ["Statement", "(a)", "(b) 1/2"]]
    assert result.sorted[1].pages[0].guessed
    # an unread page that doesn't fit the next student's first pages stays where it is
    scan = _scan(tmp_path / "stack.pdf", [_page(1), _page(2), _page(3), _page(4), _sheet(), _page(1), _page(3)])
    result = sort_scans(scan, _map(tmp_path), stack=True)
    assert [_labels(s.path) for s in result.sorted] == [LABELS[:4] + ["(b) 2/2 +1"], ["Statement", "(b) 1/2"]]


def test_a_scan_of_two_worksheets_is_split_by_key(tmp_path):
    maps = [_map(tmp_path), _map(tmp_path, key="ABCDEF", name="U")]
    other = _sheet("KJ1/ABCDEF/1")
    result = sort_scans(_scan(tmp_path / "s.pdf", [_page(1), _page(2), other]), maps)
    assert [(s.path.name, s.key) for s in result.sorted] == [("s-01.pdf", KEY), ("s-02.pdf", "ABCDEF")]
    assert result.sorted[1].map.endswith("U-Worksheet.json")


def test_a_worksheet_not_in_the_maps_is_left_as_scanned(tmp_path):
    result = sort_scans(_scan(tmp_path / "s.pdf", [_sheet("KJ1/ABCDEF/2"), _sheet("KJ1/ABCDEF/1")]), _map(tmp_path))
    (s,) = result.sorted
    assert _labels(s.path) == ["+1", "+2"] and [p.index for p in s.pages] == [0, 1]
    assert "worksheet ABCDEF isn't among the maps" in result.report()


def test_scans_with_the_same_name_dont_overwrite_each_other(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    scans = [_scan(tmp_path / d / "Doe.pdf", [_page(1)]) for d in "ab"]
    result = sort_scans(scans, _map(tmp_path), output=tmp_path / "out")
    assert [s.path.name for s in result.sorted] == ["Doe.pdf", "Doe-2.pdf"]


def test_the_output_may_not_overwrite_a_scan(tmp_path):
    scan = _scan(tmp_path / "s.pdf", [_page(1)])
    with pytest.raises(ValueError, match="one of the scans"):
        sort_scans(scan, _map(tmp_path), output=tmp_path)


def test_a_dry_run_writes_nothing(tmp_path):
    result = sort_scans(_scan(tmp_path / "s.pdf", [_page(2), _page(1)]), _map(tmp_path), write=False)
    assert result.sorted[0].path is None and not (tmp_path / "sorted").exists()
    assert [p.label for p in result.sorted[0].pages] == ["Statement", "(a)"]


# ---------------------------------------------------- hand work and the CLI


def test_hand_work_takes_the_sorted_pdf_as_it_is(tmp_path):
    path, nb = _notebook(tmp_path, pages=MAP)
    scan = _scan(tmp_path / "s.pdf", [_sheet(), _page(1), _page(2), _extra(), _page(3), _page(4)])
    (s,) = sort_scans(scan, _map(tmp_path)).sorted
    # a plain sheet before page 1 isn't page 1's gap (page 1 is there): it goes first
    assert _labels(s.path) == ["+1", "Statement", "(a)", "(a) +1", "(b) 1/2", "(b) 2/2"]
    placement = hw.place_handwork(path, nb, s.path)
    part_a = next(i for i, c in enumerate(nb["cells"]) if "(a) Power output" in "".join(c["source"]))
    part_b = next(i for i, c in enumerate(nb["cells"]) if "(b) Efficiency" in "".join(c["source"]))
    assert placement.matched == "labels" and not placement.warnings
    assert _placed(placement) == [(0, [0, 1], "Hand work"), (part_a, [2, 3], "Hand work (a)"),
                                  (part_b, [4, 5], "Hand work (b)")]


def test_hand_work_puts_an_added_page_before_any_coded_page_at_the_start(tmp_path):
    path, nb = _notebook(tmp_path, pages=MAP)
    writer = pypdf.PdfWriter()
    for n, label in enumerate(["+1", "Statement", "(a)"]):
        writer.add_blank_page(612, 792)
        writer.set_page_label(n, n, prefix=label)
    with open(tmp_path / "h.pdf", "wb") as f:
        writer.write(f)
    placement = hw.place_handwork(path, nb, tmp_path / "h.pdf")
    assert placement.matched == "labels" and _placed(placement)[0] == (0, [0, 1], "Hand work")


def test_the_command_line(tmp_path, capsys):
    (tmp_path / "maps").mkdir()
    (tmp_path / "scans").mkdir()
    maps = _map(tmp_path / "maps")
    _scan(tmp_path / "scans" / "Doe.pdf", [_page(2), _page(1)])
    _scan(tmp_path / "scans" / "Roe.pdf", [_page(1)])
    assert main(["scan", str(tmp_path / "scans"), "--map", str(maps.parent), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "(not written): 2 pages, from Doe.pdf" in out and not (tmp_path / "scans" / "sorted").exists()
    assert main(["scan", str(tmp_path / "scans"), "-m", str(maps), "-o", str(tmp_path / "out")]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["Doe.pdf", "Roe.pdf", sc.REPORT]
    assert main(["scan", str(tmp_path / "scans"), "-m", str(tmp_path / "scans")]) == 1
    assert "not sorted: no page maps" in capsys.readouterr().out


# ------------------------------------------------------- a real worksheet


@needs_latex
@pytest.mark.skipif(not _has_qrcode_sty(), reason="needs qrcode.sty")
def test_a_printed_and_scanned_worksheet_is_sorted(tmp_path):
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(turbine()))
    ws = export_worksheet(path, extra=1)
    images = list(sc._render(ws.pdf, 150))
    # handed in out of order, (a) upside down, the extra sheet after (b) 1/2, and the statement left out
    scan = _scan(tmp_path / "Doe.pdf", [images[3], images[2], images[4], images[1].rotate(180)])
    result = sort_scans(scan, ws.map)
    (s,) = result.sorted
    assert _labels(s.path) == ["(a)", "(b) 1/2", "(b) 1/2 +1", "(b) 2/2"]
    assert _turns(s.path) == [180, 0, 0, 0] and s.missing == ["Statement"]


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="needs pdftoppm")
def test_pages_are_rendered_by_pdftoppm_without_pypdfium2(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pypdfium2", None)  # import fails
    scan = _scan(tmp_path / "s.pdf", [_page(n) for n in (3, 1, 2, 4, 1, 2, 3, 4, 1, 2, 3)])
    assert [p.number for p in read_scan(scan)] == [3, 1, 2, 4, 1, 2, 3, 4, 1, 2, 3]
    assert [im.size for im in sc._render(scan, 72, [1, 10])] == [(612, 792)] * 2
