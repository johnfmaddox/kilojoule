"""QR codes on worksheet pages, and extra-work sheets (roadmap feature 20,
step 7, D115-D117 and D119)"""

import json
import re
import shutil
import subprocess

import pytest

pypdf = pytest.importorskip("pypdf")

from kilojoule.assignments import _handwork as hw  # noqa: E402
from kilojoule.assignments import _worksheet as ws  # noqa: E402
from kilojoule.assignments import build_assignment, export_worksheet  # noqa: E402
from kilojoule.assignments.__main__ import main  # noqa: E402
from test_assignment_build import _assignment  # noqa: E402
from test_handwork import _entry, _notebook, _pdf, _placed  # noqa: E402
from test_worksheet import needs_pandoc, turbine  # noqa: E402

needs_latex = pytest.mark.skipif(
    (shutil.which("xelatex") is None and shutil.which("lualatex") is None and shutil.which("pdflatex") is None)
    or shutil.which("pandoc") is None, reason="needs LaTeX and pandoc")


@pytest.fixture
def qrcode(monkeypatch):
    """TeX has qrcode.sty, whatever this machine has"""
    monkeypatch.setattr(ws, "qrcode_available", lambda: True)


# ------------------------------------------------------------ the codes


def test_the_key_is_six_base32_characters_and_the_same_for_the_same_latex():
    key = ws.worksheet_key("\\begin{document}x\\end{document}")
    assert re.fullmatch(r"[A-Z2-7]{6}", key)
    assert key == ws.worksheet_key("\\begin{document}x\\end{document}")
    assert key != ws.worksheet_key("\\begin{document}y\\end{document}")


def test_page_codes():
    assert ws.page_code("K7Q2MX", 12) == "KJ1/K7Q2MX/12"
    assert ws.page_code("K7Q2MX", 12, "work") == "KJ1/K7Q2MX/12"
    assert ws.page_code("K7Q2MX", 5, "extra") == "KJ1X/K7Q2MX"


def test_codes_are_turned_on_after_the_layout_with_the_latexs_key(qrcode):
    latex = "\n".join(ws.latex_head() + ["x", "\\end{document}"])
    coded, key, warnings = ws.with_codes(latex)
    assert key == ws.worksheet_key(latex) and not warnings
    assert f"\\usepackage{{kjworksheet}}\n\\kjcodes{{{key}}}" in coded
    assert ws.with_codes(latex, codes=False) == (latex, None, [])


def test_without_qrcode_sty_there_are_no_codes_and_a_warning(monkeypatch):
    monkeypatch.setattr(ws, "qrcode_available", lambda: False)
    latex = "\n".join(ws.latex_head() + ["x", "\\end{document}"])
    coded, key, warnings = ws.with_codes(latex)
    assert coded == latex and key is None and "qrcode.sty" in warnings[0]


@needs_pandoc
def test_the_page_map_has_the_key_and_each_pages_code(tmp_path, qrcode):
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(turbine()))
    result = export_worksheet(path, pdf=False, extra=2)
    saved = json.loads(result.map.read_text())
    key = saved["key"]
    assert key == result.key and f"\\kjcodes{{{key}}}" in result.tex.read_text()
    assert [(p["label"], p["kind"], p["code"]) for p in saved["pages"]] == [
        ("Statement", "statement", f"KJ1/{key}/1"), ("(a)", "work", f"KJ1/{key}/2"),
        ("(b) 1/2", "work", f"KJ1/{key}/3"), ("(b) 2/2", "work", f"KJ1/{key}/4"),
        ("Extra 1", "extra", f"KJ1X/{key}"), ("Extra 2", "extra", f"KJ1X/{key}")]
    assert "\\kjextrapage{Extra 2}" in result.tex.read_text()
    assert f"key {key}" in result.report()
    # written again unchanged: the same key
    assert export_worksheet(path, pdf=False, extra=2).key == key
    assert export_worksheet(path, pdf=False, extra=1).key != key


@needs_pandoc
def test_a_worksheet_without_codes_has_no_key(tmp_path, qrcode):
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(turbine()))
    result = export_worksheet(path, pdf=False, codes=False)
    saved = json.loads(result.map.read_text())
    assert saved["key"] is None and "code" not in saved["pages"][0]
    assert "\\kjcodes" not in result.tex.read_text()


@needs_pandoc
def test_cli_worksheet_takes_extra_and_no_codes(tmp_path, qrcode, capsys):
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(turbine()))
    assert main(["worksheet", str(path), "--no-pdf", "--extra", "1", "--no-codes"]) == 0
    saved = json.loads((tmp_path / "T-Worksheet.json").read_text())
    assert saved["key"] is None and saved["pages"][-1]["label"] == "Extra 1"


# ------------------------------------------------------------ assignments


@needs_pandoc
def test_an_assignments_extra_sheets_come_before_its_appendix(tmp_path, qrcode):
    (tmp_path / "Tables.pdf").write_bytes(_pdf(tmp_path / "t.pdf", 1).read_bytes())
    manifest = _assignment(tmp_path, extra="extra: 2\n")
    result = build_assignment(manifest, pdf=False)
    labels = [p["label"] for p in result.pages]
    assert labels[-3:] == ["Extra 1", "Extra 2", "Appendix"]
    assert result.key and result.pages[0]["code"] == f"KJ1/{result.key}/1"
    assert json.loads(result.map.read_text())["key"] == result.key
    # the student versions carry the key with the map
    student = json.loads((tmp_path / "P1" / "student" / "P1.ipynb").read_text())
    assert student["metadata"]["kilojoule"]["worksheet"]["key"] == result.key
    assert build_assignment(manifest, pdf=False, extra=0, codes=False).key is None


@needs_pandoc
def test_an_assignments_extra_and_codes_are_checked(tmp_path, qrcode):
    manifest = _assignment(tmp_path, appendix=(), extra="extra: two\n")
    with pytest.raises(ValueError, match="extra"):
        build_assignment(manifest, pdf=False)
    other = tmp_path / "other"
    other.mkdir()
    manifest = _assignment(other, appendix=(), extra="codes: false\n")
    assert build_assignment(manifest, pdf=False).key is None


# ------------------------------------------------------------ hand work


def test_an_extra_sheet_follows_the_page_before_it(tmp_path):
    pages = [_entry(1, "Statement", "statement"), _entry(2, "(a)", "work", "a"),
             _entry(3, "(b) 1/2", "work", "b", (1, 2)), _entry(4, "(b) 2/2", "work", "b", (2, 2)),
             _entry(5, "Extra 1", "extra"), _entry(6, "Extra 2", "extra")]
    path, nb = _notebook(tmp_path, pages)
    part_a = next(i for i, c in enumerate(nb["cells"]) if "(a) Power" in "".join(c["source"]))
    part_b = next(i for i, c in enumerate(nb["cells"]) if "(b) Efficiency" in "".join(c["source"]))
    # the student put an extra sheet after (a) and left the other at the end
    handwork = _pdf(tmp_path / "hw.pdf", 6, ["Statement", "(a)", "Extra 1", "(b) 1/2", "(b) 2/2", "Extra 2"])
    placement = hw.place_handwork(path, nb, handwork)
    assert placement.matched == "labels"
    assert _placed(placement) == [(0, [0], "Hand work"), (part_a, [1, 2], "Hand work (a)"),
                                  (part_b, [3, 4, 5], "Hand work (b)")]


def test_an_extra_sheet_after_another_problems_page_isnt_this_problems(tmp_path):
    pages = [_entry(1, "Cover", "cover"),
             _entry(2, "P1 Statement", "statement", problem=1), _entry(3, "P1 (a)", "work", "a", problem=1),
             _entry(4, "P2 Statement", "statement", problem=2), _entry(5, "P2 (a)", "work", "a", problem=2),
             _entry(6, "Extra 1", "extra")]
    path, nb = _notebook(tmp_path, pages)
    nb["metadata"]["kilojoule"]["worksheet"]["problem"] = 1
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "scan.pdf", 6))
    assert sum(len(b.pages) for b in placement.blocks) == 3  # cover, statement, (a): not the extra sheet
    nb["metadata"]["kilojoule"]["worksheet"]["problem"] = 2
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "scan.pdf", 6))
    assert [(b.title, b.pages) for b in placement.blocks] == [("Hand work", [3]), ("Hand work (a)", [4, 5])]


# ------------------------------------------------------------ the PDF


def _has_qrcode_sty():
    kpsewhich = shutil.which("kpsewhich")
    return bool(kpsewhich) and bool(
        subprocess.run([kpsewhich, "qrcode.sty"], capture_output=True, text=True).stdout.strip())


@needs_latex
@pytest.mark.skipif(not _has_qrcode_sty(), reason="needs qrcode.sty")
@pytest.mark.parametrize("style", [None, "engrpaper"])
def test_the_pdfs_pages_carry_their_codes(tmp_path, style):
    if style and not subprocess.run(["kpsewhich", f"{style}.sty"], capture_output=True, text=True).stdout.strip():
        pytest.skip(f"needs {style}.sty")
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(turbine()))
    result = export_worksheet(path, extra=1, style=style)
    assert pypdf.PdfReader(result.pdf).page_labels == ["Statement", "(a)", "(b) 1/2", "(b) 2/2", "Extra 1"]
    zxingcpp = pytest.importorskip("zxingcpp")
    if shutil.which("pdftoppm") is None:
        pytest.skip("needs pdftoppm")
    from PIL import Image

    subprocess.run(["pdftoppm", "-r", "200", "-gray", "-png", str(result.pdf), str(tmp_path / "page")], check=True)
    read = [[r.text for r in zxingcpp.read_barcodes(Image.open(png))]
            for png in sorted(tmp_path.glob("page-*.png"))]
    assert read == [[p["code"]] for p in result.pages]
