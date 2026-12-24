"""kilojoule.assignments: hand work beside the code (roadmap feature 20,
step 5, D92): matching a hand-work PDF's pages to the worksheet's page
map, placing them before each part's heading in the PDF and HTML exports,
student versions carrying the map, and grading packets from the combined
PDFs"""

import json
import shutil

import pytest

pypdf = pytest.importorskip("pypdf")

from kilojoule.assignments import _handwork as hw  # noqa: E402
from kilojoule.assignments import export_student  # noqa: E402
from kilojoule.assignments._worksheet import _stale_student  # noqa: E402
from test_worksheet import turbine  # noqa: E402

needs_latex = pytest.mark.skipif(
    (shutil.which("xelatex") is None and shutil.which("lualatex") is None and shutil.which("pdflatex") is None)
    or shutil.which("pandoc") is None, reason="needs LaTeX and pandoc")

#: the turbine notebook's worksheet: (a) one page, (b) two
LABELS = ["Statement", "(a)", "(b) 1/2", "(b) 2/2"]


def _entry(page, label, kind, part=None, of=(1, 1), problem=None, question=None):
    return {"page": page, "label": label, "kind": kind, "problem": problem,
            "question": question if question is not None else (1 if kind == "work" else None), "part": part,
            "of": list(of)}


MAP = [_entry(1, "Statement", "statement"), _entry(2, "(a)", "work", "a"),
       _entry(3, "(b) 1/2", "work", "b", (1, 2)), _entry(4, "(b) 2/2", "work", "b", (2, 2))]


def _pdf(path, count, labels=None):
    """A PDF of `count` blank pages, labeled `labels`"""
    writer = pypdf.PdfWriter()
    for _ in range(count):
        writer.add_blank_page(612, 792)
    for n, label in enumerate(labels or []):
        writer.set_page_label(n, n, prefix=label, style=None)
    with open(path, "wb") as f:
        writer.write(f)
    return path


def _notebook(tmp_path, pages=MAP):
    nb = turbine()
    nb["metadata"]["kernelspec"]["display_name"] = "Python 3"
    nb["metadata"]["kilojoule"] = {"worksheet": {"file": "T-Worksheet.pdf", "problem": None, "pages": pages}}
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(nb))
    return path, nb


def _placed(placement):
    return [(b.before, b.pages, b.title) for b in placement.blocks]


# ------------------------------------------------------------ matching


def test_pages_are_matched_by_their_labels(tmp_path):
    path, nb = _notebook(tmp_path)
    # an annotated copy with (a) left out and (b) 2/2 first
    handwork = _pdf(tmp_path / "hw.pdf", 3, ["(b) 2/2", "Statement", "(b) 1/2"])
    assert pypdf.PdfReader(handwork).page_labels == ["(b) 2/2", "Statement", "(b) 1/2"]
    placement = hw.place_handwork(path, nb, handwork)
    assert placement.matched == "labels"
    part_b = next(i for i, c in enumerate(nb["cells"]) if "(b) Efficiency" in "".join(c["source"]))
    assert _placed(placement) == [(0, [1], "Hand work"), (part_b, [0, 2], "Hand work (b)")]
    assert any("no page (a)" in w for w in placement.warnings)


def test_pages_without_labels_are_matched_by_position(tmp_path):
    path, nb = _notebook(tmp_path)
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "scan.pdf", 4))
    assert placement.matched == "position"
    assert [b.title for b in placement.blocks] == ["Hand work", "Hand work (a)", "Hand work (b)"]
    assert placement.blocks[2].pages == [2, 3] and placement.blocks[2].level == 3


def test_a_scan_without_the_appendix_still_matches(tmp_path):
    pages = MAP + [_entry(5, "Appendix", "appendix"), _entry(6, "Appendix", "appendix", of=(2, 2))]
    path, nb = _notebook(tmp_path, pages)
    assert hw.place_handwork(path, nb, _pdf(tmp_path / "scan.pdf", 4)).matched == "position"
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "all.pdf", 6))
    assert sum(len(b.pages) for b in placement.blocks) == 4  # the appendix isn't placed


def test_a_pdf_the_map_doesnt_fit_goes_first_whole(tmp_path):
    path, nb = _notebook(tmp_path)
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "odd.pdf", 7))
    assert placement.matched == "whole" and _placed(placement) == [(0, list(range(7)), "Hand work")]
    assert "7 pages" in placement.warnings[0]
    del nb["metadata"]["kilojoule"]
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "odd.pdf", 2))
    assert placement.matched == "whole" and "no page map" in placement.warnings[0]


def test_an_assignment_map_gives_each_problem_its_pages(tmp_path):
    pages = [_entry(1, "Cover", "cover"),
             _entry(2, "P1 Statement", "statement", problem=1), _entry(3, "P1 (a)", "work", "a", problem=1),
             _entry(4, "P2 Statement", "statement", problem=2), _entry(5, "P2 (a)", "work", "a", problem=2),
             _entry(6, "P2 (b) 1/2", "work", "b", (1, 2), problem=2),
             _entry(7, "P2 (b) 2/2", "work", "b", (2, 2), problem=2)]
    path, nb = _notebook(tmp_path, pages)
    nb["metadata"]["kilojoule"]["worksheet"]["problem"] = 2
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "scan.pdf", 7))
    assert [(b.title, b.pages) for b in placement.blocks] == [
        ("Hand work", [3]), ("Hand work (a)", [4]), ("Hand work (b)", [5, 6])]
    nb["metadata"]["kilojoule"]["worksheet"]["problem"] = 1  # the first problem gets the cover
    placement = hw.place_handwork(path, nb, _pdf(tmp_path / "scan.pdf", 7))
    assert [(b.title, b.pages) for b in placement.blocks] == [("Hand work", [0, 1]), ("Hand work (a)", [2])]


def test_the_page_map_is_found_beside_the_notebook_or_in_an_assignment(tmp_path):
    nb = turbine()
    path = tmp_path / "P1" / "T.ipynb"
    path.parent.mkdir()
    path.write_text(json.dumps(nb))
    assert hw.find_page_map(path, nb) == ([], None, None)
    (tmp_path / "Exam-Worksheet.json").write_text(json.dumps(
        {"problems": [{"number": 1, "notebook": "P1/T.ipynb"}], "pages": MAP}))
    pages, problem, where = hw.find_page_map(path, nb)
    assert pages == MAP and problem == 1 and where.endswith("Exam-Worksheet.json")
    (path.parent / "T-Worksheet.json").write_text(json.dumps({"pages": MAP[:2]}))
    assert hw.find_page_map(path, nb)[:2] == (MAP[:2], None)
    assert hw.find_page_map(path, nb, page_map={"pages": MAP[:1]})[0] == MAP[:1]


# ---------------------------------------------------------------- output


def test_the_latex_includes_the_pages_and_bookmarks_them():
    placement = hw.Placement(None, [hw.Block(0, [0], "Hand work"), hw.Block(5, [2, 3], "Hand work (b)", 3)],
                             "position")
    nb = hw.with_placeholders({"cells": [{"cell_type": "markdown", "source": str(i)} for i in range(6)]}, placement)
    sources = [c["source"] for c in nb["cells"]]
    assert sources[0] == "KJHANDWORKBLOCK0" and sources[6] == "KJHANDWORKBLOCK1" and sources[7] == "5"
    tex = ("\\documentclass{article}\n    \\usepackage{hyperref}\n\\begin{document}\n    KJHANDWORKBLOCK0\n"
           "\\section{T}\n    KJHANDWORKBLOCK1\n\\end{document}")
    out = hw.latex_with_handwork(tex, placement, "hw.pdf")
    assert out.index("\\usepackage{pdfpages}") < out.index("\\usepackage{hyperref}")
    assert ("\\includepdf[pages={3},pagecommand={\\thispagestyle{empty}\\pdfbookmark[3]{Hand work (b)}"
            "{kjhandwork1}}]{hw.pdf}\n\\includepdf[pages={4},pagecommand={\\thispagestyle{empty}}]{hw.pdf}") in out
    assert "KJHANDWORK" not in out


def test_html_shows_the_pages_as_images(monkeypatch):
    monkeypatch.setattr(hw, "page_images", lambda pdf, pages, dpi=110: [b"\xff\xd8jpeg"] * len(pages))
    placement = hw.Placement(None, [hw.Block(1, [0, 1], "Hand work (a)", 3)], "position")
    nb = hw.html_cells({"cells": [{"cell_type": "markdown", "source": "x"}] * 2}, placement)
    html = nb["cells"][1]["source"]
    assert "<strong>Hand work (a)</strong>" in html and html.count('src="data:image/jpeg;base64,') == 2


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="needs pdftoppm")
def test_page_images_with_pdftoppm(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pypdfium2", None)  # use pdftoppm even where pypdfium2 is installed
    images = hw.page_images(_pdf(tmp_path / "two.pdf", 2), [1], dpi=20)
    assert len(images) == 1 and images[0][:2] in (b"\xff\xd8", b"\x89P")


# ----------------------------------------------- the map, carried along


def test_the_student_version_carries_the_worksheet_map(tmp_path):
    source = tmp_path / "T.ipynb"
    source.write_text(json.dumps(turbine()))
    result = export_student(source)
    assert "worksheet" not in result.notebook["metadata"]["kilojoule"]
    (tmp_path / "T-Worksheet.json").write_text(json.dumps({"pages": MAP}))
    assert _stale_student(source, MAP)  # the student version was written before the map
    result = export_student(source)
    carried = result.notebook["metadata"]["kilojoule"]["worksheet"]
    assert carried == {"file": "T-Worksheet.pdf", "problem": None, "key": None, "pages": MAP}
    assert _stale_student(source, MAP) == []
    result = export_student(source, worksheet={"file": "E.pdf", "problem": 2, "pages": MAP})
    assert result.notebook["metadata"]["kilojoule"]["worksheet"]["problem"] == 2


def test_the_worksheet_beside_the_solution_is_copied_for_students(tmp_path):
    source = tmp_path / "T.ipynb"
    source.write_text(json.dumps(turbine()))
    (tmp_path / "T-Worksheet.json").write_text(json.dumps({"pages": MAP}))
    result = export_student(source)
    assert not any(f.name == "T-Worksheet.pdf" for f in result.files)  # no PDF yet
    (tmp_path / "T-Worksheet.pdf").write_bytes(b"%PDF-1.4")
    result = export_student(source, overwrite=True)
    assert (tmp_path / "student" / "T-Worksheet.pdf").read_bytes() == b"%PDF-1.4"
    # an assignment's worksheet isn't beside the problem's solution
    result = export_student(source, overwrite=True, worksheet={"file": "E.pdf", "problem": 2, "pages": MAP})
    assert not any(f.name == "E.pdf" for f in result.files)


# --------------------------------------------------------------- packets


def _combined(path, marks, count):
    """A combined PDF with bookmarks (title, page)"""
    writer = pypdf.PdfWriter()
    for _ in range(count):
        writer.add_blank_page(612, 792)
    for title, page in marks:
        writer.add_outline_item(title=title, page_number=page)
    with open(path, "wb") as f:
        writer.write(f)


def test_packets_from_combined_pdfs_list_each_part(tmp_path):
    from kilojoule.rubric import build_grading_packets

    (tmp_path / "Combined").mkdir()
    marks = [("Hand work", 0), ("Steam turbine", 1), ("Given", 1), ("Hand work (a)", 2), ("(a) Power output", 3),
             ("Hand work (b)", 4), ("(b) Efficiency", 6)]
    _combined(tmp_path / "Combined" / "Doe, Jane-P1.pdf", marks, 7)
    result = build_grading_packets(["Doe, Jane", "Roe, Sam"], ["P1"], tmp_path / "Packets",
                                   combined=str(tmp_path / "Combined" / "{student}-{problem}.pdf"))
    assert any("Roe, Sam: no combined PDF" in w for w in result.warnings)
    reader = pypdf.PdfReader(result.files[0])
    text = reader.pages[0].extract_text()
    for line in ("Hand work 2", "Notebook 3", "Hand work (a) 4", "(a) Power output 5", "Hand work (b) 6",
                 "(b) Efficiency 8"):
        assert line in text
    assert len(reader.pages) == 1 + 7 + 1
    with pytest.raises(ValueError, match="replaces paper and code"):
        build_grading_packets(["X"], ["P1"], tmp_path / "P", code="x", combined="y")


# ------------------------------------------------------------ end to end


@needs_latex
def test_export_pdf_places_the_hand_work_before_each_part(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from kilojoule.export import export_pdf

    path, nb = _notebook(tmp_path)
    with PdfPages(tmp_path / "scan.pdf") as scan:  # xdvipdfmx can't include pypdf's blank pages
        for label in LABELS:
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.5, 0.5, f"hand work {label}")
            scan.savefig(fig)
            plt.close(fig)
    export_pdf(filename=str(path), handwork=str(tmp_path / "scan.pdf"), output=str(tmp_path / "out.pdf"))
    reader = pypdf.PdfReader(tmp_path / "out.pdf")
    marks = {}

    def walk(items):
        for item in items:
            if isinstance(item, list):
                walk(item)
            else:
                marks[item.title] = reader.get_destination_page_number(item)

    walk(reader.outline)
    assert marks["Hand work"] == 0 and marks["Hand work (a)"] < [p for t, p in marks.items() if t.startswith("(a)")][0]
    assert "hand work (b) 2/2" in reader.pages[marks["Hand work (b)"] + 1].extract_text()
    assert not list(tmp_path.glob("*handwork*"))  # intermediate files cleaned up
