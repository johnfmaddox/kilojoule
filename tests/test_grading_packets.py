# -*- coding: utf-8 -*-
"""Tests for kilojoule.rubric's grading packets: one PDF per problem with every
student's work on it, and splitting the marked packets back up."""

import json
import shutil

import pytest

pypdf = pytest.importorskip("pypdf")

from kilojoule.rubric import build_grading_packets, split_grading_packets  # noqa: E402


def _pdf(path, labels):
    """A PDF with one page per label, the label written on it"""
    from kilojoule.rubric._packets import stamp_page

    writer = pypdf.PdfWriter()
    for label in labels:
        stamp_page(writer.add_blank_page(612, 792), label)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer.write(path)
    return path


def _texts(path):
    return [page.extract_text() for page in pypdf.PdfReader(path).pages]


@pytest.fixture
def submissions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # printed exam: 1 title page, P1 on 2 pages, P2 on 1
    _pdf(tmp_path / "Paper" / "Doe, Jane.pdf", ["J title", "J p1a", "J p1b", "J p2"])
    _pdf(tmp_path / "Paper" / "Roe, Rick.pdf", ["R title", "R p1a", "R p1b", "R p2", "R extra"])
    _pdf(tmp_path / "Code" / "Doe, Jane-P1.pdf", ["J nb1"])
    _pdf(tmp_path / "Code" / "Roe, Rick-P2.pdf", ["R nb2"])
    return build_grading_packets(
        ["Doe, Jane", "Roe, Rick", "Poe, Ann"], ["P1", "P2"], "Packets",
        paper="Paper/{student}*.pdf", code="Code/{student}-{problem}.pdf",
        paper_pages=[2, 1], title_pages=1,
    )


def test_build_grading_packets(submissions, tmp_path):
    p1 = _texts(tmp_path / "Packets" / "P1-Grading.pdf")
    assert [t.split("Doe")[0].split("Roe")[0].split("Poe")[0].strip() for t in p1[1:]] == [
        "J p1a", "J p1b", "J nb1",
        "R p1a", "R p1b", "R p2", "R extra",  # 5-page scan: all pages after the title
        "",  # Ann: nothing submitted
    ]
    assert "Doe, Jane — P1" in p1[1]
    assert "Poe, Ann — P1: nothing submitted" in p1[-1]
    index = json.loads((tmp_path / "Packets" / "grading-packets.json").read_text(encoding="utf-8"))
    assert index["packets"][1]["contents_pages"] == 1
    assert [(e["student"], e["first_page"], e["pages"]) for e in index["packets"][1]["students"]] == [
        ("Doe, Jane", 1, 1), ("Roe, Rick", 2, 5), ("Poe, Ann", 7, 1),
    ]
    warnings = "\n".join(submissions.warnings)
    assert "Roe, Rick: paper exam has 5 pages, not 4" in warnings
    assert "Poe, Ann: no paper exam matches Paper/Poe, Ann*.pdf" in warnings
    assert "Doe, Jane: no notebook PDF matches Code/Doe, Jane-P2.pdf" in warnings


def _outline(reader, items=None):
    """The bookmarks as (title, page number), children in nested lists"""
    items = reader.outline if items is None else items
    return [_outline(reader, i) if isinstance(i, list) else (i.title, reader.get_destination_page_number(i))
            for i in items]


def _links(reader, page=0):
    """The page numbers the links on `page` go to, in order"""
    numbers = {p.indirect_reference.idnum: i for i, p in enumerate(reader.pages)}
    return [numbers[a.get_object()["/Dest"][0].idnum] for a in reader.pages[page]["/Annots"]]


def test_grading_packet_contents(submissions, tmp_path):
    reader = pypdf.PdfReader(tmp_path / "Packets" / "P1-Grading.pdf")
    lines = [" ".join(line.split()) for line in reader.pages[0].extract_text().splitlines()]
    assert lines[:2] == ["P1 grading packet", "3 students · 9 pages"]
    contents = " | ".join(lines[2:])
    assert contents == (
        "Doe, Jane 2 | Paper 2–3 | Code 4 | "
        "Roe, Rick 5 | Paper (whole scan) 5–8 | Code none | "
        "Poe, Ann 9 | Paper none | Code none"
    )
    # every line with pages links to its first page (pages count from 0 here)
    assert _links(reader) == [1, 1, 3, 4, 4, 8]
    assert _outline(reader) == [
        ("Contents", 0),
        ("Doe, Jane", 1), [("Paper", 1), ("Code", 3)],
        ("Roe, Rick", 4), [("Paper (whole scan)", 4)],
        ("Poe, Ann", 8),
    ]


def test_grading_packet_contents_continue_onto_more_pages(tmp_path):
    students = [f"Student {i:02d}" for i in range(1, 41)]
    result = build_grading_packets(students, ["P1"], tmp_path / "Packets", code=str(tmp_path / "{student}.pdf"))
    reader = pypdf.PdfReader(result.files[0])
    assert len(reader.pages) == 2 + 40  # two contents pages, a placeholder per student
    assert _links(reader, 0)[0] == 2
    assert _links(reader, 1)[-1] == 41
    assert "Student 40" in reader.pages[1].extract_text()
    assert _outline(reader)[-1] == ("Student 40", 41)
    index = json.loads((tmp_path / "Packets" / "grading-packets.json").read_text(encoding="utf-8"))
    assert index["packets"][0]["contents_pages"] == 2
    assert index["packets"][0]["students"][0]["first_page"] == 2


def test_grading_packet_contents_shrink_long_names(tmp_path):
    import re

    from kilojoule.rubric._packets import _bold_width, _contents_layout

    name = "Vandenberghe-Whitfield-Montgomery, Alexandra Elizabeth"
    result = build_grading_packets([name, "Doe, Jane"], ["P1"], tmp_path, code=str(tmp_path / "{student}.pdf"))
    content = pypdf.PdfReader(result.files[0]).pages[0].get_contents().get_data().decode("latin-1")
    sizes = {text: float(size) for size, text in re.findall(r"/Bold ([\d.]+) Tf [\d.]+ [\d.]+ Td \((.*?)\) Tj", content)}
    assert sizes["Doe, Jane"] == 11
    assert sizes[name] < 11
    column_width = _contents_layout(2, 0)[2]
    assert _bold_width(name, sizes[name]) + 0.556 * 11 * len("2") <= column_width  # clears its page number


def test_contents_layout_stays_on_the_page():
    from kilojoule.rubric._packets import _MARGIN, _contents_layout

    for subsections in (0, 1, 2):
        slots, pages, _ = _contents_layout(100, subsections)
        last_line = 15 + 13 * (subsections - 1) if subsections else 0  # below the section's first
        assert all(y - last_line >= _MARGIN and y < 792 - _MARGIN for _, _, y in slots)
        assert [page for page, _, _ in slots] == sorted(page for page, _, _ in slots)
        assert pages == slots[-1][0] + 1


def _mark(src, dest):
    from pypdf.annotations import FreeText

    writer = pypdf.PdfWriter(clone_from=src)
    writer.add_annotation(page_number=1, annotation=FreeText(text="-2", rect=(100, 600, 200, 640)))  # after the contents
    writer.write(dest)


def test_split_grading_packets(submissions, tmp_path):
    (tmp_path / "Marked").mkdir()
    for name in ("P1-Grading", "P2-Grading"):
        _mark(tmp_path / "Packets" / f"{name}.pdf", tmp_path / "Marked" / f"{name} (marked).pdf")
    _pdf(tmp_path / "Rubrics" / "Doe, Jane-Rubric.pdf", ["J rubric"])
    result = split_grading_packets("Packets", "Return/{student}.pdf", marked_dir="Marked",
                                   prepend="Rubrics/{student}-Rubric.pdf")
    jane = _texts(tmp_path / "Return" / "Doe, Jane.pdf")
    assert [t.split("Doe")[0].strip() for t in jane] == ["J rubric", "J title", "J p1a", "J p1b", "J nb1", "J p2"]
    annots = [p.get("/Annots") for p in pypdf.PdfReader(tmp_path / "Return" / "Doe, Jane.pdf").pages]
    assert annots[2] and annots[5]  # the markings on her first page of each packet
    assert len(_texts(tmp_path / "Return" / "Poe, Ann.pdf")) == 2  # a placeholder per problem
    assert any("Roe, Rick: nothing matches Rubrics/Roe, Rick-Rubric.pdf" in w for w in result.warnings)


def test_split_grading_packets_needs_matching_page_counts(submissions, tmp_path):
    (tmp_path / "Marked").mkdir()
    writer = pypdf.PdfWriter(clone_from=tmp_path / "Packets" / "P1-Grading.pdf")
    writer.add_blank_page(612, 792)
    writer.write(tmp_path / "Marked" / "P1-Grading.pdf")
    shutil.copy(tmp_path / "Packets" / "P2-Grading.pdf", tmp_path / "Marked")
    with pytest.raises(ValueError, match="has 10 pages, but P1-Grading.pdf was built with 9"):
        split_grading_packets("Packets", "Return/{student}.pdf", marked_dir="Marked")


def test_split_grading_packets_finds_one_marked_copy(submissions, tmp_path):
    (tmp_path / "Marked").mkdir()
    for name in ("P1-Grading_annotated.pdf", "P1-Grading (1).pdf"):
        shutil.copy(tmp_path / "Packets" / "P1-Grading.pdf", tmp_path / "Marked" / name)
    with pytest.raises(FileExistsError, match="more than one marked copy"):
        split_grading_packets("Packets", "Return/{student}.pdf", marked_dir="Marked")
    # unmarked packets in their own folder are used as they are
    result = split_grading_packets("Packets", "Return/{student}.pdf")
    assert len(result.files) == 3


def test_checks_pages_go_first_for_the_grader_and_not_back_to_the_student(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _pdf(tmp_path / "Code" / "Doe, Jane-P1.pdf", ["J nb1", "J nb2"])
    _pdf(tmp_path / "Checks" / "Doe, Jane-P1-Checks.pdf", ["J checks"])
    _pdf(tmp_path / "Checks" / "Roe, Rick-P1-Checks.pdf", ["R checks"])  # a check, no notebook PDF
    build_grading_packets(["Doe, Jane", "Roe, Rick", "Poe, Ann"], ["P1"], "Packets",
                          code="Code/{student}-{problem}.pdf", checks="Checks/{student}-{problem}-Checks.pdf")
    reader = pypdf.PdfReader(tmp_path / "Packets" / "P1-Grading.pdf")
    texts = [p.extract_text() for p in reader.pages]
    assert [t.split("Doe")[0].split("Roe")[0].split("Poe")[0].strip() for t in texts[1:]] == [
        "J checks", "J nb1", "J nb2", "R checks", "", ""]
    assert "Doe, Jane — P1 — Checks, for the grader" in texts[1]
    assert "Roe, Rick — P1: nothing submitted" in texts[5]
    contents = " | ".join(" ".join(line.split()) for line in texts[0].splitlines()[2:])
    assert contents == ("Doe, Jane 2 | Checks 2 | Code 3–4 | Roe, Rick 5 | Checks 5 | Code none | "
                        "Poe, Ann 7 | Checks none | Code none")
    index = json.loads((tmp_path / "Packets" / "grading-packets.json").read_text(encoding="utf-8"))
    assert [(e["first_page"], e["pages"], e["checks_pages"]) for e in index["packets"][0]["students"]] == [
        (1, 3, 1), (4, 2, 1), (6, 1, 0)]
    split_grading_packets("Packets", "Return/{student}.pdf")
    assert [t.split("Doe")[0].strip() for t in _texts(tmp_path / "Return" / "Doe, Jane.pdf")] == ["J nb1", "J nb2"]
    assert len(_texts(tmp_path / "Return" / "Roe, Rick.pdf")) == 1  # the page saying nothing was submitted


def test_checks_pages_come_before_a_combined_pdfs_parts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _pdf(tmp_path / "Combined" / "Doe, Jane-P1.pdf", ["J hand", "J code"])
    _pdf(tmp_path / "Checks" / "Doe, Jane-P1-Checks.pdf", ["J checks"])
    build_grading_packets(["Doe, Jane"], ["P1"], "Packets", combined="Combined/{student}-{problem}.pdf",
                          checks="Checks/{student}-{problem}-Checks.pdf")
    reader = pypdf.PdfReader(tmp_path / "Packets" / "P1-Grading.pdf")
    assert _outline(reader) == [("Contents", 0), ("Doe, Jane", 1), [("Checks", 1), ("Work", 2)]]
