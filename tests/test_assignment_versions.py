"""Assignments whose copies differ (roadmap feature 22, step 4, D131,
D134): problems listed by ID, `draw:`, `versions:`, each copy's body and
page list, rubrics and the key by version, and grading by copy"""

import csv
import json
import random
import re
import shutil

import pytest

from kilojoule.assignments import build_assignment, load_maps, plan_deal, read_dealt
from kilojoule.assignments import _worksheet as ws
from kilojoule.assignments._dealt import _deal_options, parse_versions, rubric_items
from kilojoule.problems import _vary
from kilojoule.rubric import combine_rubrics
from kilojoule.rubric._frontmatter import front_matter_items
from kilojoule.rubric._render import ENTRY_OPTIONS
from kilojoule.rubric._scores import score_rows
from test_assignment_build import needs_latex
from test_worksheet import needs_pandoc

BANK = 'schema = 1\nprefix = "HT"\ntitle = "Heat transfer"\n[applies_to]\ngeometry = ["rod", "plate"]\n'


def _md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def _code(source, outputs=()):
    return {"cell_type": "code", "metadata": {}, "execution_count": 1, "outputs": list(outputs), "source": source}


def _answer(x):
    """What a %%showcalc cell saves for ``q = x  #[4 find]``"""
    find = [{"target": "q", "units": "W", "value": {"base": float(x), "base_units": "W", "units": "W"}}]
    return {"output_type": "display_data", "data": {"text/plain": "q"}, "metadata": {"kilojoule": {
        "find": find}}}


def _problem(folder, name, pid=None, vary="5,6,7,8,9,10", parts=1, geometry="rod", points=4):
    """A problem folder whose given varies (``vary=None``: it doesn't)"""
    folder = folder / name
    folder.mkdir(parents=True)
    marker = f"  #[vary={vary}]" if vary else ""
    cells = [_md(f"# {name}\nThe rod is $5\\ \\mathrm{{m}}$<!--[given x]--> long." if vary
                 else f"# {name}\nThe rod is long."),
             _md("## Given"), _code(f"x = Quantity(5, 'm'){marker}"), _md("## Solution")]
    for k in range(parts):
        cells += [_md(f"### ({chr(97 + k)}) Heat rate"),
                  _code(f"%%showcalc\nq = x  #[{points} find]", [_answer(5)])]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                      "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    (folder / f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    pid = f'id = "{pid}"\n' if pid else 'id = "HT-0900"\n'
    (folder / "problem.toml").write_text(
        f'schema = 1\n{pid}title = "{name}"\nkind = ["exam"]\n[applies_to]\ngeometry = "{geometry}"\n',
        encoding="utf-8")
    return folder


@pytest.fixture
def course(tmp_path, monkeypatch):
    """A course folder with a bank of four problems and an exam's folder"""
    monkeypatch.setattr(ws, "qrcode_available", lambda: True)
    monkeypatch.setattr(_vary, "run_version", lambda path, plan, **kw: _vary.RunResult())
    bank = tmp_path / "Bank"
    bank.mkdir()
    (bank / "bank.toml").write_text(BANK, encoding="utf-8")
    _problem(bank, "Rod", "HT-0001")
    _problem(bank, "Fin", "HT-0002", parts=2)
    _problem(bank, "Bar", "HT-0003", vary=None)
    _problem(bank, "Plate", "HT-0004", geometry="plate")
    (tmp_path / "kilojoule.toml").write_text('[problems]\nbanks = ["Bank"]\n', encoding="utf-8")
    (tmp_path / _vary.SALT_FILE).write_text("salt\n", encoding="utf-8")
    (tmp_path / "Exam").mkdir()
    return tmp_path


def _manifest(course, problems, extra=""):
    path = course / "Exam" / "Exam-Rubric.md"
    path.write_text(f"---\ntitle: Exam 1\nauthor: student_name\nproblems:\n{problems}{extra}---\n\nClosed book.\n",
                    encoding="utf-8")
    return path


POOL = "  - HT-0001   # Rod\n  - draw: 1\n    from: [HT-0002, HT-0003, HT-0004]\n"


# ------------------------------------------------------------ the file


def test_entries_are_strings_or_have_options():
    front = ("problems:\n  - HT-0142      # Cylinder in crossflow\n  - draw: 1\n    from: [HT-0150, 'P 2/P2.ipynb']\n"
             "  - draw: 2\n    where: {geometry: tube bank, kind: [exam, quiz]}\n"
             "  - problem: P4/P4.ipynb   # by path\n    version: C\n"
             "  - draw: 1\n    from:\n      - A.ipynb\n      - B.ipynb\n    version: B\n"
             "  - draw: 1\n    where:\n      geometry: rod\n      kind: exam\n"
             "  - \"Title: P5.ipynb\"\n  - Note: P6.ipynb\nversions: 4\n")
    assert front_matter_items(front, "problems", ENTRY_OPTIONS) == [
        "HT-0142", {"draw": "1", "from": ["HT-0150", "P 2/P2.ipynb"]},
        {"draw": "2", "where": {"geometry": "tube bank", "kind": ["exam", "quiz"]}},
        {"problem": "P4/P4.ipynb", "version": "C"}, {"draw": "1", "from": ["A.ipynb", "B.ipynb"], "version": "B"},
        {"draw": "1", "where": {"geometry": "rod", "kind": "exam"}}, "Title: P5.ipynb", "Note: P6.ipynb"]
    assert front_matter_items("problems: [A.ipynb, B.ipynb]\n", "problems", ENTRY_OPTIONS) == ["A.ipynb", "B.ipynb"]
    assert front_matter_items("title: X\n", "problems", ENTRY_OPTIONS) is None
    with pytest.raises(ValueError, match="can't read the line"):
        front_matter_items("problems:\n  - A.ipynb\n    stray\n", "problems", ENTRY_OPTIONS)


def test_versions_are_a_count_letters_or_per_copy():
    assert parse_versions(None) == ["A"] and parse_versions("4") == ["A", "B", "C", "D"]
    assert parse_versions("2  # two") == ["A", "B"]
    assert parse_versions(["b", "D"]) == ["B", "D"] and parse_versions("per-copy") == "per-copy"
    for bad in ("many", "0", ["B", "B"], ["1"]):
        with pytest.raises(ValueError, match="versions"):
            parse_versions(bad)


@pytest.mark.parametrize("problems, message", [
    ("  - HT-0099\n", "lists HT-0099"),
    ("  - draw: 4\n    from: [HT-0001, HT-0002]\n", "draw: 4, but from: gives 2"),
    ("  - draw: some\n    from: [HT-0001]\n", "how many problems to draw"),
    ("  - draw: 1\n", "from: .* or where:"),
    ("  - draw: 1\n    where: {colour: red}\n", "no bank has the facet"),
    ("  - draw: 1\n    where: {geometry: sphere}\n", "gives 0"),
    ("  - HT-0001\n  - HT-0001\n", "problems 1 and 2"),
    ("  - problem: HT-0003\n    version: B\n", "no varied givens"),
])
def test_entries_that_cant_be_used_say_why(course, problems, message):
    with pytest.raises(ValueError, match=message):
        plan_deal(_manifest(course, problems), 4)


# ------------------------------------------------------------- dealing


def test_neighbors_get_different_versions_and_problems(course):
    deal = plan_deal(_manifest(course, POOL, "versions: 4\n"), 12)
    assert [h.version for h in deal.hands] == list("ABCD") * 3
    drawn = [h.choices[1].id for h in deal.hands]
    assert all(a != b for a, b in zip(drawn, drawn[1:]))
    assert {drawn.count(i) for i in set(drawn)} == {4}
    # a problem with nothing varied is version A on every copy; the others are the copy's version
    for hand in deal.hands:
        assert hand.choices[0].version == hand.version and hand.choices[0].label == f"HT-0001 {hand.version}"
        if hand.choices[1].id == "HT-0003":
            assert hand.choices[1].version == "A" and hand.choices[1].label == "HT-0003"
    # the same deal again, and more copies continue it
    more = plan_deal(_manifest(course, POOL, "versions: 4\n"), 15)
    assert more.hands[:12] == deal.hands


def test_a_problem_drawn_has_one_number(course):
    deal = plan_deal(_manifest(course, "  - draw: 2\n    where: {kind: exam}\n"), 6)
    assert [[o.id for o in s.options] for s in deal.slots] == [["HT-0001", "HT-0003"], ["HT-0002", "HT-0004"]]
    assert _deal_options(1, 3, random.Random(1)) == [0, 0, 0]


def test_a_version_for_everybody_and_one_for_each_copy(course):
    deal = plan_deal(_manifest(course, "  - problem: HT-0001\n    version: C\n"), 3)
    assert {h.choices[0].version for h in deal.hands} == {"C"} and not deal.dealt and deal.letters == ["A"]
    deal = plan_deal(_manifest(course, "  - HT-0001\n", "versions: per-copy\n"), 3)
    assert [h.version for h in deal.hands] == ["A", "B", "C"]


# ------------------------------------------------------------ building


def _built(course, problems=POOL, extra="versions: 3\ncopies: 6\n", **options):
    manifest = _manifest(course, problems, extra)
    result = build_assignment(manifest, pdf=False, **options)
    return manifest, result, json.loads(result.map.read_text(encoding="utf-8"))


@needs_pandoc
def test_each_copy_has_its_own_body_and_record(course):
    manifest, result, saved = _built(course)
    tex = (course / "Exam" / "Exam-Copies.tex").read_text(encoding="utf-8")
    bodies = re.split(r"\\kjstartcopy\[\]\{(\d+)\}", tex)[1:]
    assert bodies[::2] == result.copies
    for number, text in zip(bodies[::2], bodies[1::2]):
        hand = saved["dealt"][number]
        assert f"\\kjversion{{{hand['version']}}}" in text
        choices = [next(c for c in p["choices"] if c["label"] == label)
                   for p, label in zip(saved["problems"], hand["problems"])]
        assert f"\\kjproblem{{2}}{{{choices[1]['title']}}}" in text
        assert f"\\({choices[0]['values']['x'].split()[0]}\\ \\mathrm{{m}}\\)" in text
        assert f"Problem 1 & Rod & {4}" in text
    assert saved["problems"][0]["choices"][0]["values"] == {"x": "5 m"}
    assert {c["version"] for c in saved["problems"][0]["choices"]} == {"A", "B", "C"}
    # built again, the numbers and what they were dealt are the same
    _, again, saved_again = _built(course)
    assert again.copies == result.copies and saved_again["dealt"] == saved["dealt"]
    # another deal is another worksheet
    _, other, _ = _built(course, extra="versions: 2\ncopies: 6\n")
    assert other.key != result.key and not set(other.copies) & set(result.copies)
    assert "versions dealt: A to 2, B to 2, C to 2; P2 drawn: HT-0002 on 2" in result.report()
    assert "P1, HT-0001 B: Rod (4 points)" in result.report()


@needs_pandoc
def test_a_copy_with_other_pages_has_its_own_page_list(course):
    manifest, result, saved = _built(course)
    pages = load_maps(result.map)[result.key]
    for number, hand in saved["dealt"].items():
        labels = [e["label"] for e in pages.pages_of(number)]
        fin = hand["problems"][1].startswith("HT-0002")  # which has a part (b)
        assert ("P2 (b)" in labels) == fin
    assert len(saved["page_lists"]) == 1


@needs_pandoc
def test_what_a_bank_problem_gets_goes_beside_the_assignment(course):
    manifest, result, saved = _built(course)
    made = course / "Exam" / "Exam-Problems" / "HT-0001"
    assert (made / "Student" / "Rod.ipynb").is_file() and (made / "Instructor" / "Rubric" / "Rod-Rubric.md").is_file()
    assert (made / "Versions" / "B" / "Student" / "Rod.ipynb").is_file()
    assert (made / "Versions" / "B" / "Instructor" / "Rod-Answers.toml").is_file()
    bank = course / "Bank" / "Rod"
    assert not (bank / "Student").exists() and not (bank / "Instructor").exists()
    assert (bank / "Versions" / "B" / "Rod.ipynb").is_file()
    student = json.loads((made / "Versions" / "B" / "Student" / "Rod.ipynb").read_text(encoding="utf-8"))
    carried = student["metadata"]["kilojoule"]["worksheet"]
    assert carried["version"] == "B" and carried["problem"] == 1 and carried["numbered"]


@needs_pandoc
def test_the_combined_rubric_and_a_copys_own(course):
    manifest, result, saved = _built(course)
    text = combine_rubrics(manifest)
    assert "## Problem 1: Rod" in text and "## Problem 2 (1 of 3): Fin" in text and "versions:" not in text
    ids = [r.id for r in score_rows(text)]
    assert "P1.a.1" in ids and "P2-1.b.1" in ids and "P2-3.a.1" in ids and "P2" not in ids
    number = next(n for n, h in saved["dealt"].items() if h["problems"][1].startswith("HT-0002"))
    own = combine_rubrics(manifest, copy=number)
    assert "## Problem 2: Fin" in own and "of 3" not in own
    assert [c.label for *_, c in rubric_items(manifest, number)] == saved["dealt"][number]["problems"]
    with pytest.raises(KeyError, match="isn't in Exam-Worksheet.json"):
        combine_rubrics(manifest, copy="00000")


@needs_pandoc
def test_the_key_has_each_versions_values_and_answers(course):
    manifest, result, saved = _built(course)
    key = result.answer_key.read_text(encoding="utf-8")
    assert result.answer_key.name == "Exam-Key.tex" and key.count("Problem 1: Rod") == 3
    b = next(c for c in saved["problems"][0]["choices"] if c["version"] == "B")
    assert f"$x$ & ${b['values']['x'].split()[0]}\\ \\mathrm{{m}}$" in key
    assert all(f"\\textbf{{{n}}}" in key for n in result.copies)


@needs_pandoc
def test_the_key_falls_back_on_the_find_answers(course):
    from kilojoule.assignments._key import key_latex

    notebook = course / "Bank" / "Rod" / "Rod.ipynb"
    notebook.write_text(notebook.read_text(encoding="utf-8").replace("#[4 find]", "#[find]"), encoding="utf-8")
    manifest = _manifest(course, "  - HT-0001\n", "versions: 2\ncopies: 2\n")
    result = build_assignment(manifest, pdf=False)
    latex, warnings = key_latex("Exam 1", result.deal, result.choices, result.copies)
    assert "$5\\ \\mathrm{W}$" in latex and "items have no values" in latex and warnings == []


def test_a_bank_problems_title_is_the_banks(course):
    notebook = course / "Bank" / "Rod" / "Rod.ipynb"
    notebook.write_text(notebook.read_text(encoding="utf-8").replace("# Rod", "# Example 1.1c: Rod"),
                        encoding="utf-8")
    result = build_assignment(_manifest(course, "  - HT-0001\n", "versions: 2\ncopies: 2\n"), pdf=False)
    assert {c.title for c in result.choices} == {"Rod"}
    for path in (result.tex, result.answer_key, result.choices[0].rubric):
        text = path.read_text(encoding="utf-8")
        assert "Rod" in text and "Example 1.1c" not in text


def test_a_warning_for_several_versions_is_said_once(course):
    from kilojoule.assignments._assignment import _said_once

    deal = plan_deal(_manifest(course, POOL, "versions: 3\n"), 6)
    assert _said_once(["P1, HT-0001 A: no points", "P1, HT-0001 B: no points", "other", "P1, HT-0001 C: no points",
                       "P1, HT-0001 B: late", "P2, HT-0003: no points"], deal) == [
        "P1, HT-0001: no points", "other", "P1, HT-0001 B: late", "P2, HT-0003: no points"]


def test_pictures_placed_on_the_page_get_a_second_pass(tmp_path, monkeypatch):
    from kilojoule import _pdf_export

    passes = []

    def compile_latex(tex, engine, passes=2, _said=passes):
        _said.append(passes)
        tex.with_suffix(".aux").write_text(aux, encoding="utf-8")
        tex.with_suffix(".pdf").write_bytes(b"")
        return tex.with_suffix(".pdf")

    monkeypatch.setattr(_pdf_export, "compile_latex", compile_latex)
    monkeypatch.setattr(_pdf_export, "pick_latex_engine", lambda engine: "xelatex")
    for aux, wanted in ((r"\relax", [1]), (r"\pgfsyspdfmark {pgfid1}{0}{0}", [1, 1])):
        passes.clear()
        ws.compile_worksheet(tmp_path / "x.tex", passes=1, copies=True)
        assert passes == wanted


def test_versions_need_copies_and_something_that_varies(course):
    with pytest.raises(ValueError, match="numbered copies"):
        _built(course, extra="versions: 3\n")
    _, result, saved = _built(course, "  - HT-0003\n", "versions: 3\ncopies: 2\n")
    assert any("none of the problems has varied givens" in w for w in result.warnings)
    assert "dealt" not in saved and read_dealt(result.map) is None and result.answer_key is None


@needs_pandoc
def test_versions_that_come_out_the_same_and_unequal_points_are_reported(course):
    _problem(course / "Bank", "Two", "HT-0005", vary="5,6", points=3)
    _, result, _ = _built(course, "  - draw: 1\n    from: [HT-0005, HT-0001]\n", "versions: 5\ncopies: 10\n")
    assert any("came out with the same values" in w for w in result.warnings)
    assert any("have different points" in w for w in result.warnings)


@needs_pandoc
def test_one_draw_without_copies_is_everybodys(course):
    _, result, saved = _built(course, POOL, "")
    assert len(result.problems) == 2 and "copies" not in saved and "dealt" not in saved
    assert len(result.choices) == 2


# ------------------------------------------------------------- grading


@needs_pandoc
def test_scores_go_to_each_copys_own_rubric(course):
    pytest.importorskip("openpyxl")
    from openpyxl import load_workbook

    from kilojoule.rubric import fill_rubrics, write_score_sheet

    manifest, result, saved = _built(course)
    sheet = course / "Scores.xlsx"
    write_score_sheet(manifest, result.copies, sheet)
    book = load_workbook(sheet)
    page = book.active
    rows = {page.cell(r, 1).value: r for r in range(2, page.max_row + 1)}
    columns = {page.cell(1, c).value: c for c in range(4, page.max_column + 1)}
    number = next(n for n, h in saved["dealt"].items() if h["problems"][1] == "HT-0003")
    page.cell(rows["P1.a.1"], columns[number]).value = 3
    page.cell(rows["P2-2.a.1"], columns[number]).value = 2
    book.save(sheet)
    out = course / "Graded"
    filled = fill_rubrics(manifest, sheet, out / "{student}.md", totals=course / "Totals.csv")
    text = (out / f"{number}.md").read_text(encoding="utf-8")
    assert "[3 / 4]" in text and "## Problem 2: Bar" in text and "[2 / 4]" in text and "Fin" not in text
    assert next(s for s in filled.students if s.student == number).total == 5
    totals = {r["student"]: r for r in csv.DictReader(open(course / "Totals.csv", encoding="utf-8-sig"))}
    assert totals[number]["P1"] == "3" and totals[number]["P2"] == "2" and totals["possible"]["P1"] == "4"
    assert totals["possible"]["P2"] == totals["possible"]["total"] == ""  # Fin has 8 points, the others 4
    # a score for a problem the copy doesn't have
    page.cell(rows["P2-1.a.1"], columns[number]).value = 1
    book.save(sheet)
    with pytest.raises(ValueError, match=f"{number}: scores are entered for P2-1.a.1"):
        fill_rubrics(manifest, sheet, out / "{student}.md")


@needs_pandoc
def test_packets_are_by_version_and_hold_only_the_copies_dealt_the_problem(course):
    pypdf = pytest.importorskip("pypdf")
    from kilojoule.rubric import build_grading_packets, split_grading_packets

    manifest, result, saved = _built(course)
    scans = course / "Sorted"
    scans.mkdir()
    maps = load_maps(result.map)[result.key]
    for number in result.copies:
        writer = pypdf.PdfWriter()
        for i, entry in enumerate(e for e in maps.pages_of(number) if e["kind"] in ("statement", "work")):
            writer.add_blank_page(612, 792)
            writer.set_page_label(i, i, prefix=entry["label"])
        writer.write(scans / f"{number}.pdf")
    # a Checks page named for the problem goes in the packet of P1, too
    writer = pypdf.PdfWriter()
    writer.add_blank_page(612, 792)
    writer.write(course / f"{result.copies[0]}-Rod-Checks.pdf")
    checked = build_grading_packets(result.copies, ["P1"], course / "Checked", paper=str(scans / "{student}.pdf"),
                                    checks=str(course / "{student}-{problem}-Checks.pdf"), dealt=manifest)
    [entry] = json.loads((course / "Checked" / "grading-packets.json").read_text(encoding="utf-8"))["packets"]
    assert not checked.warnings and [e["student"] for e in entry["students"] if e["checks_pages"]] == [
        result.copies[0]]
    packets = build_grading_packets(result.copies, ["P1", "Fin"], course / "Packets",
                                    paper=str(scans / "{student}.pdf"), dealt=manifest)
    assert not packets.warnings
    first, fin = json.loads((course / "Packets" / "grading-packets.json").read_text(encoding="utf-8"))["packets"]
    versions = [saved["dealt"][e["student"]]["version"] for e in first["students"]]
    assert versions == sorted(versions) and len(versions) == 6
    assert {e["student"] for e in fin["students"]} == {
        n for n, h in saved["dealt"].items() if h["problems"][1].startswith("HT-0002")}
    assert all(e["pages"] == 3 for e in fin["students"])  # its statement and two parts
    text = pypdf.PdfReader(course / "Packets" / "Fin-Grading.pdf").pages[1].extract_text()
    assert re.search(r"\d{5} — Fin — HT-0002 version [ABC]", text)
    back = split_grading_packets(course / "Packets", str(course / "Return" / "{student}.pdf"))
    assert len(back.files) == 6
    with pytest.raises(ValueError, match="no copy .* has it"):
        build_grading_packets(result.copies, ["P9"], course / "Packets", paper="x", dealt=manifest)


def test_hand_work_labels_of_another_problem_are_passed_over(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    from kilojoule.assignments._handwork import place_handwork

    entries = [{"page": 1, "label": "P1 (a)", "kind": "work", "problem": 1, "question": 1, "part": "a", "of": [1, 1]}]
    writer = pypdf.PdfWriter()
    for i, label in enumerate(["P1 (a)", "P2 Statement", "P2 (d)"]):
        writer.add_blank_page(612, 792)
        writer.set_page_label(i, i, prefix=label)
    writer.write(tmp_path / "scan.pdf")
    nb = {"cells": [_md("# T"), _md("### (a) Q")],
          "metadata": {"kilojoule": {"worksheet": {"pages": entries, "problem": 1}}}}
    placed = place_handwork(tmp_path / "x.ipynb", nb, tmp_path / "scan.pdf")
    assert placed.matched == "labels" and [b.pages for b in placed.blocks] == [[0]] and not placed.warnings


@needs_pandoc
def test_a_notebook_of_another_version_is_reported(course):
    from kilojoule.rubric._packets import _wrong_version

    manifest, result, saved = _built(course)
    notebook = course / "Exam" / "Exam-Problems" / "HT-0001" / "Versions" / "B" / "Student" / "Rod.ipynb"
    hands = read_dealt(manifest).hands
    for number, hand in hands.items():
        said = _wrong_version(notebook, hand.choices[0], number, "Rod")
        assert bool(said) == (hand.version != "B")


@needs_pandoc
def test_publishing_hands_out_every_version(course):
    from kilojoule._course_publish import _entry_files, read_course_file

    _built(course)
    (course / "C.md").write_text("---\ntitle: C\nrepo: https://x.org/me/C\ncontents:\n  .:\n    - Exam/Exam-Rubric.md\n"
                                 "---\n", encoding="utf-8")
    entry = read_course_file(course / "C.md").entries[0]
    import datetime

    warnings, versions = [], {}
    files = _entry_files(entry, datetime.date(2027, 1, 1), warnings, versions)
    assert "Exam/Version B/Rod/Student/Rod.ipynb" in files and "Exam/Bar/Student/Bar.ipynb" in files
    assert versions["Rod"] == "A, B, C" and not any("Instructor" in f or "Answers" in f for f in files)


# ------------------------------------------------------------- printed


@needs_pandoc
@needs_latex
def test_printed_copies_sort_by_their_own_pages(course, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    pytest.importorskip("zxingcpp")
    if shutil.which("kpsewhich") is None:
        pytest.skip("needs kpsewhich")
    from kilojoule.assignments import sort_scans

    monkeypatch.undo()
    monkeypatch.setattr(_vary, "run_version", lambda path, plan, **kw: _vary.RunResult())
    if not ws.qrcode_available():
        pytest.skip("needs the qrcode package")
    manifest = _manifest(course, POOL, "versions: 2\ncopies: 3\n")
    result = build_assignment(manifest)
    saved = json.loads(result.map.read_text(encoding="utf-8"))
    assert result.copies_pdf.is_file() and result.answer_key.name == "Exam-Key.pdf" and result.answer_key.is_file()
    first = pypdf.PdfReader(result.copies_pdf).pages[0].extract_text()
    assert "Version" in first
    scans = sort_scans(result.copies_pdf, result.map, output=course / "Sorted")
    maps = load_maps(result.map)[result.key]
    for s in scans.sorted:
        assert not s.missing and not s.warnings
        labels = [e["label"] for e in maps.pages_of(s.copy) if e["kind"] != "cover"]
        assert [p.label for p in s.pages] == labels
    assert any("P2 (b)" in [p.label for p in s.pages] for s in scans.sorted) == any(
        h["problems"][1].startswith("HT-0002") for h in saved["dealt"].values())


# ------------------------------------------------- automatic scoring
# (roadmap feature 23, step 6)


ANSWERS = '["a.1"]\npoints = 4\nfind = ["q"]\nvalue.q = "{} W"\n'


def _answers(saved, exam):
    """Each problem and version dealt gets answers of its own:
    ``{(number, label): q}``"""
    found = {}
    for problem in saved["problems"]:
        for c in problem["choices"]:
            q = float(10 * len(found) + 11)
            [path] = (exam / c["outputs"] / "Instructor").glob("*-Answers.toml")
            fin = c["label"].startswith("HT-0002")
            path.write_text(ANSWERS.format(q) + (ANSWERS.format(q).replace("a.1", "b.1") if fin else ""),
                            encoding="utf-8")
            found[problem["number"], c["label"]] = q
    return found


def _check_file(course, number, name, q, **data):
    from kilojoule.rubric._check import check_path

    path = check_path(course / "Checks", number, name)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"student": number, "problem": name, "notebook": f"{name}.ipynb", "values": {
        "q": {"base": q, "base_units": "kg*m**2/s**3", "units": "W"}}, **data}), encoding="utf-8")


def _sheet_cells(sheet):
    from openpyxl import load_workbook

    page = load_workbook(sheet).active
    return {(page.cell(r, 1).value, str(page.cell(1, c).value)): page.cell(r, c)
            for r in range(2, page.max_row + 1) for c in range(4, page.max_column + 1) if page.cell(r, 1).value}


@needs_pandoc
def test_each_copy_is_scored_by_its_own_versions_answers(course):
    pytest.importorskip("openpyxl")
    from kilojoule.rubric import score_checks, write_score_sheet

    manifest, result, saved = _built(course)
    answers = _answers(saved, course / "Exam")
    sheet = course / "Scores.xlsx"
    write_score_sheet(manifest, result.copies, sheet)
    names = {"HT-0001": "Rod", "HT-0002": "Fin", "HT-0003": "Bar", "HT-0004": "Plate"}
    first = result.copies[0]
    for number, hand in saved["dealt"].items():
        for n, label in enumerate(hand["problems"], start=1):
            # the first copy has its neighbor's version's answer to problem 1
            other = next(a for (k, other), a in answers.items() if k == 1 and other != label)
            _check_file(course, number, names[label[:7]] if n == 1 else "P2" if number == first else label[:7],
                        other if (number, n) == (first, 1) else answers[n, label])
    scored = score_checks(manifest, sheet, checks=course / "Checks")
    assert scored.warnings == []
    cells = _sheet_cells(sheet)
    rows = {"HT-0002": "P2-1", "HT-0003": "P2-2", "HT-0004": "P2-3"}
    for number, hand in saved["dealt"].items():
        assert cells["P1.a.1", number].value == (None if number == first else 4)
        own = rows[hand["problems"][1][:7]]
        for row in ("P2-1.a.1", "P2-1.b.1", "P2-2.a.1", "P2-3.a.1"):
            assert cells[row, number].value == (4 if row.startswith(own + ".") else None)
    assert "not scored" in cells["P1.a.1", first].comment.text
    label = saved["dealt"][first]["problems"][1]
    text = scored.versions[first][rows[label[:7]][1:]]
    assert text == label[:7] + (f" version {label[-1]}" if " " in label else "")
    assert f"{first}  P1 (version A): 0 of 1 scored, 1 wrong; {rows[label[:7]]} ({text}): " in scored.report()
    with open(course / "Checks" / "summary.csv", newline="", encoding="utf-8-sig") as f:
        table = {row["id"]: row for row in csv.DictReader(f)}
    assert table["P1.a.1"]["correct"] == "5/6" and table["P1.a.1"]["by version"] == "A 1/2, B 2/2, C 2/2"
    assert table["P2-2.a.1"]["by version"] == ""  # nothing varies in it
    assert (course / "Checks" / f"{first}-P2-Checks.pdf").is_file()  # named as its check is
    # scoring again changes nothing
    again = score_checks(manifest, sheet, checks=course / "Checks")
    assert again.filled == again.cleared == 0 and again.kept == scored.filled


@needs_pandoc
def test_what_cant_be_scored_in_a_dealt_assignment_is_listed(course):
    pytest.importorskip("openpyxl")
    pypdf = pytest.importorskip("pypdf")
    from kilojoule.rubric import score_checks, write_score_sheet

    manifest, result, saved = _built(course, "  - HT-0001\n", "versions: 3\ncopies: 3\n")
    answers = _answers(saved, course / "Exam")
    a, b, c = result.copies
    made = course / "Exam" / "Exam-Problems" / "HT-0001" / "Versions"
    (made / "C" / "Instructor" / "Rod-Answers.toml").unlink()
    rubric = made / "B" / "Instructor" / "Rubric" / "Rod-Rubric.md"
    rubric.write_text(rubric.read_text(encoding="utf-8").replace("Heat rate", "Heat rate of B"), encoding="utf-8")
    _check_file(course, a, "Rod", answers[1, "HT-0001 A"])
    _check_file(course, b, "Rod", answers[1, "HT-0001 A"], version="A")
    sheet = course / "Scores.xlsx"
    write_score_sheet(manifest, [a, b, c, "Doe, Jane"], sheet)
    scored = score_checks(manifest, sheet, checks=course / "Checks")
    said = "\n".join(scored.warnings)
    assert "Doe, Jane isn't a copy in Exam-Worksheet.json" in said
    assert "P1 (version C): no answers file (Rod-Answers.toml)" in said
    assert f"{b}, P1: the notebook is version A's, but the copy is version B" in said
    cells = _sheet_cells(sheet)
    assert [cells["P1.a.1", n].value for n in (a, b, c)] == [4, None, None]
    assert "the notebook is version A's" in cells["P1", b].comment.text
    page = " ".join(pypdf.PdfReader(course / "Checks" / f"{b}-Rod-Checks.pdf").pages[0].extract_text().split())
    assert "Rod, version B" in page and "The notebook is version A's" in page
    assert "Heat rate of B" in page  # its own version's rubric
    # points that aren't the sheet's
    path = made / "B" / "Instructor" / "Rod-Answers.toml"
    path.write_text(path.read_text(encoding="utf-8").replace("points = 4", "points = 5"), encoding="utf-8")
    scored = score_checks(manifest, sheet, checks=course / "Checks", notes=False)
    assert any(w.startswith("P1.a.1 (version B): the answers file and the rubric differ") for w in scored.warnings)
    with pytest.raises(ValueError, match="problems= isn't for"):
        score_checks(manifest, sheet, problems=["Rod"])


def _submitted(path, cells, version=None):
    import nbformat

    path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells])
    if version:
        nb.metadata["kilojoule"] = {"worksheet": {"version": version}}
    nbformat.write(nb, path)


@pytest.fixture
def ran(monkeypatch):
    """Runs no notebook: records which ran, with what files"""
    from kilojoule.rubric import _check

    runs = []

    def run_check(path, kernel_name=None, timeout=60, files=()):
        runs.append((path, [str(f) for f in files]))
        return ({"values": {}, "tables": {}},
                [_check.CellError(1, "NameError", "Jane Doe", "x" * 50 + " Name = 'Doe, Jane'")], "", [])

    monkeypatch.setattr(_check, "run_check", run_check)
    return runs


@needs_pandoc
def test_checking_runs_only_what_each_copy_was_dealt(course, ran):
    from kilojoule.rubric import check_submissions

    manifest, result, saved = _built(course)
    folder = course / "Submissions"
    for number, hand in saved["dealt"].items():
        for name in ("Rod", "Fin", "Bar", "Plate"):
            _submitted(folder / number / f"{name}.ipynb", ["x = 1"], hand["version"] if name == "Rod" else None)
    pattern = str(folder / "{student}" / "{problem}.ipynb")
    checked = check_submissions(result.copies, notebook=pattern, output=course / "Checks", dealt=manifest)
    assert not checked.missing and not checked.warnings and len(ran) == 12
    for path, files in ran:
        hand = saved["dealt"][path.parent.name]
        assert files and (path.stem != "Rod" or
                          ("Versions" in files[0]) == (hand["version"] != "A"))
    assert {c.problem for c in checked.written} == {"Rod", "Fin", "Bar", "Plate"}
    # by number, from the page map; a problem's own name, only for the copies dealt it
    ran.clear()
    checked = check_submissions(result.copies, ["Fin"], notebook=pattern, output=course / "Checks",
                                dealt=result.map, again=True)
    assert {c.student for c in checked.written} == {
        n for n, h in saved["dealt"].items() if h["problems"][1].startswith("HT-0002")}
    number = next(n for n, h in saved["dealt"].items() if h["version"] == "B")
    _submitted(folder / number / "Rod.ipynb", ["x = 2"], "C")
    checked = check_submissions([number], ["Rod"], notebook=pattern, output=course / "Checks", dealt=manifest)
    assert "is version C's notebook, but the copy is version B" in checked.warnings[0]
    assert checked.written[0].version == "C"
    with pytest.raises(ValueError, match="no copy .* has it"):
        check_submissions(result.copies, ["P9"], notebook=pattern, dealt=manifest)
    with pytest.raises(ValueError, match="give the problems"):
        check_submissions(result.copies)


@needs_pandoc
def test_checks_of_numbered_copies_leave_the_name_out(course, ran, capsys):
    from kilojoule.rubric import read_check
    from kilojoule.rubric.__main__ import main
    from kilojoule.rubric._notes import _lines

    manifest, result, saved = _built(course, "  - HT-0001\n", "versions: 2\ncopies: 3\n")
    jane, rick, ann = result.copies
    folder = course / "Submissions"
    _submitted(folder / "Doe, Jane - Rod.ipynb", ["Name = 'Jane Doe'", f"Copy = {jane}"])
    _submitted(folder / "rroe - Rod.ipynb", [f"Copy = {rick}"])  # not named as on the cover
    covers = course / "covers.csv"
    covers.write_text(f'copy,name\n{jane},"Doe, Jane"\n{rick},"Roe, Rick"\n{ann},"Poe, Ann"\n', encoding="utf-8")
    assert main(["check", "--copies", str(covers), "--dealt", str(manifest), "-o", str(course / "Checks"),
                 "--notebook", str(folder / "{name}*{problem}.ipynb")]) == 0
    said = capsys.readouterr().out
    assert "Checked 2 notebook(s)" in said and f"{ann}, Rod" in said
    assert "found rroe - Rod.ipynb by the copy number typed in it" in said
    check = read_check(course / "Checks" / f"{jane}-Rod.json")
    assert check.anonymous and check.errors[0].value == f"Copy {jane}"
    assert "Doe" not in check.errors[0].first_line and "Jane" not in check.errors[0].first_line
    assert not any("Doe" in text for _, text in _lines(jane, "Rod", [], check, {}, "version A"))
