"""Numbered copies of an exam (roadmap feature 20, step 9, D115-D119)

The numbers, the copies' LaTeX, the roster, building copies, and sorting
a stack of scanned copies by their copy codes. The scans are made in
Python as in ``test_scan.py``; the last test prints copies with LaTeX.
"""

import json
import random
import re

import pytest

pypdf = pytest.importorskip("pypdf")

from kilojoule.assignments import _worksheet as ws  # noqa: E402
from kilojoule.assignments import build_assignment, copy_numbers, read_roster, valid_copy_number  # noqa: E402
from kilojoule.assignments._copies import copies_latex, copy_code, damm_digit  # noqa: E402
from kilojoule.assignments.__main__ import main  # noqa: E402
from test_assignment_build import _assignment  # noqa: E402
from test_handwork import _entry  # noqa: E402
from test_worksheet_codes import _has_qrcode_sty, needs_latex  # noqa: E402


@pytest.fixture
def qrcode(monkeypatch):
    """TeX has qrcode.sty, whatever this machine has"""
    monkeypatch.setattr(ws, "qrcode_available", lambda: True)


# ------------------------------------------------------------ the numbers


def test_damms_check_digit():
    assert damm_digit("572") == "4"  # Damm's (and Wikipedia's) example
    assert valid_copy_number("5724" + damm_digit("5724"))
    assert not valid_copy_number("5724") and not valid_copy_number("x7244") and not valid_copy_number(None)


def test_a_wrong_digit_or_two_swapped_fail_the_check():
    for number in copy_numbers(200, rng=random.Random(3)):
        assert valid_copy_number(number)
        for i in range(5):
            for d in "0123456789":
                if d != number[i]:
                    assert not valid_copy_number(number[:i] + d + number[i + 1:])
            if i < 4 and number[i] != number[i + 1]:
                assert not valid_copy_number(number[:i] + number[i + 1] + number[i] + number[i + 2:])


def test_copy_numbers_are_five_digits_all_different():
    numbers = copy_numbers(500, rng=random.Random(1))
    assert len(set(numbers)) == 500
    assert all(re.fullmatch(r"[1-9]\d{4}", n) for n in numbers)
    assert numbers != sorted(numbers)


def test_numbers_already_given_out_are_kept():
    old = copy_numbers(3, rng=random.Random(2))
    assert copy_numbers(5, keep=old)[:3] == old
    assert copy_numbers(2, keep=old) == old[:2]
    assert copy_numbers(2, keep=["12345", old[0]])[0] == old[0]  # 12345 fails its check


def test_the_copy_code():
    assert copy_code("K7Q2MX", "48217") == "KJ1C/K7Q2MX/48217"


def test_the_copies_latex_repeats_the_body_for_each_copy():
    latex = "\\documentclass{article}\n\\usepackage{kjworksheet}\n\\begin{document}\nBODY\n\\end{document}\n"
    out = copies_latex(latex, ["11254", "23944"], ["Doe, Jane", "Roe & Co"])
    assert out.count("BODY") == 2 and out.count("\\begin{document}") == 1 and out.endswith("\\end{document}\n")
    assert "\\kjstartcopy[Doe, Jane]{11254}\nBODY" in out
    assert "\\kjstartcopy[Roe \\& Co]{23944}\nBODY" in out
    assert "\\kjstartcopy[]{11254}" in copies_latex(latex, ["11254"])


# ------------------------------------------------------------ the roster


@pytest.mark.parametrize("name, text", [
    ("roster.txt", "Doe, Jane\n\nRoe, Richard\n"),
    ("roster.csv", "Name,ID\nDoe, Jane,1\nRoe, Richard,2\n".replace("Doe, Jane", '"Doe, Jane"')
     .replace("Roe, Richard", '"Roe, Richard"')),
    ("canvas.csv", 'Student,ID,SIS User ID\n    Points Possible,,\n"Doe, Jane",1,a\n"Roe, Richard",2,b\n'),
    ("plain.csv", '"Doe, Jane"\n"Roe, Richard"\n'),
])
def test_rosters(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")
    assert read_roster(tmp_path / name) == ["Doe, Jane", "Roe, Richard"]


# ------------------------------------------------------------ building


def _built_map(manifest):
    return json.loads(manifest.with_name("Exam-Worksheet.json").read_text(encoding="utf-8"))


def test_copies_are_built_and_their_numbers_kept(tmp_path, qrcode):
    manifest = _assignment(tmp_path, appendix=(), extra="copies: 3\n")
    result = build_assignment(manifest, pdf=False)
    assert len(result.copies) == 3 and all(valid_copy_number(n) for n in result.copies)
    assert _built_map(manifest)["copies"] == result.copies
    tex = (tmp_path / "Exam-Copies.tex").read_text(encoding="utf-8")
    assert [m for m in re.findall(r"\\kjstartcopy\[\]\{(\d+)\}", tex)] == result.copies
    assert f"\\kjcodes{{{result.key}}}" in tex and tex.count("\\kjcover") == 3
    assert "3 numbered copies (not compiled)" in result.report()
    # built again: the same numbers, more when asked, and kept in the map when no copies are asked for
    assert build_assignment(manifest, pdf=False).copies == result.copies
    more = build_assignment(manifest, pdf=False, copies=4).copies
    assert more[:3] == result.copies and len(more) == 4
    again = build_assignment(manifest, pdf=False, copies=0)
    assert again.copies == [] and _built_map(manifest)["copies"] == more


def test_a_changed_worksheet_gets_new_numbers(tmp_path, qrcode):
    manifest = _assignment(tmp_path, appendix=(), extra="copies: 2\n")
    first = build_assignment(manifest, pdf=False)
    manifest.write_text(manifest.read_text().replace("Closed book.", "Open book."))
    second = build_assignment(manifest, pdf=False)
    assert second.key != first.key and not set(second.copies) & set(first.copies)


def test_copies_need_the_codes(tmp_path, qrcode):
    manifest = _assignment(tmp_path, appendix=(), extra="copies: 2\ncodes: false\n")
    with pytest.raises(ValueError, match="need the pages' QR codes"):
        build_assignment(manifest, pdf=False)
    (tmp_path / "x").mkdir()
    manifest = _assignment(tmp_path / "x", appendix=(), extra="copies: many\n")
    with pytest.raises(ValueError, match="copies: 'many'"):
        build_assignment(manifest, pdf=False)


def test_with_a_roster_the_names_stay_beside_it(tmp_path, qrcode):
    (tmp_path / "course").mkdir()
    (tmp_path / "ferpa").mkdir()
    manifest = _assignment(tmp_path / "course", appendix=())
    roster = tmp_path / "ferpa" / "roster.txt"
    roster.write_text("Doe, Jane\nRoe, Richard\n")
    result = build_assignment(manifest, pdf=False, roster=roster)
    assert len(result.copies) == 2
    assert result.copies_list == tmp_path / "ferpa" / "Exam-Copies.csv"
    rows = result.copies_list.read_text(encoding="utf-8").splitlines()
    assert rows == ["copy,name", f'{result.copies[0]},"Doe, Jane"', f'{result.copies[1]},"Roe, Richard"']
    assert not (tmp_path / "course" / "Exam-Copies.tex").exists()  # it had the names
    assert "Doe" not in json.dumps(_built_map(manifest))


def test_the_command_line_builds_copies(tmp_path, qrcode, capsys):
    manifest = _assignment(tmp_path, appendix=())
    assert main(["build", str(manifest), "--no-pdf", "--copies", "2"]) == 0
    assert "2 numbered copies" in capsys.readouterr().out
    assert len(_built_map(manifest)["copies"]) == 2


# ------------------------------------------------------------ sorting scans


zxingcpp = None
try:
    import zxingcpp  # noqa: F811
except ImportError:  # pragma: no cover - depends on the environment
    pass
needs_zxing = pytest.mark.skipif(zxingcpp is None, reason="needs zxing-cpp")

KEY = "K7Q2MX"
MAP = [_entry(1, "Cover", "cover"), _entry(2, "Statement", "statement"), _entry(3, "(a)", "work", "a"),
       _entry(4, "(b)", "work", "b"), _entry(5, "Extra 1", "extra")]
A, B, C = copy_numbers(3, rng=random.Random(7))


def _map(folder, copies=(A, B, C)):
    path = folder / "Exam-Worksheet.json"
    pages = [dict(e, code=f"KJ1X/{KEY}" if e["kind"] == "extra" else f"KJ1/{KEY}/{e['page']}") for e in MAP]
    path.write_text(json.dumps({"key": KEY, "pages": pages, "copies": list(copies)}))
    return path


def _p(n, copy, **kw):
    """Page `n` of `copy` (None: its copy code didn't read; "X": an
    extra-work sheet)"""
    from test_scan import _sheet

    code = f"KJ1X/{KEY}" if n == "X" else (None if n is None else f"KJ1/{KEY}/{n}")
    return _sheet(code, copy=None if copy is None else f"KJ1C/{KEY}/{copy}", **kw)


def _sorted(result):
    from test_scan import _labels

    return {s.copy: _labels(s.path) for s in result.sorted}


@needs_zxing
def test_a_stack_of_copies_in_any_order_is_sorted_by_copy(tmp_path):
    from test_scan import _labels, _scan, _turns

    from kilojoule.assignments import sort_scans

    # copy B's pages first, split over two scans, mixed with A's; A's (a) upside down
    one = _scan(tmp_path / "one.pdf", [_p(2, B), _p(1, A), _p(4, B), _p(3, A, turn=180), _p("X", A)])
    two = _scan(tmp_path / "two.pdf", [_p(1, B), _p(3, B), _p(2, A), _p(4, A)])
    result = sort_scans([one, two], _map(tmp_path))
    assert [s.copy for s in result.sorted] == sorted([A, B])
    assert _sorted(result) == {A: ["Statement", "(a)", "(a) +1", "(b)"], B: ["Statement", "(a)", "(b)"]}
    a = next(s for s in result.sorted if s.copy == A)
    assert a.path.name == f"{A}.pdf" and not a.missing and _turns(a.path) == [0, 180, 0, 0]
    # the covers, with their names, are apart
    assert _labels(result.covers) == sorted([A, B])
    assert result.covers_list.read_text(encoding="utf-8").splitlines() == ["copy,name"] + [
        f"{n}," for n in sorted([A, B])]
    assert result.unscanned == [C]
    report = result.report()
    assert "covers: covers.pdf and covers.csv, 2 covers" in report and f"not scanned: 1 ({C})" in report


@needs_zxing
def test_a_page_whose_copy_code_didnt_read_goes_with_its_neighbors(tmp_path):
    from test_scan import _scan

    from kilojoule.assignments import sort_scans

    # A's (b) lost its copy code: it follows A's (a). B's cover lost its copy code: the page
    # before is A's, which has a cover already, and the page after is B's, so it's B's.
    # B's last page has only its copy code: it's taken for B's next page, (a)
    scan = _scan(tmp_path / "s.pdf", [_p(1, A), _p(2, A), _p(3, A), _p(4, None), _p(1, None), _p(2, B),
                                      _p(None, B)])
    result = sort_scans(scan, _map(tmp_path))
    assert _sorted(result) == {A: ["Statement", "(a)", "(b)"], B: ["Statement", "(a)"]}
    b = next(s for s in result.sorted if s.copy == B)
    assert b.cover is not None and b.cover.copy_from == "neighbors" and b.cover.index == 4
    assert b.missing == ["(b)"] and b.pages[1].guessed
    report = result.report()
    assert f"copy: the cover (s.pdf p. 5) is taken for copy {B}" in report
    assert f"copy: (b) (s.pdf p. 4) is taken for copy {A}" in report
    assert "guessed: s.pdf p. 7 is (a)" in report


@needs_zxing
def test_a_copy_number_that_fails_its_check_is_read_from_the_neighbors(tmp_path):
    from test_scan import _scan

    from kilojoule.assignments import sort_scans

    wrong = A[:4] + str((int(A[4]) + 1) % 10)
    scan = _scan(tmp_path / "s.pdf", [_p(1, A), _p(2, wrong), _p(3, A)])
    result = sort_scans(scan, _map(tmp_path))
    assert _sorted(result) == {A: ["Statement", "(a)"]}
    assert f"(it read {wrong}, which fails its check)" in result.report()


@needs_zxing
def test_copies_not_printed_and_pages_with_no_copy_are_reported(tmp_path):
    from test_scan import _labels, _scan, _sheet

    from kilojoule.assignments import sort_scans

    one = _scan(tmp_path / "one.pdf", [_p(1, C), _p(2, C)])
    two = _scan(tmp_path / "two.pdf", [_sheet(), _sheet()])  # no codes at all
    result = sort_scans([one, two], _map(tmp_path, copies=(A, B)))
    copy_c = next(s for s in result.sorted if s.copy == C)
    assert "isn't one of those printed" in " ".join(copy_c.warnings)
    lost = next(s for s in result.sorted if s.copy is None)
    assert lost.path.name == "no-copy.pdf" and _labels(lost.path) == ["+1", "+2"]
    assert result.unscanned == sorted([A, B])


# ------------------------------------------------------------ printed copies


@needs_latex
@needs_zxing
@pytest.mark.skipif(not _has_qrcode_sty(), reason="needs qrcode.sty")
def test_printed_copies_carry_both_codes_and_sort_back(tmp_path):
    from test_scan import _labels, _scan

    from kilojoule.assignments import sort_scans
    from kilojoule.assignments._scan import _render

    manifest = _assignment(tmp_path, appendix=(), extra="copies: 2\n")
    result = build_assignment(manifest)
    assert result.copies_pdf == tmp_path / "Exam-Copies.pdf"
    count = len(result.pages)
    images = list(_render(result.copies_pdf, 150))
    assert len(images) == 2 * count
    read = [sorted(b.text for b in zxingcpp.read_barcodes(im)) for im in images]
    for k, number in enumerate(result.copies):
        for page in result.pages:
            assert read[k * count + page["page"] - 1] == sorted([page["code"], f"KJ1C/{result.key}/{number}"])
    # scanned: the second copy first, the first one's pages reversed
    scan = _scan(tmp_path / "scan.pdf", images[count:] + images[:count][::-1])
    sorted_scans = sort_scans(scan, result.map)
    labels = [p["label"] for p in result.pages if p["kind"] != "cover"]
    assert {s.copy: _labels(s.path) for s in sorted_scans.sorted} == {n: labels for n in result.copies}
    assert _labels(sorted_scans.covers) == sorted(result.copies)


# ------------------------------------------------------------ the copy number in the notebook


def test_check_copy():
    from kilojoule.assignments import check_copy

    for left in (0, "0", ...):
        with pytest.raises(ValueError, match="Type your exam's copy number"):
            check_copy(left)
    wrong = A[:4] + str((int(A[4]) + 1) % 10)
    with pytest.raises(ValueError, match=f"{wrong} isn't a copy number"):
        check_copy(int(wrong))
    assert check_copy(int(A)) is None


def test_a_numbered_exams_student_version_asks_for_the_copy_number(tmp_path, qrcode):
    manifest = _assignment(tmp_path, appendix=(), extra="copies: 2\n")
    build_assignment(manifest, pdf=False)
    nb = json.loads((tmp_path / "P1" / "student" / "P1.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"]]
    first_code = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
    assert sources[first_code].startswith("Copy = 0  # your exam's copy number")
    assert "check_copy(Copy)" in sources[first_code]
    assert nb["metadata"]["kilojoule"]["worksheet"]["numbered"] is True
    # without copies, no copy number
    plain = tmp_path / "plain"
    plain.mkdir()
    build_assignment(_assignment(plain, appendix=()), pdf=False)
    nb = json.loads((plain / "P1" / "student" / "P1.ipynb").read_text(encoding="utf-8"))
    assert not any("Copy = " in "".join(c["source"]) for c in nb["cells"])


def test_the_copy_cell_goes_after_the_name_cell():
    from kilojoule.assignments._student import _add_copy_cell

    cells = [{"cell_type": "markdown", "source": ["# T"], "id": "a"},
             {"cell_type": "code", "source": ["import kilojoule as kj"], "id": "b"},
             {"cell_type": "code", "source": ["Name = 'Jane Doe'"], "id": "copy-number"}]
    _add_copy_cell(cells, ids=True)
    assert "".join(cells[3]["source"]).startswith("Copy = 0") and cells[3]["id"] == "copy-number-2"
    _add_copy_cell(cells, ids=True)  # asked for already
    assert len(cells) == 4


def test_running_a_student_version_expects_the_copy_placeholder():
    from kilojoule.assignments._copies import TYPE_COPY
    from kilojoule.assignments._run import RunError

    error = RunError(3, "ValueError", f"{TYPE_COPY}: the five digits", "Copy = 0")
    assert error.expected and error.why_expected == "the Copy placeholder"
