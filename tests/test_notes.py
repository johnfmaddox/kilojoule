"""Tests for footnotes: ``#[note="..."]`` on a line and ``[^name]`` in text,
their marks and list in the notebook, and as LaTeX footnotes in the PDF."""

import json
import logging
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import kilojoule.display as display
from kilojoule import params
from kilojoule._showcalc import labels, notes, unknowns
from kilojoule.display import Calculations
from kilojoule.export import _footnotes, _pdf, export_html
from kilojoule import _markers


@pytest.fixture(autouse=True)
def _fresh():
    unknowns.reset()
    labels.reset()
    yield
    unknowns.reset()
    labels.reset()


def _output(source, namespace=None, **kwargs):
    return Calculations(namespace={} if namespace is None else namespace, input_string=source, **kwargs).cell_output


def _listed(output):
    """``[(mark, note), ...]``, as listed at the end of `output`"""
    return re.findall(r'<small data-kilojoule-note="\d+"><sup>([^<]*)</sup> (.*?)</small>', output)


# ------------------------------------------------------------ the marker


def test_a_note_is_a_marker_option():
    marker = _markers.parse_marker('[3 box note="Losses, [2], are neglected."] Heat')
    assert marker.note == "Losses, [2], are neglected." and marker.box and marker.text == "Heat"
    assert _markers.parse_marker("""[note='a "quoted" word']""").note == 'a "quoted" word'


@pytest.mark.parametrize("text, says", [
    ("[note=losses]", "in quotes"),
    ('[note=""]', "no text"),
    ('[note="a" note="b"]', "once"),
    ('[note="a]', "no closing"),
])
def test_a_malformed_note_makes_an_ordinary_comment_that_says_why(text, says):
    assert _markers.parse_marker(text) is None and says in _markers.marker_problem(text)


def test_a_second_marker_replaces_a_lines_note():
    options, problems = _markers.scan_options('#[note="a"]\nx = 1  #[note="b"]\n')
    assert options[0].note == "b" and "replaces" in problems[0][1]


# ------------------------------------------------------------ the notebook


def test_marks_are_in_the_order_theyre_seen_and_the_notes_at_the_end():
    output = _output('x = 1  #[note="one"]\n"Text.[^t]"\n#= a = b  #[note="three"]\n"[^t]: two"\n"End."\n')
    assert _listed(output) == [("†", "one"), ("‡", "two"), ("§", "three")]
    assert "Text.<sup data-kilojoule-note=\"2\">‡</sup>" in output
    assert r"\,{}^{\dagger} %kilojoule-note{1}" in output and r"\,{}^{\S} %kilojoule-note{3}" in output
    assert output.index("End.") < output.index("<hr") < output.index("<small")


def test_marks_start_again_in_each_cell():
    namespace = {}
    first = _output('x = 1  #[note="one"]\n', namespace)
    assert _listed(_output('y = 2  #[note="two"]\n', namespace)) == [("†", "two")]
    assert _output('x = 1  #[note="one"]\n', namespace) == first


def test_a_mark_goes_after_a_box_and_before_a_number():
    output = _output('x = 2  #[eq:x box note="n"]\n')
    assert re.search(r"\\boxed\{ 2 \} \\,\{\}\^\{\\dagger\} \\tag\{1\} %kilojoule-label\{eq:x\} %kilojoule-note\{1\}\n", output)


def test_the_same_note_twice_has_one_mark():
    output = _output('"One.[^a] Two.[^b] Three.[^a]"\n"[^a]: first\\n[^b]: second"\n')
    assert re.findall(r'<sup data[^>]*>(.)</sup>', output) == ["†", "‡", "†"]
    assert _listed(output) == [("†", "first"), ("‡", "second")]


def test_a_note_can_run_over_lines_and_stops_at_a_blank_one():
    output = _output('"""Text.[^a]\n\n[^a]: one\ntwo $x$\n\nAfter."""\n')
    assert _listed(output) == [("†", "one two $x$")]
    assert "Text.<sup data-kilojoule-note=\"1\">†</sup>\n\nAfter." in output


def test_a_note_on_text():
    assert 'Some text.<sup data-kilojoule-note="1">†</sup>' in _output('"Some text."  #[note="n"]\n')


def test_a_hidden_line_has_no_note():
    assert _output('x = 1  #[hide note="n"]\n') == ""


def test_code_and_math_are_left_as_written():
    output = _output('"Code `[^a]`, math $x[^a]$, text[^a]\\n\\n[^a]: note"\n')
    assert "`[^a]`" in output and "$x[^a]$" in output and output.count("<sup data") == 1


def test_an_equation_label_in_a_note_is_its_number():
    output = _output('x = 1  #[eq:x note="See \\eqref{eq:x}."]\n')
    assert "See <!--kilojoule-eqref{eq:x}-->(1)<!--/kilojoule-eqref-->." in output


def test_a_cell_without_notes_is_unchanged():
    source = 'x = 1\n"Text with x[1]^2 and [a link](b)."\n'
    assert "<hr" not in _output(source) and "\x02" not in _output(source)


@pytest.mark.parametrize("source, says", [
    ('"[^a]: note"\n', "nothing in the cell's text refers"),
    ('"Text.[^a]"\n"[^a]: one"\n"[^a]: two"\n', "written twice"),
    ('for i in range(2):  #[note="n"]\n    y = i\n', "applies only to"),
    ('for i in range(2):\n    #= y = i  #[note="n"]\n    pass\n', "applies only to"),
    ('import math  #[note="n"]\n', "applies only to"),
])
def test_a_note_that_cant_be_shown_warns(source, says, caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        output = _output(source)
    assert says in caplog.text and "\x02" not in output and "\x03" not in output


def test_a_mark_with_no_note_in_the_cell_is_left_for_the_notebooks_other_cells(caplog):
    with caplog.at_level(logging.WARNING, logger="kilojoule.display"):
        output = _output('"One.[^a] Two.[^b]"\n"[^b]: note"\n')
    assert "One.[^a] Two.<sup" in output and not caplog.text


def test_a_note_in_an_if_body_is_shown():
    output = _output('if x:\n    #= y = 2*x  #[note="n"]\n    y = 2*x\n', {"x": 1})
    assert _listed(output) == [("†", "n")]


def test_a_line_the_solver_draws_again_keeps_one_mark():
    source = 'x + 2 == 5  #[note="the balance"]\n'
    for where in ("in report", "in place"):
        unknowns.reset()
        with params.context(solver={"enabled": True, "solved_lines": where}):
            output = _output(source, strict=False)
        assert _listed(output) == [("†", "the balance")], where
        assert output.count("%kilojoule-note{1}") == 1, where


def test_a_failed_cell_still_lists_the_notes_so_far(monkeypatch):
    shown = []
    monkeypatch.setattr(display, "display", lambda out, **kwargs: shown.append(out.data))
    with pytest.raises(ZeroDivisionError):
        _output('x = 1  #[note="one"]\ny = 1/0\n')
    assert _listed(shown[-1]) == [("†", "one")]


# ------------------------------------------------------------ the marks


def test_symbols_then_letters():
    marks = [notes.mark(n)[0] for n in range(1, 13)]
    assert marks == ["†", "‡", "§", "¶", "‖", "††", "‡‡", "§§", "¶¶", "a", "b", "c"]


def test_letters_go_on_past_z():
    assert [notes.letters(n) for n in (1, 26, 27, 52, 53, 702, 703)] == ["a", "z", "aa", "az", "ba", "zz", "aaa"]


@pytest.mark.parametrize("marks, first", [("symbols", "†"), ("letters", "a"), ("numbers", "1")])
def test_the_marks_are_a_setting(marks, first):
    with params.context(display={"note_marks": marks}):
        output = _output('x = 1  #[note="one"]\n')
    assert _listed(output) == [(first, "one")]
    nb = _notebook(output)
    assert _pdf.footnote_marks(nb, "other") == marks
    assert _pdf.restore_footnotes(nb) == 1 and r"\footnotemark{}" in _text(nb)


def test_the_setting_takes_only_the_kinds_of_marks():
    assert params["display.note_marks"] == "symbols"
    with pytest.raises(ValueError):
        params["display.note_marks"] = "daggers"


# ------------------------------------------------------------ elsewhere


def test_a_marked_strings_rubric_text_has_no_notes():
    assert notes.without_notes("Thin wall.[^a]\n\n[^a]: Bi < 0.1") == "Thin wall."
    assert notes.without_notes("A set [^b] with no note") == "A set [^b] with no note"


def test_the_student_version_keeps_a_lines_note():
    from kilojoule.assignments._student import _options_text

    for text in ('[3 box note="a, b"]', """[note='say "x"']"""):
        marker = _markers.parse_marker(text)
        again = _markers.parse_marker(f"[{_options_text(marker)}]")
        assert again.note == marker.note and again.box == marker.box


# ------------------------------------------------------------ the PDF


def _notebook(output):
    return {"cells": [{"cell_type": "code", "source": "", "outputs": [{"data": {"text/markdown": output}}]}]}


def _text(nb):
    return "".join(nb["cells"][0]["outputs"][0]["data"]["text/markdown"])


def test_the_pdf_export_makes_footnotes_of_them():
    nb = _notebook(_output('x = 1  #[eq:x note="In **math**."]\n"Text.[^a] Again.[^a]"\n"[^a]: In text."\n'))
    assert _pdf.restore_footnotes(nb) == 2
    text = _text(nb)
    assert r"\,\footnotemark{} \tag{1} %kilojoule-label{eq:x}" in text
    assert ("\\end{align}\n\n`\\postdisplaypenalty=0\\footnotetext{`{=latex}In **math**.`}`{=latex}") in text
    assert "Text.[^kj2] Again.[^kj2]" in text and text.endswith("\n\n[^kj2]: In text.\n")
    assert "<hr" not in text and "<small" not in text and "%kilojoule-note" not in text
    _pdf.restore_equation_labels(nb)
    assert r"\footnotemark{}\label{eq:x}" in _text(nb).replace(" ", "")


def test_the_pdf_export_keeps_an_equation_with_the_text_around_it():
    text = ("Lead (Source, 1933):[^kj1]\n\n\\begin{align}\n  a &= b\n\\end{align}\n\nwhere $a$ is a.\n\n"
            "Next.\n\n\\begin{align}\n  c &= d\n\\end{align}\n\nWhere it ends.\n")
    kept, changed = _pdf.keep_with_equation(text)
    assert changed == 2
    assert ("Lead (Source, 1933):[^kj1]`\\nopagebreak`{=latex}\n\n`\\postdisplaypenalty=10000 `{=latex}\n\n"
            "\\begin{align}") in kept
    assert "\\end{align}\n\n`\\postdisplaypenalty=0\\relax\\nopagebreak{}`{=latex}where $a$ is a." in kept
    # an equation with no such text is left as it is
    assert kept.endswith("Next.\n\n\\begin{align}\n  c &= d\n\\end{align}\n\nWhere it ends.\n")


def test_the_pdf_export_ends_a_small_headings_line_before_text():
    """LaTeX runs a ``####`` heading on into the text after it, as a notebook doesn't"""
    text = ("#### (b) The coefficient\n\nHilpert (Hilpert, 1933):\n\n\\begin{align}\n  a &= b\n\\end{align}\n\n"
            "#### (c) The rate\n\n\\begin{align}\n  c &= d\n\\end{align}\n\n### Larger\n\nText.\n\n"
            "##### Smaller\n\n$x$ is small.\n\n#### A table\n\n| a |\n|---|\n| 1 |\n")
    kept, changed = _pdf.headings_on_their_own_lines(text)
    assert changed == 2
    assert "#### (b) The coefficient\n\n`\\leavevmode\\par{}`{=latex}Hilpert (Hilpert, 1933):" in kept
    assert "##### Smaller\n\n`\\leavevmode\\par{}`{=latex}$x$ is small." in kept
    # a heading before an equation, a table or another heading is on its own line already, and a larger one always is
    assert "#### (c) The rate\n\n\\begin{align}" in kept and "### Larger\n\nText." in kept
    assert "#### A table\n\n| a |" in kept


def test_a_superscript_of_your_own_isnt_taken_for_a_mark():
    nb = _notebook(_output('#= $a\\,{}^{2}$ = b  #[note="n"]\n'))
    _pdf.restore_footnotes(nb)
    assert r"a\,{}^{2}" in _text(nb) and _text(nb).count(r"\footnotemark{}") == 1


def test_an_output_with_no_notes_is_left_alone():
    nb = _notebook("\\begin{align}\n  a &= b\n\\end{align}\n\nText.[^mine]\n\n[^mine]: kept\n")
    before = json.dumps(nb)
    assert _pdf.restore_footnotes(nb) == 0 and json.dumps(nb) == before


# tests/footnotes.json has cells of a notebook, and what each shows: in the
# editors (vscode/test/suite.js draws the same ones), and in an export where
# that differs
CASES = json.loads((Path(__file__).parent / "footnotes.json").read_text(encoding="utf-8"))


def _markdown(*sources):
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": source} for source in sources]}


@pytest.mark.parametrize("case", CASES, ids=[case["what"] for case in CASES])
def test_a_markdown_cells_footnotes_in_the_web_page(case):
    nb = _markdown(*case["cells"])
    _footnotes.write_footnotes(nb)
    assert [c["source"] for c in nb["cells"]] == [text for text in case.get("exported", case["shown"]) if text]


def _pandocs_notes(part, found):
    """The notes in a part of pandoc's document, as their letters and digits, a list's marks left out"""
    if isinstance(part, dict) and part.get("t") == "Note":
        found.append("".join(re.findall(r'"t": "(?:Str|Math)", "c": (?:\[[^\]]*\}, )?"([^"]*)"', json.dumps(part))))
    else:
        for inner in part.values() if isinstance(part, dict) else part if isinstance(part, list) else ():
            _pandocs_notes(inner, found)
    return found


@pytest.mark.skipif(not shutil.which("pandoc"), reason="needs pandoc")
def test_what_is_a_note_is_what_is_one_to_pandoc():
    cells, wanted = [], []
    for case in CASES:
        nb = _markdown(*case["cells"])
        written = _pdf.written_notes(nb)
        for i, text in enumerate(case["cells"]):
            marks = [m["name"] for kind, _, part in _pdf.markdown_pieces(text) if kind == "text"
                     for m in _pdf._NOTE_MARK_RE.finditer(part) if m["name"]]
            wanted.append([found[1] for found in (_pdf.nearest_note(written, i, name) for name in marks) if found])
        _pdf.share_footnotes(nb)
        cells += [c["source"] for c in nb["cells"]]

    def notes(text):
        done = subprocess.run(["pandoc", "-f", "markdown+lists_without_preceding_blankline", "-t", "json"],
                              input=text, capture_output=True, text=True, encoding="utf-8", check=True)
        return _pandocs_notes(json.loads(done.stdout)["blocks"], [])

    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(notes, cells))
    words = lambda text: re.sub(r"\W", "", re.sub(r"^\s*- ", "", text, flags=re.M))  # noqa: E731
    for text, ours, pandocs in zip(cells, wanted, found):
        assert [words(note) for note in ours] == [words(note) for note in pandocs], text


def test_a_note_goes_to_every_cell_and_output_that_refers_to_it():
    nb = _markdown("A[^n]", "- B[^n]\n", "No marks", "[^n]: one\n\n    two\n\n[^m]: other")
    nb["cells"].append({"cell_type": "code", "source": "", "outputs": [{"data": {"text/markdown": ["C[^n]\n", "D[^zz]"]}}]})
    assert _pdf.share_footnotes(nb) == 3
    note = "\n\n[^n]: one\n\n    two\n"
    assert [c["source"] for c in nb["cells"][:3]] == ["A[^n]" + note, "- B[^n]" + note, "No marks"]
    assert "".join(nb["cells"][4]["outputs"][0]["data"]["text/markdown"]) == "C[^n]\nD[^zz]" + note


def test_the_web_page_has_a_note_from_another_cell(tmp_path):
    with params.context(display={"note_marks": "letters"}):
        checked = _output('"Checked.[^k] Again.[^bi]"\n"[^k]: Its own."\n')
    cells = [{"cell_type": "markdown", "id": "a", "metadata": {}, "source": "The wall is thin.[^bi]"},
             {"cell_type": "code", "id": "b", "metadata": {}, "execution_count": 1, "source": "", "outputs": [
                 {"output_type": "display_data", "metadata": {},
                  "data": {"text/markdown": checked}}]},
             {"cell_type": "markdown", "id": "c", "metadata": {}, "source": "[^bi]: The *Biot* number."}]
    path = tmp_path / "notes.ipynb"
    path.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
    export_html(filename=path)
    page = (tmp_path / "notes.html").read_text(encoding="utf-8")
    assert "The wall is thin.<sup>a</sup>" in page  # the marks of the notebook's calculations
    assert "Again.<sup>b</sup>" in page and page.count("The <em>Biot</em> number.</small>") == 2
    assert "[^bi]" not in page and json.loads(path.read_text(encoding="utf-8"))["cells"] == cells


def test_only_a_document_with_footnotes_gets_their_marks(tmp_path):
    tex = tmp_path / "a.tex"
    head = "\\usepackage{hyperref}\n\\begin{document}\n"
    tex.write_text(head + "Text.", encoding="utf-8")
    _pdf.patch_footnotes(tex)
    assert tex.read_text(encoding="utf-8") == head + "Text."
    tex.write_text(head + "Text.\\footnote{n}", encoding="utf-8")
    _pdf.patch_footnotes(tex)
    text = tex.read_text(encoding="utf-8")
    assert text.index("{footmisc}") < text.index("\\kjsymbols{\\value{footnote}}") < text.index("{hyperref}")


@pytest.mark.skipif(not (shutil.which("pandoc") and (shutil.which("xelatex") or shutil.which("lualatex"))),
                    reason="needs pandoc and a LaTeX engine")
def test_the_notes_are_at_the_bottom_of_their_page(tmp_path):
    from pypdf import PdfReader

    from kilojoule.export import export_pdf

    page = "\n\n".join(["Filler.", "Marked.[^d]", *["Filler."] * 39])
    sources = ['x = 1  #[note="Alpha note."]\n"Text.[^a]"\n"[^a]: Beta note."\n', page, 'y = 2  #[note="Gamma note."]\n',
               "[^d]: Delta note."]
    cells = [
        {"cell_type": "markdown", "id": f"c{i}", "metadata": {}, "source": source} if i % 2 else
        {"cell_type": "code", "id": f"c{i}", "metadata": {}, "execution_count": 1, "source": source, "outputs": [
            {"output_type": "display_data", "metadata": {}, "data": {"text/markdown": _output(source)}}]}
        for i, source in enumerate(sources)
    ]
    path = tmp_path / "notes.ipynb"
    path.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
    export_pdf(path, output=tmp_path / "notes.pdf")
    pages = [p.extract_text() for p in PdfReader(tmp_path / "notes.pdf").pages]
    first, last = pages[0], pages[-1]
    assert first.index("Filler.") < first.index("Alpha note.") < first.index("Beta note.") < first.index("Delta note.")
    assert "[^d]" not in "".join(pages) and "".join(pages).count("Delta note.") == 1
    assert "Gamma note." in last and "Gamma note." not in first
    assert "†" in last and "‡" not in last  # the symbols start again


# ------------------------------------------------------------ the space after a row


@pytest.mark.skipif(not (shutil.which("pandoc") and shutil.which("xelatex")), reason="needs pandoc and xelatex")
@pytest.mark.parametrize("marks, first, second", [("symbols", "†", "‡"), ("numbers", "1", "2")])
def test_a_tables_footnotes_keep_their_marks(tmp_path, marks, first, second):
    from pypdf import PdfReader

    from kilojoule.export import export_pdf

    table = "| Side | T |\n|---|---|\n| left[^a] | 300 K[^b] |\n\n[^a]: Alpha.\n[^b]: Beta."
    path = tmp_path / "table.ipynb"
    path.write_text(json.dumps({"cells": [{"cell_type": "markdown", "id": "a", "metadata": {}, "source": table}],
                                "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
    with params.context(display={"note_marks": marks}):
        export_pdf(path, engine="xelatex")
    text = PdfReader(tmp_path / "table.pdf").pages[0].extract_text()
    assert re.search(f"left{first}\\s+300 K{second}", text) and re.search(f"{first}\\s*Alpha.\\s+{second}\\s*Beta.", text)


def test_a_rows_own_space_stays_with_it():
    text = "\\begin{align}\n a &= b = c \\\\[8pt]\n d &= e \\\\*\n f &= g \\\\[1ex]\n\\end{align}"
    new, n = _pdf.convert_long_rows_to_multiline(text, {}, None)
    assert n == 1
    assert [line.strip() for line in new.split("\n")] == [
        "\\begin{align}", "a &= b \\\\", "&= c \\notag \\\\[8pt]", "d &= e \\\\*", "f &= g", "\\end{align}"]


def test_a_rows_space_stays_when_columns_are_wrapped():
    text = "\\begin{align}\n a &= 1 & b &= 2 \\\\[8pt]\n c &= 3 & d &= 4\n\\end{align}"
    _, rows = _pdf._grid_candidates(["a &= 1 & b &= 2", "c &= 3 & d &= 4"])[0]
    widths = {_pdf._aligned_snippet(rows): 900.0}
    raw, _ = _pdf._split_rows(text[13:-11])
    widths.update({_pdf._aligned_snippet(r): w for (_, r), w in zip(_pdf._grid_candidates(raw), (900.0, 100.0))})
    new, _ = _pdf.convert_long_rows_to_multiline(text, widths, 500.0)
    assert new.count("\\\\[8pt]") == 1 and re.search(r"b &= 2 \\notag \\\\\[8pt\]\n", new)
