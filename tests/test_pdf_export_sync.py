# -*- coding: utf-8 -*-
"""Guards against kilojoule/export/_pdf.py and
tools/pdf_export/export_notebook_to_pdf.py drifting apart.

The standalone script intentionally duplicates (rather than imports) the
installed package's table/figure/equation/list-fixing logic, so it has no
dependencies beyond the standard library (see both files' module
docstrings). Nothing enforces that the two stay in sync except this test:
it checks that every "shared" function name exists in both, and that a
handful of representative inputs produce identical output from both
copies. If one file's logic changes without the other being updated, this
is the test that should fail.
"""

import base64
import importlib.util
import json
from pathlib import Path

import pytest

from kilojoule.export import _pdf as module_impl

_STANDALONE_PATH = (
    Path(__file__).resolve().parent.parent / "tools" / "pdf_export" / "export_notebook_to_pdf.py"
)


def _load_standalone():
    spec = importlib.util.spec_from_file_location("_standalone_pdf_export", _STANDALONE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def standalone():
    if not _STANDALONE_PATH.exists():
        pytest.skip(f"standalone script not found at {_STANDALONE_PATH}")
    return _load_standalone()


# Functions/regexes/constants that exist in the module version specifically
# because of table/figure/equation/list/caption fixing -- the logic this
# module's docstring calls out as needing to be kept in sync by hand. (Not
# an exhaustive list of every private helper -- just the ones a caller or a
# future maintainer would reasonably expect on both sides.)
_SHARED_NAMES = [
    "escape_latex",
    "shorten_long_matrices",
    "allow_page_breaks",
    "escape_latex_outside_math",
    "captioned_block",
    "html_table_to_latex",
    "html_figure_to_latex",
    "extract_cell_figures",
    "extract_cell_attachments",
    "fix_markdown_tables",
    "fix_notebook_tables",
    "sanitize_notebook_outputs",
    "split_progression_row",
    "_top_level_equals_positions",
    "_alignment_tab_positions",
    "_alignment_tab_count",
    "_alignment_cells",
    "_is_multicolumn_row",
    "_is_multicolumn_block",
    "_pair_count",
    "_grid_rows",
    "_grid_candidates",
    "_aligned_snippet",
    "wrap_multicolumn_block",
    "_top_level_term_positions",
    "_top_level_cdot_positions",
    "_row_terms",
    "_row_lhs",
    "_note_start",
    "_row_terms",
    "_factors",
    "_group_end",
    "_command_at",
    "_top_level_positions",
    "_right_of",
    "_nested",
    "_bracket_terms",
    "_is_list",
    "_run_width",
    "_open_inline_brackets",
    "_width_requests",
    "_on_lines",
    "_break_inside",
    "_aligned_lines",
    "_bracket_on_lines",
    "_side_on_lines",
    "_shorten_matrices",
    "collect_width_measurement_requests",
    "measure_latex_widths",
    "_pack_greedy",
    "wrap_row_using_widths",
    "convert_long_rows_to_multiline",
    "convert_notebook_long_rows",
    "ensure_blank_lines_before_lists",
    "fix_double_subscripts",
    "restore_equation_labels",
    "_split_rows",
    "_iter_equation_texts",
    "_iter_align_blocks",
    "_gather_line_spans",
    "_gather_line",
    "_gather_lines",
    "_gather_line_rows",
    "_wrapped_rows",
    "_printed_rows",
    "number_by_first_row",
    "_split_numbers",
    "_one_number",
    "_joined_rows",
    "footnotes_to_latex",
    "markdown_pieces",
    "written_notes",
    "nearest_note",
    "share_footnotes",
    "restore_footnotes",
    "keep_with_equation",
    "headings_on_their_own_lines",
    "keep_equation_text",
    "footnote_marks",
    "footnote_preamble",
    "patch_footnotes",
    "_FOOTNOTE_MARKS",
    "patch_cancel_package",
    "patch_table_captions",
    "patch_margins",
    "remove_title_block",
    "convert_lettered_lists",
    "_label_sequence_kind",
    "pick_latex_engine",
    "compile_latex",
    "_TABLE_CAPTION_FALLBACK",
    "_GREEK_IN_TEXT",
    "_BOLD_IN_MATH",
    "_micro_signs",
]


@pytest.mark.parametrize("name", _SHARED_NAMES)
def test_shared_name_exists_in_both(standalone, name):
    assert hasattr(module_impl, name), f"{name!r} missing from kilojoule.export._pdf"
    assert hasattr(standalone, name), (
        f"{name!r} exists in kilojoule.export._pdf but not in the standalone "
        "script -- the two have drifted out of sync"
    )


_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
_PNG_B64 = base64.b64encode(_PNG_BYTES).decode("ascii")

_TABLE_HTML = """
<table><caption>Sync Check</caption>
<thead><tr><th></th><th>T [K]</th></tr></thead>
<tbody><tr><th>1</th><td>300.0</td></tr></tbody></table>
"""

_FIGURE_HTML = (
    '<figure><img src="data:image/png;base64,%s" alt="x"><figcaption>Cap</figcaption></figure>'
    % _PNG_B64
)


def test_html_table_to_latex_matches(standalone):
    assert module_impl.html_table_to_latex(_TABLE_HTML) == standalone.html_table_to_latex(_TABLE_HTML)


def test_html_figure_to_latex_matches(standalone, tmp_path):
    a_text, a_path = module_impl.html_figure_to_latex(_FIGURE_HTML, tmp_path / "a")
    b_text, b_path = standalone.html_figure_to_latex(_FIGURE_HTML, tmp_path / "b")
    # normalize the filename each wrote before comparing the surrounding LaTeX
    assert a_text.replace(a_path.name, "FILE") == b_text.replace(b_path.name, "FILE")


def test_escape_latex_matches(standalone):
    sample = r"50%_off & $5#1 {a} ~b^c \d"
    assert module_impl.escape_latex(sample) == standalone.escape_latex(sample)


def test_ensure_blank_lines_before_lists_matches(standalone):
    nb_a = {"cells": [{"cell_type": "markdown", "source": "Intro\n- a\n- b\n"}]}
    nb_b = json.loads(json.dumps(nb_a))
    module_impl.ensure_blank_lines_before_lists(nb_a)
    standalone.ensure_blank_lines_before_lists(nb_b)
    assert nb_a == nb_b


def test_fix_double_subscripts_matches(standalone):
    nb_a = {
        "cells": [
            {"cell_type": "markdown", "source": "Text eta_II_DL and $x_a_b + T_1$\n"},
            {
                "cell_type": "code",
                "outputs": [{"data": {"text/markdown": [
                    "\\begin{align}{ \\eta_{II,DL} }&={ eta_II_DL }\\end{align}\n"
                ]}}],
            },
        ]
    }
    nb_b = json.loads(json.dumps(nb_a))
    assert module_impl.fix_double_subscripts(nb_a) == standalone.fix_double_subscripts(nb_b) == 2
    assert nb_a == nb_b


def test_multi_subscript_regex_matches_display():
    from kilojoule import display

    assert module_impl._MULTI_SUBSCRIPT_NAME_RE.pattern == display._MULTI_SUBSCRIPT_NAME_RE.pattern


@pytest.mark.parametrize(
    "row", ["x &= a = b = c", "a &= 1 = 2 & b &= 3", r"x &= \text{R\&D} = \begin{matrix} 1 & 2 \end{matrix}"]
)
def test_split_progression_row_matches(standalone, row):
    assert module_impl.split_progression_row(row) == standalone.split_progression_row(row)
    assert module_impl._alignment_tab_count(row) == standalone._alignment_tab_count(row)


def test_multicolumn_wrapping_matches(standalone):
    text = r"\begin{align} a &= 1 & b &= 2 & c &= 3 \\ d &= 4 & e &= 5 \end{align}"
    nb = {"cells": [{"cell_type": "markdown", "source": text}]}
    requests = module_impl.collect_width_measurement_requests(nb)
    assert requests == standalone.collect_width_measurement_requests(nb)
    widths = dict(zip(requests, [300.0, 200.0, 100.0]))
    for row_width in (400.0, 250.0, 50.0):
        assert module_impl.convert_long_rows_to_multiline(
            text, widths, row_width
        ) == standalone.convert_long_rows_to_multiline(text, widths, row_width)


def test_rows_with_notes_match(standalone):
    text = (r"\begin{align} T(L) &= T_s + a \qquad \text{(boundary condition at }x = L\text{: line 5)} \notag \\"
            r" a - b &= c \cdot d = e \end{align}")
    nb = {"cells": [{"cell_type": "markdown", "source": text}]}
    requests = module_impl.collect_width_measurement_requests(nb)
    assert requests == standalone.collect_width_measurement_requests(nb)
    widths = {request: 5.0*len(request) for request in requests}
    for row_width in (900.0, 400.0, 200.0):
        assert module_impl.convert_long_rows_to_multiline(
            text, widths, row_width
        ) == standalone.convert_long_rows_to_multiline(text, widths, row_width)


def test_a_solutions_steps_match(standalone):
    text = (r"\begin{gather} x + y = a + b \qquad \text{(at }y = 0\text{)} \notag \\ \begin{aligned} z &= c \cdot d \\"
            r" &= e + f \end{aligned} \end{gather}")

    def notebook():
        return {"cells": [{"cell_type": "code", "outputs": [{"output_type": "display_data",
                                                            "data": {"text/markdown": text}}]}]}

    requests = module_impl.collect_width_measurement_requests(notebook())
    assert requests == standalone.collect_width_measurement_requests(notebook())
    widths = {request: 5.0*len(request) for request in requests}
    for row_width in (900.0, 200.0, 100.0):
        assert module_impl.convert_long_rows_to_multiline(
            text, widths, row_width
        ) == standalone.convert_long_rows_to_multiline(text, widths, row_width)
    one, other = notebook(), notebook()
    assert module_impl.number_by_first_row(one) == standalone.number_by_first_row(other) == 1
    assert one == other


def test_wide_fractions_match(standalone):
    array = r"\begin{pmatrix}-1 & 2 \cdot 3\end{pmatrix}"
    text = (rf"\begin{{align}} x &= y \\ &= \frac{{ {array} + a }}{{ \cosh\left( {array} \right)"
            rf" + \frac{{ h \cdot {array} }}{{ {array} \cdot k - c }} \cdot \sinh\left( {array} \right) }} \end{{align}}")
    nb = {"cells": [{"cell_type": "markdown", "source": text}]}
    requests = module_impl.collect_width_measurement_requests(nb)
    assert requests == standalone.collect_width_measurement_requests(nb)
    widths = {request: 5.0*len(request) for request in requests}
    results = []
    for row_width in (5000.0, 900.0, 700.0, 400.0, 200.0):
        results.append(module_impl.convert_long_rows_to_multiline(text, widths, row_width))
        assert results[-1] == standalone.convert_long_rows_to_multiline(text, widths, row_width)
    assert results[0] == (text, 0) or "aligned" not in results[0][0]
    assert all("aligned" in new for new, _ in results[1:])


def test_wide_brackets_match(standalone):
    items = ", ".join(rf"\mathrm{{item_{n}}} = {n} \rightarrow \left[ {n}, {n + 1} \right]" for n in range(9))
    text = (rf"\begin{{align}} x &= f\left( {items} \right) \\ &= \left( a \cdot \left\{{ {items} \right\}} + b \right) \end{{align}}"
            f"\n\nIn text, $x = \\left( {items} \\right)$.")
    nb = {"cells": [{"cell_type": "markdown", "source": text}]}
    requests = module_impl.collect_width_measurement_requests(nb)
    assert requests == standalone.collect_width_measurement_requests(nb)
    widths = {request: 5.0*len(request) for request in requests}
    for row_width in (5000.0, 900.0, 400.0):
        results = []
        for module in (module_impl, standalone):
            copy = {"cells": [{"cell_type": "markdown", "source": text}]}
            results.append((module.convert_notebook_long_rows(copy, widths, row_width), copy))
        assert results[0] == results[1] and (results[0][0] == 0) == (row_width == 5000.0)


def test_top_level_term_positions_matches(standalone):
    s = r"\left( a \right) - {m}_1 \cdot h_1 + c"
    assert module_impl._top_level_term_positions(s) == standalone._top_level_term_positions(s)


def test_convert_lettered_lists_matches(standalone, tmp_path):
    body = r"\begin{itemize}\item (a) First\item (b) Second\end{itemize}"
    tex_a = tmp_path / "a.tex"
    tex_b = tmp_path / "b.tex"
    tex_a.write_text(body, encoding="utf-8")
    tex_b.write_text(body, encoding="utf-8")
    n_a = module_impl.convert_lettered_lists(tex_a)
    n_b = standalone.convert_lettered_lists(tex_b)
    assert n_a == n_b
    assert tex_a.read_text(encoding="utf-8") == tex_b.read_text(encoding="utf-8")


def test_patch_cancel_package_matches(standalone, tmp_path):
    body = r"\usepackage{amsmath} % Equations" + "\n"
    tex_a = tmp_path / "a.tex"
    tex_b = tmp_path / "b.tex"
    tex_a.write_text(body, encoding="utf-8")
    tex_b.write_text(body, encoding="utf-8")
    module_impl.patch_cancel_package(tex_a)
    standalone.patch_cancel_package(tex_b)
    assert tex_a.read_text(encoding="utf-8") == tex_b.read_text(encoding="utf-8")


def test_footnotes_match(standalone):
    text = ("\\begin{align}\n  a &= b \\,{}^{\\dagger} \\tag{2} %kilojoule-label{eq:a} %kilojoule-note{1}\n\\end{align}\n\n"
            'Text.<sup data-kilojoule-note="2">‡</sup>\n\n<hr data-kilojoule-notes width="25%" align="left">\n\n'
            '<small data-kilojoule-note="1"><sup>†</sup> one</small><br>\n'
            '<small data-kilojoule-note="2"><sup>‡</sup> two</small>\n\n')
    nb_a = {"cells": [{"cell_type": "code", "source": "", "outputs": [{"data": {"text/markdown": text}}]}]}
    nb_b = json.loads(json.dumps(nb_a))
    assert module_impl.footnote_marks(nb_a) == standalone.footnote_marks(nb_b) == "symbols"
    assert module_impl.restore_footnotes(nb_a) == standalone.restore_footnotes(nb_b) == 2
    assert nb_a == nb_b and "kilojoule-note" not in json.dumps(nb_a)
    for marks in ("symbols", "letters", "numbers"):
        assert module_impl.footnote_preamble(marks) == standalone.footnote_preamble(marks)


def test_text_kept_with_its_equation_matches(standalone):
    text = ("#### (a) The coefficient\n\nHilpert (Hilpert, 1933):[^kj1]\n\n\\begin{align}\n  a &= b\n\\end{align}\n\n"
            "where $a$ is the average Nusselt number.\n\n[^kj1]: one\n")
    nb_a = {"cells": [{"cell_type": "code", "source": "", "outputs": [{"data": {"text/markdown": text}}]}]}
    nb_b = json.loads(json.dumps(nb_a))
    assert module_impl.keep_equation_text(nb_a) == standalone.keep_equation_text(nb_b) == 3
    assert nb_a == nb_b and "nopagebreak" in json.dumps(nb_a)


def test_shared_footnotes_match(standalone):
    cases = json.loads((Path(__file__).parent / "footnotes.json").read_text(encoding="utf-8"))
    for case in cases:
        nb_a = {"cells": [{"cell_type": "markdown", "source": source} for source in case["cells"]]}
        nb_b = json.loads(json.dumps(nb_a))
        assert module_impl.share_footnotes(nb_a) == standalone.share_footnotes(nb_b)
        assert nb_a == nb_b


def test_a_rows_own_space_matches(standalone):
    text = "\\begin{align}\n a &= b = c \\\\[8pt]\n d &= e\n\\end{align}"
    assert (module_impl.convert_long_rows_to_multiline(text, {}, None)
            == standalone.convert_long_rows_to_multiline(text, {}, None))


def test_restore_equation_labels_matches(standalone):
    math = "\\begin{align}\n  a &= b \\tag{2} %kilojoule-label{eq:energy}\n\\end{align}\n"
    text = "From <!--kilojoule-eqref{eq:energy}-->(2)<!--/kilojoule-eqref-->, ..."
    steps = "\\begin{align}\n  C &= T \\qquad %kilojoule-eqref{eq:energy}\n    \\text{(2)} \\\\\n  C &= 1\n\\end{align}\n"
    nb_a = {
        "cells": [
            {"cell_type": "code", "source": "", "outputs": [{"data": {"text/markdown": [math, text]}}]},
            {"cell_type": "code", "source": "", "outputs": [{"data": {"text/markdown": steps}}, {"data": {"text/markdown": math}}]},
            {"cell_type": "markdown", "source": "See \\eqref{eq:energy}."},
        ]
    }
    nb_b = json.loads(json.dumps(nb_a))
    assert module_impl.restore_equation_labels(nb_a) == standalone.restore_equation_labels(nb_b) == 4
    assert nb_a == nb_b
    restored = "".join(nb_a["cells"][0]["outputs"][0]["data"]["text/markdown"])
    assert "a &= b \\label{eq:energy}\n" in restored and "From \\eqref{eq:energy}, ..." in restored
    steps, again = (out["data"]["text/markdown"] for out in nb_a["cells"][1]["outputs"])
    assert "C &= T \\qquad \\text{\\eqref{eq:energy}} \\\\\n" in steps
    # shown again, it keeps its number: a label can be given only once
    assert "a &= b \\tag{\\ref{eq:energy}}\n" in "".join(again)
