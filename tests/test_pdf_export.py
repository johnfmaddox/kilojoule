# -*- coding: utf-8 -*-
"""Tests for kilojoule.export._pdf -- the table/figure/equation/list fixups
export_pdf() applies to a notebook before/after nbconvert --to latex.

These exercise pure string/data transforms; only the tests of Greek letters in
units and of the real width of a wide row, skipped without the engine, shell
out to an actual LaTeX engine (see test_measure_latex_widths_* for how that's
tested without one).
"""

import base64
import json
import re
import shutil
import subprocess

import pytest

from kilojoule.export import _pdf as pdfx

_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
_PNG_B64 = base64.b64encode(_PNG_BYTES).decode("ascii")


# ---------------------------------------------------------------------------
# escape_latex / captioned_block
# ---------------------------------------------------------------------------
def test_escape_latex_escapes_special_characters():
    assert pdfx.escape_latex("50%_off & $5#1 {a} ~b^c") == (
        r"50\%\_off \& \$5\#1 \{a\} \textasciitilde{}b\textasciicircum{}c"
    )


def test_escape_latex_strips_and_handles_empty():
    assert pdfx.escape_latex("   ") == ""
    assert pdfx.escape_latex("") == ""


def test_captioned_block_wraps_in_indivisible_minipage():
    result = pdfx.captioned_block(r"\captionof{table}{Foo}", r"\begin{tabular}{l}x\end{tabular}")
    assert r"\begin{minipage}{\linewidth}" in result
    assert r"\end{minipage}" in result
    assert r"\centering" in result
    # caption appears before the content, in the order given
    assert result.index("Foo") < result.index("tabular")


def test_captioned_block_forces_a_paragraph_break_before_and_after():
    """A minipage is inline content -- it happily continues on
    the same line as whatever precedes it (e.g. a Markdown ####-level
    heading, which compiles to LaTeX's run-in \\paragraph) instead of
    starting on its own line. A leading/trailing \\leavevmode\\par forces
    the break regardless of what surrounds it -- a bare \\par alone isn't
    enough, since TeX ignores \\par when nothing's been typeset since the
    heading (an "empty" paragraph); \\leavevmode guarantees there's
    something for it to actually end."""
    result = pdfx.captioned_block("body")
    assert result.startswith(r"\leavevmode\par")
    assert result.endswith(r"\leavevmode\par")
    minipage_pos = result.index(r"\begin{minipage}")
    assert 0 < minipage_pos  # \leavevmode\par comes first, not after


# ---------------------------------------------------------------------------
# html_table_to_latex
# ---------------------------------------------------------------------------
_TABLE_HTML_WITH_CAPTION = """
<table border="1" class="dataframe">
  <caption>My Table</caption>
  <thead><tr><th></th><th>T [K]</th><th>p [kPa]</th></tr></thead>
  <tbody>
    <tr><th>1</th><td>300.0</td><td>101.3</td></tr>
    <tr><th>2</th><td>-</td><td>200.0</td></tr>
  </tbody>
</table>
"""

_TABLE_HTML_NO_CAPTION = """
<table><thead><tr><th>x</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>
"""


def test_html_table_to_latex_uses_own_caption():
    result = pdfx.html_table_to_latex(_TABLE_HTML_WITH_CAPTION)
    assert r"\captionof{table}{My Table}" in result
    assert r"\begin{tabular}" in result
    assert r"\resizebox" in result
    assert "300.0" in result and "101.3" in result


def test_html_table_to_latex_falls_back_when_no_caption():
    result = pdfx.html_table_to_latex(_TABLE_HTML_NO_CAPTION)
    assert (r"\captionof{table}{%s}" % pdfx._TABLE_CAPTION_FALLBACK) in result


def test_html_table_to_latex_wraps_caption_and_table_together():
    """The caption and table must be emitted inside the same
    captioned_block (a single indivisible minipage) so LaTeX can't split
    them across a page break."""
    result = pdfx.html_table_to_latex(_TABLE_HTML_WITH_CAPTION)
    assert r"\begin{minipage}" in result
    cap_pos = result.index(r"\captionof{table}")
    tab_pos = result.index(r"\begin{tabular}")
    end_pos = result.rindex(r"\end{minipage}")
    assert cap_pos < tab_pos < end_pos


def test_html_table_to_latex_escapes_and_unescapes_caption_html_entities():
    html = _TABLE_HTML_WITH_CAPTION.replace("My Table", "Air &amp; Water_1")
    result = pdfx.html_table_to_latex(html)
    assert r"Air \& Water\_1" in result


def test_escape_latex_outside_math_keeps_symbol_and_escapes_units():
    # Humid-air units (kg_water, kg_a) used to reach LaTeX with a bare `_`
    # outside math mode -- "Missing $ inserted" on every state table.
    assert pdfx.escape_latex_outside_math(
        r"$h_{w}$ [kJ/kg_water]"
    ) == r"$h_{w}$ [kJ/kg\_water]"
    assert pdfx.escape_latex_outside_math(
        r"$\omega$ [kg_water/kg_a]"
    ) == r"$\omega$ [kg\_water/kg\_a]"
    assert pdfx.escape_latex_outside_math("x [%] &amp; y") == r"x [\%] \& y"
    assert pdfx.escape_latex_outside_math(r"$T$ [K]") == r"$T$ [K]"
    assert pdfx.escape_latex_outside_math("") == ""


def test_html_table_to_latex_escapes_header_units_outside_math():
    html = (
        "<table><thead><tr><th></th><th>$h_{w}$ [kJ/kg_water]</th>"
        "<th>$\\dot{m}$ [kg/s]</th></tr></thead>"
        "<tbody><tr><th>1</th><td>146.6</td><td>20.0</td></tr></tbody></table>"
    )
    result = pdfx.html_table_to_latex(html)
    assert r" & $h_{w}$ [kJ/kg\_water] & $\dot{m}$ [kg/s] \\" in result


def test_html_table_to_latex_leaves_unrecognizable_html_untouched():
    assert pdfx.html_table_to_latex("<table></table>") == "<table></table>"


def test_html_table_to_latex_dash_cells_not_mangled_by_escaping():
    # "-" is a placeholder for missing data; escape_latex() special-cases it
    # to pass through unescaped (it isn't a special LaTeX character anyway,
    # but this pins the behavior for cells that are exactly "-").
    result = pdfx.html_table_to_latex(_TABLE_HTML_WITH_CAPTION)
    assert "2 & - & 200.0 \\\\" in result


# ---------------------------------------------------------------------------
# html_figure_to_latex
# ---------------------------------------------------------------------------
def _figure_html(caption=None):
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return (
        f'<figure style="text-align:center">'
        f'<img src="data:image/png;base64,{_PNG_B64}" alt="{caption or ""}" style="max-width:100%">'
        f"{cap}</figure>"
    )


def test_html_figure_to_latex_extracts_image_and_caption(tmp_path):
    out_path = tmp_path / "fig"
    new_text, written = pdfx.html_figure_to_latex(_figure_html("A Diagram"), out_path)
    assert written is not None
    assert written.suffix == ".png"
    assert written.read_bytes() == _PNG_BYTES
    assert r"\includegraphics" in new_text
    assert written.name in new_text
    assert r"\captionof{figure}{A Diagram}" in new_text


def test_html_figure_to_latex_caption_appears_after_image(tmp_path):
    """Caption goes *below* the figure -- captionof{figure} must come after
    the \\includegraphics line, not before it."""
    new_text, _ = pdfx.html_figure_to_latex(_figure_html("Below Me"), tmp_path / "fig-out")
    img_pos = new_text.index(r"\includegraphics")
    cap_pos = new_text.index(r"\captionof{figure}")
    assert img_pos < cap_pos


def test_html_figure_to_latex_no_caption_when_no_figcaption(tmp_path):
    new_text, written = pdfx.html_figure_to_latex(_figure_html(None), tmp_path / "fig")
    assert written is not None
    assert r"\captionof" not in new_text


def test_html_figure_to_latex_returns_unchanged_when_nothing_found():
    html = "<p>no figure here</p>"
    new_text, written = pdfx.html_figure_to_latex(html, "unused")
    assert new_text == html
    assert written is None


# ---------------------------------------------------------------------------
# extract_cell_figures / extract_cell_attachments
# ---------------------------------------------------------------------------
def test_extract_cell_figures_moves_result_into_text_markdown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "outputs": [
                    {"data": {"text/html": _figure_html("Plot One")}},
                ],
            }
        ]
    }
    n_fixed, written = pdfx.extract_cell_figures(nb, "mynb")
    assert n_fixed == 1
    assert len(written) == 1
    assert written[0].exists()
    md = nb["cells"][0]["outputs"][0]["data"]["text/markdown"]
    assert r"\captionof{figure}{Plot One}" in (md if isinstance(md, str) else "".join(md))


def test_extract_cell_figures_reads_every_figure_in_text_markdown(tmp_path, monkeypatch):
    # a %%kilojoule cell's output: the optimizer's #[plot]
    monkeypatch.chdir(tmp_path)
    markdown = "**Maximized** $y$\n\n" + _figure_html("Plot One") + "\n\ntext\n\n" + _figure_html("Plot Two")
    nb = {"cells": [{"cell_type": "code", "outputs": [{"data": {"text/markdown": markdown}}]}]}
    n_fixed, written = pdfx.extract_cell_figures(nb, "mynb")
    assert n_fixed == 2
    assert [p.name for p in written] == ["mynb.pdf-export-figure-cell0-output0.png",
                                         "mynb.pdf-export-figure-cell0-output0-2.png"]
    assert all(p.exists() for p in written)
    md = nb["cells"][0]["outputs"][0]["data"]["text/markdown"]
    assert md.startswith("**Maximized** $y$")
    assert r"\captionof{figure}{Plot One}" in md and r"\captionof{figure}{Plot Two}" in md
    assert "<figure" not in md


def test_extract_cell_attachments_bare_img_becomes_markdown_image(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": '<img src="attachment:pic.png" style="max-width:100%">',
                "attachments": {"pic.png": {"image/png": _PNG_B64}},
            }
        ]
    }
    n_fixed, written = pdfx.extract_cell_attachments(nb, "mynb")
    assert n_fixed == 1
    assert written[0].exists()
    new_source = nb["cells"][0]["source"]
    assert new_source.startswith("![](")
    assert written[0].name in new_source


def test_extract_cell_attachments_figure_wrapper_becomes_captioned_block(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = (
        "<figure>"
        '<img src="attachment:pic.png">'
        "<figcaption>Setup Diagram</figcaption>"
        "</figure>"
    )
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": source,
                "attachments": {"pic.png": {"image/png": _PNG_B64}},
            }
        ]
    }
    n_fixed, written = pdfx.extract_cell_attachments(nb, "mynb")
    assert n_fixed == 1
    new_source = nb["cells"][0]["source"]
    assert r"\begin{minipage}" in new_source
    assert r"\captionof{figure}{Setup Diagram}" in new_source
    assert written[0].name in new_source


def test_extract_cell_attachments_no_attachments_is_noop():
    nb = {"cells": [{"cell_type": "markdown", "source": "no images here"}]}
    n_fixed, written = pdfx.extract_cell_attachments(nb, "mynb")
    assert n_fixed == 0
    assert written == []


# ---------------------------------------------------------------------------
# Equation-wrapping: pure position-finding helpers
# ---------------------------------------------------------------------------
def test_top_level_equals_positions_skips_braced_and_delimited_content():
    s = r"a = \frac{x=y}{z} = \left( p = q \right)"
    # only the two top-level "=" (not the ones inside {x=y} or \left...\right)
    positions = pdfx._top_level_equals_positions(s)
    assert len(positions) == 2
    assert s[positions[0]] == "=" and s[positions[1]] == "="


def test_split_progression_row_splits_multi_step_row():
    row = "x &= a = b = c"
    result = pdfx.split_progression_row(row)
    assert result[0] == "x &= a"
    assert result[1:] == ["&= b", "&= c"]


def test_split_progression_row_leaves_single_step_row_unchanged():
    row = "x &= a + b"
    assert pdfx.split_progression_row(row) == ["x &= a + b"]


# A row of side-by-side `symbol = value` columns, as Quantities/Summary
# (n_col=3) writes it
_MULTICOLUMN_ROW = (
    r"{ c_{p,air} }&={ 1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{kg} \cdot \mathrm{K}\right)} }"
    r"&{ c_{p,cp} }&={ 1.15\ \frac{\mathrm{kJ}}{\left(\mathrm{kg} \cdot \mathrm{K}\right)} }"
    r"&{ LHV }&={ 44000\ \frac{\mathrm{kJ}}{\mathrm{kg}} }"
)


def test_alignment_tab_count_ignores_escaped_and_nested_ampersands():
    assert pdfx._alignment_tab_count("x &= a = b") == 1
    assert pdfx._alignment_tab_count(_MULTICOLUMN_ROW) == 5
    assert pdfx._alignment_tab_count(r"x &= \text{R\&D} = 2") == 1
    assert pdfx._alignment_tab_count(r"A &= \begin{bmatrix} 1 & 2 \end{bmatrix} = B") == 1
    assert pdfx._alignment_tab_count(r"S &= \{1, 2\} & T &= 3") == 3


def test_alignment_cells_round_trip():
    cells = pdfx._alignment_cells(_MULTICOLUMN_ROW)
    assert len(cells) == 6
    assert "&".join(cells) == _MULTICOLUMN_ROW


def test_grid_rows_breaks_between_pairs_and_keeps_row_breaks():
    rows = ["a &= 1 & b &= 2 & c &= 3", "d &= 4 & e &= 5 & f &= 6"]
    assert pdfx._grid_rows(rows, 3) == rows
    assert pdfx._grid_rows(rows, 2) == ["a &= 1 & b &= 2", "c &= 3", "d &= 4 & e &= 5", "f &= 6"]
    assert pdfx._grid_rows(rows, 1) == ["a &= 1", "b &= 2", "c &= 3", "d &= 4", "e &= 5", "f &= 6"]
    # a short last row (Summary with 5 entries) and an "&&" comment column
    assert pdfx._grid_rows(["a &= 1 & b &= 2", "c &= 3"], 1) == ["a &= 1", "b &= 2", "c &= 3"]
    assert pdfx._grid_rows([r"x &= 1 && \text{(given)}"], 1) == ["x &= 1", r"& \text{(given)}"]


def _grid_widths(rows, by_cols):
    """Fake measured widths for each layout of `rows`, keyed like
    collect_width_measurement_requests keys them."""
    return {
        pdfx._aligned_snippet(pdfx._grid_rows(rows, cols)): width
        for cols, width in by_cols.items()
    }


def test_wrap_multicolumn_block_uses_most_columns_that_fit():
    rows = ["a &= 1 & b &= 2 & c &= 3", "d &= 4 & e &= 5 & f &= 6"]
    widths = _grid_widths(rows, {3: 600.0, 2: 400.0, 1: 200.0})
    assert pdfx.wrap_multicolumn_block(rows, widths, row_width=500.0) == pdfx._grid_rows(rows, 2)
    assert pdfx.wrap_multicolumn_block(rows, widths, row_width=700.0) == rows
    # nothing fits: one pair per row is as narrow as it gets
    assert pdfx.wrap_multicolumn_block(rows, widths, row_width=100.0) == pdfx._grid_rows(rows, 1)
    # unmeasured: leave it as written
    assert pdfx.wrap_multicolumn_block(rows, {}, row_width=500.0) == rows


def test_wrap_multicolumn_block_leaves_room_for_equation_numbers():
    """A row that only just fits the page would have its "(8)" moved
    onto a line of its own, so numbered align needs extra room."""
    rows = ["a &= 1 & b &= 2 & c &= 3"]
    widths = _grid_widths(rows, {3: 490.0, 2: 330.0, 1: 160.0})
    assert pdfx.wrap_multicolumn_block(rows, widths, 506.0, numbered=False) == rows
    assert pdfx.wrap_multicolumn_block(rows, widths, 506.0) == pdfx._grid_rows(rows, 2)

    text = r"\begin{align*} a &= 1 & b &= 2 & c &= 3 \end{align*}"
    assert pdfx.convert_long_rows_to_multiline(text, widths, 506.0) == (text, 0)
    new_text, n_split = pdfx.convert_long_rows_to_multiline(text.replace("*", ""), widths, 506.0)
    assert n_split == 1


def test_grid_rows_drops_blank_trailing_cells():
    # Quantities' short last row ends in "&{  }"
    rows = ["{ a }&={ 1 }&{ b }&={ 2 }&{ c }&={ 3 }", "{ d }&={ 4 }&{ e }&={ 5 }&{  }"]
    assert pdfx._grid_rows(rows, 2) == [
        "{ a }&={ 1 }&{ b }&={ 2 }", "{ c }&={ 3 }", "{ d }&={ 4 }&{ e }&={ 5 }",
    ]


def test_split_progression_row_leaves_multicolumn_row_alone():
    """The 2nd and 3rd "=" of a Quantities row start its other columns: they
    aren't steps of one equation, which would go on lines of their own."""
    assert pdfx.split_progression_row(_MULTICOLUMN_ROW) == [_MULTICOLUMN_ROW]
    assert pdfx.split_progression_row("a &= 1 & b &= 2") == ["a &= 1 & b &= 2"]


def test_wrap_row_using_widths_leaves_multicolumn_row_alone():
    row = "a &= x + y & b &= z + w"
    widths = {row: 500.0, "a &= x": 10.0, "+ y & b &= z": 10.0, "+ w": 10.0}
    assert pdfx.wrap_row_using_widths(row, widths, row_width=50.0) == [row]


def test_convert_long_rows_keeps_quantities_block_columns():
    from kilojoule.display import Quantities
    from kilojoule.units import Quantity

    ns = {
        "c_p_air": Quantity(1.005, "kJ/kg/K"),
        "c_p_cp": Quantity(1.15, "kJ/kg/K"),
        "LHV": Quantity(44000, "kJ/kg"),
        "k_air": Quantity(1.4, ""),
        "k_cp": Quantity(1.33, ""),
        "HHV": Quantity(47500, "kJ/kg"),
    }
    text = Quantities(list(ns), n_col=3, namespace=ns).latex_string
    block = pdfx._ALIGN_ENV_RE.search(text).group(1)
    rows_before = [r.replace("\\notag", "").strip() for r in block.split("\\\\") if r.strip()]
    assert len(rows_before) == 2 and block.count("\\notag") == 1  # one number, on the first row

    nb = {"cells": [{"cell_type": "markdown", "source": text}]}
    requests = pdfx.collect_width_measurement_requests(nb)
    # one aligned snippet per layout: 3, 2, and 1 pairs per row
    assert requests == [
        pdfx._aligned_snippet(pdfx._grid_rows(rows_before, cols)) for cols in (3, 2, 1)
    ]

    def rows_of(new_text):
        body = pdfx._ALIGN_ENV_RE.search(new_text).group(1)
        return [r.strip() for r in body.split("\\\\") if r.strip()]

    # fits: untouched
    widths = dict(zip(requests, [400.0, 300.0, 150.0]))
    new_text, n_split = pdfx.convert_long_rows_to_multiline(text, widths, row_width=500.0)
    assert (new_text, n_split) == (text, 0)

    # too wide for 3 columns: 2 + 1 per row, every "symbol = value" kept whole
    new_text, n_split = pdfx.convert_long_rows_to_multiline(text, widths, row_width=350.0)
    rows_after = rows_of(new_text)
    assert [r.endswith("\\notag") for r in rows_after] == [False, True, True, True]
    rows_after = [r.removesuffix("\\notag").strip() for r in rows_after]
    assert rows_after == pdfx._grid_rows(rows_before, 2)
    assert n_split == 2
    assert [pdfx._pair_count(r) for r in rows_after] == [2, 1, 2, 1]
    assert rows_after[1].startswith(r"{ \mathrm{LHV}") and rows_after[1].count("&") == 1
    assert "\\begin{align}" in new_text and "\\end{align}" in new_text


def test_a_row_split_into_several_keeps_the_number_it_has():
    """However many lines the page needs for it, it's one line of the notebook"""
    def rows(*written, env="align"):
        body = "\n".join(written)
        new, _ = pdfx.convert_long_rows_to_multiline(f"\\begin{{{env}}}\n{body}\n\\end{{{env}}}", {}, None)
        return [r.strip() for r in pdfx._ALIGN_ENV_RE.search(new).group(1).split("\\\\")]

    assert rows("Q &= a b = 2 = 5") == ["Q &= a b", "&= 2 \\notag", "&= 5 \\notag"]
    # one that has no number still has none, and a block with a number on each line keeps them
    assert rows("Q &= a = 2 \\notag \\\\", "&= 5") == ["Q &= a \\notag", "&= 2 \\notag", "&= 5"]
    assert rows("Q &= a = 2 \\\\", "&= 5 \\nonumber") == ["Q &= a", "&= 2 \\notag", "&= 5 \\notag"]
    # what names the number goes with it, and never into a comment
    assert rows("Q &= a = 2 \\label{eq:q}") == ["Q &= a \\label{eq:q}", "&= 2 \\notag"]
    assert rows("Q &= a = 2 \\tag{\\ref{eq:q}}") == ["Q &= a \\tag{\\ref{eq:q}}", "&= 2 \\notag"]
    assert rows("Q &= 5\\,\\% % a note \\label{eq:q}") == ["Q &= 5\\,\\% \\label{eq:q} % a note"]
    assert rows("Q &= a = 2 \\tag{A}", env="align*") == ["Q &= a \\tag{A}", "&= 2"]
    assert rows("Q &= a = 2", env="align*") == ["Q &= a", "&= 2"]


def test_top_level_term_positions_binary_minus_after_right_paren():
    """A binary "-"/"+" immediately following "\\right)" (very
    common in kilojoule's energy-balance derivations, e.g. "...\\right) -
    {m}_1...") must be recognized as a term separator, not mistaken for a
    unary sign on what follows.
    """
    s = r"\left( a \right) - {m}_1 \cdot h_1"
    positions = pdfx._top_level_term_positions(s)
    assert len(positions) == 1
    assert s[positions[0]] == "-"


def test_top_level_term_positions_leading_sign_is_not_a_split_point():
    s = r"-52.547 + x"
    positions = pdfx._top_level_term_positions(s)
    assert len(positions) == 1
    assert s[positions[0]] == "+"  # the leading "-" is unary, not a split point


def test_row_terms_reconstructs_original_row():
    row = r"a + b - \left(c\right) + d"
    terms = pdfx._row_terms(row)
    assert "".join(terms) == row
    assert len(terms) == 4


def test_top_level_cdot_positions_fallback_split():
    s = r"a \cdot b \cdot \left( c \cdot d \right)"
    positions = pdfx._top_level_cdot_positions(s)
    # only the two top-level \cdot, not the one nested inside \left...\right
    assert len(positions) == 2


def test_an_arrow_does_not_close_a_group():
    # \rightarrow starts like \right: the row was split inside \left(...\right)
    s = r"F_{0 \rightarrow \lambda}\left( a \cdot b \right) - F_{0 \rightarrow \lambda}\left( c \cdot d \right) \cdot e"
    assert [s[i:i + 7] for i in pdfx._top_level_cdot_positions(s)] == [r"\cdot e"]
    assert len(pdfx._row_terms(s)) == 2
    arrow = r"x \rightarrow \left( a \cdot b - c = d \right) = y"
    assert pdfx._top_level_cdot_positions(arrow) == [] and pdfx._row_terms(arrow) == [arrow]
    assert pdfx._top_level_equals_positions(arrow) == [arrow.rindex("=")]


def test_the_signs_in_a_matrix_split_nothing():
    # a row was split in the middle of the array, which LaTeX can't read
    array = r"\begin{pmatrix}-1.5 & -2.5 & a \cdot b\end{pmatrix}"
    assert pdfx._row_terms(rf"x &= {array} - {array} \cdot c") == [rf"x &= {array} ", rf"- {array} \cdot c"]
    assert pdfx._factors(rf"- {array} \cdot c") == [f"- {array} ", r"\cdot c"]


def _found(s):
    return [(s[start:end], *(s[first:last] for first, last in spans)) for start, end, spans in pdfx._nested(s)]


def test_fractions_and_brackets_are_found_whole():
    s = r"a \cdot \sqrt{ \frac{ b_{\frac{1}{2}} }{ \frac{c}{d} } }^{\frac{1}{3}} + { \dfrac{e}{\{f\}} } \cdot f\left( \left[ g \right] \right)_0^h"
    assert _found(s) == [(r"\frac{ b_{\frac{1}{2}} }{ \frac{c}{d} }", r" b_{\frac{1}{2}} ", r" \frac{c}{d} "),
                         (r"\dfrac{e}{\{f\}}", "e", r"\{f\}"), (r"\left( \left[ g \right] \right)", r" \left[ g \right] ")]
    assert _found(r"\left\{ \frac{a}{b} \right\rangle x") == [(r"\left\{ \frac{a}{b} \right\rangle", r" \frac{a}{b} ")]
    # none in a matrix, an exponent or a subscript, none that isn't finished, and an arrow isn't a bracket
    assert _found(r"\begin{pmatrix}\frac{1}{2} & 3\end{pmatrix}^\frac12 x^{\frac{1}{2}}_{\left( a \right)} \frac{1}") == []
    assert _found(r"\left( a") == [] and _found(r"a \leftarrow b \rightarrow c") == []


def test_what_is_in_brackets_is_split_at_its_commas_or_signs():
    assert pdfx._bracket_terms(r" T = -5\,\mathrm{K}, x_{1,2} = \left( a, b \right), h = c + d ") == [
        r" T = -5\,\mathrm{K},", r" x_{1,2} = \left( a, b \right),", " h = c + d "]
    assert pdfx._bracket_terms("a + b \\cdot c - d") == ["a ", "+ b \\cdot c ", "- d"]
    assert pdfx._bracket_terms("a, ") == ["a, "]


def test_block_lhs_extracts_column_one_content():
    assert pdfx._row_lhs("x &= a + b") == "x"
    assert pdfx._row_lhs("no ampersand here") == ""


def test_collect_width_measurement_requests_covers_lhs_and_terms():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": r"\begin{align} x &= a + b \\ &= c \end{align}",
            }
        ]
    }
    requests = pdfx.collect_width_measurement_requests(nb)
    assert "x" in requests  # the block's shared column-1 content
    assert any("a + b" in r or r == "a + b" for r in requests)


# ---------------------------------------------------------------------------
# Equation-wrapping: width-driven packing/wrapping (fabricated widths, no
# LaTeX engine needed)
# ---------------------------------------------------------------------------
def test_pack_greedy_combines_pieces_that_fit():
    pieces = ["a", " + b", " + c", " + d"]
    widths = {
        "a": 10, "a + b": 20, "a + b + c": 30, "a + b + c + d": 45,
    }
    lines = pdfx._pack_greedy(pieces, widths, safe_width=30)
    assert lines == ["a + b + c", " + d"]


def test_wrap_row_using_widths_leaves_short_row_alone():
    row = "x &= a + b"
    widths = {row.strip(): 50.0}
    assert pdfx.wrap_row_using_widths(row, widths, row_width=100.0) == [row]


def test_wrap_row_using_widths_splits_too_wide_row():
    row = "x &= a + b + c"
    widths = {
        row.strip(): 100.0,
        "x &= a": 20.0,
        "+ b": 20.0,
        "+ c": 20.0,
        "x &= a+ b": 40.0,
    }
    result = pdfx.wrap_row_using_widths(row, widths, row_width=50.0)
    assert len(result) > 1
    # every continuation line is prefixed for the align environment
    for cont in result[1:]:
        assert cont.startswith(r"&\quad{}")


NOTED = r"T(L) &= T_s + a \qquad \text{(boundary condition at }x = L + b\text{: known temperature, line 5)}"


def test_a_rows_note_stays_whole():
    # its "=" isn't a step of the calculation, nor its "+" a term
    assert pdfx.split_progression_row(NOTED) == [NOTED]
    body, note = NOTED[:NOTED.index(r"\qquad")], NOTED[NOTED.index(r"\qquad"):]
    assert pdfx._row_terms(NOTED) == ["T(L) &= T_s ", "+ a ", note]
    first, last = pdfx.split_progression_row(r"x &= a = b \qquad \text{(at }y = 0\text{)}")
    assert (first, last) == ("x &= a", r"&= b \qquad \text{(at }y = 0\text{)}")
    # nor is a note split at a product in it
    assert pdfx._factors(r"\qquad \text{(at }y = 2 \cdot L\text{)}") == [r"\qquad \text{(at }y = 2 \cdot L\text{)}"]


def test_a_note_with_no_room_has_a_line_of_its_own():
    body, note = NOTED[:NOTED.index(r"\qquad")].strip(), NOTED[NOTED.index(r"\qquad"):]
    widths = {NOTED: 520.0, body: 100.0, "T(L) &= T_s": 60.0, note: 400.0, "+ a " + note: 420.0}
    assert pdfx.wrap_row_using_widths(NOTED, widths, 500.0) == [body, "&" + note]
    assert pdfx.wrap_row_using_widths(NOTED, widths, 530.0) == [NOTED]


def test_a_left_side_isnt_split():
    # a second "&" would start another pair of columns, off the page
    row = r"a \cdot b - c &= d \cdot e + f"
    assert pdfx._row_terms(row) == [r"a \cdot b - c &= d \cdot e ", "+ f"]
    assert pdfx._factors(r"a \cdot b - c &= d \cdot e ") == [r"a \cdot b - c &= d ", r"\cdot e "]
    widths = {row: 600.0, r"a \cdot b - c &= d \cdot e": 550.0, "+ f": 20.0, r"a \cdot b - c &= d": 300.0, r"\cdot e": 250.0}
    pieces = pdfx.wrap_row_using_widths(row, widths, 500.0)
    assert len(pieces) == 3 and all(piece.count("&") == 1 for piece in pieces)


def test_the_widest_left_side_sets_every_rows_room():
    rows = ["x &= a + b", "wide &= c", "&= d + e"]
    text = "\\begin{align}\n" + " \\\\\n".join(rows) + "\n\\end{align}"
    widths = {"x": 10.0, "wide": 200.0, "x &= a + b": 330.0, "x &= a": 150.0, "+ b": 170.0, "wide &= c": 400.0,
              "&= d + e": 300.0, "&= d": 150.0, "+ e": 150.0}
    new, _ = pdfx.convert_long_rows_to_multiline(text, widths, 500.0)
    # 330 pt with a left side of 10 has no room beside one of 200, and neither has 300 pt with none
    assert [line.strip() for line in new.splitlines()][1:-1] == [
        r"x &= a \\", r"&\quad{}+ b \notag \\", r"wide &= c \\", r"&= d \\", r"&\quad{}+ e \notag"]
    # every row has a number here, with room for it
    assert pdfx.convert_long_rows_to_multiline(text, widths, 560.0)[1] == 1
    assert pdfx.convert_long_rows_to_multiline(text, widths, 560.0 + pdfx._TAG_RESERVE_PT)[1] == 0


def test_a_number_has_room_beside_its_line():
    """Or LaTeX puts it under the line, where the next one is"""
    def split(env, *rows, width=480.0):
        text = f"\\begin{{{env}}}\n" + " \\\\\n".join(rows) + f"\n\\end{{{env}}}"
        widths = {"x": 10.0, "x &= a + b": width, "x &= a": 300.0, "&= a + b": width, "&= a": 300.0, "+ b": 170.0,
                  "x = a + b": width, LINED_UP: width, "y": 10.0, "y &= c": 100.0, "&= d + e": width, "&= d": 300.0, "+ e": 170.0}
        return pdfx.convert_long_rows_to_multiline(text, widths, 500.0)[1]

    # wide enough for the line, but not for the number too
    assert split("align", "x &= a + b") == split("align", "x &= a + b \\label{eq:x}", "&= c \\notag") == 1
    assert split("align", "x &= a + b", width=460.0) == 0
    assert split("align", "x &= a + b \\notag") == split("align*", "x &= a + b") == 0
    assert split("align*", "x &= a + b \\tag{A}") == 1
    # a solution's step
    assert split("gather", "x = a + b") == split("gather", LINED_UP, "z = 1 \\notag") == 1
    assert split("gather", "x = a + b \\notag") == split("gather*", "x = a + b") == 0


def _steps(*lines):
    return "\\begin{gather}\n" + " \\\\\n".join("  " + line for line in lines) + "\n\\end{gather}"


LINED_UP = "\\begin{aligned}\n    y &= c \\\\\n    &= d + e\n  \\end{aligned}"


def test_only_a_step_too_wide_for_the_page_is_broken():
    text = _steps(r"x = a + b \notag", LINED_UP + r" \notag", r"z = f + g \qquad \text{(at }x = 1\text{)}")
    nb = {"cells": [{"cell_type": "code", "outputs": [{"output_type": "display_data", "data": {"text/markdown": text}}]}]}
    requests = pdfx.collect_width_measurement_requests(nb)
    # each step whole, and the rows it'd have if it were broken
    assert {"x = a + b", LINED_UP, "x &= a + b", "&= d + e"} <= set(requests)
    widths = dict.fromkeys(requests, 100.0)
    assert pdfx.convert_long_rows_to_multiline(text, widths, 500.0) == (text, 0)
    widths |= {"x = a + b": 600.0, "x &= a + b": 600.0, "x &= a": 300.0, "+ b": 300.0}
    broken, count = pdfx.convert_long_rows_to_multiline(text, widths, 500.0)
    assert count == 1
    # the marks of the numbers stay where they were, outside
    assert broken == text.replace("x = a + b", "\\begin{aligned}\n  x &= a \\\\\n  &\\quad{}+ b\n  \\end{aligned}")
    widths |= {LINED_UP: 600.0, "&= d + e": 600.0, "&= d": 300.0, "+ e": 300.0}
    broken, count = pdfx.convert_long_rows_to_multiline(text, widths, 500.0)
    assert count == 2 and broken.count("\\begin{aligned}") == broken.count("\\end{aligned}") == 2
    assert [line.strip() for line in broken.splitlines()][5:10] == [
        r"\begin{aligned}", r"y &= c \\", r"&= d \\", r"&\quad{}+ e", r"\end{aligned} \notag \\"]


def test_a_step_with_wide_brackets_in_it_is_still_one_step(tmp_path):
    # what's in the brackets goes on over lines, in an aligned inside the step's own
    text = _steps(r"x = 1 \notag", r"y = f\left( a_{\mathrm{first}} + b_{\mathrm{second}} + c_{\mathrm{third}} + d_{\mathrm{fourth}} \right)")
    nb = {"cells": [{"cell_type": "code", "outputs": [{"output_type": "display_data", "data": {"text/markdown": text}}]}]}
    widths = {request: 5.0*len(request) for request in pdfx.collect_width_measurement_requests(nb)}
    assert pdfx.convert_notebook_long_rows(nb, widths, 300.0)
    assert pdfx.number_by_first_row(nb) == 1
    broken = nb["cells"][0]["outputs"][0]["data"]["text/markdown"]
    assert broken.count(r"\begin{aligned}") == broken.count(r"\end{aligned}") == 2
    # the number goes with the outer one
    assert broken.count("[t]") == 1 and broken.index("[t]") == broken.index(r"\begin{aligned}") + len(r"\begin{aligned}")
    assert len(pdfx._gather_line_spans(broken.removeprefix(r"\begin{gather}").removesuffix(r"\end{gather}"))) == 2
    inner = broken[broken.rindex(r"\begin{aligned}"):broken.index(r"\end{aligned}")]
    # every line counts when a page has to break
    assert pdfx._printed_rows(broken) == 2 + inner.count("\\\\")


def test_a_line_that_cant_be_broken_isnt_measured():
    lines = [r"x = \begin{pmatrix} 1 \\ 2 \end{pmatrix}", r"y = 1 \tag{2}", r"z = 3 \label{eq:z}"]
    assert list(pdfx._gather_lines(_steps(*lines))) == []
    assert [line.strip() for line in (_steps(*lines)[14:][a:b] for a, b in pdfx._gather_line_spans(_steps(*lines)[14:-12]))] == lines


def test_a_solutions_number_is_beside_its_first_row():
    def numbered(text, key="text/markdown", source=str):
        nb = {"cells": [{"cell_type": "markdown", "source": text},
                        {"cell_type": "code", "outputs": [{"output_type": "display_data", "data": {key: source(text)}}]}]}
        count = pdfx.number_by_first_row(nb)
        assert nb["cells"][0]["source"] == text  # what the user wrote is theirs
        return "".join(nb["cells"][1]["outputs"][0]["data"][key]), count

    # only the step that has it
    text = _steps(LINED_UP, r"x = 1 \notag", LINED_UP + r" \notag")
    assert numbered(text) == (text.replace("{aligned}\n", "{aligned}[t]\n", 1), 1)
    assert numbered(text, "text/latex", lambda t: t.splitlines(keepends=True))[1] == 1
    for unchanged in (_steps("x = 1", LINED_UP + r" \notag"), text.replace("{gather}", "{gather*}")):
        assert numbered(unchanged) == (unchanged, 0)


TOP, FIRST, SECOND = r"\theta_{\mathrm{base}}", r"\cosh\left( m \cdot L \right)", r"\sinh\left( m \cdot L \right)"
WIDE = rf"\frac{{{TOP}}}{{{FIRST} + b \cdot {SECOND}}}"
SMALL = pdfx._TEXT_STYLE


def _wide_fraction_widths(first, second, small):
    """The widths of WIDE, 600 pt, and of its denominator's two terms, each
    at a row's own size and as small as in the fraction"""
    return {f"&= {WIDE}": 610.0, WIDE: 600.0, SMALL + TOP: 50.0, SMALL + f"{FIRST} + b \\cdot {SECOND}": 590.0,
            FIRST: first, f"+ b \\cdot {SECOND}": second, "+ b": 30.0, f"\\cdot {SECOND}": second - 30,
            f"{FIRST} + b \\cdot {SECOND}": first + second,
            SMALL + FIRST: first*small, SMALL + f"+ b \\cdot {SECOND}": second*small, SMALL + "+ b": 30.0*small,
            SMALL + f"\\cdot {SECOND}": (second - 30)*small}


def test_a_wide_fraction_goes_on_over_lines():
    # nothing outside the fraction to split at: its end was off the page
    widths = _wide_fraction_widths(200.0, 400.0, 0.9)
    lines = rf"\begin{{aligned}}& {FIRST} \\ &\quad{{}}+ b \cdot {SECOND}\end{{aligned}}"
    row = f"&= {WIDE}"
    assert pdfx.wrap_row_using_widths(row, widths, 500.0) == [rf"&= \frac{{{TOP}}}{{{lines}}}"]
    assert pdfx.wrap_row_using_widths(row, widths, 620.0) == [row]
    # it counts as a change, though it's still one row
    text = f"\\begin{{align}}\n  {row}\n\\end{{align}}"
    new, count = pdfx.convert_long_rows_to_multiline(text, widths, 500.0)
    assert count == 1 and lines in new and new.count(r"\begin{align}") == 1


def test_a_wide_fractions_lines_are_as_small_as_they_have_to_be():
    # at a row's own size, a term too wide for its line is split at its product
    broken, = pdfx.wrap_row_using_widths(f"&= {WIDE}", _wide_fraction_widths(200.0, 480.0, 0.9), 500.0)
    assert rf"& {FIRST} \\ &\quad{{}}+ b \\ &\quad{{}}\cdot {SECOND}\end{{aligned}}" in broken
    # with no room for what's left of it, 490 pt, all of it is smaller instead
    broken, = pdfx.wrap_row_using_widths(f"&= {WIDE}", _wide_fraction_widths(200.0, 520.0, 0.9), 500.0)
    assert rf"& {SMALL}{FIRST} \\ &\quad{{}}{SMALL}+ b \cdot {SECOND}\end{{aligned}}" in broken
    # and with room at neither size, it's as narrow as it goes
    broken, = pdfx.wrap_row_using_widths(f"&= {WIDE}", _wide_fraction_widths(200.0, 520.0, 1.0), 500.0)
    assert SMALL not in broken and broken.count(r"\quad{}") == 2


def test_a_fraction_in_a_wide_fraction_is_broken_last():
    inner = r"\frac{\mathrm{one} + \mathrm{two}}{\mathrm{three} \cdot \mathrm{four} \cdot \mathrm{five}}"
    row = rf"&= \frac{{1}}{{{inner}}}"
    widths = {row: 710.0, row[3:]: 700.0, SMALL + "1": 5.0, SMALL + inner: 690.0, inner: 700.0,
              SMALL + r"\mathrm{one} + \mathrm{two}": 690.0, SMALL + r"\mathrm{three} \cdot \mathrm{four} \cdot \mathrm{five}": 90.0,
              r"\mathrm{one}": 340.0, r"+ \mathrm{two}": 350.0, r"\mathrm{one} + \mathrm{two}": 700.0}
    broken, = pdfx.wrap_row_using_widths(row, widths, 500.0)
    assert r"\frac{\begin{aligned}& \mathrm{one} \\ &\quad{}+ \mathrm{two}\end{aligned}}{\mathrm{three}" in broken
    # and a fraction with nowhere to break is left as it is
    widths.update({r"\mathrm{one}": 690.0, SMALL + r"\mathrm{one}": 690.0})
    row = r"&= \frac{\mathrm{one}}{2}"
    widths.update({row: 700.0, row[3:]: 690.0})
    assert pdfx.wrap_row_using_widths(row, widths, 500.0) == [row]


def test_both_sides_of_a_long_fraction_are_measured():
    unit = r"\frac{\mathrm{W}}{\mathrm{m}}"
    nb = {"cells": [{"cell_type": "markdown", "source": rf"\begin{{align}} q &= {WIDE}\ {unit} \end{{align}}"}]}
    requests = pdfx.collect_width_measurement_requests(nb)
    for size in ("", SMALL):
        assert {size + FIRST, size + f"+ b \\cdot {SECOND}", size + "+ b"} <= set(requests)
    assert WIDE in requests and unit not in requests


LISTED = [rf"\mathrm{{{name}}} = 12.5" for name in ("diameter", "roughness", "velocity", "density", "viscosity")]


def _list_widths(name, items, each):
    """The widths of a call `name` pt wide of the `items`, `each` pt wide"""
    inside = ", ".join(items)
    total = each*len(items)
    return {f"&= f\\left( {inside} \\right)": name + total + 10, rf"\left( {inside} \right)": total + 10, inside: total,
            **{item + ("," if item != items[-1] else ""): each for item in items}}


def test_a_wide_list_goes_on_over_lines_in_its_brackets():
    row = rf"&= f\left( {', '.join(LISTED)} \right)"
    broken, = pdfx.wrap_row_using_widths(row, _list_widths(100.0, LISTED, 120.0), 500.0)
    # 500 pt less the name, the brackets and the margin: three to a line
    first, second = ", ".join(LISTED[:3]) + ",", ", ".join(LISTED[3:])
    assert broken == rf"&= f\left(\begin{{aligned}}& {first} \\ &{second}\end{{aligned}}\right)"
    assert pdfx.wrap_row_using_widths(row, _list_widths(100.0, LISTED, 120.0), 900.0) == [row]


def test_a_long_list_isnt_measured_run_by_run():
    row = r"\left[ " + ", ".join(f"{n}.25" for n in range(300)) + r" \right]"
    nb = {"cells": [{"cell_type": "markdown", "source": rf"\begin{{align}} x &= {row} \end{{align}}"}]}
    assert len(pdfx.collect_width_measurement_requests(nb)) < 320
    pieces = ["a, ", "b, ", "c"]
    assert pdfx._run_width(pieces, {"a,": 10.0, "b,": 20.0, "c": 30.0}) == 60.0 + 2*pdfx._COMMA_SPACE_PT
    assert pdfx._run_width(pieces, {"a,": 10.0, "c": 30.0}) is None
    assert pdfx._run_width(["a", "+ b"], {"a": 10.0, "+ b": 20.0}) is None


def test_a_wide_sum_goes_on_over_lines_in_its_brackets():
    one, two = r"\frac{\mathrm{first}}{\mathrm{one}}", r"\frac{\mathrm{second}}{\mathrm{two}}"
    row = rf"&= \left( {one} + {two} \right)^{{2}}"
    widths = {row: 600.0, rf"\left( {one} + {two} \right)": 580.0, f"{one} + {two}": 560.0, one: 270.0, f"+ {two}": 290.0}
    broken, = pdfx.wrap_row_using_widths(row, widths, 500.0)
    assert broken == rf"&= \left(\begin{{aligned}}& {one} \\ &+ {two}\end{{aligned}}\right)^{{2}}"


def test_brackets_round_one_wide_fraction_are_left_to_the_fraction():
    row = rf"&= \left( {WIDE} \right)^{{2}}"
    widths = {**_wide_fraction_widths(200.0, 400.0, 0.9), row: 640.0, rf"\left( {WIDE} \right)": 620.0}
    broken, = pdfx.wrap_row_using_widths(row, widths, 520.0)
    assert broken.count(r"\begin{aligned}") == 1 and rf"\frac{{{TOP}}}{{\begin{{aligned}}& {FIRST}" in broken


def test_a_formula_in_the_text_can_break_in_its_brackets():
    long = " + ".join(rf"\mathrm{{part_{n}}}" for n in range(8))
    math = rf"F = 2 \cdot \left( {long} \right)^2 \cdot \left( a \right)"
    text = f"From a book: ${math}$, and $\\left( x \\right)$ for \\$5.\n\n$$\\left( {long} \\right)$$\n"
    nb = {"cells": [{"cell_type": "code", "outputs": [{"data": {"text/markdown": text}}]}]}
    asked, = pdfx.collect_width_measurement_requests(nb)
    assert asked == SMALL + math
    assert pdfx.convert_notebook_long_rows(nb, {asked: 400.0}, 500.0) == 0
    assert pdfx.convert_notebook_long_rows(nb, {asked: 600.0}, 500.0) == 1
    assert nb["cells"][0]["outputs"][0]["data"]["text/markdown"] == text.replace(
        rf"2 \cdot \left( {long} \right)^2", rf"2 \cdot \Bigl( {long} \Bigr)^2")


_ARRAY = r"\begin{pmatrix}-0.2601 & 0.82512 & 1.8974 & 2.1\end{pmatrix}"
_UNIT = r"\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}"


@pytest.mark.parametrize("engine", ["xelatex", "pdflatex"])
def test_a_wide_fraction_or_bracket_fits_the_page(tmp_path, engine):
    if shutil.which(engine) is None:
        pytest.skip(f"{engine} isn't installed")
    rows = [
        rf"&= \frac{{ {_ARRAY} }}{{ \cosh\left( {_ARRAY} \right) + \frac{{ 12{_UNIT} }}{{ {_ARRAY} \cdot {_ARRAY}{_UNIT} }} \cdot \sinh\left( {_ARRAY} \right) }}",
        rf"&= \mathrm{{friction\_factor}}\left( " + ", ".join(rf"\mathrm{{{name}}} = {_ARRAY}{_UNIT}" for name in "abcde") + r" \right)",
        rf"&= \left( {_ARRAY}{_UNIT} + {_ARRAY}{_UNIT} - {_ARRAY} \cdot \left[ 1, 2 \right] \right)^{{2}}",
    ]
    nb = {"cells": [{"cell_type": "markdown", "source": rf"\begin{{align}} \theta &= x \\ {row} \end{{align}}"} for row in rows]}
    requests = pdfx.collect_width_measurement_requests(nb)
    room, widths = pdfx.measure_latex_widths(requests, engine, cwd=tmp_path)
    assert set(widths) == set(requests) and all(widths[row] > room for row in rows)
    assert pdfx.convert_notebook_long_rows(nb, widths, room) == 3
    broken = [cell["source"].split(r"x \\", 1)[-1].replace(r"\end{align}", "").replace(r"\notag", "").strip() for cell in nb["cells"]]
    assert all("aligned" in row for row in broken)
    found = pdfx.measure_latex_widths(broken, engine, cwd=tmp_path)[1]
    assert set(found) == set(broken) and max(found.values()) < room - widths[r"\theta"]


def test_wrap_row_using_widths_missing_width_leaves_row_alone():
    assert pdfx.wrap_row_using_widths("x &= a", {}, row_width=100.0) == ["x &= a"]


def test_convert_long_rows_to_multiline_splits_progression_and_wide_rows():
    text = r"\begin{align} x &= a = b \end{align}"
    widths = {"x": 0.0, "x &= a": 10.0, "&= b": 10.0}
    new_text, n_split = pdfx.convert_long_rows_to_multiline(text, widths, row_width=100.0)
    assert n_split >= 1
    assert new_text.count(r"\\") >= 1
    assert r"\begin{align}" in new_text and r"\end{align}" in new_text


# ---------------------------------------------------------------------------
# measure_latex_widths -- tested without a real LaTeX engine by mocking
# subprocess.run and inspecting/feeding it what a real compile would
# ---------------------------------------------------------------------------
def test_measure_latex_widths_strips_ampersand_before_measuring(tmp_path, monkeypatch):
    """A bare "&" left in a $...$ snippet is a hard LaTeX error
    ("Misplaced alignment tab character") that silently truncates the
    measurement under nonstopmode. It must be stripped from the
    \\settowidth argument before compiling."""
    captured = {}

    def fake_run(cmd, cwd=None, **kwargs):
        tex_path = tmp_path / cmd[-1]
        captured["content"] = tex_path.read_text(encoding="utf-8")

        class FakeResult:
            stdout = "KJ-TEXTWIDTH=300.0pt\nKJ-WIDTH-0=50.0pt\n"
            stderr = ""

        return FakeResult()

    monkeypatch.setattr(pdfx.subprocess, "run", fake_run)
    row_width, widths = pdfx.measure_latex_widths(["x &= y"], engine="xelatex", cwd=tmp_path)

    settowidth_lines = [
        l for l in captured["content"].splitlines() if l.startswith(r"\settowidth")
    ]
    assert settowidth_lines and all("&" not in l for l in settowidth_lines)
    # but the returned dict is still keyed by the *original*, unstripped text
    assert row_width == 300.0
    assert widths["x &= y"] == 50.0


def test_measure_latex_widths_keeps_ampersands_inside_aligned(tmp_path, monkeypatch):
    captured = {}

    def fake_run(cmd, cwd=None, **kwargs):
        captured["content"] = (tmp_path / cmd[-1]).read_text(encoding="utf-8")

        class FakeResult:
            stdout = "KJ-TEXTWIDTH=300.0pt\n"
            stderr = ""

        return FakeResult()

    monkeypatch.setattr(pdfx.subprocess, "run", fake_run)
    snippet = pdfx._aligned_snippet(["a &= 1 & b &= 2", "c &= 3"])
    pdfx.measure_latex_widths([snippet, r"x &= \text{R\&D}"], engine="xelatex", cwd=tmp_path)
    settowidth = [l for l in captured["content"].splitlines() if l.startswith(r"\settowidth")]
    assert "a &= 1 & b &= 2 \\\\ c &= 3" in settowidth[0]
    assert r"x = \text{R\&D}" in settowidth[1]


def test_a_long_array_is_measured_as_printed(tmp_path, monkeypatch):
    written = []
    monkeypatch.setattr(pdfx.subprocess, "run", lambda *args, **kwargs: written.append(
        next(tmp_path.glob("*.tex")).read_text(encoding="utf-8")) or subprocess.CompletedProcess(args, 0, "", ""))
    pdfx.measure_latex_widths([r"\begin{pmatrix}" + " & ".join(map(str, range(200))) + r"\end{pmatrix}"], "xelatex", cwd=tmp_path)
    assert r"$\displaystyle \begin{pmatrix}0 & 1 & 2 & 3 & \cdots & 196 & 197 & 198 & 199\end{pmatrix}$" in written[0]


def test_measure_latex_widths_missing_snippet_omitted_from_result(tmp_path, monkeypatch):
    def fake_run(cmd, cwd=None, **kwargs):
        class FakeResult:
            stdout = "KJ-TEXTWIDTH=300.0pt\n"  # no KJ-WIDTH-0 line at all
            stderr = ""

        return FakeResult()

    monkeypatch.setattr(pdfx.subprocess, "run", fake_run)
    row_width, widths = pdfx.measure_latex_widths(["a"], engine="xelatex", cwd=tmp_path)
    assert row_width == 300.0
    assert widths == {}


def test_measure_latex_widths_total_failure_returns_none_row_width(tmp_path, monkeypatch):
    def fake_run(cmd, cwd=None, **kwargs):
        class FakeResult:
            stdout = ""
            stderr = "! Fatal error occurred"

        return FakeResult()

    monkeypatch.setattr(pdfx.subprocess, "run", fake_run)
    row_width, widths = pdfx.measure_latex_widths(["a"], engine="xelatex", cwd=tmp_path)
    assert row_width is None
    assert widths == {}


# ---------------------------------------------------------------------------
# ensure_blank_lines_before_lists
# ---------------------------------------------------------------------------
def test_ensure_blank_lines_before_lists_inserts_before_interrupting_list():
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": "Some intro text.\n- item one\n- item two\n"}
        ]
    }
    n_fixed = pdfx.ensure_blank_lines_before_lists(nb)
    assert n_fixed == 1
    new_source = nb["cells"][0]["source"]
    assert "Some intro text.\n\n- item one\n- item two\n" == new_source


def test_ensure_blank_lines_before_lists_noop_when_already_blank():
    source = "Some intro text.\n\n- item one\n"
    nb = {"cells": [{"cell_type": "markdown", "source": source}]}
    assert pdfx.ensure_blank_lines_before_lists(nb) == 0
    assert nb["cells"][0]["source"] == source


def test_ensure_blank_lines_before_lists_ignores_code_cells():
    nb = {"cells": [{"cell_type": "code", "source": "text\n- not a list, just code\n"}]}
    assert pdfx.ensure_blank_lines_before_lists(nb) == 0


# ---------------------------------------------------------------------------
# fix_double_subscripts
# ---------------------------------------------------------------------------
def test_fix_double_subscripts_rewrites_undefined_name_in_align_output():
    # Shape of a real failing export: an undefined variable echoed raw as
    # the right-hand side of a calculation display.
    src = (
        r"\begin{align}{ \eta_{II,DL} }&={ eta_II_DL }\\"
        r"{ { \frac{ \dot{m}_{R} }{ \dot{m}_{P} } } }&={ mdot_R_over_mdot_P }\end{align}"
    )
    nb = {"cells": [{"cell_type": "code", "outputs": [{"data": {"text/markdown": src}}]}]}
    assert pdfx.fix_double_subscripts(nb) == 2
    out = nb["cells"][0]["outputs"][0]["data"]["text/markdown"]
    assert r"\mathtt{eta\_II\_DL}" in out
    assert r"\mathtt{mdot\_R\_over\_mdot\_P}" in out
    # valid LaTeX around it is untouched
    assert r"\eta_{II,DL}" in out and r"\dot{m}_{R}" in out


def test_fix_double_subscripts_only_touches_math_and_leaves_valid_names():
    source = ["Plain text eta_II_DL stays.\n", "$T_1 + x_a_b$ and $$h_f$$\n"]
    nb = {"cells": [{"cell_type": "markdown", "source": source}]}
    assert pdfx.fix_double_subscripts(nb) == 1
    assert nb["cells"][0]["source"] == [
        "Plain text eta_II_DL stays.\n",
        "$T_1 + \\mathtt{x\\_a\\_b}$ and $$h_f$$\n",
    ]


def test_fix_double_subscripts_ignores_code_cell_source():
    nb = {"cells": [{"cell_type": "code", "source": "$eta_II_DL$", "outputs": []}]}
    assert pdfx.fix_double_subscripts(nb) == 0
    assert nb["cells"][0]["source"] == "$eta_II_DL$"


# ---------------------------------------------------------------------------
# patch_cancel_package / patch_table_captions / patch_margins /
# remove_title_block
# ---------------------------------------------------------------------------
def _write_tex(tmp_path, content):
    p = tmp_path / "doc.tex"
    p.write_text(content, encoding="utf-8")
    return p


def test_patch_cancel_package_adds_both_packages(tmp_path):
    tex = _write_tex(tmp_path, r"\usepackage{amsmath} % Equations" + "\n\\begin{document}\n")
    pdfx.patch_cancel_package(tex)
    content = tex.read_text(encoding="utf-8")
    assert r"\usepackage{cancel}" in content
    assert r"\usepackage{capt-of}" in content
    # Ubuntu's usual LaTeX packages leave it out, and every PDF failed
    assert r"\IfFileExists{mhchem.sty}{\usepackage[version=4]{mhchem}}{}" in content
    assert r"\IfFileExists{wrapfig.sty}{\usepackage{wrapfig}}{}" in content
    assert r"\setcounter{MaxMatrixCols}{20}" in content
    assert r"\@ifundefined{c@none}{\newcounter{none}}{}" in content


def test_micro_signs_replace_the_greek_letter_but_not_in_image_names():
    assert pdfx._micro_signs("1.5\\ \\mathrm{\u03bcm}") == "1.5\\ \\mathrm{\u00b5m}"
    image = "\\includegraphics[width=3in]{5 \u03bcm.png}"
    assert pdfx._micro_signs(image) == image


@pytest.mark.parametrize("engine", ["xelatex", "lualatex"])
def test_greek_letters_in_units_are_in_the_pdfs_fonts(tmp_path, engine):
    if shutil.which(engine) is None:
        pytest.skip(f"{engine} isn't installed")
    from kilojoule.units import Quantity

    units = ["delta_degC", "delta_degF", "W/m^2/delta_degC", "um", "uW", "ohm"]
    math = [f"${Quantity(1.5, u):~L}$" for u in units]
    math += [r"$\Delta{}T_\Delta$", r"$x_{\Delta,\mathrm{\Delta p}}$", r"$\mu\Omega\ \mathrm{\mu m}$", "$\u03bc$", "\u03bcm"]
    tex = _write_tex(tmp_path, "\n".join([
        r"\documentclass{article}",
        r"\usepackage{amsmath} % Equations",
        r"\usepackage{fontspec}\usepackage{unicode-math}",
        r"\begin{document}",
        "\n\n".join(math),
        r"\end{document}",
    ]))
    pdfx.patch_cancel_package(tex)
    run = subprocess.run([engine, "-interaction=nonstopmode", tex.name], cwd=tmp_path, capture_output=True)
    log = (tmp_path / "doc.log").read_text(encoding="utf-8", errors="replace")
    assert run.returncode == 0, log[-2000:]
    assert "Missing character" not in log


@pytest.mark.parametrize("fonts_first", [True, False])
@pytest.mark.parametrize("engine", ["xelatex", "lualatex"])
def test_a_bold_symbol_prints_in_bold(tmp_path, engine, fonts_first):
    # the math font has no bold version: \boldsymbol{V} printed a plain V, with nothing in the log
    if shutil.which(engine) is None:
        pytest.skip(f"{engine} isn't installed")
    fonts = [r"\usepackage{fontspec}\usepackage{unicode-math}"]
    tex = _write_tex(tmp_path, "\n".join([
        r"\documentclass{article}", r"\pagestyle{empty}",
        *(fonts if fonts_first else []),
        r"\usepackage{amsmath} % Equations",
        *([] if fonts_first else fonts),
        r"\begin{document}",
        r"\newcommand{\widths}[1]{\setbox0\hbox{$#1$}\setbox1\hbox{$\boldsymbol{#1}$}\typeout{KJ \the\wd0 \the\wd1}}",
        r"\widths{V}\widths{\sigma}\widths{12.3}\widths{\dot{F}}\widths{\mathrm{kg}}",
        r"$V_x \boldsymbol{V}_{P} \boldsymbol{\sigma} \boldsymbol{T_{s}}_{P}$",
        r"\end{document}",
    ]))
    pdfx.patch_cancel_package(tex)
    run = subprocess.run([engine, "-interaction=nonstopmode", tex.name], cwd=tmp_path, capture_output=True)
    log = (tmp_path / "doc.log").read_text(encoding="utf-8", errors="replace")
    assert run.returncode == 0, log[-2000:]
    assert "Missing character" not in log
    widths = re.findall(r"KJ ([\d.]+)pt([\d.]+)pt", log)
    assert len(widths) == 5 and all(float(bold) > float(plain) for plain, bold in widths), widths


def test_shorten_long_matrices_keeps_the_ends_of_a_long_row_or_column(tmp_path):
    row = " & ".join(str(n) for n in range(201))
    column = r" \\ ".join(str(n) for n in range(12))
    tex = _write_tex(tmp_path, "\n".join([
        r"x &= \begin{pmatrix}" + row + r"\end{pmatrix}",
        r"y &= \begin{pmatrix}" + column + r"\end{pmatrix}",
        r"z &= \begin{pmatrix}1 & 2 & 3\end{pmatrix}",
        r"M &= \begin{pmatrix}1 & 2 \\ 3 & 4\end{pmatrix}",
    ]))
    assert pdfx.shorten_long_matrices(tex) == 2
    content = tex.read_text(encoding="utf-8")
    assert r"\begin{pmatrix}0 & 1 & 2 & 3 & \cdots & 197 & 198 & 199 & 200\end{pmatrix}" in content
    assert r"\begin{pmatrix}0 \\ 1 \\ 2 \\ 3 \\ \vdots \\ 8 \\ 9 \\ 10 \\ 11\end{pmatrix}" in content
    assert r"\begin{pmatrix}1 & 2 & 3\end{pmatrix}" in content
    assert r"\begin{pmatrix}1 & 2 \\ 3 & 4\end{pmatrix}" in content


def test_a_long_derivation_can_go_on_over_a_page(tmp_path):
    short, long = ("\\begin{align}\n" + " \\\\\n".join(f"x_{{{i}}} &= {i}" for i in range(n)) + "\n\\end{align}"
                   for n in (15, 16))
    tex = _write_tex(tmp_path, short + "\n\n" + long + "\n")
    assert pdfx.allow_page_breaks(tex) == 1
    assert tex.read_text(encoding="utf-8") == short + "\n\n{\\allowdisplaybreaks[1]%\n" + long + "}\n"
    # a solution's steps, the rows of each counted
    step = "\\begin{aligned}[t]\n    y &= c \\\\\n    &= d\n  \\end{aligned}"
    short, long = (_steps(*[r"x = a \notag"]*n, step) for n in (13, 14))
    tex.write_text(short + "\n\n" + long + "\n", encoding="utf-8")
    assert pdfx.allow_page_breaks(tex) == 1
    assert tex.read_text(encoding="utf-8") == short + "\n\n{\\allowdisplaybreaks[1]%\n" + long + "}\n"


def test_patch_cancel_package_warns_when_anchor_missing(tmp_path):
    tex = _write_tex(tmp_path, "no anchor here\n")
    with pytest.warns(UserWarning):
        pdfx.patch_cancel_package(tex)
    assert tex.read_text(encoding="utf-8") == "no anchor here\n"


def test_patch_table_captions_scopes_table_and_figure(tmp_path):
    tex = _write_tex(
        tmp_path, r"\captionsetup{format=nocaption,aboveskip=0pt,belowskip=0pt}" + "\n"
    )
    pdfx.patch_table_captions(tex)
    content = tex.read_text(encoding="utf-8")
    assert r"\captionsetup[table]{format=plain" in content
    assert r"\captionsetup[figure]{format=plain" in content


def test_patch_margins_replaces_geometry_call(tmp_path):
    tex = _write_tex(tmp_path, r"\geometry{verbose,tmargin=1in,bmargin=1in,lmargin=1in,rmargin=1in}")
    pdfx.patch_margins(tex, margin="0.5in")
    content = tex.read_text(encoding="utf-8")
    assert "0.5in" in content
    assert content.count("0.5in") == 4  # all four margins


def test_remove_title_block_strips_maketitle(tmp_path):
    tex = _write_tex(tmp_path, "before\n\\maketitle\nafter\n")
    pdfx.remove_title_block(tex)
    content = tex.read_text(encoding="utf-8")
    assert r"\maketitle" not in content
    assert "before" in content and "after" in content


@pytest.mark.parametrize(
    "text, latex",
    [
        ("ME 321 Final Exam", "ME 321 Final Exam"),
        ("Q&A 100% {x}_1", r"Q\&A 100\% \{x\}\_1"),
        ("{page}", r"\thepage{}"),
        # {} after \thepage keeps the space before "of"
        ("Page {page} of {pages}", r"Page \thepage{} of \pageref*{LastPage}"),
    ],
)
def test_header_footer_text_to_latex(text, latex):
    assert pdfx.header_footer_text_to_latex(text) == latex


def test_patch_header_footer_fills_slots_before_begin_document(tmp_path):
    tex = _write_tex(tmp_path, "\\usepackage{hyperref}\n\\begin{document}\nbody\n\\end{document}\n")
    pdfx.patch_header_footer(
        tex, header=("Jane Doe", "", "Final Exam"), footer=("", "{page}", "")
    )
    content = tex.read_text(encoding="utf-8")
    preamble, body = content.split(r"\begin{document}")
    assert r"\usepackage{fancyhdr}" in preamble
    assert r"\pagestyle{fancy}" in preamble
    assert r"\fancyhf{}" in preamble
    assert r"\fancyhead[L]{Jane Doe}" in preamble
    assert r"\fancyhead[R]{Final Exam}" in preamble
    assert r"\fancyfoot[C]{\thepage{}}" in preamble
    assert r"\fancyhead[C]" not in preamble  # empty slots are left out
    assert r"\renewcommand{\headrulewidth}{0pt}" in preamble
    assert r"\usepackage{lastpage}" not in preamble
    assert "body" in body and r"\fancyhead" not in body


def test_patch_header_footer_loads_lastpage_for_page_count(tmp_path):
    tex = _write_tex(tmp_path, "\\begin{document}\n")
    pdfx.patch_header_footer(tex, footer=("", "", "Page {page} of {pages}"))
    content = tex.read_text(encoding="utf-8")
    assert r"\usepackage{lastpage}" in content
    assert r"\pageref*{LastPage}" in content


def test_patch_header_footer_warns_when_anchor_missing(tmp_path):
    tex = _write_tex(tmp_path, "no document\n")
    with pytest.warns(UserWarning):
        pdfx.patch_header_footer(tex, header=("a", "", ""))
    assert tex.read_text(encoding="utf-8") == "no document\n"


def test_remove_title_block_warns_when_absent(tmp_path):
    tex = _write_tex(tmp_path, "nothing to remove\n")
    with pytest.warns(UserWarning):
        pdfx.remove_title_block(tex)


# ---------------------------------------------------------------------------
# convert_lettered_lists
# ---------------------------------------------------------------------------
def test_convert_lettered_lists_plain_redundant_labels(tmp_path):
    tex = _write_tex(
        tmp_path,
        r"\begin{itemize}"
        r"\item (a) First"
        r"\item (b) Second"
        r"\item (c) Third"
        r"\end{itemize}",
    )
    n = pdfx.convert_lettered_lists(tex)
    content = tex.read_text(encoding="utf-8")
    assert n == 1
    assert r"\begin{enumerate}[label=(\alph*)]" in content
    assert "(a)" not in content  # redundant literal label stripped
    assert "First" in content and "Second" in content and "Third" in content


def test_convert_lettered_lists_nested_pandoc_fancy_list_pattern(tmp_path):
    body = (
        r"\begin{itemize}"
        r"\tightlist"
        r"\item \begin{enumerate}"
        r"\def\labelenumi{(\alph{enumi})}"
        r"\tightlist"
        r"\item First"
        r"\end{enumerate}"
        r"\item \begin{enumerate}"
        r"\def\labelenumi{(\alph{enumi})}"
        r"\setcounter{enumi}{1}"
        r"\tightlist"
        r"\item Second"
        r"\end{enumerate}"
        r"\end{itemize}"
    )
    tex = _write_tex(tmp_path, body)
    n = pdfx.convert_lettered_lists(tex)
    content = tex.read_text(encoding="utf-8")
    assert n == 1
    assert r"\begin{enumerate}[label=(\alph*)]" in content
    assert "First" in content and "Second" in content


def test_convert_lettered_lists_leaves_non_sequential_alone():
    labels = ["a", "c"]  # skips "b" -- not a valid sequence
    assert pdfx._label_sequence_kind(labels) is None


def test_convert_lettered_lists_leaves_plain_bullets_alone(tmp_path):
    tex = _write_tex(
        tmp_path, r"\begin{itemize}\item First\item Second\end{itemize}"
    )
    original = tex.read_text(encoding="utf-8")
    n = pdfx.convert_lettered_lists(tex)
    assert n == 0
    assert tex.read_text(encoding="utf-8") == original


# ---------------------------------------------------------------------------
# fix_notebook_tables orchestration (split_long_rows=False -- no LaTeX
# engine needed)
# ---------------------------------------------------------------------------
def test_fix_notebook_tables_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "outputs": [
                    {"data": {"text/html": _TABLE_HTML_WITH_CAPTION}},
                ],
            },
            {
                "cell_type": "markdown",
                "source": "Intro\n- a\n- b\n",
            },
        ]
    }
    in_path = tmp_path / "nb.ipynb"
    out_path = tmp_path / "nb.fixed.ipynb"
    in_path.write_text(json.dumps(nb), encoding="utf-8")

    result = pdfx.fix_notebook_tables(in_path, out_path, split_long_rows=False)
    n_fixed, n_sanitized, n_attachments, n_figures, attachment_paths, n_rows_split, n_lists_fixed = result

    assert n_fixed == 1
    assert n_lists_fixed == 1
    assert n_rows_split == 0

    with open(out_path, encoding="utf-8") as f:
        fixed_nb = json.load(f)
    md = fixed_nb["cells"][0]["outputs"][0]["data"]["text/markdown"]
    assert r"\captionof{table}" in (md if isinstance(md, str) else "".join(md))
