"""kilojoule.assignments: the worksheet of a solution notebook: the statement, a work page per part with its answer
lines, and the page map"""

import json
import re
import shutil

import pytest

from kilojoule.assignments import export_worksheet
from kilojoule.assignments._worksheet import (
    PROBLEM_TEXT,
    _no_longtables,
    page_info,
    _target_latex,
    _units_latex,
    worksheet_content,
    worksheet_latex,
)
from kilojoule._markers import marker_problem, parse_marker

needs_pandoc = pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc")


def md(source, **extra):
    return {"cell_type": "markdown", "metadata": {}, "source": source, **extra}


def code(source, outputs=(), find=()):
    cell = {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": list(outputs), "source": source}
    if find:
        cell["outputs"].append({"output_type": "display_data", "data": {"text/markdown": "..."},
                                "metadata": {"kilojoule": {"find": [
                                    {"target": t, "units": u, "line": 2} for t, u in find]}}})
    return cell


def notebook(*cells):
    return {"cells": list(cells), "metadata": {"kernelspec": {"name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}


TABLE = ('<table><caption>State Properties</caption><thead><tr><th></th><th>T [°C]</th></tr></thead>'
         '<tbody><tr><td>1</td><td>400</td></tr></tbody></table>')


def turbine():
    return notebook(
        md("# Steam turbine\nA power plant."),
        md("## Given\nSteam enters at $T_1 = 400\\ \\mathrm{^\\circ C}$."),
        code("#[student locked]\nkj.states.display()",
             outputs=[{"output_type": "display_data", "data": {"text/html": TABLE}, "metadata": {}}]),
        md("## Find\n(a) the power\n\n(b) the efficiency"),
        md("## Solution"),
        md("### (a) Power output [10 points]"),
        code("%%kilojoule\nWdot_T = mdot*(h[1] - h[2])  #[10 find]", find=[("Wdot_T", "kW")]),
        md("### (b) Efficiency <!--[15 pages=2]-->\nUse the isentropic state."),
        code("%%kilojoule\neta = 0.8  #[find]\nT[2] = 300  #[find]", find=[("eta", ""), ("T[2]", "degC")]),
    )


# ---------------------------------------------------------------- markers


def test_pages_is_a_marker_option():
    assert parse_marker("[15 pages=2]").pages == 2
    assert parse_marker("[pages=3]").pages == 3
    assert "whole number of pages" in marker_problem("[pages=0]")
    assert "repeats" in marker_problem("[pages=2 pages=3]")


def test_targets_and_units_as_latex():
    assert _target_latex("Wdot_T") == r"\dot{W}_{T}"
    assert _target_latex("T[2]") == "T_{2}"
    assert _target_latex("states[3, 'h']") == "h_{3}"
    assert _units_latex("kJ/kg/K") == r"\mathrm{kJ/kg/K}"
    assert _units_latex("m**3/kg") == r"\mathrm{m^{3}/kg}"
    assert _units_latex("degC") == r"\mathrm{{}^{\circ}C}"
    assert _units_latex("um") == _units_latex("μm") == r"\mathrm{\mu m}"
    assert _units_latex("W/m^2/K") == r"\mathrm{W/m^2/K}"
    assert _units_latex("W/delta_degC/m**2") == r"\mathrm{W/{}^{\circ}C/m^{2}}"
    assert _units_latex("") == "" and _units_latex(None) == ""
    # a percent sign is escaped, or it would comment out the rest of the line
    assert _units_latex("%") == r"\mathrm{\%}"


def test_longtables_become_tabulars_that_work_in_a_box():
    latex = "\\begin{longtable}[]{@{}ll@{}}\n\\toprule\\noalign{}\na & b \\\\\n\\endhead\n\\end{longtable}"
    assert _no_longtables(latex) == "\\begin{center}\\begin{tabular}{@{}ll@{}}\n\\toprule\\noalign{}\na & b \\\\\n\\end{tabular}\\end{center}"


# ---------------------------------------------------------------- content


@needs_pandoc
def test_the_statement_and_the_parts(tmp_path):
    title, given, find, parts, warnings, files = worksheet_content(turbine(), tmp_path, "T-Worksheet")
    assert title == "Steam turbine"
    assert "A power plant." in given and "Steam enters at" in given and "## Given" not in given
    # the kept code cell's table, without its code
    assert "\\begin{tabular}" in given and "kj.states" not in given
    assert "the power" in find and "the efficiency" in find
    assert [(p.label, p.points, p.pages) for p in parts] == [("a", "10 points", 1), ("b", "15 points", 2)]
    assert "Efficiency" in parts[1].question and "isentropic state" in parts[1].question
    assert "pages=2" not in parts[1].question
    assert parts[0].answers == [(r"\dot{W}_{T}", r"\mathrm{kW}")]
    assert parts[1].answers == [(r"\eta", ""), ("T_{2}", r"\mathrm{{}^{\circ}C}")]
    assert warnings == []


@needs_pandoc
def test_an_empty_table_is_left_out_and_given_values_are_unnumbered(tmp_path):
    empty = ('<table><caption>State Properties</caption><thead><tr><th></th></tr></thead>'
             '<tbody></tbody></table>')
    nb = notebook(md("# T"), md("## Given\nA pipe."), code("#[student]\nkj.Summary()", outputs=[
        {"output_type": "display_data", "metadata": {},
         "data": {"text/latex": "\\begin{align}{ D }&={ 25 }\\end{align}", "text/plain": ""}},
        {"output_type": "display_data", "data": {"text/html": empty}, "metadata": {}}]))
    _, given, _, _, _, _ = worksheet_content(nb, tmp_path, "T-Worksheet")
    assert "State Properties" not in given and "\\begin{align*}" in given


def noted():
    """A notebook whose Given has a cell with a footnote on a line and one in text"""
    from kilojoule.display import Calculations

    source = 'D = 25  #[note="Inside diameter."]\n"A steel pipe.[^k]"\n"[^k]: Its conductivity is constant."\n'
    output = Calculations(namespace={}, input_string=source).cell_output
    return notebook(
        md("# Pipe"), md("## Given\nA pipe."),
        code("#[student]\n%%kilojoule\n" + source,
             outputs=[{"output_type": "display_data", "metadata": {}, "data": {"text/markdown": output}}]),
        md("## Find\n(a) the area"), md("## Solution"), md("### (a) Area [5 points]"),
        code("%%kilojoule\nA = 3*D**2/4  #[5 find]", find=[("A", "")]))


@needs_pandoc
def test_the_givens_footnotes_are_latex_footnotes(tmp_path):
    _, given, _, _, _, _ = worksheet_content(noted(), tmp_path, "T-Worksheet")
    assert "\\footnotemark{}" in given and "\\footnotetext{" in given and "Inside diameter." in given
    assert "\\footnote{Its conductivity is constant.}" in " ".join(given.split())
    assert "kilojoule-note" not in given and "<small" not in given


@needs_pandoc
def test_each_cells_notes_are_its_own_and_one_can_be_in_a_cell_thats_left_out(tmp_path):
    from kilojoule.display import Calculations

    def noted(text):
        source = f'"{text}.[^a] And.[^1]"\n"[^a]: Of {text}."\n'
        output = Calculations(namespace={}, input_string=source).cell_output
        return code("#[student]\n%%kilojoule\n" + source,
                    outputs=[{"output_type": "display_data", "metadata": {}, "data": {"text/markdown": output}}])

    nb = notebook(md("# Pipe"), md("## Given\nA pipe.[^1] Hot.[^t]\n\n[^1]: Steel."), noted("One"), noted("Two"),
                  md("## Find\nThe area.[^t]"), md("## Solution"), md("[^t]: At the inlet.\n\n[^1]: Last."))
    before = json.dumps(nb)
    _, given, find, *_ = worksheet_content(nb, tmp_path, "T-Worksheet")
    notes = lambda latex: re.findall(r"(\w+)\.\\footnote\{([^}]*)\}", latex)  # noqa: E731
    assert notes(given) == [("pipe", "Steel."), ("Hot", "At the inlet."), ("One", "Of One."), ("And", "Last."),
                            ("Two", "Of Two."), ("And", "Last.")]
    assert notes(find) == [("area", "At the inlet.")] and json.dumps(nb) == before


@needs_pandoc
def test_a_markdown_tables_rules_are_above_and_below_its_rows():
    from kilojoule.assignments._worksheet import _pandoc_latex

    table = "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    latex = _pandoc_latex(f"{table}\n\nText.\n\n{table}")
    lines = [line.replace("\\noalign{}", "") for line in latex.splitlines() if "rule" in line or "&" in line]
    assert lines == ["\\toprule", "a & b \\\\", "\\midrule", "1 & 2 \\\\", "3 & 4 \\\\", "\\bottomrule"] * 2
    assert "\\end" + "head" not in latex and "longtable" not in latex


def test_a_footnote_in_the_find_alone_has_the_notebooks_marks():
    from kilojoule.assignments._worksheet import problem_latex

    lines = lambda given, find: "\n".join(problem_latex("Pipe", given, find, []))  # noqa: E731
    assert "\\thefootnote" not in lines("A pipe.", "The area.")
    for find in ("The area.\\footnote{Outside.}", "a\\pandocfootnotemark{1}"):
        assert "\\renewcommand*{\\thefootnote}" in lines("A pipe.", find) and "{\\pandocfootnotetext}" in lines("A pipe.", find)


@needs_pandoc
def test_a_given_cell_that_wasnt_run_is_reported(tmp_path):
    unrun = {**code("#[student]\nplt.plot([1, 2])"), "execution_count": None}
    nb = notebook(md("# T"), md("## Given\nA pipe."), unrun, md("## Solution"), code("#[student]\nx = 1"))
    warnings = worksheet_content(nb, tmp_path, "T-Worksheet")[4]
    assert len(warnings) == 1 and warnings[0].startswith("cell 3, in the Given section, hasn't been run")


@needs_pandoc
def test_the_title_cells_byline_isnt_part_of_the_statement(tmp_path):
    nb = turbine()
    nb["cells"][0] = md("# Steam turbine\n\n*Jane Doe<br>\nME 321<br>*\n\nA power plant.")
    _, given, _, _, _, _ = worksheet_content(nb, tmp_path, "T-Worksheet")
    assert "A power plant." in given and "Jane Doe" not in given
    # italics within a paragraph are the statement's
    nb["cells"][0] = md("# Steam turbine\nA *large* power plant.")
    _, given, _, _, _, _ = worksheet_content(nb, tmp_path, "T-Worksheet")
    assert "large" in given


@needs_pandoc
def test_without_a_find_section_the_parts_are_the_find_list(tmp_path):
    nb = turbine()
    del nb["cells"][3]
    _, _, find, _, _, _ = worksheet_content(nb, tmp_path, "T-Worksheet")
    assert "\\item[(a)] Power output" in find and "\\item[(b)]" in find


@needs_pandoc
def test_a_raw_latex_cell_in_the_given_replaces_it(tmp_path):
    nb = turbine()
    nb["cells"].insert(2, {"cell_type": "raw", "metadata": {"format": "text/latex"},
                           "source": "\\begin{wrapfigure}{r}{2in}x\\end{wrapfigure} Laid out by hand."})
    _, given, _, _, _, _ = worksheet_content(nb, tmp_path, "T-Worksheet")
    assert given.startswith("\\begin{wrapfigure}") and "Steam enters" not in given


def test_statement_layout_cells_are_the_raw_latex_cells_of_the_given():
    from kilojoule.assignments._worksheet import statement_layout_cells

    nb = turbine()
    raw = {"cell_type": "raw", "metadata": {"format": "text/latex"}, "source": "By hand."}
    nb["cells"].insert(2, raw)
    nb["cells"].append(dict(raw))  # after the Given: not the statement
    assert statement_layout_cells(nb["cells"]) == [2]
    assert statement_layout_cells(turbine()["cells"]) == []


@needs_pandoc
def test_a_question_without_parts_gets_one_work_page_with_its_answers(tmp_path):
    nb = notebook(md("# HW"), md("## Question 1\nA tank."), code("V = 2  #[find]", find=[("V", "m**3")]))
    _, _, _, parts, _, _ = worksheet_content(nb, tmp_path, "HW-Worksheet")
    assert [(p.label, p.answers) for p in parts] == [(None, [("V", r"\mathrm{m^{3}}")])]


def homework():
    return notebook(
        md("# Homework 1\nME 325"),
        md("## Question 1\nA pan.\nCalculate:\n* the flux\n* the temperature"),
        code("%%kilojoule\n#[student]\nT_s = ...  # [degC]"),
        code("%%kilojoule\nT_s = 300  #[find]", find=[("T_s", "degC")]),
        md("## Question 3\nA room."),
        code("q = 2  #[find]", find=[("q", "W/m**2")]),
        md("<!--[student]-->\n### Summary of Results"),
    )


def test_answer_groups_hold_answers_a_kept_placeholder_assigns_too():
    from kilojoule.assignments._student import answer_groups

    # T_s's placeholder is kept, its solution removed: one answer line, not two
    assert answer_groups(homework()["cells"]) == [(2, None, [("T_s", "degC")]), (3, None, [("q", "W/m**2")])]


@needs_pandoc
def test_homework_states_its_problem_from_its_question_cells(tmp_path):
    title, given, find, parts, warnings, _ = worksheet_content(homework(), tmp_path, "HW-Worksheet")
    assert given.startswith(PROBLEM_TEXT)
    assert "\\textbf{Question 1}" in given and "A pan." in given and "A room." in given
    # a list right after a paragraph, as Jupyter shows it
    assert "\\begin{itemize}" in given and "\\item\n  the flux" in given
    # a heading alone states nothing
    assert "Summary of Results" not in given
    assert find == "" and warnings == []
    # pages are labeled by the questions' own numbers
    assert list(page_info(parts)) == ["Statement", "Q1 Work", "Q3 Work"]
    assert [p.answers for p in parts] == [[("T_{s}", r"\mathrm{{}^{\circ}C}")], [("q", r"\mathrm{W/m^{2}}")]]
    tex = worksheet_latex(title, given, find, parts)
    assert "\\kjgivenname{Problem}" in tex and "\nA room.\n}{}\n" in tex
    tex = worksheet_latex(*worksheet_content(turbine(), tmp_path, "T-Worksheet")[:4])
    assert "\\kjgivenname{Given}" in tex


@needs_pandoc
def test_embedded_and_attached_images_are_written_beside_it(tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    nb = notebook(md("# T"), md("## Given\n![pump](attachment:pump.png)\n\n<img src=\"figures/a.png\">",
                                 attachments={"pump.png": {"image/png": png}}))
    _, given, _, _, _, files = worksheet_content(nb, tmp_path, "T-Worksheet")
    assert len(files) == 1 and files[0].parent.name == "T-Worksheet-files" and files[0].exists()
    assert "T-Worksheet-files/" in given and "figures/a.png" in given


@needs_pandoc
def test_in_the_layout_the_figures_folder_has_a_short_name(tmp_path):
    # Instructor/Rubric/ holds one worksheet: Worksheet-files/, not <title>-Worksheet-files/,
    # so a long title doesn't push the figures' paths past Windows' 260 characters
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    folder = tmp_path / "Pump"
    (folder / "Instructor" / "Rubric" / "A Long Pump Title-Worksheet-files").mkdir(parents=True)  # one written outside the layout
    path = folder / "A Long Pump Title.ipynb"
    path.write_text(json.dumps(notebook(md("# T"), md("## Given\n![pump](attachment:pump.png)",
                                                       attachments={"pump.png": {"image/png": png}}))),
                    encoding="utf-8")
    export_worksheet(path, pdf=False)
    rubric = folder / "Instructor" / "Rubric"
    assert [p.name for p in (rubric / "Worksheet-files").iterdir()][0].endswith(".png")
    assert not (rubric / "A Long Pump Title-Worksheet-files").exists()
    assert "Worksheet-files/" in (rubric / "A Long Pump Title-Worksheet.tex").read_text(encoding="utf-8")


# ------------------------------------------------------------------ LaTeX


@needs_pandoc
def test_the_latex_calls_the_layouts_commands(tmp_path):
    title, given, find, parts, _, _ = worksheet_content(turbine(), tmp_path, "T-Worksheet")
    tex = worksheet_latex(title, given, find, parts)
    assert "\\usepackage{kjworksheet}" in tex and "engrpaper" not in tex
    assert "\\kjstatement{Steam turbine}" in tex
    assert "{1}{1}{(a)}" in tex and "{1}{2}{(b) 1/2}" in tex and "{2}{2}{(b) 2/2}" in tex
    assert "\\kjanswer{\\dot{W}_{T}}{\\mathrm{kW}}" in tex
    styled = worksheet_latex(title, given, find, parts, style="engrpaper", preamble="\\courseinfo[id=X]")
    assert styled.index("\\usepackage{engrpaper}") < styled.index("\\usepackage{kjworksheet}") < styled.index(
        "\\courseinfo[id=X]")


@needs_pandoc
def test_export_writes_the_tex_and_the_page_map(tmp_path):
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(turbine()))
    result = export_worksheet(path, pdf=False)
    assert result.tex == tmp_path / "T-Worksheet.tex" and result.pdf is None
    saved = json.loads((tmp_path / "T-Worksheet.json").read_text())
    assert saved["generated_by"] == "kilojoule.export_worksheet" and saved["notebook"] == "T.ipynb"
    assert [(p["page"], p["label"], p["part"], p["of"]) for p in saved["pages"]] == [
        (1, "Statement", None, [1, 1]), (2, "(a)", "a", [1, 1]), (3, "(b) 1/2", "b", [1, 2]),
        (4, "(b) 2/2", "b", [2, 2])]
    assert "page  3  (b) 1/2" in result.report()


@needs_pandoc
def test_the_profile_names_the_style_and_the_preamble(tmp_path):
    (tmp_path / "kilojoule.toml").write_text(
        "[profiles.course]\nunits = { system = \"kSI\", T = \"degC\" }\n\n"
        "[profiles.course.worksheet]\nstyle = \"engrpaper\"\npreamble = '''\\courseinfo[id=ME 321]'''\n")
    nb = turbine()
    nb["cells"].insert(1, code("kj.setup('thermo', profile='course')"))
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(nb))
    tex = export_worksheet(path, pdf=False).tex.read_text()
    assert "\\usepackage{engrpaper}" in tex and "\\courseinfo[id=ME 321]" in tex
    tex = export_worksheet(path, pdf=False, style="", preamble="").tex.read_text()
    assert "engrpaper" not in tex


def test_setup_accepts_a_profile_with_a_worksheet_table(tmp_path, monkeypatch, setup_undone):
    import kilojoule as kj

    (tmp_path / "kilojoule.toml").write_text(
        "[profiles.course]\nunits = { system = \"kSI\", T = \"degC\" }\n\n[profiles.course.worksheet]\n"
        "style = \"engrpaper\"\n")
    monkeypatch.chdir(tmp_path)
    kj.setup("thermo", profile="course", quiet=True)


@needs_pandoc
@pytest.mark.skipif(shutil.which("xelatex") is None and shutil.which("lualatex") is None
                    and shutil.which("pdflatex") is None, reason="needs LaTeX")
def test_the_pdf_has_a_page_label_for_each_page(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(turbine()))
    result = export_worksheet(path)
    assert result.pdf.exists() and not (tmp_path / "T-Worksheet.aux").exists()
    assert pypdf.PdfReader(result.pdf).page_labels == ["Statement", "(a)", "(b) 1/2", "(b) 2/2"]


@needs_pandoc
@pytest.mark.skipif(shutil.which("xelatex") is None and shutil.which("lualatex") is None
                    and shutil.which("pdflatex") is None, reason="needs LaTeX")
def test_the_givens_footnotes_are_on_the_statements_page(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    path = tmp_path / "T.ipynb"
    path.write_text(json.dumps(noted()), encoding="utf-8")
    text = pypdf.PdfReader(export_worksheet(path).pdf).pages[0].extract_text()
    assert text.index("the area") < text.index("Inside diameter.") < text.index("Its conductivity is constant.")
    assert "†" in text and "‡" in text


@needs_pandoc
@pytest.mark.skipif(shutil.which("xelatex") is None and shutil.which("lualatex") is None
                    and shutil.which("pdflatex") is None, reason="needs LaTeX")
@pytest.mark.parametrize("style", [None, "engrpaper"])
def test_a_homework_pdf_without_a_find_compiles(tmp_path, style):
    pypdf = pytest.importorskip("pypdf")
    if style and not shutil.which("kpsewhich"):
        pytest.skip("needs kpsewhich")
    if style:
        import subprocess

        if not subprocess.run(["kpsewhich", f"{style}.sty"], capture_output=True, text=True).stdout.strip():
            pytest.skip(f"needs {style}.sty")
    path = tmp_path / "HW.ipynb"
    path.write_text(json.dumps(homework()))
    result = export_worksheet(path, style=style)
    reader = pypdf.PdfReader(result.pdf)
    assert reader.page_labels == ["Statement", "Q1 Work", "Q3 Work"]
    text = reader.pages[0].extract_text()
    assert "Problem" in text and "Find" not in text and "Problem :" not in text
