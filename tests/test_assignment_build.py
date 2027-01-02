"""kilojoule.assignments: an assignment built from its file: the student versions, the rubrics, one
worksheet with a cover page, numbered problems and the appendix, its page
map, and the assignment's rubric"""

import json
import shutil

import pytest

from kilojoule.assignments import build_assignment
from kilojoule.assignments._worksheet import _Figures, page_info, page_map, predicted_labels, WorkPart
from test_worksheet import needs_pandoc, turbine

needs_latex = pytest.mark.skipif(
    shutil.which("xelatex") is None and shutil.which("lualatex") is None and shutil.which("pdflatex") is None,
    reason="needs LaTeX")

HAND_RUBRIC = ("---\ntitle: 'Short answers'\nauthor: student_name\n---\n\n"
               "##### (a) ( / 5 ) Definitions\n\n- [ / 5] Exergy defined\n")


def _assignment(tmp_path, appendix=("Tables.pdf",), extra=""):
    for name in ("P1", "P2"):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}.ipynb").write_text(json.dumps(turbine()))
    (tmp_path / "P3-Rubric.md").write_text(HAND_RUBRIC)
    listed = "".join(f"  - {a}\n" for a in appendix)
    manifest = tmp_path / "Exam-Rubric.md"
    manifest.write_text(
        "---\ntitle: ME321 - Exam 9\ndate: December 8, 2026\nauthor: student_name\nproblems:\n"
        "  - P1/P1.ipynb\n  - P2/P2.ipynb\n  - P3-Rubric.md\n"
        + (f"appendix:\n{listed}" if appendix else "") + extra + "---\n\nClosed book.\n")
    return manifest


# ------------------------------------------------------------- page map


def test_the_page_map_comes_from_the_labels_latex_wrote():
    parts = [WorkPart("a", "Q", pages=1), WorkPart("b", "Q", pages=2)]
    info = page_info(parts, "P1 ", 1)
    assert predicted_labels(parts, "P1 ") == ["P1 Statement", "P1 (a)", "P1 (b) 1/2", "P1 (b) 2/2"]
    labels = ["P1 Statement", "P1 Statement", "P1 (a)", "P1 (a)", "P1 (b) 1/2", "P1 (b) 2/2"]
    pages, warnings = page_map(labels, info)
    assert [(p["page"], p["kind"], p["problem"], p["part"], p["of"]) for p in pages] == [
        (1, "statement", 1, None, [1, 2]), (2, "statement", 1, None, [2, 2]), (3, "work", 1, "a", [1, 2]),
        (4, "work", 1, "a", [2, 2]), (5, "work", 1, "b", [1, 2]), (6, "work", 1, "b", [2, 2])]
    assert any("P1 (a) takes 2 pages" in w for w in warnings)
    assert any("statement takes 2 pages" in w for w in warnings)


def test_figures_in_a_subfolder_are_found_from_the_worksheet(tmp_path):
    figures = _Figures(tmp_path, "Exam-Worksheet", tmp_path / "P1")
    text = figures.markdown('![](attachments/schematic.png)\n\n<img src="fig.png">\n\n![](https://x.org/a.png)', {})
    assert "](P1/attachments/schematic.png)" in text and "](P1/fig.png)" in text
    assert "](https://x.org/a.png)" in text


# ---------------------------------------------------------------- build


@needs_pandoc
def test_build_writes_each_problem_and_one_worksheet(tmp_path):
    manifest = _assignment(tmp_path)
    result = build_assignment(manifest, pdf=False)
    assert (tmp_path / "P1" / "student" / "P1.ipynb").exists()
    assert (tmp_path / "P2" / "P2-Rubric.md").exists()
    assert result.tex == tmp_path / "Exam-Worksheet.tex" and result.pdf is None and result.rubric is None
    tex = result.tex.read_text(encoding="utf-8")
    assert "\\kjcover{ME321 - Exam 9}{December 8, 2026}" in tex and "Closed book." in tex
    assert "Problem 3 & Short answers & 5" in tex and " & Total & 55" in tex
    assert "\\kjproblem{1}{Steam turbine}" in tex and "\\kjproblem{2}{Steam turbine}" in tex
    assert "\\kjproblem{3}" not in tex
    assert "{P2 (b) 2/2}" in tex
    saved = json.loads(result.map.read_text(encoding="utf-8"))
    assert saved["generated_by"] == "kilojoule.build_assignment" and saved["assignment"] == "Exam-Rubric.md"
    assert [(p["number"], p["notebook"], p["points"]) for p in saved["problems"]] == [
        (1, "P1/P1.ipynb", 25), (2, "P2/P2.ipynb", 25), (3, None, 5)]
    assert [p["label"] for p in saved["pages"]] == [
        "Cover", "P1 Statement", "P1 (a)", "P1 (b) 1/2", "P1 (b) 2/2",
        "P2 Statement", "P2 (a)", "P2 (b) 1/2", "P2 (b) 2/2"]
    assert any("P3 is listed by its rubric" in w for w in result.warnings)
    assert any("Tables.pdf doesn't exist" in w for w in result.warnings)
    assert "P1: Steam turbine (25 points)" in result.report()


@needs_pandoc
def test_build_keeps_a_rubric_with_scores_typed_in(tmp_path):
    manifest = _assignment(tmp_path, appendix=())
    build_assignment(manifest, pdf=False)
    rubric = tmp_path / "P1" / "P1-Rubric.md"
    graded = rubric.read_text(encoding="utf-8").replace("( / 10 )", "( 8 / 10 )", 1)
    rubric.write_text(graded, encoding="utf-8")
    result = build_assignment(manifest, pdf=False)
    assert rubric.read_text(encoding="utf-8") == graded
    assert any(w.startswith("P1: rubric kept as it is") for w in result.warnings)


@needs_pandoc
def test_build_warns_of_missing_hashes_only_when_it_wrote_none(tmp_path):
    """Outside a problem folder's layout the student version looks for the
    hashes beside the solution, but a build writes them from the saved
    answers"""
    saved, unsaved = turbine(), turbine()  # unsaved: its find answers have no value, so no hashes can be written
    for cell in saved["cells"]:
        for output in cell.get("outputs", []):
            for entry in output["metadata"].get("kilojoule", {}).get("find", []):
                entry["value"] = {"base": 2.0, "base_units": "", "units": ""}
    for name, nb in (("P1", saved), ("P2", unsaved)):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}.ipynb").write_text(json.dumps(nb))
    manifest = tmp_path / "HW-Rubric.md"
    manifest.write_text("---\ntitle: HW 1\nproblems:\n  - P1/P1.ipynb\n  - P2/P2.ipynb\n---\n")
    result = build_assignment(manifest, pdf=False)
    assert (tmp_path / "P1" / "student" / ".solution_hashes").is_file()
    assert not (tmp_path / "P2" / "student" / ".solution_hashes").exists()
    assert [w.split(":")[0] for w in result.warnings if "no .solution_hashes" in w] == ["P2"]
    first, second = (problem.student for problem in result.problems)
    assert not first.warnings and "no .solution_hashes" in second.warnings[0]


def test_build_refuses_the_old_rubrics_list(tmp_path):
    manifest = tmp_path / "Exam-Rubric.md"
    manifest.write_text("---\ntitle: X\nrubrics:\n  - P1/P1-Rubric.md\n---\n")
    with pytest.raises(ValueError, match="has `problems:`"):
        build_assignment(manifest, pdf=False)


@needs_pandoc
def test_cli_build(tmp_path, capsys):
    from kilojoule.assignments.__main__ import main

    manifest = _assignment(tmp_path, appendix=())
    assert main(["build", str(manifest), "--no-pdf"]) == 0
    assert "wrote Exam-Worksheet.tex, Exam-Worksheet.json" in capsys.readouterr().out
    manifest.write_text("---\ntitle: X\n---\n")
    assert main(["build", str(manifest), "--no-pdf"]) == 1
    assert "no `problems:` list" in capsys.readouterr().out


@needs_pandoc
@needs_latex
def test_the_built_pdf_has_the_cover_the_problems_and_the_appendix(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(tmp_path / "Tables.pdf") as appendix:  # two pages
        for _ in range(2):
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.5, 0.5, "Table")
            appendix.savefig(fig)
            plt.close(fig)
    manifest = _assignment(tmp_path)
    result = build_assignment(manifest)
    labels = pypdf.PdfReader(result.pdf).page_labels
    assert labels[:3] == ["Cover", "P1 Statement", "P1 (a)"] and labels[-2:] == ["Appendix", "Appendix"]
    assert [p["label"] for p in result.pages] == labels
    assert result.pages[-1]["of"] == [2, 2] and result.pages[-1]["kind"] == "appendix"
    assert not (tmp_path / "Exam-Worksheet.pages").exists()
    if shutil.which("pdflatex"):
        assert result.rubric == tmp_path / "Exam-Rubric.pdf" and result.rubric.exists()
