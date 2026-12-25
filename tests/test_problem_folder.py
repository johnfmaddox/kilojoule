"""kilojoule.assignments: a problem folder's layout and its build
(roadmap feature 21): Solution/<name>-Solution.ipynb is the source; the
student version, the worksheet and the files they need are generated
beside Solution/"""

import json
import shutil
import struct
import zlib

import pytest

from kilojoule.assignments import (
    build_problem,
    export_student,
    export_worksheet,
    find_problem,
    is_problem,
    layout_name,
)
from kilojoule.assignments.__main__ import _notebooks, main
from kilojoule.assignments._layout import generated_by_layout, student_path

needs_latex = pytest.mark.skipif(
    shutil.which("pandoc") is None or not any(shutil.which(e) for e in ("xelatex", "lualatex", "pdflatex")),
    reason="needs pandoc and LaTeX")


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def code(source, outputs=(), find=()):
    cell = {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": list(outputs), "source": source}
    if find:
        cell["outputs"].append({"output_type": "display_data", "data": {"text/markdown": "..."},
                                "metadata": {"kilojoule": {"find": [
                                    {"target": t, "units": u, "line": 2} for t, u in find]}}})
    return cell


def notebook(*cells):
    return {"cells": list(cells), "metadata": {"kernelspec": {"name": "python3"}}, "nbformat": 4,
            "nbformat_minor": 5}


def wire(points=True):
    """A small problem: a figure in the statement, a checked answer"""
    mark = "#[10 find]" if points else "#[find]"
    return notebook(
        md("# Wind across a wire\nA wire in a cross wind.\n\n![the wire](Figures/wire.png)"),
        md("## Given\n$V = 5\\ \\mathrm{m/s}$"),
        md("## Find\n(a) the heat rate"),
        md("## Solution"),
        md("### (a) Heat rate"),
        code(f"%%showcalc\nq = h*A*(T_s - T_inf)  {mark}", find=[("q", "W")]),
        code("#[student locked]\nkj.check_solutions(['q'])"),
    )


def png():
    """A real 1x1 PNG, which LaTeX can include"""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\xff")) + chunk(b"IEND", b""))


def make_problem(tmp_path, name="Wire", nb=None):
    folder = tmp_path / name
    source = folder / "Solution"
    (source / "Figures").mkdir(parents=True)
    (source / "Figures" / "wire.png").write_bytes(png())
    (source / ".solution_hashes").write_text("{}", encoding="utf-8")
    (source / f"{name}-Solution.ipynb").write_text(json.dumps(nb or wire(), indent=1), encoding="utf-8")
    return folder


# ---------------------------------------------------------------- the layout


def test_a_solution_in_the_layout_names_its_problem(tmp_path):
    assert layout_name(tmp_path / "Wire" / "Solution" / "Wire-Solution.ipynb") == "Wire"
    assert layout_name(tmp_path / "Wire" / "Wire-Solution.ipynb") is None  # not in Solution/
    assert layout_name(tmp_path / "Wire" / "Solution" / "Wire.ipynb") is None
    assert layout_name(tmp_path / "Solution" / "-Solution.ipynb") is None
    assert student_path(tmp_path / "P" / "Solution" / "Wind Across a Wire-Solution.ipynb") == (
        tmp_path / "P" / "Wind Across a Wire.ipynb")


def test_a_problem_is_found_from_its_folder_its_solution_folder_or_its_notebook(tmp_path):
    folder = make_problem(tmp_path)
    for path in (folder, folder / "Solution", folder / "Solution" / "Wire-Solution.ipynb"):
        found = find_problem(path)
        assert found.folder == folder.resolve() and found.name == "Wire"
        assert found.student == folder.resolve() / "Wire.ipynb"
        assert found.rubric == folder.resolve() / "Solution" / "Wire-Rubric.md"
    assert is_problem(folder) and not is_problem(tmp_path)


def test_a_folder_without_one_solution_isnt_a_problem(tmp_path):
    with pytest.raises(ValueError, match="isn't a problem folder"):
        find_problem(tmp_path)
    folder = make_problem(tmp_path)
    (folder / "Solution" / "Other-Solution.ipynb").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one solution"):
        find_problem(folder)
    with pytest.raises(ValueError, match="isn't a problem's solution"):
        find_problem(tmp_path / "loose.ipynb")


def test_the_student_version_of_a_solution_in_the_layout_goes_above_solution(tmp_path):
    folder = make_problem(tmp_path)
    result = export_student(folder / "Solution" / "Wire-Solution.ipynb")
    assert result.path == (folder / "Wire.ipynb").resolve()
    # what it shows and checks with is copied beside it, at the same relative paths
    assert (folder / "Figures" / "wire.png").is_file()
    assert (folder / ".solution_hashes").is_file()
    assert not (folder / "Solution" / "student").exists()
    assert generated_by_layout(folder / "Wire.ipynb")
    assert not generated_by_layout(folder / "Solution" / "Wire-Solution.ipynb")


def test_the_worksheet_is_named_after_the_problem(tmp_path):
    folder = make_problem(tmp_path)
    result = export_worksheet(folder / "Solution" / "Wire-Solution.ipynb", pdf=False)
    assert result.tex.name == "Wire-Worksheet.tex" and result.map.name == "Wire-Worksheet.json"
    assert result.tex.parent == (folder / "Solution").resolve()


def test_a_notebook_outside_the_layout_is_exported_as_before(tmp_path):
    (tmp_path / "Figures").mkdir()
    (tmp_path / "Figures" / "wire.png").write_bytes(b"\x89PNG fake")
    nb = tmp_path / "HW1.ipynb"
    nb.write_text(json.dumps(wire()), encoding="utf-8")
    assert export_student(nb).path == (tmp_path / "student" / "HW1.ipynb").resolve()
    assert export_worksheet(nb, pdf=False).tex.name == "HW1-Worksheet.tex"


def test_a_folders_notebooks_leave_out_the_layouts_student_versions(tmp_path):
    folder = make_problem(tmp_path)
    export_student(folder / "Solution" / "Wire-Solution.ipynb")
    assert [p.name for p in _notebooks([tmp_path])] == ["Wire-Solution.ipynb"]


# ---------------------------------------------------------------- the build


def test_a_problem_builds_from_its_solution(tmp_path):
    folder = make_problem(tmp_path)
    result = build_problem(folder, pdf=False, exports=False)
    assert result.student.path == (folder / "Wire.ipynb").resolve()
    assert result.worksheet.map == (folder / "Solution" / "Wire-Worksheet.json").resolve()
    assert result.rubric == (folder / "Solution" / "Wire-Rubric.md").resolve()  # it has points
    assert "10" in result.rubric.read_text(encoding="utf-8")
    # the student version carries the worksheet's page map, to place hand work by
    carried = json.loads((folder / "Wire.ipynb").read_text(encoding="utf-8"))["metadata"]["kilojoule"]
    assert carried["worksheet"]["file"] == "Wire-Worksheet.pdf"
    report = result.report()
    assert "student version: Wire.ipynb" in report and "rubric: Solution/Wire-Rubric.md" in report


def test_a_problem_without_points_gets_no_rubric(tmp_path):
    folder = make_problem(tmp_path, nb=wire(points=False))
    assert build_problem(folder, pdf=False, exports=False).rubric is None
    assert not (folder / "Solution" / "Wire-Rubric.md").exists()


def test_the_handed_out_solution_files_are_the_exports_and_what_the_solution_shows(tmp_path):
    folder = make_problem(tmp_path)
    build_problem(folder, pdf=False, exports=False)
    for suffix in (".pdf", ".html"):
        (folder / "Solution" / f"Wire-Solution{suffix}").write_text("x", encoding="utf-8")
    files = find_problem(folder).solution_files()
    assert files == ["Wire-Solution.ipynb", "Wire-Solution.pdf", "Wire-Solution.html", "Figures/wire.png"]
    # never the rubric, the worksheet's source or the answer hashes


def test_build_on_the_command_line_takes_a_problem_folder(tmp_path, capsys):
    folder = make_problem(tmp_path)
    assert main(["build", str(folder), "--no-pdf", "--no-exports"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Built Wire from Solution/Wire-Solution.ipynb")
    assert (folder / "Wire.ipynb").is_file()
    assert main(["build", str(tmp_path), "--no-pdf", "--no-exports"]) == 1
    assert "isn't a problem folder" in capsys.readouterr().out


@needs_latex
def test_the_worksheet_pdf_is_copied_beside_the_student_version(tmp_path):
    folder = make_problem(tmp_path)
    result = build_problem(folder, exports=False, codes=False)
    assert result.worksheet.pdf == (folder / "Solution" / "Wire-Worksheet.pdf").resolve()
    assert (folder / "Wire-Worksheet.pdf").is_file()


# ---------------------------------------------------------------- moving into the layout


def old_example(tmp_path):
    """An example as ME325 had them: the notebook in Jupyter/, figures in ../attachments, generated files"""
    folder = tmp_path / "Ex7.3-Tube Bank"
    (folder / "Jupyter" / "student").mkdir(parents=True)
    (folder / "attachments").mkdir()
    (folder / "attachments" / "tube bank.jpg").write_bytes(b"jpg")
    (folder / "LaTeX").mkdir()
    (folder / "LaTeX" / "handout.tex").write_text("x", encoding="utf-8")
    nb = notebook(md("# Tube bank\n![schematic](../attachments/tube%20bank.jpg)\n<img src=\"../attachments/tube bank.jpg\">"),
                  code("display(Image('../attachments/tube bank.jpg'))"),
                  {"cell_type": "raw", "metadata": {"format": "text/latex"},
                   "source": "\\includegraphics[width=0.4\\linewidth]{../attachments/tube bank.jpg}"})
    path = folder / "Jupyter" / "Ex7.3 Tube Bank.ipynb"
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (folder / "Jupyter" / ".solution_hashes").write_text("{}", encoding="utf-8")
    (folder / "Jupyter" / "Ex7.3 Tube Bank-Worksheet.pdf").write_bytes(b"%PDF")
    (folder / "Jupyter" / "Ex7.3 Tube Bank.html").write_text("x", encoding="utf-8")
    (folder / "Jupyter" / "student" / "Ex7.3 Tube Bank.ipynb").write_text("{}", encoding="utf-8")
    return folder, path


def test_a_notebook_moves_into_the_layout_with_its_files(tmp_path):
    from kilojoule.assignments import move_into_layout

    folder, path = old_example(tmp_path)
    result = move_into_layout(path)
    solution = folder / "Solution" / "Ex7.3 Tube Bank-Solution.ipynb"
    assert result.solution == solution.resolve() and solution.is_file()
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()) == [
        "Solution/.solution_hashes", "Solution/Ex7.3 Tube Bank-Solution.ipynb", "Solution/LaTeX/handout.tex",
        "Solution/attachments/tube bank.jpg"]  # the generated files are gone, and so are the empty folders
    text = "".join(json.loads(solution.read_text(encoding="utf-8"))["cells"][0]["source"])
    assert "](attachments/tube%20bank.jpg)" in text and 'src="attachments/tube bank.jpg"' in text
    raw = json.loads(solution.read_text(encoding="utf-8"))["cells"][2]["source"]
    assert "{attachments/tube bank.jpg}" in "".join(raw)  # a worksheet's hand layout
    assert result.links == 3
    assert any("cell 1 names '../attachments/tube bank.jpg'" in w for w in result.warnings)
    assert find_problem(folder).name == "Ex7.3 Tube Bank"


def test_a_dry_run_moves_nothing_and_a_shared_folder_is_refused(tmp_path):
    from kilojoule.assignments import move_into_layout

    folder, path = old_example(tmp_path)
    result = move_into_layout(path, write=False)
    assert not result.written and path.exists() and not (folder / "Solution").exists()
    assert "Would move" in result.report()
    (folder / "Other.ipynb").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="other notebooks"):
        move_into_layout(path)


def test_a_notebook_beside_its_figures_keeps_its_links(tmp_path):
    from kilojoule.assignments import move_into_layout

    folder = tmp_path / "Homework 7.1"
    (folder / "Figures").mkdir(parents=True)
    (folder / "Figures" / "plates.png").write_bytes(b"png")
    path = folder / "ME325 HW7.1-C.ipynb"
    path.write_text(json.dumps(notebook(md("![plates](Figures/plates.png)"))), encoding="utf-8")
    result = move_into_layout(path)
    assert result.links == 0
    assert (folder / "Solution" / "Figures" / "plates.png").is_file()
    assert main(["layout", str(folder / "Solution" / "ME325 HW7.1-C-Solution.ipynb")]) == 1  # already moved


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc")
def test_headings_in_a_statement_are_unnumbered_on_the_worksheet():
    from kilojoule.assignments._worksheet import _pandoc_latex

    latex = _pandoc_latex("### Find\n\n- the heat rate\n\n#### Note\ntext")
    assert r"\subsubsection*{Find}" in latex and r"\paragraph*{Note}" in latex
    assert r"\subsubsection{" not in latex


def test_execute_in_place_tells_the_kernel_its_notebook(tmp_path, monkeypatch):
    # so a kj.export_html() cell finds its notebook, as it does in Jupyter
    import nbclient

    from kilojoule.assignments._problem import execute_in_place

    nb_path = tmp_path / "nb.ipynb"
    nb_path.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
                       encoding="utf-8")
    seen = []

    class FakeClient:
        def __init__(self, nb, **kwargs):
            pass

        def execute(self):
            import os

            seen.append(os.environ.get("KILOJOULE_NOTEBOOK"))

    monkeypatch.setattr(nbclient, "NotebookClient", FakeClient)
    monkeypatch.delenv("KILOJOULE_NOTEBOOK", raising=False)
    assert execute_in_place(nb_path) == []
    import os

    assert seen == [str(nb_path.resolve())] and "KILOJOULE_NOTEBOOK" not in os.environ


def test_building_again_after_a_change_has_no_stale_page_map_warning(tmp_path):
    # the worksheet sees the last build's student version, but the build exports a new one next
    folder = make_problem(tmp_path)
    build_problem(folder, pdf=False, exports=False)
    nb = wire()
    nb["cells"] += [md("### (b) Wire temperature"), code("%%showcalc\nT_w = T_s  #[find]", find=[("T_w", "K")])]
    (folder / "Solution" / "Wire-Solution.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    again = build_problem(folder, pdf=False, exports=False, overwrite=True)
    assert not any("page map" in w for w in again.warnings), again.warnings
