"""kilojoule.assignments: a problem folder's layout and its build
(roadmap feature 21, D145-D147): <name>.ipynb at the top is the source;
build writes Student/, Solution/ and Instructor/ from it"""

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
    move_into_layout,
)
from kilojoule.assignments.__main__ import _notebooks, main
from kilojoule.assignments._layout import generated_by_layout, in_layout, rubric_path, source_of, student_path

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
                                    {"target": t, "units": u, "line": 2,
                                     "value": {"base": 12.5, "base_units": "kg*m**2/s**3", "units": u}}
                                    for t, u in find]}}})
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
        code(f"%%kilojoule\nq = h*A*(T_s - T_inf)  {mark}", find=[("q", "W")]),
        code("#[student locked]\nkj.check_solutions(['q'])"),
    )


def png():
    """A real 1x1 PNG, which LaTeX can include"""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\xff")) + chunk(b"IEND", b""))


def make_problem(tmp_path, name="Wire", nb=None, instructor=True):
    folder = tmp_path / name
    (folder / "Figures").mkdir(parents=True)
    (folder / "Figures" / "wire.png").write_bytes(png())
    (folder / "Tables").mkdir()
    (folder / "Tables" / "air.csv").write_text("T,k\n300,0.026\n", encoding="utf-8")
    (folder / f"{name}.ipynb").write_text(json.dumps(nb or wire(), indent=1), encoding="utf-8")
    if instructor:
        (folder / "Instructor").mkdir()
    return folder


# ---------------------------------------------------------------- the layout


def test_a_source_is_in_the_layout_with_an_instructor_folder_or_a_problem_toml(tmp_path):
    folder = make_problem(tmp_path, instructor=False)
    source = folder / "Wire.ipynb"
    assert not in_layout(source) and rubric_path(source) == folder / "Wire-Rubric.md"
    (folder / "problem.toml").write_text("", encoding="utf-8")
    assert in_layout(source) and rubric_path(source) == folder / "Instructor" / "Rubric" / "Wire-Rubric.md"
    assert student_path(source) == folder / "Student" / "Wire.ipynb"


def test_a_problem_is_found_from_its_folder_its_generated_folders_or_its_notebooks(tmp_path):
    folder = make_problem(tmp_path)
    build_problem(folder, pdf=False, exports=False)
    for path in (folder, folder / "Student", folder / "Instructor", folder / "Wire.ipynb",
                 folder / "Student" / "Wire.ipynb", folder / "Solution" / "Wire-Solution.ipynb"):
        found = find_problem(path)
        assert found.folder == folder.resolve() and found.name == "Wire", path
        assert found.notebook == folder.resolve() / "Wire.ipynb"
        assert found.student == folder.resolve() / "Student" / "Wire.ipynb"
        assert found.solution == folder.resolve() / "Solution" / "Wire-Solution.ipynb"
        assert found.rubric == folder.resolve() / "Instructor" / "Rubric" / "Wire-Rubric.md"
        assert found.answers == folder.resolve() / "Instructor" / "Wire-Answers.toml"
    assert is_problem(folder) and not is_problem(tmp_path) and not is_problem(folder / "Student")
    assert source_of(folder / "Student" / "Wire.ipynb") == folder / "Wire.ipynb"
    assert generated_by_layout(folder / "Solution" / "Wire-Solution.ipynb")
    assert not generated_by_layout(folder / "Wire.ipynb")


def test_a_folder_without_one_notebook_isnt_a_problem(tmp_path):
    with pytest.raises(ValueError, match="isn't a problem folder"):
        find_problem(tmp_path)
    folder = make_problem(tmp_path)
    (folder / "Other.ipynb").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one notebook"):
        find_problem(folder)
    old = tmp_path / "Old" / "Solution"
    old.mkdir(parents=True)
    (old / "Old-Solution.ipynb").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="older layout"):
        find_problem(tmp_path / "Old")


def test_the_student_version_of_a_source_in_the_layout_goes_in_student(tmp_path):
    folder = make_problem(tmp_path)
    result = export_student(folder / "Wire.ipynb")
    assert result.path == (folder / "Student" / "Wire.ipynb").resolve()
    # what it shows is copied beside it, at the same relative paths
    assert (folder / "Student" / "Figures" / "wire.png").is_file()


def test_the_worksheet_source_goes_in_instructor_rubric(tmp_path):
    folder = make_problem(tmp_path)
    result = export_worksheet(folder / "Wire.ipynb", pdf=False)
    assert result.tex.name == "Wire-Worksheet.tex" and result.map.name == "Wire-Worksheet.json"
    assert result.tex.parent == (folder / "Instructor" / "Rubric").resolve()
    assert "\\graphicspath{{../../}}" in result.tex.read_text(encoding="utf-8")


def test_a_notebook_outside_the_layout_is_exported_as_before(tmp_path):
    (tmp_path / "Figures").mkdir()
    (tmp_path / "Figures" / "wire.png").write_bytes(b"\x89PNG fake")
    nb = tmp_path / "HW1.ipynb"
    nb.write_text(json.dumps(wire()), encoding="utf-8")
    assert export_student(nb).path == (tmp_path / "student" / "HW1.ipynb").resolve()
    worksheet = export_worksheet(nb, pdf=False)
    assert worksheet.tex == (tmp_path / "HW1-Worksheet.tex").resolve()
    assert "graphicspath" not in worksheet.tex.read_text(encoding="utf-8")


def test_each_folders_markdown_images_go_in_a_short_folder(tmp_path):
    # Markdown_files/, not <title>-Solution_files/: a long title would make the paths twice as long
    folder = make_problem(tmp_path)
    nb = wire()
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    plot = code("plot()")
    plot["outputs"] = [{"output_type": "display_data", "data": {"image/png": png}, "metadata": {}}]
    nb["cells"].append(plot)
    (folder / "Wire.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (folder / "Solution" / "Wire-Solution_files").mkdir(parents=True)  # an older build's
    build_problem(folder, pdf=False, exports=False)
    for md in ("Solution/Wire-Solution.md", "Instructor/Wire.md"):
        text = (folder / md).read_text(encoding="utf-8")
        assert "](Markdown_files/" in text, md
        assert any((folder / md).parent.joinpath("Markdown_files").iterdir())
    assert not (folder / "Solution" / "Wire-Solution_files").exists()


def test_a_folders_notebooks_leave_out_the_generated_ones(tmp_path):
    folder = make_problem(tmp_path)
    build_problem(folder, pdf=False, exports=False)
    assert [p.name for p in _notebooks([tmp_path])] == ["Wire.ipynb"]


# ---------------------------------------------------------------- the build


def test_a_problem_builds_its_three_folders(tmp_path):
    folder = make_problem(tmp_path)
    nb = wire()
    nb["cells"].insert(1, code("air = pd.read_csv('Tables/air.csv')"))
    nb["cells"].append(code("#[+] Accept 12 to 13 W\nkj.store_solutions()"))
    (folder / "Wire.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    result = build_problem(folder, pdf=False, exports=False)
    made = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert made == [
        "Figures/wire.png",
        "Instructor/.kilojoule-build.json",
        "Instructor/Rubric/Wire-Rubric.md",
        "Instructor/Rubric/Wire-Worksheet.json",
        "Instructor/Rubric/Wire-Worksheet.tex",
        "Instructor/Wire-Answers.toml",
        "Instructor/Wire.md",
        "Solution/.solution_hashes",
        "Solution/Figures/wire.png",
        "Solution/Tables/air.csv",
        "Solution/Wire-Solution.ipynb",
        "Solution/Wire-Solution.md",
        "Student/.solution_hashes",
        "Student/Figures/wire.png",
        "Student/Wire.ipynb",
        "Student/Wire.md",
        "Tables/air.csv",
        "Wire.ipynb",
    ]
    assert result.rubric == (folder / "Instructor" / "Rubric" / "Wire-Rubric.md").resolve()  # it has points
    assert "10" in result.rubric.read_text(encoding="utf-8")
    # the student version carries the worksheet's page map, to place hand work by
    carried = json.loads((folder / "Student" / "Wire.ipynb").read_text(encoding="utf-8"))["metadata"]["kilojoule"]
    assert carried["worksheet"]["file"] == "Wire-Worksheet.pdf"
    # the solution handed out: no markers, no instructor's cells, no rubric record
    solution = json.loads((folder / "Solution" / "Wire-Solution.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in solution["cells"]]
    assert "%%kilojoule\nq = h*A*(T_s - T_inf)" in sources
    assert "kj.check_solutions(['q'])" in sources  # its marker gone
    assert not any("#[" in text or "store_solutions" in text for text in sources)
    assert result.solution.removed == 1
    # the Markdown: the instructor's has the markers, and reaches the figure from Instructor/
    instructor = (folder / "Instructor" / "Wire.md").read_text(encoding="utf-8")
    assert "#[10 find]" in instructor and "](../Figures/wire.png)" in instructor
    assert "](Figures/wire.png)" in (folder / "Solution" / "Wire-Solution.md").read_text(encoding="utf-8")
    report = result.report()
    assert "student version: Student/Wire.ipynb" in report and "rubric: Instructor/Rubric/Wire-Rubric.md" in report
    assert "Markdown: Student/Wire.md, Solution/Wire-Solution.md, Instructor/Wire.md" in report


def test_a_problem_without_points_gets_no_rubric(tmp_path):
    folder = make_problem(tmp_path, nb=wire(points=False))
    result = build_problem(folder, pdf=False, exports=False)
    assert result.rubric is None and result.answers.answers is None
    assert not (folder / "Instructor" / "Rubric" / "Wire-Rubric.md").exists()


def test_the_handed_out_solution_files_are_the_solution_folder(tmp_path):
    folder = make_problem(tmp_path)
    build_problem(folder, pdf=False, exports=False)
    assert find_problem(folder).solution_files() == [
        ".solution_hashes", "Figures/wire.png", "Wire-Solution.ipynb", "Wire-Solution.md"]


def test_build_on_the_command_line_takes_a_problem_folder(tmp_path, capsys):
    folder = make_problem(tmp_path, instructor=False)
    assert main(["build", str(folder), "--no-pdf", "--no-exports"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Built Wire from Wire.ipynb")
    assert (folder / "Student" / "Wire.ipynb").is_file() and (folder / "Instructor").is_dir()
    assert main(["build", str(tmp_path), "--no-pdf", "--no-exports"]) == 1
    assert "isn't a problem folder" in capsys.readouterr().out


@needs_latex
def test_the_worksheet_pdf_is_copied_to_student_and_solution(tmp_path):
    folder = make_problem(tmp_path)
    result = build_problem(folder, exports=False, codes=False)
    assert result.worksheet.pdf == (folder / "Instructor" / "Rubric" / "Wire-Worksheet.pdf").resolve()
    assert (folder / "Student" / "Wire-Worksheet.pdf").is_file()
    assert (folder / "Solution" / "Wire-Worksheet.pdf").is_file()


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


def test_a_notebook_moves_to_its_folders_top_with_the_files_beside_it(tmp_path):
    folder, path = old_example(tmp_path)
    result = move_into_layout(path)
    source = folder / "Ex7.3 Tube Bank.ipynb"
    assert result.notebook == source.resolve() and source.is_file()
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()) == [
        ".solution_hashes", "Ex7.3 Tube Bank.ipynb", "LaTeX/handout.tex",
        "attachments/tube bank.jpg"]  # the generated files are gone, and so is Jupyter/
    assert (folder / "Instructor").is_dir()
    text = "".join(json.loads(source.read_text(encoding="utf-8"))["cells"][0]["source"])
    assert "](attachments/tube%20bank.jpg)" in text and 'src="attachments/tube bank.jpg"' in text
    raw = json.loads(source.read_text(encoding="utf-8"))["cells"][2]["source"]
    assert "{attachments/tube bank.jpg}" in "".join(raw)  # a worksheet's hand layout
    assert result.links == 3
    assert any("cell 1 names '../attachments/tube bank.jpg'" in w for w in result.warnings)
    assert find_problem(folder).name == "Ex7.3 Tube Bank" and is_problem(folder)


def test_a_dry_run_moves_nothing_and_a_shared_folder_is_refused(tmp_path):
    folder, path = old_example(tmp_path)
    result = move_into_layout(path, write=False)
    assert not result.written and path.exists() and not (folder / "Instructor").exists()
    assert "Would move" in result.report()
    (folder / "Other.ipynb").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="other notebooks"):
        move_into_layout(path)


def test_a_notebook_at_its_folders_top_stays_there(tmp_path):
    folder = tmp_path / "Homework 7.1"
    (folder / "Figures").mkdir(parents=True)
    (folder / "Figures" / "plates.png").write_bytes(b"png")
    path = folder / "ME325 HW7.1-C.ipynb"
    path.write_text(json.dumps(notebook(md("![plates](Figures/plates.png)"))), encoding="utf-8")
    result = move_into_layout(path)
    assert result.links == 0 and not result.moves and path.is_file() and (folder / "Instructor").is_dir()
    assert main(["layout", str(path)]) == 1  # already moved


def test_a_folder_in_the_older_layout_moves_up(tmp_path):
    folder = tmp_path / "Wire"
    (folder / "Solution" / "Figures").mkdir(parents=True)
    (folder / "Solution" / "Figures" / "wire.png").write_bytes(b"png")
    (folder / "Solution" / "problem.toml").write_text('id = "HT-0001"\n', encoding="utf-8")
    (folder / "Solution" / ".solution_hashes").write_text('{"hand": {}}', encoding="utf-8")
    (folder / "Solution" / "Wire-Solution.ipynb").write_text(json.dumps(wire(), indent=1), encoding="utf-8")
    for name in ("Wire-Solution.pdf", "Wire-Solution.html", "Wire-Worksheet.tex", "Wire-Worksheet.json",
                 "Wire-Worksheet.pdf", "Wire-Rubric.md", "Wire-Hashes.json", ".Wire.ipynb.sage-jupyter2"):
        (folder / "Solution" / name).write_text("x", encoding="utf-8")
    # what the older build put at the top: the student version and copies
    student = {"cells": [], "metadata": {"kilojoule": {"generated_by": "kilojoule.export_student"}}}
    (folder / "Wire.ipynb").write_text(json.dumps(student), encoding="utf-8")
    (folder / "Wire-Worksheet.pdf").write_text("x", encoding="utf-8")
    (folder / ".solution_hashes").write_text("{}", encoding="utf-8")
    (folder / "Figures").mkdir()
    (folder / "Figures" / "wire.png").write_bytes(b"png")
    (folder / "notes.txt").write_text("mine", encoding="utf-8")
    result = move_into_layout(folder)
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()) == [
        ".solution_hashes", "Figures/wire.png", "Wire.ipynb", "notes.txt", "problem.toml"]
    assert json.loads((folder / ".solution_hashes").read_text()) == {"hand": {}}  # the hand-written one
    assert "#[10 find]" in (folder / "Wire.ipynb").read_text(encoding="utf-8")  # the source, not the student's
    assert (folder / "Instructor").is_dir() and not (folder / "Solution").exists()
    assert result.notebook == (folder / "Wire.ipynb").resolve()
    assert find_problem(folder).notebook == (folder / "Wire.ipynb").resolve()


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
    nb["cells"] += [md("### (b) Wire temperature"), code("%%kilojoule\nT_w = T_s  #[find]", find=[("T_w", "K")])]
    (folder / "Wire.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    again = build_problem(folder, pdf=False, exports=False, overwrite=True)
    assert not any("page map" in w for w in again.warnings), again.warnings


def test_links_out_of_the_problem_folder_work_from_its_generated_folders(tmp_path):
    folder = make_problem(tmp_path)
    nb = wire()
    nb["cells"][0] = md("# Wind across a wire\nSee [the fin](../Fin/Student/Fin.ipynb#part-a).\n\n"
                        "![the wire](Figures/wire.png)")
    (folder / "Wire.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    build_problem(folder, pdf=False, exports=False)
    for copy in (folder / "Student" / "Wire.ipynb", folder / "Solution" / "Wire-Solution.ipynb"):
        text = "".join(json.loads(copy.read_text(encoding="utf-8"))["cells"][0]["source"])
        assert "[the fin](../../Fin/Student/Fin.ipynb#part-a)" in text, copy
        assert "](Figures/wire.png)" in text  # copied beside it
    instructor = (folder / "Instructor" / "Wire.md").read_text(encoding="utf-8")
    assert "[the fin](../../Fin/Student/Fin.ipynb#part-a)" in instructor and "](../Figures/wire.png)" in instructor
