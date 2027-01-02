"""kilojoule.assignments: the student version of a solution notebook, with
its scaffolds for `find` answers, and the migrate rule for nbgrader metadata"""

import json
from dataclasses import fields

import pytest

from kilojoule.assignments import (
    EditedByHandError,
    NbgraderMetadataError,
    export_student,
    student_notebook,
)
from kilojoule.assignments._student import _options_text, statement_cells
from kilojoule.migrate import describe, migrate_file, migrate_notebook
from kilojoule._markers import (
    DisplayOptions,
    Marker,
    comment_problems,
    is_marker_comment_line,
    marker_problem,
    parse_marker,
    scan_options,
)
from kilojoule.units import ureg
from kilojoule.rubric._notebook import build_rubric


def md(source, **metadata):
    return {"cell_type": "markdown", "metadata": metadata, "source": source}


def code(source, **metadata):
    return {"cell_type": "code", "execution_count": 3, "metadata": metadata,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": "answer\n"}], "source": source}


def notebook(*cells):
    return {"cells": list(cells), "metadata": {"kernelspec": {"name": "python3"}, "nbgrader": {}},
            "nbformat": 4, "nbformat_minor": 5}


def sources(nb):
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]


def student(*cells):
    return student_notebook(notebook(*cells))


# ------------------------------------------------------------------ markers


def test_student_and_locked_are_marker_words():
    assert parse_marker("[student]").student
    mk = parse_marker("[student locked]")
    assert mk.student and mk.locked and mk.kind is None and not mk.has_options
    assert parse_marker("[3 student]").kind == "points"


def test_locked_goes_with_student():
    assert parse_marker("[locked]") is None
    assert "goes with `student`" in marker_problem("[locked]")
    assert "twice" in marker_problem("[student student]")


def test_a_student_marker_is_no_display_option_and_no_rubric_item():
    source = "#[student]\nx = 1\ny = 2  #[student locked]\n"
    assert comment_problems(source) == []
    assert is_marker_comment_line("#[student]")
    nb = notebook(md("# P"), md("## (a) Part [4 points]"), md("<!--[student]-->\nText"),
                  code("%%kilojoule\n#[student]\nx = 1"))
    built = build_rubric(nb, "p.ipynb")
    assert not any("student" in w for w in built.warnings)
    assert "[student" not in built.markdown and [p[0] for p in built.parts] == ["a"]


# --------------------------------------------------------- the statement


def test_the_statement_is_kept_without_a_mark_and_locked():
    out, reports, warnings, _, _, _ = student(
        md("# Turbine\nIntro"),
        md("## Given\nSteam enters"),
        md("A table of the streams"),
        md("### Properties\nmore given"),
        md("## Find\n* (a) power"),
        md("## Solution"),
        md("Discussion of the method"),
        md("### (a) Power output"),
        md("The turbine is adiabatic, so"),
        md("## Question 2\nA second problem"),
    )
    assert sources(out) == ["# Turbine\nIntro", "## Given\nSteam enters", "A table of the streams",
                            "### Properties\nmore given", "## Find\n* (a) power", "### (a) Power output",
                            "## Question 2\nA second problem"]
    assert all(c["metadata"] == {"editable": False, "deletable": False} for c in out["cells"])
    assert [r.kept for r in reports] == ["title", "Given section", "Given section", "Given section",
                                         "Find section", "", "", "part (a)", "", "question heading"]


def test_statement_cells_end_at_the_next_heading_of_their_level():
    cells = [md("# T"), md("## Given"), md("x"), md("## Analysis"), md("y")]
    assert statement_cells(cells) == {0: "title", 1: "Given section", 2: "Given section"}


# ------------------------------------------------------------ marked cells


def test_everything_else_is_removed_by_default():
    out, reports, _, _, _, _ = student(md("# T"), code("x = 1"), code("%%kilojoule\ny = 2"), md("Notes"))
    assert sources(out) == ["# T"]
    assert [r.kept for r in reports] == ["title", "", "", ""]


def test_a_marker_on_the_first_line_keeps_the_cell():
    out, reports, _, _, _, _ = student(
        md("# T"),
        code("%%kilojoule\n#[student]\n# Pan wall thickness\nt = Quantity(5,'mm')"),
        code("#[student locked]\nkj.check_solutions(['T_s'])"),
        md("<!--[student]-->\n### Summary"),
        md("<!--[student locked]-->\nRead this."),
    )
    assert sources(out)[1:] == ["%%kilojoule\n# Pan wall thickness\nt = Quantity(5,'mm')",
                                "kj.check_solutions(['T_s'])", "### Summary", "Read this."]
    assert [c["metadata"] for c in out["cells"][1:]] == [{}, {"editable": False, "deletable": False}, {},
                                                        {"editable": False, "deletable": False}]
    assert out["cells"][1]["outputs"] == [] and out["cells"][1]["execution_count"] is None


def test_a_marker_ending_a_statement_keeps_that_statement_and_the_comments_above_it():
    source = (
        "import kilojoule as kj  #[student]\n"
        "kj.set_latex({'X': 'x'})\n"
        "\n"
        "# Inlet temperature\n"
        "T[1] = Quantity(600, 'degC')   #[student]\n"
        "h[1] = water.h(T[1])\n"
        "#[student]\n"
        "p[1] = Quantity(\n"
        "    3, 'MPa')\n"
    )
    out, reports, warnings, _, _, _ = student(md("# T"), code(source))
    assert sources(out)[1] == (
        "import kilojoule as kj\n\n# Inlet temperature\nT[1] = Quantity(600, 'degC')\np[1] = Quantity(\n    3, 'MPa')"
    )
    assert reports[1].kept == "statements marked on lines 1, 5, 7"
    assert warnings == []


def test_a_kept_line_loses_its_rubric_item_but_keeps_display_options():
    source = (
        "%%kilojoule\n#[student]\n"
        "sigma = kj.constants.stefan_boltzmann  #[hide]\n"
        "q = h*(T_s - T_inf)   #[3 box] Convection\n"
        "#[2] Radiation\n"
        "q_r = sigma*(T_s**4 - T_sur**4)\n"
        "#= q = h*A*(T_s - T_inf)   #[2 show=sn]\n"
    )
    out, _, warnings, _, _, _ = student(md("# T"), code(source))
    assert sources(out)[1] == (
        "%%kilojoule\n"
        "sigma = kj.constants.stefan_boltzmann  #[hide]\n"
        "q = h*(T_s - T_inf)  #[box]\n"
        "q_r = sigma*(T_s**4 - T_sur**4)\n"
        "#= q = h*A*(T_s - T_inf)  #[show=sn]"
    )
    assert len(warnings) == 3 and all("rubric item" in w for w in warnings)


@pytest.mark.parametrize("body, kept", [
    ("y**2 == a   #[student solve=numeric]\ny_1 = y", "y**2 == a  #[solve=numeric]"),
    ("#[student]\ny**2 == a   #[3 solve=symbolic box]", "y**2 == a  #[box solve=symbolic]"),
    ("#[student solve=numeric]\ny**2 == a", "#[solve=numeric]\ny**2 == a"),
    ("y_m == a*x_m   #[student fit]", "y_m == a*x_m  #[fit]"),
])
def test_a_kept_line_keeps_how_it_is_solved(body, kept):
    out = student(md("# T"), code(f"%%kilojoule --solve\n{body}"))[0]
    assert sources(out)[1] == f"%%kilojoule --solve\n{kept}"


#: a marker's display options, each one at least once
DISPLAY_OPTIONS = [
    "hide", "box", "emph", "plot", "table", "expand", "fit", "show=Snr", "symbolic=steps",
    "uncertainty=result,relative,quick",
    "passes=8", "factors=off", "sigfigs=3", "correlations=separate", "check_uncertainty=off", "digit_style=plain",
    "solve=numeric", "eq:first-law", 'tex.after="\\quad"', 'note="From the table."', 'condition="insulated face"',
]


def _set_by(marker) -> set[str]:
    """The names of the fields of `marker` that aren't as in one with no options"""
    plain = Marker(None)
    return {f.name for f in fields(Marker) if getattr(marker, f.name) != getattr(plain, f.name)}


@pytest.mark.parametrize("text", DISPLAY_OPTIONS)
def test_a_marker_without_its_points_keeps_each_display_option(text):
    assert parse_marker(f"[{_options_text(parse_marker(f'[3 {text}]'))}]") == parse_marker(f"[{text}]")


def test_no_display_option_is_left_out_of_that_check():
    # a new option has to be in the list above, and so is written by _options_text
    options = {f.name for f in fields(DisplayOptions)} & {f.name for f in fields(Marker)}
    checked = set().union(*(_set_by(parse_marker(f"[{text}]")) for text in DISPLAY_OPTIONS))
    assert options - checked == {"find", "script"}  # which aren't about how a line looks


def test_a_note_in_a_removed_cell_goes_with_its_mark():
    out = student(md("# Wall"), md("## Given\nThin.[^bi] Steady.[^s]\n\n[^s]: Given."), md("## Solution"),
                  md("Its answer is 3.[^k]\n\n[^bi]: The Biot number is small.\n\n[^k]: From the table."))[0]
    text = "\n".join(sources(out))
    assert "[^bi]: The Biot number is small." in text and text.count("[^s]: Given.") == 1
    assert "[^k]" not in text and "Its answer" not in text


def test_markdown_comments_are_removed_from_kept_cells():
    out, _, _, _, _, _ = student(md("# T <!--[90]-->"), md("## (a) Power [10 points] <!--[10] Turbine-->\n"
                                                     "<!--\n[3] uses the first law\n-->\nFind it."),
                           md("```\n<!-- in code -->\n```", ), md("<!--[student]-->\n```\n<!-- in code -->\n```"))
    assert sources(out) == ["# T", "## (a) Power [10 points]\nFind it.", "```\n<!-- in code -->\n```"]


def test_a_marker_that_keeps_nothing_warns():
    _, _, warnings, _, _, _ = student(md("# T"), code("x = 1\n\n#[student]\n"))
    assert warnings == ["cell 1, line 3: `#[student]` keeps no statement"]


def test_store_solutions_in_a_kept_cell_warns():
    _, _, warnings, _, _, _ = student(md("# T"), code("#[student]\nstore_solutions(['x'])"))
    assert "store_solutions()" in warnings[0]


def test_only_the_attachments_a_kept_cell_shows_are_kept():
    cell = md("<!--[student]-->\n![s](attachment:a.png)")
    cell["attachments"] = {"a.png": {"image/png": "AAAA"}, "b.png": {"image/png": "BBBB"}}
    out, _, _, _, _, _ = student(md("# T"), cell)
    assert out["cells"][1]["attachments"] == {"a.png": {"image/png": "AAAA"}}


def test_nbgrader_metadata_is_refused():
    with pytest.raises(NbgraderMetadataError, match="kilojoule migrate --write"):
        student(md("# T"), code("x = 1", nbgrader={"remove": True}))


def test_notebook_metadata_keeps_the_kernel_and_drops_the_rest():
    out, _, _, _, _, _ = student(md("# T"))
    assert out["metadata"] == {"kernelspec": {"name": "python3"}}


# ----------------------------------------------- find and scaffolds


def ran(source, *found, **metadata):
    """A code cell as saved after showcalc ran it, with `find` data:
    ``(target, units)`` pairs"""
    cell = code(source, **metadata)
    saved = [{"target": t, "units": u, "line": 2} for t, u in found]
    cell["outputs"] = [{"output_type": "display_data", "data": {"text/markdown": "..."},
                        "metadata": {"kilojoule": {"find": saved}}}]
    return cell


def test_find_is_a_marker_word():
    mk = parse_marker("[find]")
    assert mk.find and mk.kind is None and not mk.has_options
    mk = parse_marker("[5 find @b]")
    assert mk.find and mk.kind == "points" and mk.part == "b"
    assert parse_marker("[find box]").box
    assert "twice" in marker_problem("[find find]")
    with pytest.raises(Exception):
        ureg.parse_units("find")  # a unit comment is never a find marker


def test_find_applies_to_a_statement():
    options, problems = scan_options("x = 1  #[find]\n#[find]\ny = 2\nz = 3\n")
    assert options[0].find and options[1].find and 2 not in options and problems == []
    _, problems = scan_options("#= a = b  #[find]\n")
    assert "`find` marks a top-level statement" in problems[0][1]


def test_find_in_a_body_marks_the_assignment_on_its_line():
    import ast

    from kilojoule._markers import found_assignments

    source = "for i in range(3):\n    a = i\n    b = 2*i  #[find]\n    #[find]\n    c = 3*i\n"
    options, problems = scan_options(source)
    assert options[0].find and options[0].find_rows == (3, 4) and problems == []
    found = found_assignments(ast.parse(source).body[0], options[0].find_rows)
    assert [ast.unparse(a.targets[0]) for a in found] == ["b", "c"]
    # a statement marked on its own line is itself
    node = ast.parse("x = 1").body[0]
    assert found_assignments(node, (1,)) == [node]


def test_find_in_a_body_gets_a_scaffold():
    version = student(
        md("# T"), md("## (a) Heat"),
        ran("%%kilojoule\nwhile True:\n    h = 5  #[find]\n    break", ("h", "W/m^2/K")))
    assert [(s.targets, s.units) for s in version.scaffolds] == [(["h"], ["W/m^2/K"])]
    assert not any("assigns nothing" in w for w in version.warnings)


def test_an_answer_the_kept_find_section_declares_unknown_still_gets_a_scaffold():
    version = student(
        md("# T"), code("#[student]\nq = Unknown('W')\nkj.Summary()"), md("## (a) Heat"),
        ran("%%kilojoule\nq = 5  #[find]", ("q", "W")))
    assert [(s.targets, s.units) for s in version.scaffolds] == [(["q"], ["W"])]
    # a placeholder in kept code is the scaffold, written by hand
    version = student(
        md("# T"), md("## (a) Heat"), code("%%kilojoule\n#[student]\nq = ...  # [W]"),
        ran("%%kilojoule\nq = 5  #[find]", ("q", "W")))
    assert version.scaffolds == []


def test_an_answer_with_no_saved_units_takes_its_find_sections_units():
    version = student(
        md("# T"), code("#[student]\nT_o = Unknown('degC')\nq = kj.Unknown('W')"), md("## (a) Outlet"),
        code("T_o, q = solve()  #[find]"))
    assert [(s.targets, s.units) for s in version.scaffolds] == [(["T_o", "q"], ["degC", "W"])]
    assert not any("no units saved" in w for w in version.warnings)
    # the Find section's units, as written, over pint's order
    version = student(
        md("# T"), code("#[student]\nU = Unknown('W/m^2/K')"), md("## (a) U"),
        ran("%%kilojoule\nU = 5  #[find]", ("U", "W/K/m**2")))
    assert version.scaffolds[0].units == ["W/m^2/K"]


def test_an_image_outside_the_solutions_folder_is_embedded(tmp_path):
    (tmp_path / "attachments").mkdir()
    (tmp_path / "attachments" / "pipe one.png").write_bytes(b"\x89PNG fake")
    folder = tmp_path / "Jupyter"
    folder.mkdir()
    source = folder / "T.ipynb"
    source.write_text(json.dumps(notebook(
        md("# T"), md("## Given\nA pipe.\n![pipe](../attachments/pipe%20one.png)\n"
                      "<img src=\"../attachments/pipe one.png\" width=200>"))))
    result = export_student(source)
    given = result.notebook["cells"][1]
    text = "".join(given["source"])
    assert "(attachment:pipe one.png)" in text and 'src="attachment:pipe one.png"' in text
    assert list(given["attachments"]["pipe one.png"]) == ["image/png"]
    assert not any("outside" in w for w in result.warnings) and result.files == []


def test_find_in_a_plain_code_cell_is_no_rubric_warning():
    built = build_rubric(notebook(md("# P"), md("## (a) A <!--[2]-->"), code("x = 1  #[find]")), "p.ipynb")
    assert not any("find" in w or "display options" in w for w in built.warnings)


def test_each_part_gets_a_scaffold_in_place_of_its_first_removed_code_cell():
    out, reports, warnings, _, scaffolds, _ = student(
        md("# Turbine") | {"id": "title"},
        md("## Given\nSteam"),
        code("#[student]\nimport kilojoule as kj"),
        md("## Solution"),
        md("### (a) Power"),
        code("%%kilojoule\nh[1] = 3000"),
        ran("%%kilojoule\nWdot_T = mdot*(h[1] - h[2])  #[5 find]\neta_T = 0.9  #[find]", ("Wdot_T", "MW"),
            ("eta_T", "")),
        md("### (b) Exit temperature"),
        md("<!--[student]-->\nUse the table."),
        ran("%%kilojoule\n#[find]\nT[2] = 300", ("T[2]", "degC")),
    )
    assert warnings == []
    assert sources(out) == [
        "# Turbine", "## Given\nSteam", "import kilojoule as kj", "### (a) Power",
        "%%kilojoule\nWdot_T = ...   # [MW]\neta_T = ...    # []",
        "### (b) Exit temperature", "Use the table.",
        "%%kilojoule\nT[2] = ...   # [degC]",
    ]
    assert [(s.part, s.index, s.replaces) for s in scaffolds] == [("a", 5, True), ("b", 9, True)]
    scaffold = out["cells"][4]
    assert scaffold["id"] == "find-a" and scaffold["outputs"] == [] and scaffold["metadata"] == {}


def test_a_part_with_no_removed_code_cell_gets_its_scaffold_after_its_last_kept_cell():
    out, _, _, _, scaffolds, _ = student(
        md("# T"), md("### (a) Power"), md("<!--[student]-->\nHint"), md("Discussion"),
        ran("#[student]\nx = 1\ny = 2  #[find]", ("y", "kW")),
        md("### (b) Next"),
    )
    # y's line is kept, so it gets no scaffold: the kept code assigns it
    assert scaffolds == [] and sources(out)[3] == "x = 1\ny = 2"
    out, _, _, _, scaffolds, _ = student(
        md("# T"), md("### (a) Power"), md("<!--[student]-->\nHint"),
        md("### (b) Next"),
    )
    assert scaffolds == []


def test_find_on_a_kept_line_warns_and_is_removed():
    out, _, warnings, _, _, _ = student(md("# T"), code("#[student]\nx = 1  #[find]\n#[find]\ny = 2"))
    assert sources(out)[1] == "x = 1\ny = 2"
    assert sum("`find` on a kept line" in w for w in warnings) == 2


def test_answers_before_any_part_and_a_moved_answer():
    out, _, warnings, _, scaffolds, _ = student(
        md("# T"), md("## Find\nthe power and the heat"),
        md("## Solution"),
        ran("%%kilojoule\nW = 5  #[find]", ("W", "kJ")),
        md("### (a) Heat"),
        ran("%%kilojoule\nQ = 3  #[2 find @b]\nR = 1  #[1 find @c]", ("Q", "kJ"), ("R", "kJ")),
        md("### (b) Later"),
        code("print('removed')"),
    )
    assert [(s.part, s.targets, s.index) for s in scaffolds] == [(None, ["W"], 3), ("a", ["R"], 5), ("b", ["Q"], 7)]
    assert any("`@c` files `R` under a part with no heading" in w for w in warnings)


def test_an_answer_without_saved_units_gets_no_unit_comment_and_a_warning():
    out, _, warnings, _, _, _ = student(md("# T"), md("### (a) A"), code("%%kilojoule\nx = 1  #[find]"))
    assert sources(out)[2] == "%%kilojoule\nx = ..."
    assert any("no units saved for `x`" in w for w in warnings)


def test_questions_keep_their_answers_apart():
    out, _, _, _, scaffolds, _ = student(
        md("# HW"), md("## Question 1\nFirst"), ran("a = 1  #[find]", ("a", "m")),
        md("## Question 2\nSecond"), md("### (a) Part"), ran("b = 1  #[find]", ("b", "s")),
    )
    assert [(s.part, s.targets, s.index) for s in scaffolds] == [(None, ["a"], 2), ("a", ["b"], 5)]


def test_the_report_lists_scaffolds(solution):
    nb = json.loads(solution.read_text())
    nb["cells"].insert(1, md("### (a) A"))
    nb["cells"].append(ran("%%kilojoule\nT_s = 1  #[find]", ("T_s", "degC")))
    solution.write_text(json.dumps(nb))
    result = export_student(solution, write=False)
    assert "add  scaffold for part (a) in place of cell 4: T_s" in result.report()


# ---------------------------------------------------------------- the file


@pytest.fixture
def solution(tmp_path):
    folder = tmp_path / "HW1"
    (folder / "attachments").mkdir(parents=True)
    (folder / "attachments" / "pan.png").write_bytes(b"png")
    (folder / "attachments" / "answer.png").write_bytes(b"secret")
    (folder / ".solution_hashes").write_text("{}")
    nb = notebook(
        md("# HW1\n![pan](attachments/pan.png)"),
        md("Solution sketch: ![a](attachments/answer.png)"),
        code("#[student locked]\nkj.check_solutions(['T_s'])"),
    )
    path = folder / "HW1.ipynb"
    path.write_text(json.dumps(nb, indent=1))
    return path


def test_export_writes_a_student_folder_with_the_files_kept_cells_use(solution):
    result = export_student(solution)
    out = solution.parent / "student" / "HW1.ipynb"
    assert result.written and result.path == out.resolve()
    assert (solution.parent / "student" / "attachments" / "pan.png").read_bytes() == b"png"
    assert not (solution.parent / "student" / "attachments" / "answer.png").exists()
    assert (solution.parent / "student" / ".solution_hashes").exists()
    nb = json.loads(out.read_text())
    assert nb["metadata"]["kilojoule"]["generated_by"] == "kilojoule.export_student"
    assert nb["metadata"]["kilojoule"]["generated_from"]["notebook"] == "HW1.ipynb"
    assert "HW1.ipynb" in result.report()


def test_export_replaces_its_own_unedited_output(solution):
    export_student(solution)
    assert export_student(solution).written


def test_export_refuses_a_copy_it_didnt_write_or_one_edited_since(solution):
    out = solution.parent / "student" / "HW1.ipynb"
    out.parent.mkdir()
    out.write_text(json.dumps(notebook(md("# CoCalc's copy"))))
    with pytest.raises(EditedByHandError, match="wasn't written by export_student"):
        export_student(solution)
    export_student(solution, overwrite=True)
    nb = json.loads(out.read_text())
    nb["cells"][0]["source"] = "# changed by hand"
    out.write_text(json.dumps(nb))
    with pytest.raises(EditedByHandError, match="edited after"):
        export_student(solution)


def test_a_dry_run_writes_nothing(solution):
    result = export_student(solution, write=False)
    assert not result.written and not (solution.parent / "student").exists()


def test_the_output_can_be_a_folder_or_a_file(solution, tmp_path):
    assert export_student(solution, output=tmp_path / "out").path == (tmp_path / "out" / "HW1.ipynb").resolve()
    assert export_student(solution, output=tmp_path / "x.ipynb").path == (tmp_path / "x.ipynb").resolve()
    with pytest.raises(ValueError, match="replace the solution"):
        export_student(solution, output=solution)


def test_the_hash_file_is_missing(solution):
    (solution.parent / ".solution_hashes").unlink()
    result = export_student(solution, write=False)
    assert any("no .solution_hashes" in w for w in result.warnings)


# ----------------------------------------------------- migrate: nbgrader


def grader(**flags):
    base = {"grade": False, "grade_id": "x", "locked": False, "schema_version": 3, "solution": False, "task": False}
    return {"nbgrader": base | flags}


def test_nbgrader_metadata_becomes_student_markers():
    nb = notebook(
        md("# HW1\nIntro"),
        code("Name = 'Jane Doe'"),
        code("Name = 'Instructor'", **grader(remove=True)),
        code("name_and_date(Name)", **grader(grade=True, locked=True, points=0)),
        code("%%kilojoule\n##### Given\nt = Quantity(5,'mm')"),
        code("%%kilojoule\nA = pi*D**2/4", **grader(remove=True)),
        md("### Summary of Results"),
        md("Locked note", **grader(locked=True)),
        md("## Question 2\nstatement", **grader(locked=True)),
        code(""),
    )
    changes = migrate_notebook(nb)
    assert sources(nb) == [
        "# HW1\nIntro",
        "#[student]\nName = 'Jane Doe'",
        "Name = 'Instructor'",
        "#[student locked]\nname_and_date(Name)",
        "%%kilojoule\n#[student]\n##### Given\nt = Quantity(5,'mm')",
        "%%kilojoule\nA = pi*D**2/4",
        "<!--[student]-->\n### Summary of Results",
        "<!--[student locked]-->\nLocked note",
        "## Question 2\nstatement",
        "",
    ]
    assert not any("nbgrader" in c["metadata"] for c in nb["cells"])
    assert {c.cell for c in changes} == {1, 2, 3, 4, 5, 6, 7, 8}
    out = student_notebook(nb)[0]
    assert sources(out) == ["# HW1\nIntro", "Name = 'Jane Doe'", "name_and_date(Name)",
                            "%%kilojoule\n##### Given\nt = Quantity(5,'mm')", "### Summary of Results",
                            "Locked note", "## Question 2\nstatement"]


def test_a_notebook_without_nbgrader_metadata_is_left_alone():
    nb = notebook(md("# T"), code("x = 1"))
    assert migrate_notebook(nb) == []
    assert sources(nb) == ["# T", "x = 1"]


def test_hidden_tests_keep_the_statements_outside_them():
    source = ("assert T[2] is not None\n\n### BEGIN HIDDEN TESTS\ncheck_solution('T[2]', T[2])\n"
              "### END HIDDEN TESTS\nprint('done')  # visible\n")
    nb = notebook(md("# T"), code(source, **grader(grade=True, locked=True)))
    migrate_notebook(nb)
    assert sources(nb)[1] == (
        "assert T[2] is not None  #[student locked]\n\n### BEGIN HIDDEN TESTS\ncheck_solution('T[2]', T[2])\n"
        "### END HIDDEN TESTS\n#[student locked]\nprint('done')  # visible\n"
    )
    assert sources(student_notebook(nb)[0])[1] == "assert T[2] is not None\n\nprint('done')  # visible"


def test_a_removed_statement_cell_is_left_for_hand_conversion():
    nb = notebook(md("# T"), md("## (d) Instructor-only part", **grader(remove=True)),
                  md("YOUR ANSWER HERE", **grader(grade=True, solution=True)),
                  md("A worked answer", **grader(grade=True, solution=True)))
    changes = migrate_notebook(nb)
    problems = {c.cell: c.problem for c in changes if c.problem}
    assert set(problems) == {1, 3}
    assert "part of the problem statement" in problems[1]
    assert "nbgrader" in nb["cells"][1]["metadata"] and "nbgrader" in nb["cells"][3]["metadata"]
    assert sources(nb)[2] == "<!--[student locked]-->\nYOUR ANSWER HERE"


def test_migrate_file_rewrites_metadata_in_the_notebooks_style(tmp_path):
    path = tmp_path / "hw.ipynb"
    nb = notebook(md("# T"), code("x = 1", **grader(remove=True)), code("y = 2", **grader(locked=True)))
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    changes = migrate_file(path, write=True)
    text = describe(path, changes)
    assert "metadata dropped; removed from the student version" in text
    assert "+#[student locked]" in text
    saved = json.loads(path.read_text())
    assert sources(saved)[2] == "#[student locked]\ny = 2"
    assert not any("nbgrader" in c["metadata"] for c in saved["cells"])
    assert path.read_text().startswith('{\n "cells": [\n  {')


def test_run_errors_students_see_or_only_this_run_sees_are_expected():
    from kilojoule.assignments import RunError

    name = RunError(3, "ValueError", "Update the Name variable before exporting", "name_and_date()")
    export = RunError(9, "RuntimeError", "Could not determine the current notebook's filename. This is ...",
                      "export_html()")
    other = RunError(4, "NameError", "name 'x' is not defined", "y = x")
    assert name.expected and export.expected and not other.expected
    assert "(expected: an export cell, run without an editor)" in str(export)


# ------------------------------------------------------------------ check cells


def checked(*cells):
    return student_notebook(notebook(*cells), checks="find")


SETUP = code("#[student]\nimport kilojoule as kj\nfrom kilojoule.symbols import *")


def test_a_locked_check_cell_follows_each_parts_scaffold():
    version = checked(
        md("# T"), SETUP, md("## (a) Heat"), ran("%%kilojoule\nq = 5  #[find]", ("q", "W")),
        md("## (b) States"), ran("%%kilojoule\nT[2] = 300  #[find]\nT['3'] = 400  #[find]", ("T[2]", "K"), ("T['3']", "K")))
    cells = version.notebook["cells"]
    texts = sources(version.notebook)
    at = [i for i, s in enumerate(texts) if "check_solutions" in s]
    assert [texts[i - 1].split("\n")[1] for i in at] == ["q = ...   # [W]", "T[2] = ...     # [K]"]
    assert texts[at[0]].endswith('kj.check_solutions(["q"])')
    assert texts[at[1]].endswith('kj.check_solutions(["T[2]", "T[\'3\']"])')
    assert cells[at[0]]["metadata"] == {"editable": False, "deletable": False}
    assert [(c.part, c.targets, c.after_scaffold) for c in version.checks] == [
        ("a", ["q"], True), ("b", ["T[2]", "T['3']"], True)]
    # no checks unless asked for
    plain = student(md("# T"), SETUP, md("## (a) Heat"), ran("%%kilojoule\nq = 5  #[find]", ("q", "W")))
    assert plain.checks == [] and not any("check_solutions" in s for s in sources(plain.notebook))


def test_a_check_cell_uses_the_notebooks_name_for_kilojoule():
    version = checked(md("# T"), code("#[student]\nimport kilojoule as thermo"), md("## (a) Heat"),
                      ran("%%kilojoule\nq = 5  #[find]", ("q", "W")))
    assert sources(version.notebook)[-1].endswith('thermo.check_solutions(["q"])')
    version = checked(md("# T"), md("## (a) Heat"), ran("%%kilojoule\nq = 5  #[find]", ("q", "W")))
    assert sources(version.notebook)[-1].endswith('from kilojoule import check_solutions\ncheck_solutions(["q"])')


def test_answers_kept_code_assigns_are_checked_after_it():
    version = checked(md("# T"), SETUP, md("## (a) Heat"),
                      code("%%kilojoule\n#[student]\nq = ...  # [W]"), ran("%%kilojoule\nq = 5  #[find]", ("q", "W")))
    texts = sources(version.notebook)
    assert version.scaffolds == []
    assert texts[-2] == "%%kilojoule\nq = ...  # [W]" and texts[-1].endswith('kj.check_solutions(["q"])')
    assert [(c.targets, c.after_scaffold) for c in version.checks] == [(["q"], False)]


def test_hand_written_checks_mean_none_are_added():
    version = checked(md("# T"), SETUP, md("## (a) Heat"), ran("%%kilojoule\nq = 5  #[find]", ("q", "W")),
                      code("#[student locked]\nkj.check_solutions(['q'])"))
    assert version.checks == []
    assert sum("check_solutions" in s for s in sources(version.notebook)) == 1
    assert any("no check cells were added" in w for w in version.warnings)


def test_check_cells_get_ids_like_scaffolds():
    cells = [dict(c, id=f"c{i}") for i, c in enumerate(
        [md("# T"), SETUP, md("## (a) Heat"), ran("%%kilojoule\nq = 5  #[find]", ("q", "W"))])]
    version = checked(*cells)
    assert [c.get("id") for c in version.notebook["cells"]][-2:] == ["find-a", "check-a"]
