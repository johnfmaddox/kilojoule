"""Tests for the cell magic's names: ``%%kilojoule``, its
short form ``%%kj``, and ``%%showcalc``, the name until kiloJoule 0.7.0,
which still works and warns. Everything that reads a cell's first line
takes all three (``kilojoule._magic``), and the migrate rule
``kilojoule-magic`` rewrites the old one."""

import json
import warnings

import pytest

from kilojoule import _magic, formulas, migrate, snippets
from kilojoule._showcalc import unknowns
from kilojoule.common import KilojouleDeprecationWarning


# ------------------------------------------------------------------- names


def test_the_three_names():
    assert _magic.NAMES == ("kilojoule", "kj", "showcalc")
    assert _magic.CELL == "%%kilojoule"


@pytest.mark.parametrize("source, name", [
    ("%%kilojoule\nx = 1", "kilojoule"),
    ("%%kj --solve\nx = 1", "kj"),
    ("%%showcalc -c\nx = 1", "showcalc"),
    ("\n  %%kj\nx = 1", "kj"),  # blank space before it, as IPython allows
    ("%%kilojoule", "kilojoule"),  # a cell with only its magic line
    ("%%kjx\nx = 1", None),  # another magic whose name starts the same
    ("%%kilojoules\nx = 1", None),
    ("%%time\nx = 1", None),
    ("x = 1\n%%kj", None),  # not the first line
    ("%kj x = 1", None),  # a line magic isn't a kiloJoule cell
    ("", None),
])
def test_a_cell_is_kiloJoules_under_any_of_its_names(source, name):
    assert _magic.cell_name(source) == name
    assert _magic.is_cell(source) is (name is not None)


def test_the_body_is_the_cell_without_its_magic_line():
    assert _magic.body("%%kj --solve\nx = 1\ny = 2\n") == "x = 1\ny = 2\n"
    assert _magic.body("%%showcalc\nx = 1") == "x = 1"
    assert _magic.body("x = 1\ny = 2") == "x = 1\ny = 2"  # not a kiloJoule cell: as it is
    assert _magic.is_magic_line("%%kilojoule --solve numeric") and not _magic.is_magic_line("%%timeit")


# ------------------------------------------------------------------ magics


@pytest.fixture
def shell():
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    from kilojoule.magics import KilojouleMagics

    shell = InteractiveShell.instance()
    shell.register_magics(KilojouleMagics)
    with capture_output():
        shell.run_cell("import kilojoule as kj\nfrom kilojoule.units import Quantity\n"
                       "a = Quantity(2, 'm')").raise_error()
    yield shell
    unknowns.reset()
    InteractiveShell.clear_instance()


def _run(shell, code):
    """Run a cell: its Markdown output, and the warnings it gave"""
    from IPython.utils.capture import capture_output

    with warnings.catch_warnings(record=True) as caught, capture_output() as captured:
        warnings.simplefilter("always")
        shell.run_cell(code).raise_error()
    return "".join(output.data.get("text/markdown", "") for output in captured.outputs), caught


@pytest.mark.parametrize("magic", ["%%kilojoule", "%%kj"])
def test_the_name_and_its_short_form_do_the_same(shell, magic):
    shown, caught = _run(shell, f"{magic}\nb = 3*a\n")
    assert shell.user_ns["b"].to("m").magnitude == 6
    assert "b &= " in shown and "6\\ \\mathrm{m}" in shown
    assert not [w for w in caught if issubclass(w.category, KilojouleDeprecationWarning)]


def test_the_two_names_show_the_same_thing(shell):
    assert _run(shell, "%%kilojoule\nb = 3*a\n")[0] == _run(shell, "%%kj\nb = 3*a\n")[0]


def test_the_old_name_still_works_and_warns(shell):
    new, _ = _run(shell, "%%kilojoule\nb = 3*a\n")
    shown, caught = _run(shell, "%%showcalc\nb = 3*a\n")
    assert shown == new and shell.user_ns["b"].to("m").magnitude == 6
    warned, = [w for w in caught if issubclass(w.category, KilojouleDeprecationWarning)]
    message = str(warned.message)
    assert "%%showcalc is now %%kilojoule" in message and "%%kj" in message
    assert "kilojoule migrate" in message and "1.0" in message
    # it points at the cell's first line, where the name is
    assert (warned.filename, warned.lineno) == ("%%showcalc", 1)
    # and comes once a session: not for the next old cell, nor for a line
    for again in ("%%showcalc\nb = 3*a\n", "%showcalc b = 3*a"):
        shown, caught = _run(shell, again)
        assert "b &= " in shown
        assert not [w for w in caught if issubclass(w.category, KilojouleDeprecationWarning)]


@pytest.mark.parametrize("magic, warns", [("%kilojoule", False), ("%kj", False), ("%showcalc", True)])
def test_the_line_magic_has_the_same_names(shell, magic, warns):
    _, caught = _run(shell, f"{magic} c = 4*a")
    assert shell.user_ns["c"].to("m").magnitude == 8
    old = [str(w.message) for w in caught if issubclass(w.category, KilojouleDeprecationWarning)]
    assert bool(old) is warns
    if warns:
        assert "%showcalc is now %kilojoule" in old[0] and "%%showcalc" not in old[0]


@pytest.mark.parametrize("name", _magic.NAMES)
def test_each_name_takes_the_flags(name):
    from IPython.core.magic_arguments import parse_argstring

    from kilojoule.magics import KilojouleMagics

    args = parse_argstring(getattr(KilojouleMagics, name), "--solve numeric --passes all -c")
    assert (args.solve, args.passes, args.comments) == ("numeric", "all", True)
    # its usage message names the magic as it was written
    assert f"%{name} " in getattr(KilojouleMagics, name).__doc__


@pytest.mark.parametrize("name", _magic.NAMES)
def test_a_removed_flag_is_refused_under_the_name_written(shell, name):
    from IPython.core.error import UsageError

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(UsageError, match=f"%%{name} -n was removed"):
            shell.run_cell_magic(name, "-n 2", "b = 1\n")


def test_the_class_keeps_its_old_name_too():
    # older notebooks register the magic themselves: from kilojoule.magics import ShowCalcMagics
    from kilojoule.magics import KilojouleMagics, ShowCalcMagics

    assert ShowCalcMagics is KilojouleMagics


def test_a_magic_named_kj_leaves_the_name_kj_alone(shell):
    # `import kilojoule as kj` is in every notebook: its lines stay Python
    from IPython.utils.capture import capture_output

    with capture_output():
        assert shell.run_cell("kj.params['solver.enabled']").result is False
        assert shell.run_cell("kj").result.__name__ == "kilojoule"
        shell.run_cell("kj_saved = kj\nkj = 5").raise_error()
        assert shell.user_ns["kj"] == 5
        shell.run_cell("kj = kj_saved").raise_error()


# ----------------------------------------------------------------- migrate


def test_the_rule_renames_the_cell_magic_and_keeps_the_rest():
    assert migrate.kilojoule_magic("%%showcalc --solve numeric\nh = c_p*(T_2 - T_1)\n") == \
        "%%kilojoule --solve numeric\nh = c_p*(T_2 - T_1)\n"
    assert migrate.kilojoule_magic("%%showcalc") == "%%kilojoule"
    assert migrate.kilojoule_magic("\n  %%showcalc -c\nx = 1") == "\n  %%kilojoule -c\nx = 1"


def test_the_rule_renames_the_line_magic():
    assert migrate.kilojoule_magic("x = 1\n%showcalc y = 2*x\nz = 3") == "x = 1\n%kilojoule y = 2*x\nz = 3"
    assert migrate.kilojoule_magic("for i in r:\n    %showcalc y = i") == "for i in r:\n    %kilojoule y = i"


@pytest.mark.parametrize("source", [
    "%%kilojoule\nx = 1",
    "%%kj --solve\nx = 1",
    "x = 1",
    "%%time\nx = 1",
    "%%showcalcs\nx = 1",  # another name
    'text = "%%showcalc is the old name"',  # in a string, not a magic
    "x = 1\n# %%showcalc was here",  # in a comment
    "x = 1\n%%showcalc\ny = 2",  # not the cell's first line: not a cell magic
    "y = x %showcalc",  # the modulo operator
])
def test_the_rule_leaves_everything_else(source):
    assert migrate.kilojoule_magic(source) is None


def _notebook(*sources):
    return {"cells": [{"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True),
                       "outputs": [], "execution_count": None} for source in sources],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def test_a_notebook_is_renamed_in_one_pass_and_a_second_changes_nothing():
    nb = _notebook("import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup('thermo')",
                   "%%showcalc\nx = 1\n", '%%showcalc --repeat-for "i in comps"\ny[i] = 1\n', "%%kj\nz = 2\n")
    changes = migrate.migrate_notebook(nb)
    assert [(c.cell, c.rule) for c in changes] == [(1, "kilojoule-magic"), (2, "repeat-flags"), (2, "kilojoule-magic")]
    assert not any(c.problem for c in changes)
    assert "".join(nb["cells"][1]["source"]) == "%%kilojoule\nx = 1\n"
    # the old flag and the old name, both rewritten
    assert "".join(nb["cells"][2]["source"]) == "%%kilojoule\nfor i in comps:\n    y[i] = 1\n"
    assert "".join(nb["cells"][3]["source"]) == "%%kj\nz = 2\n"
    assert migrate.migrate_notebook(nb) == []


def test_the_old_flags_are_rewritten_under_any_name():
    assert migrate.repeat_to_for("%%kilojoule -n 2\nx = 1") == "%%kilojoule\nfor _ in range(2):\n    x = 1"
    assert migrate.repeat_to_for("%%kj -c -n 2\nx = 1") == "%%kj -c\nfor _ in range(2):\n    x = 1"
    assert migrate.repeat_to_for("%%time -n 2\nx = 1") is None


def test_the_command_renames_a_file(tmp_path, capsys):
    path = tmp_path / "old.ipynb"
    path.write_text(json.dumps(_notebook("%%showcalc\nx = 1\n", "%showcalc y = 2\n")), encoding="utf-8")
    assert migrate.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "-%%showcalc\n" in out and "+%%kilojoule\n" in out and "kilojoule-magic" in out
    assert "%%showcalc" in path.read_text(encoding="utf-8")  # nothing written without --write
    assert migrate.main(["--write", str(path)]) == 0
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    assert ["".join(c["source"]) for c in cells] == ["%%kilojoule\nx = 1\n", "%kilojoule y = 2\n"]


# ---------------------------------------------- what reads a cell's first line


@pytest.mark.parametrize("name", _magic.NAMES)
def test_the_rubric_reads_a_cell_under_any_name(name):
    from kilojoule.rubric._notebook import build_rubric

    # a marked line with no label of its own gets its equation only from a kiloJoule cell
    def built(first_line):
        cells = [{"cell_type": "markdown", "metadata": {}, "source": "# Problem\n\n## (a) Work"},
                 {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                  "source": f"{first_line}W = F*d  #[3]\n"}]
        return build_rubric({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}, "p.ipynb")

    kilojoule_cell, plain = built(f"%%{name}\n"), built("")
    blank = "only %%kilojoule cells put equations in the rubric"
    assert any(blank in w for w in plain.warnings)
    assert not any(blank in w for w in kilojoule_cell.warnings)


def test_a_snippet_of_your_own_can_use_the_short_name():
    from kilojoule.snippets import Snippet

    assert Snippet(id="mine", name="Mine", code="%%kj --solve\nx == 1").magic
    assert Snippet(id="mine", name="Mine", code="%%kilojoule\nx = 1").magic
    assert not Snippet(id="mine", name="Mine", code="x = 1").magic
    # a library snippet that is a kiloJoule cell says so with the name, not the short form
    assert snippets.get("solve_equations").code.startswith("%%kilojoule")


def test_at_the_cursor_a_snippet_loses_its_magic_line_under_any_name(monkeypatch):
    from kilojoule import editor

    class Fake:
        def cells(self, have, example=False):
            return ["%%kj --solve\nx == 1", "%%showcalc\ny = 2", "%%kilojoule\nz = 3", "w = 4"]

    monkeypatch.setattr(snippets, "get", lambda id: Fake())
    made = editor._insert_snippet(None, "mine", cells=["import kilojoule as kj"], cursor=True)
    assert made["cells"][0]["text"] == "x == 1\n\ny = 2\n\nz = 3\n\nw = 4"


def test_a_formulas_code_for_a_kilojoule_cell():
    lines = formulas.hilpert.code(style="kilojoule").splitlines()
    assert lines[0].startswith("'Hilpert")  # a string, which the cell shows as text
    with pytest.raises(ValueError, match="'python' or 'kilojoule'"):
        formulas.hilpert.code(style="showcalc")
