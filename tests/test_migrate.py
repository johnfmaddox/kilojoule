"""kilojoule.migrate: rewriting notebooks written for an older kilojoule"""

import json
from unittest import mock

import pytest

from kilojoule import display
from kilojoule.migrate import _dumps, indent_block, main, migrate_file, migrate_notebook, repeat_to_for

# ------------------------------------------------------------ repeat flags


@pytest.mark.parametrize(
    "magic, header",
    [
        ("""%%showcalc --repeat-for "i in 'N2 O2 Ar m'.split()\"""", "for i in 'N2 O2 Ar m'.split():"),
        ("""%%showcalc --repeat-for " i in ['N2', 'O2', 'Ar', 'm'] \"""", "for i in ['N2', 'O2', 'Ar', 'm']:"),
        ("""%%showcalc --repeat-for="i in comps\"""", "for i in comps:"),
        ("""%%showcalc -r 'i in range(3)'""", "for i in range(3):"),
        ("""%%showcalc --repeat-n 3""", "for _ in range(3):"),
        ("""%%showcalc -n 3""", "for _ in range(3):"),
    ],
)
def test_a_repeat_flag_becomes_a_for_loop(magic, header):
    assert repeat_to_for(f"{magic}\ny[i] = V[i]/V_m") == f"%%showcalc\n{header}\n    y[i] = V[i]/V_m"


def test_the_other_flags_stay():
    source = '%%showcalc -c --rubric sr --repeat-for "i in comps" --passes all\nx[i] = 1\n'
    assert repeat_to_for(source) == "%%showcalc -c --rubric sr --passes all\nfor i in comps:\n    x[i] = 1\n"


def test_a_cell_without_a_repeat_flag_is_left_alone():
    assert repeat_to_for("%%showcalc -c\nx = 1") is None
    assert repeat_to_for("x = 1  # --repeat-for") is None
    assert repeat_to_for("%%time\nx = 1") is None


def test_the_loop_body_keeps_its_strings_blank_lines_and_comments():
    source = (
        '%%showcalc --repeat-for "i in comps"\n'
        '"""Heading\n'
        'text at the margin\n'
        '"""\n'
        "\n"
        "# a comment\n"
        "y[i] = f(\n"
        "    x[i])\n"
        'label = f"""{i}\n'
        '{y[i]}"""\n'
    )
    assert repeat_to_for(source) == (
        "%%showcalc\n"
        "for i in comps:\n"
        '    """Heading\n'
        "text at the margin\n"  # inside the string: not indented
        '"""\n'
        "\n"
        "    # a comment\n"
        "    y[i] = f(\n"
        "        x[i])\n"
        '    label = f"""{i}\n'
        '{y[i]}"""\n'
    )


def test_an_empty_cell_gets_pass():
    assert repeat_to_for('%%showcalc -n 2\n') == "%%showcalc\nfor _ in range(2):\n    pass"


@pytest.mark.parametrize(
    "source, says",
    [
        ('%%showcalc --repeat-for "comps"\nx = 1', "isn't of the form"),
        ('%%showcalc --repeat-for "i in"\nx = 1', "isn't of the form"),
        ('%%showcalc --repeat-for "i+1 in x"\nx = 1', "doesn't make a valid for loop"),
        ('%%showcalc -n 2 --repeat-for "i in x"\nx = 1', "more than one repeat flag"),
        ('%%showcalc -n 2\nx = (', "doesn't parse"),
        ("%%showcalc --repeat-for\nx = 1", "has no value"),
    ],
)
def test_a_cell_that_cant_be_rewritten_says_why(source, says):
    with pytest.raises(ValueError, match=says):
        repeat_to_for(source)


def test_indent_block_leaves_continued_strings_alone():
    assert indent_block("s = '''a\nb'''\nt = 1") == "    s = '''a\nb'''\n    t = 1"


def test_a_migrated_cell_shows_its_loop():
    source = repeat_to_for('%%showcalc --repeat-for "i in comps"\ny[i] = V[i]/V_m')
    namespace = {"comps": ["a", "b"], "V": {"a": 2.0, "b": 6.0}, "V_m": 8.0, "y": {}}
    shown = []
    with mock.patch.object(display, "display", lambda obj, **kw: shown.append(obj.data)):
        display.Calculations(namespace=namespace, input_string=source.split("\n", 1)[1])
    assert namespace["y"] == {"a": 0.25, "b": 0.75}
    output = shown[-1].replace(" ", "")
    assert r"\qquadi\in\mathrm{comps}" in output and "{y}_{a}&=" in output and "{y}_{b}&=" in output


# ------------------------------------------------- the removed flags say so


def test_calculations_refuses_the_removed_arguments():
    with pytest.raises(TypeError, match="was removed: write a for loop"):
        display.Calculations(namespace={}, input_string="x = 1", repeat_for="i in range(2)")


@pytest.mark.parametrize("line", ['--repeat-for "i in comps"', "-n 3", "-c -r 'i in x'"])
def test_the_magic_refuses_the_removed_flags(line):
    from IPython.core.error import UsageError

    from kilojoule.magics import _refuse_repeat_flags

    with pytest.raises(UsageError, match="was removed: write the loop in the cell") as raised:
        _refuse_repeat_flags(line)
    assert "kilojoule.migrate" in str(raised.value)
    _refuse_repeat_flags("-c --passes 3")  # anything else is for the magic's parser


# ---------------------------------------------------------------- notebooks


def _notebook(*sources, as_lists=True):
    cells = [{"cell_type": "markdown", "metadata": {}, "source": ["%%showcalc --repeat-n 2"]}]
    for source in sources:
        lines = source.splitlines(keepends=True) if as_lists else source
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines})
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def test_migrate_notebook_rewrites_code_cells_only():
    nb = _notebook('%%showcalc --repeat-for "i in x"\ny[i] = 1\n', "z = 2", '%%showcalc -n 2\nx = (')
    changes = migrate_notebook(nb)
    assert [(c.cell, c.after is not None, c.problem is not None) for c in changes] == [(1, True, False), (3, False, True)]
    assert nb["cells"][0]["source"] == ["%%showcalc --repeat-n 2"]  # Markdown
    assert nb["cells"][1]["source"] == ["%%showcalc\n", "for i in x:\n", "    y[i] = 1\n"]  # still a list of lines
    assert nb["cells"][3]["source"] == ["%%showcalc -n 2\n", "x = ("]  # unchanged


@pytest.mark.parametrize("split, step, trailing, crlf", [(True, 1, "", False), (False, 1, "\n", False), (False, 2, "\n", True)])
def test_a_notebook_is_saved_as_it_was_written(tmp_path, split, step, trailing, crlf):
    nb = _notebook('%%showcalc -n 2\nx = 1', "y = 2")
    text = _dumps(nb, split, step=step) + trailing
    path = tmp_path / "nb.ipynb"
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    before = path.read_bytes()
    migrate_file(path)
    assert path.read_bytes() == before  # without write, nothing changes
    migrate_file(path, write=True)
    expected = _notebook("%%showcalc\nfor _ in range(2):\n    x = 1", "y = 2")
    written = _dumps(expected, split, step=step) + trailing
    assert path.read_bytes() == (written.replace("\n", "\r\n") if crlf else written).encode("utf-8")
    assert json.loads(path.read_bytes()) == expected


def test_main_shows_a_diff_and_counts(tmp_path, capsys):
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps(_notebook('%%showcalc -r "i in x"\ny = i\n', "%%showcalc -n 2\nx = (")), encoding="utf-8")
    assert main([str(path)]) == 1  # a cell needs rewriting by hand
    out = capsys.readouterr().out
    assert "-%%showcalc -r \"i in x\"\n" in out and "+for i in x:\n" in out and "+    y = i\n" in out
    assert "cell 2: not changed (repeat-flags): the cell's code doesn't parse" in out
    assert out.rstrip().endswith("would change 1 of 1 notebook(s); 1 cell(s) need rewriting by hand")
