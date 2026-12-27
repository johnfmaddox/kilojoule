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
    assert "kilojoule migrate" in str(raised.value)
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
    # each cell's old flag, then its old name (rule kilojoule-magic); the cell whose flag
    # couldn't be rewritten is renamed all the same
    assert [(c.cell, c.rule, c.problem is not None) for c in changes] == [
        (1, "repeat-flags", False), (1, "kilojoule-magic", False),
        (3, "repeat-flags", True), (3, "kilojoule-magic", False)]
    assert nb["cells"][0]["source"] == ["%%showcalc --repeat-n 2"]  # Markdown
    assert nb["cells"][1]["source"] == ["%%kilojoule\n", "for i in x:\n", "    y[i] = 1\n"]  # still a list of lines
    assert nb["cells"][3]["source"] == ["%%kilojoule -n 2\n", "x = ("]  # only its name changed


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
    expected = _notebook("%%kilojoule\nfor _ in range(2):\n    x = 1", "y = 2")
    written = _dumps(expected, split, step=step) + trailing
    assert path.read_bytes() == (written.replace("\n", "\r\n") if crlf else written).encode("utf-8")
    assert json.loads(path.read_bytes()) == expected


@pytest.mark.parametrize("dump", [
    lambda nb: json.dumps(nb),  # one line, non-ASCII escaped
    lambda nb: json.dumps(nb, indent=1).replace('\n   "metadata"', '\n"metadata"'),  # hand-edited lines
])
def test_only_the_changed_sources_are_rewritten(tmp_path, dump):
    """A notebook in a JSON style _style doesn't know keeps it"""
    nb = _notebook('%%showcalc -n 2\nx = 1', "y = 2")
    nb["cells"][0]["source"] = ["T in °C"]
    path = tmp_path / "nb.ipynb"
    path.write_text(dump(nb), encoding="utf-8")
    migrate_file(path, write=True)
    expected = _notebook("%%kilojoule\nfor _ in range(2):\n    x = 1", "y = 2")
    expected["cells"][0]["source"] = ["T in °C"]
    assert path.read_text(encoding="utf-8") == dump(expected)


def test_main_shows_a_diff_and_counts(tmp_path, capsys):
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps(_notebook('%%showcalc -r "i in x"\ny = i\n', "%%showcalc -n 2\nx = (")), encoding="utf-8")
    assert main([str(path)]) == 1  # a cell needs rewriting by hand
    out = capsys.readouterr().out
    assert "-%%showcalc -r \"i in x\"\n" in out and "+for i in x:\n" in out and "+    y = i\n" in out
    assert "cell 2: not changed (repeat-flags): the cell's code doesn't parse" in out
    assert out.rstrip().endswith("would change 1 of 1 notebook(s); 1 cell(s) need rewriting by hand")


# ---------------------------------------------------- template imports

from kilojoule.migrate import notebook_context, template_imports, gamma_column, humidair_object


def migrate_cells(*sources):
    nb = {"cells": [{"cell_type": "code", "source": s} for s in sources]}
    changes = migrate_notebook(nb)
    return [cell["source"] for cell in nb["cells"]], changes


@pytest.mark.parametrize("module, call", [
    ("templates.default", 'kj.setup("thermo", units="kSI")'),
    ("templates.kSI_C", 'kj.setup("thermo", units="kSI", T="degC")'),
    ("templates.USCS_R", 'kj.setup("thermo", units="USCS", T="degR")'),
    ("templates.humidair_USCS_F", 'kj.setup("humid air", units="USCS", T="degF")'),
    ("templates.ht", 'kj.setup("heat transfer")'),
    ("fluids", 'kj.setup("fluids")'),
    ("thermo", 'kj.setup("thermo", units="kSI")'),
])
def test_a_template_import_becomes_setup(module, call):
    # template-imports, then kj-namespace (D56)
    cells, _ = migrate_cells(f"from kilojoule.{module} import *  # Import library\nx = 1")
    lines = cells[0].split("\n")
    assert lines[:2] == ["import kilojoule as kj  # Import library", "from kilojoule.symbols import *"]
    assert lines[2] == call
    assert lines[-1] == "x = 1"


def test_names_the_template_gave_are_added_when_used():
    cells, _ = migrate_cells(
        "from kilojoule.fluids import *",
        "export_html()\nkilojoule.schemdraw.thermo.pipe.Pipe()",
    )
    assert cells[0].split("\n")[3:] == ["import kilojoule", "from kilojoule.solution_hash import export_html"]
    cells, _ = migrate_cells("from kilojoule.fluids import *\nfrom kilojoule.solution_hash import export_html",
                             "export_html()")
    assert "from kilojoule.solution_hash import export_html" == cells[0].split("\n")[-1]  # not twice
    cells, _ = migrate_cells("from kilojoule.templates.ht import *", "f = bisect(g, 0, 1)\nscipy.special.iv(0, 1)")
    assert cells[0].split("\n")[3:] == ["import scipy", "from scipy.optimize import bisect"]


def test_humid_air_object_is_created_and_used():
    cells, _ = migrate_cells(
        "from kilojoule.templates.humidair_USCS_F import *\npsych = humidair.psychrometric_chart()",
        "states.fix(1, humidair)\nh[1] = humidair.h(T=T[1], rel_hum=phi[1])\n# humidair.p = p\nw = water.h(T=T[1], x=0)",
    )
    assert cells[0].split("\n") == [
        "import kilojoule as kj",
        "from kilojoule.symbols import *",
        'kj.setup("humid air", units="USCS", T="degF")',
        "air = kj.humidair.Properties()",
        'water = kj.realfluid.Properties("Water")',
        "psych = air.psychrometric_chart()",
    ]
    assert cells[1] == ("kj.states.fix(1, air)\nh[1] = air.h(T=T[1], rel_hum=phi[1])\n"
                        "# humidair.p = p\nw = water.h(T=T[1], x=0)")


def test_humid_air_object_gets_another_name_if_air_is_taken():
    cells, _ = migrate_cells("from kilojoule.templates.humidair_default import *",
                             "air = idealgas.Properties('Air')\nhumidair.T(rel_hum=1, omega=omega[1])")
    assert "humid_air = kj.humidair.Properties()" in cells[0]
    assert cells[1].endswith("humid_air.T(rel_hum=1, omega=omega[1])")


def test_gamma_column_in_thermo_notebooks_only():
    cells, _ = migrate_cells("from kilojoule.templates.kSI import *",
                             "%%showcalc\nk['mix'] = c_p['mix']/c_v['mix']\nx = obj.k[1]")
    assert cells[1] == "%%kilojoule\ngamma['mix'] = c_p['mix']/c_v['mix']\nx = obj.k[1]"
    cells, _ = migrate_cells("from kilojoule.templates.humidair_default import *", "k[1] = 0.025")
    assert cells[1] == "k[1] = 0.025"  # conductivity there


def test_gamma_column_refuses_when_k_is_also_assigned():
    cells, changes = migrate_cells("from kilojoule.templates.default import *", "k = {}", "k['a'] = 1")
    assert cells[2] == "k['a'] = 1"
    assert any(c.problem and "assigns k" in c.problem for c in changes)


def test_two_templates_are_left_for_a_person():
    cells, changes = migrate_cells("from kilojoule.templates.default import *",
                                   "from kilojoule.templates.kSI_C import *")
    assert cells[0] == "from kilojoule.templates.default import *"
    assert changes[0].problem and "choose one setup()" in changes[0].problem


def test_migrating_twice_changes_nothing_more():
    cells, _ = migrate_cells("from kilojoule.templates.humidair_default import *", "states.fix(1, humidair)")
    again, changes = migrate_cells(*cells)
    assert again == cells and changes == []


def test_a_migrated_notebook_runs():
    cells, _ = migrate_cells("from kilojoule.templates.kSI_C import *",
                             "T[1] = Quantity(25, 'degC')\nk[1] = 1.4")
    namespace = {}
    try:
        for source in cells:
            exec(source, namespace)
        assert namespace["T"].shown_units == "degC"
        assert namespace["gamma"][1].magnitude == 1.4
    finally:
        import kilojoule

        kilojoule.params.reset(user_file=False)
        kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")


def test_only_the_first_template_import_becomes_setup():
    cells, _ = migrate_cells("from kilojoule.templates.default import *\nT[1] = Quantity(300, 'K')",
                             "x = 2",
                             "from kilojoule.templates.default import *\ny = T[1]")
    assert cells[0].startswith('import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup("thermo", units="kSI")')
    assert cells[2] == "y = T[1]"  # a second setup() would empty the table


def test_gamma_column_renames_k_named_in_strings():
    cells, changes = migrate_cells(
        "from kilojoule.templates.default import *",
        "check_solutions(\"T[2] k['mix'] mk[1]\".split(), prefix='HW6')",
        '%%showcalc\n"""Ratio\nk[1] is c_p/c_v"""\nk[1] = c_p[1]/c_v[1]')
    assert cells[1] == "kj.check_solutions(\"T[2] gamma['mix'] mk[1]\".split(), prefix='HW6')"
    assert cells[2] == '%%kilojoule\n"""Ratio\ngamma[1] is c_p/c_v"""\ngamma[1] = c_p[1]/c_v[1]'
    assert not [c for c in changes if c.problem]


# ------------------------------------------------------------ kj namespace


def test_the_star_import_becomes_the_two_lines_and_the_api_goes_through_kj():
    cells, changes = migrate_cells(
        'from kilojoule import *  # Import library\nsetup("thermo", units="kSI", T="degC")\n'
        'water = realfluid.Properties("Water")',
        '%%showcalc\n#= formulas.hilpert\nT[1] = Quantity(300, "K")\nstates.fix(1, water, T[1], x=0)\n'
        'Nu = formulas.hilpert(Re_D=2e4, Pr=0.7)\nSummary(namespace=globals(), show=True);',
    )
    assert cells[0].split("\n") == [
        "import kilojoule as kj  # Import library",
        "from kilojoule.symbols import *",
        'kj.setup("thermo", units="kSI", T="degC")',
        'water = kj.realfluid.Properties("Water")',
    ]
    # a #= line keeps formulas.NAME (D49); keywords and attributes stay
    assert cells[1] == ('%%kilojoule\n#= formulas.hilpert\nT[1] = Quantity(300, "K")\n'
                        'kj.states.fix(1, water, T[1], x=0)\nNu = kj.formulas.hilpert(Re_D=2e4, Pr=0.7)\n'
                        'kj.Summary(namespace=globals(), show=True);')
    assert {c.rule for c in changes} == {"kj-namespace", "kilojoule-magic"} and not [c for c in changes if c.problem]


def test_np_and_plt_are_imported_where_used():
    cells, _ = migrate_cells("from kilojoule import *", "x = np.linspace(0, 1)\nplt.plot(x, x)")
    assert cells[0].split("\n") == ["import kilojoule as kj", "from kilojoule.symbols import *",
                                    "import numpy as np", "import matplotlib.pyplot as plt"]
    cells, _ = migrate_cells("from kilojoule import *\nimport numpy as np", "x = np.zeros(2)")
    assert cells[0].count("import numpy as np") == 1


def test_ipythons_image_is_imported_where_used():
    # it was never kiloJoule's: there is no kj.Image
    cells, _ = migrate_cells("from kilojoule import *", 'Image("figure.png")\nSummary()')
    assert cells[0].split("\n") == ["import kilojoule as kj", "from kilojoule.symbols import *",
                                    "from IPython.display import Image"]
    assert cells[1] == 'Image("figure.png")\nkj.Summary()'
    cells, _ = migrate_cells("from kilojoule import *\nfrom IPython.display import Image", 'Image("figure.png")')
    assert cells[0].count("import Image") == 1 and cells[1] == 'Image("figure.png")'


def test_names_the_notebook_binds_itself_are_left_alone():
    cells, _ = migrate_cells("from kilojoule import *\nfrom kilojoule.solution_hash import name_and_date",
                             "states = [1, 2]\nname_and_date(Name)\nfor i in states:\n    print(i)\n"
                             "store_solutions()\nx = obj.states")
    assert cells[1] == ("states = [1, 2]\nname_and_date(Name)\nfor i in states:\n    print(i)\n"
                        "kj.store_solutions()\nx = obj.states")


def test_strings_and_comments_are_left_alone():
    cells, _ = migrate_cells("from kilojoule import *", '# setup(...) again\nprint("states and Summary")')
    assert cells[1] == '# setup(...) again\nprint("states and Summary")'


def test_a_name_that_is_gone_is_left_for_a_person():
    cells, changes = migrate_cells("from kilojoule import *", "f = moody_friction_factor(Re=Quantity(1e5, ''))")
    assert cells[1] == "f = moody_friction_factor(Re=Quantity(1e5, ''))"
    assert any(c.problem and "kj.formulas.moody_friction_factor" in c.problem for c in changes)


def test_a_notebook_that_binds_kj_is_left_for_a_person():
    cells, changes = migrate_cells("from kilojoule import *\nkj = 3")
    assert cells[0] == "from kilojoule import *\nkj = 3"
    assert changes[0].problem and "binds `kj`" in changes[0].problem


def test_a_second_star_import_goes():
    cells, _ = migrate_cells("from kilojoule import *\nsetup('thermo')", "from kilojoule import *\nx = 1")
    assert cells[1] == "x = 1"


def test_a_migrated_kj_notebook_runs_and_shows_the_same():
    import kilojoule
    from kilojoule.display import Calculations

    old = ["from kilojoule import *\nsetup('thermo', units='kSI', T='degC', quiet=True)\n"
           "water = realfluid.Properties('Water')",
           "T[1] = Quantity(25, 'degC')\nx[1] = 0\nstates.fix(1, water, T[1], x[1])\n"
           "h_1 = water.h(T=T[1], x=x[1])"]
    new, _ = migrate_cells(*old)
    try:
        namespace = {}
        exec(new[0], namespace)
        shown = Calculations(namespace=namespace, input_string=new[1]).cell_output
        assert namespace["kj"] is kilojoule and "setup" not in namespace
        assert r"\underset{ \mathrm{water} }{ h }" in shown and kilojoule.h[1] is not None
    finally:
        kilojoule.params.reset(user_file=False)
        kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")
