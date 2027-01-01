"""Tests for the cell magic's flags: each has a setting that says the same
for every cell, and wins over it. And for the deprecated ones:
``--comments`` (``-c``), whose text a string in the cell shows, and
``--passes``, which a loop's own ``#[passes=N]`` replaces. Both still work
and warn until kiloJoule 1.0,
and the migrate rules ``comments-flag`` and ``passes-flag`` rewrite the
cells that use them."""

import warnings
from unittest import mock

import pytest

from kilojoule import _magic, display, migrate
from kilojoule._showcalc import unknowns
from kilojoule.common import KilojouleDeprecationWarning


# ------------------------------------------------------------------ magics


@pytest.fixture
def shell():
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    from kilojoule.magics import KilojouleMagics

    shell = InteractiveShell.instance()
    shell.register_magics(KilojouleMagics)
    with capture_output():
        shell.run_cell("a = 2").raise_error()
    yield shell
    unknowns.reset()
    InteractiveShell.clear_instance()


def _run(shell, code):
    """Run a cell: its Markdown output, and its deprecation warnings"""
    from IPython.utils.capture import capture_output

    with warnings.catch_warnings(record=True) as caught, capture_output() as captured:
        warnings.simplefilter("always")
        shell.run_cell(code).raise_error()
    shown = "".join(output.data.get("text/markdown", "") for output in captured.outputs)
    return shown, [w for w in caught if issubclass(w.category, KilojouleDeprecationWarning)]


COMMENTED = "# The **doubled** value\nb = 2*a\n"
LOOP = "for i in range(9):\n    b = i*a\n"


def test_a_cell_without_the_flags_doesnt_warn_or_show_its_comments(shell):
    shown, warned = _run(shell, f"%%kilojoule\n{COMMENTED}")
    assert "b &=" in shown and "doubled" not in shown
    assert not warned


@pytest.mark.parametrize("flag", ["-c", "--comments", "--comm", "-cP"])
def test_the_comments_flag_still_works_and_warns(shell, flag):
    shown, (warned,) = _run(shell, f"%%kilojoule {flag}\n{COMMENTED}")
    assert shown.startswith(" The **doubled** value\n\n") and "b &=" in shown
    message = str(warned.message)
    assert "%%kilojoule --comments (-c) is deprecated" in message and "1.0" in message
    # what to write instead, and the tool that writes it
    assert "as a string in the cell" in message and "kilojoule migrate" in message
    # it points at the cell's first line, where the flag is
    assert (warned.filename, warned.lineno) == ("%%kilojoule", 1)


def test_a_string_shows_what_the_comment_did(shell):
    with_flag, _ = _run(shell, f"%%kilojoule -c\n{COMMENTED}")
    as_string, warned = _run(shell, '%%kilojoule\n"The **doubled** value"\nb = 2*a\n')
    assert as_string == with_flag.lstrip() and not warned  # less the space after the comment's #


def test_no_comments_warns_too(shell):
    shown, (warned,) = _run(shell, f"%%kilojoule -C\n{COMMENTED}")
    assert "doubled" not in shown
    message = str(warned.message)
    assert "--no-comments (-C) is deprecated" in message and "take it out" in message


def test_the_passes_flag_still_works_and_warns(shell):
    default, _ = _run(shell, f"%%kilojoule\n{LOOP}")
    shown, (warned,) = _run(shell, f"%%kilojoule --passes 3\n{LOOP}")
    assert shown != default and shown.count("\\\\") < default.count("\\\\")  # fewer passes' lines
    message = str(warned.message)
    assert "%%kilojoule --passes is deprecated" in message and "1.0" in message
    # what a loop in the cell does, and the marker that replaces the flag
    assert "`for` or `while` loop written in the cell" in message and "a line for each pass" in message
    assert "#[passes=3] at the end of the loop's `for` or `while` line" in message
    assert "kilojoule migrate" in message
    marked, warned = _run(shell, "%%kilojoule\n" + LOOP.replace(":\n", ":  #[passes=3]\n", 1))
    assert marked == shown and not warned


def test_each_flag_gets_its_own_warning_under_the_name_written(shell):
    _, warned = _run(shell, f"%%kj -c --passes all\n{LOOP}")
    first, second = (str(w.message) for w in warned)
    assert first.startswith("%%kj --comments (-c)") and second.startswith("%%kj --passes")
    assert "#[passes=all]" in second
    assert {w.filename for w in warned} == {"%%kj"}


@pytest.mark.parametrize("name", _magic.NAMES)
def test_the_help_leaves_the_deprecated_flags_out(name):
    from kilojoule.magics import KilojouleMagics

    usage = getattr(KilojouleMagics, name).__doc__.split("::")[1].split("\n\n")[1:3]
    usage = "\n".join(usage)
    assert "--strict" in usage and "--solve" in usage
    for flag in ("--comments", "--no-comments", "--passes", "-c", "-C"):
        assert flag not in usage.split()


#: each flag, as it's written with what it says, and the setting that says it for every cell
FLAGS = [
    ("--solve", "solver.enabled"), ("--no-solve", "solver.enabled"), ("--solve", "solver.method"),
    ("--fit", "solver.fit"), ("--no-fit", "solver.fit"),
    ("--strict", "display.strict"), ("--no-strict", "display.strict"),
    ("--show", "display.show"), ("--symbolic", "display.symbolic"), ("--numeric", "display.numeric"),
    ("--result", "display.result"), ("--progression", "display.numeric"), ("--no-progression", "display.numeric"),
    ("--uncertainty", "uncertainty.track"), ("--no-uncertainty", "uncertainty.track"),
    ("--uncertainty", "uncertainty.slow"), ("--uncertainty", "display.uncertainty"),
    ("--uncertainty", "display.uncertainty_form"), ("--correlations", "uncertainty.correlations"),
    ("--check-uncertainty", "uncertainty.check"),
    ("--digit-style", "display.digit_style"), ("--rubric", "display.rubric"),
    ("--traceback", "display.traceback"), ("--no-traceback", "display.traceback"),
    ("--verbose", "display.verbose"), ("--no-verbose", "display.verbose"),
    ("--incompressible", "devices.incompressible"), ("--no-incompressible", "devices.incompressible"),
    ("--unit-vectors", "display.vector_values"), ("--no-unit-vectors", "display.vector_values"),
]


def _flags():
    """The cell magic's long flags that aren't deprecated: name -> action"""
    from argparse import SUPPRESS

    from kilojoule.magics import KilojouleMagics

    return {name: action for action in KilojouleMagics.kilojoule.parser._actions if action.help != SUPPRESS
            for name in action.option_strings if name.startswith("--")}


def test_every_flag_has_a_setting():
    assert set(_flags()) == {flag for flag, _ in FLAGS}, "a flag needs a setting that says the same for every cell"


@pytest.mark.parametrize("flag, key", FLAGS)
def test_a_flag_and_its_setting_name_each_other(flag, key):
    from pathlib import Path

    from kilojoule import params

    def words(text):
        return text.replace(",", " ").replace(";", " ").replace("`", " ").split()

    assert key in words(_flags()[flag].help)
    assert flag in words(params._parameters[key].doc)
    docs = (Path(__file__).parent.parent / "docs" / "calculations.md").read_text(encoding="utf-8")
    rows = [line for line in docs.split("\n") if line.startswith(("| `-",))]
    assert any(flag in words(row) and key in words(row) for row in rows), "docs/calculations.md, Flags"


def test_a_switch_goes_both_ways():
    """A flag that only turns something on can't turn off what a setting turned on"""
    flags = _flags()
    for name, action in flags.items():
        if action.nargs == 0 and not name.startswith("--no-"):
            assert f"--no-{name[2:]}" in flags, name
        assert action.default is None, f"{name}: None is what leaves it to the setting"


@pytest.fixture
def settings():
    from kilojoule import params

    yield params
    params.reset(user_file=False)


@pytest.mark.parametrize("setting, flag, strict", [
    (False, "", False), (False, "--strict", True), (True, "", True), (True, "--no-strict", False),
    (True, "--solve", False), (True, "--strict --solve", True)])
def test_strict_for_a_notebook_or_a_cell(shell, settings, setting, flag, strict):
    settings["display.strict"] = setting
    cell = f"%%kilojoule {flag}\nstrict_y = 2*strict_x\n"
    if strict:
        with pytest.raises(NameError, match="strict_x"):
            _run(shell, cell)
    else:
        assert "Unknowns" in _run(shell, cell)[0]


@pytest.mark.parametrize("setting, flag, unit", [
    ("column", "", False), ("column", "--unit-vectors", True),
    ("unit vectors", "", True), ("unit vectors", "--no-unit-vectors", False)])
def test_unit_vectors_for_a_notebook_or_a_cell(shell, settings, setting, flag, unit):
    settings["display.vector_values"] = setting
    shell.run_cell("import kilojoule as kj").raise_error()
    shown, _ = _run(shell, f"%%kilojoule {flag}\nF_unit = kj.vector([3.0, 4.0], 'kN')\n")
    assert ("\\mathbf{i}" in shown) is unit
    assert ("pmatrix" in shown) is not unit
    assert settings["display.vector_values"] == setting  # the flag is for its cell only


def test_a_plain_solve_isnt_strict(settings):
    import kilojoule as kj

    settings["display.strict"] = True
    with mock.patch.object(display, "display", lambda obj, **kw: None):
        found = kj.solve("2*strict_z = 6")
    assert float(found["strict_z"]) == pytest.approx(3)


@pytest.mark.parametrize("setting, flag, shown", [
    (False, "", False), (False, "--verbose", True), (False, "-v", True), (True, "", True),
    (True, "--no-verbose", False), (True, "-V", False), (True, "--not-verbose", False)])
def test_verbose_for_a_notebook_or_a_cell(settings, setting, flag, shown):
    from kilojoule import magics

    settings["display.verbose"] = setting
    with mock.patch("kilojoule.display._calculations.debug_logging") as logging:
        logging.return_value.__exit__ = lambda *error: False
        with mock.patch.object(display, "display", lambda obj, **kw: None):
            magics.KilojouleMagics(shell=None)._run("kilojoule", flag, "b = 2*a", {"a": 2})
    assert logging.call_args_list[0].args == (shown,)


@pytest.mark.parametrize("setting, flag, numbers", [
    ("factors", "", True), ("factors", "-P", False), ("hide", "", False), ("hide", "-p", True),
    ("hide", "--progression", True), ("hide", "--progression --show sr", False), ("values", "-p", True)])
def test_the_numbers_for_a_notebook_or_a_cell(shell, settings, setting, flag, numbers):
    settings["display.numeric"] = setting
    shown, _ = _run(shell, f"%%kilojoule {flag}\nb = 7*a + 3*a\n")
    assert (shown.count("=") == 3) is numbers, shown


def test_migrate_knows_the_magics_flags():
    """`migrate` reads a magic line without IPython, so it has its own list"""
    from kilojoule.magics import KilojouleMagics

    actions = KilojouleMagics.kilojoule.parser._actions
    names = [name for action in actions for name in action.option_strings]
    assert set(migrate.MAGIC_LONG_FLAGS) == {n for n in names if n.startswith("--")}
    assert set(migrate.MAGIC_SHORT_FLAGS) == {n[1:] for n in names if not n.startswith("--")}


# ------------------------------------------------ the rule ``comments-flag``


def _shown(body, **options):
    """The lines a cell's code shows, without the blank space around each:
    a comment's text has the space after its ``#``, which Markdown drops"""
    namespace = {"a": 2}
    with mock.patch.object(display, "display", lambda obj, **kw: None):
        calc = display.Calculations(namespace=namespace, input_string=body, **options)
    unknowns.reset()
    return [line.strip() for line in calc.cell_output.split("\n")]


def test_a_comment_becomes_a_string():
    assert migrate.comments_to_strings("%%kilojoule -c\n# The doubled value\nb = 2*a\n") == (
        '%%kilojoule\n"The doubled value"\nb = 2*a\n')


def test_comment_lines_together_become_one_string():
    source = "%%kilojoule --comments\n# First line\n#  and its second\n#\n# Another paragraph\nb = 2*a\n"
    assert migrate.comments_to_strings(source) == (
        '%%kilojoule\n"""\nFirst line\n and its second\n\nAnother paragraph\n"""\nb = 2*a\n')


@pytest.mark.parametrize(
    "comment, string",
    [
        (r"# Mass flow rate, $\dot{m}$", r'r"Mass flow rate, $\dot{m}$"'),  # a backslash: a raw string
        ('# the "wet" side', "'the \"wet\" side'"),
        ("# it's the \"wet\" side", '"""it\'s the "wet" side"""'),
        ("#no space", '"no space"'),
        ("# ends with a backslash \\", "'ends with a backslash \\\\'"),
    ],
)
def test_the_string_holds_the_comments_text(comment, string):
    rewritten = migrate.comments_to_strings(f"%%kilojoule -c\n{comment}\nb = 2*a\n")
    assert rewritten == f"%%kilojoule\n{string}\nb = 2*a\n"
    assert _shown(rewritten.split("\n", 1)[1], comments=False) == _shown(f"{comment}\nb = 2*a\n", comments=True)


def test_a_comment_ending_a_line_goes_below_it():
    assert migrate.comments_to_strings("%%kilojoule -c\nb = 2*a  # doubled\nc = b\n") == (
        '%%kilojoule\nb = 2*a\n"doubled"\nc = b\n')


def test_comments_the_flag_never_showed_stay_comments():
    source = (
        "%%kilojoule -c\n"
        "b = ...  # [m]\n"  # a placeholder's units
        "#[3 box] Its value\n"  # a marker
        "b = 2*a  #[hide]\n"
        "#= c = b + a\n"  # an equation shown
        "for i in range(2):\n"
        "    # in a loop's body\n"
        "    c = i*a  # there too\n"
        "d = (a +  # inside a statement\n"
        "     b)\n"
    )
    assert migrate.comments_to_strings(source) == source.replace(" -c", "")


def test_a_marker_above_a_comment_still_applies_to_its_statement():
    source = ("%%kilojoule -c\n#[3 box] Doubled\n# Now double it\nb = 2*a\n\n#[hide]\n# and hide this\nc = b\n"
              "# Two lines,\n# then a marker\n#[find eq:d]\nd = c  #[find]\n")
    rewritten = migrate.comments_to_strings(source)
    # each marker goes below the string, directly above its statement
    assert rewritten == (
        '%%kilojoule\n"Now double it"\n#[3 box] Doubled\nb = 2*a\n\n"and hide this"\n#[hide]\nc = b\n'
        '"""\nTwo lines,\nthen a marker\n"""\n#[find eq:d]\nd = c  #[find]\n')
    assert migrate._marker_bindings(rewritten.split("\n", 1)[1]) == migrate._marker_bindings(source.split("\n", 1)[1])


CELL = r'''# Find the **doubled** value, $b$
#   - from $a$
#   - and nothing else
#
# then the rest.
b = 2*a  # in the same units

#= c = \frac{b}{a}
# The ratio:
c = b/a
#[hide]
# hidden with its marker above
d = c
for i in range(3):
    # never shown
    e = i*a
# The end
'''


def test_a_migrated_cell_shows_the_same():
    rewritten = migrate.comments_to_strings(f"%%kilojoule -c\n{CELL}")
    magic, _, body = rewritten.partition("\n")
    assert magic == "%%kilojoule" and "#" not in body.split("\n")[0]
    assert _shown(body, comments=False) == _shown(CELL, comments=True)
    assert migrate.comments_to_strings(rewritten) is None  # nothing more to do


def test_the_other_flags_and_the_name_stay():
    assert migrate.comments_to_strings("%%showcalc -cP --rubric sr --solve\n# hi\nb = 1\n") == (
        '%%showcalc -P --rubric sr --solve\n"hi"\nb = 1\n')
    assert migrate.comments_to_strings("%%kj --comm --strict\n# hi\n") == '%%kj --strict\n"hi"\n'
    # a value that looks like the flag isn't one
    assert migrate.comments_to_strings("%%kj --rubric -c\nb = 1\n") is None


def test_no_comments_is_taken_out():
    assert migrate.comments_to_strings("%%kilojoule -C\n# stays\nb = 1\n") == "%%kilojoule\n# stays\nb = 1\n"
    assert migrate.comments_to_strings("%%kilojoule -vC\n# stays\n") == "%%kilojoule -v\n# stays\n"
    # the last of the two is the one the magic went by
    assert migrate.comments_to_strings("%%kilojoule -c -C\n# stays\n") == "%%kilojoule\n# stays\n"


@pytest.mark.parametrize("source", ["%%kilojoule\n# hi\nb = 1\n", "%%timeit -c\n# hi\nb = 1\n", "# -c\nb = 1\n",
                                    "%%kilojoule --strict -P\n# hi\n"])
def test_a_cell_without_the_flag_is_left_alone(source):
    assert migrate.comments_to_strings(source) is None
    assert migrate.passes_to_markers(source) is None


def test_code_that_doesnt_parse_is_left_for_a_person():
    with pytest.raises(ValueError, match="doesn't parse"):
        migrate.comments_to_strings("%%kilojoule -c\n# hi\nb = (\n")
    with pytest.raises(ValueError, match="doesn't parse"):
        migrate.passes_to_markers("%%kilojoule --passes 3\nfor i in\n")


# -------------------------------------------------- the rule ``passes-flag``


def test_a_loop_gets_the_marker():
    assert migrate.passes_to_markers(f"%%kilojoule --passes 8\n{LOOP}") == (
        "%%kilojoule\nfor i in range(9):  #[passes=8]\n    b = i*a\n")
    assert migrate.passes_to_markers(f"%%kj --passes=all -P\n{LOOP}") == (
        "%%kj -P\nfor i in range(9):  #[passes=all]\n    b = i*a\n")


def test_a_loop_with_its_own_passes_keeps_them():
    source = (
        "%%kilojoule --passes 8\n"
        "for i in range(9):  #[passes=2]\n"
        "    for j in range(9):\n"  # follows the loop around it
        "        b = i*j\n"
        "for i in range(9):\n"
        "    for j in range(9):  #[passes=3]\n"
        "        b = i*j\n"
    )
    assert migrate.passes_to_markers(source) == (
        "%%kilojoule\n"
        "for i in range(9):  #[passes=2]\n"
        "    for j in range(9):\n"
        "        b = i*j\n"
        "for i in range(9):  #[passes=8]\n"
        "    for j in range(9):  #[passes=3]\n"
        "        b = i*j\n"
    )


def test_the_marker_joins_one_already_there_or_goes_above_a_comment():
    source = (
        "%%kilojoule --passes 4\n"
        "for i in range(9):  #[3 box] Each value\n"
        "    b = i*a\n"
        "while b > 1:  # halve it\n"
        "    b = b/2\n"
        "if b < 1:\n"
        "    for i in range(9):  # in an if\n"
        "        b = i*a\n"
        "    while b > 1:\n"
        "        b = b/2\n"
    )
    assert migrate.passes_to_markers(source) == (
        "%%kilojoule\n"
        "for i in range(9):  #[3 box passes=4] Each value\n"
        "    b = i*a\n"
        "#[passes=4]\n"
        "while b > 1:  # halve it\n"
        "    b = b/2\n"
        "if b < 1:\n"
        "    #[passes=4]\n"
        "    for i in range(9):  # in an if\n"
        "        b = i*a\n"
        "    while b > 1:  #[passes=4]\n"
        "        b = b/2\n"
    )


def test_a_cell_with_no_loop_only_loses_the_flag():
    assert migrate.passes_to_markers("%%kilojoule --passes 8 --strict\nb = 2*a\n") == "%%kilojoule --strict\nb = 2*a\n"


def test_a_value_that_isnt_a_number_of_passes_is_left_for_a_person():
    with pytest.raises(ValueError, match="--passes 0"):
        migrate.passes_to_markers(f"%%kilojoule --passes 0\n{LOOP}")


LOOPS = '''for i in range(9):
    b = i*a
    for j in range(8):
        c = i*j
n = 40
while n > 1:  # halve it
    n = n/2
if a > 1:
    for k in range(7):
        d = k*a
'''


@pytest.mark.parametrize("count", [1, 3, "all"])
def test_a_migrated_loop_shows_the_same(count):
    rewritten = migrate.passes_to_markers(f"%%kilojoule --passes {count}\n{LOOPS}")
    magic, _, body = rewritten.partition("\n")
    assert magic == "%%kilojoule" and body.count(f"#[passes={count}]") == 3
    assert _shown(body) == _shown(LOOPS, passes=count)
    assert _shown(body) != _shown(LOOPS)
    assert migrate.passes_to_markers(rewritten) is None  # nothing more to do


# ---------------------------------------------------------------- notebooks


def _notebook(*sources):
    cells = [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
              "source": source.splitlines(keepends=True)} for source in sources]
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def test_a_notebook_loses_both_flags_in_one_pass_and_a_second_changes_nothing():
    nb = _notebook(
        "import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup('thermo')",
        "%%kilojoule -c --passes 8\n# Each value\nfor i in range(9):\n    b = i*a\n",
        '%%showcalc -c --repeat-for "i in comps" --passes all\n# For each one\ny[i] = 1\n',
        "%%kj\n# stays a comment\nz = 2\n",
    )
    changes = migrate.migrate_notebook(nb)
    assert not any(c.problem for c in changes)
    assert [(c.cell, c.rule) for c in changes] == [
        (1, "comments-flag"), (1, "passes-flag"),
        (2, "comments-flag"), (2, "repeat-flags"), (2, "passes-flag"), (2, "kilojoule-magic"),
    ]
    assert "".join(nb["cells"][1]["source"]) == (
        '%%kilojoule\n"Each value"\nfor i in range(9):  #[passes=8]\n    b = i*a\n')
    # the comment --repeat-for showed each time is a string in the loop, shown in each pass
    assert "".join(nb["cells"][2]["source"]) == (
        '%%kilojoule\nfor i in comps:  #[passes=all]\n    "For each one"\n    y[i] = 1\n')
    assert "".join(nb["cells"][3]["source"]) == "%%kj\n# stays a comment\nz = 2\n"
    assert migrate.migrate_notebook(nb) == []
