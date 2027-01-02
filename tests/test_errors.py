"""Tests for how an error in a %%kilojoule cell is shown: the notebook's
own lines, with ``--traceback`` or the ``display.traceback`` setting for
the rest"""

import re

import pytest

from kilojoule import _errors, migrate
from kilojoule._showcalc import unknowns

ANSI = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture
def shell(monkeypatch):
    from IPython.core.interactiveshell import InteractiveShell

    from kilojoule.magics import KilojouleMagics

    shell = InteractiveShell.instance()
    shell.register_magics(KilojouleMagics)
    shell.shown = []
    monkeypatch.setattr(shell, "_showtraceback", lambda kind, error, blocks: shell.shown.append("\n".join(blocks)))
    _run(shell, "import kilojoule as kj\nfrom kilojoule import Quantity")
    yield shell
    unknowns.reset()
    InteractiveShell.clear_instance()


def _run(shell, code):
    from IPython.utils.capture import capture_output

    shell.shown.clear()
    with capture_output():
        return shell.run_cell(code, store_history=True)


def _error(shell, code):
    """What a cell that fails shows, without its colors, and its number"""
    result = _run(shell, code)
    assert result.error_in_exec is not None
    (shown,) = shell.shown
    return ANSI.sub("", shown), result.execution_count


def test_an_error_shows_the_line_that_failed_and_how_to_see_the_rest(shell):
    shown, n = _error(shell, "%%kilojoule\nx = 2\ny = 1/(x - x)\nz = 3\n")
    assert shown == (
        "Traceback, your own code only: %%kilojoule --traceback shows all of it\n"
        "\n"
        f"Cell In[{n}], line 3\n"
        "----> 3 y = 1/(x - x)\n"
        "            ^^^^^^^^^\n"
        "\n"
        "ZeroDivisionError: division by zero")


def test_the_hint_keeps_the_name_and_the_flags_the_cell_has(shell):
    shown, _ = _error(shell, "%%kj --strict\ny = missing + 1\n")
    assert shown.startswith(f"{_errors.HEADING}: %%kj --strict --traceback shows all of it\n")
    assert shown.endswith("\nNameError: name 'missing' is not defined")


@pytest.mark.parametrize("flags", ["--traceback", "--strict --traceback"])
def test_the_flag_shows_every_call_with_the_cells_own_line(shell, flags):
    shown, _ = _error(shell, f"%%kilojoule {flags}\ny = 1/0\n")
    assert "Traceback (most recent call last)" in shown and "_calculations.py" in shown
    assert "----> 1 y = 1/0" in shown and "Could not get source" not in shown
    assert "in this %%kilojoule statement:\n2\ty = 1/0" in shown
    assert _errors.HEADING not in shown


@pytest.fixture
def full(shell):
    from kilojoule import params

    params["display.traceback"] = True
    yield
    params.reset(user_file=False)


def test_the_setting_shows_every_call_in_each_cell(shell, full):
    for code in ("%%kilojoule\ny = 1/0\n", "%kilojoule y = 1/0"):
        shown, _ = _error(shell, code)
        assert "Traceback (most recent call last)" in shown and _errors.HEADING not in shown


def test_a_cell_can_turn_the_setting_off(shell, full):
    shown, _ = _error(shell, "%%kilojoule --no-traceback --strict\ny = 1/0\n")
    assert shown.startswith(f"{_errors.HEADING}: %%kilojoule --strict --traceback shows all of it\n")


def test_tb_in_a_later_cell_shows_the_full_traceback(shell):
    _error(shell, "%%kilojoule\ny = 1/0\n")
    _run(shell, "%tb")
    (shown,) = shell.shown
    assert "_calculations.py" in shown and _errors.HEADING not in shown


def test_the_error_is_raised_as_it_was(shell):
    result = _run(shell, "%%kilojoule\ny = 1/0\n")
    assert type(result.error_in_exec) is ZeroDivisionError
    calls = [code.co_filename for code, *_ in _errors._frames(result.error_in_exec.__traceback__)]
    assert any(name.endswith("_calculations.py") for name in calls)  # what %debug steps through


# ------------------------------------------------- the notebook's functions


def test_the_notebooks_own_functions_are_shown_and_a_librarys_arent(shell):
    _run(shell, "def ratio(a, b):\n    c = a\n    return c/b\n")
    first = shell.execution_count - 1
    shown, n = _error(shell, "%%kilojoule\nr = list(map(lambda b: ratio(1, b), [1, 0]))\n")
    assert f"Cell In[{n}], line 2\n" in shown and f"Cell In[{first}], line 3, in ratio\n" in shown
    assert "----> 3     return c/b\n                   ^^^\n" in shown
    shown, _ = _error(shell, "%%kilojoule\nimport scipy.optimize\n"
                             "root = scipy.optimize.brentq(lambda x: 1/(x - x), 0, 1)\n")
    assert "scipy.optimize.brentq(lambda" in shown and "File" not in shown


def test_a_function_written_in_a_kilojoule_cell_has_its_cells_line_numbers(shell):
    _run(shell, "%%kilojoule\na = 1\ndef half(x):\n    y = x\n    return y/0\n")
    first = shell.execution_count - 1
    shown, n = _error(shell, "%%kilojoule\nb = half(a)\n")
    assert f"Cell In[{n}], line 2\n----> 2 b = half(a)\n" in shown
    assert f"Cell In[{first}], line 5, in half\n----> 5     return y/0\n" in shown


def test_a_function_in_the_users_own_file(shell, tmp_path, monkeypatch):
    (tmp_path / "my_helpers_of_errors.py").write_text("def area(r):\n    return 3/r\n")
    monkeypatch.syspath_prepend(tmp_path)
    shown, _ = _error(shell, "%%kilojoule\nimport my_helpers_of_errors\nA = my_helpers_of_errors.area(0)\n")
    assert "my_helpers_of_errors.py:2, in area\n----> 2     return 3/r\n" in shown


def test_a_function_that_calls_itself_is_cut_short(shell):
    shown, _ = _error(shell, "%%kilojoule\ndef again(n):\n    return again(n + 1)\nz = again(0)\n")
    assert "RecursionError" in shown and re.search(r"\.\.\. \d+ more calls \.\.\.", shown)
    assert len(shown.split("\n")) < 30


def test_a_cause_is_named_when_the_notebook_gave_it(shell):
    _run(shell, "def checked(x):\n    try:\n        return 1/x\n    except ZeroDivisionError as error:\n"
                "        raise ValueError('x is zero') from error\n")
    shown, _ = _error(shell, "%%kilojoule\ny = checked(0)\n")
    assert shown.endswith("\nValueError: x is zero\ncaused by ZeroDivisionError: division by zero")


# ------------------------------------------------------------- which line


@pytest.mark.parametrize("code, line, under", [
    ("z = max(1,\n        2/0,\n        3)", "----> 3         2/0,", "2/0"),
    ("a = 1; b = a/0", "----> 2 a = 1; b = a/0", "a/0"),
    ("z = sum(1/i for i in [1, 0])", "----> 2 z = sum(1/i for i in [1, 0])", "1/i"),
    ("η_1 = 2\nΔT_é = η_1 + 1/0", "----> 3 ΔT_é = η_1 + 1/0", "1/0"),  # Python counts bytes
    ("print(1/0)", "----> 2 print(1/0)", "1/0"),
    ("q = 3\nt'the {q/0} value'", "----> 3 t'the {q/0} value'", "q/0"),
])
def test_what_failed_is_underlined(shell, code, line, under):
    shown, _ = _error(shell, f"%%kilojoule\n{code}\n")
    lines = shown.split("\n")
    row = lines.index(line)
    marks = lines[row + 1]
    assert line[marks.index("^"):marks.rindex("^") + 1] == under


def test_an_error_in_a_loop_names_its_line_and_the_pass(shell):
    shown, _ = _error(shell, "%%kilojoule\nfor i in range(3):\n    r = 1/(2 - i)\n")
    assert "line 3\n----> 3     r = 1/(2 - i)\n" in shown
    assert shown.endswith("\nZeroDivisionError: division by zero\nin the pass where i = 2")
    assert "in this %%kilojoule statement" not in shown  # it's the line above


def test_a_long_statement_is_cut_to_the_lines_around_the_one_that_failed(shell):
    items = "".join(f"  {n},\n" for n in range(20))
    shown, _ = _error(shell, f"%%kilojoule\nz = [\n{items}  1/0,\n{items}]\n")
    assert "---> 23   1/0,\n" in shown
    assert len([line for line in shown.split("\n") if re.match(r"[- ]+>? *\d+ ", line)]) == 5


def test_a_line_with_a_canceled_term_is_shown_as_written(shell):
    shown, _ = _error(shell, "%%kilojoule\nV = Quantity(2, 'm')\ny = V + kj.cancel(V) + Quantity(1, 's')\n")
    assert "----> 3 y = V + kj.cancel(V) + Quantity(1, 's')\n" in shown and "get_ipython" not in shown


def test_the_line_is_the_notebooks_below_another_magic(shell):
    _run(shell, "%%time\n%%kilojoule\nz = 1/0\n")
    (shown,) = shell.shown
    assert "line 3\n----> 3 z = 1/0\n" in ANSI.sub("", shown)


def test_a_line_magic(shell):
    shown, n = _error(shell, "a = 1\n%kilojoule b = a/0")
    assert f"\nCell In[{n}], line 2\n----> 2 %kilojoule b = a/0\n{' '*23}^^^\n" in shown
    assert shown.startswith(f"{_errors.HEADING}: %tb in the next cell shows all of it\n")


def test_an_interrupted_cell_says_where(shell):
    _run(shell, "def stop():\n    raise KeyboardInterrupt\n")
    shown, _ = _error(shell, "%%kilojoule\na = 1\nb = stop()\n")
    assert "----> 3 b = stop()\n" in shown and shown.endswith("\nKeyboardInterrupt")


# ---------------------------------------------------------- syntax errors


@pytest.mark.parametrize("code, kind, message, line, mark", [
    ("a = 1\nb = (2 + 3\nc = 4", "SyntaxError", "'(' was never closed", "----> 3 b = (2 + 3", "("),
    ("a = 1\nfor i in [1]:\nb = 2", "IndentationError",
     "expected an indented block after 'for' statement on line 3", "----> 4 b = 2", "b"),
])
def test_a_syntax_error_has_the_cells_line_numbers(shell, code, kind, message, line, mark):
    result = _run(shell, f"%%kilojoule\n{code}\n")
    assert type(result.error_in_exec).__name__ == kind
    (shown,) = shell.shown
    lines = ANSI.sub("", shown).split("\n")
    row = lines.index(line)
    assert line[lines[row + 1].index("^")] == mark
    assert f"{kind}: {message}" in lines and len(lines) < 10


def test_a_syntax_error_in_a_line_magic(shell):
    shown, _ = _error(shell, "a = 1\n%kilojoule b = (a")
    assert "line 2\n----> 2 %kilojoule b = (a\n" + " "*23 + "^\n" in shown


def test_the_flag_applies_to_a_syntax_error(shell):
    shown, _ = _error(shell, "%%kilojoule --traceback\nb = (2\n")
    assert "run_cell_magic" in shown and "File <kilojoule>:2" in shown


def test_tb_after_a_syntax_error_is_about_that_error(shell):
    _error(shell, "%%kilojoule\ny = 1/0\n")
    _error(shell, "%%kilojoule\nb = (2\n")
    _run(shell, "%tb")
    (shown,) = shell.shown
    assert "was never closed" in shown and "ZeroDivisionError" not in shown


def test_other_syntax_errors_and_a_handler_of_the_users_are_left_alone(shell):
    _error(shell, "%%kilojoule\nb = (2\n")
    assert shell.custom_exceptions == ()
    shown, _ = _error(shell, "exec('b = (2')")
    assert _errors.HEADING not in shown
    seen = []
    shell.set_custom_exc((SyntaxError,), lambda shell, kind, error, tb, tb_offset=None: seen.append(kind))
    _run(shell, "%%kilojoule\nb = (2\n")
    assert seen == [SyntaxError] and shell.custom_exceptions == (SyntaxError,)
    shell.set_custom_exc((), None)


# --------------------------------------------------------------- the rest


def test_colors_follow_the_shells(shell):
    _run(shell, "%%kilojoule\ny = 1/0\n")
    assert "\x1b[31mZeroDivisionError\x1b[39m" in shell.shown[0]
    # editors link these two to the cell's line
    assert re.search(r"Cell\x1b\[39m \x1b\[32mIn\[\d+\]\x1b\[39m\x1b\[32m, line 2", shell.shown[0])
    shell.colors = "nocolor"
    try:
        _run(shell, "%%kilojoule\ny = 1/0\n")
        assert "\x1b" not in shell.shown[0]
    finally:
        shell.colors = "neutral"


def test_if_the_short_form_fails_the_traceback_is_shown(shell, monkeypatch):
    monkeypatch.setattr(_errors._Report, "blocks", lambda self: 1/0)
    shown, _ = _error(shell, "%%kilojoule\ny = [][3]\n")
    assert "IndexError" in shown and "_calculations.py" in shown


def test_a_mistake_in_the_flags_is_one_line(shell):
    from IPython.utils.capture import capture_output

    with capture_output() as captured:
        shell.run_cell("%%kilojoule --nope\nx = 1\n")
    assert captured.stderr.strip() == "UsageError: unrecognized arguments: --nope"
    assert not shell.shown


def test_migrate_knows_the_flag():
    assert "--traceback" in migrate.MAGIC_LONG_FLAGS


def test_a_source_note_is_a_note():
    note = _errors.source_note("statement", 3, "y = 1/0\nz")
    assert isinstance(note, str) and note == "in this %%kilojoule statement:\n3\ty = 1/0\n4\tz"


@pytest.mark.parametrize("code, kind", [("y = 1/0\n", ZeroDivisionError), ("y = (1\n", SyntaxError)])
def test_the_magic_with_no_shell_raises_the_error_itself(code, kind):
    from kilojoule import magics

    with pytest.raises(kind) as raised:
        magics.KilojouleMagics(shell=None)._run("kilojoule", "", code, {})
    assert not hasattr(raised.value, "_render_traceback_")
