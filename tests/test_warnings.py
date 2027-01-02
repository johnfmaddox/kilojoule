"""Tests for warnings from calculations: each is shown once, at its line of
the notebook, and a value the solver only tried gives none"""

import contextlib
import io
import re
import warnings

import pytest

from kilojoule import _warnings, params
from kilojoule._showcalc import unknowns

SETUP = """import warnings
import numpy as np
import kilojoule as kj
from kilojoule import Quantity, Unknown
water = kj.realfluid.Properties('Water')
T_hot, p = Quantity(5000, 'degC'), Quantity(1, 'bar')
line = kj.Formula('test_line', name='Test line', kind='correlation', equation='N = 0.1*R', output='N',
                  symbols={'N': {'units': ''}, 'R': {'units': ''}}, range=['R >= 100'])
def mine(x):
    warnings.warn('from my function')
    return x"""


@pytest.fixture
def shell():
    from IPython.core.interactiveshell import InteractiveShell

    from kilojoule.magics import KilojouleMagics

    shell = InteractiveShell.instance()
    shell.register_magics(KilojouleMagics)
    _run(shell, SETUP)
    yield shell
    unknowns.reset()
    InteractiveShell.clear_instance()


def _run(shell, code):
    """``(what running a cell wrote as warnings, its number, its output)``"""
    from IPython.utils.capture import capture_output

    written = io.StringIO()

    def show(message, category, filename, lineno, file=None, line=None):
        written.write(warnings.formatwarning(message, category, filename, lineno, line))

    # as in a notebook: pytest would keep them itself
    before, warnings.showwarning = warnings.showwarning, show
    try:
        with capture_output() as captured, contextlib.redirect_stderr(written):
            result = shell.run_cell(code, store_history=True)
    finally:
        warnings.showwarning = before
    assert result.error_in_exec is None, result.error_in_exec
    output = "\n".join(o.data.get("text/markdown", "") for o in captured.outputs)
    return written.getvalue(), result.execution_count, output


def _places(written):
    """``(place, category)`` of each warning in what was written"""
    return re.findall(r"^(\S.*): (\w+Warning): ", written, re.M)


def test_a_lookup_out_of_range_warns_once_at_its_line(shell):
    written, n, _ = _run(shell, "%%kilojoule\nx = 2\nh = water.h(T=T_hot, p=p)\n")
    assert written.startswith(f"Cell In[{n}], line 3: OutOfRangeWarning: Water at a temperature of 5273.15 K is beyond")
    assert written.endswith("so the values may be far off.\n  h = water.h(T=T_hot, p=p)\n")
    assert len(_places(written)) == 1


def test_two_lines_warn_once_each_and_a_cell_run_again_warns_again(shell):
    code = "%%kilojoule\nh = water.h(T=T_hot, p=p)\nh_2 = 2*water.h(T=T_hot, p=p)\n"
    for _ in range(2):
        written, n, _ = _run(shell, code)
        assert _places(written) == [(f"Cell In[{n}], line {k}", "OutOfRangeWarning") for k in (2, 3)]


@pytest.mark.parametrize("statement", [
    "h = water.h(T=T_hot, p=p) + kj.cancel(water.h(T=T_hot, p=p))",
    "water.h(T=T_hot, p=p)",
    "h = water.h(T=T_hot, p=p)   #[hide]",
    "h, v = water.h(T=T_hot, p=p), 1",
    "with np.errstate(all='ignore'): h = water.h(T=T_hot, p=p)",
])
def test_each_kind_of_statement_warns_once(shell, statement):
    written, n, _ = _run(shell, f"%%kilojoule\nx = 2\n{statement}\n")
    assert _places(written) == [(f"Cell In[{n}], line 3", "OutOfRangeWarning")]


def test_a_loop_warns_once_for_a_value_and_again_for_another(shell):
    written, n, _ = _run(shell, "%%kilojoule\nfor T in [T_hot, T_hot, 2*T_hot.to('K')]:\n    h = water.h(T=T, p=p)\n")
    assert _places(written) == [(f"Cell In[{n}], line 3", "OutOfRangeWarning")] * 2


def test_a_line_magic_warns_at_its_line(shell):
    written, n, _ = _run(shell, "x = 1\n%kilojoule h = water.h(T=T_hot, p=p)\n")
    assert _places(written) == [(f"Cell In[{n}], line 2", "OutOfRangeWarning")]


def test_a_line_under_another_magic_is_counted_from_the_top(shell):
    written, n, _ = _run(shell, "%%time\n%%kilojoule\nh = water.h(T=T_hot, p=p)\n")
    assert _places(written) == [(f"Cell In[{n}], line 3", "OutOfRangeWarning")]


def test_numpy_s_and_the_notebook_s_own_warnings_are_placed_too(shell):
    written, n, _ = _run(shell, "%%kilojoule\nx = 2\ny = np.log(0.0)\n")
    assert _places(written) == [(f"Cell In[{n}], line 3", "RuntimeWarning")]
    written, _, _ = _run(shell, "%%kilojoule\ny = mine(3)\n")
    assert "Cell In[1], line 10: UserWarning: from my function\n  warnings.warn('from my function')\n" in written
    assert len(_places(written)) == 1


def test_a_function_from_another_cell_warns_at_its_own_line(shell):
    _, n, _ = _run(shell, "%%kilojoule\nx = 1\ndef f(T):\n    a = 1\n    return water.h(T=T, p=p)\n")
    written, _, _ = _run(shell, "%%kilojoule\nh = f(T_hot)\n")
    assert _places(written) == [(f"Cell In[{n}], line 5", "OutOfRangeWarning")]


def test_the_notebook_s_filters_and_functions_still_apply(shell):
    line = "h = water.h(T=T_hot, p=p)\n"
    written, _, _ = _run(shell, f"%%kilojoule\nwith warnings.catch_warnings():\n    warnings.simplefilter('ignore')\n    {line}")
    assert written == ""
    own = "warnings.formatwarning = lambda message, category, filename, lineno, line=None: f'{filename}|{lineno}\\n'"
    before = warnings.formatwarning
    try:
        _run(shell, own)
        written, n, _ = _run(shell, f"%%kilojoule\n{line}")
    finally:
        warnings.formatwarning = before
    assert written == f"Cell In[{n}]|2\n"


def test_what_shows_warnings_is_put_back(shell):
    before = warnings.showwarning, warnings.formatwarning
    _run(shell, "%%kilojoule\nh = water.h(T=T_hot, p=p)\n")
    assert (warnings.showwarning, warnings.formatwarning) == before


def test_the_solver_warns_of_its_answer_not_of_what_it_tried(shell):
    # it tries temperatures past 2000 K on the way to one below it
    written, _, _ = _run(shell, "%%kilojoule --solve\nT_1 = Unknown('K', guess=2500)\n"
                                "water.h(T=T_1, p=p) == Quantity(3500, 'kJ/kg')\n")
    assert written == ""
    written, n, _ = _run(shell, "%%kilojoule --solve\nx = 2\nwater.h(T=T_2, p=p) == Quantity(9000, 'kJ/kg')\n")
    assert _places(written) == [(f"Cell In[{n}], line 3", "OutOfRangeWarning")]
    assert "2814.66 K" in written


def test_an_answer_in_an_earlier_cell_s_line_warns_at_that_line(shell):
    _, n, _ = _run(shell, "%%kilojoule\nx = 1\nh_3 = water.h(T=T_3, p=p)\n")
    written, _, _ = _run(shell, "%%kilojoule --solve\nh_3 == Quantity(9000, 'kJ/kg')\n")
    assert _places(written) == [(f"Cell In[{n}], line 3", "OutOfRangeWarning")]
    assert written.endswith("\n  h_3 = water.h(T=T_3, p=p)\n")


def test_a_formula_s_note_under_its_line_is_enough(shell):
    written, _, output = _run(shell, "%%kilojoule --solve\nR_1 = Unknown('')\nline(R=R_1) == 2\n")
    assert written == ""
    assert "**Outside its range:** Test line holds for" in output


def test_a_plain_call_warns_once_where_it_s_made(shell):
    written, _, _ = _run(shell, "x = 1\nfound = kj.solve(\"water.h(T=T_4, p=p) = Quantity(9000, 'kJ/kg')\")\n")
    ((place, category),) = _places(written)
    assert category == "OutOfRangeWarning" and place.endswith(":2")
    written, _, _ = _run(shell, "R_2 = Unknown('')\nfound = kj.solve('line(R=R_2) = 2')\n")
    ((place, category),) = _places(written)
    assert category == "FormulaRangeWarning" and place.endswith(":2")


def test_the_optimizer_warns_of_the_best_design_only(shell):
    cell = "%%kilojoule\nT_{0} = kj.Design('degC', bounds=(300, 3000))\nh_{0} = water.h(T=T_{0}, p=p)\nkj.{1}(h_{0})\n"
    written, _, _ = _run(shell, cell.format("a", "minimize"))
    assert written == ""
    written, n, _ = _run(shell, cell.format("b", "maximize"))
    assert _places(written) == [(f"Cell In[{n}], line 3", "OutOfRangeWarning")]
    written, _, _ = _run(shell, "T_c = kj.Design('degC', bounds=(300, 3000))\nbest = kj.maximize('water.h(T=T_c, p=p)')\n")
    ((place, category),) = _places(written)
    assert category == "OutOfRangeWarning" and place.endswith(":2")


def test_a_trade_off_warns_once_for_each_line(shell):
    written, n, _ = _run(shell, "%%kilojoule\nT_d = kj.Design('degC', bounds=(300, 3000))\nh_d = water.h(T=T_d, p=p)\n"
                                "v_d = water.v(T=T_d, p=p)\nfront = kj.tradeoff(maximize=[h_d], minimize=[v_d], points=4)\n")
    assert _places(written) == [(f"Cell In[{n}], line {k}", "OutOfRangeWarning") for k in (3, 4)]


def test_a_formula_made_an_error_outside_its_range_stops_the_solver_there(shell):
    before = params["formulas.out_of_range"]
    params["formulas.out_of_range"] = "error"
    try:
        _run(shell, "R_3 = Unknown('')\nfound = kj.solve('line(R=R_3) = 2')\n")
    finally:
        params["formulas.out_of_range"] = before
    assert "R_3" in shell.user_ns["found"].unsolved


def test_a_function_kept_past_its_cell_passes_warnings_on():
    given = []
    shown = _warnings._AtCall("notebook.py", 3)
    with contextlib.ExitStack() as stack:
        before, warnings.showwarning = warnings.showwarning, lambda *a: given.append(a[2:4])
        stack.callback(setattr, warnings, "showwarning", before)
        with _warnings._showing(shown):
            pass
        for _ in range(2):
            shown.show("later", UserWarning, "other.py", 1)
    assert given == [("other.py", 1)] * 2
