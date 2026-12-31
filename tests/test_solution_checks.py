# -*- coding: utf-8 -*-
"""Tests for the notes before the lines a solution is put back into: which
lines they are, that each side is worked out by itself, and what the mark
after them means."""

import dataclasses
import re

import pytest

import kilojoule as kj
from kilojoule import params
from kilojoule._showcalc import equations, unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

EXPLAINED = r"by putting the solution back in. Each side is worked out by itself, and $\checkmark$ means they agree:"


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _run(source, namespace=None, **values):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, **values} if namespace is None else namespace
    return Calculations(namespace=namespace, input_string=source, solve=True).cell_output


def _outline(output):
    """The paragraphs of `output` after its first report starts, each
    equation as its mark: ``✓``, ``≠`` or ``=``"""
    paragraphs = re.split(r"\n{2,}", output[output.index("**Solved**"):].strip())
    return [p if not p.startswith("\\begin") else "✓" if r"\quad \checkmark" in p else "≠" if r"\neq" in p else "="
            for p in paragraphs]


PIPE = """r = kj.Variable("mm")
T = Unknown("degC", of=r)
kj.d(r*kj.d(T)/kj.d(r))/kj.d(r) == 0
T(r_i) == T_i
T(r_o) == T_o
"""


def _pipe():
    return dict(r_i=Quantity(11.1, "mm"), r_o=Quantity(30.1, "mm"), T_i=Quantity(60, "degC"), T_o=Quantity(26, "degC"))


def test_a_note_says_the_solution_is_put_back_into_its_conditions():
    solved, steps, *checked = _outline(_run(PIPE, **_pipe()))
    assert solved.startswith("**Solved** lines 4, 5 and 6 for $T$")
    assert checked == [f"**Checked** lines 5 and 6 {EXPLAINED}", "✓", "✓"]


def test_how_its_checked_is_said_once_in_a_cell():
    cubics = "x = Unknown()\nx**3 + x == 10.0\ny = Unknown()\ny**3 + x*y == 20.0\n"
    notes = [p for p in _outline(_run(cubics)) if p.startswith("**Checked**")]
    assert notes == [f"**Checked** line 3 {EXPLAINED}", "**Checked** line 5 the same way:"]
    # and again in the next one
    assert f"**Checked** line 3 {EXPLAINED}" in _run("z = Unknown()\nz**3 + z == 30.0\n")


def test_a_calculation_is_worked_out_not_checked():
    # q's line gives it a value: nothing to compare it with
    outline = _outline(_run("T_s = Unknown('K', bounds=(200, 500))\nq = h*(T_s - T_inf) + sigma*T_s**4\n"
                            "q == Quantity(800, 'W/m^2')\n", h=Quantity(10, "W/m^2/K"), T_inf=Quantity(293.15, "K"),
                            sigma=Quantity(5.67e-8, "W/m^2/K^4")))
    assert outline[-2:] == ["**Worked out** line 3 with the solution:", "="]
    assert not any(p.startswith("**Checked**") for p in outline)


def test_a_labeled_equation_is_named_by_its_number():
    output = _run("x = Unknown()\nx**3 + x == 10.0   #[eq:cubic]\n")
    assert f"**Checked** <!--kilojoule-eqref{{eq:cubic}}-->(1)<!--/kilojoule-eqref--> {EXPLAINED}" in output


@pytest.mark.parametrize("marker", ["#[hide]", "#[show=s]"])
def test_a_line_that_shows_no_check_has_no_note(marker):
    output = _run(f"x = Unknown()\nx**3 + x == 10.0   {marker}\n")
    assert "**Solved** line 3" in output and "**Checked**" not in output and "**Worked out**" not in output


def test_a_side_that_doesnt_agree_is_said_to_be_so(monkeypatch):
    # (as if the solver had stopped short of the root)
    compare = equations.compare
    monkeypatch.setattr(equations, "compare", lambda *args: dataclasses.replace(compare(*args), holds=False))
    outline = _outline(_run("x = Unknown()\nx**3 + x == 10.0\n"))
    assert outline[-2:] == ["**Checked** line 3 by putting the solution back in. Each side is worked out by itself, "
                            r"and $\neq$ means they don't agree:", "≠"]


def test_an_earlier_cells_line_is_named_with_its_cell():
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown}
    _run("x = Unknown()\ny = Unknown()\nx**3 + x + y == 12.0\n", namespace)
    assert _outline(_run("y == 2.0\n", namespace))[-2:] == [f"**Checked** line 4 of another cell {EXPLAINED}", "✓"]


def test_a_limit_is_met_not_agreed_with():
    output = _run("x = kj.Design(bounds=(0.1, 10.0))\nx <= 2.0\nkj.maximize(x*2)\n")
    assert r"**Checked** line 3 with the values found. Here $\checkmark$ means the limit is met:" in output


def test_a_fitted_line_is_compared_not_checked():
    # it holds as nearly as it can: no ✓ to explain
    fits = [f"{y} == a*{x}   #[fit]" for x, y in ((1, 2.1), (2, 3.9), (3, 6.2))]
    output = _run("\n".join(["a = Unknown()", "c = Unknown()", *fits, "c**5 + c == a", ""]))
    note = (r"**Compared** lines 4, 5 and 6 with the solution. A fit brings the two sides close, not equal, so "
            r"$\approx$ is followed by how far apart they are:")
    assert output.count(note) == 1 and output.index(note) < output.index("apart by")
    assert f"**Checked** line 7 {EXPLAINED}" in output and "**Worked out**" not in output


def test_lines_drawn_in_place_have_no_note():
    # each is where it was written, not after the report
    params["solver.solved_lines"] = "in place"
    output = _run(PIPE, **_pipe())
    assert output.count(r"\quad \checkmark") == 2 and "**Checked**" not in output
