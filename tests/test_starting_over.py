"""Tests for unknowns that start over (D256): a cell that declares an
unknown or a design variable again, such as a copy of an earlier cell
with a change, uses its own equations and limits and not the earlier
cell's, whose output stays as it was. Each cell here has an ID, as VS
Code and JupyterLab send one."""

import pytest

import kilojoule
from kilojoule import Design, Unknown, display, maximize, minimize, params, tradeoff
from kilojoule._showcalc import solver, unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


@pytest.fixture
def cell(monkeypatch):
    """Run a cell by its ID, in one namespace: ``cell("a", source)``"""
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "Design": Design, "maximize": maximize,
                 "minimize": minimize, "tradeoff": tradeoff, "kj": kilojoule}
    running, runs = [None], [0]
    current_cell = solver.current_cell

    def with_an_id(tree):
        found = current_cell(tree)
        return solver.CellRef(running[0], runs[0], found.statements) if running[0] is not None else found

    monkeypatch.setattr(solver, "current_cell", with_an_id)

    def run(key, source, **kwargs):
        running[0] = key
        runs[0] += 1
        return Calculations(namespace=namespace, input_string=source, **kwargs)

    run.namespace = namespace
    run.values = lambda *names: tuple(
        round(float(getattr(namespace[n], "magnitude", namespace[n])), 6) for n in names)
    return run


MODEL = "x = Design(bounds=(0, 4))\nf = 2*x\ny = f*(3 - x)\n"
SEARCH = MODEL + "maximize(y)\n"
SYSTEM = "T = Unknown()\nQ = 2*T\nQ = 30 - T\n"
CHECKED = "a = Unknown()\nb = Unknown()\na + b == 10\na - b == 2\n"
solving = pytest.mark.parametrize("solve", [None, True])


# ------------------------------------------------------------- the optimizer


@solving
@pytest.mark.parametrize("copy, expected", [
    (SEARCH, (1.5, 3, 4.5)),
    (SEARCH.replace("2*x", "4*x"), (1.5, 6, 9)),  # an equation changed
    (SEARCH.replace("(0, 4)", "(0, 1)"), (1, 2, 4)),  # the range changed
])
def test_a_copy_of_a_search_uses_its_own_equations(cell, copy, expected, solve):
    cell("a", SEARCH, solve=solve)
    for _ in range(2):  # and when it runs again
        cell("b", copy, solve=solve)
        assert cell.values("x", "f", "y") == pytest.approx(expected, abs=1e-5)
    cell("a", SEARCH, solve=solve)  # and back
    assert cell.values("x", "f", "y") == pytest.approx((1.5, 3, 4.5), abs=1e-5)
    cell("b", copy, solve=solve)
    assert cell.values("x", "f", "y") == pytest.approx(expected, abs=1e-5)


def test_a_copy_with_a_library_correlation(cell):
    source = ("Re = Design(bounds=(5000, 50000))\nfr = 0.3*Re**(-0.25)\n"
              "Nu = kj.formulas.gnielinski(Re_D=Re, Pr=7, f=fr)\ncost = fr*Re**2\nNu >= 100\nminimize(cost)\n")
    cell("a", source)
    first = cell.values("Re")
    cell("b", source)
    assert cell.values("Re") == first
    cell("c", source.replace("100", "120"))
    assert cell.values("Re") > first and cell.values("Nu") == pytest.approx((120,), rel=1e-4)


def test_a_copy_has_only_its_own_limits(cell):
    source = "x = Design(bounds=(0, 4))\ny = 2*x\ny >= 6\nminimize(x + 0*y)\n"
    cell("a", source)
    assert cell.values("x") == pytest.approx((3,), abs=1e-5)
    relaxed = cell("b", source.replace("6", "2"))
    assert cell.values("x") == pytest.approx((1,), abs=1e-5)
    assert "within the limit on line 4:" in relaxed.cell_output


@solving
@pytest.mark.parametrize("first", [MODEL, MODEL + "front = tradeoff(maximize=[y], minimize=[x], points=3)\n"])
def test_a_copy_after_a_model_not_searched(cell, first, solve):
    # nothing was written: the design variable is still one
    cell("a", first, solve=solve)
    for _ in range(2):
        cell("b", SEARCH.replace("2*x", "4*x"), solve=solve)
        assert cell.values("x", "f", "y") == pytest.approx((1.5, 6, 9), abs=1e-5)


def test_other_cells_equations_still_count(cell):
    # only the design variable declared again: the model is the first cell's
    cell("a", MODEL)
    cell("b", "x = Design(bounds=(0, 1))\nmaximize(y)\n")
    assert cell.values("x", "y") == pytest.approx((1, 4), abs=1e-5)


def test_a_search_in_its_own_cell_runs_again(cell):
    cell("a", MODEL)
    for _ in range(2):
        cell("s", "maximize(y)\n")
        assert cell.values("x", "y") == pytest.approx((1.5, 4.5), abs=1e-5)
    cell("a", MODEL.replace("(0, 4)", "(0, 1)"))
    assert "y" not in cell.namespace
    cell("s", "maximize(y)\n")
    assert cell.values("x", "y") == pytest.approx((1, 4), abs=1e-5)


def test_an_objectives_name_used_for_another_design(cell):
    # C is the cost of one thing, and then of another
    cell("a", SEARCH)
    cell("b", "r = Design(bounds=(0, 5))\ny = r*(4 - r)\nmaximize(y)\n")
    assert cell.values("r", "y", "x") == pytest.approx((2, 4, 1.5), abs=1e-5)


def test_two_searches_in_a_cell(cell):
    for _ in range(2):
        cell("a", SEARCH + SEARCH.replace("2*x", "4*x"))
        assert cell.values("x", "f", "y") == pytest.approx((1.5, 6, 9), abs=1e-5)


def test_an_equation_left_out_of_a_copy_is_pointed_out(cell):
    cell("a", SEARCH)
    output = cell("b", "x = Design(bounds=(0, 4))\ny = f*(3 - x)\nmaximize(y)\n").cell_output
    assert "$f$ keeps its value from the search in cell [1], so it doesn't change with $x$ here" in output
    assert "keeps its value" not in cell("c", SEARCH).cell_output
    # a value that's no part of the new search is only a number
    assert "keeps its value" not in cell("d", "r = Design(bounds=(0, 4))\nz = f*r*(3 - r)\nmaximize(z)\n").cell_output


def test_searching_for_a_found_value_says_how(cell):
    cell("a", SEARCH)
    with pytest.raises(ValueError, match="the objective has a value") as caught:
        cell("b", "x = Design(bounds=(0, 1))\nmaximize(y)\n")
    assert "y got its value from the search in cell [1]: to search again, change that cell and run it again, or " \
        "write the design variables and their equations again in this one" in caught.value.__notes__


# ---------------------------------------------------------------- the solver


@pytest.mark.parametrize("source, change, names, first, second", [
    (SYSTEM, ("30", "60"), ("T", "Q"), (10, 20), (20, 40)),
    (CHECKED, ("== 10", "== 20"), ("a", "b"), (6, 4), (11, 9)),
    ("T = Unknown()\nQ = 2*T\nQ = 40\n", ("40", "60"), ("T", "Q"), (20, 40), (30, 60)),  # D31
])
def test_a_copy_of_a_solved_system_uses_its_own_equations(cell, source, change, names, first, second):
    cell("a", source, solve=True)
    assert cell.values(*names) == pytest.approx(first)
    for _ in range(2):
        cell("b", source.replace(*change), solve=True)
        assert cell.values(*names) == pytest.approx(second)
    cell("a", source, solve=True)
    assert cell.values(*names) == pytest.approx(first)


def test_a_vector_declared_again(cell):
    import numpy as np

    cell.namespace["A"] = np.array([[2.0, 1.0], [1.0, 3.0]])
    cell.namespace["c"] = np.array([3.0, 5.0])
    source = "v = Unknown(size=2)\nA @ v == c\n"

    def solved():
        found = cell.namespace["v"]
        return getattr(found, "magnitude", found)

    cell("a", source, solve=True)
    assert solved() == pytest.approx([0.8, 1.4])
    cell.namespace["c"] = np.array([6.0, 10.0])
    cell("b", source, solve=True)
    assert solved() == pytest.approx([1.6, 2.8])


def test_equations_in_two_cells_are_still_solved_together(cell):
    cell("a", "T = Unknown()\nQ = 2*T\n", solve=True)
    cell("b", "Q = 30 - T\n", solve=True)
    assert cell.values("T", "Q") == pytest.approx((10, 20))


def test_units_declared_in_a_later_cell_keep_the_earlier_equation(cell):
    # T is used first and declared after: that isn't starting over
    cell("a", "Q = 2*T\n", solve=True)
    cell("b", "T = Unknown(guess=5)\nQ = 30 - T\n", solve=True)
    assert cell.values("T", "Q") == pytest.approx((10, 20))


def test_an_unknown_from_plain_python_declared_again(cell):
    cell.namespace["T"] = Unknown()
    cell("a", "Q = 2*T\nQ = 30 - T\n", solve=True)
    cell.namespace["T"] = Unknown()
    cell("b", "Q = 2*T\nQ = 60 - T\n", solve=True)
    assert cell.values("T", "Q") == pytest.approx((20, 40))


# ------------------------------------------------------------- what's shown


@solving
@pytest.mark.parametrize("source, change", [(SEARCH, ("2*x", "4*x")), (SYSTEM, ("30", "60"))])
def test_the_earlier_cells_output_stays(cell, monkeypatch, source, change, solve):
    monkeypatch.setattr(display, "update_display", lambda *a, **k: None)
    solve = True if source is SYSTEM else solve
    earlier = cell("a", source, solve=solve)
    before = earlier.cell_output
    for _ in range(2):
        cell("b", source.replace(*change), solve=solve)
        assert earlier.cell_output == before


def test_a_model_copied_before_it_was_searched_isnt_drawn_with_the_copys_values(cell, monkeypatch):
    monkeypatch.setattr(display, "update_display", lambda *a, **k: None)
    earlier = cell("a", MODEL, solve=True)
    before = earlier.cell_output
    cell("b", SEARCH.replace("2*x", "4*x"), solve=True)
    assert earlier.cell_output == before
