"""Tests for the solver and the optimizer in plain Python
(:mod:`kilojoule._plain`): ``kj.solve``, ``Equation(..., solve=True)``,
the optimizer's calls with an objective as text or a function, and
unknowns made in an ordinary cell used in a ``%%kilojoule`` cell."""

import math
import sys
import types
import warnings

import pytest

import kilojoule as kj
from kilojoule._showcalc import solver, unknowns
from kilojoule.display import Calculations

HEADER = """
import math
import kilojoule as kj
from kilojoule import Quantity, Unknown
m = Quantity(1, "m")
mm = Quantity(1, "mm")
"""


@pytest.fixture(autouse=True)
def _fresh():
    unknowns.reset()
    yield
    unknowns.reset()


@pytest.fixture
def script():
    """Run code as a script's or an ordinary cell's: its names, a dict"""
    module = types.ModuleType("a_script")
    exec(HEADER, module.__dict__)

    def run(code):
        exec(compile(code, "a_script.py", "exec"), module.__dict__)
        return module.__dict__

    return run


@pytest.fixture
def cell(monkeypatch, script):
    """Run code as notebook cell `key`, each time with a new count"""
    count = [0]

    def run(key, code):
        count[0] += 1
        monkeypatch.setattr(solver, "current_cell", lambda tree: solver.CellRef(key, count[0], frozenset()))
        return script(code)

    return run


def _m(quantity, units="m"):
    return quantity.to(units).magnitude


# --------------------------------------------------------------- kj.solve


def test_two_equations(script):
    names = script("x, y = Unknown('m'), Unknown('m')\nfound = kj.solve('x + y = 5*m', 'x - y == 1*m')")
    found = names["found"]
    assert list(found) == ["x", "y"] and len(found) == 2
    assert _m(found["x"]) == pytest.approx(3) and _m(found["y"]) == pytest.approx(2)
    # written to the names too, as a cell's solved values are
    assert _m(names["x"]) == pytest.approx(3)
    assert "solved equations 1 and 2 for x and y, symbolically" in repr(found)
    assert "**Solved** equations 1 and 2" in found._repr_markdown_()


def test_nothing_is_displayed(script, capsys):
    script("x = Unknown('m')\nkj.solve('2*x = 6*m')")
    assert capsys.readouterr().out == ""


def test_a_name_an_equation_defines_takes_its_units_in_any_order(script):
    names = script("found = kj.solve('Q_x = m_x*dh_x', 'dh_x = c_x*DT_x', \"c_x = Quantity(4.18, 'kJ/kg/K')\", "
                   "\"m_x = Quantity(2, 'kg')\", \"DT_x = Quantity(10, 'delta_degC')\")")
    assert _m(names["Q_x"], "kJ") == pytest.approx(83.6)


def test_a_chain_of_sides(script):
    names = script("a, b = Unknown('m'), Unknown('m')\nkj.solve('a = 2*b = 6*m')")
    assert (_m(names["a"]), _m(names["b"])) == (pytest.approx(6), pytest.approx(3))


def test_an_unknown_in_a_property_call(script):
    names = script("water = kj.realfluid.Properties('Water')\n"
                   "found = kj.solve(\"water.h(T=T_2, x=0) = Quantity(400, 'kJ/kg')\")")
    assert _m(names["T_2"], "K") == pytest.approx(368.6, abs=0.1)
    assert "numerically" in names["found"].how[0]


def test_a_differential_equation(script):
    names = script("t = kj.Variable('min')\ntheta_w = Unknown('K', of=t)\nk_t = Quantity(0.05, '1/min')\n"
                   "kj.solve('kj.d(theta_w)/kj.d(t) = -k_t*theta_w', "
                   "\"theta_w(Quantity(0, 'min')) = Quantity(65, 'K')\")\n"
                   "after = theta_w(Quantity(10, 'min'))")
    assert names["after"].to("K").magnitude == pytest.approx(65*math.exp(-0.5))
    assert names["theta_w"].symbol.name == "t"


def test_a_differential_equation_for_a_function_given_its_name(script):
    names = script("t = kj.Variable('min')\ntheta_w = Unknown('K', of=t, name='theta_w')\n"
                   "k_t = Quantity(0.05, '1/min')\n"
                   "kj.solve('kj.d(theta_w)/kj.d(t) = -k_t*theta_w', "
                   "\"theta_w(Quantity(0, 'min')) = Quantity(65, 'K')\")\n"
                   "after = theta_w(Quantity(10, 'min'))")
    assert names["after"].to("K").magnitude == pytest.approx(65*math.exp(-0.5))


def test_an_unknown_given_its_name_is_solved_as_one_without(script):
    with pytest.warns(UserWarning, match="L and w not found: equation 1 leaves L and w unknown"):
        names = script("L = Unknown('m', name='L')\nw = Unknown('m', name='width')\nA = 6*m*m\n"
                       "first = kj.solve('A = L*w')")
    assert unknowns.is_unknown(names["L"]) and unknowns.is_unknown(names["w"])  # one equation, two unknowns
    names = script("second = kj.solve('L = 3*w/2')")  # a later call completes it
    assert (_m(names["L"]), _m(names["w"])) == (pytest.approx(3), pytest.approx(2))
    assert set(names["second"]) == {"L", "w"}  # under the names they're assigned to
    names = script("y = 2*Unknown('m', name='y')")
    with pytest.raises(TypeError, match="y was worked out from an unknown in plain Python"):
        script("kj.solve('y = 4*m')")


def test_a_differential_equation_written_with_vectors(script):
    names = script("t = kj.Variable('s')\nx_1, x_2 = Unknown('K', of=t), Unknown('K', of=t)\n"
                   "a_t = Quantity(0.5, '1/s')\nA_t = kj.matrix([[-a_t, a_t], [a_t, -a_t]])\n"
                   "found = kj.solve('X_t = kj.vector([x_1, x_2])', 'kj.d(X_t)/kj.d(t) = A_t @ X_t', "
                   "\"x_1(Quantity(0, 's')) = Quantity(300, 'K')\", \"x_2(Quantity(0, 's')) = Quantity(400, 'K')\")\n"
                   "after = kj.at(X_t, t=Quantity(1.0, 's'))")
    assert "solved equations 2, 3 and 4 for x_1 and x_2, symbolically" in repr(names["found"])
    assert list(names["after"].to("K").magnitude) == pytest.approx([350 - 50*math.exp(-1), 350 + 50*math.exp(-1)])


def test_in_a_loop_each_pass_solves_again(script):
    names = script("x, y = Unknown('m'), Unknown('m')\nres = []\nfor L in (5*m, 7*m):\n"
                   "    res.append(kj.solve('x + y = L', 'x - y = 1*m')['x'])")
    assert [_m(v) for v in names["res"]] == pytest.approx([3, 4])


def test_in_a_function_the_values_are_only_in_the_solution(script):
    before = len(unknowns._REGISTRIES)
    names = script("def f(L):\n    u, v = Unknown('m'), Unknown('m')\n"
                   "    found = kj.solve('u + v = L', 'u - v = 1*m')\n"
                   "    return found['u'], kj._showcalc.unknowns.is_unknown(u)\n"
                   "a, b = f(5*m), f(9*m)")
    assert (_m(names["a"][0]), _m(names["b"][0])) == (pytest.approx(3), pytest.approx(5))
    assert names["a"][1] and "u" not in names
    assert len(unknowns._REGISTRIES) == before  # a function's registry isn't kept


def test_a_later_call_completes_an_earlier_one(script):
    with pytest.warns(UserWarning, match="a and b not found: equation 1 leaves a and b unknown"):
        names = script("a, b = Unknown('m'), Unknown('m')\nfirst = kj.solve('a + b = 5*m')")
    with pytest.raises(KeyError, match="a wasn't found: equation 1 leaves"):
        names["first"]["a"]
    assert unknowns.is_unknown(names["a"])  # still what Unknown gave
    names = script("second = kj.solve('a - b = 1*m')")
    assert _m(names["a"]) == pytest.approx(3)
    assert "equation 1 of an earlier call" in names["second"].how[0]


def test_an_unknown_declared_again_starts_over(script):
    names = script("x, y = Unknown('m'), Unknown('m')\nkj.solve('x + y = 5*m', 'x - y = 1*m')\n"
                   "x = Unknown('m')\nkj.solve('2*x = 20*m')")
    assert _m(names["x"]) == pytest.approx(10) and _m(names["y"]) == pytest.approx(2)


def test_more_than_one_root_is_never_picked_quietly(script):
    with pytest.warns(UserWarning, match="more than one solution"):
        names = script("z = Unknown()\nfound = kj.solve('z**2 = 9')")
    assert "z" not in names["found"] and "more than one solution" in names["found"].unsolved["z"]
    names = script("z = Unknown(guess=1)\nkj.solve('z**2 = 9')")
    assert float(names["z"]) == pytest.approx(3)


def test_an_equation_that_doesnt_hold_is_warned_about(script):
    script("x = Unknown('m')\nkj.solve('x = 3*m')")
    with pytest.warns(UserWarning, match="equation 1, x = 7\\*m: it doesn't hold. x already has a value"):
        script("kj.solve('x = 7*m')")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        script("kj.solve('2*x = 6*m')")  # it holds


def test_an_undefined_name_with_no_units_says_to_declare_it(script):
    with pytest.warns(UserWarning, match=r"aa has no units: declare it, aa = Unknown\('units'\)"):
        script("kj.solve('aa + bb = 5*m')")


@pytest.mark.parametrize("call, error, match", [
    ("kj.solve(m == mm)", TypeError, "works x == y out before the call sees it"),
    ("kj.solve(m)", TypeError, "as text"),
    ("kj.solve('m + mm')", ValueError, "has no ="),
    ("kj.solve('m <= mm')", ValueError, "a limit, for the optimizer"),
    ("kj.solve('m ~= mm')", ValueError, "only shows an approximation"),
    ("kj.solve('m = mm == m')", ValueError, "mixes ="),
    ("kj.solve('m + = 5')", SyntaxError, "invalid syntax"),
    ("kj.solve()", ValueError, "no equations"),
    ("kj.solve('m = mm', method='newton')", ValueError, "method="),
    ("c = Unknown('m')\nd = 2*c\nkj.solve('d = 4*m')", TypeError, "give its equation too"),
    ("kj.solve(kj.Equation(kj.formulas.dittus_boelter, hide=True))", TypeError, "only shows it"),
])
def test_what_solve_refuses(script, call, error, match):
    with pytest.raises(error, match=match):
        script(call)


def test_an_error_names_its_equation(script):
    with pytest.raises(Exception) as caught:
        script("x = Unknown('m')\nkj.solve('x = 2*m', \"m + Quantity(1, 's') = mm\")")
    assert caught.value.__notes__ == ["in solve: equation 2, m + Quantity(1, 's') = mm"]


def test_in_showcalc_solve_says_how(script):
    names = script("")
    with pytest.raises(RuntimeError, match="write each equation as a line of its own"):
        Calculations(namespace=names, input_string="kj.solve('m = mm')")


# --------------------------------------------------------- Equation objects


def test_equation_objects_and_text_together(script):
    names = script("a, b = Unknown('m'), Unknown('m')\ne = kj.Equation('a + b = 5*m', hide=True)\n"
                   "found = kj.solve(e, ['a = 4*b'])")
    assert _m(names["a"]) == pytest.approx(4)


def test_showing_an_equation_doesnt_keep_it(script):
    names = script("a = Unknown('m')\nkj.Equation('a = 5*m', hide=True)")
    assert not unknowns.registry(names).relations and unknowns.is_unknown(names["a"])


def test_kept_equations_are_solved_together(script):
    names = script("a, b = Unknown('m'), Unknown('m')\nkj.Equation('a + b = 5*m', hide=True, solve=True)\n"
                   "kj.Equation('a - b = 1*m', hide=True, solve=True)")
    assert unknowns.is_unknown(names["a"])  # kept, not solved yet
    names = script("found = kj.solve()\nagain = kj.solve()")
    assert _m(names["a"]) == pytest.approx(3)
    assert list(names["found"]) == list(names["again"]) == ["a", "b"]


def test_a_showcalc_cell_solves_a_kept_equation(script):
    names = script("a, b = Unknown('m'), Unknown('m')\nkj.Equation('a + b = 5*m', hide=True, solve=True)")
    Calculations(namespace=names, input_string="a - b == 1*m", solve=True)
    assert _m(names["a"]) == pytest.approx(3)


def test_kept_in_a_function_is_refused(script):
    with pytest.raises(RuntimeError, match="in a function, give the equations to kj.solve"):
        script("def f():\n    kj.Equation('m = mm', hide=True, solve=True)\nf()")


# ------------------------------------------------------------- run again


def test_a_cell_run_again_solves_again(cell):
    cell("a", "x, y = Unknown('m'), Unknown('m')")
    for _ in range(2):
        names = cell("b", "found = kj.solve('x + y = 5*m', 'x - y = 1*m')")
        assert _m(names["x"]) == pytest.approx(3) and len(names["found"]) == 2
    # edited
    names = cell("b", "found = kj.solve('x + y = 9*m', 'x - y = 1*m')")
    assert _m(names["x"]) == pytest.approx(5)


def test_two_calls_in_a_cell_run_again(cell):
    cell("a", "x, y = Unknown('m'), Unknown('m')")
    for _ in range(2):
        with pytest.warns(UserWarning, match="not found"):
            names = cell("b", "kj.solve('x + y = 9*m')\nkj.solve('x - y = 3*m')")
        assert _m(names["x"]) == pytest.approx(6)


def test_running_again_what_another_cell_helped_solve_says_so(cell):
    cell("a", "x, y = Unknown('m'), Unknown('m')\nkj.Equation('x + y = 5*m', hide=True, solve=True)")
    cell("b", "kj.Equation('x - y = 1*m', hide=True, solve=True)")
    cell("c", "kj.solve()")
    with pytest.warns(UserWarning, match=r"x and y were solved with equations from an earlier call in cell \[1\] too"):
        cell("b", "kj.Equation('x - y = 2*m', hide=True, solve=True)")


# ------------------------------------------------------------ the optimizer


def test_minimize_text_with_equations_and_a_limit(script):
    names = script("r = kj.Design('mm', bounds=(1, 50))\n"
                   "best = kj.minimize('C', 'C = (r - 20*mm)**2 + 3*mm**2')")
    best = names["best"]
    assert _m(names["r"], "mm") == pytest.approx(20) and _m(best.objective, "mm**2") == pytest.approx(3)
    assert list(best) == ["r", "C"] and "symbolically" in best.how[0]
    names = script("r = kj.Design('mm', bounds=(1, 50))\n"
                   "best = kj.minimize('C', 'C = (r - 20*mm)**2 + 3*mm**2', 'r >= 25*mm')")
    assert _m(names["r"], "mm") == pytest.approx(25)
    assert "it sets the optimum" in names["best"].notes[0]


COST = """
def cost(r):
    return Quantity(math.cosh(r.to('mm').magnitude/20 - 1) + 3, 'W')
"""


def test_minimize_a_function(script):
    names = script(COST + "r = kj.Design('mm', bounds=(1, 50))\nbest = kj.minimize(cost)")
    assert _m(names["r"], "mm") == pytest.approx(20, abs=1e-3)
    assert _m(names["best"].objective, "W") == pytest.approx(4)
    assert callable(names["cost"])


def test_an_optimum_has_the_uncertainty_of_what_its_worked_out_from(script):
    names = script("k = Quantity(3, 'mm**2', uncertainty=0.1)\nr = kj.Design('mm', bounds=(1, 50))\n"
                   "best = kj.minimize('C', 'C = (r - 20*mm)**2 + k')\ntwice = 2*C")
    assert _m(names["best"].objective.uncertainty, "mm**2") == pytest.approx(0.1)
    assert _m(names["twice"].uncertainty, "mm**2") == pytest.approx(0.2)
    assert _m(names["r"].uncertainty, "mm") == 0


def test_a_function_with_a_known_argument_and_a_lambda(script):
    names = script("r = kj.Design('mm', bounds=(1, 50))\nr_0 = Quantity(30, 'mm')\n"
                   "best = kj.maximize(lambda r, r_0, n=2: -(r - r_0)**n)")
    assert _m(names["best"]["r"], "mm") == pytest.approx(30, abs=1e-3)
    assert "objective" not in names


def test_a_functions_branches_are_taken_at_each_design(script):
    # worked out with symbols, == would be False at every design
    names = script("n = kj.Design(values=[1, 2, 3])\nbest = kj.minimize(lambda n: 0.5 if n == 2 else 1.0*n)")
    assert names["best"]["n"] == 2 and names["best"].objective == 0.5


def test_optimize_in_a_function(script):
    names = script("def f(r_0):\n    r = kj.Design('mm', bounds=(1, 50))\n"
                   "    return kj.minimize('(r - r_0)**2')['r']\na, b = f(10*mm), f(12*mm)")
    assert (_m(names["a"], "mm"), _m(names["b"], "mm")) == (pytest.approx(10), pytest.approx(12))
    assert "r" not in names


def test_target_met_and_missed(script):
    names = script("r = kj.Design('mm', bounds=(1, 50))\nbest = kj.target('A', 300*mm**2, 'A = 3*r**2')")
    assert _m(names["r"], "mm") == pytest.approx(10)
    with pytest.warns(UserWarning, match="the target isn't met"):
        names = script("r = kj.Design('mm', bounds=(1, 10))\nbest = kj.target('B', 500*mm**2, 'B = 3*r**2')")
    assert _m(names["best"]["r"], "mm") == pytest.approx(10)


def test_tradeoff(script):
    names = script(COST + "r = kj.Design('mm', bounds=(1, 10))\n"
                   "front = kj.tradeoff('A = 3*r**2', minimize=['A', cost], points=3)")
    front = names["front"]
    assert isinstance(front, kj.Front) and front.columns == ["r", "A", "cost(r)"] and len(front) == 3
    assert unknowns.is_unknown(names["r"])  # no design is chosen


def test_over_by_name_or_variable(script):
    code = "r = kj.Design('mm', bounds=(1, 50))\nbest = kj.minimize('(r - 20*mm)**2', over={})"
    for over in ("'r'", "r", "['r']"):
        assert _m(script(code.format(over))["r"], "mm") == pytest.approx(20)
    with pytest.raises(TypeError, match="over= takes design variables"):
        script(code.format("'q_9'"))


@pytest.mark.parametrize("call, error, match", [
    ("kj.minimize('r <= 5*mm')", TypeError, "not a comparison"),
    ("kj.minimize('C = r')", SyntaxError, "goes after it"),
    ("kj.minimize('2*mm')", ValueError, "doesn't depend on a design variable"),
    ("kj.minimize(lambda r_9: r_9)", TypeError, "takes r_9, which has no value here"),
    ("kj.minimize(lambda r: r, method='symbolic')", ValueError, "searched numerically"),
    ("kj.minimize(r**2, 'r <= 5*mm')", TypeError, "only in plain Python, with the objective as text"),
    ("kj.tradeoff(minimize=['r', r])", TypeError, "every objective as text or as a function"),
    ("kj.target('r', Quantity(5, 's'))", TypeError, "doesn't convert"),
])
def test_what_the_optimizer_refuses(script, call, error, match):
    with pytest.raises(error, match=match):
        script("r = kj.Design('mm', bounds=(1, 50))\n" + call)


def test_searching_again_without_declaring_again_says_how(script):
    with pytest.raises(ValueError) as caught:
        script("r = kj.Design('mm', bounds=(1, 50))\nkj.minimize('(r - 20*mm)**2')\nkj.maximize('(r - 30*mm)**2')")
    assert "declare it again first" in caught.value.__notes__[-1]


def test_the_optimizers_cell_run_again(cell):
    cell("a", "r = kj.Design('mm', bounds=(1, 50))")
    for r_0 in (20, 20, 30):
        names = cell("b", f"best = kj.minimize('(r - {r_0}*mm)**2')")
        assert _m(names["r"], "mm") == pytest.approx(r_0)


# --------------------------------- plain Python's unknowns in a %%kilojoule cell


def test_showcalc_uses_an_unknown_from_an_ordinary_cell(script):
    names = script("x = Unknown('m')\nz = Unknown('m')\nr = kj.Design('mm', bounds=(1, 50))")
    Calculations(namespace=names, input_string="2*x == 6*m", solve=True)
    assert _m(names["x"]) == pytest.approx(3)
    assert unknowns.is_unknown(names["z"])  # not used: as it was
    Calculations(namespace=names, input_string="kj.minimize((r - 20*mm)**2)")
    assert _m(names["r"], "mm") == pytest.approx(20)


def test_showcalc_lists_only_the_unknowns_it_uses(script, monkeypatch):
    shown = []
    monkeypatch.setattr("kilojoule.display.display", lambda out, **_: shown.append(out.data))
    names = script("x = Unknown('m')\nother_1 = Unknown('m')")
    Calculations(namespace=names, input_string="2*x + m == 7*m", solve=False)
    assert r"\mkern-1mu x}" in shown[-1] and "other" not in shown[-1]


def test_solve_is_exported():
    assert kj.solve.__module__ == "kilojoule._plain" and "solve" not in kj.__all__
    assert sys.modules["kilojoule._plain"].Solution is kj.Solution


@pytest.mark.parametrize("line", ["q = ...  # [W]", "q = 2*z_1"])
def test_a_line_that_gives_an_ordinary_cells_unknown_replaces_it(line):
    # q isn't put back in its name: the cell's own q is the unknown now
    namespace = {"q": kj.Unknown("W")}
    Calculations(namespace=namespace, input_string=line + "\n")
    assert "q" not in namespace
    entry = unknowns.registry(namespace).entries["q"]
    Calculations(namespace=namespace, input_string="r = 3\n")
    assert "q" not in namespace
    assert unknowns.registry(namespace).entries["q"] is entry
