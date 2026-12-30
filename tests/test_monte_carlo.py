"""
    test_monte_carlo
    ~~~~~~~~~~~~~~~~
    Uncertainty found by drawing the causes at random, against cases whose
    distribution is known exactly.
"""

import math
import statistics
import warnings

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity, params
from kilojoule._uncertainty import _core
from kilojoule.display import Calculations

NORMAL = statistics.NormalDist()
TWO_SIDED = NORMAL.inv_cdf(0.975)


@pytest.fixture
def monte_carlo():
    with params.context(uncertainty={"monte_carlo": True}):
        yield


def _pm(value, size, units=""):
    return Quantity(value, units, uncertainty=size)


def _ends(value):
    return [float(end.magnitude) for end in value.interval]


def _run(source, **options):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown}
    Calculations(namespace=namespace, input_string=source, **options)
    return namespace


# ------------------------------------------------------------- distributions


@pytest.mark.usefixtures("monte_carlo")
class TestKnownDistributions:
    def test_a_sum_is_as_to_first_order(self):
        total = _pm(2.0, 0.3, "m") + _pm(5.0, 0.4, "m")
        assert total.magnitude == 7.0
        assert float(total.uncertainty.magnitude) == pytest.approx(0.5, rel=0.03)

    def test_a_reciprocal(self):
        # 1/x falls as x rises, so its interval's ends are those of x
        assert _ends(1/_pm(0.5, 0.2)) == pytest.approx([1/0.7, 1/0.3], rel=2e-3)

    def test_squares_about_zero(self):
        # two normal values about 0: the sum of their squares is an exponential distribution. To first
        # order it has no uncertainty at all (JCGM 101:2008, 9.4)
        a, b = _pm(0.0, 0.005*TWO_SIDED), _pm(0.0, 0.005*TWO_SIDED)
        total = a**2 + b**2
        mean = 2*0.005**2
        assert np.mean(total.trials.magnitude) == pytest.approx(mean, rel=0.03)
        low, high = _ends(total)
        # the ends found from 10,000 trials scatter by 0.0014 and 0.034 of the mean
        assert low == pytest.approx(-mean*math.log(0.975), abs=0.01*mean)
        assert high == pytest.approx(-mean*math.log(0.025), abs=0.25*mean)

    def test_a_function_that_jumps(self):
        @kj.propagate
        def friction(Re):
            number = float(Re.magnitude)
            return 64/number if number < 2300 else 0.05

        f = friction(_pm(2290.0, 40.0))
        turbulent = 1 - NORMAL.cdf(10/(40/TWO_SIDED))
        assert np.mean(f.trials.magnitude == 0.05) == pytest.approx(turbulent, abs=0.01)
        assert _ends(f)[1] == pytest.approx(0.05)

    def test_what_two_values_share(self):
        x, y = _pm(2.0, 0.5, "m"), _pm(3.0, 0.5, "m")
        assert (x - x).is_exact and (x*y - y*x).is_exact
        assert float((x*y/x).uncertainty.magnitude) == pytest.approx(0.5, rel=0.03)

    def test_arrays(self):
        x = Quantity(np.array([1.0, 2.0, 3.0]), "m", uncertainty=0.1)
        assert (x**2).uncertainty.shape == (3,)
        assert float(np.sum(x).uncertainty.magnitude) == pytest.approx(0.1*3**0.5, rel=0.03)
        assert float((x @ x).uncertainty.magnitude) == pytest.approx(0.2*14**0.5, rel=0.03)
        assert _pm(2.0, 0.1)*np.ones((2, 3)) is not None
        x[1] = _pm(200.0, 30.0, "cm")
        assert float(x[1].uncertainty.magnitude) == pytest.approx(0.3, rel=1e-3)
        assert float(x.to("cm")[1].uncertainty.magnitude) == pytest.approx(30, rel=1e-3)

    def test_changed_in_place(self):
        x = _pm(0.5, 0.2)
        y = x
        y **= -1
        assert _ends(y) == pytest.approx([1/0.7, 1/0.3], rel=2e-3)

    def test_the_trials_go_together(self):
        x = _pm(1.0, 0.2)
        assert np.corrcoef(x.trials.magnitude, (3*x + 1).trials.magnitude)[0, 1] == pytest.approx(1)
        assert abs(np.corrcoef(x.trials.magnitude, _pm(1.0, 0.2).trials.magnitude)[0, 1]) < 0.05


def test_the_level_is_the_inputs_and_the_results():
    for level in (0.68, 0.95):
        with params.context(uncertainty={"monte_carlo": True, "level": level}):
            assert float((_pm(2.0, 0.3) + 1).uncertainty.magnitude) == pytest.approx(0.3, rel=3e-3)


def test_it_does_the_same_again():
    with params.context(uncertainty={"monte_carlo": True}):
        x, y = _pm(2.0, 0.5), _pm(3.0, 0.5)
        assert float((x/y).uncertainty.magnitude) == float((x/y).uncertainty.magnitude)


# ---------------------------------------------------------------- the solver


def test_an_unknown_is_solved_for_in_every_trial():
    source = ("a = Quantity(2.0, 'm', uncertainty=1.5)\nz = Unknown('m', guess=1)\n"
              "z**3 + z*Quantity(1, 'm**2') == a*Quantity(1, 'm**2')\n")
    n = _run(source, solve=True, uncertainty="monte-carlo")
    # z rises with a, so its interval's ends are the solutions at a's
    ends = [np.roots([1, 0, 1, -a]) for a in (0.5, 3.5)]
    assert _ends(n["z"]) == pytest.approx([float(r[np.abs(r.imag) < 1e-9][0].real) for r in ends], rel=3e-3)


def test_trials_with_no_solution_are_reported_once():
    source = ("p = Quantity(3.0, 'm', uncertainty=0.6)\nq = Quantity(2.0, 'm^2', uncertainty=0.5)\n"
              "u = Unknown('m', guess=2.2)\nv = Unknown('m', guess=0.8)\nu + v == p\nu*v == q\ns = u*v\n")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        n = _run(source, solve=True, uncertainty="monte-carlo")
    said = [str(w.message) for w in said if issubclass(w.category, _core.UncertaintyWarning)]
    assert len(said) == 1 and "couldn't be solved in 3" in said[0]
    # (p**2 - 4q) < 0 for about 31 % of them
    assert np.mean(np.isnan(n["u"].trials.magnitude)) == pytest.approx(0.31, abs=0.02)


def test_a_differential_equation_says_its_to_first_order():
    source = ("t = kj.Variable('s')\ny = Unknown('m', of=t)\ntau = Quantity(100., 's', uncertainty=5)\n"
              "tau*kj.d(y)/kj.d(t) == -y\ny(t=0) == Quantity(3, 'm')\ny_1 = y(t=Quantity(100, 's'))\n")
    with pytest.warns(_core.UncertaintyWarning, match="to first order"):
        n = _run(source, solve=True, uncertainty="monte-carlo")
    assert float(n["y_1"].uncertainty.magnitude) == pytest.approx(3*math.exp(-1)*0.05, rel=0.03)


# -------------------------------------------------------------- turning it on


def test_nothing_is_drawn_unless_asked():
    n = _run("x = Quantity(0.5, 'm', uncertainty=0.2)\ny = 1/x\n")
    assert _core.spread_of(n["y"]).draws is None
    assert _ends(n["y"]) == pytest.approx([2 - 0.8, 2 + 0.8])


def test_a_cell_or_a_line_can_ask():
    source = "x = Quantity(0.5, 'm', uncertainty=0.2)\ny = 1/x\nz = 1/x  #[uncertainty={}]\n"
    n = _run(source.format("monte-carlo"))
    assert _core.spread_of(n["y"]).draws is None and _core.spread_of(n["z"]).draws is not None
    n = _run(source.format("first-order"), uncertainty="monte-carlo")
    assert _core.spread_of(n["y"]).draws is not None and _core.spread_of(n["z"]).draws is None
    with params.context(uncertainty={"monte_carlo": True}):
        n = _run(source.format("first-order"))
        assert _core.spread_of(n["y"]).draws is not None and _core.spread_of(n["z"]).draws is None


def test_a_value_calculated_to_first_order_before():
    x = _pm(0.5, 0.2)
    half = x/2
    with params.context(uncertainty={"monte_carlo": True}):
        assert _ends(1/half) == pytest.approx([2/0.7, 2/0.3], rel=2e-3)
        assert (half*2 - x).is_exact


def test_its_own_warning_isnt_needed():
    source = "x = Quantity(0.1, 'm', uncertainty=0.1)\ny = x**2\n"
    with params.context(display={"uncertainty": "result"}), warnings.catch_warnings():
        warnings.simplefilter("error", _core.UncertaintyWarning)
        _run(source, uncertainty="monte-carlo")


# ------------------------------------------------------------------ formulas


def test_a_symbol_a_formula_is_searched_for():
    moody = kj.formulas.moody_friction_factor
    given = {"Re_D": _pm(2.0e4, 3000.0), "epsilon": Quantity(0.05, "mm", uncertainty=0.02), "D": Quantity(50, "mm")}
    with params.context(uncertainty={"monte_carlo": True, "trials": 400, "correlations": "off"}):
        f = moody(**given)
        # the same as one at a time
        for i in (0, 57, 399):
            alone = moody(**{name: _core.without(value.trials[i]) if value.trials.ndim else value
                             for name, value in given.items()})
            assert float(f.trials[i].magnitude) == pytest.approx(float(alone.magnitude), rel=1e-8)


# ------------------------------------------------------------------ run again


def test_a_cell_run_again_has_the_same_trials():
    from IPython.core.interactiveshell import InteractiveShell

    shell = InteractiveShell.instance()
    setup = "import kilojoule as kj; from kilojoule import Quantity; kj.params['uncertainty.monte_carlo'] = True"
    typed = "a, b = Quantity(2, 'm', uncertainty=0.1), Quantity([1, 3], 'm', uncertainty=0.2); d = a*b"

    def run(source, cell):
        result = shell.run_cell(source, cell_id=cell)
        result.raise_error()
        return {name: np.array(shell.user_ns[name].trials.magnitude) for name in ("a", "b", "d")}

    try:
        shell.run_cell(setup, cell_id="setup").raise_error()
        first, other, again = run(typed, "one"), run(typed, "two"), run(typed, "one")
        for name in first:
            assert np.array_equal(first[name], again[name])
        # another cell with the same text has values of its own, and so has each value in a cell
        assert abs(np.corrcoef(first["a"], other["a"])[0, 1]) < 0.05
        assert abs(np.corrcoef(first["b"][:, 0], first["b"][:, 1])[0, 1]) < 0.05
        # a front end that gives no IDs
        third, fourth = run(typed, None), run(typed, None)
        assert abs(np.corrcoef(third["a"], fourth["a"])[0, 1]) < 0.05
    finally:
        params["uncertainty.monte_carlo"] = False
        InteractiveShell.clear_instance()
