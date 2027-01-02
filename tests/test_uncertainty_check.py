"""Tests for the check of a first-order uncertainty (``uncertainty.check``):
how far a value's average over its causes is from it, against Monte Carlo,
and the warning where a ± that's shown is a poor estimate."""

import copy
import logging
import pickle
import warnings

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity, params
from kilojoule._params import ParameterError
from kilojoule._uncertainty import _core
from kilojoule._uncertainty._core import UncertaintyWarning
from kilojoule.display import Calculations
from kilojoule.magics import KilojouleMagics
from kilojoule.migrate import MAGIC_LONG_FLAGS
from kilojoule import _markers

#: a reciprocal whose average is twice its value: 10 ± 10
POOR = "f = 1/Quantity(0.1, 'm')"
FRICTION = ('Re = Quantity(2300, "", uncertainty=200)\n'
            'f = kj.formulas.moody_friction_factor(Re_D=Re, epsilon=Quantity(0, "m"), D=Quantity(0.05, "m"))')


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    yield
    params.reset(user_file=False)


def _caught(function):
    """What `function` gives, and the uncertainty warnings it raised"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function()
    return result, [w for w in caught if issubclass(w.category, UncertaintyWarning)]


def _run(source, namespace=None, uncertainty="result", **kwargs):
    """Run a cell whose uncertainties are shown: its warnings"""
    params["display.uncertainty"] = uncertainty
    namespace = {} if namespace is None else namespace
    namespace.update(kj=kj, Quantity=Quantity, Unknown=kj.Unknown)
    return _caught(lambda: Calculations(namespace=namespace, input_string=source, **kwargs).cell_output)[1]


def _shift(value):
    spread = _core.spread_of(value)
    return 0.0 if spread is None else spread.bend


# -------------------------------------------------------------- the shift


@pytest.mark.parametrize("function", [
    lambda x, y: x**2, lambda x, y: x*x, lambda x, y: np.square(x), lambda x, y: 1/x, lambda x, y: x**1.5,
    lambda x, y: x/y, lambda x, y: x*y/x**2, lambda x, y: 2**x, lambda x, y: x**y, lambda x, y: np.exp(x*y)/x,
    lambda x, y: np.exp(x)*np.sqrt(y), lambda x, y: (x - 2)**2, lambda x, y: np.cos(x - 2),
])
def test_the_shift_is_the_monte_carlo_means(function):
    x, y = Quantity(2.0, "", uncertainty=0.12), Quantity(1.5, "", uncertainty=0.1)
    value = function(x, y)
    # x and y each side of their means alike, so a line's average is its value to rounding
    draws = np.random.default_rng(0).normal(size=(2, 500_000))
    draws = np.concatenate([draws, -draws, draws*[[1], [-1]], draws*[[-1], [1]]], axis=1)
    mean = np.mean(function(2.0 + 0.12*draws[0], 1.5 + 0.1*draws[1]))
    assert float(_shift(value)) == pytest.approx(mean - float(value.magnitude), rel=0.1)


def test_the_shift_of_a_product_whose_changes_nearly_cancel():
    """exp(x**2) grows as fast as erfc(x) falls: what their product bends by
    is much less than either does"""
    from scipy.special import erfc

    def exact(x):
        return np.exp(x**2)*erfc(x)

    x = Quantity(2.36, "", uncertainty=0.08)
    size = _core.spread_of(x).size()
    value = np.exp(x**2)*kj.erfc(x)
    assert value.magnitude == pytest.approx(exact(2.36))
    assert _shift(value) == pytest.approx((exact(2.36 + size) + exact(2.36 - size))/2 - exact(2.36), abs=3e-4)
    assert _core.doubt(_core.spread_of(value)) < 0.1


def test_a_solved_equation_with_such_a_product_says_nothing():
    """The time-dependent conduction into a thick slab, solved for the depth"""
    source = ("eta = Unknown('', bounds=(0.01, 2))\n"
              "kj.erfc(eta) - kj.exp(2*eta*beta + beta**2)*kj.erfc(eta + beta) == f")
    given = {"beta": Quantity(2.3643, "", uncertainty=0.082), "f": Quantity(0.54545, "")}
    assert not _run(source, given, solve=True)
    assert given["eta"].magnitude == pytest.approx(0.2366, rel=1e-3)


def test_a_correlation_of_an_input_solved_for_from_it_says_nothing():
    """The Nusselt number is the one it was solved for, whatever the
    correlation's own uncertainty: its average isn't off"""
    given = {"Nu": Quantity(100, "")}
    assert not _run("Re = Unknown('', guess=4e4)\n"
                    "Nu_2 = kj.formulas.dittus_boelter(Re_D=Re, Pr=Quantity(0.7, '', exact=True), process='heating')\n"
                    "Nu_2 == Nu", given, solve=True)
    assert given["Re"].relative_uncertainty == pytest.approx(0.25/0.8, rel=1e-3)


@pytest.mark.parametrize("source, lines", [
    (f"for i in range(2):  #[hide]\n    {POOR}", []),
    (f"for i in range(2):\n    {POOR}", [2]),
    (f"if True:  #[hide]\n    {POOR}", []),
    (f"for i in range(2):\n    a = Quantity(i, 'm')\n    for j in range(2):  #[hide]\n        {POOR}", []),
    (f"for i in range(2):  #[hide]\n    {POOR}\ng = 2*f", [3]),  # (shown after the loop, so said there)
])
def test_a_line_in_a_hidden_loop_says_nothing(source, lines):
    assert [w.lineno for w in _run(source)] == lines


@pytest.mark.parametrize("function", [
    lambda x, y: 3*x - y, lambda x, y: x*y/x, lambda x, y: x*(1/x), lambda x, y: x**3 - x*x*x,
    lambda x, y: np.log(np.exp(x)) - x,
])
def test_what_changes_evenly_has_no_shift(function):
    value = function(Quantity(2.0, "", uncertainty=0.12), Quantity(1.5, "", uncertainty=0.1))
    assert np.max(np.abs(_shift(value))) < 1e-4


def test_resistances_in_parallel_arent_in_doubt():
    """Each reciprocal curves, and the whole hardly does"""
    h_i, h_o = Quantity(10, "W/m^2/K", uncertainty=4), Quantity(400, "W/m^2/K", uncertainty=160)
    U = 1/(1/h_i + 1/h_o)
    assert _core.doubt(_core.spread_of(1/h_i)) > _core.DOUBTFUL
    assert _core.doubt(_core.spread_of(U)) < 0.05


def test_an_array_has_a_shift_for_each_element():
    x = Quantity([1.0, 2.0, 4.0], "m", uncertainty=0.2)
    assert np.allclose(_shift(1/x), 0.04/np.array([1.0, 8.0, 64.0]))
    assert float(_shift((1/x)[1])) == pytest.approx(0.04/8)
    assert float(_shift(np.sum(1/x))) == pytest.approx(0.04*(1 + 1/8 + 1/64), rel=1e-3)


def test_a_shift_is_kept_through_units_and_a_copy():
    area = Quantity(0.1, "m", uncertainty=0.1)**2
    assert float(_shift(area.to("cm^2"))) == pytest.approx(100.0)
    assert float(_shift(copy.deepcopy(area))) == pytest.approx(0.01)
    assert pickle.loads(pickle.dumps(_core.spread_of(area))).bend == pytest.approx(0.01)


def test_the_check_changes_no_value_or_uncertainty():
    def found():
        a, b = Quantity(2.0, "m", uncertainty=0.9), Quantity([1.0, 3.0], "m", uncertainty=0.4)
        return [q for v in (1/a, a**2/b, np.exp(a/b), np.sum(a*b), np.linalg.norm(b)) for q in (v, v.uncertainty)]

    on, _ = _caught(found)
    params["uncertainty.check"] = "off"
    off, said = _caught(found)
    assert not said
    assert all(np.array_equal(one.magnitude, other.magnitude) for one, other in zip(on, off))


def test_values_from_before_the_check_was_off_still_calculate():
    a, b = 1/Quantity(0.1, "m", uncertainty=0.1), Quantity(0.2, "m", uncertainty=0.1)
    params["uncertainty.check"] = "off"
    assert np.hypot(a*b, a*b).uncertainty.magnitude > 0


@pytest.mark.parametrize("equations, unknowns, exact", [
    ("Q_x*R_x == dT_x", "Q_x", lambda R, dT: dT/R),
    ("Q_x**2 + dT_x*Q_x == R_x", "Q_x", lambda R, dT: -dT/2 + np.sqrt(dT**2/4 + R)),
    ("Q_x + P_x == dT_x\nQ_x == R_x*P_x", "Q_x P_x", lambda R, dT: dT*R/(1 + R)),
])
def test_an_unknown_has_the_shift_its_equations_give_it(equations, unknowns, exact):
    namespace = {}
    declared = "".join(f"{name} = Unknown('', guess=1)\n" for name in unknowns.split())
    _run(f"R_x = Quantity(1.0, '', uncertainty=0.15)\ndT_x = Quantity(2.0, '', uncertainty=0.2)\n{declared}{equations}",
         namespace, solve=True)
    draws = np.random.default_rng(0).normal(size=(2, 500_000))
    draws = np.concatenate([draws, -draws], axis=1)
    mean = np.mean(exact(1.0 + 0.15*draws[0], 2.0 + 0.2*draws[1]))
    assert float(_shift(namespace["Q_x"])) == pytest.approx(mean - exact(1.0, 2.0), rel=0.12)


SOLVED = ("r = kj.Variable('m')\nT = Unknown('K', of=r)\nr_i = Quantity(0.5, 'm', uncertainty=0.1)\n"
          "r_o = Quantity(0.80, 'm')\nkj.d(r**2*kj.d(T)/kj.d(r))/kj.d(r) == 0\n"
          "T(r=r_i) == Quantity(300.0, 'K')\nT(r=r_o) == Quantity(400.0, 'K')\n")


def test_nothing_is_said_of_what_comes_from_a_differential_equation():
    """How far its average is off isn't known, and r**2 alone would be in
    doubt where r**2 times the slope isn't"""
    namespace = {}
    assert not _run(f"{SOLVED}G = r_i**2*kj.at(kj.d(T)/kj.d(r), r=r_i)", namespace, solve=True)
    assert np.isnan(_shift(namespace["G"])) and namespace["G"].uncertainty.magnitude > 0


def test_a_jump_is_said_of_whatever_comes_before_it():
    said = _run(f"{SOLVED}Re = T(r_i)*Quantity(23.0, '1/K', uncertainty=2)/3\n"
                "f = kj.formulas.moody_friction_factor(Re_D=Re, epsilon=Quantity(0, 'm'), D=Quantity(0.05, 'm'))",
                solve=True)
    assert len(said) == 1 and "uncertainty of f" in str(said[0].message)


def test_an_unknown_shift_isnt_an_uncertainty():
    assert _core._spread({}, (), _core.UNKNOWN) is None
    assert _core.doubt(_core.Spread({_core.Cause(): 1.0}, (), _core.UNKNOWN)) == 0


# ------------------------------------------------------------ the warning


@pytest.mark.usefixtures("whole_last_digit")
def test_a_poor_estimate_is_said_where_its_shown():
    said, = _run(f"y = Quantity(2.00, 'm')\n{POOR}")
    assert said.lineno == 2
    message = str(said.message)
    assert "uncertainty of f, ± 10 1/m, is a poor estimate" in message
    assert "averages about 20 1/m, not 10." in message
    assert 'uncertainty={"monte_carlo": True}' in message


def test_a_jump_is_a_poor_estimate():
    said, = _run(FRICTION)
    assert "uncertainty of f" in str(said.message)
    assert not _run(FRICTION.replace("2300", "9000"))


@pytest.mark.parametrize("source", [
    "f = 1/Quantity(0.100, 'm')", f"{POOR} #[uncertainty=hide]", f"{POOR} #[hide]", f"{POOR} #[uncertainty=off]",
    f"{POOR} #[check_uncertainty=off]", f"#[check_uncertainty=off]\n{POOR}", "f = Quantity(0.1, 'm')",
])
def test_nothing_is_said_of(source):
    assert not _run(source)


def test_nothing_is_said_of_an_uncertainty_that_isnt_shown():
    assert not _run(POOR, uncertainty="hide")
    assert len(_run(f"{POOR} #[uncertainty=result]", uncertainty="hide")) == 1


def test_its_said_once_for_what_comes_from_it():
    namespace = {}
    assert len(_run(f"{POOR}\ng = 2*f\nk = g**2", namespace)) == 1
    assert not _run("m = 3*f", namespace)


def test_a_hidden_one_is_said_where_its_first_shown():
    said, = _run(f"{POOR} #[hide]\ng = 2*f")
    assert said.lineno == 2 and "uncertainty of g" in str(said.message)


def test_a_loop_says_it_once():
    assert len(_run("for i in range(1, 4):\n    w = i/Quantity(0.1, 'm')")) == 1


def test_an_array_with_some_poor_elements():
    said, = _run("f = 1/Quantity([0.1, 2.0], 'm')")
    assert "some elements of f" in str(said.message)


def test_a_solved_value_says_it():
    said = _run("Q_x = Unknown('1/m')\nQ_x*Quantity(0.1, 'm') == 1\ng_x = 2*Q_x", solve=True)
    assert len(said) == 1 and "uncertainty of Q_x" in str(said[0].message)


def test_an_unknown_solved_from_one_that_was_said_isnt():
    assert len(_run(f"{POOR}\nQ_x = Unknown('1/m')\nQ_x/2 == f", solve=True)) == 1


def test_a_table_with_uncertainties_says_it():
    table = kj.organization.QuantityTable({"v": "1/m"})
    table.dict["v"][1] = 1/Quantity(0.1, "m")
    assert not _caught(lambda: table.display(show=False))[1]
    said, = _caught(lambda: table.display(show=False, uncertainty=True))[1]
    assert "uncertainty of v[1]" in str(said.message)


def test_print_and_the_uncertainty_itself_say_it():
    params["display.uncertainty"] = "result"
    f = 1/Quantity(0.1, "m")
    assert len(_caught(lambda: str(f))[1]) == 1
    assert not _caught(lambda: str(f))[1]
    params["display.uncertainty"] = "hide"
    assert not _caught(lambda: str(1/Quantity(0.1, "m")))[1]


# ------------------------------------------------ the setting, flag, marker


def test_the_choice_at_each_level():
    params["uncertainty.check"] = "off"
    assert not _run(POOR)
    assert len(_run(POOR, check_uncertainty="warn")) == 1
    assert not _run(f"{POOR} #[check_uncertainty=off]", check_uncertainty="warn")
    assert len(_run(f"{POOR} #[check_uncertainty=warn]")) == 1
    params["uncertainty.check"] = "warn"
    assert not _run(POOR, check_uncertainty="off")


def test_a_choice_it_doesnt_have():
    with pytest.raises(ParameterError):
        params["uncertainty.check"] = "on"
    with pytest.raises(TypeError):
        _run(POOR, check_uncertainty="on")


@pytest.mark.parametrize("marker, says", [
    ("check_uncertainty=on", "needs warn or off"),
    ("check_uncertainty=off check_uncertainty=off", "can appear once"),
])
def test_a_marker_that_cant_be_read_says_why(caplog, marker, says):
    with caplog.at_level(logging.WARNING):
        _run(f"x = Quantity(2.5, 'm') #[{marker}]")
    assert says in caplog.text


def test_the_flag_and_the_student_version():
    from kilojoule.assignments._student import _options_text

    parser = KilojouleMagics.kilojoule.parser
    given = parser.parse_argstring("--check-uncertainty off --uncertainty result")
    assert given.check_uncertainty == "off" and given.uncertainty
    assert "--check-uncertainty" in MAGIC_LONG_FLAGS
    assert _options_text(_markers.parse_marker("[check_uncertainty=off]")) == "check_uncertainty=off"


@pytest.mark.usefixtures("whole_last_digit")
def test_a_check_that_fails_costs_no_uncertainty(monkeypatch):
    def fails():
        raise RuntimeError("no bends")

    monkeypatch.setattr(_core, "every_bend", fails)
    namespace = {}
    assert not _run("Q_x = Unknown('1/m')\nQ_x*Quantity(0.1, 'm') == 1", namespace, solve=True)
    assert namespace["Q_x"].uncertainty.magnitude == pytest.approx(10)
