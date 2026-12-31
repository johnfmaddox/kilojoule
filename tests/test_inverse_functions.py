"""How the inverse trigonometric and hyperbolic functions are written:
the ``display.inverse_functions`` setting"""

import pytest
import sympy

import kilojoule as kj
from kilojoule import _complex
from kilojoule._params import ParameterError, params
from kilojoule._showcalc import equations


def symbolic(text):
    return equations.render([text], {}, None)[0][0].replace(" ", "")


@pytest.mark.parametrize("name, function, arc", [
    ("arcsin", "sin", "arcsin"), ("arccos", "cos", "arccos"), ("arctan", "tan", "arctan"), ("arcsinh", "sinh", "arcsinh"),
    ("arccosh", "cosh", "arccosh"), ("arctanh", "tanh", "arctanh"), ("asin", "sin", "arcsin"), ("atanh", "tanh", "arctanh"),
])
def test_both_ways_whatever_the_code_calls_it(name, function, arc):
    assert f"\\mathrm{{{function}}}^{{-1}}\\left(x\\right)" in symbolic(f"{name}(x)")
    with params.context(display={"inverse_functions": "arc"}):
        assert f"\\mathrm{{{arc}}}\\left(x\\right)" in symbolic(f"{name}(x)")
        assert "^{-1}" not in symbolic(f"{name}(x)")


def test_a_modules_function_and_an_objects_own():
    assert r"{sin}}^{-1}\left(x\right)" in symbolic("math.asin(x)")  # its module under it
    assert "-1" not in symbolic("fit.atan(x)")  # not the arctangent
    assert "-1" not in symbolic("arctan2(y, x)")  # of two arguments


@pytest.mark.parametrize("expression, power, arc", [
    (sympy.asin, r"\sin^{-1}", r"\arcsin"), (sympy.atan, r"\tan^{-1}", r"\arctan"),
    (sympy.asinh, r"\sinh^{-1}", r"\operatorname{arcsinh}"), (sympy.atanh, r"\tanh^{-1}", r"\operatorname{arctanh}"),
])
def test_the_solvers_steps_follow_it(expression, power, arc):
    x = sympy.Symbol("x")
    assert power in _complex.expression_latex(expression(x))
    with params.context(display={"inverse_functions": "arc"}):
        text = _complex.expression_latex(expression(x))
        assert arc in text and "-1" not in text


def test_it_can_be_set_for_a_notebook():
    assert params["display.inverse_functions"] == "power" == kj.display.inverse_functions
    with pytest.raises(ParameterError, match="power"):
        params["display.inverse_functions"] = "sin-1"
