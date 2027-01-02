"""The rate of change of an equation: kj.d(left == right)/kj.d(t) on a
line of a cell, and the names its rates get"""

import math
import random
import re

import pytest

import kilojoule as kj
from kilojoule import _setup, params
from kilojoule._showcalc import rates, unknowns
from kilojoule.display import Calculations


@pytest.fixture
def notebook():
    """A notebook's names after kj.setup("dynamics"), set back to thermo afterward"""
    from unittest import mock

    import kilojoule.symbols as symbols

    unknowns.reset()
    namespace = {name: getattr(symbols, name) for name in symbols.__all__}
    namespace.update(kj=kj)
    with mock.patch.object(_setup, "_notebook_namespace", lambda depth=2: namespace):
        kj.setup("dynamics", quiet=True)
        yield namespace
        kj.setup("thermo", quiet=True)
    params.reset(user_file=False)
    unknowns.reset()


def _shown(namespace, source, **kwargs):
    return " ".join(Calculations(namespace=namespace, input_string=source, **kwargs).cell_output.split())


def _rate(equation, **kwargs):
    return rates.rate_of(equation, pairs=True, **kwargs)


@pytest.mark.parametrize("equation, rate", [
    ("2*s_A + s_B == l", "2 * v_A + v_B == 0"),
    ("s_A + 2*(s_C - s_B) == l_1", "v_A + 2 * (v_C - v_B) == 0"),
    ("v_A == 2*v_B", "a_A == 2 * a_B"),
    ("s == r*theta", "v == r * omega"),
    ("omega_2*r_2 == omega_3*r_3", "alpha_2 * r_2 == alpha_3 * r_3"),
    ("x_P == R*cos(theta)", "xdot_P == -(R * sin(theta) * omega)"),
    ("x_B**2 + y_A**2 == L**2", "2 * x_B * xdot_B + 2 * y_A * ydot_A == 0"),
    ("s_A + sqrt(x_B**2 + h**2) == l", "v_A + x_B * xdot_B / sqrt(x_B ** 2 + h ** 2) == 0"),
    ('r["B"] == r["A"] + r["B", "A"]', "v['B'] == v['A'] + v['B', 'A']"),
])
def test_an_equation_and_its_rate(equation, rate):
    assert _rate(equation) == rate


def test_a_second_rate():
    assert _rate("2*s_A + s_B == l", order=2) == "2 * a_A + a_B == 0"
    assert _rate("x_B**2 == L*s_A", order=2) == "2 * xdot_B ** 2 + 2 * x_B * xddot_B == L * a_A"


def test_names_that_are_said_to_vary():
    assert _rate("L**2 == x**2 + h**2", varying=["L"]) == "2 * L * Ldot == 2 * x * xdot"
    assert rates.rate_of("L == 2*b", varying=["L", "b"], pairs=False) == "Ldot == 2 * bdot"


@pytest.mark.parametrize("expression", [
    "2*s_A + s_B", "x_B**2 + y_A**2", "R*cos(theta) + sqrt(L**2 - R**2*sin(theta)**2)", "s_A*x_B/y_A - theta**3",
    "-(s_A - x_B)**2/(1 + y_A)", "tan(theta)*exp(-x_B)*R", "R*sin(omega)*s_A", "ln(1 + x_B)*s_A**1.5", "-(-s_A - (x_B - y_A))*2",
])
def test_a_rate_against_a_difference(expression):
    functions = {name: getattr(math, name) for name in ("sin", "cos", "tan", "sqrt", "exp")} | {"ln": math.log}
    chance = random.Random(expression)
    names = set(re.findall(r"[A-Za-z_]\w*", expression)) - set(functions)
    values = {name: chance.uniform(0.4, 1.2) for name in names} | {"R": 0.5, "L": 2.0}
    speeds = {name: chance.uniform(-1, 1) for name in names - {"R", "L"}}

    def at(time):
        return eval(expression, functions, values | {name: values[name] + time*speed for name, speed in speeds.items()})

    known = values | {rates._Rates(True, set()).name(name): speed for name, speed in speeds.items()}
    found = eval(_rate(f"{expression} == l").split(" == ")[0], functions, known)
    assert found == pytest.approx((at(1e-6) - at(-1e-6))/2e-6, abs=1e-8)


def test_a_rope_in_a_cell(notebook):
    output = _shown(notebook, (
        't = kj.Variable("s")\nv_A = Quantity(3, "m/s")\na_A = Quantity(-2, "m/s^2")\n'
        "kj.d(2*s_A + s_B == l)/kj.d(t)\nkj.d(2*s_A + s_B == l, 2)/kj.d(t)**2\n"), solve=True)
    assert notebook["v_B"].to("m/s").magnitude == pytest.approx(-6)
    assert notebook["a_B"].to("m/s^2").magnitude == pytest.approx(4)
    assert r"The rate of change of $2 \cdot s_{A} + s_{B} = l$:" in output
    assert "The second rate of change of" in output
    assert "Unknowns" not in output  # the rope's length and the positions aren't asked for


def test_a_ladder_sliding_down_a_wall(notebook):
    output = _shown(notebook, (
        'L = Quantity(5, "m")\nx_B = Quantity(3, "m")\ny_A = Quantity(4, "m")\nxdot_B = Quantity(1, "m/s")\n'
        'xddot_B = Quantity(0, "m/s^2")\n'
        "kj.d(x_B**2 + y_A**2 == L**2)/kj.d(t)\nkj.d(x_B**2 + y_A**2 == L**2, 2)/kj.d(t)**2\n"), solve=True)
    assert notebook["ydot_A"].to("m/s").magnitude == pytest.approx(-0.75)
    assert notebook["yddot_A"].to("m/s^2").magnitude == pytest.approx(-(1 + 0.75**2)/4)
    assert r"\dot{y}_{A}" in output and r"\ddot{y}_{A}" in output


def test_what_follows_it_on_the_line_is_kept_and_the_lines_keep_their_numbers():
    source = 't = 1\nkj.d(L == 2*b,\n     varying=(L, b))/kj.d(t)  #[box]\nc = 3'
    code, found = rates.replaced(source)
    assert code == "t = 1\nLdot == 2 * bdot  #[box]\n\nc = 3"
    assert list(found) == [2] and found[2][1] == 1


@pytest.mark.parametrize("source", [
    "kj.d(T)/kj.d(t) == -k*(T - T_inf)", "kj.d(y, 2)/kj.d(t)**2 == -k*y", "v = kj.d(s)/kj.d(t)", "a == b", "kj.d(",
])
def test_other_lines_are_left_as_they_are(source):
    assert rates.replaced(source) == (source, {})


@pytest.mark.parametrize("line, message", [
    ("kj.d(a_c == g_0)/kj.d(t)", "nothing in a_c == g_0 changes with time"),
    ("kj.d(s == arctan(x))/kj.d(t)", "isn't known here"),
    ("kj.d(s_A == s_B, 2)/kj.d(t)", "the orders differ"),
    ("kj.d(s_A == s_B)/2", "is divided by kj.d"),
    ("kj.d(s_A == s_B, of=s_A)/kj.d(t)", "takes varying="),
])
def test_what_it_refuses(notebook, line, message):
    with pytest.raises(ValueError, match=message):
        _shown(notebook, line + "\n")


def test_outside_a_cell_it_says_where_it_goes():
    with pytest.raises(TypeError, match="a line of its own in a %%kilojoule cell"):
        kj.d(2 == 2)
