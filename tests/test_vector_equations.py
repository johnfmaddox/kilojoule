"""Tests for differential equations written with vectors: a vector of
unknown functions, ``X = kj.vector([x_1, x_2])``, its derivative
``kj.d(X)/kj.d(t)``, and ``kj.d(X)/kj.d(t) == A @ X`` solved as its
elements' equations; and for a derivative of an unknown that isn't a
function, which is an error, not a derivative of zero."""

import math

import numpy as np
import pytest
import sympy

import kilojoule as kj
from kilojoule import params
from kilojoule._showcalc import calculus, unknowns
from kilojoule._tensors import _matrix
from kilojoule._uncertainty import _core, _symbolic
from kilojoule.display import Calculations
from kilojoule.units import Quantity

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits")

UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu "


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _namespace(**more):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "a": Quantity(0.5, "1/s"),
                 "t_0": Quantity(0, "s"), "t_1": Quantity(1.0, "s")}
    namespace.update(more)
    return namespace


def _run(source, **more):
    namespace = _namespace(**more)
    return namespace, Calculations(namespace=namespace, input_string=source, solve=True).cell_output


#: two bodies exchanging heat: their mean stays, and their difference decays at 2a
TWO = '''t = kj.Variable("s")
x_1 = Unknown("K", of=t)
x_2 = Unknown("K", of=t)
X = kj.vector([x_1, x_2])
A = kj.matrix([[-a, a], [a, -a]])
kj.d(X)/kj.d(t) == A @ X
x_1(t_0) == Quantity(300, "K")
x_2(t_0) == Quantity(400, "K")
y_1 = x_1(t_1)
y_2 = x_2(t_1)
'''

#: the same, with an equation for each function
TWO_WRITTEN_OUT = '''t = kj.Variable("s")
x_1 = Unknown("K", of=t)
x_2 = Unknown("K", of=t)
kj.d(x_1)/kj.d(t) == -a*x_1 + a*x_2
kj.d(x_2)/kj.d(t) == a*x_1 - a*x_2
x_1(t_0) == Quantity(300, "K")
x_2(t_0) == Quantity(400, "K")
y_1 = x_1(t_1)
y_2 = x_2(t_1)
'''

#: a mass on a spring with a damper, as a position and a velocity
SPRING = '''t = kj.Variable("s")
x = Unknown("m", of=t)
v = Unknown("m/s", of=t)
X = kj.vector([x, v])
A = kj.matrix([[0*b, 1], [-w2, -b]])
kj.d(X)/kj.d(t) == A @ X
x(t_0) == Quantity(0.1, "m")
v(t_0) == Quantity(0, "m/s")
y_1 = x(t_1)
y_2 = v(t_1)
'''


def _two_exact(seconds, a=0.5):
    return 350 - 50*math.exp(-2*a*seconds), 350 + 50*math.exp(-2*a*seconds)


def _spring_exact(seconds, b=1.2, w2=16.0):
    decay, rate = b/2, math.sqrt(w2 - b*b/4)
    envelope = math.exp(-decay*seconds)
    x = 0.1*envelope*(math.cos(rate*seconds) + decay/rate*math.sin(rate*seconds))
    v = -0.1*envelope*(rate + decay*decay/rate)*math.sin(rate*seconds)
    return x, v


# ---------------------------------------------------------------- a vector's derivative


def test_a_vectors_derivative_is_its_elements_derivatives():
    t = kj.Variable("s")
    x_1, x_2 = kj.Unknown("K", of=t), kj.Unknown("K", of=t)
    rate = kj.d(kj.vector([x_1, x_2]))/kj.d(t)
    assert _matrix.shape(rate) == (2,) and rate.units == Quantity(1, "K/s").units
    for element, function in zip(rate.magnitude, (x_1, x_2)):
        assert element == sympy.Derivative(function.magnitude, t.magnitude)


def test_the_derivative_of_a_vector_with_units_of_its_own():
    t = kj.Variable("s")
    x, v = kj.Unknown("m", of=t), kj.Unknown("m/s", of=t)
    rate = kj.d(kj.vector([x, v]))/kj.d(t)
    assert isinstance(rate, _matrix.MixedArray)
    assert [item.units for item in rate.items] == [Quantity(1, "m/s").units, Quantity(1, "m/s**2").units]


def test_the_derivative_of_a_known_vector_is_worked_out():
    t = kj.Variable("s")
    rate = kj.d(kj.vector([Quantity(2.0, "m/s**2")*t**2, Quantity(3.0, "m/s")*t]))/kj.d(t)
    assert rate.units == Quantity(1, "m/s").units
    assert [sympy.simplify(item - exact) for item, exact in zip(rate.magnitude, (4.0*t.magnitude, 3.0))] == [0, 0]


def test_a_second_derivative_of_a_vector():
    t = kj.Variable("s")
    x_1, x_2 = kj.Unknown("m", of=t), kj.Unknown("m", of=t)
    rate = kj.d(kj.vector([x_1, x_2]), 2)/kj.d(t)**2
    assert rate.units == Quantity(1, "m/s**2").units
    assert rate.magnitude[1] == sympy.Derivative(x_2.magnitude, (t.magnitude, 2))


# ---------------------------------------------------------------- solving


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_equation_of_vectors_is_solved_as_its_elements_equations(method):
    source = TWO.replace("A @ X\n", f"A @ X  #[solve={method}]\n")
    namespace, output = _run(source)
    how = "symbolically" if method == "auto" else "numerically"
    assert f"**Solved** lines 7, 8 and 9 for $x_{{1}}$, $x_{{2}}$, {how}" in output
    assert "**Not" not in output
    for name, exact in zip(("y_1", "y_2"), _two_exact(1.0)):
        assert namespace[name].to("K").magnitude == pytest.approx(exact, rel=1e-7)
    x_1 = namespace["x_1"]
    assert isinstance(x_1, calculus.SolvedFunction) and x_1.symbolic == (method == "auto")
    assert x_1(Quantity(3.0, "s")).to("K").magnitude == pytest.approx(_two_exact(3.0)[0], rel=1e-7)


def test_it_gives_what_an_equation_for_each_function_gives():
    vectors, _ = _run(TWO)
    written_out, _ = _run(TWO_WRITTEN_OUT)
    for name in ("y_1", "y_2"):
        assert vectors[name].magnitude == pytest.approx(written_out[name].magnitude, rel=1e-12)
        # with the uncertainty of the matrix's elements: a is in all four
        assert _core.spread_of(vectors[name]).size() == pytest.approx(_core.spread_of(written_out[name]).size(), rel=1e-6)
    assert float(_core.spread_of(vectors["y_1"]).size()) > 1.0


def test_elements_with_units_of_their_own():
    namespace, output = _run(SPRING, b=Quantity(1.2, "1/s"), w2=Quantity(16.0, "1/s**2"))
    assert "**Solved** lines 7, 8 and 9 for $v$, $x$, symbolically" in output
    x, v = _spring_exact(1.0)
    assert namespace["y_1"].to("m").magnitude == pytest.approx(x, rel=1e-9)
    assert namespace["y_2"].to("m/s").magnitude == pytest.approx(v, rel=1e-9)


def test_a_vector_of_a_function_and_its_derivative():
    # the first element's equation says only that the derivative is the derivative
    source = '''t = kj.Variable("s")
x = Unknown("m", of=t)
X = kj.vector([x, kj.d(x)/kj.d(t)])
A = kj.matrix([[0*b, 1], [-w2, -b]])
kj.d(X)/kj.d(t) == A @ X
x(t_0) == Quantity(0.1, "m")
kj.at(kj.d(x)/kj.d(t), t=t_0) == Quantity(0, "m/s")
y_1 = x(t_1)
'''
    namespace, output = _run(source, b=Quantity(1.2, "1/s"), w2=Quantity(16.0, "1/s**2"))
    assert "**Solved** lines 6, 7 and 8 for $x$, symbolically" in output
    assert namespace["y_1"].to("m").magnitude == pytest.approx(_spring_exact(1.0)[0], rel=1e-9)


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_a_second_order_equation_of_vectors_two_masses_on_springs(method):
    source = f'''t = kj.Variable("s")
x_1 = Unknown("m", of=t)
x_2 = Unknown("m", of=t)
X = kj.vector([x_1, x_2])
K = kj.matrix([[2*w**2, -w**2], [-w**2, 2*w**2]])
kj.d(X, 2)/kj.d(t)**2 == -K @ X  #[solve={method}]
kj.at(X, t=t_0) == kj.vector([Quantity(1, "m"), Quantity(1, "m")])
kj.at(kj.d(X)/kj.d(t), t=t_0) == kj.vector([Quantity(0, "m/s"), Quantity(0, "m/s")])
Y = kj.at(X, t=t_1)
V = kj.at(kj.d(X)/kj.d(t), t=t_1)
'''
    namespace, output = _run(source, w=Quantity(2, "1/s"), t_1=Quantity(1.3, "s"))
    how = "symbolically" if method == "auto" else "numerically"
    assert f"**Solved** lines 7, 8 and 9 for $x_{{1}}$, $x_{{2}}$, {how}" in output and "**Not" not in output
    # the in-phase mode: both move as cos(w t)
    assert list(namespace["Y"].to("m").magnitude) == pytest.approx([math.cos(2.6)]*2, abs=1e-6)
    assert list(namespace["V"].to("m/s").magnitude) == pytest.approx([-2*math.sin(2.6)]*2, abs=1e-5)


def test_an_input_beside_the_matrix_product():
    source = TWO.replace("A @ X\n", "A @ X + B*u\n").replace(
        "kj.d(X)", "B = kj.vector([b_1, 0*b_1])\nkj.d(X)")
    namespace, output = _run(source, b_1=Quantity(2.0, "K/J"), u=Quantity(10.0, "W"))
    assert "**Solved** lines 8, 9 and 10 for $x_{1}$, $x_{2}$, symbolically" in output
    # the sum rises at 20 K/s, and the difference goes to 20 K
    assert namespace["y_1"].to("K").magnitude == pytest.approx(360 + 10 - 60*math.exp(-1), rel=1e-9)
    assert namespace["y_2"].to("K").magnitude == pytest.approx(340 + 10 + 60*math.exp(-1), rel=1e-9)


def test_the_vector_written_in_the_equation_itself():
    source = TWO.replace("X = kj.vector([x_1, x_2])\n", "").replace(
        "kj.d(X)/kj.d(t) == A @ X", "kj.d(kj.vector([x_1, x_2]))/kj.d(t) == A @ kj.vector([x_1, x_2])")
    namespace, output = _run(source)
    assert "**Solved** lines 6, 7 and 8 for $x_{1}$, $x_{2}$, symbolically" in output
    assert namespace["y_1"].to("K").magnitude == pytest.approx(_two_exact(1.0)[0], rel=1e-9)


def test_a_condition_on_the_whole_vector():
    source = TWO.replace('x_1(t_0) == Quantity(300, "K")\nx_2(t_0) == Quantity(400, "K")\n',
                         'kj.at(X, t=t_0) == kj.vector([Quantity(300, "K"), Quantity(400, "K")])\n')
    namespace, output = _run(source)
    assert "**Solved** lines 7 and 8 for $x_{1}$, $x_{2}$, symbolically" in output
    assert "**Checked** line 8 " in output and "\\neq" not in output
    for name, exact in zip(("y_1", "y_2"), _two_exact(1.0)):
        assert namespace[name].to("K").magnitude == pytest.approx(exact, rel=1e-9)


def test_a_vector_of_a_functions_values_at_points_gives_conditions():
    # the second condition gives the unknown in the equation
    source = '''UA = Unknown("W/K")
t = kj.Variable("min")
T = Unknown("degC", of=t)
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
V = kj.vector([T(t_0), T(t_1)])
V == kj.vector([T_0, Quantity(60, "degC")])
'''
    namespace, output = _run(source, m=Quantity(0.35, "kg"), c_p=Quantity(4.18, "kJ/kg/K"), T_inf=Quantity(20, "degC"),
                             T_0=Quantity(85, "degC"), t_0=Quantity(0, "min"), t_1=Quantity(10, "min"))
    assert "**Not" not in output and "**Unknowns**" not in output
    assert namespace["UA"].to("W/K").magnitude == pytest.approx(0.35*4180*math.log(65/40)/600, rel=1e-6)
    assert list(namespace["V"].to("degC").magnitude) == pytest.approx([85.0, 60.0], rel=1e-9)


def test_an_equation_of_vectors_with_no_derivative():
    # a function with no derivative is given by an equation with none
    source = '''t = kj.Variable("s")
T = Unknown("K", of=t)
q_1 = Unknown("W", of=t)
q_2 = Unknown("W", of=t)
Q = kj.vector([q_1, q_2])
C*kj.d(T)/kj.d(t) == -q_1 - q_2
Q == kj.vector([UA_1, UA_2])*(T - T_inf)
T(t_0) == Quantity(350, "K")
y_1 = q_2(t_1)
'''
    namespace, output = _run(source, C=Quantity(10.0, "J/K"), UA_1=Quantity(2.0, "W/K"), UA_2=Quantity(3.0, "W/K"),
                             T_inf=Quantity(300, "K"))
    assert "**Not" not in output
    assert namespace["y_1"].to("W").magnitude == pytest.approx(3.0*50*math.exp(-0.5), rel=1e-9)


# ---------------------------------------------------------------- the vector itself


def test_the_vector_stands_for_its_functions_and_has_no_unknowns_of_its_own():
    namespace = _namespace()
    Calculations(namespace=namespace, input_string=TWO, solve=False)
    registry = unknowns.registry(namespace)
    entry = registry.entries["X"]
    assert entry.stands and entry.kind == "depends"
    assert [calculus.applied(item) is not None for item in entry.value] == [True, True]
    made_of, equation = registry.relations[0], registry.relations[1]
    assert made_of.stands and made_of.target == "X" and made_of.residual is None and made_of.residuals is None
    assert equation.standing == {"X": made_of} and not equation.stands
    # the equation is one of the functions, element by element
    x_1, x_2 = (registry.entries[name].value.magnitude for name in ("x_1", "x_2"))
    t = namespace["t"].magnitude
    assert [residual for _, residual in equation.residuals] == [
        sympy.Derivative(x_1, t) + 0.5*x_1 - 0.5*x_2, sympy.Derivative(x_2, t) - 0.5*x_1 + 0.5*x_2]


def test_once_solved_the_vector_is_the_vector_of_the_solutions():
    namespace, output = _run(TWO + "Y = kj.at(X, t=t_1)\n")
    assert "**Unknowns**" not in output and UNKNOWN not in output
    assert not unknowns.registry(namespace).entries
    X = namespace["X"]
    assert _matrix.shape(X) == (2,) and not unknowns.is_unknown(X)
    t = namespace["t"]  # kj.at looks the variable up by its name
    for found, exact in zip(kj.at(X, t=Quantity(2.0, "s")).to("K").magnitude, _two_exact(2.0)):
        assert found == pytest.approx(exact, rel=1e-9)
    assert list(namespace["Y"].to("K").magnitude) == pytest.approx(list(_two_exact(1.0)), rel=1e-9)
    # with the uncertainty the functions have there
    assert _core.spread_of(namespace["Y"]).size()[0] == pytest.approx(_core.spread_of(namespace["y_1"]).size(), rel=1e-6)


def test_the_report_has_the_functions_and_a_note_in_place_of_the_steps():
    _, output = _run(TWO)
    assert ("symbolically (the steps of an equation written with vectors aren't shown: each element's equation, "
            "written out, has them):") in output
    assert r"x_{1}\left( t \right) &= \left( 350.0 - 50.0 e^{- 1.0 t} \right)\ \mathrm{K}" in output
    # the equation's line stays as it's written, as a differential equation's does, its solution in the report
    assert "**Checked** lines 8 and 9 " in output
    assert r"\frac{ \mathrm{d} \boldsymbol{X} }{ \mathrm{d} t } &=  \boldsymbol{A} \, \boldsymbol{X}" in output


def test_the_equation_written_out_still_has_its_steps():
    _, output = _run(TWO_WRITTEN_OUT)
    assert r"\text{(general solution)}" in output and "aren't shown" not in output


def test_a_cell_run_again_solves_again():
    namespace = _namespace()
    Calculations(namespace=namespace, input_string=TWO, solve=True)
    namespace["a"] = Quantity(1.0, "1/s")
    output = Calculations(namespace=namespace, input_string=TWO, solve=True).cell_output
    assert "**Solved** lines 7, 8 and 9 for $x_{1}$, $x_{2}$, symbolically" in output
    assert namespace["y_1"].to("K").magnitude == pytest.approx(_two_exact(1.0, a=1.0)[0], rel=1e-9)
    assert not unknowns.registry(namespace).entries


def test_a_vector_of_solved_functions_is_the_vector_of_their_expressions():
    namespace, _ = _run(TWO_WRITTEN_OUT)
    t = namespace["t"]  # kj.at looks the variable up by its name
    X = kj.vector([namespace["x_1"], namespace["x_2"]])
    assert X.units == Quantity(1, "K").units and _symbolic.changes_of(X)
    assert list(kj.at(X, t=Quantity(1.0, "s")).magnitude) == pytest.approx(list(_two_exact(1.0)), rel=1e-9)


# ---------------------------------------------------------------- uncertainty


def test_a_matrix_product_with_an_unknown_vector_keeps_the_matrixs_uncertainty():
    t = kj.Variable("s")
    x_1, x_2 = kj.Unknown("K", of=t), kj.Unknown("K", of=t)
    a = Quantity(0.5, "1/s", uncertainty=0.05)
    product = kj.matrix([[-a, a], [a, -a]]) @ kj.vector([x_1, x_2])
    (change,) = _symbolic.changes_of(product).values()
    first, second = x_1.magnitude, x_2.magnitude
    assert [sympy.simplify(found - exact) for found, exact in zip(
        change, (-0.05*first + 0.05*second, 0.05*first - 0.05*second))] == [0, 0]


def test_a_matrix_whose_elements_each_have_an_uncertainty_of_their_own():
    t = kj.Variable("s")
    x_1, x_2 = kj.Unknown("K", of=t), kj.Unknown("K", of=t)
    matrix = Quantity(np.array([[-0.5, 0.5], [0.5, -0.5]]), "1/s")
    own = _core.spread_of(matrix)
    if own is None or not own.own:
        pytest.skip("the array's numbers have no uncertainty of their own here")
    changes = _symbolic.changes_of(matrix @ kj.vector([x_1, x_2]))
    assert len(changes) == 4  # an element each, in the one row of the product it's in
    for change in changes.values():
        assert sum(1 for item in change if item != 0) == 1


# ---------------------------------------------------------------- what isn't a function


def test_a_vector_nothing_declares_has_no_derivative():
    source = '''t = kj.Variable("s")
A = kj.matrix([[-a, a], [a, -a]])
kj.d(X)/kj.d(t) == A @ X
'''
    with pytest.raises(calculus.NotAFunctionError, match=r"kj\.d\(X\)/kj\.d\(t\): X is a vector of unknown numbers, "
                                                         r"not of functions of t") as raised:
        _run(source)
    assert "X = kj.vector([x_1, x_2])" in str(raised.value)
    assert any("kj.d(X)/kj.d(t) == A @ X" in note for note in raised.value.__notes__)


def test_a_vector_declared_with_a_size_has_no_derivative():
    source = '''t = kj.Variable("s")
X = Unknown("K", size=2)
A = kj.matrix([[-a, a], [a, -a]])
kj.d(X)/kj.d(t) == A @ X
'''
    with pytest.raises(calculus.NotAFunctionError, match="X is a vector of unknown numbers"):
        _run(source)


def test_an_unknown_number_has_no_derivative():
    # taken as a number, its derivative would be 0, and the line solved for the value that makes the rest 0
    source = '''t = kj.Variable("s")
x = Unknown("K")
kj.d(x)/kj.d(t) == -a*x + r
'''
    with pytest.raises(calculus.NotAFunctionError, match=r"kj\.d\(x\)/kj\.d\(t\): x is an unknown number, not a "
                                                         r"function of t") as raised:
        _run(source, r=Quantity(1.0, "K/s"))
    assert "x = Unknown('units', of=t)" in str(raised.value)


@pytest.mark.parametrize("line", [
    "kj.d(x)/kj.d(t) == f(-a*x + r)",
    "kj.d(x)/kj.d(t) == f(-a*x + r)  #[show=s]",
    "f(kj.d(x)/kj.d(t)) == -a*x + r",
    "f(kj.d(2*x)/kj.d(t)) == f(-a*x + r)  #[hide]",
    "rate = kj.d(x)/kj.d(t)",
])
def test_nor_does_one_in_a_line_that_isnt_worked_out_with_symbols(line):
    # a call of the notebook's own function, which is worked out with numbers tried for the unknowns
    source = f'''t = kj.Variable("s")
x = Unknown("K")
{line}
'''
    with pytest.raises(calculus.NotAFunctionError, match="x is an unknown number") as raised:
        _run(source, r=Quantity(1.0, "K/s"), f=lambda value: value)
    assert any(line.split("  #")[0] in note for note in raised.value.__notes__)


def test_a_known_value_in_such_a_line_is_differentiated():
    # u is known, and changes with t: its derivative is a number at each t
    source = '''t = kj.Variable("s")
x = Unknown("m/s")
f(kj.d(u)/kj.d(t)) == x/Quantity(1, "s")
'''
    t = kj.Variable("s", name="t")
    namespace, output = _run(source, t=t, u=Quantity(3.0, "m/s**2")*t, f=lambda value: value)
    assert "**Not" not in output
    assert namespace["x"].to("m/s").magnitude == pytest.approx(3.0)


def test_an_unknown_number_times_a_function_has_one():
    # c isn't a function, and what it multiplies is
    source = '''t = kj.Variable("s")
T = Unknown("K", of=t)
c = Unknown("J/K")
kj.d(c*T)/kj.d(t) == -UA*(T - T_inf)
T(t_0) == Quantity(350, "K")
T(t_1) == Quantity(330, "K")
'''
    namespace, output = _run(source, UA=Quantity(2.0, "W/K"), T_inf=Quantity(300, "K"))
    assert "**Not" not in output
    assert namespace["c"].to("J/K").magnitude == pytest.approx(2.0/math.log(50/30), rel=1e-6)


def test_functions_written_in_the_vector_itself_need_names():
    source = '''t = kj.Variable("s")
X = kj.vector([Unknown("K", of=t), Unknown("K", of=t)])
'''
    with pytest.raises(TypeError, match="an unknown function in a vector needs a name of its own") as raised:
        _run(source)
    assert "X = kj.vector([x_1, x_2])" in str(raised.value)


def test_size_with_of_says_how_to_make_the_vector():
    t = kj.Variable("s")
    with pytest.raises(TypeError, match=r"takes size= or of=, not both.*kj\.vector\(\[x_1, x_2\]\)"):
        kj.Unknown("K", of=t, size=2)


def test_in_plain_python_too():
    t, x = kj.Variable("s"), kj.Variable("m")
    with pytest.raises(calculus.NotAFunctionError, match="an unknown number, not a function of the variable"):
        kj.d(kj.Unknown("K"))/kj.d(t)
    with pytest.raises(calculus.NotAFunctionError, match="a function of another variable"):
        kj.d(kj.Unknown("K", of=x))/kj.d(t)
    T = kj.Unknown("K", of=t)
    with pytest.raises(calculus.NotAFunctionError, match="a function's value at a point"):
        kj.d(T(Quantity(0, "s")))/kj.d(t)
    # an unknown number times the variable does change with it
    assert unknowns.is_unknown(kj.d(kj.Unknown("m/s**2")*t**2)/kj.d(t))


def test_a_gradient_takes_the_derivative_by_a_coordinate_its_function_doesnt_have():
    # not one written as itself: a component needn't change with every coordinate
    x, y = kj.Variable("m"), kj.Variable("m")
    T = kj.Unknown("K", of=x)
    gradient = kj.grad(T, kj.Cartesian(x, y))
    assert gradient.magnitude[0].doit() != 0 and gradient.magnitude[1].doit() == 0


def test_a_function_of_another_variable_is_named_in_a_cell():
    source = '''t = kj.Variable("s")
x = kj.Variable("m")
T = Unknown("K", of=x)
kj.d(T)/kj.d(t) == Quantity(0, "K/s")
'''
    with pytest.raises(calculus.NotAFunctionError, match=r"kj\.d\(T\)/kj\.d\(t\): T is a function of x, not of t"):
        _run(source)


def test_a_derivative_in_an_undeclared_name_asks_for_the_variable():
    namespace, text = _run("V_1 = kj.d(Quantity(2, '1/s')*eta)/kj.d(eta)")
    assert "V_1" not in namespace and "isn't defined" in text
    assert "not a function of" not in text  # eta isn't what's missing a declaration as a function


@pytest.mark.parametrize("declared", ["", "s = Unknown('s')\n"])
def test_a_derivative_in_a_name_that_is_no_variable_is_not_solved(declared):
    _, text = _run(declared + "x = Unknown('m')\nkj.d(x)/kj.d(s) == Quantity(2, 'm/s')\nx == Quantity(3, 'm')")
    assert "**Not solved:**" in text and "made with kj.Variable(...)" in text
