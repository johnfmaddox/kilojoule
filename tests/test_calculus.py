"""Tests for unknown functions and their derivatives: ``kj.Variable``, ``Unknown(units, of=t)``,
``kj.d(T)/kj.d(t)``, ``T(t_0)``, ``kj.at(f, x=a)`` and ``kj.Integral``, in
plain Python and in ``%%kilojoule``."""

import math

import numpy as np
import pytest
import sympy

import kilojoule as kj
from kilojoule import params, styles
from kilojoule._showcalc import calculus, unknowns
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


def _mug(**more):
    """Coffee cooling in a travel mug"""
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown,
                 "m": Quantity(0.35, "kg"), "c_p": Quantity(4.18, "kJ/kg/K"), "UA": Quantity(1.2, "W/K"),
                 "T_inf": Quantity(20, "degC"), "T_0": Quantity(85, "degC"), "t_0": Quantity(0, "min")}
    namespace.update(more)
    return namespace


MUG = '''t = kj.Variable("min")
T = Unknown("degC", of=t)
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
T(t_0) == T_0
'''


# ---------------------------------------------------------------- plain Python


def test_a_variable_is_a_quantity_and_not_an_unknown():
    t = kj.Variable("min")
    assert t.units == Quantity(1, "min").units
    assert calculus.is_variable(t) and not unknowns.is_unknown(t)


def test_two_variables_with_no_name_print_with_different_ones():
    x, y = kj.Variable("m"), kj.Variable("m")
    first, second = str(x.magnitude), str(y.magnitude)
    assert first != second and first.startswith("_variable") and second.startswith("_variable")
    assert str((x*y).magnitude) in (f"{first}*{second}", f"{second}*{first}")
    assert repr(kj.Cartesian(x, y)) == f"kj.Cartesian({first}, {second})"
    assert str(x.magnitude) == first  # the same one each time
    namespace = {"kj": kj, "pair": (x, y)}
    output = Calculations(namespace=namespace, input_string="c = kj.Cartesian(pair[0], pair[1])\n").cell_output
    assert first[1:] not in output and r"_{\mathrm{variable}}" in output  # a cell shows what it did


def test_an_unknown_function_is_an_unknown_quantity_it_can_be_called():
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    assert unknowns.is_unknown(T) and calculus.is_function(T)
    assert T.units == Quantity(1, "K").units  # an absolute temperature, shown in degC
    at = T(Quantity(1, "hr"))
    assert unknowns.is_unknown(at) and not calculus.is_function(at)
    assert at.magnitude.args == (60,)  # in the variable's units


def test_a_notebooks_own_sympy_function_is_never_an_unknown():
    t = sympy.Symbol("t")
    assert not unknowns.is_unknown(sympy.Function("T")(t))


def test_a_derivative_has_the_units_of_its_quotient():
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    rate = Quantity(0.35, "kg")*Quantity(4.18, "kJ/kg/K")*kj.d(T)/kj.d(t)
    assert rate.dimensionality == Quantity(1, "W").dimensionality
    assert isinstance(rate.magnitude.atoms(sympy.Derivative).pop(), sympy.Derivative)
    x = kj.Variable("m")
    Tx = kj.Unknown("K", of=x)
    second = kj.d(Tx, 2)/kj.d(x)**2
    assert second.units == Quantity(1, "K/m**2").units
    assert second.magnitude == sympy.Derivative(calculus.applied(Tx), (calculus.applied(Tx).args[0], 2))


def test_a_derivative_at_a_point():
    x = kj.Variable("m")
    T = kj.Unknown("K", of=x)
    slope = kj.at(kj.d(T)/kj.d(x), x=Quantity(0, "m"))
    assert isinstance(slope.magnitude, sympy.Subs)


@pytest.mark.parametrize("wrong, message", [
    (lambda t, T: kj.d(T) + 1, "divided by another"),
    (lambda t, T: T(3), "takes a value of"),
    (lambda t, T: T(Quantity(3, "m")), "takes a value of"),
    (lambda t, T: (2*T)(Quantity(0, "min")), "only an unknown function itself"),
    (lambda t, T: kj.Unknown("K", of=5), "independent variable"),
    (lambda t, T: kj.d(T, 2)/kj.d(t), "the orders differ"),
    (lambda t, T: kj.d(T, 0), "whole number"),
])
def test_what_is_written_wrongly_says_how_to_write_it(wrong, message):
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    with pytest.raises(TypeError, match=message):
        wrong(t, T)


def test_of_the_calculus_names_only_d_is_in_the_star_import():
    import kilojoule.symbols

    for name in ("at", "Variable", "Integral"):
        assert name not in kj.__all__ and name not in kilojoule.symbols.__all__
    assert "d" in kj.__all__ and kilojoule.symbols.d is kj.d


# ---------------------------------------------------------------- %%kilojoule


def test_a_cell_shows_the_variable_the_function_and_the_equations():
    namespace = _mug()
    output = Calculations(namespace=namespace, input_string=MUG).cell_output
    assert r"t &=  \text{variable}\ \left[ \mathrm{min} \right]" in output
    assert r"f\left( t \right)\ \mathrm{{}^{\circ}C}" in output
    unknown_T = styles.apply("unknown", "T")
    assert (r"m  \cdot  c_{p}   \cdot  \frac{ \mathrm{d} " + unknown_T + r" }{ \mathrm{d} t }") in output
    assert unknown_T + r"\left( t_{0} \right) &= T_{0}" in output
    assert "is an unknown function of $t$, declared on line 3" in output
    # the variable is named after its target
    assert str(namespace["t"].magnitude) == "t"


def test_the_equations_are_kept_for_the_solver():
    namespace = _mug()
    Calculations(namespace=namespace, input_string=MUG)
    registry = unknowns.registry(namespace)
    assert [rel.line for rel in registry.relations] == [4, 5]
    assert all(rel.variables == ("T",) for rel in registry.relations)


def _exact(namespace, minutes):
    """The mug's temperature at `minutes`, worked out by hand, in degC"""
    import math

    rate = (namespace["UA"] / (namespace["m"] * namespace["c_p"])).to("1/min").magnitude
    return 20 + 65 * math.exp(-rate * minutes)


# ---------------------------------------------------------------- solving


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_initial_value_problem_is_solved(method):
    namespace = _mug()
    source = MUG.replace("T(t_0) == T_0", f"T(t_0) == T_0  #[solve={method}]")
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    T = namespace["T"]
    assert isinstance(T, calculus.SolvedFunction) and T.symbolic == (method == "auto")
    assert "**Solved** lines 4 and 5 for $T$, " + ("symbolically" if method == "auto" else "numerically") in output
    for minutes in (0, 30, 200):
        value = T(Quantity(minutes, "min")).to("degC").magnitude
        assert value == pytest.approx(_exact(namespace, minutes), rel=1e-7)
    if method == "auto":
        assert r"\left( 20.0 + 65.0 e^{- 0.049214 t} \right)\ \mathrm{{}^{\circ}C}" in output
        assert r"\left( t\ \text{in}\ \mathrm{min} \right)" in output
    else:
        assert r"\text{solved numerically, from } t = 0\ \mathrm{min}" in output


def test_a_solved_function_takes_an_array_for_a_plot():
    import numpy as np

    namespace = _mug()
    Calculations(namespace=namespace, input_string=MUG, solve=True)
    times = Quantity(np.array([0.0, 30.0, 60.0]), "min")
    values = namespace["T"](times).to("degC").magnitude
    assert values == pytest.approx([_exact(namespace, m) for m in (0, 30, 60)], rel=1e-9)


def test_a_derivative_of_a_solved_function_is_named_with_its_order():
    namespace = _mug()
    Calculations(namespace=namespace, input_string=MUG, solve=True)
    T, t = namespace["T"], namespace["t"]
    assert repr(kj.d(T)/kj.d(t)).startswith("dT/dt(t) = ")
    second = kj.d(T, 2)/kj.d(t)**2
    assert repr(second).startswith("d^2T/dt^2(t) = ") and repr(second).endswith("K/min²")


def test_a_derivative_in_a_variable_with_no_name_says_to_name_it():
    namespace = _mug()
    Calculations(namespace=namespace, input_string=MUG, solve=True)
    T = namespace["T"]
    with pytest.raises(TypeError, match=r"T is a function of t, not _variable\d*: give the variable its name, "
                                        r"as in kj.Variable\(\.\.\., name='t'\)"):
        kj.d(T)/kj.d(kj.Variable("min"))
    with pytest.raises(TypeError, match="T is a function of t, not s$"):
        kj.d(T)/kj.d(kj.Variable("min", name="s"))


def test_an_unknown_function_given_its_name_is_declared_as_one_without():
    namespace = _mug()
    source = MUG.replace('of=t)', 'of=t, name="T")')
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "**Solved** lines 4 and 5 for $T$, symbolically" in output
    assert namespace["T"](Quantity(30, "min")).to("degC").magnitude == pytest.approx(_exact(namespace, 30), rel=1e-7)


COOLING = """t = kj.Variable("min")
T = Unknown("degC", of=t)
UA = Unknown("W/K")
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)  #[solve=METHOD]
T(t_0) == T_0
T_2 = T(t_2)
T(t_1) == T_1
t_drink = Unknown("min")
T(t_drink) == T_drink
"""


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_unknowns_in_the_equation_and_uses_of_the_solution(method):
    namespace = _mug(t_1=Quantity(30, "min"), T_1=Quantity(60, "degC"), t_2=Quantity(60, "min"),
                     T_drink=Quantity(50, "degC"))
    del namespace["UA"]
    output = Calculations(namespace=namespace, input_string=COOLING.replace("METHOD", method),
                          solve=True).cell_output
    how = "symbolically" if method == "auto" else "numerically"
    assert f"**Solved** lines 5, 6 and 8 for $T$, $\\mathrm{{UA}}$, {how}" in output
    assert namespace["UA"].to("W/K").magnitude == pytest.approx(0.394610, rel=1e-5)
    # T_2 = T(t_2), before T was solved, and T(t_drink) == T_drink, after
    assert namespace["T_2"].to("degC").magnitude == pytest.approx(44.615, rel=1e-4)
    assert namespace["t_drink"].to("min").magnitude == pytest.approx(47.776, rel=1e-4)


SECOND = """x = kj.Variable("m")
y = Unknown("m", of=x)
kj.d(y, 2)/kj.d(x)**2 == Quantity(2, "1/m")  #[solve=METHOD]
y(x_0) == Quantity(0, "m")
kj.at(kj.d(y)/kj.d(x), x=x_0) == Quantity(1, "")
y_1 = y(x_1)
"""


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_a_second_order_equation_with_a_condition_on_its_derivative(method):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "x_0": Quantity(0, "m"),
                 "x_1": Quantity(2, "m")}
    output = Calculations(namespace=namespace, input_string=SECOND.replace("METHOD", method),
                          solve=True).cell_output
    assert "**Solved** lines 4, 5 and 6 for $y$" in output
    assert namespace["y_1"].to("m").magnitude == pytest.approx(6.0, rel=1e-7)  # x**2 + x
    slope = kj.d(namespace["y"]) / kj.d(namespace["x"])
    assert slope(Quantity(2, "m")).to("").magnitude == pytest.approx(5.0, rel=1e-6)


FIN = """x = kj.Variable("m")
theta = Unknown("delta_degC", of=x)
kj.d(theta, 2)/kj.d(x)**2 == m_fin**2*theta  #[solve=METHOD]
theta(x_0) == theta_b
kj.at(kj.d(theta)/kj.d(x), x=L) == Quantity(0, "K/m")
theta_L = theta(L)
"""


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_a_boundary_value_problem_a_fin(method):
    import math

    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "m_fin": Quantity(20, "1/m"),
                 "theta_b": Quantity(60, "delta_degC"), "L": Quantity(0.1, "m"), "x_0": Quantity(0, "m")}
    output = Calculations(namespace=namespace, input_string=FIN.replace("METHOD", method), solve=True).cell_output
    assert "**Solved**" in output
    # the insulated tip's slope is float noise left from 159.5 - 159.5: checked against the solution's terms
    assert r"\neq" not in output and output.count(r"\quad \checkmark") == 2
    # an adiabatic tip: theta_L = theta_b/cosh(mL)
    assert namespace["theta_L"].to("delta_degC").magnitude == pytest.approx(60 / math.cosh(2.0), rel=1e-6)


@pytest.mark.parametrize("m", [5, 20, 35, 60])
def test_a_condition_equal_to_zero_is_met_within_rounding(m):
    # the slope left at the tip is rounding, 1e-12 or 1e-10 K/m, next to a
    # slope of hundreds at the base: it was compared with itself, and refused
    import math

    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "m_fin": Quantity(m, "1/m"),
                 "theta_b": Quantity(60, "delta_degC"), "L": Quantity(0.1, "m"), "x_0": Quantity(0, "m")}
    output = Calculations(namespace=namespace, input_string=FIN.replace("METHOD", "numeric"), solve=True).cell_output
    assert "**Solved**" in output
    assert namespace["theta_L"].to("delta_degC").magnitude == pytest.approx(60 / math.cosh(m * 0.1), rel=1e-6)


def test_an_equation_with_no_solution_is_still_not_solved():
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "a": Quantity(1e-3, "m^2")}
    output = Calculations(namespace=namespace, input_string="""y = Unknown("m")
y**2 + a == Quantity(0, "m^2")  #[solve=numeric]
""", solve=True).cell_output
    assert "**Solved**" not in output


def test_a_cell_run_again_solves_again():
    namespace = _mug()
    first = Calculations(namespace=namespace, input_string=MUG, solve=True).cell_output
    solved = namespace["T"]
    second = Calculations(namespace=namespace, input_string=MUG, solve=True).cell_output
    assert second == first and namespace["T"] is not solved


def test_an_equation_with_no_condition_yet_waits():
    namespace = _mug()
    source = MUG.replace("T(t_0) == T_0\n", "")
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "Solved" not in output and "T" not in namespace


def test_a_condition_with_no_equation_waits():
    namespace = _mug()
    source = MUG.replace("m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)\n", "")
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "Solved" not in output and "T" not in namespace


def test_more_equations_than_functions_are_not_solved():
    namespace = _mug()
    source = MUG.replace("T(t_0)", "kj.d(T)/kj.d(t) == Quantity(1, 'K/min')\nT(t_0)")
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert ("**Not solved:** lines 4 and 5 for $T$: lines 4 and 5 are more differential equations than unknown "
            "functions ($T$): one is needed for each") in output
    assert output.count("**Not solved:**") == 1


def test_a_differential_equation_is_not_drawn_again():
    namespace = _mug()
    output = Calculations(namespace=namespace, input_string=MUG, solve=True).cell_output
    unknown_T = styles.apply("unknown", "T")
    # the equation and T's declaration are as written, T no longer marked as an unknown
    first, _, report = output.partition("**Solved**")
    assert r"\frac{ \mathrm{d} T }{ \mathrm{d} t }" in first and unknown_T not in output
    # the condition is drawn with T(t_0)'s value after the solution
    assert r"T\left( 0\ \mathrm{min} \right) &= 85" not in first
    # in place, the equation keeps its unknown
    unknowns.reset()
    output = Calculations(namespace=_mug(), input_string=MUG, solve=True, solved_lines="in place").cell_output
    assert r"\frac{ \mathrm{d} " + unknown_T + r" }{ \mathrm{d} t }" in output
    assert r"T\left( 0\ \mathrm{min} \right) &= 85\ \mathrm{{}^{\circ}C}" in output


def test_a_numeric_solution_is_integrated_as_far_as_it_is_used():
    namespace = _mug()
    Calculations(namespace=namespace, input_string=MUG.replace("T(t_0) == T_0", "T(t_0) == T_0  #[solve=numeric]"),
                 solve=True)
    T = namespace["T"]
    integrated = T.integrated
    assert integrated.edges[1][0] < 1000
    assert T(Quantity(1000, "min")).to("degC").magnitude == pytest.approx(_exact(namespace, 1000), abs=1e-6)
    assert integrated.edges[1][0] >= 1000
    # and back before its initial point
    assert T(Quantity(-10, "min")).to("degC").magnitude == pytest.approx(_exact(namespace, -10), rel=1e-8)


# ---------------------------------------------------------------- solved functions in expressions


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_a_solved_function_in_an_expression_is_a_function(method):
    namespace = _mug()
    source = MUG.replace("T(t_0) == T_0", f"T(t_0) == T_0  #[solve={method}]") + "q = UA*(T - T_inf)\n"
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    q = namespace["q"]
    assert isinstance(q, calculus.SolvedFunction)
    at = Quantity(30, "min")
    expected = 1.2 * (_exact(namespace, 30) - 20)
    assert q(at).to("W").magnitude == pytest.approx(expected, rel=1e-7)
    if method == "auto":
        assert r"&= 78.0 e^{- 0.049214 t}\ \mathrm{W}" in output  # no 1e-12 left over from 293.15
    else:
        assert r"&= \text{a function of } t \text{, from a numeric solution}" in output
    # its derivative, from the solution's own
    slope = (kj.d(q) / kj.d(namespace["t"]))(at).to("W/min").magnitude
    assert slope == pytest.approx(-expected * (1.2 / (0.35 * 4180) * 60), rel=1e-6)


def test_a_solved_function_shows_as_a_function_of_its_variable():
    namespace = _mug()
    output = Calculations(namespace=namespace, input_string=MUG + "q = UA*(T - T_inf)\n", solve=True).cell_output
    assert (r"1.2\ \frac{\mathrm{W}}{\mathrm{K}}  \cdot  \left(  T\left( t \right) - 20\ \mathrm{{}^{\circ}C}  \right)"
            in output)


# ---------------------------------------------------------------- integrals


def test_a_definite_integral_of_known_values_is_a_value():
    t = kj.Variable("s")
    distance = kj.Integral(Quantity(2, "m/s**2") * t, (t, Quantity(0, "s"), Quantity(3, "s")))
    assert distance.to("m").magnitude == pytest.approx(9.0, rel=1e-12)
    constant = kj.Integral(Quantity(5, "W"), (t, Quantity(0, "s"), Quantity(1, "min")))
    assert constant.to("J").magnitude == pytest.approx(300.0, rel=1e-12)


@pytest.mark.parametrize("function, exact", [
    (lambda t: np.exp(-t / Quantity(35, "min")), 35 * (1 - math.exp(-60 / 35))),
    (lambda t: np.exp(-t / Quantity(1, "hr")), 60 * (1 - math.exp(-1))),
    (lambda t: np.sin(2 * np.pi * t / Quantity(2, "hr")), 120 / math.pi),
    (lambda t: np.sqrt(t / Quantity(1, "min")), 60**1.5 / 1.5),
    (lambda t: np.log(1 + t / Quantity(60, "min")), 60 * (2 * math.log(2) - 1)),
    (lambda t: np.arctan(t / Quantity(60, "min")), 60 * (math.pi / 4 - math.log(2) / 2)),
])
def test_a_math_function_of_a_variable_is_integrated(function, exact):
    t = kj.Variable("min")
    limits = Quantity(0, "min"), Quantity(60, "min")
    assert kj.Integral(function(t), (t, *limits)).to("min").magnitude == pytest.approx(exact, rel=1e-10)
    assert kj.Integral(function(t), t)(limits[1]).to("min").magnitude == pytest.approx(exact, rel=1e-8)


@pytest.mark.parametrize("wrong, message", [
    (lambda t, T: kj.Integral(T, (t, Quantity(0, "min"))), "is the integral of f from"),
    (lambda t, T: kj.Integral(kj.d(T), t), "not a differential"),
    (lambda t, T: kj.Integral(T, t), "has an unknown in it"),
    (lambda t, T: kj.Integral(T, (5, 0, 1)), "independent variable"),
    (lambda t, T: kj.Integral(T, (t, 3, Quantity(1, "min"))), "takes a value of"),
])
def test_an_integral_written_wrongly_says_how_to_write_it(wrong, message):
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    with pytest.raises(TypeError, match=message):
        wrong(t, T)


def test_an_integral_with_an_unknown_is_kept_for_the_solver():
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    kept = kj.Integral(T, (t, Quantity(0, "min"), Quantity(1, "hr")))
    assert unknowns.is_unknown(kept) and isinstance(kept.magnitude, sympy.Integral)
    assert kept.dimensionality == Quantity(1, "K*min").dimensionality


LOST = """t = kj.Variable("min")
T = Unknown("degC", of=t)
Q_lost = kj.Integral(UA*(T - T_inf), (t, t_0, t_1))
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)  #[solve=METHOD]
T(t_0) == T_0
"""


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_integral_of_an_unknown_function_is_solved_after_it(method):
    namespace = _mug(t_1=Quantity(30, "min"))
    output = Calculations(namespace=namespace, input_string=LOST.replace("METHOD", method), solve=True).cell_output
    assert "more than one differential equation" not in output
    lost = 0.35 * 4.18 * (85 - _exact(namespace, 30))  # m c_p (T_0 - T_1), kJ
    assert namespace["Q_lost"].to("kJ").magnitude == pytest.approx(lost, rel=1e-7)
    unknown_T = styles.apply("unknown", "T")
    assert r"\int_{ t_{0} }^{ t_{1} }" in output and unknown_T not in output


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_integral_as_a_condition(method):
    namespace = _mug(t_1=Quantity(30, "min"))
    del namespace["UA"]
    lost = 0.35 * 4.18 * 65 * (1 - math.exp(-1.2 / (0.35 * 4180) * 1800))
    namespace["Q_lost"] = Quantity(lost, "kJ")
    source = """t = kj.Variable("min")
T = Unknown("degC", of=t)
UA = Unknown("W/K")
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)  #[solve=METHOD]
T(t_0) == T_0
Q_lost == kj.Integral(UA*(T - T_inf), (t, t_0, t_1))
""".replace("METHOD", method)
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "**Solved** lines 5, 6 and 7 for $T$, $\\mathrm{UA}$" in output
    assert namespace["UA"].to("W/K").magnitude == pytest.approx(1.2, rel=1e-6)


def _decay(**more):
    """The values of the integral equations below"""
    return {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "k": Quantity(0.1, "1/s"),
            "t_0": Quantity(0, "s"), "t_1": Quantity(10, "s"), "T_0": Quantity(300, "K"), **more}


DECAY = """t = kj.Variable("s")
s = kj.Variable("s")
T = Unknown("K", of=t)
"""

# dT/dt = -k*(T's average over 0 to t_1): a line, T_0*(1 - t/15) with k = 0.1 1/s and t_1 = 10 s
AVERAGE = DECAY + """kj.d(T)/kj.d(t) == -k*kj.Integral(T, (t, t_0, t_1))/t_1
T(t_0) == T_0
"""


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_integral_of_the_function_over_fixed_limits_is_reported(method):
    namespace = _decay()
    output = Calculations(namespace=namespace, input_string=AVERAGE, solve=method).cell_output
    assert ("**Not solved:** line 5 for $T$: line 5 has $T$ inside an integral: an integral equation isn't solved "
            "yet. The integral's limits are fixed, so it's a single value: give it a name of its own first, "
            "`I = kj.Integral(...)` on a line before, and use the name in line 5") in output
    assert "**Solved**" not in output and "T" not in namespace


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_integral_given_a_name_is_solved_with_the_function(method):
    # what the report above says to do
    namespace = _decay()
    source = AVERAGE.replace("kj.d(T)/kj.d(t) == -k*kj.Integral(T, (t, t_0, t_1))/t_1",
                             "I = kj.Integral(T, (t, t_0, t_1))\nkj.d(T)/kj.d(t) == -k*I/t_1")
    Calculations(namespace=namespace, input_string=source, solve=method)
    assert namespace["I"].to("K*s").magnitude == pytest.approx(2000, rel=1e-7)
    for time in (0, 4, 10):
        assert namespace["T"](Quantity(time, "s")).to("K").magnitude == pytest.approx(300 * (1 - time / 15), rel=1e-7)


def test_two_integrals_over_fixed_limits_each_need_a_name():
    namespace = _decay()
    source = AVERAGE.replace("/t_1\n", "/t_1 + k*kj.Integral(t*T, (t, t_0, t_1))/t_1**2\n")
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "The integrals' limits are fixed, so each is a single value" in output
    assert "T" not in namespace


@pytest.mark.parametrize("method", ["auto", "numeric"])
@pytest.mark.parametrize("equations", [
    "T == T_0 - k*kj.Integral(T(s), (s, t_0, t))",
    "T == T_0 - k**2*kj.Integral((t - s)*T(s), (s, t_0, t_1))",  # fixed limits, but t is in what's integrated
    "kj.d(T)/kj.d(t) == -k**2*kj.Integral(T(s), (s, t_0, t))\nT(t_0) == T_0",
])
def test_an_integral_that_changes_with_the_variable_is_reported(equations, method):
    namespace = _decay()
    output = Calculations(namespace=namespace, input_string=DECAY + equations, solve=method).cell_output
    assert "line 5 has $T$ inside an integral: an integral equation isn't solved yet" in output
    assert "limits are fixed" not in output
    assert "**Solved**" not in output and "T" not in namespace


def test_a_system_with_an_integral_equation_is_reported():
    namespace = _decay()
    source = DECAY + """y = Unknown("K", of=t)
T == T_0 - k*y*t_1
y == kj.Integral(T(s), (s, t_0, t))/t_1
"""
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "line 7 has $T$ inside an integral: an integral equation isn't solved yet" in output
    assert "**Solved**" not in output and "T" not in namespace and "y" not in namespace


def test_an_integral_equation_in_plain_python_gives_a_warning():
    t, s = kj.Variable("s"), kj.Variable("s")
    T = kj.Unknown("K", of=t)  # noqa: F841 (the equations' names)
    k, t_0, T_0 = Quantity(0.1, "1/s"), Quantity(0, "s"), Quantity(300, "K")  # noqa: F841
    with pytest.warns(UserWarning, match="has T inside an integral"):
        found = kj.solve("T = T_0 - k*kj.Integral(T(s), (s, t_0, t))")
    with pytest.raises(KeyError, match="an integral equation isn't solved yet"):
        found["T"]


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_the_derivative_of_an_integral_up_to_the_variable_is_solved(method):
    # d/dt of T's integral from t_0 to t is T: no integral is left
    namespace = _decay()
    source = DECAY + """kj.d(T)/kj.d(t) == -k*kj.d(kj.Integral(T(s), (s, t_0, t)))/kj.d(t)
T(t_0) == T_0
"""
    Calculations(namespace=namespace, input_string=source, solve=method)
    assert namespace["T"](Quantity(5, "s")).to("K").magnitude == pytest.approx(300 * math.exp(-0.5), rel=1e-6)


def test_an_integral_of_a_solved_function_gives_another_function():
    namespace = _decay()
    source = DECAY + "kj.d(T)/kj.d(t) == -k*T\nT(t_0) == T_0\n"
    Calculations(namespace=namespace, input_string=source, solve=True)
    source = 'y = Unknown("K", of=t)\ny == T_0 - k*kj.Integral(T(s), (s, t_0, t))\n'
    Calculations(namespace=namespace, input_string=source, solve=True)
    assert namespace["y"](Quantity(5, "s")).to("K").magnitude == pytest.approx(300 * math.exp(-0.5), rel=1e-7)


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_unknown_limit_is_solved(method):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "Q": Quantity(150, "J"),
                 "t_0": Quantity(0, "s")}
    source = """t = kj.Variable("s")
t_x = Unknown("s")
Q == kj.Integral(Quantity(3, "W/s")*t, (t, t_0, t_x))  #[solve=METHOD]
""".replace("METHOD", method)
    Calculations(namespace=namespace, input_string=source, solve=True)
    assert namespace["t_x"].to("s").magnitude == pytest.approx(10.0, rel=1e-7)


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_integral_with_no_limits_is_a_function(method):
    namespace = _mug()
    source = MUG.replace("T(t_0) == T_0", f"T(t_0) == T_0  #[solve={method}]") + "E = kj.Integral(UA*(T - T_inf), t)\n"
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    E = namespace["E"]
    assert isinstance(E, calculus.SolvedFunction)
    assert E(Quantity(0, "min")).to("kJ").magnitude == pytest.approx(0.0, abs=1e-9)
    lost = 0.35 * 4.18 * (85 - _exact(namespace, 30))
    assert E(Quantity(30, "min")).to("kJ").magnitude == pytest.approx(lost, rel=1e-7)
    if method == "auto":
        assert r"e^{- 0.049214 t} \right)" in output
    else:
        assert r"\text{integrated numerically, from } t = 0" in output
    # its derivative is the integrand
    rate = (kj.d(E) / kj.d(namespace["t"]))(Quantity(30, "min")).to("W").magnitude
    assert rate == pytest.approx(1.2 * (_exact(namespace, 30) - 20), rel=1e-7)


# ---------------------------------------------------------------- systems


TWO = """t = kj.Variable("min")
T_1 = Unknown("degC", of=t)
T_2 = Unknown("degC", of=t)
kj.d(T_1)/kj.d(t) == -k*(T_1 - T_2)  #[solve=METHOD]
kj.d(T_2)/kj.d(t) == k*(T_1 - T_2)
T_1(t_0) == T_10
T_2(t_0) == T_20
T_1e = T_1(t_1)
"""


def _two(**more):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "k": Quantity(0.1, "1/min"),
                 "t_0": Quantity(0, "min"), "t_1": Quantity(5, "min"), "T_10": Quantity(80, "degC"),
                 "T_20": Quantity(20, "degC")}
    namespace.update(more)
    return namespace


def _two_exact(minutes, k=0.1):
    """Two bodies exchanging heat: the mean stays, the difference decays"""
    return 50 + 30 * math.exp(-2 * k * minutes)


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_a_system_of_two_functions_is_solved(method):
    namespace = _two()
    output = Calculations(namespace=namespace, input_string=TWO.replace("METHOD", method), solve=True).cell_output
    how = "symbolically" if method == "auto" else "numerically"
    assert f"**Solved** lines 5, 6, 7 and 8 for $T_{{1}}$, $T_{{2}}$, {how}" in output
    assert namespace["T_1e"].to("degC").magnitude == pytest.approx(_two_exact(5), rel=1e-7)
    at = Quantity(12, "min")
    total = namespace["T_1"](at).to("K").magnitude + namespace["T_2"](at).to("K").magnitude
    assert total == pytest.approx(2 * (50 + 273.15), rel=1e-9)


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_unknown_in_a_system_takes_one_more_condition(method):
    namespace = _two(T_1x=Quantity(_two_exact(5, k=0.3), "degC"))
    del namespace["k"]
    source = TWO.replace("T_1e = T_1(t_1)\n", "T_1(t_1) == T_1x\n").replace(
        "T_2 = Unknown", "k = Unknown('1/min')\nT_2 = Unknown")
    Calculations(namespace=namespace, input_string=source.replace("METHOD", method), solve=True)
    assert namespace["k"].to("1/min").magnitude == pytest.approx(0.3, rel=1e-6)


def test_a_second_order_system_two_masses_on_springs():
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "w": Quantity(2, "1/s"),
                 "t_0": Quantity(0, "s"), "t_1": Quantity(1.3, "s")}
    source = """t = kj.Variable("s")
x_1 = Unknown("m", of=t)
x_2 = Unknown("m", of=t)
kj.d(x_1, 2)/kj.d(t)**2 == -2*w**2*x_1 + w**2*x_2  #[solve=numeric]
kj.d(x_2, 2)/kj.d(t)**2 == w**2*x_1 - 2*w**2*x_2
x_1(t_0) == Quantity(1, "m")
x_2(t_0) == Quantity(1, "m")
kj.at(kj.d(x_1)/kj.d(t), t=t_0) == Quantity(0, "m/s")
kj.at(kj.d(x_2)/kj.d(t), t=t_0) == Quantity(0, "m/s")
"""
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "**Solved** lines 5, 6, 7, 8, 9 and 10 for $x_{1}$, $x_{2}$, numerically" in output
    # the in-phase mode: both move as cos(w t)
    for name in ("x_1", "x_2"):
        assert namespace[name](namespace["t_1"]).to("m").magnitude == pytest.approx(math.cos(2.6), abs=1e-7)
    velocity = (kj.d(namespace["x_1"]) / kj.d(namespace["t"]))(namespace["t_1"]).to("m/s").magnitude
    assert velocity == pytest.approx(-2 * math.sin(2.6), abs=1e-6)


def test_a_system_short_of_equations_waits():
    namespace = _two()
    source = TWO.replace("kj.d(T_2)/kj.d(t) == k*(T_1 - T_2)\n", "")
    output = Calculations(namespace=namespace, input_string=source.replace("METHOD", "auto"), solve=True).cell_output
    assert "Solved" not in output and "T_1" not in namespace


# ---------------------------------------------------------------- equations with no derivative


IMPLIED = """t = kj.Variable("min")
T = Unknown("degC", of=t)
q = UA*(T - T_inf)
m*c_p*kj.d(T)/kj.d(t) == -q  #[solve=METHOD]
T(t_0) == T_0
"""


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_a_name_given_an_expression_of_an_unknown_function_is_one(method):
    namespace = _mug()
    output = Calculations(namespace=namespace, input_string=IMPLIED.replace("METHOD", method),
                          solve=True).cell_output
    how = "symbolically" if method == "auto" else "numerically"
    assert f"**Solved** lines 4, 5 and 6 for $q$, $T$, {how}" in output
    at = Quantity(30, "min")
    assert namespace["T"](at).to("degC").magnitude == pytest.approx(_exact(namespace, 30), rel=1e-7)
    assert namespace["q"](at).to("W").magnitude == pytest.approx(1.2 * (_exact(namespace, 30) - 20), rel=1e-7)
    if method == "auto":
        assert r"&= 78.0 e^{- 0.049214 t}\ \mathrm{W}" in output


def test_an_implied_function_is_an_unknown_function():
    namespace = _mug()
    Calculations(namespace=namespace, input_string=IMPLIED.replace("  #[solve=METHOD]", ""))
    entry = unknowns.registry(namespace).entries["q"]
    assert calculus.is_function(entry.value) and entry.value.units == Quantity(1, "W").units


def test_an_integral_of_an_unknown_function_is_not_a_function():
    namespace = _mug(t_1=Quantity(30, "min"))
    Calculations(namespace=namespace, input_string=LOST.replace("  #[solve=METHOD]", ""))
    entry = unknowns.registry(namespace).entries["Q_lost"]
    assert not calculus.is_function(entry.value)


OFFSET = """t = kj.Variable("min")
T_1 = Unknown("degC", of=t)
T_2 = Unknown("degC", of=t)
kj.d(T_1)/kj.d(t) == -k*(T_2 - T_inf)  #[solve=METHOD]
T_2 == T_1 - dT
T_1(t_0) == T_10
"""


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_an_equation_with_no_derivative_in_a_system(method):
    namespace = _two(T_inf=Quantity(20, "degC"), dT=Quantity(5, "delta_degC"))
    output = Calculations(namespace=namespace, input_string=OFFSET.replace("METHOD", method),
                          solve=True).cell_output
    assert "**Solved** lines 5, 6 and 7 for $T_{1}$, $T_{2}$" in output
    at = Quantity(10, "min")
    exact = 25 + 55 * math.exp(-1.0)
    assert namespace["T_1"](at).to("degC").magnitude == pytest.approx(exact, rel=1e-7)
    assert namespace["T_2"](at).to("degC").magnitude == pytest.approx(exact - 5, rel=1e-7)


def test_a_function_given_by_a_solved_one():
    namespace = _mug()
    source = MUG + 'T_s = Unknown("degC", of=t)\nT_s == T - Quantity(5, "delta_degC")\n'
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "**Solved** line 7 for $T_{s}$, symbolically" in output
    at = Quantity(30, "min")
    assert namespace["T_s"](at).to("degC").magnitude == pytest.approx(_exact(namespace, 30) - 5, rel=1e-7)


SQUARE = """x = kj.Variable("s")
z = Unknown("", of=x)
y = Unknown("", of=x)
kj.d(z)/kj.d(x) == -y*Quantity(1, "1/s")
y**2 == z
z(x_0) == Quantity(4, "")
"""


def test_an_equation_with_more_than_one_solution_for_a_function_is_reported():
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "x_0": Quantity(0, "s")}
    output = Calculations(namespace=namespace, input_string=SQUARE, solve=True).cell_output
    assert "line 6 has more than one solution for $y$" in output
    assert "y" not in namespace


def test_a_function_with_no_derivative_needs_an_equation_with_none():
    namespace = _two(T_inf=Quantity(20, "degC"))
    source = OFFSET.replace("T_2 == T_1 - dT", "kj.d(T_1)/kj.d(t) == -k*(T_1 - T_2)")
    output = Calculations(namespace=namespace, input_string=source.replace("METHOD", "auto"),
                          solve=True).cell_output
    assert ("$T_{2}$ has no derivative in lines 5 and 6: each needs an equation with no derivative to give it, "
            "and of those there's none") in output


def test_a_constraint_between_functions_with_derivatives_is_not_solved_yet():
    namespace = _two(dT=Quantity(5, "delta_degC"))
    source = TWO.replace("kj.d(T_2)/kj.d(t) == k*(T_1 - T_2)", "T_2 == T_1 - dT")
    source = source.replace("kj.d(T_1)/kj.d(t) == -k*(T_1 - T_2)",
                            "kj.d(T_1)/kj.d(t) + kj.d(T_2)/kj.d(t) == -k*(T_1 - T_2)")
    output = Calculations(namespace=namespace, input_string=source.replace("METHOD", "auto"),
                          solve=True).cell_output
    assert "line 6 has no derivative but ties functions that have one" in output


# ---------------------------------------------------------------- call forms


CALLED = """m*c_p*kj.d(T_c)/kj.d(t) == -UA*(T_c - T_inf)
T_c(t=t_0) == T_0
"""


def _columns(**more):
    """A notebook's namespace: the symbols' table columns (T, x, q, ...),
    then the mug's values"""
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    namespace.update(_mug(**more))
    return namespace


def test_a_derivative_of_undefined_names_makes_the_function_and_variable():
    namespace = _mug()
    output = Calculations(namespace=namespace, input_string=CALLED, solve=True).cell_output
    assert "**Solved** lines 2 and 3 for $T_{c}$, symbolically" in output
    assert calculus.is_variable(namespace["t"]) and namespace["t"].units == Quantity(1, "min").units
    at = Quantity(30, "min")
    assert namespace["T_c"](at).to("degC").magnitude == pytest.approx(_exact(namespace, 30), rel=1e-7)
    assert namespace["T_c"](t=at) == namespace["T_c"](at)  # a point by its variable's name
    assert namespace["T_c"](namespace["t"]) is namespace["T_c"]  # T_c(t): the function itself
    assert "- $t$ is an independent variable; used on lines 2 and 3; units min from `t_0`" in output


def test_a_call_with_a_variables_name_is_the_function():
    namespace = _mug()
    source = "m*c_p*kj.d(T_c(t))/kj.d(t) == -UA*(T_c(t) - T_inf)\nT_c(t_0) == T_0\n"
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "**Solved** lines 2 and 3 for $T_{c}$, symbolically" in output
    # no point with units before the equation: t takes its setting's
    assert namespace["t"].units == Quantity(1, "s").units
    assert "units s, its `solver.variables` setting" in output
    assert namespace["T_c"](Quantity(30, "min")).to("degC").magnitude == pytest.approx(_exact(namespace, 30), rel=1e-7)


def test_a_variables_units_follow_the_setting():
    params["solver.variables"] = {"t": "min"}
    namespace = _mug()
    Calculations(namespace=namespace, input_string="kj.d(T_c)/kj.d(t) == Quantity(1, 'K/min')\n")
    assert namespace["t"].units == Quantity(1, "min").units


def test_a_variables_setting_takes_units_pint_knows():
    from kilojoule import ParameterError

    with pytest.raises(ParameterError, match="pint doesn't know"):
        params["solver.variables"] = {"t": "fortnights2"}


def test_a_call_at_a_value_doesnt_make_a_function():
    namespace = _mug()
    with pytest.raises(TypeError, match=r"T_c isn't defined\. .* T_c\(t\), or give a point with it, T_c\(t=t_0\)"):
        Calculations(namespace=namespace, input_string="T_c(t_0) == T_0\n")
    assert "T_c" not in namespace and "t" not in namespace


def test_a_keyword_call_makes_the_variable_with_the_points_units():
    namespace = _columns(h=Quantity(10, "W/m^2/K"), R_o=Quantity(0.05, "m"), T_s=Quantity(80, "degC"))
    output = Calculations(namespace=namespace, input_string="q(r=R_o) == h*(T_s - T_inf)\n").cell_output
    assert calculus.is_variable(namespace["r"]) and namespace["r"].units == Quantity(1, "m").units
    entry = unknowns.registry(namespace).entries["q"]
    # q's name gives the processes column's kJ/kg; the equation's W/m² fit it
    assert calculus.is_function(entry.value) and entry.value.units == Quantity(1, "W/m^2").units
    assert r"\left( R_{o} \right) &=" in output
    assert "units m from `R_o`" in output


def test_a_defined_name_isnt_made_a_variable():
    namespace = _mug(r=Quantity(1, "m"), R_o=Quantity(0.05, "m"))
    with pytest.raises(TypeError, match="r is already defined, so it can't be q_s's variable"):
        Calculations(namespace=namespace, input_string="q_s(r=R_o) == Quantity(1, 'W/m^2')\n")


def test_a_column_name_becomes_the_function():
    namespace = _columns()
    source = CALLED.replace("T_c", "T")
    first = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert isinstance(namespace["T"], calculus.SolvedFunction)
    assert ("- $T$ is a function of $t$; used on lines 2 and 3. T was the `kj.states` column before; it's the "
            "function now, so `T[...]` isn't the table's in this notebook") in first
    with pytest.raises(TypeError, match=r"T is a function of t here, so T\[\.\.\.\] isn't a table entry"):
        Calculations(namespace=namespace, input_string="T[2]\n")
    # run again: the same
    assert Calculations(namespace=namespace, input_string=source, solve=True).cell_output == first


def test_a_boundary_value_problem_with_no_declarations():
    namespace = _columns(m_fin=Quantity(20, "1/m"), theta_b=Quantity(60, "delta_degC"), L=Quantity(0.1, "m"),
                         x_0=Quantity(0, "m"))
    source = """kj.d(theta, 2)/kj.d(x)**2 == m_fin**2*theta
theta(x=x_0) == theta_b
kj.at(kj.d(theta)/kj.d(x), x=L) == Quantity(0, "K/m")
theta_L = theta(L)
"""
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    # theta's name gives no units: line 3's
    assert "**Solved** lines 2, 3 and 4 for $\\theta$, symbolically" in output
    assert namespace["theta_L"].to("delta_degC").magnitude == pytest.approx(60 / math.cosh(2.0), rel=1e-6)
    assert "x is the `kj.states` column too: `x[...]` is still the table's" in output


HEAT = """kj.d(T(t, x))/kj.d(t) == alpha*kj.d(T, 2)/kj.d(x)**2
T(t=0, x=x) == T_i
T(t, x=0) == T_s
"""


def test_a_function_of_two_variables_waits_for_its_conditions():
    namespace = _columns(alpha=Quantity(1e-5, "m^2/s"), T_i=Quantity(20, "degC"), T_s=Quantity(100, "degC"))
    output = Calculations(namespace=namespace, input_string=HEAT, solve=True).cell_output
    T = unknowns.registry(namespace).entries["T"].value
    assert [str(v.magnitude) for v in calculus.function_variables(T)] == ["t", "x"]
    # its derivatives are partial, its points in its variables' order
    assert r"\frac{ \partial " + UNKNOWN + r"T}}}\left( t, x \right) }{ \partial t }" in output
    assert r"{\partial x}^{2}" in output
    assert UNKNOWN + r"T}}}\left( 0, x \right) &= T_{i}" in output
    assert UNKNOWN + r"T}}}\left( t, 0 \right) &= T_{s}" in output
    assert "olved:**" not in output
    assert ("is an unknown function of $t$ and $x$; used on lines 2, 3 and 4; units K from its name; its partial "
            "differential equation needs 3 conditions and has 2: $T$ at the start of $t$, for every $x$, and one at each "
            "end of $x$, for every $t$") in output


def test_a_function_of_two_variables_in_plain_python():
    t, x = kj.Variable("s"), kj.Variable("m")
    T = kj.Unknown("degC", of=(t, x))
    assert calculus.is_function(T) and len(calculus.function_variables(T)) == 2
    assert T(t, x) is T
    at = T(t, Quantity(10, "cm"))  # T(t, 0.1): a function of t still, not one itself
    assert at.magnitude.args[1] == pytest.approx(0.1) and not calculus.is_function(at)
    with pytest.raises(TypeError, match="in plain Python a variable has no name"):
        T(x=Quantity(10, "cm"))
    partial = kj.d(T)/kj.d(x)
    assert partial.units == Quantity(1, "K/m").units
    with pytest.raises(TypeError, match="takes at most 2 values"):
        T(t, x, x)
    with pytest.raises(TypeError, match="of= takes each variable once"):
        kj.Unknown("K", of=(t, t))


def test_an_unknown_function_takes_its_variables_name():
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    assert T(t=Quantity(1, "hr")).magnitude.args == (60,)
    assert T(t) is T
    with pytest.raises(TypeError, match="takes one value of"):
        T()
    namespace = _mug()
    Calculations(namespace=namespace, input_string=MUG)
    with pytest.raises(TypeError, match="T is a function of t, not x: T\\(t=a\\)"):
        unknowns.registry(namespace).entries["T"].value(x=Quantity(1, "hr"))


# ---------------------------------------------------------------- conduction


def _wall(**more):
    """A concrete wall with heat generation, convection on both faces"""
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    namespace.update({"L": Quantity(0.3, "m"), "k": Quantity(1.407, "W/m/K"), "qdot": Quantity(600, "W/m^3"),
                      "U": Quantity(5, "W/m^2/K"), "U_2": Quantity(15, "W/m^2/K"),
                      "T_inf": Quantity(-5, "degC")})
    namespace.update(more)
    return namespace


WALL = """k*kj.d(T_w, 2)/kj.d(x)**2 + qdot == 0
-k*kj.at(kj.d(T_w)/kj.d(x), x=L) == U_2*(T_w(x=L) - T_inf)
k*kj.at(kj.d(T_w)/kj.d(x), x=-L) == U*(T_w(x=-L) - T_inf)
"""


def test_a_bare_zero_side_has_the_other_sides_units():
    namespace = _wall(U_2=Quantity(5, "W/m^2/K"))
    output = Calculations(namespace=namespace, input_string=WALL, solve=True).cell_output
    assert "Not used" not in output
    # floats in a second-order equation: solved in closed form, within the time limit
    assert "**Solved** lines 2, 3 and 4 for $T_{w}$, symbolically" in output
    T_s = -5 + 600 * 0.3 / 5
    centre = namespace["T_w"](Quantity(0, "m")).to("degC").magnitude
    assert centre == pytest.approx(T_s + 600 * 0.3**2 / (2 * 1.407), rel=1e-9)


def test_where_a_solved_function_peaks():
    namespace = _wall()
    source = WALL + "x_max = Unknown('m', bounds=(-L, L))\nkj.at(kj.d(T_w)/kj.d(x), x=x_max) == Quantity(0, 'K/m')\n"
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "**Solved** line 6 for $x_{\\mathrm{max}}$, symbolically" in output
    x_max = namespace["x_max"]
    T_w = namespace["T_w"]
    assert -0.3 < x_max.to("m").magnitude < 0  # toward the face that keeps its forms
    slope = kj.d(T_w) / kj.d(namespace["x"])
    assert slope(x_max).to("K/m").magnitude == pytest.approx(0, abs=1e-9)
    peak = T_w(x_max).to("K").magnitude
    assert peak > T_w(Quantity(-0.1, "m")).to("K").magnitude and peak > T_w(Quantity(0, "m")).to("K").magnitude


WIRE = """k/r*kj.d(r*kj.d(T)/kj.d(r))/kj.d(r) + qdot == 0
kj.at(r*kj.d(T)/kj.d(r), r=Quantity(0, 'mm')) == Quantity(0, 'K')
T(r=r_o) == T_s
"""


def test_a_cylinder_with_its_condition_at_the_center():
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    namespace.update({"r_o": Quantity(0.5, "mm"), "k": Quantity(12, "W/m/K"), "qdot": Quantity(5e7, "W/m^3"),
                      "T_s": Quantity(150, "degC")})
    output = Calculations(namespace=namespace, input_string=WIRE, solve=True).cell_output
    # d(r*dT/dr)/dr is second order: both conditions are used, and r*dT/dr at r = 0 isn't 0 before T is known
    assert "**Solved** lines 2, 3 and 4 for $T$, symbolically" in output
    assert "-0.0" not in output  # a zero is shown without its sign
    rise = namespace["T"](Quantity(0, "mm")).to("degC").magnitude - 150
    assert rise == pytest.approx(5e7 * 0.5e-3**2 / (4 * 12), rel=1e-9)


OSCILLATOR = """t = kj.Variable("s")
y = Unknown("m", of=t)
m*kj.d(y, 2)/kj.d(t)**2 + c*kj.d(y)/kj.d(t) + k_s*y == F  #[solve=METHOD]
y(t_0) == Quantity(0, "m")
kj.at(kj.d(y)/kj.d(t), t=t_0) == Quantity(0, "m/s")
y_1 = y(t_1)
"""


@pytest.mark.parametrize("method", ["symbolic", "numeric"])
def test_an_oscillating_solution_is_real(method):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "m": Quantity(2.5, "kg"),
                 "c": Quantity(0.3, "N*s/m"), "k_s": Quantity(40.0, "N/m"), "F": Quantity(1.0, "N"),
                 "t_0": Quantity(0, "s"), "t_1": Quantity(1.7, "s")}
    output = Calculations(namespace=namespace, input_string=OSCILLATOR.replace("METHOD", method),
                          solve=True).cell_output
    assert "**Solved**" in output
    # underdamped: x = F/k (1 - e^(-zeta w t) (cos(wd t) + zeta w/wd sin(wd t)))
    w = math.sqrt(40 / 2.5)
    zeta = 0.3 / (2 * math.sqrt(40 * 2.5))
    wd = w * math.sqrt(1 - zeta**2)
    exact = 1 / 40 * (1 - math.exp(-zeta * w * 1.7) * (math.cos(wd * 1.7) + zeta * w / wd * math.sin(wd * 1.7)))
    assert namespace["y_1"].to("m").magnitude == pytest.approx(exact, rel=1e-6)


def test_a_side_that_agrees_with_zero_is_shown_as_zero():
    namespace = _wall()
    source = WALL + "x_max = Unknown('m', bounds=(-L, L))\nkj.at(kj.d(T_w)/kj.d(x), x=x_max) == 0\n"
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "10^{-1" not in output  # float noise in the slope at the peak
    assert r"0\ \frac{\mathrm{K}}{\mathrm{m}} &= 0 \quad \checkmark" in output


def test_a_bare_zero_does_not_set_a_functions_units():
    # the values are given in the cell that solves, so the heat equation can't be worked out when T's
    # units are settled; the condition r*dT/dr == 0 mustn't make T dimensionless
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    source = ("r_o = Quantity(0.5, 'mm')\nk = Quantity(12, 'W/m/K')\nqdot = Quantity(5e7, 'W/m^3')\n"
              "T_s = Quantity(150, 'degC')\n" + WIRE.replace("Quantity(0, 'K')", "0"))
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    assert "**Solved** lines 6, 7 and 8 for $T$, symbolically" in output
    assert "dimensionless" not in output
