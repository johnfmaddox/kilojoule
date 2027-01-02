"""Tests for the symbolic steps of a solution with calculus in it: a differential equation's integrations or separated
variables, its general solution, each condition with it, the constants
and the solution in the notebook's names; an integral's antiderivative
between its limits. Steps that can't be written leave the report as it
was, and those that run out of time are named in it."""

import re

import pytest
import sympy

import _reports
import kilojoule as kj
from kilojoule import params
from kilojoule._showcalc import calculus, steps, unknowns
from kilojoule._showcalc.width import PAGE, printed_width
from kilojoule._showcalc.render import NEXT_ROW
from kilojoule.display import Calculations
from kilojoule.units import Quantity

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _namespace(**more):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown,
                 "m": Quantity(0.35, "kg"), "c_p": Quantity(4.18, "kJ/kg/K"), "UA": Quantity(1.2, "W/K"),
                 "T_inf": Quantity(20, "degC"), "T_0": Quantity(85, "degC"), "t_0": Quantity(0, "min")}
    namespace.update(more)
    return namespace


def _run(source, namespace, solve=True):
    return Calculations(namespace=namespace, input_string=source, solve=solve).cell_output


MUG = '''t = kj.Variable("min")
T = Unknown("degC", of=t)
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
T(t_0) == T_0
'''

EXPONENT = r"e^{- \frac{\mathrm{UA} \cdot t}{m \cdot c_{p}}}"

WALL = '''x = kj.Variable("m")
T = Unknown("degC", of=x)
k*kj.d(T, 2)/kj.d(x)**2 + qdot == 0
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0
T(L) == T_s
'''


def _wall(**more):
    return _namespace(k=Quantity(1.4, "W/m/K"), qdot=Quantity(600, "W/m^3"), L=Quantity(0.1, "m"),
                      T_s=Quantity(30, "degC"), x_0=Quantity(0, "m"), **more)


# ---------------------------------------------------------------- differential equations


def test_a_first_order_equation_is_separated_integrated_and_given_its_condition():
    rows = _reports.rows(_run(MUG, _namespace()))
    assert rows == [
        r"\int \frac{ \mathrm{d} T }{ T - T_{\infty} } = - \int \frac{\mathrm{UA}}{m \cdot c_{p}} \,\mathrm{d} t"
        r" \qquad \text{(separating the variables)}",
        r"= - \frac{\mathrm{UA}}{m \cdot c_{p}} \int \,\mathrm{d} t"
        r" \qquad \text{(moving the constants out of the integral)}",
        r"\ln{\left(T - T_{\infty} \right)} = - \frac{\mathrm{UA} \cdot t}{m \cdot c_{p}} + C"
        r" \qquad \text{(integrating)}",
        rf"T\left( t \right) = C_{{1}} \cdot {EXPONENT} + T_{{\infty}} \qquad \text{{(general solution)}}",
        r"T\left( t_{0} \right) = T_{0} \qquad \text{(initial condition: known temperature, line 5)}",
        r"C_{1} + T_{\infty} = T_{0} \qquad \text{(from the general solution)}",
        r"C_{1} = T_{0} - T_{\infty} \qquad \text{(solving for the constant)}",
        rf"T\left( t \right) = \left(T_{{0}} - T_{{\infty}}\right) \cdot {EXPONENT} + T_{{\infty}}"
        r" \qquad \text{(putting the constant in)}",
        r"= \left( 20.0 + 65.0 e^{- 0.049214 t} \right)\ \mathrm{{}^{\circ}C}\quad "
        r"\left( t\ \text{in}\ \mathrm{min} \right)",
    ]


def test_a_point_that_isnt_zero_keeps_its_name():
    rows = _reports.rows(_run(MUG, _namespace(t_0=Quantity(5, "min"))))
    assert r"C_{1} \cdot e^{- \frac{\mathrm{UA} \cdot t_{0}}{m \cdot c_{p}}} + T_{\infty} = T_{0}" in rows[5]
    assert r"e^{- \frac{\mathrm{UA} \cdot \left(t - t_{0}\right)}{m \cdot c_{p}}}" in rows[7]


def test_an_equation_with_only_derivatives_is_integrated_step_by_step():
    rows = _reports.rows(_run(WALL, _wall()))
    moved = r" \qquad \text{(moving the constants out of the integral)}"
    assert rows[0] == r"\frac{ \mathrm{d} T }{ \mathrm{d} x } = - \frac{\dot{q}}{k} \int \,\mathrm{d} x" + moved
    assert rows[1] == (r"= - \frac{\dot{q} \cdot x}{k} + C_{1}"
                       r" \qquad \text{(integrating)}")
    # an integral for each term, with its constants
    assert rows[2] == (r"T\left( x \right) = - \frac{\dot{q}}{k} \int x \,\mathrm{d} x + C_{1} \int \,\mathrm{d} x"
                       + moved)
    assert rows[3] == (r"= - \frac{\dot{q} \cdot x^{2}}{2 \cdot k} + C_{1} \cdot x + C_{2}"
                       r" \qquad \text{(general solution)}")
    assert rows[4] == (r"\left. \frac{ \mathrm{d} T }{ \mathrm{d} x } \right|_{ x = x_{0} } = 0"
                       r" \qquad \text{(boundary condition at }x = x_{0}\text{: zero gradient, line 5)}")
    assert rows[5] == r"C_{1} = 0 \qquad \text{(from the general solution)}"
    # a constant its condition gave outright isn't written twice
    assert sum(row.startswith("C_{1} = 0") for row in rows) == 1
    assert (r"C_{2} = T_{s} + \frac{\dot{q} \cdot L^{2}}{2 \cdot k} \qquad \text{(solving for the other constant)}"
            in rows)


def test_a_derivative_of_a_product_is_integrated_as_it_stands():
    source = '''r = kj.Variable("m")
T = Unknown("degC", of=r)
k/r*kj.d(r*kj.d(T)/kj.d(r))/kj.d(r) + qdot == 0
kj.at(r*kj.d(T)/kj.d(r), r=r_0) == 0
T(R) == T_s
'''
    namespace = _namespace(k=Quantity(15, "W/m/K"), qdot=Quantity(2e6, "W/m^3"), R=Quantity(0.02, "m"),
                           T_s=Quantity(80, "degC"), r_0=Quantity(0, "m"))
    rows = _reports.rows(_run(source, namespace))
    assert rows[0].startswith(
        r"r \cdot \frac{ \mathrm{d} T }{ \mathrm{d} r } = - \frac{\dot{q}}{k} \int r \,\mathrm{d} r \qquad")
    assert rows[1].startswith(r"= - \frac{\dot{q} \cdot r^{2}}{2 \cdot k} + C_{1}")
    assert (r"= - \frac{\dot{q}}{2 \cdot k} \int r \,\mathrm{d} r + C_{1} \int \frac{ \mathrm{d} r }{ r } \qquad"
            in rows[2])
    assert r"C_{1} \cdot \ln{\left(r \right)} + C_{2}" in rows[3]
    assert rows[5] == r"C_{1} = 0 \qquad \text{(from the general solution)}"


PIPE = """r = kj.Variable("mm")
T = Unknown("degC", of=r)
kj.d(r*kj.d(T)/kj.d(r))/kj.d(r) == 0
T(r_i) == T_i
"""


def _pipe():
    return _namespace(r_i=Quantity(11.1, "mm"), r_o=Quantity(30.1, "mm"), T_i=Quantity(60, "degC"),
                      T_o=Quantity(26, "degC"), k=Quantity(0.0364, "W/m/K"), h=Quantity(10, "W/m^2/K"))


def test_a_pipes_constants_have_no_temperatures_in_an_exponent():
    rows = _reports.rows(_run(PIPE + "T(r_o) == T_o\n", _pipe()))
    ratio = r"\ln{\left(\frac{r_{i}}{r_{o}} \right)}"
    ends = r"T_{o} \cdot \ln{\left(r_{i} \right)} - T_{i} \cdot \ln{\left(r_{o} \right)}"
    assert rf"C_{{1}} = \frac{{T_{{i}} - T_{{o}}}}{{{ratio}}} \qquad \text{{(solving for the constants)}}" in rows
    assert rf"C_{{2}} = \frac{{{ends}}}{{{ratio}}}" in rows
    assert (rf"T\left( r \right) = \frac{{\left(T_{{i}} - T_{{o}}\right) \cdot \ln{{\left(r \right)}} + {ends}}}{{{ratio}}}"
            r" \qquad \text{(putting the constants in)}") in rows
    # ln with its numbers too, not log, which could be base 10
    assert rows[-1].startswith(r"= \left( 142.03 - 34.082 \ln{\left(r \right)} \right)")


def test_a_pipe_with_convection_has_one_logarithm_of_the_ratio_of_its_radii():
    rows = _reports.rows(_run(PIPE + "-k*kj.at(kj.d(T)/kj.d(r), r=r_o) == h*(T(r_o) - T_inf)\n", _pipe()))
    below = r"{k + r_{o} \cdot h \cdot \ln{\left(\frac{r_{o}}{r_{i}} \right)}}"
    written = [row for row in rows if row.startswith((r"C_{1} = ", r"C_{2} = ", r"T\left( r \right) = \frac"))]
    assert len(written) == 3 and all(below in row for row in written)


def test_powers_in_a_logarithm_are_written_in_front_of_it():
    a, b, n, m, k = sympy.symbols("a b n m k", positive=True)
    z = sympy.Symbol("z")
    log, out = sympy.log, steps._exponents_out_of_logs
    assert out(log(a**n*b**-n)) == n*log(a/b)
    assert out(log(a**n*b**-m)) == n*log(a) - m*log(b)
    assert out(log(b**-n)) == -n*log(b)
    assert out(log(2*a**n/b)) == n*log(a) + log(2/b)
    assert out(log((a**(n + m)*b**-n)**(1/k), evaluate=False)) == ((n + m)*log(a) - n*log(b))/k
    # a number's power stays, and so does one of what may be negative
    for kept in (log(a/b), log(2*a**2), log(z**n), log(a - b)):
        assert out(kept) == kept


def test_a_second_order_equation_has_its_characteristic_equation():
    source = '''x = kj.Variable("m")
T = Unknown("degC", of=x)
k*A_c*kj.d(T, 2)/kj.d(x)**2 == h*P*(T - T_inf)
T(x_b) == T_b
kj.at(kj.d(T)/kj.d(x), x=L) == 0
'''
    namespace = _namespace(k=Quantity(200, "W/m/K"), h=Quantity(25, "W/m^2/K"), P=Quantity(0.04, "m"),
                           A_c=Quantity(1e-4, "m^2"), L=Quantity(0.1, "m"), T_b=Quantity(100, "degC"),
                           x_b=Quantity(0, "m"))
    rows = _reports.rows(_run(source, namespace))
    root = r"\sqrt{\frac{h \cdot P}{k \cdot A_{c}}}"
    assert rows[0] == r"\lambda^{2} - \frac{h \cdot P}{k \cdot A_{c}} = 0 \qquad \text{(characteristic equation)}"
    assert rows[1] == rf"\lambda = - {root},\ {root} \qquad \text{{(its roots)}}"
    assert "general solution" in rows[2] and root in rows[2]
    assert rows[4] == r"C_{1} + C_{2} + T_{\infty} = T_{b} \qquad \text{(from the general solution)}"


@pytest.mark.usefixtures("no_plus_minus")
def test_an_unknown_found_with_the_constants_keeps_its_name_in_the_solution():
    source = MUG.replace("T = Unknown", "UA = Unknown('W/K')\nT = Unknown") + "T(t_1) == T_1\n"
    namespace = _namespace(t_1=Quantity(30, "min"), T_1=Quantity(60, "degC"))
    del namespace["UA"]
    rows = _reports.rows(_run(source, namespace))
    assert (r"\mathrm{UA} = \frac{m \cdot c_{p} \cdot \ln{\left(\frac{T_{\infty} - T_{0}}{T_{\infty} - T_{1}} "
            r"\right)}}{t_{1}} \qquad \text{(solving for the unknown)}") in rows
    assert (rf"T\left( t \right) = \left(T_{{0}} - T_{{\infty}}\right) \cdot {EXPONENT} + T_{{\infty}}"
            r" \qquad \text{(putting the constant in)}") in rows
    assert rows[-1].startswith(r"\mathrm{UA} = 0.3946\ ")  # rounded by its equations' values


def test_a_system_has_each_functions_general_and_particular_solution():
    source = '''t = kj.Variable("min")
T_1 = Unknown("degC", of=t)
T_2 = Unknown("degC", of=t)
kj.d(T_1)/kj.d(t) == -k*(T_1 - T_2)
kj.d(T_2)/kj.d(t) == k*(T_1 - T_2)
T_1(t_0) == T_10
T_2(t_0) == T_20
'''
    namespace = _namespace(k=Quantity(0.1, "1/min"), T_10=Quantity(80, "degC"), T_20=Quantity(20, "degC"))
    rows = _reports.rows(_run(source, namespace))
    assert rows[0].startswith(r"T_{1}\left( t \right) =") and rows[0].endswith(r"\text{(general solution)}")
    assert rows[1].startswith(r"T_{2}\left( t \right) =")
    assert r"C_{1} = \frac{T_{10} + T_{20}}{2} \qquad \text{(solving for the constants)}" in rows
    assert (r"T_{1}\left( t \right) = \frac{\left(T_{10} - T_{20}\right) \cdot e^{- 2 \cdot k \cdot t} + T_{10} + "
            r"T_{20}}{2} \qquad \text{(putting the constants in)}") in rows


def test_a_function_with_no_derivative_is_written_out_first():
    source = MUG.replace("m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)",
                         "q = UA*(T - T_inf)\nm*c_p*kj.d(T)/kj.d(t) == -q")
    rows = _reports.rows(_run(source, _namespace()))
    assert rows[0] == (r"m \cdot c_{p} \cdot \frac{ \mathrm{d} T }{ \mathrm{d} t } = "
                       r"- \mathrm{UA} \cdot \left(T - T_{\infty}\right) \qquad \text{(substituting)}")
    assert (rf"q\left( t \right) = \mathrm{{UA}} \cdot \left(T_{{0}} - T_{{\infty}}\right) \cdot {EXPONENT}"
            r" \qquad \text{(putting the solution into its equation)}") in rows


def test_the_solved_function_keeps_its_form_in_symbols():
    namespace = _namespace()
    _run(MUG, namespace)
    form = namespace["T"].form
    assert isinstance(form, steps.Form)
    assert sorted(form.names.values()) == ["T_0", "T_inf", "UA", "c_p", "m", "t_0"]
    # in base units: 10 min is 600 s
    numbers = dict(form.values)
    numbers[namespace["T"].symbol] = 600.0
    assert float(form.expression.subs(numbers)) == pytest.approx(
        namespace["T"](Quantity(10, "min")).to("K").magnitude)



def test_a_value_typed_in_an_equation_is_written_with_its_units():
    source = MUG.replace("T(t_0) == T_0", 'T(Quantity(5, "min")) == Quantity("88.0 +/- 0.5 degC")')
    namespace = _namespace()
    rows = _reports.rows(_run(source, namespace))
    degrees = r"88.0\ \mathrm{{}^{\circ}C}"
    assert rows[4].startswith(rf"T\left( 5\ \mathrm{{min}} \right) = {degrees} \qquad \text{{(initial condition")
    assert rows[5] == (r"C_{1} \cdot e^{- \frac{\mathrm{UA} \cdot \left( 5\ \mathrm{min} \right)}{m \cdot c_{p}}}"
                       rf" + T_{{\infty}} = {degrees} \qquad \text{{(from the general solution)}}")
    assert rf"\left({degrees} - T_{{\infty}}\right) \cdot" in rows[7] and "t - 5\\ \\mathrm{min}" in rows[7]
    assert not any("361.15" in row for row in rows)
    # and in what's calculated from the solution later
    output = _run('Q = kj.Integral(UA*(T - T_inf), (t, Quantity(5, "min"), Quantity(30, "min")))', namespace)
    assert degrees in output and "361.15" not in output and r"_{ 5\ \mathrm{min} }^{ 30\ \mathrm{min} }" in output


def test_a_typed_value_below_zero_or_in_a_product_is_in_parentheses():
    source = """t = kj.Variable("min")
T = Unknown("degC", of=t)
m*c_p*kj.d(T)/kj.d(t) == -kj.Quantity(1.2, "W/K")*(T - Quantity(-10, "degC"))
T(Quantity(0, "min")) == T_0
"""
    rows = _reports.rows(_run(source, _namespace()))
    below = r"\left( -10\ \mathrm{{}^{\circ}C} \right)"
    assert rf"T - {below} }}" in rows[0]
    # in front of an integral the fraction's bar is enough
    assert r"= - \frac{1.2\ \frac{\mathrm{W}}{\mathrm{K}}}{m \cdot c_{p}} \int \,\mathrm{d} t \qquad" in rows[1]
    assert r"\left( 1.2\ \frac{\mathrm{W}}{\mathrm{K}} \right) \cdot t" in rows[2]
    # (0 min is a 0)
    assert rows[6] == rf"C_{{1}} = T_{{0}} - {below} \qquad \text{{(solving for the constant)}}"

# ---------------------------------------------------------------- when there are none


def test_the_setting_turns_the_steps_off():
    params["display.show"] = "snr"
    namespace = _namespace()
    rows = _reports.rows(_run(MUG, namespace))
    assert len(rows) == 1 and rows[0].startswith(r"T\left( t \right) = \left( 20.0 + 65.0")
    assert namespace["T"].form is None


def test_a_numeric_solution_has_no_steps():
    rows = _reports.rows(_run(MUG, _namespace(), solve="numeric"))
    assert len(rows) == 1 and "numerically" in rows[0]


def test_a_name_that_reads_as_a_constant_of_integration_leaves_the_report_as_it_was():
    source = MUG.replace("T_0", "C1")
    rows = _reports.rows(_run(source, _namespace(C1=Quantity(85, "degC"))))
    assert len(rows) == 1 and rows[0].startswith(r"T\left( t \right) = \left( 20.0 + 65.0")


def test_words_that_fail_leave_the_steps(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(steps._conditions, "described", broken)
    rows = _reports.rows(_run(MUG, _namespace()))
    assert r"T\left( t_{0} \right) = T_{0} \qquad \text{(line 5)}" in rows and len(rows) == 9


def test_steps_that_fail_leave_the_solution(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(steps, "function_steps", broken)
    rows = _reports.rows(_run(MUG, _namespace()))
    assert len(rows) == 1 and rows[0].startswith(r"T\left( t \right) = \left( 20.0 + 65.0")


# ---------------------------------------------------------------- integrals


def test_an_integral_shows_its_antiderivative_between_the_limits():
    source = '''t = kj.Variable("min")
Q = kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_1))
'''
    namespace = _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "min"), t_1=Quantity(30, "min"))
    output = _run(source, namespace)
    # the constant is in front of the integral, and still there once it's integrated
    assert r"&= q_{0} \int_{ t_{0} }^{ t_{1} } e^{- \frac{t}{\tau}} \,\mathrm{d} t \\" in output
    assert r"&= q_{0} \left[ - \tau \cdot e^{- \frac{t}{\tau}} \right]_{ t_{0} }^{ t_{1} } \\" in output
    # t_0 is 0: written as 0 once the limits are put in
    assert r"&= q_{0} \cdot \tau \cdot \left(1 - e^{- \frac{t_{1}}{\tau}}\right) \\" in output
    assert (r"&= 50\ \mathrm{W} \cdot 10\ \mathrm{min} \cdot \left(1 - e^{- \frac{30\ \mathrm{min}}"
            r"{10\ \mathrm{min}}}\right)\\") in output
    assert namespace["Q"].to("kJ").magnitude == pytest.approx(50*600*(1 - 2.718281828459045**-3)/1000)


TEMPERATURES = """T = kj.Variable("K")
dh = kj.Integral(INTEGRAND, (T, T_1, T_2))
"""


@pytest.mark.parametrize("integrand, moved", [
    # a sum: an integral for each term, in the sum's order
    ("a + b*T", r"a \int_{ T_{1} }^{ T_{2} } \,\mathrm{d} T + b \int_{ T_{1} }^{ T_{2} } T \,\mathrm{d} T"),
    ("(a + b*T)/T", r"a \int_{ T_{1} }^{ T_{2} } \frac{ \mathrm{d} T }{ T } + b \int_{ T_{1} }^{ T_{2} } \,\mathrm{d} T"),
    ("T_2 - T", r"T_{2} \int_{ T_{1} }^{ T_{2} } \,\mathrm{d} T - \int_{ T_{1} }^{ T_{2} } T \,\mathrm{d} T"),
    # a factor of all of it, written as one or not
    ("a*(T_2 - T)", r"a \int_{ T_{1} }^{ T_{2} } \left( T_{2} - T \right) \,\mathrm{d} T"),
    ("-a + a*T/T_2", r"- a \int_{ T_{1} }^{ T_{2} } \left( 1 - \frac{T}{T_{2}} \right) \,\mathrm{d} T"),
    ("a", r"a \int_{ T_{1} }^{ T_{2} } \,\mathrm{d} T"),
    ("-T/a", r"- \frac{1}{a} \int_{ T_{1} }^{ T_{2} } T \,\mathrm{d} T"),
    # a value typed in, with its units
    ("Quantity(-3, 'W/K')*T", r"\left( -3\ \frac{\mathrm{W}}{\mathrm{K}} \right) "
                              r"\int_{ T_{1} }^{ T_{2} } T \,\mathrm{d} T"),
])
def test_an_integrals_constants_are_moved_in_front_of_it(integrand, moved):
    namespace = _namespace(a=Quantity(2, "kJ/kg/K"), b=Quantity(0.01, "kJ/kg/K^2"), T_1=Quantity(300, "K"),
                           T_2=Quantity(500, "K"))
    rows = _run(TEMPERATURES.replace("INTEGRAND", integrand), namespace).split("\\\\\n")
    after = next(i for i, row in enumerate(rows) if r"\int" in row) + 1  # the row after the integral as written
    assert rows[after].strip() == "&= " + moved
    assert r"\left[" in rows[after + 1]


@pytest.mark.parametrize("integrand", ["T", "-T", "kj.exp(-T/T_2)", "1/(T + T_1)"])
def test_an_integral_with_no_constants_to_move_has_no_such_row(integrand):
    namespace = _namespace(T_1=Quantity(300, "K"), T_2=Quantity(500, "K"))
    output = _run(TEMPERATURES.replace("INTEGRAND", integrand), namespace)
    assert output.count(r"\int") == 1 and r"\right]_{ T_{1} }^{ T_{2} }" in output


def test_integrating_zero_has_no_row_for_its_constants():
    source = WALL.replace(" + qdot == 0", " == 0").replace("kj.at(kj.d(T)/kj.d(x), x=x_0) == 0", "T(x_0) == T_0")
    rows = _reports.rows(_run(source, _wall()))
    assert rows[0] == r"\frac{ \mathrm{d} T }{ \mathrm{d} x } = C_{1} \qquad \text{(integrating)}"
    assert rows[1].startswith(r"T\left( x \right) = C_{1} \int \,\mathrm{d} x \qquad")


def test_constants_in_front_leave_the_integral_what_it_was():
    x, a, b, c = sympy.symbols("x a b c", positive=True)
    u = sympy.Symbol("u")  # an unknown: its sign isn't known
    for integrand in (a*u - a*x, a*x - a*u, u*x + u*a,
                      a*x, a + b*x, (a + b*x)/x, a*b*x - a*c*x**2, a/x - b*x/(2*c), -a*x - b, sympy.sqrt(a*x),
                      a*sympy.exp(-b*x) + c, (a - b)*x + (b - a), a*(x - b)**2, 2*x/3 - 2*a/3, 0.5*a*x + 0.5*a):
        moved = steps._constants_in_front(sympy.Integral(integrand, x))
        assert all(not constant.has(x) for constant, _ in moved.terms), integrand
        assert sympy.simplify(sum(c*i.function for c, i in moved.terms) - integrand) == 0, integrand


def test_an_integral_of_a_solved_function_uses_its_form_in_symbols():
    namespace = _namespace(t_1=Quantity(30, "min"))
    output = _run(MUG + "Q_lost = kj.Integral(UA*(T - T_inf), (t, t_0, t_1))\n", namespace)
    lines = output[output.rindex("Q_{\\mathrm{lost}}"):]
    front = r"\mathrm{UA} \cdot \left(T_{0} - T_{\infty}\right)"
    assert rf"&= {front} \int_{{ t_{{0}} }}^{{ t_{{1}} }} {EXPONENT} \,\mathrm{{d}} t \\" in lines
    assert rf"&= {front} \left[ - \frac{{m \cdot c_{{p}} \cdot {EXPONENT}}}{{\mathrm{{UA}}}} \right]" in lines
    assert r"\mathrm{d} t \\" in lines  # the integral as written comes first


def test_an_integral_with_no_steps_is_shown_as_before():
    params["display.show"] = "snr"
    source = '''t = kj.Variable("min")
Q = kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_1))
'''
    output = _run(source, _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "min"), t_1=Quantity(30, "min")))
    assert "\\right]_{" not in output
    assert r"\int_{ 0\ \mathrm{min} }^{ 30\ \mathrm{min} }" in output


#: a heat rate given a name, which has its numbers in it: the steps do too
NAMED = "t = kj.Variable('s')\nq = q_0*kj.exp(-t/tau)\n"
WHOLE = "kj.Integral(q, (t, Quantity(0, 's'), Quantity(20, 's')))"


def _named():
    return _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "s"))


def _last_block(output) -> list:
    block = output[output.rindex("\\begin{align}") + len("\\begin{align}"):output.rindex("\\end{align}")]
    return [row.strip() for row in block.split("\\\\\n")]


def test_steps_with_the_numbers_in_them_have_no_second_row_of_them():
    rows = _last_block(_run(f"{NAMED}Q = {WHOLE}   #[show=Snr]\n", _named()))
    squeezed = [row.replace(" ", "") for row in rows]
    assert len(set(squeezed)) == len(squeezed) >= 4
    assert "e^{" in rows[-2] and "\\int" not in rows[-2]  # what the antiderivative comes to
    assert rows[-1] == r"&= 432.33\ \mathrm{s} \cdot \mathrm{W}"  # on a row of its own, as after the numbers


def test_steps_in_names_still_have_the_numbers_after_them():
    source = "t = kj.Variable('s')\nQ = kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_1))   #[show=Snr]\n"
    rows = _last_block(_run(source, _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "s"), t_1=Quantity(20, "s"))))
    assert "q_{0}" in rows[-3] and r"50\ \mathrm{W}" in rows[-2]


def test_a_loop_doesnt_repeat_the_steps_numbers_in_each_pass():
    rows = _last_block(_run(f"{NAMED}Q = {{}}\nfor k in [1, 2]:\n    Q[k] = {WHOLE}   #[show=Snr]\n", _named()))
    assert [row for row in rows if "e^{" in row and "\\int" not in row and "right]_{" not in row] == [
        row for row in rows if "\\in " in row]  # once, on the row with the loop's values


@pytest.mark.parametrize("letters", ["snr", "sr", "s"])
def test_a_rubric_writes_an_integrals_steps_as_rows_with_none_twice(letters):
    from kilojoule.rubric._notebook import equation

    row = r"\frac{3 - 3 \cdot e^{-2}}{10}"
    stages = {"lhs": "Q", "symbolic": r"\int f \,\mathrm{d} t" + NEXT_ROW + row, "numeric": row, "result": "0.26",
              "complex": True}
    text, several = equation(stages, letters)
    assert several and text.startswith(r"$\begin{aligned} Q &= \int") and text.endswith(r"\end{aligned}$")
    assert text.count(row) == 1 and ("0.26" in text) == ("r" in letters)
    assert equation(stages, "nr") == (f"$Q = {row} = 0.26$", False)


def test_an_equation_with_an_integral_shows_the_integral_and_the_unknowns_solution():
    source = '''t = kj.Variable("min")
t_x = Unknown("min")
Q == kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_x))
'''
    namespace = _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "min"), Q=Quantity(20, "kJ"))
    rows = _reports.rows(_run(source, namespace))
    assert rows[0] == (r"\int_{ t_{0} }^{ t_{x} } q_{0} \cdot e^{- \frac{t}{\tau}} \,\mathrm{d} t = "
                       r"q_{0} \int_{ t_{0} }^{ t_{x} } e^{- \frac{t}{\tau}} \,\mathrm{d} t")
    assert rows[1] == r"= q_{0} \left[ - \tau \cdot e^{- \frac{t}{\tau}} \right]_{ t_{0} }^{ t_{x} }"
    assert rows[2] == r"= q_{0} \cdot \tau \cdot \left(1 - e^{- \frac{t_{x}}{\tau}}\right)"
    assert rows[3].startswith(r"t_{x} = \tau \cdot")
    assert rows[4] == r"= 10.986\ \mathrm{min}"


def test_an_integral_condition_is_a_row_of_the_differential_equations_steps():
    source = MUG.replace("T = Unknown", "UA = Unknown('W/K')\nT = Unknown") + (
        "Q_lost == kj.Integral(UA*(T - T_inf), (t, t_0, t_1))\n")
    namespace = _namespace(t_1=Quantity(30, "min"), Q_lost=Quantity(50, "kJ"))
    del namespace["UA"]
    rows = _reports.rows(_run(source, namespace))
    at = next(i for i, row in enumerate(rows) if row.startswith(r"= C_{1} \cdot m \cdot c_{p}"))
    assert rows[at - 1].startswith(r"Q_{\mathrm{lost}} = \int_{ t_{0} }^{ t_{1} }")
    assert rows[at - 1].endswith(r"\text{(integral condition, which gives }\mathrm{UA}\text{, line 7)}")
    assert isinstance(namespace["T"], calculus.SolvedFunction)


# ---------------------------------------------------------------- the time limit

INTEGRAL = """t = kj.Variable("min")
Q = kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_1))
"""


def _heat():
    return _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "min"), t_1=Quantity(20, "min"))


def test_steps_that_run_out_of_time_are_left_out_and_the_report_says_so():
    params["solver.steps_time_limit"] = 0.001
    namespace = _namespace()
    output = _run(MUG, namespace)
    assert ("**Solved** lines 4 and 5 for $T$, symbolically (its steps took longer than 0.001 s and are left out):"
            in output)
    assert len(_reports.rows(output)) == 1 and "general solution" not in output
    # the solution itself is the one it has with its steps
    assert namespace["T"](Quantity(30, "min")).to("degC").magnitude == pytest.approx(34.85, abs=0.01)


@pytest.mark.parametrize("ask", [{"show": "sNr"}, {"symbolic": "line"}])
def test_the_report_says_nothing_of_steps_that_arent_shown(ask):
    params["solver.steps_time_limit"] = 0.001
    for key, value in ask.items():
        params[f"display.{key}"] = value
    assert "**Solved** lines 4 and 5 for $T$, symbolically:" in _run(MUG, _namespace())


def test_a_line_that_leaves_the_steps_out_has_no_note_on_them():
    params["solver.steps_time_limit"] = 0.001
    source = MUG.replace("(T - T_inf)\n", "(T - T_inf)   #[show=s]\n")
    assert source != MUG and "**Solved** lines 4 and 5 for $T$, symbolically:" in _run(source, _namespace())


def test_the_steps_have_longer_than_the_solution(monkeypatch):
    # an equation that's solved has steps to wait for; an integral may have no antiderivative
    from kilojoule._showcalc import solver

    asked, timed = {}, solver._timed

    def recorded(work, limit=None):
        asked.setdefault(work.__qualname__.split(".")[0], set()).add(limit)
        return timed(work, limit)

    monkeypatch.setattr(solver, "_timed", recorded)
    _run(MUG, _namespace())
    assert asked["function_steps"] == {30.0} and solver.time_limit == 5.0
    assert not any(limit for name, limits in asked.items() if name != "function_steps" for limit in limits)
    namespace = _heat()
    namespace["Q"] = Quantity(20, "kJ")
    _run('''t = kj.Variable("min")
t_x = Unknown("min")
Q == kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_x))
''', namespace)
    assert asked["equation_steps"] == {5.0}


def test_an_integral_whose_steps_run_out_of_time_says_so_on_its_line():
    params["solver.time_limit"] = 0.001
    namespace = _heat()
    rows = _last_block(_run(INTEGRAL, namespace, solve=False))
    assert rows[0].removesuffix("\\notag").rstrip().endswith("\\qquad \\text{(no steps found within 0.001 s)}")
    assert len(rows) == 3 and all(row.startswith("&=") for row in rows[1:])
    assert not any("no steps" in row for row in rows[1:])
    assert namespace["Q"].to("kJ").magnitude == pytest.approx(50*600*(1 - 2.718281828**-2)/1000)


@pytest.mark.parametrize("letters", ["snr", "nr", "r"])
def test_an_integral_whose_steps_arent_asked_for_has_no_note(letters):
    params["solver.time_limit"] = 0.001
    assert "no steps" not in _run(INTEGRAL.replace("t_1))\n", f"t_1))   #[show={letters}]\n"), _heat(), solve=False)


def test_the_note_is_outside_the_box():
    params["solver.time_limit"] = 0.001
    row, = _last_block(_run(INTEGRAL.replace("t_1))\n", "t_1))   #[show=S box]\n"), _heat(), solve=False))
    assert row.endswith("} \\qquad \\text{(no steps found within 0.001 s)}") and "\\boxed{" in row
    assert row[:row.index("\\qquad")].rstrip().endswith("}")


def test_an_integral_in_a_loop_says_it_once():
    params["solver.time_limit"] = 0.001
    source = """t = kj.Variable("min")
Q = {}
for k in [1, 2]:
    Q[k] = kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, k*t_1))
"""
    output = _run(source, _heat(), solve=False)
    assert output.count("(no steps found within 0.001 s)") == 1


def test_an_equation_with_an_integral_says_it_in_the_report():
    params["solver.time_limit"] = 0.001
    source = """t = kj.Variable("min")
q_x = Unknown("W")
Q == kj.Integral(q_x*kj.exp(-t/tau), (t, t_0, t_1))
"""
    namespace = _heat()
    namespace["Q"] = Quantity(20, "kJ")
    output = _run(source, namespace)
    assert "**Solved** line 4 for $q_{x}$, " in output and "(no steps found within 0.001 s):" in output


def test_without_threads_the_steps_have_no_time_limit(monkeypatch):
    # as in a browser's Python (Pyodide), where no thread can be started
    import threading

    def refused(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refused)
    params["solver.steps_time_limit"] = 1e-9
    output = _run(MUG, _namespace())
    assert "general solution" in output and "left out" not in output


# ---------------------------------------------------------------- steps that fit on a page


FIN = """x = kj.Variable("m")
T = Unknown("degC", of=x)
{equation}
T(x_0) == T_b
-k*kj.at(kj.d(T)/kj.d(x), x=L) == h*(T(L) - T_inf)
"""


def _fin(equation) -> str:
    h, k, D = Quantity(12, "W/m^2/K"), Quantity(3, "W/m/K"), Quantity(4, "mm")
    return _run(FIN.format(equation=equation), _namespace(
        h=h, k=k, D=D, A_c=3.14159*D**2/4, P=3.14159*D, m_f=((4*h/(k*D))**0.5).to("1/m"), L=Quantity(30, "mm"),
        x_0=Quantity(0, "m"), T_b=Quantity(100, "degC")))


def test_a_fins_steps_fit_on_a_page():
    output = _fin("kj.d(T, 2)/kj.d(x)**2 == m_f**2*(T - T_inf)")
    rows = _reports.rows(output)
    assert "left out" not in output
    assert all(printed_width(row) <= PAGE for row in rows)
    lined_up = re.findall(r"\\begin\{aligned\}(.*?)\\end\{aligned\}", _reports.block(output), re.S)
    assert len(lined_up) == 2  # the two constants, and the solution
    for step in lined_up:
        cells = [row.split("&", 1) for row in step.split("\\\\\n")]
        column = max(printed_width(left) for left, _ in cells)
        assert all(column + printed_width(right) <= PAGE for _, right in cells)
    # the solution is one fraction, above the air's temperature
    solution, = (row for row in rows if row.startswith("T\\left( x \\right) = \\frac"))
    assert solution.count("\\frac{") == 1 and solution.endswith("+ T_{\\infty}")
    assert rows[rows.index(solution) + 1] == "\\qquad \\text{(putting the constants in)}"


def test_a_solution_too_wide_for_a_page_is_left_out_and_the_report_says_so():
    output = _fin("k*A_c*kj.d(T, 2)/kj.d(x)**2 == h*P*(T - T_inf)")
    assert "symbolically (steps wider than a page are left out):" in output
    rows = _reports.rows(output)
    # the constants fit, and the solution with them in it doesn't
    assert any("(solving for the constants)" in row for row in rows)
    assert not any("(putting the constants in)" in row for row in rows)
    assert re.match(r"T\\left\( x \\right\) = \\left\( .*e\^", rows[-1])  # with the numbers


def test_a_lone_name_is_kept_out_of_the_fraction():
    a, b, c, d, T = sympy.symbols("k000_a k001_b k002_c k003_d k004_T_inf", positive=True)
    long = T + sum(n*a*b**n/(c + d*b) - n*c**n*d/(c + d*b) for n in range(1, 7))
    found = steps._tidy_on_a_page(sympy.expand(long))
    assert T in found.args and len(found.args) == 2
    assert sympy.simplify(found - long) == 0
    assert steps._width(found) < steps._width(steps._tidy(sympy.expand(long)))
    assert steps._tidy_on_a_page(a + b/c) == a + b/c  # what fits is as it was


def test_the_width_of_a_formula():
    assert printed_width("a b") == printed_width("{a} { b }") == printed_width("\\color{red}{ab}") == 2
    assert printed_width(r"\frac{abc}{d}") == printed_width(r"\frac{d}{abc}") == 3.5
    assert printed_width("x^{ab}") == printed_width("x_{ab}") < printed_width("xab")
    assert printed_width(r"\text{(abc)}") == 3 + 2*0.6
    # an unfinished formula has a width too
    assert printed_width("{a") == printed_width("a}") == 1 and printed_width(r"\frac{a}") == 1.5 and printed_width("x^") == 1


def test_rows_that_dont_fit_side_by_side():
    long, wide = " ".join("abcdefghijklmnopqrstuvwxyz"*2), " ".join("abcdefghijklmnopqrstuvwxyz"*3)
    Line = steps.Line
    assert steps._on_a_page([Line("x", "y", r"\text{(short)}")]) == [("x", r"= y \qquad \text{(short)}")]
    assert steps._on_a_page([Line("z", wide, r"\text{(its note)}", ("w",))]) == [
        ("z", f"= {wide}"), ("", r"\qquad \text{(its note)}"), ("", "= w")]
    # a long left side is in the right column, with its right side under it if there's no room beside it
    assert steps._on_a_page([Line("x", wide), Line(long, "y")]) == [("x", f"= {wide}"), ("", f"{long} = y")]
    assert steps._on_a_page([Line(long, long)]) == [("", long), ("", rf"\quad = {long}")]
    # and stays in its own where everything fits
    assert steps._on_a_page([Line("x", "y"), Line(long, "z")]) == [("x", "= y"), (long, "= z")]
    assert steps._on_a_page([]) == []


# ---------------------------------------------------------------- the layout


def _blocks(lines) -> list:
    """Each step of `lines`, as the rows it's written on"""
    body = steps.gathered(lines).removeprefix("\\begin{gather}\n").removesuffix("\n\\end{gather}")
    found = []
    for row in body.split("\n"):
        if row.startswith("    "):  # in an aligned
            found[-1].append(row.strip().removesuffix(" \\\\"))
        elif "\\begin{aligned}" in row:
            found.append([])
        elif "\\end{aligned}" not in row:
            found.append([row.strip().removesuffix(" \\\\")])
    return found


def test_each_step_is_centered_by_itself():
    Line = steps.Line
    assert steps.gathered([Line("x + y", "2"), Line("y", "1", r"\text{(given)}", named=True)]) == (
        "\\begin{gather}\n  x + y = 2 \\\\\n  y = 1 \\qquad \\text{(given)}\n\\end{gather}")


def test_only_a_line_that_goes_on_from_the_one_above_is_lined_up_with_it():
    Line = steps.Line
    # the same left side, whatever its spaces
    assert _blocks([Line("f + g", "a", "(n)"), Line("f+ g", "b"), Line("h", "c", more=("d", "e"))]) == [
        ["f + g &= a \\qquad (n)", "&= b"], ["h &= c", "&= d", "&= e"]]
    # the constants one step gives, up to the next one that says what it does
    constants = [Line(name, "0", note, named=True) for name, note in (("C_1", "(solving)"), ("C_2", ""), ("C_3", "(also)"))]
    assert _blocks(constants) == [["C_1 &= 0 \\qquad (solving)", "C_2 &= 0"], ["C_3 = 0 \\qquad (also)"]]
    # a name again is another step, and so is an equation that isn't a name's
    assert _blocks([Line("T", "a", named=True), Line("q", "b", named=True), Line("T", "c", named=True)]) == [
        ["T &= a", "q &= b"], ["T = c"]]
    assert _blocks([Line("T", "a", named=True), Line("p + q", "b")]) == [["T = a"], ["p + q = b"]]


def test_a_reports_steps_are_gathered_and_have_one_number():
    params["display.equation_numbers"] = "calculation"
    block = _reports.block(_run(MUG, _namespace()))
    assert block.startswith("\\begin{gather}") and block.count("\\begin{aligned}") == 2
    # the separated variables with their constants moved, and the solution with its numbers
    assert block.count("\\notag") == 6
    first = block[:block.index("\\end{aligned}") + 20]
    assert "\\notag" not in first and first.count("&=") == 2 and "separating the variables" in first


def test_a_report_with_no_steps_lines_up_its_unknowns():
    params["display.show"] = "snr"
    assert _reports.block(_run(MUG, _namespace())).startswith("\\begin{align}")
