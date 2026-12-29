"""Tests for the symbolic steps of a solution with calculus in it: a differential equation's integrations or separated
variables, its general solution, each condition with it, the constants
and the solution in the notebook's names; an integral's antiderivative
between its limits. Steps that can't be written leave the report as it
was."""

import pytest

import kilojoule as kj
from kilojoule import params
from kilojoule._showcalc import calculus, steps, unknowns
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


def _report(output) -> list:
    """The rows of the last report in `output`"""
    report = output[output.rindex("**Solved**"):]
    block = report[report.index("\\begin{align}") + len("\\begin{align}"):report.index("\\end{align}")]
    return [row.strip() for row in block.split("\\\\\n")]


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
    rows = _report(_run(MUG, _namespace()))
    assert rows == [
        r"\int \frac{ \mathrm{d} T }{ T - T_{\infty} } &= - \int \frac{\mathrm{UA}}{m \cdot c_{p}} \,\mathrm{d} t"
        r" \qquad \text{(separating the variables)}",
        r"\ln{\left(T - T_{\infty} \right)} &= - \frac{\mathrm{UA} \cdot t}{m \cdot c_{p}} + C"
        r" \qquad \text{(integrating)}",
        rf"T\left( t \right) &= C_{{1}} \cdot {EXPONENT} + T_{{\infty}} \qquad \text{{(general solution)}}",
        r"C_{1} + T_{\infty} &= T_{0} \qquad \text{(line 5)}",
        r"C_{1} &= T_{0} - T_{\infty}",
        rf"T\left( t \right) &= \left(T_{{0}} - T_{{\infty}}\right) \cdot {EXPONENT} + T_{{\infty}}",
        r"T\left( t \right) &= \left( 20.0 + 65.0 e^{- 0.049214 t} \right)\ \mathrm{{}^{\circ}C}\quad "
        r"\left( t\ \text{in}\ \mathrm{min} \right)",
    ]


def test_a_point_that_isnt_zero_keeps_its_name():
    rows = _report(_run(MUG, _namespace(t_0=Quantity(5, "min"))))
    assert r"C_{1} \cdot e^{- \frac{\mathrm{UA} \cdot t_{0}}{m \cdot c_{p}}} + T_{\infty} &= T_{0}" in rows[3]
    assert r"e^{- \frac{\mathrm{UA} \cdot \left(t - t_{0}\right)}{m \cdot c_{p}}}" in rows[5]


def test_an_equation_with_only_derivatives_is_integrated_step_by_step():
    rows = _report(_run(WALL, _wall()))
    assert rows[0] == (r"\frac{ \mathrm{d} T }{ \mathrm{d} x } &= - \frac{\dot{q} \cdot x}{k} + C_{1}"
                       r" \qquad \text{(integrating)}")
    assert rows[1] == (r"T\left( x \right) &= - \frac{\dot{q} \cdot x^{2}}{2 \cdot k} + C_{1} \cdot x + C_{2}"
                       r" \qquad \text{(general solution)}")
    assert rows[2] == r"C_{1} &= 0 \qquad \text{(line 5)}"
    # a constant its condition gave outright isn't written twice
    assert sum(row.startswith("C_{1} &= 0") for row in rows) == 1
    assert r"C_{2} &= T_{s} + \frac{\dot{q} \cdot L^{2}}{2 \cdot k}" in rows


def test_a_derivative_of_a_product_is_integrated_as_it_stands():
    source = '''r = kj.Variable("m")
T = Unknown("degC", of=r)
k/r*kj.d(r*kj.d(T)/kj.d(r))/kj.d(r) + qdot == 0
kj.at(r*kj.d(T)/kj.d(r), r=r_0) == 0
T(R) == T_s
'''
    namespace = _namespace(k=Quantity(15, "W/m/K"), qdot=Quantity(2e6, "W/m^3"), R=Quantity(0.02, "m"),
                           T_s=Quantity(80, "degC"), r_0=Quantity(0, "m"))
    rows = _report(_run(source, namespace))
    assert rows[0].startswith(
        r"r \cdot \frac{ \mathrm{d} T }{ \mathrm{d} r } &= - \frac{\dot{q} \cdot r^{2}}{2 \cdot k} + C_{1}")
    assert r"C_{1} \cdot \ln{\left(r \right)} + C_{2}" in rows[1]
    assert rows[2] == r"C_{1} &= 0 \qquad \text{(line 5)}"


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
    rows = _report(_run(source, namespace))
    root = r"\sqrt{\frac{h \cdot P}{k \cdot A_{c}}}"
    assert rows[0] == r"\lambda^{2} - \frac{h \cdot P}{k \cdot A_{c}} &= 0 \qquad \text{(characteristic equation)}"
    assert rows[1] == rf"\lambda &= - {root},\ {root} \qquad \text{{(its roots)}}"
    assert "general solution" in rows[2] and root in rows[2]
    assert rows[3] == r"C_{1} + C_{2} + T_{\infty} &= T_{b} \qquad \text{(line 5)}"


def test_an_unknown_found_with_the_constants_keeps_its_name_in_the_solution():
    source = MUG.replace("T = Unknown", "UA = Unknown('W/K')\nT = Unknown") + "T(t_1) == T_1\n"
    namespace = _namespace(t_1=Quantity(30, "min"), T_1=Quantity(60, "degC"))
    del namespace["UA"]
    rows = _report(_run(source, namespace))
    assert (r"\mathrm{UA} &= \frac{m \cdot c_{p} \cdot \ln{\left(\frac{T_{\infty} - T_{0}}{T_{\infty} - T_{1}} "
            r"\right)}}{t_{1}}") in rows
    assert rf"T\left( t \right) &= \left(T_{{0}} - T_{{\infty}}\right) \cdot {EXPONENT} + T_{{\infty}}" in rows
    assert rows[-1].startswith(r"\mathrm{UA} &= 0.395\ ")  # rounded by its equations' values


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
    rows = _report(_run(source, namespace))
    assert rows[0].startswith(r"T_{1}\left( t \right) &=") and rows[0].endswith(r"\text{(general solution)}")
    assert rows[1].startswith(r"T_{2}\left( t \right) &=")
    assert r"C_{1} &= \frac{T_{10} + T_{20}}{2}" in rows
    assert (r"T_{1}\left( t \right) &= \frac{\left(T_{10} - T_{20}\right) \cdot e^{- 2 \cdot k \cdot t} + T_{10} + "
            r"T_{20}}{2}") in rows


def test_a_function_with_no_derivative_is_written_out_first():
    source = MUG.replace("m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)",
                         "q = UA*(T - T_inf)\nm*c_p*kj.d(T)/kj.d(t) == -q")
    rows = _report(_run(source, _namespace()))
    assert rows[0] == (r"m \cdot c_{p} \cdot \frac{ \mathrm{d} T }{ \mathrm{d} t } &= "
                       r"- \mathrm{UA} \cdot \left(T - T_{\infty}\right) \qquad \text{(substituting)}")
    assert rf"q\left( t \right) &= \mathrm{{UA}} \cdot \left(T_{{0}} - T_{{\infty}}\right) \cdot {EXPONENT}" in rows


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
    rows = _report(_run(source, namespace))
    degrees = r"88.0\ \mathrm{{}^{\circ}C}"
    assert rows[3] == (r"C_{1} \cdot e^{- \frac{\mathrm{UA} \cdot \left( 5\ \mathrm{min} \right)}{m \cdot c_{p}}}"
                       rf" + T_{{\infty}} &= {degrees} \qquad \text{{(line 5)}}")
    assert rf"\left({degrees} - T_{{\infty}}\right) \cdot" in rows[5] and "t - 5\\ \\mathrm{min}" in rows[5]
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
    rows = _report(_run(source, _namespace()))
    below = r"\left( -10\ \mathrm{{}^{\circ}C} \right)"
    assert rf"T - {below} }}" in rows[0]
    assert r"\left( 1.2\ \frac{\mathrm{W}}{\mathrm{K}} \right) \cdot t" in rows[1]
    assert rows[4] == rf"C_{{1}} &= T_{{0}} - {below}"  # 0 min is a 0

# ---------------------------------------------------------------- when there are none


def test_the_setting_turns_the_steps_off():
    params["display.show"] = "snr"
    namespace = _namespace()
    rows = _report(_run(MUG, namespace))
    assert len(rows) == 1 and rows[0].startswith(r"T\left( t \right) &= \left( 20.0 + 65.0")
    assert namespace["T"].form is None


def test_a_numeric_solution_has_no_steps():
    rows = _report(_run(MUG, _namespace(), solve="numeric"))
    assert len(rows) == 1 and "numerically" in rows[0]


def test_a_name_that_reads_as_a_constant_of_integration_leaves_the_report_as_it_was():
    source = MUG.replace("T_0", "C1")
    rows = _report(_run(source, _namespace(C1=Quantity(85, "degC"))))
    assert len(rows) == 1 and rows[0].startswith(r"T\left( t \right) &= \left( 20.0 + 65.0")


def test_steps_that_fail_leave_the_solution(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(steps, "function_steps", broken)
    rows = _report(_run(MUG, _namespace()))
    assert len(rows) == 1 and rows[0].startswith(r"T\left( t \right) &= \left( 20.0 + 65.0")


# ---------------------------------------------------------------- integrals


def test_an_integral_shows_its_antiderivative_between_the_limits():
    source = '''t = kj.Variable("min")
Q = kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_1))
'''
    namespace = _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "min"), t_1=Quantity(30, "min"))
    output = _run(source, namespace)
    assert r"&= \left[ - q_{0} \cdot \tau \cdot e^{- \frac{t}{\tau}} \right]_{ t_{0} }^{ t_{1} } \\" in output
    # t_0 is 0: written as 0 once the limits are put in
    assert r"&= q_{0} \cdot \tau \cdot \left(1 - e^{- \frac{t_{1}}{\tau}}\right) \\" in output
    assert (r"&= 50\ \mathrm{W} \cdot 10\ \mathrm{min} \cdot \left(1 - e^{- \frac{30\ \mathrm{min}}"
            r"{10\ \mathrm{min}}}\right)\\") in output
    assert namespace["Q"].to("kJ").magnitude == pytest.approx(50*600*(1 - 2.718281828459045**-3)/1000)


def test_an_integral_of_a_solved_function_uses_its_form_in_symbols():
    namespace = _namespace(t_1=Quantity(30, "min"))
    output = _run(MUG + "Q_lost = kj.Integral(UA*(T - T_inf), (t, t_0, t_1))\n", namespace)
    lines = output[output.rindex("Q_{\\mathrm{lost}}"):]
    assert rf"\left[ m \cdot c_{{p}} \cdot \left(T_{{\infty}} - T_{{0}}\right) \cdot {EXPONENT} \right]" in lines
    assert r"\mathrm{d} t \\" in lines  # the integral as written comes first


def test_an_integral_with_no_steps_is_shown_as_before():
    params["display.show"] = "snr"
    source = '''t = kj.Variable("min")
Q = kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_1))
'''
    output = _run(source, _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "min"), t_1=Quantity(30, "min")))
    assert "\\right]_{" not in output
    assert r"\int_{ 0\ \mathrm{min} }^{ 30\ \mathrm{min} }" in output


def test_an_equation_with_an_integral_shows_the_integral_and_the_unknowns_solution():
    source = '''t = kj.Variable("min")
t_x = Unknown("min")
Q == kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_x))
'''
    namespace = _namespace(q_0=Quantity(50, "W"), tau=Quantity(10, "min"), Q=Quantity(20, "kJ"))
    rows = _report(_run(source, namespace))
    assert rows[0] == (r"\int_{ t_{0} }^{ t_{x} } q_{0} \cdot e^{- \frac{t}{\tau}} \,\mathrm{d} t &= "
                       r"\left[ - q_{0} \cdot \tau \cdot e^{- \frac{t}{\tau}} \right]_{ t_{0} }^{ t_{x} }")
    assert rows[1] == r"&= q_{0} \cdot \tau \cdot \left(1 - e^{- \frac{t_{x}}{\tau}}\right)"
    assert rows[2].startswith(r"t_{x} &= \tau \cdot")
    assert rows[3] == r"t_{x} &= 10.986\ \mathrm{min}"


def test_an_integral_condition_is_a_row_of_the_differential_equations_steps():
    source = MUG.replace("T = Unknown", "UA = Unknown('W/K')\nT = Unknown") + (
        "Q_lost == kj.Integral(UA*(T - T_inf), (t, t_0, t_1))\n")
    namespace = _namespace(t_1=Quantity(30, "min"), Q_lost=Quantity(50, "kJ"))
    del namespace["UA"]
    rows = _report(_run(source, namespace))
    assert any(row.startswith(r"Q_{\mathrm{lost}} &= C_{1} \cdot m \cdot c_{p}") and row.endswith(r"\text{(line 7)}")
               for row in rows)
    assert isinstance(namespace["T"], calculus.SolvedFunction)
