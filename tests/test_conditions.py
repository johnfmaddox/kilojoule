"""Tests for the words that say what each condition of a differential
equation is, in the steps of its solution: those kiloJoule finds from the
units and the equation's form, and a line's own, ``#[condition="..."]``."""

import re
from types import SimpleNamespace

import pytest
import sympy

import kilojoule as kj
from kilojoule import params
from kilojoule._showcalc import conditions, steps, unknowns
from kilojoule.assignments import _student
from kilojoule.display import Calculations
from kilojoule import _markers
from kilojoule.units import Quantity

pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


VALUES = {
    "tau": (20, "min"), "T_inf": (20, "degC"), "T_0": (85, "degC"), "T_1": (60, "degC"), "T_L": (30, "degC"),
    "t_0": (0, "min"), "t_1": (30, "min"), "x_0": (0, "m"), "L": (0.1, "m"), "k": (15, "W/m/K"), "A": (0.2, "m^2"),
    "h": (25, "W/m^2/K"), "q_w": (500, "W/m^2"), "Q_w": (100, "W"), "zero": (0, "W/m^2"), "U": (2, "m/s"),
    "mu": (1e-3, "Pa*s"), "tau_w": (0.02, "Pa"), "y_0": (0.1, "m"), "v_0": (0.5, "m/s"), "omega": (3, "1/s"),
    "one": (1, ""), "p_0": (5, "kPa"), "theta": (5000, "K"), "T_r": (300, "K"), "D": (2e-5, "m^2/s"),
    "h_m": (0.01, "m/s"), "h_rad": (6, "W/m^2/K"), "R": (0.1, "m^2*K/W"), "C_inf": (1, "mol/m^3"), "C_0": (3, "mol/m^3"),
}


def _words(source, **changed):
    """What each condition's row says, in order: the row's math, and its
    words with the math in them between dollar signs. (A line's number is
    one more than in `source`: a cell's first line is ``%%kilojoule``.)"""
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown,
                 **{name: Quantity(*value) for name, value in VALUES.items()}, **changed}
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    report = output[output.index("**Solved**"):]
    block = report[report.index("\\begin{align}") + len("\\begin{align}"):report.index("\\end{align}")]
    found = []
    rows = [row.strip().partition(r" \qquad ") for row in block.split("\\\\\n")]
    for i, (math, _, note) in enumerate(rows):
        if i + 1 < len(rows) and rows[i + 1][2] == r"\text{(from the general solution)}":
            text = "$" + re.sub(r"\\text\{((?:[^{}])*)\}", r"$\1$", note) + "$"
            found.append((math, text.replace("$$", "")))
    return found


def _said(source, **changed):
    return [words for _, words in _words(source, **changed)]


COOLING = '''t = kj.Variable("min")
T = Unknown("degC", of=t)
kj.d(T)/kj.d(t) == -(T - T_inf)/tau
'''

WALL = '''x = kj.Variable("m")
T = Unknown("degC", of=x)
kj.d(T, 2)/kj.d(x)**2 == 0
'''

FLOW = '''y = kj.Variable("m")
u = Unknown("m/s", of=y)
kj.d(u, 2)/kj.d(y)**2 == 0
'''


# ---------------------------------------------------------------- the words


def test_a_condition_is_shown_as_its_written_then_with_the_general_solution():
    (math, words), = _words(COOLING + "T(t_0) == T_0\n")
    assert math == r"T\left( t_{0} \right) &= T_{0}"
    assert words == "(initial condition: known temperature, line 5)"


def test_all_the_conditions_at_the_start_are_initial_conditions():
    source = '''t = kj.Variable("s")
y = Unknown("m", of=t)
kj.d(y, 2)/kj.d(t)**2 == -omega**2*y
y(0) == y_0
kj.at(kj.d(y)/kj.d(t), t=0) == {}
'''
    assert _said(source.format("v_0")) == ["(initial condition: known position, line 5)",
                                           "(initial condition: known velocity, line 6)"]
    assert _said(source.format("0"))[1] == "(initial condition: zero velocity, line 6)"


def test_a_later_condition_says_when_and_what_it_gives():
    source = 'tau = Unknown("min")\n' + COOLING + "T(t_0) == T_0\nT(t_1) == T_1\n"
    said = _said(source)
    assert said[0] == "(initial condition: known temperature, line 6)"
    assert said[1] == r"(condition at $t = t_{1}$: known temperature, which gives $\tau$, line 7)"
    # and with the later one written first
    source = 'tau = Unknown("min")\n' + COOLING + "T(t_1) == T_1\nT(t_0) == T_0\n"
    assert _said(source) == [r"(condition at $t = t_{1}$: known temperature, which gives $\tau$, line 6)",
                             "(initial condition: known temperature, line 7)"]


@pytest.mark.parametrize("condition, words", [
    ("T(L) == T_L", ": known temperature"),
    ("T_L == T(x=L)", ": known temperature"),
    ("T(L) - T_inf == 0", ": known temperature"),
    ("kj.at(kj.d(T)/kj.d(x), x=L) == 0", ": zero gradient"),
    ("-k*kj.at(kj.d(T)/kj.d(x), x=L) == 0", ": zero gradient"),
    ("-k*kj.at(kj.d(T)/kj.d(x), x=L) == q_w", ": known heat flux"),
    ("-k*kj.at(kj.d(T)/kj.d(x), x=L) == zero", ": known heat flux"),
    ("-k*A*kj.at(kj.d(T)/kj.d(x), x=L) == Q_w", ": known heat rate"),
    ("kj.at(kj.d(T)/kj.d(x), x=L) == -q_w/k", ": known temperature gradient"),
    ("kj.at(kj.d(x*kj.d(T)/kj.d(x))/kj.d(x), x=L) == q_w/k", ""),
    ("-k*kj.at(kj.d(T)/kj.d(x), x=L) == h*(T(x=L) - T_inf)", ": convection"),
    ("h*(T_inf - T(L)) == k*kj.at(kj.d(T)/kj.d(x), x=L)", ": convection"),
    ("kj.at(kj.d(T)/kj.d(x), x=L) == -h/k*(T(L) - T_inf)", ": convection"),
    ("-k*kj.at(kj.d(T)/kj.d(x), x=L) == h*(T(L) - T_inf) - q_w", ": surface energy balance"),
    # the same form isn't convection for a coefficient that doesn't say so
    ("-k*kj.at(kj.d(T)/kj.d(x), x=L) == h_rad*(T(L) - T_inf)", ": radiation"),
    ("-k*kj.at(kj.d(T)/kj.d(x), x=L) == (h + h_rad)*(T(L) - T_inf)", ": convection and radiation"),
    ("-k*kj.at(kj.d(T)/kj.d(x), x=L) == (T(L) - T_inf)/R", ": surface energy balance"),
])
def test_a_boundary_condition_says_where_and_what_it_sets(condition, words):
    said = _said(WALL + f"T(x_0) == T_0\n{condition}\n")
    assert said == ["(boundary condition at $x = x_{0}$: known temperature, line 5)",
                    f"(boundary condition at $x = L${words}, line 6)"]


def test_an_unknown_surface_temperature_is_named_by_its_condition():
    source = 'T_s = Unknown("degC")\n' + WALL + (
        "T(x_0) == T_0\n-k*kj.at(kj.d(T)/kj.d(x), x=L) == h*(T_s - T_inf)\nT(L) == T_s\n")
    assert _said(source)[1:] == ["(boundary condition at $x = L$: convection, line 7)",
                                 "(boundary condition at $x = L$: temperature, which gives $T_{s}$, line 8)"]


def test_a_velocity_has_its_own_words():
    assert _said(FLOW + "u(0) == 0\nu(L) == U\n") == ["(boundary condition at $y = 0$: zero velocity, line 5)",
                                                     "(boundary condition at $y = L$: known velocity, line 6)"]
    assert _said(FLOW + "u(0) == 0\nmu*kj.at(kj.d(u)/kj.d(y), y=L) == tau_w\n")[1] == (
        "(boundary condition at $y = L$: known shear stress, line 6)")
    # a value tied to its slope isn't convection for a velocity: no more is said than what's known
    assert _said(FLOW + "u(L) == U\nu(0) == L*kj.at(kj.d(u)/kj.d(y), y=0)\n")[1] == (
        "(boundary condition at $y = 0$, line 6)")


@pytest.mark.parametrize("name, units, words", [
    ("T", "degC", "temperature"), ("theta_b", "K", "temperature difference"), ("p", "kPa", "pressure"),
    ("tau_xy", "Pa", "shear stress"), ("q_pprime", "W/m^2", "heat flux"), ("Qdot", "W", "heat rate"),
    # units with more than one meaning, and a name that doesn't say which
    ("G", "W/m^2", "value"), ("M", "N*m", "moment"), ("W", "N*m", "value"), ("P_x", "W", "value"),
    ("rho", "kg/m^3", "value"),
])
def test_a_value_is_named_by_its_units_and_by_its_name_where_they_dont_say(name, units, words):
    source = f'''x = kj.Variable("m")
{name} = Unknown("{units}", of=x)
kj.d({name})/kj.d(x) == a
{name}(0) == b
'''
    said = _said(source, a=Quantity(1, units)/Quantity(1, "m") if units != "degC" else Quantity(1, "K/m"),
                 b=Quantity(5, units))
    assert said == [f"(boundary condition at $x = 0$: known {words}, line 5)"]


def test_a_concentration_has_its_own_words():
    source = '''x = kj.Variable("m")
C = Unknown("mol/m^3", of=x)
kj.d(C, 2)/kj.d(x)**2 == 0
C(0) == C_0
-D*kj.at(kj.d(C)/kj.d(x), x=L) == h_m*(C(L) - C_inf)
'''
    assert _said(source) == ["(boundary condition at $x = 0$: known concentration, line 5)",
                             "(boundary condition at $x = L$: convection, line 6)"]


def test_a_variable_that_isnt_time_or_place_has_conditions_at_its_values():
    source = '''T = kj.Variable("K")
p = Unknown("kPa", of=T)
kj.d(p)/kj.d(T) == p*theta/T**2
p(T_r) == p_0
'''
    assert _said(source) == ["(condition at $T = T_{r}$: known pressure, line 5)"]
    # one with no units is a place where the conditions are at more than one of its values
    source = '''eta = kj.Variable()
f = Unknown("", of=eta)
kj.d(f, 2)/kj.d(eta)**2 == -one
f(0) == 0
{} == 1
'''
    assert _said(source.format("f(1)")) == [r"(boundary condition at $\eta = 0$: zero value, line 5)",
                                            r"(boundary condition at $\eta = 1$: known value, line 6)"]
    assert _said(source.format("kj.at(kj.d(f)/kj.d(eta), eta=0)")) == [
        r"(condition at $\eta = 0$: zero value, line 5)", r"(condition at $\eta = 0$: known slope, line 6)"]


def test_an_equation_given_as_text_has_no_line_to_name():
    condition = SimpleNamespace(line=None, label=None)
    row = steps.Row(sympy.Integer(1), sympy.Integer(2), relation=condition, words=("initial condition",))
    assert steps.latex_rows(steps.Derivation([row], {}), str) == [r"  1 &= 2 \qquad \text{(initial condition)}"]


def test_a_labeled_condition_is_named_by_its_number():
    source = COOLING + "T(t_0) == T_0   #[eq:start]\n"
    namespace = {"kj": kj, "Unknown": kj.Unknown, **{n: Quantity(*v) for n, v in VALUES.items()}}
    output = Calculations(namespace=namespace, input_string=source, solve=True).cell_output
    # with the comment that makes it a link in VS Code and a reference in the PDF
    assert re.search(r"\\text\{\(initial condition: known temperature, equation \}%kilojoule-eqref\{eq:start\}\n\s*"
                     r"\\text\{\(1\)\}\\text\{\)\}", output)


# ---------------------------------------------------------------- a line's own words


def test_a_lines_own_words_go_in_place_of_them():
    source = WALL + '''T(x_0) == T_0   #[condition="base, held at $T_0$"]
#[condition='the "insulated" face, 100 % of it']
kj.at(kj.d(T)/kj.d(x), x=L) == 0
'''
    first, second = _words(source)
    assert first[1] == "(base, held at $T_0$, line 5)"
    assert second[1] == '(the "insulated" face, 100 $\\%$ of it, line 7)'


def test_the_words_are_only_in_the_steps():
    source = COOLING + 'T(t_0) == T_0   #[condition="out of the pot"{}]\n'
    namespace = {"kj": kj, "Unknown": kj.Unknown, **{n: Quantity(*v) for n, v in VALUES.items()}}
    output = Calculations(namespace=dict(namespace), input_string=source.format(""), solve=True).cell_output
    assert output.count("out of the pot") == 1
    unknowns.reset()
    params["display.show"] = "snr"
    output = Calculations(namespace=namespace, input_string=source.format(""), solve=True).cell_output
    assert "**Solved**" in output and "out of the pot" not in output


@pytest.mark.parametrize("text, latex", [
    ("plain words", r"\text{plain words}"),
    ("50 % of T_s & #1", r"\text{50 }\%\text{ of T}\_\text{s }\&\text{ }\#\text{1}"),
    ("a{b}", r"\text{a}\{\text{b}\}"),
])
def test_what_latex_reads_as_its_own_is_written_beside_the_text(text, latex):
    assert conditions.text_latex(text) == latex


def test_math_and_a_dollar_sign_among_a_lines_words():
    pieces = conditions.own_words(r"held at $T_0$, for \$5")
    assert pieces == ("held at ", "T_0", ", for $5")
    assert [isinstance(piece, conditions.Tex) for piece in pieces] == [False, True, False]


# ---------------------------------------------------------------- the marker


def test_the_marker_is_read_with_others():
    marker = _markers.parse_marker('[2 condition="insulated face" show=S] Tip')
    assert (marker.condition, marker.points, marker.show, marker.text) == ("insulated face", 2, "s", "Tip")
    assert marker.has_options
    # and is kept in the student version, without its points
    assert _student._options_text(marker) == 'show=S condition="insulated face"'


@pytest.mark.parametrize("text, message", [
    ("[condition=insulated]", "in quotes"),
    ('[condition=""]', "no text"),
    ('[condition="a" condition="b"]', "once"),
])
def test_a_marker_that_cant_be_read_says_why(text, message):
    (row, problem), = _markers.comment_problems(f"x = 1  #{text}\n")
    assert row == 1 and message in problem


@pytest.mark.parametrize("line", ["kj.d(T)/kj.d(t) == -(T - T_inf)/tau", "b = 2*tau", "#= y = 2*x"])
def test_a_marker_on_a_line_that_isnt_a_condition_warns(line, caplog):
    source = f'''t = kj.Variable("min")
T = Unknown("degC", of=t)
{line}   #[condition="start"]
'''
    namespace = {"kj": kj, "Unknown": kj.Unknown, **{n: Quantity(*v) for n, v in VALUES.items()}}
    Calculations(namespace=namespace, input_string=source, solve=True)
    assert "condition of a differential equation" in caplog.text


def test_a_later_marker_replaces_an_earlier_one():
    options, problems = _markers.scan_options('#[condition="a"]\nT(0) == T_0  #[condition="b"]\n')
    assert options[0].condition == "b" and "replaces" in problems[0][1]
