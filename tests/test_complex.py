"""Tests for complex numbers: an unknown or a variable declared with
``complex=True``, solutions kept in complex exponentials, the parts of a
complex value, and how one is written, checked and hashed. A real
unknown keeps the real form, and nothing drops an imaginary part without
saying so."""

import cmath
import math
import warnings

import numpy as np
import pytest
import sympy

import _reports
import kilojoule as kj
from kilojoule import _complex, params
from kilojoule._params import ParameterError
from kilojoule._showcalc import unknowns
from kilojoule._uncertainty._core import UncertaintyWarning, untracked
from kilojoule.display import Calculations, numeric_to_string
from kilojoule.solution_hash import hashq
from kilojoule.units import Quantity

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

near = lambda value: pytest.approx(value, rel=1e-6)  # noqa: E731


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _run(source, solve=True, **more):
    """The namespace after `source`, a cell, and its output"""
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown, "np": np, "pi": math.pi,
                 "U": Quantity(10, "m/s"), "R": Quantity(2, "m"), "Gamma": Quantity(100, "m^2/s"), **more}
    output = Calculations(namespace=namespace, input_string=source, solve=solve).cell_output
    return namespace, output


def _rows(output):
    """The rows of the last report in `output`"""
    return _reports.rows(output)


# -------------------------------------------------------------- potential flow

STAGNATION = "z = Unknown('m', complex=True, guess=2)\nU*(1 - R**2/z**2) + 1j*Gamma/(2*pi*z) == 0{marker}\n"


@pytest.mark.parametrize("marker, method", [("", "symbolically"), ("   #[solve=numeric]", "numerically")])
def test_a_stagnation_point_off_the_axis_is_found(marker, method):
    names, output = _run(STAGNATION.format(marker=marker))
    z = names["z"].to("m").magnitude
    # on the cylinder, at sin(theta) = -Gamma/(4 pi U R)
    assert abs(z) == near(2)
    assert math.sin(cmath.phase(z)) == near(-100 / (4 * math.pi * 10 * 2))
    assert f"**Solved** line 3 for $z$, {method}" in output
    assert r"1.8349 - 0.79577\mathrm{i}" in output


def test_the_other_root_is_named_and_the_solution_is_written_with_the_names():
    _, output = _run(STAGNATION.format(marker=""))
    assert "the solution nearest the guess; also $z = \\left( -1.8349 - 0.79577\\mathrm{i} \\right)" in output
    assert "\\Gamma" in _rows(output)[0] and "\\sqrt" in _rows(output)[0]


def test_a_complex_variable_gives_the_velocity_from_the_potential():
    names, _ = _run("z = kj.Variable('m', complex=True)\nW = U*(z + R**2/z)\nw = kj.d(W)/kj.d(z)\n"
                    "w_1 = kj.at(w, z=Quantity(1 + 2j, 'm'))\nV = abs(w)\nV_top = kj.at(V, z=Quantity(2j, 'm'))\n")
    assert names["w_1"].to("m/s").magnitude == near(10 * (1 - 4 / (1 + 2j) ** 2))
    assert names["V_top"].to("m/s").magnitude == near(20)
    assert not _complex.is_complex(names["V_top"])


def test_the_parts_in_x_and_y_are_the_velocity_potential_and_stream_function():
    names, _ = _run("x = kj.Variable('m')\ny = kj.Variable('m')\nz = x + 1j*y\nW = U*(z + R**2/z)\n"
                    "phi = W.real\npsi = np.imag(W)\nu = kj.d(phi)/kj.d(x)\nv = -(kj.d(psi)/kj.d(x))\n")
    x, y = names["x"], names["y"]  # noqa: F841  (kj.at reads them)
    at = {"x": Quantity(1, "m"), "y": Quantity(3, "m")}
    here = 1 + 3j
    W, w = 10 * (here + 4 / here), 10 * (1 - 4 / here ** 2)
    found = {name: kj.at(names[name], **at).magnitude for name in ("phi", "psi", "u", "v")}
    assert found == {"phi": near(W.real), "psi": near(W.imag), "u": near(w.real), "v": near(-w.imag)}
    assert not any(_complex.is_complex(names[name].magnitude) or names[name].magnitude.has(1j) for name in found)


def test_the_parts_in_polar_coordinates():
    names, _ = _run("r = kj.Variable('m')\ntheta = kj.Variable('rad')\nz = r*np.exp(1j*theta)\n"
                    "psi = (U*(z + R**2/z)).imag\n")
    r, theta = names["r"], names["theta"]  # noqa: F841
    value = kj.at(names["psi"], r=Quantity(3, "m"), theta=Quantity(0.5, "rad"))
    assert value.to("m^2/s").magnitude == near(10 * (3 - 4 / 3) * math.sin(0.5))


def test_streamlines_come_from_an_array_of_positions():
    names, _ = _run("z = kj.Variable('m', complex=True)\nW = U*(z + R**2/z)\n")
    z = names["z"]  # noqa: F841
    grid = np.array([[1 + 2j, 3.0], [2j, -4 - 1j]])
    W = kj.at(names["W"], z=Quantity(grid, "m"))
    np.testing.assert_allclose(W.magnitude, 10 * (grid + 4 / grid))
    psi = kj.at(names["W"].imag, z=Quantity(grid, "m"))
    assert psi.magnitude.dtype == float
    np.testing.assert_allclose(psi.magnitude, W.imag.magnitude, atol=1e-12)


def test_an_integral_around_a_source_gives_its_strength():
    names, output = _run("theta = kj.Variable('rad')\nm_s = Quantity(30, 'm^2/s')\nz = R*np.exp(1j*theta)\n"
                         "C = kj.Integral(m_s/(2*pi*z)*1j*z, (theta, 0, Quantity(2*pi, 'rad')))\n")
    assert names["C"].magnitude == near(30j)
    assert r"30\mathrm{i}" in output


# ----------------------------------------------------------- algebraic equations


def test_a_real_unknown_with_complex_roots_says_how_to_keep_them():
    names, output = _run("x = Unknown('m')\nx**2 + Quantity(4, 'm^2') == Quantity(0, 'm^2')\n")
    assert "x" not in names
    assert "its solutions are complex numbers, $x = -2\\mathrm{i}\\ \\mathrm{m}$ or $x = 2\\mathrm{i}\\ \\mathrm{m}$" in output
    assert "Unknown(..., complex=True) keeps them" in output


def test_a_complex_unknown_with_two_roots_needs_a_guess():
    source = "x = Unknown('m', complex=True{guess})\nx**2 + Quantity(4, 'm^2') == Quantity(0, 'm^2')\n"
    names, output = _run(source.format(guess=""))
    assert "x" not in names
    assert "it has more than one solution" in output and "guess=" in output
    for guess, root in ((", guess=2j", 2j), (", guess=Quantity(-100j, 'cm')", -2j)):
        unknowns.reset()
        names, _ = _run(source.format(guess=guess))
        assert names["x"].magnitude == near(root)


def test_a_cell_run_again_with_or_without_complex_starts_over():
    # sympy keeps one symbol of each name, whatever an earlier cell said of it
    body = "x**2 + Quantity(4, 'm^2') == Quantity(0, 'm^2')\n"
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown}
    for declared, solved in (("'m'", False), ("'m', complex=True, guess=2j", True), ("'m'", False)):
        Calculations(namespace=namespace, input_string=f"x = Unknown({declared})\n{body}", solve=True)
        assert ("x" in namespace and not unknowns.is_unknown(namespace["x"])) is solved


def test_a_complex_unknown_with_a_real_solution_is_shown_as_real():
    names, output = _run("x = Unknown('m', complex=True)\n2*x == Quantity(6, 'm')\n")
    assert names["x"].magnitude == near(3)
    assert "i" not in _rows(output)[-1].replace("\\ \\mathrm{m}", "")


def test_a_real_guess_for_a_complex_unknown_solved_numerically():
    # nothing in the first values tried is off the real axis
    names, _ = _run("x = Unknown('m', complex=True, guess=1)\nx**2 == Quantity(9, 'm^2')   #[solve=numeric]\n")
    assert names["x"].magnitude == near(3)


def test_a_design_with_a_complex_amplitude_is_optimized():
    source = ("omega = kj.Design('rad/s', bounds=(5, 15))\nY = Unknown('m', complex=True)\n"
              "(k - m*omega**2 + 1j*c*omega)*Y == F_0\nA = abs(Y)\nkj.maximize(A)\n")
    names, _ = _run(source, k=Quantity(200, "N/m"), m=Quantity(2, "kg"), c=Quantity(4, "kg/s"), F_0=Quantity(10, "N"))
    # resonance with damping: sqrt(k/m - c**2/(2*m**2))
    assert names["omega"].to("rad/s").magnitude == pytest.approx(math.sqrt(98), rel=1e-4)
    assert abs(names["Y"]).to("m").magnitude == near(names["A"].to("m").magnitude)


def test_real_and_complex_unknowns_are_solved_together():
    # an amplitude, and the real frequency that puts it a quarter of a cycle behind
    names, _ = _run("Y = Unknown('m', complex=True, guess=-0.3j)\nomega = Unknown('rad/s', guess=9)\n"
                    "(k - m*omega**2 + 1j*c*omega)*Y == F_0\nY.real == Quantity(0, 'm')\n",
                    k=Quantity(200, "N/m"), m=Quantity(2, "kg"), c=Quantity(4, "kg/s"), F_0=Quantity(10, "N"))
    assert names["omega"].to("rad/s").magnitude == near(10)
    assert not _complex.is_complex(names["omega"])
    assert names["Y"].to("m").magnitude == near(-0.25j)


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_one_part_of_a_complex_unknown_doesn_t_give_it(method):
    # a complex number is two real ones: no guess is made of the other
    source = "Y = Unknown('m', complex=True, guess=-0.3j)\nY.real == Quantity(0, 'm')\n"
    names, output = _run(source, solve=method)
    assert "Y" not in names and "**Solved**" not in output
    names, output = _run(source + "np.imag(Y) == Quantity(2, 'm')\n", solve=method)
    assert names["Y"].magnitude == near(2j)
    assert output.count("\\quad \\checkmark") == 2


def test_a_size_and_an_angle_give_a_complex_unknown():
    names, _ = _run("z = Unknown('m', complex=True)\nabs(z) == Quantity(2, 'm')\nnp.angle(z) == Quantity(1, 'rad')/2\n")
    assert names["z"].magnitude == near(cmath.rect(2, 0.5))


def test_one_equation_of_complex_numbers_gives_two_real_unknowns():
    names, output = _run("x = Unknown('m')\ny = Unknown('m')\nx + 1j*y == Quantity(3 + 4j, 'm')\n")
    assert (names["x"].magnitude, names["y"].magnitude) == (near(3), near(4))
    assert not _complex.is_complex(names["x"]) and "**Solved** line 4 for $x$, $y$" in output


def test_one_equation_of_complex_numbers_for_one_real_unknown():
    names, _ = _run("x = Unknown('m')\n1j*x == Quantity(4j, 'm')\n")
    assert names["x"].magnitude == near(4) and not _complex.is_complex(names["x"])
    unknowns.reset()
    names, output = _run("x = Unknown('m')\n(1 + 1j)*x == Quantity(4j, 'm')\n")
    assert "x" not in names and "its solutions are complex numbers" in output


@pytest.mark.parametrize("source", [
    "I_1 = Unknown('A', complex=True)\nI_2 = Unknown('A', complex=True)\n"
    "Z_1*I_1 + Z_2*(I_1 - I_2) == V\nZ_2*(I_2 - I_1) + Z_1*I_2 == Quantity(0, 'V')\n",
    "I = Unknown('A', size=2, complex=True)\n"
    "Z = Quantity(np.array([[4 + 2j, -1 + 2j], [-1 + 2j, 4 + 2j]]), 'ohm')\n"
    "E = Quantity(np.array([10, 0]), 'V')\nZ @ I == E\n"], ids=["two equations", "a matrix"])
def test_the_currents_of_an_ac_circuit(source):
    names, _ = _run(source, Z_1=Quantity(3 + 4j, "ohm"), Z_2=Quantity(1 - 2j, "ohm"), V=Quantity(10, "V"))
    found = names["I"].magnitude if "I" in names else [names["I_1"].magnitude, names["I_2"].magnitude]
    np.testing.assert_allclose(np.asarray(found, dtype=complex), [1.6 - 0.8j, -0.4 - 0.8j], rtol=1e-9)


def test_solve_in_plain_python_keeps_them_too():
    U, R, Gamma = Quantity(10, "m/s"), Quantity(2, "m"), Quantity(100, "m^2/s")  # noqa: F841
    z = kj.Unknown("m", complex=True, guess=2)  # noqa: F841
    found = kj.solve("U*(1 - R**2/z**2) + 1j*Gamma/(2*np.pi*z) = 0")
    assert abs(found["z"].magnitude) == near(2) and found["z"].magnitude.imag < 0


# -------------------------------------------------------- differential equations

OSCILLATION = ("t = kj.Variable('s')\ny = Unknown('m', of=t{complex})\n"
               "m*kj.d(y, 2)/kj.d(t)**2 == -k*y{marker}\ny(Quantity(0, 's')) == y_0\n"
               "kj.at(kj.d(y)/kj.d(t), t=Quantity(0, 's')) == v_0\ny_1 = y(Quantity(1, 's')/10)\n")
SPRING = {"m": Quantity(2, "kg"), "k": Quantity(200, "N/m"), "y_0": Quantity(1, "m"), "v_0": Quantity(0, "m/s")}


def test_an_oscillation_is_real_unless_it_s_asked_to_be_complex():
    _, output = _run(OSCILLATION.format(complex="", marker=""), **SPRING)
    assert "\\cos" in _rows(output)[-1] and "i" not in _rows(output)[-1].split("\\cos")[1].split("t")[0]
    unknowns.reset()
    names, output = _run(OSCILLATION.format(complex=", complex=True", marker=""), **SPRING)
    # every row, the ones with the names too
    rows = _rows(output)
    assert not any("\\cos" in row or "\\sin" in row for row in rows)
    assert "e^{\\mathrm{i}" in "".join(rows).replace(" ", "") and "10.0 \\mathrm{i} t" in rows[-1]
    assert names["y"].complex
    assert names["y_1"].magnitude == near(math.cos(1.0))
    # its real part is the real form
    assert "cos(10.0*t)" in str(names["y"].real)


def test_a_complex_starting_velocity_picks_one_exponential():
    names, output = _run(OSCILLATION.format(complex=", complex=True", marker=""),
                         **SPRING | {"v_0": Quantity(10j, "m/s")})
    assert names["y_1"].magnitude == near(cmath.exp(1j))
    assert _rows(output)[-1].count("e^{") == 1


@pytest.mark.parametrize("marker", ["", "   #[solve=numeric]"])
def test_a_boundary_value_problem_with_a_complex_coefficient(marker):
    # the oscillating flow over a plate, u'' = i (omega/nu) u, between two plates
    names, output = _run("y = kj.Variable('m')\nu = Unknown('m/s', of=y, complex=True)\n"
                         f"kj.d(u, 2)/kj.d(y)**2 == 1j*Quantity(2, '1/m^2')*u{marker}\n"
                         "u(Quantity(0, 'm')) == Quantity(1, 'm/s')\nu(Quantity(3, 'm')) == Quantity(0, 'm/s')\n"
                         "u_1 = u(Quantity(1, 'm'))\nus = u(Quantity(np.array([0, 1, 2]), 'm'))\n")
    root = cmath.sqrt(2j)
    exact = [cmath.sinh(root * (3 - at)) / cmath.sinh(3 * root) for at in (0, 1, 2)]
    assert names["u_1"].to("m/s").magnitude == pytest.approx(exact[1], rel=1e-5)
    np.testing.assert_allclose(names["us"].to("m/s").magnitude, exact, rtol=1e-5)
    assert output.count("\\quad \\checkmark") == 2
    if not marker:
        assert "\\text{(characteristic equation)}" in output and "\\text{(general solution)}" in output


def test_a_system_of_complex_functions():
    names, _ = _run("t = kj.Variable('s')\na = Unknown('m', of=t, complex=True)\nb = Unknown('m', of=t, complex=True)\n"
                    "kj.d(a)/kj.d(t) == 1j*Quantity(1, '1/s')*b\nkj.d(b)/kj.d(t) == 1j*Quantity(1, '1/s')*a\n"
                    "a(Quantity(0, 's')) == Quantity(1, 'm')\nb(Quantity(0, 's')) == Quantity(0, 'm')\n"
                    "a_1 = a(Quantity(1, 's'))\nb_1 = b(Quantity(1, 's'))\n")
    assert names["a_1"].magnitude == near(math.cos(1))
    assert names["b_1"].magnitude == near(1j * math.sin(1))


def test_a_nonlinear_equation_is_integrated_in_complex_numbers():
    names, output = _run("t = kj.Variable('s')\na = Unknown('m', of=t, complex=True)\n"
                         "kj.d(a)/kj.d(t) == 1j*Quantity(1, '1/s/m^2')*a**3   #[solve=numeric]\n"
                         "a(Quantity(0, 's')) == Quantity(1, 'm')\na_1 = a(Quantity(1, 's'))\n")
    assert names["a_1"].magnitude == pytest.approx(1 / cmath.sqrt(1 - 2j), rel=1e-6)
    assert "numerically" in output


@pytest.mark.parametrize("marker", ["", "   #[solve=numeric]"])
def test_a_real_function_with_a_complex_equation_is_refused(marker):
    names, output = _run("x = kj.Variable('m')\nf = Unknown('m', of=x)\n"
                         f"kj.d(f)/kj.d(x) == 1j*Quantity(2, '1/m')*f{marker}\nf(Quantity(0, 'm')) == Quantity(1, 'm')\n")
    assert "f" not in names
    assert "has a complex number in it, and $f$ was not declared complex" in output
    assert "\\checkmark" not in output


@pytest.mark.parametrize("marker", ["", "   #[solve=numeric]"])
def test_conditions_on_the_parts_of_a_function(marker):
    source = ("t = kj.Variable('s')\nf = Unknown('m', of=t, complex=True)\n"
              f"kj.d(f)/kj.d(t) == 1j*Quantity(2, '1/s')*f{marker}\nf(Quantity(0, 's')).real == Quantity(1, 'm')\n")
    names, output = _run(source)
    assert "f" not in names and "**Solved**" not in output
    unknowns.reset()
    names, output = _run(source + "f(Quantity(0, 's')).imag == Quantity(3, 'm')\nf_1 = f(Quantity(1, 's'))\n")
    assert names["f_1"].magnitude == pytest.approx((1 + 3j) * cmath.exp(2j), rel=1e-6)
    assert output.count("\\quad \\checkmark") == 2
    assert "\\operatorname{re}" not in output


def test_a_real_unknown_in_a_complex_function_s_equation():
    names, output = _run("t = kj.Variable('s')\nf = Unknown('m', of=t, complex=True)\nn = Unknown('1/s', guess=1.5)\n"
                         "kj.d(f)/kj.d(t) == 1j*n*f\nf(Quantity(0, 's')) == Quantity(1, 'm')\n"
                         "f(Quantity(1, 's')).real == Quantity(0, 'm')\n")
    assert names["n"].magnitude == near(math.pi / 2)
    # the real part, 0 but for rounding, is checked against the whole number
    assert output.count("\\quad \\checkmark") == 2 and "\\neq" not in output


def test_a_real_function_with_an_unknown_frequency_is_a_cosine():
    names, output = _run("t = kj.Variable('s')\nf = Unknown('m', of=t)\nn = Unknown('1/s', guess=1.5)\n"
                         "kj.d(f, 2)/kj.d(t)**2 == -n**2*f\nf(Quantity(0, 's')) == Quantity(1, 'm')\n"
                         "kj.at(kj.d(f)/kj.d(t), t=Quantity(0, 's')) == Quantity(0, 'm/s')\n"
                         "f(Quantity(1, 's')) == Quantity(0, 'm')\n")
    assert names["n"].magnitude == near(math.pi / 2)
    assert "\\cos" in str(names["f"]) or "cos(" in str(names["f"])
    # its value where the cosine is 0 is checked against the amplitude
    assert output.count("\\quad \\checkmark") == 3 and "\\neq" not in output


def test_a_solution_that_is_0_at_a_boundary_has_its_steps():
    # a real one: what it comes to at the far wall is 0 but for rounding
    _, output = _run("x = kj.Variable('m')\nT = Unknown('K', of=x)\nkj.d(T, 2)/kj.d(x)**2 == n**2*T\n"
                     "T(Quantity(0, 'm')) == T_b\nT(L) == Quantity(0, 'K')\n",
                     n=Quantity(2, "1/m"), T_b=Quantity(10, "K"), L=Quantity(3, "m"))
    assert "\\text{(characteristic equation)}" in output


# ------------------------------------------------------------- values and parts


def test_the_parts_of_a_value():
    z = Quantity(3 + 4j, "m")
    assert (z.real, z.imag, abs(z)) == (Quantity(3, "m"), Quantity(4, "m"), Quantity(5, "m"))
    assert (np.real(z), np.imag(z)) == (z.real, z.imag)
    assert z.conjugate() == np.conj(z) == Quantity(3 - 4j, "m")
    assert np.angle(z).to("rad").magnitude == near(math.atan2(4, 3))
    assert np.angle(z, deg=True).to("degree").magnitude == near(math.degrees(math.atan2(4, 3)))
    several = Quantity(np.array([1 + 2j, 2, 3j]), "m")
    np.testing.assert_array_equal(several.imag.magnitude, [2, 0, 3])


def test_a_real_value_s_parts():
    T = Quantity(20, "degC")
    assert T.real == T and T.real.units == T.units
    assert Quantity(5, "m").imag == Quantity(0, "m")


def test_the_conjugate_of_an_expression_takes_real_variables_as_real():
    names, _ = _run("x = kj.Variable('m')\ny = kj.Variable('m')\nz = x + 1j*y\na = np.conj(z)\nb = z.conjugate()\n")
    for name in "ab":
        assert not names[name].magnitude.has(sympy.conjugate)
        assert sympy.expand(names[name].magnitude - (names["x"].magnitude - 1.0 * sympy.I * names["y"].magnitude)) == 0


@pytest.mark.parametrize("value, text", [
    (3 + 4j, r"\left( 3 + 4\mathrm{i} \right)\ \mathrm{m}"), (3 - 1j, r"\left( 3 - \mathrm{i} \right)\ \mathrm{m}"),
    (2j, r"2\mathrm{i}\ \mathrm{m}"), (-1j, r"-\mathrm{i}\ \mathrm{m}"),
    (cmath.exp(1j * math.pi) * 2, r"-2\ \mathrm{m}"),  # an imaginary part that is only rounding
    (1.23456789 - 0.000123456j, r"\left( 1.2346 - 0.00012346\mathrm{i} \right)\ \mathrm{m}"),
])
def test_how_a_value_is_written(value, text):
    with untracked():
        assert numeric_to_string(Quantity(value, "m")).strip().removesuffix(".0") == text or text in numeric_to_string(
            Quantity(value, "m")).replace(".0\\ ", "\\ ")


def test_an_array_of_them_is_written_with_its_imaginary_parts():
    text = numeric_to_string(Quantity(np.array([1 + 2j, 2, 3j]), "m"))
    assert r"1 + 2\mathrm{i}" in text and r"3\mathrm{i}" in text


def test_the_parts_are_written_as_on_paper():
    _, output = _run("z = Quantity(3 + 4j, 'm')\nx = z.real\ny = np.imag(z)\nr = abs(z)\ntheta = np.angle(z)\n"
                     "z_c = z.conjugate()\ns = 2j\n")
    for piece in (r"\operatorname{Re}\left( z \right)", r"\operatorname{Im}\left( z \right)", r"\left| z \right|",
                  r"\arg\left( z \right)", r"\overline{ z }", r"2\mathrm{i}"):
        assert piece in output


CIRCUIT = "i = Unknown('A', complex=True)\ni*(R + 1j*X_L) == V\ns = 0j\n"


@pytest.mark.parametrize("letter", ["i", "j"])
def test_the_imaginary_unit_is_upright_and_a_current_named_i_isnt(letter):
    with params.context(display={"imaginary_unit": letter}):
        names, output = _run(CIRCUIT, V=Quantity(120, "V"), R=Quantity(30, "ohm"), X_L=Quantity(40, "ohm"))
    unit = f"\\mathrm{{{letter}}}"
    shown = output.replace(" ", "")
    assert f"i\\cdot\\left(R+{unit}\\cdotX_{{L}}\\right)&=V" in shown  # as written
    assert f"i&=\\frac{{V}}{{R+{unit}\\cdotX_{{L}}}}" in shown  # as sympy solved it
    assert f"\\left(1.44-1.92{unit}\\right)" in shown and f"0{unit}" in shown
    assert names["i"].to("A").magnitude == near(1.44 - 1.92j)


def test_the_imaginary_unit_is_j_in_a_functions_steps_too():
    with params.context(display={"imaginary_unit": "j"}):
        _, output = _run(OSCILLATION.format(complex=", complex=True", marker=""), **SPRING)
    assert "characteristic equation" in output and output.count("\\mathrm{j}") > 6 and "\\mathrm{i}" not in output


def test_the_letter_is_i_or_j():
    assert params["display.imaginary_unit"] == "i"
    with pytest.raises(ParameterError):
        params["display.imaginary_unit"] = "k"


def test_a_check_compares_both_parts():
    _, output = _run("z == Quantity(1 + 2j, 'm')\nz == Quantity(1 + 3j, 'm')\n", z=Quantity(1 + 2j, "m"))
    assert output.count("\\quad \\checkmark") == 1 and "\\neq" in output


def test_a_limit_on_a_complex_number_has_no_answer():
    _, output = _run("z <= Quantity(3, 'm')\n", z=Quantity(1 + 2j, "m"))
    assert "complex numbers have no order" in output


# ---------------------------------------------------------- how they're declared


def test_a_bound_on_a_complex_unknown_is_an_error():
    with pytest.raises(TypeError, match="complex"):
        kj.Unknown("m", complex=True, bounds=(0, 1))


def test_a_complex_guess_for_a_real_unknown_is_an_error():
    with pytest.raises(TypeError, match="complex"):
        kj.Unknown("m", guess=1 + 2j)


def test_a_complex_point_of_a_real_variable_is_an_error():
    with pytest.raises(Exception, match=r"kj.Variable\(..., complex=True\)"):
        _run("x = kj.Variable('m')\nf = 2*x\nf_1 = kj.at(f, x=Quantity(1 + 2j, 'm'))\n")


def test_the_list_of_unknowns_says_what_can_be_complex():
    _, output = _run("z = Unknown('m', complex=True)\n", solve=False)
    assert "can be a complex number" in output


# ----------------------------------------------------------------- uncertainty


def test_an_uncertainty_that_stops_at_a_complex_number_gives_a_warning():
    y = Quantity(2.0, "m")
    assert y.uncertainty.magnitude > 0
    with pytest.warns(UncertaintyWarning, match="isn't followed through complex numbers") as told:
        z = Quantity(1.0, "m") + 1j * y
    assert told[0].filename == __file__
    assert abs(z).uncertainty.magnitude == 0


def test_exact_values_give_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = Quantity(1, "m") + 1j * Quantity(2, "m")
        assert abs(z * z / Quantity(3, "s")).magnitude == near(5 / 3)


@pytest.mark.parametrize("uncertainty", [None, 0.1, 0.057])  # (the imaginary part's rounding is 0 with 0.1)
def test_a_part_of_a_function_keeps_its_uncertainty(uncertainty):
    U = Quantity(10.0, "m/s", uncertainty=uncertainty)
    names, _ = _run("x = kj.Variable('m')\ny = kj.Variable('m')\nz = x + 1j*y\nW = U*(z + R**2/z)\npsi = W.imag\n"
                    "V = abs(kj.d(W)/kj.d(x))\n", U=U)
    at = {"x": Quantity(1, "m"), "y": Quantity(3, "m")}
    x, y = names["x"], names["y"]  # noqa: F841
    share = (U.uncertainty / U).to("").magnitude
    for name in ("psi", "V"):  # both in proportion to U
        value = kj.at(names[name], **at)
        assert (value.uncertainty / abs(value)).to("").magnitude == near(share)


# ---------------------------------------------------------------------- answers


def test_a_complex_answer_s_hash_rounds_both_parts_at_one_place():
    def of(value, units=None):
        return hashq(value, units, sigfigs=3, verbose=False)[0]

    z = 1.8348609 - 0.7957747j
    assert of(z) == of(z * (1 + 1e-6)) == of(z + 1e-5j)
    assert len({of(z), of(z.conjugate()), of(-z), of(z + 0.05), of(z.real)}) == 5
    assert of(Quantity(z, "m"), "m") == of(Quantity(100 * z, "cm"), "m")
    # a part that is only rounding: the hash a real answer has
    assert of(3 + 1e-15j) == of(3.0)


def test_a_complex_answer_is_left_to_be_scored_by_hand():
    from kilojoule.display import _records

    assert _records._numbers(1 + 2j) is None and _records._numbers(np.array([1 + 2j, 3])) is None
    assert _records._numbers(3 + 0j) == 3.0


# ------------------------------------------------------------------ the module


def test_whether_an_expression_is_real():
    z, w = sympy.Symbol("z", complex=True), sympy.Symbol("w", complex=True)
    x = sympy.Symbol("x")  # not said complex: a real unknown
    for real in (sympy.re(z), abs(z) + x, z * sympy.conjugate(z), sympy.exp(x), sympy.sqrt(x), z.conjugate() + z,
                 sympy.re(z) / (sympy.re(z)**2 + sympy.im(z)**2), sympy.arg(z * w)):
        assert _complex.is_real(real), real
    for not_real in (z, sympy.I * x, z * w, 1 / z, sympy.exp(sympy.I * x), z - 2, z**2):
        assert not _complex.is_real(not_real), not_real


def test_real_exponentials_and_combined_numbers():
    t = sympy.Symbol("t")
    oscillation = 0.5 * sympy.exp(2.0 * sympy.I * t) + 0.5 * sympy.exp(-2.0 * sympy.I * t)
    assert sympy.simplify(_complex.real_form(oscillation) - sympy.cos(2.0 * t)) == 0
    one_way = sympy.exp(2.0 * sympy.I * t)
    assert _complex.real_form(one_way) == one_way
    combined = _complex.with_numbers_combined(1.5 * sympy.sqrt(sympy.I) * t)
    assert complex(combined.subs(t, 1)) == near(1.5 * cmath.sqrt(1j))
    assert not combined.has(sympy.sqrt(sympy.I))


def test_numbers_and_arrays_are_real_when_their_imaginary_parts_are_rounding():
    assert _complex.number(3 + 1e-18j, _complex.NOISE) == 3.0
    assert isinstance(_complex.number(3 + 1j), complex)
    assert _complex.settled(np.array([1 + 1e-17j, 2])).dtype == float
    assert _complex.settled(np.array([1 + 1e-3j, 2])).dtype == complex
    assert _complex.settled(np.array([1, 2])).dtype == float
