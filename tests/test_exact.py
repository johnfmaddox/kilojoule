"""Tests for the exact solutions of a linear partial differential equation:
a wall's, a cylinder's and a sphere's series, solid or with a hole, and what
happens under the surface of a thick solid, each checked against its
equation, its conditions and the solution in textbooks; why an equation has
none; and the steps that lead to one, in the notebook's names.

What a solved function does in a cell, whichever way it's solved, is tested
in test_pde.py."""

import itertools
import math
import re

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erfc, j0, j1, jn_zeros

import _reports
import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._showcalc import exact, exact_steps, pde, unknowns, width
from kilojoule._uncertainty._core import spread_of
from kilojoule.display import Calculations
from kilojoule.units import Quantity

pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

t, x = sp.symbols("t x")
T = sp.Function("T")
f = T(t, x)
f_t, f_x, f_xx = sp.Derivative(f, t), sp.Derivative(f, x), sp.Derivative(f, (x, 2))
ACROSS = np.linspace(0, 1, 21)


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def at(expression, place):
    return sp.Subs(expression, x, place)


def _parts(equation, *conditions):
    call, equation, forms = pde.reduced([(equation, "line 1")], [f])
    return pde.taken_apart(call, equation, forms, "line 1", [(c, f"line {i}") for i, c in enumerate(conditions, 2)])


def exactly(equation, *conditions):
    """The exact solution of `equation` and its conditions, residuals in
    numbers with no units"""
    return exact.solution(_parts(equation, *conditions), "T", ("t", "x"), (" s", " m"))


# ---------------------------------------------------------------- series


#: an end's condition, ``A*T + B*T_x == C``, by its kind: (A, B, C)
LOW = {"value": (1, 0, 2), "slope": (0, 1, 3), "insulated": (0, 1, 0), "convection": (2, -1, 10)}
HIGH = {"value": (1, 0, 4), "slope": (0, 1, -1.5), "insulated": (0, 1, 0), "convection": (0.7, 1, 0.7)}


@pytest.mark.parametrize("low, high", list(itertools.product(LOW, HIGH)))
def test_a_wall_with_any_two_ends(low, high):
    # from x = 1 to 3, with a source
    ends = {1.0: LOW[low], 3.0: HIGH[high]}
    wall = exactly(2*f_t - 1.3*f_xx - 0.8, T(0, x) - 10,
                   *(A*T(t, place) + B*at(f_x, place) - C for place, (A, B, C) in ends.items()))
    inside = np.linspace(1.05, 2.95, 15)
    for time in (0.003, 0.05, 0.4, 2.0, 30.0):
        assert 2*wall.evaluate((1, 0), time, inside) == pytest.approx(
            1.3*wall.evaluate((0, 2), time, inside) + 0.8, abs=1e-7)
        for place, (A, B, C) in ends.items():
            left = A*wall.evaluate((0, 0), time, place) + B*wall.evaluate((0, 1), time, place)
            assert left == pytest.approx(C, abs=1e-7)
    assert wall.evaluate((0, 0), 1e-6, inside) == pytest.approx(10, abs=1e-5)


def test_a_wall_cooled_by_convection():
    # the series for a plane wall in heat transfer textbooks
    Bi = 1.7
    zeta = np.array([brentq(lambda z: z*math.sin(z) - Bi*math.cos(z), n*math.pi + 1e-9, (n + 0.5)*math.pi)
                     for n in range(60)])
    C = 4*np.sin(zeta)/(2*zeta + np.sin(2*zeta))
    wall = exactly(f_t - f_xx, T(0, x) - 1, at(f_x, 0), at(f_x, 1) + Bi*T(t, 1))
    z, c = wall.terms(60)
    assert z == pytest.approx(zeta, rel=1e-13) and np.abs(c) == pytest.approx(np.abs(C), rel=1e-10)
    for time in (0.01, 0.1, 1.0):
        expected = (C*np.exp(-zeta**2*time)) @ np.cos(np.outer(zeta, ACROSS))
        assert wall.evaluate((0, 0), time, ACROSS) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("m", [1, 2], ids=["cylinder", "sphere"])
def test_a_cylinder_and_a_sphere(m):
    r = np.linspace(1e-9, 1, 21)
    spread = sp.Derivative(x**m*f_x, x)/x**m
    # a sudden change of the surface
    body = exactly(f_t - spread, T(0, x) - 1, at(f_x, 0), T(t, 1))
    n = np.arange(1, 60)
    for time in (0.01, 0.1):
        if m == 1:
            zeta = jn_zeros(0, 59)
            expected = (2/(zeta*j1(zeta))*np.exp(-zeta**2*time)) @ j0(np.outer(zeta, r))
        else:
            expected = (2*(-1.0)**(n + 1)/(n*math.pi)*np.exp(-(n*math.pi)**2*time)) @ np.sin(np.outer(n*math.pi, r))/r
        assert body.evaluate((0, 0), time, r) == pytest.approx(expected, abs=1e-9)
    # any surface: the equation with a source, the condition, and the start
    inside = np.linspace(0.05, 0.95, 10)
    for A, B, C in ((1, 0, 4), (0, 1, -1.5), (0, 1, 0), (0.7, 1, 0.7), (0.01, 1, 0.01)):
        body = exactly(f_t - spread - 0.5, T(0, x) - 10 - x**2, at(f_x, 0), A*T(t, 1) + B*at(f_x, 1) - C)
        for time in (0.02, 0.3, 5.0):
            slope, curve = (body.evaluate((0, order), time, inside) for order in (1, 2))
            assert body.evaluate((1, 0), time, inside) == pytest.approx(curve + m*slope/inside + 0.5, abs=1e-7)
            assert A*body.evaluate((0, 0), time, 1.0) + B*body.evaluate((0, 1), time, 1.0) == pytest.approx(C, abs=1e-7)
            assert body.evaluate((0, 1), time, 0.0) == pytest.approx(0, abs=1e-9)
        assert body.evaluate((0, 0), 1e-7, inside) == pytest.approx(10 + inside**2, abs=1e-4)


@pytest.mark.parametrize("m", [1, 2], ids=["cylinder", "sphere"])
@pytest.mark.parametrize("low, high", list(itertools.product(LOW, HIGH)))
def test_a_hollow_cylinder_and_sphere_with_any_two_ends(m, low, high):
    # from a radius of 1 to one of 3, with a source
    ends = {1.0: LOW[low], 3.0: HIGH[high]}
    spread = sp.Derivative(x**m*f_x, x)/x**m
    body = exactly(2*f_t - 1.3*spread - 0.8, T(0, x) - 10 - x,
                   *(A*T(t, place) + B*at(f_x, place) - C for place, (A, B, C) in ends.items()))
    assert isinstance(body, exact.Hollow)
    inside = np.linspace(1.05, 2.95, 15)
    for time in (0.003, 0.05, 0.4, 2.0, 30.0):
        slope, curve = (body.evaluate((0, order), time, inside) for order in (1, 2))
        assert 2*body.evaluate((1, 0), time, inside) == pytest.approx(1.3*(curve + m*slope/inside) + 0.8, abs=1e-6)
        for place, (A, B, C) in ends.items():
            left = A*body.evaluate((0, 0), time, place) + B*body.evaluate((0, 1), time, place)
            assert left == pytest.approx(C, abs=1e-6)
    assert body.evaluate((0, 0), 1e-6, inside) == pytest.approx(10 + inside, abs=1e-4)


@pytest.mark.parametrize("m", [1, 2], ids=["cylinder", "sphere"])
def test_a_hollow_body_goes_to_its_steady_solution(m):
    # between two temperatures, as in textbooks: a logarithm in a pipe's wall, 1/r in a shell
    body = exactly(f_t - sp.Derivative(x**m*f_x, x)/x**m, T(0, x) - 7, T(t, 2) - 5, T(t, 5) - 1)
    r = np.linspace(2, 5, 13)
    steady = 5 - 4*np.log(r/2)/math.log(5/2) if m == 1 else 5 - 4*(1/2 - 1/r)/(1/2 - 1/5)
    assert body.evaluate((0, 0), 200.0, r) == pytest.approx(steady, abs=1e-10)
    assert body.evaluate((0, 0), 0.4, r[1:-1]) != pytest.approx(steady[1:-1], abs=1e-3)


@pytest.mark.parametrize("m", [1, 2], ids=["cylinder", "sphere"])
def test_a_thin_shell_is_a_wall(m):
    # a wall 1 thick at a radius of 1000: the curvature changes it by a part in a thousand
    conditions = lambda low: (T(0, x) - 1, at(f_x, low), at(f_x, low + 1) + 1.7*T(t, low + 1))  # noqa: E731
    wall = exactly(f_t - f_xx, *conditions(0))
    shell = exactly(f_t - sp.Derivative(x**m*f_x, x)/x**m, *conditions(1000))
    for time in (0.01, 0.1, 1.0):
        assert shell.evaluate((0, 0), time, 1000 + ACROSS) == pytest.approx(wall.evaluate((0, 0), time, ACROSS), abs=2e-3)
    assert shell.terms(5)[0] == pytest.approx(wall.terms(5)[0], rel=1e-3)


@pytest.mark.parametrize("m", [1, 2], ids=["cylinder", "sphere"])
def test_a_hollow_bodys_terms(m):
    body = exactly(f_t - sp.Derivative(x**m*f_x, x)/x**m, T(0, x) - 1, 2*T(t, 1) - at(f_x, 1), at(f_x, 3) + 0.7*T(t, 3))
    z, c = body.terms(6)
    for zi, size in zip(z, body.sizes(z)):
        def shape(r, order=0, zi=zi):
            return float(body.shapes(np.array([zi]), np.array([r]), order)[0, 0])

        # each meets both conditions, and the integral of its square is the one a formula gives
        assert 2*shape(1.0) - shape(1.0, 1) == pytest.approx(0, abs=1e-9)
        assert shape(3.0, 1) + 0.7*shape(3.0) == pytest.approx(0, abs=1e-9)
        assert size == pytest.approx(quad(lambda r: r**m*shape(r)**2, 1, 3, epsabs=1e-13, epsrel=1e-12)[0], rel=1e-9)
    # a term for every number there is: none is passed over, and far on the next is pi/length away
    apart = np.diff(body.numbers(400))/2
    assert apart.size == 399 and 0.7*math.pi/2 < apart.min() and apart.max() < 1.01*math.pi/2
    assert apart[-5:] == pytest.approx(math.pi/2, rel=1e-4)


@pytest.mark.parametrize("start, conditions, exact_one", [
    # one term, whose coefficient is integrated numerically
    (sp.sin(sp.pi*x), (T(t, 0), T(t, 1)), sp.exp(-sp.pi**2*t)*sp.sin(sp.pi*x)),
    (3 + 2*sp.cos(sp.pi*x), (at(f_x, 0), at(f_x, 1)), 3 + 2*sp.exp(-sp.pi**2*t)*sp.cos(sp.pi*x)),
    # what's steady from the start on
    (2 + 5*x, (T(t, 0) - 2, at(f_x, 1) - 5), 2 + 5*x),
    # heated at one side with no way out: from its lasting shape on
    (x**2/2, (at(f_x, 0), at(f_x, 1) - 1), x**2/2 + t),
])
def test_starts_that_are_not_uniform(start, conditions, exact_one):
    wall = exactly(f_t - f_xx, T(0, x) - start, *conditions)
    value = sp.lambdify((t, x), exact_one, "numpy")
    for time in (0.0, 0.01, 0.3):
        assert wall.evaluate((0, 0), time, ACROSS) == pytest.approx(value(time, ACROSS), abs=1e-9)


def test_soon_after_a_sudden_change():
    # it takes many terms: the surface of a wall is still that of a solid without an end
    from scipy.special import erfcx

    wall = exactly(f_t - f_xx, T(0, x) - 1, at(f_x, 0), at(f_x, 1) + 3*T(t, 1))
    for time in (1e-4, 1e-6, 1e-8):
        assert wall.evaluate((0, 0), time, 1.0) == pytest.approx(erfcx(3*math.sqrt(time)), abs=2e-5)


def test_a_start_whose_coefficients_are_integrated_uses_fewer_terms():
    # by parts, r in a cylinder leaves 1/r, so its coefficients aren't in closed form: soon after the start, with as
    # many terms as for a uniform one, it would never be done
    rod = exactly(f_t - f_xx - f_x/x, T(0, x) - 20 - 30*x, at(f_x, 0), T(t, 1) - 20)
    assert rod.most() == exact._MOST_INTEGRATED
    inside = np.linspace(0.1, 0.9, 5)
    assert rod.evaluate((0, 0), 1e-7, inside) == pytest.approx(20 + 30*inside, abs=0.01)
    assert exactly(f_t - f_xx - f_x/x, T(0, x) - 20 - 30*x**2, at(f_x, 0), T(t, 1) - 20).most() == exact._MOST


def test_the_numeric_solution_agrees():
    conditions = (T(0, x) - 10, -at(f_x, 0) + 2*(T(t, 0) - 5), at(f_x, 1) + 1.5)
    parts = _parts(f_t - 0.3*f_xx - 0.8, *conditions)
    numeric = pde.Solution(pde.read(parts), "T", ("t", "x"), (" s", " m"), compared=False)
    series = exact.solution(parts, "T", ("t", "x"), (" s", " m"))
    for order, off in (((0, 0), 1e-4), ((0, 1), 2e-3), ((1, 0), 2e-2)):
        for time in (0.02, 0.4, 5.0):
            assert numeric.evaluate(order, time, ACROSS) == pytest.approx(series.evaluate(order, time, ACROSS), abs=off*10)


def test_when_the_first_term_is_enough():
    wall = exactly(f_t - f_xx, T(0, x) - 1, at(f_x, 0), at(f_x, 1) + T(t, 1))
    from_then = wall.alone_from()
    assert 0.15 < from_then < 0.3  # textbooks take a Fourier number of 0.2
    (z, *_), (c, *_) = wall.terms(1)
    first = c*np.exp(-z**2*from_then)*np.cos(z*ACROSS)
    assert first == pytest.approx(wall.evaluate((0, 0), from_then, ACROSS), abs=0.0101)
    # the terms that are shown: some are 0, by symmetry, and are left out
    both = exactly(f_t - f_xx, T(0, x) - 1, T(t, 0), T(t, 1))
    terms, whole = both.terms_shown()
    assert not whole and len(terms) == 3
    assert [round(float(term.subs({t: 0, x: 0.5})), 4) for term in terms[1:]] == [1.2732, -0.4244]


# ---------------------------------------------------------------- no end


DEEP = np.array([0.0, 0.1, 0.5, 2.0])


@pytest.mark.parametrize("side", [1, -1])
def test_under_the_surface_of_a_thick_solid(side):
    # the three solutions in heat transfer textbooks, for a diffusivity of 0.25; the solid is on either side of 2
    a, places = 0.25, 2 + side*DEEP
    slope = side*at(f_x, 2)  # into the solid

    def solid(condition, far=T(t, side*sp.oo) - 20):
        return exactly(f_t - a*f_xx, T(0, x) - 20, condition, far)

    for time in (1e-6, 0.01, 1.0, 100.0):
        depth = DEEP/2/math.sqrt(a*time)
        value = solid(T(t, 2) - 80)
        assert value.evaluate((0, 0), time, places) == pytest.approx(20 + 60*erfc(depth), abs=1e-10)
        assert side*value.evaluate((0, 1), time, 2.0) == pytest.approx(-60/math.sqrt(math.pi*a*time), rel=1e-12)
        flux = solid(slope + 7, far=at(f_x, side*sp.oo))
        expected = 7*(2*np.sqrt(a*time/math.pi)*np.exp(-depth**2) - DEEP*erfc(depth))
        assert flux.evaluate((0, 0), time, places) == pytest.approx(20 + expected, abs=1e-10)
        cooled = solid(-slope - 3*(80 - T(t, 2)))
        if time < 1:  # (the textbooks' form is a very large number times a very small one)
            expected = erfc(depth) - np.exp(3*DEEP + 9*a*time)*erfc(depth + 3*math.sqrt(a*time))
            assert cooled.evaluate((0, 0), time, places) == pytest.approx(20 + 60*expected, abs=1e-9)
        rate = 3*(80 - cooled.evaluate((0, 0), time, 2.0))
        assert -side*cooled.evaluate((0, 1), time, 2.0) == pytest.approx(rate, rel=1e-9)
        for solution in (value, flux, cooled):
            assert solution.evaluate((1, 0), time, places[1:]) == pytest.approx(
                a*solution.evaluate((0, 2), time, places[1:]), rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------- what has no exact solution here


@pytest.mark.parametrize("equation, conditions, why", [
    (f_t - f*f_xx, (T(0, x) - 1, T(t, 0), T(t, 1)), r"line 1 isn't linear in \$T\$"),
    (f_t - (1 + x)*f_xx, (T(0, x) - 1, T(t, 0), T(t, 1)), "has a coefficient that changes with"),
    (f_t - f_xx - f_x, (T(0, x) - 1, T(t, 0), T(t, 1)), "that isn't a cylinder's or a sphere's"),
    (f_t - f_xx + 2*f, (T(0, x) - 1, T(t, 0), T(t, 1)), "has a term with .* itself in it"),
    (f_t - f_xx - sp.sin(t), (T(0, x) - 1, T(t, 0), T(t, 1)), "has a source that changes with"),
    (f_t - f_xx, (T(0, x) - 1, T(t, 0), T(t, 1)**4 + at(f_x, 1)), "line 4 isn't linear in"),
    (f_t - f_xx, (T(0, x) - 1, T(t, 0) - t, T(t, 1)), r"line 3 changes with \$t\$"),
    (f_t - f_xx, (T(0, x) - 1, T(t, 0), at(f_x, 1) - T(t, 1)), "with the signs of line 4, .* would grow without limit"),
    (f_t - f_xx - f_x/x, (T(0, x) - 1, T(t, -0.5), T(t, 1)), "starts below 0"),
    (f_t - f_xx - f_x/x, (T(0, x) - 1, at(f_x, 1), T(t, sp.oo) - 1), "a cylinder or a sphere, and .* goes to infinity"),
    (f_t - f_xx - 1, (T(0, x) - 1, T(t, 0), T(t, sp.oo) - 1), "has a source, and .* goes to infinity"),
    (f_t - f_xx, (T(0, x) - x, T(t, 0), at(f_x, sp.oo)), "starts at values that change with"),
    (f_t - f_xx, (T(0, x) - 1, T(t, 0), T(t, sp.oo)), "line 4 has to be .* value at the start, or a slope of 0"),
    (f_t - f_xx, (T(0, x) - 1, T(t, -sp.oo) - 1, T(t, sp.oo) - 1), "has no end on either side"),
])
def test_why_not(equation, conditions, why):
    with pytest.raises(exact.NotExact, match=why):
        exactly(equation, *conditions)


# ---------------------------------------------------------------- in a cell


def _namespace(**values):
    """A concrete wall, 10 cm thick, at 200 °C"""
    given = dict(k=Quantity(1.4, "W/m/K"), rho=Quantity(2300, "kg/m^3"), c_p=Quantity(880, "J/kg/K"),
                 L=Quantity(10, "cm"), R=Quantity(5, "cm"), h=Quantity(25, "W/m^2/K"), q_s=Quantity(500, "W/m^2"),
                 qdot=Quantity(10000, "W/m^3"), alpha=Quantity(1e-6, "m^2/s"), T_i=Quantity(200, "degC"),
                 T_inf=Quantity(20, "degC"), T_s=Quantity(100, "degC"), x_0=Quantity(0, "m"), t_0=Quantity(0, "s"),
                 t_1=Quantity(2, "hr"))
    return {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np} | given | values


def _solve(source, namespace, solve=True):
    return Calculations(namespace=namespace, input_string=source, solve=solve).cell_output


def _steps(output) -> list:
    """The rows of the solver's report, without the marks and spaces that
    don't change what's read, and with a note that's under its row beside it"""
    block = " \\\\\n".join(_reports.rows(output, notes_beside=True))
    block = re.sub(r"\{\\color\{gray\}\{\{\{\}\^\{\{\\color\{#E07A2F\}\{\\bullet\}\}\}\\mkern-1mu (.*?)\}\}\}", r"\1", block)
    for mark in (r"\left.", r"\left", r"\right", r"\,", r"\qquad", r"\quad"):
        block = block.replace(mark, "")
    block = re.sub(r"\\mathrm\{([a-z]+)\}", r"\1", block)
    block = re.sub(r"\\text\{(.*?)\}", r"\1", block)
    block = re.sub(r"\{\s*(\w+\s*= [01], .*?\\ldots)\}", r" \1", block)
    return [re.sub(r"\s+", " ", row).strip() for row in re.split(r"\\\\\s*\n", block)]


HEAT = "rho*c_p*kj.d(T(t, x))/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2\n"
SPREAD = "kj.d(T(t, x))/kj.d(t) == alpha*kj.d(T, 2)/kj.d(x)**2\n"
START = "T(t=t_0, x=x) == T_i\n"
INSULATED = "kj.at(kj.d(T)/kj.d(x), x=x_0) == 0\n"
COOLED = "kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L) - T_inf)\n"
SURFACE = "T(t, x=x_0) == T_s\n"
DEEP_DOWN = "T(t, x=np.inf) == T_i\n"


def test_the_steps_of_a_series():
    rows = _steps(_solve(HEAT + START + INSULATED + COOLED, _namespace()))
    cos = r"\cos{(\lambda_{n} \cdot x )}"
    decay = r"e^{- a \cdot \lambda_{n}^{2} \cdot t}"
    coefficient = (r"\frac{4 \cdot \sin{(\lambda_{n} \cdot L )}}"
                   r"{2 \cdot \lambda_{n} \cdot L + \sin{(2 \cdot \lambda_{n} \cdot L )}}")
    assert rows == [
        r"a = \frac{k}{\rho \cdot c_{p}} (diffusivity)",
        r"\theta( t, x ) = T - T_{\infty} (measured from the steady solution)",
        r"\frac{ \partial \theta }{ \partial t } = a \cdot \frac{ \partial^{ 2 } \theta }{ {\partial x}^{2} } "
        "(substituting)",
        # the variables are separated
        r"\theta( t, x ) = G( t ) \cdot X( x ) (separating the variables)",
        r"\frac{1}{a \cdot G} \cdot \frac{ d G }{ d t } = \frac{1}{X} \cdot \frac{ d^{ 2 } X }{ {d x}^{2} } = - \lambda^{2} "
        r"(one side has only t and the other only x: both are constant)",
        r"G( t ) = e^{- a \cdot \lambda^{2} \cdot t} (solution in t)",
        r"X( x ) = C_{1} \cdot \cos{(\lambda \cdot x )} + C_{2} \cdot \sin{(\lambda \cdot x )} (solution in x)",
        # each end's condition, as it was written, and for the shape
        r"\frac{ \partial T }{ \partial x } |_{ x = x_{0} } = 0 (boundary condition at x = x_{0}: zero gradient, line 4)",
        r"\frac{ \partial \theta }{ \partial x } |_{ x = 0 } = 0 (for \theta)",
        r"C_{2} = 0 (from the solution in x)",
        r"-k \cdot \frac{ \partial T }{ \partial x } |_{ x = L } = h \cdot ( T( t, L ) - T_{\infty} ) "
        r"(boundary condition at x = L: convection, line 5)",
        r"- k \cdot \frac{ \partial \theta }{ \partial x } |_{ x = L } = h \cdot \theta( t, L ) (for \theta)",
        r"\lambda \cdot k \cdot \sin{(\lambda \cdot L )} = h \cdot \cos{(\lambda \cdot L )} (from the solution in x)",
        r"\lambda_{n} \cdot \tan{(\lambda_{n} \cdot L )} = \frac{h}{k} , n = 1, 2, \ldots (its roots are \lambda_{n})",
        # the sum, and its coefficients from the start
        rf"T( t, x ) = T_{{\infty}} + \sum_{{ n = 1}}^{{\infty}} C_{{n}} \cdot {decay} \cdot {cos} "
        "(the sum of all these solutions)",
        r"T( t_{0}, x ) = T_{i} (initial condition: known temperature, line 3)",
        rf"\sum_{{ n = 1}}^{{\infty}} C_{{n}} \cdot {cos} = T_{{i}} - T_{{\infty}} (from the sum at t = 0)",
        rf"C_{{n}} = \frac{{(T_{{i}} - T_{{\infty}}) \cdot \int_{{ 0 }}^{{ L }} {cos} d x}}"
        r"{\int_{ 0 }^{ L } \cos^{2}{(\lambda_{n} \cdot x )} d x} "
        rf"(multiplied by {cos} and integrated, every other term is 0)",
        rf"= ( T_{{i}} - T_{{\infty}} ) \cdot {coefficient}",
        rf"T( t, x ) = T_{{\infty}} + ( T_{{i}} - T_{{\infty}} ) \cdot \sum_{{ n = 1}}^{{\infty}} {coefficient} "
        rf"\cdot {decay} \cdot {cos} (putting the coefficient in)",
        # with numbers
        r"= 293.15 + 210.38 e^{- 7.5162 \cdot 10^{-5} t} \cos{(10.424 x )} "
        r"- 39.978 e^{- 0.00089737 t} \cos{(36.019 x )} + \cdots ( T\ in\ \mathrm{K},\ t\ in\ s,\ x\ in\ m )"]


def test_the_steps_under_the_surface_of_a_thick_solid():
    output = _solve(SPREAD + START + SURFACE + DEEP_DOWN, _namespace())
    assert "**Solved** lines 2, 3, 4 and 5 for $T$, symbolically:" in output
    eta = r"\frac{x}{2 \cdot \sqrt{\alpha \cdot t}}"
    assert _steps(output) == [
        rf"T( t, x ) = T( \eta ) , \eta = {eta} (one variable in place of two)",
        r"\frac{ \partial T }{ \partial t } = - \frac{\eta}{2 \cdot t} \cdot \frac{ d T }{ d \eta } (chain rule)",
        r"\frac{ \partial^{ 2 } T }{ {\partial x}^{2} } = \frac{1}{4 \cdot \alpha \cdot t} \cdot "
        r"\frac{ d^{ 2 } T }{ {d \eta}^{2} }",
        r"\frac{ d^{ 2 } T }{ {d \eta}^{2} } = - 2 \cdot \eta \cdot \frac{ d T }{ d \eta } (substituting)",
        r"\frac{ d T }{ d \eta } = C_{1} \cdot e^{- \eta^{2}} (separating the variables and integrating)",
        r"T( \eta ) = C_{2} + C_{1} \cdot \int_{ 0 }^{ \eta } e^{- u^{2}} d u (integrating again)",
        r"= C_{2} + \frac{\sqrt{\pi} \cdot C_{1} \cdot \operatorname{erf}{(\eta )}}{2}",
        r"T( t, x_{0} ) = T_{s} (boundary condition at x = x_{0}: known temperature, line 4)",
        r"C_{2} = T_{s} (from T( \eta ) at \eta = 0)",
        r"T( t_{0}, x ) = T_{i} (initial condition: known temperature, line 3)",
        r"C_{2} + \frac{\sqrt{\pi} \cdot C_{1}}{2} = T_{i} (from T( \eta ) at \eta = \infty)",
        r"C_{1} = \frac{2 \cdot (T_{i} - T_{s})}{\sqrt{\pi}} (solving for the constant)",
        r"T( t, \infty ) = T_{i} (boundary condition at x = \infty: known temperature, met too, since "
        r"\eta = \infty there, line 5)",
        rf"T( t, x ) = T_{{s}} + (T_{{i}} - T_{{s}}) \cdot \operatorname{{erf}}{{({eta} )}} (putting the constants in)",
        r"= ( 373.15 + 100.0 \operatorname{erf}{(\frac{500.0 x}{\sqrt{t}} )} )\ \mathrm{K} "
        r"( t\ in\ s,\ x\ in\ m )"]


CYLINDER = """rho*c_p*kj.d(T(t, r))/kj.d(t) == 1/r*kj.d(k*r*kj.d(T)/kj.d(r))/kj.d(r)
T(t=t_0, r=r) == T_i
kj.at(kj.d(T)/kj.d(r), r=0) == 0
"""
SPHERE = CYLINDER.replace("1/r*kj.d(k*r*", "1/r**2*kj.d(k*r**2*")
FLUX = "kj.at(-k*kj.d(T)/kj.d(x), x=x_0) == q_s\n"


@pytest.mark.parametrize("source, some", [
    pytest.param(HEAT[:-1] + " + qdot\n" + START + INSULATED + COOLED, (
        # what the temperature goes to isn't a constant
        r"T_{ss}( x ) = T_{\infty} + \frac{\dot{q} \cdot L}{h} + \frac{\dot{q}}{2 \cdot k} \cdot ( L^{2} - x^{2} ) "
        "(steady solution, which meets the conditions at the ends)",
        r"\theta( t, x ) = T - T_{ss}( x ) (what dies out)",
        r"= ( T_{i} - T_{\infty} - \frac{\dot{q}}{\lambda_{n}^{2} \cdot k} ) \cdot \frac{4 \cdot \sin{(\lambda_{n} "
        r"\cdot L )}}{2 \cdot \lambda_{n} \cdot L + \sin{(2 \cdot \lambda_{n} \cdot L )}}"), id="heat generated inside"),
    pytest.param(HEAT + START + INSULATED + "kj.at(k*kj.d(T)/kj.d(x), x=L) == q_s\n", (
        # it never gets steady
        r"T_{p}( t, x ) = \frac{q_{s} \cdot t}{\rho \cdot c_{p} \cdot L} + \frac{q_{s} \cdot x^{2}}{2 \cdot k \cdot L} "
        "(a solution that meets the conditions at the ends)",
        r"\lambda_{n} = \frac{\pi \cdot n}{L} , n = 0, 1, 2, \ldots (where it holds)",
        r"C_{0} = \frac{\int_{ 0 }^{ L } ( T_{i} - T_{p}( 0, x ) ) d x}{L} (the average at the start)",
        r"= T_{i} - \frac{L \cdot q_{s}}{6 \cdot k}",
        r"= - \frac{q_{s}}{k} \cdot \frac{2 \cdot (-1)^{n} \cdot L}{\pi^{2} \cdot n^{2}}"), id="heat with no way out"),
    pytest.param(SPREAD + START + SURFACE + "T(t, x=L) == T_inf\n", (
        r"T_{ss}( x ) = T_{s} + ( T_{\infty} - T_{s} ) \cdot \frac{x}{L} "
        "(steady solution, which meets the conditions at the ends)",
        r"C_{1} = 0 (from the solution in x)",
        r"\sin{(\lambda \cdot L )} = 0 (from the solution in x)"), id="two temperatures"),
    pytest.param(CYLINDER + "kj.at(-k*kj.d(T)/kj.d(r), r=R) == h*(T(t, r=R) - T_inf)\n", (
        r"X( r ) = C_{1} \cdot J_{0}(\lambda \cdot r) + C_{2} \cdot Y_{0}(\lambda \cdot r) (solution in r)",
        r"C_{2} = 0 (Y_{0}(\lambda \cdot r) is infinite at r = 0)",
        r"\frac{\lambda_{n} \cdot J_{1}(\lambda_{n} \cdot R)}{J_{0}(\lambda_{n} \cdot R)} = \frac{h}{k} , "
        r"n = 1, 2, \ldots (its roots are \lambda_{n})",
        r"= ( T_{i} - T_{\infty} ) \cdot \frac{2 \cdot J_{1}(\lambda_{n} \cdot R)}{\lambda_{n} \cdot R \cdot "
        r"(J^{2}_{0}(\lambda_{n} \cdot R) + J^{2}_{1}(\lambda_{n} \cdot R))}"), id="cylinder"),
    pytest.param(SPHERE + "T(t, r=R) == T_s\n", (
        r"X( r ) = \frac{C_{1} \cdot \sin{(\lambda \cdot r )} + C_{2} \cdot \cos{(\lambda \cdot r )}}{r} (solution in r)",
        r"\lambda_{n} = \frac{\pi \cdot n}{R} , n = 1, 2, \ldots (where it holds)",
        r"= ( T_{i} - T_{s} ) \cdot \frac{2 \cdot (-1)^{n + 1} \cdot R}{\pi \cdot n}"), id="sphere"),
    pytest.param(HEAT + START + FLUX + DEEP_DOWN, (
        # the flux is what has the simple solution
        r"q( t, x ) = - k \cdot \frac{ \partial T }{ \partial x } (what the condition at the surface gives)",
        r"q( t, x ) = q_{s} \cdot \operatorname{erfc}{(\frac{x}{2 \cdot \sqrt{a \cdot t}} )} (putting the constants in)",
        r"= T_{i} + \frac{q_{s}}{k} \cdot ( \frac{2 \cdot \sqrt{a \cdot t} \cdot e^{- \frac{x^{2}}{4 \cdot a "
        r"\cdot t}}}{\sqrt{\pi}} - x \cdot \operatorname{erfc}{(\frac{x}{2 \cdot \sqrt{a \cdot t}} )} ) "
        "(integrating by parts)"), id="thick, heated"),
    pytest.param(HEAT + START + "kj.at(k*kj.d(T)/kj.d(x), x=x_0) == h*(T(t, x=x_0) - T_inf)\n" + DEEP_DOWN, (
        # what the condition gives at the surface is what has the simple solution
        r"w( t, x ) = T - \frac{k}{h} \cdot \frac{ \partial T }{ \partial x } (what the condition at the surface gives)",
        r"w( t, x ) = T_{i} + (T_{\infty} - T_{i}) \cdot \operatorname{erfc}{(\frac{x}{2 \cdot \sqrt{a \cdot t}} )} "
        "(putting the constants in)",
        r"= T_{i} + ( T_{\infty} - T_{i} ) \cdot ( \operatorname{erfc}{(\frac{x}{2 \cdot \sqrt{a \cdot t}} )} "
        r"- e^{\frac{h \cdot x}{k} + \frac{a \cdot h^{2} \cdot t}{k^{2}}} \cdot \operatorname{erfc}{(\frac{x}{2 \cdot "
        r"\sqrt{a \cdot t}} + \frac{h \cdot \sqrt{a \cdot t}}{k} )} ) "
        "(integrating by parts, with the square in the exponent completed)"), id="thick, cooled"),
])
def test_the_steps_that_differ(source, some):
    rows = _steps(_solve(source, _namespace()))
    for row in some:
        assert row in rows, "\n".join(rows)


PIPE = """rho*c_p*kj.d(T(t, r))/kj.d(t) == 1/r*kj.d(k*r*kj.d(T)/kj.d(r))/kj.d(r)
T(t=t_0, r=r) == T_i
"""
SHELL = PIPE.replace("1/r*kj.d(k*r*", "1/r**2*kj.d(k*r**2*")
BETWEEN = "T(t, r=r_i) == T_s\nT(t, r=r_o) == T_inf\n"
HEATED = ("kj.at(-k*kj.d(T)/kj.d(r), r=r_i) == q_s\n"
          "kj.at(-k*kj.d(T)/kj.d(r), r=r_o) == h*(T(t, r=r_o) - T_inf)\n")


@pytest.mark.parametrize("source, some", [
    pytest.param(PIPE + BETWEEN, (
        # the steady part has a logarithm, and its two constants have names
        r"T_{ss}( r ) = A_{2} \cdot \ln{(r )} + A_{1} (steady solution, which meets the conditions at the ends)",
        r"A_{2} = \frac{T_{s} - T_{\infty}}{\ln{(\frac{r_{i}}{r_{o}} )}} (from the conditions at the ends)",
        r"A_{1} = T_{s} - A_{2} \cdot \ln{(r_{i} )} (from the conditions at the ends)",
        # both Bessel functions stay, in the ratio the inner radius gives
        r"R( r ) = C_{1} \cdot J_{0}(\lambda \cdot r) + C_{2} \cdot Y_{0}(\lambda \cdot r) (solution in r)",
        r"C_{2} = - \frac{C_{1} \cdot J_{0}(\lambda \cdot r_{i})}{Y_{0}(\lambda \cdot r_{i})} (from the solution in r)",
        r"J_{0}(\lambda_{n} \cdot r_{o}) \cdot Y_{0}(\lambda_{n} \cdot r_{i}) - J_{0}(\lambda_{n} \cdot r_{i}) \cdot "
        r"Y_{0}(\lambda_{n} \cdot r_{o}) = 0 , n = 1, 2, \ldots (its roots are \lambda_{n})",
        r"R_{n}( r ) = J_{0}(\lambda_{n} \cdot r) \cdot Y_{0}(\lambda_{n} \cdot r_{i}) - J_{0}(\lambda_{n} \cdot r_{i}) "
        r"\cdot Y_{0}(\lambda_{n} \cdot r) (the function for each \lambda_{n})",
        r"C_{n} = \frac{\int_{ r_{i} }^{ r_{o} } r \cdot (T_{i} - T_{ss}( r )) \cdot R_{n}( r ) d r}"
        r"{\int_{ r_{i} }^{ r_{o} } r \cdot {R_{n}( r )}^{2} d r} "
        r"(multiplied by r \cdot R_{n}( r ) and integrated, every other term is 0)"), id="a pipe's wall"),
    pytest.param(PIPE + HEATED, (
        r"A_{2} = - \frac{r_{i} \cdot q_{s}}{k} (from the conditions at the ends)",
        r"C_{2} = - \frac{C_{1} \cdot J_{1}(\lambda \cdot r_{i})}{Y_{1}(\lambda \cdot r_{i})} (from the solution in r)",
        r"R_{n}( r ) = J_{1}(\lambda_{n} \cdot r_{i}) \cdot Y_{0}(\lambda_{n} \cdot r) - J_{0}(\lambda_{n} \cdot r) "
        r"\cdot Y_{1}(\lambda_{n} \cdot r_{i}) (the function for each \lambda_{n})"), id="a pipe heated inside"),
    pytest.param(SHELL + BETWEEN, (
        r"T_{ss}( r ) = \frac{A_{2}}{r} + A_{1} (steady solution, which meets the conditions at the ends)",
        r"A_{1} = T_{s} - \frac{A_{2}}{r_{i}} (from the conditions at the ends)",
        # from the inner radius on, it's a wall's
        r"R( r ) = \frac{C_{1} \cdot \sin{(\lambda \cdot (r - r_{i}) )} + C_{2} \cdot \cos{(\lambda \cdot (r - r_{i}) )}}{r} "
        "(solution in r)",
        r"C_{2} = 0 (from the solution in r)",
        r"\lambda_{n} = \pi \cdot n \cdot \frac{1}{r_{o} - r_{i}} , n = 1, 2, \ldots (where it holds)"), id="a shell"),
    pytest.param(SHELL + HEATED.replace("== q_s", "== 0*q_s"), (
        r"C_{2} = C_{1} \cdot \lambda \cdot r_{i} (from the solution in r)",
        r"R_{n}( r ) = \frac{\lambda_{n} \cdot r_{i} \cdot \cos{(\lambda_{n} \cdot (r - r_{i}) )} + "
        r"\sin{(\lambda_{n} \cdot (r - r_{i}) )}}{r} (the function for each \lambda_{n})"), id="a shell insulated inside"),
])
def test_the_steps_of_a_hollow_cylinder_and_sphere(source, some):
    rows = _steps(_solve(source, _namespace(r_i=Quantity(5, "cm"), r_o=Quantity(10, "cm"))))
    for row in some:
        assert row in rows, "\n".join(rows)
    # the last row has the numbers of the same functions, from the inner radius for a shell
    assert ("(r - 5.0)" in rows[-1]) == ("r**2" in source)


@pytest.mark.parametrize("source", [PIPE + BETWEEN, SHELL + HEATED], ids=["pipe", "shell"])
def test_a_hollow_body_in_a_cell(source):
    results = "T_m = T(t=Quantity(np.array([5, 60, 600, 3600]), 's'), r=Quantity(7, 'cm'))\n"
    found = []
    for method in (True, "numeric"):
        params.reset(user_file=False)
        unknowns.reset()
        namespace = _namespace(r_i=Quantity(5, "cm"), r_o=Quantity(10, "cm"))
        output = _solve(source + results, namespace, method)
        assert ("symbolically (a series" in output) == (method is True)
        found.append(namespace["T_m"].to("K").magnitude)
    assert found[0] == pytest.approx(found[1], abs=0.05)


def test_the_steps_with_convection_at_both_ends():
    # the function of x has two terms, so the sums have it by its name
    both = START + "kj.at(k*kj.d(T)/kj.d(x), x=x_0) == h*(T(t, x=x_0) - T_inf)\n" + COOLED
    output = _solve(HEAT + both, _namespace())
    rows = _steps(output)
    for row in (
        r"X_{n}( x ) = \cos{(\lambda_{n} \cdot x )} + \frac{h \cdot \sin{(\lambda_{n} \cdot x )}}{\lambda_{n} \cdot k} "
        r"(the function for each \lambda_{n})",
        r"T( t, x ) = T_{\infty} + \sum_{ n = 1}^{\infty} C_{n} \cdot e^{- a \cdot \lambda_{n}^{2} \cdot t} \cdot "
        "X_{n}( x ) (the sum of all these solutions)",
        r"C_{n} = \frac{(T_{i} - T_{\infty}) \cdot \int_{ 0 }^{ L } X_{n}( x ) d x}{\int_{ 0 }^{ L } {X_{n}( x )}^{2} d x} "
        "(multiplied by X_{n}( x ) and integrated, every other term is 0)",
    ):
        assert row in rows, "\n".join(rows)
    # with the coefficient put in, the sum is wider than a page
    assert "steps wider than a page are left out" in output
    assert any(row.startswith(r"= ( T_{i} - T_{\infty} ) \cdot \frac{2 \cdot h}{") for row in rows)
    assert not any("putting the coefficient in" in row for row in rows)


def test_a_formula_that_can_be_read():
    # twice as wide as a page as a sum, but not as a product or a fraction
    long, short = "x" + 59*"x", "y"
    assert width.can_be_read(f"{long} + {long}") and not width.can_be_read(f"{long} {long}")
    assert not width.can_be_read(rf"\left( {long} - {long} \right) \cdot {short}")
    assert not width.can_be_read(rf"\frac{{{long} + {long}}}{{{short}}}")
    assert not width.can_be_read(f"{long} + {long} - {long}")


def test_the_steps_use_no_name_twice():
    # n and C have values; it starts at t_1, and the place comes first
    rows = _steps(_solve("""rho*C*kj.d(T(x, t))/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2
T(x=x, t=t_1) == T_i
T(x=x_1, t=t) == T_s
kj.at(kj.d(T)/kj.d(x), x=x_2) == 0
""", _namespace(n=Quantity(2, ""), C=Quantity(880, "J/kg/K"), x_1=Quantity(2, "cm"), x_2=Quantity(8, "cm"))))
    away = r"(\lambda_{n} \cdot (x - x_{1}) )"
    assert r"\lambda_{n} = \frac{\pi \cdot (2 \cdot n - 1)}{2} \cdot \frac{1}{x_{2} - x_{1}} , n = 1, 2, \ldots " \
           "(where it holds)" in rows
    assert (r"T( x, t ) = T_{s} + ( T_{i} - T_{s} ) \cdot \sum_{ n = 1}^{\infty} \frac{4}{\pi \cdot (2 \cdot n - 1)} \cdot "
            rf"e^{{- a \cdot \lambda_{{n}}^{{2}} \cdot (t - t_{{1}})}} \cdot \sin{{{away}}} (putting the coefficient in)") in rows
    assert any(row.startswith("B_{1} = 0") for row in rows) and not any("C_{1}" in row for row in rows)


def test_the_name_of_the_diffusivity():
    # alpha, unless the notebook has something else by that name
    for value, name in ((None, r"\alpha"), (1.4/2300/880, r"\alpha"), (1e-6, "a")):
        unknowns.reset()
        namespace = _namespace(alpha=Quantity(value, "m^2/s")) if value else _namespace()
        if value is None:
            del namespace["alpha"]
        rows = _steps(_solve(HEAT + START + SURFACE + DEEP_DOWN, namespace))
        assert rows[0] == rf"{name} = \frac{{k}}{{\rho \cdot c_{{p}}}} (diffusivity)"


def test_the_reader_s_own_words_for_a_condition():
    rows = _steps(_solve(HEAT + START + INSULATED[:-1] + ' #[condition="the side against the soil"]\n' + COOLED,
                         _namespace()))
    assert r"\frac{ \partial T }{ \partial x } |_{ x = x_{0} } = 0 (the side against the soil, line 4)" in rows


def test_a_measured_temperature_among_the_steps():
    source = "h = Unknown('W/m^2/K')\n" + HEAT + START + INSULATED + COOLED + "T(t=t_1, x=x_0) == T_1\n"
    namespace = _namespace(T_1=Quantity(142, "degC"))
    rows = _steps(_solve(source, namespace))
    assert r"T( t_{1}, x_{0} ) = T_{1} (condition at t = t_{1} and x = x_{0}, which gives h, line 7)" in rows
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25.3, abs=0.05)
    assert namespace["T"](t=namespace["t_1"], x=namespace["x_0"]).to("degC").magnitude == pytest.approx(142, abs=1e-6)


def test_steps_that_are_not_shown(monkeypatch):
    # they're hidden on the function's own line
    source = HEAT[:-1] + " #[show=Nr]\n" + START + SURFACE + DEEP_DOWN
    assert len(_steps(_solve(source, _namespace()))) == 1
    # or they don't give what the solver found
    unknowns.reset()
    value = exact_steps._Work._value
    monkeypatch.setattr(exact_steps._Work, "_value", lambda self, *point: value(self, *point) + 0.5)
    output = _solve(HEAT + START + SURFACE + DEEP_DOWN, _namespace())
    assert len(_steps(output)) == 1 and "symbolically" in output


def test_a_cell_that_asks_for_a_way_to_solve():
    fading = HEAT + START + "T(t, x=x_0) == T_s + (T_i - T_s)*kj.exp(-t/t_1)\n"
    output = _solve(fading + DEEP_DOWN, _namespace())
    assert ("no exact solution: line 4 changes with $t$. To solve it numerically, replace infinity in its condition with a "
            "distance the change doesn't reach.") in output
    unknowns.reset()
    output = _solve(fading + "T(t, x=L) == T_i\n", _namespace(), "symbolic")
    assert "no exact solution: line 4 changes with $t$" in output
    unknowns.reset()
    namespace = _namespace()
    assert ", numerically (" in _solve(fading + "T(t, x=L) == T_i\n", namespace)
    assert namespace["T"](t=namespace["t_1"], x=namespace["x_0"]).to("degC").magnitude == pytest.approx(
        100 + 100/math.e, abs=0.01)
    unknowns.reset()
    output = _solve(HEAT + START + SURFACE + DEEP_DOWN, _namespace(), "numeric")
    assert "$x$ goes to infinity: give the condition at a distance the change doesn't reach" in output
    # a numeric solution wouldn't help here
    unknowns.reset()
    output = _solve(HEAT + START + SURFACE + "T(t, x=np.inf) == T_inf\n", _namespace())
    assert "for $T$: line 5 has to be $T$'s value at the start, or a slope of 0" in output and "numerically" not in output


def test_what_went_in_from_a_sudden_change_on():
    # the flux starts without a limit; what goes in by a time is 2*k*(T_s - T_i)*sqrt(t/(pi*alpha))
    namespace = _namespace()
    _solve(SPREAD + START + SURFACE + DEEP_DOWN + """q = -k*kj.d(T)/kj.d(x)
Q_in = kj.Integral(q(x=x_0), (t, t_0, t_1))
delta = 2*kj.sqrt(alpha*t_1)
T_d = T(t=t_1, x=delta)
""", namespace)
    assert namespace["Q_in"].to("J/m^2").magnitude == pytest.approx(
        -2*1.4*100*math.sqrt(7200/(math.pi*1e-6)), rel=1e-7)
    assert namespace["T_d"].to("degC").magnitude == pytest.approx(100 + 100*math.erf(1), abs=1e-6)


def test_uncertainty_of_an_exact_solution():
    # T = T_s + (T_i - T_s)*erf(eta), so T changes by erfc(eta) for each degree of T_s
    params["uncertainty.typed"] = "exact"  # that of T_s only
    namespace = _namespace(T_s=Quantity(100, "degC").plus_minus(Quantity(4, "delta_degC")))
    _solve(SPREAD + START + SURFACE + DEEP_DOWN + "T_d = T(t=t_1, x=L)\n", namespace)
    eta = 0.1/2/math.sqrt(1e-6*7200)
    assert spread_of(namespace["T_d"]).size() == pytest.approx(
        spread_of(namespace["T_s"]).size()*math.erfc(eta), rel=1e-3)


def test_square_roots_that_are_all_below_the_bar():
    from kilojoule._showcalc import steps

    a, b, c = sp.symbols("a b c", positive=True)
    assert steps._roots_combined(c/(sp.sqrt(a)*sp.sqrt(b))) == c/sp.sqrt(a*b)
    assert steps._roots_combined(sp.sqrt(c)/sp.sqrt(a)) == sp.sqrt(c/a)
