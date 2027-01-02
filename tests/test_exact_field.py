"""Tests for the exact solutions of steady fields: a series across one
direction, checked against its equation, its condition on each side and the
solution in textbooks, for a wall and a cylinder, with sides near and at
infinity; why an equation has none; and the steps that lead to one, in the
notebook's names.

What a field does in a cell, whichever way it's solved, is tested in
test_field.py."""

import itertools
import math

import numpy as np
import pytest
import sympy as sp
from scipy.special import j0, j1, jn_zeros

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._showcalc import exact, exact_field, exact_field_steps, field, unknowns
from kilojoule._uncertainty._core import spread_of
from kilojoule.units import Quantity
from test_exact import _solve, _steps

pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

x, y = sp.symbols("x y")
T = sp.Function("T")
f = T(x, y)
f_x, f_y, f_xx, f_yy = (sp.Derivative(f, *of) for of in ((x,), (y,), ((x, 2),), ((y, 2),)))
LAPLACE = f_xx + f_yy
INSIDE = np.linspace(0.05, 0.95, 7)


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def at(expression, variable, place):
    return sp.Subs(expression, variable, place)


def _parts(equation, *conditions):
    return field.taken_apart(f, equation, {}, "line 1", [(c, f"line {i}") for i, c in enumerate(conditions, 2)])


def exactly(equation, *conditions):
    """The exact solution of `equation` and its conditions, residuals in
    numbers with no units"""
    return exact_field.solution(_parts(equation, *conditions), "T", ("x", "y"), (" m", " m"))


# ---------------------------------------------------------------- series


#: a side's condition, ``A*T + B*(slope) == C``, by its kind: (A, B, C)
LOW = {"value": (1, 0, 2), "slope": (0, 1, 3), "insulated": (0, 1, 0), "convection": (2, -1, 10)}
HIGH = {"value": (1, 0, 4), "slope": (0, 1, -1.5), "insulated": (0, 1, 0), "convection": (0.7, 1, 0.7)}


def _side(kinds, end):
    return (LOW, HIGH)[end][kinds[end]]


@pytest.mark.parametrize("across", list(itertools.product(LOW, HIGH)))
def test_a_rectangle_with_any_four_sides(across):
    # x from 1 to 3 and y from -0.5 to 1, with a source and a conductivity in each direction
    ends = {x: (1.0, 3.0), y: (-0.5, 1.0)}
    X, Y = (ends[v][0] + (ends[v][1] - ends[v][0])*INSIDE for v in (x, y))
    for along in itertools.product(LOW, HIGH):
        sides = [(v, place, *_side(kinds, end)) for v, kinds in ((x, across), (y, along))
                 for end, place in enumerate(ends[v])]
        if all(A == 0 for _, _, A, _, _ in sides):
            continue
        plate = exactly(1.3*f_xx + 2*f_yy + 0.8, *(
            A*f.subs(v, place) + B*at(sp.Derivative(f, v), v, place) - C for v, place, A, B, C in sides))
        u = {order: plate.evaluate(order, X[:, None], Y) for order in ((0, 0), (2, 0), (0, 2))}
        size = max(np.max(np.abs(values)) for values in u.values())
        assert 1.3*u[2, 0] + 2*u[0, 2] + 0.8 == pytest.approx(0, abs=1e-8*size), along
        for v, place, A, B, C in sides:
            points, order = ((place, Y), (1, 0)) if v is x else ((X, place), (0, 1))
            left = A*plate.evaluate((0, 0), *points) + B*plate.evaluate(order, *points)
            assert left == pytest.approx(C, abs=1e-3), (along, v, place)


@pytest.mark.parametrize("across", list(itertools.product(LOW, HIGH)))
def test_a_hollow_cylinder_with_any_four_sides(across):
    # its radius x from 1 to 3 and its height y from -0.5 to 1, with a source
    ends = {x: (1.0, 3.0), y: (-0.5, 1.0)}
    X, Y = (ends[v][0] + (ends[v][1] - ends[v][0])*INSIDE for v in (x, y))
    for along in (("value", "convection"), ("insulated", "value"), ("convection", "slope")):
        sides = [(v, place, *_side(kinds, end)) for v, kinds in ((x, across), (y, along))
                 for end, place in enumerate(ends[v])]
        sleeve = exactly(1.3*(f_xx + f_x/x) + 2*f_yy + 0.8, *(
            A*f.subs(v, place) + B*at(sp.Derivative(f, v), v, place) - C for v, place, A, B, C in sides))
        assert isinstance(sleeve.series, exact.Hollow)
        u = {order: sleeve.evaluate(order, X[:, None], Y) for order in ((0, 0), (1, 0), (2, 0), (0, 2))}
        size = max(np.max(np.abs(values)) for values in u.values())
        assert 1.3*(u[2, 0] + u[1, 0]/X[:, None]) + 2*u[0, 2] + 0.8 == pytest.approx(0, abs=1e-7*size), along
        for v, place, A, B, C in sides:
            points, order = ((place, Y), (1, 0)) if v is x else ((X, place), (0, 1))
            left = A*sleeve.evaluate((0, 0), *points) + B*sleeve.evaluate(order, *points)
            assert left == pytest.approx(C, abs=1e-3), (along, v, place)


def test_a_hollow_cylinder_on_a_grid_agrees():
    equation = f_xx + f_x/x + f_yy + 4
    conditions = T(0.4, y) - 2, at(f_x, x, 1) + 5*T(1, y), T(x, 0) - 9*x, at(f_y, y, 1) + 3*T(x, 1)
    series = exactly(equation, *conditions)
    grid = field.Solution(field.read(_parts(equation, *conditions)), "T", ("x", "y"), (" m", " m"), compared=False)
    radii = 0.4 + 0.6*INSIDE
    for order, good in (((0, 0), 5e-4), ((1, 0), 5e-3), ((0, 1), 5e-3)):
        expected = grid.evaluate(order, radii[:, None], INSIDE)
        assert series.evaluate(order, radii[:, None], INSIDE) == pytest.approx(
            expected, abs=good*float(np.max(np.abs(expected))))


def test_a_long_sleeve_is_a_pipes_wall():
    # far from its two ends, between two temperatures: the logarithm in textbooks
    sleeve = exactly(f_xx + f_x/x + f_yy, T(2, y) - 5, T(5, y) - 1, T(x, 0) - 3, T(x, 60) - 3)
    r = np.linspace(2, 5, 13)
    assert sleeve.evaluate((0, 0), r, 30.0) == pytest.approx(5 - 4*np.log(r/2)/math.log(5/2), abs=1e-9)
    assert sleeve.evaluate((0, 0), r[1:-1], 0.5) != pytest.approx(5 - 4*np.log(r[1:-1]/2)/math.log(5/2), abs=1e-2)


def test_the_plate_in_textbooks():
    # one side at 1 and the others at 0
    n = np.arange(1, 100, 2)
    plate = exactly(LAPLACE, T(0, y), T(1, y), T(x, 0), T(x, 2) - 1)
    for place in (0.3, 1.0, 1.9):
        rise = np.exp(n*np.pi*(place - 2))*(1 - np.exp(-2*n*np.pi*place))/(1 - np.exp(-4*n*np.pi))
        expected = (4/(n*np.pi)*rise) @ np.sin(np.outer(n*np.pi, INSIDE))
        assert plate.evaluate((0, 0), INSIDE, place) == pytest.approx(expected, abs=1e-11)
    # it's the other direction that has the two sides with the same value
    turned = exactly(LAPLACE, T(0, y), T(2, y) - 1, T(x, 0), T(x, 1))
    assert (plate.problem.along, turned.problem.along) == (1, 0)
    assert turned.evaluate((0, 0), 0.7, INSIDE) == pytest.approx(plate.evaluate((0, 0), INSIDE, 0.7), abs=1e-12)


def test_the_rod_in_textbooks():
    # a cylinder with its top at 1, and its side and its bottom at 0
    zeta = jn_zeros(0, 40)
    rod = exactly(f_xx + f_x/x + f_yy, at(f_x, x, 0), T(1, y), T(x, 0), T(x, 1.5) - 1)
    for place in (0.4, 1.2):
        expected = (2/(zeta*j1(zeta))*np.sinh(zeta*place)/np.sinh(1.5*zeta)) @ j0(np.outer(zeta, INSIDE))
        assert rod.evaluate((0, 0), INSIDE, place) == pytest.approx(expected, abs=1e-8)
    # hot at its side, cooled at its top, and heated inside: its equation, and what leaves
    rod = exactly(f_xx + f_x/x + 0.5*f_yy + 3, at(f_x, x, 0), at(f_x, x, 1) + 0.7*(T(1, y) - 5), T(x, 0) - x**2,
                  at(f_y, y, 1) + 4*T(x, 1))
    u = {order: rod.evaluate(order, INSIDE[:, None], INSIDE) for order in ((1, 0), (2, 0), (0, 2))}
    assert u[2, 0] + u[1, 0]/INSIDE[:, None] + 0.5*u[0, 2] == pytest.approx(-3, abs=1e-6)
    assert rod.evaluate((1, 0), 1.0, INSIDE) == pytest.approx(-0.7*(rod.evaluate((0, 0), 1.0, INSIDE) - 5), abs=1e-3)
    assert rod.evaluate((0, 1), INSIDE, 1.0) == pytest.approx(-4*rod.evaluate((0, 0), INSIDE, 1.0), abs=1e-3)
    assert rod.evaluate((0, 0), INSIDE, 0.0) == pytest.approx(INSIDE**2, abs=1e-3)


@pytest.mark.parametrize("known, far", [
    (sp.exp(-sp.pi*y)*sp.sin(sp.pi*x) + 2, T(x, sp.oo) - 2),
    (sp.exp(-sp.pi*y)*sp.sin(sp.pi*x) + 2, at(f_y, y, sp.oo)),
])
def test_a_side_at_infinity(known, far):
    strip = exactly(LAPLACE, T(0, y) - 2, T(1, y) - 2, T(x, 0) - known.subs(y, 0), far)
    there = sp.lambdify((x, y), known, "numpy")
    for place in (0.0, 0.2, 3.0, 50.0):
        assert strip.evaluate((0, 0), INSIDE, place) == pytest.approx(there(INSIDE, place), abs=1e-9)
    # what's insulated goes to its average, and one to -infinity is the same turned around
    strip = exactly(LAPLACE, at(f_x, x, 0), at(f_x, x, 1), T(x, 0) - 6*x**2, at(f_y, y, sp.oo))
    assert strip.evaluate((0, 0), INSIDE, 40.0) == pytest.approx(2, abs=1e-9)
    turned = exactly(LAPLACE, at(f_x, x, 0), at(f_x, x, 1), T(x, 0) - 6*x**2, at(f_y, y, -sp.oo))
    assert turned.evaluate((0, 0), INSIDE, -0.3) == pytest.approx(strip.evaluate((0, 0), INSIDE, 0.3), abs=1e-12)


@pytest.mark.parametrize("equation, conditions", [
    (LAPLACE, (T(0, y), T(1, y), T(x, 0), T(x, 1) - x*(1 - x))),
    (LAPLACE + 10, (-at(f_x, x, 0) + 5*T(0, y), at(f_x, x, 1) + 5*T(1, y), -at(f_y, y, 0) + 5*T(x, 0),
                    at(f_y, y, 1) + 5*(T(x, 1) - 3))),
    (f_xx + f_x/x + f_yy + 4, (at(f_x, x, 0), at(f_x, x, 1), T(x, 0) - 9*x, at(f_y, y, 1) + 3*T(x, 1))),
], ids=["a parabola on top", "convection on every side", "an insulated cylinder"])
def test_the_numeric_solution_agrees(equation, conditions):
    series = exactly(equation, *conditions)
    grid = field.Solution(field.read(_parts(equation, *conditions)), "T", ("x", "y"), (" m", " m"), compared=False)
    for order, good in (((0, 0), 5e-4), ((1, 0), 5e-3), ((0, 1), 5e-3)):
        expected = grid.evaluate(order, INSIDE[:, None], INSIDE)
        assert series.evaluate(order, INSIDE[:, None], INSIDE) == pytest.approx(
            expected, abs=good*float(np.max(np.abs(expected))))


def test_what_a_series_makes_at_a_side_and_past_it():
    plate = exactly(LAPLACE, T(0, y), T(1, y), T(x, 0), T(x, 1) - 1)
    # the sum has a value at the side itself, where its terms don't get smaller
    assert plate.evaluate((0, 0), 0.5, 1.0) == pytest.approx(1, abs=1e-3)
    assert plate.evaluate((0, 1), 0.5, 1 - 1e-6) == pytest.approx(plate.evaluate((0, 1), 0.5, 1.0), rel=1e-3)
    with pytest.raises(ValueError, match="T is solved for y from 0 to 1 m, not at y = 1.1 m"):
        plate.evaluate((0, 0), 0.5, 1.1)
    # with the terms shown, far enough from the side, it's nearly there
    terms, whole = plate.terms_shown()
    assert not whole and len(terms) == 3
    assert float(sum(terms).doit().subs({x: 0.5, y: 0.5})) == pytest.approx(0.25, abs=1e-3)


# ---------------------------------------------------------------- what has none


VALUES = T(0, y), T(1, y), T(x, 0), T(x, 1) - 1


@pytest.mark.parametrize("equation, conditions, why", [
    (f*f_xx + f_yy, VALUES, r"line 1 isn't linear in \$T\$"),
    (LAPLACE - 2*f, VALUES, "has a term with .* itself in it"),
    ((1 + x)*f_xx + f_yy, VALUES, "has a coefficient that changes with"),
    (LAPLACE + f_x, VALUES, "has a term with a slope of .* that isn't that of a cylinder's radius"),
    (LAPLACE + x*y, VALUES, "has a source that changes with"),
    (LAPLACE, (*VALUES[:3], at(f_y, y, 1) + T(x, 1)**4), "line 5 isn't linear in"),
    (LAPLACE, (*VALUES[:3], at(f_y, y, 1) + (1 + x)*T(x, 1)), "line 5 has a coefficient that changes along its side"),
    (LAPLACE, (T(0, y) - y, T(1, y), T(x, 0) - x, T(x, 1)), "changes along its side"),
    (f_xx + f_x/x + f_yy, (T(-0.5, y), T(1, y), T(x, 0), T(x, 1) - 1), "starts below 0"),
    (LAPLACE, (*VALUES[:3], at(f_y, y, 1) - T(x, 1)), "slope there is the wrong way around"),
    (LAPLACE, (T(0, y), T(sp.oo, y), T(x, 0) - 1, T(x, sp.oo)), "both go to infinity"),
    (LAPLACE, (T(0, y), T(1, y), T(x, 0) - 1, T(x, sp.oo) - 3), "line 5"),
])
def test_why_not(equation, conditions, why):
    with pytest.raises(exact.NotExact, match=why):
        exactly(equation, *conditions)


# ---------------------------------------------------------------- steps


def _namespace(**values):
    """A concrete block, 10 cm by 5 cm"""
    given = dict(k=Quantity(1.4, "W/m/K"), L=Quantity(10, "cm"), W=Quantity(5, "cm"), h=Quantity(25, "W/m^2/K"),
                 q_s=Quantity(500, "W/m^2"), qdot=Quantity(10000, "W/m^3"), T_1=Quantity(20, "degC"),
                 T_2=Quantity(100, "degC"), T_3=Quantity(60, "degC"), T_inf=Quantity(20, "degC"),
                 T_m=Quantity(50, "K"), x_0=Quantity(0, "m"), y_0=Quantity(0, "m"), z_0=Quantity(0, "m"),
                 R=Quantity(5, "cm"), H=Quantity(20, "cm"), k_x=Quantity(2, "W/m/K"), k_y=Quantity(8, "W/m/K"))
    return {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np} | given | values


HEAT = "kj.d(T(x, y), 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2 == 0\n"
LEFT, RIGHT = "T(x=x_0, y=y) == T_1\n", "T(x=L, y=y) == T_1\n"
BOTTOM, TOP = "T(x=x, y=y_0) == T_1\n", "T(x=x, y=W) == T_2\n"
INSULATED = "kj.at(kj.d(T)/kj.d(x), x=x_0) == 0\n"
INSULATED_BELOW = "kj.at(kj.d(T)/kj.d(y), y=y_0) == 0\n"
COOLED = "kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(x=L, y=y) - T_inf)\n"
COOLED_ABOVE = "kj.at(-k*kj.d(T)/kj.d(y), y=W) == h*(T(x, y=W) - T_inf)\n"


def test_the_steps_of_the_plate_in_textbooks():
    output = _solve(HEAT + LEFT + RIGHT + BOTTOM + TOP, _namespace())
    assert "**Solved** lines 2, 3, 4, 5 and 6 for $T$, symbolically:" in output
    sin, sinh = r"\sin{(\lambda_{n} \cdot x )}", r"\sinh{(\lambda_{n} \cdot y )}"
    above = r"\sinh{(\lambda_{n} \cdot W )}"
    size = r"\frac{2}{\pi \cdot n} \cdot ( 1 - (-1)^{n} )"
    assert _steps(output) == [
        r"\theta( x, y ) = T - T_{1} (measured from T_{1})",
        r"\frac{ \partial^{ 2 } \theta }{ {\partial x}^{2} } + \frac{ \partial^{ 2 } \theta }{ {\partial y}^{2} } = 0 "
        "(substituting)",
        # the variables are separated
        r"\theta( x, y ) = X( x ) \cdot Y( y ) (separating the variables)",
        r"- \frac{1}{X} \cdot \frac{ d^{ 2 } X }{ {d x}^{2} } = \frac{1}{Y} \cdot \frac{ d^{ 2 } Y }{ {d y}^{2} } = "
        r"\lambda^{2} (one side has only x and the other only y: both are constant)",
        # across x, what the two sides that are alike leave
        r"X( x ) = C_{1} \cdot \cos{(\lambda \cdot x )} + C_{2} \cdot \sin{(\lambda \cdot x )} (solution in x)",
        r"T( x_{0}, y ) = T_{1} (boundary condition at x = x_{0}: known temperature, line 3)",
        r"\theta( 0, y ) = 0 (for \theta)",
        "C_{1} = 0 (from the solution in x)",
        r"T( L, y ) = T_{1} (boundary condition at x = L: known temperature, line 4)",
        r"\theta( L, y ) = 0 (for \theta)",
        r"\sin{(\lambda \cdot L )} = 0 (from the solution in x)",
        r"\lambda_{n} = \frac{\pi \cdot n}{L} , n = 1, 2, \ldots (where it holds)",
        # along y, what the side opposite leaves
        r"Y( y ) = C_{3} \cdot \cosh{(\lambda \cdot y )} + C_{4} \cdot \sinh{(\lambda \cdot y )} (solution in y)",
        r"T( x, y_{0} ) = T_{1} (boundary condition at y = y_{0}: known temperature, line 5)",
        r"\theta( x, 0 ) = 0 (for \theta)",
        "C_{3} = 0 (from the solution in y)",
        # the sum, and its coefficients from the last side
        rf"T( x, y ) = T_{{1}} + \sum_{{ n = 1}}^{{\infty}} C_{{n}} \cdot {sin} \cdot {sinh} "
        "(the sum of all these solutions)",
        r"T( x, W ) = T_{2} (boundary condition at y = W: known temperature, line 6)",
        rf"\sum_{{ n = 1}}^{{\infty}} C_{{n}} \cdot {above} \cdot {sin} = T_{{2}} - T_{{1}} (from the sum at y = W)",
        rf"C_{{n}} = \frac{{(T_{{2}} - T_{{1}}) \cdot \int_{{ 0 }}^{{ L }} {sin} d x}}{{{above} \cdot \int_{{ 0 }}^{{ L }} "
        rf"\sin^{{2}}{{(\lambda_{{n}} \cdot x )}} d x}} (multiplied by {sin} and integrated, every other term is 0)",
        rf"= ( T_{{2}} - T_{{1}} ) \cdot {size} \cdot \frac{{1}}{{{above}}}",
        rf"T( x, y ) = T_{{1}} + ( T_{{2}} - T_{{1}} ) \cdot \sum_{{ n = 1}}^{{\infty}} {size} \cdot {sin} \cdot "
        rf"\frac{{{sinh}}}{{{above}}} (putting the coefficient in)",
        # with numbers
        r"= 293.15 + 44.262 \sin{(31.416 x )} \sinh{(31.416 y )} + 0.61007 \sin{(94.248 x )} "
        r"\sinh{(94.248 y )} + \cdots ( T\ in\ \mathrm{K},\ x\ in\ m,\ y\ in\ m )"]


ROD = """kj.d(r*kj.d(T(r, z))/kj.d(r))/kj.d(r)/r + kj.d(T, 2)/kj.d(z)**2 == 0
kj.at(kj.d(T)/kj.d(r), r=0) == 0
T(r=R, z=z) == T_1
T(r=r, z=z_0) == T_1
T(r=r, z=H) == T_2
"""


@pytest.mark.parametrize("source, some", [
    pytest.param(HEAT + INSULATED + COOLED + BOTTOM.replace("T_1", "T_2") + INSULATED_BELOW.replace("y_0", "W"), (
        # the condition of 0 is at the top, so y is measured down from it
        r"Y( y ) = C_{3} \cdot \cosh{(\lambda \cdot (W - y) )} + C_{4} \cdot \sinh{(\lambda \cdot (W - y) )} "
        "(solution in y)",
        "C_{4} = 0 (from the solution in y)",
        r"\lambda_{n} \cdot \tan{(\lambda_{n} \cdot L )} = \frac{h}{k} , n = 1, 2, \ldots (its roots are \lambda_{n})",
        r"= ( T_{2} - T_{\infty} ) \cdot \frac{4 \cdot \sin{(\lambda_{n} \cdot L )}}{2 \cdot \lambda_{n} \cdot L + "
        r"\sin{(2 \cdot \lambda_{n} \cdot L )}} \cdot \frac{1}{\cosh{(\lambda_{n} \cdot W )}}"), id="cooled at a side"),
    pytest.param(HEAT.replace("== 0", "+ qdot/k == 0") + INSULATED + RIGHT + INSULATED_BELOW + COOLED_ABOVE, (
        # what's generated is in a part that has only x in it
        r"T_{p}( x ) = T_{1} + \frac{\dot{q}}{2 \cdot k} \cdot ( L^{2} - x^{2} ) "
        "(meets the equation, and the conditions at both ends of x)",
        r"\theta( x, y ) = T - T_{p}( x ) (what's left)",
        r"\frac{ \partial \theta }{ \partial y } |_{ y = W } + \frac{h}{k} \cdot \theta( x, W ) = "
        r"\frac{h \cdot (T_{\infty} - T_{p}( x ))}{k} (for \theta)",
        r"= \frac{h \cdot (T_{\infty} - T_{1} - \frac{\dot{q}}{\lambda_{n}^{2} \cdot k})}{k} \cdot "
        r"\frac{4 \cdot (-1)^{n + 1}}{\pi \cdot (2 \cdot n - 1)} \cdot \frac{1}{\lambda_{n} \cdot \sinh{(\lambda_{n} "
        r"\cdot W )} + \frac{h \cdot \cosh{(\lambda_{n} \cdot W )}}{k}}"), id="heated inside, cooled above"),
    pytest.param(HEAT + LEFT + RIGHT + "kj.at(-k*kj.d(T)/kj.d(y), y=y_0) == q_s\n" + TOP.replace("T_2", "T_1"), (
        r"-k \cdot \frac{ \partial T }{ \partial y } |_{ y = y_{0} } = q_{s} (boundary condition at y = y_{0}: known "
        "heat flux, line 5)",
        r"= \frac{q_{s}}{k} \cdot \frac{2}{\pi \cdot n} \cdot ( 1 - (-1)^{n} ) \cdot \frac{1}{\lambda_{n} \cdot "
        r"\cosh{(\lambda_{n} \cdot W )}}"), id="a heat flux"),
    pytest.param(HEAT + LEFT + RIGHT + BOTTOM + TOP.replace("T_2", "T_1 + T_m*np.sin(np.pi*x/L)"), (
        "n = 1 (that term alone is the condition)",
        r"T( x, y ) = T_{1} + T_{m} \cdot \sin{(\frac{\pi \cdot x}{L} )} \cdot \frac{\sinh{(\frac{\pi \cdot y}{L} )}}"
        r"{\sinh{(\frac{\pi \cdot W}{L} )}} (putting the coefficient in)",
        # which is the whole solution, with no more terms
        r"= ( 293.15 + 21.727 \sin{(31.416 x )} \sinh{(31.416 y )} )\ \mathrm{K} ( x\ in\ m,\ y\ in\ m )"),
        id="a sine"),
    pytest.param(HEAT + LEFT + RIGHT + BOTTOM.replace("T_1", "T_2") + "T(x=x, y=np.inf) == T_1\n", (
        r"Y( y ) = C_{3} \cdot e^{\lambda \cdot y} + C_{4} \cdot e^{- \lambda \cdot y} (solution in y)",
        r"C_{3} = 0 (e^{\lambda \cdot y} grows without limit)",
        r"T( x, y ) = T_{1} + ( T_{2} - T_{1} ) \cdot \sum_{ n = 1}^{\infty} \frac{2}{\pi \cdot n} \cdot "
        r"( 1 - (-1)^{n} ) \cdot \sin{(\lambda_{n} \cdot x )} \cdot e^{- \lambda_{n} \cdot y} "
        "(putting the coefficient in)"), id="to infinity"),
    pytest.param(HEAT + LEFT.replace("T_1", "T_2") + RIGHT + BOTTOM + TOP.replace("T_2", "T_3"), (
        # each end of y has a sum of its own
        r"T_{p}( x ) = T_{2} + ( T_{1} - T_{2} ) \cdot \frac{x}{L} "
        "(meets the equation, and the conditions at both ends of x)",
        r"Y( y ) = C_{3} \cdot \sinh{(\lambda \cdot (W - y) )} + C_{4} \cdot \sinh{(\lambda \cdot y )} "
        "(solution in y, written so that each part is 0 in the condition at one end)",
        r"= ( T_{1} - T_{2} ) \cdot \frac{2}{\pi \cdot n} \cdot \frac{1}{\sinh{(\lambda_{n} \cdot W )}}",
        r"= \frac{2}{\pi \cdot n} \cdot ( T_{3} - T_{2} - (-1)^{n} \cdot ( T_{3} - T_{1} ) ) \cdot "
        r"\frac{1}{\sinh{(\lambda_{n} \cdot W )}}",
        # a term that's 0 but for rounding isn't there
        r"= 373.15 - 800.0 x - 22.131 \sin{(31.416 x )} \sinh{(31.416 (0.05 - y) )} + \sin{(62.832 x )} "
        r"(- 2.205 \sinh{(62.832 y )} - 2.205 \sinh{(62.832 (0.05 - y) )}) + \cdots "
        r"( T\ in\ \mathrm{K},\ x\ in\ m,\ y\ in\ m )"), id="four temperatures"),
    pytest.param(ROD, (
        r"\frac{1}{r} \cdot \frac{ \partial }{ \partial r } ( r \cdot \frac{ \partial \theta }{ \partial r } ) + "
        r"\frac{ \partial^{ 2 } \theta }{ {\partial z}^{2} } = 0 (substituting)",
        r"C_{2} = 0 (Y_{0}(\lambda \cdot r) is infinite at r = 0)",
        r"J_{0}(\lambda_{n} \cdot R) = 0 , n = 1, 2, \ldots (its roots are \lambda_{n})",
        r"Z( z ) = C_{3} \cdot \cosh{(\lambda \cdot z )} + C_{4} \cdot \sinh{(\lambda \cdot z )} (solution in z)",
        r"= ( T_{2} - T_{1} ) \cdot \frac{2}{\lambda_{n} \cdot R \cdot J_{1}(\lambda_{n} \cdot R)} \cdot "
        r"\frac{1}{\sinh{(\lambda_{n} \cdot H )}}",
        r"= 293.15 + 0.017028 \sinh{(48.097 z )} J_{0}(0.48097 r) - 4.3856 \cdot 10^{-8} "
        r"\sinh{(110.4 z )} J_{0}(1.104 r) + \cdots ( T\ in\ \mathrm{K},\ r\ in\ cm,\ z\ in\ m )"), id="a rod"),
    pytest.param("k_x*kj.d(T(x, y), 2)/kj.d(x)**2 + k_y*kj.d(T, 2)/kj.d(y)**2 == 0\n" + LEFT + RIGHT + BOTTOM + TOP, (
        r"\frac{k_{x}}{k_{y}} \cdot \frac{ \partial^{ 2 } \theta }{ {\partial x}^{2} } + "
        r"\frac{ \partial^{ 2 } \theta }{ {\partial y}^{2} } = 0 (substituting)",
        r"Y( y ) = C_{3} \cdot \cosh{(\lambda \cdot y \cdot \sqrt{\frac{k_{x}}{k_{y}}} )} + C_{4} \cdot "
        r"\sinh{(\lambda \cdot y \cdot \sqrt{\frac{k_{x}}{k_{y}}} )} (solution in y)"), id="two conductivities"),
])
def test_the_steps_that_differ(source, some):
    rows = [row.removeprefix("& ").replace(" = ", " = ", 1) if row.startswith("& ") else row
            for row in _steps(_solve(source, _namespace()))]
    for row in some:
        assert row in rows, "\n".join(rows)


def test_the_steps_of_a_hollow_cylinder():
    source = ROD.splitlines()[0] + """
T(r=r_i, z=z) == T_2
T(r=R, z=z) == T_1
T(r=r, z=z_0) == T_1
T(r=r, z=H) == T_1
"""
    rows = _steps(_solve(source, _namespace(r_i=Quantity(2, "cm"), z_0=Quantity(0, "cm"))))
    for row in (
            # what meets the conditions at the two radii has a logarithm, and its constants have names
            r"T_{p}( r ) = A_{2} \cdot \ln{(r )} + A_{1} (meets the equation, and the conditions at both ends of r)",
            r"A_{1} = T_{2} - A_{2} \cdot \ln{(r_{i} )} (from the conditions at the ends)",
            r"C_{2} = - \frac{C_{1} \cdot J_{0}(\lambda \cdot r_{i})}{Y_{0}(\lambda \cdot r_{i})} (from the solution in r)",
            r"J_{0}(\lambda_{n} \cdot R) \cdot Y_{0}(\lambda_{n} \cdot r_{i}) - J_{0}(\lambda_{n} \cdot r_{i}) \cdot "
            r"Y_{0}(\lambda_{n} \cdot R) = 0 , n = 1, 2, \ldots (its roots are \lambda_{n})"):
        assert row in rows, "\n".join(rows)


def test_the_steps_with_convection_on_every_side():
    # two sums, which can be on two lines, and no numbers: a term with them is wider than a page
    output = _solve(HEAT.replace("== 0", "+ qdot/k == 0")
                    + "kj.at(k*kj.d(T)/kj.d(x), x=x_0) == h*(T(x=x_0, y=y) - T_inf)\n" + COOLED
                    + "kj.at(k*kj.d(T)/kj.d(y), y=y_0) == h*(T(x, y=y_0) - T_inf)\n" + COOLED_ABOVE, _namespace())
    assert "**Solved** lines 2, 3, 4, 5 and 6 for $T$, symbolically (steps wider than a page are left out):" in output
    rows = _steps(output)
    assert (r"T( x, y ) = T_{p}( x ) + \sum_{ n = 1}^{\infty} C_{n} \cdot X_{n}( x ) \cdot ( \cosh{(\lambda_{n} \cdot "
            r"(W - y) )} + \frac{h \cdot \sinh{(\lambda_{n} \cdot (W - y) )}}{\lambda_{n} \cdot k} ) + "
            r"\sum_{ n = 1}^{\infty} D_{n} \cdot X_{n}( x ) \cdot ( \cosh{(\lambda_{n} \cdot y )} + "
            r"\frac{h \cdot \sinh{(\lambda_{n} \cdot y )}}{\lambda_{n} \cdot k} ) (the sum of all these solutions)") in rows
    assert rows[-1] == "T( x, y ) = a function of x and y , from the exact solution"


def test_the_steps_of_what_changes_in_one_direction_only():
    # insulated on two sides facing each other: across the other two, there's nothing left for a sum
    source = HEAT.replace("== 0", "+ qdot/k == 0") + LEFT + RIGHT + INSULATED_BELOW + INSULATED_BELOW.replace("y_0", "W")
    rows = _steps(_solve(source, _namespace()))
    assert rows[0] == (r"T_{p}( x ) = T_{1} + \frac{\dot{q}}{2 \cdot k} \cdot x \cdot ( L - x ) (meets the equation, and "
                       "the conditions at both ends of x)")
    assert rows[1] == "T( x, y ) = T_{p}( x ) (meets the other two conditions too)" and len(rows) == 3


def test_steps_that_are_not_shown(monkeypatch):
    # they don't give what the solver found
    ratio = exact_field_steps._ratio
    monkeypatch.setattr(exact_field_steps, "_ratio", lambda rise, size: 1.01*ratio(rise, size))
    output = _solve(HEAT + LEFT + RIGHT + BOTTOM + TOP, _namespace())
    assert "symbolically" in output and "separating the variables" not in output
    # nor are there any where it's the slope that's given at both ends of x, and only there it can be done
    monkeypatch.undo()
    unknowns.reset()
    output = _solve(HEAT + INSULATED + INSULATED.replace("x_0", "L") + BOTTOM + TOP.replace("T_2", "T_1 + T_m*x/L"),
                    _namespace())
    assert "symbolically" in output and "separating the variables" not in output


def test_the_steps_use_no_name_twice():
    # the sides are at X and Y, and what's over T_1 on top is theta
    rows = _steps(_solve((HEAT + LEFT + RIGHT + BOTTOM + TOP).replace("L", "X").replace("W", "Y").replace(
        "T_2", "T_1 + theta"), _namespace(X=Quantity(10, "cm"), Y=Quantity(5, "cm"), theta=Quantity(80, "K"))))
    assert r"\phi( x, y ) = F( x ) \cdot G( y ) (separating the variables)" in rows
    assert not any(row.startswith((r"\theta(", "X(", "Y(")) for row in rows)
    assert any(row.startswith("= 293.15 + 44.262 ") for row in rows)


def test_the_uncertainty_of_an_exact_field():
    # three quarters of one side's uncertainty, by symmetry, and one quarter of the other's
    namespace = _namespace(T_1=Quantity(20, "degC").plus_minus(1), T_2=Quantity(100, "degC").plus_minus(2),
                           W=Quantity(10, "cm"))
    _solve(HEAT + LEFT + RIGHT + BOTTOM + TOP + "T_c = T(x=L/2, y=W/2)\n", namespace)
    assert spread_of(namespace["T_c"]).size() == pytest.approx(math.hypot(0.75, 0.5), rel=1e-6)
