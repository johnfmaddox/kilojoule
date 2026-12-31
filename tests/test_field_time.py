"""Tests for a field that changes with time: a function of the time and two
directions, solved numerically from its equation, its start and a condition
on each of its four sides, checked against the product of two exact
solutions in one direction and against solutions made up for the purpose;
the results worked out from it in ``%%kilojoule`` cells; and why an equation
or its conditions can't be used.

Its exact solution, where it has one, is tested in
test_exact_field_time.py: the cells here ask for the numeric one."""

import numpy as np
import pytest
import sympy as sp

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._showcalc import exact, field_time, pde, unknowns
from kilojoule._uncertainty._core import spread_of
from kilojoule.display import Calculations
from kilojoule.units import Quantity

pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

t, x, y = sp.symbols("t x y")
T = sp.Function("T")
f = T(t, x, y)
f_t, f_x, f_y = sp.Derivative(f, t), sp.Derivative(f, x), sp.Derivative(f, y)
f_xx, f_yy = sp.Derivative(f, (x, 2)), sp.Derivative(f, (y, 2))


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
    call, equation, forms = pde.reduced([(equation, "line 1")], [f])
    return field_time.taken_apart(call, equation, forms, "line 1",
                                  [(c, f"line {i}") for i, c in enumerate(conditions, 2)])


def solved(equation, *conditions, **how):
    """The numeric solution of `equation` and its conditions, residuals in
    numbers with no units"""
    return field_time.Solution(field_time.read(_parts(equation, *conditions)), "T", ("t", "x", "y"),
                               (" s", " m", " m"), **how)


def wall(spread, *ends):
    """The exact solution in one direction that starts at 1: `spread` is
    what the equation has for the second derivative of ``g(t, x)``"""
    g = sp.Function("T")(t, x)
    call, equation, forms = pde.reduced([(sp.Derivative(g, t) - spread(g), "line 1")], [g])
    parts = pde.taken_apart(call, equation, forms, "line 1", [
        (g.subs(t, 0) - 1, "line 2"), *((end(g), f"line {i}") for i, end in enumerate(ends, 3))])
    return exact.solution(parts, "T", ("t", "x"), (" s", " m"))


# ---------------------------------------------------------------- against exact solutions


def test_a_bar_is_the_product_of_two_walls():
    # insulated at x = 0 and y = 0, convection at x = 1, and 0 at y = 0.5
    bar = solved(f_t - f_xx - f_yy, f.subs(t, 0) - 1, at(f_x, x, 0), at(f_x, x, 1) + 2*f.subs(x, 1), at(f_y, y, 0),
                 f.subs(y, 0.5))
    flat = lambda g: sp.Derivative(g, (x, 2))  # noqa: E731
    across = wall(flat, lambda g: at(sp.Derivative(g, x), x, 0), lambda g: at(sp.Derivative(g, x), x, 1) + 2*g.subs(x, 1))
    up = wall(flat, lambda g: at(sp.Derivative(g, x), x, 0), lambda g: g.subs(x, 0.5))
    xs, ys = np.array([0.0, 0.3, 0.7, 1.0]), np.array([0.0, 0.2, 0.4])
    for time in (0.02, 0.1, 0.4):
        X, Y = across.evaluate((0, 0), time, xs)[:, None], up.evaluate((0, 0), time, ys)
        assert bar.evaluate((0, 0, 0), time, xs[:, None], ys) == pytest.approx(X*Y, abs=3e-4)
        assert bar.evaluate((0, 1, 0), time, xs[:, None], ys) == pytest.approx(
            across.evaluate((0, 1), time, xs)[:, None]*Y, abs=2e-3)
        rate = across.evaluate((1, 0), time, xs)[:, None]*Y + X*up.evaluate((1, 0), time, ys)
        assert bar.evaluate((1, 0, 0), time, xs[:, None], ys) == pytest.approx(rate, abs=2e-3*float(np.max(np.abs(rate))))
    # at the start it's what it starts at, and half as many intervals change it little after that
    assert bar.evaluate((0, 0, 0), 0.0, xs[:, None], ys) == pytest.approx(1.0)
    apart, first, last = bar.checked()
    assert apart < 5e-3 and first < last


def test_a_short_cylinder_is_a_long_one_times_a_wall():
    round_ = lambda g: sp.Derivative(x*sp.Derivative(g, x), x)/x  # noqa: E731
    stub = solved(f_t - sp.Derivative(x*f_x, x)/x - f_yy, f.subs(t, 0) - 1, at(f_x, x, 0),
                  at(f_x, x, 1) + 3*f.subs(x, 1), at(f_y, y, 0), at(f_y, y, 0.8) + 3*f.subs(y, 0.8))
    long = wall(round_, lambda g: at(sp.Derivative(g, x), x, 0), lambda g: at(sp.Derivative(g, x), x, 1) + 3*g.subs(x, 1))
    flat = wall(lambda g: sp.Derivative(g, (x, 2)), lambda g: at(sp.Derivative(g, x), x, 0),
                lambda g: at(sp.Derivative(g, x), x, 0.8) + 3*g.subs(x, 0.8))
    radii, heights = np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.4, 0.8])
    for time in (0.05, 0.3):
        expected = long.evaluate((0, 0), time, radii)[:, None]*flat.evaluate((0, 0), time, heights)
        assert stub.evaluate((0, 0, 0), time, radii[:, None], heights) == pytest.approx(expected, abs=5e-4)


def test_sides_that_change_with_time_and_along_them():
    # made up: T = (1 + t)(x² + y), with the source that makes it a solution
    made = (1 + t)*(x**2 + y)
    source = sp.diff(made, t) - 0.7*(sp.diff(made, x, 2) + sp.diff(made, y, 2))
    plate = solved(f_t - 0.7*(f_xx + f_yy) - source, f.subs(t, 0) - made.subs(t, 0), f.subs(x, 0) - made.subs(x, 0),
                   at(f_x, x, 1) - sp.diff(made, x).subs(x, 1), f.subs(y, 0) - made.subs(y, 0),
                   f.subs(y, 2) - made.subs(y, 2))
    xs, ys = np.linspace(0, 1, 5), np.linspace(0, 2, 5)
    for time in (0.1, 1.0, 3.0):
        expected = (1 + time)*(xs[:, None]**2 + ys)
        assert plate.evaluate((0, 0, 0), time, xs[:, None], ys) == pytest.approx(expected, abs=1e-4)
        assert plate.evaluate((1, 0, 0), time, xs[:, None], ys) == pytest.approx(xs[:, None]**2 + ys + 0*expected, abs=1e-3)
        assert plate.evaluate((0, 0, 1), time, xs[:, None], ys) == pytest.approx(1 + time + 0*expected, abs=1e-3)


def test_a_side_that_radiates():
    # not linear: it cools, faster where it's hotter, and half as many intervals agree
    plate = solved(f_t - f_xx - f_yy, f.subs(t, 0) - 2, at(f_x, x, 0), at(f_x, x, 1) + 0.3*f.subs(x, 1)**4,
                   at(f_y, y, 0), at(f_y, y, 1))
    values = plate.evaluate((0, 0, 0), np.array([0.05, 0.2, 1.0])[:, None], np.array([0.0, 1.0]), 0.5)
    assert np.all(np.diff(values, axis=0) < 0) and np.all(values[:, 1] < values[:, 0]) and np.all(values > 0)
    assert plate.checked()[0] < 2e-3


def test_points_outside():
    bar = solved(f_t - f_xx - f_yy, f.subs(t, 0) - 1, f.subs(x, 0), f.subs(x, 1), f.subs(y, 0), f.subs(y, 1),
                 compared=False)
    with pytest.raises(ValueError, match="T is solved for x from 0 to 1 m, not at x = 1.5 m"):
        bar.evaluate((0, 0, 0), 0.1, 1.5, 0.5)
    with pytest.raises(ValueError, match="T is solved from t = 0 s on, not at t = -1 s"):
        bar.evaluate((0, 0, 0), -1.0, 0.5, 0.5)
    assert bar.not_kept((2, 0, 0)) and bar.not_kept((0, 3, 0)) and bar.not_kept((1, 1, 0))
    assert bar.not_kept((1, 0, 0)) is None and bar.not_kept((0, 2, 2)) is None


VALUES = f.subs(t, 0) - 1, f.subs(x, 0), f.subs(x, 1), f.subs(y, 0), f.subs(y, 1)


@pytest.mark.parametrize("equation, conditions, why", [
    (sp.Derivative(f, (t, 2)) - f_xx - f_yy, VALUES, "is of order 2 in .* it's solved for first order in one"),
    (f_t - f_xx, VALUES, "is of order 1 in .*, 2 in .* and 0 in"),
    (f_t - f_xx - sp.Derivative(f, x, y), VALUES, "has a derivative in two of"),
    (f_t - f_xx - f_yy, VALUES[:4], "these are 1, 2 and 1"),
    (f_t - f_xx - f_yy, (*VALUES[:4], T(t, 0.5, 1)), "gives .* at one point, or along one line, only"),
    (f_t - f_xx - f_yy, (*VALUES[:4], f.subs(y, 0) - 2), "are both at the same end of"),
    (f_t - f_xx - f_yy, (at(f_t, t, 0), *VALUES[1:]), "gives a derivative at the start of"),
    (f_t - f_xx - f_yy, (*VALUES[:4], at(f_x, y, 1)), "has a derivative other than the slope in"),
])
def test_why_not(equation, conditions, why):
    with pytest.raises(pde.NotSolved, match=why):
        _parts(equation, *conditions)


def test_an_equation_that_gathers_is_not_solved():
    with pytest.raises(pde.NotSolved, match="would grow without limit instead of spreading out"):
        solved(f_t + f_xx + f_yy, *VALUES)


# ---------------------------------------------------------------- in a cell

#: (the conductivity has no uncertainty of its own, whatever digits it's typed with)
GIVEN = dict(k=Quantity(1.4, "W/m/K").exact(), rho=Quantity(2300, "kg/m^3"), c_p=Quantity(880, "J/kg/K"),
             h=Quantity(25, "W/m^2/K"), L=Quantity(10, "cm"), W=Quantity(5, "cm"), T_i=Quantity(200, "degC"),
             T_inf=Quantity(20, "degC"), t_0=Quantity(0, "s"), t_1=Quantity(1, "hr"), x_0=Quantity(0, "m"),
             y_0=Quantity(0, "m"))
BAR = """\
rho*c_p*kj.d(T(t, x, y))/kj.d(t) == k*(kj.d(T, 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2)
T(t=t_0, x=x, y=y) == T_i
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0
kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L, y=y) - T_inf)
kj.at(kj.d(T)/kj.d(y), y=y_0) == 0
kj.at(-k*kj.d(T)/kj.d(y), y=W) == h*(T(t, x=x, y=W) - T_inf)
"""
WALL = """\
rho*c_p*kj.d(T(t, x))/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2
T(t=t_0, x=x) == T_i
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0
kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L) - T_inf)
T_c = T(t=t_1, x=x_0)
T_s = T(t=t_1, x=L)
"""


def _namespace(**values):
    return {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np} | GIVEN | values


def _solve(source, namespace, solve=True, **kwargs):
    return Calculations(namespace=namespace, input_string=source, solve=solve, **kwargs).cell_output


def _part_left(value):
    """How much of the 180 K above the air is left"""
    return (value.to("K").magnitude - 293.15)/180


@pytest.fixture(scope="module")
def walls():
    """What's left at the middle plane and at the face of a wall as thick
    as the bar is wide, and of one as thick as it's high, after an hour"""
    found = []
    for thickness in (GIVEN["L"], GIVEN["W"]):
        params.reset(user_file=False)
        unknowns.reset()
        params["uncertainty.typed"] = "exact"
        namespace = _namespace(L=thickness)
        _solve(WALL, namespace)
        found.append((_part_left(namespace["T_c"]), _part_left(namespace["T_s"])))
    unknowns.reset()
    return found


def test_a_bar_in_a_cell(walls):
    params["uncertainty.typed"] = "exact"
    namespace = _namespace()
    output = _solve(BAR + """T_c = T(t=t_1, x=x_0, y=y_0)
T_corner = T(t=t_1, x=L, y=W)
q_x = -k*kj.d(T)/kj.d(x)
q_side = q_x(t=t_1, x=L, y=y_0)
profile = T(t=t_1, x=Quantity(np.linspace(0, 10, 5), 'cm'), y=y_0)
history = T(t=Quantity(np.array([0, 10, 30, 60]), 'min'), x=x_0, y=y_0)
Qdot_side = kj.Integral(q_x(t=t_1, x=L), (y, y_0, W))
t_x = Unknown('min')
T(t=t_x, x=x_0, y=y_0) == Quantity(150, 'degC')
""", namespace, "numeric")
    assert "**Solved** lines 2, 3, 4, 5, 6 and 7 for $T$, numerically (with 60 intervals of $x$ and of $y$, closest " \
           "together at the sides; half as many change $T$ by at most" in output
    assert "\\text{solved numerically, from } t = 0\\ \\mathrm{s} \\text{, for } x \\text{ from }" in output
    (across, at_face), (up, on_top) = walls
    assert _part_left(namespace["T_c"]) == pytest.approx(across*up, abs=2e-4)
    assert _part_left(namespace["T_corner"]) == pytest.approx(at_face*on_top, abs=2e-4)
    # the flux at the side is what convection takes away there
    profile = namespace["profile"].to("K").magnitude
    assert namespace["q_side"].to("W/m^2").magnitude == pytest.approx(25*(profile[-1] - 293.15), rel=1e-4)
    assert profile[0] == pytest.approx(namespace["T_c"].to("K").magnitude) and np.all(np.diff(profile) < 0)
    history = namespace["history"].to("degC").magnitude
    assert history[0] == pytest.approx(200) and history[-1] == pytest.approx(namespace["T_c"].to("degC").magnitude)
    assert 0 < namespace["Qdot_side"].to("W/m").magnitude < 1160.2*0.05
    # the time is found from the solution, as for a wall
    assert 30 < namespace["t_x"].to("min").magnitude < 60
    reached = namespace["T"](t=namespace["t_x"], x=namespace["x_0"], y=namespace["y_0"])
    assert reached.to("degC").magnitude == pytest.approx(150, abs=1e-3)


def test_an_unknown_coefficient_of_a_field(walls):
    params["uncertainty.typed"] = "exact"
    (across, _), (up, _) = walls
    namespace = _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(293.15 + 180*across*up, "K"))
    output = _solve(BAR + "T(t=t_1, x=x_0, y=y_0) == T_1\n", namespace, "numeric")
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25, abs=0.05)
    assert "for an error of 1 K in line 8" in output


def test_the_uncertainty_of_a_field():
    def middle(coefficient):
        params.reset(user_file=False)
        unknowns.reset()
        params["uncertainty.typed"] = "exact"
        namespace = _namespace(h=coefficient)
        _solve(BAR + "T_c = T(t=t_1, x=x_0, y=y_0)\n", namespace, "numeric")
        return namespace["T_c"].to("K")

    followed = middle(Quantity(25, "W/m^2/K").plus_minus(2))
    higher, lower = (middle(Quantity(25 + sign*0.5, "W/m^2/K")) for sign in (1, -1))
    assert spread_of(followed).size() == pytest.approx(abs(higher.magnitude - lower.magnitude)*2, rel=0.03)


def test_conditions_still_to_come_and_a_way_to_solve():
    namespace = _namespace()
    output = _solve(BAR.rsplit("\n", 2)[0] + "\nT_c = T(t=t_1, x=x_0, y=y_0)\n", namespace)
    assert "its partial differential equation needs 5 conditions and has 4: $T$ at the start of $t$, for every $x$ " \
           "and $y$, and one at each end of $x$ and of $y$, for every $t$" in output
    params.reset(user_file=False)
    unknowns.reset()
    # with a side that radiates there's no exact solution: numerically, unless only an exact one will do
    radiating = BAR.replace("h*(T(t, x=x, y=W) - T_inf)", "sigma*(T(t, x=x, y=W)**4 - T_inf**4)")
    namespace = _namespace(sigma=Quantity(5.67e-8, "W/m^2/K^4"), T_inf=Quantity(293.15, "K"))
    assert "no exact solution: line 7 isn't linear in $T$" in _solve(radiating, namespace, "symbolic")
    unknowns.reset()
    assert "for $T$, numerically (with 60 intervals of $x$ and of $y$" in _solve(radiating, namespace)
