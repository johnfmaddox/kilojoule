"""Tests for the exact solution of a field that changes with time, the
product of a solution in each of its two directions: checked against the two
solutions it's the product of and against the numeric solution; why an
equation or its conditions have none; and, in ``%%kilojoule`` cells, the
results worked out from it and the steps that lead to it, in the notebook's
names.

The numeric solution of such a field is tested in test_field_time.py."""

import re

import numpy as np
import pytest
import sympy as sp

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._showcalc import exact, exact_field_time, exact_field_time_steps, field_time, pde, unknowns
from kilojoule._uncertainty._core import spread_of
from kilojoule.units import Quantity
from test_exact import _solve, _steps

pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

t, x, y = sp.symbols("t x y")
T = sp.Function("T")
f = T(t, x, y)
f_t, f_x, f_y = sp.Derivative(f, t), sp.Derivative(f, x), sp.Derivative(f, y)
f_xx, f_yy = sp.Derivative(f, (x, 2)), sp.Derivative(f, (y, 2))
ROUND = sp.Derivative(x*f_x, x)/x  # what a cylinder's radius has for a second derivative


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


def exactly(equation, *conditions):
    """The exact solution of `equation` and its conditions, residuals in
    numbers with no units"""
    return exact_field_time.solution(_parts(equation, *conditions), "T", ("t", "x", "y"), (" s", " m", " m"))


def numerically(equation, *conditions):
    return field_time.Solution(field_time.read(_parts(equation, *conditions)), "T", ("t", "x", "y"),
                               (" s", " m", " m"), compared=False)


def one_way(spread, begin, *ends, start=0):
    """The exact solution in one direction, ``g(t, x)``, that starts at
    `begin`: `spread` is what its equation has for the second derivative"""
    g = sp.Function("T")(t, x)
    call, equation, forms = pde.reduced([(sp.Derivative(g, t) - spread(g), "line 1")], [g])
    parts = pde.taken_apart(call, equation, forms, "line 1", [
        (g.subs(t, start) - begin, "line 2"), *((end(g), f"line {i}") for i, end in enumerate(ends, 3))])
    return exact.solution(parts, "T", ("t", "x"), (" s", " m"))


def flat(g):
    return sp.Derivative(g, (x, 2))


def round_(g):
    return sp.Derivative(x*sp.Derivative(g, x), x)/x


def insulated(place):
    return lambda g: at(sp.Derivative(g, x), x, place)


def cooled(place, h, to=0):
    return lambda g: at(sp.Derivative(g, x), x, place) + h*(g.subs(x, place) - to)


def held(place, value=0):
    return lambda g: g.subs(x, place) - value


XS, YS = np.array([0.0, 0.3, 0.7, 1.0]), np.array([0.0, 0.2, 0.4, 0.5])
TIMES = (0.02, 0.1, 0.4)


def _same_as_the_two(whole, across, up, xs, ys, around=0.0, scale=1.0, times=TIMES):
    """Whether `whole` is `around` and `scale` times the product of the
    solutions `across` and `up`, with its slopes and how fast it changes"""
    for time in times:
        X, Y = across.evaluate((0, 0), time, xs)[:, None], up.evaluate((0, 0), time, ys)
        X_x, Y_y = across.evaluate((0, 1), time, xs)[:, None], up.evaluate((0, 1), time, ys)
        X_t, Y_t = across.evaluate((1, 0), time, xs)[:, None], up.evaluate((1, 0), time, ys)
        both = xs[:, None], ys
        assert whole.evaluate((0, 0, 0), time, *both) == pytest.approx(around + scale*X*Y, rel=1e-12, abs=1e-12)
        assert whole.evaluate((0, 1, 0), time, *both) == pytest.approx(scale*X_x*Y, rel=1e-10, abs=1e-10)
        assert whole.evaluate((0, 0, 1), time, *both) == pytest.approx(scale*X*Y_y, rel=1e-10, abs=1e-10)
        assert whole.evaluate((0, 1, 1), time, *both) == pytest.approx(scale*X_x*Y_y, rel=1e-10, abs=1e-10)
        assert whole.evaluate((1, 0, 0), time, *both) == pytest.approx(scale*(X_t*Y + X*Y_t), rel=1e-10, abs=1e-10)
        assert whole.evaluate((0, 2, 0), time, *both) == pytest.approx(
            scale*across.evaluate((0, 2), time, xs)[:, None]*Y, rel=1e-9, abs=1e-9)


# ---------------------------------------------------------------- the product


def test_a_bar_is_the_product_of_two_walls():
    # insulated at x = 0 and y = 0, convection to 3 at x = 1, and 3 at y = 0.5; it starts at 5
    bar = exactly(f_t - f_xx - f_yy, f.subs(t, 0) - 5, at(f_x, x, 0), at(f_x, x, 1) + 2*(f.subs(x, 1) - 3),
                  at(f_y, y, 0), f.subs(y, 0.5) - 3)
    assert isinstance(bar, exact_field_time.Product) and bar.problem.surroundings == 3 and bar.problem.scale == 2
    across, up = one_way(flat, 1, insulated(0), cooled(1, 2)), one_way(flat, 1, insulated(0), held(0.5))
    _same_as_the_two(bar, across, up, XS, YS, around=3.0, scale=2.0)
    assert bar.evaluate((0, 0, 0), 0.0, XS[:, None], YS[:-1]) == pytest.approx(5.0)
    assert bar.span() == pytest.approx(0.25) and bar.divided == (1, 2)


def test_the_time_can_be_any_of_the_three_variables():
    g = T(x, t, y)
    call, equation, forms = pde.reduced([(sp.Derivative(g, t) - sp.Derivative(g, (x, 2)) - sp.Derivative(g, (y, 2)),
                                          "line 1")], [g])
    parts = field_time.taken_apart(call, equation, forms, "line 1", [
        (c, f"line {i}") for i, c in enumerate((g.subs(t, 0) - 1, g.subs(x, 0), g.subs(x, 1), g.subs(y, 0),
                                                g.subs(y, 2)), 2)])
    bar = exact_field_time.solution(parts, "T", ("x", "t", "y"), (" m", " s", " m"))
    across, up = one_way(flat, 1, held(0), held(1)), one_way(flat, 1, held(0), held(2))
    assert bar.evaluate((0, 0, 0), 0.5, 0.05, 1.2) == pytest.approx(
        float(across.evaluate((0, 0), 0.05, 0.5)*up.evaluate((0, 0), 0.05, 1.2)), rel=1e-12)
    assert bar.evaluate((1, 0, 1), 0.5, 0.05, 1.2) == pytest.approx(
        float(across.evaluate((0, 1), 0.05, 0.5)*up.evaluate((0, 1), 0.05, 1.2)), rel=1e-10)


def test_a_short_cylinder_is_a_long_one_times_a_wall():
    stub = exactly(f_t - ROUND - 0.5*f_yy, f.subs(t, 0) - 1, at(f_x, x, 0), at(f_x, x, 1) + 3*f.subs(x, 1),
                   at(f_y, y, -0.5) - f.subs(y, -0.5), at(f_y, y, 0.5) + f.subs(y, 0.5))
    around = one_way(round_, 1, insulated(0), cooled(1, 3))
    along = one_way(lambda g: 0.5*flat(g), 1, cooled(-0.5, -1), cooled(0.5, 1))
    _same_as_the_two(stub, around, along, XS, np.array([-0.5, -0.1, 0.3, 0.5]))


def test_a_short_sleeve_is_a_long_one_times_a_wall():
    # a cylinder with a hole in it, from x = 1 to 2
    sleeve = exactly(f_t - ROUND - f_yy, f.subs(t, 0) - 4, f.subs(x, 1) - 1, at(f_x, x, 2) + 2*(f.subs(x, 2) - 1),
                     at(f_y, y, 0), f.subs(y, 0.5) - 1)
    assert isinstance(sleeve.parts[0], exact.Hollow)
    around, along = one_way(round_, 1, held(1), cooled(2, 2)), one_way(flat, 1, insulated(0), held(0.5))
    _same_as_the_two(sleeve, around, along, np.array([1.0, 1.2, 1.7, 2.0]), YS, around=1.0, scale=3.0)


def test_a_start_that_changes_with_the_place():
    # a function of x times a function of y above the sides' temperature, from t = 2 on
    begin = 1 + 3*(1 - x**2)*sp.cos(sp.pi*y)
    conditions = (f.subs(t, 2) - begin, at(f_x, x, 0), f.subs(x, 1) - 1, at(f_y, y, 0), at(f_y, y, 0.5)
                  + 2*(f.subs(y, 0.5) - 1))
    bar = exactly(f_t - f_xx - f_yy, *conditions)
    # each direction's function is 1 at its lower end, and the 3 is what the product is multiplied by
    assert bar.problem.scale == pytest.approx(3) and bar.problem.surroundings == 1 and bar.problem.start == 2
    assert [direction.initial.subs(direction.x, 0) for direction in bar.problem.directions] == [1, 1]
    across = one_way(flat, 1 - x**2, insulated(0), held(1), start=2)
    up = one_way(flat, sp.cos(sp.pi*x), insulated(0), cooled(0.5, 2), start=2)
    _same_as_the_two(bar, across, up, XS, YS, around=1.0, scale=3.0, times=(2.02, 2.1, 2.4))
    # and the numeric solution agrees
    grid = numerically(f_t - f_xx - f_yy, *conditions)
    for time in (2.05, 2.3):
        assert grid.evaluate((0, 0, 0), time, XS[:, None], YS) == pytest.approx(
            bar.evaluate((0, 0, 0), time, XS[:, None], YS), abs=2e-3)


def test_with_every_side_insulated_it_evens_out():
    # whatever is the same everywhere at the start is taken off first: what's left is a product
    begin = 7 + 4*x*(1 + sp.cos(sp.pi*y))
    conditions = f.subs(t, 0) - begin, at(f_x, x, 0), at(f_x, x, 1), at(f_y, y, 0), at(f_y, y, 1)
    bar = exactly(f_t - f_xx - 2*f_yy, *conditions)
    assert bar.problem.surroundings == 7
    assert bar.evaluate((0, 0, 0), 0.0, XS[:, None], YS) == pytest.approx(
        7 + 4*XS[:, None]*(1 + np.cos(np.pi*YS)))
    assert bar.evaluate((0, 0, 0), 50.0, XS[:, None], YS) == pytest.approx(9.0)  # its average
    grid = numerically(f_t - f_xx - 2*f_yy, *conditions)
    assert grid.evaluate((0, 0, 0), 0.1, XS[:, None], YS) == pytest.approx(
        bar.evaluate((0, 0, 0), 0.1, XS[:, None], YS), abs=2e-3)
    # what's shown has what's left in the end first
    terms, whole = bar.terms_shown()
    assert float(terms[0]) == pytest.approx(9.0) and not whole


def test_the_terms_that_are_shown_and_when_the_first_is_enough():
    bar = exactly(f_t - f_xx - f_yy, f.subs(t, 0) - 5, at(f_x, x, 0), at(f_x, x, 1) + 2*(f.subs(x, 1) - 3),
                  at(f_y, y, 0), f.subs(y, 0.5) - 3)
    terms, whole = bar.terms_shown()
    assert float(terms[0]) == 3 and len(terms) == 3 and not whole
    # the slowest to die out is first: the first term of each direction
    (lam,), _ = bar.parts[0].terms(1)
    (mu,), _ = bar.parts[1].terms(1)
    assert mu == pytest.approx(np.pi) and terms[1].has(sp.exp(-(lam**2 + mu**2)*t))
    rates = [float(-term.atoms(sp.exp).pop().args[0].coeff(t)) for term in terms[1:]]
    assert rates == sorted(rates)
    # from then on the first term alone is within 1% of what it started with
    after = bar.alone_from()
    first = sp.lambdify((t, x, y), terms[1])
    for late in (after, 2*after):
        apart = bar.evaluate((0, 0, 0), late, XS[:, None], YS) - 3 - first(late, XS[:, None], YS)
        assert np.max(np.abs(apart)) <= 0.01*2
    early = bar.evaluate((0, 0, 0), after/3, XS[:, None], YS) - 3 - first(after/3, XS[:, None], YS)
    assert np.max(np.abs(early)) > 0.01*2


def test_points_outside():
    bar = exactly(f_t - f_xx - f_yy, f.subs(t, 0) - 1, f.subs(x, 0), f.subs(x, 1), f.subs(y, 0), f.subs(y, 1))
    with pytest.raises(ValueError, match="T is solved for x from 0 to 1 m, not at x = 1.5 m"):
        bar.evaluate((0, 0, 0), 0.1, 1.5, 0.5)
    with pytest.raises(ValueError, match="T is solved from t = 0 s on, not at t = -1 s"):
        bar.evaluate((0, 0, 0), -1.0, 0.5, 0.5)
    assert bar.not_kept((2, 0, 0)) and bar.not_kept((0, 3, 0))
    assert bar.not_kept((1, 1, 0)) is None and bar.not_kept((0, 2, 2)) is None


VALUES = f.subs(t, 0) - 1, f.subs(x, 0), f.subs(x, 1), f.subs(y, 0), f.subs(y, 1)


@pytest.mark.parametrize("equation, conditions, why", [
    (f_t - f_xx - f_yy - 1, VALUES, "has a source, and with one .* isn't the product"),
    (f_t - f_xx - f_yy + f, VALUES, "has a term with .* itself in it"),
    (f_t - (1 + f**2)*f_xx - f_yy, VALUES, "isn't linear in"),
    (f_t - (1 + x)*f_xx - f_yy, VALUES, "has a coefficient that changes with"),
    (f_t - f_xx - 3*f_x/x - f_yy, (VALUES[0], at(f_x, x, 0), *VALUES[2:]), "isn't that of a cylinder's radius"),
    (f_t - ROUND - sp.Derivative(y*f_y, y)/y, (VALUES[0], at(f_x, x, 0), VALUES[2], at(f_y, y, 0), VALUES[4]),
     "the terms of a cylinder's radius in both directions"),
    (f_t - f_xx - f_yy, (*VALUES[:4], f.subs(y, 1) - 2), "line 3 and line 6 are at, or lose heat to, different"),
    (f_t - f_xx - f_yy, (*VALUES[:4], at(f_y, y, 1) + 2*(f.subs(y, 1) - 0.5)), "different temperatures"),
    (f_t - f_xx - f_yy, (*VALUES[:4], at(f_y, y, 1) - 2), "line 6 gives a slope that isn't 0"),
    (f_t - f_xx - f_yy, (*VALUES[:4], f.subs(y, 1) - x), "line 6 changes along its side, or with"),
    (f_t - f_xx - f_yy, (*VALUES[:4], f.subs(y, 1) - sp.exp(-t)), "line 6 changes along its side, or with"),
    (f_t - f_xx - f_yy, (*VALUES[:4], at(f_y, y, 1) + f.subs(y, 1)**4), "line 6 isn't linear in"),
    (f_t - f_xx - f_yy, (f.subs(t, 0) - x - y, *VALUES[1:]), "starts at values that aren't a function of .* times"),
    (f_t - f_xx - f_yy, (*VALUES[:4], f.subs(y, sp.oo)), "goes to infinity"),
    (f_t - ROUND - f_yy, (VALUES[0], f.subs(x, 0), *VALUES[2:]), "line 3 isn't that the slope is 0 at the center"),
    (f_t - ROUND - f_yy, (VALUES[0], f.subs(x, -1), *VALUES[2:]), "is for a cylinder, and .* starts below 0, at -1"),
    (f_t - f_xx - f_yy, (*VALUES[:4], at(f_y, y, 1) - f.subs(y, 1)), "with the signs of line 6, .* would grow"),
])
def test_why_not(equation, conditions, why):
    with pytest.raises(exact.NotExact, match=why):
        exactly(equation, *conditions)


# ---------------------------------------------------------------- in a cell

#: (the conductivity has no uncertainty of its own, whatever digits it's typed with)
GIVEN = dict(k=Quantity(1.4, "W/m/K").exact(), rho=Quantity(2300, "kg/m^3"), c_p=Quantity(880, "J/kg/K"),
             h=Quantity(25, "W/m^2/K"), L=Quantity(10, "cm"), W=Quantity(5, "cm"), T_i=Quantity(200, "degC"),
             T_inf=Quantity(20, "degC"), t_0=Quantity(0, "s"), t_1=Quantity(1, "hr"), x_0=Quantity(0, "m"),
             y_0=Quantity(0, "m"), r_0=Quantity(0, "m"), z_0=Quantity(0, "m"), R=Quantity(4, "cm"),
             H=Quantity(3, "cm"))
HEAT = "rho*c_p*kj.d(T(t, x, y))/kj.d(t) == k*(kj.d(T, 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2)\n"
START = "T(t=t_0, x=x, y=y) == T_i\n"
LEFT, BELOW = "kj.at(kj.d(T)/kj.d(x), x=x_0) == 0\n", "kj.at(kj.d(T)/kj.d(y), y=y_0) == 0\n"
RIGHT = "kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L, y=y) - T_inf)\n"
ABOVE = "kj.at(-k*kj.d(T)/kj.d(y), y=W) == h*(T(t, x=x, y=W) - T_inf)\n"
BAR = HEAT + START + LEFT + RIGHT + BELOW + ABOVE
WALL = """\
rho*c_p*kj.d(T(t, x))/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2  #[show=Nr]
T(t=t_0, x=x) == T_i
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0
kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L) - T_inf)
T_c = T(t=t_1, x=x_0)
T_s = T(t=t_1, x=L)
"""
QUIET = HEAT[:-1] + "  #[show=Nr]\n" + BAR[len(HEAT):]  # the bar, without its steps


def _namespace(**values):
    return {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np} | GIVEN | values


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
    output = _solve(QUIET + """T_c = T(t=t_1, x=x_0, y=y_0)
T_corner = T(t=t_1, x=L, y=W)
q_x = -k*kj.d(T)/kj.d(x)
q_side = q_x(t=t_1, x=L, y=y_0)
profile = T(t=t_1, x=Quantity(np.linspace(0, 10, 5), 'cm'), y=y_0)
Qdot_side = kj.Integral(q_x(t=t_1, x=L), (y, y_0, W))
t_x = Unknown('min')
T(t=t_x, x=x_0, y=y_0) == Quantity(150, 'degC')
""", namespace)
    assert "**Solved** lines 2, 3, 4, 5, 6 and 7 for $T$, symbolically (the product of two series, whose first term " \
           "alone is good to 1% from $t$ = $3.22\\times 10^{3}$ s on):" in output
    # its first terms, the slowest to die out first
    assert (r"T\left( t, x, y \right) &= 293.15 + 233.54 e^{- 0.00026344 t} \cos{\left(10.424 x \right)} "
            r"\cos{\left(16.498 y \right)} - 44.378 e^{- 0.0010856 t} \cos{\left(36.019 x \right)} "
            r"\cos{\left(16.498 y \right)} + \cdots") in output
    (across, at_face), (up, on_top) = walls
    assert _part_left(namespace["T_c"]) == pytest.approx(across*up, rel=1e-9)
    assert _part_left(namespace["T_corner"]) == pytest.approx(at_face*on_top, rel=1e-9)
    # the flux at the side is what convection takes away there
    profile = namespace["profile"].to("K").magnitude
    assert namespace["q_side"].to("W/m^2").magnitude == pytest.approx(25*(profile[-1] - 293.15), rel=1e-9)
    assert profile[0] == pytest.approx(namespace["T_c"].to("K").magnitude) and np.all(np.diff(profile) < 0)
    assert 0 < namespace["Qdot_side"].to("W/m").magnitude < namespace["q_side"].to("W/m^2").magnitude*0.05
    # the time is found from the solution, as for a wall
    reached = namespace["T"](t=namespace["t_x"], x=namespace["x_0"], y=namespace["y_0"])
    assert 30 < namespace["t_x"].to("min").magnitude < 60 and reached.to("degC").magnitude == pytest.approx(150)


def test_an_unknown_and_an_uncertainty(walls):
    params["uncertainty.typed"] = "exact"
    (across, _), (up, _) = walls
    namespace = _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(293.15 + 180*across*up, "K"))
    output = _solve(QUIET + "T(t=t_1, x=x_0, y=y_0) == T_1\n", namespace)
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25, abs=1e-6)
    assert "for $T$, $h$, symbolically (the product of two series" in output
    assert "$h$, found numerically, changes by 0.53 W/K/m² for an error of 1 K in line 8" in output

    def middle(coefficient):
        params.reset(user_file=False)
        unknowns.reset()
        params["uncertainty.typed"] = "exact"
        namespace = _namespace(h=coefficient)
        _solve(QUIET + "T_c = T(t=t_1, x=x_0, y=y_0)\n", namespace)
        return namespace["T_c"].to("K")

    followed = middle(Quantity(25, "W/m^2/K").plus_minus(2))
    higher, lower = (middle(Quantity(25 + sign*0.5, "W/m^2/K")) for sign in (1, -1))
    assert spread_of(followed).size() == pytest.approx(abs(higher.magnitude - lower.magnitude)*2, rel=0.01)


def test_one_that_is_not_a_product():
    # the top loses heat to another temperature: numerically, unless only an exact solution will do
    source = BAR.replace("T(t, x=x, y=W) - T_inf", "T(t, x=x, y=W) - T_2") + "T_c = T(t=t_1, x=x_0, y=y_0)\n"
    output = _solve(source, _namespace(T_2=Quantity(40, "degC")), "symbolic")
    assert "**Not solved:** lines 2, 3, 4, 5, 6 and 7 for $T$: no exact solution: line 5 and line 7 are at, or lose " \
           "heat to, different temperatures: then $T$ isn't the product of a solution in each direction." in output
    unknowns.reset()
    namespace = _namespace(T_2=Quantity(40, "degC"))
    output = _solve(source, namespace)
    assert "for $T$, numerically (with 60 intervals of $x$ and of $y$" in output
    assert 382.72 < namespace["T_c"].to("K").magnitude < 400
    # and with no end to a direction, neither way
    unknowns.reset()
    output = _solve(BAR.replace(RIGHT, "T(t, x=np.inf, y=y) == T_i\n"), _namespace())
    assert "no exact solution: $x$ goes to infinity, which the product of a solution in each direction isn't worked " \
           "out for. To solve it numerically, replace infinity in its condition with a distance the change doesn't " \
           "reach" in output


# ---------------------------------------------------------------- steps


def test_the_steps_of_a_bar():
    rows = _steps(_solve(BAR, _namespace()))
    spread = r"\frac{ \partial^{ 2 } %s }{ {\partial %s}^{2} }"
    rate = r"\frac{ \partial %s }{ \partial t }"
    # measured from the air's temperature, it's the product of a function of each direction
    assert rows[:10] == [
        r"\alpha = \frac{k}{\rho \cdot c_{p}} (diffusivity)",
        "T( t_{0}, x, y ) = T_{i} (initial condition: known temperature, line 3)",
        r"\theta( t, x, y ) = T - T_{\infty} (measured from T_{\infty}: each side's condition then has 0 on its "
        "right)",
        rf"{rate % r'\theta'} = \alpha \cdot ( {spread % (r'\theta', 'x')} + {spread % (r'\theta', 'y')} ) "
        "(substituting)",
        r"\theta( 0, x, y ) = T_{i} - T_{\infty} (at the start)",
        r"\theta( t, x, y ) = ( T_{i} - T_{\infty} ) \cdot P( t, x ) \cdot Q( t, y ) (the product of a solution in "
        "each direction)",
        rf"Q \cdot ( {rate % 'P'} - \alpha \cdot {spread % ('P', 'x')} ) + P \cdot ( {rate % 'Q'} - \alpha \cdot "
        rf"{spread % ('Q', 'y')} ) = 0 (substituting)",
        rf"{rate % 'P'} = \alpha \cdot {spread % ('P', 'x')} (it holds if P( t, x ) meets the equation in x alone)",
        rf"{rate % 'Q'} = \alpha \cdot {spread % ('Q', 'y')} (and Q( t, y ) the one in y)",
        r"P( 0, x ) \cdot Q( 0, y ) = 1 (from the start)",
    ]
    # each of the two as a wall's solution is found, with each side's condition as it's written and for the factor
    size = r"\frac{4 \cdot \sin{(%s \cdot %s )}}{2 \cdot %s \cdot %s + \sin{(2 \cdot %s \cdot %s )}}"
    for function, start, (lam, n, C), z, length, rest in (
            ("P", 10, (r"\lambda", "n", "C"), "x", "L", r"G( t ) \cdot X( x )"),
            ("Q", 27, (r"\mu", "m", "D"), "y", "W", r"H( t ) \cdot Y( y )")):
        of, lam_n = f"{function}( t, {z} )", f"{lam}_{{{n}}}"
        mine = rows[start:start + 17]
        assert mine[0] == rf"{of} = {rest} (separating the variables)"
        assert mine[3] == (rf"{rest[-6]}( {z} ) = {C}_{{1}} \cdot \cos{{({lam} \cdot {z} )}} + {C}_{{2}} \cdot "
                           rf"\sin{{({lam} \cdot {z} )}} (solution in {z})")
        assert mine[5:7] == [rf"\frac{{ \partial {function} }}{{ \partial {z} }} |_{{ {z} = 0 }} = 0 (for {of})",
                             f"{C}_{{2}} = 0 (from the solution in {z})"]
        assert mine[7].endswith(f"(boundary condition at {z} = {length}: convection, line {5 if z == 'x' else 7})")
        assert mine[8] == (rf"- k \cdot \frac{{ \partial {function} }}{{ \partial {z} }} |_{{ {z} = {length} }} = h "
                           rf"\cdot {function}( t, {length} ) (for {of})")
        assert mine[10] == (rf"{lam_n} \cdot \tan{{({lam_n} \cdot {length} )}} = \frac{{h}}{{k}} , {n} = 1, 2, "
                            rf"\ldots (its roots are {lam_n})")
        assert mine[12:14] == [f"{function}( 0, {z} ) = 1 (its part of the start)",
                               rf"\sum_{{ {n} = 1}}^{{\infty}} {C}_{{{n}}} \cdot \cos{{({lam_n} \cdot {z} )}} = 1 "
                               "(from the sum at t = 0)"]
        assert mine[16] == (rf"{of} = \sum_{{ {n} = 1}}^{{\infty}} {size % ((lam_n, length)*3)} \cdot e^{{- \alpha "
                            rf"\cdot {lam_n}^{{2}} \cdot t}} \cdot \cos{{({lam_n} \cdot {z} )}} (putting the "
                            "coefficient in)")
    assert rows[44] == (r"T( t, x, y ) = T_{\infty} + ( T_{i} - T_{\infty} ) \cdot P( t, x ) \cdot Q( t, y ) (the two "
                        "together)")
    assert rows[45].startswith(r"= 293.15 + 233.54 e^{- 0.00026344 t} \cos{(10.424 x )} \cos{(16.498 y )} - 44.378 ")
    assert len(rows) == 46


CYLINDER = """\
rho*c_p*kj.d(T(t, r, z))/kj.d(t) == k*(kj.d(r*kj.d(T)/kj.d(r))/kj.d(r)/r + kj.d(T, 2)/kj.d(z)**2)
T(t=t_0, r=r, z=z) == T_i
kj.at(kj.d(T)/kj.d(r), r=r_0) == 0
kj.at(-k*kj.d(T)/kj.d(r), r=R) == h*(T(t, r=R, z=z) - T_inf)
kj.at(kj.d(T)/kj.d(z), z=z_0) == 0
T(t, r=r, z=H) == T_inf
"""


def test_the_steps_of_a_short_cylinder():
    rows = _steps(_solve(CYLINDER, _namespace()))
    round_ = r"\frac{ \partial }{ \partial r } ( r \cdot \frac{ \partial %s }{ \partial r } )"
    assert rows[3] == (r"\frac{ \partial \theta }{ \partial t } = \alpha \cdot ( \frac{1}{r} \cdot "
                       rf"{round_ % r'\theta'} + \frac{{ \partial^{{ 2 }} \theta }}{{ {{\partial z}}^{{2}} }} ) "
                       "(substituting)")
    assert rows[7] == (rf"\frac{{ \partial P }}{{ \partial t }} = \frac{{\alpha}}{{r}} \cdot {round_ % 'P'} (it holds "
                       "if P( t, r ) meets the equation in r alone)")
    # along the radius, a long cylinder's solution; R and H are the notebook's, so the steps have other names
    for row in (r"P( t, r ) = G( t ) \cdot X( r ) (separating the variables)",
                r"X( r ) = C_{1} \cdot J_{0}(\lambda \cdot r) + C_{2} \cdot Y_{0}(\lambda \cdot r) (solution in r)",
                r"C_{2} = 0 (Y_{0}(\lambda \cdot r) is infinite at r = 0)",
                r"\frac{\lambda_{n} \cdot J_{1}(\lambda_{n} \cdot R)}{J_{0}(\lambda_{n} \cdot R)} = \frac{h}{k} , "
                r"n = 1, 2, \ldots (its roots are \lambda_{n})",
                r"Q( t, z ) = g( t ) \cdot Z( z ) (separating the variables)",
                "T( t, r, H ) = T_{\\infty} (boundary condition at z = H: known temperature, line 7)",
                "Q( t, H ) = 0 (for Q( t, z ))",
                r"\mu_{m} = \frac{\pi \cdot (2 \cdot m - 1)}{2 \cdot H} , m = 1, 2, \ldots (where it holds)",
                r"T( t, r, z ) = T_{\infty} + ( T_{i} - T_{\infty} ) \cdot P( t, r ) \cdot Q( t, z ) (the two "
                "together)"):
        assert row in rows
    assert rows[-1].startswith(r"= 293.15 + 265.07 e^{- 0.0024161 t} \cos{(52.36 z )} J_{0}(27.412 r) - 49.747 ")


WARMER = "T(t=t_0, x=x, y=y) == T_inf + DT*(1 - (x/L)**2)\n"
SLOPED = "T(t=t_0, x=x, y=y) == T_inf + DT*x/L\n"
ZERO = "T(t, x={at}, y=y) == T_0\n"


@pytest.mark.parametrize("source, some, none", [
    # no heat through either side of x, where it starts the same all along: that factor is 1
    (HEAT + START + LEFT + LEFT.replace("x_0", "L") + BELOW + ABOVE, [
        "P( t, x ) = 1 (with no heat through either side, and the same all along x at the start, nothing changes "
        "with it)",
        r"Q( t, y ) = H( t ) \cdot Y( y ) (separating the variables)",
    ], "P( t, x ) = G"),
    # a start that changes along x, and a time that starts at 10 min: the factor in x starts as it does, from 1
    (HEAT + WARMER + LEFT + "T(t, x=L, y=y) == T_inf\n" + BELOW + ABOVE, [
        r"\theta( t_{0}, x, y ) = \mathrm{DT} \cdot ( 1 - \frac{x^{2}}{L^{2}} ) (at the start)",
        r"\theta( t, x, y ) = \mathrm{DT} \cdot P( t, x ) \cdot Q( t, y ) (the product of a solution in each "
        "direction)",
        r"P( t_{0}, x ) \cdot Q( t_{0}, y ) = 1 - \frac{x^{2}}{L^{2}} (from the start)",
        "P( t, L ) = 0 (for P( t, x ))",
        r"P( t_{0}, x ) = 1 - \frac{x^{2}}{L^{2}} (its part of the start)",
        "Q( t_{0}, y ) = 1 (its part of the start)",
        r"T( t, x, y ) = T_{\infty} + \mathrm{DT} \cdot P( t, x ) \cdot Q( t, y ) (the two together)",
    ], None),
    # every side insulated: measured from what's the same everywhere at the start, and it keeps its average
    (HEAT + SLOPED + LEFT + LEFT.replace("x_0", "L") + BELOW + BELOW.replace("y_0", "W"), [
        r"\theta( t, x, y ) = T - T_{\infty} (measured from T_{\infty}: what's left at the start is a function of x "
        "times one of y)",
        r"\theta( 0, x, y ) = \mathrm{DT} \cdot \frac{x}{L} (at the start)",
        r"P( 0, x ) = \frac{x}{L} (its part of the start)",
        r"C_{0} = \frac{\int_{ 0 }^{ L } x d x}{L^{2}} (the average at the start)",
        "Q( t, y ) = 1 (with no heat through either side, and the same all along y at the start, nothing changes "
        "with it)",
        r"T( t, x, y ) = T_{\infty} + \mathrm{DT} \cdot P( t, x ) \cdot Q( t, y ) (the two together)",
    ], None),
    # sides at 0: nothing to measure from
    (HEAT + START + ZERO.format(at="x_0") + ZERO.format(at="L") + BELOW + "T(t, x=x, y=W) == T_0\n", [
        r"T( t, x, y ) = T_{i} \cdot P( t, x ) \cdot Q( t, y ) (the product of a solution in each direction)",
        "P( t, 0 ) = 0 (for P( t, x ))",
        r"T( t, x, y ) = T_{i} \cdot P( t, x ) \cdot Q( t, y ) (the two together)",
    ], r"\theta("),
    # a conductivity for each direction: a diffusivity for each
    (BAR.replace("k*(kj.d(T, 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2)",
                 "k*kj.d(T, 2)/kj.d(x)**2 + k_y*kj.d(T, 2)/kj.d(y)**2").replace("-k*kj.d(T)/kj.d(y)",
                                                                              "-k_y*kj.d(T)/kj.d(y)"), [
        r"\alpha = \frac{k}{\rho \cdot c_{p}} (diffusivity)",
        r"a = \frac{k_{y}}{\rho \cdot c_{p}} (diffusivity)",
        r"\frac{ \partial Q }{ \partial t } = a \cdot \frac{ \partial^{ 2 } Q }{ {\partial y}^{2} } (and Q( t, y ) the "
        "one in y)",
        r"- k_{y} \cdot \frac{ \partial Q }{ \partial y } |_{ y = W } = h \cdot Q( t, W ) (for Q( t, y ))",
    ], None),
])
def test_the_steps_that_differ(source, some, none):
    namespace = _namespace(DT=Quantity(180, "delta_degC"), T_0=Quantity(0, "K"), k_y=Quantity(4, "W/m/K"))
    if "DT*(1" in source:
        namespace["t_0"] = Quantity(10, "min")
    rows = _steps(_solve(source, namespace))
    for row in some:
        assert row in rows
    assert none is None or not any(row.startswith(none) for row in rows)


def test_the_steps_use_no_name_twice():
    # the height is P, the coefficient mu, and it starts at theta
    source = re.sub(r"\bT_i\b", "theta", re.sub(r"\bh\b", "mu", re.sub(r"\bW\b", "P", BAR)))
    rows = _steps(_solve(source, _namespace(P=Quantity(5, "cm"), mu=Quantity(25, "W/m^2/K"),
                                            theta=Quantity(200, "degC"))))
    assert (r"\phi( t, x, y ) = ( \theta - T_{\infty} ) \cdot U( t, x ) \cdot Q( t, y ) (the product of a solution "
            "in each direction)") in rows
    assert r"\beta_{m} \cdot \tan{(\beta_{m} \cdot P )} = \frac{\mu}{k} , m = 1, 2, \ldots (its roots are \beta_{m})" \
        in rows
    assert not any(row.startswith((r"\theta(", "P(")) for row in rows)


def test_nothing_changes_where_no_side_lets_heat_out():
    namespace = _namespace()
    output = _solve(HEAT + START + LEFT + LEFT.replace("x_0", "L") + BELOW + BELOW.replace("y_0", "W")
                    + "T_c = T(t=t_1, x=x_0, y=y_0)\n", namespace)
    assert "**Solved** lines 2, 3, 4, 5, 6 and 7 for $T$, symbolically:" in output
    assert _steps(output)[0].startswith(r"T( t, x, y ) = ( 473.15 )\ \mathrm{K}")
    assert namespace["T_c"].to("degC").magnitude == pytest.approx(200)


def test_steps_that_are_not_shown(monkeypatch):
    # they don't give what the solver found
    value = exact_field_time_steps._Direction._value
    monkeypatch.setattr(exact_field_time_steps._Direction, "_value", lambda self, *point: value(self, *point) + 0.5)
    output = _solve(BAR, _namespace())
    assert "symbolically (the product of two series" in output and "separating the variables" not in output
