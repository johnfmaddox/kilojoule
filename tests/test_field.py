"""Tests for steady fields: a function of two variables from an equation of
second order in both, with a condition on each side. The numeric solution is
checked against known fields; the results worked out from a field in
%%kilojoule cells and in plain Python with it and with the exact one
(test_exact_field.py); and why an equation or its conditions can't be used."""

import math
import warnings

import numpy as np
import pytest
import sympy as sp

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._showcalc import field, pde, unknowns
from kilojoule._uncertainty._core import spread_of
from kilojoule.display import Calculations
from kilojoule.units import Quantity

pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

x, y = sp.symbols("x y")
T = sp.Function("T")
f = T(x, y)
f_x, f_y, f_xx, f_yy = (sp.Derivative(f, *of) for of in ((x,), (y,), ((x, 2),), ((y, 2),)))


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def at(expression, variable, place):
    return sp.Subs(expression, variable, place)


def solved(equation, *conditions):
    """The numeric solution of `equation` and its conditions, residuals in
    numbers with no units"""
    parts = field.taken_apart(f, equation, {}, "line 1", [(c, f"line {i}") for i, c in enumerate(conditions, 2)])
    return field.Solution(field.read(parts), "T", ("x", "y"), (" m", " m"))


# ---------------------------------------------------------------- known fields


def _conducts(u):
    """What's left of a wall's heat equation, its conductivity ``1 + u/500``, for a field `u`"""
    return sp.diff((1 + u/500)*sp.diff(u, x), x) + sp.diff((1 + u/500)*sp.diff(u, y), y)


def _radiates(u):
    return 5e-8*(u**4 - 290**4)


SINE = sp.sin(sp.pi*x)*sp.sinh(sp.pi*y)/sp.sinh(sp.pi)
MIXED = sp.exp(x)*sp.cos(y) + x*y + 3
WARM = 300 + 20*x*(1 - x)*y + 30*y**2
ROD = x**2 - 2*y**2 + 5


@pytest.mark.parametrize("known, equation, conditions, good", [
    (SINE, f_xx + f_yy, (T(0, y), T(1, y), T(x, 0), T(x, 1) - sp.sin(sp.pi*x)), 1e-3),
    # a value, two slopes, and one that depends on the value
    (MIXED, f_xx + f_yy, (
        T(0, y) - MIXED.subs(x, 0), at(f_x, x, 1) - sp.diff(MIXED, x).subs(x, 1),
        at(f_y, y, 0) - sp.diff(MIXED, y).subs(y, 0) + 2*(T(x, 0) - MIXED.subs(y, 0)),
        at(f_y, y, 1) - sp.diff(MIXED, y).subs(y, 1)), 1e-3),
    # a conductivity that changes with the temperature, and radiation at a side
    (WARM, _conducts(f).doit() - _conducts(WARM), (
        T(0, y) - WARM.subs(x, 0), T(1, y) - WARM.subs(x, 1), at(f_y, y, 0) - sp.diff(WARM, y).subs(y, 0),
        -(1 + T(x, 1)/500)*at(f_y, y, 1) - _radiates(T(x, 1))
        + ((1 + WARM/500)*sp.diff(WARM, y) + _radiates(WARM)).subs(y, 1)), 1e-6),
    # a cylinder, whose equation has a term with only a limit at its center
    (ROD, f_xx + f_x/x + f_yy, (at(f_x, x, 0), T(1, y) - ROD.subs(x, 1), T(x, 0) - ROD.subs(y, 0),
                                at(f_y, y, 1) + 4), 1e-6),
], ids=["a sine on top", "mixed conditions", "k(T) and radiation", "a cylinder"])
def test_a_known_field(known, equation, conditions, good):
    found = solved(equation, *conditions)
    across = np.linspace(0, 1, 21)
    for order, of in (((0, 0), ()), ((1, 0), (x,)), ((0, 1), (y,)), ((2, 0), (x, x)), ((0, 2), (y, y))):
        there = sp.lambdify((x, y), sp.diff(known, *of) if of else known, "numpy")(across[:, None], across)
        expected = np.broadcast_to(there, (21, 21))
        size = np.max(np.abs(expected))
        assert found.evaluate(order, across[:, None], across) == pytest.approx(expected, abs=good*size)
    assert found.checked() <= good*float(np.max(np.abs(found.fine.u)))


def test_a_corner_between_two_values():
    # one side of a square at 1 and the others at 0: the middle is their average, and the corner's halfway
    square = solved(f_xx + f_yy, T(0, y), T(1, y), T(x, 0), T(x, 1) - 1)
    assert square.evaluate((0, 0), 0.5, 0.5) == pytest.approx(0.25, abs=1e-4)
    assert square.jumps() == [((0, 1), (0.0, 1.0)), ((1, 1), (0.0, 1.0))]
    # a side that meets the others' values doesn't jump
    assert not solved(f_xx + f_yy, T(0, y), T(1, y), T(x, 0), T(x, 1) - x*(1 - x)).jumps()
    assert not solved(f_xx + f_yy, at(f_x, x, 0), at(f_x, x, 1), T(x, 0), T(x, 1) - 1).jumps()


# ---------------------------------------------------------------- what can't be solved


LAPLACE = f_xx + f_yy
INSULATED = at(f_x, x, 0), at(f_x, x, 1), at(f_y, y, 0)


@pytest.mark.parametrize("equation, conditions, why", [
    (f_xx - 4*f_yy, (), "is a wave's, with second derivatives of opposite signs"),
    ((1 + f**2)*f_xx - f_yy, (T(0, y), T(1, y), T(x, 0), T(x, 1)), "isn't a steady field: .* need the same sign"),
    (LAPLACE + sp.Derivative(f, x, y), (), "in both"),
    (LAPLACE, (T(0, y), T(1, y), T(x, 0), T(3, 0.5)), r"line 5 gives \$T\$ at one point only"),
    (LAPLACE, (T(0, y), T(1, y), T(x, 0)), "these are 2 and 1"),
    (LAPLACE, (T(0, y), at(f_x, x, 0), T(x, 0), T(x, 1)), r"line 2 and line 3 are both at the same end of \$x\$"),
    (LAPLACE, (T(0, y), at(f_y, x, 1), T(x, 0), T(x, 1)), r"a derivative other than the slope in \$x\$"),
    (LAPLACE, (*INSULATED, at(f_y, y, 1) - 1), r"any constant can be added to it: give \$T\$ itself on one side"),
    (LAPLACE - f, (T(0, y), T(1, y), T(x, 0), T(x, sp.oo)), r"\$y\$ goes to infinity"),
    (LAPLACE + f_x/x, (at(f_x, x, 0) - 1, T(1, y), T(x, 0), T(x, 1)), "the slope of .* has to be 0"),
])
def test_why_not(equation, conditions, why):
    with pytest.raises(pde.NotSolved, match=why):
        solved(equation, *conditions)


def test_points_outside():
    square = solved(LAPLACE, T(0, y), T(1, y), T(x, 0), T(x, 1) - 1)
    with pytest.raises(ValueError, match="T is solved for x from 0 to 1 m, not at x = 1.5 m"):
        square.evaluate((0, 0), 1.5, 0.5)
    with pytest.raises(ValueError, match="T is solved for y from 0 to 1 m, not at y = -0.2 m"):
        square.evaluate((0, 0), 0.5, -0.2)
    assert square.not_kept((1, 1)) is None and square.not_kept((3, 0)) == "of order 2 in both"


# ---------------------------------------------------------------- cells


HEAT = "kj.d(T(x, y), 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2 == 0\n"
SIDES = "T(x=x_0, y=y) == T_1\nT(x=L, y=y) == T_1\nT(x=x, y=y_0) == T_1\n"
PLATE = HEAT + SIDES + "T(x=x, y=W) == T_2\n"
HEATED = HEAT.replace("== 0", "+ qdot/k == 0")
COOLED = "kj.at(-k*kj.d(T)/kj.d(y), y=W) == h*(T(x, y=W) - T_inf)\n"

#: how a cell is told to solve: as it finds best, which is exactly where it can, or numerically
BOTH = pytest.mark.parametrize("method", [True, "numeric"], ids=["exact", "numeric"])


def _namespace(**values):
    """A concrete block, 10 cm by 5 cm"""
    given = dict(k=Quantity(1.4, "W/m/K"), L=Quantity(10, "cm"), W=Quantity(5, "cm"), h=Quantity(25, "W/m^2/K"),
                 q_s=Quantity(500, "W/m^2"), qdot=Quantity(10000, "W/m^3"), T_1=Quantity(20, "degC"),
                 T_2=Quantity(100, "degC"), T_inf=Quantity(20, "degC"), x_0=Quantity(0, "m"), y_0=Quantity(0, "m"))
    return {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np} | given | values


def _solve(source, namespace, solve=True):
    return Calculations(namespace=namespace, input_string=source, solve=solve).cell_output


def _degC(value):
    return value.to("degC").magnitude


@BOTH
def test_a_plate_in_a_cell(method):
    namespace = _namespace()
    output = _solve(PLATE + """T_m = T(x=L/2, y=W/2)
y_a = np.linspace(y_0, W, 3)
T_a = T(x=L/2, y=y_a)
q_y = -k*kj.d(T)/kj.d(y)
q_x = -k*kj.d(T)/kj.d(x)
Q_b = kj.Integral(q_y(y=y_0), (x, x_0, L))
Q_m = kj.Integral(q_y(y=W/2), (x, x_0, L))
Q_l = kj.Integral(q_x(x=x_0), (y, y_0, W/2))
""", namespace, method)
    n = np.arange(1, 60, 2)
    middle = 20 + 80*np.sum(4/(n*np.pi)*np.sin(n*np.pi/2)*np.sinh(n*np.pi/4)/np.sinh(n*np.pi/2))
    assert _degC(namespace["T_m"]) == pytest.approx(middle, abs=0.01)
    assert _degC(namespace["T_a"]) == pytest.approx([20, middle, 100], abs=0.01)
    below = -1.4*80*np.sum(8/(n*np.pi)/np.sinh(n*np.pi/2))  # what leaves through the bottom
    assert namespace["Q_b"].to("W/m").magnitude == pytest.approx(below, rel=1e-3)
    # what comes in through the middle leaves through the bottom and, below the middle, the two sides
    assert namespace["Q_m"].to("W/m").magnitude == pytest.approx(
        (namespace["Q_b"] + 2*namespace["Q_l"]).to("W/m").magnitude, rel=1e-3)
    if method == "numeric":
        assert ("**Solved** lines 2, 3, 4, 5 and 6 for $T$, numerically (with 100 intervals of $x$ and of $y$, closest "
                "together at the sides; half as many change $T$ by at most") in output
        assert (r"\text{solved numerically, for } x \text{ from } 0\ \mathrm{m} \text{ to } 0.1\ \mathrm{m} \text{ and } "
                r"y \text{ from } 0\ \mathrm{m} \text{ to } 0.05\ \mathrm{m}") in output
    else:
        assert "**Solved** lines 2, 3, 4, 5 and 6 for $T$, symbolically:" in output


@BOTH
def test_what_is_generated_leaves_through_the_sides(method):
    namespace = _namespace()
    _solve(HEATED + "kj.at(kj.d(T)/kj.d(x), x=x_0) == 0\nT(x=L, y=y) == T_1\nkj.at(kj.d(T)/kj.d(y), y=y_0) == 0\n"
           + COOLED + """Q_r = kj.Integral(-k*kj.at(kj.d(T)/kj.d(x), x=L), (y, y_0, W))
Q_t = kj.Integral(h*(T(x=x, y=W) - T_inf), (x, x_0, L))
""", namespace, method)
    out = (namespace["Q_r"] + namespace["Q_t"]).to("W/m").magnitude
    assert out == pytest.approx(10000*0.1*0.05, rel=1e-3)


@BOTH
def test_flow_along_a_square_duct(method):
    namespace = _namespace(mu=Quantity(1e-3, "Pa*s"), G=Quantity(-2, "Pa/m"), z_0=Quantity(0, "m"))
    _solve("""mu*(kj.d(u(y, z), 2)/kj.d(y)**2 + kj.d(u, 2)/kj.d(z)**2) == G
u(y=y_0, z=z) == 0
u(y=L, z=z) == 0
u(y=y, z=z_0) == 0
u(y=y, z=L) == 0
Vdot = kj.Integral(kj.Integral(u, (y, y_0, L)), (z, z_0, L))
u_m = u(y=L/2, z=L/2)
""", namespace, method)
    scale = 2/1e-3*0.1**2
    assert namespace["Vdot"].to("m^3/s").magnitude == pytest.approx(0.0351443*scale*0.1**2, rel=1e-3)
    assert namespace["u_m"].to("m/s").magnitude == pytest.approx(0.0736713*scale, rel=1e-3)


@pytest.mark.parametrize("source, some", [
    # the function named in any of the ways an equation can have it
    ("xy = kj.Cartesian(x, y)\nkj.laplacian(T, xy) == 0\n", 55.609),
    ("kj.d(k*(T(x, y)/T(x, y))*kj.d(T)/kj.d(x))/kj.d(x) + kj.d(k*kj.d(T)/kj.d(y))/kj.d(y) == 0\n", 55.609),
])
def test_ways_to_write_the_equation(source, some):
    namespace = _namespace()
    if "xy" in source:
        namespace |= dict(x=kj.Variable("m"), y=kj.Variable("m"))
    _solve(source + PLATE.replace(HEAT, "") + "T_m = T(x=L/2, y=W/2)\n", namespace)
    assert _degC(namespace["T_m"]) == pytest.approx(some, abs=0.01)


def test_plain_python():
    x, y = kj.Variable("m"), kj.Variable("m")
    T = Unknown("degC", of=(x, y))  # noqa: F841 - the equations' names, here and below
    L, W, x_0 = Quantity(10, "cm"), Quantity(5, "cm"), Quantity(0, "m")  # noqa: F841
    T_1, T_2 = Quantity(20, "degC"), Quantity(100, "degC")  # noqa: F841
    found = kj.solve("kj.d(T(x, y), 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2 == 0", "T(x=x_0, y=y) == T_1",
                     "T(x=L, y=y) == T_1", "T(x=x, y=x_0) == T_1", "T(x=x, y=W) == T_2")
    X, Y = np.meshgrid(np.linspace(0, 0.1, 11), np.linspace(0, 0.05, 6))
    values = _degC(found["T"](Quantity(X, "m"), Quantity(Y, "m")))
    assert values.shape == X.shape and values[-1, 1:-1] == pytest.approx(100)
    assert values[:, ::-1] == pytest.approx(values, abs=1e-6)  # the same on both sides


@BOTH
def test_unknowns_in_a_field(method):
    # a convection coefficient from a measured temperature, and where it's as warm as something else
    namespace = _namespace()
    _solve(HEATED + SIDES + COOLED + "T_t = T(x=L/2, y=W)\n", namespace, method)
    warm = namespace["T_t"]
    namespace = _namespace(T_t=warm.to("degC"))
    del namespace["h"]
    output = _solve("h = Unknown('W/m^2/K')\n" + HEATED + SIDES + COOLED + "T(x=L/2, y=W) == T_t\n"
                    "y_1 = Unknown('cm')\nT(x=L/2, y=y_1) == Quantity(22, 'degC')\n", namespace, method)
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25, rel=1e-4)
    assert "for $T$, $h$" in output
    assert _degC(namespace["T"](namespace["L"]/2, namespace["y_1"])) == pytest.approx(22, abs=1e-6)


# ---------------------------------------------------------------- in a cell, why not


@pytest.mark.parametrize("source, why", [
    (HEAT, "needs 4 conditions and has none: one at each end of $x$, for every $y$, and one at each end of $y$, for "
           "every $x$"),
    (HEAT + SIDES, "needs 4 conditions and has 3"),
    (HEAT.replace("+", "-") + PLATE.replace(HEAT, ""), "is a wave's, with second derivatives of opposite signs, which "
                                                       "isn't solved yet"),
    (HEAT + SIDES + "kj.at(-k*kj.d(T)/kj.d(y), y=W) == sigma*(T(x, y=W)**4 - T_inf**4)\n",
     "Line 6 isn't counted: a temperature in °C or °F can't be raised to a power, so write `.to('K')` after it"),
    (HEAT + SIDES + "kj.at(-k*kj.d(T)/kj.d(y), y=W) == q_s*L\n", "its sides' units don't match"),
])
def test_not_solved_in_a_cell(source, why):
    output = _solve(source, _namespace(sigma=Quantity(5.67e-8, "W/m^2/K^4")))
    assert why in output and "**Solved**" not in output


def test_radiation_at_a_side():
    source = HEATED + SIDES + "kj.at(-k*kj.d(T)/kj.d(y), y=W) == sigma*(T(x, y=W).to('K')**4 - T_inf.to('K')**4)\n"
    namespace = _namespace(sigma=Quantity(5.67e-8, "W/m^2/K^4"))
    output = _solve(source + "T_t = T(x=L/2, y=W)\nq_t = kj.at(-k*kj.d(T)/kj.d(y), y=W)\nq_m = q_t(x=L/2)\n", namespace)
    assert "numerically (with 100 intervals" in output
    warm = namespace["T_t"].to("K").magnitude
    assert namespace["q_m"].to("W/m^2").magnitude == pytest.approx(5.67e-8*(warm**4 - 293.15**4), rel=1e-6)


# ---------------------------------------------------------------- warnings


def _warned(work, category):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        work()
    return list(dict.fromkeys(str(w.message) for w in caught if issubclass(w.category, category)))


@BOTH
def test_the_heat_through_a_side_that_jumps_at_its_corner_is_infinite(method):
    namespace = _namespace()
    _solve(PLATE + "q_y = -k*kj.d(T)/kj.d(y)\nq_x = -k*kj.d(T)/kj.d(x)\n", namespace, method)

    def integral(what):
        return lambda: _solve(f"Q = kj.Integral({what})\n", namespace)

    # the top's, and the left side's, up to the corner between them
    warning, = _warned(integral("q_y(y=W), (x, x_0, L)"), pde.InfiniteWarning)
    assert ("the integral of T's slope along the side at y = 0.05 m is infinite: at its corner, x = 0 m, T jumps to the "
            "next side's value") in warning
    assert namespace["Q"].magnitude == -math.inf
    assert _warned(integral("q_x(x=x_0), (y, y_0, W)"), pde.InfiniteWarning)
    assert namespace["Q"].magnitude == -math.inf
    assert _warned(integral("q_x(x=L), (y, y_0, W)"), pde.InfiniteWarning) and namespace["Q"].magnitude == math.inf
    # not: away from the corner, along the slope of 0 in the side's own direction, and weighted by the distance to it
    for finite in ("q_y(y=W), (x, L/10, L/2)", "q_x(y=W), (x, x_0, L)", "q_y(y=W)*x*(L - x), (x, x_0, L)",
                   "q_y(y=W/2), (x, x_0, L)"):
        assert not _warned(integral(finite), pde.InfiniteWarning), finite
        assert math.isfinite(namespace["Q"].magnitude)


def test_a_coarse_grid_is_warned_about():
    params["solver.intervals"] = 10
    namespace = _namespace()
    _solve(PLATE, namespace, "numeric")
    warning, = _warned(lambda: namespace["T"](Quantity(0.5, "cm"), Quantity(4.7, "cm")), pde.GridWarning)
    assert "with half as many intervals of x and y" in warning and "solver={'intervals': 20}" in warning


# ---------------------------------------------------------------- uncertainty


@BOTH
def test_the_uncertainty_of_a_field(method):
    given = dict(L=(10, 0.1), W=(5, 0.05), T_2=(100, 2))
    units = dict(L="cm", W="cm", T_2="degC")
    results = "T_m = T(x=L/2, y=W/2)\nT_n = T(x=Quantity(5, 'cm'), y=Quantity(4, 'cm'))\n"

    def found(**values):
        namespace = _namespace(**values)
        _solve(PLATE + results, namespace, method)
        return namespace

    whole = found(**{name: Quantity(value, units[name]).plus_minus(size) for name, (value, size) in given.items()})
    apart = {name: 0.0 for name in ("T_m", "T_n")}
    for name, (value, size) in given.items():
        above, below = (found(**{name: Quantity(value + side*size, units[name])}) for side in (1, -1))
        for result in apart:
            apart[result] += ((above[result] - below[result]).to("K").magnitude/2)**2
    for result, square in apart.items():
        assert spread_of(whole[result]).size() == pytest.approx(math.sqrt(square), rel=0.02)


@BOTH
def test_a_place_at_a_side_that_moves(method):
    # 5 cm from the bottom is on the top side, or a little above it once the side has moved
    def found(width):
        namespace = _namespace(W=width, k=Quantity(2, "W/m/K"))
        _solve(HEATED + SIDES + COOLED + "T_t = T(x=L/2, y=Quantity(5, 'cm'))\nT_s = T(x=L/2, y=W)\n", namespace, method)
        return [namespace[name] for name in ("T_t", "T_s")]

    whole, above, here = (found(width) for width in (
        Quantity(5, "cm").plus_minus(0.05), Quantity(5.005, "cm"), Quantity(5, "cm")))
    for value, more, same in zip(whole, above, here):
        assert spread_of(value).size() == pytest.approx(10*(more - same).to("K").magnitude, rel=0.02)
