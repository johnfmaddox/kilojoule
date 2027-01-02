"""Tests for partial differential equations: a function of two variables
solved numerically from its equation and three conditions, checked against
exact solutions; the results worked out from it in %%kilojoule cells and in
plain Python; and why an equation or its conditions can't be used.

A wall such as `WALL` has an exact solution (test_exact.py), which a cell uses
unless it's told ``numeric``: what both kinds of solution have to do is tested
with both, `BOTH`."""

import math
import warnings

import numpy as np
import pytest
import sympy as sp
from scipy.optimize import brentq
from scipy.special import erfc, j0, j1, jn_zeros

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._params import ParameterError
from kilojoule._showcalc import calculus, pde, solver, unknowns
from kilojoule._uncertainty._core import spread_of
from kilojoule.display import Calculations
from kilojoule.units import Quantity

pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

t, x = sp.symbols("t x")
T = sp.Function("T")
f = T(t, x)
f_t, f_x, f_xx = sp.Derivative(f, t), sp.Derivative(f, x), sp.Derivative(f, (x, 2))
ACROSS = np.linspace(0, 1, 41)


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def at(expression, place):
    return sp.Subs(expression, x, place)


def solved(equation, *conditions, compared=True):
    """The numeric solution of `equation` and its conditions, residuals in
    numbers with no units"""
    call, equation, forms = pde.reduced([(equation, "line 1")], [f])
    parts = pde.taken_apart(call, equation, forms, "line 1", [(c, f"line {i}") for i, c in enumerate(conditions, 2)])
    return pde.Solution(pde.read(parts), "T", ("t", "x"), (" s", " m"), compared)


# ---------------------------------------------------------------- exact solutions


def wall_series(Bi, time, place, slope=False):
    """The exact solution for a wall insulated at 0 and cooled at 1"""
    total = 0
    for n in range(60):
        z = brentq(lambda z: z*math.sin(z) - Bi*math.cos(z), n*math.pi + 1e-9, n*math.pi + math.pi/2 - 1e-12)
        c = 4*math.sin(z)/(2*z + math.sin(2*z))*np.exp(-z*z*time)
        total = total + (-z*c*np.sin(z*place) if slope else c*np.cos(z*place))
    return total


def test_a_wall_cooled_by_convection():
    wall = solved(f_t - f_xx, T(0, x) - 1, at(f_x, 0), at(f_x, 1) + 1.7*T(t, 1))
    for time in (1e-3, 0.01, 0.1, 1.0):
        assert wall.evaluate((0, 0), time, ACROSS) == pytest.approx(wall_series(1.7, time, ACROSS), abs=2e-4)
        assert wall.evaluate((0, 1), time, 1.0) == pytest.approx(wall_series(1.7, time, 1.0, slope=True), rel=2e-4)
    # along: the rate is the second derivative across
    assert wall.evaluate((1, 0), 0.1, 0.0) == pytest.approx(
        (wall_series(1.7, 0.1001, 0.0) - wall_series(1.7, 0.0999, 0.0))/2e-4, rel=1e-3)
    # times and places in arrays, together
    rows = wall.evaluate((0, 0), np.array([[0.1], [1.0]]), ACROSS)
    assert rows.shape == (2, 41) and rows[1] == pytest.approx(wall_series(1.7, 1.0, ACROSS), abs=2e-4)


def test_a_sudden_change_at_a_surface():
    # until it reaches the other side, as in a solid with no other side
    solid = solved(f_t - f_xx, T(0, x), T(t, 0) - 1, at(f_x, 1))
    for time in (1e-4, 1e-3, 0.01):
        assert solid.evaluate((0, 0), time, ACROSS) == pytest.approx(erfc(ACROSS/2/math.sqrt(time)), abs=1e-3)
        assert solid.evaluate((0, 1), time, 0.0) == pytest.approx(-1/math.sqrt(math.pi*time), rel=1e-3)


def test_a_cylinder_and_a_sphere():
    r = np.linspace(1e-6, 1, 41)
    exact = {
        1: lambda time: sum(2/(z*j1(z))*np.exp(-z*z*time)*j0(z*r) for z in jn_zeros(0, 80)),
        2: lambda time: sum(2*(-1)**(n + 1)/(n*math.pi)*np.exp(-(n*math.pi)**2*time)*np.sin(n*math.pi*r)/r
                            for n in range(1, 80))}
    for m, series in exact.items():
        for center in (f_x, x**m*f_x):  # no slope there, or no heat across it
            body = solved(f_t - sp.Derivative(x**m*f_x, x)/x**m, T(0, x) - 1, at(center, 0), T(t, 1))
            for time in (0.01, 0.1):
                assert body.evaluate((0, 0), time, r) == pytest.approx(series(time), abs=3e-4)


def test_a_nonlinear_equation():
    # the source and the surface terms that make 2 + exp(-t)*cos(x) + x the solution
    exact = 2 + sp.exp(-t)*sp.cos(x) + x
    source = sp.diff(exact, t) - sp.diff((1 + exact)*sp.diff(exact, x), x)
    surface = (sp.diff(exact, x) + exact**4).subs(x, 1)
    given = f_t - sp.Derivative((1 + f)*f_x, x) - source
    solution = solved(given, T(0, x) - exact.subs(t, 0), T(t, 0) - exact.subs(x, 0), at(f_x, 1) + T(t, 1)**4 - surface)
    value = sp.lambdify((t, x), exact, "numpy")
    for time in (0.0, 0.05, 0.5, 3.0):
        assert solution.evaluate((0, 0), time, ACROSS) == pytest.approx(value(time, ACROSS), abs=1e-4)
    assert solution.checked()[0] < 1e-3


def test_the_jacobian_is_the_rates_own():
    solution = solved(f_t - sp.Derivative((1 + f)*f_x, x) - 3, T(0, x) - 1 - x, at(f_x, 0) - T(t, 0)**4,
                      at((1 + f)*f_x, 1) + T(t, 1)**4 - sp.sin(t))
    grid = solution.coarse
    y = grid.edge[1] + 0.1*np.random.default_rng(0).random(len(grid.edge[1]))
    step = 1e-6*np.eye(len(y))
    differences = np.array([(grid.rate(0.3, y + e) - grid.rate(0.3, y - e))/2e-6 for e in step]).T
    assert grid.jacobian(0.3, y).toarray() == pytest.approx(differences, abs=1e-7*np.max(np.abs(differences)))


def test_twice_the_intervals_leave_a_quarter_of_the_error():
    apart = []
    for n in (20, 40):
        params["solver.intervals"] = n
        wall = solved(f_t - f_xx, T(0, x) - 1, at(f_x, 0), at(f_x, 1) + 1.7*T(t, 1))
        assert wall.intervals == n and len(wall.fine.x) == n + 1
        apart.append(np.max(np.abs(wall.evaluate((0, 0), 0.1, wall.fine.x) - wall_series(1.7, 0.1, wall.fine.x))))
    assert apart[0]/apart[1] == pytest.approx(4, rel=0.1)
    with pytest.raises(ParameterError, match="at least 10"):
        params["solver.intervals"] = 5


def test_going_on_from_a_smooth_profile_is_as_quick_as_starting():
    wall = solved(f_t - f_xx, T(0, x) - 1, at(f_x, 0), at(f_x, 1) + 1.7*T(t, 1), compared=False)
    wall.evaluate((0, 0), 0.02, 0.5)
    wall.evaluate((0, 0), 2.0, 0.5)
    first, second = (len(solution.ts) for _, _, solution in wall.fine.pieces)
    assert second < 1000 and wall.evaluate((0, 0), 2.0, 0.5) == pytest.approx(wall_series(1.7, 2.0, 0.5), abs=1e-4)


# ---------------------------------------------------------------- what can't be solved


@pytest.mark.parametrize("equation, conditions, why", [
    (f_t - f_xx, (T(0, x) - 1, T(t, 0), T(3, 0.5)), r"line 4 gives \$T\$ at one point only"),
    (f_t - f_xx, (T(0, x) - 1, T(t, 0), at(f_x, 0)), "are both at the same end"),
    (f_t - f_xx, (T(0, x) - 1, T(1, x), T(t, 0)), "these are 2 and 1"),
    (f_t - f_xx, (T(0, x) - 1, T(t, 0), at(f_x, 1) - T(t, 0)), "at more than one place"),
    (f_t - f_xx, (T(0, x) - 1, T(t, 0), T(t, sp.oo)), "goes to infinity"),
    (f_t - f_xx, (T(0, x) - 1, at(x*f_x, 0) - 1, T(t, 1)), "says nothing about"),
    (f_t + f_xx, (T(0, x) - 1, T(t, 0), T(t, 1)), "would grow without limit instead of spreading out"),
    (f_t - f_x/x - f_xx, (T(0, x) - 1, at(f_x, 0) - 1, T(t, 1)), "the slope of .* has to be 0"),
    (sp.Derivative(f, (t, 2)) - f_xx, (), "it's solved for first order in one and second in the other, or second in both"),
    (f_t + f_x, (), "no second derivative"),
    (f_t - sp.Derivative(f, t, x), (), "in both"),
    (f_t - sp.Derivative(f, (x, 4)), (), "of order 1 in .* and 4 in"),
])
def test_why_not(equation, conditions, why):
    with pytest.raises(pde.NotSolved, match=why):
        solved(equation, *conditions)


def test_points_outside():
    wall = solved(f_t - f_xx, T(0, x) - 1, at(f_x, 0), T(t, 1))
    with pytest.raises(ValueError, match="T is solved for x from 0 to 1 m, not at x = 1.5 m"):
        wall.evaluate((0, 0), 1.0, 1.5)
    with pytest.raises(ValueError, match="T is solved from t = 0 s on, not at t = -1 s"):
        wall.evaluate((0, 0), -1.0, 0.5)


# ---------------------------------------------------------------- cells


VARIABLES = 't = kj.Variable("s")\nx = kj.Variable("m")\nT = Unknown("degC", of=(t, x))\n'
WALL = VARIABLES + """rho*c_p*kj.d(T)/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2
T(t=t_0, x=x) == T_i
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0
kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L) - T_inf)
"""


def _namespace(**values):
    """A concrete wall, 10 cm thick, insulated on one side"""
    given = dict(k=Quantity(1.4, "W/m/K"), rho=Quantity(2300, "kg/m^3"), c_p=Quantity(880, "J/kg/K"),
                 L=Quantity(10, "cm"), h=Quantity(25, "W/m^2/K"), T_i=Quantity(200, "degC"), T_inf=Quantity(20, "degC"),
                 x_0=Quantity(0, "m"), t_0=Quantity(0, "s"), t_1=Quantity(2, "hr"))
    return {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np} | given | values


def _solve(source, namespace, solve=True, **kwargs):
    return Calculations(namespace=namespace, input_string=source, solve=solve, **kwargs).cell_output


#: how a cell is told to solve: as it finds best, which is exactly for a wall, or numerically
BOTH = pytest.mark.parametrize("method", [True, "numeric"], ids=["exact", "numeric"])


def _wall_exact(namespace, time, place):
    """The wall's temperature from the series, in °C"""
    alpha = namespace["k"]/namespace["rho"]/namespace["c_p"]
    L = namespace["L"]
    Bi = (namespace["h"]*L/namespace["k"]).to("").magnitude
    theta = wall_series(Bi, (alpha*Quantity(time, "s")/L**2).to("").magnitude, (Quantity(place, "m")/L).to("").magnitude)
    return 20 + 180*theta


@BOTH
def test_a_wall_in_a_cell(method):
    namespace = _namespace()
    output = _solve(WALL + """T_c = T(t=t_1, x=x_0)
T_s = T(t=t_1, x=L)
q = -k*kj.d(T)/kj.d(x)
q_s = q(t=t_1, x=L)
Q_out = kj.Integral(q(x=L), (t, t_0, t_1))
E_lost = kj.Integral(rho*c_p*(T_i - T(t=t_1)), (x, x_0, L))
""", namespace, method)
    if method == "numeric":
        assert ("**Solved** lines 5, 6, 7 and 8 for $T$, numerically (with 100 intervals of $x$, closest together at "
                "its ends; half as many change $T$ by at most") in output
        assert (r"T\left( t, x \right) &= \text{solved numerically, from } t = 0\ \mathrm{s} \text{, for } x \text{ from "
                r"} 0\ \mathrm{m} \text{ to } 0.1\ \mathrm{m}") in output
    else:
        assert "**Solved** lines 5, 6, 7 and 8 for $T$, symbolically (a series, whose first term alone" in output
    assert namespace["T_c"].to("degC").magnitude == pytest.approx(_wall_exact(namespace, 7200, 0.0), abs=0.03)
    assert namespace["T_s"].to("degC").magnitude == pytest.approx(_wall_exact(namespace, 7200, 0.1), abs=0.03)
    convection = namespace["h"]*(namespace["T_s"].to("K") - namespace["T_inf"].to("K"))
    assert namespace["q_s"].to("W/m^2").magnitude == pytest.approx(convection.to("W/m^2").magnitude, rel=1e-6)
    # what left through the surface is what the wall lost
    assert namespace["Q_out"].to("J/m^2").magnitude == pytest.approx(
        namespace["E_lost"].to("J/m^2").magnitude, rel=1e-3)


@BOTH
def test_a_profile_and_a_history(method):
    namespace = _namespace()
    _solve(WALL, namespace, method)
    function = namespace["T"]
    assert isinstance(function, calculus.SolvedFunction)
    assert repr(function) == f"<T(t, x), worked out {'numerically' if method == 'numeric' else 'from its exact solution'}>"
    places = Quantity(np.linspace(0, 10, 5), "cm")
    profile = function(t=Quantity(2, "hr"), x=places).to("degC").magnitude
    assert profile == pytest.approx([_wall_exact(namespace, 7200, p) for p in np.linspace(0, 0.1, 5)], abs=0.03)
    times = Quantity(np.array([0, 30, 120]), "min")
    history = function(t=times, x=namespace["x_0"]).to("degC").magnitude
    assert history[0] == pytest.approx(200) and history[2] == pytest.approx(profile[0])
    # at a time, it's a function of the depth, and in order without the names too
    then = function(t=Quantity(2, "hr"))
    assert then(Quantity(10, "cm")).to("degC").magnitude == pytest.approx(profile[-1])
    assert function(Quantity(2, "hr"), Quantity(10, "cm")).to("degC").magnitude == pytest.approx(profile[-1])
    with pytest.raises(ValueError, match="T is solved for x from 0 to 0.1 m, not at x = 0.2 m"):
        function(t=Quantity(2, "hr"), x=Quantity(20, "cm"))


@BOTH
def test_how_long_until_and_how_deep(method):
    namespace = _namespace()
    output = _solve(WALL + """t_x = Unknown("hr")
T(t=t_x, x=x_0) == Quantity(100, "degC")
x_1 = Unknown("cm")
T(t=t_1, x=x_1) == Quantity(130, "degC")
t_n = Unknown("hr")
T(t=t_n, x=x_0) == Quantity(10, "degC")
""", namespace, method)
    assert _wall_exact(namespace, namespace["t_x"].to("s").magnitude, 0.0) == pytest.approx(100, abs=0.03)
    assert _wall_exact(namespace, 7200, namespace["x_1"].to("m").magnitude) == pytest.approx(130, abs=0.03)
    assert "for $t_{n}$: it doesn't hold anywhere from $t_{n}$ = 0 h to" in output
    assert not hasattr(namespace.get("t_n"), "magnitude")


def test_the_first_time_of_several():
    namespace = _namespace()
    output = _solve(VARIABLES + """rho*c_p*kj.d(T)/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2
T(t=t_0, x=x) == T_inf
T(t, x=x_0) == T_inf + Quantity(10, "delta_degC")*kj.sin(2*np.pi*t/Quantity(1, "hr"))
kj.at(kj.d(T)/kj.d(x), x=L) == 0
t_x = Unknown("min")
T(t=t_x, x=x_0) == Quantity(25, "degC")
""", namespace)
    assert namespace["t_x"].to("min").magnitude == pytest.approx(5, rel=1e-3)  # sin(30°) = 1/2
    assert "numerically (the first of 8 found; the next is near 24.9" in output and "guess=" in output


def test_a_flux_given_first():
    namespace = _namespace()
    output = _solve(VARIABLES + """q = -k*kj.d(T)/kj.d(x)
rho*c_p*kj.d(T)/kj.d(t) == -kj.d(q)/kj.d(x)
T(t=t_0, x=x) == T_i
q(t=t, x=x_0) == 0
q(t=t, x=L) == h*(T(t, x=L) - T_inf)
T_c = T(t=t_1, x=x_0)
""", namespace)
    assert "**Not solved" not in output
    assert namespace["T_c"].to("degC").magnitude == pytest.approx(_wall_exact(namespace, 7200, 0.0), abs=0.03)


def test_a_wall_and_a_rod_in_one_session():
    # at x = 0 and at r = 0 the slopes are the same to sympy, which can give one for the other
    namespace = _namespace(R=Quantity(5, "cm"))
    _solve(WALL, namespace)
    output = _solve("""r = kj.Variable("m")
T_r = Unknown("degC", of=(t, r))
rho*c_p*kj.d(T_r)/kj.d(t) == k*kj.d(r*kj.d(T_r)/kj.d(r))/kj.d(r)/r
T_r(t=t_0, r=r) == T_i
kj.at(kj.d(T_r)/kj.d(r), r=x_0) == 0
T_r(t, r=R) == T_inf
T_1 = T_r(t=Quantity(20, "min"), r=x_0)
""", namespace)
    assert "**Not solved" not in output
    Fo = (namespace["k"]/namespace["rho"]/namespace["c_p"]*Quantity(20, "min")/namespace["R"]**2).to("").magnitude
    exact = sum(2/(z*j1(z))*math.exp(-z*z*Fo) for z in jn_zeros(0, 40))
    assert namespace["T_1"].to("degC").magnitude == pytest.approx(20 + 180*exact, abs=0.05)


def test_heating_along_a_pipe():
    # along the distance down the pipe, in place of time: the Nusselt number far down is 3.657
    namespace = _namespace(R=Quantity(5, "mm"), u_m=Quantity(0.05, "m/s"), alpha=Quantity(1.5e-7, "m^2/s"),
                           z_1=Quantity(8, "m"))
    _solve("""z = kj.Variable("m")
r = kj.Variable("mm")
T = Unknown("degC", of=(z, r))
2*u_m*(1 - (r/R)**2)*kj.d(T)/kj.d(z) == alpha*kj.d(r*kj.d(T)/kj.d(r))/kj.d(r)/r
T(z=x_0, r=r) == T_i
kj.at(kj.d(T)/kj.d(r), r=x_0) == 0
T(z, r=R) == T_inf
T_m = kj.Integral(4*(1 - (r/R)**2)*T*r/R**2, (r, x_0, R))
q = kj.at(-k*kj.d(T)/kj.d(r), r=R)
""", namespace)
    z = namespace["z_1"]
    difference = namespace["T_m"](z).to("K") - namespace["T_inf"].to("K")
    Nu = namespace["q"](z)*2*namespace["R"]/namespace["k"]/difference
    assert Nu.to("").magnitude == pytest.approx(3.657, abs=0.002)


@BOTH
def test_uncertainty(method):
    params["uncertainty.typed"] = "exact"  # h's own only
    namespace = _namespace(h=Quantity(25, "W/m^2/K").plus_minus(2))
    _solve(WALL + "T_c = T(t=t_1, x=x_0)\n", namespace, method)
    raised = {}
    for h in (23, 27):
        other = _namespace(h=Quantity(h, "W/m^2/K"))
        _solve(WALL, other, method)
        raised[h] = other["T"](t=other["t_1"], x=other["x_0"]).to("K").magnitude
    assert spread_of(namespace["T_c"]).size() == pytest.approx((raised[23] - raised[27])/2, rel=1e-3)


CONVECTION = "kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L) - T_inf)"


@BOTH
@pytest.mark.parametrize("surface", [CONVECTION, "T(t, x=L) == T_inf"])
def test_uncertainty_of_where_an_end_is(surface, method):
    params["uncertainty.typed"] = "exact"  # L's own only
    source = WALL.replace(CONVECTION, surface) + """T_c = T(t=t_1, x=x_0)
T_s = T(t=t_1, x=L)
q_s = kj.at(-k*kj.d(T)/kj.d(x), x=L)
q_1 = q_s(t=t_1)
"""

    def solved(L):
        namespace = _namespace(L=L)
        _solve(source, namespace, method)
        return {name: namespace[name].to_base_units() for name in ("T_c", "T_s", "q_1")}

    followed = solved(Quantity(10, "cm").plus_minus(0.5))
    thick, thin = solved(Quantity(10.02, "cm")), solved(Quantity(9.98, "cm"))
    for name, value in followed.items():
        change = (thick[name].magnitude - thin[name].magnitude)/0.04*0.5
        spread = spread_of(value)
        assert (spread.size() if spread else 0) == pytest.approx(abs(change), rel=2e-3, abs=1e-6), name


@BOTH
def test_uncertainty_of_an_end_typed_in_its_condition(method):
    params["uncertainty.typed"] = "exact"
    place = 'Quantity(10, "cm").plus_minus(0.5)'
    typed, named = _namespace(), _namespace(L=Quantity(10, "cm").plus_minus(0.5))
    _solve(WALL.replace(CONVECTION, f"T(t, x={place}) == T_inf") + "T_c = T(t=t_1, x=x_0)", typed, method)
    _solve(WALL.replace(CONVECTION, "T(t, x=L) == T_inf") + "T_c = T(t=t_1, x=x_0)", named, method)
    assert spread_of(typed["T_c"]).size() == pytest.approx(spread_of(named["T_c"]).size(), rel=1e-6)
    assert spread_of(typed["T_c"]).size() == pytest.approx(8.24, abs=0.01)


def test_an_input_it_cannot_be_solved_again_for(monkeypatch):
    params["uncertainty.typed"] = "exact"
    namespace = _namespace(h=Quantity(25, "W/m^2/K").plus_minus(2), L=Quantity(10, "cm").plus_minus(0.5))
    late, = spread_of(namespace["h"]).causes()
    real = solver._march

    def march(*args, **options):
        moved = solver._MOVED.get()
        return (None, "it stopped early") if moved is not None and moved[0] == late else real(*args, **options)

    monkeypatch.setattr(solver, "_march", march)
    with pytest.warns(kj.UncertaintyWarning, match=r"with h raised or lowered by its uncertainty \(it stopped early\)"):
        _solve(WALL + "T_c = T(t=t_1, x=x_0)\n", namespace)
    assert not namespace["T"].changes and namespace["T_c"].is_exact


# ---------------------------------------------------------------- the report


def test_conditions_still_to_come():
    lines = WALL.splitlines()
    namespace = _namespace()
    output = _solve("\n".join(lines[:5] + ['T(t=t_1, x=x_0) == Quantity(142, "degC")']), namespace)
    assert "olved:**" not in output and "**Solved" not in output
    assert ("its partial differential equation needs 3 conditions and has 1: $T$ at the start of $t$, for every $x$, and "
            "one at each end of $x$, for every $t$. One that gives $T$ at a single point isn't one of them") in output
    # and the rest in another cell
    namespace = _namespace()
    assert "has 1:" in _solve("\n".join(lines[:5]), namespace)
    assert "**Solved** lines" in _solve("\n".join(lines[5:]), namespace)
    assert isinstance(namespace["T"], calculus.SolvedFunction)


@pytest.mark.parametrize("change, why", [
    (("kj.d(T)/kj.d(t)", "Quantity(1, 's')*kj.d(T, 2)/kj.d(t)**2"),
     "is a wave's, with second derivatives of opposite signs, which isn't solved yet"),
    (("== k*", "== -k*"), "check the sign of the second derivative in $x$"),
])
def test_not_solved_in_a_cell(change, why):
    output = _solve(WALL.replace(*change), _namespace())
    assert "**Not solved:**" in output and why in output


# ------------------------------------------------- unknowns found from readings


def _reading(place, name="T_1"):
    """The line that gives the temperature measured at `place` after t_1"""
    return f"T(t=t_1, x={place}) == {name}\n"


def _measured(method):
    """What the wall's temperatures are after t_1, at its center and surface"""
    params.reset(user_file=False)
    unknowns.reset()
    namespace = _namespace()
    _solve(WALL, namespace, method)
    T, time = namespace["T"], namespace["t_1"]
    return {"T_1": T(t=time, x=namespace["x_0"]), "T_2": T(t=time, x=namespace["L"])}


@pytest.fixture(scope="module")
def measured():
    return _measured(True)


@pytest.fixture(scope="module")
def measured_on_the_grid():
    return _measured("numeric")


@pytest.mark.parametrize("name, units, exact", [
    ("h", "W/m^2/K", 25), ("k", "W/m/K", 1.4), ("L", "cm", 10), ("T_inf", "K", 293.15),
])
@BOTH
def test_an_unknown_from_a_measured_temperature(name, units, exact, method, measured, measured_on_the_grid):
    params["uncertainty.typed"] = "exact"
    measured = measured_on_the_grid if method == "numeric" else measured
    namespace = _namespace(**{name: Unknown(units)}, **measured)
    output = _solve(WALL + _reading("x_0"), namespace, method)
    assert "**Solved** lines 5, 6, 7, 8 and 9 for" in output and "for an error of 1 K in line 9" in output
    assert namespace[name].to(units).magnitude == pytest.approx(exact, rel=1e-5)
    surface = namespace["T"](t=namespace["t_1"], x=namespace["L"])
    assert surface.to("K").magnitude == pytest.approx(measured["T_2"].to("K").magnitude, abs=1e-3)


def test_a_very_small_unknown(measured):
    source = WALL.replace("rho*c_p*kj.d(T)/kj.d(t) == k*", "kj.d(T)/kj.d(t) == alpha*") + _reading("x_0")
    namespace = _namespace(alpha=Unknown("m^2/s"), **measured)
    _solve(source, namespace)
    assert namespace["alpha"].to("m^2/s").magnitude == pytest.approx(1.4/2300/880, rel=1e-4)


def test_two_unknowns_from_two_readings(measured):
    namespace = _namespace(h=Unknown("W/m^2/K"), k=Unknown("W/m/K"), **measured)
    output = _solve(WALL + _reading("x_0") + _reading("L", "T_2"), namespace)
    assert "$h$, found numerically, changes by" in output and "$k$, found numerically, changes by" in output
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25, rel=1e-4)
    assert namespace["k"].to("W/m/K").magnitude == pytest.approx(1.4, rel=1e-4)


def test_a_reading_that_two_values_fit():
    # the flux at the surface after a while is low with a small h, and with a large one that has cooled it already
    source = WALL + 'q = -k*kj.d(T)/kj.d(x)\nq(t=t_1, x=L) == Quantity(1545, "W/m^2")\n'
    namespace = _namespace(h=Unknown("W/m^2/K"))
    output = _solve(source, namespace)
    assert "Line 10 holds for 2 values of $h$: another is near" in output and "for an error of 1% in line 10" in output
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25, abs=0.05)
    namespace = _namespace(h=Unknown("W/m^2/K", guess=Quantity(400, "W/m^2/K")))
    _solve(source, namespace)
    assert namespace["h"].to("W/m^2/K").magnitude > 300


@BOTH
def test_an_average_as_a_reading(method):
    namespace = _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(121.5, "degC"))
    _solve(WALL + "kj.Integral(T(t=t_1), (x, x_0, L))/L == T_1\n", namespace, method)
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25, abs=0.05)


def test_a_flux_can_be_negative():
    source = WALL.replace("== h*(T(t, x=L) - T_inf)", "== q_s") + _reading("L")
    namespace = _namespace(q_s=Unknown("W/m^2"), T_1=Quantity(250, "degC"))
    _solve(source, namespace)
    assert namespace["q_s"].to("W/m^2").magnitude < 0
    assert namespace["T"](t=namespace["t_1"], x=namespace["L"]).to("degC").magnitude == pytest.approx(250, abs=1e-3)


def test_a_reading_too_many_is_compared():
    namespace = _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(142.4, "degC"), T_2=Quantity(85, "degC"))
    output = _solve(WALL + _reading("x_0") + _reading("L", "T_2"), namespace)
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25, abs=0.05)
    assert "\\neq 85" in output


@BOTH
def test_a_reading_no_value_fits(method):
    namespace = _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(60, "degC"))
    output = _solve(WALL + _reading("x_0"), namespace, method)
    lowest = "86.9" if method == "numeric" else "87.066"
    assert "line 9 doesn't hold for any $h$ from" in output and f"its left side is between {lowest}" in output
    assert unknowns.is_unknown(namespace["h"])


@BOTH
def test_a_reading_that_says_little(method):
    # nearly as cool as it can be: any large h fits about as well
    namespace = _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(87.2, "degC"))
    output = _solve(WALL + _reading("x_0"), namespace, method)
    assert "**Line 9 barely depends on $h$ there**" in output
    h = namespace["h"]
    assert spread_of(h).size() > 0.02*h.magnitude  # from the reading's last digit alone


@BOTH
def test_a_reading_that_can_be_anything_says_enough(method):
    # with less and less conductivity a heat flux makes any temperature; 60 °C still tells which it is
    namespace = _namespace(k=Unknown("W/m/K"), q_s=Quantity(5000, "W/m^2"), T_1=Quantity(60, "degC"))
    output = _solve("""rho*c_p*kj.d(T(t, x))/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2
T(t=t_0, x=x) == T_inf
T(t, x=x_0) == T_inf
kj.at(k*kj.d(T)/kj.d(x), x=L) == q_s
""" + _reading("L"), namespace, method)
    assert namespace["k"].to("W/m/K").magnitude == pytest.approx(12.5, abs=0.01)
    assert "0.31 W/K/m for an error of 1 K in line 6" in output and "barely" not in output


def test_no_reading_yet():
    output = _solve(WALL, _namespace(h=Unknown("W/m^2/K")))
    assert ("with $h$ unknown too, it takes an equation more for each unknown, such as what $T$ is at one $t$ and $x$"
            in output)


def test_a_reading_of_a_whole_history():
    lines = WALL + 'T(t, x=x_0/2 + L/2) == T_1\n'
    output = _solve(lines, _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(150, "degC")))
    assert "$h$ is unknown too, and each needs an equation of its own, such as $T$ at one $t$ and $x$" in output


@pytest.mark.parametrize("name, value, plus, units", [("T_1", 142.4, 1.0, "degC"), ("L", 10, 0.2, "cm")])
@BOTH
def test_uncertainty_of_an_unknown(name, value, plus, units, method):
    params["uncertainty.typed"] = "exact"

    def solved(given):
        namespace = _namespace(**{"h": Unknown("W/m^2/K"), "T_1": Quantity(142.4, "degC"), name: given})
        _solve(WALL + _reading("x_0") + "T_s = T(t=t_1, x=L)\n", namespace, method)
        return namespace["h"].to("W/m^2/K"), namespace["T_s"].to("K")

    followed = solved(Quantity(value, units).plus_minus(plus))
    higher, lower = (solved(Quantity(value + sign*plus/10, units)) for sign in (1, -1))
    for found, high, low in zip(followed, higher, lower):
        change = (high.magnitude - low.magnitude)*5
        assert spread_of(found).size() == pytest.approx(abs(change), rel=5e-3)


@pytest.mark.parametrize("smallest", [False, True])
def test_uncertainty_of_an_unknown_that_changes_too_much(smallest, monkeypatch):
    """Solved again with a smaller change where the whole one is too much
    for it; with no uncertainty, and a warning, where that fails too"""
    params["uncertainty.typed"] = "exact"

    def solved():
        namespace = _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(142.4, "degC").plus_minus(1.0))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _solve(WALL + _reading("x_0") + "T_s = T(t=t_1, x=L)\n", namespace)
        return namespace, [str(w.message) for w in caught if issubclass(w.category, kj.UncertaintyWarning)]

    whole, told = solved()
    assert not told
    real, parts = solver._march, []

    def march(*args, **options):
        moved = solver._MOVED.get()
        if moved is None:
            return real(*args, **options)
        parts.append(moved[1])
        if smallest or abs(moved[1]) == 1:
            return None, f"h would change by more than {'a little' if abs(moved[1]) < 1 else 'half'}"
        return real(*args, **options)

    monkeypatch.setattr(solver, "_march", march)
    namespace, told = solved()
    if smallest:
        message, = told  # with the smaller change's reason
        assert "with T_1 raised or lowered by its uncertainty (h would change by more than a little)" in message
        assert namespace["h"].is_exact and namespace["T_s"].is_exact and not namespace["T"].changes
        assert parts == [1, solver._PLACE_STEP]
    else:
        assert not told and parts == [1, solver._PLACE_STEP, -solver._PLACE_STEP]
        for name in ("h", "T_s"):
            assert spread_of(namespace[name]).size() == pytest.approx(spread_of(whole[name]).size(), rel=0.01)


def _warned(work):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        work()
    return [str(w.message) for w in caught if issubclass(w.category, pde.GridWarning)]


def test_a_coarse_grid_is_warned_about():
    namespace = _namespace()
    # solved, and used where the grid is good: nothing to say
    assert not _warned(lambda: _solve(WALL + "Q_out = kj.Integral(-k*kj.at(kj.d(T)/kj.d(x), x=L), (t, t_0, t_1))\n",
                                      namespace, "numeric"))
    function = namespace["T"]
    assert not _warned(lambda: function(t=Quantity(5, "s"), x=namespace["L"]))
    warning, = _warned(lambda: function(t=Quantity(1e-3, "s"), x=namespace["L"]))
    assert "T at t = 0.001 s changes by" in warning and "with half as many intervals of x" in warning
    assert "solver={'intervals': 200}" in warning


def test_the_first_moment_in_an_integral():
    # a flux that's infinite as it starts, whose integral is not
    params["solver.intervals"] = 20
    namespace = _namespace()
    source = WALL.replace("kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L) - T_inf)", "T(t, x=L) == T_inf")
    _solve(source + "q_s = kj.at(-k*kj.d(T)/kj.d(x), x=L)\n", namespace, "numeric")
    short = "Q_1 = kj.Integral(q_s, (t, t_0, Quantity(1, 's')))\n"
    assert any("an integral with T changes by" in w for w in _warned(lambda: _solve(short, namespace)))
    params["solver.intervals"] = 200
    for method, part in (("numeric", 2e-3), (True, 1e-6)):
        namespace = _namespace()
        _solve(source + "q_s = kj.at(-k*kj.d(T)/kj.d(x), x=L)\nQ_1 = kj.Integral(q_s, (t, t_0, Quantity(5, 'min')))\n",
               namespace, method)
        k, rho, c_p = (namespace[n] for n in ("k", "rho", "c_p"))
        exact = 2*Quantity(180, "K")*(k*rho*c_p*Quantity(5, "min")/math.pi)**0.5
        assert namespace["Q_1"].to("J/m^2").magnitude == pytest.approx(exact.to("J/m^2").magnitude, rel=part)


def test_in_plain_python():
    k, L = Quantity(1.4, "W/m/K"), Quantity(10, "cm")  # noqa: F841 - the equations' names
    alpha, h = Quantity(6.9e-7, "m^2/s"), Quantity(25, "W/m^2/K")  # noqa: F841
    T_i, T_inf, start = Quantity(200, "degC"), Quantity(20, "degC"), Quantity(0, "s")  # noqa: F841
    t, x = kj.Variable("s"), kj.Variable("m")  # noqa: F841
    T = Unknown("degC", of=(t, x))
    equations = ["kj.d(T)/kj.d(t) = alpha*kj.d(T, 2)/kj.d(x)**2", "T(t=start, x=x) = T_i",
                 "kj.at(kj.d(T)/kj.d(x), x=0*L) = 0", "kj.at(-k*kj.d(T)/kj.d(x), x=L) = h*(T(t, x=L) - T_inf)"]
    with pytest.warns(UserWarning, match="needs 3 conditions and has 2: T at the start of t, for every x"):
        kj.solve(*equations[:-1])
    T = Unknown("degC", of=(t, x))  # noqa: F841
    found = kj.solve(*equations)["T"]
    assert 20 < found(t=Quantity(2, "hr"), x=0*L).to("degC").magnitude < 200


def test_an_unknown_in_plain_python():
    k, L = Quantity(1.4, "W/m/K"), Quantity(10, "cm")  # noqa: F841 - the equations' names
    alpha, h = Quantity(1.4/2300/880, "m^2/s"), Unknown("W/m^2/K")  # noqa: F841
    T_i, T_inf, start = Quantity(200, "degC"), Quantity(20, "degC"), Quantity(0, "s")  # noqa: F841
    t, x = kj.Variable("s"), kj.Variable("m")  # noqa: F841
    T = Unknown("degC", of=(t, x))  # noqa: F841
    t_1, T_1 = Quantity(2, "hr"), Quantity(142.4, "degC")  # noqa: F841
    found = kj.solve("kj.d(T)/kj.d(t) = alpha*kj.d(T, 2)/kj.d(x)**2", "T(t=start, x=x) = T_i",
                     "kj.at(kj.d(T)/kj.d(x), x=0*L) = 0", "kj.at(-k*kj.d(T)/kj.d(x), x=L) = h*(T(t, x=L) - T_inf)",
                     "T(t=t_1, x=0*L) = T_1")
    assert found["h"].to("W/m^2/K").magnitude == pytest.approx(25, abs=0.05)


def test_math_functions_of_kilojoule_in_an_equation():
    # kj.sin as np.sin, in a condition or a differential equation
    namespace = _namespace(tau=Quantity(1, "hr"))
    output = _solve("""t = kj.Variable("s")
T = Unknown("degC", of=t)
tau*kj.d(T)/kj.d(t) == T_inf - T + Quantity(5, "delta_degC")*kj.sin(t/tau)
T(t_0) == T_i
""", namespace)
    assert "**Solved** lines 4 and 5 for $T$, symbolically" in output
