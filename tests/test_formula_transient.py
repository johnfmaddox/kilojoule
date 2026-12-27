# -*- coding: utf-8 -*-
"""Tests for the transient conduction formulas added with the exact series
(kilojoule.formulas._transient): general lumped capacitance, the exact series and
their heat, Table 5.2's surface heat flux, product solutions, periodic
heating and the transient finite-difference nodes. Each is checked
against something independent of it: Bergman's Table 5.1, a numerical
integration, a method-of-lines solution, a closed form or another formula"""

import re
import textwrap
import warnings

import numpy as np
import pytest
from scipy import special
from scipy.integrate import quad, solve_ivp

from kilojoule import Quantity, formulas, params
from kilojoule.formulas import _transient
from kilojoule.formulas._sets import library


@pytest.fixture(autouse=True)
def _clean_library(monkeypatch, restore_formula_library):
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    params["formulas.textbooks"] = ()
    yield
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    params["formulas.textbooks"] = ()
    monkeypatch.undo()
    restore_formula_library()


def Q(value, units):
    return Quantity(value, units)


def mag(quantity, units):
    return quantity.to(units).magnitude


# ------------------------------------------------------- the series

# Bergman Table 5.1: (zeta_1, C_1) of the plane wall, cylinder and sphere
TABLE_5_1 = {
    0.1: [(0.3111, 1.0161), (0.4417, 1.0246), (0.5423, 1.0298)],
    1.0: [(0.8603, 1.1191), (1.2558, 1.2071), (1.5708, 1.2732)],
    10.0: [(1.4289, 1.2620), (2.1795, 1.5677), (2.8363, 1.9249)],
    np.inf: [(1.5708, 1.2732), (2.4050, 1.6018), (3.1416, 2.0000)],
}


@pytest.mark.parametrize("Bi", list(TABLE_5_1))
def test_first_eigenvalues_and_coefficients_match_table_5_1(Bi):
    for shape, (zeta_1, C_1) in zip(("wall", "cylinder", "sphere"), TABLE_5_1[Bi]):
        zeta = _transient.eigenvalues(shape, float(Bi), 3)
        assert zeta[0] == pytest.approx(zeta_1, abs=6e-4)
        assert _transient.coefficients(shape, zeta[:1])[0] == pytest.approx(C_1, abs=6e-4)
        assert np.all(np.diff(zeta) > 2.5)  # one root per bracket, none skipped


def test_the_series_meets_the_semi_infinite_solid_near_the_surface():
    # a surface held at T_inf (Bi infinite), early: theta = erf(depth/(2 sqrt(Fo)))
    Fo, x_star = 1e-3, np.array([0.99, 0.95, 0.9])
    expected = special.erf((1 - x_star) / (2 * np.sqrt(Fo)))
    assert _transient.plane_wall_theta(np.inf, Fo, x_star) == pytest.approx(expected, rel=1e-9)


def test_a_small_biot_number_gives_the_lumped_solid():
    # Q/Q_o = 1 - exp(-Bi Fo (V/A_s)/L_c ...): L_c/(V/A_s) is 1, 2 and 3
    Bi, Fo = 1e-3, 100.0
    for function, m in ((_transient.plane_wall_Q_ratio, 1), (_transient.cylinder_Q_ratio, 2),
                        (_transient.sphere_Q_ratio, 3)):
        assert function(Bi, Fo) == pytest.approx(1 - np.exp(-m * Bi * Fo), rel=2e-3)


def test_the_sphere_with_its_surface_held_has_a_closed_form_center():
    Fo = 0.05
    n = np.arange(1, 200)
    expected = 2 * np.sum((-1) ** (n + 1) * np.exp(-n**2 * np.pi**2 * Fo))
    assert _transient.sphere_theta(np.inf, Fo, 0) == pytest.approx(expected, rel=1e-12)


def _cylinder_by_lines(Bi, Fo, nodes=400):
    """The long cylinder's theta(r*) at Fo, by the method of lines: the
    finite-volume form of the heat equation integrated in time"""
    dr = 1 / nodes
    r = (np.arange(nodes) + 0.5) * dr
    faces = np.arange(nodes + 1) * dr

    def rate(_, theta):
        flux = np.zeros(nodes + 1)
        flux[1:-1] = -faces[1:-1] * np.diff(theta) / dr
        # the surface: conduction to it equals convection from it
        surface = theta[-1] / (1 + Bi * dr / 2)
        flux[-1] = faces[-1] * Bi * surface
        return -np.diff(flux) / (r * dr)

    solution = solve_ivp(rate, (0, Fo), np.ones(nodes), method="BDF", rtol=1e-9, atol=1e-11)
    return r, solution.y[:, -1]


def test_the_cylinder_series_matches_a_numerical_solution_early_on():
    # Fo = 0.05, where the one-term solution fails
    r, theta = _cylinder_by_lines(2.0, 0.05)
    series = _transient.cylinder_theta(2.0, 0.05, r)
    assert series == pytest.approx(theta, abs=2e-4)


def test_the_series_take_arrays_and_quantities():
    Fo = np.array([0.1, 0.5, 1.0])
    theta = _transient.plane_wall_theta(1.0, Q(Fo, ""), 0.0)
    assert theta.shape == (3,) and np.all(np.diff(theta) < 0)
    assert _transient.plane_wall_theta(1.0, 0.0, 0.5) == 1.0  # nothing has happened yet


def test_exact_series_agrees_with_one_term_after_fo_0_2():
    given = dict(h=Q(500, "W/m^2/K"), k=Q(10, "W/m/K"), alpha=Q(1e-5, "m^2/s"), t=Q(20, "s"),
                 T_i=Q(500, "K"), T_inf=Q(300, "K"))
    # Bi = 1, Fo = 0.5: zeta_1 from one_term_eigenvalue
    for geometry, size, position in (("plane wall", "L", "x"), ("cylinder", "r_o", "r"), ("sphere", "r_o", "r")):
        where = {size: Q(0.02, "m"), position: Q(0.01, "m")}
        zeta_1 = formulas.one_term_eigenvalue(Bi=1.0, geometry=geometry)
        one_term = formulas.one_term_temperature(zeta_1=zeta_1, geometry=geometry, alpha=given["alpha"],
                                                 t=given["t"], T_i=given["T_i"], T_inf=given["T_inf"], **where)
        exact = formulas.exact_series_temperature(geometry=geometry, **given, **where)
        assert mag(exact, "K") == pytest.approx(mag(one_term, "K"), rel=5e-4)


def test_exact_series_takes_bi_itself_for_a_surface_held_at_t_inf():
    given = dict(alpha=Q(1e-5, "m^2/s"), t=Q(20, "s"), L=Q(0.02, "m"), x=Q(0.02, "m"),
                 T_i=Q(500, "K"), T_inf=Q(300, "K"), geometry="plane wall")
    surface = formulas.exact_series_temperature(Bi=np.inf, **given)
    assert mag(surface, "K") == pytest.approx(300, abs=1e-9)


def test_exact_heat_transfer_approaches_q_o():
    given = dict(h=Q(500, "W/m^2/K"), k=Q(10, "W/m/K"), alpha=Q(1e-5, "m^2/s"), r_o=Q(0.02, "m"),
                 T_i=Q(500, "K"), T_inf=Q(300, "K"), rho=Q(8000, "kg/m^3"), c_p=Q(500, "J/kg/K"),
                 V=Q(1e-3, "m^3"), geometry="sphere")
    Q_t = formulas.exact_series_heat_transfer(**given)  # a function of time
    Q_o = 8000 * 500 * 1e-3 * 200
    assert mag(Q_t(Q(1e5, "s")), "J") == pytest.approx(Q_o, rel=1e-9)
    assert mag(Q_t(Q(0, "s")), "J") == 0


# ------------------------------------------------------- lumped capacitance

SIGMA = 5.670374419e-8


@pytest.mark.parametrize("T_i, T, T_sur", [(800, 400, 300), (300, 900, 1000), (800, 400, 0)])
def test_radiation_only_time_matches_integration(T_i, T, T_sur):
    rho, V, c_p, epsilon, A_s = 2700, 1e-6, 900, 0.8, 6e-4
    expected = quad(lambda x: -rho * V * c_p / (epsilon * SIGMA * A_s * (x**4 - T_sur**4)), T_i, T)[0]
    given = dict(rho=Q(rho, "kg/m^3"), V=Q(V, "m^3"), c_p=Q(c_p, "J/kg/K"), epsilon=epsilon,
                 A_s=Q(A_s, "m^2"), T_i=Q(T_i, "K"), T=Q(T, "K"))
    if T_sur:
        given["T_sur"] = Q(T_sur, "K")  # the value given decides the surroundings
    else:
        given["surroundings"] = "deep space"  # no value decides it
    t = formulas.lumped_radiation_time(**given)
    assert mag(t, "s") == pytest.approx(expected, rel=1e-9)


def test_radiation_only_temperature_at_a_time():
    given = dict(rho=Q(2700, "kg/m^3"), V=Q(1e-6, "m^3"), c_p=Q(900, "J/kg/K"), epsilon=0.8,
                 A_s=Q(6e-4, "m^2"), T_i=Q(800, "K"), T_sur=Q(300, "K"))
    T = formulas.lumped_radiation_time.evaluate("T", t=Q(486.0723, "s"), bounds=(Q(300, "K"), Q(800, "K")), **given)
    assert mag(T, "K") == pytest.approx(400, rel=1e-6)


def test_general_lumped_matches_integration():
    rho, V, c_p, h, A_sc, A_sh, q_s, E_g = 8000, 1e-6, 500, 100, 6e-4, 2e-4, 5000, 0.5

    def rate(_, T):
        return (q_s * A_sh + E_g - h * A_sc * (T - 290)) / (rho * V * c_p)

    expected = solve_ivp(rate, (0, 60), [350], rtol=1e-12, atol=1e-12).y[0, -1]
    T = formulas.general_lumped_temperature(
        rho=Q(rho, "kg/m^3"), V=Q(V, "m^3"), c_p=Q(c_p, "J/kg/K"), h=Q(h, "W/m^2/K"), A_sc=Q(A_sc, "m^2"),
        A_sh=Q(A_sh, "m^2"), q_s=Q(q_s, "W/m^2"), Edot_g=Q(E_g, "W"), T_i=Q(350, "K"), T_inf=Q(290, "K"),
        t=Q(60, "s"))
    assert mag(T, "K") == pytest.approx(expected, rel=1e-9)


def test_general_lumped_without_heating_is_the_lumped_capacitance():
    given = dict(rho=Q(8000, "kg/m^3"), V=Q(1e-6, "m^3"), c_p=Q(500, "J/kg/K"), h=Q(100, "W/m^2/K"),
                 T_i=Q(500, "K"), T_inf=Q(300, "K"), t=Q(60, "s"))
    general = formulas.general_lumped_temperature(A_sc=Q(6e-4, "m^2"), **given)
    plain = formulas.lumped_capacitance_temperature(A_s=Q(6e-4, "m^2"), **given)
    assert mag(general, "K") == pytest.approx(mag(plain, "K"), rel=1e-12)


@pytest.mark.parametrize("n", [0.25, 1 / 3, 2.0])
def test_variable_h_matches_integration(n):
    rho, V, c_p, A_s, h_i = 2700, 1e-4, 900, 0.0132, 10

    def rate(_, T):
        theta = T - 300
        return -h_i * (theta / 200) ** n * A_s * theta / (rho * V * c_p)

    expected = solve_ivp(rate, (0, 600), [500], rtol=1e-12, atol=1e-12).y[0, -1]
    T = formulas.variable_h_lumped_temperature(
        rho=Q(rho, "kg/m^3"), V=Q(V, "m^3"), c_p=Q(c_p, "J/kg/K"), A_s=Q(A_s, "m^2"), h_i=Q(h_i, "W/m^2/K"),
        n=n, T_i=Q(500, "K"), T_inf=Q(300, "K"), t=Q(600, "s"))
    assert mag(T, "K") == pytest.approx(expected, rel=1e-8)


# ------------------------------------------------------- Table 5.2

def _exact_q_star(surface, shape, Fo):
    """Table 5.2's exact interior solutions, summed here independently"""
    n = np.arange(1, 4001)
    if surface == "constant temperature":
        zeta = {"plane wall": (n - 0.5) * np.pi, "cylinder": special.jn_zeros(0, n.size),
                "sphere": n * np.pi}[shape]
        return 2 * np.sum(np.exp(-zeta**2 * Fo))
    if shape == "plane wall":
        zeta, a, b = n * np.pi, 1, 1 / 3
    elif shape == "cylinder":
        zeta, a, b = special.jn_zeros(1, n.size), 2, 1 / 4
    else:
        # tan(zeta) = zeta: a root just below each (n + 1/2) pi
        from scipy.optimize import brentq
        zeta = np.array([brentq(lambda z: np.sin(z) - z * np.cos(z), (k + 0.0001) * np.pi, (k + 0.5) * np.pi - 1e-12)
                         for k in range(1, 400)])
        a, b = 3, 1 / 5
    return 1 / (a * Fo + b - 2 * np.sum(np.exp(-zeta**2 * Fo) / zeta**2))


# Table 5.2's largest errors of its approximations, in percent
MAX_ERROR = {("constant temperature", "plane wall"): 1.7, ("constant temperature", "cylinder"): 0.8,
             ("constant temperature", "sphere"): 6.3, ("constant heat flux", "plane wall"): 5.3,
             ("constant heat flux", "cylinder"): 2.1, ("constant heat flux", "sphere"): 4.5}


@pytest.mark.parametrize("surface, geometry", list(MAX_ERROR))
def test_table_5_2_approximations_are_within_their_stated_error(surface, geometry):
    # this also checks every coefficient of the table as written
    k, L_c, T_i = 1.0, 0.01, 300.0
    worst = 0
    for Fo in np.geomspace(1e-3, 5, 60):
        t = Fo * L_c**2 / 1e-6
        given = dict(k=Q(k, "W/m/K"), alpha=Q(1e-6, "m^2/s"), t=Q(t, "s"), L_c=Q(L_c, "m"), T_i=Q(T_i, "K"),
                     surface=surface, geometry=geometry)
        exact = _exact_q_star(surface, geometry, Fo)
        if surface == "constant temperature":
            q_star = mag(formulas.transient_surface_heat_flux(T_s=Q(T_i + 50, "K"), **given), "W/m^2") * L_c / (k * 50)
        else:
            T_s = mag(formulas.transient_surface_heat_flux.evaluate("T_s", q_s=Q(1000, "W/m^2"), **given), "K")
            q_star = 1000 * L_c / (k * (T_s - T_i))
        worst = max(worst, abs(q_star / exact - 1) * 100)
    assert worst <= MAX_ERROR[surface, geometry] + 0.15


def test_table_5_2_semi_infinite_is_the_semi_infinite_surface_flux():
    given = dict(k=Q(1, "W/m/K"), alpha=Q(1e-6, "m^2/s"), t=Q(1, "s"), T_s=Q(323.15, "K"), T_i=Q(293.15, "K"))
    q = formulas.transient_surface_heat_flux(L_c=Q(1, "m"), surface="constant temperature",
                                             geometry="semi-infinite solid", **given)
    assert mag(q, "W/m^2") == pytest.approx(mag(formulas.semi_infinite_surface_heat_flux(**given), "W/m^2"))


def test_table_5_2_sphere_in_a_medium_reaches_its_steady_rate():
    # q* -> 1 for a sphere in an infinite medium, either boundary condition
    given = dict(k=Q(1, "W/m/K"), alpha=Q(1e-6, "m^2/s"), t=Q(1e8, "s"), L_c=Q(0.01, "m"), T_i=Q(300, "K"),
                 geometry="sphere in a medium")
    q = formulas.transient_surface_heat_flux(T_s=Q(350, "K"), surface="constant temperature", **given)
    assert mag(q, "W/m^2") * 0.01 / 50 == pytest.approx(1, rel=1e-3)
    T_s = formulas.transient_surface_heat_flux.evaluate("T_s", q_s=Q(5000, "W/m^2"), surface="constant heat flux",
                                                        **given)
    assert 5000 * 0.01 / (mag(T_s, "K") - 300) == pytest.approx(1, rel=2e-2)


def test_table_5_2_picks_each_elements_case_across_fo_0_2():
    t = Q(np.array([10, 100, 5000]), "s")  # Fo = 0.1, 1, 50
    q = formulas.transient_surface_heat_flux(k=Q(1, "W/m/K"), alpha=Q(1e-6, "m^2/s"), t=t, L_c=Q(0.01, "m"),
                                             T_s=Q(350, "K"), T_i=Q(300, "K"), surface="constant temperature",
                                             geometry="sphere")
    q_star = mag(q, "W/m^2") * 0.01 / 50
    assert q_star[0] == pytest.approx(1 / np.sqrt(np.pi * 0.1) - 1)
    assert q_star[1] == pytest.approx(2 * np.exp(-np.pi**2))


def test_table_5_2_finds_the_time_through_its_cases():
    # solving for t, the case is chosen by the Fo the root gives
    given = dict(k=Q(1, "W/m/K"), alpha=Q(1e-6, "m^2/s"), L_c=Q(0.01, "m"), T_s=Q(350, "K"), T_i=Q(300, "K"),
                 q_s=Q(1000, "W/m^2"), surface="constant temperature", geometry="plane wall")
    t = formulas.transient_surface_heat_flux.evaluate("t", **given)
    Fo = mag(t, "s") * 1e-6 / 1e-4
    assert Fo >= 0.2 and 2 * np.exp(-(np.pi / 2) ** 2 * Fo) == pytest.approx(1000 * 0.01 / 50)


# ------------------------------------------------------- product solutions

PRODUCT = dict(h=Q(500, "W/m^2/K"), k=Q(10, "W/m/K"), alpha=Q(1e-5, "m^2/s"), t=Q(20, "s"),
               T_i=Q(500, "K"), T_inf=Q(300, "K"))


def test_a_short_cylinder_is_the_product_of_one_term_solutions_late():
    # Bi = 1 both ways, Fo = 0.5: one-term centers multiply
    T = formulas.product_solution_temperature(r_o=Q(0.02, "m"), r=Q(0, "m"), L_1=Q(0.02, "m"), x_1=Q(0, "m"),
                                              geometry="short cylinder", **PRODUCT)
    zw, zc = 0.860334, 1.255784
    Cw = 4 * np.sin(zw) / (2 * zw + np.sin(2 * zw))
    Cc = 2 / zc * special.j1(zc) / (special.j0(zc) ** 2 + special.j1(zc) ** 2)
    one_term = 300 + 200 * Cw * np.exp(-zw**2 * 0.5) * Cc * np.exp(-zc**2 * 0.5)
    assert mag(T, "K") == pytest.approx(one_term, rel=5e-4)


def test_far_from_its_end_a_semi_infinite_plate_is_a_plane_wall():
    plate = formulas.product_solution_temperature(L_1=Q(0.02, "m"), x_1=Q(0.01, "m"), x_s=Q(1, "m"),
                                                  geometry="semi-infinite plate", **PRODUCT)
    wall = formulas.exact_series_temperature(L=Q(0.02, "m"), x=Q(0.01, "m"), geometry="plane wall", **PRODUCT)
    assert mag(plate, "K") == pytest.approx(mag(wall, "K"), rel=1e-12)


def test_a_cube_center_is_the_wall_center_cubed():
    cube = formulas.product_solution_temperature(
        L_1=Q(0.02, "m"), x_1=Q(0, "m"), L_2=Q(0.02, "m"), x_2=Q(0, "m"), L_3=Q(0.02, "m"), x_3=Q(0, "m"),
        geometry="rectangular parallelepiped", **PRODUCT)
    wall = formulas.exact_series_temperature(L=Q(0.02, "m"), x=Q(0, "m"), geometry="plane wall", **PRODUCT)
    theta = (mag(wall, "K") - 300) / 200
    assert mag(cube, "K") == pytest.approx(300 + 200 * theta**3, rel=1e-12)


# ------------------------------------------------------- periodic heating

def test_periodic_heating_flux_is_fouriers_law_of_its_temperature():
    omega = 2 * np.pi / 86400
    given = dict(T_i=Q(283.15, "K"), Delta_T=Q(10, "K"), omega=Q(omega, "rad/s"), alpha=Q(5e-7, "m^2/s"))
    t = Q(np.linspace(0, 86400, 7), "s")
    T = formulas.periodic_heating_temperature(x=Q(0.1, "m"), **given)  # a function of time
    surface = mag(formulas.periodic_heating_temperature(x=Q(0, "m"), t=t, **given), "K")
    assert surface == pytest.approx(283.15 + 10 * np.sin(omega * t.magnitude))
    dx = 1e-5
    deeper = mag(formulas.periodic_heating_temperature(x=Q(dx, "m"), t=t, **given), "K")
    q = formulas.periodic_heating_surface_heat_flux(k=Q(1, "W/m/K"), t=t, Delta_T=given["Delta_T"],
                                                    omega=given["omega"], alpha=given["alpha"])
    assert mag(q, "W/m^2") == pytest.approx(-(deeper - surface) / dx, rel=2e-3, abs=0.2)
    assert callable(T)


# ------------------------------------------------------- finite differences

NODES = {
    "interior": dict(T_above=310, T_below=300, T_right=320, T_left=290),
    "internal corner, convection": dict(T_above=310, T_below=300, T_right=320, T_left=290, h=100, T_inf=250),
    "plane surface, convection": dict(T_above=310, T_below=300, T_left=290, h=100, T_inf=250),
    "external corner, convection": dict(T_below=300, T_left=290, h=100, T_inf=250),
    "plane surface, heat flux": dict(T_above=310, T_below=300, T_left=290, q_s=2000),
}
UNITS = {"h": "W/m^2/K", "q_s": "W/m^2"}


def _given(node):
    return {k: Q(v, UNITS.get(k, "K")) for k, v in NODES[node].items()}


@pytest.mark.parametrize("node", list(NODES))
@pytest.mark.parametrize("method", ["explicit", "implicit"])
def test_a_node_at_its_steady_temperature_stays_there(node, method):
    # the transient equations hold Table 4.2's steady solution: a check on
    # every coefficient against the steady node formula
    common = dict(k=Q(10, "W/m/K"), Delta_x=Q(0.01, "m"))
    steady = formulas.finite_difference_node(node=node, **{k: v for k, v in common.items() if k != "alpha"},
                                             **_given(node))
    T_next = formulas.finite_difference_node_transient(T_mn=steady, node=node, method=method, alpha=Q(1e-5, "m^2/s"),
                                                       Delta_t=Q(0.5, "s"), **common, **_given(node))
    assert mag(T_next, "K") == pytest.approx(mag(steady, "K"), rel=1e-12)


@pytest.mark.parametrize("node", list(NODES))
def test_explicit_and_implicit_agree_for_a_small_step(node):
    common = dict(k=Q(10, "W/m/K"), Delta_x=Q(0.01, "m"), alpha=Q(1e-5, "m^2/s"), T_mn=Q(330, "K"))
    change = {}
    for method in ("explicit", "implicit"):
        T_next = formulas.finite_difference_node_transient(node=node, method=method, Delta_t=Q(1e-4, "s"), **common,
                                                           **_given(node))
        change[method] = mag(T_next, "K") - 330
    assert change["implicit"] == pytest.approx(change["explicit"], rel=1e-3)


def test_a_convection_node_needs_the_fluid_temperature():
    with pytest.raises(TypeError, match="T_inf"):
        formulas.finite_difference_node_transient(
            T_mn=Q(330, "K"), T_left=Q(300, "K"), T_below=Q(300, "K"), h=Q(100, "W/m^2/K"), k=Q(10, "W/m/K"),
            alpha=Q(1e-5, "m^2/s"), Delta_x=Q(0.01, "m"), Delta_t=Q(1, "s"), node="external corner, convection",
            method="explicit")


# ------------------------------------------------------- shown and copied

def test_textbooks_number_the_transient_formulas():
    params["formulas.textbooks"] = ["bergman7"]
    assert "Eqs. (5.18), (5.19)" in formulas.lumped_radiation_time.source
    assert "Table 5.2" in formulas.transient_surface_heat_flux.source
    assert "Eq. (5.72)" in formulas.periodic_heating_temperature.source
    params["formulas.textbooks"] = ["bergman8"]
    assert "(5.100)" in formulas.finite_difference_node_transient.source
    params["formulas.textbooks"] = ()
    assert "Bergman" not in formulas.exact_series_temperature.source


def test_a_series_formula_in_showcalc(monkeypatch):
    from kilojoule._showcalc import unknowns
    from kilojoule.display import Calculations

    unknowns.reset()
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    source = textwrap.dedent("""\
        T_c = kj.formulas.exact_series_temperature(h=qty(500, 'W/m^2/K'), k=qty(10, 'W/m/K'), alpha=qty(1e-5, 'm^2/s'), t=qty(20, 's'), L=qty(20, 'mm'), x=qty(0, 'mm'), T_i=qty(500, 'K'), T_inf=qty(300, 'K'), geometry='plane wall')
        """)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = Calculations(namespace=namespace, input_string=source).cell_output
    finally:
        unknowns.reset()
    assert "\\theta^*_{\\mathrm{wall}}" in output
    assert mag(namespace["T_c"], "K") == pytest.approx(454.51, abs=0.01)
    # not star-exported: a notebook's own theta names stay its own
    assert "plane_wall_theta" not in namespace


def test_copied_series_code_runs_without_kilojoule():
    code = formulas.product_solution_temperature.code(geometry="short cylinder")
    assert code.count("def _eigenvalues") == 1  # shared by both series, written once
    values = dict(h=500.0, k=10.0, alpha=1e-5, t=20.0, r_o=0.02, r=0.0, L_1=0.02, x_1=0.0, T_i=500.0, T_inf=300.0)
    namespace = dict(values)
    exec(code, namespace)
    expected = formulas.product_solution_temperature(geometry="short cylinder",
                                                     **{k: Q(v, formulas.product_solution_temperature.symbols[k].units)
                                                        for k, v in values.items()})
    assert float(namespace["T"]) == pytest.approx(mag(expected, "K"), rel=1e-9)
    assert not re.search(r"\bkilojoule\b", code.split("# Units")[1])


def test_the_heat_ratios_brackets_stay_in_their_cases():
    # a name written with brackets of its own: \left(Q/Q_o\right)_{wall}
    shown = formulas.exact_series_heat_transfer.markdown()
    assert r"$Q/Q_o = \left(Q/Q_o\right)_{\mathrm{wall}}\left( \mathrm{Bi}, \mathrm{Fo} \right)$" in shown


def test_a_choice_named_with_a_symbol_is_escaped_in_its_cases():
    assert r"\text{surroundings = at T\_sur}" in formulas.lumped_radiation_time.markdown()
