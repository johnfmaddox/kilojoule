# -*- coding: utf-8 -*-
"""Tests for kj.conduction.Grid: two-dimensional conduction by finite
differences. Its node equations are Bergman's Table 4.2 (checked against
kj.formulas.finite_difference_node); its heat rates balance; its transient
methods are the explicit and implicit ones of Section 5.10."""

import math
import warnings

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity, formulas

Q = Quantity
DX = Q(10, "mm")
K = Q(2, "W/m/K")
H = Q(50, "W/m^2/K")
T_INF = Q(300, "K")


def _at(x0, y0):
    """A where= picking the node at (x0, y0), in mm"""
    return lambda x, y: np.isclose(x.to("mm").magnitude, x0) & np.isclose(y.to("mm").magnitude, y0)


def _hold(grid, temperatures):
    """Fix each node (x mm, y mm) -> T K"""
    for (x0, y0), T in temperatures.items():
        grid.fix(Q(T, "K"), _at(x0, y0))


def _node(grid, x0, y0):
    i = int(round(x0 / 10))
    j = int(round(y0 / 10))
    return grid.T[j, i].to("K").magnitude


def test_the_chimney_of_example_2_11a():
    W_o, W_i = Q(600, "mm"), Q(200, "mm")
    rates = []
    for dx in (50, 25):
        grid = kj.conduction.Grid(width=W_o, height=W_o, dx=Q(dx, "mm"), k=Q(1, "W/m/K"))
        grid.remove(lambda x, y: (abs(x - W_o / 2) < W_i / 2) & (abs(y - W_o / 2) < W_i / 2))
        flue = grid.fix(Q(250, "degC"), "inside")
        outside = grid.fix(Q(40, "degC"), "outside")
        grid.solve()
        assert flue.heat_rate.to("W/m").magnitude == pytest.approx(-outside.heat_rate.to("W/m").magnitude)
        rates.append(flue.heat_rate.to("W/m").magnitude)
    # the values the hand-built A T = b of the example gives
    assert rates == [pytest.approx(1353.9, abs=0.05), pytest.approx(1324.1, abs=0.05)]
    assert grid.unknown_count == 448
    assert grid.T.units == Q(1, "degC").units


def test_an_interior_node_is_its_neighbors_average():
    grid = kj.conduction.Grid(width=Q(20, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    around = {(x, y): 300 + x + 2 * y for x in (0, 10, 20) for y in (0, 10, 20) if (x, y) != (10, 10)}
    _hold(grid, around)
    grid.solve()
    expected = formulas.finite_difference_node(node="interior", T_above=Q(around[10, 20], "K"),
                                               T_below=Q(around[10, 0], "K"), T_left=Q(around[0, 10], "K"),
                                               T_right=Q(around[20, 10], "K"))
    assert _node(grid, 10, 10) == pytest.approx(expected.to("K").magnitude)


def test_a_plane_surface_with_convection():
    # the node at the middle of the right side
    grid = kj.conduction.Grid(width=Q(20, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    held = {(10, 10): 400, (20, 20): 380, (20, 0): 360}
    _hold(grid, held)
    grid.fix(Q(390, "K"), lambda x, y: x < Q(15, "mm"))  # the rest of the material, around
    grid.convection(H, T_INF, "right")
    grid.solve()
    expected = formulas.finite_difference_node(
        node="plane surface, convection", T_left=Q(390, "K"), T_above=Q(380, "K"), T_below=Q(360, "K"),
        T_inf=T_INF, h=H, Delta_x=DX, k=K)
    assert _node(grid, 20, 10) == pytest.approx(expected.to("K").magnitude)


def test_an_internal_corner_with_convection():
    # the lower right element taken away: fluid there, at the center node's lower right
    grid = kj.conduction.Grid(width=Q(20, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    grid.remove(lambda x, y: (x > Q(10, "mm")) & (y < Q(10, "mm")))
    temperatures = {(0, 10): 410, (10, 20): 420, (20, 10): 380, (10, 0): 370}
    _hold(grid, temperatures)
    grid.fix(Q(400, "K"), lambda x, y: (x < Q(5, "mm")) | (y > Q(15, "mm")))  # held corners
    _hold(grid, temperatures)  # given last, these win
    grid.convection(H, T_INF, "inside")
    grid.solve()
    expected = formulas.finite_difference_node(
        node="internal corner, convection", T_left=Q(410, "K"), T_above=Q(420, "K"), T_right=Q(380, "K"),
        T_below=Q(370, "K"), T_inf=T_INF, h=H, Delta_x=DX, k=K)
    assert _node(grid, 10, 10) == pytest.approx(expected.to("K").magnitude)


def test_an_external_corner_with_convection():
    grid = kj.conduction.Grid(width=DX, height=DX, dx=DX, k=K)
    _hold(grid, {(0, 10): 390, (10, 0): 370, (0, 0): 380})
    grid.convection(H, T_INF, ["top", "right"])
    grid.solve()
    expected = formulas.finite_difference_node(
        node="external corner, convection", T_left=Q(390, "K"), T_below=Q(370, "K"), T_inf=T_INF, h=H,
        Delta_x=DX, k=K)
    assert _node(grid, 10, 10) == pytest.approx(expected.to("K").magnitude)


def test_a_plane_surface_with_heat_flux():
    grid = kj.conduction.Grid(width=Q(20, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    grid.fix(Q(390, "K"), lambda x, y: x < Q(15, "mm"))
    _hold(grid, {(20, 20): 380, (20, 0): 360})
    grid.heat_flux(Q(2000, "W/m^2"), "right")
    grid.solve()
    expected = formulas.finite_difference_node(
        node="plane surface, heat flux", T_left=Q(390, "K"), T_above=Q(380, "K"), T_below=Q(360, "K"),
        q_s=Q(2000, "W/m^2"), Delta_x=DX, k=K)
    assert _node(grid, 20, 10) == pytest.approx(expected.to("K").magnitude)


def test_a_plane_wall_is_linear_and_its_heat_rate_is_k_A_dT_over_L():
    grid = kj.conduction.Grid(width=Q(100, "mm"), height=Q(50, "mm"), dx=DX, k=K)
    hot = grid.fix(Q(400, "K"), "left")
    cold = grid.fix(Q(300, "K"), "right")
    T = grid.solve().to("K").magnitude
    assert np.allclose(T, 400 - 1000 * grid.x.to("m").magnitude)
    assert hot.heat_rate.to("W/m").magnitude == pytest.approx(2 * 0.05 * 100 / 0.1)
    assert cold.heat_rate.to("W/m").magnitude == pytest.approx(-100)


def test_generation_comes_out_through_the_surfaces():
    grid = kj.conduction.Grid(width=Q(40, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    grid.generation(Q(1e6, "W/m^3"))
    left = grid.fix(Q(300, "K"), "left")
    air = grid.convection(H, T_INF, ["right", "top"])
    grid.solve()
    generated = 1e6 * 0.04 * 0.02
    assert (left.heat_rate + air.heat_rate).to("W/m").magnitude == pytest.approx(-generated)
    assert grid.heat_rate("left").to("W/m").magnitude == pytest.approx(left.heat_rate.to("W/m").magnitude)


def test_a_second_material():
    # two layers in series: the interface temperature follows their resistances
    grid = kj.conduction.Grid(width=Q(40, "mm"), height=DX, dx=DX, k=K)
    grid.material(lambda x, y: x > Q(20, "mm"), k=Q(6, "W/m/K"))
    grid.fix(Q(400, "K"), "left")
    grid.fix(Q(300, "K"), "right")
    grid.solve()
    # R = 0.02/2 + 0.02/6: the interface at 400 - 100*(0.01/(0.01 + 0.02/6))
    assert _node(grid, 20, 0) == pytest.approx(400 - 100 * 0.01 / (0.01 + 0.02 / 6))


# --------------------------------------------------------------- transient

def _slab(dx_mm=2.5, L_mm=10):
    """Example 2.11b's pizza stone: a slab one element high, so one-dimensional"""
    grid = kj.conduction.Grid(width=Q(L_mm, "mm"), height=Q(dx_mm, "mm"), dx=Q(dx_mm, "mm"), k=Q(1.5, "W/m/K"),
                              rho=Q(2000, "kg/m^3"), c_p=Q(0.85, "kJ/kg/K"))
    grid.convection(Q(35, "W/m^2/K"), Q(260, "degC"), "right")
    return grid


def _explicit_1d(dt, steps, M=4, dx=2.5e-3):
    """The pizza stone's explicit equations, as Example 2.11b writes them"""
    alpha = 1.5 / (2000 * 850)
    Fo, B = alpha * dt / dx**2, 35 * dx / 1.5
    T = np.full(M + 1, 20.0)
    for _ in range(steps):
        new = T.copy()
        new[0] = T[0] + 2 * Fo * (T[1] - T[0])
        new[1:M] = Fo * (T[0:M - 1] + T[2:M + 1]) + (1 - 2 * Fo) * T[1:M]
        new[M] = 2 * Fo * (T[M - 1] + B * 260) + (1 - 2 * Fo - 2 * B * Fo) * T[M]
        T = new
    return T


def test_explicit_steps_are_the_textbook_equations():
    # one element high, the slab is two rows of nodes: the link between them
    # makes its explicit limit stricter than the one-dimensional 3.6 s
    result = _slab().transient(Q(20, "degC"), dt=Q(1.5, "s"), t_end=Q(600, "s"), method="explicit")
    assert result.t[-1].to("s").magnitude == pytest.approx(600)
    assert np.allclose(result.T[-1][0].to("degC").magnitude, _explicit_1d(1.5, 400))
    assert result.T.units == Q(1, "degC").units
    assert result.at(0, 0)[0].to("degC").magnitude == pytest.approx(20)


def test_implicit_approaches_explicit_with_small_steps():
    explicit = _slab().transient(Q(20, "degC"), dt=Q(0.2, "s"), t_end=Q(900, "s"), method="explicit")
    implicit = _slab().transient(Q(20, "degC"), dt=Q(0.2, "s"), t_end=Q(900, "s"), method="implicit")
    assert np.allclose(explicit.T[-1].to("K").magnitude, implicit.T[-1].to("K").magnitude, atol=0.05)


def test_an_unstable_time_step_warns():
    grid = _slab()
    # the surface node's capacity over its conductances: rho c dx^2/4 / (k/2 + k/2 + h dx/2)
    C = 2000 * 850 * 2.5e-3**2 / 4
    assert grid.dt_max.to("s").magnitude == pytest.approx(C / (1.5 + 35 * 2.5e-3 / 2))
    with pytest.warns(RuntimeWarning, match="above the explicit method's limit"):
        grid.transient(Q(20, "degC"), dt=10 * grid.dt_max, t_end=Q(60, "s"), method="explicit")


def test_a_long_transient_reaches_the_steady_state():
    grid = kj.conduction.Grid(width=Q(40, "mm"), height=Q(20, "mm"), dx=DX, k=K, rho=Q(2000, "kg/m^3"),
                              c_p=Q(800, "J/kg/K"))
    grid.fix(Q(400, "K"), "left")
    grid.convection(H, T_INF, "right")
    steady = grid.solve().to("K").magnitude
    late = grid.transient(Q(300, "K"), dt=Q(60, "s"), t_end=Q(20, "h")).T[-1].to("K").magnitude
    assert np.allclose(late, steady, atol=1e-6)


# ------------------------------------------------------------------ errors

def test_sizes_must_be_whole_numbers_of_dx():
    with pytest.raises(ValueError, match="whole number of dx"):
        kj.conduction.Grid(width=Q(25, "mm"), height=Q(20, "mm"), dx=DX, k=K)


def test_a_side_is_named_or_a_function():
    grid = kj.conduction.Grid(width=Q(20, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    grid.fix(Q(300, "K"), "lft")
    with pytest.raises(ValueError, match="isn't a side"):
        grid.solve()


def test_a_transient_needs_rho_and_c_p():
    grid = kj.conduction.Grid(width=Q(20, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    grid.fix(Q(300, "K"), "left")
    with pytest.raises(ValueError, match="needs rho and c_p"):
        grid.transient(Q(300, "K"), dt=Q(1, "s"), t_end=Q(2, "s"))


def test_results_need_a_solve():
    grid = kj.conduction.Grid(width=Q(20, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    with pytest.raises(ValueError, match="not solved yet"):
        grid.T


def test_plot_draws_contours():
    import matplotlib

    matplotlib.use("Agg")
    grid = kj.conduction.Grid(width=Q(40, "mm"), height=Q(20, "mm"), dx=DX, k=K)
    grid.fix(Q(400, "K"), "left")
    grid.fix(Q(300, "K"), "right")
    grid.solve()
    ax = grid.plot()
    assert ax.get_xlabel() == "$x$ (mm)"
