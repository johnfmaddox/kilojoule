# -*- coding: utf-8 -*-
"""Tests for the one-dimensional conduction formulas: walls and thermal
resistances, heat generation, lumped capacitance and the one-term
solutions, checked against Bergman's tables and examples and the full
series; and an option the values given decide"""

import math

import numpy as np
import pytest

from kilojoule import Quantity, formulas, params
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


# ------------------------------------------------------- walls, resistances

def test_the_wall_resistances_of_the_three_geometries():
    k = Q(2, "W/m/K")
    plane = formulas.wall_conduction_resistance(L=Q(0.1, "m"), k=k, A=Q(5, "m^2"), geometry="plane wall")
    assert plane.to("K/W").magnitude == pytest.approx(0.01)
    cylinder = formulas.wall_conduction_resistance(r_1=Q(0.05, "m"), r_2=Q(0.1, "m"), L=Q(3, "m"), k=k,
                                                   geometry="cylindrical wall")
    assert cylinder.to("K/W").magnitude == pytest.approx(math.log(2) / (2 * math.pi * 3 * 2))
    sphere = formulas.wall_conduction_resistance(r_1=Q(0.05, "m"), r_2=Q(0.1, "m"), k=k,
                                                 geometry="spherical wall")
    assert sphere.to("K/W").magnitude == pytest.approx((1 / 0.05 - 1 / 0.1) / (4 * math.pi * 2))


def test_resistances_in_series_give_the_heat_rate():
    R = formulas.wall_conduction_resistance(L=Q(0.1, "m"), k=Q(2, "W/m/K"), A=Q(5, "m^2"),
                                            geometry="plane wall")
    R += formulas.convection_resistance(h=Q(10, "W/m^2/K"), A_s=Q(5, "m^2"))
    q = formulas.resistance_heat_rate(T_1=Q(100, "degC"), T_2=Q(20, "degC"), R_tot=R)
    assert q.to("W").magnitude == pytest.approx(80 / 0.03)


def test_the_critical_insulation_radius_of_Bergman_Example_3_5():
    # Bergman Example 3.5: k = 0.055 W/m K, h = 5 W/m^2 K, r_cr = 11 mm
    r = formulas.critical_insulation_radius(k=Q(0.055, "W/m/K"), h=Q(5, "W/m^2/K"),
                                            geometry="cylindrical wall")
    assert r.to("mm").magnitude == pytest.approx(11)


def test_a_wall_temperature_is_a_function_of_position_when_x_is_left_out():
    T = formulas.plane_wall_temperature(T_1=Q(400, "K"), T_2=Q(300, "K"), L=Q(0.1, "m"))
    assert callable(T)
    assert T(Q([0, 50, 100], "mm")).to("K").magnitude == pytest.approx([400, 350, 300])


# ------------------------------------------------------- generation

def test_the_surfaces_option_is_decided_by_the_temperatures_given():
    given = dict(q_dot=Q(1e6, "W/m^3"), L=Q(0.01, "m"), k=Q(20, "W/m/K"))
    T = formulas.plane_wall_generation_temperature(**given, T_s=Q(100, "degC"))
    assert T(Q([0, 5, 10], "mm")).to("K").magnitude == pytest.approx([375.65, 375.025, 373.15])
    T = formulas.plane_wall_generation_temperature(**given, T_s1=Q(300, "K"), T_s2=Q(320, "K"),
                                                   x=Q(5, "mm"))
    assert T.to("K").magnitude == pytest.approx(316.875)
    with pytest.raises(TypeError, match="say which surfaces applies"):
        formulas.plane_wall_generation_temperature(**given, x=Q(5, "mm"))


def test_an_option_no_symbol_of_its_own_decides_is_still_asked_for():
    # r_1 and r_2 are a cylinder's and a sphere's alike
    with pytest.raises(TypeError, match="say which geometry applies"):
        formulas.wall_conduction_resistance(r_1=Q(0.05, "m"), r_2=Q(0.1, "m"), L=Q(3, "m"),
                                            k=Q(2, "W/m/K"))


def test_the_center_of_a_generating_cylinder_and_its_surface():
    # Bergman Eq. (3.60): T_s = T_inf + q_dot r_o/(2h); Eq. (3.58) at r = 0
    q_dot, r_o, k, h = Q(5e6, "W/m^3"), Q(0.01, "m"), Q(15, "W/m/K"), Q(1000, "W/m^2/K")
    T_s = formulas.generation_surface_temperature(T_inf=Q(300, "K"), q_dot=q_dot, r_o=r_o, h=h,
                                                  geometry="cylinder")
    assert T_s.to("K").magnitude == pytest.approx(325)
    T_0 = formulas.radial_generation_temperature(q_dot=q_dot, r_o=r_o, k=k, T_s=T_s, r=Q(0, "m"),
                                                 geometry="cylinder")
    assert T_0.to("K").magnitude == pytest.approx(325 + 5e6 * 1e-4 / 60)


# ------------------------------------------------------- lumped capacitance

LUMP = dict(T_i=Q(25, "degC"), T_inf=Q(200, "degC"), h=Q(50, "W/m^2/K"), A_s=Q(0.01, "m^2"),
            rho=Q(8000, "kg/m^3"), V=Q(1e-5, "m^3"), c_p=Q(500, "J/kg/K"))  # tau = 80 s


def test_the_lumped_temperature_is_a_function_of_time():
    T = formulas.lumped_capacitance_temperature(**LUMP)
    expected = [200 - 175 * math.exp(-t / 80) for t in (0, 60, 600)]
    assert T(Q([0, 60, 600], "s")).to("degC").magnitude == pytest.approx(expected)


def test_the_time_a_lump_takes_to_reach_a_temperature():
    t = formulas.lumped_capacitance_temperature.evaluate("t", T=Q(150, "degC"), **LUMP)
    assert t.to("s").magnitude == pytest.approx(80 * math.log(175 / 50))


def test_the_lumped_heat_transfer_tends_to_the_whole_change():
    Q_inf = formulas.lumped_capacitance_heat_transfer(**{k: v for k, v in LUMP.items()
                                                         if k not in ("T_i", "T_inf")},
                                                      T_i=LUMP["T_i"], T_inf=LUMP["T_inf"],
                                                      t=Q(1e4, "s"))
    assert abs(Q_inf.to("J").magnitude) == pytest.approx(8000 * 1e-5 * 500 * 175)


# ------------------------------------------------------- one-term solutions

# Bergman Table 5.1: zeta_1 and C_1 for Bi = 0.01, 1, 10, 100
TABLE_5_1 = {
    "plane wall": [(0.01, 0.0998, 1.0017), (1, 0.8603, 1.1191), (10, 1.4289, 1.2620),
                   (100, 1.5552, 1.2731)],
    "cylinder": [(0.01, 0.1412, 1.0025), (1, 1.2558, 1.2071), (10, 2.1795, 1.5677),
                 (100, 2.3809, 1.6015)],
    "sphere": [(0.01, 0.1730, 1.0030), (1, 1.5708, 1.2732), (10, 2.8363, 1.9249),
               (100, 3.1102, 1.9990)],
}


@pytest.mark.parametrize("geometry", list(TABLE_5_1))
def test_the_eigenvalues_and_coefficients_of_Table_5_1(geometry):
    size = {"L": Q(0.02, "m")} if geometry == "plane wall" else {"r_o": Q(0.02, "m")}
    for Bi, zeta, C in TABLE_5_1[geometry]:
        z = formulas.one_term_eigenvalue(Bi=Bi, geometry=geometry)
        assert z.magnitude == pytest.approx(zeta, abs=1e-4)
        # theta_o = C_1 exp(-zeta^2 Fo); at Fo = 0, C_1
        T_o = formulas.one_term_center_temperature(zeta_1=z, alpha=Q(1e-5, "m^2/s"), t=Q(1e-12, "s"),
                                                   T_i=Q(1, "K"), T_inf=Q(0, "K"), geometry=geometry,
                                                   **size)
        assert T_o.to("K").magnitude == pytest.approx(C, abs=1e-4)


def test_the_eigenvalue_stays_below_its_limit_for_a_very_large_Biot_number():
    limits = {"plane wall": math.pi / 2, "cylinder": 2.404826, "sphere": math.pi}
    for geometry, limit in limits.items():
        z = formulas.one_term_eigenvalue(Bi=1e4, geometry=geometry).magnitude
        assert limit * 0.999 < z < limit


def test_the_one_term_plane_wall_agrees_with_the_full_series_past_Fo_0_2():
    Bi, Fo = 1.0, 0.5
    roots = [0.8603335890]
    from scipy.optimize import brentq
    for n in range(1, 40):
        roots.append(brentq(lambda z: z * math.tan(z) - Bi, n * math.pi + 1e-9, n * math.pi + math.pi / 2 - 1e-9))
    series = sum(4 * math.sin(z) / (2 * z + math.sin(2 * z)) * math.exp(-z ** 2 * Fo) for z in roots)
    z = formulas.one_term_eigenvalue(Bi=Bi, geometry="plane wall")
    T_o = formulas.one_term_center_temperature(zeta_1=z, alpha=Q(1e-5, "m^2/s"), L=Q(0.02, "m"),
                                               t=Q(Fo * 0.02 ** 2 / 1e-5, "s"), T_i=Q(1, "K"),
                                               T_inf=Q(0, "K"), geometry="plane wall")
    assert T_o.to("K").magnitude == pytest.approx(series, abs=1e-3)


def test_the_one_term_center_temperature_is_a_function_of_time():
    z = formulas.one_term_eigenvalue(Bi=1, geometry="sphere")
    T_o = formulas.one_term_center_temperature(zeta_1=z, alpha=Q(1e-5, "m^2/s"), r_o=Q(0.02, "m"),
                                               T_i=Q(500, "K"), T_inf=Q(300, "K"), geometry="sphere")
    assert callable(T_o)
    assert T_o(Q([20, 60], "s")).to("K").magnitude == pytest.approx([374.157, 306.29], abs=0.01)


def test_eigenvalues_for_an_array_of_Biot_numbers():
    z = formulas.one_term_eigenvalue(Bi=[0.1, 1, 10], geometry="plane wall")
    assert np.asarray(z.magnitude) == pytest.approx([0.3111, 0.8603, 1.4289], abs=1e-4)


# ------------------------------------------------------- textbook numbers

def test_the_textbook_numbers_the_one_dimensional_formulas():
    params["formulas.textbooks"] = ["bergman7"]
    assert "Eq. (1.1)" in formulas.fourier_law.source
    assert "Table 5.1" in formulas.one_term_eigenvalue.source
    params["formulas.textbooks"] = ["bergman8"]
    assert "Eq. (5.7)" in formulas.lumped_time_constant.source
