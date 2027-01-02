# -*- coding: utf-8 -*-
"""Tests for the radiation formulas (blackbody, surfaces, view factors,
enclosures, gases), ``blackbody_fraction``, and ``kj.radiation.Enclosure``,
checked against Bergman's tables and each other"""

import math

import numpy as np
import pytest

import kilojoule
import kilojoule.symbols
from kilojoule import Quantity, formulas, params
from kilojoule import _math
from kilojoule.formulas._sets import library
from kilojoule.radiation import Enclosure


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


SIGMA = 5.670374419e-8


# ------------------------------------------------------- blackbody_fraction

# Bergman Table 12.2: F(0 -> lambda) against lambda T (um K)
TABLE_12_2 = [(1000, 0.000321), (2000, 0.066728), (2898, 0.250108), (5000, 0.633747),
              (10000, 0.914199), (20000, 0.985602), (50000, 0.998936)]


@pytest.mark.parametrize(("lambda_T", "F"), TABLE_12_2)
def test_the_band_fraction_matches_Table_12_2(lambda_T, F):
    # the table predates CODATA 2018's C_2: agreement to 5e-5
    assert _math.blackbody_fraction(lambda_T) == pytest.approx(F, abs=5e-5)


def test_the_band_fraction_against_Planck_integrated():
    from scipy.integrate import quad

    for lambda_T in (300, 1500, 3000, 8000, 30000, 1e6):
        x = 14387.768775 / lambda_T
        expected = 15 / math.pi**4 * quad(lambda t: t**3 / math.expm1(t), x, 700)[0]
        assert _math.blackbody_fraction(lambda_T) == pytest.approx(expected, rel=1e-10, abs=1e-15)


def test_the_band_fraction_takes_quantities_arrays_and_zero():
    assert _math.blackbody_fraction(Q(5, "um") * Q(1000, "K")) == pytest.approx(0.633726, abs=1e-6)
    assert _math.blackbody_fraction(Q(5000e-6, "m*K")) == pytest.approx(0.633726, abs=1e-6)
    F = _math.blackbody_fraction([0, 1000, 5000])
    assert F[0] == 0 and F[2] == pytest.approx(0.633726, abs=1e-6)


def test_symbols_give_the_band_fraction():
    assert kilojoule.symbols.blackbody_fraction is _math.blackbody_fraction
    assert "blackbody_fraction" in kilojoule.symbols.__all__


def test_the_band_fraction_in_a_formula_is_solved_for_a_wavelength_and_copied():
    F = formulas.blackbody_band_fraction(lambda_1=Q(0.4, "um"), lambda_2=Q(0.7, "um"), T=Q(5800, "K"))
    assert F.magnitude == pytest.approx(0.367658, abs=1e-6)
    lam = formulas.blackbody_band_fraction.evaluate("lambda_2", F=Q(0.5, ""), T=Q(5800, "K"))
    assert (lam * Q(5800, "K")).to("um*K").magnitude == pytest.approx(4107.25, abs=0.05)
    namespace = {"lambda_2": 0.7, "T": 5800.0}
    exec(formulas.blackbody_band_fraction.code(), namespace)  # lambda_1 = 0, its default
    assert namespace["F"] == pytest.approx(_math.blackbody_fraction(0.7 * 5800), abs=1e-9)


def test_the_band_fraction_is_shown_as_F():
    from kilojoule._showcalc.render import _SPECIAL_FUNCTIONS

    assert _SPECIAL_FUNCTIONS["blackbody_fraction"].startswith("F_{0")


# ------------------------------------------------------- blackbody, surfaces

def test_planck_integrates_to_sigma_T4_and_peaks_where_wien_says():
    E = formulas.planck_distribution(T=Q(1000, "K"))
    lam = Q(np.geomspace(0.1, 1000, 20001), "um")
    values = E(lam).to("W/m^2/um").magnitude
    total = np.trapezoid(values, lam.magnitude)
    assert total == pytest.approx(SIGMA * 1000**4, rel=1e-3)
    peak = lam.magnitude[np.argmax(values)]
    assert peak == pytest.approx(formulas.wien_displacement(T=Q(1000, "K")).to("um").magnitude, rel=1e-3)


def test_a_two_band_surface_absorbs_sunlight_and_emits_little():
    # a selective solar absorber: black below 2 um, 0.1 above
    alpha = formulas.two_band_total_emissivity(epsilon_1=0.95, epsilon_2=0.1, lambda_c=Q(2, "um"),
                                               T=Q(5800, "K"))
    epsilon = formulas.two_band_total_emissivity(epsilon_1=0.95, epsilon_2=0.1, lambda_c=Q(2, "um"),
                                                 T=Q(350, "K"))
    assert alpha.magnitude > 0.85 and epsilon.magnitude < 0.11


def test_the_radiation_coefficient_linearizes_the_exchange():
    given = dict(epsilon=0.8, T_s=Q(500, "K"), T_sur=Q(300, "K"))
    h_r = formulas.radiation_coefficient(**given)
    q = formulas.small_surface_radiation_exchange(A_s=Q(2, "m^2"), **given)
    assert (h_r * Q(2, "m^2") * Q(200, "K")).to("W").magnitude == pytest.approx(q.to("W").magnitude)


def test_the_medium_option_is_decided_by_the_properties_given():
    assert formulas.radiation_property_balance(rho_r=0.1, tau=0.85).magnitude == pytest.approx(0.05)


# ------------------------------------------------------- view factors

@pytest.mark.parametrize(("geometry", "given", "F"), [
    ("parallel plates", dict(w_i=1, w_j=1, L=1), math.sqrt(2) - 1),
    ("inclined plates", dict(alpha=Q(90, "deg")), 1 - math.sin(math.pi / 4)),
    ("perpendicular plates", dict(w_i=1, w_j=1), 1 - math.sqrt(2) / 2),
    ("three-sided enclosure", dict(w_i=1, w_j=1, w_k=1), 0.5),
    # touching equal cylinders: (pi - 2)/(2 pi), from the crossed strings
    ("parallel cylinders", dict(r_i=1, r_j=1, s=0), (math.pi - 2) / (2 * math.pi)),
    # a row of touching cylinders hides the plane
    ("plane and row of cylinders", dict(D=1, s=1), 1.0),
])
def test_two_dimensional_view_factors(geometry, given, F):
    given = {k: (v if hasattr(v, "units") or k == "alpha" else Q(v, "m")) for k, v in given.items()}
    assert formulas.view_factor_2d(geometry=geometry, **given).magnitude == pytest.approx(F, abs=1e-6)


def test_a_strip_sees_a_cylinder_as_reciprocity_says():
    # an infinitely wide strip: the cylinder sends half its radiation to it
    F = formulas.view_factor_2d(r=Q(0.1, "m"), s_1=Q(1e6, "m"), s_2=Q(-1e6, "m"), L=Q(1, "m"),
                                geometry="cylinder and parallel strip")
    F_cylinder = formulas.view_factor_reciprocity(A_i=Q(2e6, "m^2"), A_j=Q(2 * math.pi * 0.1, "m^2"), F_ij=F)
    assert F_cylinder.magnitude == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize(("geometry", "given", "F"), [
    # Bergman Figs. 13.4-13.6 and Howell's catalog
    ("aligned parallel rectangles", dict(X=1, Y=1, L=1), 0.19982),
    ("aligned parallel rectangles", dict(X=1e5, Y=1e5, L=1), 1.0),
    ("coaxial parallel disks", dict(r_i=1, r_j=1, L=1), 0.38197),
    ("coaxial parallel disks", dict(r_i=1, r_j=1e5, L=1), 1.0),
    ("perpendicular rectangles", dict(X=1, Y=1, Z=1), 0.20004),
])
def test_three_dimensional_view_factors(geometry, given, F):
    given = {k: Q(v, "m") for k, v in given.items()}
    assert formulas.view_factor_3d(geometry=geometry, **given).magnitude == pytest.approx(F, abs=1e-4)


# ------------------------------------------------------- enclosures

T1, T2 = Q(500, "K"), Q(300, "K")


def test_the_two_surface_cases_agree_with_the_general_one():
    general = dict(T_1=T1, T_2=T2, epsilon_1=0.8, epsilon_2=0.5, geometry="general")
    A_1 = Q(2 * math.pi * 0.05, "m^2")
    cylinders = formulas.two_surface_enclosure(T_1=T1, T_2=T2, epsilon_1=0.8, epsilon_2=0.5, A_1=A_1,
                                               r_1=Q(0.05, "m"), r_2=Q(0.1, "m"), geometry="concentric cylinders")
    assert cylinders.to("W").magnitude == pytest.approx(
        formulas.two_surface_enclosure(A_1=A_1, A_2=2 * A_1, F_12=1, **general).to("W").magnitude)
    planes = formulas.two_surface_enclosure(T_1=T1, T_2=T2, epsilon_1=0.8, epsilon_2=0.5, A_1=Q(1, "m^2"),
                                            geometry="parallel planes")
    assert planes.to("W").magnitude == pytest.approx(
        formulas.two_surface_enclosure(A_1=Q(1, "m^2"), A_2=Q(1, "m^2"), F_12=1, **general).to("W").magnitude)


def test_N_equal_shields_divide_the_rate_by_N_plus_1():
    none = formulas.two_surface_enclosure(T_1=T1, T_2=T2, epsilon_1=0.8, epsilon_2=0.8, A_1=Q(1, "m^2"),
                                          geometry="parallel planes")
    two = formulas.radiation_shield(A=Q(1, "m^2"), T_1=T1, T_2=T2, N=2, epsilon=0.8)
    one = formulas.radiation_shield(A=Q(1, "m^2"), T_1=T1, T_2=T2, epsilon_1=0.8, epsilon_2=0.8,
                                    epsilon_31=0.8, epsilon_32=0.8)
    assert (two / none).to("").magnitude == pytest.approx(1 / 3)
    assert (one / none).to("").magnitude == pytest.approx(1 / 2)


def test_an_enclosure_of_two_concentric_cylinders():
    A_1, A_2 = 2 * math.pi * 0.05, 2 * math.pi * 0.1
    pipe = Enclosure()
    pipe.surface("inner", A=Q(A_1, "m^2"), epsilon=0.8, T=T1)
    pipe.surface("outer", A=A_2, epsilon=0.5, T=Q(26.85, "degC"))
    pipe.view_factor("inner", "outer", 1)
    pipe.solve()
    expected = formulas.two_surface_enclosure(T_1=T1, T_2=T2, epsilon_1=0.8, epsilon_2=0.5, A_1=Q(A_1, "m^2"),
                                              r_1=Q(0.05, "m"), r_2=Q(0.1, "m"), geometry="concentric cylinders")
    assert pipe.q["inner"].to("W").magnitude == pytest.approx(expected.to("W").magnitude)
    assert pipe.F[1, 1] == pytest.approx(0.5)  # the outer one sees itself, by summation
    assert sum(q.to("W").magnitude for q in pipe.q.values()) == pytest.approx(0, abs=1e-9)


def test_an_enclosure_with_a_reradiating_surface():
    oven = Enclosure()
    oven.surface("1", A=1, epsilon=0.8, T=T1)
    oven.surface("2", A=1, epsilon=0.8, T=T2)
    walls = oven.surface("R", A=2, q=0)
    oven.view_factor("1", "2", 0.5)
    oven.solve()
    expected = formulas.reradiating_surface_enclosure(T_1=T1, T_2=T2, epsilon_1=0.8, epsilon_2=0.8,
                                                      A_1=Q(1, "m^2"), A_2=Q(1, "m^2"),
                                                      F_12=0.5, F_1R=0.5, F_2R=0.5)
    assert oven.q["1"].to("W").magnitude == pytest.approx(expected.to("W").magnitude)
    assert walls.q.magnitude == 0
    # J_R lies between: its temperature is sigma T^4 = J_R
    assert walls.T.to("K").magnitude == pytest.approx((oven.J["R"].magnitude / SIGMA) ** 0.25)
    assert oven.F[2].tolist() == pytest.approx([0.25, 0.25, 0.5])
    assert "R" in oven.table() and "<table>" in oven._repr_html_()


def test_black_surfaces_exchange_as_the_formula_says():
    room = Enclosure()
    room.surface("a", A=1, epsilon=1, T=T1)
    room.surface("b", A=4, epsilon=1, T=T2)
    room.surface("rest", A=10, epsilon=1, T=T2)
    room.view_factor("a", "b", 0.2)
    expected = formulas.blackbody_exchange(A_i=Q(1, "m^2"), F_ij=0.2, T_i=T1, T_j=T2)
    assert room.exchange("a", "b").to("W").magnitude == pytest.approx(expected.to("W").magnitude)


def test_a_heated_surface_finds_its_temperature():
    plates = Enclosure()
    plates.surface("heater", A=1, epsilon=0.9, q=Q(1, "kW"))
    plates.surface("cold", A=1, epsilon=0.9, T=T2)
    plates.view_factor("heater", "cold", 1)
    plates.solve()
    T = plates.T["heater"].to("K").magnitude
    q = formulas.two_surface_enclosure(T_1=Q(T, "K"), T_2=T2, epsilon_1=0.9, epsilon_2=0.9, A_1=Q(1, "m^2"),
                                       geometry="parallel planes")
    assert q.to("W").magnitude == pytest.approx(1000)
    assert plates.q["cold"].to("W").magnitude == pytest.approx(-1000)


def test_an_enclosure_names_what_it_lacks():
    box = Enclosure()
    box.surface("a", A=1, epsilon=0.5, T=T1)
    box.surface("b", A=1, epsilon=0.5, T=T2)
    box.surface("c", A=1, epsilon=0.5, T=T2)
    box.surface("d", A=1, epsilon=0.5, T=T2)
    with pytest.raises(ValueError, match="don't follow from reciprocity and summation"):
        box.solve()
    box2 = Enclosure()
    box2.surface("a", A=1, epsilon=0.5, T=T1)
    box2.surface("b", A=1, epsilon=0.5, T=T2)
    box2.view_factor("a", "b", 0.7)
    box2.view_factor("b", "a", 0.6)
    with pytest.raises(ValueError, match="reciprocity"):
        box2.solve()
    with pytest.raises(TypeError, match="emissivity"):
        box2.surface("e", A=1, T=T1)
    with pytest.raises(TypeError, match="not both"):
        box2.surface("f", A=1, epsilon=0.5, T=T1, q=0)
    with pytest.raises(TypeError, match="give its temperature T or its net radiation rate q$"):
        box2.surface("f", A=1, epsilon=0.5)
    # a name the enclosure doesn't have gets the same answer from exchange as from view_factor
    box2.view_factor("b", "a", 0.7)
    box2.solve()
    for ask in (lambda: box2.view_factor("a", "wall", 0.5), lambda: box2.exchange("a", "wall"),
                lambda: box2.exchange("wall", "a")):
        with pytest.raises(KeyError, match="the enclosure has no surface 'wall'; it has a, b"):
            ask()
    rates = Enclosure()
    rates.surface("a", A=1, q=0)
    rates.surface("b", A=1, epsilon=0.5, q=Q(10, "W"))
    with pytest.raises(ValueError, match="temperature"):
        rates.solve()


def test_kj_radiation_loads_on_first_use():
    assert kilojoule.radiation.Enclosure is Enclosure


# ------------------------------------------------------- gases, textbook

def test_beer_law_and_the_mean_beam_length():
    assert formulas.beer_law(kappa=Q(0.5, "1/m"), L=Q(2, "m")).magnitude == pytest.approx(math.exp(-1))
    assert formulas.mean_beam_length(V=Q(1, "m^3"), A=Q(6, "m^2")).to("m").magnitude == pytest.approx(0.6)


def test_the_textbook_numbers_the_radiation_formulas():
    params["formulas.textbooks"] = ["bergman7"]
    assert "Table 13.1" in formulas.view_factor_2d.source
    assert "(12.32)" in formulas.blackbody_emissive_power.source
    params["formulas.textbooks"] = ["bergman8"]
    assert "Table 13.3" in formulas.two_surface_enclosure.source


def test_the_solver_finds_the_wavelength_below_which_half_is_emitted():
    from kilojoule.display import Calculations

    namespace = {"Quantity": Quantity, **vars(kilojoule.symbols)}
    source = ("T_sun = Quantity(5800, 'K')\nlambda_h = Unknown('um', bounds=(0.1, 10))\n"
              "blackbody_fraction(lambda_h*T_sun) == Quantity(0.5, '')\n")
    Calculations(namespace=namespace, input_string=source, solve=True)
    assert namespace["lambda_h"].to("um").magnitude == pytest.approx(4107.25 / 5800, rel=1e-5)
