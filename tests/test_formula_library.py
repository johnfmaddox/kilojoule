# -*- coding: utf-8 -*-
"""Tests for the built-in formula library's contents:
the correlations from Bergman et al., the mass_transfer set, the
textbooks.bergman7 and textbooks.bergman8 equation numbers, and the
piecewise formulas whose cases should meet where they change."""

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import kilojoule.formulas as F
from kilojoule import Quantity, params
from kilojoule.formulas._sets import library


@pytest.fixture(autouse=True)
def _clean_library():
    library._session.clear()
    params["formulas.textbooks"] = ()
    yield
    params["formulas.textbooks"] = ()
    library._session.clear()


def _value(formula, output, **given):
    """The output as a plain number, in the formula's units; a given
    that isn't an option is a number or a quantity written as text"""
    given = {k: v if k in formula.options or not isinstance(v, str) else Quantity(v)
             for k, v in given.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = formula.evaluate(output, **given)
    units = formula.symbols[output].units
    if hasattr(result, "to") and units:
        result = result.to(units)
    return float(getattr(result, "magnitude", result))


def test_mass_transfer_is_a_set_of_its_own():
    names = {f.id for f in F.mass_transfer}
    assert {"schmidt_number", "sherwood_number", "heat_mass_transfer_analogy",
            "tube_flow_sherwood", "stefan_tube_evaporation", "henrys_law"} <= names
    # the heat transfer set keeps no mass transfer correlation
    assert not {n for n in (f.id for f in F.heat_transfer) if "sherwood" in n}


@pytest.mark.parametrize("book, key, year", [("bergman7", "Bergman2011", 2011),
                                             ("bergman8", "Bergman2017", 2017)])
def test_each_edition_cites_its_own_numbers(book, key, year):
    params["formulas.textbooks"] = book
    hilpert = F.heat_transfer.hilpert
    assert hilpert.source.endswith(f"; Bergman et al. ({year}), Eq. (7.52) (textbooks.{book})")
    assert [r.key for r in hilpert.references][-1] == key
    kandlikar = F.heat_transfer.kandlikar_flow_boiling
    assert kandlikar.source.endswith(f"Eqs. (10.15a), (10.15b) (textbooks.{book})")
    sherwood = F.mass_transfer.tube_flow_sherwood
    assert sherwood.source.endswith(f"Eqs. (8.87), (8.88) (textbooks.{book})")


def test_the_editions_differ_where_the_numbers_changed():
    grashof = F.heat_transfer.grashof_number
    params["formulas.textbooks"] = "bergman7"
    assert grashof.source.endswith("Eq. (9.12) (textbooks.bergman7)")
    params["formulas.textbooks"] = "bergman8"
    assert grashof.source.endswith("Eq. (9.10) (textbooks.bergman8)")


def test_no_textbook_no_bergman():
    for formula in (F.heat_transfer.rohsenow_nucleate_boiling, F.heat_transfer.jakob_number,
                    F.mass_transfer.lewis_number, F.fluids.darcy_weisbach):
        assert "Bergman" not in formula.source


def test_every_correlation_from_bergman_cites_its_source():
    for sset in (F.heat_transfer, F.fluids, F.mass_transfer):
        for formula in sset:
            if formula.kind == "correlation":
                assert formula.references, formula.qualified_id


@pytest.mark.parametrize("surface, nodes", [("isoflux", [1.43, 2, 3, 4, 8]),
                                            ("isothermal", [1.43, 2, 3, 4, 8])])
def test_a_table_interpolates_continuously(surface, nodes):
    duct = F.heat_transfer.rectangular_duct_laminar
    for ratio in nodes:
        below = _value(duct, "Nu_D", a="1 m", b=f"{ratio * (1 - 1e-9)} m", surface=surface)
        above = _value(duct, "Nu_D", a="1 m", b=f"{ratio * (1 + 1e-9)} m", surface=surface)
        assert below == pytest.approx(above, rel=1e-6), ratio


def test_the_row_correction_reaches_one():
    rows = F.heat_transfer.tube_bank_row_correction
    for arrangement in ("aligned", "staggered"):
        values = [_value(rows, "C_2", N_L=n, arrangement=arrangement) for n in range(1, 25)]
        assert values == sorted(values)
        assert values[-1] == 1


def test_film_condensation_forms_nearly_meet():
    p_form = F.heat_transfer.vertical_plate_condensation_p
    given = dict(Pr_l=1.0, nu_l="3.84497e-7 m^2/s", k_l="0.668 W/m/K")
    for limit in (15.8, 2530):
        below = _value(p_form, "hbar_L", P=limit, **given)
        above = _value(p_form, "hbar_L", P=limit * (1 + 1e-9), **given)
        assert below == pytest.approx(above, rel=0.02), limit


#: water at 1 atm, for the formulas on where boiling starts
BOILING_WATER = dict(sigma="58.92 mN/m", T_sat="373.12 K", rho_v="0.5976 kg/m^3", h_fg="2256.5 kJ/kg")


@pytest.mark.parametrize("radius", [5e-7, 1e-6, 1e-5])
def test_a_cavitys_superheat_follows_the_saturation_curve(radius):
    from CoolProp.CoolProp import PropsSI

    sigma, T_sat = 0.05892, PropsSI("T", "P", 101325.0, "Q", 1, "Water")
    real = PropsSI("T", "P", 101325.0 + 2*sigma/radius, "Q", 1, "Water") - T_sat
    small = {name: BOILING_WATER[name] for name in ("sigma", "T_sat", "h_fg")}
    assert _value(F.heat_transfer.small_cavity_superheat, "Delta_T", r_c=f"{radius} m", R="461.52 J/kg/K", p="1 atm",
                  **small) == pytest.approx(real, rel=0.03)
    straight = _value(F.heat_transfer.cavity_superheat, "Delta_T", r_c=f"{radius} m", **BOILING_WATER)
    assert real < straight < (1.06 if radius > 5e-6 else 2)*real   # a straight line is high, and least for a large cavity


def test_the_active_cavities_match_hsus_own_form():
    # with the whole boundary layer's thickness and the subcooling, and the bubble 1.6 of its radii tall
    layer, wall, subcooling = 80e-6, 12.0, 10.0
    sigma, T_sat, rho_v, h_fg = 0.05892, 373.12, 0.5976, 2256.5e3
    root = math.sqrt(1 - 12.8*sigma*T_sat*(wall + subcooling)/(rho_v*h_fg*layer*wall**2))
    for limit, sign in (("smallest", -1), ("largest", 1)):
        r_c = _value(F.heat_transfer.active_cavity_radius, "r_c", delta=f"{layer*wall/(wall + subcooling)} m",
                     Delta_T=f"{wall} K", theta=f"{math.acos(0.6)} rad", limit=limit, **BOILING_WATER)
        assert r_c == pytest.approx(layer/4*wall/(wall + subcooling)*(1 + sign*root), rel=1e-9)


@pytest.mark.parametrize("theta", [40, 90])
def test_boiling_starts_where_a_single_cavity_size_is_active(theta):
    k_l, wall = 0.677, 5.0
    q_onb = _value(F.heat_transfer.onset_of_nucleate_boiling, "q_onb", k_l=f"{k_l} W/m/K", Delta_T=f"{wall} K",
                   theta=f"{theta} deg", **BOILING_WATER)
    def active(q, limit):
        return _value(F.heat_transfer.active_cavity_radius, "r_c", delta=f"{k_l*wall/q} m", Delta_T=f"{wall} K",
                      theta=f"{theta} deg", limit=limit, **BOILING_WATER)
    smallest, largest = (active(q_onb*(1 - 1e-9), limit) for limit in ("smallest", "largest"))
    assert smallest == pytest.approx(largest, rel=1e-3)
    # the one cavity: twice the radius that the superheat alone would do for, times sin(theta)
    alone = 2*0.05892*373.12/(0.5976*2256.5e3*wall)
    assert smallest == pytest.approx(2*alone*math.sin(math.radians(theta)), rel=1e-3)
    # a little more heat and the layer is too thin for any
    thin = {name: Quantity(value) for name, value in BOILING_WATER.items()}
    thin |= dict(delta=Quantity(k_l*wall/q_onb/1.01, "m"), Delta_T=Quantity(wall, "K"), theta=Quantity(theta, "deg"))
    with pytest.warns(F.FormulaRangeWarning), np.errstate(invalid="ignore"):
        assert math.isnan(F.heat_transfer.active_cavity_radius(**thin, limit="smallest").magnitude)


@pytest.mark.parametrize("superheat", [2, 5, 10])
def test_the_two_criteria_for_the_onset_of_boiling_agree_for_water(superheat):
    general = _value(F.heat_transfer.onset_of_nucleate_boiling, "q_onb", k_l="0.677 W/m/K", Delta_T=f"{superheat} K",
                     **BOILING_WATER)
    water = _value(F.heat_transfer.onset_of_nucleate_boiling_water, "q_onb", p="1 atm", Delta_T=f"{superheat} K")
    assert general == pytest.approx(water, rel=0.2)


#: n-pentane at its boiling point at 1 atm, as Berenson's report lists it
PENTANE = dict(rho_l="605.5 kg/m^3", sigma="14.29 mN/m")


def test_the_minimum_temperature_difference_is_the_minimum_flux_over_the_films_coefficient():
    vapor = dict(PENTANE, rho_v="2.744 kg/m^3")
    film = dict(vapor, k_v="0.01844 W/m/K", mu_v="7.559e-6 Pa*s")
    h_fg, c_pv = 339.6e3, 1750  # J/kg, J/kg/K
    difference, h_fg_mod = 50, h_fg
    for _ in range(30):
        h_fg_mod = h_fg + c_pv*difference/2
        difference = _value(F.heat_transfer.minimum_film_boiling_temperature_difference, "Delta_T_min",
                            h_fg_mod=f"{h_fg_mod} J/kg", **film)
    flux = _value(F.heat_transfer.minimum_heat_flux, "q_min", h_fg=f"{h_fg_mod} J/kg", **vapor)
    h = _value(F.heat_transfer.film_boiling_horizontal_plate, "h", h_fg=f"{h_fg} J/kg", c_pv=f"{c_pv} J/kg/K",
               T_s=f"{309.3 + difference} K", T_sat="309.3 K", **film)
    assert h*difference == pytest.approx(flux, rel=0.01)
    # the report predicts 98 °F from its own values for the vapor
    assert difference == pytest.approx(98/1.8, rel=0.05)


@pytest.mark.parametrize("liquid, diameter, flux", [
    (dict(PENTANE, rho_v="2.995 kg/m^3", h_fg="339.6 kJ/kg"), 0.28, 3550),
    (dict(rho_l="1529.8 kg/m^3", sigma="27.73 mN/m", rho_v="5.446 kg/m^3", h_fg="194.2 kJ/kg"), 0.26, 3450),
], ids=["n-pentane", "carbon tetrachloride"])
def test_film_boiling_matches_berensons_report(liquid, diameter, flux):
    """The bubbles' mean measured diameter, in, and the minimum heat flux it predicts, BTU/(h ft^2)"""
    h_fg = liquid.pop("h_fg")
    assert _value(F.heat_transfer.film_boiling_bubble_diameter, "D_b", **liquid) == pytest.approx(0.0254*diameter, rel=0.035)
    assert _value(F.heat_transfer.minimum_heat_flux, "q_min", h_fg=h_fg, **liquid) == pytest.approx(3.15459*flux, rel=0.01)


def test_condensation_under_a_plate_matches_gerstmann_and_griffiths_chart():
    """Their Fig. 22: the Nusselt number on the capillary length, 1 m here, against T*"""
    liquid = dict(rho_l="1000 kg/m^3", rho_v="0 kg/m^3", g="1 m/s^2", sigma="1000 N/m", k_l="1 W/m/K", h_fg_mod="1 J/kg",
                  T_sat="301 K", T_s="300 K")
    level, tilted = F.heat_transfer.condensation_under_horizontal_plate, F.heat_transfer.condensation_under_inclined_plate
    for t_star, drops, ridges in ((1e-8, 27.5, 18.5), (1e-7, 17.3, 12.3), (1e-6, 10.9, 8.1)):
        given = dict(liquid, mu_l=f"{1e6*t_star} Pa*s")
        assert _value(level, "h", **given) == pytest.approx(drops, rel=0.02), t_star
        assert _value(tilted, "h", theta="1e-6 deg", **given) == pytest.approx(ridges, rel=0.02), t_star
    # the drops' two forms nearly meet
    below, above = (_value(level, "h", **liquid, mu_l=f"{1e-2*f} Pa*s") for f in (1 - 1e-9, 1 + 1e-9))
    assert below == pytest.approx(above, rel=0.035)


def test_dropwise_condensation_is_continuous_at_100_c():
    dropwise = F.heat_transfer.dropwise_condensation
    below = _value(dropwise, "hbar_dc", T_sat="373.149 K")
    above = _value(dropwise, "hbar_dc", T_sat="373.15 K")
    assert below == pytest.approx(above, rel=1e-4)


def test_lienhard_eichhorn_picks_the_velocity_regime():
    flow = F.heat_transfer.lienhard_eichhorn
    water = dict(rho_v="0.5955 kg/m^3", rho_l="957.9 kg/m^3", h_fg="2257 kJ/kg", sigma="58.9 mN/m",
                 D="1 mm")
    ratio = 957.9 / 0.5955
    for speed, low in ((0.01, True), (2.0, False)):
        q = _value(flow, "q_max", V=f"{speed} m/s", **water)
        we = 0.5955 * speed**2 * 1e-3 / 58.9e-3
        if low:
            expected = (1 + (4 / we) ** (1 / 3)) / math.pi
        else:
            expected = ratio**0.75 / (169 * math.pi) + ratio**0.5 / (19.2 * math.pi * we ** (1 / 3))
        assert q == pytest.approx(0.5955 * 2257e3 * speed * expected, rel=1e-6)


def test_kandlikar_takes_the_larger_form():
    kandlikar = F.heat_transfer.kandlikar_flow_boiling
    ratio, h_fg = 957.9 / 0.5955, 2257e3
    for X, q in ((0.2, 1e5), (0.02, 5e5)):
        h = _value(kandlikar, "h", h_sp="3000 W/m^2/K", rho_l="957.9 kg/m^3", rho_v="0.5955 kg/m^3",
                   X=X, q_flux=f"{q} W/m^2", m_flux="200 kg/s/m^2", h_fg="2257 kJ/kg", G_sf=1,
                   D="10 mm", orientation="vertical")
        bo = q / (200 * h_fg)
        convective = 0.6683 * ratio**0.1 * X**0.16 * (1 - X)**0.64 + 1058 * bo**0.7 * (1 - X)**0.8
        nucleate = 1.136 * ratio**0.45 * X**0.72 * (1 - X)**0.08 + 667.2 * bo**0.7 * (1 - X)**0.8
        assert h == pytest.approx(3000 * max(convective, nucleate), rel=1e-6)


# Zuckerman and Lior's review of impinging jets: values read off its own
# charts, Figs. A.1 and A.3 (air, Pr = 0.71), to the nearest few percent

@pytest.mark.parametrize("name, value, given", [
    ("tawfek_jet", 80, dict(Re_D=1e4, Pr=0.71, r="60 mm")),
    ("tawfek_jet", 210, dict(Re_D=4e4, Pr=0.71, r="60 mm")),
    ("wen_jang_jet", 80, dict(Re_D=1e4, Pr=0.71, r="60 mm")),
    ("goldstein_heppelmann_jet", 145, dict(Re_D=1e5, r="60 mm", surface="isothermal")),
])
def test_single_jets_match_the_reviews_chart(name, value, given):
    formula = getattr(F.heat_transfer, name)
    assert _value(formula, "Nubar_D", H="60 mm", D="10 mm", **given) == pytest.approx(value, rel=0.04)


def test_goldstein_behbahani_matches_the_reviews_chart():
    formula = F.heat_transfer.goldstein_behbahani_jet
    value = _value(formula, "Nubar_D", Re_D=1e5, r="60 mm", D="10 mm", spacing="H/D = 6")
    assert value == pytest.approx(162, rel=0.04)


def test_jet_arrays_match_the_reviews_chart():
    given = dict(Re_D=2e4, Pr=0.71, H="30 mm", D="10 mm")
    huber = _value(F.heat_transfer.huber_viskanta_jet_array, "Nubar_D", S="50 mm", **given)
    assert huber == pytest.approx(78, rel=0.04)
    row = _value(F.heat_transfer.florschuetz_jet_array, "Nu_D", S_x="50 mm", S_y="50 mm",
                 G_c="0 kg/m^2/s", G_j="50 kg/m^2/s", arrangement="in-line", **given)
    assert row == pytest.approx(93, rel=0.04)


def test_cross_flow_lowers_a_rows_nusselt_number():
    formula = F.heat_transfer.florschuetz_jet_array
    for arrangement in ("in-line", "staggered"):
        rows = [_value(formula, "Nu_D", Re_D=2e4, Pr=0.71, H="20 mm", S_x="50 mm", S_y="50 mm",
                       D="10 mm", G_c=f"{g} kg/m^2/s", G_j="50 kg/m^2/s", arrangement=arrangement)
                for g in (0, 10, 20, 40)]
        assert rows == sorted(rows, reverse=True) and rows[-1] > 0


def test_san_lai_fits_nearly_meet():
    formula = F.heat_transfer.san_lai_jet_array
    below, above = (_value(formula, "Nu_0", Re_D=2e4, H=H, S="80 mm", D="10 mm")
                    for H in ("35 mm", "35.01 mm"))
    assert below == pytest.approx(above, rel=0.05)


def test_jets_are_found_by_what_blows_them():
    names = {f.id for f in F.search("impinging").where(jet="array of round")}
    assert names == {"florschuetz_jet_array", "huber_viskanta_jet_array", "martin_round_nozzle_array",
                     "san_lai_jet_array"}


def test_a_natural_logarithm_is_ln_in_the_librarys_formulas():
    # "log" is the same function to the library, but it could be read as base 10
    files = list(Path(F.__file__).parent.rglob("*.toml"))
    assert len(files) > 400
    assert [f.name for f in files if re.search(r"\blog\(", f.read_text(encoding="utf-8"))] == []
    # and in one that's rearranged, which sympy writes
    assert F.lumped_capacitance_temperature.solved_for("t").equation == "t = tau_t*ln((T_i - T_inf)/(T - T_inf))"
