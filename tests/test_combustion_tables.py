# -*- coding: utf-8 -*-
"""Tests for kilojoule.tables.combustion: the shipped formation and fuels
tables hold standard reference values, agree with each other and with
kilojoule.idealgas, and their lookups pick exactly the row asked for --
an argument that matches nothing raises instead of being ignored, and a
formula or substance with more than one row gives a default and warns.
The ideal-gas, air and Kp tables agree with JANAF values, with the
formation table and with kilojoule.reactions."""

import warnings

import numpy as np
import pandas as pd
import pytest

from kilojoule.common import AmbiguousSubstanceWarning
from kilojoule.idealgas import Properties
from kilojoule.tables import combustion
from kilojoule.tables.combustion import formula_composition as composition
from kilojoule.units import Quantity

T0 = 298.15  # K
# The elements in their reference states: graphite, H2, O2, N2, Ar
ELEMENTS = {"C": ("C", 1), "H": ("H2", 0.5), "O": ("O2", 0.5), "N": ("N2", 0.5),
            "Ar": ("Ar", 1)}
ATOMIC_WEIGHT = {"C": 12.0107, "H": 1.00794, "O": 15.9994, "N": 14.0067, "Ar": 39.948}


@pytest.fixture(scope="module")
def formation():
    return combustion.Table("formation")


@pytest.fixture(scope="module")
def fuels():
    return combustion.Table("fuels")


def magnitude(value, units):
    return value.to(units).magnitude


def rows(table):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [row for _, row in table.df.iterrows()]


@pytest.mark.parametrize(
    "args, h_f, s",
    [
        # CODATA key values (Cox, Wagman and Medvedev, 1989), 1 bar
        (("CO2",), -393510, 213.785),
        (("CO",), -110530, 197.660),
        (("H2O", "g"), -241826, 188.835),
        (("H2O", "l"), -285830, 69.95),
        (("O2",), 0, 205.152),
        (("N2",), 0, 191.609),
        (("H2",), 0, 130.680),
        (("C",), 0, 5.74),
    ],
)
def test_reference_values(formation, args, h_f, s):
    assert magnitude(formation.ho_f_molar(*args), "kJ/kmol") == pytest.approx(h_f, abs=10)
    assert magnitude(formation.so_molar(*args), "kJ/kmol/K") == pytest.approx(s, abs=0.02)


@pytest.mark.parametrize("element", ["C", "H2", "N2", "O2"])
def test_elements_in_reference_states_have_zero_formation_values(formation, element):
    assert magnitude(formation.ho_f_molar(element), "kJ/kmol") == 0
    assert magnitude(formation.go_f_molar(element), "kJ/kmol") == 0


def test_gibbs_function_of_formation_follows_from_h_f_and_entropies(formation):
    """g_f = h_f - T0 (s - sum of the elements' s), from the table's own values"""
    s_element = {el: magnitude(formation.so_molar(ref), "kJ/kmol/K") * per
                 for el, (ref, per) in ELEMENTS.items()}
    checked = 0
    for row in rows(formation):
        if pd.isna(row.so_molar.magnitude):  # no published entropy
            assert pd.isna(row.go_f_molar.magnitude), row.substance
            continue
        checked += 1
        counts = composition(row.formula)
        s_elements = sum(n * s_element[el] for el, n in counts.items())
        g_f = row.ho_f_molar.magnitude - T0 * (row.so_molar.magnitude - s_elements)
        # h_f and g_f are rounded to 1 kJ/kmol, each s to 0.01 kJ/(kmol K)
        entropies = 1 + sum(n * ELEMENTS[el][1] for el, n in counts.items())
        assert row.go_f_molar.magnitude == pytest.approx(
            g_f, abs=1 + T0 * 0.005 * entropies), row.substance
    assert checked >= 100


@pytest.mark.parametrize("name", ["formation", "fuels"])
def test_molar_masses_follow_from_formulas(name):
    for row in rows(combustion.Table(name)):
        M = sum(ATOMIC_WEIGHT[el] * n for el, n in composition(row.formula).items())
        assert row.M.magnitude == pytest.approx(M, abs=0.001), row.formula


def test_the_tables_name_substances_alike(fuels, formation):
    substances = {(row.substance, row.formula) for row in rows(formation)}
    for row in rows(fuels):
        assert (row.fuel, row.formula) in substances


def test_heating_values_follow_from_the_formation_table(fuels, formation):
    """HHV M = h_f(fuel) - x h_f(CO2) - y/2 h_f(H2O, l), and LHV likewise
    with water vapor, for each fuel whose phase the formation table lists
    (all but propane and n-butane, liquids as stored but gases at 1 atm)"""
    h_f = {(row.substance, row.phase): row.ho_f_molar.magnitude for row in rows(formation)}
    h_co2, h_vapor, h_water = h_f["Carbon dioxide", "g"], h_f["Water", "g"], h_f["Water", "l"]
    checked = []
    for row in rows(fuels):
        key = (row.fuel, row.phase)
        if key not in h_f:
            assert row.fuel in ("Propane", "n-Butane")
            continue
        x, y = composition(row.formula).get("C", 0), composition(row.formula).get("H", 0)
        M = row.M.magnitude
        # heating values are rounded to 1 kJ/kg and M to 0.001 kg/kmol
        tol = 1 + row.HHV.magnitude * 0.0005 / M
        assert row.HHV.magnitude == pytest.approx(
            (h_f[key] - x * h_co2 - y / 2 * h_water) / M, abs=tol), row.fuel
        assert row.LHV.magnitude == pytest.approx(
            (h_f[key] - x * h_co2 - y / 2 * h_vapor) / M, abs=tol), row.fuel
        checked.append(row.fuel)
    assert len(checked) == len(rows(fuels)) - 2, checked


@pytest.mark.parametrize(
    "fuel, HHV",
    # Commonly published higher heating values, MJ/kg, liquids as liquid
    [("Methane", 55.5), ("Hydrogen", 141.8), ("n-Octane", 47.9),
     ("Methanol", 22.7), ("Ethanol", 29.7), ("Benzene", 41.8)],
)
def test_heating_values(fuels, fuel, HHV):
    assert magnitude(fuels.HHV(fuel), "MJ/kg") == pytest.approx(HHV, rel=0.002)


@pytest.mark.parametrize(
    "fuel, column, Btu_per_lb",
    # The heats of combustion in the comments of NASA's thermo.inp, which
    # gives the fuels' enthalpies of formation
    [("JP-4", "LHV", 18640), ("JP-5", "LHV", 18600), ("JP-7", "LHV", 18875),
     ("RP-1", "HHV", 19923)],
)
def test_kerosene_heating_values_match_nasa_notes(fuels, fuel, column, Btu_per_lb):
    value = magnitude(getattr(fuels, column)(fuel), "kJ/kg")
    assert value == pytest.approx(Btu_per_lb * 2.326, rel=0.001)


@pytest.mark.parametrize(
    "fuel, HHV, LHV",
    # GREET 1.8d.1 (ORNL Biomass Energy Data Book, 2011); GREET's lower
    # heating values are defined a little differently, so the table's,
    # from the formulas of 40 CFR 1065.655, are close but not equal
    [("Gasoline", 46536, 43448), ("Diesel No. 2", 45575, 42612)],
)
def test_blend_heating_values_are_the_published_ones(fuels, fuel, HHV, LHV):
    assert magnitude(fuels.HHV(fuel), "kJ/kg") == pytest.approx(HHV, abs=1)
    assert magnitude(fuels.LHV(fuel), "kJ/kg") == pytest.approx(LHV, rel=0.005)


def test_natural_gas_releases_the_heat_per_carbon_atom_epa_gives(fuels):
    """40 CFR 98 Table C-1: 53.06 kg CO2 per mmBtu, for a formula with one C"""
    per_carbon = 1.05505585262e6 / (53.06 / 44.0095)  # kJ per mmBtu / kmol C per mmBtu
    assert magnitude(fuels.HHV("Natural gas") * fuels.M("Natural gas"),
                     "kJ/kmol") == pytest.approx(per_carbon, rel=1e-4)


def test_ester_heating_values_are_the_measured_heats_of_combustion(fuels):
    """Methyl oleate: -11,832.4 kJ/mol (Freedman, Bagby, et al., 1989)"""
    assert magnitude(fuels.HHV("Methyl oleate") * fuels.M("Methyl oleate"),
                     "kJ/mol") == pytest.approx(11832.4, abs=0.5)


@pytest.mark.parametrize(
    "fuel, density",
    # Densities at 20 degC, kg/L; gases have none
    [("n-Octane", 0.703), ("Methanol", 0.791), ("Ethanol", 0.789), ("Methane", None),
     ("Isooctane", None)],  # no CoolProp model
)
def test_densities(fuels, fuel, density):
    if density is None:
        assert pd.isna(fuels.density(fuel).magnitude)
    else:
        assert magnitude(fuels.density(fuel), "kg/L") == pytest.approx(density, abs=0.002)


@pytest.mark.parametrize(
    "formula, name",
    [("CO2", "Carbon dioxide"), ("H2O", "Water"), ("CO", "Carbon monoxide"),
     ("CH4", "Methane"), ("C2H4", "Ethylene"), ("C2H6", "Ethane"), ("C3H8", "Propane"),
     ("C4H10", "n-Butane"), ("C6H6", "Benzene"), ("C8H18", "n-Octane")],
)
def test_gas_values_agree_with_idealgas(formation, formula, name):
    """kilojoule.idealgas carries the NASA data too (PYroMat's for some),
    with the enthalpy of formation in h under the formation convention"""
    gas = Properties(name, convention="formation")
    T = Quantity(T0, "K")
    h = magnitude(gas.h(T=T) * gas.mm, "kJ/kmol")
    s = magnitude(gas.s(T=T, p=Quantity(1, "bar")) * gas.mm, "kJ/kmol/K")
    assert h == pytest.approx(magnitude(formation.ho_f_molar(name, "g"), "kJ/kmol"), abs=50)
    assert s == pytest.approx(magnitude(formation.so_molar(name, "g"), "kJ/kmol/K"), abs=0.05)


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("C2H5OH", {"C": 2, "H": 6, "O": 1}),
        ("CH3C(CH3)2CH3", {"C": 5, "H": 12}),
        ("CH1.94", {"C": 1, "H": 1.94}),
        ("N2H4", {"N": 2, "H": 4}),
        ("Carbon", None), ("l", None), ("(CH2", None), ("CH2)", None), ("C(2)", None), ("", None),
    ],
)
def test_formula_composition(formula, expected):
    assert composition(formula) == expected


def test_lookup_by_name_formula_or_keyword(formation, fuels):
    by_name = formation.ho_f_molar("Toluene", "l")
    assert formation.ho_f_molar("C7H8", "l") == by_name
    assert formation.ho_f_molar(formula="C7H8", phase="l") == by_name
    assert formation.ho_f_molar(substance="Toluene", phase="l") == by_name
    assert fuels.HHV("Isooctane") != fuels.HHV("n-Octane")


@pytest.mark.parametrize(
    "formula, name",
    [("CH3OH", "Methanol"), ("CH4O", "Methanol"), ("C2H5OH", "Ethanol"),
     ("CH3OCH3", "Dimethyl ether"), ("C2H4", "Ethylene"), ("C3H8", "Propane")],
)
def test_a_formula_one_substance_has_needs_no_warning(fuels, formula, name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fuels.HHV(formula) == fuels.HHV(name)


@pytest.mark.parametrize(
    "formula, default, other",
    # The defaults docs/combustion-tables.md lists
    [("C2H6O", "Ethanol", "Dimethyl ether"),
     ("C3H6", "Propylene", "Cyclopropane"),
     ("C3H4", "Propyne", "Allene"),
     ("C4H10", "n-Butane", "Isobutane"),
     ("C4H8", "1-Butene", "Isobutene"),
     ("C4H6", "1,3-Butadiene", "2-Butyne"),
     ("C5H12", "n-Pentane", "Isopentane"),  # the textbook lists isopentane first
     ("C5H10", "1-Pentene", "Cyclopentane"),
     ("C6H14", "n-Hexane", "Isohexane"),
     ("C6H12", "1-Hexene", "Cyclohexane"),
     ("C7H16", "n-Heptane", "2-Methylhexane"),
     ("C8H18", "n-Octane", "Isooctane"),
     ("C8H10", "Ethylbenzene", "p-Xylene"),
     ("C3H7OH", "1-Propanol", "2-Propanol"),
     ("C4H10O", "1-Butanol", "Diethyl ether"),
     ("C3H6O", "Acetone", "Propylene oxide")],
)
def test_a_formula_isomers_share_gives_the_first_and_warns(fuels, formula, default, other):
    with pytest.warns(AmbiguousSubstanceWarning, match=f"{formula} could be .*{other}") as caught:
        value = fuels.HHV(formula)
    assert value == fuels.HHV(default)
    assert value != fuels.HHV(other)
    assert f"using {default}" in str(caught[0].message)
    assert caught[0].filename == __file__  # points at the lookup, not the library


def test_the_warning_repeats_on_every_lookup(fuels):
    with warnings.catch_warnings(record=True) as caught:
        for _ in range(3):
            fuels.HHV("C8H18")
    assert len(caught) == 3


def test_a_substance_in_two_phases_gives_the_gas_and_warns(formation):
    with pytest.warns(AmbiguousSubstanceWarning, match="gas and liquid; using the gas") as caught:
        value = formation.ho_f_molar("H2O")
    assert value == formation.ho_f_molar("H2O", "g")
    assert caught[0].filename == __file__
    with pytest.warns(AmbiguousSubstanceWarning, match="gas and solid"):
        formation.ho_f_molar("Naphthalene")


@pytest.mark.parametrize(
    "args, kwargs",
    [
        (("XYZ",), {}),
        (("C3H8", "l"), {}),  # propane is listed as a gas only
        (("CO2",), {"phase": "l"}),
    ],
)
def test_an_argument_that_matches_no_row_raises(formation, args, kwargs):
    with pytest.raises(ValueError, match="no row"):
        formation.ho_f_molar(*args, **kwargs)


def test_a_lookup_needs_a_row_and_real_columns(formation):
    with pytest.raises(TypeError):
        formation.ho_f_molar()
    with pytest.raises(TypeError, match="no column"):
        formation.ho_f_molar(species="CO2")


def test_unknown_table_name_raises():
    with pytest.raises(ValueError, match="formation"):
        combustion.Table("A26")


# Ideal-gas, air and Kp tables

R_U = 8.314472  # kJ/(kmol K), NASA's value


@pytest.fixture(scope="module")
def kp():
    return combustion.Table("Kp")


@pytest.mark.parametrize(
    "gas, h_298, dh_1000, s_1000",
    [
        # H(298.15) - H(0) (CODATA key values) and, at 1000 K, H - H(298.15)
        # and S at 1 bar (JANAF tables, 4th ed.), all in kJ and kmol
        ("N2", 8670, 21463, 228.170),
        ("O2", 8680, 22703, 243.578),
        ("CO2", 9365, 33397, 269.299),
        ("CO", 8671, 21686, 234.538),
        ("H2", 8468, 20680, 166.216),
        ("H2O", 9905, 26000, 232.738),
    ],
)
def test_ideal_gas_tables_hold_reference_values(gas, h_298, dh_1000, s_1000):
    table = combustion.Table(gas)
    h0 = magnitude(table.h_molar(Quantity(T0, "K")), "kJ/kmol")
    T = Quantity(1000, "K")
    assert h0 == pytest.approx(h_298, abs=2)  # zero at 0 K
    assert magnitude(table.h_molar(T), "kJ/kmol") - h0 == pytest.approx(dh_1000, abs=5)
    assert magnitude(table.so_molar(T), "kJ/kmol/K") == pytest.approx(s_1000, abs=0.01)


@pytest.mark.parametrize("gas", combustion.ideal_gases())
def test_ideal_gas_tables_agree_with_the_formation_table(formation, gas):
    table = combustion.Table(gas)
    T = Quantity(T0, "K")
    s = magnitude(formation.so_molar(gas, "g"), "kJ/kmol/K")
    assert magnitude(table.so_molar(T), "kJ/kmol/K") == pytest.approx(s, abs=0.006)
    h, u = (magnitude(f(T), "kJ/kmol") for f in (table.h_molar, table.u_molar))
    assert h - u == pytest.approx(R_U * T0, abs=0.1)


def test_an_ideal_gas_table_is_opened_by_name_or_formula():
    by_formula = combustion.Table("N2")
    assert by_formula.file == combustion.Table("Nitrogen").file == combustion.Table("nitrogen").file
    assert combustion.Table("H2O").file == combustion.GAS_DIR / "Water.csv"
    with pytest.warns(AmbiguousSubstanceWarning, match="C3H6 could be Propylene or Cyclopropane") as caught:
        assert combustion.Table("C3H6").file.name == "Propylene.csv"
    assert caught[0].filename == __file__
    with pytest.raises(ValueError, match="Ethanol"):  # a liquid fuel: no table
        combustion.Table("C2H5OH")
    with pytest.raises(ValueError, match="no combustion table named 'Xenon'"):
        combustion.Table("Xenon")


def test_an_ideal_gas_table_inverts():
    N2 = combustion.Table("N2")
    T = Quantity(1234.5, "K")
    assert magnitude(N2.T(h_molar=N2.h_molar(T)), "K") == pytest.approx(1234.5, abs=0.01)


def test_air_table():
    air = combustion.Table("air")
    T0_ = Quantity(T0, "K")
    assert magnitude(air.p_r(T0_), "") == pytest.approx(1)
    assert magnitude(air.v_r(T0_), "") == pytest.approx(1)
    T1, T2 = Quantity(300, "K"), Quantity(1200, "K")
    R = R_U / 28.9651  # kJ/(kg K), NASA's dry air
    # p_r follows from so along an isentrope, and v_r from p_r and T
    p_ratio = magnitude(air.p_r(T2) / air.p_r(T1), "")
    assert p_ratio == pytest.approx(
        np.exp(magnitude(air.so(T2) - air.so(T1), "kJ/kg/K") / R), rel=1e-4)
    assert magnitude(air.v_r(T2) / air.v_r(T1), "") == pytest.approx(
        (1200 / 300) / p_ratio, rel=1e-4)
    assert magnitude(air.h(T1) - air.u(T1), "kJ/kg") == pytest.approx(R * 300, abs=0.01)
    assert magnitude(air.gamma(T1), "") == pytest.approx(1.400, abs=0.001)
    assert magnitude(air.c_p(T1), "kJ/kg/K") == pytest.approx(1.005, abs=0.001)


@pytest.mark.parametrize("element", ["N2", "O2", "H2", "Ar"])
def test_ln_kf_of_a_reference_gas_is_zero(kp, element):
    assert magnitude(kp.ln_Kf(element, Quantity(2000, "K")), "") == 0


@pytest.mark.parametrize("gas", combustion.ideal_gases())
def test_ln_kf_at_25_degc_follows_from_the_gibbs_function_of_formation(formation, kp, gas):
    g_f = magnitude(formation.go_f_molar(gas, "g"), "kJ/kmol")
    ln_kf = magnitude(kp.ln_Kf(gas, Quantity(T0, "K")), "")
    assert ln_kf == pytest.approx(-g_f / (R_U * T0), abs=0.002)


@pytest.mark.parametrize(
    "reaction",
    ["H2<->2H", "O2<->2O", "N2<->2N", "H2O<->H2+1/2O2", "H2O<->1/2H2+OH",
     "CO2<->CO+1/2O2", "1/2N2+1/2O2<->NO", "CO + H2O <-> CO2 + H2",
     "CH4 + H2O <-> CO + 3 H2", "N2 + 3 H2 <-> 2 NH3"],
)
def test_kp_table_agrees_with_reactions(kp, reaction):
    from kilojoule import reactions

    for TK in (1000, 1650, 2500, 3975):
        T = Quantity(TK, "K")
        assert magnitude(kp.ln_Kp(reaction, T=T), "") == pytest.approx(
            magnitude(reactions.ln_Kp(reaction, T), ""), abs=0.02)


def test_kp_table_takes_reactions_reversed_multiplied_and_spelled_out(kp):
    T = Quantity(2500, "K")
    ln_kp = magnitude(kp.ln_Kp("O2<->2O", T=T), "")
    assert magnitude(kp.ln_Kp("2 O <-> O2", T), "") == pytest.approx(-ln_kp)
    assert magnitude(kp.ln_Kp("2 O2 <=> 4 O", T), "") == pytest.approx(2 * ln_kp)
    assert magnitude(kp.ln_Kp("Oxygen = 2 O", T), "") == pytest.approx(ln_kp)
    assert magnitude(kp.Kp("0.5 O2 ⇌ O", T), "") == pytest.approx(np.exp(ln_kp / 2))


def test_kp_table_gives_the_temperature_for_a_value(kp):
    T = kp.T(reaction="N2<->2N", ln_Kp=-12.67)
    assert magnitude(kp.ln_Kp("N2<->2N", T=T), "") == pytest.approx(-12.67, abs=1e-6)
    assert magnitude(kp.T("CO2 <-> CO + 1/2 O2", Kp=0.1), "K") == pytest.approx(
        magnitude(kp.T("CO2 <-> CO + 1/2 O2", ln_Kp=np.log(0.1)), "K"))
    with pytest.raises(ValueError, match="nowhere"):
        kp.T("O2 <-> 2 O", ln_Kp=100)


@pytest.mark.parametrize(
    "reaction, message",
    [("CO2 <-> CO + O2", "doesn't balance"), ("O2", "one arrow"),
     ("Xx <-> 2 X", "not a gas"), ("C2H5OH <-> C2H4 + H2O", "Ethanol")],
)
def test_kp_table_rejects_what_is_not_a_reaction_of_its_gases(kp, reaction, message):
    with pytest.raises(ValueError, match=message):
        kp.ln_Kp(reaction, Quantity(2000, "K"))
