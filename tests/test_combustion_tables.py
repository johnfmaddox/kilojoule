# -*- coding: utf-8 -*-
"""Tests for kilojoule.tables.combustion: the shipped formation and fuels
tables hold standard reference values, agree with each other and with
kilojoule.idealgas, and their lookups pick exactly the row asked for --
an argument that matches nothing raises instead of being ignored."""

import re
import warnings

import pandas as pd
import pytest

from kilojoule.idealgas import Properties
from kilojoule.tables import combustion
from kilojoule.units import Quantity

T0 = 298.15  # K
# C, H, O and N in their reference states: graphite, H2, O2, N2
ELEMENTS = {"C": ("C", 1), "H": ("H2", 0.5), "O": ("O2", 0.5), "N": ("N2", 0.5)}
ATOMIC_WEIGHT = {"C": 12.0107, "H": 1.00794, "O": 15.9994, "N": 14.0067}


@pytest.fixture(scope="module")
def formation():
    return combustion.Table("formation")


@pytest.fixture(scope="module")
def fuels():
    return combustion.Table("fuels")


def magnitude(value, units):
    return value.to(units).magnitude


def composition(formula):
    """{'C': 2, 'H': 6, 'O': 1} for C2H5OH: repeated elements add up"""
    counts = {}
    for element, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        counts[element] = counts.get(element, 0) + int(n or 1)
    return counts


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
    for row in rows(formation):
        counts = composition(row.formula)
        s_elements = sum(n * s_element[el] for el, n in counts.items())
        g_f = row.ho_f_molar.magnitude - T0 * (row.so_molar.magnitude - s_elements)
        # h_f and g_f are rounded to 1 kJ/kmol, each s to 0.01 kJ/(kmol K)
        entropies = 1 + sum(n * ELEMENTS[el][1] for el, n in counts.items())
        assert row.go_f_molar.magnitude == pytest.approx(
            g_f, abs=1 + T0 * 0.005 * entropies), row.substance


@pytest.mark.parametrize("name", ["formation", "fuels"])
def test_molar_masses_follow_from_formulas(name):
    for row in rows(combustion.Table(name)):
        M = sum(ATOMIC_WEIGHT[el] * n for el, n in composition(row.formula).items())
        assert row.M.magnitude == pytest.approx(M, abs=0.001), row.formula


def test_heating_values_follow_from_the_formation_table(fuels, formation):
    """HHV M = h_f(fuel) - x h_f(CO2) - y/2 h_f(H2O, l), and LHV likewise
    with water vapor, for each fuel whose phase the formation table lists"""
    h_f = {(row.formula, row.phase): row.ho_f_molar.magnitude for row in rows(formation)}
    h_co2, h_vapor, h_water = h_f["CO2", "g"], h_f["H2O", "g"], h_f["H2O", "l"]
    checked = []
    for row in rows(fuels):
        formulas = [row.formula, {"CH4O": "CH3OH", "C2H6O": "C2H5OH"}.get(row.formula)]
        key = next(((f, row.phase) for f in formulas if (f, row.phase) in h_f), None)
        if key is None:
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
    assert len(checked) >= 15, checked


@pytest.mark.parametrize(
    "fuel, HHV",
    # Commonly published higher heating values, MJ/kg, liquids as liquid
    [("Methane", 55.5), ("Hydrogen", 141.8), ("Octane", 47.9),
     ("Methanol", 22.7), ("Ethanol", 29.7), ("Benzene", 41.8)],
)
def test_heating_values(fuels, fuel, HHV):
    assert magnitude(fuels.HHV(fuel), "MJ/kg") == pytest.approx(HHV, rel=0.002)


@pytest.mark.parametrize(
    "fuel, density",
    # Densities at 20 degC, kg/L; gases have none
    [("Octane", 0.703), ("Methanol", 0.791), ("Ethanol", 0.789), ("Methane", None)],
)
def test_densities(fuels, fuel, density):
    if density is None:
        assert pd.isna(fuels.density(fuel).magnitude)
    else:
        assert magnitude(fuels.density(fuel), "kg/L") == pytest.approx(density, abs=0.002)


@pytest.mark.parametrize(
    "formula", ["CO2", "H2O", "CO", "CH4", "C2H4", "C2H6", "C3H8", "C4H10", "C6H6", "C8H18"]
)
def test_gas_values_agree_with_idealgas(formation, formula):
    """kilojoule.idealgas (PYroMat) carries the NASA data too, with the
    enthalpy of formation in h"""
    gas = Properties(formula)
    T = Quantity(T0, "K")
    h = magnitude(gas.h(T=T) * gas.mm, "kJ/kmol")
    s = magnitude(gas.s(T=T, p=Quantity(1, "bar")) * gas.mm, "kJ/kmol/K")
    assert h == pytest.approx(magnitude(formation.ho_f_molar(formula, "g"), "kJ/kmol"), abs=50)
    assert s == pytest.approx(magnitude(formation.so_molar(formula, "g"), "kJ/kmol/K"), abs=0.05)


def test_lookup_by_name_formula_or_keyword(formation, fuels):
    by_formula = formation.ho_f_molar("C8H18", "l")
    assert formation.ho_f_molar("n-Octane", "l") == by_formula
    assert formation.ho_f_molar(formula="C8H18", phase="l") == by_formula
    assert fuels.M("C8H18") == fuels.M("Octane")


def test_a_formula_with_two_phases_returns_both_rows(formation):
    both = formation.ho_f_molar("H2O")
    assert len(both) == 2


@pytest.mark.parametrize(
    "args, kwargs",
    [
        (("XYZ",), {}),
        (("C12H26", "l"), {}),  # n-dodecane is listed as a gas only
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
