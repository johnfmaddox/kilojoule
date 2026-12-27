# -*- coding: utf-8 -*-
"""Tests for kilojoule.idealgas: every way of giving a state reaches the
same answer, a lookup that doesn't fix the state says so instead of
returning nan, and keys that aren't properties of the gas are ignored.
Gases are named through the substance registry, evaluated natively from
NASA's fits (PYroMat where its range starts lower), with molar methods
and the substance's constants."""

import warnings

import numpy as np
import pytest

from kilojoule import substances
from kilojoule._backends import _nasa
from kilojoule.common import AmbiguousSubstanceWarning, MissingPropertyError

from kilojoule.idealgas import Properties
from kilojoule.units import Quantity

T1 = Quantity(500, "K")
p1 = Quantity(300, "kPa")


@pytest.fixture(scope="module", params=["Air", "N2", "CO2", "propane"])
def gas(request):
    """Air is a mixture of NASA species, N2 and CO2 single NASA species,
    and propane a PYroMat species"""
    return Properties(request.param)


@pytest.fixture(scope="module")
def state(gas):
    return dict(
        T=T1,
        p=p1,
        v=gas.v(T=T1, p=p1),
        d=gas.d(T=T1, p=p1),
        u=gas.u(T=T1),
        h=gas.h(T=T1),
        s=gas.s(T=T1, p=p1),
    )


@pytest.mark.parametrize(
    "given",
    [("h",), ("u",), ("p", "s"), ("v", "s"), ("d", "s"), ("p", "v"), ("p", "d"), ("h", "s"), ("u", "v")],
)
def test_temperature_from_any_properties_that_fix_it(gas, state, given):
    """T from (p, s), from h and from u used to fail with PYroMat 3, which
    removed the T_s and T_h functions kilojoule called."""
    T = gas.T(**{k: state[k] for k in given})
    assert T.to("K").magnitude == pytest.approx(500, rel=1e-9)


@pytest.mark.parametrize("given", [("T", "s"), ("T", "v"), ("T", "d"), ("h", "s"), ("u", "v"), ("v", "s")])
def test_pressure_from_any_two_properties_that_fix_it(gas, state, given):
    p = gas.p(**{k: state[k] for k in given})
    assert p.to("kPa").magnitude == pytest.approx(300, rel=1e-9)


@pytest.mark.parametrize("prop", ["h", "u", "s", "v", "cp", "cv", "gamma"])
def test_properties_from_pressure_and_entropy(gas, state, prop):
    """The isentropic-process lookup, s[2] = s[1] with p[2] known"""
    expected = getattr(gas, prop)(T=T1, p=p1)
    got = getattr(gas, prop)(p=p1, s=state["s"])
    assert got.to(expected.units).magnitude == pytest.approx(expected.magnitude, rel=1e-9)


@pytest.mark.parametrize(
    "prop, given, needs",
    [
        ("h", ("s",), "temperature"),
        ("cp", ("p",), "temperature"),
        ("T", ("v",), "temperature"),
        ("s", ("T", "h"), "at least 2"),  # h adds nothing to T
    ],
)
def test_a_lookup_that_does_not_fix_the_state_says_so(gas, state, prop, given, needs):
    """These used to return nan, or PYroMat's default pressure or temperature"""
    with pytest.raises(Exception, match=needs):
        getattr(gas, prop)(**{k: state[k] for k in given})


def test_keys_that_are_not_gas_properties_are_ignored(gas, state):
    """QuantityTable.fix passes a state's other columns (a mass flow rate, ...)"""
    mdot = Quantity(2, "kg/s")
    h = gas.h(p=p1, s=state["s"], mdot=mdot)
    assert h.to("kJ/kg").magnitude == pytest.approx(state["h"].to("kJ/kg").magnitude, rel=1e-9)
    with pytest.raises(ValueError, match="got p, mdot"):
        gas.h(p=p1, mdot=mdot)


# -- the registry and the sources


def mag(q, units):
    return q.to(units).magnitude


@pytest.mark.parametrize(
    "name", ["carbon dioxide", "Carbon_Dioxide", "CO2", "124-38-9", "CURLTUGMZLYLDI-UHFFFAOYSA-N"])
def test_any_name_the_registry_takes(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gas = Properties(name)
    assert gas.substance.name == "carbon dioxide"
    assert gas.fluid == name  # as given, for labels
    assert mag(gas.h(T=T1), "kJ/kg") == mag(Properties("CO2").h(T=T1), "kJ/kg")


@pytest.mark.parametrize("formula, name, other", [
    ("C3H6", "propylene", "cyclopropane"),  # PYroMat's C3H6 was cyclopropane
    ("C2H2", "acetylene", "vinylidene"),    # and its C2H2 vinylidene
    ("C4H10", "n-butane", "isobutane"),
])
def test_a_formula_isomers_share_gives_the_default_and_warns(formula, name, other):
    with pytest.warns(AmbiguousSubstanceWarning, match=f"taken as {name}.*{other}") as record:
        gas = Properties(formula, convention="formation")
    assert record[0].filename == __file__  # points at the line that named it
    assert gas.substance.name == name
    assert mag(gas.h_molar(T=Quantity(25, "degC")), "kJ/kmol") == pytest.approx(
        mag(substances.get(name).ho_f_molar, "kJ/kmol"), abs=60)


@pytest.mark.parametrize("name, error, match", [
    ("co", substances.UnknownSubstanceError, "did you mean 'CO"),
    ("H2O(L)", ValueError, "liquid water; for the ideal gas, write 'H2O'"),
    ("R134a", ValueError, r"no ideal-gas data for R134a.*realfluid.Properties\('R134a'\)"),
    ("JP-4", ValueError, "no ideal-gas data"),
    ("humid air", ValueError, r"humidair.Properties\(\) has it"),
])
def test_a_name_without_ideal_gas_data_says_why(name, error, match):
    with pytest.raises(error, match=match):
        Properties(name)


@pytest.mark.parametrize("name, source", [
    ("air", "NASA Glenn 2002"), ("nitrogen", "NASA Glenn 2002"), ("helium", "NASA Glenn 2002"),
    ("propylene", "NASA Glenn 2002"), ("propane", "PYroMat"), ("ethane", "PYroMat"),
])
def test_each_gas_names_its_source(name, source):
    gas = Properties(name)
    assert source in repr(gas)
    assert gas.source.startswith(f"{gas.substance}, ideal gas, {source}")
    key = "Martin2015" if source == "PYroMat" else "McBride2002"
    assert [r.key for r in gas.references] == [key]


def test_pyromat_keeps_the_range_below_nasas_fits():
    """NASA's propane fits start at 300 K (298.15 K here), PYroMat's at 200 K"""
    propane = Properties("propane")
    assert mag(propane.T_min, "K") == 200
    assert "NASA's fits for C3H8 start at 300 K" in propane.source
    T = Quantity(250, "K")
    assert mag(propane.T(h=propane.h(T=T)), "K") == pytest.approx(250, rel=1e-9)


def test_values_are_nasas_fits():
    for name in ["air", "nitrogen", "water", "hydroxyl", "helium"]:
        gas, native = Properties(name, convention="formation"), _nasa.IdealGas.of(name)
        for T in (200.0, 298.15, 1000.0, 3000.0):
            assert mag(gas.h_molar(T=Quantity(T, "K")), "kJ/kmol") == pytest.approx(
                native.h_molar(T), rel=1e-12, abs=1e-9)
            assert mag(gas.s_molar(T=Quantity(T, "K"), p=p1), "kJ/kmol/K") == pytest.approx(
                native.s_molar(T, 300.0), rel=1e-12)


def test_out_of_range_is_an_error():
    with pytest.raises(ValueError, match="cover 200 to 20000 K, not 150 K"):
        Properties("air").h(T=Quantity(150, "K"))
    with pytest.raises(ValueError, match="cover 200 to 6000 K, not 100 K"):
        Properties("propane").h(T=Quantity(100, "K"))


def test_h_includes_the_enthalpy_of_formation_under_formation():
    water = Properties("water", convention="formation")
    T0 = Quantity(25, "degC")
    assert mag(water.h_molar(T=T0), "kJ/kmol") == pytest.approx(-241826, abs=2)
    assert mag(water.h(T=T0) * water.M, "kJ/kmol") == pytest.approx(-241826, abs=2)
    assert mag(water.s_molar(T=T0, p=Quantity(1, "bar")), "kJ/kmol/K") == pytest.approx(
        188.83, abs=0.01)


# -- molar methods


@pytest.mark.parametrize("prop, molar", [
    ("h", "h_molar"), ("u", "u_molar"), ("cp", "cp_molar"), ("cv", "cv_molar")])
def test_molar_methods_are_the_specific_ones_times_M(gas, prop, molar):
    specific = getattr(gas, prop)(T=T1) * gas.M
    assert mag(getattr(gas, molar)(T=T1), "kJ/kmol" if "h" in prop or "u" in prop
               else "kJ/kmol/K") == pytest.approx(mag(specific, specific.units), rel=1e-12)


def test_molar_state_properties(gas, state):
    M = gas.M
    assert mag(gas.s_molar(T=T1, p=p1), "kJ/kmol/K") == pytest.approx(
        mag(state["s"] * M, "kJ/kmol/K"), rel=1e-12)
    assert mag(gas.v_molar(T=T1, p=p1) * gas.d_molar(T=T1, p=p1), "") == pytest.approx(1)
    assert mag(gas.v_molar(T=T1, p=p1), "m^3/kmol") == pytest.approx(
        mag(state["v"] * M, "m^3/kmol"), rel=1e-12)


@pytest.mark.parametrize("given", [("h_molar",), ("u_molar",), ("p", "s_molar"), ("d_molar", "s")])
def test_molar_values_fix_the_state_too(gas, state, given):
    M = gas.M
    molar = dict(state, h_molar=state["h"] * M, u_molar=state["u"] * M,
                 s_molar=state["s"] * M, d_molar=state["d"] / M)
    T = gas.T(**{k: molar[k] for k in given})
    assert mag(T, "K") == pytest.approx(500, rel=1e-9)


def test_arrays():
    air = Properties("air")
    T = Quantity(np.array([300.0, 500.0, 1000.0]), "K")
    h = air.h(T=T)
    assert h.magnitude.shape == (3,)
    assert mag(air.T(h=h), "K") == pytest.approx([300, 500, 1000], rel=1e-9)
    s = air.s(T=T, p=p1)
    assert mag(air.T(p=p1, s=s), "K") == pytest.approx([300, 500, 1000], rel=1e-9)


def test_english_units():
    air = Properties("air", unit_system="English_F")
    T = Quantity(540, "degR")
    assert air.h(T=T).units == Quantity(1, "Btu/lb_air").units
    assert air.s_molar(T=T, p=Quantity(14.7, "psi")).dimensionality == Quantity(
        1, "Btu/lbmol_air/degR").dimensionality
    assert mag(air.R, "Btu/lb/degR") == pytest.approx(0.06856, rel=1e-3)


# -- constants


def test_constants_of_the_substance():
    methane = Properties("methane")
    assert mag(methane.M, "kg/kmol") == pytest.approx(16.04, abs=0.01)
    assert mag(methane.R, "kJ/kg/K") == pytest.approx(8.314472 / 16.04246, rel=1e-4)
    assert mag(methane.ho_f_molar, "kJ/kmol") == pytest.approx(-74600, abs=10)
    assert mag(methane.HHV, "kJ/kg") == pytest.approx(55500, rel=0.01)
    assert mag(methane.T_critical, "K") == pytest.approx(190.56, abs=0.01)
    assert mag(methane.T_min, "K") == 200 and mag(methane.T_max, "K") == 6000
    assert methane.X == methane.Y == {"methane": 1.0}


def test_air_is_a_mixture():
    air = Properties("air")
    assert air.X == {"nitrogen": 0.78084, "oxygen": 0.209476, "argon": 0.009365,
                     "carbon dioxide": 0.000319}
    assert sum(air.Y.values()) == pytest.approx(1)
    assert air.Y["nitrogen"] == pytest.approx(0.7552, abs=1e-4)
    assert mag(air.M, "kg/kmol") == pytest.approx(28.965, abs=0.001)
    with pytest.raises(MissingPropertyError):
        air.HHV
