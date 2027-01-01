# -*- coding: utf-8 -*-
"""Tests for kilojoule.idealgas: every way of giving a state reaches the
same answer, a lookup that doesn't fix the state says so instead of
returning nan, and keys that aren't properties of the gas are ignored.
Gases are named through the substance registry, evaluated natively from
NASA's fits (CoolProp's ideal-gas part below them for some), with molar
methods and the substance's constants."""

import math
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
    and propane one with CoolProp's values below 298.15 K"""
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
    """T from any two properties that fix the state, or one that depends only
    on T"""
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
    """An error, not nan or a default pressure or temperature"""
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
    ("C3H6", "propylene", "cyclopropane"),
    ("C2H2", "acetylene", "vinylidene"),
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
    ("acetaldehyde", "NASA Glenn 2002"), ("propane", "NASA Glenn 2002, CoolProp below 298.15 K"),
    ("R32", "NASA Glenn 2002, CoolProp below 298.15 K"),
])
def test_each_gas_names_its_source(name, source):
    gas = Properties(name)
    assert source in repr(gas)
    assert gas.source.startswith(f"{gas.substance}, ideal gas, {source}")
    cited = [r.key for r in gas.references]
    assert cited[0] == "McBride2002" and len(cited) == (2 if "CoolProp" in source else 1)


BELOW = {sub.name: sub for sub in substances.all_substances() if sub.ideal_gas == "nasa+coolprop"}


def test_some_gases_go_on_below_nasas_fits():
    assert len(BELOW) == 49 and {"propane", "ethane", "benzene", "R14", "nitrous oxide", "R32", "isobutane",
                                 "sulfur dioxide"} <= set(BELOW)
    assert mag(Properties("propane").T_min, "K") == pytest.approx(85.525, abs=0.01)
    assert mag(Properties("benzene").T_min, "K") == pytest.approx(278.67, abs=0.01)  # where CoolProp's equation starts
    assert "NASA's C3H8, 298.15 to 6000 K, and the ideal-gas part of CoolProp's equation of state for " \
           "n-Propane (" in Properties("propane").source
    # and the other gases NASA starts at 298.15 K stop there
    with pytest.raises(ValueError, match="cover 298.15 to 6000 K, not 250 K"):
        Properties("acetaldehyde").h(T=Quantity(250, "K"))


@pytest.mark.parametrize("name", sorted(BELOW))
def test_a_gas_below_nasas_fits_joins_them(name):
    gas = Properties(name, convention="formation")
    native = _nasa.IdealGas.of(name)
    join, below = Quantity(298.15, "K", exact=True), Quantity(298.15 - 1e-6, "K", exact=True)
    at_1_bar = Quantity(100, "kPa")
    # at the join and above it, NASA's
    for T in (298.15, 500.0):
        assert mag(gas.h_molar(T=Quantity(T, "K")), "kJ/kmol") == pytest.approx(native.h_molar(T), rel=1e-12)
    # no step in h or s, and one of less than 1 % in c_p
    assert mag(gas.h_molar(T=below) - gas.h_molar(T=join), "kJ/kmol") == pytest.approx(0, abs=1e-2)
    assert mag(gas.s_molar(T=below, p=at_1_bar) - gas.s_molar(T=join, p=at_1_bar), "kJ/kmol/K") == pytest.approx(0, abs=1e-4)
    assert mag(gas.cp_molar(T=below), "kJ/kmol/K") == pytest.approx(native.cp_molar(298.15), rel=0.01)
    # dh = c_p dT = T ds, at a temperature below it, and every way back to that temperature
    T = 0.5*(mag(gas.T_min, "K") + 298.15)
    h = [mag(gas.h_molar(T=Quantity(T + dT, "K")), "kJ/kmol") for dT in (-0.5, 0.5)]
    s = [mag(gas.s_molar(T=Quantity(T + dT, "K"), p=at_1_bar), "kJ/kmol/K") for dT in (-0.5, 0.5)]
    cp = mag(gas.cp_molar(T=Quantity(T, "K")), "kJ/kmol/K")
    assert h[1] - h[0] == pytest.approx(cp, rel=1e-4) and T*(s[1] - s[0]) == pytest.approx(cp, rel=1e-4)
    state = Quantity(T, "K")
    assert mag(gas.T(h=gas.h(T=state)), "K") == pytest.approx(T, rel=1e-9)
    assert mag(gas.T(s=gas.s(T=state, p=p1), p=p1), "K") == pytest.approx(T, rel=1e-9)
    # an array across the join
    across = gas.h_molar(T=Quantity(np.array([T, 298.15, 400.0]), "K"))
    assert mag(across, "kJ/kmol") == pytest.approx(
        [mag(gas.h_molar(T=Quantity(t, "K")), "kJ/kmol") for t in (T, 298.15, 400.0)])


def _below(gas, T):
    """c_p (kJ/kmol/K) at temperature `T` (K)"""
    return mag(gas.cp_molar(T=Quantity(T, "K", exact=True)), "kJ/kmol/K")


@pytest.mark.parametrize("name, published", [  # c_p in J/mol/K at temperatures in K
    # Selected values of the Thermodynamics Research Center (1997)
    ("propylene", {100: 39.07, 150: 44.34, 200: 50.24, 273.15: 60.47}), ("ethanol", {200: 52.02, 273.15: 61.46}),
    ("1-butene", {200: 65.19, 273.15: 80.03}), ("isobutene", {150: 56.83, 200: 67.34, 273.15: 82.72}),
    ("cis-2-butene", {150: 55.45, 200: 61.73, 273.15: 74.89}), ("trans-2-butene", {200: 69.41, 273.15: 82.76}),
    ("propyne", {273.15: 57.65}), ("ethylbenzene", {200: 88.54, 273.15: 116.88}),
    ("toluene", {200: 69.85, 273.15: 94.68}),  # Draeger (1985)
    # Scott (1974)
    ("n-pentane", {200: 93.55, 273.15: 112.55}), ("isopentane", {200: 84.94, 273.15: 110.37}),
    ("neopentane", {273.15: 111.63}), ("n-hexane", {200: 110.58, 273.15: 133.55}),
    ("n-heptane", {200: 127.65, 273.15: 154.64}),
    ("isobutane", {150: 60.29, 200: 71.84, 273.15: 89.91}), ("n-butane", {150: 67.32, 200: 76.44}),  # Chen (1975)
    ("propane", {100: 41.30, 150: 48.79, 200: 56.07, 273.15: 68.74}),  # Chao (1973)
    ("acetone", {200: 61.20, 273.15: 71.09}), ("dimethyl ether", {150: 48.99, 200: 54.47, 273.15: 62.56}),  # Chao (1986)
    ("ethane", {100: 35.70, 200: 42.30}), ("cyclopentane", {200: 54.19}),  # Gurvich (1989), Dorofeeva (1986)
])
def test_values_below_nasas_fits_are_the_published_ones(name, published):
    # statistical calculations listed by the NIST Chemistry WebBook (SRD 69), made from spectra and
    # measurements of the gas, and not from CoolProp's or NASA's fits
    gas = Properties(name)
    assert [_below(gas, T) for T in published] == pytest.approx(list(published.values()), rel=0.015)


#: the fundamental frequencies of rigid molecules, cm⁻¹, and how many vibrations have each
FREQUENCIES = {
    "hydrogen chloride": [(2886, 1)],
    "chlorine": [(557, 1)],
    "fluorine": [(894, 1)],
    "hydrogen sulfide": [(2615, 1), (1183, 1), (2626, 1)],
    "sulfur dioxide": [(1151, 1), (518, 1), (1362, 1)],
    "carbonyl sulfide": [(859, 1), (520, 2), (2062, 1)],
    "heavy water": [(2671, 1), (1178, 1), (2788, 1)],
    "nitrous oxide": [(1285, 1), (589, 2), (2224, 1)],
    "R11": [(1085, 1), (535, 1), (350, 1), (847, 2), (394, 2), (241, 2)],
    "R12": [(f, 1) for f in (1101, 667, 458, 262, 322, 1159, 446, 902, 437)],
    "R13": [(1105, 1), (781, 1), (476, 1), (1212, 2), (563, 2), (350, 2)],
    "R14": [(909, 1), (435, 2), (1283, 3), (631, 3)],
    "R21": [(f, 1) for f in (3023, 1313, 1079, 744, 457, 277, 1242, 807, 366)],
    "R22": [(f, 1) for f in (3021, 1311, 1105, 809, 596, 422, 1347, 1116, 365)],
    "R23": [(3036, 1), (1117, 1), (700, 1), (1372, 2), (1152, 2), (507, 2)],
    "R32": [(f, 1) for f in (2948, 1508, 1113, 529, 1262, 3014, 1178, 1435, 1090)],
    "R40": [(2937, 1), (1355, 1), (732, 1), (3039, 2), (1452, 2), (1017, 2)],
    "R41": [(2930, 1), (1464, 1), (1049, 1), (3006, 2), (1467, 2), (1182, 2)],
    "R1123": [(f, 1) for f in (3150, 1788, 1362, 1264, 1171, 929, 623, 485, 232, 750, 555, 305)],
    "ethylene oxide": [(f, 1) for f in (3006, 1498, 1271, 1120, 877, 3063, 1300, 860, 3006, 1472, 1151, 892, 3065,
                                        1142, 822)],
    "sulfur hexafluoride": [(774, 1), (642, 2), (948, 3), (616, 3), (525, 3), (347, 3)],
    "benzene": [(f, 1) for f in (3062, 992, 1326, 673, 3068, 1010, 995, 703, 1310, 1150)] + [
        (f, 2) for f in (849, 3063, 1486, 1038, 3047, 1596, 1178, 606, 975, 410)],
    "vinyl chloride": [(f, 1) for f in (3121, 3086, 3030, 1608, 1369, 1279, 1030, 720, 395, 941, 896, 620)],
}


@pytest.mark.parametrize("name", FREQUENCIES)
def test_values_below_nasas_fits_follow_from_the_molecules_vibrations(name):
    """c_p of a rigid rotor and harmonic oscillators: 5/2 R and 1/2 R for each way to turn, and for each
    vibration R·x²·eˣ/(eˣ - 1)², with x = hcν/kT"""
    vibrations, atoms = FREQUENCIES[name], sum(BELOW[name].composition.values())
    linear = sum(count for _, count in vibrations) == 3*atoms - 5
    assert linear or sum(count for _, count in vibrations) == 3*atoms - 6

    def expected(T):
        x = np.array([1.438777*f/T for f, _ in vibrations])
        return 8.314463*((3.5 if linear else 4.0) + sum(
            count*xi**2*math.exp(-xi)/(1 - math.exp(-xi))**2 for xi, (_, count) in zip(x, vibrations)))

    gas = Properties(name)
    # the frequencies are right: NASA's values above 298.15 K follow from them too
    assert [_below(gas, T) for T in (300, 400)] == pytest.approx([expected(T) for T in (300, 400)], rel=6e-3)
    T = np.linspace(mag(gas.T_min, "K") + 0.01, 298.0, 12)
    assert _below(gas, T) == pytest.approx(np.array([expected(t) for t in T]), rel=0.015)


def test_a_gas_stops_where_coolprops_values_drift_off():
    for name, lowest in {"1-butene": 200, "R1123": 260, "vinyl chloride": 225}.items():
        gas = Properties(name)
        assert mag(gas.T_min, "K") == lowest
        with pytest.raises(ValueError, match=f"cover {lowest} to 6000 K"):
            gas.h(T=Quantity(lowest - 5, "K"))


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
    with pytest.raises(ValueError, match="cover 85.525 to 6000 K, not 80 K"):
        Properties("propane").h(T=Quantity(80, "K"))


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
