"""Tests for kilojoule.conventions: one zero of h and s per substance, the
same in idealgas, realfluid and humidair (D15, D16, D18)"""

import warnings

import pytest

from kilojoule import conventions, humidair, idealgas, params, realfluid, setup
from kilojoule._params import ParameterError
from kilojoule.common import AmbiguousSubstanceWarning
from kilojoule.conventions import ConventionError
from kilojoule.units import Quantity

T0 = Quantity(0, "degC")
T25 = Quantity(25, "degC")
ATM = Quantity(101.325, "kPa")
LOW = Quantity(1, "Pa")


def mag(q, units):
    return q.to(units).magnitude


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    params.reset()
    conventions._session.clear()
    yield
    params.reset()
    conventions._session.clear()


def write_toml(tmp_path, text):
    (tmp_path / "kilojoule.toml").write_text(text, encoding="utf-8")


# -- the standard convention, the default


def test_the_default_is_standard():
    assert params["properties.convention"] == "standard"
    for obj in (idealgas.Properties("air"), realfluid.Properties("air"), humidair.Properties()):
        assert obj.convention == "standard"


def test_air_is_zero_at_0C_and_1_atm_in_realfluid_and_humidair():
    air, humid = realfluid.Properties("air"), humidair.Properties()
    dry = Quantity(0, "kg_water/kg_dry_air")
    assert mag(air.h(T=T0, p=ATM), "kJ/kg") == pytest.approx(0, abs=1e-6)
    assert mag(air.s(T=T0, p=ATM), "kJ/kg/K") == pytest.approx(0, abs=1e-9)
    assert mag(humid.h(T=T0, w=dry), "kJ/kg_dry_air") == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("name, T", [("air", 400), ("CO2", 500), ("water", 500),
                                     ("nitrogen", 300), ("methane", 600)])
def test_ideal_gas_and_real_fluid_agree_at_low_pressure(name, T):
    """exactly at 25 degC, where the zeros are tied; elsewhere as closely
    as NASA's fits and CoolProp's ideal-gas parts agree"""
    ig, rf = idealgas.Properties(name), realfluid.Properties(name)
    T = Quantity(T, "K")
    assert mag(ig.h(T=T), "kJ/kg") == pytest.approx(mag(rf.h(T=T, p=LOW), "kJ/kg"),
                                                    rel=1e-3, abs=0.2)
    p = Quantity(10, "Pa")
    assert mag(ig.s(T=T, p=p), "kJ/kg/K") == pytest.approx(mag(rf.s(T=T, p=p), "kJ/kg/K"),
                                                          rel=1e-3, abs=2e-3)


def test_water_has_the_steam_tables_zero_and_r134a_iir():
    water = realfluid.Properties("water")
    assert mag(water.u(T=Quantity(273.16, "K"), x=0), "kJ/kg") == pytest.approx(0, abs=1e-6)
    assert mag(water.h(T=T25, x=0), "kJ/kg") == pytest.approx(104.83, abs=0.01)
    assert mag(idealgas.Properties("H2O").h(T=T25), "kJ/kg") == pytest.approx(2548, abs=1)
    assert mag(realfluid.Properties("R134a").h(T=T0, x=0), "kJ/kg") == pytest.approx(200, abs=1e-4)


def test_gases_coolprop_lacks_keep_the_formation_basis():
    oh = idealgas.Properties("OH")
    assert mag(oh.h_molar(T=T25), "kJ/kmol") == pytest.approx(mag(oh.ho_f_molar, "kJ/kmol"),
                                                            abs=1)


# -- formation and legacy


def test_formation_gives_the_enthalpy_of_formation_in_every_module():
    ig = idealgas.Properties("water", convention="formation")
    rf = realfluid.Properties("water", convention="formation")
    assert mag(ig.h_molar(T=T25), "kJ/kmol") == pytest.approx(-241826, abs=2)
    assert mag(rf.h(T=T25, x=0), "kJ/kg") == pytest.approx(-15866, abs=5)  # liquid
    hot = Quantity(500, "K")
    assert mag(rf.h(T=hot, p=LOW), "kJ/kg") == pytest.approx(mag(ig.h(T=hot), "kJ/kg"), abs=0.2)
    air = idealgas.Properties("air", convention="formation")
    assert mag(air.h(T=T25), "kJ/kg") == pytest.approx(-4.33, abs=0.01)  # its CO2


def test_formation_without_formation_data_is_an_error():
    with pytest.raises(ConventionError, match='no enthalpy of formation for R134a.*"standard"'):
        realfluid.Properties("R134a", convention="formation")


def test_legacy_keeps_each_modules_own_zero():
    assert mag(realfluid.Properties("air", convention="legacy").h(T=T0, p=ATM), "kJ/kg") == (
        pytest.approx(399.29, abs=0.01))
    assert mag(idealgas.Properties("air", convention="legacy").h(T=T0), "kJ/kg") == (
        pytest.approx(-29.44, abs=0.01))


@pytest.mark.parametrize("convention", ["standard", "formation", "legacy"])
def test_differences_and_inverses_dont_depend_on_the_convention(convention):
    T1, T2, p = Quantity(300, "K"), Quantity(600, "K"), Quantity(200, "kPa")
    rf = realfluid.Properties("air", convention=convention)
    ig = idealgas.Properties("air", convention=convention)
    rf0 = realfluid.Properties("air", convention="legacy")
    ig0 = idealgas.Properties("air", convention="legacy")
    assert mag(rf.h(T=T2, p=p) - rf.h(T=T1, p=p), "kJ/kg") == pytest.approx(
        mag(rf0.h(T=T2, p=p) - rf0.h(T=T1, p=p), "kJ/kg"), rel=1e-9)
    assert mag(ig.s(T=T2, p=p) - ig.s(T=T1, p=p), "kJ/kg/K") == pytest.approx(
        mag(ig0.s(T=T2, p=p) - ig0.s(T=T1, p=p), "kJ/kg/K"), rel=1e-9)
    for gas in (rf, ig):
        h, s = gas.h(T=T2, p=p), gas.s(T=T2, p=p)
        assert mag(gas.T(h=h, p=p), "K") == pytest.approx(600, rel=1e-7)
        assert mag(gas.T(s=s, p=p), "K") == pytest.approx(600, rel=1e-7)
    h_molar = rf.h_molar(T=T2, p=p)
    assert mag(rf.T(h_molar=h_molar, p=p), "K") == pytest.approx(600, rel=1e-7)


def test_humid_air_moves_with_its_humidity_ratio():
    standard, legacy = humidair.Properties(), humidair.Properties(convention="legacy")
    formation = humidair.Properties(convention="formation")
    assert mag(standard.h(T=T25, rel_hum=0.5), "kJ/kg_dry_air") == pytest.approx(
        mag(legacy.h(T=T25, rel_hum=0.5), "kJ/kg_dry_air"))
    h = formation.h(T=T25, rel_hum=0.5)
    w = formation.w(T=T25, rel_hum=0.5)
    # dry air's formation value plus w times water vapor's
    assert mag(h, "kJ/kg_dry_air") == pytest.approx(-137.8, abs=0.2)
    assert mag(formation.T(h=h, w=w), "K") == pytest.approx(298.15, rel=1e-6)
    water = realfluid.Properties("water", convention="formation")
    assert mag(water.h(T=T25, x=1), "kJ/kg_water") == pytest.approx(-13425, abs=2)
    with pytest.raises(ValueError, match="needs w as well"):
        formation.T(h=h, rel_hum=0.5)


# -- choosing one


def test_setup_and_params_choose_the_sessions_convention(capsys):
    setup("thermo", convention="formation")
    assert "convention 'formation'" in capsys.readouterr().out
    assert realfluid.Properties("water").convention == "formation"
    setup("thermo", quiet=True)  # re-running without it goes back to standard
    assert realfluid.Properties("water").convention == "standard"
    with pytest.raises(ParameterError, match="No convention named 'formaton'.*Built in"):
        params["properties.convention"] = "formaton"


ME321 = """
[conventions.me321]
base = "standard"
R134a = "ASHRAE"
nitrogen = { T = "0 degC", p = "1 atm", h = "0 kJ/kg", s = "0 kJ/kg/K" }
CO2 = "formation"

[profiles.course]
convention = "me321"
"""


def test_a_convention_defined_in_a_file(tmp_path, capsys):
    write_toml(tmp_path, ME321)
    r134a = realfluid.Properties("R134a", convention="me321")
    assert mag(r134a.h(T=Quantity(-40, "degC"), x=0), "kJ/kg") == pytest.approx(0, abs=1e-6)
    n2 = realfluid.Properties("N2", convention="me321")
    assert mag(n2.h(T=T0, p=ATM), "kJ/kg") == pytest.approx(0, abs=1e-6)
    co2 = idealgas.Properties("CO2", convention="me321")
    assert mag(co2.h_molar(T=T25), "kJ/kmol") == pytest.approx(-393510, abs=10)
    assert "ASHRAE" in r134a.source and "'me321'" in r134a.source
    setup("thermo", profile="course")
    out = capsys.readouterr().out
    assert "convention 'me321' from kilojoule.toml" in out
    assert realfluid.Properties("R134a").convention == "me321"


@pytest.mark.parametrize("body, message", [
    ('base = "steam"', "base = 'steam' isn't one of"),
    ('R134a = "IIRR"', "R134a = 'IIRR': give one of"),
    ('R134a = { T = "0 degC" }', "needs T and one of p or x"),
    ('R134a = { T = 273.15, x = 0 }', "give T with its units"),
    ('OH = "IIR"', "CoolProp doesn't have hydroxyl"),
    ('unobtainium = "formation"', "unobtainium"),
])
def test_a_convention_that_cant_be_used(tmp_path, body, message):
    write_toml(tmp_path, f"[conventions.bad]\n{body}\n")
    with pytest.raises(ConventionError, match=message):
        realfluid.Properties("water", convention="bad")


def test_built_in_names_cant_be_redefined():
    with pytest.raises(ConventionError, match="built in and can't be redefined"):
        conventions.parse("standard", {"water": "formation"})


# -- realfluid on the registry


@pytest.mark.parametrize("name", ["water", "Water", "H2O", "7732-18-5"])
def test_realfluid_takes_any_name_the_registry_does(name):
    water = realfluid.Properties(name)
    assert water.substance.name == "water"
    assert water.fluid == name  # as the notebook wrote it
    assert mag(water.h(T=T25, x=0), "kJ/kg") == pytest.approx(104.83, abs=0.01)


def test_realfluid_errors_say_where_to_go():
    with pytest.raises(ValueError, match=r"idealgas.Properties\('hydroxyl'\)"):
        realfluid.Properties("OH")
    with pytest.raises(ValueError, match=r"humidair.Properties\(\)"):
        realfluid.Properties("humid air")


def test_realfluid_ambiguous_formula_warns_at_the_callers_line():
    with pytest.warns(AmbiguousSubstanceWarning, match="n-butane") as record:
        realfluid.Properties("C4H10")
    assert record[0].filename == __file__


def test_coolprop_strings_pass_through_under_coolprops_zero():
    water = realfluid.Properties("HEOS::Water")
    assert mag(water.h(T=T25, x=0), "kJ/kg") == pytest.approx(104.83, abs=0.01)
    with pytest.raises(ConventionError, match="only the 'standard' and 'legacy'"):
        realfluid.Properties("HEOS::Water", convention="formation")


def test_humid_airs_water_methods_are_deprecated_with_a_matching_water_object():
    from kilojoule.common import KilojouleDeprecationWarning

    T25 = Quantity(25, "degC")
    formation = humidair.Properties(convention="formation")
    with pytest.warns(KilojouleDeprecationWarning, match=r"humidair's h_w\(\) is deprecated") as caught:
        h_w = formation.h_w(T=T25, x=1)
    assert "realfluid.Properties(\"water\", convention='formation')" in str(caught[0].message)
    water = realfluid.Properties("water", convention="formation")
    assert mag(h_w, "kJ/kg_water") == pytest.approx(mag(water.h(T=T25, x=1), "kJ/kg_water"))
    with pytest.warns(KilojouleDeprecationWarning, match=r"s_w\(\)") as caught:
        humidair.Properties().s_w(T=T25, x=0)
    assert 'realfluid.Properties("water")' in str(caught[0].message)
    with pytest.warns(KilojouleDeprecationWarning, match=r"v_w\(\)"):
        humidair.Properties().v_w(T=T25, x=0)
