# -*- coding: utf-8 -*-
"""Tests for kilojoule.aliases: every property module names its
properties in full, with the same fixed short names and the same
adjustable shortcuts (k and conductivity for the thermal conductivity,
gamma for the ratio of specific heats), which a notebook can change for
the session or for one object."""

import pytest

from kilojoule import aliases, diffusion, humidair, idealgas, realfluid, solid
from kilojoule.units import Quantity

T = Quantity(300, "K")
p = Quantity(1, "atm")


def mag(q, units=""):
    return q.to(units).magnitude


@pytest.fixture(autouse=True)
def default_shortcuts():
    aliases.reset()
    yield
    aliases.reset()


@pytest.fixture(scope="module")
def objects():
    return {
        "realfluid": realfluid.Properties("Air"),
        "idealgas": idealgas.Properties("Air"),
        "humidair": humidair.Properties(),
        "solid": solid.Properties("copper"),
        "liquid": realfluid.Properties("mercury"),
        "diffusion": diffusion.Properties("H2O", "air"),
    }


def test_every_full_name_is_described_and_short_names_are_unique():
    shorts = [s for _, names in aliases.NAMES.values() for s in names]
    assert len(shorts) == len(set(shorts))
    assert not set(shorts) & set(aliases.NAMES)
    for name, (what, _) in aliases.NAMES.items():
        assert name.isidentifier() and name == name.lower() and what
    assert dict(aliases.DEFAULTS) == {"k": "thermal_conductivity",
                                      "conductivity": "thermal_conductivity",
                                      "gamma": "heat_capacity_ratio",
                                      "emissivity": "total_hemispherical_emissivity",
                                      "epsilon": "total_hemispherical_emissivity"}


@pytest.mark.parametrize("module, full, short", [
    ("realfluid", "specific_enthalpy", "h"), ("realfluid", "density", "rho"),
    ("realfluid", "isobaric_specific_heat", "Cp"), ("realfluid", "dynamic_viscosity", "mu"),
    ("realfluid", "prandtl_number", "Pr"), ("realfluid", "heat_capacity_ratio", "heat_ratio"),
    ("idealgas", "specific_entropy", "s"), ("idealgas", "heat_capacity_ratio", "heat_ratio"),
    ("humidair", "relative_humidity", "phi"), ("humidair", "humidity_ratio", "omega"),
    ("solid", "thermal_diffusivity", "alpha"), ("diffusion", "mass_diffusivity", "D_AB"), ("liquid", "isobaric_expansion_coefficient", "beta"),
])
def test_a_short_name_is_the_same_method_as_the_full_name(objects, module, full, short):
    obj = objects[module]
    assert getattr(type(obj), short) is getattr(type(obj), full)


def test_k_is_the_thermal_conductivity_and_gamma_the_heat_capacity_ratio_everywhere(objects):
    air, ha = objects["realfluid"], objects["humidair"]
    assert air.k(T=T, p=p) == air.thermal_conductivity(T=T, p=p) == air.conductivity(T=T, p=p)
    assert mag(air.k(T=T, p=p), "W/m/K") == pytest.approx(0.0264, rel=0.01)
    assert mag(air.gamma(T=T, p=p)) == pytest.approx(1.40, rel=0.01)
    assert mag(objects["idealgas"].gamma(T=T)) == pytest.approx(1.40, rel=0.01)
    assert mag(ha.gamma(T=T, rel_hum=0.5)) == pytest.approx(1.40, rel=0.01)
    assert mag(ha.k(T=T, rel_hum=0.5), "W/m/K") == pytest.approx(0.0263, rel=0.02)
    assert objects["solid"].k(T) == objects["solid"].thermal_conductivity(T)
    assert objects["liquid"].k(T) == objects["liquid"].conductivity(T)


def test_idealgas_k_explains_where_the_heat_capacity_ratio_went(objects):
    with pytest.raises(AttributeError, match="use gamma or heat_capacity_ratio"):
        objects["idealgas"].k(T=T)
    assert not hasattr(objects["idealgas"], "k")  # states.fix skips the column


def test_a_property_a_module_lacks_says_so(objects):
    with pytest.raises(AttributeError, match="no electrical conductivity"):
        objects["realfluid"].electrical_conductivity
    with pytest.raises(AttributeError, match="no wet-bulb temperature, which 'T_wb'"):
        objects["realfluid"].T_wb
    with pytest.raises(AttributeError, match="Did you mean 'specific_enthalpy'"):
        objects["realfluid"].specific_enthalphy


def test_keywords_take_full_names(objects):
    water = realfluid.Properties("Water")
    T_sat = Quantity(100, "degC")
    assert water.specific_enthalpy(temperature=T_sat, quality=0) == water.h(T=T_sat, x=0)
    ha = objects["humidair"]
    assert ha.w(temperature=T, relative_humidity=0.5) == ha.w(T=T, rel_hum=0.5)
    assert objects["idealgas"].h(temperature=T) == objects["idealgas"].h(T=T)
    assert objects["solid"].k(temperature=T) == objects["solid"].k(T)
    assert objects["liquid"].rho(temperature=T, pressure=p) == objects["liquid"].rho(T)
    with pytest.raises(TypeError, match="same property"):
        water.h(T=T, temperature=T, p=p)


def test_session_shortcuts_can_be_changed_added_removed_and_reset(objects):
    air = objects["realfluid"]
    aliases.set(k="heat_capacity_ratio", lam="thermal_conductivity", conductivity=None)
    assert air.k(T=T, p=p) == air.gamma(T=T, p=p)
    assert air.lam(T=T, p=p) == air.thermal_conductivity(T=T, p=p)
    assert "lam" in dir(air) and "conductivity" not in dir(air)
    with pytest.raises(AttributeError):
        air.conductivity
    expected = {**aliases.DEFAULTS, "k": "heat_capacity_ratio", "lam": "thermal_conductivity"}
    del expected["conductivity"]
    assert aliases.current() == expected
    aliases.reset()
    assert aliases.current() == dict(aliases.DEFAULTS)
    assert "lam" not in dir(air)


def test_conductivity_can_mean_electrical_conductivity(objects):
    aliases.set(conductivity="electrical_conductivity")
    with pytest.raises(AttributeError, match="no electrical conductivity, which 'conductivity'"):
        objects["solid"].conductivity(T)
    assert objects["solid"].k(T) == objects["solid"].thermal_conductivity(T)


def test_one_object_can_have_its_own_shortcuts():
    air = realfluid.Properties("Air", aliases={"k": "heat_capacity_ratio", "gamma": None})
    other = realfluid.Properties("Air")
    assert air.k(T=T, p=p) == other.gamma(T=T, p=p)
    assert other.k(T=T, p=p) == other.thermal_conductivity(T=T, p=p)
    with pytest.raises(AttributeError):
        air.gamma
    gas = idealgas.Properties("Air", aliases={"k": "heat_capacity_ratio"})
    assert gas.k(T=T) == gas.gamma(T=T)
    hg = realfluid.Properties("mercury", aliases={"lam": "thermal_conductivity"})
    assert hg.lam(T) == hg.k(T)


@pytest.mark.parametrize("shortcut, target, message", [
    ("T", "pressure", "fixed short name for temperature"),
    ("heat_ratio", "thermal_conductivity", "fixed short name"),
    ("density", "pressure", "full name"),
    ("fluid", "pressure", "already an attribute"),
    ("source", "pressure", "already an attribute"),
    ("_k", "pressure", "underscore"),
    ("class", "pressure", "Python name"),
    ("lam", "conductivity_thermal", "Did you mean 'thermal_conductivity'"),
    ("lam", "c_p", "Give the full name: 'isobaric_specific_heat'"),
    ("lam", "k", "Give the full name: 'thermal_conductivity'"),
])
def test_invalid_shortcuts_are_refused(shortcut, target, message):
    with pytest.raises(ValueError, match=message):
        aliases.set(**{shortcut: target})
    with pytest.raises(ValueError, match=message):
        realfluid.Properties("Air", aliases={shortcut: target})
    assert aliases.current() == dict(aliases.DEFAULTS)


def test_canonical_resolves_any_name():
    assert aliases.canonical("rho") == "density"
    assert aliases.canonical("k") == "thermal_conductivity"
    assert aliases.canonical("k", {"k": "heat_capacity_ratio"}) == "heat_capacity_ratio"
    assert aliases.canonical("specific_enthalpy") == "specific_enthalpy"
    assert aliases.canonical("nothing") is None


def test_humid_air_specific_heats_and_kinematic_viscosity():
    ha = humidair.Properties()
    T25 = Quantity(25, "degC")
    assert mag(ha.nu(T=T25, rel_hum=0.5), "m^2/s") == pytest.approx(1.56e-5, rel=0.01)
    cp_ha, cv_ha = ha.cp_ha(T=T25, rel_hum=0.5), ha.cv_ha(T=T25, rel_hum=0.5)
    assert mag(cp_ha / cv_ha) == pytest.approx(mag(ha.gamma(T=T25, rel_hum=0.5)))
    assert mag(ha.cp(T=T25, rel_hum=0.5) / ha.cv(T=T25, rel_hum=0.5)) == pytest.approx(1.40, rel=0.01)
    ha.p = Quantity(90, "kPa")
    assert ha.pressure == Quantity(90, "kPa")


def test_realfluid_thermal_diffusivity_is_in_square_metres_per_second():
    air = realfluid.Properties("Air")
    assert air.alpha(T=T, p=p).units == Quantity(1, "m^2/s").units
