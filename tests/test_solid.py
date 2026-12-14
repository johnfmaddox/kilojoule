# -*- coding: utf-8 -*-
"""Tests for kilojoule.solid: the shipped data reproduce the transcribed
NBS tables, NASA's fits and the NBS X-ray densities; lookups resolve names,
aliases and formulas, and refuse ambiguous or unknown ones; results come in
the unit system asked for; and temperatures outside the data, or properties
without a source, raise instead of returning a guess."""

import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from kilojoule import solid
from kilojoule.common import MissingPropertyError
from kilojoule.units import Quantity

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_solid_tables",
                                               ROOT / "tools" / "build_solid_tables.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)

DATA = json.loads((ROOT / "kilojoule" / "solid_data" / "solids.json").read_text("utf-8"))
RECORDS = {r["name"]: r for r in DATA["materials"]}
N_A = 6.02214076e23


def K(value):
    return Quantity(value, "K")


def mag(quantity, units):
    return quantity.to(units).magnitude


# Data against the sources


def test_every_material_has_conductivity_and_a_category():
    assert len(solid.materials()) == len(DATA["materials"]) == 33
    for r in DATA["materials"]:
        assert r["category"] in ("metal", "ceramic", "glass")
        assert len(r["conductivity"]["T"]) >= 3


@pytest.mark.parametrize("material", build.MATERIALS, ids=lambda m: m.name)
def test_conductivity_reproduces_the_transcribed_table(material):
    """Every solid row of the source column, in W/(cm K), comes back x100 at its T"""
    key, column = material.k
    rows = build.read_source_table(build.TABLES[key][2])[column]
    props = solid.Properties(material.name, unit_system="SI")
    checked = 0
    for T, cell in rows:
        value, flags = build.parse_cell(cell)
        if "liquid" in flags or T == 0:
            continue
        assert mag(props.k(K(float(T))), "W/m/K") == pytest.approx(float(value * 100), rel=1e-12)
        checked += 1
    assert checked == len(RECORDS[material.name]["conductivity"]["T"])


def test_conductivity_is_a_straight_line_between_rows():
    al = solid.Properties("aluminum", unit_system="SI")
    # NSRDS-NBS 8: 2.37 W/(cm K) at 300 K and 2.40 at 350 K
    assert mag(al.k(K(325)), "W/m/K") == pytest.approx(238.5)


def test_liquid_values_are_left_out():
    """The reports' liquid values are not the solid's: aluminum stops at 930 K"""
    al = solid.Properties("aluminum")
    assert RECORDS["aluminum"]["conductivity"]["T"][-1] == 930
    with pytest.raises(ValueError, match="930 K"):
        al.k(K(1000))


def test_flags_of_extrapolated_and_estimated_values_are_kept():
    assert RECORDS["copper"]["conductivity"]["extrapolated"] == [1300.0]
    assert RECORDS["titanium"]["conductivity"]["extrapolated"][0] == 1000.0
    assert "extrapolated at 1300" in solid.Properties("copper").source


# c_p in J/(mol K) from the NIST-JANAF tables, at 298.15 K
JANAF_298 = {"aluminum": 24.209, "copper": 24.442, "iron": 25.094, "tungsten": 24.295,
             "aluminum oxide": 79.015, "magnesium oxide": 37.106}


@pytest.mark.parametrize("name", sorted(JANAF_298))
def test_specific_heat_agrees_with_janaf_at_25C(name):
    """NASA's fits and JANAF are separate evaluations; they agree within 0.5%"""
    record = RECORDS[name]
    M = record["specific_heat"]["M"]
    cp = mag(solid.Properties(name).c_p(K(298.15)), "J/g/K")
    assert cp == pytest.approx(JANAF_298[name] / M, rel=5e-3)


def test_specific_heat_follows_the_phase_of_iron():
    """alpha iron up to 1184 K, then gamma, with c_p dropping at the change"""
    fe = solid.Properties("iron", unit_system="kSI_K")
    below, above = (mag(fe.c_p(K(T)), "kJ/kg/K") for T in (1184, 1185))
    assert below > above + 0.1


def test_specific_heat_starts_at_200K_only_where_checked_against_janaf():
    assert RECORDS["copper"]["specific_heat"]["T_low"] == 200
    assert RECORDS["titanium dioxide"]["specific_heat"]["T_low"] == 290
    assert RECORDS["silver"]["specific_heat"]["T_low"] == 290
    assert RECORDS["magnesium"]["specific_heat"]["T_low"] == 100  # NASA's fit starts there
    solid.Properties("copper").c_p(K(200))
    with pytest.raises(ValueError, match="290 K"):
        solid.Properties("titanium dioxide").c_p(K(280))


# Lattice constants in angstroms from the same NBS Circular 539 entries:
# (lattice constant, atoms per cubic cell, molar mass in g/mol)
LATTICE = {"aluminum": (4.0494, 4, 26.98), "copper": (3.6150, 4, 63.54),
           "nickel": (3.5238, 4, 58.69), "gold": (4.0786, 4, 197.0),
           "platinum": (3.9231, 4, 195.09), "tungsten": (3.1648, 2, 183.86),
           "molybdenum": (3.1472, 2, 95.95), "tantalum": (3.3058, 2, 180.95)}


@pytest.mark.parametrize("name", sorted(LATTICE))
def test_density_is_the_xray_density_of_the_crystal(name):
    a, atoms, M = LATTICE[name]
    xray = atoms * M / (N_A * (a * 1e-8) ** 3) * 1000  # kg/m^3
    assert mag(solid.Properties(name).rho(), "kg/m^3") == pytest.approx(xray, rel=1e-3)


def test_density_does_not_depend_on_temperature():
    cu = solid.Properties("copper")
    assert cu.rho(K(800)) == cu.rho() == cu.density()


def test_diffusivity_is_k_over_rho_cp():
    cu = solid.Properties("copper", unit_system="SI")
    T = K(400)
    expected = cu.k(T) / (cu.rho() * cu.c_p(T))
    assert mag(cu.alpha(T), "m^2/s") == pytest.approx(mag(expected, "m^2/s"))
    assert mag(cu.alpha(T), "m^2/s") == pytest.approx(1.1e-4, rel=0.05)


# Names


@pytest.mark.parametrize("name", ["copper", "Copper", "COPPER", "Cu"])
def test_names_ignore_case_but_symbols_do_not(name):
    assert solid.Properties(name).name == "copper"


def test_aliases_and_formulas():
    assert solid.Properties("alumina").name == "aluminum oxide"
    assert solid.Properties("Al2O3").name == "aluminum oxide"
    assert solid.Properties("aluminium").name == "aluminum"
    assert solid.Properties("Quartz parallel").name == "quartz, parallel to c-axis"
    assert solid.Properties("fused silica").name == "fused quartz"


def test_a_symbol_in_the_wrong_case_is_refused_with_the_right_one():
    with pytest.raises(ValueError, match="case-sensitive: did you mean 'Al'"):
        solid.Properties("al")


@pytest.mark.parametrize("name", ["quartz", "diamond", "SiO2", "C"])
def test_ambiguous_names_list_the_choices(name):
    with pytest.raises(ValueError, match="could be any of"):
        solid.Properties(name)


def test_unknown_names_suggest_close_ones():
    with pytest.raises(ValueError, match="Did you mean 'copper'"):
        solid.Properties("coper")
    with pytest.raises(TypeError):
        solid.Properties(29)


def test_materials_by_category():
    assert "copper" in solid.materials("metal")
    assert "fused quartz" in solid.materials("glass")
    assert set(solid.materials("metal")).isdisjoint(solid.materials("ceramic"))
    with pytest.raises(ValueError, match="category"):
        solid.materials("polymer")


# Units and arguments


def test_results_follow_the_unit_system():
    T = K(300)
    assert solid.Properties("copper").k(T).units == Quantity(1, "W/m/delta_degC").units
    assert solid.Properties("copper", unit_system="kSI_K").c_p(T).units == Quantity(
        1, "kJ/kg/K").units
    english = solid.Properties("copper", unit_system="USCS_F")
    assert mag(english.k(T), "Btu/hr/ft/delta_degF") == pytest.approx(398 / 1.730735, rel=1e-4)
    assert english.alpha(T).units == Quantity(1, "ft^2/hr").units
    with pytest.raises(KeyError):
        solid.Properties("copper", unit_system="nonsense")


def test_plain_numbers_are_in_the_unit_systems_temperature_unit():
    assert solid.Properties("copper").k(26.85) == solid.Properties("copper").k(K(300))
    si = solid.Properties("copper", unit_system="SI")
    assert mag(si.k(300), "W/m/K") == pytest.approx(mag(si.k(K(300)), "W/m/K"))


def test_arrays_of_temperatures():
    fe = solid.Properties("iron", unit_system="SI")
    T = K(np.array([300.0, 600.0, 900.0]))
    k, cp = fe.k(T), fe.c_p(T)
    assert k.magnitude.shape == cp.magnitude.shape == (3,)
    assert mag(k, "W/m/K")[0] == pytest.approx(80.3)
    assert mag(cp, "J/kg/K")[1] == pytest.approx(mag(fe.c_p(K(600)), "J/kg/K"))
    assert np.ndim(fe.k(K(300)).magnitude) == 0


def test_temperatures_outside_the_data_raise():
    cu = solid.Properties("copper")
    with pytest.raises(ValueError, match="from 100 K to 1300 K"):
        cu.k(K(50))
    with pytest.raises(ValueError, match="1400"):
        cu.k(K(np.array([300.0, 1400.0])))
    with pytest.raises(ValueError, match="c_p"):
        cu.c_p(K(1500))


def test_properties_without_a_source_raise_and_say_so():
    gold = solid.Properties("gold")
    gold.k(K(300))
    gold.rho()
    with pytest.raises(MissingPropertyError, match="specific heat of gold"):
        gold.c_p(K(300))
    with pytest.raises(MissingPropertyError):
        gold.alpha(K(300))
    with pytest.raises(MissingPropertyError, match="density of fused quartz"):
        solid.Properties("fused quartz").rho()
    assert "no public source" in gold.source


def test_other_names_for_the_same_properties():
    cu = solid.Properties("copper")
    T = K(300)
    assert cu.conductivity(T) == cu.k(T)
    assert cu.cp(T) == cu.Cp(T) == cu.c(T) == cu.c_p(T)
    assert cu.thermal_diffusivity(T) == cu.alpha(T)
    assert cu.d() == cu.rho()
    assert repr(cu) == "solid.Properties('copper', unit_system='kSI_C')"


def test_the_ambiguous_choices_all_exist():
    names = set(solid.materials())
    for choices in DATA["ambiguous"].values():
        assert set(choices) <= names


def test_source_tables_parse_their_notation():
    assert build.parse_cell("[(0.420)]") == (Decimal("0.420"), {"liquid", "extrapolated"})
    assert build.parse_cell("[0.84]!") == (Decimal("0.84"), {"liquid", "estimated"})
    assert build.parse_cell("1.32") == (Decimal("1.32"), set())
