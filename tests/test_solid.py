# -*- coding: utf-8 -*-
"""Tests for kilojoule.solid: the shipped data reproduce the transcribed
NBS and NASA CR-71699 tables (emissivities included), NASA's fits, the Argonne fits for 316, the
NIST cryogenic fits as copied, and the NBS X-ray densities; lookups resolve names,
aliases and formulas, and refuse ambiguous or unknown ones; results come in
the unit system asked for; and temperatures outside the data, or properties
without a source, raise instead of returning a guess."""

import csv
import importlib.util
import json
import math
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


EMISSIVITY_ONLY = {"silica, polycrystalline"}


def test_every_material_has_conductivity_and_a_category():
    assert len(solid.materials()) == len(DATA["materials"]) == 66
    for r in DATA["materials"]:
        assert r["category"] in ("metal", "alloy", "ceramic", "glass", "polymer", "composite")
        if r["name"] in EMISSIVITY_ONLY:
            assert set(r) & {"conductivity", "specific_heat", "density"} == set()
            assert "emissivity" in r
            continue
        k = r["conductivity"]
        assert len(k["T"]) >= 3 if k["form"] == "table" else k["form"] in ("polynomial",
                                                                            "log10poly")


TABLE_MATERIALS = [m for m in build.MATERIALS
                   if m.k and not isinstance(m.k, (build.Poly, build.Nist))]
CP_TABLE_MATERIALS = [m for m in build.MATERIALS if m.cp and isinstance(m.cp, tuple)
                      and m.cp[0] in build.CP_TABLES]


@pytest.mark.parametrize("material", TABLE_MATERIALS, ids=lambda m: m.name)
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


@pytest.mark.parametrize("material", CP_TABLE_MATERIALS, ids=lambda m: m.name)
def test_specific_heat_reproduces_the_transcribed_table(material):
    """Every solid row of the source column, in cal/(g K), comes back x4184 J/(kg K) at its T"""
    key, column = material.cp
    rows = build.read_source_table(build.CP_TABLES[key][2])[column]
    props = solid.Properties(material.name, unit_system="SI")
    checked = 0
    for T, cell in rows:
        value, flags = build.parse_cell(cell)
        if "liquid" in flags:
            continue
        assert mag(props.c_p(K(float(T))), "J/kg/K") == pytest.approx(float(value) * 4184,
                                                                     rel=1e-12)
        checked += 1
    assert checked == len(RECORDS[material.name]["specific_heat"]["T"])


# Values as printed in NASA CR-71699 at 300 K: k in W/(cm K), c_p in cal/(g K),
# density in g/cm^3 (Tables I, V and VI for each alloy, and for beryllium)
CR71699_300K = {
    "beryllium": (2.0, 0.438, 1.846),
    "aluminum 2219-T852": (1.23, 0.208, 2.82), "aluminum 6061-T6": (1.55, 0.215, 2.70),
    "aluminum 7075-T6": (1.28, 0.200, 2.80), "Inconel X-750": (0.117, 0.104, 8.247),
    "dilute beryllium alloy": (1.74, 0.434, 1.842),
    "stainless steel 304": (0.152, 0.108, 7.899), "stainless steel 347": (0.148, 0.108, 7.899),
    "Ti-5Al-2.5Sn": (0.077, 0.128, 4.430),
}


@pytest.mark.parametrize("name", sorted(CR71699_300K))
def test_report_values_at_300K(name):
    k, cp, rho = CR71699_300K[name]
    alloy = solid.Properties(name, unit_system="SI")
    assert mag(alloy.k(K(300)), "W/m/K") == pytest.approx(k * 100)
    assert mag(alloy.c_p(K(300)), "J/kg/K") == pytest.approx(cp * 4184)
    assert mag(alloy.rho(), "kg/m^3") == pytest.approx(rho * 1000)


# ANL-75-55, Table 10 (k, W/(cm K)) and Table 2 (c_p, cal/(g K)) for type 316L.
# The report computed its tables from unrounded coefficients, so its printed
# Eqs. (30) and (7) reproduce them within one unit of the last digit.
ANL_316 = {300: (0.1396, 0.1192), 600: (0.1868, 0.1287), 1000: (0.2496, 0.1414),
           1300: (0.2967, 0.1510), 1700: (0.3596, 0.1637)}


@pytest.mark.parametrize("T", sorted(ANL_316))
def test_stainless_316_reproduces_the_argonne_tables(T):
    k, cp = ANL_316[T]
    ss = solid.Properties("stainless steel 316", unit_system="SI")
    assert mag(ss.k(K(T)), "W/m/K") == pytest.approx(k * 100, abs=0.0001 * 100)
    assert mag(ss.c_p(K(T)), "J/kg/K") == pytest.approx(cp * 4184, abs=0.0001 * 4184)


def test_stainless_316_holds_from_300K_only():
    ss = solid.Properties("stainless steel 316")
    assert mag(ss.rho(), "kg/m^3") == 7954  # Table 7 at 300 K
    with pytest.raises(ValueError, match="from 300 K to 1700 K"):
        ss.k(K(250))
    assert "Kim (1975), Eq. (30)" in ss.source


# The NIST cryogenic fits, as tools/fetch_nist_cryogenic.py copied them
with open(ROOT / "tools" / "solid_sources" / "nist_cryogenic_fits.csv", encoding="utf-8") as _f:
    NIST_ROWS = {(r["page"], int(r["fit"])): r
                 for r in csv.DictReader(line for line in _f if not line.startswith("#"))}
NIST_PROPERTIES = [(m, prop, spec) for m in build.MATERIALS
                   for prop, spec in (("k", m.k), ("c_p", m.cp)) if isinstance(spec, build.Nist)]


def nist_fit(row, T):
    """log10 y = a + b x + ... + i x^8, x = log10 T, from the copied text"""
    x = math.log10(T)
    return 10 ** sum(float(row[c]) * x**n for n, c in enumerate("abcdefghi"))


@pytest.mark.parametrize("material, prop, spec", NIST_PROPERTIES,
                         ids=[f"{m.name}-{p}" for m, p, _ in NIST_PROPERTIES])
def test_nist_fits_reproduce_the_copied_coefficients(material, prop, spec):
    """Each fit comes back at both ends and the middle of its equation range"""
    props = solid.Properties(material.name, unit_system="SI")
    units = {"k": "W/m/K", "c_p": "J/kg/K"}[prop]
    ranges = []
    for n in spec.fits:
        row = NIST_ROWS[(build.NIST_PAGES[spec.page], n)]
        low, high = (float(t) for t in row["equation range"].split("-"))
        ranges.append((low, high))
        for T in (low, math.sqrt(low * high), high):
            if len(ranges) > 1 and T == low:
                continue  # at a join, the lower fit is used
            # rel 1e-9: the large alternating coefficients cancel, and Horner's
            # rule and plain powers round differently
            assert mag(getattr(props, prop)(K(T)), units) == pytest.approx(nist_fit(row, T),
                                                                           rel=1e-9)
    corr = props.correlations[prop]
    assert (corr.T_min, corr.T_max) == (ranges[0][0], ranges[-1][1])
    assert corr.reference.key == "NISTCryogenics"


def test_nist_copy_matches_the_pages_as_read_by_hand():
    """A guard against a changed page or parser: coefficients read off the
    316 and Ti-6Al-4V pages"""
    k316 = NIST_ROWS[(build.NIST_PAGES["316 Stainless"], 1)]
    assert [k316[c] for c in "abcdefghi"] == ["-1.4087", "1.3982", "0.2543", "-0.6260",
                                              "0.2334", "0.4256", "-0.4658", "0.1650",
                                              "-0.0199"]
    assert (k316["data range"], k316["equation range"]) == ("4-300", "1-300")
    ti = NIST_ROWS[(build.NIST_PAGES["Ti 6Al 4V"], 1)]
    assert ti["a"] == "-5107.8774" and ti["equation range"] == "20-300"


def test_316_has_a_cryogenic_entry_below_300K_and_the_argonne_one_above():
    cold = solid.Properties("stainless steel 316, cryogenic")
    warm = solid.Properties("stainless steel 316")
    cold.k(K(4))
    with pytest.raises(ValueError, match="from 1 K to 300 K"):
        cold.k(K(400))
    with pytest.raises(ValueError, match="from 300 K to 1700 K"):
        warm.k(K(77))
    assert cold.rho() == warm.rho()
    assert "the two differ by 9% in k" in cold.source


def test_a_step_between_two_nist_fits_is_stated():
    text = solid.Properties("stainless steel 310").source
    assert "its 2 'Specific Heat' fits" in text
    assert "the fits differ by 13% where they meet at 47 K" in text
    assert "differ by" not in solid.Properties("SS 316, cryogenic").correlations["c_p"].note


def test_beryllium_follows_the_report_and_its_errata():
    be = solid.Properties("beryllium", unit_system="SI")
    assert mag(be.k(K(1)), "W/m/K") == 180  # errata: 1.8 W/(cm K), printed 1.18
    assert mag(be.k(K(900)), "W/m/K") == 101  # a damaged cell, read 1.01
    # the solid row at the melting point is kept, the liquid ones dropped
    assert RECORDS["beryllium"]["specific_heat"]["T"][-1] == 1556
    assert mag(be.c_p(K(1556)), "J/kg/K") == pytest.approx(0.857 * 4184)
    with pytest.raises(ValueError, match="5 K to 1556 K"):
        be.c_p(K(1600))
    text = be.source
    assert "Table I-2, p. 10" in text and "Table VI-2, p. 437" in text
    assert "extrapolated from 0.1 K to 20 K and from 1300 K to 1556 K" in text
    assert "less pure beryllium" in text


def test_kopp_neumann_values_are_flagged():
    text = solid.Properties("stainless steel 304").source
    assert "calculated by the Kopp-Neumann law from 1 K to 300 K" in text
    assert "extrapolated from 0.1 K to 10 K and from 1000 K to 1665 K" in text
    assert "Touloukian (1966), Table I-19, p. 48" in text
    ti = solid.Properties("Ti-5Al-2.5Sn").source
    assert "from 80 K to 100 K and at 200 K" in ti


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


# Emissivity: NASA CR-71699, Chapter III


EMISSIVITY_MATERIALS = [m for m in build.MATERIALS if m.emissivity]


def test_every_emissivity_table_is_used():
    assert {m.emissivity.column for m in EMISSIVITY_MATERIALS} == set(build.EMISSIVITY_TABLES)
    assert set(build.read_emissivity()) == set(build.EMISSIVITY_TABLES)
    assert len(EMISSIVITY_MATERIALS) == 18  # iron's curve serves Armco iron too


@pytest.mark.parametrize("material", EMISSIVITY_MATERIALS, ids=lambda m: m.name)
def test_emissivity_reproduces_the_transcribed_table(material):
    """Every row comes back at its T, with the uncertainty carried down"""
    rows = build.read_emissivity()[material.emissivity.column]
    props = solid.Properties(material.name)
    record = RECORDS[material.name]["emissivity"]
    for (T, cell, u), stored in zip(rows, record["uncertainty"]):
        value, _ = build.parse_cell(cell)
        assert mag(props.emissivity(K(float(T))), "dimensionless") == float(value)
        assert stored == float(u)
    assert len(rows) == len(record["T"])


# Recommended emissivities as printed in NASA CR-71699, Chapter III, read
# again from the scan: (T in K, value)
CR71699_EMISSIVITY = {
    "aluminum": (300, 0.04), "beryllium": (300, 0.045), "chromium": (300, 0.09),
    "copper": (300, 0.03), "iron": (300, 0.09), "nickel": (1000, 0.17),
    "niobium": (2000, 0.21), "tin": (300, 0.06), "titanium": (1000, 0.255),
    "aluminum 6061-T6": (300, 0.035), "aluminum 7075-T6": (300, 0.10),
    "stainless steel 347": (700, 0.235), "Inconel X-750": (300, 0.13),
    "aluminum oxide": (1000, 0.33), "beryllium oxide": (2000, 0.495),
    "magnesium oxide": (1000, 0.41), "silica, polycrystalline": (1800, 0.315),
}


@pytest.mark.parametrize("name", sorted(CR71699_EMISSIVITY))
def test_emissivity_matches_the_report(name):
    T, value = CR71699_EMISSIVITY[name]
    assert mag(solid.Properties(name).emissivity(K(T)), "dimensionless") == value


def test_damaged_cells_keep_their_readings():
    """Cells the scan damaged, read from context and the figures (see the CSV's header)"""
    assert solid.Properties("aluminum").emissivity(K(600)).magnitude == 0.06
    assert solid.Properties("nickel").emissivity(K(500)).magnitude == 0.07
    mgo = RECORDS["magnesium oxide"]["emissivity"]
    assert mgo["values"][mgo["T"].index(800)] == 0.52
    assert mgo["T"][-1] == 1800


def test_emissivity_is_a_straight_line_between_rows():
    # titanium: 0.255 at 1000 K, 0.27 at 1200 K
    assert solid.Properties("titanium").emissivity(K(1100)).magnitude == pytest.approx(0.2625)


def test_emissivity_source_gives_uncertainty_and_less_certain_rows():
    cu = solid.Properties("copper").correlations["emissivity"]
    assert cu.uncertainty == "\u00b10.01 from 50 K to 800 K and \u00b10.02 from 900 K to 1200 K"
    assert "Table III-4B, p. 145" in cu.citation and "ideal surface" in cu.note
    be = solid.Properties("beryllium").source
    assert "less certain (the dashed part of the source's curve) from 500 K to 1000 K" in be
    assert "uncertainty \u00b10.02;" in be
    assert "dashed" not in solid.Properties("aluminum").correlations["emissivity"].note


def test_oxide_emissivity_says_it_is_normal_total():
    for name in ("aluminum oxide", "magnesium oxide", "silica, polycrystalline"):
        note = solid.Properties(name).correlations["emissivity"].note
        assert "normal total emissivity" in note and "ideal surface" not in note
    assert "not a recommended value" in solid.Properties("BeO").source


def test_emissivity_outside_the_data_or_without_a_source_raises():
    with pytest.raises(ValueError, match="from 50 K to 850 K"):
        solid.Properties("aluminum").emissivity(K(900))
    with pytest.raises(MissingPropertyError, match="emissivity of gold"):
        solid.Properties("gold").emissivity(K(300))
    silica = solid.Properties("sintered silica")
    with pytest.raises(MissingPropertyError, match="thermal conductivity of silica"):
        silica.k(K(300))
    assert "emissivity: no public source" in solid.Properties("gold").source


def test_emissivity_names_and_units():
    ni = solid.Properties("nickel")
    T = K(700)
    eps = ni.total_hemispherical_emissivity(T)
    assert ni.emissivity(T) == ni.epsilon(T) == eps
    assert eps.dimensionless and eps.magnitude == 0.10
    assert ni.emissivity(T=T) == ni.emissivity(temperature=T) == eps
    assert ni.emissivity(426.85) == eps  # plain numbers in degC under kSI_C
    assert ni.emissivity(K(np.array([700.0, 1300.0]))).magnitude.tolist() == [0.10, 0.21]


def test_a_transcription_without_a_first_uncertainty_is_refused(tmp_path, monkeypatch):
    (tmp_path / build.EMISSIVITY_FILE).write_text("column,T,emissivity,uncertainty\n"
                                                  "Tin,50,(0.01),\n", encoding="utf-8")
    monkeypatch.setattr(build, "SOURCE_DIR", tmp_path)
    with pytest.raises(ValueError, match="no uncertainty"):
        build.read_emissivity()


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


@pytest.mark.parametrize("name, material", [
    ("SS 304", "stainless steel 304"), ("ss-304", "stainless steel 304"),
    ("AISI 304", "stainless steel 304"), ("304 Stainless Steel", "stainless steel 304"),
    ("AISI 316L", "stainless steel 316"), ("type 347", "stainless steel 347"),
    ("6061-T6", "aluminum 6061-T6"), ("Al 7075-T6", "aluminum 7075-T6"),
    ("inconel x-750", "Inconel X-750"), ("A-110AT", "Ti-5Al-2.5Sn"),
    ("ti-5al-2.5sn", "Ti-5Al-2.5Sn"), ("Beryllium (dilute) alloy", "dilute beryllium alloy"),
    ("SS 316, cryogenic", "stainless steel 316, cryogenic"), ("UNS R56400", "Ti-6Al-4V"),
    ("Ti 15-3-3-3", "Ti-15V-3Cr-3Sn-3Al"), ("Fe-9Ni", "9% nickel steel"),
    ("g-10 cr warp", "G-10CR, warp direction"), ("PTFE", "Teflon"), ("Mylar",
    "polyethylene terephthalate"), ("UNS C26000", "cartridge brass"), ("invar 36", "Invar")])
def test_alloy_names_ignore_case_spaces_and_punctuation(name, material):
    assert solid.Properties(name).name == material


def test_aliases_and_formulas():
    assert solid.Properties("alumina").name == "aluminum oxide"
    assert solid.Properties("Al2O3").name == "aluminum oxide"
    assert solid.Properties("aluminium").name == "aluminum"
    assert solid.Properties("Quartz parallel").name == "quartz, parallel to c-axis"
    assert solid.Properties("fused silica").name == "fused quartz"
    assert solid.Properties("sintered silica").name == "silica, polycrystalline"
    assert solid.Properties("Be").name == "beryllium"
    assert solid.Properties("beryllium alloy").name == "dilute beryllium alloy"


def test_a_symbol_in_the_wrong_case_is_refused_with_the_right_one():
    with pytest.raises(ValueError, match="case-sensitive: did you mean 'Al'"):
        solid.Properties("al")


@pytest.mark.parametrize("name", ["quartz", "diamond", "SiO2", "silica", "C", "stainless steel",
                                  "Stainless", "G-10", "G10", "nickel steel"])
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
    assert "stainless steel 304" in solid.materials("alloy")
    assert len(solid.materials("alloy")) == 25
    assert "fused quartz" in solid.materials("glass")
    assert solid.materials("polymer") == ["nylon", "Kapton", "Teflon",
                                          "polyethylene terephthalate"]
    assert len(solid.materials("composite")) == 2
    assert set(solid.materials("metal")).isdisjoint(solid.materials("ceramic"))
    with pytest.raises(ValueError, match="category"):
        solid.materials("wood")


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
    ti = solid.Properties("Ti-6Al-4V")
    with pytest.raises(MissingPropertyError, match="specific heat of Ti-6Al-4V"):
        ti.c_p(K(77))
    with pytest.raises(MissingPropertyError, match="density of Ti-6Al-4V"):
        ti.rho()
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
    assert build.parse_cell("1.19E-5*") == (Decimal("0.0000119"), {"calculated"})
    assert build.parse_cell("(3.10E-1)") == (Decimal("0.310"), {"extrapolated"})
