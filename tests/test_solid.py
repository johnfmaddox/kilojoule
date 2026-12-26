# -*- coding: utf-8 -*-
"""Tests for kilojoule.solid: the shipped data reproduce the transcribed
NBS and NASA CR-71699 tables (emissivities included), NASA's fits, the Argonne fits for 316, the
NIST cryogenic fits as copied, the NIST SRD 81 measurements as fitted, and the NBS X-ray densities; lookups resolve names,
aliases and formulas, and refuse ambiguous or unknown ones; results come in
the unit system asked for; and temperatures outside the data, or properties
without a source, raise instead of returning a guess. Surface gives the
measured properties of real surfaces."""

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
NO_CONDUCTIVITY = set()


def test_every_material_has_conductivity_and_a_category():
    assert len(solid.materials()) == len(DATA["materials"]) == 158
    for r in DATA["materials"]:
        assert r["category"] in ("metal", "alloy", "ceramic", "glass", "polymer", "composite",
                                 "insulation", "building")
        if r["name"] in EMISSIVITY_ONLY:
            assert set(r) & {"conductivity", "specific_heat", "density"} == set()
            assert "emissivity" in r
            continue
        if r["name"] in NO_CONDUCTIVITY:
            assert "conductivity" not in r and "no public source" in r["note"]
            continue
        k = r["conductivity"]
        assert len(k["T"]) >= 3 if k["form"] == "table" else k["form"] in ("polynomial",
                                                                            "log10poly")


TABLE_MATERIALS = [m for m in build.MATERIALS
                   if isinstance(m.k, tuple) and m.k]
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
    """Every solid row of the source column, in cal/(g K) or J/(mol K), comes back in J/(kg K)"""
    key, column = material.cp
    molar = build.CP_TABLES[key][3:]
    factor = 1000 / float(molar[0][column]) if molar else 4184
    rows = build.read_source_table(build.CP_TABLES[key][2])[column]
    props = solid.Properties(material.name, unit_system="SI")
    checked = 0
    for T, cell in rows:
        value, flags = build.parse_cell(cell)
        if "liquid" in flags:
            continue
        assert mag(props.c_p(K(float(T))), "J/kg/K") == pytest.approx(float(value) * factor,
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


# Building and insulation materials: NIST SRD 81's measurements, as
# tools/fetch_nist_srd81.py selected them

_fetch_spec = importlib.util.spec_from_file_location("fetch_nist_srd81",
                                                     ROOT / "tools" / "fetch_nist_srd81.py")
fetch_srd81 = importlib.util.module_from_spec(_fetch_spec)
_fetch_spec.loader.exec_module(fetch_srd81)

SRD81_ROWS = build.read_srd81()
SRD81_MATERIALS = [m for m in build.MATERIALS if isinstance(m.k, build.Srd81)]


def srd81_measurements(name):
    """(T in K, k in W/(m K), rho in kg/m^3) of a material's copied records,
    converted here with the exact definitions of the inch-pound units"""
    btu_it, inch, foot, lb = 1055.05585262, 0.0254, 0.3048, 0.45359237
    to_si = btu_it * inch / (3600 * foot**2 * 5 / 9)
    rows = SRD81_ROWS[name]
    T = np.array([(float(r["mean temperature F"]) - 32) * 5 / 9 + 273.15 for r in rows])
    k = np.array([float(r["k Btu in/(h ft2 F)"]) for r in rows]) * to_si
    rho = np.array([float(r["density lb/ft3"]) for r in rows]) * lb / foot**3
    return T, k, rho


def test_srd81_materials_are_the_fetched_selections():
    """Every material the build fits has records, and the copy holds no
    records that no material uses"""
    names = [m.name for m in SRD81_MATERIALS]
    assert len(names) == 37
    assert [s.material for s in fetch_srd81.SELECTIONS] == names
    assert set(SRD81_ROWS) == set(names)
    for m in SRD81_MATERIALS:
        record = RECORDS[m.name]["conductivity"]
        assert record["records"] == [int(r["id"]) for r in SRD81_ROWS[m.name]]
        assert record["source"] == RECORDS[m.name]["density"]["source"] == "NISTInsulation"


def test_srd81_unit_conversions():
    assert float(build.SRD81_K) == pytest.approx(0.144227889, rel=1e-9)
    assert float(build.SRD81_RHO) == pytest.approx(16.01846337, rel=1e-9)


@pytest.mark.parametrize("material", SRD81_MATERIALS, ids=lambda m: m.name)
def test_srd81_conductivity_is_the_fit_through_the_records(material):
    """A least-squares line where three or more records span 20 K and the
    specimens allow it, otherwise their mean; the range is the records' span,
    at least 10 K wide; the density is the specimens' mean"""
    T, k, rho = srd81_measurements(material.name)
    line = (len(T) >= 3 and np.ptp(T) >= 20 and material.name not in build.SRD81_FIT)
    fit = np.polynomial.Polynomial.fit(T, k, 1).convert() if line else None
    props = solid.Properties(material.name, unit_system="SI")
    corr = props.correlations["k"]
    if np.ptp(T) >= 10:
        assert (corr.T_min, corr.T_max) == pytest.approx((T.min(), T.max()), abs=0.01)
    else:
        middle = (T.min() + T.max()) / 2
        assert (corr.T_min, corr.T_max) == pytest.approx((middle - 5, middle + 5), abs=0.01)
    for t in (corr.T_min, (corr.T_min + corr.T_max) / 2, corr.T_max):
        expected = fit(t) if line else k.mean()
        assert mag(props.k(K(t)), "W/m/K") == pytest.approx(expected, rel=1e-5)
    assert mag(props.rho(K(300)), "kg/m^3") == pytest.approx(rho.mean(), rel=5e-4)
    assert (corr.T_min, corr.T_max) == (RECORDS[material.name]["conductivity"]["T_min"],
                                        RECORDS[material.name]["conductivity"]["T_max"])


def test_srd81_copy_matches_the_database_as_read_by_hand():
    """A guard against a changed database or parser: record 2014, SRM 1451"""
    row = next(r for r in SRD81_ROWS["glass fiber batt"] if r["id"] == "2014")
    assert (row["density lb/ft3"], row["mean temperature F"],
            row["k Btu in/(h ft2 F)"]) == ("0.86", "74.18", "0.2886")
    batt = solid.Properties("glass fiber batt", unit_system="SI")
    assert mag(batt.k(Quantity(74.18, "degF")), "W/m/K") == pytest.approx(0.2886 * 0.144228,
                                                                           rel=0.03)


def test_srd81_values_near_room_temperature():
    """Within the scatter of handbook values for these materials at 24 degC"""
    T = Quantity(24, "degC")
    for name, low, high in [("glass fiber batt", 0.040, 0.045), ("corkboard", 0.038, 0.043),
                            ("expanded polystyrene", 0.033, 0.040),
                            ("concrete, sand and gravel aggregate", 1.2, 1.8),
                            ("plywood", 0.10, 0.13), ("acrylic", 0.15, 0.20)]:
        assert low < mag(solid.Properties(name).k(T), "W/m/K") < high, name


def test_srd81_source_names_the_records_and_how_they_were_fitted():
    batt = solid.Properties("glass fiber batt").source
    assert "NIST SRD 81" in batt and "records 1870, 1877," in batt
    assert "least-squares line through 31 measurements" in batt
    assert "the measurements' scatter about the fit" in batt
    assert "SRM 1451" in batt
    fiberboard = solid.Properties("insulating fiberboard").source
    assert "held constant: the specimens differ more than their temperatures do" in fiberboard
    pine = solid.Properties("white pine").source
    assert "held constant: two measurements are too few for a line" in pine
    board = solid.Properties("gypsum board").source
    assert "used 5 K either side" in board


def test_srd81_materials_without_a_specific_heat_say_so_and_all_stay_in_range():
    cork = solid.Properties("corkboard")
    for prop in ("c_p", "alpha", "emissivity"):
        with pytest.raises(MissingPropertyError, match="corkboard"):
            getattr(cork, prop)(K(300))
    with pytest.raises(ValueError, match="NIST SRD 81"):
        cork.k(K(400))
    with pytest.raises(ValueError, match="from 287.58 K to 297.58 K"):
        solid.Properties("gypsum board").k(Quantity(25, "degC"))


def test_srd81_fit_rules():
    def rows(*points):
        return [{"mean temperature F": str((T - 273.15) * 1.8 + 32),
                 "k Btu in/(h ft2 F)": str(k / float(build.SRD81_K)),
                 "density lb/ft3": "1", "date": "1/1/1970"} for T, k in points]

    line = build.srd81_fit("x", rows((280, 0.030), (300, 0.032), (320, 0.034)))
    assert line["coefficients"] == pytest.approx([0.002, 1e-4])
    assert (line["T_min"], line["T_max"]) == pytest.approx((280, 320))
    assert line["scatter"] == "±1%"  # exact points: the floor
    held = build.srd81_fit("x", rows((280, 0.030), (300, 0.032), (320, 0.034)), "constant")
    assert held["coefficients"] == pytest.approx([0.032])
    narrow = build.srd81_fit("x", rows((296, 0.030), (300, 0.032), (304, 0.034)))
    assert len(narrow["coefficients"]) == 1
    assert (narrow["T_min"], narrow["T_max"]) == pytest.approx((295, 305))
    with pytest.raises(ValueError, match="'line' or 'constant'"):
        build.srd81_fit("x", rows((280, 0.03), (300, 0.03), (320, 0.03)), "cubic")


def test_srd81_copy_says_it_holds_only_the_records_used():
    head = (ROOT / "tools" / "solid_sources" / "nist_srd81_selected.csv").read_text(
        "utf-8").splitlines()[:4]
    assert any("Only the records kilojoule.solid uses are copied here" in line for line in head)
    assert any("Standard Reference Data Act" in line for line in head)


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
                                  "Stainless", "G-10", "G10", "nickel steel", "concrete",
                                  "polystyrene", "fiberglass", "mineral wool", "gypsum",
                                  "plaster", "rubber", "wood"])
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
    assert len(solid.materials("alloy")) == 46
    assert "fused quartz" in solid.materials("glass")
    assert solid.materials("polymer") == ["nylon", "Kapton", "Teflon",
                                          "polyethylene terephthalate", "polyvinyl chloride",
                                          "polystyrene, solid", "acrylic",
                                          "polyethylene", "epoxy", "silicone rubber",
                                          "natural rubber"]
    assert len(solid.materials("composite")) == 2
    assert len(solid.materials("insulation")) == 20
    assert len(solid.materials("building")) == 37
    assert "corkboard" in solid.materials("insulation")
    assert "plywood" in solid.materials("building")
    assert set(solid.materials("metal")).isdisjoint(solid.materials("ceramic"))
    with pytest.raises(ValueError, match="category"):
        solid.materials("wood")


# Units and arguments


def test_results_follow_the_unit_system():
    T = K(300)
    # a degC system's values are per K, as an absolute system's (feature 10)
    assert solid.Properties("copper").k(T).units == Quantity(1, "W/m/K").units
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
    cork = solid.Properties("corkboard")
    cork.k(K(300))
    cork.rho()
    with pytest.raises(MissingPropertyError, match="specific heat of corkboard"):
        cork.c_p(K(300))
    with pytest.raises(MissingPropertyError):
        cork.alpha(K(300))
    with pytest.raises(MissingPropertyError, match="density of nylon"):
        solid.Properties("nylon").rho()
    assert "no public source" in cork.source


def test_silicon_conductivity_covers_only_the_points_read_from_the_report():
    si = solid.Properties("silicon")
    assert mag(si.k(K(1000)), "W/m/K") == pytest.approx(31.0)
    assert "read by eye" in si.source
    with pytest.raises(ValueError, match="615 K to 1100 K"):
        si.k(K(300))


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


# Gaps filled from other public sources (2026-12)


def test_the_fills_change_no_value_that_was_there():
    """Copper, 304, white pine and concrete, which course files use, keep their values"""
    for name, k in (("copper", 398), ("stainless steel 304", 15.2), ("iron", 80.3)):
        assert mag(solid.Properties(name).k(K(300)), "W/m/K") == pytest.approx(k)
    assert RECORDS["white pine"]["conductivity"]["source"] == "NISTInsulation"
    assert RECORDS["concrete, sand and gravel aggregate"]["density"]["source"] == "NISTInsulation"


@pytest.mark.parametrize("name, T_F, k, c", [
    # K in Btu/(h ft F) and C in Btu/(lb F), as read from MIL-HDBK-5J's figures
    ("Inconel 600", 200, 8.9, 0.11), ("Inconel 625", 0, None, None),
])
def test_milhdbk5j_readings_convert_to_si(name, T_F, k, c):
    p, T = solid.Properties(name, "SI"), Quantity(T_F, "degF")
    if k:
        assert mag(p.k(T), "W/m/K") == pytest.approx(k * 1.730735, rel=1e-4)
        assert mag(p.c_p(T), "J/kg/K") == pytest.approx(c * 4186.8, rel=1e-4)
    else:
        assert mag(p.k(T), "W/m/K") == pytest.approx(9.26, abs=0.01)


def test_alloys_with_a_cryogenic_entry_agree_where_both_have_data():
    """MIL-HDBK-5J and NIST near room temperature, or as warm as NIST goes"""
    for name, T, tolerance in (("Ti-6Al-4V", 295, 0.04), ("Ti-6Al-4V", 200, 0.04),
                               ("beryllium copper", 80, 0.03), ("Inconel 718", 295, 0.20)):
        near = mag(solid.Properties(name).k(K(T)), "W/m/K")
        cold = mag(solid.Properties(f"{name}, cryogenic").k(K(T)), "W/m/K")
        assert near == pytest.approx(cold, rel=tolerance), name


def test_carbon_steel_conductivity_follows_nists_equation():
    # MIL-HDBK-5J's value for AISI 1025 at 32 F, 30.0 Btu/(h ft F)
    k = solid.Properties("AISI 1025").k(Quantity(0, "degC"))
    assert mag(k, "Btu/hr/ft/delta_degF") == pytest.approx(30.0, rel=0.03)
    # Shelton's nearly pure open-hearth iron, 66.5 to 43.5 W/(m K) at 100 to 500 degC
    iron = build.steel_k(Mn=0.03, P=0.042, S=0.005)
    for T_C, measured in ((100, 66.5), (200, 60.7), (300, 54.9), (400, 49.1), (500, 43.5)):
        assert iron(T_C + 273.15) == pytest.approx(measured, rel=0.08)
    # more alloy, less conductivity
    grades = [mag(solid.Properties(n).k(K(300)), "W/m/K")
              for n in ("carbon steel 1010", "carbon steel 1020", "carbon steel A36",
                        "alloy steel 4130", "alloy steel 4340", "stainless steel 304")]
    assert grades == sorted(grades, reverse=True)
    assert "kiloJoule assumes" in solid.Properties("mild steel").source


def test_steel_specific_heat_is_close_to_irons():
    steel = mag(solid.Properties("mild steel").c_p(K(300)), "J/kg/K")
    assert steel == pytest.approx(mag(solid.Properties("iron").c_p(K(300)), "J/kg/K"), rel=0.05)


@pytest.mark.parametrize("name, k, rho", [
    # the Wood Handbook's Table 4-7 at 12% moisture, and its Table 4-6a for the density
    ("red oak", 0.18, 728), ("white oak", 0.19, 806), ("sugar maple", 0.18, 739),
    ("Douglas fir", 0.14, 571), ("southern pine", 0.15, 605), ("white spruce", 0.11, 414),
    ("western redcedar", 0.10, 370), ("shagbark hickory", 0.21, 862),
])
def test_woods_match_the_handbooks_tables(name, k, rho):
    p = solid.Properties(name)
    assert round(mag(p.k(K(297)), "W/m/K"), 2) == k
    assert round(mag(p.rho(), "kg/m^3")) == rho
    assert mag(p.c_p(K(300)), "kJ/kg/K") == pytest.approx(1.66, abs=0.01)


def test_ice():
    ice, T = solid.Properties("ice", "SI"), Quantity(0, "degC")
    assert mag(ice.k(T), "W/m/K") == pytest.approx(2.2, abs=0.01)  # the report's text
    assert mag(ice.c_p(T), "J/kg/K") * 18.015e-3 == pytest.approx(37.7, abs=0.1)  # J/(mol K)
    with pytest.raises(ValueError, match="273.15 K"):
        ice.k(Quantity(5, "degC"))


def test_room_temperature_values_hold_from_0_to_50_degC():
    glass = solid.Properties("window glass")
    assert glass.k(Quantity(0, "degC")) == glass.k(Quantity(50, "degC"))
    with pytest.raises(ValueError, match="323.15"):
        glass.k(Quantity(60, "degC"))
    brick = solid.Properties("brick")  # a table from 20 degC, held down to 0 degC
    assert mag(brick.k(Quantity(0, "degC")), "W/m/K") == pytest.approx(0.72)
    assert "held at its 20 °C value down to 0 °C" in brick.source


def test_gold_specific_heat_against_a_second_source():
    """NSRDS-NBS 18 gives 25.20 J/(mol K) at 273.15 K and 25.43 at 300 K"""
    gold = solid.Properties("gold", "SI")
    for T, c in ((273.15, 25.20), (300, 25.43)):
        assert mag(gold.c_p(K(T)), "J/kg/K") * 0.196967 == pytest.approx(c, rel=0.013)


def test_specific_heat_equation_of_the_usgs_extrapolation():
    """Rows below 298.15 K are the report's equation, A1 + A2 T + A3/T^2 + A4/T^0.5 + A5 T^2"""
    rows = build.read_source_table("usgs2131_cp.csv")
    for column, A in {"Gold": (41.97, -1.770e-2, 0, -216.1, 1.123e-5),
                      "Platinum": (20.046, 7.415e-3, -1.298e5, 87.38, -4.798e-7),
                      "Diamond": (98.45, -3.655e-2, 1.217e6, -1659, 1.098e-5),
                      "ThO2": (71.38, 7.556e-3, -1.053e6, 0, 0)}.items():
        for T, cell in rows[column]:
            t = float(T)
            value, flags = build.parse_cell(cell)
            assert (t < 298.15) == ("extrapolated" in flags)
            if t < 1201:
                cp = A[0] + A[1] * t + A[2] / t**2 + A[3] / t**0.5 + A[4] * t**2
                assert float(value) == pytest.approx(cp, abs=0.05), (column, t)


# Real surfaces

SURFACES = json.loads((ROOT / "kilojoule" / "solid_data" / "surfaces.json").read_text("utf-8"))


def test_every_surface_has_an_emissivity_and_is_the_transcribed_row():
    with open(build.SOURCE_DIR / build.SURFACES_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    assert solid.surfaces() == [r["name"] for r in rows]
    for r in rows:
        s = solid.Surface(r["name"])
        assert s.emissivity().magnitude == float(r["emissivity"])
        if r["solar absorptivity"]:
            assert s.solar_absorptivity().magnitude == float(r["solar absorptivity"])
        else:
            with pytest.raises(MissingPropertyError, match="solar absorptivity"):
                s.solar_absorptivity()
        for alias in r["aliases"].split(";"):
            assert not alias or solid.Surface(alias).name == r["name"]


def test_surface_values_and_short_names():
    s = solid.Surface("A-276")
    assert s.name == "white paint, A-276"
    assert (s.alpha_s().magnitude, s.epsilon(K(300)).magnitude) == (0.26, 0.88)  # RP-1121, p. 8
    assert s.emissivity(K(300)) == s.total_normal_emissivity(T=K(300))
    assert s.emissivity(K(np.array([300.0, 310.0]))).magnitude.tolist() == [0.88, 0.88]
    assert [r.key for r in s.references] == ["Henninger1984"]
    assert "measured at 300 K" in s.source
    with pytest.raises(AttributeError, match="thermal conductivity"):
        s.k(K(300))


def test_surface_names_and_ranges():
    with pytest.raises(ValueError, match="'white paint, Z-93'"):
        solid.Surface("white paint")
    with pytest.raises(ValueError, match="no surface named"):
        solid.Surface("velvet curtain")
    with pytest.raises(ValueError, match="293.15 K to 673.15 K"):
        solid.Surface("oxidized steel").emissivity(K(900))
    assert "steel, oxidized" in solid.surfaces("oxidized metal")
    for choices in SURFACES["ambiguous"].values():
        assert set(choices) <= set(solid.surfaces())


def test_a_real_surface_emits_more_than_the_ideal_one():
    ideal = solid.Properties("aluminum").emissivity(K(300)).magnitude
    # buffed metal is near ideal: a normal emissivity, a little under the hemispherical
    assert solid.Surface("aluminum, buffed").emissivity().magnitude == pytest.approx(ideal, abs=0.015)
    assert solid.Surface("anodized aluminum, clear").emissivity().magnitude > 10 * ideal
