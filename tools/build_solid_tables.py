# /// script
# requires-python = ">=3.10"
# ///
"""
    build_solid_tables
    ~~~~~~~~~~~~~~~~~~
    Build the data file of :mod:`kilojoule.solid`,
    ``kilojoule/solid_data/solids.json``, from public sources.

    Usage::

        uv run tools/build_solid_tables.py [--thermo thermo.inp] [--out FILE]

    Without ``--thermo``, NASA's ``thermo.inp`` is downloaded from the
    NASA CEA repository at a fixed commit (the one
    ``build_combustion_tables.py`` uses).

    Each material in ``MATERIALS`` takes its properties from:

    - Thermal conductivity: the recommended values of NSRDS-NBS 8 (1966)
      and NSRDS-NBS 16 (1968), transcribed as printed into
      ``tools/solid_sources/*.csv``. Values the reports mark as liquid are
      dropped; extrapolated and estimated values are kept and flagged.
    - Specific heat: NASA's 9-coefficient fits for the condensed phases
      (McBride, Zehe and Gordon, NASA/TP-2002-211556). Most start at
      300 K. A fit is used from 200 K where it agrees with the NIST-JANAF
      tables at 200 K within 1% (``JANAF_CP_200K``), and otherwise from
      10 K below its range, as the combustion tables do.
    - Density: the X-ray densities of NBS Circular 539 (1953-55),
      calculated from NBS lattice constants at 25-26 degC, except
      niobium's, from PubChem.

    Engineering alloys take theirs from:

    - Eight alloys (aluminum 2219-T852, 6061-T6 and 7075-T6, the dilute
      beryllium alloy, Inconel X-750, stainless steels 304 and 347,
      Ti-5Al-2.5Sn): the recommended
      conductivity, specific heat and density tables of NASA CR-71699
      (Touloukian, 1966), transcribed as printed into
      ``tools/solid_sources/touloukian1966_*.csv``. Specific heats the
      report calculated from the Kopp-Neumann law are kept and flagged.
      The density is the table's value at 300 K.
    - Stainless steel 316: the straight-line fits for k and c_p of
      Argonne report ANL-75-55 (Kim, 1975), and its density at 300 K.

    Materials without a public source for a property are kept, and that
    property is left out: kilojoule.solid raises an error that says so.
"""

import argparse
import csv
import json
import logging
import re
import tempfile
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

log = logging.getLogger("build_solid_tables")

HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / "solid_sources"
OUT = HERE.parent / "kilojoule" / "solid_data" / "solids.json"

CEA_COMMIT = "62ecfcc64ce9b87461417c42b0aef437a77864eb"  # as in build_combustion_tables.py
THERMO_URL = f"https://raw.githubusercontent.com/nasa/cea/{CEA_COMMIT}/data/thermo.inp"
R = 8.314472  # J/(mol K), the value NASA/TP-2002-211556 uses

# Sources, by their keys in kilojoule/_bibliography.py, which cites them in full
NBS8 = "Powell1966"  # NSRDS-NBS 8
NBS16 = "Ho1968"  # NSRDS-NBS 16
NASA = "McBride2002"  # NASA Glenn, as distributed with NASA CEA
JANAF = "Chase1998"  # NIST-JANAF, used here only to check NASA's fits
C539 = "Swanson1953"  # NBS Circular 539
PUBCHEM = "PubChem"
TPRC = "Touloukian1966"  # NASA CR-71699
ANL = "Kim1975"  # ANL-75-55

FORMULA = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")  # as in kilojoule.solid
CAL = Decimal("4.184")  # J per thermochemical calorie

# NASA CR-71699's tables for each alloy: (conductivity, specific heat, density)
TPRC_TABLES = {
    "Aluminum alloy 2219-T852": ("Table I-14, p. 37", "Table V-14, p. 325", "Table VI-14, p. 461"),
    "Aluminum alloy 6061-T6": ("Table I-15, p. 39", "Table V-15, p. 328", "Table VI-15, p. 463"),
    "Aluminum alloy 7075-T6": ("Table I-16, p. 41", "Table V-16, p. 331", "Table VI-16, p. 465"),
    "Beryllium (dilute) alloy": ("Table I-17, p. 44", "Table V-17, p. 334", "Table VI-17, p. 467"),
    "Inconel X-750": ("Table I-18, p. 46", "Table V-20, p. 343", "Table VI-20, p. 472"),
    "Stainless steel 304A": ("Table I-19, p. 48", "Table V-18, p. 337", "Table VI-18, p. 468"),
    "Stainless steel 347": ("Table I-20, p. 50", "Table V-19, p. 340", "Table VI-19, p. 470"),
    "Titanium alloy A-110AT": ("Table I-21, p. 52", "Table V-21, p. 346", "Table VI-21, p. 474"),
}

# The source tables of conductivity, transcribed as printed: W cm^-1 K^-1
# against T in K. The second item says where in the source: one place
# for the whole table, or a place for each column.
TABLES = {
    "NBS8 2b": (NBS8, "Table 2b, p. 16", "nbs8_table2b_metals.csv"),
    "NBS8 14": (NBS8, "Table 14, p. 72", "nbs8_table14_nonmetals.csv"),
    "NBS16 2b": (NBS16, "Table 2b, p. 20", "nbs16_table2b_metals.csv"),
    "TPRC k": (TPRC, {c: t[0] for c, t in TPRC_TABLES.items()}, "touloukian1966_alloys_k.csv"),
}
# The source tables of specific heat: cal g^-1 K^-1 against T in K
CP_TABLES = {
    "TPRC c_p": (TPRC, {c: t[1] for c, t in TPRC_TABLES.items()}, "touloukian1966_alloys_cp.csv"),
}

# c_p in J/(mol K) at 200 K from the NIST-JANAF tables (file name, value),
# to check NASA's fits below the 300 K where most of them start
JANAF_CP_200K = {
    "AL(cr)": ("Al-001", 21.338), "Cu(cr)": ("Cu-001", 22.631), "Fe(a)": ("Fe-003", 21.588),
    "W(cr)": ("W-001", 22.489), "Cr(cr)": ("Cr-001", 19.860), "Pb(cr)": ("Pb-001", 25.870),
    "Mo(cr)": ("Mo-001", 21.507), "Ni(cr)": ("Ni-001", 22.468), "Nb(cr)": ("Nb-001", 23.091),
    "Ta(cr)": ("Ta-001", 24.085), "Ti(a)": ("Ti-001", 22.367), "Zn(cr)": ("Zn-001", 24.050),
    "Zr(a)": ("Zr-001", 23.873), "AL2O3(a)": ("Al-096", 51.120), "BeO(a)": ("Be-044", 14.159),
    "MgO(cr)": ("Mg-008", 26.681), "TiO2(cr)": ("O-043", 42.012),
    "SiO2(a-qz)": ("O-037", 32.639),
}
T_LOW = 200.0  # K, the lowest temperature a checked fit is used at
CHECK_TOLERANCE = 0.01


@dataclass(frozen=True)
class Poly:
    """A property as a polynomial in T (K), as its source prints it:
    value = c0 + c1 T + c2 T^2 + ..., times ``factor`` to SI units."""

    source: str  # key in kilojoule/_bibliography.py
    where: str
    coefficients: tuple  # as printed, as strings, lowest power first
    T_min: float
    T_max: float
    factor: Decimal = Decimal(1)
    note: str = ""


@dataclass
class Material:
    """One material: its names, and where each property comes from."""

    name: str
    aliases: tuple
    category: str  # metal, alloy, ceramic or glass
    description: str
    k: object  # (TABLES key, column), or a Poly in W/(m K)
    cp: object = ()  # NASA species low temperature to high, (CP_TABLES key, column), or a Poly
    density: tuple = ()  # (kg/m^3, source's key in kilojoule/_bibliography.py, where in it)
    formula: str = ""
    note: str = ""


def tprc(column):
    """The k and c_p tables of one alloy in NASA CR-71699, and its density at 300 K"""
    return ("TPRC k", column), ("TPRC c_p", column)


def tprc_density(value, column):
    return (value, TPRC, TPRC_TABLES[column][2] + ", at 300 K")


MATERIALS = [
    # Pure metals
    Material("aluminum", ("aluminium", "Al"), "metal", "pure aluminum",
             ("NBS8 2b", "Aluminum"), ("AL(cr)",), (2697, C539, "vol. 1, p. 12"), "Al"),
    Material("copper", ("Cu",), "metal", "pure copper",
             ("NBS8 2b", "Copper"), ("Cu(cr)",), (8932, C539, "vol. 1, p. 15"), "Cu"),
    Material("gold", ("Au",), "metal", "pure gold",
             ("NBS8 2b", "Gold"), (), (19302, C539, "vol. 1, p. 33"), "Au"),
    Material("iron", ("Fe", "pure iron"), "metal", "pure iron",
             ("NBS8 2b", "Iron"), ("Fe(a)", "Fe(c)", "Fe(d)"), (7874, C539, "vol. 4, p. 3"), "Fe"),
    Material("Armco iron", ("armco",), "metal",
             "Armco iron, a commercially pure iron; specific heat and density of pure iron",
             ("NBS8 2b", "Iron (Armco)"), ("Fe(a)", "Fe(c)", "Fe(d)"),
             (7874, C539, "vol. 4, p. 3 (pure iron)")),
    Material("platinum", ("Pt",), "metal", "pure platinum",
             ("NBS8 2b", "Platinum"), (), (21472, C539, "vol. 1, p. 31"), "Pt"),
    Material("silver", ("Ag",), "metal", "pure silver",
             ("NBS8 2b", "Silver"), ("Ag(cr)",), (10500, C539, "vol. 1, p. 24"), "Ag"),
    Material("tungsten", ("W", "wolfram"), "metal", "pure tungsten",
             ("NBS8 2b", "Tungsten"), ("W(cr)",), (19265, C539, "vol. 1, p. 29"), "W"),
    Material("cadmium", ("Cd",), "metal", "polycrystalline cadmium, 99.999+% pure",
             ("NBS16 2b", "Cadmium"), ("Cd(cr)",), (8642, C539, "vol. 3, p. 11"), "Cd"),
    Material("chromium", ("Cr",), "metal", "chromium, 99.998% pure",
             ("NBS16 2b", "Chromium"), ("Cr(cr)",), (7200, C539, "vol. 5, p. 20"), "Cr"),
    Material("lead", ("Pb",), "metal", "lead, 99.99% pure",
             ("NBS16 2b", "Lead"), ("Pb(cr)",), (11341, C539, "vol. 1, p. 34"), "Pb"),
    Material("magnesium", ("Mg",), "metal", "magnesium, 99.98+% pure",
             ("NBS16 2b", "Magnesium"), ("Mg(cr)",), (1737, C539, "vol. 1, p. 11"), "Mg"),
    Material("molybdenum", ("Mo",), "metal", "molybdenum, 99.95% pure",
             ("NBS16 2b", "Molybdenum"), ("Mo(cr)",), (10220, C539, "vol. 1, p. 21"), "Mo"),
    Material("nickel", ("Ni",), "metal", "nickel, 99.99+% pure",
             ("NBS16 2b", "Nickel"), ("Ni(cr)",), (8907, C539, "vol. 1, p. 13"), "Ni"),
    Material("niobium", ("columbium", "Nb"), "metal", "niobium, 99.9+% pure",
             ("NBS16 2b", "Niobium"), ("Nb(cr)",), (8570, PUBCHEM, "periodic table data; no temperature given"),
             "Nb"),
    Material("tantalum", ("Ta",), "metal", "tantalum, 99.9% pure",
             ("NBS16 2b", "Tantalum"), ("Ta(cr)",), (16626, C539, "vol. 1, p. 31"), "Ta"),
    Material("tin", ("white tin", "Sn"), "metal", "polycrystalline white tin, 99.999+% pure",
             ("NBS16 2b", "Tin"), ("Sn(cr)",), (7286, C539, "vol. 1, p. 26"), "Sn"),
    Material("titanium", ("Ti",), "metal", "polycrystalline titanium, 99.99% pure",
             ("NBS16 2b", "Titanium"), ("Ti(a)", "Ti(b)"), (4503, C539, "vol. 3, p. 4"), "Ti"),
    Material("zinc", ("Zn",), "metal", "polycrystalline zinc, 99.999+% pure",
             ("NBS16 2b", "Zinc"), ("Zn(cr)",), (7134, C539, "vol. 1, p. 18"), "Zn"),
    Material("zirconium", ("Zr",), "metal", "polycrystalline zirconium, 99.95% pure",
             ("NBS16 2b", "Zirconium"), ("Zr(a)", "Zr(b)"), (6505, C539, "vol. 2, p. 12"), "Zr"),
    # Engineering alloys
    Material("aluminum 2219-T852", ("2219-T852 aluminum", "Al 2219-T852", "2219-T852"), "alloy",
             "aluminum alloy 2219 (6.3% Cu) in the T852 temper",
             *tprc("Aluminum alloy 2219-T852"),
             tprc_density(2820, "Aluminum alloy 2219-T852"),
             note="No conductivity data for the T852 temper: the report derives the values "
                  "from 50 to 600 K from measurements on 2219-T81. Heating at moderately high "
                  "temperatures destroys the temper and raises the conductivity."),
    Material("aluminum 6061-T6", ("6061-T6 aluminum", "Al 6061-T6", "6061-T6"), "alloy",
             "aluminum alloy 6061 (1% Mg, 0.6% Si) in the T6 temper",
             *tprc("Aluminum alloy 6061-T6"),
             tprc_density(2700, "Aluminum alloy 6061-T6"),
             note="No conductivity measurements: the report estimates the curve from a "
                  "handbook value of 155 W/(m K) at 298 K. Heating at moderately high "
                  "temperatures destroys the temper and raises the conductivity."),
    Material("aluminum 7075-T6", ("7075-T6 aluminum", "Al 7075-T6", "7075-T6"), "alloy",
             "aluminum alloy 7075 (5.6% Zn, 2.5% Mg, 1.6% Cu) in the T6 temper",
             *tprc("Aluminum alloy 7075-T6"),
             tprc_density(2800, "Aluminum alloy 7075-T6"),
             note="The conductivity is for the T6 temper; after heating at moderately high "
                  "temperatures, which destroys the temper, the report gives higher values."),
    Material("dilute beryllium alloy", ("beryllium alloy", "beryllium (dilute) alloy"), "alloy",
             "beryllium of 98% minimum purity with up to 2% beryllium oxide, the report's "
             "dilute beryllium alloy",
             *tprc("Beryllium (dilute) alloy"),
             tprc_density(1842, "Beryllium (dilute) alloy")),
    Material("Inconel X-750", ("Inconel X", "alloy X-750", "X-750"), "alloy",
             "nickel-chromium alloy Inconel X-750 (70% Ni, 15% Cr, 7% Fe)",
             *tprc("Inconel X-750"),
             tprc_density(8247, "Inconel X-750")),
    Material("stainless steel 304", ("304 stainless steel", "AISI 304", "SS 304", "type 304",
                                     "304 stainless"), "alloy",
             "AISI type 304 stainless steel (18-20% Cr, 8-11% Ni)",
             *tprc("Stainless steel 304A"),
             tprc_density(7899, "Stainless steel 304A"),
             note="The report calls it 304A; its composition is that of AISI 304."),
    Material("stainless steel 316", ("316 stainless steel", "AISI 316", "SS 316", "type 316",
                                     "316 stainless", "stainless steel 316L",
                                     "316L stainless steel", "AISI 316L", "SS 316L"), "alloy",
             "AISI type 316 stainless steel (16-18% Cr, 10-14% Ni, 2-3% Mo)",
             Poly(ANL, "Eq. (30), solid region", ("9.248E-2", "1.571E-4"), 300, 1700,
                  factor=Decimal(100),
                  note="a straight line through measurements on type 316 up to 1200 K, "
                       "extended to the melting range"),
             Poly(ANL, "Eq. (7)", ("0.1097", "3.174E-5"), 300, 1700, factor=CAL * 1000,
                  note="from enthalpy measurements on type 316 up to 1170 K, "
                       "extended to the melting range"),
             (7954, ANL, "Table 7, at 300 K"),
             note="The report's fits are for 316L and recommended for 316 as well: the two "
                  "differ only in carbon content."),
    Material("stainless steel 347", ("347 stainless steel", "AISI 347", "SS 347", "type 347",
                                     "347 stainless"), "alloy",
             "AISI type 347 stainless steel (17-19% Cr, 9-13% Ni, stabilized with niobium)",
             *tprc("Stainless steel 347"),
             tprc_density(7899, "Stainless steel 347")),
    Material("Ti-5Al-2.5Sn", ("titanium alloy A-110AT", "A-110AT"), "alloy",
             "titanium alloy Ti-5Al-2.5Sn (A-110AT), extra-low-interstitial grade",
             *tprc("Titanium alloy A-110AT"),
             tprc_density(4430, "Titanium alloy A-110AT"),
             note="One set of conductivity measurements, from 310 to 810 K; the report "
                  "extrapolates the rest."),
    # Ceramics: polycrystalline, 99.5% pure and 98% dense in NSRDS-NBS 8.
    # The densities are of the full crystal.
    Material("aluminum oxide", ("alumina", "aluminium oxide", "Al2O3"), "ceramic",
             "polycrystalline aluminum oxide, 99.5% pure, 98% dense",
             ("NBS8 14", "Al2O3"), ("AL2O3(a)",), (3987, C539, "vol. 2, p. 20"), "Al2O3",
             "The density is the crystal's (alpha, corundum); the specimens behind the "
             "conductivity were 98% dense."),
    Material("beryllium oxide", ("beryllia", "BeO"), "ceramic",
             "polycrystalline beryllium oxide, 99.5% pure, 98% dense",
             ("NBS8 14", "BeO"), ("BeO(a)",), (3008, C539, "vol. 1, p. 37"), "BeO",
             "The density is the crystal's; the specimens behind the conductivity were 98% dense."),
    Material("magnesium oxide", ("magnesia", "MgO"), "ceramic",
             "polycrystalline magnesium oxide, 99.5% pure, 98% dense",
             ("NBS8 14", "MgO"), ("MgO(cr)",), (3581, C539, "vol. 1, p. 39"), "MgO",
             "The density is the crystal's; the specimens behind the conductivity were 98% dense."),
    Material("titanium dioxide", ("titania", "rutile", "TiO2"), "ceramic",
             "polycrystalline titanium dioxide (rutile), 99.5% pure, 98% dense",
             ("NBS8 14", "TiO2"), ("TiO2(cr)",), (4250, C539, "vol. 1, p. 46"), "TiO2",
             "The density is the crystal's; the specimens behind the conductivity were 98% dense."),
    Material("thorium dioxide", ("thoria", "thorium oxide", "ThO2"), "ceramic",
             "polycrystalline thorium dioxide, 99.5% pure, 98% dense",
             ("NBS8 14", "ThO2"), (), (9991, C539, "vol. 1, p. 58"), "ThO2",
             "The density is the crystal's; the specimens behind the conductivity were 98% dense."),
    Material("quartz, parallel to c-axis", ("quartz parallel",), "ceramic",
             "single-crystal quartz, heat flow parallel to the c-axis",
             ("NBS8 14", "Quartz parallel to c-axis"), ("SiO2(a-qz)", "SiO2(b-qz)"),
             (2647, C539, "vol. 3, p. 25"), "SiO2"),
    Material("quartz, perpendicular to c-axis", ("quartz perpendicular",), "ceramic",
             "single-crystal quartz, heat flow perpendicular to the c-axis",
             ("NBS8 14", "Quartz perpendicular to c-axis"), ("SiO2(a-qz)", "SiO2(b-qz)"),
             (2647, C539, "vol. 3, p. 25"), "SiO2"),
    Material("diamond, type I", ("diamond type I",), "ceramic", "high-purity type I diamond",
             ("NBS8 14", "Diamond type I"), (), (3515, C539, "vol. 2, p. 6"), "C"),
    Material("diamond, type IIa", ("diamond type IIa",), "ceramic",
             "high-purity type IIa diamond",
             ("NBS8 14", "Diamond type IIa"), (), (3515, C539, "vol. 2, p. 6"), "C"),
    Material("diamond, type IIb", ("diamond type IIb",), "ceramic",
             "high-purity type IIb diamond",
             ("NBS8 14", "Diamond type IIb"), (), (3515, C539, "vol. 2, p. 6"), "C"),
    # Glasses
    Material("fused quartz", ("fused silica", "vitreous silica", "quartz glass", "silica glass"),
             "glass", "clear fused quartz, high purity", ("NBS8 14", "Quartz clear fused")),
    Material("Corning 7740 glass", ("Corning 7740", "Pyrex 7740"), "glass",
             "Corning code 7740 borosilicate glass", ("NBS8 14", "Corning 7740 glass")),
    Material("Pyroceram 9606", ("Pyroceram",), "glass",
             "Pyroceram brand glass-ceramic, code 9606", ("NBS8 14", "Pyroceram 9606")),
]

# Names that cover several materials: an error lists the choices
AMBIGUOUS = {
    "quartz": ["quartz, parallel to c-axis", "quartz, perpendicular to c-axis", "fused quartz"],
    "diamond": ["diamond, type I", "diamond, type IIa", "diamond, type IIb"],
    "C": ["diamond, type I", "diamond, type IIa", "diamond, type IIb"],
    "SiO2": ["quartz, parallel to c-axis", "quartz, perpendicular to c-axis", "fused quartz"],
    "stainless steel": ["stainless steel 304", "stainless steel 316", "stainless steel 347"],
    "stainless": ["stainless steel 304", "stainless steel 316", "stainless steel 347"],
}


def read_source_table(filename):
    """Read a transcribed table: {column: [(T, value as printed), ...]}, in file order."""
    with open(SOURCE_DIR / filename, encoding="utf-8") as f:
        rows = list(csv.reader(line for line in f if not line.startswith("#")))
    header, rows = rows[0], rows[1:]
    columns = {name: [] for name in header[1:]}
    for row in rows:
        for name, cell in zip(header[1:], row[1:]):
            if cell.strip():
                columns[name].append((Decimal(row[0]), cell.strip()))
    return columns


def parse_cell(cell):
    """'[(0.420)]' -> (Decimal('0.420'), {'liquid', 'extrapolated'}); '1.19E-5*' ->
    (Decimal('0.0000119'), {'calculated'})"""
    flags = set()
    if cell.endswith("!"):
        flags.add("estimated")
        cell = cell[:-1]
    if cell.endswith("*"):
        flags.add("calculated")
        cell = cell[:-1]
    if cell.startswith("[") and cell.endswith("]"):
        flags.add("liquid")
        cell = cell[1:-1].strip()
    if cell.startswith("(") and cell.endswith(")"):
        flags.add("extrapolated")
        cell = cell[1:-1].strip()
    return Decimal(cell), flags


FLAGS = ("extrapolated", "estimated", "calculated")


def table_record(material, prop, tables, spec, factor):
    """One property in SI units against T, from a column of a transcribed
    table: ``spec`` is (tables key, column) and ``tables`` the matching
    TABLES or CP_TABLES. Liquid rows and the reports' 0 at 0 K are dropped."""
    key, column = spec
    source, where, _ = tables[key][:3]
    where = where[column] if isinstance(where, dict) else f"{where}, column {column!r}"
    points = []
    for T, cell in read_source_table(tables[key][2])[column]:
        value, flags = parse_cell(cell)
        if "liquid" in flags:
            log.debug("%s: dropping liquid %s at %s K", material.name, prop, T)
            continue
        if T == 0:  # a value of 0 at 0 K anchors a curve, not a row to interpolate from
            continue
        points.append((T, value * factor, flags))
    points.sort(key=lambda p: p[0])
    T = [p[0] for p in points]
    if any(b <= a for a, b in zip(T, T[1:])):
        raise ValueError(f"{material.name}: {prop} temperatures are not increasing")
    record = {
        "form": "table", "source": source, "where": where,
        "T": [float(t) for t in T], "values": [float(p[1]) for p in points],
    }
    for flag in FLAGS:
        flagged = [float(p[0]) for p in points if flag in p[2]]
        if flagged:
            record[flag] = flagged
    return record


def poly_record(poly):
    """A polynomial in T, its coefficients converted to SI units"""
    record = {
        "form": "polynomial", "source": poly.source, "where": poly.where,
        "T_min": float(poly.T_min), "T_max": float(poly.T_max),
        "coefficients": [float(Decimal(c) * poly.factor) for c in poly.coefficients],
    }
    if poly.note:
        record["note"] = poly.note
    return record


def conductivity(material):
    """Solid-state k in W/(m K)"""
    if isinstance(material.k, Poly):
        return poly_record(material.k)
    return table_record(material, "k", TABLES, material.k, 100)  # W/(cm K) -> W/(m K)


def read_thermo(path):
    """NASA's thermo.inp as {name: [entry, ...]}, where an entry is
    (molar mass in g/mol, [(T_low, T_high, a1..a7), ...]). A phase can be
    listed twice, once each side of a magnetic transition."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith("thermo")) + 2
    species = {}
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.startswith(("!", "END")):
            i += 1
            continue
        name, data = line[:18].strip(), lines[i + 1]
        intervals, molar_mass = int(data[:2]), float(data[52:65])
        i += 2
        if intervals == 0:
            i += 1
        fits = []
        for _ in range(intervals):
            lo, hi = float(lines[i][:11]), float(lines[i][11:22])
            c1, c2 = lines[i + 1].replace("D", "E"), lines[i + 2].replace("D", "E")
            a = [float(c1[16 * k:16 * k + 16]) for k in range(5)]
            a += [float(c2[:16]), float(c2[16:32])]
            fits.append((lo, hi, *a))
            i += 3
        species.setdefault(name, []).append((molar_mass, fits))
    return species


def nasa_cp(a, T):
    """c_p/R from one interval's coefficients"""
    return a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2 + a[5] * T**3 + a[6] * T**4


def specific_heat(material, nasa):
    """c_p from a polynomial, a transcribed table (in J/(kg K)), or NASA's
    fits for the material's solid phases, joined end to end."""
    if isinstance(material.cp, Poly):
        return poly_record(material.cp)
    if material.cp[0] in CP_TABLES:
        return table_record(material, "c_p", CP_TABLES, material.cp, CAL * 1000)
    fits, molar_mass = [], None
    for name in material.cp:
        for M, entry in nasa[name]:
            if molar_mass is not None and abs(M - molar_mass) > 1e-6:
                raise ValueError(f"{material.name}: {name} has a different molar mass")
            molar_mass = M
            fits.extend(entry)
    fits.sort(key=lambda f: f[0])
    for (lo1, hi1, *_), (lo2, hi2, *_) in zip(fits, fits[1:]):
        if abs(hi1 - lo2) > 1e-6:
            raise ValueError(f"{material.name}: NASA's fits leave a gap from {hi1} to {lo2} K")
    first = material.cp[0]
    lo = fits[0][0]
    if lo <= T_LOW:
        T_low, check = lo, None
    elif first in JANAF_CP_200K:
        janaf_file, janaf = JANAF_CP_200K[first]
        nasa_value = R * nasa_cp(fits[0][2:], T_LOW)
        error = nasa_value / janaf - 1
        check = f"NASA's fit at {T_LOW:g} K is {error:+.2%} from JANAF ({janaf_file})"
        if abs(error) <= CHECK_TOLERANCE:
            T_low = T_LOW
        else:
            T_low, check = lo - 10, check + f"; used from {lo - 10:g} K only"
        log.info("check %s: %s", material.name, check)
    else:
        T_low, check = lo - 10, f"no JANAF table to check against; used from {lo - 10:g} K"
        log.info("check %s: %s", material.name, check)
    record = {
        "form": "nasa9", "source": NASA, "species": list(material.cp), "M": molar_mass,
        "T_low": T_low, "T_high": fits[-1][1],
        "fits": [list(f) for f in fits],
    }
    if check:
        record["check"] = check
    return record


def build(thermo, out):
    nasa = read_thermo(thermo)
    names = {}
    for m in MATERIALS:
        for n in (m.name, *m.aliases):
            # as kilojoule.solid matches them: formulas exactly, words by letters and digits
            key = n if FORMULA.match(n) else "".join(ch for ch in n.lower() if ch.isalnum())
            if names.setdefault(key, m.name) != m.name:
                raise ValueError(f"{n!r} names both {names[key]!r} and {m.name!r}")
    materials = []
    for m in MATERIALS:
        record = {"name": m.name, "aliases": list(m.aliases), "category": m.category,
                  "description": m.description}
        if m.formula:
            record["formula"] = m.formula
        record["conductivity"] = conductivity(m)
        if m.cp:
            record["specific_heat"] = specific_heat(m, nasa)
        if m.density:
            value, source, where = m.density
            record["density"] = {"value": float(value), "source": source, "where": where}
        if m.note:
            record["note"] = m.note
        materials.append(record)
        log.debug("%s: k is a %s from %s", m.name, record["conductivity"]["form"],
                  record["conductivity"]["source"])
    data = {
        "about": "Properties of solids for kilojoule.solid. Built by "
                 "tools/build_solid_tables.py; do not edit by hand. Conductivity in W/(m K) "
                 "and specific heat in J/(kg K), against T in K, in one of three forms: "
                 "'table', values at the temperatures T, with straight lines between them; "
                 "'polynomial', c0 + c1 T + c2 T^2 + ... from T_min to T_max; and, for "
                 "specific heat, 'nasa9', NASA 9-coefficient fits, c_p/R = "
                 "a1/T^2 + a2/T + a3 + a4 T + a5 T^2 + a6 T^3 + a7 T^4 with R = "
                 f"{R} J/(mol K) and M in g/mol, each row [T_low, T_high, a1, ..., a7]. "
                 "Density in kg/m^3 near 25 degC. Each source is a key in "
                 "kilojoule/_bibliography.py.",
        "ambiguous": AMBIGUOUS,
        "materials": materials,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    log.info("wrote %s (%d materials)", out, len(materials))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--thermo", type=Path, help="NASA thermo.inp (downloaded if omitted)")
    parser.add_argument("--out", type=Path, default=OUT, help=f"output file (default {OUT})")
    parser.add_argument("-v", "--verbose", action="store_true", help="show each step")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(message)s")
    if args.thermo:
        build(args.thermo, args.out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "thermo.inp"
        log.info("downloading %s", THERMO_URL)
        urllib.request.urlretrieve(THERMO_URL, path)
        build(path, args.out)


if __name__ == "__main__":
    main()
