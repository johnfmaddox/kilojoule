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

    Beryllium takes all three from NASA CR-71699 (Touloukian, 1966):
    conductivity, specific heat and density from its Tables I-2, V-2 and
    VI-2, transcribed as printed into
    ``tools/solid_sources/touloukian1966_elements_*.csv``, with the
    correction on the report's errata sheet.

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

    Materials for low temperatures, which kiloJoule has no other source
    for, and "stainless steel 316, cryogenic", take k and c_p from the
    curve fits of NIST's cryogenic material properties database, from
    about 4 K to 300 K, as ``tools/fetch_nist_cryogenic.py`` copies them
    into ``tools/solid_sources/nist_cryogenic_fits.csv``. Each fit is
    log10 y = a + b x + ... + i x^8 with x = log10(T/K), used over the
    equation range the page gives; where a page splits a property into
    two fits, they are joined end to end.

    Total hemispherical emissivity comes from Chapter III of NASA
    CR-71699 (DeWitt, Chua and Parrott): the recommended values for ideal
    (clean, optically smooth) surfaces of eight metals, four alloys and
    three oxides, and a typical curve for white beryllium oxide,
    transcribed as printed into
    ``tools/solid_sources/touloukian1966_emissivity.csv`` with the
    report's uncertainty on each row. Values on the dashed part of the
    report's curves are kept and flagged. The oxides' values are normal
    total emissivities, which the report treats as hemispherical.

    Building and insulation materials, and plastics and rubber near room
    temperature, take k and density from NIST Standard Reference Database
    81: the guarded-hot-plate measurements that
    ``tools/fetch_nist_srd81.py`` selects for each material and copies into
    ``tools/solid_sources/nist_srd81_selected.csv``. k is a least-squares
    line through a material's measurements (``srd81_fit``), or their mean
    where they span under 20 K or ``SRD81_FIT`` says the specimens differ
    more than their temperatures; it holds over the temperatures measured.
    The density is the specimens' mean bulk density. The database has no
    specific heats.

    Materials without a public source for a property are kept, and that
    property is left out: kilojoule.solid raises an error that says so.
"""

import argparse
import csv
import json
import logging
import math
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
CRYO = "NISTCryogenics"  # NIST's cryogenic material properties pages
SRD81 = "NISTInsulation"  # NIST SRD 81, building and insulation materials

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
    "TPRC elements k": (TPRC, {"Beryllium": "Table I-2, p. 10"}, "touloukian1966_elements_k.csv"),
}
# The source tables of specific heat: cal g^-1 K^-1 against T in K
CP_TABLES = {
    "TPRC c_p": (TPRC, {c: t[1] for c, t in TPRC_TABLES.items()}, "touloukian1966_alloys_cp.csv"),
    "TPRC elements c_p": (TPRC, {"Beryllium": "Table V-2, p. 282"},
                          "touloukian1966_elements_cp.csv"),
}

# NASA CR-71699, Chapter III: the transcribed emissivities, and each
# column's table in the report
EMISSIVITY_FILE = "touloukian1966_emissivity.csv"
EMISSIVITY_TABLES = {
    "Aluminum": "Table III-1B, p. 138",
    "Beryllium": "Table III-2, p. 140",
    "Chromium": "Table III-3, p. 142",
    "Copper": "Table III-4B, p. 145",
    "Iron": "Table III-5, p. 147",
    "Nickel": "Table III-8B, p. 152",
    "Niobium": "Table III-9B, p. 155",
    "Tin": "Table III-10, p. 157",
    "Titanium": "Table III-11, p. 159",
    "Aluminum alloy 6061-T6": "Table III-13, p. 162",
    "Aluminum alloy 7075-T6": "Table III-14A, p. 164",
    "Stainless steel 347": "Table III-17A, p. 171",
    "Inconel X-750": "Table III-18, p. 175",
    "Aluminum oxide": "Table III-20, p. 179",
    "Beryllium oxide, white, typical": "Table III-21B, p. 182",
    "Magnesium oxide": "Table III-22, p. 184",
    "Silicon dioxide": "Table III-23, p. 186",
}
IDEAL = ("of an ideal surface: clean, optically smooth and of the bulk material; real "
         "surfaces (oxidized, rough, blasted, contaminated) emit more, often several times as much")
OXIDE = ("normal total emissivity, which the report does not convert: for oxides, good diffusers, "
         "hemispherical and normal differ by less than the uncertainty")


@dataclass(frozen=True)
class Emissivity:
    """A column of touloukian1966_emissivity.csv, and what .source adds about it"""

    column: str
    note: str = ""


def emissivity_spec(column, note=""):
    return Emissivity(column, note)


# The NIST cryogenic pages used, by the names .source gives them
NIST_FITS = "nist_cryogenic_fits.csv"
NIST_PAGES = {
    "1100 Aluminum": "/cryogenics/materials/1100 Aluminum/1100 Aluminum_rev.htm",
    "3003F Aluminum": "/cryogenics/materials/3003F Aluminum/3003FAluminum_rev.htm",
    "5083 Aluminum": "/cryogenics/materials/5083 Aluminum/5083Aluminum_rev.htm",
    "6063-T5 Aluminum": "/cryogenics/materials/6063_T5 Alulminum/6063-T5Aluminum_rev.htm",
    "310 Stainless": "/cryogenics/materials/310 Stainless/310Stainless_rev.htm",
    "316 Stainless": "/cryogenics/materials/316Stainless/316Stainless_rev.htm",
    "Nickel Steel (Fe-2.25 Ni)": "/cryogenics/materials/NickelSteel/NickelSteel_Fe2.25Ni)_rev.htm",
    "Nickel Steel (Fe-3.25 Ni)": "/cryogenics/materials/NickelSteel/NickelSteel_Fe3.25Ni)_rev.htm",
    "Nickel Steel (Fe-5.0 Ni)": "/cryogenics/materials/NickelSteel/NickelSteel_Fe5.0Ni)_rev.htm",
    "Nickel Steel (Fe-9.0 Ni)": "/cryogenics/materials/NickelSteel/NickelSteel_Fe9.0Ni)_rev.htm",
    "Inconel 718": "/cryogenics/materials/Iconel 718/Inconel718_rev.htm",
    "Invar (Fe-36Ni)": "/cryogenics/materials/Invar(Fe-36Ni)/Invar_rev.htm",
    "Ti 6Al 4V": "/cryogenics/materials/Ti6Al4V/Ti6Al4V_rev.htm",
    "Titanium 15-3-3-3": "/cryogenics/materials/Titanium/Titanium.htm",
    "Brass": "/cryogenics/materials/Brass/Brass_rev.htm",
    "Beryllium Copper": "/cryogenics/materials/Beryllium Copper/BerylliumCopper_rev.htm",
    "G-10 CR (Fiberglass Epoxy)": "/cryogenics/materials/G-10 CR Fiberglass Epoxy/"
                                  "G10CRFiberglassEpoxy_rev.htm",
    "Polyamide (Nylon)": "/cryogenics/materials/Polyamide (Nylon)/PolyamideNylon_rev.htm",
    "Polyimide (Kapton)": "/cryogenics/materials/Polyimide Kapton/PolyimideKapton_rev.htm",
    "Teflon": "/cryogenics/materials/Teflon/Teflon_rev.htm",
    "Polyethylene Terephthalate": "/cryogenics/materials/PET/PET_rev.htm",
}

# NIST SRD 81's measurements, as tools/fetch_nist_srd81.py selects them
SRD81_FILE = "nist_srd81_selected.csv"
SRD81_K = Decimal("1055.05585262") * Decimal("0.0254") / (
    3600 * Decimal("0.3048") ** 2 * Decimal(5) / 9)  # W/(m K) per Btu in/(h ft^2 degF)
SRD81_RHO = Decimal("0.45359237") / Decimal("0.3048") ** 3  # kg/m^3 per lb/ft^3
SRD81_LINE_SPAN = 20.0  # K: records spanning less than this give a constant
SRD81_BAND = 5.0  # K: a constant from records spanning under 10 K holds this far either side
T_REF = 297.15  # K, where the database's measurements cluster
# Materials whose records don't give a temperature dependence: their
# specimens differ more than their temperatures do
SRD81_FIT = {
    "insulating fiberboard": "constant",  # wood and cane boards, most at 21-35 degC
    "perlite, loose fill": "constant",  # different products, 22-54 degC
    "gypsum plaster, perlite aggregate": "constant",  # different mixes
    "concrete, perlite aggregate": "constant",  # different mixes
    "concrete, vermiculite aggregate": "constant",  # different mixes
    "concrete block": "constant",  # a CMU block and a cinder block
}


@dataclass(frozen=True)
class Srd81:
    """k (and density, if a Material gives none) from the NIST SRD 81
    records that fetch_nist_srd81.py selected for the material"""


SRD = Srd81()


def read_srd81():
    """nist_srd81_selected.csv as {material: [row, ...]}"""
    with open(SOURCE_DIR / SRD81_FILE, encoding="utf-8") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        found = {}
        for r in rows:
            found.setdefault(r["material"], []).append(r)
    return found


def srd81_fit(material, rows, fit="line"):
    """A least-squares line k = a + b T through a material's records (T in
    K), or their mean if ``fit`` is "constant", the records span under
    SRD81_LINE_SPAN, or there are fewer than three. The range is the
    records' span, widened to SRD81_BAND either side of its middle when the
    span is under twice that."""
    T = [(float(Decimal(str(r["mean temperature F"])) - 32) / 1.8 + 273.15) for r in rows]
    k = [float(Decimal(str(r["k Btu in/(h ft2 F)"])) * SRD81_K) for r in rows]
    rho = [float(Decimal(str(r["density lb/ft3"])) * SRD81_RHO) for r in rows]
    n, span = len(rows), max(T) - min(T)
    T_mean, k_mean = sum(T) / n, sum(k) / n
    if fit not in ("line", "constant"):
        raise ValueError(f"{material}: fit is 'line' or 'constant', not {fit!r}")
    if fit == "line" and span >= SRD81_LINE_SPAN and n >= 3:
        b = (sum((t - T_mean) * (y - k_mean) for t, y in zip(T, k))
             / sum((t - T_mean) ** 2 for t in T))
        coefficients = [k_mean - b * T_mean, b]
    else:
        coefficients = [k_mean]
    predicted = [sum(c * t**i for i, c in enumerate(coefficients)) for t in T]
    dof = n - len(coefficients)
    scatter = ""
    if dof > 0:
        s = math.sqrt(sum((y - p) ** 2 for y, p in zip(k, predicted)) / dof) / k_mean
        scatter = f"±{max(s, 0.01):.0%}"
    if span < 2 * SRD81_BAND:
        middle = (max(T) + min(T)) / 2
        T_min, T_max = middle - SRD81_BAND, middle + SRD81_BAND
    else:
        T_min, T_max = min(T), max(T)
    return {
        "T": T, "k": k, "coefficients": coefficients, "scatter": scatter,
        "T_min": round(T_min, 2), "T_max": round(T_max, 2),
        "rho": sum(rho) / n, "rho_low": min(rho), "rho_high": max(rho),
        "k_ref": sum(c * T_REF**i for i, c in enumerate(coefficients)),
        "years": sorted({int(r["date"].split("/")[-1]) for r in rows}),
    }


def srd81_records(material):
    """The k and density records of a material from NIST SRD 81"""
    rows = read_srd81().get(material.name)
    if not rows:
        raise ValueError(f"{material.name}: no records in {SRD81_FILE}; "
                         "add a selection to tools/fetch_nist_srd81.py and run it")
    fit = srd81_fit(material.name, rows, SRD81_FIT.get(material.name, "line"))
    n, years = len(rows), fit["years"]
    measured = f"{years[0]}" if len(years) == 1 else f"{years[0]}-{years[-1]}"
    density = (f"{fit['rho_low']:.0f} to {fit['rho_high']:.0f} kg/m^3"
               if round(fit["rho_low"]) != round(fit["rho_high"]) else f"{fit['rho']:.0f} kg/m^3")
    if n == 1:
        how = f"one measurement, on a specimen of {density}, measured {measured}"
    else:
        kind = "least-squares line through" if len(fit["coefficients"]) > 1 else "mean of"
        how = f"{kind} {n} measurements on specimens of {density}, measured {measured}"
        if len(fit["coefficients"]) == 1 and max(fit["T"]) - min(fit["T"]) >= SRD81_LINE_SPAN:
            how += (", held constant: the specimens differ more than their temperatures do"
                    if material.name in SRD81_FIT else
                    ", held constant: two measurements are too few for a line")
    if fit["T_max"] - fit["T_min"] > max(fit["T"]) - min(fit["T"]) + 1e-6:
        how += (f"; measured from {min(fit['T']):.1f} K to {max(fit['T']):.1f} K, used "
                f"{SRD81_BAND:g} K either side")
    ids = ", ".join(r["id"] for r in rows)
    k = {
        "form": "polynomial", "source": SRD81,
        "where": f"record{'s' if n > 1 else ''} {ids}",
        "T_min": fit["T_min"], "T_max": fit["T_max"],
        "coefficients": [float(f"{c:.6g}") for c in fit["coefficients"]],
        "records": [int(r["id"]) for r in rows],
        "note": how,
    }
    if fit["scatter"]:
        k["uncertainty"] = f"{fit['scatter']} (the measurements' scatter about the fit, one standard deviation)"
    rho = {"value": float(f"{fit['rho']:.4g}"), "source": SRD81,
           "where": "the mean bulk density of the specimens behind k" if n > 1
           else "the bulk density of the specimen behind k"}
    return k, rho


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


@dataclass(frozen=True)
class Nist:
    """Fits from one NIST cryogenic page, by their numbers in
    nist_cryogenic_fits.csv; several fits of one property must cover
    adjoining ranges, lowest first."""

    page: str  # key in NIST_PAGES
    fits: tuple


def nist(page, *fits):
    return Nist(page, fits)


@dataclass
class Material:
    """One material: its names, and where each property comes from."""

    name: str
    aliases: tuple
    category: str  # metal, alloy, ceramic, glass, polymer, composite, insulation or building
    description: str
    k: object = None  # (TABLES key, column), a Poly in W/(m K), a Nist, or SRD (NIST SRD 81)
    cp: object = ()  # NASA species low temperature to high, (CP_TABLES key, column), a Poly,
    # or a Nist
    density: tuple = ()  # (kg/m^3, source's key in kilojoule/_bibliography.py, where in it)
    formula: str = ""
    note: str = ""
    emissivity: Emissivity = None


def tprc(column):
    """The k and c_p tables of one alloy in NASA CR-71699, and its density at 300 K"""
    return ("TPRC k", column), ("TPRC c_p", column)


def tprc_density(value, column):
    return (value, TPRC, TPRC_TABLES[column][2] + ", at 300 K")


MATERIALS = [
    # Pure metals
    Material("aluminum", ("aluminium", "Al"), "metal", "pure aluminum",
             ("NBS8 2b", "Aluminum"), ("AL(cr)",), (2697, C539, "vol. 1, p. 12"), "Al",
             emissivity=emissivity_spec("Aluminum")),
    Material("copper", ("Cu",), "metal", "pure copper",
             ("NBS8 2b", "Copper"), ("Cu(cr)",), (8932, C539, "vol. 1, p. 15"), "Cu",
             emissivity=emissivity_spec("Copper")),
    Material("gold", ("Au",), "metal", "pure gold",
             ("NBS8 2b", "Gold"), (), (19302, C539, "vol. 1, p. 33"), "Au"),
    Material("iron", ("Fe", "pure iron"), "metal", "pure iron",
             ("NBS8 2b", "Iron"), ("Fe(a)", "Fe(c)", "Fe(d)"), (7874, C539, "vol. 4, p. 3"), "Fe",
             emissivity=emissivity_spec("Iron")),
    Material("Armco iron", ("armco",), "metal",
             "Armco iron, a commercially pure iron; specific heat and density of pure iron",
             ("NBS8 2b", "Iron (Armco)"), ("Fe(a)", "Fe(c)", "Fe(d)"),
             (7874, C539, "vol. 4, p. 3 (pure iron)"),
             emissivity=emissivity_spec("Iron", "the report's curve for iron, from pure and Armco specimens")),
    Material("platinum", ("Pt",), "metal", "pure platinum",
             ("NBS8 2b", "Platinum"), (), (21472, C539, "vol. 1, p. 31"), "Pt"),
    Material("silver", ("Ag",), "metal", "pure silver",
             ("NBS8 2b", "Silver"), ("Ag(cr)",), (10500, C539, "vol. 1, p. 24"), "Ag"),
    Material("tungsten", ("W", "wolfram"), "metal", "pure tungsten",
             ("NBS8 2b", "Tungsten"), ("W(cr)",), (19265, C539, "vol. 1, p. 29"), "W"),
    Material("beryllium", ("Be",), "metal", "beryllium, 99.99+% pure",
             ("TPRC elements k", "Beryllium"), ("TPRC elements c_p", "Beryllium"),
             (1846, TPRC, "Table VI-2, p. 437, at 300 K"), "Be",
             "The conductivity from 310 K to 1240 K is derived from measurements on "
             "less pure beryllium.",
             emissivity=emissivity_spec("Beryllium", "data were scarcer than for the "
                                        "other metals")),
    Material("cadmium", ("Cd",), "metal", "polycrystalline cadmium, 99.999+% pure",
             ("NBS16 2b", "Cadmium"), ("Cd(cr)",), (8642, C539, "vol. 3, p. 11"), "Cd"),
    Material("chromium", ("Cr",), "metal", "chromium, 99.998% pure",
             ("NBS16 2b", "Chromium"), ("Cr(cr)",), (7200, C539, "vol. 5, p. 20"), "Cr",
             emissivity=emissivity_spec("Chromium", "the report asks for more data to fix the curve with any "
                                     "confidence")),
    Material("lead", ("Pb",), "metal", "lead, 99.99% pure",
             ("NBS16 2b", "Lead"), ("Pb(cr)",), (11341, C539, "vol. 1, p. 34"), "Pb"),
    Material("magnesium", ("Mg",), "metal", "magnesium, 99.98+% pure",
             ("NBS16 2b", "Magnesium"), ("Mg(cr)",), (1737, C539, "vol. 1, p. 11"), "Mg"),
    Material("molybdenum", ("Mo",), "metal", "molybdenum, 99.95% pure",
             ("NBS16 2b", "Molybdenum"), ("Mo(cr)",), (10220, C539, "vol. 1, p. 21"), "Mo"),
    Material("nickel", ("Ni",), "metal", "nickel, 99.99+% pure",
             ("NBS16 2b", "Nickel"), ("Ni(cr)",), (8907, C539, "vol. 1, p. 13"), "Ni",
             emissivity=emissivity_spec("Nickel")),
    Material("niobium", ("columbium", "Nb"), "metal", "niobium, 99.9+% pure",
             ("NBS16 2b", "Niobium"), ("Nb(cr)",), (8570, PUBCHEM, "periodic table data; no temperature given"),
             "Nb", emissivity=emissivity_spec("Niobium")),
    Material("tantalum", ("Ta",), "metal", "tantalum, 99.9% pure",
             ("NBS16 2b", "Tantalum"), ("Ta(cr)",), (16626, C539, "vol. 1, p. 31"), "Ta"),
    Material("tin", ("white tin", "Sn"), "metal", "polycrystalline white tin, 99.999+% pure",
             ("NBS16 2b", "Tin"), ("Sn(cr)",), (7286, C539, "vol. 1, p. 26"), "Sn",
             emissivity=emissivity_spec("Tin", "from measurements at 76 K, following the temperature dependence "
                                "that the electrical resistivity predicts")),
    Material("titanium", ("Ti",), "metal", "polycrystalline titanium, 99.99% pure",
             ("NBS16 2b", "Titanium"), ("Ti(a)", "Ti(b)"), (4503, C539, "vol. 3, p. 4"), "Ti",
             emissivity=emissivity_spec("Titanium", "from three sets of measurements far apart in "
                                     "temperature")),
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
             emissivity=emissivity_spec("Aluminum alloy 6061-T6"),
             note="No conductivity measurements: the report estimates the curve from a "
                  "handbook value of 155 W/(m K) at 298 K. Heating at moderately high "
                  "temperatures destroys the temper and raises the conductivity."),
    Material("aluminum 7075-T6", ("7075-T6 aluminum", "Al 7075-T6", "7075-T6"), "alloy",
             "aluminum alloy 7075 (5.6% Zn, 2.5% Mg, 1.6% Cu) in the T6 temper",
             *tprc("Aluminum alloy 7075-T6"),
             tprc_density(2800, "Aluminum alloy 7075-T6"),
             emissivity=emissivity_spec("Aluminum alloy 7075-T6", "computed by the report from its recommended "
                                                   "normal total emissivity (Table III-14B)"),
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
             tprc_density(8247, "Inconel X-750"),
             emissivity=emissivity_spec("Inconel X-750", "set below earlier measurements on the strength of "
                                          "theoretical predictions")),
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
             tprc_density(7899, "Stainless steel 347"),
             emissivity=emissivity_spec("Stainless steel 347", "computed by the report from its recommended "
                                                "normal total emissivity (Table III-17B)")),
    Material("Ti-5Al-2.5Sn", ("titanium alloy A-110AT", "A-110AT"), "alloy",
             "titanium alloy Ti-5Al-2.5Sn (A-110AT), extra-low-interstitial grade",
             *tprc("Titanium alloy A-110AT"),
             tprc_density(4430, "Titanium alloy A-110AT"),
             note="One set of conductivity measurements, from 310 to 810 K; the report "
                  "extrapolates the rest."),
    # Alloys for low temperatures, from NIST's cryogenic pages
    Material("aluminum 1100", ("1100 aluminum", "Al 1100", "UNS A91100"), "alloy",
             "aluminum alloy 1100 (99.0% minimum Al), UNS A91100",
             nist("1100 Aluminum", 1)),
    Material("aluminum 3003-F", ("3003-F aluminum", "Al 3003-F", "3003-F", "aluminum 3003",
                                 "3003 aluminum", "Al 3003", "UNS A93003"), "alloy",
             "aluminum alloy 3003 (1.2% Mn) as fabricated (F), UNS A93003",
             nist("3003F Aluminum", 1), nist("3003F Aluminum", 2),
             note="NIST gives the same specific-heat fit for 3003, 5083 and 6061."),
    Material("aluminum 5083", ("5083 aluminum", "Al 5083", "UNS A95083"), "alloy",
             "aluminum alloy 5083 (4.4% Mg, 0.7% Mn), UNS A95083",
             nist("5083 Aluminum", 1), nist("5083 Aluminum", 2),
             note="NIST gives the same specific-heat fit for 3003, 5083 and 6061."),
    Material("aluminum 6063-T5", ("6063-T5 aluminum", "Al 6063-T5", "6063-T5", "UNS A96063"),
             "alloy", "aluminum alloy 6063 (0.7% Mg, 0.4% Si) in the T5 temper, UNS A96063",
             nist("6063-T5 Aluminum", 1)),
    Material("stainless steel 310", ("310 stainless steel", "AISI 310", "SS 310", "type 310",
                                     "310 stainless", "UNS S31000"), "alloy",
             "AISI type 310 stainless steel (24-26% Cr, 19-22% Ni), UNS S31000",
             nist("310 Stainless", 1), nist("310 Stainless", 2, 3)),
    Material("stainless steel 316, cryogenic", ("316 stainless steel, cryogenic",
                                                "SS 316, cryogenic", "AISI 316, cryogenic"),
             "alloy", "AISI type 316 stainless steel (16-18% Cr, 10-14% Ni, 2-3% Mo), "
             "below room temperature",
             nist("316 Stainless", 1), nist("316 Stainless", 2, 3),
             (7954, ANL, "Table 7, at 300 K"),
             note="NIST's fits, for 4 K to 300 K. 'stainless steel 316' is the same steel "
                  "from 300 K up, from another source: at 300 K the two differ by 9% in k "
                  "and 2% in c_p."),
    Material("2.25% nickel steel", ("Fe-2.25Ni", "2.25Ni steel", "nickel steel 2.25"), "alloy",
             "low-carbon steel with 2.25% nickel",
             nist("Nickel Steel (Fe-2.25 Ni)", 1), nist("Nickel Steel (Fe-2.25 Ni)", 2),
             note="NIST gives the same specific-heat fit for the four nickel steels."),
    Material("3.25% nickel steel", ("Fe-3.25Ni", "3.25Ni steel", "nickel steel 3.25"), "alloy",
             "low-carbon steel with 3.25% nickel",
             nist("Nickel Steel (Fe-3.25 Ni)", 1), nist("Nickel Steel (Fe-3.25 Ni)", 2),
             note="NIST gives the same specific-heat fit for the four nickel steels."),
    Material("5% nickel steel", ("Fe-5Ni", "Fe-5.0Ni", "5Ni steel", "nickel steel 5"), "alloy",
             "low-carbon steel with 5% nickel",
             nist("Nickel Steel (Fe-5.0 Ni)", 1), nist("Nickel Steel (Fe-5.0 Ni)", 2),
             note="NIST gives the same specific-heat fit for the four nickel steels."),
    Material("9% nickel steel", ("Fe-9Ni", "Fe-9.0Ni", "9Ni steel", "nickel steel 9"), "alloy",
             "low-carbon steel with 9% nickel, used for liquefied-gas tanks",
             nist("Nickel Steel (Fe-9.0 Ni)", 1), nist("Nickel Steel (Fe-9.0 Ni)", 2),
             note="NIST gives the same specific-heat fit for the four nickel steels."),
    Material("Inconel 718", ("alloy 718", "IN718", "UNS N07718"), "alloy",
             "nickel-chromium alloy Inconel 718 (50-55% Ni, 17-21% Cr, 5% Nb, 3% Mo), "
             "UNS N07718",
             nist("Inconel 718", 1)),
    Material("Invar", ("Fe-36Ni", "Invar 36", "UNS K93600"), "alloy",
             "iron-nickel alloy Invar (36% Ni), UNS K93600",
             nist("Invar (Fe-36Ni)", 1), nist("Invar (Fe-36Ni)", 2),
             note="NIST's specific heat is for 4 K to 27 K only."),
    Material("Ti-6Al-4V", ("titanium 6Al-4V", "Ti 6-4", "Ti64", "grade 5 titanium",
                           "UNS R56400"), "alloy",
             "titanium alloy Ti-6Al-4V, UNS R56400",
             nist("Ti 6Al 4V", 1)),
    Material("Ti-15V-3Cr-3Sn-3Al", ("Ti 15-3-3-3", "Ti-15-3", "titanium 15-3-3-3"), "alloy",
             "beta titanium alloy Ti-15V-3Cr-3Sn-3Al (Ti 15-3-3-3)",
             nist("Titanium 15-3-3-3", 1)),
    Material("cartridge brass", ("brass C26000", "C26000 brass", "70/30 brass", "UNS C26000"),
             "alloy", "cartridge brass (70% Cu, 30% Zn), UNS C26000",
             nist("Brass", 1)),
    Material("beryllium copper", ("copper beryllium", "BeCu"), "alloy",
             "beryllium copper (about 2% Be)",
             nist("Beryllium Copper", 1)),
    # Ceramics: polycrystalline, 99.5% pure and 98% dense in NSRDS-NBS 8.
    # The densities are of the full crystal.
    Material("aluminum oxide", ("alumina", "aluminium oxide", "Al2O3"), "ceramic",
             "polycrystalline aluminum oxide, 99.5% pure, 98% dense",
             ("NBS8 14", "Al2O3"), ("AL2O3(a)",), (3987, C539, "vol. 2, p. 20"), "Al2O3",
             "The density is the crystal's (alpha, corundum); the specimens behind the "
             "conductivity were 98% dense.",
             emissivity=emissivity_spec("Aluminum oxide", OXIDE + "; it rests on NBS measurements of sintered "
                 "specimens of about 30% porosity, and porosity and grain size change it")),
    Material("beryllium oxide", ("beryllia", "BeO"), "ceramic",
             "polycrystalline beryllium oxide, 99.5% pure, 98% dense",
             ("NBS8 14", "BeO"), ("BeO(a)",), (3008, C539, "vol. 1, p. 37"), "BeO",
             "The density is the crystal's; the specimens behind the conductivity were 98% dense.",
             emissivity=emissivity_spec("Beryllium oxide, white, typical", OXIDE + "; the report's typical "
                 "curve for white specimens, not a recommended value: black specimens measure "
                 "about 0.67 to 0.93")),
    Material("magnesium oxide", ("magnesia", "MgO"), "ceramic",
             "polycrystalline magnesium oxide, 99.5% pure, 98% dense",
             ("NBS8 14", "MgO"), ("MgO(cr)",), (3581, C539, "vol. 1, p. 39"), "MgO",
             "The density is the crystal's; the specimens behind the conductivity were 98% dense.",
             emissivity=emissivity_spec("Magnesium oxide", OXIDE + "; it rests on NBS measurements of sintered "
                 "specimens of about 30% porosity, and porosity and grain size change it")),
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
    Material("silica, polycrystalline", ("polycrystalline silica", "sintered silica"),
             "ceramic", "polycrystalline silicon dioxide: sintered, fine-grained or powder "
             "coatings", formula="SiO2",
             emissivity=emissivity_spec("Silicon dioxide", OXIDE + "; from powder "
                 "coatings, sintered specimens and fine-grained (under 20 micron) brick: "
                 "coarse grains (0.08 to 0.6 mm) measure 0.14 to 0.18 higher from 1273 K to 1773 K"),
             note="kiloJoule has only the emissivity of polycrystalline silica so far; "
                  "the quartz and fused quartz entries have its conductivity."),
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
    # Polymers and composites, from NIST's cryogenic pages
    Material("nylon", ("polyamide",), "polymer", "polyamide (nylon)",
             nist("Polyamide (Nylon)", 1), nist("Polyamide (Nylon)", 2)),
    Material("Kapton", ("polyimide",), "polymer", "polyimide (Kapton)",
             nist("Polyimide (Kapton)", 1), nist("Polyimide (Kapton)", 2)),
    Material("Teflon", ("PTFE", "polytetrafluoroethylene"), "polymer",
             "polytetrafluoroethylene (PTFE, Teflon)",
             nist("Teflon", 1), nist("Teflon", 2)),
    Material("polyethylene terephthalate", ("PET", "Mylar", "polyester film"), "polymer",
             "polyethylene terephthalate (PET, Mylar)",
             nist("Polyethylene Terephthalate", 1)),
    Material("G-10CR, normal direction", ("G-10 CR normal", "G10 normal", "G-10 normal"),
             "composite", "G-10CR glass-fabric/epoxy laminate, heat flow normal to the fabric",
             nist("G-10 CR (Fiberglass Epoxy)", 1), nist("G-10 CR (Fiberglass Epoxy)", 3)),
    Material("G-10CR, warp direction", ("G-10 CR warp", "G10 warp", "G-10 warp"),
             "composite",
             "G-10CR glass-fabric/epoxy laminate, heat flow along the fabric's warp",
             nist("G-10 CR (Fiberglass Epoxy)", 2), nist("G-10 CR (Fiberglass Epoxy)", 3)),
    # Insulation, from NIST SRD 81's measurements near room temperature
    # (records chosen by tools/fetch_nist_srd81.py); k and density only
    Material("glass fiber batt", ("fiberglass batt", "glass wool batt", "glass fiber blanket",
                                  "fiberglass blanket"), "insulation",
             "unfaced glass fiber building insulation, low density (11-16 kg/m^3)", SRD,
             note="Most of the measurements are of NIST's low-density glass fiber blanket "
                  "reference material, SRM 1451."),
    Material("glass fiber board", ("fiberglass board", "rigid fiberglass", "glass wool board"),
             "insulation", "resin-bonded glass fiber insulation board (67-159 kg/m^3)", SRD),
    Material("mineral wool batt", ("rock wool batt", "mineral wool blanket", "rock wool blanket",
                                   "slag wool batt"), "insulation",
             "mineral (rock or slag) wool batt or blanket (37-128 kg/m^3)", SRD),
    Material("mineral wool, loose fill", ("loose-fill mineral wool", "rock wool, loose fill",
                                          "loose-fill rock wool"), "insulation",
             "loose-fill mineral (rock) wool (84-230 kg/m^3)", SRD),
    Material("expanded polystyrene", ("EPS", "expanded polystyrene foam", "bead board",
                                      "polystyrene bead board"), "insulation",
             "expanded (bead) polystyrene foam board (13-30 kg/m^3)", SRD),
    Material("extruded polystyrene", ("XPS", "extruded polystyrene foam"), "insulation",
             "extruded polystyrene foam board (29-35 kg/m^3)", SRD,
             note="Measured 1966-1975, with the blowing agents of the time; today's boards "
                  "use other gases."),
    Material("polyurethane foam", ("rigid polyurethane foam", "polyurethane foam board",
                                   "PUR foam", "urethane foam"), "insulation",
             "rigid closed-cell polyurethane foam board (23-42 kg/m^3)", SRD,
             note="Measured 1963-1975, when rigid polyurethane foams were blown with "
                  "fluorocarbon gases. Their conductivity rises with age as air diffuses into "
                  "the cells, and today's foams use other gases, so an aged or modern board "
                  "conducts more."),
    Material("cellular glass", ("foam glass", "foamed glass"), "insulation",
             "cellular (foamed) glass block (129-187 kg/m^3)", SRD),
    Material("corkboard", ("cork board", "cork"), "insulation",
             "expanded corkboard (86-130 kg/m^3)", SRD,
             note="Most of the measurements are of the ASHVE cork calibration specimens of "
                  "1947-1949."),
    Material("perlite, loose fill", ("expanded perlite", "loose-fill perlite", "perlite"),
             "insulation", "expanded perlite, loose fill (87-150 kg/m^3)", SRD),
    Material("vermiculite, loose fill", ("expanded vermiculite", "loose-fill vermiculite",
                                         "vermiculite"), "insulation",
             "expanded vermiculite, loose fill (82-145 kg/m^3)", SRD),
    Material("cellulose, loose fill", ("cellulose insulation", "loose-fill cellulose"),
             "insulation",
             "loose-fill cellulose insulation of ground or shredded paper (24-60 kg/m^3)", SRD),
    Material("silica aerogel", ("aerogel",), "insulation",
             "silica aerogel powder and granules, plain and opacified (73-146 kg/m^3)", SRD),
    Material("ceramic fiber board", ("ceramic fibre board", "ceramic fiber"), "insulation",
             "ceramic fiber insulation board (146 kg/m^3)", SRD,
             note="One set of specimens, from an Oak Ridge National Laboratory round robin "
                  "(1977)."),
    Material("diatomaceous earth, powder", ("diatomite powder", "diatomaceous earth"),
             "insulation", "loose diatomaceous earth (diatomite) powder (154-166 kg/m^3)", SRD),
    Material("urea-formaldehyde foam", ("UF foam", "UFFI"), "insulation",
             "urea-formaldehyde foam (9-16 kg/m^3)", SRD),
    Material("sponge rubber", ("sponge rubber board",), "insulation",
             "hard sponge rubber board (70-81 kg/m^3)", SRD),
    Material("insulating fiberboard", ("insulation board", "fiberboard", "softboard",
                                       "wood fiberboard", "cane fiberboard"), "insulation",
             "low-density insulating fiberboard of felted wood or sugar-cane fiber "
             "(203-298 kg/m^3)", SRD),
    # Building materials, from NIST SRD 81
    Material("plywood", (), "building", "plywood (529-558 kg/m^3)", SRD),
    Material("gypsum board", ("drywall", "plasterboard", "gypsum wallboard"), "building",
             "paper-faced gypsum board, two layers (815 kg/m^3)", SRD,
             note="One specimen, measured twice at 19-20 degC; the two measurements differ "
                  "by 9%."),
    Material("gypsum plaster, perlite aggregate", ("perlite plaster",), "building",
             "gypsum plaster with perlite aggregate, mixes from 2:1 to 3:1 by volume "
             "(682-830 kg/m^3)", SRD),
    Material("gypsum plaster, sand aggregate", ("sand plaster",), "building",
             "gypsum plaster with sand aggregate, 2:1 and 3:1 by volume (1668-1720 kg/m^3)",
             SRD),
    Material("concrete, sand and gravel aggregate", ("normal-weight concrete", "gravel concrete",
                                                     "stone concrete"), "building",
             "normal-weight concrete with sand and gravel aggregate (2243-2331 kg/m^3)", SRD),
    Material("concrete, expanded shale aggregate", ("expanded shale concrete",), "building",
             "structural lightweight concrete with expanded shale aggregate (1572-1588 kg/m^3)",
             SRD),
    Material("concrete, perlite aggregate", ("perlite concrete",), "building",
             "insulating concrete with perlite aggregate (448-636 kg/m^3)", SRD),
    Material("concrete, vermiculite aggregate", ("vermiculite concrete",), "building",
             "insulating concrete with vermiculite aggregate (401-506 kg/m^3)", SRD),
    Material("concrete block", ("concrete masonry unit", "CMU", "cinder block"), "building",
             "the material of concrete masonry units, CMU and cinder block (1452-1522 kg/m^3), "
             "not a hollow block", SRD,
             note="The specimens were slabs cut from blocks, 0.8 to 1 in. thick."),
    Material("clay tile brick", (), "building", "lightweight clay tile brick (644-785 kg/m^3)",
             SRD),
    Material("Ottawa sand", ("silica sand", "dry sand", "sand"), "building",
             "dry Ottawa silica sand, the NBS standard sample, 20 to 30 mesh (1583-1616 kg/m^3)",
             SRD),
    Material("asphalt", ("bitumen",), "building", "pure asphalt (972-985 kg/m^3)", SRD),
    Material("white pine", (), "building",
             "white pine board, heat flow through its thickness (346 kg/m^3)", SRD),
    Material("mahogany", (), "building",
             "mahogany board, heat flow through its thickness (499 kg/m^3)", SRD),
    # Plastics and rubber, from NIST SRD 81
    Material("acrylic", ("PMMA", "poly(methyl methacrylate)", "polymethyl methacrylate",
                         "acrylic plastic", "Plexiglas"), "polymer",
             "acrylic, poly(methyl methacrylate) (1175-1191 kg/m^3)", SRD),
    Material("polyethylene", ("PE",), "polymer",
             "solid polyethylene (927-937 kg/m^3, between the low- and high-density grades)",
             SRD, note="One specimen."),
    Material("epoxy", ("epoxy resin",), "polymer",
             "unfilled bisphenol-A epoxy resin cured with diethanolamine (1195 kg/m^3)", SRD),
    Material("silicone rubber", ("silicone elastomer",), "polymer",
             "solid silicone rubber, commercial grades (1092-1234 kg/m^3)", SRD),
    Material("natural rubber", ("gum rubber", "pure gum rubber"), "polymer",
             "pure gum natural rubber (948-1005 kg/m^3)", SRD),
]

# Names that cover several materials: an error lists the choices
AMBIGUOUS = {
    "quartz": ["quartz, parallel to c-axis", "quartz, perpendicular to c-axis", "fused quartz"],
    "diamond": ["diamond, type I", "diamond, type IIa", "diamond, type IIb"],
    "C": ["diamond, type I", "diamond, type IIa", "diamond, type IIb"],
    "SiO2": ["quartz, parallel to c-axis", "quartz, perpendicular to c-axis", "fused quartz",
             "silica, polycrystalline"],
    "silica": ["quartz, parallel to c-axis", "quartz, perpendicular to c-axis", "fused quartz",
               "silica, polycrystalline"],
}
for _name in ("stainless steel", "stainless"):
    AMBIGUOUS[_name] = ["stainless steel 304", "stainless steel 310", "stainless steel 316",
                        "stainless steel 316, cryogenic", "stainless steel 347"]
for _name in ("g-10", "g10", "g-10cr", "g-10 cr", "g10cr", "g10 cr"):
    AMBIGUOUS[_name] = ["G-10CR, normal direction", "G-10CR, warp direction"]
for _name in ("nickel steel",):
    AMBIGUOUS[_name] = ["2.25% nickel steel", "3.25% nickel steel", "5% nickel steel",
                        "9% nickel steel"]
for _name in ("polystyrene", "polystyrene foam"):
    AMBIGUOUS[_name] = ["expanded polystyrene", "extruded polystyrene"]
for _name in ("glass fiber", "fiberglass", "glass wool"):
    AMBIGUOUS[_name] = ["glass fiber batt", "glass fiber board"]
for _name in ("mineral wool", "rock wool"):
    AMBIGUOUS[_name] = ["mineral wool batt", "mineral wool, loose fill"]
AMBIGUOUS["concrete"] = ["concrete, sand and gravel aggregate", "concrete, expanded shale aggregate",
                         "concrete, perlite aggregate", "concrete, vermiculite aggregate",
                         "concrete block"]
for _name in ("plaster", "gypsum plaster"):
    AMBIGUOUS[_name] = ["gypsum plaster, perlite aggregate", "gypsum plaster, sand aggregate"]
AMBIGUOUS["gypsum"] = ["gypsum board", "gypsum plaster, perlite aggregate",
                       "gypsum plaster, sand aggregate"]
AMBIGUOUS["rubber"] = ["natural rubber", "silicone rubber", "sponge rubber"]
AMBIGUOUS["wood"] = ["white pine", "mahogany", "plywood"]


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


def read_emissivity():
    """touloukian1966_emissivity.csv as {column: [(T, cell as printed, uncertainty), ...]},
    the uncertainty carried down from the last row that prints one"""
    with open(SOURCE_DIR / EMISSIVITY_FILE, encoding="utf-8") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        columns = {}
        for row in rows:
            rows_of = columns.setdefault(row["column"], [])
            printed = row["uncertainty"].strip()
            if not printed and not rows_of:
                raise ValueError(f"{row['column']}: the first row gives no uncertainty")
            uncertainty = Decimal(printed) if printed else rows_of[-1][2]
            rows_of.append((Decimal(row["T"]), row["emissivity"].strip(), uncertainty))
    return columns


def emissivity(material):
    """The total hemispherical emissivity of an ideal surface against T in K,
    with the report's uncertainty on each row. Values on the dashed part of
    a curve are flagged 'less_certain'."""
    spec = material.emissivity
    rows = read_emissivity()[spec.column]
    T, values, uncertainty, less_certain = [], [], [], []
    for t, cell, u in rows:
        value, flags = parse_cell(cell)
        if flags - {"extrapolated"}:
            raise ValueError(f"{material.name}: unexpected notation {cell!r} at {t} K")
        if "extrapolated" in flags:  # parentheses: the dashed curve
            less_certain.append(float(t))
        T.append(float(t))
        values.append(float(value))
        uncertainty.append(float(u))
    if any(b <= a for a, b in zip(T, T[1:])):
        raise ValueError(f"{material.name}: emissivity temperatures are not increasing")
    if not all(0 < v < 1 for v in values):
        raise ValueError(f"{material.name}: an emissivity outside 0 to 1")
    note = IDEAL if material.category in ("metal", "alloy") else ""
    note = "; ".join(n for n in (note, spec.note) if n)
    record = {"form": "table", "source": TPRC, "where": "Chapter III (DeWitt, Chua and Parrott), " + EMISSIVITY_TABLES[spec.column],
              "T": T, "values": values, "uncertainty": uncertainty, "note": note}
    if less_certain:
        record["less_certain"] = less_certain
    return record


def read_nist_fits():
    """nist_cryogenic_fits.csv as {(page, fit number): row}"""
    with open(SOURCE_DIR / NIST_FITS, encoding="utf-8") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {(row["page"], int(row["fit"])): row for row in rows}


def nist_range(text):
    """'4-300' -> (4.0, 300.0)"""
    low, high = text.split("-")
    return float(low), float(high)


NIST_UNITS = {"k": "W/(m", "c_p": "J/(kg"}  # how the pages' units of each start
JOIN_TOLERANCE = 0.01  # a larger step where two fits meet is stated in .source


def log10poly(segment, T):
    """One fit [T_low, T_high, a, ..., i] at T in K"""
    x = math.log10(T)
    return 10 ** sum(c * x**n for n, c in enumerate(segment[2:]))


def nist_record(material, prop, spec):
    """One property from a NIST page's fits, joined end to end"""
    fits = read_nist_fits()
    rows = [fits[(NIST_PAGES[spec.page], n)] for n in spec.fits]
    segments, data, errors = [], [], []
    for row in rows:
        if NIST_UNITS[prop] not in row["units"].replace("units:", ""):
            raise ValueError(f"{material.name}: fit {row['fit']} of {spec.page} is in "
                             f"{row['units']}, not the units of {prop}")
        low, high = nist_range(row["equation range"])
        if segments and abs(segments[-1][1] - low) > 1e-9:
            raise ValueError(f"{material.name}: {spec.page}'s fits for {prop} leave a gap "
                             f"from {segments[-1][1]:g} to {low:g} K")
        segments.append([low, high, *(float(row[c]) for c in "abcdefghi")])
        data.append(nist_range(row["data range"]))
        errors.append(row["error"].lstrip("< "))
    columns = list(dict.fromkeys(f"{r['column']!r}" for r in rows))
    where = f"{spec.page} page, " + (" and ".join(columns) if len(columns) == len(rows)
                                     else f"its {len(rows)} {columns[0]} fits")
    data_low, data_high = min(d[0] for d in data), max(d[1] for d in data)
    note = (f"fitted to data from {data_low:g} K to {data_high:g} K, "
            f"within {'/'.join(dict.fromkeys(errors))}%")
    for below, above in zip(segments, segments[1:]):
        T = below[1]
        step = log10poly(above, T) / log10poly(below, T) - 1
        if abs(step) > JOIN_TOLERANCE:
            log.info("check %s: NIST's fits for %s differ by %+.1f%% at %g K",
                     material.name, prop, 100 * step, T)
            note += f"; the fits differ by {abs(step):.0%} where they meet at {T:g} K"
    return {
        "form": "log10poly", "source": CRYO, "where": where,
        "T_min": segments[0][0], "T_max": segments[-1][1], "segments": segments, "note": note,
    }


def conductivity(material):
    """Solid-state k in W/(m K)"""
    if isinstance(material.k, Poly):
        return poly_record(material.k)
    if isinstance(material.k, Nist):
        return nist_record(material, "k", material.k)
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
    if isinstance(material.cp, Nist):
        return nist_record(material, "c_p", material.cp)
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
        srd_density = None
        if isinstance(m.k, Srd81):
            record["conductivity"], srd_density = srd81_records(m)
        elif m.k:
            record["conductivity"] = conductivity(m)
        if m.cp:
            record["specific_heat"] = specific_heat(m, nasa)
        if m.density:
            value, source, where = m.density
            record["density"] = {"value": float(value), "source": source, "where": where}
        elif srd_density:
            record["density"] = srd_density
        if m.emissivity:
            record["emissivity"] = emissivity(m)
        if m.note:
            record["note"] = m.note
        materials.append(record)
    data = {
        "about": "Properties of solids for kilojoule.solid. Built by "
                 "tools/build_solid_tables.py; do not edit by hand. Conductivity in W/(m K) "
                 "and specific heat in J/(kg K), against T in K, in one of three forms: "
                 "'table', values at the temperatures T, with straight lines between them; "
                 "'polynomial', c0 + c1 T + c2 T^2 + ... from T_min to T_max; 'log10poly', "
                 "log10 y = a + b x + ... + i x^8 with x = log10(T/K), each segment "
                 "[T_low, T_high, a, ..., i], the first that covers T used; and, for "
                 "specific heat, 'nasa9', NASA 9-coefficient fits, c_p/R = "
                 "a1/T^2 + a2/T + a3 + a4 T + a5 T^2 + a6 T^3 + a7 T^4 with R = "
                 f"{R} J/(mol K) and M in g/mol, each row [T_low, T_high, a1, ..., a7]. "
                 "Density in kg/m^3 near 25 degC. Emissivity: the total hemispherical "
                 "emissivity of an ideal surface, a 'table' with the source's uncertainty "
                 "(+/-, in emissivity units) at each row. A property from measurements "
                 "lists them in 'records' and their scatter in 'uncertainty'. Each source "
                 "is a key in kilojoule/_bibliography.py.",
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
