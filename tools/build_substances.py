# /// script
# requires-python = ">=3.14"
# dependencies = ["coolprop>=6.6", "pyromat>=2.2"]
# ///
"""
    build_substances
    ~~~~~~~~~~~~~~~~
    Build kiloJoule's substance registry, ``kilojoule/substance_data/
    substances.json``, and the NASA fits its native ideal-gas backend
    evaluates, ``kilojoule/substance_data/nasa9.csv``.

    Usage::

        uv run tools/build_substances.py [--thermo thermo.inp] [--out DIR] [-v]

    Without ``--thermo``, NASA's ``thermo.inp`` is downloaded from the
    NASA CEA repository at the commit ``build_combustion_tables.py`` uses.

    The registry has one entry per substance. It joins these sources, in
    this order:

    1. Every fluid CoolProp models (MIT License), with its CAS number,
       InChI and InChIKey. A pure fluid is identified by its InChIKey.
    2. The substances of ``build_combustion_tables.SUBSTANCES``, with
       their NASA species and CoolProp fluids, and ``EXTRA`` below: names
       for NASA species that CoolProp lacks.
    3. NASA's transport map (``build_gas_transport.COOLPROP``) and
       ``NASA_FOR_COOLPROP``, which match NASA species to CoolProp fluids
       by hand; then any NASA gas and CoolProp fluid that are the only
       ones with their composition, listed with ``-v``.
    4. Every other species of the NASA Glenn database (NASA/TP-2002-
       211556, Apache License 2.0), named as NASA names it. A condensed
       phase joins the gas it is a phase of. NASA's inert copies
       (``InertO2``, ...) and its Air entry are left out: air is a mixture
       of NASA's N2, O2, Ar and CO2 here, in NASA's own proportions.

    CAS numbers, InChI and InChIKey of named substances CoolProp lacks
    come from ``tools/substance_sources/pubchem_identifiers.csv``, written
    by ``tools/fetch_pubchem_identifiers.py``. Constants: molar masses
    from NASA or CoolProp; enthalpies of formation and absolute entropies
    from the combustion build (NASA, NIST WebBook, CoolProp) for its
    substances and from NASA's fits for the rest, with Gibbs functions of
    formation from NASA's reference elements; heating values from the
    same data; critical points from CoolProp.

    PYroMat (GPL) is not a source of any value: only its species keys are
    stored, for comparing kiloJoule's native backend with it.

    Each NASA gas is matched to PYroMat's species with its composition, and
    where PYroMat has isomers, to the one whose enthalpy is within 4 kJ/mol
    at 25 degC (or 300 K, where PYroMat's fit starts there).

    Names: every alias that is a formula is dropped, since formulas are
    looked up as formulas, case-sensitively. A formula several pure
    substances share needs a default, ``DEFAULTS`` below; for groups not
    listed there, made up only of NASA's radicals and small molecules, the
    default is the isomer with the lowest enthalpy of formation, the most
    stable. The build stops if two substances share a name, or a group
    has no default. ``docs/substances.md`` lists the defaults; the build
    rewrites that list.
"""

import argparse
import csv
import json
import logging
import math
import re
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import CoolProp.CoolProp as CP

import build_combustion_tables as bct
import build_gas_transport as bgt

log = logging.getLogger("build_substances")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kilojoule" / "substance_data"
DOCS = ROOT / "docs" / "substances.md"
PUBCHEM = Path(__file__).resolve().parent / "substance_sources" / "pubchem_identifiers.csv"
COMBUSTION = ROOT / "kilojoule" / "tables" / "combustion_data"

R = bct.R
T0 = bct.T0
ELEMENTS = frozenset("""
    H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
    Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La
    Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po
    At Rn Fr Ra Ac Th Pa U Np Pu D""".split())

# Names kept as written; other names start lowercase ("carbon monoxide").
PROPER = {"Jet-A", "JP-4", "JP-5", "JP-7", "JP-10", "RP-1", "Diesel No. 1", "Diesel No. 2"}

# CoolProp fluids whose names don't read as a substance's name.
COOLPROP_NAMES = {
    "n-Propane": "propane", "IsoButane": "isobutane", "IsoButene": "isobutene",
    "CycloHexane": "cyclohexane", "CycloPropane": "cyclopropane", "EthylBenzene": "ethylbenzene",
    "R152A": "R152a", "R227EA": "R227ea", "R236EA": "R236ea", "R236FA": "R236fa",
    "R365MFC": "R365mfc", "OrthoHydrogen": "orthohydrogen", "ParaHydrogen": "parahydrogen",
    "OrthoDeuterium": "orthodeuterium", "ParaDeuterium": "paradeuterium",
    "R1224YDZ": "R1224yd(Z)", "HFE143m": "HFE-143m",
    "Novec649": "Novec 649", "SES36": "SES36", "MM": "MM", "MDM": "MDM", "MD2M": "MD2M",
    "MD3M": "MD3M", "MD4M": "MD4M", "D4": "D4", "D5": "D5", "D6": "D6",
    "n-Perfluorobutane": "perfluorobutane", "n-Perfluoropentane": "perfluoropentane",
    "n-Perfluorohexane": "perfluorohexane", "RC318": "RC318",
}

# Synonyms, by registry name, beyond the sources' own.
SYNONYMS = {
    "water": ["R718"],
    "propylene": ["propene"],
    "ethylene": ["ethene"],
    "acetylene": ["ethyne"],
    "propane": ["n-propane"],
    "n-butane": ["butane"],
    "isobutane": ["2-methylpropane"],
    "isobutene": ["2-methylpropene", "isobutylene"],
    "isopentane": ["2-methylbutane"],
    "neopentane": ["2,2-dimethylpropane"],
    "isohexane": ["2-methylpentane"],
    "isooctane": ["2,2,4-trimethylpentane"],
    "n-pentane": ["pentane"],
    "n-hexane": ["hexane"],
    "n-heptane": ["heptane"],
    "n-octane": ["octane"],
    "n-nonane": ["nonane"],
    "n-decane": ["decane"],
    "n-undecane": ["undecane"],
    "n-dodecane": ["dodecane"],
    "1,3-butadiene": ["butadiene"],
    "propyne": ["methylacetylene"],
    "allene": ["propadiene"],
    "methanol": ["methyl alcohol"],
    "ethanol": ["ethyl alcohol"],
    "1-propanol": ["n-propanol", "propyl alcohol"],
    "2-propanol": ["isopropanol", "isopropyl alcohol"],
    "1-butanol": ["n-butanol", "butanol"],
    "acetone": ["propanone"],
    "propanal": ["propionaldehyde"],
    "ethylene oxide": ["oxirane"],
    "propylene oxide": ["methyloxirane"],
    "propylene glycol": ["1,2-propanediol"],
    "hydrogen peroxide": [],
    "nitric oxide": ["nitrogen monoxide"],
    "nitrous oxide": ["dinitrogen monoxide"],
    "hydroxyl": ["hydroxyl radical"],
    "atomic oxygen": ["oxygen atom"],
    "atomic hydrogen": ["hydrogen atom"],
    "atomic nitrogen": ["nitrogen atom"],
    "monomethylhydrazine": ["MMH"],
    "unsymmetrical dimethylhydrazine": ["UDMH"],
    "JP-10": ["exo-tetrahydrodicyclopentadiene"],
    "carbon": ["graphite"],
}

# Names for NASA species CoolProp and the combustion tables lack.
@dataclass(frozen=True)
class Extra:
    name: str
    nasa: str
    synonyms: tuple = ()


# PubChem queries (a name, or "CID n") for substances whose name finds
# the wrong compound there, or none (fetch_pubchem_identifiers.py).
PUBCHEM_QUERIES = {
    "vinylidene": "ethenylidene",
    "hydroperoxyl": "hydroperoxy radical",
    "nitrogen trioxide": "nitrate radical",
    "atomic hydrogen": "CID 5362549",
    "hydrogen isocyanide": "CID 6432654",
    "methyl radical": "CID 3034819",
}


EXTRA = [
    Extra("vinylidene", "C2H2,vinylidene"),
    Extra("acetaldehyde", "CH3CHO,ethanal", ("ethanal",)),
    Extra("cyclopropene", "C3H4,cyclo-"),
    Extra("cyclobutene", "C4H6,cyclo-"),
    Extra("hydrogen cyanide", "HCN"),
    Extra("hydrogen isocyanide", "HNC"),
    Extra("formaldehyde", "HCHO,formaldehy", ("methanal",)),
    Extra("ozone", "O3"),
    Extra("hydroperoxyl", "HO2", ("hydroperoxyl radical",)),
    Extra("nitrogen trioxide", "NO3"),
    Extra("dinitrogen tetroxide", "N2O4", ("nitrogen tetroxide",)),
    Extra("nitric acid", "HNO3"),
    Extra("cyanogen", "C2N2"),
    Extra("acetonitrile", "CH3CN"),
    Extra("methyl radical", "CH3", ("methyl",)),
    Extra("sulfur trioxide", "SO3"),
    Extra("hydrogen fluoride", "HF"),
    Extra("hydrogen bromide", "HBr"),
    Extra("bromine", "Br2"),
    Extra("iodine", "I2"),
    Extra("hydrogen iodide", "HI"),
    Extra("carbon disulfide", "CS2"),
    Extra("nitrogen trifluoride", "NF3"),
    Extra("diborane", "B2H6"),
    Extra("silane", "SiH4"),
    Extra("phenol", "C6H5OH,phenol"),
    Extra("mercury", "Hg"),
]

# NASA's species for CoolProp fluids, where the composition alone doesn't
# say which (more NASA species or CoolProp fluids share it), and the
# matches the transport map lacks. None: NASA has no such species.
NASA_FOR_COOLPROP = {
    "Ethanol": "C2H5OH",
    "DimethylEther": "CH3OCH3",
    "EthyleneOxide": "C2H4O,ethylen-o",
    "Acetone": "C3H6O,acetone",
    "Propylene": "C3H6,propylene",
    "CycloPropane": "C3H6,cyclo-",
    "Propyne": "C3H4,propyne",
    "1-Butene": "C4H8,1-butene",
    "cis-2-Butene": "C4H8,cis2-buten",
    "trans-2-Butene": "C4H8,tr2-butene",
    "IsoButene": "C4H8,isobutene",
    "n-Butane": "C4H10,n-butane",
    "IsoButane": "C4H10,isobutane",
    "n-Pentane": "C5H12,n-pentane",
    "Isopentane": "C5H12,i-pentane",
    "Neopentane": "CH3C(CH3)2CH3",
    "n-Heptane": "C7H16,n-heptane",
    "n-Octane": "C8H18,n-octane",
    "Cyclopentane": "C5H10,cyclo-",
    "CycloHexane": "C6H12,cyclo-",
    "Isohexane": None,
    "n-Hexane": "C6H14,n-hexane",
    "EthylBenzene": "C8H10,ethylbenz",
    "o-Xylene": None,
    "m-Xylene": None,
    "p-Xylene": None,
    # NASA's C2H2Cl2 and C2H2F2 are "1,1 cis & trans in equil.", a mixture
    # of isomers, not one of CoolProp's.
    "R1130(E)": None,
    "R1132(E)": None,
    "R1132a": None,
}

# NASA species for registry substances whose combustion-table entry
# names another source.
NASA_FOR_NAME = {
    "1-butanol": {"g": "n-Butanol"},
    "propanal": {"g": "C3H6O,propanal"},
    "propylene oxide": {"g": "C3H6O,propylox"},
}

# NASA condensed species named differently from their gas, by gas.
CONDENSED_OF = {"B3O3H3(cr)": "H3B3O3"}

# NASA species that are no single molecule: per repeating unit, like the
# fuel blends, so a formula never resolves to them.
POLYMERS = {"(CH2)x(cr)": "polyethylene"}

# The default substance of each formula several pure substances share,
# by registry name: the substance an engineering text means, and where
# the combustion tables list the formula, the one they resolve it to.
DEFAULTS = {
    "C2H2": "acetylene",
    "C2H4O": "ethylene oxide",
    "C2H6O": "ethanol",
    "C3H4": "propyne",
    "C3H6": "propylene",
    "C3H6O": "acetone",
    "C3H8O": "1-propanol",
    "C4H6": "1,3-butadiene",
    "C4H8": "1-butene",
    "C4H10": "n-butane",
    "C5H10": "1-pentene",
    "C5H12": "n-pentane",
    "C6H12": "1-hexene",
    "C6H14": "n-hexane",
    "C7H16": "n-heptane",
    "C8H10": "ethylbenzene",
    "C8H18": "n-octane",
    "CHN": "hydrogen cyanide",
    "C2H2F2": "R1132a",
    "C3H2F4": "R1234yf",
    "C3H3F5": "R245fa",
    "C3H2F6": "R236fa",
    "C4H2F6": "R1336mzz(Z)",
    "C2H2Cl2": "R1130(E)",
    "C4H10O": "1-butanol",
}

# Short names shown as a subscript in substance units (kg_w).
ABBREVIATIONS = {"water": "w", "air": "a", "humid air": "ha"}

AIR = bct.AIR  # NASA's dry air (Gordon 1982), mole fractions


def normalize(name):
    """A name as looked up: case, spaces, underscores and hyphens aside"""
    return re.sub(r"[\s_\-]+", "", name).casefold()


def parse_formula(text):
    """(composition, charge) of a formula such as 'C2H5OH', 'O2-' or 'Ar+',
    or None if the text isn't one"""
    if text == "e-":
        return {}, -1
    match = re.fullmatch(r"(.+?)([+-]+|[+-]\d)?", text)
    composition = bct_formula(match.group(1))
    if composition is None or not set(composition) <= ELEMENTS:
        return None
    sign = match.group(2) or ""
    charge = (sign.count("+") - sign.count("-")) if not sign[1:].isdigit() else (
        int(sign[1:]) * (1 if sign[0] == "+" else -1))
    return composition, charge


_FORMULA_PART = re.compile(r"([A-Z][a-z]?|\(|\))(\d+(?:\.\d+)?)?")


def bct_formula(formula):
    """Atoms per formula unit, parentheses multiplied out, or None"""
    stack, position = [{}], 0
    for match in _FORMULA_PART.finditer(formula):
        if match.start() != position:
            return None
        position = match.end()
        token, count = match.group(1), float(match.group(2) or 1)
        if token == "(":
            if match.group(2):
                return None
            stack.append({})
        elif token == ")":
            if len(stack) == 1:
                return None
            for element, n in stack.pop().items():
                stack[-1][element] = stack[-1].get(element, 0) + n * count
        else:
            stack[-1][token] = stack[-1].get(token, 0) + count
    if position != len(formula) or len(stack) != 1 or not stack[0]:
        return None
    return {element: round(n, 6) for element, n in stack[0].items()}


def _count(n):
    return "" if n == 1 else (f"{n:g}" if n != int(n) else str(int(n)))


def hill(composition, charge=0):
    """The Hill formula: C, then H, then the other elements alphabetically;
    with no carbon, every element alphabetically"""
    if not composition and charge == -1:
        return "e-"
    order = sorted(composition)
    if "C" in composition:
        order = ["C"] + (["H"] if "H" in composition else []) + [
            e for e in order if e not in ("C", "H")]
    text = "".join(f"{e}{_count(composition[e])}" for e in order)
    if charge:
        text += ("+" if charge > 0 else "-") * abs(charge) if abs(charge) == 1 else (
            f"{'+' if charge > 0 else '-'}{abs(charge)}")
    return text


def composition_key(composition, charge=0):
    return (tuple(sorted((e, round(n, 6)) for e, n in composition.items())), charge)


@dataclass
class Sub:
    """One substance as the build assembles it"""

    name: str
    kind: str = "pure"  # pure, mixture or blend
    formula: str | None = None
    composition: dict | None = None
    charge: int = 0
    synonyms: list = field(default_factory=list)
    cas: str | None = None
    inchi: str | None = None
    inchikey: str | None = None
    identifier_source: str | None = None
    coolprop: str | None = None
    pyromat: str | None = None
    ideal_gas: str | None = None  # "pyromat" where its range starts lower than NASA's fits
    nasa: dict = field(default_factory=dict)  # phase label -> NASA species
    combustion: object = None  # build_combustion_tables.Substance
    curated: bool = False
    M: float | None = None
    formation: dict = field(default_factory=dict)  # phase -> (ho_f, go_f, so)
    HHV: float | None = None
    LHV: float | None = None
    fuel_phase: str | None = None
    T_critical: float | None = None
    p_critical: float | None = None
    components: dict | None = None
    abbreviation: str | None = None

    @property
    def id(self):
        return self.inchikey or self.name


# ---- NASA


def read_comments(path):
    """NASA's comment on each species record: name -> text"""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith("thermo")) + 2
    comments = {}
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.startswith(("!", "END")):
            i += 1
            continue
        comments.setdefault(line[:18].strip(), line[18:].strip())
        intervals = int(lines[i + 1][:2])
        i += 2 + (1 if intervals == 0 else 0) + 3 * intervals
    return comments


def nasa_phase(name, condensed):
    """(base, phase label, suffix) of a NASA species: 'g' for a gas, 'l'
    for a liquid, else NASA's own label of the condensed phase"""
    if not condensed:
        return (name[:-3] if name.endswith("(g)") else name), "g", None
    match = re.fullmatch(r"(.*?)\(([^()]*)\)(?:,(.*))?", name)
    if match is None:
        return name, "c", None  # an assigned enthalpy, no phase in the name (JP-4)
    base, label, suffix = match.groups()
    return base, {"L": "l"}.get(label, label), suffix


def kept(name):
    """NASA species the registry keeps: not the inert copies, not its Air
    (a mixture here), not ADN, whose record gives a molar mass of 630 for
    H4N4O4 (124.06)"""
    return not name.startswith("Inert") and name not in ("Air", "ADN")


# ---- CoolProp


def coolprop_fluids():
    return sorted(CP.get_global_param_string("FluidsList").split(","), key=str.lower)


def coolprop_composition(fluid):
    """(composition, charge) from CoolProp's InChI, or for isotopic fluids
    its formula, or None"""
    inchi = CP.get_fluid_param_string(fluid, "INCHI")
    if not inchi.startswith("InChI="):
        return None
    if "/i" in inchi:  # isotopes: D2, D2O
        return parse_formula(re.sub(r"[_{}]", "", CP.get_fluid_param_string(fluid, "formula")))
    layer = inchi.split("/")[1]
    composition = {}
    for part in layer.split("."):  # no salts among CoolProp's fluids
        composition.update(bct_formula(part))
    return composition, 0


def split_aliases(text):
    """CoolProp's comma-separated aliases, keeping the commas of names
    such as 1,2-dichloroethane"""
    out = []
    for part in text.split(","):
        if out and out[-1][-1:].isdigit() and part[:1].isdigit():
            out[-1] += "," + part
        elif part:
            out.append(part)
    return out


def display_name(name):
    """A name as the registry writes it: capitalized words lowercase
    ("1-Butene" is "1-butene"), proper names and refrigerant codes as given"""
    if name in PROPER or re.match(r"R\d", name):
        return name
    return re.sub(r"\b[A-Z](?=[a-z])", lambda m: m.group().lower(), name)


def camel_name(fluid):
    if fluid in COOLPROP_NAMES:
        return COOLPROP_NAMES[fluid]
    if re.match(r"R\d", fluid):
        return fluid
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", fluid)
    return display_name(words[0] + words[1:].lower())


# ---- assembly


def assemble(thermo):
    """Every substance, joined from the sources (no constants yet)"""
    nasa = {n: sp for n, sp in bct.read_thermo(thermo).items() if kept(n)}
    subs = []
    by_cp, by_nasa, by_norm = {}, {}, {}

    def add(sub):
        subs.append(sub)
        by_norm.setdefault(normalize(sub.name), sub)
        if sub.coolprop:
            by_cp[sub.coolprop] = sub
        return sub

    def attach(sub, phase, key):
        if key not in nasa:
            return
        if key in by_nasa and by_nasa[key] is not sub:
            raise ValueError(f"NASA's {key} is both {by_nasa[key].name} and {sub.name}")
        if sub.nasa.get(phase, key) != key:
            raise ValueError(f"{sub.name}: phase {phase} is both {sub.nasa[phase]} and {key}")
        sub.nasa[phase] = key
        by_nasa[key] = sub

    # 1. CoolProp
    for fluid in coolprop_fluids():
        g = lambda k: CP.get_fluid_param_string(fluid, k)
        parsed = coolprop_composition(fluid)
        pure = g("pure") == "true" and parsed is not None
        sub = Sub(camel_name(fluid), "pure" if pure else "mixture", coolprop=fluid)
        if pure:
            sub.composition, sub.charge = parsed
            sub.formula = hill(*parsed)
            sub.cas, sub.inchi, sub.inchikey = g("CAS"), g("INCHI"), g("INCHIKEY")
            sub.identifier_source = "CoolProp"
        elif re.fullmatch(r"\d+-\d\d-\d", g("CAS")[:-1] if g("CAS")[-1:] in "op" else ""):
            sub.kind = "pure"  # ortho- and para-hydrogen and -deuterium: spin isomers
        refprop = g("REFPROP_name")  # REFPROP's truncated names: PROPYLEN
        sub.synonyms = [fluid] + [a for a in split_aliases(g("aliases"))
                                  if a != refprop or re.match(r"R\d", a)]
        add(sub)

    # 2. the combustion tables' substances, then EXTRA
    for cs in bct.SUBSTANCES:
        name = display_name(cs.name)
        sub = (by_cp.get(cs.fluid) or by_nasa.get(cs.gas) or by_norm.get(normalize(name))
               or by_cp.get(re.sub(r"\s", "", cs.name.title())))
        if sub is None:
            parsed = parse_formula(cs.formula)
            kind = "blend" if cs.gas == "blend" or cs.condensed in (
                "blend", "JP-4", "JP-5", "JP-7", "RP-1") or cs.name == "Jet-A" else "pure"
            sub = add(Sub(name, kind, cs.formula, parsed[0], parsed[1]))
        elif sub.name != name:
            sub.synonyms.insert(0, sub.name)
            by_norm.setdefault(normalize(name), sub)
            sub.name = name
        sub.formula = cs.formula if sub.kind != "mixture" else None
        sub.combustion, sub.curated = cs, True
        attach(sub, "g", cs.gas)
        if cs.condensed in nasa:
            attach(sub, nasa_phase(cs.condensed, True)[1], cs.condensed)
    for extra in EXTRA:
        if extra.nasa not in nasa:
            raise ValueError(f"EXTRA {extra.name}: NASA has no {extra.nasa}")
        sub = by_nasa.get(extra.nasa) or by_norm.get(normalize(extra.name))
        if sub is None:
            sp = nasa[extra.nasa]
            comp = {e: n for e, n in sp.composition.items() if e != "E"}
            charge = -int(sp.composition.get("E", 0))
            sub = add(Sub(extra.name, formula=hill(comp, charge), composition=comp, charge=charge))
        sub.synonyms += list(extra.synonyms)
        sub.curated = True
        attach(sub, "g", extra.nasa)

    for name, keys in NASA_FOR_NAME.items():
        for phase, key in keys.items():
            attach(by_norm[normalize(name)], phase, key)

    # 3. NASA species for CoolProp fluids
    for key, fluid in {**bgt.COOLPROP}.items():
        if fluid in by_cp:
            attach(by_cp[fluid], "g", key)
    for fluid, key in NASA_FOR_COOLPROP.items():
        if key:
            attach(by_cp[fluid], "g", key)
    gases_by_comp = {}
    for key, sp in nasa.items():
        if not sp.condensed and sp.fits:
            comp = {e: n for e, n in sp.composition.items() if e != "E"}
            gases_by_comp.setdefault(
                composition_key(comp, -int(sp.composition.get("E", 0))), []).append(key)
    fluids_by_comp = {}
    for sub in subs:
        if sub.coolprop and sub.composition is not None:
            fluids_by_comp.setdefault(composition_key(sub.composition, sub.charge), []).append(sub)
    for comp, fluids in fluids_by_comp.items():
        gases = gases_by_comp.get(comp, [])
        for sub in fluids:
            if "g" in sub.nasa or sub.coolprop in NASA_FOR_COOLPROP or not gases:
                continue
            if len(fluids) == 1 and len(gases) == 1 and gases[0] not in by_nasa:
                log.info("matched by composition: CoolProp %s = NASA %s", sub.coolprop, gases[0])
                attach(sub, "g", gases[0])
            elif len(fluids) > 1 or len(gases) > 1:
                raise ValueError(
                    f"CoolProp {[f.coolprop for f in fluids]} and NASA {gases} share a "
                    "composition: say which match in NASA_FOR_COOLPROP")

    # 4. the rest of NASA: gases, then condensed phases
    def nasa_composition(sp):
        return ({e: n for e, n in sp.composition.items() if e != "E"},
                -int(sp.composition.get("E", 0)))

    for key, sp in nasa.items():
        base, phase, _ = nasa_phase(key, sp.condensed)
        if phase != "g" or key in by_nasa:
            continue
        comp, charge = nasa_composition(sp)
        # the gas of a substance listed only condensed so far: C of C(gr)
        sub = next((s for s in subs if "g" not in s.nasa and s.nasa and s.composition == comp
                    and charge == 0 and any(nasa_phase(k, True)[0] == base
                                            for k in s.nasa.values())), None)
        if sub is None:
            sub = add(Sub(base, formula=hill(comp, charge), composition=comp, charge=charge))
        attach(sub, "g", key)
    for key, sp in nasa.items():
        base, phase, suffix = nasa_phase(key, sp.condensed)
        if phase == "g" or key in by_nasa:
            continue
        comp, charge = nasa_composition(sp)
        candidates = [s for s in subs if s.composition is not None and "g" in s.nasa
                      and composition_key(s.composition, s.charge) == composition_key(comp)]
        sub = next((s for s in candidates if s.nasa["g"] == CONDENSED_OF.get(key)), None)
        for s in candidates if sub is None else ():
            gas = nasa_phase(s.nasa["g"], False)[0]
            if (gas == base and not suffix) or (
                    suffix and gas.startswith(base + ",") and gas.split(",", 1)[1].startswith(suffix)):
                sub = s
                break
        name = base + (f",{suffix}" if suffix else "")
        if sub is None:
            sub = by_norm.get(normalize(name))
        if sub is None and key in POLYMERS:
            sub = add(Sub(POLYMERS[key], "blend", formula=hill(comp), composition=comp))
        if sub is None:
            sub = add(Sub(name, formula=hill(comp), composition=comp))
        label = phase
        while label in sub.nasa:  # two records with the same label
            label += "'"
        attach(sub, label, key)

    # mixtures
    air = by_cp["Air"]
    air.name, air.components = "air", {"N2": AIR["N2"], "O2": AIR["O2"], "Ar": AIR["Ar"],
                                       "CO2": AIR["CO2"]}
    air.synonyms += ["dry air"]
    subs.append(Sub("humid air", "mixture", synonyms=["moist air"]))
    for sub in subs:
        sub.abbreviation = ABBREVIATIONS.get(sub.name)
        sub.synonyms += SYNONYMS.get(sub.name, [])
        # NASA's way of writing a formula ("SO3", "NH3") over Hill's ("O3S")
        gas = sub.nasa.get("g")
        if (gas and sub.formula == hill(sub.composition or {}, sub.charge)
                and parse_formula(gas) is not None
                and composition_key(*parse_formula(gas)) == composition_key(
                    sub.composition, sub.charge)):
            sub.formula = gas
    return subs, nasa


# ---- identifiers, PYroMat keys and constants


def inchi_composition(inchi):
    """composition_key of an InChI's formula and charge layers; a
    disconnected formula ("2BH3" for diborane) is added up"""
    layers = inchi.split("/")
    composition = {}
    for part in layers[1].split("."):
        count, formula = re.fullmatch(r"(\d*)(.*)", part).groups()
        for element, n in (bct_formula(formula) or {"?": 1}).items():
            composition[element] = composition.get(element, 0) + n * int(count or 1)
    charge = next((int(layer[1:]) for layer in layers if re.fullmatch(r"q[+-]\d+", layer)), 0)
    return composition_key(composition, charge)


def read_pubchem():
    if not PUBCHEM.is_file():
        log.warning("no %s: run tools/fetch_pubchem_identifiers.py", PUBCHEM)
        return {}
    with open(PUBCHEM, encoding="utf-8") as f:
        return {row["name"]: row for row in csv.DictReader(
            line for line in f if not line.startswith("#"))}


def add_identifiers(subs):
    pubchem = read_pubchem()
    for sub in subs:
        if sub.inchikey or not sub.curated or sub.kind != "pure":
            continue
        row = pubchem.get(sub.name)
        if row is None:
            log.warning("no identifiers for %s", sub.name)
            continue
        if row["inchi"] and inchi_composition(row["inchi"]) != composition_key(
                sub.composition, sub.charge):
            raise ValueError(f"PubChem's {sub.name} is {row['inchi']}, not {sub.formula}")
        sub.cas, sub.inchi, sub.inchikey = row["cas"] or None, row["inchi"], row["inchikey"]
        sub.identifier_source = f"PubChem CID {row['cid']}"


def add_pyromat_keys(subs, nasa):
    try:
        import pyromat as pm
    except ImportError:
        log.warning("PYroMat isn't installed: no PYroMat keys")
        return
    groups = {}
    for sub in subs:
        if "g" in sub.nasa and nasa[sub.nasa["g"]].fits and sub.composition is not None:
            groups.setdefault(composition_key(sub.composition, sub.charge), []).append(sub)
    unmatched = 0
    # sorted: PYroMat lists some species under two keys (ig.HF, ig.FH), and
    # its search order isn't fixed; the first key in order is kept
    for species in sorted(pm.search(collection="ig"), key=lambda sp: sp.data["id"]):
        data = species.data
        if data["class"] not in ("ig", "ig2"):
            continue
        atoms = dict(data["atoms"])
        charge = -int(atoms.pop("e", 0))
        candidates = groups.get(composition_key(atoms, charge), [])
        T = max(T0, float(data["Tlim"][0]))  # 300 K where PYroMat's fit starts there
        try:
            h = float(species.h(T=T)[0]) * float(species.mw())  # kJ/kmol
        except Exception as error:
            log.debug("PYroMat %s: %s", data["id"], error)
            continue

        def gap(s):
            sp = nasa[s.nasa["g"]]
            return abs(sp.h(T) - h) if sp.covers(T) else math.inf

        # one candidate is that molecule, whatever data revision either uses;
        # among isomers the nearest enthalpy, within 4 kJ/mol, says which
        best = min(candidates, key=gap, default=None)
        if best is not None and len(candidates) == 1 and gap(best) < math.inf:
            if gap(best) > 4000:
                log.debug("PYroMat %s is NASA's %s, %.0f kJ/kmol apart at %g K",
                          data["id"], best.nasa["g"], gap(best), T)
        elif best is None or gap(best) > 4000:
            unmatched += 1
            log.debug("PYroMat %s matches no NASA gas", data["id"])
            continue
        if best.pyromat is None:
            best.pyromat = data["id"]
            # idealgas uses PYroMat (D17, until a parity test drops it) where
            # its fits start lower than the native ones
            if float(data["Tlim"][0]) < native_T_min(nasa[best.nasa["g"]]) - 0.5:
                best.ideal_gas = "pyromat"
    log.info("PYroMat: %d species matched no NASA gas", unmatched)
    log.info("PYroMat for idealgas, where its range starts lower: %d substances",
             sum(s.ideal_gas == "pyromat" for s in subs))
    by_name = {s.name: s for s in subs}
    by_name["air"].pyromat = "ig.air"


def native_T_min(sp):
    """The lowest temperature kilojoule._backends._nasa evaluates a gas at: 10 K for a
    constant c_p = 5/2 R first fit, else its first fit's, or 298.15 K if lower"""
    from kilojoule._backends import _nasa

    if tuple(sp.fits[0][2]) == _nasa._MONATOMIC:
        return _nasa.T_MONATOMIC
    return min(sp.fits[0][0], _nasa.T_STANDARD)


def element_refs(nasa, comments):
    """Each element's reference species at 25 degC, as NASA marks them
    (Ref-Elm, with h_f = 0): element -> (species, atoms per formula unit)"""
    refs = {}
    for key, sp in nasa.items():
        comp = {e: n for e, n in sp.composition.items() if e != "E"}
        if (len(comp) == 1 and "E" not in sp.composition and "Ref-Elm" in comments.get(key, "")
                and sp.hf == 0 and sp.fits and sp.covers(T0)):
            (element, n), = comp.items()
            refs.setdefault(element, (key, n))
    return refs


def gibbs(hf, s, composition, nasa, refs):
    if s is None or not composition or not set(composition) <= set(refs):
        return None
    s_el = sum(n / refs[e][1] * nasa[refs[e][0]].s(T0) for e, n in composition.items())
    return hf - T0 * (s - s_el)


def add_constants(subs, nasa, thermo, comments):
    data = bct.Data(thermo)
    refs = element_refs(nasa, comments)
    log.info("reference elements: %d", len(refs))
    co2, h2o_g, h2o_l = (data.nasa_values(k)[0] for k in ("CO2", "H2O", "H2O(L)"))
    for sub in subs:
        # molar mass
        if "g" in sub.nasa:
            sub.M = nasa[sub.nasa["g"]].molar_mass
        elif sub.nasa:
            sub.M = nasa[next(iter(sub.nasa.values()))].molar_mass
        elif sub.coolprop:
            sub.M = CP.PropsSI("molar_mass", sub.coolprop) * 1e3
        elif sub.composition:
            sub.M = bct.molar_mass(sub.composition)
        if sub.components and sub.name == "air":
            sub.M = sum(x * nasa[k].molar_mass for k, x in sub.components.items())
        # critical point
        if sub.coolprop:
            try:
                sub.T_critical = CP.PropsSI("Tcrit", sub.coolprop)
                sub.p_critical = CP.PropsSI("pcrit", sub.coolprop) / 1e3
            except ValueError:
                pass
        # formation
        cs = sub.combustion
        if cs is not None:
            comp = bct.formula_composition(cs.formula)
            for phase in dict.fromkeys(cs.phases + (cs.fuel or "")):
                hf, s, _ = data.values(cs, phase)
                sub.formation[phase] = (hf, gibbs(hf, s, comp, nasa, refs), s)
            if cs.fuel:
                hf = sub.formation[cs.fuel][0]
                M = bct.molar_mass(comp)
                x, y = comp.get("C", 0), comp.get("H", 0)
                sub.HHV = (hf - x * co2 - y / 2 * h2o_l) / M
                sub.LHV = (hf - x * co2 - y / 2 * h2o_g) / M
                sub.fuel_phase = cs.fuel
        elif sub.composition is not None and sub.kind == "pure":
            for label, key in sub.nasa.items():
                sp = nasa[key]
                phase = "g" if label == "g" else ("l" if label == "l" else "s")
                if phase in sub.formation:
                    continue
                if sp.fits and sp.covers(T0):
                    hf, s = sp.h(T0), sp.s(T0)
                elif not sp.fits and abs(sp.T_assigned - T0) < 0.01:
                    hf, s = sp.hf, None
                else:
                    continue
                sub.formation[phase] = (hf, gibbs(hf, s, sub.composition, nasa, refs), s)
        if sub.composition and sub.kind == "pure" and sub.M and sub.composition.keys() - {"D"}:
            M = bct.molar_mass(sub.composition) if set(sub.composition) <= set(
                bct.ATOMIC_WEIGHT) else None
            if M and abs(M - sub.M) > 0.01 * max(1, M) and sub.charge == 0:
                log.warning("%s: M %.3f from the source, %.3f from %s", sub.name, sub.M, M,
                            sub.formula)


# ---- names and defaults


def formula_names(subs):
    """Every formula and NASA species name, normalized: a name that reads
    as one of them ('co', 'h2o', NASA's 'ALCL3') is looked up exactly, as a
    formula or source key, never case-insensitively"""
    names = {normalize(s.formula) for s in subs if s.formula}
    names |= {normalize(hill(s.composition, s.charge)) for s in subs if s.composition}
    return names


def clean_names(subs):
    """Each substance's synonyms, without formulas, duplicates or its name;
    raises if two substances share a name"""
    formulas = formula_names(subs)
    owner = {}
    for sub in subs:
        exact = sub.name in sub.nasa.values() or normalize(sub.name) in formulas
        seen = set() if exact else {normalize(sub.name)}
        names = []
        for name in sub.synonyms:
            n = normalize(name)
            if n in seen or name in sub.nasa.values() or parse_formula(name) is not None:
                continue
            if n in formulas:
                continue
            seen.add(n)
            names.append(name)
        sub.synonyms = names
        for n in seen:
            if n in owner and owner[n] is not sub:
                raise ValueError(f"{owner[n].name!r} and {sub.name!r} share the name {n!r}")
            owner[n] = sub


def defaults(subs, nasa):
    """The default substance of each formula several pure substances share:
    formula -> (default, [others], rule)"""
    groups = {}
    for sub in subs:
        if sub.kind == "pure" and sub.composition is not None:
            groups.setdefault(composition_key(sub.composition, sub.charge), []).append(sub)
    by_name = {s.name: s for s in subs}
    out = {}
    for key, members in sorted(groups.items(), key=lambda kv: hill(dict(kv[0][0]), kv[0][1])):
        if len(members) < 2:
            continue
        formula = hill(dict(key[0]), key[1])
        if formula in DEFAULTS:
            default = by_name[DEFAULTS[formula]]
            if default not in members:
                raise ValueError(f"DEFAULTS[{formula!r}] = {default.name}, not a {formula}")
            rule = "listed"
        elif all("g" in m.nasa and m.formation.get("g") for m in members) and not any(
                m.curated or m.coolprop for m in members):
            default = min(members, key=lambda m: m.formation["g"][0])
            rule = "most stable"
        else:
            raise ValueError(f"{formula} is {[m.name for m in members]}: add it to DEFAULTS")
        out[formula] = (default, [m for m in members if m is not default], rule)
    for formula in DEFAULTS:
        if formula not in out:
            raise ValueError(f"DEFAULTS[{formula!r}]: no other substance has that formula")
    return out


# ---- output


def _round(value, digits=6):
    return None if value is None else float(f"{value:.{digits}g}")


def entry(sub):
    e = {"id": sub.id, "name": sub.name, "kind": sub.kind}
    if sub.formula:
        e["formula"] = sub.formula
    if sub.composition is not None and sub.kind != "mixture":
        e["composition"] = sub.composition
    if sub.charge:
        e["charge"] = sub.charge
    if sub.synonyms:
        e["synonyms"] = sub.synonyms
    for key in ("cas", "inchi", "inchikey"):
        if getattr(sub, key):
            e[key] = getattr(sub, key)
    if sub.identifier_source:
        e["identifiers"] = sub.identifier_source
    sources = {}
    if sub.nasa:
        sources["nasa"] = sub.nasa
    if sub.coolprop:
        sources["coolprop"] = sub.coolprop
    if sub.pyromat:
        sources["pyromat"] = sub.pyromat
    if sources:
        e["sources"] = sources
    if sub.ideal_gas:
        e["ideal_gas"] = sub.ideal_gas
    if sub.M:
        e["M"] = _round(sub.M, 7)
    if sub.formation:
        e["formation"] = {phase: [None if v is None else round(v, 4 if i == 2 else 2) + 0.0
                                  for i, v in enumerate(values)]
                          for phase, values in sub.formation.items()}
    if sub.HHV is not None:
        e["fuel"] = {"phase": sub.fuel_phase, "HHV": _round(sub.HHV, 6), "LHV": _round(sub.LHV, 6)}
    if sub.T_critical:
        e["critical"] = [_round(sub.T_critical, 7), _round(sub.p_critical, 7)]
    if sub.components:
        e["components"] = sub.components
    if sub.abbreviation:
        e["abbreviation"] = sub.abbreviation
    return e


HEADER = {
    "name": "kiloJoule substance registry",
    "built_by": "tools/build_substances.py",
    "sources": [
        "NASA Glenn thermodynamic database (McBride, Zehe and Gordon, NASA/TP-2002-211556) as "
        "distributed with NASA CEA (github.com/nasa/cea, commit {commit}; copyright 2025 United "
        "States Government as represented by the Administrator of NASA, Apache License 2.0)",
        "CoolProp {coolprop} (Bell et al., 2014; MIT License): names, aliases, CAS numbers, "
        "InChI, InChIKey, molar masses and critical points of its fluids",
        "PubChem (National Library of Medicine): CAS numbers, InChI and InChIKey of named "
        "substances CoolProp lacks",
        "kilojoule/tables/combustion_data, built by tools/build_combustion_tables.py: formation "
        "values and heating values of its substances (NASA, NIST WebBook, CoolProp, US EPA)",
    ],
    "units": {"M": "kg/kmol", "formation": "[ho_f kJ/kmol, go_f kJ/kmol, so kJ/(kmol K)] at "
              "25 degC and 1 bar, by phase (g, l, s)", "fuel": "HHV and LHV in kJ/kg at 25 degC, "
              "for the fuel in the phase given", "critical": "[T K, p kPa]"},
    "notes": "One substance per line. id is the InChIKey, or the name for a substance without "
             "one. sources.nasa maps phase labels to NASA species (g gas, l liquid, others NASA's "
             "own condensed-phase labels). ideal_gas: \"pyromat\" where idealgas uses PYroMat, "
             "whose fits start at a lower temperature than NASA's; otherwise NASA's. "
             "defaults maps each formula several pure substances share to the id of its default.",
}


def write_registry(path, subs, groups):
    header = {k: v for k, v in HEADER.items()}
    header["sources"] = [s.format(commit=bct.CEA_COMMIT[:7],
                                  coolprop=CP.get_global_param_string("version"))
                         for s in HEADER["sources"]]
    header["defaults"] = {formula: d.id for formula, (d, _, _) in groups.items()}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("{\n")
        for key, value in header.items():
            f.write(f"{json.dumps(key)}: {json.dumps(value, ensure_ascii=False)},\n")
        f.write('"substances": [\n')
        f.write(",\n".join(json.dumps(entry(s), ensure_ascii=False, separators=(",", ":"))
                           for s in subs))
        f.write("\n]}\n")
    log.info("wrote %s (%d substances)", path, len(subs))


NASA9_HEADER = """\
# name: NASA 9-coefficient fits
# caption: Every species of the NASA Glenn thermodynamic database, for kilojoule's native ideal-gas backend
# source: NASA Glenn thermodynamic database (McBride, Zehe and Gordon, NASA/TP-2002-211556) as distributed with NASA CEA (github.com/nasa/cea, commit {commit}; copyright 2025 United States Government as represented by the Administrator of NASA, Apache License 2.0)
# notes: One row per temperature interval, T_low to T_high in K, as NASA gives them; a species with no fit has one row with its enthalpy of formation assigned at T_low. M in kg/kmol, hf the enthalpy of formation at 298.15 K (or T_low) in kJ/kmol. With R = 8.314472 J/(mol K): c_p/R = a1/T^2 + a2/T + a3 + a4 T + a5 T^2 + a6 T^3 + a7 T^4; h/(R T) = -a1/T^2 + a2 ln(T)/T + a3 + a4 T/2 + a5 T^2/3 + a6 T^3/4 + a7 T^4/5 + b1/T, including the enthalpy of formation; s/R = -a1/(2 T^2) - a2/T + a3 ln(T) + a4 T + a5 T^2/2 + a6 T^3/3 + a7 T^4/4 + b2, at 1 bar. phase is g for gases and c for condensed species. Built by tools/build_substances.py.
"""


def write_nasa9(path, nasa):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(NASA9_HEADER.format(commit=bct.CEA_COMMIT[:7]))
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["species", "phase", "M", "hf", "T_low", "T_high",
                         "a1", "a2", "a3", "a4", "a5", "a6", "a7", "b1", "b2"])
        rows = 0
        for key, sp in nasa.items():
            phase = "c" if sp.condensed else "g"
            if not sp.fits:
                writer.writerow([key, phase, repr(sp.molar_mass), repr(sp.hf),
                                 repr(sp.T_assigned)] + [""] * 10)
                rows += 1
            for lo, hi, a, b in sp.fits:
                writer.writerow([key, phase, repr(sp.molar_mass), repr(sp.hf), repr(lo),
                                 repr(hi)] + [repr(float(c)) for c in [*a, *b]])
                rows += 1
    log.info("wrote %s (%d rows, %d species)", path, rows, len(nasa))


DOC_START = "<!-- defaults: written by tools/build_substances.py -->"
DOC_END = "<!-- end of defaults -->"


def write_defaults_doc(path, groups):
    lines = [DOC_START, "", "| Formula | Default | Others | Rule |", "| --- | --- | --- | --- |"]
    for formula, (default, others, rule) in groups.items():
        lines.append(f"| {formula} | {default.name} | {', '.join(o.name for o in others)} "
                     f"| {rule} |")
    lines += ["", DOC_END]
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    if DOC_START in text:
        before, rest = text.split(DOC_START, 1)
        after = rest.split(DOC_END, 1)[1]
        text = before + "\n".join(lines) + after
    else:
        text = text + "\n" + "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    log.info("wrote %s (%d formulas)", path, len(groups))


def build(thermo, out, docs=DOCS):
    subs, nasa = assemble(thermo)
    comments = read_comments(thermo)
    add_identifiers(subs)
    add_constants(subs, nasa, thermo, comments)
    add_pyromat_keys(subs, nasa)
    clean_names(subs)
    groups = defaults(subs, nasa)
    ids = [s.id for s in subs]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"two substances share an id: {sorted(duplicates)}")
    out.mkdir(parents=True, exist_ok=True)
    write_registry(out / "substances.json", subs, groups)
    write_nasa9(out / "nasa9.csv", nasa)
    if docs:
        write_defaults_doc(docs, groups)
    return subs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--thermo", type=Path, help="NASA's thermo.inp (default: download)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    if args.thermo:
        build(args.thermo, args.out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        thermo = Path(tmp) / "thermo.inp"
        log.info("downloading %s", bct.THERMO_URL)
        urllib.request.urlretrieve(bct.THERMO_URL, thermo)
        build(thermo, args.out)


if __name__ == "__main__":
    main()
