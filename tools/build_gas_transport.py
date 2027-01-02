# /// script
# requires-python = ">=3.10"
# ///
"""
    build_gas_transport
    ~~~~~~~~~~~~~~~~~~~
    Build ``kilojoule/gas_data/nasa_transport.csv``, NASA's fits for the
    viscosity and thermal conductivity of dilute gases, from NASA CEA's
    ``trans.inp``.

    Usage::

        uv run tools/build_gas_transport.py [--trans trans.inp] [--out FILE] [--check]

    Without ``--trans``, ``trans.inp`` is downloaded from the NASA CEA
    repository at the commit ``build_combustion_tables.py`` uses.

    The fits are Svehla's (NASA TM-4647, 1995), for the low-density
    limit, in one, two or three temperature intervals. Each is

        ln(eta)    = A ln(T) + B/T + C/T^2 + D,  eta in micropoise
        ln(lambda) = A ln(T) + B/T + C/T^2 + D,  lambda in microwatts/(cm K)

    with T in K. Only the pure species are kept, not the binary
    interaction fits. ``COOLPROP`` names each species' CoolProp fluid where
    there is one: realfluid uses the fit for a fluid CoolProp has no
    transport model for. ``--check`` prints how each fit compares with
    CoolProp's own model, where CoolProp has one, at 1 atm.
"""

import argparse
import csv
import logging
import math
import re
import tempfile
import urllib.request
from pathlib import Path

log = logging.getLogger("build_gas_transport")

CEA_COMMIT = "62ecfcc64ce9b87461417c42b0aef437a77864eb"
TRANS_URL = f"https://raw.githubusercontent.com/nasa/cea/{CEA_COMMIT}/data/trans.inp"
OUT = Path(__file__).resolve().parent.parent / "kilojoule" / "gas_data" / "nasa_transport.csv"

# NASA's species name -> CoolProp's fluid name, for the species both have
COOLPROP = {
    "Ar": "Argon",
    "CCL2F2": "R12",
    "CCL3F": "R11",
    "CCLF3": "R13",
    "CF4": "R14",
    "CH3CL": "R40",
    "CH3OH": "Methanol",
    "CH4": "Methane",
    "CHCL2F": "R21",
    "CHCLF2": "R22",
    "CHF3": "R23",
    "CL2": "Chlorine",
    "CO": "CarbonMonoxide",
    "CO2": "CarbonDioxide",
    "COS": "CarbonylSulfide",
    "C2H4": "Ethylene",
    "C2H5OH": "Ethanol",
    "C2H6": "Ethane",
    "D2": "Deuterium",
    "D2O": "HeavyWater",
    "F2": "Fluorine",
    "H2": "Hydrogen",
    "H2O": "Water",
    "H2S": "HydrogenSulfide",
    "HCL": "HydrogenChloride",
    "He": "Helium",
    "Kr": "Krypton",
    "N2": "Nitrogen",
    "N2O": "NitrousOxide",
    "NH3": "Ammonia",
    "Ne": "Neon",
    "O2": "Oxygen",
    "SF6": "SulfurHexafluoride",
    "SO2": "SulfurDioxide",
    "Xe": "Xenon",
}

HEADER = f"""\
# name: NASA transport fits
# caption: Viscosity and thermal conductivity of dilute gases, for kilojoule.realfluid
# source: Svehla, NASA TM-4647 (1995), as distributed with NASA CEA (github.com/nasa/cea, commit {CEA_COMMIT[:7]}, data/trans.inp; copyright 2025 United States Government as represented by the Administrator of NASA, Apache License 2.0)
# notes: One row per property and temperature interval, T_low to T_high in K. ln(y) = A ln(T) + B/T + C/T^2 + D, with y the viscosity in micropoise (property V) or the thermal conductivity in microwatts/(cm K) (property C). These are low-density limits. basis is the fit's own citation in trans.inp. coolprop is the CoolProp fluid, where there is one. Built by tools/build_gas_transport.py.
"""

_NUMBER = re.compile(r"-?\d+\.\d+E[ +-]\d\d")


def parse(text):
    """The pure species of trans.inp: name -> (basis, [(property, T_low, T_high, A, B, C, D)])"""
    species = {}
    current = None
    for line in text.splitlines()[1:]:
        if line.startswith("end"):
            break
        if not line.startswith(" "):
            name, partner = line[:16].strip(), line[16:34].strip()
            current = None
            if not partner:  # a binary interaction names its second species here
                current = species.setdefault(name, (line[40:].strip(), []))[1]
            continue
        if current is None:
            continue
        prop = line[1]
        T_low, T_high = (float(v) for v in line[2:18].split())
        coefficients = [float(v.replace("E ", "E+")) for v in _NUMBER.findall(line[18:])]
        if prop not in "VC" or len(coefficients) != 4:
            raise ValueError(f"unexpected line in trans.inp: {line!r}")
        current.append((prop, T_low, T_high, *coefficients))
    return species


def write(species, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(HEADER)
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["species", "coolprop", "property", "T_low", "T_high", "A", "B", "C", "D", "basis"])
        for name in sorted(species, key=str.lower):
            basis, fits = species[name]
            for prop, T_low, T_high, A, B, C, D in fits:
                writer.writerow([name, COOLPROP.get(name, ""), prop, f"{T_low:g}", f"{T_high:g}",
                                 *(f"{c:.8E}" for c in (A, B, C, D)), basis])
                count += 1
    log.info("wrote %d fits of %d species to %s", count, len(species), out)


def check(species):
    """Compare each fit with CoolProp's model at 1 atm, where both exist"""
    import CoolProp.CoolProp as CP

    def value(fits, prop, T):
        for p, lo, hi, A, B, C, D in fits:
            if p == prop and lo <= T <= hi:
                return math.exp(A * math.log(T) + B / T + C / T**2 + D)
        return None

    print(f"{'fluid':20} {'T/K':>6} {'mu, fit/CoolProp - 1':>21} {'k, fit/CoolProp - 1':>20}")
    for name, fluid in sorted(COOLPROP.items(), key=lambda item: item[1]):
        fits = species[name][1]
        T = max(300.0, 1.5 * CP.PropsSI("Tcrit", fluid))
        T = min(T, CP.PropsSI("Tmax", fluid))
        cells = []
        for prop, symbol, scale in (("V", "V", 1e7), ("C", "L", 1e4)):
            fit = value(fits, prop, T)
            try:
                cp = CP.PropsSI(symbol, "T", T, "P", 101325, fluid) * scale
            except ValueError as e:
                cells.append("no model" if "not available" in str(e) else "CoolProp fails")
                continue
            cells.append("no fit" if fit is None else f"{fit / cp - 1:+.3f}")
        print(f"{fluid:20} {T:6.0f} {cells[0]:>21} {cells[1]:>20}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trans", type=Path, help="a copy of NASA CEA's trans.inp")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true", help="compare with CoolProp's models")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = args.trans
    if path is None:
        path = Path(tempfile.mkdtemp()) / "trans.inp"
        log.info("downloading %s", TRANS_URL)
        urllib.request.urlretrieve(TRANS_URL, path)
    species = parse(path.read_text(encoding="utf-8"))
    missing = sorted(set(COOLPROP) - set(species))
    if missing:
        raise SystemExit(f"COOLPROP names species trans.inp lacks: {', '.join(missing)}")
    write(species, args.out)
    if args.check:
        check(species)


if __name__ == "__main__":
    main()
