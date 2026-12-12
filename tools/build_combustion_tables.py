# /// script
# requires-python = ">=3.10"
# dependencies = ["coolprop>=6.6"]
# ///
"""
    build_combustion_tables
    ~~~~~~~~~~~~~~~~~~~~~~~
    Build kilojoule's combustion property tables,
    ``kilojoule/tables/combustion_data/formation.csv`` and ``fuels.csv``,
    from public data. Both use the column names and layout of the
    textbook tables they stand in for, so :mod:`kilojoule.tables.combustion`
    reads them with the same lookups.

    Usage::

        uv run tools/build_combustion_tables.py [--thermo thermo.inp] [--out DIR]

    Without ``--thermo``, NASA's ``thermo.inp`` is downloaded from the
    NASA CEA repository at a fixed commit.

    Sources, in order of preference:

    - Gases and graphite: the NASA Glenn thermodynamic database (McBride,
      Zehe and Gordon, NASA/TP-2002-211556), as distributed with NASA CEA
      (Apache License 2.0).
    - Liquids: NASA's liquid-phase data where it covers 25 degC; otherwise
      the gas-phase values plus the residual enthalpy and entropy of the
      liquid (at 1 bar, or saturated where it boils below 25 degC at 1 bar)
      from CoolProp's reference equations of state.
    - n-Decane and n-dodecane, which the NASA database lacks: measured
      values from the NIST Chemistry WebBook (SRD 69), cited below.

    Where two sources cover the same liquid, the script logs how far apart
    they are, as a check on the CoolProp route.
"""

import argparse
import csv
import logging
import math
import re
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import CoolProp.CoolProp as CP

log = logging.getLogger("build_combustion_tables")

CEA_COMMIT = "62ecfcc64ce9b87461417c42b0aef437a77864eb"
THERMO_URL = f"https://raw.githubusercontent.com/nasa/cea/{CEA_COMMIT}/data/thermo.inp"
OUT = Path(__file__).resolve().parents[1] / "kilojoule" / "tables" / "combustion_data"

R = 8.314472  # J/(mol K), the value NASA/TP-2002-211556 uses
T0 = 298.15  # K
P0 = 1e5  # Pa, the standard-state pressure of the NASA and NIST data
ATM = 101325.0  # Pa
T20 = 293.15  # K, the conditions of the fuels table's density and c_p

# Atomic weights of the NASA database, for molar masses from formulas.
ATOMIC_WEIGHT = {"C": 12.0107, "H": 1.00794, "O": 15.9994, "N": 14.0067}
# Elements in their reference states, for the Gibbs function of formation.
ELEMENT_REF = {"C": ("C(gr)", 1.0), "H": ("H2", 0.5), "O": ("O2", 0.5), "N": ("N2", 0.5)}

# Measured values from the NIST Chemistry WebBook (SRD 69), J/mol and
# J/(mol K), for the n-alkanes the NASA database lacks. Enthalpies of
# formation: Prosen and Rossini, 1945 (combustion calorimetry). Entropies
# of the liquid: Finke, Gross, et al., 1954. Entropies of the gas: Scott,
# 1974 (n-decane) and Stull, 1969 (n-dodecane), both from Finke's liquid data.
NIST = {
    "C10H22": {"g": (-249.7e3, 545.8), "l": (-301.0e3, 425.89)},
    "C12H26": {"g": (-290.9e3, 622.50), "l": (-352.1e3, 490.66)},
}


@dataclass
class Species:
    """One NASA species: formula, molar mass, and NASA 9-coefficient fits."""

    name: str
    composition: dict
    condensed: bool
    molar_mass: float  # g/mol
    hf: float  # J/mol at 298.15 K
    fits: list = field(default_factory=list)  # (T_low, T_high, a[7], b[2])

    # A fit is used up to 10 K below its range. Graphite's starts at 300 K,
    # but its coefficients put h at exactly 0 at 298.15 K, so NASA means
    # it to be evaluated there.
    def _fit(self, T):
        for lo, hi, a, b in self.fits:
            if lo - 10 <= T <= hi + 1e-9:
                return a, b
        raise ValueError(f"{self.name}: no fit covers {T} K")

    def covers(self, T):
        return any(lo - 10 <= T <= hi for lo, hi, _, _ in self.fits)

    @staticmethod
    def _cp(a, T):
        return R * (a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2
                    + a[5] * T**3 + a[6] * T**4)

    @staticmethod
    def _h(a, b, T):
        return R * T * (-a[0] / T**2 + a[1] * math.log(T) / T + a[2] + a[3] * T / 2
                        + a[4] * T**2 / 3 + a[5] * T**3 / 4 + a[6] * T**4 / 5 + b[0] / T)

    @staticmethod
    def _s(a, b, T):
        return R * (-a[0] / (2 * T**2) - a[1] / T + a[2] * math.log(T) + a[3] * T
                    + a[4] * T**2 / 2 + a[5] * T**3 / 3 + a[6] * T**4 / 4 + b[1])

    def cp(self, T):
        return self._cp(self._fit(T)[0], T)

    def h(self, T):
        return self._h(*self._fit(T), T)

    def s(self, T):
        return self._s(*self._fit(T), T)


def read_thermo(path):
    """Parse NASA's thermo.inp (NASA/TP-2002-211556, appendix A) into Species."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith("thermo")) + 2
    species = {}
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.startswith(("!", "END")):
            i += 1
            continue
        name = line[:18].strip()
        data = lines[i + 1]
        intervals = int(data[:2])
        composition = {}
        for k in range(5):
            symbol = data[10 + 8 * k:12 + 8 * k].strip()
            count = float(data[12 + 8 * k:18 + 8 * k])
            if symbol and count:
                composition[symbol.capitalize()] = count
        sp = Species(name, composition, data[50:52].strip() != "0",
                     float(data[52:65]), float(data[65:80]))
        i += 2
        if intervals == 0:
            i += 1  # one temperature, an assigned enthalpy, no fit
        for _ in range(intervals):
            lo, hi = float(lines[i][:11]), float(lines[i][11:22])
            c1, c2 = lines[i + 1].replace("D", "E"), lines[i + 2].replace("D", "E")
            a = [float(c1[16 * k:16 * k + 16]) for k in range(5)]
            a += [float(c2[:16]), float(c2[16:32])]
            b = [float(c2[48:64]), float(c2[64:80])]
            sp.fits.append((lo, hi, a, b))
            i += 3
        species[name] = sp
    return species


def formula_composition(formula):
    return {el: float(n or 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula)}


def molar_mass(composition):
    return sum(ATOMIC_WEIGHT[el] * n for el, n in composition.items())


class Data:
    """Standard-state properties at 25 degC from the sources above."""

    def __init__(self, thermo):
        self.nasa = read_thermo(thermo)
        self.checks = []  # (label, quantity, value, other value)

    def gas(self, key):
        """(h_f, s°, composition, source) of a gas: NASA name or NIST formula."""
        if key in NIST:
            hf, s = NIST[key]["g"]
            return hf, s, formula_composition(key), "NIST"
        sp = self.nasa[key]
        return sp.h(T0), sp.s(T0), sp.composition, "NASA"

    def residual(self, fluid, T):
        """(h - h_ig, s - s°_ig) of the liquid at T, from CoolProp: the
        liquid at 1 bar if it is stable there, else the saturated liquid."""
        state = CP.AbstractState("HEOS", fluid)
        state.update(CP.QT_INPUTS, 0, T)
        if state.p() < P0:
            state.update(CP.PT_INPUTS, P0, T)
        rho = state.rhomolar()
        return (state.hmolar_residual(),
                state.smolar_residual() - R * math.log(rho * R * T / P0))

    def liquid(self, nasa_liquid, gas_key, fluid):
        """(h_f, s°, composition, source) of a liquid. NASA's liquid data or
        NIST's measured values where they exist, else gas + CoolProp
        residual; logs the CoolProp route against the others as a check."""
        hf_g, s_g, comp, src = self.gas(gas_key)
        via_coolprop = None
        if fluid:
            dh, ds = self.residual(fluid, T0)
            via_coolprop = (hf_g + dh, s_g + ds)
        sp = self.nasa.get(nasa_liquid) if nasa_liquid else None
        if sp is not None and sp.covers(T0):
            value, source = (sp.h(T0), sp.s(T0)), "NASA"
        elif gas_key in NIST:
            value, source = NIST[gas_key]["l"], "NIST"
        elif via_coolprop:
            value, source = via_coolprop, f"{src} gas + CoolProp {fluid}"
        else:
            raise ValueError(f"no liquid data for {gas_key}")
        if via_coolprop and not source.startswith(src + " gas"):
            self.checks.append((gas_key, value, via_coolprop, source))
        return value[0], value[1], comp, source

    def solid_carbon(self):
        sp = self.nasa["C(gr)"]
        return sp.h(T0), sp.s(T0), sp.composition, "NASA"

    def gibbs(self, hf, s, composition):
        """Gibbs function of formation from h_f and s°, J/mol."""
        s_elements = 0.0
        for el, n in composition.items():
            ref, per_atom = ELEMENT_REF[el]
            s_elements += n * per_atom * self.nasa[ref].s(T0)
        return hf - T0 * (s - s_elements)


# Rows of the formation table: (substance, formula, phase, gas key,
# NASA liquid name, CoolProp fluid). Formulas and phases match the
# textbook table, so a formula given there without a phase still picks one row.
FORMATION = [
    ("Carbon", "C", "s", None, None, None),
    ("Hydrogen", "H2", "g", "H2", None, None),
    ("Nitrogen", "N2", "g", "N2", None, None),
    ("Oxygen", "O2", "g", "O2", None, None),
    ("Carbon monoxide", "CO", "g", "CO", None, None),
    ("Carbon dioxide", "CO2", "g", "CO2", None, None),
    ("Water vapor", "H2O", "g", "H2O", None, None),
    ("Water", "H2O", "l", "H2O", "H2O(L)", "Water"),
    ("Hydrogen peroxide", "H2O2", "g", "H2O2", None, None),
    ("Ammonia", "NH3", "g", "NH3", None, None),
    ("Methane", "CH4", "g", "CH4", None, None),
    ("Acetylene", "C2H2", "g", "C2H2,acetylene", None, None),
    ("Ethylene", "C2H4", "g", "C2H4", None, None),
    ("Ethane", "C2H6", "g", "C2H6", None, None),
    ("Propylene", "C3H6", "g", "C3H6,propylene", None, None),
    ("Propane", "C3H8", "g", "C3H8", None, None),
    ("n-Butane", "C4H10", "g", "C4H10,n-butane", None, None),
    ("Isopentane", "C5H12", "g", "C5H12,i-pentane", None, None),
    ("Isopentane", "C5H12", "l", "C5H12,i-pentane", None, "Isopentane"),
    ("n-Hexane", "C6H14", "g", "C6H14,n-hexane", None, None),
    ("n-Hexane", "C6H14", "l", "C6H14,n-hexane", "C6H14(L),n-hexa", "n-Hexane"),
    ("n-Heptane", "C7H16", "g", "C7H16,n-heptane", None, None),
    ("n-Heptane", "C7H16", "l", "C7H16,n-heptane", "C7H16(L),n-hept", "n-Heptane"),
    ("n-Octane", "C8H18", "g", "C8H18,n-octane", None, None),
    ("n-Octane", "C8H18", "l", "C8H18,n-octane", "C8H18(L),n-octa", "n-Octane"),
    ("n-Decane", "C10H22", "g", "C10H22", None, None),
    ("n-Decane", "C10H22", "l", "C10H22", None, "n-Decane"),
    ("n-Dodecane", "C12H26", "g", "C12H26", None, None),
    ("Benzene", "C6H6", "g", "C6H6", None, None),
    ("Toluene", "C7H8", "g", "C7H8", None, None),
    ("Toluene", "C7H8", "l", "C7H8", "C7H8(L)", "Toluene"),
    ("Methyl alcohol", "CH3OH", "g", "CH3OH", None, None),
    ("Methyl alcohol", "CH3OH", "l", "CH3OH", "CH3OH(L)", "Methanol"),
    ("Ethyl alcohol", "C2H5OH", "g", "C2H5OH", None, None),
    ("Ethyl alcohol", "C2H5OH", "l", "C2H5OH", "C2H5OH(L)", "Ethanol"),
    ("Atomic oxygen", "O", "g", "O", None, None),
    ("Atomic hydrogen", "H", "g", "H", None, None),
    ("Atomic nitrogen", "N", "g", "N", None, None),
    ("Hydroxyl", "OH", "g", "OH", None, None),
]

# Rows of the fuels table: (fuel, phase, formula, gas key, NASA liquid
# name, CoolProp fluid). The formula is written as in the textbook table.
FUELS = [
    ("Carbon", "s", "C", None, None, None),
    ("Hydrogen", "g", "H2", "H2", None, "Hydrogen"),
    ("Carbon monoxide", "g", "CO", "CO", None, "CarbonMonoxide"),
    ("Methane", "g", "CH4", "CH4", None, "Methane"),
    ("Methanol", "l", "CH4O", "CH3OH", "CH3OH(L)", "Methanol"),
    ("Acetylene", "g", "C2H2", "C2H2,acetylene", None, None),
    ("Ethylene", "g", "C2H4", "C2H4", None, "Ethylene"),
    ("Ethane", "g", "C2H6", "C2H6", None, "Ethane"),
    ("Ethanol", "l", "C2H6O", "C2H5OH", "C2H5OH(L)", "Ethanol"),
    ("Propylene", "g", "C3H6", "C3H6,propylene", None, "Propylene"),
    ("Propane", "l", "C3H8", "C3H8", None, "n-Propane"),
    ("Butane", "l", "C4H10", "C4H10,n-butane", None, "n-Butane"),
    ("Isopentane", "l", "C5H12", "C5H12,i-pentane", None, "Isopentane"),
    ("Benzene", "l", "C6H6", "C6H6", "C6H6(L)", "Benzene"),
    ("Hexane", "l", "C6H14", "C6H14,n-hexane", "C6H14(L),n-hexa", "n-Hexane"),
    ("Toluene", "l", "C7H8", "C7H8", "C7H8(L)", "Toluene"),
    ("Heptane", "l", "C7H16", "C7H16,n-heptane", "C7H16(L),n-hept", "n-Heptane"),
    ("Octane", "l", "C8H18", "C8H18,n-octane", "C8H18(L),n-octa", "n-Octane"),
    ("Decane", "l", "C10H22", "C10H22", None, "n-Decane"),
    ("Dodecane", "l", "C12H26", "C12H26", None, "n-Dodecane"),
]

FORMATION_HEADER = """\
# name: Formation
# caption: Enthalpy of formation, Gibbs function of formation, and absolute entropy at 25 degC and 1 bar
# source: NASA Glenn thermodynamic database (McBride, Zehe and Gordon, NASA/TP-2002-211556) as distributed with NASA CEA (github.com/nasa/cea, commit {commit}; copyright 2025 United States Government as represented by the Administrator of NASA, Apache License 2.0); NIST Chemistry WebBook (SRD 69) for n-decane and n-dodecane; CoolProp for liquids NASA lists only as gases
# notes: Standard state 1 bar, as in the NASA and NIST data (at 1 atm, so_molar of a gas is 0.11 kJ/kmol/K lower). Gibbs function of formation from the elements in their reference states: C as graphite, H2, O2 and N2. Liquid isopentane: NASA gas-phase values plus the residual enthalpy and entropy of the liquid from CoolProp. n-Decane and n-dodecane: measured values from the NIST WebBook (enthalpy of formation: Prosen and Rossini, 1945; entropy: Finke, Gross, et al., 1954; Scott, 1974; Stull, 1969). Built by tools/build_combustion_tables.py.
# delimiter: ,
# interpolate: False
#----------------------------------------------------
"""

FUELS_HEADER = """\
# name: Fuels
# caption: Properties of some common fuels and hydrocarbons
# source: Computed from the formation table (NASA/TP-2002-211556 and NIST WebBook data) and CoolProp reference equations of state; NASA CEA thermo.inp at commit {commit} (copyright 2025 United States Government as represented by the Administrator of NASA, Apache License 2.0)
# notes: Density and specific heat at 1 atm and 20 degC, or for propane and butane the saturated liquid at 20 degC. Specific heats of gases are ideal-gas values (NASA). Enthalpy of vaporization at 25 degC for liquid fuels, and at 1 atm and the normal boiling point for gaseous fuels (none for carbon or acetylene, which sublimes). Higher and lower heating values at 25 degC for the fuel in the phase listed, with liquid and gaseous water in the products. Multiply by M for kJ/kmol. Built by tools/build_combustion_tables.py.
# delimiter: ,
# interpolate: False
#----------------------------------------------------
"""


def _fmt(value, digits):
    if value is None:
        return ""
    text = f"{value:.{digits}f}"
    return text[1:] if re.fullmatch(r"-0\.?0*", text) else text  # no "-0"


def formation_rows(data):
    rows = []
    for substance, formula, phase, gas, nasa_liquid, fluid in FORMATION:
        if phase == "s":
            hf, s, comp, src = data.solid_carbon()
        elif phase == "l":
            hf, s, comp, src = data.liquid(nasa_liquid, gas, fluid)
        else:
            hf, s, comp, src = data.gas(gas)
        g = data.gibbs(hf, s, comp)
        log.debug("%-16s %-6s %s  %s", substance, formula, phase, src)
        # J/mol is kJ/kmol, and J/(mol K) is kJ/(kmol K)
        rows.append([substance, formula, phase, _fmt(molar_mass(comp), 3),
                     _fmt(hf, 0), _fmt(g, 0), _fmt(s, 2)])
    return rows


def fuel_rows(data):
    co2 = data.gas("CO2")[0]
    h2o_g = data.gas("H2O")[0]
    h2o_l = data.liquid("H2O(L)", "H2O", "Water")[0]
    rows = []
    for fuel, phase, formula, gas, nasa_liquid, fluid in FUELS:
        if phase == "s":
            hf, _, comp, _ = data.solid_carbon()
        elif phase == "l":
            hf, _, comp, _ = data.liquid(nasa_liquid, gas, fluid)
        else:
            hf, _, comp, _ = data.gas(gas)
        M = molar_mass(comp)
        x, y = comp.get("C", 0), comp.get("H", 0)
        hhv = (hf - x * co2 - y / 2 * h2o_l) / M  # J/g = kJ/kg
        lhv = (hf - x * co2 - y / 2 * h2o_g) / M
        density = h_fg = None
        if phase == "s":
            c_p = data.nasa["C(gr)"].cp(T20) / M
        elif phase == "g":
            c_p = data.nasa[gas].cp(T20) / M
            if fluid:  # at 1 atm and the normal boiling point
                state = CP.AbstractState("HEOS", fluid)
                state.update(CP.PQ_INPUTS, ATM, 1)
                hv = state.hmass()
                state.update(CP.PQ_INPUTS, ATM, 0)
                h_fg = (hv - state.hmass()) / 1e3
        else:
            state = CP.AbstractState("HEOS", fluid)
            state.update(CP.QT_INPUTS, 0, T20)
            if state.p() < ATM:
                state.update(CP.PT_INPUTS, ATM, T20)
            density, c_p = state.rhomass() / 1e3, state.cpmass() / 1e3
            state.update(CP.QT_INPUTS, 1, T0)
            hv = state.hmass()
            state.update(CP.QT_INPUTS, 0, T0)
            h_fg = (hv - state.hmass()) / 1e3
        rows.append([fuel, phase, formula, _fmt(M, 3), _fmt(density, 3),
                     _fmt(h_fg, 0), _fmt(c_p, 3), _fmt(hhv, 0), _fmt(lhv, 0)])
    return rows


def write_table(path, header, columns, units, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header)
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        f.write("#----------------------------------------------------\n")
        writer.writerow(units)
        f.write("#----------------------------------------------------\n")
        writer.writerows(rows)
    log.info("wrote %s (%d rows)", path, len(rows))


def build(thermo, out):
    data = Data(thermo)
    out.mkdir(parents=True, exist_ok=True)
    write_table(
        out / "formation.csv", FORMATION_HEADER.format(commit=CEA_COMMIT[:7]),
        ["substance", "formula", "phase", "M", "ho_f_molar", "go_f_molar", "so_molar"],
        ["None", "None", "None", "kg/kmol", "kJ/kmol", "kJ/kmol", "kJ/kmol/K"],
        formation_rows(data),
    )
    write_table(
        out / "fuels.csv", FUELS_HEADER.format(commit=CEA_COMMIT[:7]),
        ["fuel", "phase", "formula", "M", "density", "h_fg", "c_p", "HHV", "LHV"],
        ["None", "None", "None", "kg/kmol", "kg/L", "kJ/kg", "kJ/kg/K", "kJ/kg", "kJ/kg"],
        fuel_rows(data),
    )
    seen = set()
    for key, value, via_coolprop, source in data.checks:
        if key in seen:
            continue
        seen.add(key)
        log.info("check %-16s %s h_f %10.0f, CoolProp route %10.0f (%+.0f) J/mol;"
                 " s %8.2f vs %8.2f (%+.2f) J/mol/K", key, source, value[0],
                 via_coolprop[0], via_coolprop[0] - value[0], value[1],
                 via_coolprop[1], via_coolprop[1] - value[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--thermo", type=Path,
                        help="NASA thermo.inp (downloaded if omitted)")
    parser.add_argument("--out", type=Path, default=OUT,
                        help=f"output folder (default {OUT})")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="show each row's source")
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
