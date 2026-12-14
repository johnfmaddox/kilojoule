# /// script
# requires-python = ">=3.10"
# dependencies = ["coolprop>=6.6"]
# ///
"""
    build_combustion_tables
    ~~~~~~~~~~~~~~~~~~~~~~~
    Build kilojoule's combustion property tables,
    ``kilojoule/tables/combustion_data/formation.csv`` and ``fuels.csv``,
    from public data. Both use the column names of the textbook tables
    they stand in for, so :mod:`kilojoule.tables.combustion` reads them
    with the same lookups.

    Usage::

        uv run tools/build_combustion_tables.py [--thermo thermo.inp] [--out DIR]

    Without ``--thermo``, NASA's ``thermo.inp`` is downloaded from the
    NASA CEA repository at a fixed commit.

    Both tables are built from one list of substances, ``SUBSTANCES``,
    which says where each phase's values come from:

    - The NASA Glenn thermodynamic database (McBride, Zehe and Gordon,
      NASA/TP-2002-211556), as distributed with NASA CEA (Apache License
      2.0): 9-coefficient fits, or for some condensed fuels an enthalpy
      of formation assigned at 25 degC.
    - Measured values from the NIST Chemistry WebBook (SRD 69), in
      ``NIST`` below, for substances NASA lacks or has only as gases.
    - CoolProp's reference equations of state, for one phase from the
      other: the residual enthalpy and entropy of the liquid at 1 bar (or
      saturated, where it boils below 25 degC at 1 bar).
    - For gasoline, diesel and natural gas, whose composition varies, US
      EPA defaults: the formula per carbon atom from 40 CFR 1065.655, and
      a published higher heating value (``BLENDS`` below), from which the
      enthalpy of formation follows.

    The fuels are every compound of C, H, O and N that CoolProp models and
    that burns, except dimethyl carbonate (no enthalpy of formation in
    either source); NASA's hydrocarbons, alcohols, ethers and carbonyls
    that are used as fuels or fuel components; and NASA's jet, rocket and
    hydrazine fuels.

    Where two sources cover the same value, the script logs how far apart
    they are (``-v`` shows every row's source).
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
ATOMIC_WEIGHT = {"C": 12.0107, "H": 1.00794, "O": 15.9994, "N": 14.0067, "Ar": 39.948}
# Elements in their reference states, for the Gibbs function of formation.
ELEMENT_REF = {"C": ("C(gr)", 1.0), "H": ("H2", 0.5), "O": ("O2", 0.5), "N": ("N2", 0.5),
               "Ar": ("Ar", 1.0)}

# Measured values from the NIST Chemistry WebBook (SRD 69): enthalpy of
# formation in J/mol and absolute entropy in J/(mol K) at 25 degC, by
# phase; None where the WebBook has no entropy. Where it lists several
# values, the choice and its source are noted. "AVG" is the WebBook's own
# average of the measurements it lists.
NIST = {
    # Prosen and Rossini, 1945; Finke, Gross, et al., 1954 (liquid S);
    # Scott, 1974 and Stull, 1969 (gas S, from Finke's liquid data).
    "n-Decane": {"g": (-249.7e3, 545.8), "l": (-301.0e3, 425.89)},
    "n-Dodecane": {"g": (-290.9e3, 622.50), "l": (-352.1e3, 490.66)},
    "n-Undecane": {"g": (-270.3e3, 583.58), "l": (-327.2e3, 458.15)},
    # Liquid: Good, 1969; Finke, Gross, et al., 1954. Gas S: Scott, 1974.
    "n-Nonane": {"g": (-228.3e3, 506.5), "l": (-274.7e3, 393.67)},
    # Prosen and Rossini, 1945; Douslin and Huffman, 1946.
    "Isohexane": {"g": (-174.3e3, None), "l": (-204.3e3, 290.58)},
    # Prosen and Rossini, 1945; Huffman, 1961 (both S).
    "2-Methylhexane": {"g": (-195.0e3, 419.99), "l": (-229.8e3, 323.34)},
    # h_f: Prosen, Gilmont, et al., 1945, Prosen, Johnson, et al., 1946.
    # S: Pitzer and Scott, 1943; Messerly, Finke, et al., 1988 (p-xylene).
    "o-Xylene": {"g": (19.0e3, 353.6), "l": (-24.4e3, 246.02)},
    "m-Xylene": {"g": (17.2e3, 358.2), "l": (-25.4e3, 253.80)},
    "p-Xylene": {"g": (17.9e3, None), "l": (-24.4e3, 247.154)},
    # Prosen and Rossini, 1945; Pitzer, Guttman, et al., 1946.
    "Styrene": {"g": (146.9e3, 345.1), "l": (103.4e3, 237.57)},
    # h_f: AVG; S: McCullough, Finke, et al., 1957.
    "Naphthalene": {"g": (150e3, None), "s": (77e3, 167.40)},
    # Liquid h_f: AVG (1-pentene, 1-hexene), Wiberg, Wasserman, et al.,
    # 1984 (1-heptene), Rockenfeller and Rossini, 1961 (1-octene).
    # S: Messerly, Todd, et al., 1990; McCullough, Finke, et al., 1957.
    "1-Pentene": {"g": (-22e3, None), "l": (-49e3, 262.60)},
    "1-Hexene": {"g": (-42e3, None), "l": (-73e3, 295.18)},
    "1-Heptene": {"g": (-62.30e3, None), "l": (-97.70e3, 327.65)},
    "1-Octene": {"g": (-82.93e3, None), "l": (-121.8e3, 360.45)},
    # Liquid h_f: Mosselman and Dekker, 1975; Chao and Rossini, 1965;
    # AVG (1-butanol). S: Counsell, Lees, et al., 1968; Andon, Counsell,
    # et al., 1963; Counsell, Hales, et al., 1965; gas S: Chao, 1986.
    "1-Propanol": {"g": (-256e3, 322.49), "l": (-302.54e3, 192.8)},
    "2-Propanol": {"g": (-272.3e3, None), "l": (-317.0e3, 180.58)},
    "1-Butanol": {"g": (-277e3, 361.98), "l": (-328e3, 225.73)},
    # Gas: Pilcher, Skinner, et al., 1963; Counsell, 1971. The liquid
    # h_f listed (Murrin and Goldhagen, 1957) is 8 kJ/mol off the gas
    # value less the enthalpy of vaporization, so the liquid comes from
    # the gas by CoolProp instead.
    "Diethyl ether": {"g": (-252.2e3, 342.2), "l": (-271.2e3, 253.5)},
    # Wiberg, Crocker, et al., 1991; Connett, 1972; Korkhov and Vasil'ev, 1977.
    "Propanal": {"g": (-188.7e3, 304.4), "l": (-218.3e3, 212.9)},
    # Sinke and Hildenbrand, 1962; Oetting, 1964.
    "Propylene oxide": {"g": (-94.68e3, 287.40), "l": (-122.6e3, 196.27)},
    # Knauth and Sabbah, 1990.
    "Propylene glycol": {"g": (-429.8e3, None), "l": (-501.0e3, None)},
    # From the enthalpies of combustion of Freedman, Bagby, et al., 1989,
    # as the WebBook converts them (no Washburn corrections), so the
    # heating values are the measured ones. S: Wirth, Droege, et al., 1956.
    "Methyl palmitate": {"s": (-879.5e3, 495.09)},
    "Methyl stearate": {"s": (-945.6e3, None)},
    "Methyl oleate": {"l": (-789.27e3, None)},
    "Methyl linoleate": {"l": (-645.72e3, None)},
    "Methyl linolenate": {"l": (-543.96e3, None)},
}

BTU = 1055.05585262  # J, International Table
GALLON = 3.785411784  # L
BARREL = 158.987294928  # L

# Fuel blends, whose composition varies. Their formulas, per carbon atom,
# are EPA's defaults for emissions testing (40 CFR 1065.655, Table 2,
# as of 2024). Higher heating values in kJ/kg (or J per mol of carbon)
# and densities in kg/L at 60 degF:
# - Gasoline and diesel No. 2: GREET 1.8d.1 (Argonne National
#   Laboratory) conventional gasoline and low-sulfur diesel, as tabulated
#   in ORNL's Biomass Energy Data Book (2011), Appendix A.
# - Diesel No. 1: 40 CFR 98 (EPA greenhouse gas reporting), Table C-1
#   (0.139 mmBtu/gal) and Table MM-1 (0.1346 t/bbl).
# - Natural gas: 40 CFR 98, Table C-1, U.S. weighted average: 53.06 kg of
#   CO2 per mmBtu, that is, the heat released per mole of carbon burned.
#   Its formula leaves out the gas's inert nitrogen, so values per kg are
#   per kg of CH3.78O0.016.
BLENDS = {
    "Gasoline": {"HHV": 46.536e3, "density": 2819 / GALLON / 1e3},
    "Diesel No. 1": {"HHV": 0.139e6 * BTU / 1e3 / (GALLON * 0.1346e3 / BARREL),
                     "density": 0.1346e3 / BARREL},
    "Diesel No. 2": {"HHV": 45.575e3, "density": 3206 / GALLON / 1e3},
    "Natural gas": {"HHV per C": 1e6 * BTU / (53.06e3 / 44.0095)},
}


@dataclass(frozen=True)
class Substance:
    """One substance of the tables and where its values come from.

    ``phases`` are the formation table's rows; ``fuel`` is the phase of
    its fuels-table row, None if it isn't a fuel. ``gas`` and
    ``condensed`` are the sources of those phases: a NASA species name,
    ``"NIST"``, ``"CoolProp"`` (the other phase plus or minus the
    residual properties of ``fluid``), or ``"blend"`` (the heating value
    in ``BLENDS``).
    """

    name: str
    formula: str
    phases: str
    fuel: str | None = None
    gas: str | None = None
    condensed: str | None = None
    fluid: str | None = None

    @property
    def condensed_phase(self):
        return next((p for p in self.phases + (self.fuel or "") if p != "g"), "l")


S = Substance
# Formulas match the textbook table where it has the substance. Isomers
# share a formula (or composition); kilojoule.tables.combustion resolves
# a formula to the first one listed, so the default comes first: the
# isomer the textbook table lists (isopentane for C5H12), else the
# straight-chain isomer, else the most common.
SUBSTANCES = [
    # Elements and products
    S("Carbon", "C", "s", "s", condensed="C(gr)"),
    S("Hydrogen", "H2", "g", "g", "H2", fluid="Hydrogen"),
    S("Nitrogen", "N2", "g", gas="N2"),
    S("Oxygen", "O2", "g", gas="O2"),
    S("Argon", "Ar", "g", gas="Ar"),
    S("Carbon monoxide", "CO", "g", "g", "CO", fluid="CarbonMonoxide"),
    S("Carbon dioxide", "CO2", "g", gas="CO2"),
    S("Water", "H2O", "gl", None, "H2O", "H2O(L)", "Water"),
    S("Hydrogen peroxide", "H2O2", "g", gas="H2O2"),
    S("Ammonia", "NH3", "g", "g", "NH3", fluid="Ammonia"),
    S("Nitric oxide", "NO", "g", gas="NO"),
    S("Nitrogen dioxide", "NO2", "g", gas="NO2"),
    S("Nitrous oxide", "N2O", "g", gas="N2O"),
    # Alkanes
    S("Methane", "CH4", "g", "g", "CH4", fluid="Methane"),
    S("Ethane", "C2H6", "g", "g", "C2H6", fluid="Ethane"),
    # Propane and butane: liquid as stored, as in the textbook table.
    S("Propane", "C3H8", "g", "l", "C3H8", "CoolProp", "n-Propane"),
    S("n-Butane", "C4H10", "g", "l", "C4H10,n-butane", "CoolProp", "n-Butane"),
    S("Isobutane", "C4H10", "g", "g", "C4H10,isobutane", fluid="IsoButane"),
    S("Isopentane", "C5H12", "gl", "l", "C5H12,i-pentane", "CoolProp", "Isopentane"),
    S("n-Pentane", "C5H12", "gl", "l", "C5H12,n-pentane", "CoolProp", "n-Pentane"),
    S("Neopentane", "C5H12", "g", "g", "CH3C(CH3)2CH3", fluid="Neopentane"),
    S("n-Hexane", "C6H14", "gl", "l", "C6H14,n-hexane", "C6H14(L),n-hexa", "n-Hexane"),
    S("Isohexane", "C6H14", "gl", "l", "CoolProp", "NIST", "Isohexane"),
    S("n-Heptane", "C7H16", "gl", "l", "C7H16,n-heptane", "C7H16(L),n-hept", "n-Heptane"),
    S("2-Methylhexane", "C7H16", "gl", "l", "C7H16,2-methylh", "NIST"),
    S("n-Octane", "C8H18", "gl", "l", "C8H18,n-octane", "C8H18(L),n-octa", "n-Octane"),
    S("Isooctane", "C8H18", "gl", "l", "C8H18,isooctane", "C8H18(L),isooct"),
    S("n-Nonane", "C9H20", "gl", "l", "CoolProp", "NIST", "n-Nonane"),
    S("n-Decane", "C10H22", "gl", "l", "NIST", "NIST", "n-Decane"),
    S("n-Undecane", "C11H24", "gl", "l", "NIST", "NIST", "n-Undecane"),
    S("n-Dodecane", "C12H26", "gl", "l", "NIST", "NIST", "n-Dodecane"),
    # Alkenes
    S("Ethylene", "C2H4", "g", "g", "C2H4", fluid="Ethylene"),
    S("Propylene", "C3H6", "g", "g", "C3H6,propylene", fluid="Propylene"),
    S("1-Butene", "C4H8", "g", "g", "C4H8,1-butene", fluid="1-Butene"),
    S("cis-2-Butene", "C4H8", "g", "g", "C4H8,cis2-buten", fluid="cis-2-Butene"),
    S("trans-2-Butene", "C4H8", "g", "g", "C4H8,tr2-butene", fluid="trans-2-Butene"),
    S("Isobutene", "C4H8", "g", "g", "C4H8,isobutene", fluid="IsoButene"),
    S("1-Pentene", "C5H10", "gl", "l", "C5H10,1-pentene", "NIST"),
    S("1-Hexene", "C6H12", "gl", "l", "C6H12,1-hexene", "NIST"),
    S("1-Heptene", "C7H14", "gl", "l", "C7H14,1-heptene", "NIST"),
    S("1-Octene", "C8H16", "gl", "l", "C8H16,1-octene", "NIST"),
    S("1,3-Butadiene", "C4H6", "g", "g", "C4H6,butadiene"),
    # Alkynes
    S("Acetylene", "C2H2", "g", "g", "C2H2,acetylene"),
    S("Propyne", "C3H4", "g", "g", "C3H4,propyne", fluid="Propyne"),
    S("Allene", "C3H4", "g", "g", "C3H4,allene"),
    S("1-Butyne", "C4H6", "g", "g", "C4H6,1butyne"),
    # Boils at 27 degC; the WebBook has no liquid enthalpy of formation.
    S("2-Butyne", "C4H6", "g", "g", "C4H6,2butyne"),
    # Cycloalkanes (after the alkenes they share a formula with)
    S("Cyclopropane", "C3H6", "g", "g", "C3H6,cyclo-", fluid="CycloPropane"),
    S("Cyclobutane", "C4H8", "g", "g", "C4H8,cyclo-"),
    S("Cyclopentane", "C5H10", "gl", "l", "C5H10,cyclo-", "CoolProp", "Cyclopentane"),
    S("Cyclohexane", "C6H12", "gl", "l", "C6H12,cyclo-", "CoolProp", "CycloHexane"),
    # Aromatics
    S("Benzene", "C6H6", "gl", "l", "C6H6", "C6H6(L)", "Benzene"),
    S("Toluene", "C7H8", "gl", "l", "C7H8", "C7H8(L)", "Toluene"),
    S("Ethylbenzene", "C8H10", "gl", "l", "C8H10,ethylbenz", "CoolProp", "EthylBenzene"),
    S("o-Xylene", "C8H10", "gl", "l", "NIST", "NIST", "o-Xylene"),
    S("m-Xylene", "C8H10", "gl", "l", "NIST", "NIST", "m-Xylene"),
    S("p-Xylene", "C8H10", "gl", "l", "CoolProp", "NIST", "p-Xylene"),
    S("Styrene", "C8H8", "gl", "l", "C8H8,styrene", "NIST"),
    S("Naphthalene", "C10H8", "gs", "s", "C10H8,naphthale", "NIST"),
    # Alcohols, ethers and carbonyls
    S("Methanol", "CH3OH", "gl", "l", "CH3OH", "CH3OH(L)", "Methanol"),
    S("Ethanol", "C2H5OH", "gl", "l", "C2H5OH", "C2H5OH(L)", "Ethanol"),
    S("1-Propanol", "C3H7OH", "gl", "l", "C3H8O,1propanol", "NIST"),
    S("2-Propanol", "C3H7OH", "gl", "l", "C3H8O,2propanol", "NIST"),
    S("1-Butanol", "C4H9OH", "gl", "l", "NIST", "NIST"),
    S("Dimethyl ether", "CH3OCH3", "g", "g", "CH3OCH3", fluid="DimethylEther"),
    S("Diethyl ether", "C2H5OC2H5", "gl", "l", "NIST", "CoolProp", "DiethylEther"),
    S("Ethylene oxide", "C2H4O", "g", "g", "C2H4O,ethylen-o", fluid="EthyleneOxide"),
    S("Acetone", "C3H6O", "gl", "l", "C3H6O,acetone", "CoolProp", "Acetone"),
    S("Propanal", "C3H6O", "gl", "l", "NIST", "NIST"),
    S("Propylene oxide", "C3H6O", "gl", "l", "NIST", "NIST"),
    S("Propylene glycol", "C3H8O2", "gl", "l", "NIST", "NIST", "PropyleneGlycol"),
    # Biodiesel components (fatty acid methyl esters)
    S("Methyl palmitate", "C17H34O2", "s", "s", condensed="NIST"),
    S("Methyl stearate", "C19H38O2", "s", "s", condensed="NIST"),
    S("Methyl oleate", "C19H36O2", "l", "l", condensed="NIST", fluid="MethylOleate"),
    S("Methyl linoleate", "C19H34O2", "l", "l", condensed="NIST", fluid="MethylLinoleate"),
    S("Methyl linolenate", "C19H32O2", "l", "l", condensed="NIST", fluid="MethylLinolenate"),
    # Fuel blends, per carbon atom. Heavy diesel (No. 4) has no default
    # composition: 40 CFR 1065.655 says to measure it.
    S("Gasoline", "CH1.85", "l", "l", condensed="blend"),
    S("Diesel No. 1", "CH1.93", "l", "l", condensed="blend"),
    S("Diesel No. 2", "CH1.80", "l", "l", condensed="blend"),
    S("Natural gas", "CH3.78O0.016", "g", "g", "blend"),
    # Jet and rocket fuels: kerosenes per carbon atom, as NASA gives them
    S("Jet-A", "C12H23", "gl", "l", "Jet-A(g)", "Jet-A(L)"),
    S("JP-4", "CH1.94", "l", "l", condensed="JP-4"),
    S("JP-5", "CH1.92", "l", "l", condensed="JP-5"),
    S("JP-7", "CH2.0044", "l", "l", condensed="JP-7"),
    S("JP-10", "C10H16", "gl", "l", "JP-10(g)", "JP-10(L)"),
    S("RP-1", "CH1.95", "l", "l", condensed="RP-1"),
    S("Hydrazine", "N2H4", "gl", "l", "N2H4", "N2H4(L)"),
    S("Monomethylhydrazine", "CH6N2", "l", "l", condensed="CH6N2(L)"),
    S("Unsymmetrical dimethylhydrazine", "C2H8N2", "l", "l", condensed="C2H8N2(L),UDMH"),
    S("Nitromethane", "CH3NO2", "l", "l", condensed="CH3NO2(L)"),
    # Atoms and radicals
    S("Atomic oxygen", "O", "g", gas="O"),
    S("Atomic hydrogen", "H", "g", gas="H"),
    S("Atomic nitrogen", "N", "g", gas="N"),
    S("Hydroxyl", "OH", "g", gas="OH"),
]

# Other sources of the same values, logged as a check.
NASA_CHECKS = {"n-Pentane": "C5H12(L),n-pent"}


@dataclass
class Species:
    """One NASA species: formula, molar mass, and NASA 9-coefficient fits,
    or an enthalpy of formation assigned at one temperature."""

    name: str
    composition: dict
    condensed: bool
    molar_mass: float  # g/mol
    hf: float  # J/mol at 298.15 K, or at T_assigned for a species with no fits
    fits: list = field(default_factory=list)  # (T_low, T_high, a[7], b[2])
    T_assigned: float | None = None
    dh0: float | None = None  # H(298.15 K) - H(0), J/mol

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
        if intervals == 0:  # one temperature, an assigned enthalpy, no fit
            sp.T_assigned = float(lines[i][:11])
            i += 1
        for _ in range(intervals):
            lo, hi = float(lines[i][:11]), float(lines[i][11:22])
            if sp.dh0 is None and lines[i][65:80].strip():
                sp.dh0 = float(lines[i][65:80])
            c1, c2 = lines[i + 1].replace("D", "E"), lines[i + 2].replace("D", "E")
            a = [float(c1[16 * k:16 * k + 16]) for k in range(5)]
            a += [float(c2[:16]), float(c2[16:32])]
            b = [float(c2[48:64]), float(c2[64:80])]
            sp.fits.append((lo, hi, a, b))
            i += 3
        species.setdefault(name, sp)  # the first of two same-named entries
    return species


def formula_composition(formula):
    """Atoms per formula unit: {'C': 2, 'H': 6, 'O': 1} for C2H5OH."""
    composition = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)", formula):
        composition[el] = composition.get(el, 0) + float(n or 1)
    return composition


def molar_mass(composition):
    return sum(ATOMIC_WEIGHT[el] * n for el, n in composition.items())


class Data:
    """Standard-state properties at 25 degC from the sources above."""

    def __init__(self, thermo):
        self.nasa = read_thermo(thermo)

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

    def nasa_values(self, name):
        """(h_f, s°) of a NASA species at 25 degC; s° None for a species
        with only an enthalpy assigned there."""
        sp = self.nasa[name]
        if sp.fits:
            return sp.h(T0), sp.s(T0)
        if abs(sp.T_assigned - T0) > 0.01:
            raise ValueError(f"NASA's {name} is at {sp.T_assigned} K, not 25 degC")
        return sp.hf, None

    def values(self, sub, phase):
        """(h_f, s°, source) of a substance in a phase at 25 degC."""
        source = sub.gas if phase == "g" else sub.condensed
        if source == "NIST":
            hf, s = NIST[sub.name][phase]
        elif source == "blend":
            hf, s = self.blend_hf(sub), None
            source = "heating value"
        elif source == "CoolProp":
            other = sub.condensed_phase if phase == "g" else "g"
            hf, s, other_source = self.values(sub, other)
            dh, ds = self.residual(sub.fluid, T0)
            sign = 1 if phase != "g" else -1
            hf, s = hf + sign * dh, (None if s is None else s + sign * ds)
            source = f"{other_source} {other} + CoolProp {sub.fluid}"
        else:
            hf, s = self.nasa_values(source)
            source = "NASA"
        return hf, s, source

    def blend_hf(self, sub):
        """Enthalpy of formation of a fuel blend from its heating value:
        HHV M = h_f - x h_f(CO2) - y/2 h_f(H2O, l)."""
        comp = formula_composition(sub.formula)
        blend = BLENDS[sub.name]
        if "HHV" in blend:
            hhv = blend["HHV"] * molar_mass(comp)  # J/g times g/mol
        else:
            hhv = blend["HHV per C"] * comp["C"]
        co2, h2o_l = self.nasa_values("CO2")[0], self.nasa_values("H2O(L)")[0]
        return hhv + comp["C"] * co2 + comp.get("H", 0) / 2 * h2o_l

    def gibbs(self, hf, s, composition):
        """Gibbs function of formation from h_f and s°, J/mol."""
        if s is None:
            return None
        s_elements = 0.0
        for el, n in composition.items():
            ref, per_atom = ELEMENT_REF[el]
            s_elements += n * per_atom * self.nasa[ref].s(T0)
        return hf - T0 * (s - s_elements)

    def checks(self, sub):
        """Differences between this substance's values and other sources."""
        out = []
        for phase in sub.phases + (sub.fuel or ""):
            source = sub.gas if phase == "g" else sub.condensed
            hf, s, used = self.values(sub, phase)
            others = []
            if source != "NIST" and phase in NIST.get(sub.name, {}):
                others.append(("NIST", *NIST[sub.name][phase]))
            if phase != "g" and sub.name in NASA_CHECKS:
                others.append(("NASA", *self.nasa_values(NASA_CHECKS[sub.name])))
            if (sub.fluid and source not in ("CoolProp", None) and phase != "g"
                    and sub.gas not in ("CoolProp", None)):
                hf_g, s_g, _ = self.values(sub, "g")
                dh, ds = self.residual(sub.fluid, T0)
                others.append(("gas + CoolProp", hf_g + dh,
                               None if s_g is None else s_g + ds))
            for label, hf_o, s_o in others:
                ds = "" if s is None or s_o is None else f", s {s_o - s:+.2f} J/(mol K)"
                out.append(f"{sub.name} {phase} ({used}): {label} h_f "
                           f"{hf_o - hf:+.0f} J/mol{ds}")
        return out


FORMATION_HEADER = """\
# name: Formation
# caption: Enthalpy of formation, Gibbs function of formation, and absolute entropy at 25 degC and 1 bar
# source: NASA Glenn thermodynamic database (McBride, Zehe and Gordon, NASA/TP-2002-211556) as distributed with NASA CEA (github.com/nasa/cea, commit {commit}; copyright 2025 United States Government as represented by the Administrator of NASA, Apache License 2.0); NIST Chemistry WebBook (SRD 69); CoolProp reference equations of state; for gasoline, diesel and natural gas, US EPA default formulas (40 CFR 1065.655, Table 2) and heating values (GREET 1.8d.1 via the ORNL Biomass Energy Data Book, 2011; 40 CFR 98, Tables C-1 and MM-1)
# notes: Standard state 1 bar, as in the NASA and NIST data (at 1 atm, so_molar of a gas is 0.11 kJ/kmol/K lower). Gibbs function of formation from the elements in their reference states: C as graphite, H2, O2 and N2; blank where no absolute entropy is published. Substances NASA lacks, or has only as gases, use measured values from the NIST WebBook; a phase neither source has comes from the other phase and the residual enthalpy and entropy of the liquid from CoolProp. Gasoline, diesel and natural gas are blends whose composition varies, given per carbon atom; their enthalpies of formation follow from published heating values. tools/build_combustion_tables.py lists the source of each value. Isomers share a formula; the first listed is the default.
# delimiter: ,
# interpolate: False
#----------------------------------------------------
"""

FUELS_HEADER = """\
# name: Fuels
# caption: Properties of fuels and hydrocarbons
# source: Computed from the formation table (NASA/TP-2002-211556, NIST WebBook and US EPA data) and CoolProp reference equations of state; NASA CEA thermo.inp at commit {commit} (copyright 2025 United States Government as represented by the Administrator of NASA, Apache License 2.0)
# notes: Density and specific heat at 1 atm and 20 degC, or for propane and n-butane the saturated liquid at 20 degC, or for gasoline and diesel as published, at 60 degF; blank where CoolProp has no model of the fuel (specific heats then from NASA's fits where they cover 20 degC). Specific heats of gases are ideal-gas values. Enthalpy of vaporization at 25 degC for liquid fuels (from CoolProp, or else the difference of the gas and liquid enthalpies of formation), and at 1 atm and the normal boiling point for gaseous fuels CoolProp models. Higher and lower heating values at 25 degC for the fuel in the phase listed, with liquid and gaseous water in the products. Multiply by M for kJ/kmol. Gasoline, diesel, natural gas and the jet and rocket kerosenes are given per carbon atom; the higher heating values of gasoline, diesel and natural gas are the published ones, and their lower heating values follow from their formulas. Built by tools/build_combustion_tables.py.
# delimiter: ,
# interpolate: False
#----------------------------------------------------
"""


def _fmt(value, digits):
    if value is None:
        return ""
    text = f"{value:.{digits}f}"
    return text[1:] if re.fullmatch(r"-0\.?0*", text) else text  # no "-0"


def _composition(data, sub):
    comp = formula_composition(sub.formula)
    for source in (sub.gas, sub.condensed):
        if source in data.nasa:
            nasa = data.nasa[source].composition
            if any(abs(nasa.get(el, 0) - n) > 1e-9 for el, n in comp.items()) or set(nasa) - set(comp):
                raise ValueError(f"{sub.name}: {sub.formula} is not NASA's {source} {nasa}")
    return comp


def formation_rows(data):
    rows = []
    for sub in SUBSTANCES:
        comp = _composition(data, sub)
        for phase in sub.phases:
            hf, s, src = data.values(sub, phase)
            g = data.gibbs(hf, s, comp)
            log.debug("%-32s %-10s %s  %s", sub.name, sub.formula, phase, src)
            # J/mol is kJ/kmol, and J/(mol K) is kJ/(kmol K)
            rows.append([sub.name, sub.formula, phase, _fmt(molar_mass(comp), 3),
                         _fmt(hf, 0), _fmt(g, 0), _fmt(s, 2)])
    return rows


def _nasa_cp(data, source, T):
    sp = data.nasa.get(source)
    return sp.cp(T) if sp is not None and sp.covers(T) else None


def fuel_rows(data):
    co2 = data.nasa_values("CO2")[0]
    h2o_g = data.nasa_values("H2O")[0]
    h2o_l = data.nasa_values("H2O(L)")[0]
    rows = []
    for sub in SUBSTANCES:
        phase = sub.fuel
        if phase is None:
            continue
        comp = _composition(data, sub)
        hf = data.values(sub, phase)[0]
        M = molar_mass(comp)
        x, y = comp.get("C", 0), comp.get("H", 0)
        hhv = (hf - x * co2 - y / 2 * h2o_l) / M  # J/g = kJ/kg
        lhv = (hf - x * co2 - y / 2 * h2o_g) / M
        density = h_fg = c_p = None
        if phase == "g":
            cp = _nasa_cp(data, sub.gas, T20)
            if cp is None and sub.fluid:
                cp = CP.PropsSI("CP0MOLAR", "T", T20, "P", ATM, sub.fluid)
            c_p = None if cp is None else cp / M
            if sub.fluid:  # at 1 atm and the normal boiling point
                state = CP.AbstractState("HEOS", sub.fluid)
                state.update(CP.PQ_INPUTS, ATM, 1)
                hv = state.hmass()
                state.update(CP.PQ_INPUTS, ATM, 0)
                h_fg = (hv - state.hmass()) / 1e3
        elif phase == "l" and sub.fluid:
            state = CP.AbstractState("HEOS", sub.fluid)
            state.update(CP.QT_INPUTS, 0, T20)
            if state.p() < ATM:
                state.update(CP.PT_INPUTS, ATM, T20)
            density, c_p = state.rhomass() / 1e3, state.cpmass() / 1e3
            state.update(CP.QT_INPUTS, 1, T0)
            hv = state.hmass()
            state.update(CP.QT_INPUTS, 0, T0)
            h_fg = (hv - state.hmass()) / 1e3
        else:
            cp = _nasa_cp(data, sub.condensed, T20)
            c_p = None if cp is None else cp / M
            if phase == "l" and sub.gas:
                h_fg = (data.values(sub, "g")[0] - hf) / M
            density = BLENDS.get(sub.name, {}).get("density")
        rows.append([sub.name, phase, sub.formula, _fmt(M, 3), _fmt(density, 3),
                     _fmt(h_fg, 0), _fmt(c_p, 3), _fmt(hhv, 0), _fmt(lhv, 0)])
    return rows


# Ideal-gas tables: the gases among combustion products and their
# dissociation products, and the fuels that are gases at 25 degC and 1 atm,
# each named as in the formation table and built from NASA's fits.
PRODUCT_GASES = ["Nitrogen", "Oxygen", "Argon", "Carbon dioxide", "Carbon monoxide",
                 "Hydrogen", "Water", "Atomic oxygen", "Hydroxyl", "Atomic hydrogen",
                 "Atomic nitrogen", "Nitric oxide", "Nitrogen dioxide", "Nitrous oxide"]
LPG = ["Propane", "n-Butane"]  # gases, though the fuels table lists the liquids
# Dry air as NASA defines it (Gordon 1982), by mole fraction. This mixture
# reproduces NASA's own Air entry, entropy of mixing included, and reaches
# down to 200 K, where that entry starts at 300 K.
AIR = {"N2": 0.78084, "O2": 0.209476, "Ar": 0.009365, "CO2": 0.000319}
# The textbook's dissociation reactions, to check the ln Kf table against.
REACTIONS = ["H2<->2H", "O2<->2O", "N2<->2N", "H2O<->H2+1/2O2",
             "H2O<->1/2H2+OH", "CO2<->CO+1/2O2", "1/2N2+1/2O2<->NO"]
# 10 K steps to 1000 K, 20 K to 3000 K and 50 K to 6000 K, and 25 degC itself.
T_GRID = ([200 + 10 * k for k in range(10)] + [T0]
          + [300 + 10 * k for k in range(70)]
          + [1000 + 20 * k for k in range(100)]
          + [3000 + 50 * k for k in range(61)])


def ideal_gases(nasa):
    """The substances that get ideal-gas tables, in the formation table's order."""
    return [sub for sub in SUBSTANCES
            if sub.gas in nasa and nasa[sub.gas].fits
            and (sub.name in PRODUCT_GASES or sub.name in LPG or sub.fuel == "g")]


def grid(*species):
    """The points of T_GRID that every species' fits cover. 25 degC counts
    for a fit from 300 K: NASA evaluates its enthalpies of formation there."""
    return [T for T in T_GRID
            if all(any(lo - 2 <= T <= hi for lo, hi, _, _ in sp.fits) for sp in species)]


def sensible(sp, T):
    """h(T) - h(0 K) of a NASA species in J/mol: the textbook tables' zero."""
    return sp.h(T) - sp.h(T0) + sp.dh0


def gibbs(sp, T):
    """g = h - T s at 1 bar, J/mol, with h on the formation basis."""
    return sp.h(T) - T * sp.s(T)


class Air:
    """Dry air as an ideal-gas mixture of NASA's species, per mole."""

    def __init__(self, nasa):
        self.parts = [(y, nasa[name]) for name, y in AIR.items()]
        self.molar_mass = sum(y * sp.molar_mass for y, sp in self.parts)
        self.mixing = -R * sum(y * math.log(y) for y, _ in self.parts)

    def sensible(self, T):
        return sum(y * sensible(sp, T) for y, sp in self.parts)

    def s(self, T):
        return sum(y * sp.s(T) for y, sp in self.parts) + self.mixing

    def cp(self, T):
        return sum(y * sp.cp(T) for y, sp in self.parts)


def ideal_gas_rows(sp):
    rows = []
    for T in grid(sp):
        h = sensible(sp, T)  # J/mol is kJ/kmol
        rows.append([f"{T:g}", _fmt(h, 1), _fmt(h - R * T, 1),
                     _fmt(sp.s(T), 3), _fmt(sp.cp(T), 3)])
    return rows


def air_rows(air):
    M = air.molar_mass  # J/mol over g/mol is kJ/kg
    rows = []
    for T in T_GRID:
        h, s, cp = air.sensible(T), air.s(T), air.cp(T)
        p_r = math.exp((s - air.s(T0)) / R)
        rows.append([f"{T:g}", _fmt(h / M, 2), _fmt((h - R * T) / M, 2),
                     _fmt(s / M, 5), f"{p_r:.6g}", f"{T / T0 / p_r:.6g}",
                     _fmt(cp / M, 4), _fmt((cp - R) / M, 4), _fmt(cp / (cp - R), 4)])
    return rows


def element_refs(nasa, sub):
    """(moles, NASA species) of the elements that form one mole of sub."""
    return [(n * ELEMENT_REF[el][1], nasa[ELEMENT_REF[el][0]])
            for el, n in formula_composition(sub.formula).items()]


def ln_kf(sp, refs, T):
    """ln Kf at T for a 1 bar standard state: the gas formed from its
    elements in their reference states."""
    return -(gibbs(sp, T) - sum(n * gibbs(ref, T) for n, ref in refs)) / (R * T)


def kf_rows(nasa, subs):
    rows = []
    for sub in subs:
        sp, refs = nasa[sub.gas], element_refs(nasa, sub)
        for T in grid(sp, *(ref for _, ref in refs)):
            rows.append([sub.name, sub.formula, f"{T:g}", _fmt(ln_kf(sp, refs, T), 3)])
    return rows


def parse_reaction(text):
    """{species: coefficient}, products positive: {'H2O': -1, 'H2': 1, 'O2': 0.5}."""
    reactants, products = text.split("<->")
    nu = {}
    for sign, side in ((-1, reactants), (1, products)):
        for term in side.split("+"):
            count, species = re.fullmatch(r"(\d+(?:/\d+)?)?([A-Z]\w*)", term).groups()
            num, _, den = (count or "1").partition("/")
            nu[species] = nu.get(species, 0) + sign * int(num) / int(den or 1)
    return nu


def ln_kp(nasa, reaction, T):
    """ln Kp at T for a 1 bar standard state: -(sum of nu g°)/(R T)."""
    return -sum(n * gibbs(nasa[sp], T) for sp, n in parse_reaction(reaction).items()) / (R * T)


def nasa9_rows(nasa, subs):
    return [[sub.name, sub.formula, f"{lo:g}", f"{hi:g}", *(repr(c) for c in (*a, *b))]
            for sub in subs for lo, hi, a, b in nasa[sub.gas].fits]


def interpolation_error(f, grid):
    """Largest difference between f and straight lines between grid points."""
    return max(abs((f(a) + f(b)) / 2 - f((a + b) / 2)) for a, b in zip(grid, grid[1:]))


NASA_SOURCE = "NASA Glenn thermodynamic database (McBride, Zehe and Gordon, NASA/TP-2002-211556) as distributed with NASA CEA (github.com/nasa/cea, commit {commit}; copyright 2025 United States Government as represented by the Administrator of NASA, Apache License 2.0)"

IDEAL_GAS_HEADER = """\
# name: {name}
# caption: Ideal-gas properties of {caption}, {formula}
# source: """ + NASA_SOURCE + """
# notes: From {T_low:g} to {T_high:g} K. Enthalpy and internal energy are zero at 0 K, as in textbook ideal-gas tables: h_molar is NASA's H(T) - H(298.15 K) plus H(298.15 K) - H(0). For the enthalpy of formation basis, add ho_f_molar from the formation table and subtract h_molar at 298.15 K. so_molar is the absolute entropy at 1 bar, as in the formation table (at 1 atm it is 0.11 kJ/kmol/K lower); at pressure p, or partial pressure p in a mixture, s = so_molar - R_u ln(p/1 bar). Straight lines between rows stay within {dh:.1f} kJ/kmol of NASA's fits for h and within {ds:.3f} kJ/kmol/K for s. Built by tools/build_combustion_tables.py.
# delimiter: ,
# interpolate: True
#----------------------------------------------------
"""

AIR_HEADER = """\
# name: Air
# caption: Ideal-gas properties of air
# source: """ + NASA_SOURCE + """
# notes: Dry air as NASA defines it, an ideal-gas mixture with mole fractions N2 0.78084, O2 0.209476, Ar 0.009365 and CO2 0.000319 (Gordon 1982); M = {M:.4f} kg/kmol. h and u are zero at 0 K. so is the absolute entropy at 1 bar, entropy of mixing included, as in NASA's own entry for air; at pressure p, s = so - R ln(p/1 bar). p_r and v_r are the relative pressure and relative specific volume, both 1 at 25 degC: along an isentrope p2/p1 = p_r2/p_r1 and v2/v1 = v_r2/v_r1. c_p, c_v and gamma = c_p/c_v are ideal-gas values. Built by tools/build_combustion_tables.py.
# delimiter: ,
# interpolate: True
#----------------------------------------------------
"""

KP_HEADER = """\
# name: Kp
# caption: Natural logarithms of the equilibrium constants of formation of ideal gases, which give the equilibrium constant Kp of any reaction among them
# source: Computed from the """ + NASA_SOURCE + """
# notes: ln_Kf is ln Kf for forming one mole of the gas from its elements in their reference states (C as graphite; H2, O2, N2 and Ar gases) at standard pressure p0 = 1 bar: ln Kf = -(g - sum of the elements' g)/(R_u T), with Gibbs functions at 1 bar from NASA's fits. It is 0 for the reference gases. For a reaction nu_A A + nu_B B <-> nu_C C + nu_D D, ln Kp = nu_C ln Kf_C + nu_D ln Kf_D - nu_A ln Kf_A - nu_B ln Kf_B, where Kp = (p_C/p0)^nu_C (p_D/p0)^nu_D / ((p_A/p0)^nu_A (p_B/p0)^nu_B) with partial pressures p. With pressures in atm instead, subtract (nu_C + nu_D - nu_A - nu_B) ln(1.01325) from ln Kp. Compounds of carbon start at 298.15 K, where NASA's fit for graphite starts. Straight lines between rows give the ln Kp of the textbook's dissociation reactions within 0.02 above 1000 K, and within 0.35 below it, where ln Kp changes fastest; kilojoule.reactions computes ln Kp from the fits themselves. Built by tools/build_combustion_tables.py.
# delimiter: ,
# interpolate: True
#----------------------------------------------------
"""

NASA9_HEADER = """\
# name: NASA 9-coefficient fits
# caption: Ideal-gas fits of the gases in the ideal_gas tables, for kilojoule.reactions
# source: """ + NASA_SOURCE + """
# notes: One row per temperature interval, T_low to T_high in K. With R = 8.314472 J/(mol K): c_p/R = a1/T^2 + a2/T + a3 + a4 T + a5 T^2 + a6 T^3 + a7 T^4; h/(R T) = -a1/T^2 + a2 ln(T)/T + a3 + a4 T/2 + a5 T^2/3 + a6 T^3/4 + a7 T^4/5 + b1/T, including the enthalpy of formation at 298.15 K; s/R = -a1/(2 T^2) - a2/T + a3 ln(T) + a4 T + a5 T^2/2 + a6 T^3/3 + a7 T^4/4 + b2, at 1 bar. A fit from 300 K applies at 298.15 K too. Built by tools/build_combustion_tables.py.
"""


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
    names = [sub.name for sub in SUBSTANCES]
    if len(set(names)) != len(names):
        raise ValueError("two substances share a name")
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
    gases = out / "ideal_gas"
    gases.mkdir(exist_ok=True)
    for old in gases.glob("*.csv"):
        old.unlink()
    subs = ideal_gases(data.nasa)
    for sub in subs:
        sp = data.nasa[sub.gas]
        rows = ideal_gas_rows(sp)
        # J/mol is kJ/kmol; rounded up to the digits the header shows
        dh = math.ceil(10 * interpolation_error(sp.h, grid(sp))) / 10
        ds = math.ceil(1000 * interpolation_error(sp.s, grid(sp))) / 1000
        caption = "water vapor" if sub.name == "Water" else sub.name.lower()
        write_table(
            gases / f"{sub.name}.csv",
            IDEAL_GAS_HEADER.format(name=sub.name, caption=caption, formula=sub.formula,
                                    T_low=float(rows[0][0]), T_high=float(rows[-1][0]),
                                    dh=dh, ds=ds, commit=CEA_COMMIT[:7]),
            ["T", "h_molar", "u_molar", "so_molar", "c_p_molar"],
            ["K", "kJ/kmol", "kJ/kmol", "kJ/kmol/K", "kJ/kmol/K"],
            rows,
        )
        log.debug("%s: interpolation within %.1f J/mol in h, %.3f J/(mol K) in s",
                  sub.name, dh, ds)
    air = Air(data.nasa)
    write_table(
        gases / "air.csv", AIR_HEADER.format(M=air.molar_mass, commit=CEA_COMMIT[:7]),
        ["T", "h", "u", "so", "p_r", "v_r", "c_p", "c_v", "gamma"],
        ["K", "kJ/kg", "kJ/kg", "kJ/kg/K", "dimensionless", "dimensionless",
         "kJ/kg/K", "kJ/kg/K", "dimensionless"],
        air_rows(air),
    )
    nasa_air = data.nasa["Air"]
    log.info("check air: mixture against NASA's Air entry, 300 to 6000 K: h %+.3f J/mol, "
             "s %+.4f J/(mol K) at most", *(
                 max((f(T) - g(T) for T in T_GRID if T >= 300), key=abs) for f, g in (
                     (air.sensible, lambda T: nasa_air.h(T) - nasa_air.h(T0) + nasa_air.dh0),
                     (air.s, nasa_air.s))))
    write_table(
        out / "Kp.csv", KP_HEADER.format(commit=CEA_COMMIT[:7]),
        ["species", "formula", "T", "ln_Kf"], ["None", "None", "K", "dimensionless"],
        kf_rows(data.nasa, subs),
    )
    by_formula = {sub.formula: sub for sub in subs}
    for reaction in REACTIONS:
        nu = parse_reaction(reaction)
        refs = {f: element_refs(data.nasa, by_formula[f]) for f in nu}
        span = grid(*(data.nasa[f] for f in nu), *(r for f in nu for _, r in refs[f]))
        gap = max(abs(ln_kp(data.nasa, reaction, T) - sum(
            n * ln_kf(data.nasa[f], refs[f], T) for f, n in nu.items())) for T in span)
        error = [interpolation_error(lambda T: ln_kp(data.nasa, reaction, T), g)
                 for g in (T_GRID, [T for T in T_GRID if T >= 1000])]
        log.info("check %s: sum of ln Kf within %.1e of ln Kp; lines between rows "
                 "within %.4f (%.4f above 1000 K)", reaction, gap, *error)
    with open(out / "nasa9.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write(NASA9_HEADER.format(commit=CEA_COMMIT[:7]))
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["species", "formula", "T_low", "T_high",
                         "a1", "a2", "a3", "a4", "a5", "a6", "a7", "b1", "b2"])
        writer.writerows(nasa9_rows(data.nasa, subs))
    log.info("wrote %s (%d gases)", out / "nasa9.csv", len(subs))
    seen = set()
    for sub in SUBSTANCES:
        for line in data.checks(sub):
            if line not in seen:
                seen.add(line)
                log.info("check %s", line)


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
