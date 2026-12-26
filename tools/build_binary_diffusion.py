# /// script
# requires-python = ">=3.10"
# ///
"""
    build_binary_diffusion
    ~~~~~~~~~~~~~~~~~~~~~~
    Build ``kilojoule/gas_data/binary_diffusion.csv``, the correlations
    behind ``kilojoule.diffusion``, from the tables of Marrero and Mason's
    review, copied by hand below from the scanned pages at
    https://srd.nist.gov/JPCRD/jpcrd1.pdf.

    Usage::

        python tools/build_binary_diffusion.py [--out FILE]

    The fits are

        ln(p D) = ln A + s ln T - ln[ln(phi0/T)]^2 - S/T - S2/T^2

    with p in atm, D in cm^2/s and T in K. Pairs of Table 13 have no phi0
    and leave that term out. The uncertainty groups are Figure 4's.
"""

import argparse
import csv
from pathlib import Path

# gases, 1e3 A, s, 1e-8 phi0, S, S2, lowest and highest T, uncertainty group
TABLE_12 = """
He Ne 25.41 1.509 .212 1.87 0 65 10000 I
He Ar 15.21 1.552 .410 1.71 0 77 10000 I
He Kr 10.61 1.609 1.42 -32.65 2036 77 10000 I
He Xe 7.981 1.644 4.02 -68.87 5416 169 10000 I
He H2 27.0 1.510 .0534 0 0 90 10000 II
He N2 15.8 1.524 .265 0 0 77 10000 II
He CO 15.8 1.524 .265 0 0 77 10000 II
Ne Ar 8.779 1.546 1.94 1.82 1170 90 10000 I
Ne Kr 8.520 1.555 6.73 20.4 0 112 10000 I
Ne Xe 6.747 1.584 19.0 10.1 0 169 10000 I
Ar Kr 5.346 1.556 13.0 47.3 0 169 10000 I
Ar Xe 5.000 1.563 36.8 59.9 0 169 10000 I
Ar H2 23.5 1.519 .488 39.8 0 242 10000 II
Kr Xe 2.933 1.608 128 52.7 0 169 10000 I
Kr H2 18.2 1.564 1.69 26.4 0 77 10000 II
H2 N2 15.39 1.548 .316 -2.80 1067 65 10000 I
H2 CO 15.39 1.548 .316 -2.80 1067 65 10000 II
N2 CO 4.40 1.576 1.57 -36.2 3825 78 10000 II
"""

# gases, 1e5 A, s, S, lowest and highest T, uncertainty group
TABLE_13 = """
He CH4 3.13 1.750 0 298 10000 III
He O2 4.37 1.710 0 244 10000 II
He air 3.78 1.729 0 244 10000 II
He CO2 3.31 1.720 0 200 530 II
He SF6 3.87 1.627 0 290 10000 III
Ne H2 5.95 1.731 0 90 10000 II
Ne N2 1.59 1.743 0 293 10000 III
Ne CO2 1.07 1.776 0 195 625 misc
Ar CH4 .784 1.785 0 307 10000 III
Ar N2 .904 1.752 0 244 10000 II
Ar CO .904 1.752 0 244 10000 III
Ar O2 .977 1.736 0 243 10000 III
Ar air .917 1.749 0 244 10000 III
Ar CO2 1.74 1.646 89.1 276 1800 III
Ar SF6 1.48 1.596 145.4 328 10000 III
Kr N2 .653 1.766 0 248 10000 III
Kr CO .653 1.766 0 248 10000 III
Xe H2 3.68 1.712 16.9 242 10000 III
Xe N2 .470 1.789 0 242 10000 III
H2 CH4 3.13 1.765 0 293 10000 III
H2 O2 4.17 1.732 0 252 10000 III
H2 air 3.64 1.750 0 252 10000 II
H2 CO2 3.14 1.750 11.7 200 550 II
H2 SF6 7.82 1.570 102.3 298 10000 III
CH4 N2 1.00 1.750 0 298 10000 III
CH4 O2 1.68 1.695 44.2 294 10000 III
CH4 air 1.03 1.747 0 298 10000 III
CH4 SF6 1.10 1.657 69.2 298 10000 III
N2 O2 1.13 1.724 0 285 10000 III
N2 H2O .187 2.072 0 282 373 misc
N2 CO2 3.15 1.570 113.6 288 1800 II
N2 SF6 1.66 1.590 119.4 328 10000 III
CO O2 1.13 1.724 0 285 10000 III
CO air 1.12 1.730 0 285 10000 III
CO CO2 .577 1.803 0 282 473 III
CO SF6 1.76 1.584 139.4 297 10000 III
O2 H2O .189 2.072 0 282 450 misc
O2 H2O 2.78 1.632 0 450 1070 misc
O2 CO2 1.56 1.661 61.3 287 1083 III
O2 SF6 2.65 1.522 129.0 297 10000 III
air H2O .187 2.072 0 282 450 misc
air H2O 2.75 1.632 0 450 1070 misc
air CO2 2.70 1.590 102.1 280 1800 III
air SF6 1.83 1.576 121.1 328 10000 III
H2O CO2 9.24 1.500 307.9 296 1640 misc
CO2 N2O .281 1.866 0 195 550 III
CO2 C3H8 .177 1.896 0 298 550 misc
CO2 SF6 .140 1.886 0 328 472 III
"""

GROUPS = {"I": "1 % at 300 K, 2 % at 500 K, 5 % at 1000 K",
          "II": "2 % at 300 K, 3 % at 500 K, 7 % at 1000 K",
          "III": "3 % at 300 K, 4 % at 500 K, 10 % at 1000 K"}
OTHERS = {("N2", "H2O"): "4 %", ("O2", "H2O"): "7 %", ("air", "H2O"): "5 % to 10 %", ("H2O", "CO2"): "10 % to 7 %",
          ("Ne", "CO2"): "3 % to 5 %", ("CO2", "C3H8"): "3 % to 5 %"}

HEADER = """# name: Binary diffusion coefficients of gases
# caption: Correlations for the diffusion coefficients of gas pairs at low density, for kilojoule.diffusion
# source: Marrero and Mason, Gaseous Diffusion Coefficients, J. Phys. Chem. Ref. Data 1, 3-118 (1972), doi 10.1063/1.3253094, Tables 10-13 and Figure 4, read from the scanned pages at srd.nist.gov/JPCRD/jpcrd1.pdf
# notes: ln(p D) = ln A + s ln T - ln[ln(phi0/T)]^2 - S/T - S2/T^2, with p in atm, D in cm^2/s and T in K. Table 12 pairs have phi0 (the report's phi_0/k); Table 13 pairs don't, and leave that term out (Eq. 4.3-2). For an equimolar mixture; D changes with composition by a few percent at most for most pairs. T_low to T_high in K. uncertainty is the report's estimate. Left out: isotopes and free atoms.
"""
COLUMNS = ("gas_1", "gas_2", "table", "A", "s", "phi0", "S", "S2", "T_low", "T_high", "uncertainty")
OUT = Path(__file__).resolve().parents[1] / "kilojoule" / "gas_data" / "binary_diffusion.csv"


def rows():
    """The table's rows, A and phi0 without the tables' powers of ten"""
    for line in TABLE_12.split("\n"):
        if line:
            a, b, A, s, phi0, S, S2, low, high, group = line.split()
            yield [a, b, "12", f"{float(A) * 1e-3:.6g}", s, f"{float(phi0) * 1e8:.6g}", S, S2, low, high,
                   GROUPS[group]]
    for line in TABLE_13.split("\n"):
        if line:
            a, b, A, s, S, low, high, group = line.split()
            yield [a, b, "13", f"{float(A) * 1e-5:.6g}", s, "", S, "0", low, high,
                   GROUPS.get(group) or OTHERS[a, b]]


def build(path=OUT):
    """Write the table to `path`"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(HEADER)
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    build(parser.parse_args().out)
