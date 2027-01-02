"""
    build_mechanical
    ~~~~~~~~~~~~~~~~
    Build ``kilojoule/solid_data/mechanical.json``, the elastic constants and
    strengths of ``kilojoule.solid``'s materials at room temperature, from
    ``tools/solid_sources/mechanical.csv``.

    Usage::

        python tools/build_mechanical.py [--check]

    The CSV is a transcription in each source's own units:

    - MIL-HDBK-5J: E and G in 1000 ksi, strengths in ksi, one product form of
      each alloy. Where its table gives the grain directions L and LT, the
      lower one is copied. A-basis and S-basis values are minimums for design.
    - NIST NCSTAR 1-3D: E and G in GPa, and the minimum yield strength that
      ASTM A36 specifies, in ksi.
    - Wood Handbook, chapter 5: E in MPa, strengths in kPa, averages of small
      clear specimens at 12 % moisture.

    ``--check`` says whether the JSON file is current and writes nothing.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "solid_sources" / "mechanical.csv"
OUT = HERE.parent / "kilojoule" / "solid_data" / "mechanical.json"

KSI = 6.894757293168361  # MPa
#: source: (MPa in a unit of E and G, MPa in a unit of strength)
UNITS = {"MILHDBK5J": (1000*KSI, KSI), "Luecke2005": (1000.0, KSI), "Senalik2021": (1.0, 0.001)}
#: what each basis means, in the words ``.source`` gives
BASIS = {
    "A": "minimum for design (A-basis: at least 99 % of the material is stronger, with 95 % confidence)",
    "S": "minimum for design (S-basis: the minimum its specification guarantees)",
    "specified": "the minimum its specification asks for",
    "elastic": "",
    "average": "average of small clear specimens at 12 % moisture, not a minimum; lumber with knots is weaker",
}


def read(path=SOURCE):
    """The transcription's rows, as dicts of text"""
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(line for line in file if not line.startswith("#")))


def record(row):
    """A material's record: its values in MPa"""
    modulus, strength = UNITS[row["source"]]
    found = {"source": row["source"], "where": row["where"], "product": row["product"],
             "basis": row["basis"], "meaning": BASIS[row["basis"]]}
    for name in ("E", "G", "nu", "S_y", "S_ut", "S_us", "S_r", "S_c"):
        if row[name]:
            factor = modulus if name in ("E", "G") else 1.0 if name == "nu" else strength
            found[name] = float(f"{float(row[name])*factor:.12g}")
    return found


def build():
    """The file's text"""
    data = {"about": "Elastic constants and strengths at room temperature, in MPa. Built by "
                     "tools/build_mechanical.py from tools/solid_sources/mechanical.csv: change that, not this.",
            "materials": {row["material"]: record(row) for row in read()}}
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    parser.add_argument("--check", action="store_true", help="only say whether the file is current")
    args = parser.parse_args(argv)
    text = build()
    if args.check:
        current = OUT.is_file() and OUT.read_text(encoding="utf-8") == text
        print("mechanical.json is current" if current else "mechanical.json is out of date: run this tool")
        return 0 if current else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{OUT.name}: {len(json.loads(text)['materials'])} materials")
    return 0


if __name__ == "__main__":
    sys.exit(main())
