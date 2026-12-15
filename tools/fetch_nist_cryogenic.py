# /// script
# requires-python = ">=3.10"
# ///
"""
    fetch_nist_cryogenic
    ~~~~~~~~~~~~~~~~~~~~
    Copy the curve fits of NIST's cryogenic material properties database
    (https://trc.nist.gov/cryogenics/materials/materialproperties.htm)
    into ``tools/solid_sources/nist_cryogenic_fits.csv``, which
    ``build_solid_tables.py`` reads.

    Usage::

        uv run tools/fetch_nist_cryogenic.py [--out FILE]

    Each material page has a table of coefficients a to i for its thermal
    conductivity and specific heat, one column per fit, with the fit's
    data range, equation range and error. The fits have the form
    log10 y = a + b x + c x^2 + ... + i x^8 with x = log10(T/K). This
    script copies every such column as printed, text for text. Fits of
    other forms (Kevlar's, with an error function) and other properties
    (expansion, Young's modulus) are not copied.
"""

import argparse
import csv
import datetime
import logging
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

log = logging.getLogger("fetch_nist_cryogenic")

SITE = "https://trc.nist.gov"
OUT = Path(__file__).resolve().parent / "solid_sources" / "nist_cryogenic_fits.csv"

# The pages copied, as linked from the database's index
PAGES = [
    "/cryogenics/materials/1100 Aluminum/1100 Aluminum_rev.htm",
    "/cryogenics/materials/3003F Aluminum/3003FAluminum_rev.htm",
    "/cryogenics/materials/5083 Aluminum/5083Aluminum_rev.htm",
    "/cryogenics/materials/6063_T5 Alulminum/6063-T5Aluminum_rev.htm",
    "/cryogenics/materials/Balsa/Balsa_rev.htm",
    "/cryogenics/materials/Beechwood_Phenolic/beechwood_rev.htm",
    "/cryogenics/materials/Beryllium/Beryllium_rev.htm",
    "/cryogenics/materials/Beryllium Copper/BerylliumCopper_rev.htm",
    "/cryogenics/materials/Brass/Brass_rev.htm",
    "/cryogenics/materials/G-10 CR Fiberglass Epoxy/G10CRFiberglassEpoxy_rev.htm",
    "/cryogenics/materials/Iconel 718/Inconel718_rev.htm",
    "/cryogenics/materials/Indium/Indium_rev.htm",
    "/cryogenics/materials/Invar(Fe-36Ni)/Invar_rev.htm",
    "/cryogenics/materials/NickelSteel/NickelSteel_Fe2.25Ni)_rev.htm",
    "/cryogenics/materials/NickelSteel/NickelSteel_Fe3.25Ni)_rev.htm",
    "/cryogenics/materials/NickelSteel/NickelSteel_Fe5.0Ni)_rev.htm",
    "/cryogenics/materials/NickelSteel/NickelSteel_Fe9.0Ni)_rev.htm",
    "/cryogenics/materials/Polyamide (Nylon)/PolyamideNylon_rev.htm",
    "/cryogenics/materials/PET/PET_rev.htm",
    "/cryogenics/materials/Polyimide Kapton/PolyimideKapton_rev.htm",
    "/cryogenics/materials/Polystyrene/polystyrenerev.html",
    "/cryogenics/materials/Polyurethane/polyurethanerev.html",
    "/cryogenics/materials/PVC/PVCrev.htm",
    "/cryogenics/materials/310 Stainless/310Stainless_rev.htm",
    "/cryogenics/materials/316Stainless/316Stainless_rev.htm",
    "/cryogenics/materials/Teflon/Teflon_rev.htm",
    "/cryogenics/materials/Ti6Al4V/Ti6Al4V_rev.htm",
    "/cryogenics/materials/Titanium/Titanium.htm",
]
COEFFICIENTS = "abcdefghi"
FIELDS = ["page", "fit", "column", "units", *COEFFICIENTS, "data range", "equation range", "error"]


class _Tables(HTMLParser):
    """Every table of a page as rows of cell text"""

    def __init__(self):
        super().__init__()
        self.tables, self._row, self._cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self._row = []
            self.tables[-1].append(self._row)
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def fits(page, text):
    """The conductivity and specific-heat columns of one page, as dicts of FIELDS"""
    parser = _Tables()
    parser.feed(text)
    found = []  # fits are numbered in page order, as two can share a heading
    for table in parser.tables:
        rows = [r for r in table if any(r)]
        if not rows or not re.search(r"Thermal Conductivity|Specific Heat", " ".join(rows[0])):
            continue
        by_label = {r[0].strip().lower(): r[1:] for r in rows[1:] if r}
        if set(COEFFICIENTS) - set(by_label):
            log.info("%s: skipping a table without coefficients a to i", page)
            continue
        error = next(v for k, v in by_label.items() if k.startswith("curve fit"))
        for j, column in enumerate(rows[0][1:]):
            found.append({
                "page": page, "fit": len(found) + 1, "column": column, "units": by_label["units"][j],
                **{c: by_label[c][j] for c in COEFFICIENTS},
                "data range": by_label["data range"][j],
                "equation range": by_label["equation range"][j], "error": error[j],
            })
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT, help=f"output file (default {OUT})")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = []
    for page in PAGES:
        url = SITE + urllib.parse.quote(page)
        log.info("fetching %s", url)
        # the site refuses urllib's default User-Agent
        request = urllib.request.Request(url, headers={"User-Agent": "kilojoule-tools"})
        with urllib.request.urlopen(request) as response:
            text = response.read().decode("latin-1")
        rows += fits(page, text)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        f.write("# source: NIST Cryogenic Technologies Group, Material Properties database, "
                "https://trc.nist.gov/cryogenics/materials/materialproperties.htm (a US "
                "Government work)\n")
        f.write(f"# copied by tools/fetch_nist_cryogenic.py on {datetime.date.today()}; "
                "do not edit by hand\n")
        f.write("# fit: the fit's number on its page, in page order; "
                "column: its heading on the page\n")
        f.write("# form: log10 y = a + b x + c x^2 + ... + i x^8, x = log10(T/K); ranges in K; "
                "error is the fit's percent error relative to the data\n")
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    log.info("wrote %s (%d fits)", args.out, len(rows))


if __name__ == "__main__":
    main()
