# /// script
# requires-python = ">=3.10"
# ///
"""
    fetch_nist_srd81
    ~~~~~~~~~~~~~~~~
    Copy the measurements that :mod:`kilojoule.solid`'s building and
    insulation materials use from NIST Standard Reference Database 81,
    *Heat Transmission Properties of Insulating and Building Materials*
    (https://srdata.nist.gov/insulation/), into
    ``tools/solid_sources/nist_srd81_selected.csv``, which
    ``build_solid_tables.py`` reads.

    Usage::

        uv run tools/fetch_nist_srd81.py [--json FILE] [--out FILE] [--report]

    The database holds about 2,200 guarded-hot-plate measurements that NIST
    (NBS until 1988) made from 1932 to 1983, one record per specimen and
    mean temperature, mostly near 24 degC. NIST holds copyright in it under
    the Standard Reference Data Act, so kiloJoule doesn't redistribute it:
    this script downloads the whole database (``api/TableAllData``, in
    inch-pound units), keeps only the records each material in
    ``SELECTIONS`` names, and writes those, cited as measured values. The
    download itself is not kept. ``--json`` reads a copy saved earlier
    instead of downloading, and ``--report`` prints, for each material,
    the records chosen and the fit ``build_solid_tables.py`` would make.

    A selection names one or more of the database's materials, a band of
    bulk density, and words in a record's description that keep or drop
    it. Records with a facing, coating or film, records of wet, compressed
    or aged specimens, and records without a bulk density are dropped
    everywhere (``DROPPED``).
"""

import argparse
import csv
import datetime
import json
import logging
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("fetch_nist_srd81")

URL = "https://srdata.nist.gov/insulation/api/TableAllData"
OUT = Path(__file__).resolve().parent / "solid_sources" / "nist_srd81_selected.csv"

LB_FT3 = 0.45359237 / 0.3048**3  # kg/m^3 per lb/ft^3

# Records describing something other than the bare material, as the
# description or comments word it
DROPPED = re.compile(
    r"asphalt (coat|enclos|impregnat|integral|paper|surface)|light asphalt|asphalt-coated|foil|kraft"
    r"|facer|membrane|paper backing|vapor|film\b|paint|compress|% RH|moisture content of"
    r"|not dry|aging|poor condition|voids|sealed|refrigerant|mobile home|test houses"
    r"|calibration check|tygon", re.I)


@dataclass(frozen=True)
class Selection:
    """The records behind one kiloJoule material

    :param material: the name in kilojoule.solid
    :param srd: the database's material names to draw from
    :param rho: (low, high) bulk density in kg/m^3, inclusive
    :param keep: a pattern a record's description or comments must match
    :param drop: a pattern that drops a record, besides DROPPED
    :param forms: the database's forms (Board, Block, Loose, ...) to keep; empty for any
    :param since: the earliest year to keep
    :param ids: record IDs dropped by hand, with the reason in a comment
    """

    material: str
    srd: tuple
    rho: tuple
    keep: str = ""
    drop: str = ""
    forms: tuple = ()
    since: int = 0
    ids: tuple = ()


S = Selection
SELECTIONS = [
    # ---- insulation
    S("glass fiber batt", ("Glass Fiber Blanket",), (9, 16), since=1970),
    S("glass fiber board", ("Glass Fiber Board",), (60, 160),
      drop=r"asphalt|AE-F|roof|duct board|wall siding"),
    S("mineral wool batt", ("Rock Wool", "Mineral Wool"), (30, 130), forms=("Blanket",),
      drop=r"granulated|asphalt"),
    S("mineral wool, loose fill", ("Rock Wool",), (80, 235), forms=("Loose",)),
    S("expanded polystyrene", ("Cellular Polystyrene, Expanded", "Cellular Polystyrene"),
      (12, 31), since=1960),
    S("extruded polystyrene", ("Cellular Polystyrene, Extruded",), (28, 36), since=1966),
    S("polyurethane foam", ("Cellular Polyurethane",), (22, 45),
      drop=r"open-cell|roof|foamed in-place"),
    S("cellular glass", ("Cellular Glass",), (125, 190)),
    S("corkboard", ("Corkboard",), (85, 135), drop=r"conductimeter|felts"),
    S("perlite, loose fill", ("Perlite",), (80, 160), forms=("Loose",)),
    S("vermiculite, loose fill", ("Vermiculite",), (80, 150), forms=("Loose",)),
    S("cellulose, loose fill", ("Cellulose",), (20, 65), forms=("Loose",),
      drop=r"spray|leached"),
    S("silica aerogel", ("Silica Aerogel",), (70, 150)),
    S("ceramic fiber board", ("Ceramic Fiber",), (140, 150)),
    S("diatomaceous earth, powder", ("Diatomaceous Earth",), (150, 170), forms=("Loose",)),
    S("urea-formaldehyde foam", ("Cellular Urea-Formaldehyde",), (8, 17)),
    S("sponge rubber", ("Rubber, Sponge",), (70, 82)),
    S("insulating fiberboard", ("Fiberboard, Wood", "Fiberboard, Cane", "Fiberboard"), (200, 300),
      drop=r"asphalt|roof|sheathing|sanded"),
    # ---- building materials
    S("plywood", ("Plywood",), (520, 560)),
    S("gypsum board", ("Plaster",), (800, 830), keep=r"plaster board"),
    S("gypsum plaster, perlite aggregate", ("Plaster",), (680, 840), keep=r"perlite"),
    S("gypsum plaster, sand aggregate", ("Plaster",), (1650, 1730), keep=r"sand plaster"),
    S("concrete, sand and gravel aggregate", ("Concrete",), (2200, 2400), keep=r"gravel"),
    S("concrete, expanded shale aggregate", ("Concrete",), (1500, 1600), keep=r"expanded shale"),
    S("concrete, perlite aggregate", ("Concrete",), (440, 640), keep=r"perlite"),
    S("concrete, vermiculite aggregate", ("Concrete",), (390, 520), keep=r"vermiculite"),
    S("concrete block", ("Concrete",), (1440, 1530), keep=r"CMU"),
    S("clay tile brick", ("Brick",), (600, 800)),
    S("Ottawa sand", ("Sand, Ottawa Silica",), (1550, 1650)),
    S("asphalt", ("Asphalt",), (960, 990), keep=r"pure asphalt"),
    S("white pine", ("Wood",), (340, 350), keep=r"white pine"),
    S("mahogany", ("Wood",), (490, 510), keep=r"mahogany"),
    # ---- plastics and rubber
    S("acrylic", ("Acrylic Plastic", "Poly(methyl) Methacrylate"), (1170, 1200)),
    S("polyethylene", ("Polyethylene",), (920, 940)),
    S("epoxy", ("Epoxy Resin",), (1190, 1200)),
    S("silicone rubber", ("Rubber, Silicone",), (1090, 1240), keep=r"commercial|MIL-R"),
    S("natural rubber", ("Rubber, Pure Gum", "NBS Gum Rubber"), (940, 1010)),
]

FIELDS = ["material", "id", "srd material", "date", "form", "description", "density lb/ft3",
          "thickness in", "mean temperature F", "delta T F", "k Btu in/(h ft2 F)", "mode",
          "interposed", "test method"]


def year(record):
    try:
        return int(record["date"].split("/")[-1])
    except (AttributeError, ValueError):
        return 0


def text(record):
    return " ".join(record[k] or "" for k in ("description", "comments"))


def chosen(selection, records):
    """The records of one selection, sorted by ID"""
    found = []
    for r in records:
        if r["material"] not in selection.srd or r["id"] in selection.ids:
            continue
        if not (r["density"] and r["k"] and r["mean_Temp"] is not None):
            continue
        rho = r["density"] * LB_FT3
        if not selection.rho[0] <= rho <= selection.rho[1]:
            continue
        if selection.forms and r["form"] not in selection.forms:
            continue
        if year(r) < selection.since or DROPPED.search(text(r)):
            continue
        if selection.keep and not re.search(selection.keep, text(r), re.I):
            continue
        if selection.drop and re.search(selection.drop, text(r), re.I):
            continue
        found.append(r)
    return sorted(found, key=lambda r: r["id"])


def row(material, r):
    return {
        "material": material, "id": r["id"], "srd material": r["material"], "date": r["date"],
        "form": r["form"] or "", "description": re.sub(r"\s+", " ", r["description"] or "").strip(),
        "density lb/ft3": r["density"], "thickness in": r["delta_X"] or "",
        "mean temperature F": r["mean_Temp"], "delta T F": r["delta_T"] or "",
        "k Btu in/(h ft2 F)": r["k"], "mode": r["mode"] or "", "interposed": r["interposed"] or "",
        "test method": r["testMethod"] or "",
    }


def report(rows):
    """Each material's records and fit, as build_solid_tables.py makes it"""
    import build_solid_tables as build

    by_material = {}
    for r in rows:
        by_material.setdefault(r["material"], []).append(r)
    for material, rs in by_material.items():
        fit = build.srd81_fit(material, rs, build.SRD81_FIT.get(material, "line"))
        T, k = fit["T"], fit["k"]
        print(f"=== {material}: {len(rs)} records, rho {fit['rho_low']:.0f}-{fit['rho_high']:.0f} "
              f"(mean {fit['rho']:.0f}) kg/m3, {min(T) - 273.15:.1f} to {max(T) - 273.15:.1f} degC")
        coefficients = fit["coefficients"]
        slope = (f", {100 * coefficients[1] / fit['k_ref']:+.2f} %/K" if len(coefficients) > 1
                 else ", constant")
        print(f"    k(297 K) = {fit['k_ref']:.4f} W/(m K){slope}, scatter "
              f"{fit['scatter']}, range {fit['T_min']:.1f} to {fit['T_max']:.1f} K")
        for r, t, kk in zip(rs, T, k):
            print(f"    {r['id']:>5} {r['date']:>10} {float(r['density lb/ft3']) * LB_FT3:7.1f} "
                  f"{t - 273.15:6.1f} {kk:.4f}  {r['description'][:60]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", type=Path, help="a saved copy of api/TableAllData")
    parser.add_argument("--out", type=Path, default=OUT, help=f"output file (default {OUT})")
    parser.add_argument("--report", action="store_true", help="print each material's records and fit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.json:
        records = json.loads(args.json.read_text(encoding="utf-8"))
    else:
        log.info("downloading %s", URL)
        request = urllib.request.Request(URL, headers={"User-Agent": "kilojoule-tools"})
        with urllib.request.urlopen(request) as response:
            records = json.loads(response.read().decode("utf-8"))
    log.info("%d records in the database", len(records))
    names = [s.material for s in SELECTIONS]
    if len(set(names)) != len(names):
        raise ValueError("two selections have the same material")
    rows = []
    for selection in SELECTIONS:
        found = chosen(selection, records)
        if not found:
            raise ValueError(f"{selection.material}: no records match")
        rows += [row(selection.material, r) for r in found]
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        f.write("# source: R. R. Zarr et al., NIST Heat Transmission Properties of Insulating and "
                "Building Materials, NIST Standard Reference Database 81, "
                "https://srdata.nist.gov/insulation/, doi:10.18434/T4RC7M\n")
        f.write("# The database is (c) U.S. Department of Commerce (Standard Reference Data Act). "
                "Only the records kilojoule.solid uses are copied here, as cited measured values.\n")
        f.write(f"# copied by tools/fetch_nist_srd81.py on {datetime.date.today()}; "
                "do not edit by hand\n")
        f.write("# material: the kilojoule.solid material the record belongs to; units as the "
                "database's API gives them: lb/ft3, in, degF, Btu in/(h ft2 degF)\n")
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    log.info("wrote %s (%d records, %d materials)", args.out, len(rows), len(SELECTIONS))
    if args.report:
        report(rows)


if __name__ == "__main__":
    main()
