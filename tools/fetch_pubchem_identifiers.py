# /// script
# requires-python = ">=3.14"
# dependencies = ["coolprop>=6.6"]
# ///
"""
    fetch_pubchem_identifiers
    ~~~~~~~~~~~~~~~~~~~~~~~~~
    Look up the CAS number, InChI and InChIKey of each named substance in
    kiloJoule's registry that CoolProp has no identifiers for, in PubChem
    (National Library of Medicine), and write them to
    ``tools/substance_sources/pubchem_identifiers.csv``, which
    ``build_substances.py`` reads.

    Usage::

        uv run tools/fetch_pubchem_identifiers.py [--thermo thermo.inp] [--only NAME ...]

    Each substance is looked up by its query in ``PUBCHEM_QUERIES`` (a
    name, or ``CID n``), else by its name, else by its synonyms, through
    PubChem's PUG REST service. The CAS number is the one most of the
    sources in PubChem's CAS section give, with CAS Common Chemistry
    breaking a tie; a number needs a valid check digit. A result whose
    InChI formula isn't the substance's formula is refused, and the
    substance is left out with a warning, to be given a query in
    ``PUBCHEM_QUERIES``.
"""

import argparse
import csv
import json
import logging
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import build_substances as bs

log = logging.getLogger("fetch_pubchem_identifiers")

API = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
# CAS numbers PubChem's sources get wrong, from the NIST Chemistry WebBook
CAS = {"atomic hydrogen": "12385-13-6"}
HEADER = """\
# name: PubChem identifiers
# source: PubChem (National Library of Medicine, pubchem.ncbi.nlm.nih.gov), PUG REST, fetched {date}
# notes: CAS number, InChI and InChIKey of the registry's named substances that CoolProp lacks; query is what was looked up. Written by tools/fetch_pubchem_identifiers.py.
"""


def _get(url):
    time.sleep(0.25)  # PubChem asks for at most 5 requests a second
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def _valid_cas(text):
    match = re.fullmatch(r"(\d{2,7})-(\d\d)-(\d)", text)
    if not match:
        return False
    digits = (match.group(1) + match.group(2))[::-1]
    return sum((i + 1) * int(d) for i, d in enumerate(digits)) % 10 == int(match.group(3))


def _cas(cid):
    """The CAS number most of PubChem's sources give for a compound"""
    data = _get(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
                "?heading=CAS")
    if not data:
        return ""
    sources = {r["ReferenceNumber"]: r["SourceName"] for r in data["Record"].get("Reference", [])}
    votes = {}

    def walk(node):
        if isinstance(node, dict):
            for info in node.get("Information", []):
                for value in info.get("Value", {}).get("StringWithMarkup", []):
                    text = value.get("String", "")
                    if _valid_cas(text):
                        count, common = votes.get(text, (0, False))
                        votes[text] = (count + 1, common or sources.get(
                            info.get("ReferenceNumber")) == "CAS Common Chemistry")
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(data)
    return max(votes, key=lambda cas: votes[cas], default="")


def lookup(query):
    """(cid, inchi, inchikey, cas) of the compound a query names, or None"""
    if query.startswith("CID "):
        path = f"cid/{query[4:]}"
    else:
        path = f"name/{urllib.parse.quote(query)}"
    data = _get(f"{API}/{path}/property/InChI,InChIKey/JSON")
    if not data:
        return None
    props = data["PropertyTable"]["Properties"][0]
    cid = props["CID"]
    return cid, props["InChI"], props["InChIKey"], _cas(cid)


def matches(sub, inchi):
    return bs.inchi_composition(inchi) == bs.composition_key(sub.composition, sub.charge)


def fetch(subs, only=None):
    rows = []
    for sub in subs:
        if not sub.curated or sub.kind != "pure" or sub.inchikey:
            continue
        if only and sub.name not in only:
            continue
        query = bs.PUBCHEM_QUERIES.get(sub.name)
        queries = [query] if query else [sub.name, *sub.synonyms]
        for query in queries:
            result = lookup(query)
            if result is None:
                continue
            cid, inchi, inchikey, cas = result
            if not matches(sub, inchi):
                log.warning("%s: PubChem's %r is %s, not %s", sub.name, query, inchi, sub.formula)
                continue
            cas = CAS.get(sub.name, cas)
            log.info("%-32s CID %-9s %-12s %s", sub.name, cid, cas, inchikey)
            rows.append({"name": sub.name, "query": query, "cid": cid, "cas": cas,
                         "inchi": inchi, "inchikey": inchikey})
            break
        else:
            log.warning("%s: not found; give Extra.pubchem a query", sub.name)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--thermo", type=Path, help="NASA's thermo.inp (default: download)")
    parser.add_argument("--only", nargs="*", help="look up only these names, keeping the rest")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.thermo:
        subs, _ = bs.assemble(args.thermo)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            thermo = Path(tmp) / "thermo.inp"
            urllib.request.urlretrieve(bs.bct.THERMO_URL, thermo)
            subs, _ = bs.assemble(thermo)
    rows = fetch(subs, args.only)
    if args.only:
        kept = {name: row for name, row in bs.read_pubchem().items() if name not in args.only}
        rows = list(kept.values()) + rows
    rows.sort(key=lambda row: row["name"].casefold())
    bs.PUBCHEM.parent.mkdir(exist_ok=True)
    with open(bs.PUBCHEM, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER.format(date=time.strftime("%Y-%m-%d")))
        writer = csv.DictWriter(f, ["name", "query", "cid", "cas", "inchi", "inchikey"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    log.info("wrote %s (%d substances)", bs.PUBCHEM, len(rows))


if __name__ == "__main__":
    main()
