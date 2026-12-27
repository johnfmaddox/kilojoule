# -*- coding: utf-8 -*-
"""Tests for kilojoule.references, the one way kiloJoule cites its
sources: the bibliography is well formed, every source a module or data
file cites is in it, and citations format as documented."""

import json
import re
from importlib import resources

import pytest

from kilojoule import realfluid, references, solid
from kilojoule.references import _bibliography
from kilojoule._backends import _gas_transport, _liquids
from kilojoule.references import Correlation, Reference


def test_keys_are_unique_and_follow_the_convention():
    keys = [ref.key for ref in _bibliography.REFERENCES]
    assert len(keys) == len(set(keys))
    for ref in _bibliography.REFERENCES:
        author_year = re.fullmatch(r"[A-Z][A-Za-z]*?(\d{4})[a-z]?", ref.key)
        standard = re.fullmatch(r"(ASTM|ISO|ASME|ANSI|DIN|MILHDBK)[A-Z]?\d+[A-Z]?", ref.key)
        database = re.fullmatch(r"[A-Z][A-Za-z]*", ref.key)
        assert author_year or standard or database, ref.key
        if author_year:
            assert str(ref.year).startswith(author_year.group(1)), ref.key


@pytest.mark.parametrize("ref", _bibliography.REFERENCES, ids=lambda r: r.key)
def test_each_reference_is_complete(ref):
    assert ref.title and ref.publication and ref.year
    assert ref.authors or ref.label, "an unauthored source needs a label"
    assert ref.doi or ref.url, "a reader needs somewhere to find it"
    assert ref.access, "say who can read it"
    if ref.doi:
        assert re.fullmatch(r"10\.\d{4,}/\S+", ref.doi), ref.doi
    for url in (ref.url, ref.link):
        assert not url or url.startswith("https://")


def test_every_source_cited_in_code_and_data_is_in_the_bibliography():
    known = {ref.key for ref in references.all_references()}
    path = resources.files("kilojoule").joinpath("solid_data", "solids.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    cited = set()
    for material in data["materials"]:
        for prop in ("conductivity", "specific_heat", "density", "emissivity"):
            if prop in material:
                cited.add(material[prop]["source"])
    surfaces = json.loads(path.with_name("surfaces.json").read_text(encoding="utf-8"))
    cited |= {surface["source"] for surface in surfaces["surfaces"]}
    for liquid in _liquids._liquids():
        cited |= {c.reference.key for c in liquid.correlations.values()}
    # (the papers CoolProp cites for a fluid come from CoolProp's own bibliography)
    co = realfluid.Properties("CarbonMonoxide")
    cited |= {"Bell2014"} | {c.reference.key for c in co.correlations.values()}
    cited.add(_gas_transport.correlation("Neon", "C").reference.key)
    assert cited <= known
    assert {"Powell1966", "McBride2002", "Swanson1953", "Assael2012", "Zabransky2001",
            "Touloukian1966", "Kim1975", "NISTCryogenics", "Bell2014", "Svehla1995",
            "Robie1995", "MILHDBK5J", "Banovic2005", "Shelton1934", "Glass2021", "Gross1985",
            "Yen1981", "Henninger1984", "Wade1959"} <= cited


def test_objects_expose_their_references():
    cu = solid.Properties("copper")
    assert [r.key for r in cu.references] == ["Powell1966", "McBride2002", "Swanson1953",
                                              "Touloukian1966"]
    assert all(isinstance(c, Correlation) for c in cu.correlations.values())
    assert "NSRDS-NBS 8 (1966), Table 2b, p. 16" in cu.source


def test_citations():
    assert references.cite("Assael2012", style="short") == "Assael et al. (2012)"
    assert references.cite("Holman1994", style="short") == "Holman and ten Seldam (1994)"
    assert references.cite("Powell1966", style="short") == "NSRDS-NBS 8 (1966)"
    assert references.cite("Mebelli2021a", style="short") == "Mebelli et al. (2021a)"
    assert references.cite("BergerBioucas2024", style="short") == "Berger Bioucas et al. (2024)"
    text = references.cite("Assael2012")
    assert text.startswith("M. J. Assael, I. J. Armyra, J. Brillo, S. V. Stankus, J. Wu and "
                           "W. A. Wakeham (2012). Reference Data for the Density")
    assert "J. Phys. Chem. Ref. Data 41, 033101. https://doi.org/10.1063/1.4729873" in text
    report = references.cite("NBS1925")
    assert report.startswith("NBS Circular 154 supplement (1925). Abridged Volume")
    with pytest.raises(ValueError, match="bibtex"):
        references.cite("Assael2012", style="apa")
    with pytest.raises(KeyError, match="all_references"):
        references.get("Nobody1900")


def test_bibtex():
    article = references.cite("Volk2018", style="bibtex")
    assert article.startswith("@article{Volk2018,\n")
    assert "  journal = {Exp. Fluids},\n" in article and "  pages = {75},\n" in article
    report = references.cite("Cragoe1929", style="bibtex")
    assert report.startswith("@techreport{Cragoe1929,\n")
    assert "  number = {Miscellaneous Publication 97}" in report
    assert references.cite("PubChem", style="bibtex").startswith("@misc{PubChem,")


def test_correlation_text():
    ref = Reference("Test2000", ("A. B. Author",), 2000, "Title", "J. Test.", "1", "2")
    corr = Correlation("viscosity", ref, "Eq. (2)", 250, 600, "2 %", "a note")
    assert corr.citation == "Author (2000), Eq. (2), 250 K to 600 K, uncertainty 2 %; a note"
    assert str(corr) == "viscosity: " + corr.citation
    assert Correlation("density", ref).citation == "Author (2000)"
