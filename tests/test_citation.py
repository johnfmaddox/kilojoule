# -*- coding: utf-8 -*-
"""Tests for kilojoule.references._citation: kiloJoule's own citation, read from
CITATION.cff by kj.Sources() (feature 19)"""

import re
from pathlib import Path

import pytest

import kilojoule as kj
from kilojoule.references import _citation

ROOT = Path(__file__).resolve().parent.parent / "CITATION.cff"


def test_the_repositorys_file_is_found_and_complete():
    assert _citation.path() is not None
    cff = _citation.metadata()
    for field in ("cff-version", "message", "title", "authors", "version", "date-released",
                  "license", "repository-code"):
        assert cff.get(field), field
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", cff["date-released"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", cff["version"])


def test_the_reader_agrees_with_pyyaml():
    yaml = pytest.importorskip("yaml")
    text = ROOT.read_text(encoding="utf-8")
    loaded = yaml.safe_load(text)
    loaded = {k: str(v) if not isinstance(v, list) else v for k, v in loaded.items()}
    assert _citation.parse(text) == loaded


def test_reference():
    ref = _citation.reference()
    cff = _citation.metadata()
    year = cff["date-released"][:4]
    assert ref.key == f"Maddox{year}" and ref.year == year
    assert ref.authors == ("J. F. Maddox",)
    assert ref.title == f"kiloJoule, version {cff['version']}"
    assert ref.url == cff["repository-code"] and ref.access == "MIT License"
    assert ref.short == f"Maddox ({year})"


def test_sources_lists_kilojoule_from_the_file():
    name, version, ref, _, _ = kj.Sources().software[0]
    assert (name, version) == ("kiloJoule", kj.__version__)
    assert ref == _citation.reference()


def test_without_the_file(monkeypatch):
    monkeypatch.setattr(_citation, "path", lambda: None)
    _citation.metadata.cache_clear()
    try:
        ref = _citation.reference()
        assert ref.label == "kiloJoule" and ref.url == _citation.REPOSITORY
        assert "kiloJoule" in kj.Sources().markdown()
    finally:
        _citation.metadata.cache_clear()


def test_parse():
    text = """\
# a comment
cff-version: 1.2.0   # trailing comment
title: "A # in quotes"
authors:
  - family-names: Doe
    given-names: 'Jane Q.'
  - name: "The Lab"
keywords:
  - one
  - two
"""
    assert _citation.parse(text) == {
        "cff-version": "1.2.0", "title": "A # in quotes",
        "authors": [{"family-names": "Doe", "given-names": "Jane Q."}, {"name": "The Lab"}],
        "keywords": ["one", "two"]}
    with pytest.raises(ValueError, match="line 2"):
        _citation.parse("title: x\n  stray: y\n")
    assert _citation._initials("John F.") == "J. F."
