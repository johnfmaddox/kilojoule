"""Tests for kilojoule.settings._toml: where things are in a TOML file"""

import tomllib
from pathlib import Path

import pytest

from kilojoule.settings import _toml

ROOT = Path(__file__).resolve().parent.parent

TEXT = '''\
# a file
title = "one" # said
"a b".c = 'two'

[profiles.me]
units = { system = "kSI", T = "degC" }
list = [
    "x",  # with a comment
    [1, 2],
]
text = """
[not.a.table]
key = 1"""

[[used]]
course = "ME 325"
[[used]]
course = "ME 590"
[used.more]
n = 1979-05-27T07:32:00
'''


def values(data, path=()):
    """Every key and array item of what tomllib read, by its path"""
    if isinstance(data, dict):
        for key, value in data.items():
            yield (*path, key), value
            yield from values(value, (*path, key))
    elif isinstance(data, list):
        for n, value in enumerate(data):
            yield (*path, n), value
            yield from values(value, (*path, n))


def assert_agrees(text):
    """The places `read` gives hold what `tomllib` read"""
    data = dict(values(tomllib.loads(text)))
    entries = _toml.read(text)
    for entry in entries:
        assert entry.path in data, entry
        if entry.value:
            written = text[slice(*entry.value)]
            assert tomllib.loads(f"v = {written}")["v"] == data[entry.path], entry
    leaves = {path for path, value in data.items() if not isinstance(value, (dict, list))}
    assert leaves <= {e.path for e in entries}


def test_places_hold_what_tomllib_reads():
    assert_agrees(TEXT)
    places = {e.path: TEXT[slice(*e.key)] for e in _toml.read(TEXT)}
    assert places["title",] == "title"
    assert places["used", 1, "course"] == "course"
    assert "me" in places["profiles", "me"]


@pytest.mark.parametrize("path", sorted((ROOT / "kilojoule").rglob("*.toml"))[::40], ids=lambda p: p.name)
def test_places_in_the_librarys_own_files(path):
    assert_agrees(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("text", ["a = ", "[a", "[[a", 'a = "x', "a = [1,", "a = {b = ", "= 3", "a b = 1\nc = 2", "a = '''x", "\\", "]"])
def test_a_file_half_written_is_read(text):
    _toml.read(text)
    for offset in range(len(text) + 1):
        _toml.at(text, offset)


def test_what_cannot_be_read_does_not_hide_what_follows():
    assert ("c",) in [e.path for e in _toml.read("a b = 1\nc = 2\n")]


@pytest.mark.parametrize("text, kind, path, word", [
    ("|", "key", (), ""),
    ("ti|", "key", (), "ti"),
    ("[|", "header", (), ""),
    ("[a.b]\nke|", "key", ("a", "b"), "ke"),
    ("[a]\nk = |", "value", ("a", "k"), ""),
    ('[a]\nk = "v|', "value", ("a", "k"), "v"),
    ("k = [1, |", "value", ("k", 1), ""),
    ('k = { s = "x", t|', "key", ("k",), "t"),
    ("k = 1 # no|", "none", None, None),
])
def test_what_is_being_written(text, kind, path, word):
    place = _toml.at(text.replace("|", ""), text.index("|"))
    assert place.kind == kind
    if path is not None:
        assert (place.path, place.text) == (path, word)


def test_the_nearest_thing_to_a_path():
    entries = _toml.read(TEXT)
    assert _toml.find(entries, ("profiles", "me", "units", "T")).path == ("profiles", "me", "units", "T")
    assert _toml.find(entries, ("profiles", "me", "gone")).path == ("profiles", "me")
