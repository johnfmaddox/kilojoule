"""The reference (docs/reference/*.md) names what exists, and leaves out nothing a notebook reaches on ``kj``

The pages are written by hand: each lists its names in a table, then has autodoc write each one's
signature and docstring. So a name that's renamed or removed would only show as a warning in a docs
build, and a name that's added wouldn't show at all. These tests read the pages and check both, without
building the docs."""

import importlib
import importlib.util
import re
from pathlib import Path

import pytest

import kilojoule as kj

PAGES = sorted((Path(__file__).resolve().parent.parent / "docs" / "reference").glob("*.md"))
DIRECTIVE = re.compile(r"^\.\. (auto\w+|py:\w+):: ([\w.]+)", re.M)
MEMBERS = re.compile(r"^\.\. auto\w+:: ([\w.]+)\n   :members: ([^\n]+)", re.M)
BLOCK = re.compile(r"^```\{eval-rst\}\n(.*?)^```$", re.M | re.S)


def _blocks(page):
    return "\n".join(BLOCK.findall(page.read_text(encoding="utf-8")))


def _resolve(path):
    """The object a dotted path names: the longest module it starts with, then attributes"""
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for part in parts[i:]:
            found = getattr(found, part)
        return found
    raise ImportError(path)


def _documented():
    return [(page.name, kind, target) for page in PAGES for kind, target in DIRECTIVE.findall(_blocks(page))]


def test_there_are_pages():
    assert len(PAGES) >= 12
    assert len(_documented()) > 150


@pytest.mark.parametrize("page, kind, target", _documented(), ids=lambda value: str(value))
def test_what_a_page_documents_exists(page, kind, target):
    found = _resolve(target)
    if kind == "autofunction":
        assert callable(found)
    elif kind in ("autoclass", "autoexception"):
        assert isinstance(found, type)
    if kind == "autoexception":
        assert issubclass(found, (Exception, Warning))
    if kind.startswith("auto"):
        assert (found.__doc__ or "").strip(), f"{target} has no docstring to show"


def test_each_member_a_page_names_exists():
    missing = [f"{page.name}: {target}.{member}" for page in PAGES for target, members in MEMBERS.findall(_blocks(page))
               for member in (m.strip() for m in members.split(",")) if not hasattr(_resolve(target), member)]
    assert missing == []


def test_nothing_is_documented_twice():
    targets = [target for _, _, target in _documented()]
    assert sorted(set(targets)) == sorted(targets)


def test_every_name_on_kj_is_in_the_reference():
    """A name is there when a page documents it (``kilojoule.NAME``), or writes it in a table or a
    sentence: `` `NAME` ``, `` `kj.NAME` ``, with or without ``()`` or an argument"""
    text = "\n".join(page.read_text(encoding="utf-8") for page in PAGES)
    documented = {target.split(".")[1] for _, _, target in _documented() if target.count(".") >= 1}
    written = set(re.findall(r"`(?:kj\.)?(\w+)(?:\([^`]*\)|\[[^`]*\])?`", text))
    left_out = sorted(name for name in dir(kj) if not name.startswith("_") and name not in documented | written)
    assert left_out == []


def test_the_pages_are_in_the_references_contents():
    index = (PAGES[0].parent / "index.md").read_text(encoding="utf-8")
    for page in PAGES:
        if page.name != "index.md":
            assert f"<{page.stem}>" in index, f"{page.name} isn't in the reference's contents"
            assert f"]({page.name})" in index, f"{page.name} isn't in the reference's table of pages"


# ------------------------------------------------- how a docstring is read (docs/conf.py)

def _conf():
    spec = importlib.util.spec_from_file_location("docs_conf", PAGES[0].parent.parent / "conf.py")
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)
    return conf


def _read(hook, text):
    lines = text.split("\n")
    hook(None, "function", "name", None, None, lines)
    return "\n".join(lines)


def test_a_starred_argument_isnt_read_as_emphasis():
    conf = _conf()
    assert _read(conf._starred_arguments, ":param *known: columns\n:param **by_name: by name\n:param x: 2*x and y**2") == (
        ":param \\*known: columns\n:param \\*\\*by_name: by name\n:param x: 2*x and y**2")


@pytest.mark.parametrize("docstring, shown", [
    ("A design variable: one the optimizer picks (roadmap\nfeature 14, D29), within a range", "A design variable: one the optimizer picks, within a range"),
    ("every other column is (re)computed (D35).", "every other column is (re)computed."),
    ("its QR codes (D115-D117; needs TeX's ``qrcode`` package)", "its QR codes (needs TeX's ``qrcode`` package)"),
    ("as the check does (``kj.check_solutions``, D86)", "as the check does (``kj.check_solutions``)"),
    ("the versions (D134; default: the file's, else version A for\n    all)", "the versions (default: the file's, else version A for\n    all)"),
    # a note that starts a line of a field's text leaves the line its indentation
    (":param versions: which each copy gets\n    (D134) by default the file's", ":param versions: which each copy gets\n    by default the file's"),
    ("a problem (D128) in a bank", "a problem in a bank"),
    # words that only look like a note are left alone
    ("the coefficient (D_AB), the diameter (D) and D2", "the coefficient (D_AB), the diameter (D) and D2"),
    ("no notes here (see the roadmap for more)", "no notes here (see the roadmap for more)"),
])
def test_a_decisions_number_is_left_out_of_the_reference(docstring, shown):
    assert _read(_conf()._internal_notes, docstring) == shown
