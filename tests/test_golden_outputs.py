"""Golden-output tests: replay recorded course notebooks and check that
they display the same LaTeX, Markdown and HTML as when they were recorded.

The recorded set lives outside the repository (it holds worked course
solutions), in ``$KILOJOULE_GOLDEN_DIR`` or ``golden-outputs`` next to the
repository; without it these tests are skipped. Routine runs replay the
core notebooks, a subset chosen to cover the most syntax per second; set
``KILOJOULE_GOLDEN=all`` to replay every recorded notebook. See
``tools/golden_outputs.py`` for recording, checking and updating it. After
a change that is meant to alter the output, re-record the affected
notebooks with ``python tools/golden_outputs.py update NAME ...``.
"""

import importlib.util
import os
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "golden_outputs.py"
_spec = importlib.util.spec_from_file_location("golden_outputs", _TOOL)
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

# the core notebooks (about a minute); KILOJOULE_GOLDEN=all replays all of them
ENTRIES = golden.load_corpus()
if os.environ.get("KILOJOULE_GOLDEN", "").lower() != "all":
    ENTRIES = [e for e in ENTRIES if e.get("core")]
_NO_CORPUS = f"no golden-output corpus in {golden.corpus_dir()}"


@pytest.fixture(scope="module")
def replays():
    """Every corpus notebook replayed once, in parallel"""
    return golden.replay_corpus(ENTRIES)


@pytest.mark.skipif(not ENTRIES, reason=_NO_CORPUS)
@pytest.mark.parametrize(
    "entry", ENTRIES or [None], ids=[e["name"] for e in ENTRIES] or ["no-corpus"]
)
def test_notebook_displays_what_was_recorded(entry, replays):
    diffs = golden.compare(entry, replays[entry["name"]])
    assert not diffs, "\n" + golden.format_diffs(entry, diffs)


def test_compare_reports_a_changed_output():
    """The comparison itself: a changed output, a new error and an
    unstable output (ignored) in a made-up entry"""
    entry = {
        "name": "made-up",
        "cells": [
            {"source": "%%kilojoule\nx = 1", "outputs": [{"kind": "display", "text/markdown": "x = 1"}], "error": None},
            {"source": "y = 2", "outputs": [], "error": None},
            {"source": "z", "outputs": [{"kind": "result", "unstable": True}], "error": None},
        ],
    }
    records = [
        {"outputs": [{"kind": "display", "text/markdown": "x = 2"}], "error": None},
        {"outputs": [], "error": {"type": "NameError", "message": "name 'q' is not defined"}},
        {"outputs": [{"kind": "result", "text/plain": "anything"}], "error": None},
    ]
    diffs = golden.compare(entry, records)
    assert [i for i, _ in diffs] == [0, 1]
    assert "-x = 1" in diffs[0][1] and "+x = 2" in diffs[0][1]
    assert "NameError" in diffs[1][1]
    assert golden.compare(entry, [records[0] | {"outputs": entry["cells"][0]["outputs"]},
                                  {"outputs": [], "error": None}, records[2]]) == []


def test_diff_of_a_long_line_shows_just_the_changed_region():
    before = r"x &= " + r" a \cdot b +" * 40 + r" c \cdot d"
    after = r"x &= " + r" a \cdot b +" * 40 + r" c \times d"
    text = golden._diff_text(before, after)
    removed = next(l for l in text.splitlines() if l.startswith("-") and not l.startswith("---"))
    added = next(l for l in text.splitlines() if l.startswith("+") and not l.startswith("+++"))
    assert r"\cdot d" in removed and r"\times d" in added
    assert removed.startswith("-…") and len(removed) < 120


def test_find_notebooks_skips_ferpa_and_names_single_files_like_folders(tmp_path):
    nb = '{"cells": [{"cell_type": "code", "source": "%%kilojoule\\nx = 1"}]}'
    root = tmp_path / "Courses"
    (root / "HW").mkdir(parents=True)
    (root / "FERPA" / "Exam").mkdir(parents=True)
    (root / "HW" / "P1.ipynb").write_text(nb)
    (root / "FERPA" / "Exam" / "Student-P1.ipynb").write_text(nb)

    from_folder = golden.find_notebooks([root])
    assert [p.name for p, _ in from_folder] == ["P1.ipynb"]
    assert golden.find_notebooks([root / "FERPA" / "Exam" / "Student-P1.ipynb"]) == []

    (path, folder_root), = from_folder
    (single, single_root), = golden.find_notebooks([root / "HW" / "P1.ipynb"], root=root)
    assert golden.entry_name(single, single_root) == golden.entry_name(path, folder_root)


def test_clean_source_drops_shell_lines_and_unknown_magics():
    assert golden.clean_source("!pip install x\n%matplotlib inline\nx = 1") == "x = 1"
    assert golden.clean_source("%%bash\necho hi") is None
    assert golden.clean_source("%%kilojoule\nx = 1").startswith("%%kilojoule")


def test_merge_runs_marks_outputs_that_differ_between_runs():
    a = [{"outputs": [{"kind": "display", "text/latex": "1"}, {"kind": "display", "text/latex": "t=1"}], "error": None}]
    b = [{"outputs": [{"kind": "display", "text/latex": "1"}, {"kind": "display", "text/latex": "t=2"}], "error": None}]
    merged = golden.merge_runs(a, b)
    assert merged[0]["outputs"][0] == {"kind": "display", "text/latex": "1"}
    assert merged[0]["outputs"][1] == {"kind": "display", "unstable": True}


def test_a_replay_finds_the_profile_in_the_notebooks_settings_file(tmp_path):
    """An entry keeps the kilojoule.toml files above its notebook, nearest
    first, and the replay puts them back, so ``kj.setup(profile=...)``
    finds the profile as it does in Jupyter"""
    course = tmp_path / "course"
    (course / "unit" / "Jupyter").mkdir(parents=True)
    (tmp_path / "kilojoule.toml").write_text("[profiles.outer]\nunits = { T = 'degF' }\n", encoding="utf-8")
    (course / "kilojoule.toml").write_text("[profiles.mine]\nunits = { T = 'degC' }\n", encoding="utf-8")
    notebook = course / "unit" / "Jupyter" / "nb.ipynb"
    found = golden.settings_files(notebook)
    assert [("mine" in text, "outer" in text) for text in found] == [(True, False), (False, True)]
    cells = ["import kilojoule as kj\nkj.setup('heat transfer', profile='mine')",
             "from IPython.display import Markdown\nMarkdown(str(kj.params['units.T']))"]
    with_settings = golden.replay(cells, [str(tmp_path)], settings=found)
    without = golden.replay(cells, [str(tmp_path)])
    assert with_settings[1]["outputs"][0]["text/markdown"] == "degC"
    assert without[1]["outputs"][0]["text/markdown"] != "degC"
