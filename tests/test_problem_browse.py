# -*- coding: utf-8 -*-
"""Tests for kj.problems.browse(): the search state with no widgets
(ProblemBrowse), the widgets on it (ProblemBrowser), and the fallback
without ipywidgets"""

import builtins
import json
import warnings

import pytest
from test_problem_bank import USED, bank, home  # noqa: F401 (fixtures)

from kilojoule import problems
from kilojoule.problems import ProblemList
from kilojoule.problems._browse import ProblemBrowse, ProblemBrowser, details, statement


def _used(bank):
    """HT-0001 used in ME321, Spring 2023 and Summer 2026"""
    file = bank / "External" / "Cylinder in Crossflow" / "problem.toml"
    file.write_text(file.read_text() + USED)
    problems.reload()


# ------------------------------------------------------- the state

def test_a_browse_finds_what_the_search_finds_and_writes_it(bank):
    state = ProblemBrowse("cylinder", kind="homework")
    assert state.found.ids() == problems.search("cylinder", kind="homework").ids() == ["HT-0003"]
    assert state.code() == 'kj.problems.search("cylinder", kind="homework")'
    state.text = ""
    assert state.code() == 'kj.problems.search(kind="homework")'


def test_with_nothing_chosen_it_lists_every_problem(bank):
    state = ProblemBrowse()
    assert state.found.ids() == ["HT-0001", "HT-0002", "HT-0003"]
    assert state.code() == "kj.problems.search()"


def test_choices_count_what_each_value_leaves(bank):
    state = ProblemBrowse()
    choices = state.choices()
    assert dict(choices["geometry"]) == {"circular cylinder": 2}
    assert dict(choices["kind"]) == {"homework": 2, "example": 1, "exam": 1}
    assert "bank" not in choices  # one bank: it wouldn't narrow
    state.choose("kind", "homework")
    # a chosen key still offers its other values, counted without the choice
    assert dict(state.choices()["kind"])["exam"] == 1
    assert state.without("kind") == 3
    state.choose("kind", None)
    assert state.chosen == {}


def test_a_bad_choice_or_term_says_what_is_wrong(bank):
    state = ProblemBrowse()
    with pytest.raises(ValueError, match="no problem has it"):
        state.choose("kind", "quiz")
    with pytest.raises(ValueError, match="can't be narrowed by 'shape'"):
        state.choose("shape", "round")
    with pytest.raises(ValueError):
        state.set_unused("someday")


def test_not_used_since_a_term_or_ever(bank):
    _used(bank)
    state = ProblemBrowse()
    assert dict(state.choices()["course"]) == {"ME321": 1}
    state.set_unused("fa23")
    assert state.found.ids() == ["HT-0002", "HT-0003"]
    assert state.code() == 'kj.problems.search().unused(since="fa23")'
    state.set_unused("fa26")
    assert state.found.ids() == ["HT-0001", "HT-0002", "HT-0003"]
    state.set_unused("Never")
    assert state.found.ids() == ["HT-0002", "HT-0003"] and state.code().endswith(".unused()")
    state.set_unused("ever")  # as on the command line
    assert state.unused == "never"
    state.clear()
    assert state.unused == "" and state.code() == "kj.problems.search()"


def test_an_assignments_problems_lines_and_minutes(bank, home):
    state = ProblemBrowse()
    assert state.assignment() == ""
    state.pick("HT-0001")
    state.pick("HT-0001")  # once
    text = state.assignment(relative_to=bank)
    assert text.splitlines() == [
        "# about 20 minutes",
        "problems:",
        "  - External/Cylinder in Crossflow/Cylinder in Crossflow.ipynb"
        "   # HT-0001 Cylinder in Crossflow"]
    state.pick("HT-0002")
    assert state.assignment(relative_to=bank).splitlines()[0] == (
        "# about 20 minutes, not counting HT-0002 (no minutes given)")
    state.unpick("HT-0001")
    assert state.assignment(relative_to=bank).splitlines()[0] == "# minutes: none given"
    state.unpick()
    assert state.picked == []


def test_a_problems_statement_and_details(bank):
    folder = bank / "Internal" / "Pipe Flow"
    nb = json.loads((folder / "Pipe Flow.ipynb").read_text())
    nb["cells"][1:1] = [
        {"cell_type": "markdown", "metadata": {},
         "source": "## Given\nWater flows in a pipe.\n\n![the pipe](figures/pipe.png)"},
        {"cell_type": "markdown", "metadata": {}, "source": "## Find\n- the pressure drop"},
        {"cell_type": "markdown", "metadata": {}, "source": "## Solution\nNot part of it."}]
    (folder / "Pipe Flow.ipynb").write_text(json.dumps(nb))
    pipe = problems.get("HT-0002")
    text = statement(pipe)
    assert text.startswith("# Pipe Flow") and "Jane Doe" not in text  # the title, not the author
    assert "Water flows in a pipe." in text and "*(figure: the pipe)*" in text
    assert "the pressure drop" in text and "Not part of it" not in text
    about = details(pipe)
    assert about.startswith("**HT-0002 · Pipe flow**") and "Pressure drop in a pipe" in about
    assert "- **Kind:** homework" in about and "- **Facets:** flow: internal" in about


# ------------------------------------------------------- the widgets

ipywidgets = pytest.importorskip("ipywidgets")


def _browser(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return ProblemBrowser(*args, **kwargs)


def test_typing_and_choosing_narrow_the_list(bank):
    browser = _browser()
    assert [v for _, v in browser.results.options] == ["HT-0001", "HT-0003", "HT-0002"]  # variant after
    assert browser.results.options[1][0].startswith("  ↳ HT-0003")
    browser.words.value = "cylinder"
    assert browser.state.found.ids() == ["HT-0001", "HT-0003"]
    kind = browser._dropdowns["kind"]
    assert kind.value == "" and kind.label.startswith("any")
    kind.value = "homework"
    assert browser.search_code.value == 'kj.problems.search("cylinder", kind="homework")'
    assert "Copy" in browser.copy_search.value
    kind.value = ""
    assert browser.state.chosen == {}


def test_a_bad_term_is_refused_with_a_message(bank):
    browser = _browser()
    browser.unused.value = "someday"
    assert browser.message.value and browser.state.unused == ""
    browser.unused.value = "never"
    assert browser.message.value == "" and browser.state.unused == "never"


def test_picking_and_adding_problems_to_an_assignment(bank):
    browser = _browser(relative_to=bank)
    assert browser.selected is problems.get("HT-0001")
    assert browser.call_code.value == 'problem = kj.problems.get("HT-0001")   # Cylinder in Crossflow'
    browser.add.click()
    browser.results.value = "HT-0002"
    browser.add.click()
    lines = browser.assignment.value.splitlines()
    assert lines[1] == "problems:" and len(lines) == 4 and "Copy" in browser.copy_assignment.value
    assert any("✓ in the assignment" in label for label, _ in browser.results.options)
    browser.remove.click()
    assert browser.state.picked == ["HT-0001"]
    browser.empty.click()
    assert browser.assignment.value == "" and browser.copy_assignment.value == ""


def test_clear_keeps_the_assignment(bank):
    browser = _browser("cylinder", kind="homework")
    browser.add.click()
    browser.clear.click()
    assert browser.words.value == "" and browser.state.chosen == {}
    assert browser.state.picked == ["HT-0003"]


def test_where_widgets_cant_show_it_shows_the_search(bank):
    bundle = _browser("pipe")._repr_mimebundle_()
    assert "application/vnd.jupyter.widget-view+json" in bundle
    assert bundle["text/markdown"].endswith('1 problem, found by `kj.problems.search("pipe")`')
    assert bundle["text/plain"] == '<ProblemBrowser: 1 problem; kj.problems.search("pipe")>'


def test_browse_gives_a_browser(bank):
    assert isinstance(problems.browse("cylinder"), ProblemBrowser)


def test_without_ipywidgets_browse_warns_and_gives_the_search(bank, monkeypatch):
    real_import = builtins.__import__

    def no_widgets(name, *args, **kwargs):
        if name == "ipywidgets":
            raise ImportError("no ipywidgets")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_widgets)
    with pytest.warns(UserWarning, match="kilojoule\\[widgets\\]"):
        found = problems.browse("cylinder", unused="never")
    assert isinstance(found, ProblemList) and found.ids() == ["HT-0001", "HT-0003"]
