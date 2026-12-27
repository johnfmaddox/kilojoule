# -*- coding: utf-8 -*-
"""Tests for kj.formulas.browse(): the search state with no widgets
(Browse), the widgets on it (FormulaBrowser), and the fallback without
ipywidgets"""

import builtins
import warnings

import pytest

from kilojoule import Quantity, formulas, params
from kilojoule.formulas._browse import Browse, FormulaBrowser, _value_code, copy_button
from kilojoule.formulas._search import FormulaList
from kilojoule.formulas._sets import library


@pytest.fixture(autouse=True)
def _clean_library(monkeypatch, restore_formula_library):
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    yield
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    monkeypatch.undo()
    restore_formula_library()


# ------------------------------------------------------- the state

def test_a_browse_finds_what_the_search_finds_and_writes_it():
    state = Browse("nusselt cylinder", flow="external", Re_D=2e4)
    expected = formulas.search("nusselt cylinder", flow="external", Re_D=2e4)
    assert state.found.ids == expected.ids
    assert state.code() == 'kj.formulas.search("nusselt cylinder", flow="external", Re_D=20000)'


def test_the_code_it_writes_runs_and_finds_the_same():
    state = Browse("fin", geometry="pin fin")
    state.give("L", Quantity(2, "cm"))
    code = state.code()
    assert code.endswith('L=Quantity(2, "cm"))')
    found = eval(code, {"kj": __import__("kilojoule"), "Quantity": Quantity})
    assert found.ids == state.found.ids


def test_with_nothing_chosen_it_lists_every_formula():
    state = Browse()
    assert len(state.found) == len(formulas.search())
    assert state.code() == "kj.formulas.search()"


def test_choices_count_what_each_value_leaves():
    state = Browse("nusselt")
    flow = dict(state.choices()["flow"])
    assert flow["external"] == len(formulas.search("nusselt", flow="external"))
    state.choose("flow", "external")
    # a chosen key still offers its other values, counted without the choice
    flow = dict(state.choices()["flow"])
    assert flow["internal"] == len(formulas.search("nusselt", flow="internal"))
    assert state.without("flow") == len(formulas.search("nusselt"))
    state.choose("flow", None)
    assert "flow" not in state.applies_to


def test_a_key_that_wouldnt_narrow_gets_no_dropdown():
    state = Browse("dittus boelter")
    assert len(state.found) == 1
    assert state.choices() == {}


def test_a_bad_choice_or_value_says_what_is_wrong():
    state = Browse("nusselt")
    with pytest.raises(ValueError, match="its values are"):
        state.choose("flow", "externall")
    with pytest.raises(ValueError, match="no formula set has the applies_to key"):
        state.choose("flwo", "external")
    with pytest.raises(ValueError, match="no formula has a symbol"):
        state.give("Re_Q", 2e4)
    with pytest.raises(ValueError, match="no units"):
        state.give("Pr", Quantity(2, "cm"))
    with pytest.raises(ValueError, match="has units"):
        state.give("D", 2.0)
    state.give("D", Quantity(20, "mm"))
    assert state.given["D"] == Quantity(20, "mm")


def test_ranges_and_units_offer_what_a_value_can_narrow_by():
    state = Browse("nusselt", flow="internal")
    ranges = state.ranges()
    assert "Re_D" in ranges and "Pr" in ranges
    state.give("Re_D", 5e4)
    assert "Re_D" not in state.ranges()
    assert state.units_of("D") == "m" or state.units_of("D").endswith("meter")


def test_clear_goes_back_to_everything():
    state = Browse("nusselt", flow="external", Re_D=2e4)
    state.clear()
    assert state.code() == "kj.formulas.search()"


def test_a_formulas_own_ranges_leave_out_what_is_given():
    state = Browse("hilpert")
    names = state.ranges_of(formulas.hilpert)
    assert "Re_D" in names
    state.give("Re_D", 2e4)
    assert "Re_D" not in state.ranges_of(formulas.hilpert)


def test_a_copy_button_carries_the_code_escaped():
    button = copy_button('kj.formulas.search("fin", L=Quantity(2, "cm"))\nx = 1')
    assert button.startswith("<button") and ">Copy</button>" in button
    assert 'data-code="kj.formulas.search(&quot;fin&quot;' in button and "&#10;x = 1" in button
    assert copy_button("") == ""


def test_values_are_written_as_code():
    assert _value_code(2e4) == "20000"
    assert _value_code(Quantity(0.7, "")) == "0.7"
    assert _value_code(Quantity(2, "cm")) == 'Quantity(2, "cm")'
    assert _value_code(["internal", "external"]) == '["internal", "external"]'


# ------------------------------------------------------- the widgets

ipywidgets = pytest.importorskip("ipywidgets")


def _browser(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return FormulaBrowser(*args, **kwargs)


def test_typing_words_narrows_the_list_and_the_dropdowns():
    browser = _browser()
    everything = len(browser.results.options)
    browser.words.value = "nusselt cylinder"
    assert len(browser.results.options) == len(formulas.search("nusselt cylinder")) < everything
    assert browser.search_code.value == 'kj.formulas.search("nusselt cylinder")'
    keys = [d.description for d in browser.facets.children]
    assert "flow" in keys
    # every drop-down starts at "any"
    assert all(d.value == "" and d.label.startswith("any") for d in browser.facets.children)


def test_choosing_a_value_narrows_and_can_be_undone():
    browser = _browser("nusselt")
    flow = browser._dropdowns["flow"]
    flow.value = "external"
    assert browser.state.applies_to == {"flow": "external"}
    assert len(browser.found) == len(formulas.search("nusselt", flow="external"))
    assert 'flow="external"' in browser.code
    flow.value = ""
    assert browser.state.applies_to == {}


def test_adding_and_removing_a_value():
    browser = _browser("nusselt", flow="external")
    browser.symbol.value = "Re_D"
    browser.amount.value = "2e4"
    browser._on_add()
    assert browser.state.given == {"Re_D": 2e4}
    assert [b.description for b in browser.values.children] == ["Re_D = 20000  ✕"]
    browser.values.children[0].click()
    assert browser.state.given == {}


def test_a_value_in_the_wrong_units_is_refused_with_a_message():
    browser = _browser("nusselt")
    browser.symbol.value = "Pr"
    browser.units.value = "cm"
    browser.amount.value = "2"
    browser._on_add()
    assert browser.state.given == {}
    assert "no units" in browser.message.value
    browser.amount.value = "two"
    browser.units.value = ""
    browser._on_add()
    assert browser.message.value and browser.state.given == {}


def test_picking_a_formula_gives_a_call_to_paste():
    browser = _browser("hilpert")
    assert browser.selected is formulas.hilpert
    assert browser.call_code.value == formulas.hilpert.template()
    browser.words.value = "zzz nothing matches"
    assert browser.selected is None and browser.call_code.value == ""


def test_a_formulas_symbols_go_in_the_value_box():
    browser = _browser("hilpert")
    labels = [b.description for b in browser.its_values.children[1:]]
    assert "Re_D" in labels
    button = next(b for b in browser.its_values.children[1:] if b.description == "Re_D")
    button.click()
    assert browser.symbol.value == "Re_D" and "Re_D" in browser.message.value
    browser.amount.value = "2e4"
    browser._on_add()
    assert browser.state.given == {"Re_D": 2e4}
    assert "Re_D" not in [b.description for b in browser.its_values.children[1:]]


def test_the_code_boxes_have_copy_buttons():
    browser = _browser("hilpert")
    assert "Copy" in browser.copy_search.value and "Copy" in browser.copy_call.value
    browser.words.value = "zzz nothing matches"
    assert browser.copy_call.value == "" and browser.its_values.children == ()


def test_clear_empties_the_words_and_choices():
    browser = _browser("nusselt", flow="external")
    browser.clear.click()
    assert browser.words.value == "" and browser.state.applies_to == {}
    assert browser.search_code.value == "kj.formulas.search()"


def test_browse_gives_a_browser_and_says_what_it_finds():
    browser = formulas.browse("hilpert")
    assert isinstance(browser, FormulaBrowser)
    assert "kj.formulas.search(\"hilpert\")" in repr(browser)


def test_where_widgets_cant_show_it_shows_the_search():
    bundle = _browser("hilpert")._repr_mimebundle_()
    assert "application/vnd.jupyter.widget-view+json" in bundle
    assert bundle["text/markdown"].endswith('1 formula, found by `kj.formulas.search("hilpert")`')
    assert bundle["text/plain"].startswith("<FormulaBrowser: 1 formula;")


def test_without_ipywidgets_browse_warns_and_gives_the_search(monkeypatch):
    real_import = builtins.__import__

    def no_widgets(name, *args, **kwargs):
        if name == "ipywidgets":
            raise ImportError("no ipywidgets")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_widgets)
    with pytest.warns(UserWarning, match="kilojoule\\[widgets\\]"):
        found = formulas.browse("hilpert")
    assert isinstance(found, FormulaList) and found.ids == ["heat_transfer.hilpert"]
