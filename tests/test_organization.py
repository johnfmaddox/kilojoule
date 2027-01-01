# -*- coding: utf-8 -*-
"""Tests for QuantityTable's HTML caption support (kilojoule.organization),
added so the same caption appears in both the HTML and PDF export of a
state table (see kilojoule.export._pdf.html_table_to_latex, which reads it
back out of the <caption> tag added here)."""

import re

import pytest

from kilojoule.organization import QuantityTable, default_table_caption
from kilojoule.units import Quantity

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits")


def _table_with_one_value():
    t = QuantityTable()
    t["1", "T"] = Quantity(300, "K")
    return t


def test_display_adds_default_caption_when_none_given():
    html = _table_with_one_value().display(show=False)
    assert f"<caption>{default_table_caption}</caption>" in html


def test_display_uses_custom_caption():
    html = _table_with_one_value().display(show=False, caption="My States")
    assert "<caption>My States</caption>" in html
    assert default_table_caption not in html


def test_display_escapes_caption_html_entities():
    html = _table_with_one_value().display(show=False, caption="A & B")
    assert "<caption>A &amp; B</caption>" in html


def test_display_suppresses_caption_when_falsy():
    html_false = _table_with_one_value().display(show=False, caption=False)
    html_empty = _table_with_one_value().display(show=False, caption="")
    assert "<caption>" not in html_false
    assert "<caption>" not in html_empty


def test_caption_is_first_child_of_table_tag():
    html = _table_with_one_value().display(show=False)
    table_pos = html.index("<table")
    table_close_pos = html.index(">", table_pos)
    caption_pos = html.index("<caption>")
    thead_pos = html.index("<thead>")
    assert table_close_pos < caption_pos < thead_pos


# -- number formatting ----------------------------------------------------

import re

from kilojoule.organization import column_decimals


def _rankine_table():
    """A few water states spanning the ranges a cycle table really has"""
    t = QuantityTable()
    for state, T, p, v, h, s in [
        ("1", 30.0, 4.246971, 0.001004, 125.733973, 0.436755),
        ("2", 30.17915, 8000.0, 0.001001, 133.750970, 0.436755),
        ("3", 500.0, 8000.0, 0.041767, 3399.491652, 6.726586),
        ("4", 30.0, 4.246971, 25.801017, 2032.496339, 6.726586),
    ]:
        t[state, "T"] = Quantity(T, "degC")
        t[state, "p"] = Quantity(p, "kPa")
        t[state, "v"] = Quantity(v, "m^3/kg")
        t[state, "h"] = Quantity(h, "kJ/kg")
        t[state, "s"] = Quantity(s, "kJ/kg/K")
    t["1", "x"] = Quantity(0, "")
    t["4", "x"] = Quantity(0.784737, "")
    return t


def _cells(html):
    return re.findall(r"<td>([^<]*)</td>", html)


def test_column_decimals_gives_smallest_value_four_sig_figs():
    assert column_decimals([125.73, 3399.49]) == 1
    assert column_decimals([0.436755, 6.726586]) == 4
    assert column_decimals([4.246971, 8000.0]) == 3
    assert column_decimals([0.001004, 25.8]) == 6
    assert column_decimals([0.0, 0.784737]) == 4


def test_column_decimals_edge_cases():
    assert column_decimals([]) == 0
    assert column_decimals([0.0, float("nan")]) == 0
    assert column_decimals([800000.0, 4247.0]) == 0
    assert column_decimals([1.8e-05]) is None  # too small: scientific


def test_display_uses_one_decimal_count_per_column():
    cells = _cells(_rankine_table().display(show=False))
    # columns: T, p, v, h, s, x
    assert cells[:6] == ["30.00", "4.247", "0.001004", "125.7", "0.4368", "0.0000"]
    assert cells[12:18] == ["500.00", "8000.000", "0.041767", "3399.5", "6.7266", "-"]
    assert cells[18:24] == ["30.00", "4.247", "25.801017", "2032.5", "6.7266", "0.7847"]


def test_display_decimals_override_by_argument_and_by_column():
    t = _rankine_table()
    cells = _cells(t.display(show=False, decimals={"T": 1}))
    assert cells[0] == "30.0" and cells[3] == "125.7"
    cells = _cells(t.display(show=False, decimals=2))
    assert cells[:4] == ["30.00", "4.25", "0.00", "125.73"]
    t.dict["h"].decimals = 2
    assert _cells(t.display(show=False))[3] == "125.73"


def test_single_row_display_matches_full_table_formatting():
    cells = _cells(_rankine_table().display(show=False, row="3", transpose=True))
    assert cells == ["500.00", "8000.000", "0.041767", "3399.5", "6.7266", "-"]
    # state IDs are strings everywhere else in the table, so an int works too
    assert _cells(_rankine_table().display(show=False, row=3, transpose=True)) == cells


def test_tiny_values_use_scientific_notation():
    t = QuantityTable()
    t.add_property("mu", units="Pa*s")
    t["1", "mu"] = Quantity(1.846e-05, "Pa*s")
    t["2", "mu"] = Quantity(8.9e-04, "Pa*s")
    assert _cells(t.display(show=False)) == ["1.846e-05", "8.900e-04"]


def test_to_pandas_still_returns_numbers_by_default():
    df = _rankine_table().to_pandas(plainstr=True)
    assert df.iloc[0, 0] == 30.0


def test_str_uses_formatted_values():
    text = str(_rankine_table())
    assert "3399.5" in text and "3399.491652" not in text


def test_table_header_units_show_substance_subscripts():
    t = QuantityTable()
    t.add_property("h", units="kJ/kg_water")
    t["1", "h"] = Quantity(146.6, "kJ/kg_water")
    columns = list(t.to_pandas().columns)
    assert columns[0] == "substance"  # state 1 is water
    assert columns[1].endswith("[kJ/kg]")  # one substance: the substance column names it
    t.add_property("omega", units="kg_water/kg_dry_air")
    t["1", "omega"] = Quantity(0.01, "kg_water/kg_dry_air")
    columns = list(t.to_pandas().columns)
    assert columns[2].endswith(r"[kg$_\mathrm{w}$/kg$_\mathrm{a}$]")  # two: kept


# -- the table API


def _water_table():
    from kilojoule import realfluid

    water = realfluid.Properties("water")
    t = QuantityTable(["T", "p", "h", "s", "x"], unit_system="kSI_C")
    t[1, "T"] = Quantity(50, "degC")
    t[1, "p"] = Quantity(100, "kPa")
    return t, water


def test_fix_takes_the_state_then_the_property_object_then_known_properties():
    import pytest

    t, water = _water_table()
    namespace = {"states": t, "water": water, "p": t.dict["p"], "h": t.dict["h"]}
    for call, written in [("states.fix(1, p, h, water)", "states.fix(1, water, p, h)"),
                          ("states.fix(water, p, h, 1)", "states.fix(1, water, p, h)")]:
        with pytest.raises(TypeError, match=r"Write it " + re.escape(written)):
            eval(call, namespace)
    with pytest.raises(TypeError, match="give a plain number by name"):
        t.fix(1, water, 0.5)
    with pytest.raises(TypeError, match="needs a property object"):
        t.fix(1)


def test_fix_says_which_properties_it_used_and_which_it_could_not_find():
    from kilojoule.organization import FixReport

    t, water = _water_table()
    report = t.fix(1, water)
    assert isinstance(report, FixReport) and report._repr_markdown_() == str(report)
    assert report.startswith("Fixing state $1$ as water from ${ T }_{ 1 }$ and ${ p }_{ 1 }$")
    assert "Not found" not in report
    t[2, "T"] = Quantity(200, "degC")
    report = t.fix(2, water)
    assert "Not found: ${ p }_{ 2 }$" in report and "(not enough known properties: T)" in report


def test_a_fix_report_starts_the_same_way_with_properties_given():
    t, water = _water_table()
    report = t.fix(2, water, p=Quantity(2, "MPa"), T=Quantity(300, "degC"))
    assert report.startswith("Fixing state $2$ as water at ${ p }_{ 2 }=")


def test_fix_recomputes_what_a_state_already_has():
    t, water = _water_table()
    t[1, "h"] = Quantity(999, "kJ/kg")
    t.fix(1, water, T=t[1, "T"], p=t[1, "p"])
    assert t[1, "h"].magnitude == pytest.approx(209.4, abs=0.1)  # replaced


def test_a_table_iterates_its_states_and_maps_its_columns():
    t, water = _water_table()
    t["2s", "T"] = Quantity(60, "degC")
    assert list(t) == ["1", "2s"] and len(t) == 2 and "2s" in t and 1 in t and 3 not in t
    assert t.columns["T"] is t.dict["T"] and list(t.columns) == ["T", "p", "h", "s", "x"]
    assert t.properties["p"] is t.dict["p"]
    with pytest.raises(KeyError):
        t.columns["mdot"]


def test_ranges_of_states_include_both_ends_by_id():
    t = QuantityTable(["T"])
    for state in ["1", "2", "2s", "3", "10"]:
        t[state, "T"] = Quantity(300, "K")
    assert [row["ID"] for row in t[1:3]] == ["1", "2", "2s", "3"]
    assert [row["ID"] for row in t["2s":]] == ["2s", "3", "10"]
    assert [row["ID"] for row in t[:2]] == ["1", "2"]
    with pytest.raises(KeyError, match="no state '4'"):
        t[1:4]
    T = t.dict["T"]
    assert T[2:3].states == ["2", "2s", "3"] and len(list(T[2:3])) == 3


def test_summary_and_check_solutions_take_a_columns_range():
    from kilojoule.display import Summary
    from kilojoule.solution_hash import str_to_sol_list

    t = QuantityTable()
    c_v = t.add_property("cv", units="kJ/kg/K")
    t[1, "cv"] = Quantity(0.718, "kJ/kg/K")
    t["2s", "cv"] = Quantity(0.72, "kJ/kg/K")
    namespace = {"states": t, "c_v": c_v}
    assert c_v[1:"2s"].names(namespace) == ["c_v[1]", "c_v['2s']"]  # the notebook's name
    assert str_to_sol_list([c_v[1:"2s"], "eta"], namespace) == ["c_v[1]", "c_v['2s']", "eta"]
    latex = str(Summary(c_v[1:"2s"], namespace=namespace, show=False))
    assert "0.718" in latex and "0.72" in latex


def test_removing_entries():
    t, water = _water_table()
    T = t.dict["T"]
    assert 1 in T and "1" in T
    del T[1]
    assert "1" not in T.dict and 1 not in T
    t[1, "p"] = None
    assert "p" not in t[1]
    t[2, "T"] = Quantity(300, "K")
    del t[2]
    assert 2 not in t


def test_a_column_iterates_its_values_in_the_tables_order():
    states = QuantityTable(properties={"T": "K", "h": "kJ/kg"})
    h = states.dict["h"]
    h[10] = 3
    h[2] = 1
    h["2s"] = 2
    states.dict["T"][1] = 300  # a state h has no value for
    assert h.states == ["2", "2s", "10"]
    assert [v.magnitude for v in h] == [1, 2, 3]
    assert [(state, v.magnitude) for state, v in h.items()] == [("2", 1), ("2s", 2), ("10", 3)]
    assert max(h) == Quantity(3, "kJ/kg")
    assert 2 in h and 1 not in h  # in asks about states, as for a pandas Series


def test_a_column_without_a_table_iterates_in_natural_order():
    from kilojoule.organization import Column

    c = Column("h", units="kJ/kg")
    c["10"] = 3
    c["2"] = 1
    assert c.states == ["2", "10"] and [v.magnitude for v in c] == [1, 3]
    assert repr(c) == "<kilojoule.Column for h>"


def test_the_old_column_class_names_are_gone():
    import kilojoule.organization as organization

    assert not hasattr(organization, "PropertyDict") and not hasattr(organization, "QuantityDict")
