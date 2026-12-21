# -*- coding: utf-8 -*-
"""Tests for QuantityTable's HTML caption support (kilojoule.organization),
added so the same caption appears in both the HTML and PDF export of a
state table (see kilojoule._pdf_export.html_table_to_latex, which reads it
back out of the <caption> tag added here)."""

from kilojoule.organization import QuantityTable, default_table_caption
from kilojoule.units import Quantity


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
