"""Tests for a value's uncertainty in the tables of states and processes:
its digits' styles, and its ± (``display.table_uncertainty``), in the
notebook and in an export."""

import html
import re

import pytest

import kilojoule as kj
from kilojoule import Quantity, params
from kilojoule._params import ParameterError
from kilojoule.export import _style
from kilojoule.export._pdf import html_table_to_latex
from kilojoule.organization import ProcessTable, QuantityTable


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    yield
    params.reset(user_file=False)


def _nusselt():
    """114.86 ± 0.19 ± 29"""
    return kj.formulas.dittus_boelter(Re_D=Quantity(5.00e4, ""), Pr=Quantity(0.705, ""), process="heating")


@pytest.fixture
def table():
    made = QuantityTable({"T": "K", "p": "kPa", "mu": "Pa*s", "y": ""})
    values = {"T": {1: Quantity("573.2 ± 2.1 K"), 2: Quantity("318.16 ± 0.04 K")},
              "p": {1: Quantity("2003 ± 50 kPa"), 2: Quantity(100, "kPa")},
              "mu": {1: Quantity("1.846e-5 ± 0.018e-5 Pa*s"), 2: Quantity("9.62e-6 ± 0.31e-6 Pa*s")},
              "y": {1: _nusselt()}}
    for name, column in values.items():
        for state, value in column.items():
            made.dict[name][state] = value
    return made


def _entries(shown):
    """A table's entries by row, as they're read: no styles"""
    rows = re.findall(r"<tr>(.*?)</tr>", shown, re.S)
    plain = [[html.unescape(re.sub(r"</?span[^>]*>", "", cell)).replace("\xa0", " ")
              for cell in re.findall(r"<td>(.*?)</td>", row)] for row in rows]
    return [row for row in plain if row]


# ------------------------------------------------------------------ the ±


def test_a_table_leaves_the_plus_minus_out_unless_its_asked_for(table):
    params["display.uncertainty"] = "terms,result"  # of calculations
    assert "±" not in table.display(show=False)
    params["display.table_uncertainty"] = True
    assert "±" in table.display(show=False)
    assert "±" not in table.display(show=False, uncertainty=False)
    params["display.table_uncertainty"] = False
    assert "±" in table.display(show=False, uncertainty=True)
    with pytest.raises(ParameterError):
        params["display.table_uncertainty"] = "yes"


@pytest.mark.usefixtures("whole_last_digit")
def test_an_entry_is_rounded_where_its_plus_minus_is(table):
    first, second = _entries(table.display(show=False, uncertainty=True))
    assert first == ["573.2 ± 2.1", "2000 ± 50", "(1.846 ± 0.018)e-05", "114.86 ± 0.19 ± 29<sub>corr</sub>"]
    assert second == ["318.16 ± 0.04", "100.0", "(9.62 ± 0.31)e-06", "-"]


@pytest.mark.usefixtures("whole_last_digit")
def test_as_a_percentage(table):
    params["display.uncertainty_form"] = "relative"
    first, _ = _entries(table.display(show=False, uncertainty=True))
    assert first == ["573.2 ± 0.37 %", "2000 ± 2.5 %", "1.846e-05 ± 0.98 %",
                     "114.86 ± 0.17 % ± 25 %<sub>corr</sub>"]


def test_a_temperature_in_degrees_celsius_has_no_percentage():
    table = QuantityTable({"T": "degC"})
    table.dict["T"][1] = Quantity("45.0 ± 0.5 degC")
    params["display.uncertainty_form"] = "relative"
    assert _entries(table.display(show=False, uncertainty=True)) == [["45.0 ± 0.5"]]


def test_decimals_that_are_asked_for_are_kept(table):
    first, second = _entries(table.display(show=False, uncertainty=True, decimals={"T": 0}))
    assert first[0] == "573 ± 2.1" and second[0] == "318 ± 0.04"
    params["display.significant_figures"] = 4
    assert _entries(table.display(show=False, uncertainty=True))[0][0] == "573.2 ± 2.1"


def test_a_correlations_is_marked_as_the_setting_says(table):
    params["display.correlation_label"] = "fit"
    assert "± 29<sub>fit</sub>" in _entries(table.display(show=False, uncertainty=True))[0][-1]
    params["uncertainty.correlations"] = "combined"
    assert _entries(table.display(show=False, uncertainty=True))[0][-1] == "115 ± 29"


def test_the_processes_table_and_a_dataframes_text():
    states = QuantityTable({"T": "K"})
    processes = ProcessTable({"q": "kJ/kg"}, states=states)
    processes.dict["q"][1, 2] = Quantity("12.5 ± 1.1 kJ/kg")
    params["display.table_uncertainty"] = True
    assert _entries(processes.display(show=False))[0][0] == "12.5 ± 1.1"
    assert processes.to_pandas(formatted=True).iloc[0, 0] == "12.5 ± 1.1"
    assert processes.to_pandas(formatted=True, uncertainty=False).iloc[0, 0] == "12.5"
    assert processes.to_pandas().iloc[0, 0] == 12.5


@pytest.mark.usefixtures("whole_last_digit")
def test_a_long_entry_isnt_cut_short():
    table = QuantityTable({"y": ""})
    table.dict["y"][1] = _nusselt() * 1e-9
    entry = _entries(table.display(show=False, uncertainty=True))[0][0]
    assert entry == "(1.1486 ± 0.0019 ± 0.29<sub>corr</sub>)e-07"


# ------------------------------------------------------------- the styles


def test_underlined_digits_are_underlined_in_a_table(table):
    params["display.digit_style"] = "underline"
    shown = table.display(show=False)
    assert '1<span style="text-decoration: underline">14</span>.9' in shown and shown.count("<span") == 1
    assert r"1\underline{14}.9" in html_table_to_latex(shown)


@pytest.mark.parametrize("style, css, latex", [
    ({"color": "blue", "decoration": "bold"}, "color: blue; font-weight: bold", r"{\color{blue}\textbf{3.2}}"),
    ({"decoration": "double underline"}, "text-decoration: underline double", r"\underline{\underline{3.2}}"),
    ({"decoration": "boxed"}, "border: 1px solid", r"{\setlength{\fboxsep}{1pt}\fbox{3.2}}"),
    ({"decoration": "shaded"}, "background-color: lightgray; color: black",
     r"{\setlength{\fboxsep}{1pt}\colorbox{lightgray}{3.2}}"),
    ({"color": "#CC5F14", "size": "smaller"}, "color: #CC5F14; font-size: 60%", r"{\color[HTML]{CC5F14}{\tiny 3.2}}"),
    ({"mark": "?"}, "", "573.2"),
])
def test_each_style_in_a_table_and_in_its_pdf(table, style, css, latex):
    params["styles.uncertain_digits"] = style
    shown = table.display(show=False)
    assert (f'57<span style="{css}">3.2</span>' if css else "573.2") in shown
    assert latex in html_table_to_latex(shown)


@pytest.mark.usefixtures("whole_last_digit")
def test_the_plus_minus_is_small_and_in_its_color(table):
    shown = table.display(show=False, uncertainty=True)
    assert '<span style="color: gray; font-size: 75%">±\xa00.19</span>' in shown
    assert '<span style="color: #CC5F14; font-size: 75%">±\xa029<sub>corr</sub></span>' in shown
    latex = html_table_to_latex(shown)
    assert r"{\color{gray}{\scriptsize $\pm$~0.19}}" in latex
    assert r"{\color[HTML]{CC5F14}{\scriptsize $\pm$~29\textsubscript{corr}}}" in latex
    assert "±" not in latex and "<" not in latex


def test_a_percent_sign_in_the_pdf(table):
    params["display.uncertainty_form"] = "relative"
    assert r"0.37~\%" in html_table_to_latex(table.display(show=False, uncertainty=True))


@pytest.mark.parametrize("digits", ["matched", "fade", "underline", "plain"])
def test_an_export_in_black_has_no_styles_left(table, digits):
    params["display.digit_style"] = digits
    shown = table.display(show=False, uncertainty=True)
    made = _style.restyled(shown, _style.changes("report"))
    assert "<span" in shown and "<span" not in made and _entries(made) == _entries(shown)


def test_each_export_change_does_only_its_own_in_a_table(table):
    shown = table.display(show=False, uncertainty=True)
    black, full = (_style.restyled(shown, _style.changes(style)) for style in ("black", "full-size"))
    assert "color" not in black and black.count("font-size: 75%") == shown.count("font-size: 75%")
    assert "font-size" not in full and full.count("color: gray") == shown.count("color: gray")


def test_a_mixtures_species_rows_have_theirs():
    table = QuantityTable({"N": "kmol"})
    table.dict["N"]["P"] = Quantity("10.52 ± 0.21 kmol")
    table.dict["N"]["P", "CO2"] = Quantity("3.14 ± 0.12 kmol")
    shown = table.display(show=False, uncertainty=True)
    assert [row[0] for row in _entries(shown)] == ["10.52 ± 0.21", "3.14 ± 0.12"]
    assert '3<span style="color: gray">.14</span>' in table.display(show=False)
