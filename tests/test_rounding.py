"""Tests for how a number is rounded where it's shown: by the digits it's
written with, a five up, the same in a calculation and in a table."""

import pytest

import kilojoule as kj
from kilojoule import Quantity, params
from kilojoule._uncertainty._digits import figures_of, half_up
from kilojoule.display import Calculations, numeric_to_string
from kilojoule.display._latex import complex_latex
from kilojoule.organization import QuantityTable, _format_number


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    params["display.digit_style"] = "plain"
    yield
    params.reset(user_file=False)


@pytest.mark.parametrize("value, given, rounded", [
    (318.15, {"figures": 4}, 318.2), (318.15, {"place": -1}, 318.2), (-318.15, {"figures": 4}, -318.2),
    (318.14, {"figures": 4}, 318.1), (1.005, {"figures": 3}, 1.01), (2.675e-7, {"figures": 3}, 2.68e-7),
    (9999.5, {"figures": 4}, 10000.0), (0.0, {"figures": 4}, 0.0), (1e25, {"place": -6}, 1e25),
    (12, {"figures": 1}, 12), (318.15, {"figures": 15}, 318.15),
])
def test_a_five_rounds_up(value, given, rounded):
    assert half_up(value, **given) == rounded


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1 + 2j, "text", None])
def test_what_isnt_a_decimal_number_is_left(value):
    assert half_up(value, 3) is value


def test_as_text():
    assert figures_of(318.15, 4) == ("318.2", None) and figures_of(1.0045e-7, 4) == ("1.005", -7)
    assert _format_number(318.15, 1, 4) == "318.2" and _format_number(1.8465e-5, None, 4) == "1.847e-05"
    assert _format_number(3, 1, 4) == "3.0" and _format_number(-0.04, 1, 4) == "0.0"


@pytest.mark.parametrize("figures", ["auto", 4])
@pytest.mark.parametrize("typed", ["45.0 degC", "45 degC"])
def test_a_calculation_and_a_table_agree(figures, typed):
    params["display.significant_figures"] = figures
    T = Quantity(typed).to("K")
    table = QuantityTable({"T": "K"})
    table.dict["T"][1] = T
    assert "<td>318.2</td>" in table.display(show=False)
    shown = Calculations(namespace={"T": T}, input_string="T_2 = T + 0").cell_output
    # an exact value has five figures unless it's told otherwise
    exact = typed == "45 degC" and figures == "auto"
    assert ("318.15" if exact else "318.2") in shown and "318.1\\" not in shown
    assert str(T) == ("318.15 K" if typed == "45 degC" or figures == 4 else "318.2 K")


def test_numbers_without_units_and_arrays():
    params["display.significant_figures"] = 4
    assert numeric_to_string(318.15).strip() == "318.2"
    assert "318.2" in numeric_to_string(Quantity([318.15, 2.0], "K")) and kj.params["display.significant_figures"] == 4


def test_the_parts_of_a_complex_number_are_rounded_the_same_way():
    with params.context(display={"significant_figures": 4}):
        assert complex_latex(complex(318.15, 0.10005)) == complex_latex(complex(318.2, 0.1001))
