"""Tests for how a number is rounded where it's shown: by the digits it's
written with, a five up, the same everywhere."""

import pytest
import sympy

import kilojoule as kj
from kilojoule import Quantity, homework, params, radiation
from kilojoule._showcalc import conversions, optimizer_views, unknowns
from kilojoule._uncertainty._digits import (
    as_text, figures_of, half_up, quantity_text, rounded, sympy_float, to_places)
from kilojoule.assignments import _key
from kilojoule.display import Calculations, numeric_to_string
from kilojoule.display._latex import complex_latex
from kilojoule.figures import qty
from kilojoule.organization import QuantityTable, _format_number
from kilojoule.rubric import _autoscore


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    params["display.digit_style"] = "plain"
    yield
    params.reset(user_file=False)


@pytest.mark.parametrize("value, given, expected", [
    (318.15, {"figures": 4}, 318.2), (318.15, {"place": -1}, 318.2), (-318.15, {"figures": 4}, -318.2),
    (318.14, {"figures": 4}, 318.1), (1.005, {"figures": 3}, 1.01), (2.675e-7, {"figures": 3}, 2.68e-7),
    (9999.5, {"figures": 4}, 10000.0), (0.0, {"figures": 4}, 0.0), (1e25, {"place": -6}, 1e25),
    (12, {"figures": 1}, 12), (318.15, {"figures": 15}, 318.15),
])
def test_a_five_rounds_up(value, given, expected):
    assert half_up(value, **given) == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1 + 2j, "text", None])
def test_what_isnt_a_decimal_number_is_left(value):
    assert half_up(value, 3) is value


def test_as_text():
    assert figures_of(318.15, 4) == ("318.2", None) and figures_of(1.0045e-7, 4) == ("1.005", -7)
    assert _format_number(318.15, 1, 4) == "318.2" and _format_number(1.8465e-5, None, 4) == "1.847e-05"
    assert _format_number(3, 1, 4) == "3.0" and _format_number(-0.04, 1, 4) == "0.0"


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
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


# ---------------------------------------------------------------- numbers left over from a calculation


@pytest.mark.parametrize("value", [318.15, 318.15000000000003, 318.1499999996873, -318.1499999996873])
def test_what_a_calculation_leaves_doesnt_decide_a_five(value):
    assert abs(half_up(value, 4)) == 318.2 and figures_of(abs(value), 4) == ("318.2", None)
    assert rounded(abs(value), 0.5, digits=1) == ("318.2", "0.5", None)
    assert half_up(value, 12) == pytest.approx(value, rel=1e-12)  # where they're asked for, all its digits are its own


def test_a_number_below_a_five_is_rounded_down():
    assert half_up(318.1499999, 4) == 318.1 and figures_of(318.1499999, 4) == ("318.1", None)


# ---------------------------------------------------------------- solutions


def _solved(source, figures=4, **names):
    unknowns.reset()
    params["display.significant_figures"] = figures
    try:
        return Calculations(namespace={"kj": kj, "Unknown": kj.Unknown, "Quantity": Quantity, **names},
                            input_string=source, solve=True).cell_output
    finally:
        unknowns.reset()


def test_a_number_in_an_expression():
    assert str(sympy_float(sympy.Float(318.15), 4)) == "318.2" and str(sympy_float(sympy.Float(-0.1), 4)) == "-0.1000"
    assert float(sympy_float(sympy.Float(0.0), 4)) == 0
    assert sympy_float(sympy.Float("1e400"), 4) == sympy.Float("1e400", 4)  # too large for a float


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_a_differential_equations_solution_is_rounded_like_the_values_in_it():
    shown = _solved('''x = kj.Variable("m")
T = Unknown("K", of=x)
k*A_c*kj.d(T, 2)/kj.d(x)**2 == h*P*(T - T_inf)
T(x_b) == T_b
kj.at(kj.d(T)/kj.d(x), x=L) == 0
T_far = T_inf
''', k=Quantity(200, "W/m/K"), h=Quantity(25, "W/m^2/K"), P=Quantity(0.04, "m"), A_c=Quantity(1e-4, "m^2"),
                    L=Quantity(0.1, "m"), x_b=Quantity(0, "m"), T_b=Quantity(373.15, "K"), T_inf=Quantity(293.15, "K"))
    assert "+ 293.2 +" in shown and "= 293.2\\ " in shown and "293.1" not in shown


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_a_numeric_solution_agrees_with_its_condition():
    shown = _solved('''t = kj.Variable("s")
T = Unknown("K", of=t)
kj.d(T)/kj.d(t) == -a*(T**4 - T_s**4)
T(t_0) == T_0
''', a=Quantity(1e-12, "1/s/K^3"), T_s=Quantity(293.15, "K"), T_0=Quantity(318.15, "K"), t_0=Quantity(100.25, "s"))
    assert "t = 100.3\\ \\mathrm{s}" in shown and "318.2\\ \\mathrm{K} &= 318.2\\ \\mathrm{K}" in shown
    assert "318.1" not in shown


def test_an_expression_of_a_variable_agrees_with_its_numbers():
    shown = _solved('''y = kj.Variable("m")
u = c*y + T_0
''', c=Quantity(30.125, "K/m"), T_0=Quantity(318.15, "K"))
    assert "30.13 y + 318.2" in shown and "318.1" not in shown


# ---------------------------------------------------------------- everywhere else a value is shown


def test_the_helpers():
    assert as_text(318.15, 4) == "318.2" and as_text(1.00025e-7, 5) == "1.0003e-07" and as_text(3, 4) == "3"
    assert as_text(float("nan"), 4) == "nan"
    assert to_places(0.125, 2) == "0.13" and to_places(100*0.0625, 1) == "6.3" and to_places(2.0, 2) == "2.00"
    assert quantity_text(Quantity(318.15, "K"), 4) == "318.2 K"
    assert quantity_text(Quantity([1.25, 2.35], "K"), 2) == "[1.3 2.4] K"
    T = Quantity(318.15, "K")
    quantity_text(T, 4)
    assert T.magnitude == 318.15  # it's shown rounded, not changed


def test_a_conversion_factor():
    assert conversions._number_latex(1.23456785, 5) == "1.234568" and conversions._number_latex(1.2345675, 5) == "1.234568"
    assert conversions._number_latex(101.325, 5) == "101.325"


def test_an_optimizers_labels():
    x = sympy.Symbol("x")
    assert optimizer_views._value_text(Quantity(318.15, "K")) == "318.2 K"
    assert optimizer_views._rounded(318.15 + 30.125*x) == sympy.Float("318.2", 4) + sympy.Float("30.13", 4)*x


def test_a_radiation_enclosures_table():
    oven = radiation.Enclosure()
    oven.surface("1", A=1.1235, epsilon=0.8125, T=500.125)
    oven.surface("2", A=1.1235, epsilon=0.5, T=300)
    oven.view_factor("1", "2", 1.0).solve()
    for table in (oven.table(), oven._repr_html_()):
        assert "1.124" in table and "0.813" in table and "500.13" in table and "300.00" in table


def test_a_figures_label():
    assert qty(Quantity(318.15, "K"), 1).startswith("318.2$") and qty(Quantity(318.15, "K")).startswith("318.15$")


def test_answers_in_homework_and_scoring():
    assert homework._as_text(Quantity(318.15, "K")) == "318.2 K" and homework._as_text(0.10125) == "0.1013"
    assert _key._figures(318.15) == "318.2" and _key._figures(1.0005e7) == "1.001\\times 10^{7}"
    assert _autoscore._value_text({"base": 318.15, "base_units": "K", "units": "K"}) == "318.2 K"


def test_an_ambiguous_temperatures_message():
    with pytest.raises(kj.units.AmbiguousTemperatureError) as raised:
        Quantity(45.0005, "degC") - Quantity(318.15, "K")
    assert "318.15 K" in "".join(raised.value.__notes__) and "45.001 °C" in "".join(raised.value.__notes__)


@pytest.mark.parametrize("value, uncertainty, figures, printed, shown", [
    (28.971, 0.4712, 4, "(28.97 ± 0.47) kW", r"\left(28.97 \pm 0.47\right)\ \mathrm{kW}"),
    (28.971, 0.4712, 5, "(28.971 ± 0.47) kW", r"\left(28.971 \pm 0.47\right)\ \mathrm{kW}"),  # two digits at most
    (28.971, 0.4712, 3, "(29 ± 0.5) kW", r"\left(29.0 \pm 0.5\right)\ \mathrm{kW}"),
    (3036.9, 60.1, 3, "(3.04e+03 ± 60) kW", r"\left(3.04 \pm 0.06\right)\times 10^{3}\ \mathrm{kW}"),
    (28.971, 0.0019, 3, "29 kW", r"29.0\ \mathrm{kW}"),  # none that would show there
])
def test_an_uncertainty_is_no_finer_than_a_value_with_its_figures_given(value, uncertainty, figures, printed, shown):
    quantity = Quantity(value, "kW", uncertainty=uncertainty)
    with params.context(display={"significant_figures": figures, "show": "SNru"}, styles={"uncertainty": None}):
        assert (str(quantity), numeric_to_string(quantity)) == (printed, shown)
    with params.context(display={"significant_figures": figures, "show": "SNru", "uncertainty_form": "relative"}):
        assert f"± {100*uncertainty/value:#.2g} %" in str(quantity)  # one in percent has its own digits
