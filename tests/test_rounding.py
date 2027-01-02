"""Tests for how a number is rounded where it's shown: by the digits it's
written with, a five up, the same everywhere."""

import numpy as np
import pytest
import sympy

import kilojoule as kj
from kilojoule import Quantity, _tools, homework, params, radiation
from kilojoule._showcalc import conversions, optimizer_views, unknowns
from kilojoule._uncertainty._digits import (
    _at_a_five, _fives, as_printed, as_text, figures_of, half_up, quantity_text, rounded, sympy_float, to_places)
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


@pytest.mark.parametrize("value, units, printed, shown", [
    (5576250.0, "mm**4", "5.5763×10⁶ mm⁴", r"5.5763\times 10^{6}"),  # a five and nothing after it
    (-1968749.9999999998, "mm**4", "-1.9688×10⁶ mm⁴", r"-1.9688\times 10^{6}"),  # one a calculation left just short
    (9.80665, "m/s**2", "9.8067 m/s²", "9.8067"), (123.445, "K", "123.45 K", "123.45"),
    (0.999995, "", "1", "1.0"), (1.23455e-20, "m", "1.2346×10⁻²⁰ m", r"1.2346\times 10^{-20}"),
    (1.000049999, "m", "1 m", "1.0"), (2.5, "m", "2.5 m", "2.5"), (0.0, "m", "0 m", "0.0"),  # these have no five to round
    (float("nan"), "m", "nan m", "nan"), (1.7976931348623157e308, "m", "1.7977×10³⁰⁸ m", r"1.7977\times 10^{308}"),
])
def test_a_quantity_prints_with_the_digits_a_calculation_shows(value, units, printed, shown):
    quantity = Quantity(value, units, exact=True)
    assert str(quantity) == f"{quantity}" == printed
    assert numeric_to_string(quantity).strip().startswith(shown)
    assert quantity.magnitude == value or value != value  # it's printed rounded, not changed


def test_a_whole_number_prints_with_a_five_rounded_up_too():
    assert str(Quantity(101325, "Pa")) == "1.0133×10⁵ Pa" and str(Quantity(12345, "Pa")) == "12345 Pa"


def test_a_format_that_is_asked_for_is_pythons_own():
    quantity = Quantity(5576250.0, "mm**4", exact=True)
    assert f"{quantity:.5g~P}" == "5.5762×10⁶ mm⁴" and f"{Quantity(0.125, 'm', exact=True):.2f~P}" == "0.12 m"
    assert "5576250.0" in repr(quantity)


def test_a_default_format_the_registry_was_given_is_pints(monkeypatch):
    monkeypatch.setattr(kj.units.ureg.formatter, "default_format", ".3g~P")
    assert str(Quantity(1.23456, "m", exact=True)) == "1.23 m" and str(Quantity(2.125, "m", exact=True)) == "2.12 m"


def test_an_array_prints_with_each_five_rounded_up():
    numbers = np.array([0.5, 9.80665, 5576250.0, -1968749.9999999998])
    assert str(Quantity(numbers, "kPa", exact=True)) == "[0.5 9.8067 5.5763e+06 -1.9688e+06] kPa"
    assert str(Quantity(numbers[:3], "kPa", uncertainty="1 %")) == "[0.5 9.8067 5.5763e+06] kPa"
    assert str(Quantity(np.array([[123.445, 2.0], [1, 3]]), "", exact=True)) == "[[123.45 2] [1 3]]"
    assert "101325" in str(Quantity(np.array([101325, 2]), "Pa"))  # whole numbers are written out
    long = Quantity(np.linspace(1.00015, 2.00005, 1500), "m", exact=True)  # numpy writes the ends of a long one
    assert str(long) == "[1.0002 1.0008 1.0015 ... 1.9987 1.9994 2.0001] m" and long.magnitude[-1] == 2.00005
    grid = Quantity(np.full((40, 60), 2.00005), "m", exact=True)
    assert str(grid).count("2.0001") == 6*6 and "2 " not in str(grid)


def test_a_long_array_is_looked_over_as_a_short_one_is():
    numbers = np.array([5576250.0, 123.445, 1.5, 0.0, float("nan"), float("inf"), 5e-324, 1.23455e-310, 1e5, 99999.5,
                        -1968749.9999999998, 1.000049999, 318.15] + [1.0 + 0.001*n for n in range(200)])
    for figures in (2, 4, 5, 6, 10):
        assert _fives(numbers, figures) == [at for at, x in enumerate(numbers.tolist()) if _at_a_five(x, figures)]
    assert _fives(numbers, 5)[:5] == [0, 1, 7, 9, 10] and 12 in _fives(numbers, 4)


def test_the_largest_number_stays_a_number():
    assert half_up(1.7976931348623157e308, 5) == 1.7976931348623157e308
    assert as_text(1.7976931348623157e308, 5) == "1.7977e+308"


def test_a_tools_text_agrees_with_what_is_printed():
    for value, units in ((5576250.0, "mm**4"), (-1968749.9999999998, "mm**4"), (9.80665, "m/s**2"), (101325, "Pa"),
                         (1.23455e-20, "m"), (2.5, ""), (12345.5, "kPa"), (0.0, "m"), (float("inf"), "m")):
        quantity = Quantity(value, units, exact=True)
        assert _tools.said(quantity) == _tools.shown(quantity) == str(quantity)
    assert _tools.said(5576250.0) == "5.5763×10⁶" and _tools.said(1.23455e-7) == "1.2346×10⁻⁷"
    assert _tools.said(Quantity(123455, "Pa"), "kPa") == "123.46 kPa" and _tools.said(3) == "3"
    assert as_printed(1e5, 5) == "1×10⁵" and as_printed(-2.5e-10, 5) == "-2.5×10⁻¹⁰" and as_printed(2.5, 5) == "2.5"
    # the number alone, where the value has an uncertainty
    assert _tools.said(Quantity(5576250.0, "mm**4", uncertainty="2 %")) == "5.5763×10⁶ mm⁴"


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
