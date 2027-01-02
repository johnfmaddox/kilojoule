# -*- coding: utf-8 -*-
"""Tests for temperatures: stored absolute (K, °R), shown in
the unit system's display unit (°C, °F); differences of temperatures are
Δ°C (Δ°F); a substituted %%kilojoule step shows K wherever °C would change
what it reads as."""

import numpy as np
import pint
import pytest

import kilojoule
from kilojoule import idealgas, params, realfluid, setup
from kilojoule.common import DISPLAY_TEMPERATURES, predefined_unit_systems
from kilojoule.display import Calculations, numeric_to_string
from kilojoule.units import (
    AmbiguousTemperatureError,
    Quantity,
    display_units,
    is_temperature_difference,
    known_temperature,
    mark_temperature,
)

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits")


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    params.reset()
    yield
    params.reset(user_file=False)
    kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")


def unit_name(quantity):
    """pint's name for `quantity`'s single unit ("kelvin")"""
    (name,) = quantity._units
    return name


def marked(value, units="K", shown="degC"):
    return mark_temperature(Quantity(value, units), shown)


# ------------------------------------------------------------ arithmetic


def test_marked_temperatures_differ_by_a_difference_unit():
    dT = marked(549.12) - marked(303.15)
    assert unit_name(dT) == "delta_degree_Celsius"
    assert dT.magnitude == pytest.approx(245.97)
    assert display_units(dT) is None


def test_offset_temperatures_differ_by_a_difference_unit():
    assert Quantity(80, "degC") - Quantity(30, "degC") == Quantity(50, "delta_degC")
    assert unit_name(marked(600, "degR", "degF") - Quantity(100, "degF")) == "delta_degree_Fahrenheit"


def test_unmarked_kelvin_difference_stays_kelvin():
    """A value typed in K could be a difference: kiloJoule doesn't guess"""
    dT = Quantity(400, "K") - Quantity(300, "K")
    assert unit_name(dT) == "kelvin" and dT.magnitude == 100


def test_temperature_plus_a_difference_is_a_temperature_shown_the_same():
    T = marked(303.15) + Quantity(10, "delta_degC")
    assert unit_name(T) == "kelvin" and T.magnitude == pytest.approx(313.15)
    assert display_units(T) == "degC"
    T = Quantity(10, "delta_degF") + marked(500, "degR", "degF")
    assert display_units(T) == "degF"


def test_unmarked_kelvin_plus_a_difference_is_shown_like_the_difference():
    assert display_units(Quantity(300, "K") + Quantity(5, "delta_degC")) == "degC"


def test_products_and_quotients_lose_the_mark():
    assert display_units(marked(300) * 2) is None
    assert display_units(marked(300) / marked(600)) is None


def test_difference_cancels_kelvin_in_a_product():
    c_p = Quantity(1.005, "kJ/kg/K")
    q = c_p * (marked(549.12) - marked(303.15))
    assert q.units == Quantity(1, "kJ/kg").units
    assert q.magnitude == pytest.approx(1.005 * 245.97)
    assert (Quantity(10, "W/degR") * Quantity(5, "delta_degF")).units == Quantity(1, "W").units


def test_calculated_difference_added_to_celsius():
    """q*R and q/(mdot*c_p) are in K: added to °C, they're differences"""
    q, R = Quantity(5, "W"), Quantity(2, "K/W")
    assert Quantity(20, "degC") + q * R == Quantity(30, "degC")
    assert q * R + Quantity(20, "degC") == Quantity(30, "degC")
    dT = Quantity(5, "kW") / (Quantity(1, "kg/s") * Quantity(1, "kJ/kg/K"))
    T = Quantity(80, "degC") - dT.to("delta_degC")
    assert T.to("degC").magnitude == pytest.approx(75)
    T = Quantity(np.array([20.0, 30.0]), "degC")
    T += q * R
    assert np.allclose(T.magnitude, [30, 40])


def test_kelvin_subtracted_from_celsius_raises_with_both_readings():
    """T_inf - q*R'' / A (a difference) and T_1 - p*v/R (a temperature)
    both subtract a value in K: kiloJoule doesn't guess"""
    q, R, A = Quantity(1.0, "W"), Quantity(0.4652, "m**2*K/W"), Quantity(2.0, "m**2")
    with pytest.raises(AmbiguousTemperatureError) as raised:
        Quantity(30, "degC") - q * R / A
    note = raised.value.__notes__[0]
    assert "29.767 °C" in note and "302.92 Δ°C" in note
    assert ".to('delta_degC')" in note and ".to('degC')" in note
    with pytest.raises(pint.OffsetUnitCalculusError):  # the error is a kind of pint's
        Quantity(80, "degC") - Quantity(303.15, "K")
    with pytest.raises(AmbiguousTemperatureError):  # Fahrenheit too
        Quantity(80, "degF") - Quantity(500, "degR")


def test_any_unmarked_temperature_subtracted_from_celsius_raises():
    """The units don't say which it is: p*v/R in kPa*m^3/kJ*K is a
    temperature, Q/(mdot*c_p) in kW*s*K/kJ a difference"""
    T_1 = Quantity(30, "degC")
    with pytest.raises(AmbiguousTemperatureError):
        T_1 - Quantity(100, "kPa") * Quantity(0.86, "m**3/kg") / Quantity(0.287, "kJ/kg/K")
    with pytest.raises(AmbiguousTemperatureError):
        T_1 - Quantity(5, "kW") / (Quantity(1, "kg/s") * Quantity(1, "kJ/kg/K"))
    with pytest.raises(AmbiguousTemperatureError):  # a product loses the mark
        T_1 - marked(303.15) * 1.2


def test_subtracting_a_stated_difference_or_temperature_works():
    q, R, A = Quantity(1.0, "W"), Quantity(0.4652, "m**2*K/W"), Quantity(2.0, "m**2")
    T = Quantity(30, "degC") - (q * R / A).to("delta_degC")
    assert T.to("degC").magnitude == pytest.approx(29.767, abs=1e-3)
    R = Quantity(0.4652, "m**2*delta_degC/W")  # R in Δ°C is a difference
    assert (Quantity(30, "degC") - q * R / A).to("degC").magnitude == pytest.approx(29.767, abs=1e-3)
    assert Quantity(80, "degC") - Quantity(303.15, "K").to("degC") == Quantity(50, "delta_degC")
    assert Quantity(80, "degC") - marked(303.15) == Quantity(50, "delta_degC")  # known temperature
    assert Quantity(400, "K") - Quantity(0.23, "K") == Quantity(399.77, "K")  # K - K: no offset


def test_temperature_converted_to_kelvin_is_still_a_temperature():
    """Quantity(20, 'degC').to('K') is shown in K but is no difference"""
    T_inf = Quantity(20, "degC").to("K")
    assert display_units(T_inf) is None  # shown as converted
    assert Quantity(70, "degC") - T_inf == Quantity(50, "delta_degC")
    assert Quantity(70, "degC") - marked(293.15).to("K") == Quantity(50, "delta_degC")
    T = Quantity(np.array([20.0, 30.0]), "degC")
    T.ito("K")
    assert np.allclose((Quantity(70, "degC") - T).magnitude, [50, 40])
    with pytest.raises(pint.OffsetUnitCalculusError):  # a known temperature can't be added to one
        Quantity(70, "degC") + T_inf
    with pytest.raises(AmbiguousTemperatureError):  # 1.2 T_inf isn't a temperature known as one
        Quantity(70, "degC") - T_inf * 1.2
    T_inf *= 1.2
    with pytest.raises(AmbiguousTemperatureError):
        Quantity(70, "degC") - T_inf


def test_adding_a_known_temperature_to_celsius_raises_with_a_note():
    with pytest.raises(pint.OffsetUnitCalculusError) as raised:
        marked(300) + Quantity(20, "degC")
    assert "delta_degC" in raised.value.__notes__[0]


def test_multiplying_celsius_raises_with_a_note():
    with pytest.raises(pint.OffsetUnitCalculusError) as raised:
        Quantity(20, "degC") * Quantity(2, "kJ/kg/K")
    assert "T.to('K')" in raised.value.__notes__[0]


def test_known_temperature():
    assert known_temperature(marked(300))
    assert known_temperature(Quantity(20, "degC"))
    assert not known_temperature(Quantity(300, "K"))
    assert not known_temperature(Quantity(20, "delta_degC"))
    assert is_temperature_difference(Quantity(20, "delta_degF"))


# ---------------------------------------------------------- unit systems


def test_celsius_systems_are_the_absolute_systems():
    assert predefined_unit_systems["kSI_C"] is predefined_unit_systems["kSI"]
    assert predefined_unit_systems["SI_C"] is predefined_unit_systems["SI"]
    assert predefined_unit_systems["USCS_F"] is predefined_unit_systems["USCS_R"]
    assert DISPLAY_TEMPERATURES["kSI_C"] == "degC" and DISPLAY_TEMPERATURES["USCS_F"] == "degF"


@pytest.mark.usefixtures("no_plus_minus")
def test_property_temperatures_are_absolute_shown_in_celsius():
    water = realfluid.Properties("Water", unit_system="kSI_C")
    T = water.T(p=Quantity(100, "kPa"), x=0)
    assert unit_name(T) == "kelvin" and display_units(T) == "degC"
    assert numeric_to_string(T).startswith("99.6")


def test_plain_number_temperature_input_is_in_the_display_unit():
    water = realfluid.Properties("Water", unit_system="kSI_C")
    assert water.h(T=30, p=Quantity(100, "kPa")) == water.h(T=Quantity(30, "degC"), p=Quantity(100, "kPa"))


def test_specific_heats_are_per_kelvin_in_every_system():
    air = idealgas.Properties("Air", unit_system="kSI_C")
    assert air.c_p(T=Quantity(300, "K")).units == Quantity(1, "kJ/kg_air/K").units
    air = idealgas.Properties("Air", unit_system="USCS_F")
    assert air.c_p(T=Quantity(540, "degR")).units == Quantity(1, "Btu/lb_air/degR").units


# ----------------------------------------------------------------- table


def test_table_column_stores_kelvin_shows_celsius():
    setup("thermo", units="kSI", T="degC", quiet=True, display={"digit_style": "plain"})
    T = kilojoule.T
    T[1] = Quantity(30, "degC")
    T[2] = 50  # a plain number is in the shown unit
    assert unit_name(T[1]) == "kelvin" and T[1].magnitude == pytest.approx(303.15)
    assert T[2].magnitude == pytest.approx(323.15)
    assert display_units(T[1]) == "degC"
    df = kilojoule.states.to_pandas(plainstr=True)
    assert list(df["T [°C]"]) == pytest.approx([30, 50])


def test_table_column_in_fahrenheit():
    setup("thermo", units="USCS", T="degF", quiet=True)
    kilojoule.T[1] = Quantity(85, "degF")
    assert unit_name(kilojoule.T[1]) == "degree_Rankine"
    assert display_units(kilojoule.T[1]) == "degF"
    assert kilojoule.T.shown_units == "degF"


def test_set_units_rejects_a_display_that_isnt_a_temperature():
    with pytest.raises(ValueError):
        kilojoule.T.set_units("K", display="kPa")


# --------------------------------------------------------------- showcalc


def _lines(code, namespace):
    calc = Calculations(namespace=namespace, input_string=code, progression=True)
    return [" ".join(part.split()) for part in calc.cell_output.split("\\end{align}")[:-1]]


C = r"\mathrm{{}^{\circ}C}"
DC = r"\mathrm{\Delta {}^{\circ}C}"


@pytest.fixture
def ns():
    setup("thermo", units="kSI", T="degC", quiet=True, display={"digit_style": "plain", "equation_numbers": "line"})
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    namespace["air"] = idealgas.Properties("Air")
    kilojoule.T[1] = Quantity(30, "degC")
    kilojoule.p[1] = Quantity(100, "kPa")
    kilojoule.p[2] = Quantity(800, "kPa")
    return namespace


def test_product_shows_kelvin_then_the_result_in_kelvin_and_celsius(ns):
    (line,) = _lines("T[2] = T[1]*(p[2]/p[1])**0.2857", ns)
    assert r"303.15\ \mathrm{K} \cdot" in line
    assert line.endswith(rf"549.12\ \mathrm{{K}} = 275.97\ {C}")


@pytest.mark.usefixtures("ns", "no_plus_minus")
def test_difference_shows_celsius_and_a_difference_result(ns):
    kilojoule.T[2] = Quantity(275.97, "degC")
    (line,) = _lines("dT = T[2] - T[1]", ns)
    assert rf"275.97\ {C} - 30.0\ {C}" in line
    assert line.endswith(rf"245.97\ {DC}")


def test_quotient_of_temperatures_shows_kelvin(ns):
    kilojoule.T[2] = Quantity(549.12, "K")
    (line,) = _lines("eta = 1 - T[1]/T[2]", ns)
    assert r"\frac{ 303.15\ \mathrm{K} }{ 549.12\ \mathrm{K} }" in line
    assert C not in line


def test_property_lookup_argument_shows_celsius(ns):
    (line,) = _lines("c = air.c_p(T=T[1], p=p[1])", ns)
    assert rf"T = 30.0\ {C}" in line


def test_temperature_plus_difference_shows_celsius(ns):
    (line,) = _lines("T_5 = T[1] + Quantity(10, 'delta_degC')", ns)
    assert rf"30.0\ {C} + 10\ {DC}" in line
    assert line.endswith(rf"40.0\ {C}")
    assert r"\mathrm{K}" not in line


def test_copied_temperature_reads_in_celsius_once(ns):
    (line,) = _lines("T[4] = T[1]", ns)
    assert line.endswith(rf"{{T}}_{{ 4 }} &= {{T}}_{{ 1 }} = 30.0\ {C}")


def test_typed_celsius_result_is_shown_as_written(ns):
    (line,) = _lines("T[5] = Quantity(20, 'degC')", ns)
    assert line.endswith(rf"&= 20\ {C}")


def test_typed_kelvin_result_is_not_repeated_in_kelvin(ns):
    (line,) = _lines("T[6] = Quantity(250, 'K')", ns)
    assert line.endswith(rf"&= 250\ \mathrm{{K}} = -23.15\ {C}")


@pytest.mark.usefixtures("ns", "whole_last_digit", "no_plus_minus")
def test_array_result_is_not_repeated_in_kelvin(ns):
    ns["T_a"] = mark_temperature(Quantity(np.array([300.0, 310.0]), "K"), "degC")
    (line,) = _lines("T_b = T_a*2", ns)
    assert line.endswith(r"\begin{pmatrix}600.0 & 620.0\end{pmatrix}\ \mathrm{K}")


@pytest.mark.usefixtures("no_plus_minus")
def test_array_quantity_shows_its_numbers():
    text = numeric_to_string(Quantity(np.array([300.0, 310.0]), "K"))
    assert text.startswith(r"\begin{pmatrix}300.0 & 310.0\end{pmatrix}")


@pytest.mark.usefixtures("no_plus_minus")
def test_numbers_are_written_alike_alone_and_in_arrays():
    """2.2802e+05 is 2.2802\\times 10^{5}, as pint writes a quantity"""
    assert numeric_to_string(Quantity(2.2802e5, "W")) == r"2.2802\times 10^{5}\ \mathrm{W}"
    assert numeric_to_string(Quantity(np.array([2.2802e5, 3.1, 1e-7]), "W")) == (
        r"\begin{pmatrix}2.2802\times 10^{5} & 3.1 & 1\times 10^{-7}\end{pmatrix}\ \mathrm{W}"
    )
    assert numeric_to_string(2.2802e5).strip() == r"2.2802\times 10^{5}"
    assert numeric_to_string(np.float64(-2.2802e-5)).strip() == r"-2.2802\times 10^{-5}"
    assert numeric_to_string(np.array([2.2802e5, 3.1])) == r"\begin{pmatrix}2.2802\times 10^{5} & 3.1\end{pmatrix}"
    assert numeric_to_string(Quantity(np.array([2.2802e5, 3.1]), "")) == (
        r"\begin{pmatrix}2.2802\times 10^{5} & 3.1\end{pmatrix}"
    )


def test_lists_show_their_numbers_as_tuples_do():
    assert numeric_to_string([2.2802e5, 3.1]) == r"\left[ 2.2802\times 10^{5}, 3.1 \right]"
    assert numeric_to_string((2.2802e5, 3.1)) == r"\left( 2.2802\times 10^{5}, 3.1 \right)"
    assert numeric_to_string(["methane", "N2"]) == r"\left[ \mathrm{methane}, N2 \right]"  # as indices
    assert numeric_to_string({"N2": 1}) == r"\left\{ \mathtt{'N2'}: 1 \right\}"  # a key as written


def test_integer_arrays_show_whole_numbers():
    assert numeric_to_string(Quantity(np.array([1, 2]), "m")) == r"\begin{pmatrix}1 & 2\end{pmatrix}\ \mathrm{m}"
    assert numeric_to_string(np.array([[1, 2], [3, 4]])).startswith(r"\begin{pmatrix}1 & 2\\")
