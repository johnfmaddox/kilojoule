"""Plain numbers in humid-air lookups: read in the unit system's units, as
realfluid and idealgas read them"""

import pytest

from kilojoule import humidair, nomenclature
from kilojoule.units import Quantity


@pytest.mark.parametrize("unit_system, plain, given", [
    ("kSI_C", dict(T=25, w=0.01), dict(T=(25, "degC"), w=(0.01, "kg_water/kg_dry_air"))),
    ("SI_K", dict(T=298.15, w=0.01), dict(T=(298.15, "K"), w=(0.01, "kg_water/kg_dry_air"))),
    ("USCS_F", dict(T=77, h=25), dict(T=(77, "degF"), h=(25, "Btu/lb_dry_air"))),
    ("kSI_C", dict(T=25, T_wb=18, p=100),
     dict(T=(25, "degC"), T_wb=(18, "degC"), p=(100, "kPa"))),
])
def test_a_plain_number_is_in_the_unit_systems_units(unit_system, plain, given):
    air = humidair.Properties(unit_system=unit_system)
    expected = air.v(**{name: Quantity(*value) for name, value in given.items()})
    result = air.v(**plain)
    assert result.units == expected.units
    assert result.magnitude == pytest.approx(expected.magnitude, rel=1e-12)


def test_a_plain_number_and_an_array():
    air = humidair.Properties(unit_system="kSI_C")
    result = air.w(T=[20, 25], rel_hum=0.5)
    assert result.magnitude[1] == pytest.approx(
        air.w(T=Quantity(25, "degC"), rel_hum=0.5).magnitude)


def test_the_pressure_is_given_by_its_full_name_or_a_short_one():
    pressure = Quantity(85, "kPa")
    assert humidair.Properties().pressure == Quantity(1, "atm")
    for air in (humidair.Properties(pressure), humidair.Properties(pressure=pressure), humidair.Properties(p=pressure)):
        assert air.pressure == pressure
    state = dict(temperature=Quantity(25, "degC"), relative_humidity=0.5)
    assert humidair.Properties(pressure=pressure).humidity_ratio(**state) == humidair.Properties().humidity_ratio(
        **state, pressure=pressure)


def test_the_pressure_can_have_the_courses_symbol():
    pressure = Quantity(85, "kPa")
    with pytest.raises(TypeError, match="takes no 'pres'"):
        humidair.Properties(pres=pressure)
    nomenclature.alias(pres="pressure")
    try:
        assert humidair.Properties(pres=pressure).pressure == pressure
    finally:
        nomenclature.alias(pres=None)


@pytest.mark.parametrize("given, said", [
    ({"p": 85, "pressure": 85}, "p and pressure are the same property"),
    ({"presure": 85}, "takes no 'presure'"),
    ({"temperature": 25}, "takes no 'temperature'"),
])
def test_what_isnt_the_pressure_is_refused(given, said):
    with pytest.raises(TypeError, match=said):
        humidair.Properties(**given)


def _title(chart):
    return next(t.get_text() for t in chart.ax.texts if "Pressure" in t.get_text())


def test_a_chart_drawn_at_another_pressure_isnt_shown_again():
    import matplotlib.pyplot as plt

    air, other = humidair.Properties(), humidair.Properties()
    first, others = air.psychrometric_chart(), other.psychrometric_chart()
    assert "1 atm" in _title(first) and air.psychrometric_chart() is first
    air.pressure = Quantity(85, "kPa")
    higher = air.psychrometric_chart()
    assert "85 kPa" in _title(higher) and air.psychrometric_chart() is higher
    assert other.psychrometric_chart() is others  # another object's chart is kept, with what's drawn on it
    air.unit_system = "USCS_F"
    assert air.psychrometric_chart().x_units == "degF"
    plt.close("all")
