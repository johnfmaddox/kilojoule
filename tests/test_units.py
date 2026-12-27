# -*- coding: utf-8 -*-
"""Basic sanity checks for the custom kilojoule unit registry."""

import pytest

from kilojoule._params import params
from kilojoule.units import Quantity, ureg


def test_temperature_conversion():
    T = Quantity(300, "K")
    assert T.to("degC").magnitude == pytest.approx(26.85, rel=1e-3)


@pytest.mark.parametrize(
    "unit_name",
    [
        "lb_dry_air",
        "lb_humid_air",
        "lb_water",
        "lbmol_dry_air",
        "cfm",
        "USD",
    ],
)
def test_custom_unit_defined(unit_name):
    """Units defined in kilojoule.units should be usable in a Quantity."""
    Quantity(1, unit_name)


def test_default_formats_are_set():
    fmt = (
        ureg.formatter.default_format
        if hasattr(ureg, "formatter")
        else ureg.default_format
    )
    assert fmt
    assert ureg.default_LaTeX_format


@pytest.mark.parametrize("value", [3, 3.0, 2.5, 1.23456789e-7])
def test_default_format_handles_ints_and_floats(value):
    """Default format must not raise for integer magnitudes."""
    str(Quantity(value, "m"))
    f"{Quantity(value, 'm')}"


def test_a_measurement_prints_with_the_default_format():
    """str() of x.plus_minus(u) raised ValueError: pint passed the whole
    default format, ~ included, to the uncertainties package"""
    measurement = Quantity(20.0, "mph").plus_minus(2.5)
    # the value is a plain number with its uncertainty beside it (feature 28), shown to its last
    # certain digit, and with the uncertainty where the display settings say
    assert str(measurement) == "20 mph"
    assert f"{measurement}" == str(measurement)
    with params.context(display={"uncertainty": "results"}):
        assert str(measurement) == "(20 ± 3) mph"
    with params.context(display={"uncertainty": "results", "uncertainty_digits": 2}):
        assert str(measurement) == "(20.0 ± 2.5) mph"
    with params.context(display={"uncertainty": "results", "uncertainty_form": "relative"}):
        assert str(measurement) == "20 mph ± 13 %"
    # a format of one's own is of the value alone, and the ~ still abbreviates the units
    assert f"{measurement:~P}" == "20.0 mph"
    assert f"{measurement:P}" == "20.0 mile_per_hour"


# ---------------------------------------------------------------------------
# Substance-specific units show the substance as a subscript
# ---------------------------------------------------------------------------
from kilojoule.units import split_substance_unit, substance_subscripts_text, units_text


@pytest.mark.parametrize(
    "symbol, expected",
    [
        ("kg_water", ("kg", "w")),
        ("kg_a", ("kg", "a")),
        ("kg_ha", ("kg", "ha")),
        ("kmol_water", ("kmol", "w")),
        ("lbmol_dry_air", ("lbmol", "a")),
        ("pound_mole_dry_air", ("pound_mole", "a")),  # longest mass/mole prefix
        ("kilogram_water", ("kilogram", "w")),
        ("degree_Celsius", None),  # an underscore, but not a substance unit
        ("foot_pound", None),
        ("kg", None),
        ("not_a_unit", None),
    ],
)
def test_split_substance_unit(symbol, expected):
    assert split_substance_unit(symbol) == expected


def test_latex_units_put_the_substance_in_a_subscript():
    q = Quantity(1.5, "kJ/kg_water")
    assert f"{q:~L}" == r"1.5\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}"
    assert f"{Quantity(1.5, 'kg_water/kg_dry_air').units:~L}" == (
        r"\frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}"
    )
    assert q._repr_latex_() == r"$1.5\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}$"
    # other units are unchanged, including names with an underscore
    assert f"{Quantity(1.5, 'kg/s'):~L}" == r"1.5\ \frac{\mathrm{kg}}{\mathrm{s}}"
    assert f"{Quantity(1.5, 'degC').units:L}" == r"\mathrm{degree\_Celsius}"


def test_plain_text_units_are_unchanged():
    assert str(Quantity(2, "kJ/kg_water")) == "2 kJ/kg_water"
    assert str(Quantity(2.0, "kJ/kg_water")) == "2.0 kJ/kg_water"  # as typed (feature 28)


def test_units_text_for_headers_and_axis_labels():
    assert units_text("kJ/kg_water") == r"kJ/kg$_\mathrm{w}$"
    assert units_text("kJ/K/kg_a") == r"kJ/K/kg$_\mathrm{a}$"
    assert units_text("kg/s") == "kg/s"
    assert substance_subscripts_text("kg_water/kg_a") == r"kg$_\mathrm{w}$/kg$_\mathrm{a}$"


def test_humid_air_mass_unit_keeps_its_old_spellings():
    assert Quantity(1, "kgha").units == Quantity(1, "kg_humid_air").units
    assert f"{Quantity(1, 'gha').units:~P}" == "g_ha"


def test_a_sympy_symbol_times_a_quantity_keeps_its_units():
    # sympy gives way to the quantity's operator, rather than failing on
    # float(quantity); a dimensionless quantity is still its number
    import sympy

    x = sympy.Symbol("x")
    product = x * Quantity(2, "W")
    assert isinstance(product, Quantity) and product.units == Quantity(1, "W").units
    assert product.magnitude == 2 * x
    assert (x + Quantity(50, "percent")) == x + 0.5
    with pytest.raises(sympy.SympifyError):
        sympy.sympify(Quantity(2, "W"))
