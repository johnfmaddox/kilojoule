"""Substance units (roadmap feature 5, D8): units of one substance, defined
on first use, and plain kg and kmol taking on a substance"""

import warnings

import numpy as np
import pint
import pytest

from kilojoule import params
from kilojoule.common import AmbiguousSubstanceWarning
from kilojoule.units import (
    Quantity,
    abbreviation,
    check_substance,
    is_generic,
    set_abbreviation,
    substances_of,
    units_text,
    with_substance,
    without_substance,
)


@pytest.fixture(autouse=True)
def _fresh_settings():
    params.reset(user_file=False)
    yield
    params.reset(user_file=False)


def latex(units):
    return f"{Quantity(1, units).units:~L}"


# -- defined on first use


def test_a_substance_unit_is_defined_the_first_time_it_is_read():
    q = Quantity(2, "kg_CO2")
    assert q.dimensionality == {"[mass_carbon_dioxide]": 1}
    assert str(q) == "2 kg_CO2"


@pytest.mark.parametrize("units", ["kg_H2O", "kg_R718", "kilogram_water", "kg_w"])
def test_names_formulas_and_numbers_of_one_substance_are_one_unit(units):
    assert Quantity(1, units).dimensionality == Quantity(1, "kg_water").dimensionality
    assert Quantity(1, units).to("kg_water").magnitude == pytest.approx(1)


def test_the_suffix_starts_after_the_longest_plain_unit():
    assert Quantity(1, "pound_mole_water").to("lbmol_water").magnitude == pytest.approx(1)
    assert Quantity(1, "lbm_R134a").to("kg_R134a").magnitude == pytest.approx(0.45359237)


def test_an_unknown_suffix_is_an_error_with_suggestions():
    with pytest.raises(pint.UndefinedUnitError) as raised:
        Quantity(1, "kg_nitrogn")
    assert "nitrogen" in "".join(raised.value.__notes__)


def test_a_formula_several_substances_share_warns():
    with pytest.warns(AmbiguousSubstanceWarning):
        Quantity(1, "kmol_C4H8")


def test_dry_air_and_air_are_one_substance():
    assert Quantity(1, "kg_air").dimensionality == Quantity(1, "kg_dry_air").dimensionality
    assert Quantity(1, "kg_a").dimensionality == {"[mass_dry_air]": 1}


@pytest.mark.parametrize("units", ["lb_ha", "kmol_a", "lbmol_w", "kgha", "lbma"])
def test_the_old_short_spellings_still_read(units):
    Quantity(1, units)


# -- plain kg and kmol take on a substance


def test_a_plain_amount_added_to_a_substance_takes_it_on():
    assert (Quantity(2, "kg") + Quantity(3, "kg_water")).units == Quantity(1, "kg_water").units
    assert (Quantity(3, "kg_water") + Quantity(2, "kg")).magnitude == 5
    total = Quantity(1, "kJ/kg") - Quantity(1, "kJ/kg_water")
    assert total.units == Quantity(1, "kJ/kg_water").units


def test_different_substances_never_add():
    with pytest.raises(pint.DimensionalityError) as raised:
        Quantity(1, "kg_water") + Quantity(1, "kg_CO2")
    assert "different substances" in "".join(raised.value.__notes__)
    with pytest.raises(pint.DimensionalityError):
        Quantity(1, "kJ/kg_air") + Quantity(1, "kJ/kg_water")


def test_a_plain_unit_takes_the_substance_it_cancels():
    assert (Quantity(2, "kg/s") * Quantity(100, "kJ/kg_water")).units == Quantity(1, "kJ/s").units
    omega_flow = Quantity(2, "kg/s") * Quantity(0.01, "kg_water/kg_dry_air")
    assert omega_flow.units == Quantity(1, "kg_water/s").units
    assert (Quantity(1, "kJ/kg") * Quantity(3, "kg_water")).units == Quantity(1, "kJ").units
    assert (Quantity(6, "kJ/s") / Quantity(2, "kJ/kg_water")).units == Quantity(1, "kg_water/s").units


def test_with_no_substance_to_cancel_a_plain_unit_stays_plain():
    assert (Quantity(2, "kmol") * Quantity(1, "kJ/kg_water")).units == Quantity(1, "kmol*kJ/kg_water").units
    assert is_generic(Quantity(2, "kg/s") * Quantity(1, "kJ/K"))
    assert not is_generic(Quantity(2, "kg/s") * Quantity(1, "kJ/kg"))


def test_with_two_candidates_a_plain_unit_stays_plain():
    q = Quantity(1, "kg") * (Quantity(1, "kJ/kg_water") * Quantity(1, "kJ/kg_CO2"))
    assert is_generic(q)


def test_plain_numbers_are_not_amounts():
    h_CO2, h_H2O = Quantity(-393520, "kJ/kmol_CO2"), Quantity(-241820, "kJ/kmol_H2O")
    with pytest.raises(pint.DimensionalityError) as raised:
        1 * h_CO2 + 2 * h_H2O
    assert "Quantity(1, 'kmol')*h_CO2" in "".join(raised.value.__notes__)
    total = Quantity(1, "kmol") * h_CO2 + Quantity(2, "kmol") * h_H2O
    assert total.units == Quantity(1, "kJ").units
    assert total.magnitude == pytest.approx(-877160)


def test_in_place_operators_take_on_substances_too():
    q = Quantity(2, "kg")
    q += Quantity(3, "kg_water")
    assert q.units == Quantity(1, "kg_water").units
    a = Quantity(np.array([1.0, 2.0]), "kg/s")
    a *= Quantity(2, "kJ/kg_water")
    assert a.units == Quantity(1, "kJ/s").units


def test_numpy_functions_take_on_substances_too():
    m = Quantity(np.array([1.0, 2.0]), "kg")
    assert np.add(m, Quantity(np.array([1.0, 1.0]), "kg_water")).units == Quantity(1, "kg_water").units
    assert np.multiply(Quantity(np.array([1.0]), "kg/s"),
                       Quantity(np.array([2.0]), "kJ/kg_water")).units == Quantity(1, "kJ/s").units
    with pytest.raises(pint.DimensionalityError):
        np.add(Quantity(np.array([1.0]), "kg_water"), Quantity(np.array([1.0]), "kg_CO2"))


def test_comparisons_follow_addition():
    assert Quantity(1, "kg") < Quantity(2, "kg_water")
    assert Quantity(1, "kg") == Quantity(1, "kg_water")
    assert Quantity(1, "kg_water") != Quantity(1, "kg_CO2")


# -- conversions


def test_plain_units_drop_the_substance():
    assert Quantity(1, "kJ/kg_water").to("kJ/kg").units == Quantity(1, "kJ/kg").units
    assert Quantity(0.01, "kg_water/kg_dry_air").to("").magnitude == pytest.approx(0.01)
    assert without_substance(Quantity(1, "kJ/kg_water")).units == Quantity(1, "kJ/kg").units


def test_mass_and_amount_of_one_substance_convert_through_its_molar_mass():
    assert Quantity(1, "kmol_water").to("kg_water").magnitude == pytest.approx(18.015, rel=1e-4)
    assert Quantity(1, "kmol_water").to("kg").magnitude == pytest.approx(18.015, rel=1e-4)
    assert Quantity(1, "kmol").to("kg_water").magnitude == pytest.approx(18.015, rel=1e-4)
    per_mass = Quantity(-393520, "kJ/kmol_CO2").to("kJ/kg_CO2")
    assert per_mass.magnitude == pytest.approx(-393520 / 44.0095, rel=1e-4)


def test_one_substance_doesnt_convert_to_another():
    with pytest.raises(pint.DimensionalityError) as raised:
        Quantity(1, "kg_water").to("kg_CO2")
    assert "one substance doesn't convert to another" in "".join(raised.value.__notes__)


def test_a_plain_number_doesnt_take_on_a_substance():
    with pytest.raises(pint.DimensionalityError):
        Quantity(0.75, "").to("kg_water/kg_dry_air")


def test_a_mixture_without_a_molar_mass_doesnt_convert_mass_to_amount():
    with pytest.raises(pint.DimensionalityError) as raised:
        Quantity(1, "kmol_humid_air").to("kg_humid_air")
    assert "molar mass" in "".join(raised.value.__notes__)


# -- helpers for property objects


def test_with_substance_makes_plain_units_a_substances():
    assert with_substance(Quantity(1, "kJ/kg/K"), "R134a").units == Quantity(1, "kJ/kg_R134a/K").units
    assert with_substance(Quantity(1, "kg/m^3"), "water").units == Quantity(1, "kg_water/m^3").units
    assert with_substance(Quantity(300, "K"), "water").units == Quantity(1, "K").units
    assert with_substance(5, "water") == 5


def test_substances_of_names_the_registry_substances():
    assert {s.name for s in substances_of(Quantity(1, "kg_water/kg_dry_air"))} == {"water", "air"}
    assert substances_of(Quantity(1, "kg")) == frozenset()


def test_check_substance_refuses_another_substances_value():
    check_substance(Quantity(1, "kJ/kg_water"), "H2O")
    check_substance(Quantity(1, "kJ/kg"), "H2O")
    with pytest.raises(pint.DimensionalityError) as raised:
        check_substance(Quantity(1, "kJ/kg_CO2"), "water", what="h")
    assert "carbon dioxide" in "".join(raised.value.__notes__)


# -- display


def test_abbreviations_default_to_short_names_refrigerant_numbers_and_formulas():
    assert abbreviation("water") == "w"
    assert abbreviation("dry air") == "a"
    assert abbreviation("R134a") == "R134a"
    assert abbreviation("carbon dioxide") == "CO2"


def test_a_formula_shows_its_digits_as_subscripts():
    assert latex("kJ/kg_CO2") == r"\frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{CO}_{2}}}"
    assert latex("kJ/kg_R134a") == r"\frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{R134a}}}"
    assert units_text("kJ/kg_CO2") == r"kJ/kg$_{\mathrm{CO}_{2}}$"
    assert units_text("kJ/kg_water") == r"kJ/kg$_\mathrm{w}$"


def test_an_abbreviation_belongs_to_the_substance():
    set_abbreviation("H2O", "wat")
    assert latex("kg_water") == r"\mathrm{kg}_{\mathrm{wat}}"
    assert abbreviation("R718") == "wat"
    with pytest.warns(UserWarning, match="everywhere"):
        set_abbreviation("water", "v")
    assert latex("kg_water") == r"\mathrm{kg}_{\mathrm{v}}"
    set_abbreviation("water", None)
    assert abbreviation("water") == "w"


def test_abbreviations_are_display_settings():
    params["abbreviations.CO2"] = "c"
    assert latex("kg_CO2") == r"\mathrm{kg}_{\mathrm{c}}"
    with pytest.raises(ValueError):
        params["abbreviations.CO2x"] = "c"
    params.reset(user_file=False)
    assert latex("kg_CO2") == r"\mathrm{kg}_{\mathrm{CO}_{2}}"


def test_setting_the_same_abbreviation_again_is_quiet():
    set_abbreviation("water", "w")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        set_abbreviation("water", "w")
