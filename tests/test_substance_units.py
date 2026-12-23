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
    # only the first time a spelling is read: a formula nothing else uses
    with pytest.warns(AmbiguousSubstanceWarning):
        Quantity(1, "kmol_BrO2")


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


def test_values_per_amount_of_different_substances_never_add():
    # rule 3 of D19
    with pytest.raises(pint.DimensionalityError) as raised:
        Quantity(1, "kJ/kg_air") + Quantity(1, "kJ/kg_water")
    notes = "".join(raised.value.__notes__)
    assert "different substances" in notes and "weight each by its fraction" in notes


# -- mixtures (D19)


def test_amounts_of_different_substances_add_to_a_plain_amount():
    # rule 2: shown as kg; kept as a mixed amount
    total = Quantity(1, "kg_water") + Quantity(2, "kg_dry_air")
    assert total.magnitude == 3
    assert f"{total.units:~P}" == "kg" and f"{total:~L}" == r"3\ \mathrm{kg}"
    assert substances_of(total) == frozenset() and is_generic(total)
    assert (Quantity(5, "kg_CO2/s") - Quantity(2, "kg_water/s")).magnitude == 3


def test_a_mixed_amount_takes_on_no_substance_in_a_later_sum():
    total = Quantity(1, "kmol_CO2") + Quantity(2, "kmol_H2O") + Quantity(3, "kmol_N2")
    assert total.magnitude == 6 and not substances_of(total)
    total = Quantity(1, "kmol_CO2") + Quantity(2, "kmol_H2O") + Quantity(3, "kmol")
    assert total.magnitude == 6 and not substances_of(total)
    per_fuel = Quantity(3, "kmol_CO2/kmol_C3H8") + Quantity(4, "kmol_H2O/kmol_C3H8")
    assert {s.name for s in substances_of(per_fuel)} == {"propane"}


def test_a_mixed_amount_acts_as_a_plain_one_elsewhere():
    total = Quantity(1, "kg_CO2/s") + Quantity(2, "kg_water/s")
    # in a product, a conversion, a table row
    assert (total * Quantity(10, "kJ/kg_water")).units == Quantity(1, "kJ/s").units
    assert total.to("kg/s").units == Quantity(1, "kg/s").units
    assert total.to("kg_CO2/s").units == Quantity(1, "kg_CO2/s").units
    assert with_substance(total, "water").units == Quantity(1, "kg_water/s").units
    assert without_substance(total).units == Quantity(1, "kg/s").units
    assert total == Quantity(3, "kg/s")


def test_comparisons_dont_mix_substances():
    assert Quantity(1, "kg_water") != Quantity(1, "kg_CO2")
    with pytest.raises(pint.DimensionalityError):
        Quantity(1, "kg_water") < Quantity(2, "kg_CO2")


def test_a_sum_per_amount_of_a_mixture_is_the_mixtures():
    # rule 2: M_air = y_N2 M_N2 + y_O2 M_O2 in kg_a/kmol_a (rule 4)
    M = (Quantity(0.79, "kmol_N2/kmol_dry_air") * Quantity(28.0134, "kg_N2/kmol_N2")
         + Quantity(0.21, "kmol_O2/kmol_dry_air") * Quantity(31.999, "kg_O2/kmol_O2"))
    assert M.units == Quantity(1, "kg_dry_air/kmol_dry_air").units
    assert M.magnitude == pytest.approx(28.851, rel=1e-4)
    y = Quantity(0.79, "kmol_N2/kmol_dry_air") + Quantity(0.21, "kmol_O2/kmol_dry_air")
    assert y.dimensionless and y.magnitude == pytest.approx(1)


def test_a_substance_outside_the_mixture_is_an_error():
    with pytest.raises(pint.DimensionalityError) as raised:
        Quantity(0.01, "kg_water/kg_dry_air") + Quantity(0.01, "kg_CO2/kg_dry_air")
    assert "no water among its components" in "".join(raised.value.__notes__)


def test_a_declared_mixture():
    from kilojoule import units

    units.define_mixture("natural gas", ["methane", "ethane", "propane"])
    try:
        M = (Quantity(0.9, "kmol_CH4/kmol_natural_gas") * Quantity(16.04, "kg_CH4/kmol_CH4")
             + Quantity(0.1, "kmol_C2H6/kmol_natural_gas") * Quantity(30.07, "kg_C2H6/kmol_C2H6"))
        assert M.units == Quantity(1, "kg_natural_gas/kmol_natural_gas").units
    finally:
        units._COMPONENTS.pop(units.substance_slug("natural gas"), None)
        units._is_fraction.cache_clear()


def test_a_fraction_cancels_next_to_units_without_amounts():
    # rule 5
    y_O2 = Quantity(0.21, "kmol_O2/kmol_dry_air")
    assert (y_O2 * Quantity(100, "kPa")).units == Quantity(1, "kPa").units
    assert (Quantity(100, "kPa") * y_O2).magnitude == pytest.approx(21)
    assert (Quantity(21, "mol_water/kmol_humid_air") * Quantity(100, "kPa")).magnitude == pytest.approx(2.1)
    p = np.multiply(Quantity(np.array([0.21]), "kmol_O2/kmol_dry_air"), Quantity(np.array([100.0]), "kPa"))
    assert p.units == Quantity(1, "kPa").units
    # next to a plain number or a value with substance units, it stays
    assert (2 * y_O2).units == y_O2.units
    wrong = y_O2 * Quantity(5, "kJ/kmol_water")
    assert {s.name for s in substances_of(wrong)} == {"oxygen", "air", "water"}
    # a humidity ratio isn't a component's ratio to its mixture
    assert substances_of(Quantity(0.01, "kg_water/kg_dry_air") * Quantity(100, "kPa"))


def test_a_plain_unit_takes_the_substance_it_cancels():
    assert (Quantity(2, "kg/s") * Quantity(100, "kJ/kg_water")).units == Quantity(1, "kJ/s").units
    omega_flow = Quantity(2, "kg/s") * Quantity(0.01, "kg_water/kg_dry_air")
    assert omega_flow.units == Quantity(1, "kg_water/s").units
    assert (Quantity(1, "kJ/kg") * Quantity(3, "kg_water")).units == Quantity(1, "kJ").units
    assert (Quantity(6, "kJ/s") / Quantity(2, "kJ/kg_water")).units == Quantity(1, "kg_water/s").units
    # in a quotient, the divisor's plain kg cancels the dividend's kg_air
    mep = Quantity(6.1e5, "J/kg_air") / Quantity(0.8, "m^3/kg")
    assert mep.units == Quantity(1, "J/m^3").units
    a = Quantity(np.array([6.1e5]), "J/kg_air")
    a /= Quantity(0.8, "m^3/kg")
    assert a.units == Quantity(1, "J/m^3").units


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
    total = np.add(Quantity(np.array([1.0]), "kg_water"), Quantity(np.array([1.0]), "kg_CO2"))
    assert total.magnitude[0] == 2 and not substances_of(total)
    with pytest.raises(pint.DimensionalityError):
        np.add(Quantity(np.array([1.0]), "kJ/kg_water"), Quantity(np.array([1.0]), "kJ/kg_CO2"))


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
    assert Quantity(1, "lbmol_water").to("lb_water").magnitude == pytest.approx(18.015, rel=1e-4)
    per_mass = Quantity(-393520, "kJ/kmol_CO2").to("kJ/kg_CO2")
    assert per_mass.magnitude == pytest.approx(-393520 / 44.0095, rel=1e-4)


@pytest.mark.parametrize("units, target", [
    ("kmol_water", "kg"), ("kmol", "kg_water"), ("kg_water/m^3", "mol/m^3"), ("m^3/kg_water", "m^3/kmol")])
def test_mass_becomes_amount_only_when_both_units_name_the_substance(units, target):
    # code that tells a density from a molar density by trying .to() relies on this
    with pytest.raises(pint.DimensionalityError):
        Quantity(1, units).to(target)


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


# -- property objects and tables (step 2)


def test_property_objects_give_their_substances_units():
    from kilojoule import idealgas, realfluid

    water = realfluid.Properties("water")
    state = dict(T=Quantity(100, "degC"), x=1)
    assert water.h(**state).units == Quantity(1, "kJ/kg_water").units
    assert water.v(**state).units == Quantity(1, "m^3/kg_water").units
    assert water.h_molar(**state).units == Quantity(1, "kJ/kmol_water").units
    assert water.M.units == Quantity(1, "kg_water/kmol_water").units
    assert not substances_of(water.T(**state))  # no mass or mole units
    air = idealgas.Properties("air")
    assert air.cp(T=Quantity(300, "K")).units == Quantity(1, "kJ/kg_air/K").units
    assert air.R.units == Quantity(1, "kJ/kg_air/K").units


def test_property_objects_take_their_own_values_back():
    from kilojoule import realfluid

    water = realfluid.Properties("water")
    h = water.h(T=Quantity(100, "degC"), x=1)
    assert water.T(h=h, p=Quantity(1, "atm")).to("degC").magnitude == pytest.approx(100, abs=0.05)
    assert water.T(h=h.to("kJ/kg"), p=Quantity(1, "atm")).to("degC").magnitude == pytest.approx(100, abs=0.05)


def test_a_property_object_refuses_another_substances_value():
    from kilojoule import idealgas, realfluid

    h_air = idealgas.Properties("air").h(T=Quantity(300, "K"))
    with pytest.raises(pint.DimensionalityError) as raised:
        realfluid.Properties("water").T(h=h_air, p=Quantity(1, "atm"))
    assert "h is in kJ/kg_a, for dry air, not water" in "".join(raised.value.__notes__)


def test_energy_balances_come_out_in_plain_units():
    from kilojoule import realfluid

    water = realfluid.Properties("water")
    h_g, h_f = water.h(T=Quantity(100, "degC"), x=1), water.h(T=Quantity(100, "degC"), x=0)
    Q = Quantity(2, "kg/s") * (h_g - h_f)
    assert Q.units == Quantity(1, "kJ/s").units
    mdot = Quantity(4512.8, "kW") / (h_g - h_f)
    assert mdot.units == Quantity(1, "kg_water*kW/kJ").units


def test_an_abbreviation_given_to_a_property_object_is_the_substances():
    from kilojoule import realfluid

    r = realfluid.Properties("R134a", abbreviation="r")
    assert r.abbreviation == "r" and abbreviation("R134a") == "r"
    assert latex("kJ/kg_R134a") == r"\frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{r}}}"
    with pytest.raises(ValueError):
        realfluid.Properties("SAE 30", abbreviation="oil")  # not a registry substance


def test_the_registrys_constants_are_in_the_substances_units():
    from kilojoule import substances

    co2 = substances.get("CO2")
    assert co2.M.units == Quantity(1, "kg_CO2/kmol_CO2").units
    assert co2.ho_f_molar.units == Quantity(1, "kJ/kmol_CO2").units
    assert co2.so_molar.units == Quantity(1, "kJ/kmol_CO2/K").units
    assert substances.get("methane").HHV.units == Quantity(1, "kJ/kg_CH4").units
    assert substances.get("water").T_critical.units == Quantity(1, "K").units


def test_combustion_table_values_are_in_their_rows_substances_units():
    from kilojoule.tables import combustion

    formation = combustion.Table("formation")
    assert formation.ho_f_molar("CO2").units == Quantity(1, "kJ/kmol_CO2").units
    assert formation.ho_f_molar("H2O", "l").units == Quantity(1, "kJ/kmol_water").units
    n2 = combustion.Table("N2")
    h = n2.h_molar(T=Quantity(500, "K"))
    assert h.units == Quantity(1, "kJ/kmol_N2").units
    assert n2.T(h_molar=h).magnitude == pytest.approx(500)
    assert combustion.Table("air").h(T=Quantity(500, "K")).units == Quantity(1, "kJ/kg_air").units


def test_a_substance_cancels_plain_mass_its_units_hold_implicitly():
    # kJ/kg_water: the kg_water cancels the kg in kJ, so it adds to J/kg written as m²/s²
    V = Quantity(100, "m/s")
    h = Quantity(2500, "kJ/kg_water") + V**2 / 2
    assert h.units == Quantity(1, "kJ/kg_water").units and h.magnitude == pytest.approx(2505)
    assert (V**2 / 2).to("kJ/kg_water").magnitude == pytest.approx(5)
    # V²/(2 c_p) of air is a temperature difference
    rise = V**2 / (2 * Quantity(1.005, "kJ/kg_air/K"))
    T = Quantity(300, "K") + rise
    assert T.units == Quantity(1, "K").units and T.magnitude == pytest.approx(304.975, rel=1e-4)
    assert rise.to("K").magnitude == pytest.approx(4.975, rel=1e-3)


def test_implicit_mass_doesnt_join_different_substances():
    with pytest.raises(pint.DimensionalityError):
        Quantity(1, "kJ/kg_air") + Quantity(1, "kJ/kg_water")
    with pytest.raises(pint.DimensionalityError):
        Quantity(0.75, "").to("kg_water/kg_dry_air")  # a ratio holds no plain mass
    with pytest.raises(pint.DimensionalityError):
        Quantity(0.01, "") + Quantity(0.01, "kg_water/kg_dry_air")


# -- table columns per state (Refactor C)


def test_to_keeping_substance_converts_in_the_values_substance():
    from kilojoule.units import to_keeping_substance

    h = to_keeping_substance(Quantity(1, "Btu/lb_water"), "kJ/kg")
    assert h.units == Quantity(1, "kJ/kg_water").units
    assert h.magnitude == pytest.approx(2.326)
    assert to_keeping_substance(Quantity(1, "kJ/kg"), "kJ/kg").units == Quantity(1, "kJ/kg").units
    omega = to_keeping_substance(Quantity(5, "g_water/kg_dry_air"), "kg_water/kg_dry_air")
    assert omega.magnitude == pytest.approx(0.005)
    with pytest.raises(pint.DimensionalityError):
        to_keeping_substance(Quantity(1, "kJ/kg_water"), "kJ/kg_a")


def test_a_table_column_keeps_each_states_substance():
    from kilojoule import idealgas, realfluid
    from kilojoule.organization import QuantityTable

    states = QuantityTable(["T", "h"], unit_system="kSI_C")
    states[1, "h"] = idealgas.Properties("air").h(T=Quantity(300, "K"))
    states[2, "h"] = realfluid.Properties("water").h(T=Quantity(100, "degC"), x=1)
    states[3, "h"] = Quantity(1000, "Btu/lb_water")
    states[4, "h"] = Quantity(50, "kJ/kg")
    assert states[1, "h"].units == Quantity(1, "kJ/kg_a").units
    assert states[2, "h"].units == Quantity(1, "kJ/kg_water").units
    assert states[3, "h"].units == Quantity(1, "kJ/kg_water").units
    assert states[3, "h"].magnitude == pytest.approx(2326)
    assert states[4, "h"].units == Quantity(1, "kJ/kg").units
    with pytest.raises(pint.DimensionalityError):
        states[2, "h"] - states[1, "h"]
    assert (states[3, "h"] - states[4, "h"]).units == Quantity(1, "kJ/kg_water").units


def test_changing_a_columns_units_keeps_each_states_substance():
    from kilojoule.organization import QuantityTable

    states = QuantityTable()
    states[1, "h"] = Quantity(2675.6, "kJ/kg_water")
    states.dict["h"].set_units("Btu/lb")
    assert states[1, "h"].units == Quantity(1, "Btu/lb_water").units
    assert states[1, "h"].magnitude == pytest.approx(2675.6 / 2.326)


def test_table_headers_show_the_columns_plain_units_and_the_substance_column_names_states():
    from kilojoule.organization import QuantityTable

    states = QuantityTable(["T", "h", "s"], unit_system="kSI_C")
    states[1, "T"] = Quantity(30, "degC")
    states[1, "h"] = Quantity(125.7, "kJ/kg_water")
    states[2, "h"] = Quantity(2675.6, "kJ/kg_water")
    states[2, "s"] = Quantity(7.35, "kJ/kg_water/K")
    df = states.to_pandas(plainstr=True)
    assert list(df.columns) == ["substance", "T [°C]", "h [kJ/kg]", "s [kJ/K/kg]"]
    assert list(df["substance"]) == ["water", "water"]
    assert "$_\\mathrm{w}$" not in states.display(show=False)
    states[3, "h"] = Quantity(300.2, "kJ/kg_a")
    assert list(states.to_pandas(plainstr=True)["substance"]) == ["water", "water", "air"]
    assert "[kJ/kg]" in states.display(row=3, show=False)


def test_a_state_takes_its_substance_from_a_property_lookup():
    from kilojoule import humidair, idealgas, realfluid
    from kilojoule.organization import QuantityTable

    water = realfluid.Properties("water")
    states = QuantityTable(["T", "p", "h", "mdot"], unit_system="kSI_C")
    states[1, "mdot"] = Quantity(2, "kg/s")  # plain until the state has a substance
    states[1, "T"] = water.T(p=Quantity(100, "kPa"), x=0)  # T names no substance, the lookup does
    assert states[1, "substance"].name == "water"
    assert states[1, "mdot"].units == Quantity(1, "kg_water/s").units  # took it on
    states[1, "h"] = Quantity(400, "kJ/kg")
    assert states[1, "h"].units == Quantity(1, "kJ/kg_water").units
    states[2, "T"] = idealgas.Properties("air").T(h=Quantity(300, "kJ/kg_a"))
    assert states[2, "substance"].name == "air"
    states[3, "h"] = humidair.Properties().h(T=Quantity(25, "degC"), rel_hum=0.5)
    assert states[3, "substance"].name == "humid air"
    states[3, "mdot"] = Quantity(1, "kg/s")  # humid air: dry air or humid air? stays plain
    assert states[3, "mdot"].units == Quantity(1, "kg/s").units


def test_a_state_takes_its_substance_from_fix():
    from kilojoule import realfluid
    from kilojoule.organization import QuantityTable

    water = realfluid.Properties("water")
    states = QuantityTable(["T", "p", "h", "s"], unit_system="kSI_C")
    states[1, "T"] = Quantity(400, "K")
    states[1, "p"] = Quantity(100, "kPa")
    states.fix(1, water)
    assert states[1, "substance"].name == "water"
    assert states[1, "h"].units == Quantity(1, "kJ/kg_water").units
    states[2, "substance"] = "air"
    states[2, "T"] = Quantity(400, "K")
    states[2, "p"] = Quantity(100, "kPa")
    with pytest.raises(ValueError, match="State 2 is air"):
        states.fix(2, water)


def test_a_states_substance_comes_from_units_and_a_lookup_or_setting_replaces_it():
    from kilojoule import idealgas
    from kilojoule.organization import QuantityTable

    states = QuantityTable(["T", "h", "mdot"], unit_system="kSI_C")
    states[1, "mdot"] = Quantity(3, "kg_CO2/s")
    assert states[1, "substance"].name == "carbon dioxide"
    states[2, "T"] = Quantity(300, "K")
    states[2, "substance"] = idealgas.Properties("air")  # a property object
    assert states[2, "substance"].name == "air"
    states[2, "substance"] = "water"  # an explicit setting replaces another
    assert states[2, "substance"].name == "water"
    states[3, "mdot"] = Quantity(1, "kg/s")
    states[3, "substance"] = "R134a"
    assert states[3, "mdot"].units == Quantity(1, "kg_R134a/s").units  # earlier plain values take it on


def test_a_value_of_another_substance_raises():
    from kilojoule import idealgas
    from kilojoule.organization import QuantityTable

    states = QuantityTable(["T", "h"], unit_system="kSI_C")
    states[1, "substance"] = "R134a"
    with pytest.raises(pint.DimensionalityError) as raised:
        states[1, "h"] = Quantity(100, "kJ/kg_water")
    assert "State 1 is R134a, and h is in kJ/kg_water, for water" in "".join(raised.value.__notes__)
    states[2, "h"] = Quantity(100, "kJ/kg_water")  # water, from the units
    with pytest.raises(pint.DimensionalityError) as raised:
        states[2, "T"] = idealgas.Properties("air").T(h=Quantity(300, "kJ/kg_a"))
    assert "State 2 holds h in kJ/kg_water, for water, so it can't be air" in "".join(
        raised.value.__notes__)
    with pytest.raises(pint.DimensionalityError):
        states[2, "substance"] = "air"
    states[3, "substance"] = "humid air"  # holds dry air's and water's values too
    states[3, "h"] = Quantity(50, "kJ/kg_a")
    states[3, "omega"] = Quantity(0.01, "kg_water/kg_dry_air")
