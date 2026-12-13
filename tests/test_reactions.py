# -*- coding: utf-8 -*-
"""Tests for kilojoule.reactions: Kp and the standard changes of a
reaction follow from the gases' Gibbs functions, agree with the
formation table, and take temperatures and standard pressures as
Quantities; reactions that aren't balanced, or name gases with no data,
raise."""

import math
import warnings

import numpy as np
import pytest

from kilojoule import reactions
from kilojoule.common import AmbiguousSubstanceWarning
from kilojoule.tables import combustion
from kilojoule.units import Quantity

T0 = Quantity(298.15, "K")
R_U = 8.314472  # kJ/(kmol K), NASA's value


def magnitude(value, units):
    return value.to(units).magnitude


@pytest.fixture(scope="module")
def formation():
    return combustion.Table("formation")


@pytest.mark.parametrize(
    "reaction",
    ["CO2 <-> CO + 1/2 O2", "H2O <-> H2 + 1/2 O2", "CO + H2O <-> CO2 + H2",
     "CH4 + 2 O2 <-> CO2 + 2 H2O", "N2 + 3 H2 <-> 2 NH3", "N2 + O2 <-> 2 NO",
     "NO + 1/2 O2 <-> NO2", "C3H8 + 5 O2 <-> 3 CO2 + 4 H2O"],
)
def test_ln_kp_at_25_degc_follows_from_the_formation_table(formation, reaction):
    nu = reactions.Reaction(reaction).nu
    delta_g = sum(float(n) * magnitude(formation.go_f_molar(gas, "g"), "kJ/kmol")
                  for gas, n in nu.items())
    delta_h = sum(float(n) * magnitude(formation.ho_f_molar(gas, "g"), "kJ/kmol")
                  for gas, n in nu.items())
    r = reactions.Reaction(reaction)
    # the table rounds each g_f and h_f to 1 kJ/kmol
    assert magnitude(r.delta_g(T0), "kJ/kmol") == pytest.approx(delta_g, abs=len(nu))
    assert magnitude(r.delta_h(T0), "kJ/kmol") == pytest.approx(delta_h, abs=len(nu))
    assert magnitude(r.ln_Kp(T0), "") == pytest.approx(
        -delta_g / (R_U * 298.15), abs=len(nu) / (R_U * 298.15))


def test_the_changes_are_consistent():
    r = reactions.Reaction("CO2 <-> CO + 1/2 O2")
    T = Quantity(2200, "K")
    dg = magnitude(r.delta_g(T), "kJ/kmol")
    assert dg == pytest.approx(magnitude(r.delta_h(T) - T * r.delta_s(T), "kJ/kmol"))
    assert magnitude(r.ln_Kp(T), "") == pytest.approx(-dg / (R_U * 2200))
    assert magnitude(r.Kp(T), "") == pytest.approx(math.exp(magnitude(r.ln_Kp(T), "")))


def test_ln_kp_adds_over_reactions():
    """The water-gas shift is water's dissociation less CO2's"""
    T = Quantity(1500, "K")
    shift = reactions.ln_Kp("CO + H2O <-> CO2 + H2", T)
    assert magnitude(shift, "") == pytest.approx(magnitude(
        reactions.ln_Kp("H2O <-> H2 + 1/2 O2", T) - reactions.ln_Kp("CO2 <-> CO + 1/2 O2", T), ""))


def test_reversed_and_multiplied_reactions():
    T = Quantity(3000, "K")
    ln_kp = magnitude(reactions.ln_Kp("O2 <-> 2 O", T), "")
    assert magnitude(reactions.ln_Kp("2 O = O2", T), "") == pytest.approx(-ln_kp)
    assert magnitude(reactions.ln_Kp("1/2 O2 <-> O", T), "") == pytest.approx(ln_kp / 2)
    assert magnitude(reactions.ln_Kp("O2 -> 2 O", T), "") == pytest.approx(ln_kp)
    assert magnitude(reactions.ln_Kp("0.5 Oxygen ⇌ O", T), "") == pytest.approx(ln_kp / 2)


def test_standard_pressure_in_atm():
    T = Quantity(2500, "K")
    bar = reactions.Reaction("H2O <-> H2 + 1/2 O2")
    atm = reactions.Reaction("H2O <-> H2 + 1/2 O2", p0=Quantity(1, "atm"))
    assert bar.delta_nu == 0.5
    assert magnitude(atm.ln_Kp(T) - bar.ln_Kp(T), "") == pytest.approx(-0.5 * math.log(1.01325))
    assert "atm" in repr(atm) or "atmosphere" in repr(atm)


def test_temperatures_can_be_an_array():
    T = Quantity(np.array([1000.0, 2000.0, 3000.0]), "K")
    values = reactions.ln_Kp("O2 <-> 2 O", T)
    assert values.shape == (3,)
    assert magnitude(values[1], "") == pytest.approx(
        magnitude(reactions.ln_Kp("O2 <-> 2 O", Quantity(2000, "K")), ""))
    assert np.all(np.diff(values.magnitude) > 0)
    assert magnitude(reactions.ln_Kp("O2 <-> 2 O", Quantity(1726.85, "degC")), "") == pytest.approx(
        magnitude(values[1], ""))


def test_temperature_for_a_value():
    r = reactions.Reaction("CO2 <-> CO + 1/2 O2")
    T = r.T(Kp=0.1)
    assert magnitude(r.Kp(T), "") == pytest.approx(0.1, rel=1e-6)
    assert magnitude(r.T(ln_Kp=math.log(0.1)), "K") == pytest.approx(magnitude(T, "K"))
    with pytest.raises(ValueError, match="nowhere"):
        r.T(ln_Kp=1000)
    with pytest.raises(TypeError):
        r.T()


def test_module_functions_match_the_reaction_methods():
    r = reactions.Reaction("N2 <-> 2 N")
    T = Quantity(4000, "K")
    assert magnitude(reactions.ln_Kp("N2 <-> 2 N", T), "") == magnitude(r.ln_Kp(T), "")
    assert magnitude(reactions.Kp("N2 <-> 2 N", T), "") == magnitude(r.Kp(T), "")
    assert magnitude(reactions.T(reaction="N2 <-> 2 N", ln_Kp=-5), "K") == magnitude(r.T(ln_Kp=-5), "K")
    atm = Quantity(1, "atm")
    assert magnitude(reactions.T("N2 <-> 2 N", Kp=0.01, p0=atm), "K") == pytest.approx(
        magnitude(reactions.Reaction("N2 <-> 2 N", p0=atm).T(Kp=0.01), "K"))
    with pytest.warns(AmbiguousSubstanceWarning) as caught:
        reactions.T("C3H6 + H2 <-> C3H8", ln_Kp=0)
    assert caught[0].filename == __file__


def test_range():
    r = reactions.Reaction("C2H6 <-> C2H4 + H2")
    assert magnitude(r.T_min, "K") == 298.15  # ethane's fits start at 300 K
    assert magnitude(reactions.Reaction("O2 <-> 2 O").T_min, "K") == 200
    with pytest.raises(ValueError, match="cover 298.15 to"):
        r.ln_Kp(Quantity(250, "K"))


def test_a_formula_isomers_share_gives_the_default_and_warns_at_the_caller():
    T = Quantity(1000, "K")
    with pytest.warns(AmbiguousSubstanceWarning, match="using Propylene") as caught:
        reactions.ln_Kp("C3H6 + H2 <-> C3H8", T)
    assert caught[0].filename == __file__
    with pytest.warns(AmbiguousSubstanceWarning) as caught:
        reactions.Reaction("C3H6 + H2 <-> C3H8")
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reactions.ln_Kp("Cyclopropane + H2 <-> C3H8", T)


@pytest.mark.parametrize(
    "reaction, message",
    [("CO2 <-> CO + O2", "O is 1 short on the left"),
     ("O2 <-> 2 * O", "not a coefficient"),
     ("2 O", "one arrow"),
     ("co2 <-> co + 1/2 o2", "not a gas"),
     ("C2H5OH <-> C2H4 + H2O", "Ethanol")],
)
def test_bad_reactions_raise(reaction, message):
    with pytest.raises(ValueError, match=message):
        reactions.Reaction(reaction)


def test_units_are_required():
    r = reactions.Reaction("O2 <-> 2 O")
    with pytest.raises(TypeError, match="units"):
        r.ln_Kp(2000)
    with pytest.raises(TypeError, match="units"):
        reactions.Reaction("O2 <-> 2 O", p0=1)


def test_the_gases_match_the_ideal_gas_tables():
    assert reactions.gases() == combustion.ideal_gases()
