# -*- coding: utf-8 -*-
"""Tests for NASA's dilute-gas transport fits behind realfluid: they
answer where CoolProp has no viscosity or conductivity model (carbon
monoxide), agree with CoolProp's reference models where it has them,
cover dilute gases only, and say where the values come from."""

import numpy as np
import pytest

from kilojoule import realfluid
from kilojoule._backends import _gas_transport
from kilojoule.common import MissingPropertyError
from kilojoule.units import Quantity

ATM = Quantity(1, "atm")
CO = realfluid.Properties("CarbonMonoxide", unit_system="kSI_K")


def mag(q, units):
    return q.to(units).magnitude


def test_carbon_monoxide_at_room_temperature():
    T = Quantity(300, "K")
    # ln(eta/uP) = A ln T + B/T + C/T^2 + D, with trans.inp's CO coefficients
    eta = np.exp(0.62526577 * np.log(300) - 31.779652 / 300 - 1640.7983 / 300**2 + 1.7454992)
    assert mag(CO.mu(T=T, p=ATM), "Pa*s") == pytest.approx(eta * 1e-7, rel=1e-6)
    assert mag(CO.mu(T=T, p=ATM), "Pa*s") == pytest.approx(17.9e-6, rel=0.01)
    assert mag(CO.k(T=T, p=ATM), "W/m/K") == pytest.approx(0.0261, rel=0.01)
    rho, c_p = CO.rho(T=T, p=ATM), CO.c_p(T=T, p=ATM)
    assert mag(CO.nu(T=T, p=ATM), "m^2/s") == pytest.approx(mag(CO.mu(T=T, p=ATM) / rho, "m^2/s"))
    alpha = CO.k(T=T, p=ATM) / (rho * c_p)
    assert mag(CO.alpha(T=T, p=ATM), "m^2/s") == pytest.approx(mag(alpha, "m^2/s"))
    Pr = CO.mu(T=T, p=ATM) * c_p / CO.k(T=T, p=ATM)
    assert mag(CO.Pr(T=T, p=ATM), "") == pytest.approx(mag(Pr, ""))


def test_arrays_and_a_join_between_intervals():
    T = Quantity(np.array([250.0, 999.999, 1000.0, 1000.001, 2000.0]), "K")
    p = Quantity(0.1, "atm")  # stays dilute; CoolProp warns above its T_max of 500 K
    with pytest.warns(Warning):
        k = mag(CO.k(T=T, p=p), "W/m/K")
    assert k.shape == (5,)
    assert k[1] == pytest.approx(k[2], rel=1e-3) and k[3] == pytest.approx(k[2], rel=1e-3)


@pytest.mark.parametrize("fluid, nasa", [("Nitrogen", "N2"), ("Oxygen", "O2"), ("Argon", "Ar"),
                                         ("Methane", "CH4")])
def test_the_fits_agree_with_coolprop_for_simple_gases(fluid, nasa):
    # the same kind of fit as CO's, checked where CoolProp has a reference model
    import CoolProp.CoolProp as CP
    from kilojoule._backends._gas_transport import _evaluate, _fits

    T = 300.0
    table = _fits()[fluid]
    assert table["V"][0] == nasa
    assert _evaluate(fluid, "V", T) == pytest.approx(CP.PropsSI("V", "T", T, "P", 101325, fluid), rel=0.01)
    assert _evaluate(fluid, "C", T) == pytest.approx(CP.PropsSI("L", "T", T, "P", 101325, fluid), rel=0.01)


def test_coolprop_models_are_used_where_they_exist():
    N2 = realfluid.Properties("Nitrogen")
    assert N2.correlations == {}
    # CoolProp's paper, then the papers it cites for nitrogen (feature 19)
    assert [r.key for r in N2.references] == [
        "Bell2014", "Span-JPCRD-2000", "Huber-IJT-2024-nitrogen", "Sotiriadou-IJT-2025-nitrogen",
        "Mulero-JPCRD-2012"]
    import CoolProp.CoolProp as CP

    mu = N2.mu(T=Quantity(300, "K"), p=ATM)
    assert mag(mu, "Pa*s") == CP.PropsSI("V", "T", 300, "P", 101325, "Nitrogen")


def test_only_the_missing_property_comes_from_nasa():
    kr = realfluid.Properties("Krypton")  # CoolProp has viscosity, not conductivity
    assert set(kr.correlations) == {"k"}
    assert 0.6 < mag(kr.Pr(T=Quantity(300, "K"), p=ATM), "") < 0.7


def test_source_and_references():
    assert set(CO.correlations) == {"mu", "k"}
    # CoolProp's equation of state for CO, NASA's fit for both transport properties,
    # then CoolProp's surface tension
    assert [r.key for r in CO.references] == ["Bell2014", "Lemmon-JCED-2006", "Svehla1995",
                                              "Mulero-JPCRD-2012"]
    assert "mu: Svehla (1995), trans.inp, CO (fit by Svehla (1994)), 200 K to 15000 K" in CO.source
    assert "NASA states no uncertainty" in CO.source
    kr = realfluid.Properties("Krypton")
    assert "fit by Bich et al. (1990)" in kr.source


@pytest.mark.parametrize("state, match", [
    (dict(T=Quantity(300, "K"), p=Quantity(50, "bar")), r"only for a dilute gas.*56\.\d+ kg/m\^3"),
    (dict(T=Quantity(80, "K"), x=Quantity(0, "")), "not for a liquid or a two-phase mixture"),
    (dict(T=Quantity(100, "K"), x=Quantity(0.5, "")), "not for a liquid or a two-phase mixture"),
    (dict(T=Quantity(100, "K"), x=Quantity(1, "")), "only for a dilute gas"),
])
def test_dense_liquid_and_two_phase_states_raise(state, match):
    with pytest.raises(MissingPropertyError, match=match):
        CO.mu(**state)
    with pytest.raises(MissingPropertyError, match=match):
        CO.Pr(**state)


def test_a_temperature_below_the_fit_raises():
    with pytest.raises(ValueError, match="holds from 200 K to 15000 K, not at 150 K"):
        CO.k(T=Quantity(150, "K"), p=Quantity(0.1, "atm"))


def test_a_fluid_with_no_fit_says_so():
    acetone = realfluid.Properties("Acetone")
    with pytest.raises(MissingPropertyError, match="no thermal conductivity model for Acetone"):
        acetone.k(T=Quantity(400, "K"), p=ATM)


def test_the_data_file_matches_the_build_script():
    from importlib import resources

    text = resources.files("kilojoule").joinpath("gas_data", "nasa_transport.csv").read_text(encoding="utf-8")
    assert "Svehla, NASA TM-4647 (1995)" in text and "Apache License 2.0" in text
    assert '"C2H2,acetylene"' in text  # a name with a comma stays one field
    assert _gas_transport.DILUTE == 0.05
