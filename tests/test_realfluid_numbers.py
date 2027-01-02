"""A plain number given to a real fluid's or an ideal gas's lookup is in the
unit system's units, whichever of the inputs it is."""

import pytest

import kilojoule as kj
from kilojoule import Quantity as Q

WATER, AIR = kj.realfluid.Properties("Water", unit_system="kSI_C"), kj.idealgas.Properties("Air", unit_system="kSI_C")


def same(plain, given):
    assert plain.to(given.units).magnitude == pytest.approx(given.magnitude, rel=1e-9)


@pytest.mark.parametrize("plain, given", [
    (dict(T=40, p=200), dict(T=Q(40, "degC"), p=Q(200, "kPa"))),
    (dict(T=40, rho=990), dict(T=Q(40, "degC"), rho=Q(990, "kg/m^3"))),
    (dict(T=40, d=990), dict(T=Q(40, "degC"), d=Q(990, "kg/m^3"))),
    (dict(T=40, v=0.00101), dict(T=Q(40, "degC"), v=Q(0.00101, "m^3/kg"))),
    (dict(p=200, h=500), dict(p=Q(200, "kPa"), h=Q(500, "kJ/kg"))),
    (dict(p=200, s=1.5), dict(p=Q(200, "kPa"), s=Q(1.5, "kJ/kg/K"))),
    (dict(p=200, u=500), dict(p=Q(200, "kPa"), u=Q(500, "kJ/kg"))),
    (dict(p=200, x=0.5), dict(p=Q(200, "kPa"), x=0.5)),
    (dict(p=200, h_molar=9000), dict(p=Q(200, "kPa"), h_molar=Q(9000, "kJ/kmol"))),
    (dict(p=200, u_molar=9000), dict(p=Q(200, "kPa"), u_molar=Q(9000, "kJ/kmol"))),
    (dict(p=200, s_molar=27), dict(p=Q(200, "kPa"), s_molar=Q(27, "kJ/kmol/K"))),
    (dict(T=40, d_molar=55), dict(T=Q(40, "degC"), d_molar=Q(55, "kmol/m^3"))),
], ids=lambda given: " and ".join(given))
def test_every_input_of_a_real_fluids_lookup(plain, given):
    same(WATER.c_p(**plain) if "x" not in plain else WATER.h(**plain), WATER.c_p(**given) if "x" not in given else WATER.h(**given))
    # one plain and one with its units
    mixed = dict([next(iter(plain.items()))]) | dict(list(given.items())[1:])
    same(WATER.v(**mixed), WATER.v(**given))


@pytest.mark.parametrize("name, plain, given", [
    ("v", dict(T=40, p=200), dict(T=Q(40, "degC"), p=Q(200, "kPa"))),
    ("s", dict(T=40, p=200), dict(T=Q(40, "degC"), p=Q(200, "kPa"))),
    ("p", dict(T=40, v=0.5), dict(T=Q(40, "degC"), v=Q(0.5, "m^3/kg"))),
    ("T", dict(h=400), dict(h=Q(400, "kJ/kg"))),
    ("T", dict(u=300), dict(u=Q(300, "kJ/kg"))),
    ("T", dict(s=0.5, p=200), dict(s=Q(0.5, "kJ/kg/K"), p=Q(200, "kPa"))),
], ids=str)
def test_the_inputs_of_an_ideal_gass_lookup(name, plain, given):
    same(getattr(AIR, name)(**plain), getattr(AIR, name)(**given))


def test_the_unit_system_says_what_a_number_is():
    kelvins, pounds = (kj.realfluid.Properties("Water", unit_system=name) for name in ("SI_K", "USCS_F"))
    same(kelvins.h(T=360, p=2e5), WATER.h(T=Q(360, "K"), p=Q(2e5, "Pa")))
    same(pounds.s(h=100, p=30), WATER.s(h=Q(100, "Btu/lb"), p=Q(30, "psi")))


@pytest.mark.parametrize("given, got", [
    (dict(T=Q(20, "degC")), "got only T"),
    (dict(temperature=Q(20, "degC")), "got only T"),
    (dict(), "got none"),
    (dict(T=Q(20, "degC"), p=Q(200, "kPa"), x=0), "got T, p, x"),
], ids=["one", "one by its full name", "none", "three"])
def test_a_real_fluids_lookup_says_a_state_needs_two_properties(given, got):
    with pytest.raises(TypeError, match=f"water: a state needs two properties, such as T and p, or T and x; {got}$"):
        WATER.h(**given)
