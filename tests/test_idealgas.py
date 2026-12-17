# -*- coding: utf-8 -*-
"""Tests for kilojoule.idealgas: every way of giving a state reaches the
same answer, a lookup that doesn't fix the state says so instead of
returning nan, and keys that aren't properties of the gas are ignored."""

import pytest

from kilojoule.idealgas import Properties
from kilojoule.units import Quantity

T1 = Quantity(500, "K")
p1 = Quantity(300, "kPa")


@pytest.fixture(scope="module", params=["Air", "N2", "CO2"])
def gas(request):
    """Air is a PYroMat mixture (igmix); N2 and CO2 are single species (ig2)"""
    return Properties(request.param)


@pytest.fixture(scope="module")
def state(gas):
    return dict(
        T=T1,
        p=p1,
        v=gas.v(T=T1, p=p1),
        d=gas.d(T=T1, p=p1),
        u=gas.u(T=T1),
        h=gas.h(T=T1),
        s=gas.s(T=T1, p=p1),
    )


@pytest.mark.parametrize(
    "given",
    [("h",), ("u",), ("p", "s"), ("v", "s"), ("d", "s"), ("p", "v"), ("p", "d"), ("h", "s"), ("u", "v")],
)
def test_temperature_from_any_properties_that_fix_it(gas, state, given):
    """T from (p, s), from h and from u used to fail with PYroMat 3, which
    removed the T_s and T_h functions kilojoule called."""
    T = gas.T(**{k: state[k] for k in given})
    assert T.to("K").magnitude == pytest.approx(500, rel=1e-9)


@pytest.mark.parametrize("given", [("T", "s"), ("T", "v"), ("T", "d"), ("h", "s"), ("u", "v"), ("v", "s")])
def test_pressure_from_any_two_properties_that_fix_it(gas, state, given):
    p = gas.p(**{k: state[k] for k in given})
    assert p.to("kPa").magnitude == pytest.approx(300, rel=1e-9)


@pytest.mark.parametrize("prop", ["h", "u", "s", "v", "cp", "cv", "gamma"])
def test_properties_from_pressure_and_entropy(gas, state, prop):
    """The isentropic-process lookup, s[2] = s[1] with p[2] known"""
    expected = getattr(gas, prop)(T=T1, p=p1)
    got = getattr(gas, prop)(p=p1, s=state["s"])
    assert got.to(expected.units).magnitude == pytest.approx(expected.magnitude, rel=1e-9)


@pytest.mark.parametrize(
    "prop, given, needs",
    [
        ("h", ("s",), "temperature"),
        ("cp", ("p",), "temperature"),
        ("T", ("v",), "temperature"),
        ("s", ("T", "h"), "at least 2"),  # h adds nothing to T
    ],
)
def test_a_lookup_that_does_not_fix_the_state_says_so(gas, state, prop, given, needs):
    """These used to return nan, or PYroMat's default pressure or temperature"""
    with pytest.raises(Exception, match=needs):
        getattr(gas, prop)(**{k: state[k] for k in given})


def test_keys_that_are_not_gas_properties_are_ignored(gas, state):
    """QuantityTable.fix passes a state's other columns (a mass flow rate, ...)"""
    mdot = Quantity(2, "kg/s")
    h = gas.h(p=p1, s=state["s"], mdot=mdot)
    assert h.to("kJ/kg").magnitude == pytest.approx(state["h"].to("kJ/kg").magnitude, rel=1e-9)
    with pytest.raises(ValueError, match="got p, mdot"):
        gas.h(p=p1, mdot=mdot)
