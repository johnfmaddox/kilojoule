# -*- coding: utf-8 -*-
"""Tests for realfluid's range check: a state above a fluid's T_max or
p_max warns with OutOfRangeWarning, at the caller, every time; states in
range, at the limit, two-phase states and constants don't."""

import warnings

import numpy as np
import pytest

from kilojoule import realfluid
from kilojoule.common import OutOfRangeWarning
from kilojoule.units import Quantity

AIR = realfluid.Properties("Air")
WATER = realfluid.Properties("Water")
ATM = Quantity(1, "atm")


def caught(call):
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("default")  # kilojoule's "always" filter is replaced here
        warnings.filterwarnings("always", category=OutOfRangeWarning)
        call()
    return [w for w in found if issubclass(w.category, OutOfRangeWarning)]


def test_above_T_max_warns_at_the_caller():
    with pytest.warns(OutOfRangeWarning, match=r"Air at a temperature of 2500 K is beyond 2000 K.*T_max") as found:
        AIR.k(T=Quantity(2500, "K"), p=ATM)
    assert found[0].filename == __file__


def test_a_state_given_another_way_is_checked_by_its_temperature():
    h = AIR.h(T=Quantity(1900, "K"), p=ATM) + Quantity(800, "kJ/kg")
    with pytest.warns(OutOfRangeWarning, match="temperature of 25"):
        AIR.s(p=ATM, h=h)
    with pytest.warns(OutOfRangeWarning):
        AIR.T(p=ATM, h=h)


def test_above_p_max_warns():
    with pytest.warns(OutOfRangeWarning, match=r"Water at a pressure of 1500 MPa is beyond 1000 MPa.*p_max"):
        WATER.h(T=Quantity(300, "degC"), p=Quantity(1.5, "GPa"))


def test_an_array_warns_once_if_any_value_is_out_of_range():
    assert len(caught(lambda: AIR.rho(T=Quantity(np.array([300.0, 2500.0, 2600.0]), "K"), p=ATM))) == 1


def test_warns_again_on_every_call():
    assert len(caught(lambda: [AIR.k(T=Quantity(2500, "K"), p=ATM) for _ in range(2)])) == 2


@pytest.mark.parametrize("label, call", [
    ("in range", lambda: AIR.k(T=Quantity(300, "K"), p=ATM)),
    ("at T_max", lambda: AIR.k(T=AIR.T_max, p=ATM)),
    ("at T_max, through degC", lambda: AIR.k(T=AIR.T_max.to("degC"), p=ATM)),
    ("liquid water just above 0 degC", lambda: WATER.h(T=Quantity(0.01, "degC"), p=ATM)),
    ("two-phase", lambda: WATER.p(T=Quantity(100, "degC"), x=0)),
    ("a constant", lambda: WATER.T_critical),
])
def test_no_warning(label, call):
    assert caught(call) == []
