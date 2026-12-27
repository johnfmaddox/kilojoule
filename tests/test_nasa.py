# -*- coding: utf-8 -*-
"""Tests for kilojoule._backends._nasa, the native ideal-gas backend: values agree
with PYroMat where both use NASA's data, inverse functions round-trip,
mixtures add their entropy of mixing, and the range is enforced."""

import numpy as np
import pytest

from kilojoule._backends import _nasa

pm = pytest.importorskip("pyromat")

T_GRID = np.array([300.0, 500.0, 1000.0, 1500.0, 2500.0])


@pytest.mark.parametrize("name, key, tolerance", [
    # kJ/kmol: PYroMat adapted NASA's 1993 data (TM-4513), kiloJoule uses 2002's
    ("nitrogen", "ig.N2", 50),
    ("oxygen", "ig.O2", 50),
    ("carbon dioxide", "ig.CO2", 100),
    ("water", "ig.H2O", 100),
    ("argon", "ig.Ar", 1),
])
def test_agrees_with_pyromat(name, key, tolerance):
    gas = _nasa.IdealGas.of(name)
    ref = pm.get(key)
    h_ref = ref.h(T=T_GRID) * ref.mw()
    s_ref = ref.s(T=T_GRID, p=1.0) * ref.mw()
    assert np.max(np.abs(gas.h_molar(T_GRID) - h_ref)) < tolerance
    assert np.max(np.abs(gas.s_molar(T_GRID, 100.0) - s_ref)) < tolerance / 100
    assert gas.M == pytest.approx(ref.mw(), rel=1e-4)


def test_air_agrees_with_pyromat():
    air = _nasa.IdealGas.of("air")
    ref = pm.get("ig.air")
    T = np.array([200.0, 300.0, 1000.0, 2000.0])
    dh = air.h_molar(T) / air.M - ref.h(T=T)
    ds = air.s_molar(T, 100.0) / air.M - ref.s(T=T, p=1.0)
    assert np.max(np.abs(dh[:2])) < 0.1  # kJ/kg
    assert np.max(np.abs(dh)) < 2
    assert np.max(np.abs(ds)) < 2e-3


def test_air_starts_at_200_K():
    assert _nasa.IdealGas.of("air").T_min == 200


def test_inverse_functions_round_trip():
    gas = _nasa.IdealGas.of("air")
    T = np.linspace(200, 5000, 50)
    assert np.allclose(gas.T_from_h_molar(gas.h_molar(T)), T, atol=1e-8)
    assert np.allclose(gas.T_from_u_molar(gas.u_molar(T)), T, atol=1e-8)
    assert np.allclose(gas.T_from_s_molar(gas.s_molar(T, 700.0), 700.0), T, atol=1e-8)
    assert np.allclose(gas.p_from_s_molar(gas.s_molar(T, 700.0), T), 700.0)
    assert isinstance(gas.T_from_h_molar(float(gas.h_molar(1234.5))), float)
    assert gas.T_from_h_molar(gas.h_molar(1234.5)) == pytest.approx(1234.5)


def test_relations():
    gas = _nasa.IdealGas.of("CO2")
    T = 800.0
    assert gas.cp_molar(T) - gas.cv_molar(T) == pytest.approx(_nasa.R)
    assert gas.u_molar(T) == pytest.approx(gas.h_molar(T) - _nasa.R * T)
    assert gas.gamma(T) == pytest.approx(gas.cp_molar(T) / gas.cv_molar(T))
    dT = 1e-3
    assert (gas.h_molar(T + dT) - gas.h_molar(T - dT)) / (2 * dT) == pytest.approx(
        gas.cp_molar(T), rel=1e-6)
    assert gas.R == pytest.approx(_nasa.R / gas.M)


def test_enthalpy_includes_the_enthalpy_of_formation():
    assert _nasa.IdealGas.of("CO2").h_molar(298.15) == pytest.approx(-393510, abs=10)
    assert _nasa.IdealGas.of("N2").h_molar(298.15) == pytest.approx(0, abs=1e-3)


def test_mixtures_add_the_entropy_of_mixing():
    mix = _nasa.IdealGas({"N2": 0.5, "O2": 0.5})
    T = 600.0
    pure = 0.5 * _nasa.IdealGas("N2").s_molar(T, 100.0) + 0.5 * _nasa.IdealGas("O2").s_molar(T, 100.0)
    assert mix.s_molar(T, 100.0) == pytest.approx(pure + _nasa.R * np.log(2))
    assert _nasa.IdealGas({"N2": 2, "O2": 2}).y == {"N2": 0.5, "O2": 0.5}


def test_range():
    ethane = _nasa.IdealGas.of("ethane")
    assert ethane.T_min == 298.15  # NASA's fit starts at 300 K
    with pytest.raises(ValueError, match="cover 298.15 to 6000 K, not 250 K"):
        ethane.h_molar(250.0)
    with pytest.raises(ValueError, match="outside the range"):
        ethane.T_from_h_molar(1e9)
    with pytest.raises(ValueError, match="positive pressure"):
        ethane.s_molar(400.0, 0.0)


def test_monatomic_gases_reach_10_K():
    helium = _nasa.IdealGas.of("helium")
    assert helium.T_min == 10
    assert helium.cp_molar(20.0) == pytest.approx(2.5 * _nasa.R)


def test_condensed_phases_and_assigned_enthalpies_are_no_gases():
    with pytest.raises(ValueError, match="condensed"):
        _nasa.IdealGas("H2O(L)")
    with pytest.raises(ValueError, match="condensed"):
        _nasa.IdealGas("JP-4")
    with pytest.raises(ValueError, match="no fits"):
        _nasa.IdealGas("n-Butanol")
    with pytest.raises(ValueError, match="no gas"):
        _nasa.IdealGas.of("gasoline")
    with pytest.raises(KeyError):
        _nasa.species("unobtainium")


def test_condensed_species_evaluate():
    liquid = _nasa.species("H2O(L)")
    assert liquid.h(298.15) == pytest.approx(-285830, abs=2)
    assert liquid.cp(300.0) == pytest.approx(75.3, abs=0.2)


def test_every_gas_in_the_registry_evaluates_at_1000_K():
    from kilojoule import substances

    count = 0
    for sub in substances.all_substances():
        key = sub.nasa("g")
        if key and _nasa.species(key).fits:
            sp = _nasa.species(key)
            T = min(max(1000.0, sp.T_min), sp.T_max)
            assert np.isfinite(sp.h(T)) and sp.cp(T) > 0, key
            count += 1
    assert count > 1200
