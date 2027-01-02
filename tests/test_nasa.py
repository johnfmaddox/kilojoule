# -*- coding: utf-8 -*-
"""Tests for kilojoule._backends._nasa, the native ideal-gas backend: values agree
with CoolProp's ideal-gas parts, which come from other data, inverse functions
round-trip, mixtures add their entropy of mixing, and the range is enforced."""

import numpy as np
import pytest

from kilojoule._backends import _nasa, _nasa_coolprop

T_GRID = np.array([300.0, 500.0, 750.0, 1000.0, 1500.0])


@pytest.mark.parametrize("name, key", [
    ("nitrogen", "Nitrogen"), ("oxygen", "Oxygen"), ("carbon dioxide", "CarbonDioxide"), ("water", "Water"),
    ("argon", "Argon"),
])
def test_agrees_with_coolprop(name, key):
    """Changes from 300 K, since each has zeros of its own"""
    gas = _nasa.IdealGas.of(name)
    cp, h, s = (_nasa_coolprop._part(key, method, T_GRID) for method in ("cp", "h", "s"))
    assert gas.cp_molar(T_GRID) == pytest.approx(cp, rel=6e-3)  # water's two differ by 0.5 % at 1500 K
    assert gas.h_molar(T_GRID) - gas.h_molar(300.0) == pytest.approx(h - h[0], rel=1.5e-3)  # (0.12 % for that)
    assert gas.s_molar(T_GRID, 100.0) - gas.s_molar(300.0, 100.0) == pytest.approx(s - s[0], rel=1e-3)


@pytest.mark.parametrize("name, h, s", [
    # NIST-JANAF Thermochemical Tables, 4th ed.: h(1000 K) - h(298.15 K) in kJ/mol, s(1000 K, 1 bar) in J/(mol K)
    ("nitrogen", 21.463, 228.170), ("oxygen", 22.703, 243.578), ("carbon dioxide", 33.397, 269.299),
    ("water", 26.000, 232.738),
])
def test_agrees_with_the_janaf_tables(name, h, s):
    gas = _nasa.IdealGas.of(name)
    assert (gas.h_molar(1000.0) - gas.h_molar(298.15))/1000 == pytest.approx(h, abs=0.02)
    assert gas.s_molar(1000.0, 100.0) == pytest.approx(s, abs=0.05)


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
