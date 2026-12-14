# -*- coding: utf-8 -*-
"""Tests for the deprecated kilojoule.tables.air and kilojoule.tables.water:
importing each warns with the instructions to move; the functions keep
their names and units and answer from realfluid; air stops where its
equations do."""

import sys
import warnings

import numpy as np
import pytest

import kilojoule.tables
from kilojoule import realfluid
from kilojoule.common import KilojouleDeprecationWarning
from kilojoule.units import Quantity

with warnings.catch_warnings():  # test_importing_warns_with_the_instructions checks it
    warnings.simplefilter("ignore", KilojouleDeprecationWarning)
    from kilojoule.tables import air, water

AIR = {"rho": "kg/m^3", "c_p": "kJ/kg/K", "mu": "N*s/m^2", "nu": "m^2/s",
       "k": "W/m/K", "alpha": "m^2/s", "Pr": ""}
WATER = {"p_sat": "bar", "v_f": "m^3/kg", "v_g": "m^3/kg", "h_fg": "kJ/kg",
         "cp_f": "kJ/kg/K", "cp_g": "kJ/kg/K", "mu_f": "N*s/m^2", "mu_g": "N*s/m^2",
         "k_f": "W/m/K", "k_g": "W/m/K", "Pr_f": "", "Pr_g": "", "sigma_f": "N/m"}


@pytest.mark.parametrize("module, texts", [
    ("air", ['air = realfluid.Properties("Air")', 'air.conductivity(T=T, p=Quantity(1, "atm"))', "2000 K"]),
    ("water", ['water = realfluid.Properties("Water")', "water.p(T=T, x=0)", "h_fg(T)"]),
])
def test_importing_warns_with_the_instructions(monkeypatch, module, texts):
    monkeypatch.delitem(sys.modules, f"kilojoule.tables.{module}")
    monkeypatch.delattr(kilojoule.tables, module)
    with pytest.warns(KilojouleDeprecationWarning) as caught:
        __import__(f"kilojoule.tables.{module}")
    message = str(caught[0].message)
    assert caught[0].filename == __file__  # the import, not the import machinery
    assert f"help(kilojoule.tables.{module})" in message
    for text in texts:
        assert text in message


def test_no_textbook_tables_remain():
    for module in (air, water):
        assert not [name for name in vars(module) if name.endswith(("_table", "_interp"))]


@pytest.mark.parametrize("name, units", AIR.items())
def test_air_keeps_its_units(name, units):
    value = getattr(air, name)(Quantity(300, "K"))
    assert value.units == Quantity(1, units).units


@pytest.mark.parametrize("name, units", WATER.items())
def test_water_keeps_its_units(name, units):
    value = getattr(water, name)(Quantity(350, "K"))
    assert value.units == Quantity(1, units).units


def test_air_answers_from_realfluid_at_one_atmosphere():
    fluid = realfluid.Properties("Air")
    T, p = Quantity(450, "K"), Quantity(1, "atm")
    assert air.k(T).magnitude == pytest.approx(fluid.conductivity(T=T, p=p).to("W/m/K").magnitude)
    assert air.Pr(T).magnitude == pytest.approx(fluid.Pr(T=T, p=p).magnitude)
    # the ideal-gas density at 300 K and 1 atm, p M / (R T)
    assert air.rho(Quantity(300, "K")).magnitude == pytest.approx(101325 * 0.0289647 / (8.314462 * 300), rel=2e-3)


def test_water_answers_from_realfluid_at_saturation():
    fluid = realfluid.Properties("Water")
    T = Quantity(400, "K")
    h_fg = fluid.h(T=T, x=1) - fluid.h(T=T, x=0)
    assert water.h_fg(T).magnitude == pytest.approx(h_fg.to("kJ/kg").magnitude)
    assert water.k_g(T).magnitude == pytest.approx(fluid.conductivity(T=T, x=1).to("W/m/K").magnitude)
    # IAPWS: water boils at 99.974 degC at 1 atm, with a surface tension of 58.91 mN/m at 100 degC
    assert water.p_sat(Quantity(99.974, "degC")).to("atm").magnitude == pytest.approx(1, rel=1e-4)
    assert water.sigma_f(Quantity(100, "degC")).to("mN/m").magnitude == pytest.approx(58.91, rel=1e-3)


def test_old_spellings_and_arrays_still_work():
    assert water.c_p_f is water.cp_f and water.c_p_g is water.cp_g
    rho = air.rho(Quantity(np.array([300.0, 600.0]), "K")).magnitude
    assert rho.shape == (2,) and rho[0] == pytest.approx(2 * rho[1], rel=0.01)


def test_air_stops_where_its_equations_do():
    assert air.k(Quantity(2000, "K")).magnitude > 0
    with pytest.raises(ValueError, match="dissociation"):
        air.k(Quantity(2500, "K"))
    with pytest.raises(ValueError, match="dissociation"):
        air.rho(Quantity(np.array([300, 2500]), "K"))
