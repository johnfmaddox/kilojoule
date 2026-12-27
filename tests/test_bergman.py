# -*- coding: utf-8 -*-
"""Tests for the deprecated kilojoule.tables.Bergman: importing it warns
with the instructions to move; each textbook table opens its public
replacement, with a warning at the caller, and answers the old lookups;
tables with no replacement raise; a copy of a table can still be read."""

import sys
import warnings

import pytest

import kilojoule.tables
from kilojoule import realfluid
from kilojoule._backends import _liquids
from kilojoule.common import (
    KilojouleDeprecationWarning,
    MissingDataFileError,
)
from kilojoule.units import Quantity

with warnings.catch_warnings():  # test_importing_warns_with_the_instructions checks it
    warnings.simplefilter("ignore", KilojouleDeprecationWarning)
    from kilojoule.tables import Bergman

ALL = sorted({**Bergman.GASES, **Bergman.SATURATED_LIQUIDS, **Bergman.LIQUIDS})


def mag(q, units):
    return q.to(units).magnitude


def open_table(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", KilojouleDeprecationWarning)
        return Bergman.Properties(name)


def test_importing_warns_with_the_instructions(monkeypatch):
    monkeypatch.delitem(sys.modules, "kilojoule.tables.Bergman")
    monkeypatch.delattr(kilojoule.tables, "Bergman")
    with pytest.warns(KilojouleDeprecationWarning) as caught:
        __import__("kilojoule.tables.Bergman")
    message = str(caught[0].message)
    assert caught[0].filename == __file__  # the import, not the import machinery
    for text in ('realfluid.Properties("SAE 40 engine oil")', '"ethylene glycol"',
                 'realfluid.Properties("Air")', "oil.source", "help(kilojoule.tables.Bergman)"):
        assert text in message


@pytest.mark.parametrize("name", ["engine_oil_unused", "ethylene_glycol", "glycerin", "mercury",
                                  "air", "N2", "Steam", "r134a"])
def test_each_table_warns_at_the_caller_and_names_its_replacement(name):
    with pytest.warns(KilojouleDeprecationWarning, match="now opens realfluid.Properties") as caught:
        Bergman.Properties(name)
    assert caught[0].filename == __file__


@pytest.mark.parametrize("name, liquid", sorted(Bergman.LIQUIDS.items()))
def test_liquid_tables_open_kilojoules_liquids(name, liquid):
    table = open_table(name)
    assert isinstance(table, _liquids.LiquidProperties)
    assert table.name == liquid
    assert table.unit_system == "kSI_K"  # Bergman's default


@pytest.mark.parametrize("name, fluid", sorted(Bergman.GASES.items()))
def test_gas_tables_are_realfluid_at_one_atmosphere(name, fluid):
    T = Quantity(400 if name == "steam" else 350, "K")
    table = open_table(name)
    direct = realfluid.Properties(fluid, unit_system="kSI_K")
    p = Quantity(1, "atm")
    assert mag(table.rho(T), "kg/m^3") == pytest.approx(mag(direct.d(T=T, p=p), "kg/m^3"))
    assert mag(table.c_p(T=T), "kJ/kg/K") == pytest.approx(mag(direct.cp(T=T, p=p), "kJ/kg/K"))
    if fluid != "CarbonMonoxide":
        assert mag(table.k(T), "W/m/K") == pytest.approx(mag(direct.conductivity(T=T, p=p), "W/m/K"))
        assert mag(table.Pr(T), "") == pytest.approx(mag(direct.Pr(T=T, p=p), ""))
        assert table.alpha(T).units == Quantity(1, "m^2/s").units


@pytest.mark.parametrize("name, fluid", sorted(Bergman.SATURATED_LIQUIDS.items()))
def test_refrigerant_tables_are_saturated_liquid(name, fluid):
    T = Quantity(300, "K")
    table = open_table(name)
    direct = realfluid.Properties(fluid, unit_system="kSI_K")
    x = Quantity(0, "")
    assert mag(table.rho(T), "kg/m^3") == pytest.approx(mag(direct.d(T=T, x=x), "kg/m^3"))
    assert mag(table.mu(T), "Pa*s") == pytest.approx(mag(direct.viscosity(T=T, x=x), "Pa*s"))
    assert 0.001 < mag(table.beta(T), "1/K") < 0.01


def test_carbon_monoxide_transport_comes_from_nasa():
    # CoolProp has no transport model for CO; realfluid uses NASA's dilute-gas fits
    T, atm = Quantity(300, "K"), Quantity(1, "atm")
    co = open_table("co")
    direct = realfluid.Properties("CarbonMonoxide", unit_system="kSI_K")
    assert mag(co.mu(T), "Pa*s") == pytest.approx(mag(direct.mu(T=T, p=atm), "Pa*s"))
    assert mag(co.k(T), "W/m/K") == pytest.approx(mag(direct.k(T=T, p=atm), "W/m/K"))
    assert mag(co.Pr(T), "") == pytest.approx(0.714, abs=0.002)
    assert "Svehla (1995)" in co.source


def test_lookups_take_one_temperature():
    air = open_table("air")
    with pytest.raises(TypeError, match="temperature only"):
        air.k(p=Quantity(1, "atm"))
    with pytest.raises(TypeError, match="give the temperature"):
        air.k()


def test_a_table_with_no_replacement_raises():
    with pytest.raises(MissingDataFileError, match="no public replacement"):
        Bergman.Properties("water")


def test_an_own_copy_of_a_table_can_still_be_read(tmp_path):
    copy = tmp_path / "made_up.csv"
    copy.write_text("T,rho,k\nK,kg/m^3,W/m/K\n300,1000,0.5\n400,900,0.7\n", encoding="utf-8")
    with pytest.warns(KilojouleDeprecationWarning, match="own copy"):
        table = Bergman.Properties(file=copy)
    T = Quantity(350, "K")
    assert mag(table.k(T=T), "W/m/K") == pytest.approx(0.6)
    assert mag(table.rho(T), "kg/m^3") == pytest.approx(950)
    with pytest.raises(ValueError, match="outside"):
        table.k(T=Quantity(500, "K"))


def test_kilojoule_no_longer_exports_bergman():
    import kilojoule

    assert "Bergman" not in kilojoule.__all__
    assert kilojoule.solid.Properties("copper").name == "copper"
