# -*- coding: utf-8 -*-
"""Tests for the deprecated kilojoule.tables.Cengel: importing it warns
with the instructions to move; each textbook table opens its public
replacement, with a warning at the caller; Table A-1 is answered by
realfluid; and tables with no replacement raise."""

import sys
import warnings

import pytest

import kilojoule.tables
from kilojoule.common import KilojouleDeprecationWarning, MissingDataFileError
from kilojoule.tables import combustion
from kilojoule.units import Quantity

with warnings.catch_warnings():  # test_importing_warns_with_the_instructions checks it
    warnings.simplefilter("ignore", KilojouleDeprecationWarning)
    from kilojoule.tables import Cengel


def magnitude(value, units):
    return value.to(units).magnitude


def test_importing_warns_with_the_instructions(monkeypatch):
    monkeypatch.delitem(sys.modules, "kilojoule.tables.Cengel")
    monkeypatch.delattr(kilojoule.tables, "Cengel")
    with pytest.warns(KilojouleDeprecationWarning) as caught:
        __import__("kilojoule.tables.Cengel")
    message = str(caught[0].message)
    assert caught[0].filename == __file__  # the import, not the import machinery
    for text in ('combustion.Table("formation")', 'combustion.Table("N2")',
                 "realfluid.Properties", "recommended", "kilojoule.reactions"):
        assert text in message


@pytest.mark.parametrize("material, replacement", sorted(Cengel.REPLACEMENTS.items()))
def test_each_table_opens_its_replacement(material, replacement):
    with pytest.warns(KilojouleDeprecationWarning, match=f'combustion.Table\\("{replacement}"\\)') as caught:
        table = Cengel.Table(material)
    assert caught[0].filename == __file__
    assert isinstance(table, combustion.Table)
    assert table.file == combustion.Table(replacement).file


def test_old_lookups_still_work():
    T = Quantity(2000, "K")
    with pytest.warns(KilojouleDeprecationWarning):
        A26, A28, CO2 = Cengel.Table("A26"), Cengel.Table("A-28"), Cengel.Table("A20")
    assert magnitude(A26.ho_f_molar("CO2"), "kJ/kmol") == pytest.approx(-393510, abs=10)
    assert magnitude(A28.ln_Kp("O2<->2O", T=T), "") == pytest.approx(-14.62, abs=0.01)
    assert magnitude(CO2.h_molar(T), "kJ/kmol") == pytest.approx(
        magnitude(combustion.Table("CO2").h_molar(T), "kJ/kmol"))


def test_table_a1_is_answered_by_realfluid():
    from kilojoule import realfluid

    with pytest.warns(KilojouleDeprecationWarning, match="realfluid") as caught:
        A1 = Cengel.Table("A1")
    assert caught[0].filename == __file__
    air = realfluid.Properties("Air")
    assert magnitude(A1.M("Air"), "kg/kmol") == pytest.approx(magnitude(air.M, "kg/kmol"))
    assert magnitude(A1.R("Air"), "kJ/kg/K") == pytest.approx(0.28705, abs=1e-4)
    assert magnitude(A1.T_crit("Carbon dioxide"), "K") == pytest.approx(304.13, abs=0.01)
    assert magnitude(A1.p_crit("Tetrafluoroethane (R-134a)"), "MPa") == pytest.approx(4.059, abs=0.001)
    assert magnitude(A1.M("Methyl alcohol"), "kg/kmol") == pytest.approx(32.04, abs=0.01)
    assert magnitude(A1.v_molar_crit("Water"), "m^3/kmol") == pytest.approx(0.0559, abs=0.0001)
    with pytest.raises(ValueError, match="realfluid.fluids()"):
        A1.M("Bromine")


def test_a_table_with_no_replacement_raises():
    with pytest.raises(MissingDataFileError, match="realfluid"):
        Cengel.Table("A3")


def test_an_own_copy_of_a_table_can_still_be_read():
    with pytest.warns(KilojouleDeprecationWarning, match="own copy"):
        table = Cengel.Table(file=combustion.GAS_DIR / "Nitrogen.csv")
    assert isinstance(table, Cengel.Table)
    assert magnitude(table.h_molar(Quantity(1000, "K")), "kJ/kmol") == pytest.approx(30132.3)
