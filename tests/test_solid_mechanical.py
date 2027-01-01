"""
The stiffness and strength of ``kilojoule.solid``'s materials: the built
file against its transcription, the values against one another, and the
methods that give them.
"""

import json
import sys
from pathlib import Path

import pytest

from kilojoule import Quantity, solid
from kilojoule.common import MissingPropertyError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import build_mechanical  # noqa: E402

RECORDS = json.loads(build_mechanical.OUT.read_text(encoding="utf-8"))["materials"]


def size(quantity, units):
    return float(quantity.to(units).magnitude)


def test_the_data_file_is_built_from_the_transcription():
    assert build_mechanical.OUT.read_text(encoding="utf-8") == build_mechanical.build()
    assert set(RECORDS) <= set(solid.materials())


@pytest.mark.parametrize("name", RECORDS)
def test_the_values_of_a_material_agree_with_one_another(name):
    record = RECORDS[name]
    assert 5e3 < record["E"] < 3e5  # MPa
    if "S_y" in record and "S_ut" in record:
        assert record["S_y"] < record["S_ut"] < record["E"]/50
    if {"E", "G", "nu"} <= record.keys():
        # an isotropic material's G follows from the other two; the handbook rounds all three
        assert record["E"]/(2*(1 + record["nu"])) == pytest.approx(record["G"], rel=0.06)
    if "S_us" in record and "S_ut" in record:
        assert 0.5 < record["S_us"]/record["S_ut"] < 0.72


@pytest.mark.parametrize("name, method, value, units", [
    ("6061-T6", "S_y", 35, "ksi"), ("6061-T6", "E", 9.9e3, "ksi"), ("7075-T6", "S_ut", 78, "ksi"),
    ("alloy steel 4130", "S_y", 75, "ksi"), ("alloy steel 4340", "S_ut", 260, "ksi"),
    ("SS 304", "S_y", 26, "ksi"), ("Ti-6Al-4V", "G", 6.2e3, "ksi"), ("Inconel 718", "S_us", 111, "ksi"),
    ("Ti-15V-3Cr-3Sn-3Al", "E", 15.2e3, "ksi"), ("Inconel 600", "S_us", 51, "ksi"),
    ("A36 steel", "S_y", 36, "ksi"), ("A36 steel", "E", 205.1, "GPa"),
    ("Douglas fir", "S_r", 85, "MPa"), ("western redcedar", "E", 7.7, "GPa"), ("white oak", "S_uc", 51.3, "MPa")])
def test_values_read_by_hand_from_the_sources(name, method, value, units):
    assert size(getattr(solid.Properties(name), method)(), units) == pytest.approx(value, rel=1e-9)


def test_full_names_short_names_and_units():
    steel = solid.Properties("alloy steel 4130", unit_system="kSI_C")
    assert steel.modulus_of_elasticity().units == Quantity(1, "GPa").units and steel.E() == steel.modulus_of_elasticity()
    assert steel.S_ut().units == Quantity(1, "MPa").units and steel.S_ut() == steel.ultimate_strength()
    assert steel.nu() == steel.poisson_ratio() == Quantity(0.32, "")
    english = solid.Properties("alloy steel 4130", unit_system="USCS_F")
    assert english.S_y().magnitude == pytest.approx(75) and english.E().magnitude == pytest.approx(29000)


def test_room_temperature_values_take_no_temperature():
    with pytest.raises(TypeError):
        solid.Properties("6061-T6").S_y(Quantity(200, "degC"))


@pytest.mark.parametrize("name, method", [("copper", "E"), ("Douglas fir", "yield_strength"),
                                          ("carbon steel 1020", "S_y"), ("6061-T6", "modulus_of_rupture"),
                                          ("manganese bronze", "nu")])
def test_what_no_source_gives_is_an_error_and_not_a_guess(name, method):
    with pytest.raises(MissingPropertyError):
        getattr(solid.Properties(name), method)()


def test_the_source_says_which_form_and_which_kind_of_value():
    text = solid.Properties("6061-T6").source
    assert "Table 3.6.2.0(b1)" in text and "sheet" in text and "minimum for design" in text
    assert "average" in solid.Properties("red oak").source and "minimum for design" not in solid.Properties("red oak").source
    assert "strengths" not in solid.Properties("carbon steel 1010").source
    keys = [reference.key for reference in solid.Properties("Sitka spruce").references]
    assert keys == ["Glass2021", "Senalik2021"]


def test_a_part_is_sized_with_a_materials_own_strength():
    from kilojoule import formulas

    aluminum = solid.Properties("6061-T6")
    n = formulas.factor_of_safety(S=aluminum.S_y(), sigma=Quantity(100, "MPa"))
    assert size(n, "") == pytest.approx(2.4132, rel=1e-4)
