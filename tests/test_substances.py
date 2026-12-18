# -*- coding: utf-8 -*-
"""Tests for kilojoule.substances: names, formulas, source keys and
identifiers resolve to one entry; a formula several substances share
gives its default with a warning at the caller; unknown names raise with
suggestions; and the constants come out as Quantities."""

import warnings

import pytest

from kilojoule import params, substances
from kilojoule.common import AmbiguousSubstanceWarning, MissingPropertyError
from kilojoule.units import Quantity

PROPYLENE = "QQONPFPTGQHPMA-UHFFFAOYSA-N"


@pytest.mark.parametrize("text", [
    "propylene", "Propylene", "propene", "PROPENE", "R1270", "115-07-1", PROPYLENE,
    "InChI=1S/C3H6/c1-3-2/h3H,1H2,2H3", "C3H6,propylene",
])
def test_ways_of_writing_propylene(text):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert substances.get(text).id == PROPYLENE


@pytest.mark.parametrize("text", ["carbon dioxide", "Carbon_Dioxide", "CarbonDioxide",
                                  "carbon-dioxide", "CO2", "R744"])
def test_spaces_hyphens_underscores_and_case_dont_count_in_names(text):
    assert substances.get(text).name == "carbon dioxide"


def test_formulas_are_case_sensitive():
    assert substances.get("CO").name == "carbon monoxide"
    assert substances.get("Co").composition == {"Co": 1.0}
    with pytest.raises(substances.UnknownSubstanceError, match="CO .carbon monoxide.*Co"):
        substances.get("co")
    # a lowercase formula is no name either
    with pytest.raises(substances.UnknownSubstanceError):
        substances.get("h2o")


def test_a_formula_in_any_order_or_grouping():
    with pytest.warns(AmbiguousSubstanceWarning):
        assert substances.get("CH3CH2OH").name == "ethanol"
    with pytest.warns(AmbiguousSubstanceWarning):
        assert substances.get("C2H6O").name == "ethanol"


def test_nasa_structural_formulas_name_their_isomer():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert substances.get("CH3OCH3").name == "dimethyl ether"
        assert substances.get("C2H5OH").name == "ethanol"
        assert substances.get("C4H10,isobutane").name == "isobutane"


@pytest.mark.parametrize("formula, default", [
    ("C3H6", "propylene"), ("C2H2", "acetylene"), ("C4H10", "n-butane"),
    ("C8H18", "n-octane"), ("C2H6O", "ethanol"), ("C5H12", "isopentane"),
])
def test_default_isomers(formula, default):
    with pytest.warns(AmbiguousSubstanceWarning, match=f"{formula} is taken as {default}") as caught:
        assert substances.get(formula).name == default
    assert caught[0].filename == __file__
    assert substances.defaults()[formula].name == default


def test_the_warning_comes_every_time_and_can_be_turned_off():
    for _ in range(2):
        with pytest.warns(AmbiguousSubstanceWarning, match="cyclopropane"):
            substances.get("C3H6")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        substances.get("C3H6", warn=False)
        with params.context({"properties.warn_ambiguous": False}):
            substances.get("C3H6")


def test_names_never_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in ("cyclopropane", "isooctane", "2,2,4-trimethylpentane", "butane", "octane"):
            substances.get(name)
    assert substances.get("octane").name == "n-octane"


def test_unknown_names_suggest_the_closest():
    with pytest.raises(substances.UnknownSubstanceError, match="propylene"):
        substances.get("propylen")
    with pytest.raises(ValueError, match="no substance with the formula C99"):
        substances.get("C99")
    with pytest.raises(TypeError):
        substances.get(3)


def test_ions_and_electrons():
    assert substances.get("O2-").charge == -1
    assert substances.get("Ar+").charge == 1
    assert substances.get("e-").composition == {}


def test_one_substance_per_molecule_across_sources():
    water = substances.get("water")
    assert substances.get("H2O") == water == substances.get("Water") == substances.get("R718")
    assert water.sources["coolprop"] == "Water"
    assert water.nasa("g") == "H2O" and water.nasa("l") == "H2O(L)"
    assert substances.get("H2O(L)") == water  # NASA's liquid is a phase of water
    assert water.abbreviation == "w"
    carbon = substances.get("carbon")
    assert carbon.nasa("g") == "C" and carbon.nasa("gr") == "C(gr)"


def test_mixtures_and_blends():
    air = substances.get("dry_air")
    assert air.kind == "mixture" and air.name == "air" and air.abbreviation == "a"
    assert sum(air.components.values()) == pytest.approx(1)
    assert air.M.to("kg/kmol").magnitude == pytest.approx(28.965, abs=0.001)
    assert substances.get("humid_air").abbreviation == "ha"
    assert substances.get("gasoline").kind == "blend"
    assert substances.get("R410A").kind == "mixture"


def test_constants():
    propylene = substances.get("propylene")
    assert propylene.M.to("kg/kmol").magnitude == pytest.approx(42.080, abs=0.001)
    assert propylene.ho_f_molar.to("kJ/kmol").magnitude == pytest.approx(20000, abs=1)
    assert propylene.so_molar.to("kJ/kmol/K").magnitude == pytest.approx(266.67, abs=0.01)
    assert propylene.T_critical.to("K").magnitude == pytest.approx(364.211, abs=0.001)
    assert isinstance(propylene.HHV, Quantity) and propylene.fuel_phase == "g"
    liquid = substances.get("water").formation("l")
    assert liquid.ho_f_molar.to("kJ/kmol").magnitude == pytest.approx(-285830, abs=2)
    with pytest.raises(MissingPropertyError, match="heating value"):
        substances.get("nitrogen").HHV
    with pytest.raises(MissingPropertyError, match="phase 'l'"):
        substances.get("nitrogen").formation("l")


def test_formation_values_match_the_combustion_table():
    from kilojoule.tables import combustion

    table = combustion.Table("formation")
    for name in ("Carbon dioxide", "Water", "Methane", "Propane", "Hydroxyl", "Nitric oxide"):
        sub = substances.get(name)
        assert sub.ho_f_molar.to("kJ/kmol").magnitude == pytest.approx(
            table.ho_f_molar(name, "g").to("kJ/kmol").magnitude, abs=1)
        assert sub.go_f_molar.to("kJ/kmol").magnitude == pytest.approx(
            table.go_f_molar(name, "g").to("kJ/kmol").magnitude, abs=1)


def test_identifiers_are_unique():
    seen = {}
    for sub in substances.all_substances():
        for key in (sub.id, sub.cas, sub.inchikey):
            if key and not (key == sub.cas and key.endswith(("o", "p"))):
                assert seen.setdefault(key, sub) is sub, key


def test_search():
    found = substances.search("butene")
    assert found[0].name in ("1-butene", "isobutene")
    assert substances.get("cis-2-butene") in found


def test_isomers():
    assert {s.name for s in substances.isomers("n-butane")} == {"isobutane"}
    assert substances.isomers("nitrogen") == ()


def test_registry_size():
    assert len(substances.all_substances()) > 1400
    assert len(substances.all_substances("pure")) > 1300


@pytest.mark.parametrize("key, expected", [
    ("H2O(L)", "liquid"), ("H2O(cr)", "solid"), ("H2O", None), ("water", None),
])
def test_condensed_phase_names_nasas_liquid_and_solid_keys(key, expected):
    assert substances.get(key).condensed_phase(key) == expected


def test_a_substance_without_a_gas_has_no_condensed_phase_to_correct():
    """JP-4 is only condensed: its name is the substance, not a phase of a gas"""
    jp4 = substances.get("JP-4")
    assert jp4.condensed_phase("JP-4") is None
    assert jp4.ideal_gas is None
