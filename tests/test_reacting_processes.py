"""Reactions as processes (feature 18, D66): a reaction's species fill
the states of a process with several inlets and outlets, and its sums
use the formation basis; reactions with groups, and complete combustion"""

import warnings

import pytest

import kilojoule
from kilojoule import display, params, reactions, substances
from kilojoule._setup import configure_processes, configure_states
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.mixtures import Mixture
from kilojoule.units import Quantity

PROPANE = "C3H8 + 5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 18.8 N2"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    params.reset()
    unknowns.reset()
    configure_states(kilojoule.states, "thermo", "kSI", "K")
    configure_processes(kilojoule.processes, "thermo", "kSI", "K")
    yield
    unknowns.reset()
    params.reset(user_file=False)
    configure_states(kilojoule.states, "thermo", "kSI", "K")
    configure_processes(kilojoule.processes, "thermo", "kSI", "K")
    substances._DECLARED.clear()


def close(value, expected, rel=1e-6):
    return value.to(expected.units).magnitude == pytest.approx(expected.magnitude, rel=rel)


def K(value):
    return Quantity(value, "K")


def kmol(value, species):
    return Quantity(value, f"kmol_{species}")


def burner(**kwargs):
    return kilojoule.processes.add("burner", ["F", "A"], "P", reaction=PROPANE, **kwargs)


def at(state, T, p=101.325):
    kilojoule.T[state], kilojoule.p[state] = K(T), Quantity(p, "kPa")


# ------------------------------------------------------------ reactions


def test_a_reaction_keeps_its_groups():
    reaction = reactions.Reaction(PROPANE)
    get = substances.get
    assert reaction.reactants == [{get("C3H8"): 1}, {get("O2"): 5, get("N2"): pytest.approx(18.8)}]
    assert [list(group) for group in reaction.products] == [[get("CO2")], [get("H2O")], [get("N2")]]
    assert "nitrogen" not in reaction.nu  # on both sides
    assert reactions.parse_groups("2 (A + 1/2 B) -> C") == ([{"A": 2, "B": 1}], [{"C": 1}])


def test_a_species_with_a_phase_isnt_a_group():
    with pytest.raises(ValueError, match="H2O\\(L\\).*ideal gases"):
        reactions.Reaction("H2 + 1/2 O2 -> H2O(L)")


def test_a_grouped_reaction_must_balance():
    with pytest.raises(ValueError, match="doesn't balance"):
        reactions.Reaction("C3H8 + 5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 18 N2")


def test_kp_is_unchanged():
    assert reactions.Kp("CO2 <-> CO + 1/2 O2", K(2500)).magnitude == pytest.approx(0.0368, rel=0.01)


@pytest.mark.parametrize("fuel, air, equation", [
    ("CH4", 1, "CH4 + 2 (O2 + 3.76 N2) -> CO2 + 2 H2O + 7.52 N2"),
    ("C3H8", 1.5, "C3H8 + 7.5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 2.5 O2 + 28.2 N2"),
    ("C2H5OH", 1.1, "C2H5OH + 3.3 (O2 + 3.76 N2) -> 2 CO2 + 3 H2O + 0.3 O2 + 12.408 N2"),
    ("CH4", 4 / 3, "CH4 + 8/3 (O2 + 3.76 N2) -> CO2 + 2 H2O + 2/3 O2 + 752/75 N2"),
])
def test_complete_combustion(fuel, air, equation):
    reaction = reactions.complete(fuel, air=air)
    assert reaction.equation == equation
    assert reaction.air == pytest.approx(air)


def test_complete_combustion_gives_the_air_fuel_ratio():
    reaction = reactions.complete("C8H18", air=1)
    assert reaction.theoretical_O2 == 12.5
    assert f"{reaction.AF.units:~P}" == "kg_a/kg_C8H18"
    assert reaction.AF.magnitude == pytest.approx(15.1, rel=0.01)  # the textbook's 15.1


def test_complete_combustion_needs_the_theoretical_air():
    with pytest.raises(ValueError, match="less than the theoretical air"):
        reactions.complete("CH4", air=0.9)
    with pytest.raises(ValueError, match="C, H, O, N and S"):
        reactions.complete("NaCl")


# ------------------------------------------------------ reacting processes


def test_a_reaction_fills_its_states_species_and_substances():
    process = burner()
    assert process.reaction.equation == PROPANE
    N = kilojoule.N
    assert N["F", "C3H8"] == kmol(1, "C3H8") and N["F"] == kmol(1, "C3H8")
    assert N["A", "O2"] == kmol(5, "O2") and close(N["A", "N2"], kmol(18.8, "N2"))
    assert N["P", "CO2"] == kmol(3, "CO2") and close(N["P", "N2"], kmol(18.8, "N2"))
    assert kilojoule.states._state_substance("F") is substances.get("C3H8")
    for state in "AP":
        mixture = kilojoule.states._state_substance(state)
        assert isinstance(mixture, Mixture) and mixture.species_state == state
    assert f"{N['P'].units:~P}" == "kmol_P"
    P = kilojoule.states._state_substance("P")
    assert {s.formula: y for s, y in P.mole_fractions.items()}["CO2"] == pytest.approx(3 / 25.8)


def test_a_basis_scales_the_amounts():
    burner(basis=Quantity(2, "kmol_C3H8"))
    assert kilojoule.N["P", "CO2"] == kmol(6, "CO2")
    burner(basis=Quantity(1, "kg_C3H8"))
    M = substances.get("C3H8").M.magnitude
    assert kilojoule.N["F", "C3H8"].magnitude == pytest.approx(1 / M)
    assert kilojoule.N["P", "H2O"].magnitude == pytest.approx(4 / M)


@pytest.mark.parametrize("basis, match", [
    (Quantity(1, "kmol_N2"), "both sides"),
    (Quantity(1, "kmol_Ar"), "not in"),
    (Quantity(1, "kmol"), "names one species"),
    (2, "amount of one species"),
])
def test_a_basis_names_a_species_on_one_side(basis, match):
    with pytest.raises((ValueError, TypeError), match=match):
        burner(basis=basis)


def test_any_reaction_works_not_only_combustion():
    kilojoule.processes.add("synthesis", ["N", "H"], "X", reaction="N2 + 3 H2 -> 2 NH3")
    assert kilojoule.N["X", "NH3"] == kmol(2, "NH3")
    assert kilojoule.states._state_substance("X") is substances.get("NH3")
    for state in "NHX":
        at(state, 298.15)
    expected = 2 * substances.get("NH3").ho_f_molar.to("kJ/kmol").magnitude
    assert kilojoule.Delta_H["synthesis"].to("kJ").magnitude == pytest.approx(expected, rel=1e-3)


def test_one_inlet_takes_every_reactant():
    kilojoule.processes.add("combustion", 1, 2, reaction="CH4 + 2 O2 -> CO2 + 2 H2O")
    assert kilojoule.N["1", "CH4"] == kmol(1, "CH4") and kilojoule.N["1", "O2"] == kmol(2, "O2")
    assert kilojoule.N["2", "H2O"] == kmol(2, "H2O")


def test_the_terms_must_fit_the_streams():
    with pytest.raises(ValueError, match="2 reactant terms or groups .* 3 inlets"):
        kilojoule.processes.add("b", ["F", "A", "X"], "P", reaction=PROPANE)
    assert "F" not in kilojoule.N.dict and not kilojoule.N.species


def test_a_state_of_another_substance_raises_and_nothing_is_filled():
    kilojoule.states["A", "substance"] = "air"  # not the textbook's O2 + 3.76 N2
    with pytest.raises(ValueError, match="State A is air.*kj.Mixture\\(species='A'\\)"):
        burner()
    assert not kilojoule.N.species
    assert kilojoule.processes.reaction("burner") is None


def test_a_declared_mixture_of_the_same_composition_is_kept():
    products = Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="Pr")
    kilojoule.states["P", "substance"] = products
    burner()
    assert kilojoule.states._state_substance("P") is products


def test_running_it_again_with_another_reaction_replaces_the_rows():
    burner()
    kilojoule.processes.add("burner", ["F", "A"], "P",
                            reaction="C3H8 + 6 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + O2 + 22.56 N2")
    assert kilojoule.N["P", "O2"] == kmol(1, "O2")
    burner()
    assert ("P", "O2") not in kilojoule.N


def test_the_sums_are_on_the_formation_basis():
    burner()
    at("F", 298.15)
    at("A", 298.15)
    at("P", 1000)
    get = substances.get
    # NASA's propane: h_f = -104,680 kJ/kmol; O2 and N2 are 0 at 25 °C
    assert close(kilojoule.H_in["burner"], Quantity(-104680, "kJ"), rel=2e-3)
    products = 0
    for species, n in [("CO2", 3), ("H2O", 4), ("N2", 18.8)]:
        gas = kilojoule.idealgas.Properties(species, convention="formation")
        products += n * gas.h_molar(T=K(1000)).to(f"kJ/kmol_{species}").magnitude
    assert kilojoule.H_out["burner"].to("kJ").magnitude == pytest.approx(products)
    assert close(kilojoule.Delta_H["burner"], kilojoule.H_out["burner"] - kilojoule.H_in["burner"])
    Q = (kilojoule.H_out["burner"] - kilojoule.H_in["burner"]) / kilojoule.N["F"]
    assert f"{Q.units:~P}" == "kJ/kmol_C3H8"
    assert Q.magnitude == pytest.approx(-1.4354e6, rel=1e-3)
    assert get("C3H8") is kilojoule.states._state_substance("F")


def test_a_states_own_species_values_are_used():
    burner()
    for state, T in (("F", 298.15), ("A", 298.15), ("P", 1000)):
        at(state, T)
    before = kilojoule.H_out["burner"]
    computed = kilojoule.idealgas.Properties("CO2", convention="formation").h_molar(T=K(1000))
    kilojoule.h_molar["P", "CO2"] = Quantity(-360000, "kJ/kmol")  # from a table
    change = 3 * (-360000 - computed.to("kJ/kmol_CO2").magnitude)
    assert kilojoule.H_out["burner"].to("kJ").magnitude == pytest.approx(
        before.to("kJ").magnitude + change)


def test_per_amount_changes_dont_cross_a_reaction():
    kilojoule.processes.add("combustion", 1, 2, reaction="CH4 + 2 O2 -> CO2 + 2 H2O")
    at(1, 298.15)
    at(2, 1500)
    kilojoule.h[1], kilojoule.h[2] = Quantity(-4000, "kJ/kg"), Quantity(-6000, "kJ/kg")
    assert f"{kilojoule.h[2].units:~P}" == "kJ/kg_mix2"
    assert kilojoule.Delta_T["combustion"] == K(1201.85)  # a temperature compares
    assert "combustion" not in kilojoule.Delta_h  # kJ/kg of different substances doesn't
    assert kilojoule.Delta_N["combustion"].magnitude == pytest.approx(0)
    # a closed, rigid tank: Σ N ū, with ū = h̄ - R̄T
    get = kilojoule.idealgas.Properties
    expected = sum(n * get(s, convention="formation").u_molar(T=K(T)).to(f"kJ/kmol_{s}").magnitude
                   for s, n, T in [("CO2", 1, 1500), ("H2O", 2, 1500), ("CH4", -1, 298.15),
                                   ("O2", -2, 298.15)])
    assert kilojoule.Delta_U["combustion"].to("kJ").magnitude == pytest.approx(expected)


def test_entropy_uses_each_species_partial_pressure():
    burner()
    for state, T in (("F", 298.15), ("A", 298.15), ("P", 1000)):
        at(state, T)
    s_CO2 = kilojoule.idealgas.Properties("CO2", convention="formation").s_molar(
        T=K(1000), p=Quantity(101.325 * 3 / 25.8, "kPa"))
    terms = kilojoule.organization.species_terms(kilojoule.states, "P", "s")
    found = {sub.formula: molar for sub, _, molar in terms}
    assert close(found["CO2"], s_CO2)
    assert kilojoule.Delta_S["burner"].to("kJ/K").magnitude > 0


def test_rates_follow_the_states_mass_flow():
    burner()
    for state, T in (("F", 298.15), ("A", 298.15), ("P", 1000)):
        at(state, T)
    M_F = substances.get("C3H8").M.magnitude
    kilojoule.mdot["F"] = Quantity(M_F * 0.01, "kg/s")  # 0.01 kmol/s of propane
    M_A = 5 * 31.998 + 18.8 * 28.0134
    kilojoule.mdot["A"] = Quantity(M_A * 0.01, "kg/s")
    assert close(kilojoule.Hdot_in["burner"], kilojoule.H_in["burner"] * Quantity(0.01, "1/s"),
                 rel=1e-4)


def test_showcalc_writes_the_sums_term_by_term():
    burner()
    for state, T in (("F", 298.15), ("A", 298.15), ("P", 1000)):
        at(state, T)
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    shown = []
    original = display.display
    display.display = lambda *items, **kwargs: shown.extend(getattr(i, "data", str(i)) for i in items)
    try:
        Calculations(namespace=namespace, input_string="Q['burner'] = H_out['burner'] - H_in['burner']")
    finally:
        display.display = original
    text = "\n".join(shown)
    assert r"{ N }_{ \mathrm{CO}_{2},P }  \cdot  { \overline{h} }_{ \mathrm{CO}_{2},P }" in text
    assert r"\right) - \left(" in text  # H_in's terms all subtracted
    assert "\r" not in text
    assert close(kilojoule.Q["burner"], kilojoule.Delta_H["burner"])


def test_a_failed_store_leaves_the_state_as_it_was():
    with pytest.raises(Exception):
        kilojoule.N["P"] = Quantity(25.8, "kmol/kmol_C3H8")
    assert kilojoule.states._state_substance("P") is None
