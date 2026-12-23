"""A notebook's own mixtures, kj.Mixture (feature 18, D62), and the
species table: a states column's second index (D63)"""

import warnings

import pint
import pytest

import kilojoule
from kilojoule import display, idealgas, params, realfluid, setup, substances
from kilojoule._setup import COLUMNS, DIFFERENCE_COLUMNS, configure_processes, configure_states
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations, to_latex
from kilojoule.mixtures import Mixture, components_of
from kilojoule.organization import QuantityTable
from kilojoule.units import Quantity, substances_of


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


def products():
    return Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")


def K(value):
    return Quantity(value, "K")


def kPa(value):
    return Quantity(value, "kPa")


# ------------------------------------------------------------ kj.Mixture


def test_the_package_has_mixture():
    assert kilojoule.Mixture is Mixture


def test_a_mixture_is_a_substance_with_its_fractions_and_molar_mass():
    P = products()
    assert isinstance(P, substances.Substance)
    assert P.kind == "mixture" and P.name == "P" and P.abbreviation == "P"
    y = {sub.formula: value for sub, value in P.mole_fractions.items()}
    assert y == pytest.approx({"CO2": 3 / 25.8, "H2O": 4 / 25.8, "N2": 18.8 / 25.8})
    assert sum(P.mass_fractions.values()) == pytest.approx(1)
    M = sum(y * sub.M.to("kg/kmol").magnitude for sub, y in P.mole_fractions.items())
    assert P.M.to("kg_P/kmol_P").magnitude == pytest.approx(M)
    assert substances_of(P.M) == {P}


def test_the_abbreviation_is_required():
    with pytest.raises(TypeError, match="abbreviation"):
        Mixture({"CO2": 1, "N2": 1})


def test_the_registry_finds_a_mixture_by_abbreviation_and_name():
    P = Mixture({"CO2": 1, "N2": 3}, abbreviation="P", name="products")
    assert substances.get("P") is P and substances.get("products") is P
    assert substances.declared() == {"P": P}


def test_a_mixture_has_units_of_its_own():
    P = products()
    assert Quantity(2, "kmol_P").to("kg_P").magnitude == pytest.approx(2 * P.M.magnitude)
    assert f"{Quantity(1, 'kJ/kmol_P').units:~P}" == "kJ/kmol_P"


def test_declaring_it_again_gives_the_same_substance():
    first = products()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert products() is first


def test_another_composition_under_the_same_abbreviation_replaces_it_with_a_warning():
    first = products()
    with pytest.warns(UserWarning, match="abbreviation names one mixture"):
        lean = Mixture({"CO2": 3, "H2O": 4, "O2": 2, "N2": 26.3}, abbreviation="P")
    assert lean is not first and lean == first  # one substance, one set of units
    assert substances.get("P") is lean
    assert Quantity(1, "kmol_P").to("kg_P").magnitude == pytest.approx(lean.M.magnitude)


@pytest.mark.parametrize("abbreviation", ["air", "water", "a", "w"])
def test_the_abbreviation_cant_be_a_registry_substance(abbreviation):
    with pytest.raises(ValueError, match="in kiloJoule's registry"):
        Mixture({"CO2": 1, "N2": 1}, abbreviation=abbreviation)


def test_the_abbreviation_cant_be_a_component():
    with pytest.raises(ValueError, match="component of the mixture"):
        Mixture({"CO2": 1, "N2": 1}, abbreviation="CO2")


def test_a_mixture_component_adds_its_components():
    R = Mixture({"C3H8": 1, "air": 5 * 4.76}, abbreviation="R")
    names = {sub.name for sub in R.mole_fractions}
    assert names == {"propane", "nitrogen", "oxygen", "argon", "carbon dioxide"}


def test_mass_amounts():
    by_mass = Mixture({"CO2": 44.0095, "N2": 2 * 28.0134}, abbreviation="X", basis="mass")
    y = {sub.formula: value for sub, value in by_mass.mole_fractions.items()}
    assert y == pytest.approx({"CO2": 1 / 3, "N2": 2 / 3}, rel=1e-4)
    with_units = Mixture({"CO2": Quantity(44.0095, "kg"), "N2": Quantity(56.0268, "kg")},
                         abbreviation="X")
    assert with_units.same_as(by_mass)


def test_humid_air_cant_be_a_component():
    with pytest.raises(ValueError, match="depends on its state"):
        Mixture({"humid air": 1}, abbreviation="Z")


def test_model_gives_the_property_object():
    gas = Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P", model="idealgas")
    assert isinstance(gas, idealgas.Properties)
    assert gas.substance is substances.get("P")
    with pytest.raises(ValueError, match="model="):
        Mixture({"CO2": 1}, abbreviation="Q", model="cantera")


# ---------------------------------------------------- property modules


def test_an_ideal_gas_mixture_is_its_components_weighted_on_the_formation_basis():
    P = products()
    gas = idealgas.Properties(P)
    T, p = K(1000), kPa(100)
    h = sum(y * idealgas.Properties(sub, convention="formation").h_molar(T=T).magnitude
            for sub, y in P.mole_fractions.items())
    assert gas.h_molar(T=T).to("kJ/kmol_P").magnitude == pytest.approx(h)
    assert f"{gas.h(T=T).units:~P}" == "kJ/kg_P"
    assert gas.convention == "standard"


def test_gibbs_function_is_h_minus_T_s():
    gas = idealgas.Properties("CO2")
    T, p = K(800), kPa(200)
    g = gas.h(T=T, p=p) - T * gas.s(T=T, p=p)
    assert gas.g(T=T, p=p).to("kJ/kg_CO2").magnitude == pytest.approx(g.magnitude)
    g_molar = gas.h_molar(T=T) - T * gas.s_molar(T=T, p=p)
    assert gas.g_molar(T=T, p=p).magnitude == pytest.approx(g_molar.magnitude)


def test_a_real_fluid_mixture_agrees_with_the_ideal_gas_at_low_pressure():
    P = products()
    real, ideal = realfluid.Properties(P), idealgas.Properties(P)
    T, p = K(1000), kPa(100)
    assert real.h_molar(T=T, p=p).magnitude == pytest.approx(ideal.h_molar(T=T).magnitude,
                                                            abs=20)
    assert real.s_molar(T=T, p=p).magnitude == pytest.approx(
        ideal.s_molar(T=T, p=p).magnitude, abs=0.05)
    assert f"{real.h(T=T, p=p).units:~P}" == "kJ/kg_P"


def test_a_real_fluid_mixture_needs_coolprops_interaction_parameters():
    X = Mixture({"neon": 1, "ethanol": 1}, abbreviation="X")
    with pytest.raises(ValueError, match="no binary interaction parameters for ethanol with neon"):
        realfluid.Properties(X)


def test_a_real_fluid_mixture_needs_each_component_in_coolprop():
    X = Mixture({"OH": 1, "N2": 1}, abbreviation="X")
    with pytest.raises(ValueError, match="CoolProp has no equation of state for"):
        realfluid.Properties(X)


def test_components_of():
    assert components_of(substances.get("water")) is None
    air = components_of(substances.get("air"))
    assert sum(air.values()) == pytest.approx(1) and substances.get("N2") in air
    assert set(components_of(substances.get("humid air")).values()) == {None}


# -------------------------------------------------- mixture rules (D19)


def test_fractions_cancel_next_to_a_pressure_and_amounts_add_to_the_mixtures():
    products()
    y_CO2 = Quantity(0.1, "kmol_CO2/kmol_P")
    assert f"{(y_CO2 * kPa(200)).units:~P}" == "kPa"
    M = Quantity(4.4, "kg_CO2/kmol_P") + Quantity(20, "kg_N2/kmol_P")
    assert f"{M.units:~P}" == "kg_P/kmol_P"
    with pytest.raises(pint.DimensionalityError):
        Quantity(4.4, "kg_CO2/kmol_P") + Quantity(1, "kg_Ar/kmol_P")


# ---------------------------------------------------------- species (D63)


def star():
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    return namespace


def test_the_species_columns_exist_but_arent_shown():
    assert {"p_i", "h_molar", "s_molar", "g_molar"} <= COLUMNS.keys()
    assert "Delta_h_molar" in DIFFERENCE_COLUMNS and "Delta_p_i" not in DIFFERENCE_COLUMNS
    setup("thermo", quiet=True)
    assert "p_i" not in kilojoule.states.columns
    names = star()
    assert names["p_i"] is kilojoule.states.dict["p_i"]


def test_a_species_entry_is_a_second_index():
    N = kilojoule.N
    N[2, "CO2"] = 3
    assert N[2, "CO2"] == Quantity(3, "kmol_CO2")
    assert (2, "CO2") in N and 2 not in N
    assert N[2, "carbon dioxide"] is N[2, "CO2"]
    assert kilojoule.states.rows == ["2"]


def test_a_states_column_takes_no_other_two_part_index():
    with pytest.raises(KeyError, match="species"):
        kilojoule.T[2, 3] = 300
    with pytest.raises(substances.UnknownSubstanceError):
        kilojoule.T[2, "unobtainium"] = 300


def test_a_species_value_of_another_substance_raises():
    with pytest.raises(pint.DimensionalityError):
        kilojoule.N[2, "CO2"] = Quantity(1, "kmol_N2")


def test_a_plain_fraction_takes_on_its_states_mixture():
    P = products()
    y = kilojoule.y
    y["P", "N2"] = 0.7
    assert y["P", "N2"].dimensionless  # no substance yet
    kilojoule.states["P", "substance"] = P
    assert f"{y['P', 'N2'].units:~P}" == "kmol_N2/kmol_P"
    kilojoule.mf["P", "CO2"] = 0.2
    assert f"{kilojoule.mf['P', 'CO2'].units:~P}" == "kg_CO2/kg_P"
    assert f"{(y['P', 'N2'] * kPa(100)).units:~P}" == "kPa"


def test_a_species_must_be_a_component_of_its_states_mixture():
    kilojoule.states[1, "substance"] = "air"
    kilojoule.y[1, "N2"] = 0.78
    with pytest.raises(ValueError, match="it has no carbon monoxide"):
        kilojoule.y[1, "CO"] = 0.1
    kilojoule.states[2, "substance"] = "water"
    with pytest.raises(ValueError, match="not a mixture"):
        kilojoule.y[2, "H2O"] = 1


def test_a_pure_substance_for_a_state_with_species_raises_and_changes_nothing():
    kilojoule.y[4, "H2O"] = 0.1
    with pytest.raises(ValueError, match="not a mixture"):
        kilojoule.states[4, "substance"] = "water"
    assert kilojoule.states._state_substance("4") is None


def test_fix_fills_a_mixture_states_species_when_first_used():
    P = products()
    gas = idealgas.Properties(P)
    states = kilojoule.states
    states.fix("P", gas, T=K(1500), p=kPa(100))
    kilojoule.N["P"] = 25.8
    assert "P" not in states._species_shown
    assert "CO2" not in states.display(show=False)  # one row until used
    assert kilojoule.y["P", "CO2"].magnitude == pytest.approx(3 / 25.8)
    assert kilojoule.p_i["P", "H2O"].to("kPa").magnitude == pytest.approx(400 / 25.8)
    assert kilojoule.N["P", "N2"].to("kmol_N2").magnitude == pytest.approx(18.8)
    # each species at T and its partial pressure, on the formation basis
    h_mix = sum(kilojoule.y["P", sub] * kilojoule.h_molar["P", sub] for sub in P.mole_fractions)
    assert h_mix.to("kJ/kmol_P").magnitude == pytest.approx(gas.h_molar(T=K(1500)).magnitude)
    s_mix = sum(kilojoule.y["P", sub] * kilojoule.s_molar["P", sub] for sub in P.mole_fractions)
    assert s_mix.to("kJ/kmol_P/K").magnitude == pytest.approx(
        gas.s_molar(T=K(1500), p=kPa(100)).magnitude)
    g = kilojoule.g_molar["P", "CO2"]
    assert g == kilojoule.h_molar["P", "CO2"] - K(1500) * kilojoule.s_molar["P", "CO2"]
    html = states.display(show=False)
    for species in (r"\mathrm{CO}_{2}", r"\mathrm{H}_{2}\mathrm{O}", r"\mathrm{N}_{2}"):
        assert f"$\\quad {species}$" in html
    assert html.index(r"\mathrm{CO}_{2}") < html.index(r"\mathrm{N}_{2}")


def test_a_value_set_after_fix_wins():
    P = products()
    states = kilojoule.states
    states.fix("P", idealgas.Properties(P), T=K(1500), p=kPa(100))
    kilojoule.y["P", "CO2"] = 0.5
    assert kilojoule.y["P", "CO2"].magnitude == 0.5
    assert kilojoule.y["P", "N2"].magnitude == pytest.approx(18.8 / 25.8)


def test_air_states_stay_one_row():
    states = kilojoule.states
    states.fix(1, idealgas.Properties("air"), T=K(300), p=kPa(100))
    states.fix(2, idealgas.Properties("air"), T=K(600), p=kPa(800))
    text = str(states)
    assert "N2" not in text and len(text.splitlines()) == 3
    assert kilojoule.y[2, "O2"].magnitude == pytest.approx(0.209476, rel=1e-3)
    text = str(states)
    assert "  O2" in text and text.index("  N2") > text.index("\n2 ")


def test_deleting_a_state_or_setup_removes_its_species():
    kilojoule.N[2, "CO2"] = 1
    del kilojoule.states[2]
    assert (2, "CO2") not in kilojoule.N and not len(kilojoule.states)
    kilojoule.N[3, "CO2"] = 1
    setup("thermo", quiet=True)
    assert (3, "CO2") not in kilojoule.N


def test_a_table_of_its_own_has_species_too():
    table = QuantityTable({"T": "K", "N": "kmol"}, unit_system="kSI")
    table.dict["N"][1, "CO2"] = 2
    assert table.dict["N"][1, "CO2"] == Quantity(2, "kmol_CO2")
    assert "CO2" in str(table)


# ------------------------------------------------------------ LaTeX


@pytest.mark.parametrize("name, latex", [
    ("y[2,'CO2']", r"{ y }_{ \mathrm{CO}_{2},2 }"),
    ("p_i['P','H2O']", r"{ p }_{ \mathrm{H}_{2}\mathrm{O},P }"),
    ("h_molar[3,'N2']", r"{ \overline{h} }_{ \mathrm{N}_{2},3 }"),
])
def test_a_species_entry_is_written_species_first(name, latex):
    assert to_latex(name, namespace={}) == latex


def run(source, namespace):
    shown = []
    original = display.display
    display.display = lambda *items, **kwargs: shown.extend(getattr(i, "data", str(i)) for i in items)
    try:
        Calculations(namespace=namespace, input_string=source)
    finally:
        display.display = original
    return "\n".join(shown)


def test_showcalc_writes_species_first():
    setup("thermo", quiet=True)
    namespace = star()
    kilojoule.p["P"] = kPa(100)
    text = run("y['P','CO2'] = 0.12\np_i['P','CO2'] = y['P','CO2']*p['P']", namespace)
    assert r"{y}_{ \mathrm{CO}_{2},P }" in text
    assert r"{p}_{ \mathrm{CO}_{2},P }" in text
    assert kilojoule.p_i["P", "CO2"] == kPa(12)


def test_an_undefined_name_with_a_species_index_is_a_states_column():
    setup("thermo", quiet=True)
    namespace = star()
    run("x_i[2, 'CO2'] = 0.3\nQ_loss[2, 3] = Quantity(5, 'kJ')", namespace)
    assert namespace["x_i"] is kilojoule.states.dict["x_i"]
    assert namespace["Q_loss"] is kilojoule.processes.dict["Q_loss"]


def test_a_state_named_like_a_substance_is_ambiguous_in_a_new_name():
    setup("thermo", quiet=True)
    namespace = star()
    kilojoule.T["air"] = K(300)
    with pytest.raises(ValueError, match="a state and a substance"):
        unknowns._species_index((1, "air"), kilojoule.states)
