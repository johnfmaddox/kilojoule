"""kj.equilibrium: Gibbs minimization under the element balances (D67)"""
import math

import numpy as np
import pytest

import kilojoule
from kilojoule import display, params, reactions, substances
from kilojoule._backends import _gibbs
from kilojoule.references import _sources
from kilojoule._setup import configure_processes, configure_states
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.mixtures import Mixture
from kilojoule.units import Quantity

ATM = Quantity(101.325, "kPa")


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


def K(value):
    return Quantity(value, "K")


def mole_fractions(result):
    return {sub.formula: y for sub, y in result.y.items()}


def burner(fuel="CH4", T=298.15):
    kilojoule.processes.add("burner", ["F", "A"], "P", reaction=reactions.complete(fuel))
    for state in "FA":
        kilojoule.T[state], kilojoule.p[state] = K(T), ATM


# ------------------------------------------------------------ the iteration


def test_the_iteration_agrees_with_kp():
    # O2 <-> 2 O at 3000 K and 1 atm, from 1 kmol of O2
    names = ["O2", "O"]
    gases = [reactions._nasa.species(n) for n in names]
    T = 3000.0
    g_RT = [g.h(T) / (reactions.R * T) - g.s(T) / reactions.R for g in gases]
    ln_n, _ = _gibbs.minimize([[2, 1]], g_RT, [2.0], math.log(1.01325))
    y_O = np.exp(ln_n)[1] / np.exp(ln_n).sum()
    K_p = float(reactions.Kp("O2 <-> 2 O", K(T)))
    assert y_O**2 / (1 - y_O) * 1.01325 == pytest.approx(K_p, rel=1e-8)


@pytest.mark.parametrize("T", [298.15, 500, 1000, 2000, 4000, 6000])
def test_it_converges_over_the_fits_range(T):
    # a cooled stoichiometric flame is degenerate: CO2, H2O and N2 alone
    # balance the elements, and the traces' amounts are undetermined
    burner()
    result = kilojoule.equilibrium("P", p=ATM, T=K(T))
    y = mole_fractions(result)
    assert sum(y.values()) == pytest.approx(1)
    if T <= 1000:
        assert y["CO2"] == pytest.approx(1 / 10.52, rel=1e-4)


# ------------------------------------------------------------ fixed T and p


def test_any_reaction_ammonia():
    # not only combustion: N2 + 3 H2 <-> 2 NH3 at 600 K and 10 bar
    kilojoule.N["R", "N2"], kilojoule.N["R", "H2"] = Quantity(1, "kmol"), Quantity(3, "kmol")
    result = kilojoule.equilibrium("S", reactants="R", p=Quantity(10, "bar"), T=K(600),
                                   species=["N2", "H2", "NH3"])
    y = mole_fractions(result)
    K_p = float(reactions.Kp("N2 + 3 H2 <-> 2 NH3", K(600)))
    assert y["NH3"] ** 2 / (y["N2"] * y["H2"] ** 3) / 10**2 == pytest.approx(K_p, rel=1e-6)
    assert kilojoule.N["S", "NH3"].to("kmol").magnitude == pytest.approx(
        result.N[substances.get("NH3")].magnitude)


def test_dissociation_of_combustion_products_satisfies_each_kp():
    burner()
    result = kilojoule.equilibrium("P", p=ATM, T=K(2500))
    y = mole_fractions(result)
    p = 1.01325
    for reaction, value in [
        ("CO2 <-> CO + 1/2 O2", y["CO"] * math.sqrt(y["O2"] * p) / y["CO2"]),
        ("H2O <-> H2 + 1/2 O2", y["H2"] * math.sqrt(y["O2"] * p) / y["H2O"]),
        ("N2 + O2 <-> 2 NO", y["NO"] ** 2 / (y["N2"] * y["O2"])),
    ]:
        assert value == pytest.approx(float(reactions.Kp(reaction, K(2500))), rel=1e-5)


def test_without_reactants_the_state_keeps_its_own_atoms():
    burner()
    atoms = reactions._atoms(kilojoule.states, ["P"])
    kilojoule.equilibrium("P", p=ATM, T=K(2500))
    after = reactions._atoms(kilojoule.states, ["P"])
    for element, n in atoms[0].items():
        assert after[0][element] == pytest.approx(n, rel=1e-4)  # less the traces left out


def test_the_state_gets_its_rows_t_p_and_a_mixture():
    burner()
    result = kilojoule.equilibrium("P", reactants=["F", "A"], p=ATM, T=K(2500))
    rows = {key.substance: value for key, value in kilojoule.N.species.items() if key.state == "P"}
    assert all(result.y[sub] >= reactions.TRACE for sub in rows)
    assert len(rows) < len(result.y)
    total = sum(value.to("kmol").magnitude for value in rows.values())
    assert kilojoule.N["P"].to("kmol").magnitude == pytest.approx(total)
    assert kilojoule.T["P"] == K(2500) and kilojoule.p["P"] == ATM
    assert isinstance(kilojoule.states._state_substance("P"), Mixture)


def test_a_smaller_trace_keeps_more_rows():
    burner()
    kilojoule.equilibrium("P", p=ATM, T=K(2500))
    few = sum(1 for key in kilojoule.N.species if key.state == "P")
    kilojoule.equilibrium("P", p=ATM, T=K(2500), trace=1e-10)
    assert sum(1 for key in kilojoule.N.species if key.state == "P") > few


def test_running_it_again_gives_the_same_rows():
    burner()
    kilojoule.equilibrium("P", reactants=["F", "A"], p=ATM, T=K(2500))
    first = dict(kilojoule.N.species)
    kilojoule.equilibrium("P", reactants=["F", "A"], p=ATM, T=K(2500))
    assert dict(kilojoule.N.species).keys() == first.keys()


def test_the_reaction_run_again_replaces_the_equilibrium_rows():
    burner()
    kilojoule.equilibrium("P", p=ATM, T=K(2500))
    assert ("P", "CO") in kilojoule.N
    burner()
    assert ("P", "CO") not in kilojoule.N
    assert kilojoule.N["P", "CO2"] == Quantity(1, "kmol")


def test_reactants_given_by_substance_and_amount():
    kilojoule.states["F", "substance"] = substances.get("methane")
    kilojoule.N["F"] = Quantity(1, "kmol")
    kilojoule.states["A", "substance"] = substances.get("air")
    kilojoule.m["A"] = Quantity(2 * 28.965 / 0.209476, "kg")  # theoretical air, with its argon
    result = kilojoule.equilibrium("P", reactants=["F", "A"], p=ATM, T=K(2000))
    assert set(result.elements) == {"Ar", "C", "H", "N", "O"}
    assert result.elements["C"].magnitude == pytest.approx(1 + 2 * 0.000319 / 0.209476)
    assert mole_fractions(result)["Ar"] > 0.008


# ------------------------------------------------------------ given h


@pytest.mark.parametrize("fuel, T", [("CH4", 2224.0), ("C3H8", 2264.6), ("H2", 2378.4)])
def test_adiabatic_flame_temperature(fuel, T):
    # NASA CEA gives about 2226, 2267 and 2383 K with air as N2, O2 and Ar
    burner(fuel)
    result = kilojoule.equilibrium("P", reactants=["F", "A"], p=ATM, h=kilojoule.H_in["burner"])
    assert result.problem == "hp"
    assert result.T.to("K").magnitude == pytest.approx(T, abs=0.5)
    assert kilojoule.T["P"] == result.T
    # less the traces left out of the rows: a little against N R T
    scale = kilojoule.N["P"].to("kmol").magnitude * reactions.R * T
    gap = (kilojoule.H_out["burner"] - kilojoule.H_in["burner"]).to("kJ").magnitude
    assert abs(gap) < 1e-4 * scale


def test_h_per_kg_is_the_same():
    burner()
    total = kilojoule.equilibrium("P", reactants=["F", "A"], p=ATM, h=kilojoule.H_in["burner"]).T
    mass = reactions._atoms(kilojoule.states, ["F", "A"])[1]
    per_kg = kilojoule.equilibrium("P", reactants=["F", "A"], p=ATM,
                                   h=kilojoule.H_in["burner"] / Quantity(mass, "kg")).T
    assert per_kg.magnitude == pytest.approx(total.magnitude, rel=1e-9)


def test_an_h_beyond_the_fits_raises():
    burner()
    with pytest.raises(ValueError, match="above"):
        kilojoule.equilibrium("P", reactants=["F", "A"], p=ATM, h=Quantity(1e9, "kJ"))


# ------------------------------------------------------------ what it needs


def test_t_or_h_not_both():
    burner()
    with pytest.raises(ValueError, match="T or h"):
        kilojoule.equilibrium("P", p=ATM, T=K(2000), h=Quantity(0, "kJ"))


def test_it_needs_p_and_t():
    burner()
    with pytest.raises(ValueError, match="pressure"):
        kilojoule.equilibrium("P", T=K(2000))
    with pytest.raises(ValueError, match="T=, h="):
        kilojoule.equilibrium("P", p=ATM)


def test_a_state_of_another_substance_raises():
    burner()
    kilojoule.states["Q", "substance"] = substances.get("water")
    with pytest.raises(ValueError, match="State Q is water"):
        kilojoule.equilibrium("Q", reactants=["F", "A"], p=ATM, T=K(2000))


def test_a_reactant_needs_its_atoms():
    kilojoule.T["F"] = K(300)
    with pytest.raises(ValueError, match="needs its atoms"):
        kilojoule.equilibrium("P", reactants="F", p=ATM, T=K(2000))


def test_species_must_fit_the_elements():
    burner("H2")
    with pytest.raises(ValueError, match="carbon monoxide has C"):
        kilojoule.equilibrium("P", p=ATM, T=K(2000), species=["H2O", "H2", "O2", "N2", "CO"])
    with pytest.raises(ValueError, match="no species has N"):
        kilojoule.equilibrium("P", p=ATM, T=K(2000), species=["H2O", "H2", "O2"])


# ------------------------------------------------------------ shown


def test_showcalc_shows_the_problem_and_the_composition():
    burner()
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    shown = []
    original = display.display
    display.display = lambda *items, **kwargs: shown.extend(getattr(i, "data", str(i)) for i in items)
    try:
        Calculations(namespace=namespace,
                     input_string="kj.equilibrium('P', reactants=['F', 'A'], p=p['F'], "
                                  "T=Quantity(2500, 'K'))")
    finally:
        display.display = original
    text = "\n".join(shown)
    assert "Chemical equilibrium of state P" in text
    assert r"| $\mathrm{CO}_{2}$ |" in text
    assert "NASA RP-1311" in text
    assert "\r" not in text and "\b" not in text


def test_kj_reactions_and_equilibrium_load_on_use():
    assert kilojoule.equilibrium is reactions.equilibrium
    assert kilojoule.reactions is reactions
    with pytest.raises(AttributeError):
        kilojoule.no_such_name


def test_it_cites_rp_1311():
    _sources.clear()
    burner()
    kilojoule.equilibrium("P", p=ATM, T=K(2000))
    assert "Gordon1994" in _sources._USED
