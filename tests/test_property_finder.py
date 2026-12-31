"""What an editor's Properties view shows (kilojoule._property_finder): the
list of substances and materials, one of them, a state looked up, and the
code for a notebook"""

import pytest

import kilojoule
from kilojoule import _property_finder as finder
from kilojoule import realfluid, solid
from kilojoule.snippets._syntax import stops, text_of
from kilojoule.units import Quantity


@pytest.fixture(autouse=True)
def units(setup_undone):
    kilojoule.setup("thermo", T="degC", quiet=True)


def one(name, kind):
    return next(item for item in finder.items() if item.name == name and item.kind == kind)


def test_the_list_has_every_property_modules_substances_once():
    items = finder.items()
    assert len({item.id for item in items}) == len(items)
    counts = {kind: count for kind, _, count in finder.kinds()}
    assert counts["fluid"] == len(realfluid.fluids()) and counts["liquid"] == len(realfluid.liquids())
    assert counts["solid"] == len(solid.materials()) and counts["surface"] == len(solid.surfaces())
    assert counts["humid air"] == 1 and counts["gas"] > 1000
    # in the order of the kinds, the gases only NASA has last
    assert [item.kind for item in items] == sorted((item.kind for item in items), key=list(finder.KINDS).index)
    assert one("water", "fluid").models == ("realfluid", "idealgas") and one("R134a", "fluid").models == ("realfluid",)
    assert one("copper", "solid").detail == "metal" and one("black paint, Parsons", "surface").detail == "paint"


@pytest.mark.parametrize("words, first", [
    ("water", "water"), ("H2O", "water"), ("r134a", "R134a"), ("carbon dioxide", "carbon dioxide"), ("co2", "carbon dioxide"),
    ("CO", "carbon monoxide"), ("7732-18-5", "water"), ("stainless 304", "stainless steel 304"), ("engine oil", "SAE 30 engine oil"),
    ("humid", "humid air"), ("black paint", "black paint, Chemglaze Z306"), ("copper", "copper"),
])
def test_a_search_finds_names_formulas_and_numbers(words, first):
    assert finder.find(words)[0].name == first


def test_a_search_can_be_kept_to_a_kind_and_finds_nothing_quietly():
    assert {item.kind for item in finder.find("copper")} == {"solid", "surface"}
    assert {item.kind for item in finder.find("copper", "surface")} == {"surface"}
    assert finder.find("no such substance") == []
    assert {kind: count for kind, _, count in finder.kinds("copper") if count} == {"solid": 3, "surface": 4}


def test_every_one_listed_loads_and_what_is_shown_of_it_is_written():
    for item in finder.items():
        if item.kind == "compressible":  # a calculator: it has its own tests, below
            continue
        for model in item.models:
            finder.load(item, model)
        if item.kind != "gas":  # (these are 1,200 of a kind: a few stand for them)
            head, tail = finder.about(item)
            assert head.startswith(f"## {item.name}") and "### In a notebook" in tail, item.name
            assert item.variable.isidentifier(), item.name
    for item in finder.find("", "gas")[::150]:
        assert "ideal gas" in finder.about(item)[0]
    with pytest.raises(ValueError, match="no ideal gas properties"):
        finder.load(one("R134a", "fluid"), "idealgas")


def test_the_example_code_runs_with_values_of_the_readers_own():
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    names = {"kj": kilojoule, "T_1": Quantity(150, "degC"), "p_1": Quantity(100, "kPa"), "p_2": Quantity(500, "kPa"),
             "p_3": Quantity(10, "kPa"), "s_1": Quantity(7.6, "kJ/kg/K"), "T_s": Quantity(300, "K"), "phi_1": 0.5}
    for name, kind in (("water", "fluid"), ("humid air", "humid air"), ("SAE 30 engine oil", "liquid"), ("copper", "solid"),
                       ("black paint, Parsons", "surface"), ("hydroxyl", "gas")):
        for code in finder.examples(one(name, kind)):
            given = dict(names)
            if "idealgas" in code:
                given["s_1"] = eval(code.splitlines()[0].split(" = ")[1], {"kj": kilojoule}).s(T=given["T_1"], p=given["p_1"])
            if kind in ("liquid", "humid air"):
                given["T_1"] = Quantity(30, "degC")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(code, given)  # raises if a line of it doesn't run
    matplotlib.pyplot.close("all")


def test_a_state_is_looked_up_in_the_notebooks_units():
    water = one("water", "fluid")
    told = finder.state(water, "realfluid", [{"name": "T", "value": "100", "units": "degC"}, {"name": "x", "value": "1", "units": ""}])
    found = {row["name"]: row["text"] for row in told["rows"]}
    assert found["specific_enthalpy"] == "2675.6 kJ/kg" and found["pressure"] == "101.42 kPa"
    assert found["specific_volume"] == "1.6718 m³/kg" and found["phase"] == "two-phase"
    # by its full name, with the symbol the notebook writes it as; a short name says the same thing
    assert [row["name"] for row in told["rows"] if row["given"]] == ["temperature", "quality"] and found["temperature"] == "100 °C"
    assert [told["rows"][2][k] for k in ("name", "symbol", "words")] == ["specific_enthalpy", "h", "specific enthalpy"]
    full = [{"name": "temperature", "value": "100", "units": "degC"}, {"name": "quality", "value": "1", "units": ""}]
    assert finder.state(water, "realfluid", full) == told and "CoolProp" in told["source"] and told["message"] == ""
    # the gas alone: what depends on temperature only, without a pressure
    gas = {row["name"]: row["text"] for row in finder.state(water, "idealgas", [{"name": "T", "value": "100", "units": "degC"}])["rows"]}
    assert gas["specific_enthalpy"].endswith("kJ/kg") and "specific_entropy" not in gas and "isobaric_specific_heat" in gas
    # each kind has its own
    assert {r["name"] for r in finder.state(one("copper", "solid"), None, [{"name": "T", "value": "300", "units": "K"}])["rows"]} >= {
        "thermal_conductivity", "isobaric_specific_heat", "density"}
    assert {r["name"]: r["text"] for r in finder.state(one("black paint, Parsons", "surface"), None, [])["rows"]} == {
        "total_normal_emissivity": "0.91", "solar_absorptivity": "0.98"}
    humid = {r["name"]: r["text"] for r in finder.state(finder.get("humidair"), None, [
        {"name": "T", "value": "25", "units": "degC"}, {"name": "rel_hum", "value": "0.5", "units": ""}])["rows"]}
    assert humid["humidity_ratio"].startswith("0.0099") and humid["wet_bulb_temperature"].endswith("°C")
    oil = finder.state(one("SAE 30 engine oil", "liquid"), None, [{"name": "T", "value": "80", "units": "degC"}])
    assert {"density", "dynamic_viscosity", "prandtl_number"} <= {r["name"] for r in oil["rows"]}


def test_humid_airs_state_is_two_properties_at_a_pressure():
    humid = finder.get("humidair")
    form = finder.form("humidair")
    assert form["count"] == 2 and form["fixed"] == [{"name": "pressure", "words": "pressure", "value": "1", "units": "atm"}]
    assert finder.form("realfluid")["fixed"] == []  # a fluid's pressure is one of its two
    state = [{"name": "temperature", "value": "25", "units": "degC"}, {"name": "relative_humidity", "value": "0.5", "units": ""}]

    def omega(*pressure):
        told = finder.state(humid, None, [*pressure, *state])
        return {row["name"]: row["text"] for row in told["rows"]}, [row["name"] for row in told["rows"] if row["given"]], told["message"]

    at_sea, given, _ = omega({"name": "p", "value": "1", "units": "atm"})
    assert at_sea["humidity_ratio"] == "0.0099257 kg/kg" and given == ["pressure", "temperature", "relative_humidity"] and at_sea["pressure"] == "1 atm"
    higher, *_ = omega({"name": "p", "value": "80", "units": "kPa"})  # thinner air holds more water for the same relative humidity
    assert higher["humidity_ratio"] == "0.012617 kg/kg" and higher["pressure"] == "80 kPa"
    assert omega({"name": "p", "value": "", "units": "atm"})[0]["humidity_ratio"] == at_sea["humidity_ratio"]  # left blank: the object's own, 1 atm
    # the pressure alone, or with one more, isn't a state; nor is one in the wrong units
    assert "Give 2 values, besides the pressure," in finder.state(humid, None, [{"name": "p", "value": "80", "units": "kPa"}, state[0]])["message"]
    assert "'degC' aren't units of pressure" in omega({"name": "p", "value": "80", "units": "degC"})[2]
    # the lookup's code gives the pressure with the state, and what the view showed
    code = text_of(finder.code(humid, None, "kj", "lookup", [{"name": "p", "value": "80", "units": "kPa"}, *state], "humidity_ratio"))
    assert code == ('%%kilojoule\np_1 = Quantity(80, "kPa")\nT_1 = Quantity(25, "degC")\nphi_1 = 0.5\n'
                    "omega_1 = humid_air.humidity_ratio(temperature=T_1, relative_humidity=phi_1, pressure=p_1)")
    names = {"Quantity": Quantity, "humid_air": finder.load(humid)}
    exec(code.removeprefix("%%kilojoule\n"), names)
    assert f"{names['omega_1'].magnitude:.5g}" == "0.012617"
    blank = text_of(finder.code(humid, None, "kj", "lookup", [{"name": "p", "value": "", "units": "atm"}, *state], "h", magic=False))
    assert blank == 'T_1 = Quantity(25, "degC")\nphi_1 = 0.5\nh_1 = humid_air.specific_enthalpy(temperature=T_1, relative_humidity=phi_1)'


def test_a_state_that_cant_be_looked_up_says_why():
    water = one("water", "fluid")
    for given, why in (
            ([{"name": "T", "value": "100", "units": "degC"}], "Give 2 values"),
            ([{"name": "T", "value": "hot", "units": "degC"}, {"name": "x", "value": "1"}], "'hot' isn't a number"),
            ([{"name": "T", "value": "100", "units": "kPa"}, {"name": "x", "value": "1"}], "'kPa' aren't units of temperature"),
            ([{"name": "T", "value": "100", "units": "furlongs"}, {"name": "x", "value": "1"}], "aren't units of temperature")):
        told = finder.state(water, "realfluid", given)
        assert told["rows"] == [] and why in told["message"], told
    cold = finder.state(one("SAE 30 engine oil", "liquid"), None, [{"name": "T", "value": "-100", "units": "degC"}])
    assert cold["rows"] == [] and cold["message"]


def test_the_code_loads_it_or_looks_up_a_state_with_its_number_typed_once():
    water = one("water", "fluid")
    assert finder.code(water) == '${1:water} = kj.realfluid.Properties("water")$0'
    assert text_of(finder.code(water, "idealgas", "kilojoule")) == 'water_gas = kilojoule.idealgas.Properties("water")'
    assert text_of(finder.code(finder.get("humidair"))) == "humid_air = kj.humidair.Properties()"
    assert text_of(finder.code(one("black paint, Parsons", "surface"))) == 'black_paint = kj.solid.Surface("black paint, Parsons")'
    given = [{"name": "T", "value": "100", "units": "degC"}, {"name": "x", "value": "1", "units": ""}]
    code = finder.code(water, "realfluid", "kj", "lookup", given, "s")
    assert text_of(code) == '%%kilojoule\nT_1 = Quantity(100, "degC")\nx_1 = 1\ns_1 = water.specific_entropy(temperature=T_1, quality=x_1)'
    assert stops(code) == {1: "1", 2: "water", 0: ""} and code.count("$1") == 4
    # the same from the full names, which are what the view has
    full = [{"name": "temperature", "value": "100", "units": "degC"}, {"name": "quality", "value": "1", "units": ""}]
    assert finder.code(water, "realfluid", "kj", "lookup", full, "specific_entropy") == code
    # without a value yet, a place for it; among other code, no magic line; a property by its own symbol
    blank = finder.code(one("copper", "solid"), None, "kj", "lookup", [{"name": "T", "value": "", "units": "K"}], "emissivity", magic=False)
    assert text_of(blank) == 'T_1 = Quantity(..., "K")\nepsilon_1 = copper.total_hemispherical_emissivity(temperature=T_1)'
    with pytest.raises(ValueError, match="no 'quality'"):
        finder.code(one("copper", "solid"), None, "kj", "lookup", [], "x")
    # and the lookup it writes gives what the view showed
    names = {"kj": kilojoule, "Quantity": Quantity, "water": finder.load(water)}
    exec(text_of(code).removeprefix("%%kilojoule\n"), names)
    assert f"{names['s_1'].magnitude:.4f}" == "7.3541"


def test_every_property_is_listed_by_its_full_name_and_written_with_the_courses_symbols():
    from kilojoule import aliases

    for model in finder._STATES:
        form = finder.form(model)
        names = {row["name"] for part in ("fixed", "given", "finds") for row in form[part]} | set(form["start"])
        assert all(name in aliases._NAMES for name in names), model
        assert set(form["start"]) <= {row["name"] for row in form["given"]}
    given = [{"name": "temperature", "value": "300", "units": "K"}]
    kilojoule.setup("thermo", nomenclature={"thermal_conductivity": "lambda_"}, quiet=True)
    copper = one("copper", "solid")
    rows = {row["name"]: row["symbol"] for row in finder.state(copper, None, given)["rows"]}
    assert rows["thermal_conductivity"] == "lambda_" and rows["density"] == "rho"
    code = text_of(finder.code(copper, None, "kj", "lookup", given, "thermal_conductivity", magic=False))
    assert code.endswith("lambda__1 = copper.thermal_conductivity(temperature=T_1)")


def test_the_sources_name_each_property_in_words():
    told = finder.state(one("copper", "solid"), None, [{"name": "temperature", "value": "300", "units": "K"}])
    assert "- thermal conductivity: " in told["source"] and "- density: " in told["source"]
    paint = finder.about(one("black paint, Parsons", "surface"))[1]
    assert "- total normal emissivity: " in paint and "- solar absorptivity: " in paint


# ------------------------------------------------- compressible flow calculators

def typed(**values):
    """The form's rows for these values, angles in degrees"""
    return [{"name": name, "value": str(value), "units": finder.calculator.QUANTITIES[name][2]} for name, value in values.items()]


def found(name, model=None, **values):
    """What a calculator finds, each value as a number by its name; or its message"""
    state = finder.state(one(name, "compressible"), model, typed(**values))
    return state["message"] or {row["name"]: float(row["text"].split()[0]) for row in state["rows"]}


def test_the_compressible_flow_calculators_are_in_the_list():
    counts = {kind: count for kind, _, count in finder.kinds()}
    assert counts["compressible"] == 7 and finder.KINDS["compressible"] == "Compressible flow"
    assert finder.find("normal shock")[0].name == "Normal shock" and finder.find("gas tables", "compressible")
    oblique = one("Oblique shock", "compressible")
    assert oblique.models == ("oblique_weak", "oblique_strong") and oblique.detail == "kj.compressible.ObliqueShock"
    form = finder.form("oblique_weak")
    assert form["count"] == 2 and form["start"] == ["Mach_number_ahead", "deflection"] and form["values"]["deflection"] == "10"
    assert form["fixed"] == [{"name": "heat_capacity_ratio", "words": "ratio of specific heats", "units": "", "value": "1.4"}]
    assert {"name": "shock_angle", "words": "angle of the shock to the flow ahead", "units": "deg"} in form["given"]
    head, tail = finder.about(one("Normal shock", "compressible"), "kilo")
    assert head.startswith("## Normal shock") and "shock = kilo.compressible.NormalShock(gamma, Ma=Ma_1)" in tail
    assert "`normal_shock`" in tail
    with pytest.raises(ValueError, match="is a calculator"):
        finder.load(oblique)


def test_a_calculator_finds_a_gas_tables_row_from_any_of_its_values():
    row = found("Normal shock", Mach_number_ahead=2)
    assert row == pytest.approx({"heat_capacity_ratio": 1.4, "Mach_number_ahead": 2, "pressure_ratio": 4.5, "Mach_number_behind": 0.57735,
                                 "temperature_ratio": 1.6875, "density_ratio": 2.6667, "stagnation_pressure_ratio_across": 0.72087,
                                 "pitot_pressure_ratio": 5.6404}, rel=1e-4)
    for name in ("Mach_number_behind", "pressure_ratio", "stagnation_pressure_ratio_across"):
        assert found("Normal shock", **{name: row[name]})["Mach_number_ahead"] == pytest.approx(2, rel=1e-4)
    flow = found("Isentropic flow", Mach_number=2)
    assert flow["area_ratio"] == pytest.approx(1.6875) and flow["Mach_angle"] == 30 and flow["Prandtl_Meyer_angle"] == pytest.approx(26.38)
    assert found("Isentropic flow", area_ratio_supersonic=1.6875)["Mach_number"] == pytest.approx(2)
    slow = found("Isentropic flow", area_ratio_subsonic=1.6875)
    assert 0.3 < slow["Mach_number"] < 0.4 and "Mach_angle" not in slow
    assert found("Isentropic flow", Mach_number=slow["Mach_number"])["area_ratio"] == pytest.approx(1.6875, rel=1e-3)
    assert found("Isentropic flow", Mach_angle=30)["Mach_number"] == pytest.approx(2)
    # the ratio of specific heats is the form's, and changes the answer
    assert found("Isentropic flow", heat_capacity_ratio=1.667, Mach_number=2)["stagnation_temperature_ratio"] == pytest.approx(2.334)
    weak = found("Oblique shock", Mach_number_ahead=2, deflection=10)
    strong = found("Oblique shock", "oblique_strong", Mach_number_ahead=2, deflection=10)
    assert weak["shock_angle"] == pytest.approx(39.314) and strong["shock_angle"] == pytest.approx(83.7)
    assert found("Oblique shock", Mach_number_ahead=2, shock_angle=39.314)["deflection"] == pytest.approx(10, rel=1e-4)
    fan = found("Expansion fan", Mach_number_ahead=2, turn=15)
    assert found("Expansion fan", Mach_number_ahead=2, Mach_number_behind=fan["Mach_number_behind"])["turn"] == pytest.approx(15, rel=1e-3)
    assert found("Shock on a cone", Mach_number_ahead=2, cone_half_angle=10)["shock_angle"] == pytest.approx(31.206)
    duct = found("Fanno flow", Mach_number=0.5)
    assert duct["friction_length"] == pytest.approx(1.0691) and duct["pressure_to_sonic"] == pytest.approx(2.1381)
    assert found("Fanno flow", friction_length_subsonic=0.3)["Mach_number"] == pytest.approx(0.65917)
    assert found("Fanno flow", friction_length_supersonic=0.3)["Mach_number"] == pytest.approx(1.9833)
    heated = found("Rayleigh flow", Mach_number=0.5)
    assert heated["stagnation_temperature_to_sonic"] == pytest.approx(0.69136)
    assert found("Rayleigh flow", stagnation_temperature_to_sonic_supersonic=0.8)["Mach_number"] == pytest.approx(1.9674)


def test_a_calculator_says_what_it_cannot_find():
    assert found("Normal shock") == "Give a value, besides the ratio of specific heats, to find the others."
    assert found("Oblique shock", Mach_number_ahead=2) == "Give 2 values, besides the ratio of specific heats, to find the others."
    assert "stands off the body" in found("Oblique shock", Mach_number_ahead=2, deflection=30)
    assert found("Normal shock", Mach_number_ahead=0.8) == "A shock needs a Mach number above 1 ahead of it; this one is 0.8."
    assert found("Normal shock", Mach_number_ahead="two") == "The Mach number ahead: 'two' isn't a number."
    assert "above 1" in found("Isentropic flow", heat_capacity_ratio=1, Mach_number=2)
    assert "no attached shock" in found("Shock on a cone", Mach_number_ahead=2, cone_half_angle=50).lower()
    wrong = finder.state(one("Oblique shock", "compressible"), None,
                         [{"name": "Mach_number_ahead", "value": "2", "units": ""}, {"name": "deflection", "value": "10", "units": "m"}])
    assert wrong["message"] == "The angle the flow turns through: 'm' aren't units of an angle, such as deg."


@pytest.mark.parametrize("id, model", [(id, model) for id, models in finder.calculator.ENTRIES.items() for model in models])
def test_a_calculators_code_finds_what_the_view_shows(id, model):
    item = finder.get(id)
    form = finder.form(model)
    given = typed(heat_capacity_ratio=1.4, **{name: form["values"][name] for name in form["start"]})
    shown = {row["name"]: float(row["text"].split()[0]) for row in finder.state(item, model, given)["rows"]}
    snippet = finder.code(item, model, "kj", "load", given, None, True)
    assert snippet.endswith("$0") and not stops(snippet.removesuffix("$0")) and not text_of(snippet).startswith("%%")
    made = {"kj": kilojoule, "Quantity": Quantity}
    exec(text_of(snippet), made)  # noqa: S102  (the calculator's own lines)
    for name in form["finds"]:
        variable = finder.calculator.QUANTITIES[name["name"]][3]
        if variable in made and name["name"] in shown:
            value = made[variable]
            assert float(getattr(value, "magnitude", value)) == pytest.approx(shown[name["name"]], rel=1e-4), name
    # one value, in a %%kilojoule cell
    one_value = text_of(finder.code(item, model, "kj", "lookup", given, form["finds"][0]["name"], True))
    assert one_value.startswith("%%kilojoule\ngamma = 1.4\n") and one_value.count("\n") < text_of(snippet).count("\n") + 1
    # with nothing typed, its example
    assert text_of(finder.code(item, model, "kj", "load", [], None, False)) == text_of(snippet)


def test_a_calculators_code_from_a_value_its_tool_does_not_take():
    item = one("Normal shock", "compressible")
    code = text_of(finder.code(item, None, "kj", "lookup", typed(pressure_ratio=4.5), "temperature_ratio", False))
    assert code == ("gamma = 1.4\np_ratio = 4.5\nMa_1 = 2   # found from the pressure behind over pressure ahead\n"
                    "shock = kj.compressible.NormalShock(gamma, Ma=Ma_1)\nT_ratio = shock.T_ratio")
    with pytest.raises(ValueError, match="one of the values given"):
        finder.code(item, None, "kj", "lookup", typed(pressure_ratio=4.5), "pressure_ratio", False)
    strong = text_of(finder.code(one("Oblique shock", "compressible"), "oblique_strong", "kj", "load",
                                 typed(Mach_number_ahead=3, shock_angle=80), None, False))
    assert 'beta = Quantity(80, "deg")\nshock = kj.compressible.ObliqueShock(gamma, Ma=Ma_1, beta=beta, strong=True)' in strong
