# -*- coding: utf-8 -*-
"""The nomenclature (kilojoule.nomenclature): the symbol each full name is
shown and written as, by default and as a course changes it"""

import pytest

import kilojoule
from kilojoule import aliases, nomenclature, params, setup
from kilojoule._params import ParameterError
from kilojoule._setup import (
    COLUMNS, FULL_NAMES, PRESET_ONLY_COLUMNS, PRESET_ONLY_DIFFERENCES, UNEXPORTED_COLUMNS, full_names, short_name)

#: columns that have names only under their preset (dynamics): their keys are their full names
PRESET_ONLY = {*PRESET_ONLY_COLUMNS, *PRESET_ONLY_DIFFERENCES}
from kilojoule.display import Calculations, to_latex
from kilojoule.units import Quantity

C = r"\mathrm{{}^{\circ}C}"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    params.reset()
    yield
    params.reset(user_file=False)
    kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")
    kilojoule._setup.bind_names()


def notebook(*lines):
    """A notebook's names after its two import lines and `lines`"""
    namespace = {}
    exec("\n".join(["import kilojoule as kj", "from kilojoule.symbols import *", *lines]), namespace)
    return namespace


def shown(code, namespace):
    calc = Calculations(namespace=namespace, input_string=code, progression=True)
    return [" ".join(part.split()) for part in calc.cell_output.split("\\end{align}")[:-1]]


# ------------------------------------------------------------ the defaults


def test_the_defaults_have_a_symbol_for_every_full_name():
    for name in aliases.NAMES:
        if name != "phase":  # a word, not a quantity
            assert nomenclature.symbol(name), name
    for name in full_names():
        assert short_name(name), name
    for name, short in nomenclature.current().items():
        assert name.isidentifier() and short.isidentifier() and name != short, name


def test_the_default_symbols_are_the_ones_notebooks_write():
    current = nomenclature.current()
    assert current["temperature"] == "T" and current["density"] == "rho"
    assert current["thermal_conductivity"] == "k" and current["heat_capacity_ratio"] == "gamma"
    assert current["mass_flow_rate"] == "mdot" and current["heat_transfer_rate"] == "Qdot"
    # each column's key is the default short name of its full name, but for the two named in words
    # and those of one preset alone
    for key, full in FULL_NAMES.items():
        if key not in ("density", "Delta_density", "rel_hum") and key not in PRESET_ONLY:
            assert short_name(full) == key, key
    assert short_name("position") == "s" and short_name("Delta_time") == "Delta_t"
    assert short_name("relative_humidity") == "phi" and short_name("Delta_density") == "Delta_rho"


def test_a_symbol_may_stand_for_two_full_names():
    assert nomenclature.full_names("phi") == ("relative_humidity", "specific_exergy")
    assert nomenclature.full_name("phi", among={"specific_exergy"}) == "specific_exergy"
    assert nomenclature.full_names("nope") == () and nomenclature.full_name("nope") is None


@pytest.mark.parametrize("name, value, message", [
    ("density", "2rho", "must be a Python name"),
    ("density", "class", "must be a Python name"),
    ("density", "_rho", "must be a Python name"),
    ("density", "density", "the full name itself"),
    ("density", 3, "takes a short name"),
    ("density", {"sym": "rho"}, "takes a short name"),
    ("density", {"symbol": "rho", "latex": ""}, "latex must be LaTeX text"),
    ("2density", "rho", "can't be a full name"),
    ("fin_efficiency", {"latex": r"\eta_f"}, "no short name"),
    ("density", ["rho", "2d"], "the alias '2d' must be a Python name"),
    ("density", ["rho", "density"], "the alias is the full name itself"),
    ("density", {"symbol": "rho", "aliases": 3}, "aliases must be a list"),
    ("density", [], "takes a short name"),
])
def test_an_entry_that_cant_be_used_is_refused(name, value, message):
    with pytest.raises(ParameterError, match=message):
        params.update({"nomenclature": {name: value}})
    assert nomenclature.differences() == {}


def test_it_is_a_section_of_the_settings():
    params["nomenclature.density"] = "varrho"
    assert nomenclature.symbol("density") == "varrho" and params.changed() == {"nomenclature.density": "varrho"}
    with params.context(nomenclature={"density": {"symbol": "d", "latex": r"\mathfrak{d}"}}):
        assert nomenclature.symbol("density") == "d" and nomenclature.latex("density") == r"\mathfrak{d}"
        assert nomenclature.latex("d") == r"\mathfrak{d}"
    assert nomenclature.symbol("density") == "varrho"
    params.reset()
    assert nomenclature.symbol("density") == "rho" and nomenclature.differences() == {}


def test_a_course_adds_a_full_name_of_its_own():
    params.update({"nomenclature": {"fin_efficiency": "eta_f"}})
    assert to_latex("fin_efficiency") == r"\eta_{f}"
    assert to_latex("fin_efficiency_2") == r"\eta_{f,2}"


# ---------------------------------------------------------------- aliases


ALIASES = {"pressure": ["p", "P", "pres"],
           "density": {"symbol": "rho", "aliases": ["d", "dens"], "latex": r"\varrho"},
           "thermal_conductivity": {"aliases": ["lam"]}}


def test_a_full_name_takes_a_symbol_and_any_number_of_aliases():
    with params.context(nomenclature=ALIASES):
        assert nomenclature.symbol("pressure") == "p" and nomenclature.aliases("pressure") == ("P", "pres")
        assert nomenclature.short_names("density") == ("rho", "d", "dens")
        assert nomenclature.short_names("thermal_conductivity") == ("k", "lam")  # the symbol it had
        assert nomenclature.full_name("pres") == "pressure" and nomenclature.full_names("P") == ("pressure",)
        assert params["nomenclature.pressure"] == {"symbol": "p", "aliases": ["P", "pres"]}
        assert ("pressure", "p", ("P", "pres"), None, True) in nomenclature.table()
    assert nomenclature.aliases("pressure") == () and nomenclature.full_name("pres") is None
    # the symbol given again as an alias, or an alias twice, is one name
    assert nomenclature.check("density", ["rho", "rho", "d", "d"]) == {"symbol": "rho", "aliases": ["d"]}
    assert nomenclature.check("density", ["rho"]) == "rho"


def test_an_alias_is_shown_as_the_symbol():
    with params.context(nomenclature=ALIASES):
        assert to_latex("P") == to_latex("pres") == to_latex("pressure") == "p"
        assert to_latex("pres[2]") == "{ p }_{ 2 }" and to_latex("P_in") == r"p_{\mathrm{in}}"
        assert to_latex("Delta_pres") == r"\Delta{}p"
        assert to_latex("dens") == to_latex("d") == to_latex("rho") == r"{\varrho}"  # the entry's LaTeX
        assert to_latex("d_in") == r"{\varrho}_{\mathrm{in}}"
        assert nomenclature.latex("dens") == r"\varrho"
        assert to_latex("press") == r"\mathrm{press}"  # another name
    assert to_latex("P") == "P" and to_latex("d") == "d"


def test_an_alias_names_the_column_the_property_and_the_keyword(capsys):
    ns = notebook('P = 5.0  # the notebook\'s own', f'kj.setup("thermo", T="degC", nomenclature={ALIASES!r})',
                  'water = kj.realfluid.Properties("Water")')
    line = capsys.readouterr().out
    assert "nomenclature: p, P, pres = pressure, rho, d, dens = density, k, lam = thermal_conductivity" in line
    assert "; P in the notebook keeps its own value" in line
    assert ns["pres"] is ns["p"] is ns["pressure"] is kilojoule.pres is kilojoule.P
    assert ns["dens"] is ns["d"] is ns["density"] and ns["lam"] is kilojoule.k and ns["P"] == 5.0
    assert kilojoule.Delta_pres is kilojoule.Delta_p and kilojoule.Delta_dens is kilojoule.Delta_density
    assert callable(kilojoule.d) and kilojoule.d is not kilojoule.density  # kj.d stays kiloJoule's own
    assert kilojoule.states.dict["pres"] is kilojoule.p
    ns["T"][1], ns["pres"][1] = Quantity(20, "degC"), Quantity(100, "kPa")
    assert kilojoule.states[1, "P"] == kilojoule.states[1]["pres"] == kilojoule.p[1]
    water = ns["water"]
    value = water.density(T=ns["T"][1], p=ns["p"][1])
    assert water.dens(T=ns["T"][1], pres=ns["pres"][1]) == water.d(T=ns["T"][1], P=ns["p"][1]) == value
    assert water.lam(T=ns["T"][1], P=ns["p"][1]) == water.thermal_conductivity(T=ns["T"][1], p=ns["p"][1])
    assert {"dens", "lam", "rho", "k"} <= set(dir(water))
    with pytest.raises(TypeError, match="the same property"):
        water.density(T=ns["T"][1], p=ns["p"][1], pres=ns["p"][1])
    (line,) = shown("dens[1] = water.dens(T=T[1], pres=pres[1])", ns)
    assert line.startswith(r"\begin{align} {{\varrho}}_{ 1 } &= \underset{ \mathrm{water} }{ {\varrho} }\left( T = {T}_{ 1 }, p = {p}_{ 1 } \right)")
    setup("thermo", quiet=True)
    for name in ("pres", "P", "dens", "lam"):  # the next setup() starts from the defaults
        assert not hasattr(kilojoule, name), name


def test_a_notebook_adds_changes_and_removes_an_alias(capsys):
    ns = notebook('kj.setup("thermo", T="degC", quiet=True)', 'water = kj.realfluid.Properties("Water")',
                  'P = 5.0  # the notebook\'s own',
                  'kj.nomenclature.alias(pres="pressure", lam="k", P="p")')
    assert capsys.readouterr().out == "P in the notebook keeps its own value.\n"
    assert nomenclature.short_names("pressure") == ("p", "pres", "P")
    assert nomenclature.aliases("thermal_conductivity") == ("lam",)  # named by its symbol
    assert ns["pres"] is ns["pressure"] is kilojoule.pres is kilojoule.P and ns["P"] == 5.0
    assert ns["lam"] is kilojoule.thermal_conductivity
    assert to_latex("pres[1]") == "{ p }_{ 1 }" and to_latex("lam_water") == r"k_{\mathrm{water}}"
    water, T1, p1 = ns["water"], Quantity(20, "degC"), Quantity(100, "kPa")
    assert water.lam(T=T1, pres=p1) == water.thermal_conductivity(T=T1, p=p1)
    exec('kj.nomenclature.alias(pres="pressure")', ns)  # again: nothing changes
    assert nomenclature.short_names("pressure") == ("p", "pres", "P") and capsys.readouterr().out == ""
    exec('kj.nomenclature.alias(pres="power")', ns)  # moved
    assert nomenclature.aliases("pressure") == ("P",) and nomenclature.aliases("power") == ("pres",)
    assert ns["pres"] is kilojoule.pres is kilojoule.Wdot and to_latex("pres") == r"\dot{W}"
    exec("kj.nomenclature.alias(pres=None, P=None)", ns)
    assert nomenclature.differences() == {"thermal_conductivity": {"symbol": "k", "aliases": ["lam"]}}
    assert not hasattr(kilojoule, "pres") and to_latex("pres") == r"\mathrm{pres}"
    exec('kj.setup("thermo", quiet=True)', ns)  # the next setup() starts again
    assert nomenclature.differences() == {} and not hasattr(kilojoule, "lam")


@pytest.mark.parametrize("names, message", [
    ({"2p": "pressure"}, "can't be an alias"),
    ({"density": "pressure"}, "is a full name"),
    ({"pres": "presure"}, "isn't a full name or a symbol.*Did you mean 'pressure'"),
    ({"pres": 3}, "isn't a full name or a symbol"),
    ({"rho": None}, "is the symbol of density, not an alias"),
])
def test_an_alias_that_cant_be_made_is_refused(names, message):
    with pytest.raises(nomenclature.NomenclatureError, match=message):
        nomenclature.alias(**names)
    assert nomenclature.differences() == {}
    nomenclature.alias(nope=None)  # removing an alias there isn't: nothing to do


def test_a_symbol_comes_before_an_alias_of_the_same_name():
    # nu is the kinematic viscosity's symbol; as an alias of the specific volume it's a course's
    # choice, which has the first claim
    air = kilojoule.realfluid.Properties("Air")
    with params.context(nomenclature={"specific_volume": ["v", "nu"]}):
        assert air.nu(T=T, p=p) == air.specific_volume(T=T, p=p)
    # between two entries a course changed, the one whose symbol it is
    with params.context(nomenclature={"specific_volume": ["v", "nu"], "kinematic_viscosity": ["nu", "visc"]}):
        assert air.nu(T=T, p=p) == air.kinematic_viscosity(T=T, p=p)
        assert to_latex("nu") == r"\nu"


def test_aliases_come_from_a_courses_file(tmp_path):
    (tmp_path / "kilojoule.toml").write_text(
        '[nomenclature]\npressure = ["p", "P"]\n'
        'temperature = { symbol = "T", aliases = ["temp"] }\n', encoding="utf-8")
    from kilojoule import settings

    assert settings.check(tmp_path / "kilojoule.toml") == []
    setup("thermo", quiet=True)
    assert kilojoule.temp is kilojoule.T and nomenclature.aliases("pressure") == ("P",)


# ------------------------------------------------------- names as symbols


@pytest.mark.parametrize("name, latex", [
    ("temperature", "T"),
    ("density[1]", r"{ \rho }_{ 1 }"),
    ("specific_enthalpy_in", r"h_{\mathrm{in}}"),
    ("Delta_temperature", r"\Delta{}T"),
    ("Delta_specific_enthalpy[1, 2]", r"{ \Delta{}h }_{ 1\to{}2 }"),
    ("heat_transfer_rate[2, 3]", r"{ \dot{Q} }_{ 2\to{}3 }"),
    ("mass_flow_rate_air", r"\dot{m}_{\mathrm{air}}"),
    ("isobaric_specific_heat_water", r"c_{p,\mathrm{water}}"),
    ("molar_enthalpy", r"\overline{h}"),
    ("enthalpy_rate_in", r"\dot{H}_{\mathrm{in}}"),
    ("temperature_bar", r"\overline{T}"),
    ("temperatures", r"\mathrm{temperatures}"),  # another word, not temperature and an s
    ("T_surface", r"T_{\mathrm{surface}}"),
    ("pressure_drop", r"p_{\mathrm{drop}}"),
    # a name that starts with a full name and is another quantity is shown in words
    ("quality_factor", r"{\mathrm{quality\ factor}}"),
    ("power_factor", r"{\mathrm{power\ factor}}"),
    ("heat_transfer_coefficient", r"{\mathrm{heat\ transfer\ coefficient}}"),
    ("temperature_ratio_1", r"{\mathrm{temperature\ ratio}}_{1}"),
    ("pressure_drop_ratio", r"{\mathrm{pressure\ drop\ ratio}}"),
    ("Delta_temperature_ratio", r"\Delta{}{\mathrm{temperature\ ratio}}"),
    # but not where that's a full name itself, or the word comes after a subscript
    ("humidity_ratio_1", r"\omega_{1}"),
    ("temperature_1_ratio", r"T_{1,\mathrm{ratio}}"),
    ("T_ratio", r"T_{\mathrm{ratio}}"),  # a symbol, written as one
])
def test_a_full_name_is_shown_as_its_symbol(name, latex):
    assert to_latex(name) == latex


def test_a_changed_symbol_is_shown_in_place_of_the_full_name():
    with params.context(nomenclature={"heat_capacity_ratio": "k", "specific_volume": "nu"}):
        assert to_latex("heat_capacity_ratio") == "k"
        assert to_latex("specific_volume[2]") == r"{ \nu }_{ 2 }"
    assert to_latex("heat_capacity_ratio") == r"\gamma"


def test_latex_of_its_own_is_shown_for_the_full_name_and_the_short_name():
    with params.context(nomenclature={"volume": {"symbol": "Vol", "latex": r"\mathcal{V}"}}):
        assert to_latex("volume") == to_latex("Vol") == r"{\mathcal{V}}"
        assert to_latex("Vol_tank") == r"{\mathcal{V}}_{\mathrm{tank}}"
        assert to_latex("volume[1]") == r"{ {\mathcal{V}} }_{ 1 }"
        assert to_latex("Delta_volume") == r"\Delta{}{\mathcal{V}}"
        assert to_latex("Volume") == r"\mathrm{Volume}"  # another name
        # unless a name is given LaTeX of its own (set_latex, [names])
        with params.context(names={"Vol": "V"}):
            assert to_latex("Vol") == "V" and to_latex("volume") == r"{\mathcal{V}}"
    assert to_latex("Vol") == r"\mathrm{Vol}"


def test_fluid_mechanics_writes_velocity_and_volume_its_own_way():
    setup("fluids", quiet=True)
    assert to_latex("velocity_1") == "{V}_{1}" and to_latex("volume") == r"{\mathcal{V}}"
    setup("thermo", quiet=True)
    assert to_latex("velocity_1") == r"\mathrm{Vel}_{1}"


# ------------------------------------------------------- property objects


T, p = Quantity(300, "K"), Quantity(1, "bar")


def test_a_property_answers_to_its_symbol():
    air = kilojoule.realfluid.Properties("Air")
    assert air.rho(T=T, p=p) == air.density(temperature=T, pressure=p) == air.density(T=T, p=p)
    assert air.k(T=T, p=p) == air.thermal_conductivity(T=T, p=p)
    assert {"rho", "k", "h", "c_p", "cp"} <= set(dir(air))


def test_a_courses_symbol_names_the_property_and_the_keyword():
    air, gas = kilojoule.realfluid.Properties("Air"), kilojoule.idealgas.Properties("Air")
    changes = {"heat_capacity_ratio": "k", "thermal_conductivity": "kappa", "temperature": "theta",
               "specific_volume": "nu"}
    with params.context(nomenclature=changes):
        assert gas.k(T=T) == gas.heat_capacity_ratio(T=T)
        assert air.k(T=T, p=p) == air.heat_capacity_ratio(T=T, p=p)
        assert air.kappa(theta=T, p=p) == air.thermal_conductivity(temperature=T, pressure=p)
        v = air.specific_volume(T=T, p=p)
        assert air.nu(T=T, p=p) == v  # the course's nu, not the kinematic viscosity
        assert air.h(theta=T, nu=v).magnitude == pytest.approx(air.h(T=T, v=v).magnitude)
        assert air.h(T=T, p=p) == air.h(theta=T, p=p)  # the modules' own keywords still work
        with pytest.raises(TypeError, match="the same property"):
            air.h(T=T, theta=T, p=p)
    assert air.k(T=T, p=p) == air.thermal_conductivity(T=T, p=p)
    with pytest.raises(AttributeError, match="no thermal conductivity, which 'k' stands for"):
        gas.k(T=T)
    with pytest.raises(AttributeError, match="no property or attribute 'kappa'"):
        air.kappa


def test_a_symbol_two_properties_share_is_the_one_the_object_has():
    copper, paint = kilojoule.solid.Properties("copper"), kilojoule.solid.Surface("white paint, Z-93")
    assert aliases.canonical("epsilon", among=aliases._has(type(copper))) == "total_hemispherical_emissivity"
    assert paint.epsilon == paint.total_normal_emissivity  # the surface's own shortcut
    ha = kilojoule.humidair.Properties()
    assert aliases.canonical("y", among=aliases._has(type(ha))) == "water_mole_fraction"


def test_an_objects_own_shortcut_and_a_sessions_come_before_the_nomenclature():
    gas = kilojoule.idealgas.Properties("Air", aliases={"k": "heat_capacity_ratio"})
    assert gas.k(T=T) == gas.gamma(T=T)
    aliases.set(gamma="isobaric_specific_heat")
    try:
        assert gas.gamma(T=T) == gas.c_p(T=T)
    finally:
        aliases.reset()


def test_a_settable_property_is_set_by_its_symbol():
    ha = kilojoule.humidair.Properties()
    ha.p = Quantity(90, "kPa")
    assert ha.pressure == Quantity(90, "kPa")


# ---------------------------------------------------- the lookup, as shown


def test_a_lookup_by_full_name_is_named_then_written_as_its_symbol():
    ns = notebook('kj.setup("thermo", T="degC", quiet=True, display={"uncertainty": "hide"})', 'water = kj.realfluid.Properties("Water")')
    lines = shown('temperature[1] = Quantity(20, "degC")\npressure[1] = Quantity(100, "kPa")\n'
                  "density[1] = water.density(temperature=temperature[1], pressure=pressure[1])\n"
                  "rho_2 = water.density(T=T[1], p=p[1])\n"
                  "h[1] = water.h(T=T[1], p=p[1])\n"
                  "c = water.Cp(T[1], p[1])\n", ns)
    named = r"\underset{ \mathrm{water} }{ \mathrm{density} }\left( T = {T}_{ 1 }, p = {p}_{ 1 } \right)"
    values = rf"\underset{{ \mathrm{{water}} }}{{ \rho }}\left( T = 20.0\ {C}, p = 100\ \mathrm{{kPa}} \right)"
    assert lines[2].startswith(r"\begin{align} {\rho}_{ 1 } &= " + named + " = " + values + " = 998.2")
    assert lines[3].startswith(r"\begin{align} \rho_{2} &= " + named + " = " + values)
    # by a short name or another spelling: the symbol both times
    assert lines[4].count(r"\underset{ \mathrm{water} }{ h }\left(") == 2
    assert lines[5].count(r"\underset{ \mathrm{water} }{ c_{p} }\left(") == 2
    assert ns["density"][1] == ns["rho"][1] == kilojoule.states[1, "density"]


def test_a_lookup_is_shown_in_the_courses_symbols():
    ns = notebook('kj.setup("thermo", T="degC", quiet=True, nomenclature={"heat_capacity_ratio": "k", '
                  '"specific_enthalpy": {"symbol": "h", "latex": "i"}, "temperature": "theta"})',
                  'air = kj.idealgas.Properties("Air")')
    lines = shown('theta[1] = Quantity(20, "degC")\n'
                  "k_air = air.heat_capacity_ratio(temperature=theta[1])\n"
                  "h[1] = air.specific_enthalpy(theta=theta[1])\n", ns)
    assert r"\underset{ \mathrm{air} }{ \mathrm{heat\ capacity\ ratio} }\left( \theta = {\theta}_{ 1 } \right)" in lines[1]
    assert rf"\underset{{ \mathrm{{air}} }}{{ k }}\left( \theta = 20.0\ {C} \right)" in lines[1]
    assert lines[2].startswith(r"\begin{align} {{i}}_{ 1 } &= \underset{ \mathrm{air} }{ \mathrm{specific\ enthalpy} }")
    assert r"\underset{ \mathrm{air} }{ {i} }\left(" in lines[2]


def test_another_call_is_shown_as_before():
    ns = notebook('kj.setup("thermo", quiet=True)')
    (line,) = shown("g = kj.constants.gravity.to('ft/s^2')", ns)
    assert "density" not in line and r"\underset{ \mathrm" not in line


# ------------------------------------------------------- columns by name


def test_a_column_has_a_full_name_and_a_short_name():
    for key, full in FULL_NAMES.items():
        if key in PRESET_ONLY:  # no name outside its preset
            assert not hasattr(kilojoule, full), full
            continue
        table = kilojoule.states if key in COLUMNS else kilojoule.processes
        assert getattr(kilojoule, full) is table.dict[key], full
    assert kilojoule.temperature is kilojoule.T and kilojoule.rho is kilojoule.density
    assert kilojoule.volume is kilojoule.Vol and kilojoule.Delta_specific_enthalpy is kilojoule.Delta_h
    assert kilojoule.temperature.full_name == "temperature" and kilojoule.temperature.symbol == "T"
    ns = notebook()
    assert ns["temperature"] is ns["T"] is kilojoule.T and ns["heat_transfer"] is ns["Q"]
    assert not set(UNEXPORTED_COLUMNS) & set(ns) and ns["specific_gibbs_energy"] is kilojoule.g


def test_a_table_answers_to_every_name_of_a_column():
    setup("thermo", T="degC", quiet=True)
    states, processes = kilojoule.states, kilojoule.processes
    kilojoule.temperature[1] = Quantity(20, "degC")
    states[1, "pressure"] = Quantity(1, "bar")
    states[1, "rho"] = Quantity(998, "kg/m^3")
    assert states[1, "T"] == states[1, "temperature"] == states[1]["temperature"] == kilojoule.T[1]
    assert states[1]["pressure"] == states[1]["p"] and states[1, "density"].magnitude == 998
    assert "temperature" in states.columns and states.columns["temperature"] is kilojoule.T
    assert list(states.columns)[:2] == ["T", "p"]  # by their own keys, once each
    kilojoule.specific_work[1, 2] = Quantity(5, "kJ/kg")
    assert processes[1, 2, "specific_work"] == processes[1, 2, "w"] == kilojoule.w[1, 2]
    header = states.to_pandas().columns.tolist()
    assert header[0].startswith("$T$") and header[-1].startswith(r"$\rho$")


def test_fix_takes_full_names():
    setup("thermo", T="degC", quiet=True)
    water = kilojoule.realfluid.Properties("Water")
    report = kilojoule.states.fix(1, water, temperature=Quantity(100, "degC"), quality=1)
    assert kilojoule.x[1] == 1 and kilojoule.specific_enthalpy[1].to("kJ/kg").magnitude == pytest.approx(2675.6, rel=1e-3)
    assert "$T$" in report and "temperature" not in report.split("<table")[0].replace("\\mathrm", "")


def test_in_a_humid_air_notebook_phi_is_the_relative_humidity():
    ns = notebook('kj.setup("humid air", quiet=True)')
    assert ns["phi"] is ns["relative_humidity"] is ns["rel_hum"] is kilojoule.phi
    assert kilojoule.specific_exergy is not kilojoule.phi
    ns["phi"][1] = 0.5
    assert kilojoule.states[1, "phi"] == kilojoule.states[1]["relative_humidity"] == 0.5
    assert sum(header.startswith(r"$\phi$") for header in kilojoule.states.to_pandas().columns) == 1
    setup("thermo", quiet=True)
    assert kilojoule.phi is kilojoule.specific_exergy


def test_a_name_starting_like_a_column_has_its_units():
    from kilojoule._showcalc.unknowns import units_from_name

    assert str(units_from_name("rho_air")[0]) == str(kilojoule.density.units)
    assert units_from_name("temperature_s")[0] == kilojoule.T.units
    assert units_from_name("specific_work_net")[0] == kilojoule.w.units
    # a ratio of temperatures isn't one
    for name in ("temperature_ratio", "T_ratio", "pressure_ratio_1", "heat_transfer_coefficient"):
        assert units_from_name(name) == (None, None)


# ----------------------------------------------------------------- setup


def test_setup_binds_a_courses_short_names(capsys):
    ns = notebook('k = 3.0  # the notebook\'s own',
                  'kj.setup("thermo", nomenclature={"temperature": "theta", "heat_capacity_ratio": "k", '
                  '"thermal_conductivity": "kappa"})')
    line = capsys.readouterr().out
    assert "nomenclature: theta = temperature, k = heat_capacity_ratio, kappa = thermal_conductivity" in line
    assert "; k in the notebook keeps its own value" in line
    assert ns["theta"] is ns["temperature"] is kilojoule.theta is kilojoule.T
    assert ns["kappa"] is ns["thermal_conductivity"] is kilojoule.kappa
    assert ns["k"] == 3.0 and kilojoule.k is kilojoule.heat_capacity_ratio  # kj.k follows; the notebook's k is kept
    assert "theta" in kilojoule.symbols.__all__
    assert notebook()["theta"] is kilojoule.T  # the import, run again
    assert kilojoule.states.columns["theta"] is kilojoule.T
    # the next setup() starts from the defaults again
    setup("thermo")
    assert "nomenclature" not in capsys.readouterr().out
    assert not hasattr(kilojoule, "theta") and "theta" not in kilojoule.symbols.__all__
    assert kilojoule.k is kilojoule.thermal_conductivity and kilojoule.gamma is kilojoule.heat_capacity_ratio


def test_setup_leaves_kilojoules_own_names_alone():
    setup("thermo", quiet=True, nomenclature={"density": "d", "specific_internal_energy": "e"})
    assert callable(kilojoule.d) and kilojoule.d is not kilojoule.density  # kj.d(T)/kj.d(t)
    assert kilojoule.symbols.e == pytest.approx(2.718281828)
    assert to_latex("density") == "d" and kilojoule.states.dict["d"] is kilojoule.density


def test_setup_binds_nothing_in_a_notebook_without_the_columns():
    namespace = {}
    exec('import kilojoule as kj\nkj.setup("thermo", quiet=True, nomenclature={"temperature": "theta"})', namespace)
    assert set(namespace) == {"__builtins__", "kj"}


def test_the_courses_files_are_read_farthest_first_then_the_profile_then_the_argument(tmp_path, capsys, monkeypatch):
    config = tmp_path / "config"
    config.mkdir()
    (config / "kilojoule.toml").write_text(
        '[nomenclature]\ndensity = "varrho"\ntemperature = "t"\n', encoding="utf-8")
    (tmp_path / "kilojoule.toml").write_text(
        '[nomenclature]\ntemperature = "theta"\nheat_capacity_ratio = "k"\nthermal_conductivity = "kappa"\n'
        '[profiles.me321.nomenclature]\nspecific_volume = "nu"\npressure = "P"\n', encoding="utf-8")
    section = tmp_path / "section"
    homework = section / "hw1"
    homework.mkdir(parents=True)
    (section / "kilojoule.toml").write_text(
        '[nomenclature]\nthermal_conductivity = { symbol = "lamda", latex = "\\\\lambda" }\n', encoding="utf-8")
    monkeypatch.chdir(homework)
    setup("thermo", profile="me321", nomenclature={"pressure": "pr"})
    line = capsys.readouterr().out
    current = nomenclature.current()
    assert current["density"] == "varrho"          # your own file
    assert current["temperature"] == "theta"       # the course's over your own
    assert current["heat_capacity_ratio"] == "k"
    assert current["thermal_conductivity"] == "lamda"  # the nearer file over the farther
    assert current["specific_volume"] == "nu"      # the profile
    assert current["pressure"] == "pr"             # the argument over the profile
    assert current["specific_enthalpy"] == "h"     # a name none of them mentions
    assert "(from ../../kilojoule.toml, ../kilojoule.toml)" in line and "lamda = thermal_conductivity" in line
    assert "varrho" not in line  # your own file's is named with your display settings
    assert kilojoule.lamda is kilojoule.thermal_conductivity and to_latex("thermal_conductivity") == r"{\lambda}"
    monkeypatch.chdir(tmp_path)


def test_a_wrong_entry_in_a_courses_file_changes_nothing(tmp_path):
    (tmp_path / "kilojoule.toml").write_text('[nomenclature]\ndensity = "2rho"\n', encoding="utf-8")
    params["display.table_caption"] = "Mine"
    with pytest.raises(ParameterError, match="kilojoule.toml: nomenclature.density"):
        setup("thermo", quiet=True)
    assert params["display.table_caption"] == "Mine" and nomenclature.symbol("density") == "rho"


def test_the_settings_checker_takes_a_courses_nomenclature(tmp_path):
    from kilojoule import settings

    path = tmp_path / "kilojoule.toml"
    path.write_text('[nomenclature]\nheat_capacity_ratio = "k"\nvolume = { symbol = "Vol", latex = "V" }\n',
                    encoding="utf-8")
    assert settings.check(path) == []
    path.write_text('[nomenclature]\nheat_capacity_ratio = "2k"\n', encoding="utf-8")
    (finding,) = settings.check(path)
    assert "must be a Python name" in str(finding)
