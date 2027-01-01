# -*- coding: utf-8 -*-
"""Tests for setup(): one import line, then setup(preset, units=, T=),
which resets the settings, empties and configures the states table, and
sets the units new property objects answer in."""

import numpy as np
import pytest

import kilojoule
import kilojoule.symbols
from kilojoule import aliases, display, humidair, idealgas, params, realfluid, setup, solid
from kilojoule._params import ParameterError
from kilojoule._setup import COLUMNS, PRESETS, UNEXPORTED_COLUMNS
from kilojoule.common import ProfileNotFoundWarning
from kilojoule.units import Quantity


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    params.reset()
    yield
    params.reset(user_file=False)
    kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")


def star(module="kilojoule.symbols"):
    namespace = {}
    exec(f"from {module} import *", namespace)
    return {name: value for name, value in namespace.items() if name != "__builtins__"}


def test_symbols_gives_every_column_as_the_table_column():
    names = star()
    exported = set(COLUMNS) - UNEXPORTED_COLUMNS
    assert exported <= set(kilojoule.symbols.__all__)
    for name in exported:
        assert names[name] is kilojoule.states.dict[name], name
    for name in ("ln", "sec", "pi", "e", "J_1", "Quantity", "qty", "Unknown"):
        assert name in names, name
    assert names["qty"] is names["Quantity"] is kilojoule.Quantity
    assert len(set(kilojoule.symbols.__all__)) == len(kilojoule.symbols.__all__)
    assert set(names) == set(kilojoule.symbols.__all__)


def test_symbols_gives_what_the_package_star_import_gives_and_the_columns():
    from kilojoule._setup import DIFFERENCE_COLUMNS, FLOW_COLUMNS, PROCESS_COLUMNS

    package, symbols = star("kilojoule"), star()
    assert set(package) == set(kilojoule.__all__)
    from kilojoule._setup import full_names

    assert set(symbols) - set(package) == (
        set(COLUMNS) - UNEXPORTED_COLUMNS | set(PROCESS_COLUMNS) | set(DIFFERENCE_COLUMNS)
        | set(FLOW_COLUMNS)
        # each column's full name, and the default nomenclature's symbols that aren't a column's key
        | set(full_names()) | {"rho", "Delta_rho"})
    for name, value in package.items():
        assert symbols[name] is value, name


def test_g_is_the_gibbs_column_but_no_star_import_binds_it():
    # a notebook's g is gravity: re-running the import cell mustn't replace it
    assert UNEXPORTED_COLUMNS == {"g"}
    assert kilojoule.g is kilojoule.states.dict["g"]
    for module in ("kilojoule", "kilojoule.symbols"):
        assert "g" not in star(module), module
    assert star()["Delta_g"] is kilojoule.processes.dict["Delta_g"]
    assert "g" not in PRESETS["thermo"].columns


def test_no_api_name_is_bare():
    # setup, the tables and the rest are kj.<name>; an old notebook's
    # `setup(...)` after `from kilojoule import *` is a NameError
    for name in ("setup", "params", "states", "processes", "Summary", "realfluid", "humidair",
                 "constants", "formulas", "np", "plt", "moody_friction_factor", "properties_dict"):
        assert name not in star("kilojoule") and name not in star(), name


def test_no_kj_name_is_also_a_submodule():
    # importing kilojoule.<name> would replace kj.<name> with the module
    import pkgutil

    modules = {m.name for m in pkgutil.iter_modules(kilojoule.__path__)}
    meant = {"realfluid", "idealgas", "humidair", "solid", "constants", "formulas", "aliases",
             "magics", "symbols", "display", "units", "organization", "styles"}
    for name in modules - meant:
        value = getattr(kilojoule, name, None)
        assert value is None or getattr(value, "__name__", None) == f"kilojoule.{name}", name


#: the modules that are part of the API, reached as kj.<name>: the ones the
#: package imports, then the ones that load on first use
KJ_MODULES = {
    "aliases", "constants", "diffusion", "formulas", "gallery", "humidair", "idealgas",
    "nomenclature", "realfluid", "snippets", "solid",
    "channels", "compressible", "conduction", "devices", "dimensional", "dynamics", "exchangers", "figures", "flow", "pipes", "problems", "radiation", "reactions", "rheology", "wall",
    "beams", "columns", "sections", "stress",
}


def test_dir_lists_the_api_without_the_modules_behind_it():
    # dir(kj) is what `kj.` + Tab offers in Jupyter
    import types

    listed = dir(kilojoule)
    values = {name: getattr(kilojoule, name) for name in listed}  # every name resolves
    modules = {name for name, value in values.items() if isinstance(value, types.ModuleType)}
    assert modules == KJ_MODULES
    for name in modules:
        assert values[name].__name__ == f"kilojoule.{name}", name
    # Python binds each imported submodule to its package, so these are
    # attributes still (older notebooks write kj.display.Summary), unlisted
    for name in ("display", "organization", "common", "magics", "units"):
        assert name not in listed, name
        assert getattr(kilojoule, name).__name__ == f"kilojoule.{name}", name
    # only modules are left out
    assert {name for name, value in vars(kilojoule).items()
            if not isinstance(value, types.ModuleType)} <= set(listed)
    for name in ("setup", "states", "Summary", "T", "g", "sqrt", "equilibrium", "__version__"):
        assert name in listed, name


def test_kj_gives_no_other_packages_names():
    # a notebook imports numpy, matplotlib, scipy and IPython's Image itself;
    # `import kilojoule.magics` in the package would bind kj.kilojoule
    import types

    from kilojoule import _math
    from kilojoule._lazy import LazyModule

    for name in ("np", "plt", "scipy", "Image", "kilojoule"):
        assert not hasattr(kilojoule, name), name
    # the exceptions: pint's Quantity under its two names, and
    # the math functions and constants, numpy's among them
    exceptions = {"Quantity", "qty"} | set(_math.__all__)
    for name, value in vars(kilojoule).items():
        if name.startswith("_") or name in exceptions:
            continue
        assert not isinstance(value, LazyModule), name
        if isinstance(value, types.ModuleType):
            owner = value.__name__
        elif isinstance(value, (type, types.FunctionType)):
            owner = value.__module__
        else:
            owner = type(value).__module__
        assert owner.split(".")[0] == "kilojoule", f"kj.{name} is {owner}'s"


def _shown(cell, namespace):
    from kilojoule.display import Calculations

    return Calculations(namespace=namespace, input_string=cell).cell_output


@pytest.mark.parametrize("package", ["kj", "kilojoule", "kJ"])
def test_showcalc_writes_kj_names_without_kj(package):
    # whatever the notebook calls the package: import kilojoule (as kJ)
    namespace = star()
    namespace[package] = kilojoule
    shown = _shown(f"V = 3000.0*{package}.ureg('ft^3/min')\ng = {package}.constants.gravity", namespace)
    assert r"\mathrm{ ureg }\left(" in shown and r"\mathrm{ \mathrm{ureg} }" not in shown
    assert r"\underset{ constants }{ gravity }" in shown and f"{package}." not in shown


@pytest.mark.parametrize("package", ["kj", "kilojoule", "kJ"])
def test_a_formula_line_reaches_the_library_through_any_name_for_the_package(package):
    namespace = star()
    namespace[package] = kilojoule
    shown = _shown(f"#= {package}.formulas.hilpert", namespace)
    assert r"\mathrm{Re}_D}^{m}" in shown and "underset" not in shown


@pytest.mark.parametrize("package, expected", [
    ("kj", "kj.states"), ("kilojoule", "kilojoule.states"), ("kJ", "kJ.states"), (None, "kj.states")])
def test_a_new_column_note_names_the_table_as_the_notebook_does(package, expected):
    setup("thermo", units="kSI", quiet=True)
    namespace = star()
    if package:
        namespace[package] = kilojoule
    try:
        shown = _shown("T_new[1] = Quantity(300, 'K')", namespace)
    finally:
        kilojoule.states.remove_property("T_new") if "T_new" in kilojoule.states.dict else None
    assert f"to `{expected}`" in shown


def test_showcalc_shows_qty_as_it_shows_quantity():
    namespace = star()
    by_qty = _shown("a = qty(25, 'degC')", namespace)
    assert by_qty == _shown("a = Quantity(25, 'degC')", namespace)
    assert "25" in by_qty and "qty" not in by_qty


def test_summary_shows_kj_states_and_sorts_tables_by_name():
    # a notebook with only `import kilojoule as kj` holds neither table by
    # name; its own tables are sorted with them as if they were named so
    from kilojoule.display import QuantityTables
    from kilojoule.organization import QuantityTable

    setup("thermo", units="kSI", quiet=True)
    kilojoule.T[1] = Quantity(300, "K")
    devices = QuantityTable(properties={"eta_II": ""})
    devices["boiler", "eta_II"] = 0.5
    zones = QuantityTable(properties={"eta_II": ""})
    zones["roof", "eta_II"] = 0.25
    shown = QuantityTables({"kj": kilojoule, "devices": devices, "zones": zones}).output_string
    assert shown.index("boiler") < shown.index("300") < shown.index("roof")  # devices, states, zones
    assert shown.count("<table") == 3  # no processes table without a process


@pytest.mark.parametrize("preset", ["thermo", "humid air", "fluids", "heat transfer"])
def test_summary_never_shows_an_empty_table(preset):
    # a notebook with no states (a heat transfer example) shows no empty
    # "State Properties" table, nor an empty table of its own
    from kilojoule.display import QuantityTables
    from kilojoule.organization import QuantityTable

    setup(preset, quiet=True)
    empty = QuantityTable(properties={"eta_II": ""})
    namespace = {"kj": kilojoule, "c": Quantity(1, "m"), "zones": empty}
    assert QuantityTables(namespace).output_string == ""
    assert "<table" not in str(kilojoule.Summary(namespace=namespace, show=False))
    kilojoule.T[1] = Quantity(300, "K")
    assert QuantityTables(namespace).output_string.count("<table") == 1


def test_before_setup_the_table_is_the_default_template():
    assert list(kilojoule.states.columns)[0] == "T"
    assert kilojoule.T.units == "K" and kilojoule.p.units == "kPa"
    assert "gamma" in kilojoule.states.columns and "k" not in kilojoule.states.columns


def test_thermo_in_kSI_with_degC(capsys):
    kilojoule.T[1] = Quantity(300, "K")
    setup("thermo", units="kSI", T="degC")
    line = capsys.readouterr().out
    assert line.startswith("kiloJoule set up for thermo: kSI units, T in °C")
    assert kilojoule.T.dict == {}  # emptied
    assert kilojoule.T.shown_units == "degC" and kilojoule.T.units == "K"
    assert kilojoule.h.units == "kJ/kg"
    assert list(kilojoule.states.columns) == list(PRESETS["thermo"].columns)
    assert params["units.system"] == "kSI" and params["units.T"] == "degC"


@pytest.mark.parametrize("units, T, expected", [
    ("SI", None, {"p": "Pa", "h": "J/kg", "N": "mol", "T": "K"}),
    ("kSI", "K", {"p": "kPa", "h": "kJ/kg", "N": "kmol", "Xdot": "kW"}),
    ("USCS", None, {"T": "degR", "p": "psi", "mdot": "lb/s", "Vdot": "ft^3/s",
                    "M": "lb/lbmol", "N": "lbmol", "c_p": "Btu/lb/degR"}),
])
def test_unit_systems(units, T, expected):
    setup("thermo", units=units, T=T, quiet=True)
    for name, unit in expected.items():
        assert kilojoule.states.dict[name].units == unit, name


def test_humid_air_columns():
    setup("humid air", units="USCS", quiet=True)
    assert kilojoule.T.shown_units == "degF" and kilojoule.T.units == "degR"  # the preset's default
    assert kilojoule.Vdot.units == "ft^3/min"
    assert kilojoule.phi.units == ""  # relative humidity here
    assert kilojoule.k.units == "Btu/hr/ft/degR"
    assert kilojoule.omega.units == "lb_water/lb_dry_air"
    assert kilojoule.h.units == "Btu/lb"  # generic: humid air and water states share it
    assert "h_w" not in kilojoule.states.columns
    setup("thermo", quiet=True)
    assert kilojoule.phi.units == "kJ/kg"  # specific exergy in thermo


def test_a_water_stream_is_a_state_in_the_humid_air_table():
    setup("humid air", units="USCS", quiet=True)
    states, T, h = kilojoule.states, kilojoule.T, kilojoule.h
    air, water = humidair.Properties(), realfluid.Properties("water")
    T[1] = Quantity(70, "degF")
    states.fix(1, air, T, rel_hum=Quantity(0.6, ""))
    T["w"] = Quantity(60, "degF")
    states.fix("w", water, T, x=Quantity(0, ""))
    assert states["w", "substance"].name == "water" and states[1, "substance"].name == "humid air"
    assert h[1].check("[energy]/[mass_dry_air]") and h["w"].check("[energy]/[mass_water]")
    assert "$h$ [Btu/lb]" in states.to_pandas().columns
    total = Quantity(10, "lb_a/s") * h[1] + Quantity(0.05, "lb_w/s") * h["w"]
    assert total.check("[power]")


def test_property_objects_follow_setup():
    assert realfluid.Properties("Water").unit_system == "kSI_C"  # each module's own default
    assert idealgas.Properties("N2").unit_system == "kSI_K"
    setup("thermo", units="USCS", T="degF", quiet=True)
    water = realfluid.Properties("Water")
    assert water.unit_system == "USCS_F"
    assert water.T(p=Quantity(1, "atm"), x=0).to("degF").magnitude == pytest.approx(212, abs=0.1)
    assert water.h(p=Quantity(1, "atm"), x=0).units == Quantity(1, "Btu/lb_water").units
    assert idealgas.Properties("N2").unit_system == "USCS_F"
    assert humidair.Properties().unit_system == "USCS_F"
    assert solid.Properties("copper").unit_system == "USCS_F"
    assert realfluid.Properties("mercury").unit_system == "USCS_F"
    assert realfluid.Properties("Water", unit_system="SI").unit_system == "SI"


def test_rerunning_starts_clean():
    setup("thermo", display={"significant_figures": 3}, quiet=True)
    display.set_latex({"mdot_cw": r"\dot{m}_{cw}"})
    assert params["display.significant_figures"] == 3
    setup("thermo", quiet=True)  # the argument deleted, the cell re-run
    assert params["display.significant_figures"] == "auto"
    assert "mdot_cw" not in display.name_latex


def test_fluids_name_rules_only_in_fluids():
    setup("fluids", quiet=True)
    assert display.to_latex("Density_water") == r"{\rho}_{\mathrm{water}}"
    assert kilojoule.T.units == "K" and kilojoule.p.units == "Pa"
    assert "density" in kilojoule.states.columns
    setup("thermo", quiet=True)
    assert display.post_latex_substitutions == {}


def test_aliases_change_from_the_defaults(capsys):
    setup("thermo", aliases={"k": "heat_capacity_ratio"})
    assert aliases.current()["k"] == "heat_capacity_ratio"
    assert aliases.current()["conductivity"] == "thermal_conductivity"
    assert "shortcuts: k = heat_capacity_ratio" in capsys.readouterr().out
    setup("thermo", quiet=True)
    assert aliases.current() == dict(aliases.DEFAULTS)


@pytest.mark.parametrize("kwargs, message", [
    ({}, "needs a preset"),
    ({"preset": "thermos"}, "Did you mean 'thermo'"),
    ({"preset": "thermo", "units": "kSi"}, "Did you mean 'kSI'"),
    ({"preset": "thermo", "units": "USCS", "T": "degC"}, "doesn't go with USCS"),
    ({"preset": "thermo", "display": {"sig_figs": 3}}, "significant_figures"),
    ({"preset": "thermo", "display": {"significant_figures": 0}}, "from 1 to 15"),
    ({"preset": "thermo", "config": "x.toml"}, "give profile= or convention= too"),
])
def test_errors_change_nothing(kwargs, message):
    params["display.table_caption"] = "Mine"
    kilojoule.T[1] = Quantity(300, "K")
    with pytest.raises(ParameterError, match=message):
        setup(quiet=True, **kwargs)
    assert params["display.table_caption"] == "Mine"
    assert kilojoule.T.dict  # not emptied


def test_temperature_spellings():
    setup("thermo", T="C", quiet=True)
    assert kilojoule.T.shown_units == "degC" and kilojoule.T.units == "K"


# -------------------------------------------------------------- profiles


def test_profile_from_the_course_folder(tmp_path, capsys, monkeypatch):
    (tmp_path / "kilojoule.toml").write_text("""
[profiles.me321]
preset = "thermo"
units = { system = "kSI", T = "degC" }
display = { significant_figures = 4 }
names = { mdot = '\\dot{m}' }
aliases = { k = "heat_capacity_ratio" }
""", encoding="utf-8")
    notebook_dir = tmp_path / "hw1"
    notebook_dir.mkdir()
    monkeypatch.chdir(notebook_dir)
    setup(profile="me321")
    line = capsys.readouterr().out
    assert "profile 'me321' from ../kilojoule.toml" in line and "T in °C" in line
    assert str(tmp_path) not in line  # exported notebooks show it: no user's folders
    assert kilojoule.T.shown_units == "degC" and kilojoule.T.units == "K"
    assert params["display.significant_figures"] == 4
    assert display.name_latex["mdot"] == r"\dot{m}"
    assert aliases.current()["k"] == "heat_capacity_ratio"
    setup(profile="me321", units="SI", display={"significant_figures": 6}, quiet=True)
    assert kilojoule.p.units == "Pa"  # arguments win over the profile
    assert params["display.significant_figures"] == 6


@pytest.mark.parametrize("body, message", [
    ('convention = "me321"', "No convention named 'me321'"),
    ('colour = "red"', "can't set"),
    ('units = { system = "kSI", temperature = "K" }', "takes system and T"),
    ('display = { sig_figs = 3 }', "significant_figures"),
])
def test_profile_problems(tmp_path, body, message):
    (tmp_path / "kilojoule.toml").write_text(f"[profiles.p]\n{body}\n", encoding="utf-8")
    with pytest.raises(ParameterError, match=message):
        setup("thermo", profile="p", quiet=True)


def test_a_missing_profile_warns_and_goes_on_with_the_presets_defaults(tmp_path, capsys):
    # e.g. a notebook copied away from its course's kilojoule.toml
    (tmp_path / "kilojoule.toml").write_text(
        '[profiles.me325]\nunits = { system = "kSI", T = "degC" }\n', encoding="utf-8")
    with pytest.warns(ProfileNotFoundWarning,
                      match=r"No profile named 'me235'.*Did you mean 'me325'.*preset's defaults"):
        setup("heat transfer", profile="me235")
    line = capsys.readouterr().out
    assert ": SI units, T in K" in line and "profile 'me235' not found" in line
    assert kilojoule.T.shown_units == "K"


def test_a_missing_profile_with_no_settings_file_anywhere():
    with pytest.warns(ProfileNotFoundWarning, match="no kilojoule.toml was found"):
        setup("thermo", profile="me325", units="kSI", T="degC", quiet=True)
    assert kilojoule.T.shown_units == "degC"  # the arguments still apply


def test_a_missing_profile_still_needs_a_preset():
    with pytest.warns(ProfileNotFoundWarning), pytest.raises(ParameterError, match="needs a preset"):
        setup(profile="me325", quiet=True)


def test_users_display_settings_and_the_line_names_the_file(tmp_path, capsys):
    config = tmp_path / "config"
    config.mkdir()
    (config / "kilojoule.toml").write_text("[display]\nsignificant_figures = 4\n", encoding="utf-8")
    setup("thermo")
    assert params["display.significant_figures"] == 4
    assert "your display settings from" in capsys.readouterr().out


# ----------------------------------------------------------------- table


def test_a_column_outside_the_preset_appears_with_a_value():
    setup("thermo", quiet=True)
    omega = kilojoule.omega
    assert "omega" not in kilojoule.states.columns
    kilojoule.states["1", "omega"] = 0.01
    kilojoule.omega[2] = 0.02
    assert kilojoule.states.dict["omega"] is omega  # the same object as the name
    assert list(kilojoule.states.columns)[-1] == "omega"
    assert set(omega.dict) == {"1", "2"}
    setup("thermo", quiet=True)
    assert "omega" not in kilojoule.states.columns and omega.dict == {}


def test_removed_column_stays_removed_until_added():
    table = kilojoule.QuantityTable({"T": "K", "p": "kPa"})
    table.remove_property("p")
    table["1", "p"] = Quantity(100, "kPa")  # through the table: adds it back
    assert "p" in table.columns
    table.remove_property("p")
    table.dict["p"]["2"] = Quantity(50, "kPa")  # through the column: stays out
    assert "p" not in table.columns


def test_secant_cosecant_cotangent_take_angles():
    names = star()
    assert names["sec"](Quantity(60, "deg")).magnitude == pytest.approx(2)
    assert names["csc"](Quantity(30, "deg")).magnitude == pytest.approx(2)
    assert names["cot"](Quantity(45, "deg")).magnitude == pytest.approx(1)
    assert names["sin"](Quantity(30, "deg")).magnitude == pytest.approx(0.5)
    assert np.isclose(names["ln"](np.e), 1)


def test_a_settings_file_far_up_is_shown_from_the_home_folder(tmp_path, monkeypatch):
    from pathlib import Path

    from kilojoule._setup import _short

    home = tmp_path / "home"
    deep = home / "a" / "b" / "c" / "d" / "e"
    deep.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(deep)
    assert _short(deep / "kilojoule.toml") == "kilojoule.toml"
    assert _short(home / "a" / "b" / "kilojoule.toml") == "../../../kilojoule.toml"
    assert _short(home / ".kilojoule.toml") == "~/.kilojoule.toml"  # five folders up
