# -*- coding: utf-8 -*-
"""Tests for kilojoule.params: one checked store for kiloJoule's
settings, with defaults, blocks, and settings files."""

import pytest

import kilojoule
from kilojoule import aliases, display, organization, params
from kilojoule._params import (ParameterError, UnknownParameterError, find_definition,
                               user_config_file, user_display_settings)
from kilojoule import _markers
from kilojoule.rubric import set_rubric_display
from kilojoule.units import Quantity


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    yield
    params.reset(user_file=False)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_exported_and_at_defaults():
    assert kilojoule.params is params
    assert "params" not in kilojoule.__all__  # kj.params
    assert params.changed() == {}
    assert params["display.significant_figures"] == "auto"
    assert params["display.table_significant_figures"] == 4
    assert params["properties.aliases"] == dict(aliases.DEFAULTS)
    assert "all at their defaults" in repr(params)


def test_settings_are_where_kilojoule_reads_them():
    params["display.table_significant_figures"] = 3
    params["display.loop_passes"] = 8
    params["display.rubric"] = "rs"
    assert organization.table_sig_figs == 3
    assert display.DEFAULT_PASSES == 8
    assert _markers.default_display == "sr"  # put in stage order
    set_rubric_display("n")
    assert params["display.rubric"] == "n"


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
@pytest.mark.usefixtures("plain_digits")
def test_significant_figures_reach_showcalc_values():
    value = Quantity(1.23456789, "m", exact=True)
    assert "1.2346" in display.numeric_to_string(value)
    params["display.significant_figures"] = 3
    assert "1.23" in display.numeric_to_string(value)
    assert "1.235" not in display.numeric_to_string(value)
    # a number says how many for a value with an uncertainty too; "auto" is the value's own
    typed = Quantity(1.23456789, "m")
    assert "1.23\\ " in display.numeric_to_string(typed)
    params["display.significant_figures"] = "auto"
    assert "1.23456789" in display.numeric_to_string(typed)
    assert display.significant_figures == 5 and display.auto_figures


def test_misspelled_key_suggests_the_right_one():
    with pytest.raises(UnknownParameterError, match="display.significant_figures"):
        params["display.sig_figs"] = 3
    with pytest.raises(KeyError):
        params["display.sig_figs"]
    with pytest.raises(UnknownParameterError, match="sections are"):
        params["widgets.frobnicate"] = 1
    with pytest.raises(UnknownParameterError, match="styles.unknown"):
        params["colours.unknown"] = 1
    assert "display.sig_figs" not in params
    assert "names.anything" in params


@pytest.mark.parametrize("key, value, message", [
    ("display.significant_figures", 0, "from 1 to 15"),
    ("display.significant_figures", 4.0, "whole number"),
    ("display.upright_multichar_names", "yes", "True or False"),
    ("display.rubric", "sx", "letters"),
    ("display.italic_multichar_exceptions", "fg", "for one word"),
    ("display.latex_post_rules", {"(": "x"}, "regular expression"),
    ("properties.aliases", {"k": "conductivity"}, "full name"),
    ("units.system", "kSi", "Did you mean 'kSI'"),
    ("units.T", "kPa", "isn't a temperature unit"),
    ("names.mdot", 3, "LaTeX text"),
])
def test_invalid_values_are_errors(key, value, message):
    before = params.get(key)
    with pytest.raises(ParameterError, match=message):
        params[key] = value
    assert params.get(key) == before


def test_names_are_set_latex_names():
    display.set_latex({"mdot_cw": r"\dot{m}_{cw}"})
    assert params["names.mdot_cw"] == r"\dot{m}_{cw}"
    params["names.Qdot_net"] = r"\dot{Q}_{net}"
    assert display.to_latex("Qdot_net") == r"\dot{Q}_{net}"
    assert params.changed() == {"names.mdot_cw": r"\dot{m}_{cw}",
                                "names.Qdot_net": r"\dot{Q}_{net}"}
    params.reset()
    assert "mdot_cw" not in display.name_latex
    assert display.name_latex == display.DEFAULT_NAME_LATEX  # kiloJoule's own names stay


def test_update_merges_dicts_and_none_removes():
    params.update({"properties.aliases": {"lam": "thermal_conductivity", "gamma": None}},
                  display={"significant_figures": 4})
    assert aliases.current()["lam"] == "thermal_conductivity"
    assert "gamma" not in aliases.current()
    assert aliases.current()["conductivity"] == "thermal_conductivity"
    assert params["display.significant_figures"] == 4
    params["properties.aliases"] = {"k": "heat_capacity_ratio"}  # replaces the set
    assert aliases.current() == {"k": "heat_capacity_ratio"}


def test_update_checks_every_key_before_changing_any():
    with pytest.raises(UnknownParameterError):
        params.update({"display.significant_figures": 3, "display.nope": 1})
    assert params["display.significant_figures"] == "auto"


def test_aliases_set_shows_in_params_and_reset_restores():
    aliases.set(conductivity="electrical_conductivity")
    assert params.changed()["properties.aliases"]["conductivity"] == "electrical_conductivity"
    params.reset()
    assert aliases.current() == dict(aliases.DEFAULTS)


def test_context_puts_settings_back_even_after_an_error():
    params["display.table_caption"] = "States"
    with pytest.raises(RuntimeError):
        with params.context(display={"table_caption": "Inside"}, names={"x_1": "X"}):
            assert organization.default_table_caption == "Inside"
            assert display.name_latex["x_1"] == "X"
            raise RuntimeError
    assert organization.default_table_caption == "States"
    assert "x_1" not in display.name_latex


def test_delete_returns_a_setting_to_its_default():
    params["display.table_max_decimals"] = 2
    del params["display.table_max_decimals"]
    assert organization.table_max_decimals == 6
    params["names.foo"] = "F"
    del params["names.foo"]
    assert "foo" not in params["names"]


def test_describe_names_every_setting():
    text = params.describe()
    for key in params.keys():
        assert key in text
    assert "now 'auto', default 'auto'" in params.describe("display.significant_figures")


# ------------------------------------------------------------ user's file


def test_users_display_settings_apply_on_reset(tmp_path):
    write(tmp_path / "config" / "kilojoule.toml", """
[display]
significant_figures = 4

[names]
mdot = '\\dot{m}'

[profiles.mine]
units = { system = "USCS" }
""")
    assert params.reset() == user_config_file()
    assert params["display.significant_figures"] == 4
    assert display.name_latex["mdot"] == r"\dot{m}"
    assert params["units.system"] is None  # a profile applies only when named
    params.reset(user_file=False)
    assert params["display.significant_figures"] == "auto"


@pytest.mark.parametrize("text, message", [
    ("[units]\nsystem = 'USCS'\n", r"Put it in a profile"),
    ("[properties]\naliases = {}\n", r"Put it in a profile"),
    ("[colors]\nx = 1\n", "doesn't know"),
    ("[display]\nsig_figs = 4\n", "significant_figures"),
    ("[display\n", "isn't valid TOML"),
])
def test_users_file_problems_are_errors(tmp_path, text, message):
    path = write(tmp_path / "config" / "kilojoule.toml", text)
    with pytest.raises(ParameterError, match=message):
        user_display_settings(path)


# ------------------------------------------------------------- profiles


def test_profile_found_in_a_folder_above(tmp_path):
    course = write(tmp_path / "course" / "kilojoule.toml", "[profiles.me321]\nunits = { system = 'kSI' }\n")
    notebook_dir = tmp_path / "course" / "hw1"
    notebook_dir.mkdir()
    definition, path = find_definition("profiles", "me321", start=notebook_dir)
    assert definition == {"units": {"system": "kSI"}}
    assert path == course


def test_profile_defined_differently_twice_is_an_error(tmp_path):
    write(tmp_path / "course" / "kilojoule.toml", "[profiles.p]\ndisplay = { significant_figures = 4 }\n")
    write(tmp_path / "config" / "kilojoule.toml", "[profiles.p]\ndisplay = { significant_figures = 3 }\n")
    with pytest.raises(ParameterError, match="defined differently"):
        find_definition("profiles", "p", start=tmp_path / "course")


def test_missing_profile_says_where_kilojoule_looked(tmp_path):
    write(tmp_path / "course" / "kilojoule.toml", "[profiles.me321]\n")
    with pytest.raises(ParameterError, match=r"No profile named 'me322'.*Did you mean 'me321'"):
        find_definition("profiles", "me322", start=tmp_path / "course")


def test_named_file_must_exist(tmp_path):
    with pytest.raises(ParameterError, match="no settings file"):
        find_definition("profiles", "x", start=tmp_path, config=tmp_path / "missing.toml")


# ----------------------------------------------------------- matplotlib


def test_matplotlib_settings_apply_and_come_back():
    matplotlib = pytest.importorskip("matplotlib")
    import kilojoule.plotting  # noqa: F401 -- kiloJoule's own defaults

    before = matplotlib.rcParams["lines.linewidth"]
    params["matplotlib.lines.linewidth"] = 3.5
    assert matplotlib.rcParams["lines.linewidth"] == 3.5
    with pytest.raises(ParameterError, match="lines.linewidth"):
        params["matplotlib.lines.linewdth"] = 2
    params.reset()
    assert matplotlib.rcParams["lines.linewidth"] == before
