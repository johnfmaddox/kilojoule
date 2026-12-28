"""The deprecated template modules (``from kilojoule.templates.kSI_C import *``)
are shims until 1.0: each warns with the lines that replace it, runs that
``setup()``, and gives the names the template gave"""

import importlib
import subprocess
import sys
import textwrap

import pytest

import kilojoule
import kilojoule.symbols
from kilojoule import params
from kilojoule.common import KilojouleDeprecationWarning
from kilojoule._setup import configure_states
from kilojoule.migrate import TEMPLATES, setup_call

from test_imports import DEPRECATED_SET_UPS


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    yield
    params.reset(user_file=False)
    configure_states(kilojoule.states, "thermo", "kSI", "K")


def star(template):
    """``from kilojoule.<template> import *`` as a first import: the
    namespace, the warnings and what setup() printed"""
    sys.modules.pop(f"kilojoule.{template}", None)
    namespace = {}
    with pytest.warns(KilojouleDeprecationWarning) as caught:
        exec(f"from kilojoule.{template} import *", namespace)
    return namespace, [str(w.message) for w in caught]


def test_every_set_up_module_is_a_template_the_migration_knows():
    assert {f"kilojoule.{t}" for t in TEMPLATES} - {"kilojoule.heat"} == DEPRECATED_SET_UPS


@pytest.mark.parametrize("template", sorted(set(TEMPLATES) - {"heat"}))
def test_each_template_warns_with_its_replacement_and_sets_up(template, capsys):
    namespace, messages = star(template)
    (message,) = messages
    assert f"from kilojoule.{template} import *" in message
    assert "import kilojoule as kj\n    from kilojoule.symbols import *" in message
    assert f"kj.{setup_call(template)}" in message
    assert "kiloJoule set up for" in capsys.readouterr().out
    # what a template gave: the symbols, the functions and objects
    # `from kilojoule import *` gave before 0.7.0, and kj for the new form
    for name in kilojoule.symbols.__all__ + ["setup", "states", "processes", "Summary", "realfluid",
                                             "np", "plt", "Image", "moody_friction_factor",
                                             "properties_dict"]:
        assert name in namespace, name
    assert namespace["kilojoule"] is kilojoule and namespace["kj"] is kilojoule
    assert namespace["states"] is kilojoule.states


def test_kSI_C_sets_up_thermo_in_degC(capsys):
    namespace, _ = star("templates.kSI_C")
    assert params["units.system"] == "kSI" and params["units.T"] == "degC"
    assert namespace["T"].shown_units == "degC" and namespace["T"].units == "K"
    assert namespace["realfluid"].Properties("Water").unit_system == "kSI_C"


def test_the_thermo_templates_k_column_is_the_ratio_of_specific_heats_again(capsys):
    namespace, _ = star("templates.default")
    namespace["k"][1] = 1.4
    assert namespace["k"][1].magnitude == 1.4
    kilojoule.setup("thermo", quiet=True)  # and setup() puts it back
    assert str(kilojoule.states.dict["k"].units) != ""


def test_the_humid_air_templates_give_their_objects(capsys):
    namespace, _ = star("templates.humidair_USCS_F")
    assert isinstance(namespace["humidair"], kilojoule.humidair.Properties)
    assert namespace["humidair"].unit_system == "USCS_F"
    assert namespace["water"].unit_system == "USCS_F"
    namespace, _ = star("templates.humidair_default")
    assert namespace["water"].unit_system == "SI_C"


def test_the_heat_transfer_and_fluids_templates_extras(capsys):
    namespace, _ = star("templates.ht")
    assert namespace["bisect"](lambda x: x - 2, 0, 3) == pytest.approx(2)
    namespace, _ = star("templates.fluids")
    assert namespace["sine"](kilojoule.Quantity(30, "deg")).magnitude == pytest.approx(0.5)
    namespace, _ = star("fluids")
    assert callable(namespace["export_html"])


def test_the_warning_points_at_the_import_line():
    code = textwrap.dedent(
        """
        from kilojoule.templates.kSI_C import *
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stderr.startswith("<string>:2: KilojouleDeprecationWarning: kilojoule.templates.kSI_C is"), \
        result.stderr
