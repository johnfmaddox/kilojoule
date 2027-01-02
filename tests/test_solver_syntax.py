"""Tests for the solver's syntax, apart from its solutions (test_solver.py):
what a notebook writes for it, and how mistakes in it are reported.
``Unknown(units, guess=, bounds=)``; the ``solver.enabled`` and
``solver.method`` settings, through ``params``, ``setup(solver=)`` and a profile's
``[solver]``; and ``%%kilojoule --solve`` and ``--no-solve``."""

import warnings

import pytest

import kilojoule
from kilojoule import Unknown, params, setup
from kilojoule._params import ParameterError
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

@pytest.fixture(autouse=True)
def _fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    params.reset()
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)
    kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")


def _namespace(**values):
    namespace = {"Quantity": Quantity, "Unknown": Unknown}
    namespace.update(values)
    return namespace


# ------------------------------------------------- Unknown(guess=, bounds=)


def test_a_guess_and_bounds_are_kept_in_the_unknowns_units():
    T = Unknown("degC", guess=25, bounds=(0, None))
    declared = unknowns.declaration(T)
    assert declared.guess.to("K").magnitude == pytest.approx(298.15)
    assert kilojoule.units.display_units(declared.guess) == "degC"
    assert declared.low.to("K").magnitude == pytest.approx(273.15)
    assert declared.high is None


def test_quantities_are_converted_to_the_unknowns_units():
    p = Unknown("kPa", guess=Quantity(2, "bar"), bounds=[Quantity(1, "atm"), None])
    declared = unknowns.declaration(p)
    assert declared.guess.units == Quantity(1, "kPa").units
    assert declared.guess.magnitude == pytest.approx(200)
    assert declared.low.magnitude == pytest.approx(101.325)


def test_an_unknown_with_no_units_takes_plain_numbers():
    x = Unknown(guess=0.5, bounds=(0, 1))
    declared = unknowns.declaration(x)
    assert (declared.guess, declared.low, declared.high) == (0.5, 0, 1)
    assert unknowns.declaration(Unknown(guess=Quantity(0.5, ""))).guess == 0.5


def test_without_a_guess_or_bounds_there_is_no_declaration():
    assert unknowns.declaration(Unknown("K")) is None
    assert unknowns.declaration(Unknown()) is None


def test_a_named_unknown_takes_its_latest_declaration():
    Unknown("K", name="T_9", guess=300)
    assert unknowns.declaration(Unknown("K", name="T_9")) is None
    assert unknowns.declaration(Unknown("K", name="T_9", guess=310)).guess.magnitude == 310


@pytest.mark.parametrize("kwargs, error, message", [
    ({"guess": "300"}, TypeError, "must be a number or a quantity"),
    ({"guess": True}, TypeError, "must be a number or a quantity"),
    ({"guess": Quantity(3, "kg")}, TypeError, "doesn't convert to degC"),
    ({"guess": Quantity([1, 2], "K")}, TypeError, "must be one number"),
    ({"guess": float("nan")}, ValueError, "must be finite"),
    ({"bounds": 5}, TypeError, "takes a pair"),
    ({"bounds": (5,)}, TypeError, "takes a pair"),
    ({"bounds": (None, None)}, ValueError, "sets no bound"),
    ({"bounds": (10, 0)}, ValueError, "low bound, 10 degC, must be below the high bound, 0 degC"),
    ({"bounds": (10, 10)}, ValueError, "must be below"),
    ({"guess": 200, "bounds": (0, 100)}, ValueError, r"guess= 200 degC is outside bounds=\(0, 100\)"),
    ({"guess": Quantity(500, "K"), "bounds": (None, 100)}, ValueError, "500 K is outside"),
])
def test_guesses_and_bounds_are_checked(kwargs, error, message):
    with pytest.raises(error, match=message):
        Unknown("degC", **kwargs)


def test_a_guess_with_units_for_an_unknown_without_them_is_refused():
    with pytest.raises(TypeError, match="has no units"):
        Unknown(guess=Quantity(3, "kg"))


def test_an_unknown_can_not_be_a_guess():
    with pytest.raises(TypeError, match="must be a number or a quantity"):
        Unknown("K", guess=Unknown("K"))


def test_showcalc_keeps_the_declaration_and_lists_it():
    namespace = _namespace()
    calc = Calculations(namespace=namespace, input_string=(
        'T_s = Unknown("degC", guess=25, bounds=(0, 100))\n'
        'p_2 = Unknown("kPa", bounds=(0, None))\n'
        'x_3 = Unknown(bounds=(None, 1))\n'
        'm_4 = Unknown("kg")\n'))
    entries = unknowns.registry(namespace).entries
    assert entries["T_s"].declaration.guess.to("K").magnitude == pytest.approx(298.15)
    assert entries["m_4"].declaration is None
    output = calc.cell_output
    assert r"guess $25.0\ \mathrm{{}^{\circ}C}$, between $0.0\ \mathrm{{}^{\circ}C}$ and $100.0\ \mathrm{{}^{\circ}C}$" in output
    assert r"at least $0\ \mathrm{kPa}$" in output
    assert "at most $1$" in output
    m_row = next(line for line in output.splitlines() if "m_{4}" in line and "declared" in line)
    assert "guess" not in m_row and "at least" not in m_row


# ------------------------------------------------------ the solver switch


def test_the_solver_is_off_by_default():
    assert params["solver.enabled"] is False
    assert Calculations(namespace=_namespace(), input_string="a = 1\n").solve is False


def test_turning_it_on_is_kept():
    with warnings.catch_warnings(action="error"):  # no warning
        params["solver.enabled"] = True
    assert params["solver.enabled"] is True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params["solver.enabled"] = False  # turning it off says nothing
    with pytest.raises(ParameterError, match="True or False"):
        params["solver.enabled"] = "yes"
    with pytest.raises(ParameterError):
        params["solver.method"] = "newton"


def test_setup_takes_solver_settings_and_resets_them():
    with warnings.catch_warnings(action="error"):  # no warning
        setup("thermo", solver={"enabled": True}, quiet=True)
    assert params["solver.enabled"] is True
    assert Calculations(namespace=_namespace(), input_string="a = 1\n").solve is True
    setup("thermo", quiet=True)
    assert params["solver.enabled"] is False
    with pytest.raises(ParameterError, match="takes a dict"):
        setup("thermo", solver=True, quiet=True)


def test_a_profile_can_turn_it_on(tmp_path):
    (tmp_path / "kilojoule.toml").write_text(
        '[profiles.p]\npreset = "thermo"\nsolver = { enabled = true }\n', encoding="utf-8")
    with warnings.catch_warnings(action="error"):  # no warning
        setup(profile="p", quiet=True)
    assert params["solver.enabled"] is True


def test_the_users_own_file_can_not_turn_it_on_for_every_notebook(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "kilojoule.toml").write_text("[solver]\nenabled = true\n", encoding="utf-8")
    with pytest.raises(ParameterError, match="Put it in a profile"):
        setup("thermo", quiet=True)


def test_a_cell_can_say_otherwise():
    params["solver.enabled"] = False
    with warnings.catch_warnings(action="error"):  # no warning
        calc = Calculations(namespace=_namespace(), input_string="a = 1\n", solve=True)
    assert calc.solve is True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params["solver.enabled"] = True
    assert Calculations(namespace=_namespace(), input_string="a = 1\n", solve=False).solve is False
    with pytest.raises(TypeError, match="True, False, None or one of"):
        Calculations(namespace=_namespace(), input_string="a = 1\n", solve="yes")


def test_the_magic_flags():
    pytest.importorskip("IPython")
    from IPython.core.magic_arguments import parse_argstring

    from kilojoule.magics import KilojouleMagics

    magic = KilojouleMagics.kilojoule
    assert parse_argstring(magic, "").solve is None
    assert parse_argstring(magic, "--solve").solve is True
    assert parse_argstring(magic, "--no-solve").solve is False
    assert parse_argstring(magic, "--strict --no-solve").strict is True


# ------------------------------------------------------ the solver's method


def test_the_method_is_symbolic_then_numeric_by_default():
    assert params["solver.method"] == "auto"
    assert Calculations(namespace=_namespace(), input_string="a = 1\n").solve_method == "auto"


@pytest.mark.parametrize("method", ["auto", "symbolic", "numeric"])
def test_the_method_is_a_setting(method):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # choosing a method alone doesn't warn
        params["solver.method"] = method
    assert params["solver.method"] == method
    calc = Calculations(namespace=_namespace(), input_string="a = 1\n")
    assert (calc.solve, calc.solve_method) == (False, method)


def test_a_method_it_does_not_know_is_refused():
    with pytest.raises(ParameterError, match="Did you mean 'numeric'"):
        params["solver.method"] = "numerical"
    with pytest.raises(ParameterError, match="isn't one of"):
        params["solver.method"] = "algebraic"


def test_setup_and_profiles_take_the_method(tmp_path):
    setup("thermo", solver={"method": "numeric"}, quiet=True)
    assert params["solver.method"] == "numeric"
    setup("thermo", quiet=True)
    assert params["solver.method"] == "auto"
    (tmp_path / "kilojoule.toml").write_text(
        '[profiles.p]\npreset = "thermo"\nsolver = { enabled = true, method = "symbolic" }\n',
        encoding="utf-8")
    with warnings.catch_warnings(action="error"):  # no warning
        setup(profile="p", quiet=True)
    assert (params["solver.enabled"], params["solver.method"]) == (True, "symbolic")


@pytest.mark.parametrize("method", ["auto", "symbolic", "numeric"])
def test_a_cell_can_solve_its_own_way(method):
    params["solver.method"] = "auto"
    with warnings.catch_warnings(action="error"):  # no warning
        calc = Calculations(namespace=_namespace(), input_string="a = 1\n", solve=method)
    assert (calc.solve, calc.solve_method) == (True, method)


def test_a_cell_solve_method_it_does_not_know_is_refused():
    with pytest.raises(TypeError, match="'numeric'"):
        Calculations(namespace=_namespace(), input_string="a = 1\n", solve="numerical")


def test_the_magic_flag_takes_a_method():
    pytest.importorskip("IPython")
    from IPython.core.error import UsageError
    from IPython.core.magic_arguments import parse_argstring

    from kilojoule.magics import KilojouleMagics

    magic = KilojouleMagics.kilojoule
    assert parse_argstring(magic, "--solve numeric").solve == "numeric"
    assert parse_argstring(magic, "--solve symbolic --strict").solve == "symbolic"
    assert parse_argstring(magic, "--solve --strict").solve is True
    with pytest.raises(UsageError, match="takes no value, or one of auto, symbolic, numeric"):
        parse_argstring(magic, "--solve fast")


# ---------------------------------------------------------------- the time limit


def test_the_time_limit_is_a_setting():
    from kilojoule._showcalc import solver

    assert params["solver.time_limit"] == 5.0
    params["solver.time_limit"] = 20
    assert params["solver.time_limit"] == 20.0 and solver.time_limit == 20.0
    setup("thermo", solver={"time_limit": 2.5}, quiet=True)
    assert solver.time_limit == 2.5
    setup("thermo", quiet=True)
    assert solver.time_limit == 5.0


def test_the_steps_time_limit_is_a_setting_of_its_own():
    from kilojoule._showcalc import solver

    assert params["solver.steps_time_limit"] == solver.steps_time_limit == 30.0
    setup("thermo", solver={"steps_time_limit": 45}, quiet=True)
    assert solver.steps_time_limit == 45.0 and solver.time_limit == 5.0
    setup("thermo", quiet=True)
    assert solver.steps_time_limit == 30.0


def test_steps_give_up_before_a_checked_cell_is_stopped():
    # a student's notebook: the cell must go on to its answers though its steps don't end
    from dataclasses import fields
    from inspect import signature

    from kilojoule.grading._folder import Grading
    from kilojoule.rubric._check import run_check

    given = next(f.default for f in fields(Grading) if f.name == "timeout")
    assert params["solver.steps_time_limit"] <= min(given, signature(run_check).parameters["timeout"].default)/2


@pytest.mark.parametrize("setting", ["solver.time_limit", "solver.steps_time_limit"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), True, "5 s"])
def test_a_time_limit_that_is_not_a_positive_number_is_refused(setting, value):
    with pytest.raises(ParameterError, match="number of seconds greater than 0"):
        params[setting] = value
