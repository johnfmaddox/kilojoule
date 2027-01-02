# -*- coding: utf-8 -*-
"""Tests for kilojoule.solution_hash's check_solution(s) indicator symbols
and legend:

- the symbols are native LaTeX (\\checkmark/\\approx/\\times), which renders
  in both the HTML/MathJax and PDF/pdflatex exports; emoji render only in
  the former
- the legend has only the symbols that appear in a given batch of checks
- check_solution's filename= argument reaches the hash-database lookup
"""

import pytest

from kilojoule import solution_hash as sh
from kilojoule.units import Quantity


def test_sol_symbols_are_native_latex_not_emoji():
    assert sh.sol_symbols == {
        "correct": r"\checkmark",
        "partial": r"\approx",
        "incorrect": r"\times",
    }


def test_build_legend_default_includes_all_three():
    legend = sh.build_legend()
    assert r"\checkmark" in legend
    assert r"\approx" in legend
    assert r"\times" in legend


def test_build_legend_filters_to_given_kinds():
    legend = sh.build_legend({"correct"})
    assert r"\checkmark" in legend
    assert r"\approx" not in legend
    assert r"\times" not in legend


def test_build_legend_preserves_canonical_order_regardless_of_input_order():
    legend = sh.build_legend({"incorrect", "correct"})
    assert legend.index(r"\checkmark") < legend.index(r"\times")


def test_build_legend_empty_kinds_returns_empty_string():
    assert sh.build_legend(set()) == ""


@pytest.fixture
def hash_db(tmp_path, monkeypatch):
    """A real hash database file for one variable "x", stored at 3
    significant figures, plus a namespace and a captured-display hook."""
    monkeypatch.chdir(tmp_path)
    namespace = {}
    sh.store_solution(
        "x", value=Quantity(5.00, "m"), namespace=namespace,
        filename=".test_hashes", sigfigs=3,
    )
    captured = []
    monkeypatch.setattr(sh, "display", lambda obj: captured.append(obj))
    return namespace, captured


def test_check_solution_forwards_filename_to_lookup(hash_db):
    """check_solution passes its filename= on to read_solution_hash(), which
    would otherwise read the default ".solution_hashes"."""
    namespace, _ = hash_db
    body, kind = sh.check_solution(
        "x", value=Quantity(5.00, "m"), namespace=namespace,
        filename=".test_hashes", single_check=False,
    )
    assert kind == "correct"


def test_check_solution_reports_partial_and_incorrect(hash_db):
    namespace, _ = hash_db
    _, partial_kind = sh.check_solution(
        "x", value=Quantity(5.4, "m"), namespace=namespace,
        filename=".test_hashes", single_check=False,
    )
    _, incorrect_kind = sh.check_solution(
        "x", value=Quantity(9.9, "m"), namespace=namespace,
        filename=".test_hashes", single_check=False,
    )
    assert partial_kind == "partial"
    assert incorrect_kind == "incorrect"


def test_check_solution_missing_key_reports_none_kind(hash_db):
    namespace, _ = hash_db
    _, kind = sh.check_solution(
        "not_a_stored_variable", value=Quantity(1, "m"), namespace=namespace,
        filename=".test_hashes", single_check=False,
    )
    assert kind is None


def test_check_solutions_no_legend_when_everything_correct(hash_db):
    """All-correct has nothing to decode -- no legend at all, even when
    legend=True."""
    namespace, captured = hash_db
    items = [
        {"name": "x", "value": Quantity(5.00, "m")},
        {"name": "x", "value": Quantity(5.00, "m")},
    ]
    sh.check_solutions(items, namespace=namespace, filename=".test_hashes", legend=True)
    assert len(captured) == 1  # just the result, no legend
    assert r"\checkmark" in captured[0].data


def test_check_solutions_legend_includes_correct_even_if_none_present(hash_db):
    """Once anything is partial/incorrect, the legend always explains the
    checkmark too, even if this particular batch had no fully-correct
    answer -- the student still needs to know what they're aiming for."""
    namespace, captured = hash_db
    items = [
        {"name": "x", "value": Quantity(5.4, "m")},   # partial
        {"name": "x", "value": Quantity(9.9, "m")},   # incorrect
    ]
    sh.check_solutions(items, namespace=namespace, filename=".test_hashes", legend=True)
    assert len(captured) == 2
    _, legend_tex = (obj.data for obj in captured)
    assert r"\checkmark" in legend_tex
    assert r"\approx" in legend_tex
    assert r"\times" in legend_tex


def test_check_solutions_legend_shows_all_kinds_present(hash_db):
    namespace, captured = hash_db
    items = [
        {"name": "x", "value": Quantity(5.00, "m")},   # correct
        {"name": "x", "value": Quantity(5.4, "m")},     # partial
        {"name": "x", "value": Quantity(9.9, "m")},     # incorrect
    ]
    sh.check_solutions(items, namespace=namespace, filename=".test_hashes", legend=True)
    _, legend_tex = (obj.data for obj in captured)
    assert r"\checkmark" in legend_tex
    assert r"\approx" in legend_tex
    assert r"\times" in legend_tex


def test_check_solutions_legend_partial_only_still_includes_correct(hash_db):
    namespace, captured = hash_db
    items = [{"name": "x", "value": Quantity(5.4, "m")}]  # partial only
    sh.check_solutions(items, namespace=namespace, filename=".test_hashes", legend=True)
    _, legend_tex = (obj.data for obj in captured)
    assert r"\checkmark" in legend_tex
    assert r"\approx" in legend_tex
    assert r"\times" not in legend_tex


def test_check_solutions_no_legend_display_when_legend_false(hash_db):
    namespace, captured = hash_db
    sh.check_solutions(
        [{"name": "x", "value": Quantity(5.00, "m")}],
        namespace=namespace, filename=".test_hashes", legend=False,
    )
    assert len(captured) == 1  # just the result, no legend


def test_check_solutions_no_legend_when_nothing_checkable(hash_db):
    """Every item missing from the hash database (kind=None) -- nothing to
    explain, so no legend even with legend=True."""
    namespace, captured = hash_db
    items = [{"name": "not_stored", "value": Quantity(1, "m")}]
    sh.check_solutions(items, namespace=namespace, filename=".test_hashes", legend=True)
    assert len(captured) == 1


def _states(**columns):
    """columns like a notebook's T, x, ... with the given states"""
    from kilojoule.organization import Column

    namespace = {}
    for symbol, (units, values) in columns.items():
        prop = Column(symbol, units=units)
        for state, value in values.items():
            prop[state] = value
        namespace[symbol] = prop
    return namespace


def test_store_solutions_skips_undefined_names_and_stores_the_rest(tmp_path, monkeypatch):
    """A compressed liquid has no quality: a missing x[2] doesn't stop
    store_solutions from storing what comes after it in the list."""
    monkeypatch.chdir(tmp_path)
    namespace = _states(T=("K", {1: 300, 2: 400}), x=("", {1: 0.5}))
    names = ["T[1]", "x[1]", "x[2]", "y", "T[2]"]
    with pytest.warns(UserWarning, match=r"aren't defined: x\[2\], y$"):
        sh.store_solutions(names, namespace=namespace, ext_hash_location=tmp_path / "none")
    stored = sh.read_solution_hashes()
    assert sorted(stored) == ["T[1]", "T[2]", "x[1]"]
    assert sh.read_solution_hashes("student/.solution_hashes") == stored


def test_store_solutions_with_nothing_defined_warns_and_copies_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match="aren't defined: a, b"):
        sh.store_solutions("a b", namespace={}, ext_hash_location=tmp_path / "none")
    assert not (tmp_path / ".solution_hashes").exists()
    assert not (tmp_path / "student").exists()


def test_store_solutions_with_everything_defined_does_not_warn(tmp_path, monkeypatch):
    import warnings

    monkeypatch.chdir(tmp_path)
    namespace = _states(T=("K", {1: 300}))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sh.store_solutions("T[1]", namespace=namespace, ext_hash_location=tmp_path / "none")
    assert list(sh.read_solution_hashes()) == ["T[1]"]


def test_store_and_check_a_temperature_in_degC(tmp_path, monkeypatch):
    """A Quantity with an offset unit has no truth value: `value or eval(...)`
    raised 'Boolean value of PlainQuantity with offset unit is ambiguous'."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sh, "display", lambda obj: None)
    namespace = {"T_max": Quantity(35.0, "degC")}
    sh.store_solutions("T_max", namespace=namespace, ext_hash_location=tmp_path / "none")
    sh.store_solution("T_min", value=Quantity(5.0, "degC"), namespace={})
    _, kind = sh.check_solution("T_max", namespace=namespace, single_check=False)
    _, kind_given = sh.check_solution(
        "T_min", value=Quantity(5.0, "degC"), namespace={}, single_check=False
    )
    assert (kind, kind_given) == ("correct", "correct")


@pytest.mark.parametrize("value", [168, 31.6])
def test_plain_numbers_store_and_check(tmp_path, monkeypatch, value):
    """A plain int or float stores and checks, though it has no units and no
    .magnitude."""
    monkeypatch.chdir(tmp_path)
    captured = []
    monkeypatch.setattr(sh, "display", lambda obj: captured.append(obj))
    sh.store_solution("n", value=value, namespace={}, filename=".h")
    sh.check_solutions("n", namespace={"n": value}, filename=".h")
    assert r"\checkmark" in str(captured[0].data)
    sh.check_solutions("n", namespace={"n": value * 2}, filename=".h")
    assert r"\times" in str(captured[1].data)


def test_an_unknown_is_not_an_answer(tmp_path, monkeypatch):
    from kilojoule import Unknown

    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match="aren't defined: q"):
        sh.store_solutions("q P", namespace={"q": Unknown("W"), "P": Quantity(3, "W")}, copy_to_student=False,
                          ext_hash_location=tmp_path / "none")
    sh.store_solutions("q", namespace={"q": Quantity(5, "W")}, copy_to_student=False,
                          ext_hash_location=tmp_path / "none")
    shown, kind = sh.check_solution("q", namespace={"q": Unknown("W")}, single_check=False)
    assert "??" in shown and kind == "incorrect"


@pytest.mark.parametrize("month, zone", [(1, "CST"), (7, "CDT")])
def test_name_and_date_shows_the_zone_of_the_date(monkeypatch, month, zone):
    """The zone's abbreviation follows the date: standard time in winter,
    daylight time in summer."""
    import datetime as datetime_module

    class FixedDate(datetime_module.datetime):
        @classmethod
        def now(cls, tz=None):
            return tz.localize(cls(2027, month, 15, 9, 30))

    monkeypatch.setattr(datetime_module, "datetime", FixedDate)
    captured = []
    monkeypatch.setattr(sh, "display", lambda obj: captured.append(obj.data))
    sh.name_and_date("Jane Student")
    assert captured[0] == "Jane Student"
    assert captured[1].endswith(f"15, 2027 (09:30 AM {zone})")
