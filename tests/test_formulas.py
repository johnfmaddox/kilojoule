# -*- coding: utf-8 -*-
"""Tests for kilojoule.formulas (roadmap feature 15, step 1): formula
files and sets, evaluating, rearranging, ranges and cases, showing, and
code to paste."""

import math
import subprocess
import sys
import textwrap
import warnings

import pytest

from kilojoule import Equation, Formula, Quantity, formulas, params
from kilojoule._params import ParameterError
from kilojoule.formulas import (
    FormulaError, FormulaFileWarning, FormulaRangeError, FormulaRangeWarning,
)
from kilojoule.formulas._sets import library


@pytest.fixture(autouse=True)
def _clean_library(monkeypatch):
    """Each test starts from the built-in sets, and leaves them so"""
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    yield
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    monkeypatch.undo()
    library.reload()


def _write(folder, name, text):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


SIMPLE = """\
    schema = 1
    name = "Doubling"
    kind = "definition"
    equation = "y = 2*x"
    output = "y"
    note = "Twice x."

    [symbols]
    y = { quantity = "result" }
    x = { quantity = "input" }
"""


# ------------------------------------------------------------- built-in sets


def test_built_in_sets_load_and_validate():
    assert {"thermo", "heat_transfer", "fluids"} <= set(formulas.sets())
    assert formulas.problems() == []
    assert formulas.validate() == []
    assert len(formulas.ids()) >= 15


def test_formulas_are_reached_by_id_set_name_and_alias():
    f = formulas.dittus_boelter
    assert f is formulas.heat_transfer.dittus_boelter
    assert formulas.get("Dittus–Boelter") is f
    assert formulas.get("dittus-boelter") is f
    assert formulas.get("McAdams") is f
    assert formulas.get("heat_transfer.dittus_boelter") is f
    assert "dittus_boelter" in dir(formulas)
    with pytest.raises(AttributeError, match="did you mean 'dittus_boelter'"):
        formulas.dittus
    with pytest.raises(KeyError):
        formulas.get("no_such_formula")


def test_metadata():
    f = formulas.hilpert
    assert f.kind == "correlation"
    assert f.qualified_id == "heat_transfer.hilpert"
    assert f.source == "Hilpert (1933); Knudsen and Katz (1958)"
    assert [r.key for r in f.references] == ["Hilpert1933", "Knudsen1958"]
    assert f.facets["flow"] == ("external",)
    assert f.output == "Nubar_D"
    assert f.params == ("C", "m")
    assert repr(f) == "<Formula heat_transfer.hilpert: Hilpert>"


# --------------------------------------------------------------- evaluating


def test_output_from_the_other_symbols():
    nu = formulas.dittus_boelter(Re_D=5e4, Pr=0.7, process="heating")
    assert nu.magnitude == pytest.approx(0.023 * 5e4**0.8 * 0.7**0.4)
    nu = formulas.dittus_boelter(Re_D=Quantity(5e4, ""), Pr=0.7, process="cooling")
    assert nu.magnitude == pytest.approx(0.023 * 5e4**0.8 * 0.7**0.3)


def test_any_symbol_numerically():
    f = formulas.dittus_boelter
    nu = f(Re_D=5e4, Pr=0.7, process="heating")
    assert f.evaluate("Re_D", Nu_D=nu, Pr=0.7, process="heating").magnitude == pytest.approx(5e4)
    assert f.evaluate("Pr", Nu_D=nu, Re_D=5e4, process="heating").magnitude == pytest.approx(0.7)


def test_implicit_equation_is_solved():
    smooth = formulas.colebrook(Re_D=1e5, epsilon=Quantity(0, "m"), D=Quantity(5, "cm"))
    assert smooth.magnitude == pytest.approx(0.0180, rel=5e-3)
    rough = dict(Re_D=1e5, epsilon=Quantity(0.05, "mm"), D=Quantity(5, "cm"))
    f = formulas.colebrook(**rough).magnitude
    assert 1 / math.sqrt(f) == pytest.approx(-2 * math.log10(0.001 / 3.7 + 2.51 / (1e5 * math.sqrt(f))))
    assert formulas.haaland(**rough).magnitude == pytest.approx(f, rel=0.02)


@pytest.mark.parametrize("re", [1, 20, 1000, 2e4, 1e5])
def test_cases_chosen_by_value_both_ways(re):
    case = formulas.hilpert.case(Re_D=re)
    nu = formulas.hilpert(Re_D=re, Pr=0.7)
    assert nu.magnitude == pytest.approx(case.params["C"] * re ** case.params["m"] * 0.7 ** (1 / 3))
    assert formulas.hilpert.evaluate("Re_D", Nubar_D=nu, Pr=0.7).magnitude == pytest.approx(re)


def test_options_are_required_and_checked():
    with pytest.raises(TypeError, match="process='heating' or 'cooling'"):
        formulas.dittus_boelter(Re_D=5e4, Pr=0.7)
    with pytest.raises(ValueError, match="not 'warming'"):
        formulas.dittus_boelter(Re_D=5e4, Pr=0.7, process="warming")
    with pytest.raises(ValueError, match="no case of Hilpert applies"):
        formulas.hilpert(Re_D=1e7, Pr=0.7)


def test_arguments_are_checked():
    with pytest.raises(TypeError, match="Did you mean 'Pr'"):
        formulas.dittus_boelter(Re_D=5e4, Prr=0.7, process="heating")
    with pytest.raises(TypeError, match="needs Pr"):
        formulas.dittus_boelter(Re_D=5e4, process="heating")
    with pytest.raises(TypeError, match="has no single output"):
        formulas.steady_flow_energy(Qdot=Quantity(1, "kW"))


def test_units_are_converted_and_checked():
    q = formulas.newton_cooling(h=Quantity(25, "W/m^2/K"), A_s=Quantity(2e4, "cm^2"),
                                T_s=Quantity(77, "degC"), T_inf=Quantity(27, "degC"))
    assert q.units == Quantity(1, "W").units
    assert q.magnitude == pytest.approx(2500)
    with pytest.raises(TypeError, match="not the number 25"):
        formulas.newton_cooling(h=25, A_s=Quantity(2, "m^2"), T_s=Quantity(350, "K"),
                                T_inf=Quantity(300, "K"))
    with pytest.raises(TypeError, match="doesn't convert"):
        formulas.newton_cooling(h=Quantity(25, "W"), A_s=Quantity(2, "m^2"),
                                T_s=Quantity(350, "K"), T_inf=Quantity(300, "K"))


def test_constants_with_units():
    wdot = formulas.steady_flow_energy.evaluate(
        "Wdot", Qdot=Quantity(0, "kW"), mdot=Quantity(1, "kg/s"), h_i=Quantity(100, "kJ/kg"),
        h_e=Quantity(100, "kJ/kg"), Vel_i=Quantity(0, "m/s"), Vel_e=Quantity(0, "m/s"),
        z_i=Quantity(100, "m"), z_e=Quantity(0, "m"))
    assert wdot.to("kW").magnitude == pytest.approx(9.80665 * 100 / 1000)


def test_every_symbol_given_is_a_check():
    good = formulas.carnot_efficiency(eta_Carnot=2 / 3, T_L=Quantity(300, "K"), T_H=Quantity(900, "K"))
    bad = formulas.carnot_efficiency(eta_Carnot=0.7, T_L=Quantity(300, "K"), T_H=Quantity(900, "K"))
    assert good and not bad
    assert "✓" in repr(good) and "residual" in repr(bad)


# -------------------------------------------------------------------- range


def test_out_of_range_warns_at_the_callers_line():
    with pytest.warns(FormulaRangeWarning, match=r"Re_D >= 1e4\): Re_D = 5000") as caught:
        formulas.dittus_boelter(Re_D=5e3, Pr=0.7, process="heating")
    assert caught[0].filename == __file__


def test_out_of_range_can_be_turned_off_or_made_an_error():
    params["formulas.out_of_range"] = "ignore"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        formulas.dittus_boelter(Re_D=5e3, Pr=0.7, process="heating")
    params["formulas.out_of_range"] = "error"
    with pytest.raises(FormulaRangeError):
        formulas.dittus_boelter(Re_D=5e3, Pr=0.7, process="heating")
    with pytest.raises(ParameterError):
        params["formulas.out_of_range"] = "loud"


def test_check_lists_each_condition():
    report = formulas.dittus_boelter.check(Re_D=5e3, Pr=0.7)
    assert not report
    assert [c.text for c in report.failed] == ["Re_D >= 1e4"]
    assert [c.text for c in report.unchecked] == ["L/D >= 10"]
    assert formulas.dittus_boelter.check(Re_D=5e4, Pr=0.7, L=Quantity(2, "m"), D=Quantity(2, "cm"))


# -------------------------------------------------------------- rearranging


def test_solved_for_keeps_decimals_and_agrees():
    f = formulas.dittus_boelter.solved_for("Re_D")
    assert f.output == "Re_D" and "0.023" in f.equation
    assert f.cases == formulas.dittus_boelter.cases
    nu = formulas.dittus_boelter(Re_D=5e4, Pr=0.7, process="heating")
    assert f(Nu_D=nu, Pr=0.7, process="heating").magnitude == pytest.approx(5e4)
    assert formulas.newton_cooling.solved_for("T_s").equation == "T_s = T_inf + q/(A_s*h)"


def test_solved_for_without_a_closed_form():
    with pytest.raises(ValueError, match="no closed form"):
        formulas.churchill_bernstein.solved_for("Re_D")


# ------------------------------------------------------------------ showing


def test_markdown_has_everything():
    text = formulas.hilpert.markdown()
    for part in (r"\overline{\mathrm{Nu}}_D", "film temperature", r"4000 \le \mathrm{Re}_D < 40000",
                 "**Valid:**", "**Source:** Hilpert (1933)", "| 0.193 | 0.618 |"):
        assert part in text
    assert formulas.hilpert._repr_markdown_() == text


def test_show_with_the_notebooks_names():
    Re_D_water, Pr_water = Quantity(2e4, ""), 0.7  # noqa: F841 (read by show)
    C = 99  # noqa: F841: the notebook's C isn't the formula's
    eq = formulas.hilpert.show(Nubar_D="Nubar_D_water", Re_D="Re_D_water", Pr="Pr_water",
                               show="sn", hide=True)
    text = eq.markdown()
    assert r"Re_{D,\mathrm{water}}" in text
    assert "0.193" in text and "99" not in text
    assert r"$4000 \le \mathrm{Re}_D < 40000$: $C = 0.193$" in text
    assert "Hilpert, from Hilpert (1933)" in text


def test_equation_takes_a_formula():
    Re = Quantity(5e4, "")  # noqa: F841
    eq = Equation(formulas.dittus_boelter, Re_D="Re", Pr=0.7, process="cooling", show="sn", hide=True)
    text = eq.markdown()
    assert r"\mathrm{Nu}_D" in text and "0.3" in text and "Dittus–Boelter" in text
    assert Equation(formulas.dittus_boelter, hide=True, note=False).note is None
    with pytest.raises(TypeError, match="foo"):
        Equation("x = y", foo=1, hide=True)
    with pytest.raises(TypeError, match="has no symbol or option 'foo'"):
        Equation(formulas.dittus_boelter, foo="x", hide=True)
    with pytest.raises(ValueError, match="also one of its own symbols"):
        Equation(formulas.dittus_boelter, Nu_D="Pr*2", hide=True)


# --------------------------------------------------------------------- code


def _run(code, **values):
    namespace = dict(values)
    exec(code, namespace)
    return namespace


def test_code_runs_without_kilojoule():
    out = _run(formulas.hilpert.code(), Re_D=2e4, Pr=0.7)
    assert out["Nubar_D"] == pytest.approx(formulas.hilpert(Re_D=2e4, Pr=0.7).magnitude)
    out = _run(formulas.dittus_boelter.code(process="cooling", names={"Re_D": "Re", "Nu_D": "Nu"}),
               Re=5e4, Pr=0.7)
    assert out["Nu"] == pytest.approx(0.023 * 5e4**0.8 * 0.7**0.3)
    out = _run(formulas.dittus_boelter.code(target="Re_D", process="heating"), Nu_D=114.536, Pr=0.7)
    assert out["Re_D"] == pytest.approx(5e4, rel=1e-5)
    code = formulas.dittus_boelter.code()
    assert "process = ...  # 'heating' or 'cooling'" in code
    with pytest.raises(ValueError, match="no case"):
        _run(code, Re_D=5e4, Pr=0.7)


def test_code_for_an_implicit_equation_uses_a_root_finder():
    code = formulas.colebrook.code()
    assert "brentq" in code and "from math import log10, sqrt" in code
    out = _run(code.replace("brentq(_residual, ..., ...)", "brentq(_residual, 0.005, 0.1)"),
               Re_D=1e5, epsilon=0.00005, D=0.05)
    assert out["f"] == pytest.approx(formulas.colebrook(
        Re_D=1e5, epsilon=Quantity(0.05, "mm"), D=Quantity(5, "cm")).magnitude)


def test_code_for_showcalc():
    lines = formulas.hilpert.code(style="showcalc").splitlines()
    assert lines[0] == "'Hilpert, from Hilpert (1933); Knudsen and Katz (1958)'"
    assert lines[1] == "#= Nubar_D = C*Re_D**m*Pr**(1/3)"


# --------------------------------------------------------- defining formulas


def test_formula_in_a_notebook():
    f = formulas.add(Formula("doubling", name="Doubling", kind="definition", equation="y = 2*x",
                             output="y", symbols={"y": {}, "x": {}}))
    assert formulas.doubling is f and formulas.session.doubling is f
    assert f(x=3).magnitude == 6
    g = formulas.add(Formula("doubling", name="Doubling", kind="definition", equation="y = 3*x",
                             output="y", symbols={"y": {}, "x": {}}))
    assert formulas.doubling is g
    with pytest.raises(ValueError, match="comes from"):
        formulas.add(Formula("x2", name="X", kind="definition", equation="y = 2*x",
                             symbols={"y": {}, "x": {}}, set="thermo"))


@pytest.mark.parametrize("fields, message", [
    (dict(equation="y = 2*x*z", symbols={"y": {}, "x": {}}), "uses z, which isn't declared"),
    (dict(equation="y = 2*x", symbols={"y": {}, "x": {}, "w": {}}), "isn't in the equation"),
    (dict(equation="y = 2*x", symbols={"y": {}, "show": {}}), "can't be named 'show'"),
    (dict(equation="y = x[1]", symbols={"y": {}, "x": {}}), "uses Subscript"),
    (dict(equation="y = foo(x)", symbols={"y": {}, "x": {}}), "calls foo()"),
    (dict(equation="y = 2*x = 3*x", symbols={"y": {}, "x": {}}), "has 3 sides"),
    (dict(equation="y = n*x", symbols={"y": {}, "x": {}}, options={"n": ["a"]}), "is an option"),
    (dict(equation="y = 2*x", symbols={"y": {}, "x": {"units": "furlongs_per_fortnight"}}), "units"),
    (dict(equation="y = 2*x", symbols={"y": {}, "x": {}}, output="z"), "output 'z'"),
    (dict(equation="y = C*x", symbols={"y": {}, "x": {}},
          cases=[{"when": "x < 1", "C": 1}, {"when": "x >= 1", "D": 2}]), "same coefficients"),
    (dict(equation="y = 2*x", symbols={"y": {}, "x": {}}, kind="guess"), "kind is one of"),
    (dict(equation="y = 2*x", symbols={"y": {}, "x": {}}, schema=2), "a newer kiloJoule"),
])
def test_invalid_formulas_are_refused(fields, message):
    fields = {"name": "Bad", "kind": "definition", **fields}
    with pytest.raises(FormulaError, match=message):
        Formula("bad", **fields)


# --------------------------------------------------------------------- sets


def test_users_own_set(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    _write(tmp_path / "formulas", "doubling.toml", SIMPLE)
    formulas.reload()
    assert formulas.doubling.qualified_id == "user.doubling"
    assert formulas.sets()["user"].place == "user"


def test_course_set_next_to_kilojoule_toml(tmp_path, monkeypatch):
    course = tmp_path / "ME325"
    _write(course, "kilojoule.toml", "")
    _write(course / "formulas" / "me325", "set.toml", 'schema = 1\ntitle = "ME 325"\n')
    _write(course / "formulas" / "me325", "doubling.toml", SIMPLE)
    notebooks = course / "Examples" / "Ex1"
    notebooks.mkdir(parents=True)
    monkeypatch.chdir(notebooks)
    formulas.reload()
    assert formulas.me325.doubling.set == "me325"
    assert formulas.sets()["me325"].place == "project"


def test_same_id_in_two_sets_needs_the_full_name(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    _write(tmp_path / "formulas" / "mine", "hilpert.toml", SIMPLE)
    formulas.reload()
    with pytest.raises(AttributeError, match="heat_transfer.hilpert, mine.hilpert"):
        formulas.hilpert
    assert formulas.heat_transfer.hilpert.name == "Hilpert"
    assert formulas.mine.hilpert.name == "Doubling"


def test_a_broken_file_is_skipped_with_a_warning(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    _write(tmp_path / "formulas", "doubling.toml", SIMPLE)
    _write(tmp_path / "formulas", "broken.toml", SIMPLE.replace('kind = "definition"', 'knd = "x"'))
    with pytest.warns(FormulaFileWarning, match="broken.toml.*knd"):
        formulas.reload()
    assert formulas.doubling.name == "Doubling"
    assert [p.name for p, _ in formulas.problems()] == ["broken.toml"]


def test_extends_adds_notes_and_references(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    folder = tmp_path / "formulas" / "course"
    _write(folder, "set.toml", """\
        schema = 1
        [[references]]
        key = "Text2020"
        authors = ["A. Author"]
        year = 2020
        title = "A Textbook"
        publication = "A Publisher"
    """)
    _write(folder, "dittus_textbook.toml", """\
        schema = 1
        extends = "heat_transfer.dittus_boelter"
        references = [{ key = "Text2020", where = "Eq. (8.60)" }]
        note = "Use n = 0.4 in homework."
    """)
    formulas.reload()
    f = formulas.dittus_boelter
    assert f.source.endswith("Author (2020), Eq. (8.60) (course)")
    assert f.notes[-1] == "Use n = 0.4 in homework."
    assert "Use n = 0.4 in homework" in f.markdown()


def test_validate_a_folder(tmp_path):
    folder = tmp_path / "set"
    _write(folder, "set.toml", 'schema = 1\n[facets]\nflow = ["internal"]\n')
    _write(folder, "doubling.toml", SIMPLE + """
    [facets]
    flow = "externall"

    [[examples]]
    given = { x = 2 }
    expect = { y = 5 }
    """)
    messages = formulas.validate(folder)
    assert any("'externall' isn't one of internal" in m for m in messages)
    assert any("example 1: y is 4, not 5" in m for m in messages)


def test_command_line_validate(tmp_path):
    folder = tmp_path / "set"
    _write(folder, "doubling.toml", SIMPLE)
    result = subprocess.run([sys.executable, "-m", "kilojoule.formulas", "validate", str(folder)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no problems" in result.stdout


def test_sets_load_on_first_use():
    code = ("import kilojoule; from kilojoule.formulas._sets import library; "
            "assert library._sets is None; kilojoule.formulas.hilpert; assert library._sets")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
