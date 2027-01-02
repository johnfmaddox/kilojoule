# -*- coding: utf-8 -*-
"""Tests for kilojoule.formulas: formula files and sets, evaluating,
rearranging, ranges and cases, showing, code to paste, formulas in
%%kilojoule, searching, and the pages made for the docs."""

import math
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest

import kilojoule as kj
from kilojoule import Equation, Formula, Quantity, formulas, params
from kilojoule._params import ParameterError
from kilojoule.formulas import (
    FormulaError, FormulaFileWarning, FormulaRangeError, FormulaRangeWarning,
)
from kilojoule.formulas._sets import library
from kilojoule.formulas._docs import formula_section


@pytest.fixture(autouse=True)
def _clean_library(monkeypatch, restore_formula_library):
    """Each test starts from the built-in sets, and leaves them so"""
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    params["formulas.textbooks"] = ()
    yield
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    params["formulas.textbooks"] = ()
    monkeypatch.undo()
    restore_formula_library()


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
    assert f.applies_to["flow"] == ("external",)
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
    smooth = formulas.moody_friction_factor(Re_D=1e5, epsilon=Quantity(0, "m"), D=Quantity(5, "cm"))
    assert smooth.magnitude == pytest.approx(0.0180, rel=5e-3)
    rough = dict(Re_D=1e5, epsilon=Quantity(0.05, "mm"), D=Quantity(5, "cm"))
    f = formulas.moody_friction_factor(**rough).magnitude
    assert 1 / math.sqrt(f) == pytest.approx(-2 * math.log10(0.001 / 3.7 + 2.51 / (1e5 * math.sqrt(f))))
    assert formulas.haaland(**rough).magnitude == pytest.approx(f, rel=0.02)


def test_arrays_in_different_cases_are_found_element_by_element():
    import numpy as np

    rough = dict(epsilon=Quantity(0.0015, "mm"), D=Quantity(2, "cm"))
    re = [1000, 5e4, 1e5]  # laminar, then Colebrook, solved for numerically
    f = formulas.moody_friction_factor(Re_D=Quantity(np.array(re), ""), **rough)
    assert f.shape == (3,)
    for value, r in zip(f.magnitude, re):
        assert value == pytest.approx(formulas.moody_friction_factor(Re_D=r, **rough).magnitude)
    # an explicit equation solved for numerically
    f_H = formulas.haaland(Re_D=np.array([5e4, 1e5]), **rough)
    assert list(f_H.magnitude) == pytest.approx([formulas.haaland(Re_D=r, **rough).magnitude for r in (5e4, 1e5)])
    # arrays broadcast together
    grid = formulas.moody_friction_factor(Re_D=np.array([[5e4], [1e5]]), D=rough["D"],
                                          epsilon=Quantity(np.array([0.0015, 0.05]), "mm"))
    assert grid.shape == (2, 2)
    assert grid.magnitude[1, 0] == pytest.approx(f.magnitude[2])
    with pytest.raises(ValueError, match="don't broadcast"):
        formulas.moody_friction_factor(Re_D=np.array([5e4, 1e5, 2e5]), epsilon=rough["epsilon"],
                                       D=Quantity(np.array([1, 2]), "cm"))


def test_an_array_out_of_range_warns_once():
    import numpy as np

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nu = formulas.dittus_boelter(Re_D=np.array([5e3, 5e4]), Pr=0.7, process="heating")
    assert nu.magnitude[1] == pytest.approx(0.023 * 5e4**0.8 * 0.7**0.4)
    assert len(caught) == 1 and "Re_D = [5000, 50000]" in str(caught[0].message)
    # a chained range compares each element
    assert formulas.hilpert.check(Re_D=np.array([10, 1e3]), Pr=0.7)
    assert not formulas.hilpert.check(Re_D=np.array([10, 1e6]), Pr=0.7)


def test_an_element_without_a_value_says_which():
    import numpy as np

    with pytest.raises(ValueError, match=r"element 1: Nu_D = 1e-09"):
        formulas.dittus_boelter.evaluate("Re_D", Nu_D=np.array([150, 1e-9]), Pr=0.7, process="heating",
                                         bounds=(1, 1e7))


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


def test_a_condition_joins_comparisons_with_and():
    z = formulas.zukauskas
    assert z.case(Re_D=500, Pr=20).params == {"C": 0.51, "m": 0.5, "n": 0.36}
    assert z.case(Re_D=500, Pr=5).params["n"] == 0.37
    with pytest.raises(ValueError, match="depends on Pr"):
        z.case(Re_D=500)
    assert z.evaluate("Re_D", Nubar_D=z(Re_D=500, Pr=20, Pr_s=10), Pr=20, Pr_s=10).magnitude == pytest.approx(500)
    assert r"$40 \le \mathrm{Re}_D < 1000,\ \mathrm{Pr} > 10$" in z._cases_table()
    assert "elif 40 <= Re_D < 1000 and Pr > 10:" in z.code()
    assert _run(z.code(), Re_D=500, Pr=20, Pr_s=10)["Nubar_D"] == pytest.approx(39.873, rel=1e-4)
    with pytest.raises(FormulaError, match="not both"):
        Formula("bad", name="Bad", kind="definition", equation="y = C*x", symbols={"y": {}, "x": {}},
                cases=[{"when": "x < 1 or x > 2 and x < 5", "C": 1}])


def test_a_condition_joins_comparisons_with_or():
    m = formulas.moody_friction_factor
    gap = m.range[0]
    assert gap.text == "Re_D <= Re_cr or Re_D >= 4000"
    assert gap.latex(m._latex_names()) == r"\mathrm{Re}_D \le \mathrm{Re}_{cr}\ \text{or}\ \mathrm{Re}_D \ge 4000"
    assert gap.bounds("Re_D") == (None, None)  # a gap, not a bound
    smooth = dict(epsilon=Quantity(0, "m"), D=Quantity(5, "cm"))
    assert [met for _, met in m.check(Re_D=3000, **smooth).results] == [False, True]
    assert m.check(Re_D=1000, **smooth)
    with pytest.warns(UserWarning, match="outside its range"):
        m(Re_D=3000, **smooth)
    assert "fluids.moody_friction_factor" not in formulas.search("friction").where(Re_D=3000).ids


def _line(**symbols):
    """y = a*x + b, with b = 1 unless given"""
    spec = {"y": {"units": "m"}, "a": {"units": "m/s"}, "x": {"units": "s"},
            "b": {"units": "m", "default": 1}}
    for name, extra in symbols.items():
        spec[name] = {**spec[name], **extra}
    return Formula("line", name="Line", kind="model", equation="y = a*x + b", output="y", symbols=spec)


def test_a_symbol_with_a_default_needn_t_be_given():
    f = _line()
    assert f.defaults == {"b": Quantity(1, "m")}
    assert f(a=Quantity(2, "m/s"), x=Quantity(3, "s")) == Quantity(7, "m")
    assert f(a=Quantity(2, "m/s"), x=Quantity(3, "s"), b=Quantity(50, "cm")) == Quantity(6.5, "m")
    # finding another symbol uses it; finding it ignores the default
    assert f.evaluate("x", y=Quantity(7, "m"), a=Quantity(2, "m/s")).magnitude == pytest.approx(3)
    assert f.evaluate("b", y=Quantity(7, "m"), a=Quantity(2, "m/s"), x=Quantity(3, "s")).magnitude == pytest.approx(1)
    # every other symbol given, with the default: a check
    assert f(y=Quantity(7, "m"), a=Quantity(2, "m/s"), x=Quantity(3, "s"))
    # a string with units, converted to the symbol's
    assert _line(b={"default": "20 cm"}).defaults["b"] == Quantity(0.2, "m")
    # kept when rearranged, shown in the symbol table, set in code
    assert f.solved_for("x").defaults == f.defaults
    assert "| $b$ | default 1 m | $\\mathrm{m}$ |" in f.markdown()
    assert "| $b$ | length; default 1 m | $\\mathrm{m}$ |" in _line(b={"quantity": "length"}).markdown()
    # but not the default of the symbol it's solved for, which it finds
    for_b = f.solved_for("b")
    assert for_b.defaults == {}
    assert for_b(y=Quantity(7, "m"), a=Quantity(2, "m/s"), x=Quantity(3, "s")).magnitude == pytest.approx(1)
    assert for_b.solved_for("x").defaults == f.defaults
    code = f.code()
    assert "b = 1  # b, its default; change it if needed" in code and "Inputs: a (a), x (x)\n" in code
    assert _run(code, a=2, x=3)["y"] == 7


@pytest.mark.parametrize("default, message", [
    (True, "is a number"),
    ([1], "is a number"),
    ("1 s", "doesn't convert"),
    ("1 parsec parsec", "doesn't convert"),
])
def test_a_default_is_a_number_or_a_string_with_units(default, message):
    with pytest.raises(FormulaError, match=message):
        _line(b={"default": default})


def test_a_condition_compares_symbols_in_the_same_units():
    spec = {"y": {}, "x": {"units": "K"}, "x_max": {"units": "degC", "default": 100}}
    with pytest.raises(FormulaError, match="compares x .K. with x_max .degC."):
        Formula("bad", name="Bad", kind="model", equation="y = x", symbols=spec, range=["x <= x_max"])
    spec["x_max"]["units"] = "K"
    assert Formula("ok", name="OK", kind="model", equation="y = x", symbols=spec, range=["x <= x_max"])


def test_the_moody_friction_factor_takes_a_critical_reynolds_number():
    m = formulas.moody_friction_factor
    assert m.defaults == {"Re_cr": Quantity(2300, "")}
    smooth = dict(epsilon=Quantity(0, "m"), D=Quantity(5, "cm"))
    assert m.case(Re_D=2200).equation == "f = 64/Re_D"
    assert m.case(Re_D=2200, Re_cr=2000).equation != "f = 64/Re_D"  # Colebrook from 2000
    assert m(Re_D=2500, Re_cr=3000).magnitude == pytest.approx(0.0256)
    # the range follows it: laminar to Re_cr, then Colebrook from 4000
    assert m.check(Re_D=2500, Re_cr=3000, **smooth)
    assert not m.check(Re_D=2500, **smooth)
    with pytest.warns(UserWarning, match="Re_cr = 2300"):
        m(Re_D=2500, **smooth)
    assert m.range[0].bounds("Re_D", {"Re_cr": 2300}) == (None, None)  # still a gap
    assert formulas.hilpert.range[0].bounds("Re_D", {"Re_cr": 1}) == (0.4, 4e5)
    # it's set, not searched by
    assert "Re_cr" not in formulas.search("friction").ranges()
    assert "Re_cr = 2300  # critical Reynolds number, its default" in m.code()
    from kilojoule.formulas import _docs

    page = _docs.formula_section(m)
    assert "critical Reynolds number; default 2300 |" in page
    assert "    # Re_cr=2300,  # critical Reynolds number; optional, default 2300" in page


def test_a_calculation_with_a_default_symbol(notebook):
    formula = _line()
    notebook["line"] = formula
    output = _cell("""\
        y_1 = line(a=Quantity(2, 'm/s'), x=Quantity(3, 's'))
        y_2 = line(a=Quantity(2, 'm/s'), x=Quantity(3, 's'), b=Quantity(2, 'm'))
        """, notebook)
    first, second = output.split("y_{2}")
    assert r"1\ \mathrm{m}" in first and r"$b = 1\ \mathrm{m}$ (its default)" in first  # its units upright
    assert "its default" not in second
    assert notebook["y_1"] == Quantity(7, "m") and notebook["y_2"] == Quantity(8, "m")
    output = _cell("f_lam = kj.formulas.moody_friction_factor(Re_D=1000, Re_cr=3000)\n", notebook)
    assert "its default" not in output and r"\frac{ 64 }{ 1000 }" in output


def test_colebrook_is_a_case_of_the_moody_friction_factor():
    m = formulas.moody_friction_factor
    assert formulas.colebrook is m and formulas.get("Colebrook–White") is m
    assert "colebrook" not in formulas.fluids.formulas


def test_the_laminar_friction_factor_is_a_case_of_the_moody_friction_factor():
    m = formulas.moody_friction_factor
    assert formulas.laminar_friction_factor is m and formulas.get("Hagen–Poiseuille friction factor") is m
    assert "laminar_friction_factor" not in formulas.fluids.formulas
    assert m(Re_D=1000).magnitude == pytest.approx(0.064)


def test_a_case_takes_an_option_and_a_condition():
    h = formulas.horizontal_plate_free_convection
    assert h(Ra_L=1e6, orientation="hot facing up").magnitude == pytest.approx(0.54 * 1e6 ** 0.25)
    assert h(Ra_L=1e8, orientation="hot facing up").magnitude == pytest.approx(0.15 * 1e8 ** (1 / 3))
    assert h(Ra_L=1e8, orientation="hot facing down").magnitude == pytest.approx(0.52 * 1e8 ** 0.2)
    with pytest.raises(TypeError, match="say which orientation"):
        h(Ra_L=1e6)
    with pytest.raises(ValueError, match="no case"):
        h(Ra_L=1e10, orientation="hot facing down")
    assert "orientation = hot facing up" in h._cases_table()
    code = h.code()
    assert "orientation = ...  # 'hot facing up' or 'hot facing down'" in code
    assert "if 1e4 <= Ra_L < 1e7 and orientation == 'hot facing up':" in code
    assert "orientation ==" not in h.code(orientation="hot facing up")
    # rearranged, it keeps both halves of each case
    s = h.solved_for("Ra_L")
    assert [c.when for c in s.cases] == [c.when for c in h.cases]
    assert s(Nubar_L=17.076, orientation="hot facing up").magnitude == pytest.approx(1e6, rel=1e-4)
    with pytest.raises(FormulaError, match="isn't one of its"):
        Formula("bad", name="Bad", kind="definition", equation="y = C*x", symbols={"y": {}, "x": {}},
                options={"side": ["a", "b"]},
                cases=[{"when": {"side": "a", "conditions": "x < 1"}, "C": 1}])


def test_a_case_can_have_its_own_equation():
    moody = formulas.moody_friction_factor
    smooth = dict(epsilon=Quantity(0, "m"), D=Quantity(5, "cm"))
    assert moody(Re_D=1000).magnitude == pytest.approx(0.064)  # laminar needs no roughness
    assert moody(Re_D=25000, **smooth).magnitude == pytest.approx(0.0245207, rel=1e-5)
    assert moody.case(Re_D=1000).equation == "f = 64/Re_D"
    assert moody(f=0.064, Re_D=1000)  # every symbol of its case: a check
    # finding Re_D tries each case it has the symbols for
    assert moody.evaluate("Re_D", f=0.064).magnitude == pytest.approx(1000)
    assert moody.evaluate("Re_D", f=0.0245207, **smooth).magnitude == pytest.approx(25000, rel=1e-4)
    with pytest.raises(TypeError, match="need epsilon, D too"):
        moody.evaluate("Re_D", f=0.02)
    with pytest.raises(TypeError, match="needs epsilon, D too"):
        moody(Re_D=25000)
    # rearranged, each case's equation is
    for_re = moody.solved_for("Re_D")
    assert for_re.equation is None and for_re.cases[0].equation == "Re_D = 64/f"
    assert for_re(f=0.064).magnitude == pytest.approx(1000)
    with pytest.raises(ValueError, match="epsilon isn't in the equation for Re_D <= Re_cr"):
        moody.solved_for("epsilon")


def test_a_formula_whose_cases_have_equations_is_shown_piecewise():
    moody = formulas.moody_friction_factor
    text = moody.markdown()
    assert r"\begin{cases} f = \frac{ 64 }{ \mathrm{Re}_D } & \mathrm{Re}_D \le \mathrm{Re}_{cr} \\ " in text
    assert r"& \mathrm{Re}_D > \mathrm{Re}_{cr} \end{cases}" in text
    assert "| When |" not in text  # no coefficients: the cases are in the equation
    assert moody.cases[0].describe() == "Re_D <= Re_cr: f = 64/Re_D"
    assert (r"$f = \frac{ 64 }{ \mathrm{Re}_D }$ for $\mathrm{Re}_D \le \mathrm{Re}_{cr}$"
            in moody._shown(moody.cases[0]).after)


def test_code_for_cases_with_their_own_equations():
    moody = formulas.moody_friction_factor
    code = moody.code()
    assert "if Re_D <= Re_cr:\n    f = 64/Re_D\nelif Re_D > Re_cr:\n    def _residual(f):" in code
    assert "from scipy.optimize import brentq" in code
    assert _run(code, Re_D=1000)["f"] == pytest.approx(0.064)
    turbulent = code.replace("brentq(_residual, ..., ...)", "brentq(_residual, 1e-3, 1)")
    out = _run(turbulent, Re_D=25000, epsilon=0.0, D=0.05)
    assert out["f"] == pytest.approx(0.0245207, rel=1e-5)
    assert "#= $\\begin{cases}" in moody.code(style="kilojoule")
    # a case chosen by the symbol being found can't be chosen in code
    with pytest.raises(ValueError, match="depends on Re_D"):
        moody.code(target="Re_D")
    with pytest.raises(ValueError, match="depends on Re_D"):
        formulas.hilpert.code(target="Re_D")


def test_cases_may_mix_the_formulas_equation_and_their_own():
    f = Formula("mixed", name="Mixed", kind="model", equation="y = C*x", output="y",
                symbols={"y": {}, "x": {"positive": True}},
                cases=[{"when": "x < 1", "C": 2}, {"when": "x >= 1", "equation": "y = x**2 + B", "B": 1}])
    assert f.params == ("C", "B")
    assert f(x=0.5).magnitude == pytest.approx(1) and f(x=2).magnitude == pytest.approx(5)
    assert "| 2 | — |" in f._cases_table() and "| — | 1 |" in f._cases_table()
    assert _run(f.code(), x=2)["y"] == pytest.approx(5)
    again = f.solved_for("x")
    assert again.equation == "x = y/C" and again.cases[1].equation == "x = sqrt(-B + y)"


@pytest.mark.parametrize("fields, message", [
    (dict(equation="y = x", cases=[{"when": "x < 1", "equation": "y = 2*x"},
                                   {"when": "x >= 1", "equation": "y = 3*x"}]), "is never used"),
    (dict(cases=[{"when": "x < 1", "equation": "y = 2*x"}, {"when": "x >= 1", "C": 3}]), "it has none"),
    (dict(cases=[{"when": "x < 1", "equation": "y = 2*x", "C": 1}]), "coefficient C isn't in its equation"),
    (dict(cases=[{"when": "x < 1", "equation": "y = 2*z"}]), "uses z, which isn't declared"),
    (dict(cases=[{"when": "x < 1", "equation": "y = 2*x"}, {"when": "x >= 1", "equation": "2 = x"}],
          output="y"), "case 2: its equation doesn't have the output 'y'"),
])
def test_invalid_case_equations_are_refused(fields, message):
    fields = {"name": "Bad", "kind": "model", "symbols": {"y": {}, "x": {}}, **fields}
    with pytest.raises(FormulaError, match=message):
        Formula("bad", **fields)


def test_large_and_small_numbers_in_conditions_are_powers_of_ten():
    morgan = formulas.morgan._cases_table()
    assert r"$10^{-10} \le \mathrm{Ra}_D < 0.01$" in morgan
    assert r"$10^{4} \le \mathrm{Ra}_D < 10^{7}$" in morgan
    assert r"4 \times 10^{4} \le \mathrm{Re}_D \le 4 \times 10^{5}" in formulas.hilpert._cases_table()
    # the code keeps them as written
    assert "1e-10 <= Ra_D < 1e-2" in formulas.morgan.code()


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


def test_a_check_shows_both_sides_in_the_right_sides_units():
    given = dict(R=Quantity(0.287, "kJ/kg/K"), T=Quantity(300, "K"))
    good = formulas.ideal_gas_law.balance(p=Quantity(100, "kPa"), v=Quantity(0.861, "m^3/kg"), **given)
    assert repr(good) == "Ideal gas law: 86.1 kJ/kg = 86.1 kJ/kg ✓"
    assert str(good.lhs.units) != str(good.rhs.units)  # each side is kept as the equation gives it
    bad = formulas.ideal_gas_law.balance(p=Quantity(100, "kPa"), v=Quantity(0.9, "m^3/kg"), **given)
    assert repr(bad) == "Ideal gas law: 90 kJ/kg = 86.1 kJ/kg ≠, residual 3.9 kJ/kg"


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


#: film boiling on a cylinder holds below a radius that the formula works out from these
SMALL_CYLINDER = dict(Nubar_Bromley=20, rho_l=Quantity(957.9, "kg/m^3"), rho_v=Quantity(0.4902, "kg/m^3"),
                      sigma=Quantity(0.0589, "N/m"))


def test_a_range_can_test_what_the_formula_works_out():
    f = formulas.heat_transfer.film_boiling_small_cylinder
    with pytest.warns(FormulaRangeWarning, match=r"R_p < 1\.86\): R_p = 1[89]\d\d") as caught:
        f(D=Quantity(10, "m"), **SMALL_CYLINDER)
    assert len(caught) == 1
    with pytest.warns(FormulaRangeWarning, match=r"R_p < 1\.86") as caught:
        f(D=Quantity([1, 2, 10000], "mm"), **SMALL_CYLINDER)
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f(D=Quantity(1, "mm"), **SMALL_CYLINDER)
    assert f.check(D=Quantity(1, "mm"), **SMALL_CYLINDER)
    assert [c.text for c in f.check(D=Quantity(10, "m"), **SMALL_CYLINDER).failed] == ["R_p < 1.86"]
    assert [c.text for c in f.check(D=Quantity(10, "m")).unchecked] == ["R_p < 1.86"]   # the densities aren't given


def test_a_range_can_test_what_one_case_works_out():
    f = formulas.heat_transfer.schmidt_fin_efficiency
    fin = dict(m=Quantity(50, "1/m"), r=Quantity(1, "cm"), fin="annular")
    with pytest.warns(FormulaRangeWarning, match=r"R_r > 1\): R_r = 0\.5"):
        f(r_2=Quantity(5, "mm"), **fin)
    with pytest.warns(FormulaRangeWarning, match=r"R_r > 1\)"):
        f(r_2=Quantity([5, 20], "mm"), **fin)
    assert f.check(r_2=Quantity(2, "cm"), **fin).results[0][1] is True
    assert f.check(m=Quantity(50, "1/m"), r=Quantity(1, "cm")).results[0][1] is None   # which fin, and how large?


def test_each_range_on_something_worked_out_is_tested():
    untested = []
    for f in formulas.search():
        wanted = [c.text for c in f.range if c.names & set(f.all_intermediates)]
        if wanted and f.examples:
            given = [{n: Quantity(v) if isinstance(v, str) and n not in f.options else v for n, v in each["given"].items()}
                     for each in f.examples]
            met = {c.text for values in given for c, ok in f.check(**values).results if ok}
            untested += [(f.id, text) for text in wanted if text not in met]
    assert untested == []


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
    for part in (r"\overline{\mathrm{Nu}}_D", "film temperature", r"4000 \le \mathrm{Re}_D < 4 \times 10^{4}",
                 "**Range:**", "**Source:** Hilpert (1933)", "| 0.193 | 0.618 |"):
        assert part in text
    assert formulas.hilpert._repr_markdown_() == text


def test_a_notes_asterisks_arent_emphasis():
    """``F_D = C*(rho*u**2/2)*A`` is a product, in math"""
    import re

    formula = formulas.get("flat_plate_mixed_friction_average")
    assert r"$F_{D} = \overline{C}_{f,L}\,(\rho\,u_{\infty}^{2}/2)\,L\,w$" in formula._shown().after
    for name in formulas.ids():
        shown = formulas.get(name)._shown()
        prose = re.sub(r"\$[^$]*\$|`[^`]*`", "", "\n".join([shown.lead, shown.after.split("\n\n")[0], shown.footnote]))
        assert not re.search(r"(?<!\\)\*", prose), name


def test_show_with_the_notebooks_names():
    Re_D_water, Pr_water = Quantity(2e4, ""), 0.7  # noqa: F841 (read by show)
    C = 99  # noqa: F841: the notebook's C isn't the formula's
    eq = formulas.hilpert.show(Nubar_D="Nubar_D_water", Re_D="Re_D_water", Pr="Pr_water",
                               show="sn", hide=True)
    text = eq.markdown()
    assert r"Re_{D,\mathrm{water}}" in text
    assert "0.193" in text and "99" not in text
    assert r", $C = 0.193$, and $m = 0.618$ for $4000 \le \mathrm{Re}_D < 4 \times 10^{4}$." in text
    assert text.startswith("Hilpert (Hilpert, 1933; Knudsen and Katz, 1958):")
    # what each of the notebook's names is, after the equation
    assert r"where $\overline{Nu}_{D,\mathrm{water}}$ is the average Nusselt number, " in text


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
    code = formulas.moody_friction_factor.code()
    assert "brentq" in code and "from math import log10, sqrt" in code
    out = _run(code.replace("brentq(_residual, ..., ...)", "brentq(_residual, 0.005, 0.1)"),
               Re_D=1e5, epsilon=0.00005, D=0.05)
    assert out["f"] == pytest.approx(formulas.moody_friction_factor(
        Re_D=1e5, epsilon=Quantity(0.05, "mm"), D=Quantity(5, "cm")).magnitude)


def test_code_for_showcalc():
    lines = formulas.hilpert.code(style="kilojoule").splitlines()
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
    (dict(equation="y = 2*x*z*w", symbols={"y": {}, "x": {}}), "uses w, z, which aren't declared"),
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


def test_search_results_and_formulas_link_to_their_docs(tmp_path, monkeypatch):
    m = formulas.moody_friction_factor
    page = "https://kilojoule.readthedocs.io/en/latest/formulas/fluids-pipe-flow.html"
    assert m.docs_url == page + "#formula-fluids-moody-friction-factor"
    assert f"[**Moody friction factor**]({m.docs_url}) `fluids.moody_friction_factor`" in (
        formulas.search("friction").markdown())
    assert f"[Docs]({m.docs_url}) · `.template()` gives a call to paste" in m.markdown()
    assert f'<a id="{m.anchor}"></a>' in formula_section(m)
    default = params["formulas.docs_url"]
    try:
        params["formulas.docs_url"] = "https://example.org/kj/"
        assert m.docs_url == "https://example.org/kj/formulas/fluids-pipe-flow.html#formula-fluids-moody-friction-factor"
    finally:
        params["formulas.docs_url"] = default
    # a set of one's own links only if its set.toml says where its page is
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    _write(tmp_path / "formulas" / "mine", "doubling.toml", SIMPLE)
    _write(tmp_path / "formulas" / "theirs", "set.toml", 'schema = 1\ndocs = "https://example.org/theirs.html"\n')
    _write(tmp_path / "formulas" / "theirs", "tripling.toml", SIMPLE.replace("2*x", "3*x"))
    formulas.reload()
    assert formulas.doubling.docs_url is None
    assert "| **Doubling** `mine.doubling` |" in formulas.search("doubling").markdown()
    assert formulas.tripling.docs_url == "https://example.org/theirs.html#formula-theirs-tripling"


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
    assert "Use $n = 0.4$ in homework" in f.markdown()


def test_a_textbook_is_cited_only_in_a_notebook_that_names_it(setup_undone):
    hilpert = formulas.hilpert
    assert "Bergman" not in hilpert.source and "Bergman" not in hilpert.markdown()
    kj.setup("heat transfer", textbook="bergman7", quiet=True)
    assert hilpert.source.endswith("; Bergman et al. (2011), Eq. (7.52) (textbooks.bergman7)")
    assert [r.key for r in hilpert.references][-1] == "Bergman2011"
    kj.setup("heat transfer", quiet=True)  # deleting the argument and re-running takes it away
    assert "Bergman" not in hilpert.source
    for name in ("textbooks.bergman7", ["bergman7"], ("bergman7", "bergman7")):
        params["formulas.textbooks"] = name
        assert params["formulas.textbooks"] == ("bergman7",)
    with pytest.raises(ParameterError, match="no textbook 'bergmann7'; did you mean 'bergman7'"):
        kj.setup("heat transfer", textbook="bergmann7", quiet=True)
    with pytest.raises(ParameterError, match="named by its subset"):
        params["formulas.textbooks"] = ["Bergman 7th"]


def test_setup_says_which_textbook(capsys, setup_undone):
    kj.setup("heat transfer", textbook="bergman7")
    assert "equation numbers from bergman7" in capsys.readouterr().out


def test_a_course_profile_names_the_textbook(tmp_path, monkeypatch, setup_undone):
    _write(tmp_path, "kilojoule.toml", """\
        [profiles.me325]
        textbook = "bergman7"
        [profiles.both]
        textbook = ["textbooks.bergman7"]
        [profiles.wrong]
        textbook = "bergman6"
    """)
    monkeypatch.chdir(tmp_path)
    kj.setup("heat transfer", profile="me325", quiet=True)
    assert params["formulas.textbooks"] == ("bergman7",)
    assert "Bergman" in formulas.hilpert.source
    kj.setup("heat transfer", profile="both", quiet=True)
    assert params["formulas.textbooks"] == ("bergman7",)
    kj.setup("heat transfer", profile="me325", textbook=[], quiet=True)  # the notebook's choice wins
    assert params["formulas.textbooks"] == () and "Bergman" not in formulas.hilpert.source
    with pytest.raises(ParameterError, match=r"profile 'wrong' \(.*\): textbook: there's no textbook 'bergman6'"):
        kj.setup("heat transfer", profile="wrong", quiet=True)


def test_tube_banks_and_jets():
    bank = dict(Re_D_max=Quantity(1e4, ""), Pr=0.7, Pr_s=0.69, C_2=0.86,
                S_T=Quantity(24, "mm"), S_L=Quantity(24, "mm"), arrangement="aligned")
    assert formulas.zukauskas_tube_bank(**bank).magnitude == pytest.approx(67.867, rel=1e-4)
    # Table 7.5 sends 100 < Re_D_max < 1000 to the single-cylinder form
    with pytest.raises(ValueError, match="no case of Zukauskas, tube bank applies"):
        formulas.zukauskas_tube_bank(**{**bank, "Re_D_max": 500})
    jet = formulas.martin_round_nozzle(Re_D=1e4, Pr=0.7, A_r=0.01, H=Quantity(10, "mm"), D=Quantity(2, "mm"))
    assert jet.magnitude == pytest.approx(36.694, rel=1e-4)


def test_turbulent_boundary_layer_grows_faster_than_laminar():
    x = Quantity(1, "m")
    laminar = formulas.flat_plate_laminar_boundary_layer(x=x, Re_x=Quantity(5e5, ""))
    turbulent = formulas.flat_plate_turbulent_boundary_layer(x=x, Re_x=Quantity(5e5, ""))
    assert turbulent.to("mm").magnitude == pytest.approx(26.817, rel=1e-4)
    assert turbulent > laminar  # 0.37 Re**(4/5) vs 5 Re**(1/2) at the same x


def test_hausen_falls_to_the_fully_developed_value():
    Gz_D = formulas.graetz_number(D=Quantity(50, "mm"), L=Quantity(25, "m"), Re_D=1000, Pr=7)
    assert Gz_D.magnitude == pytest.approx(14.0)
    assert formulas.hausen(Gz_D=Gz_D).magnitude == pytest.approx(4.4189, rel=1e-4)
    assert formulas.hausen(Gz_D=1e-3).magnitude == pytest.approx(3.66, rel=1e-4)


def test_laminar_entry_lengths():
    D = Quantity(15, "mm")
    x_fd_h = formulas.laminar_hydrodynamic_entry_length(Re_D=1363.2, D=D)
    x_fd_t = formulas.laminar_thermal_entry_length(Re_D=1363.2, Pr=6.4776, D=D)
    assert x_fd_h.to("m").magnitude == pytest.approx(1.0224, rel=1e-4)
    assert (x_fd_t/x_fd_h).to("").magnitude == pytest.approx(6.4776)


def test_heat_exchanger_effectiveness_cases_meet_at_their_limits():
    """The C_r = 1, C_r = 0 and R = 1 cases are the limits of the general
    forms, so a value just off the limit gives nearly the same answer"""
    near = 1e-6
    for C_r in (1, 1 - near):
        assert formulas.counterflow_effectiveness(NTU=2, C_r=C_r).magnitude == pytest.approx(2/3, rel=1e-5)
        assert formulas.multiple_shell_pass_effectiveness(
            epsilon_1=0.53994, C_r=C_r, n=2).magnitude == pytest.approx(0.701248, rel=1e-5)
    for name in ("cross_flow_unmixed_effectiveness", "cross_flow_cmax_mixed_effectiveness",
                 "cross_flow_cmin_mixed_effectiveness", "parallel_flow_effectiveness",
                 "counterflow_effectiveness"):
        for C_r in (0, near):
            assert getattr(formulas, name)(NTU=2, C_r=C_r).magnitude == pytest.approx(
                formulas.single_stream_effectiveness(NTU=2).magnitude, rel=1e-4), (name, C_r)
    for R in (1, 1 + near):
        assert formulas.lmtd_correction_factor(P=0.4, R=R).magnitude == pytest.approx(0.920937, rel=1e-5)


def test_heat_exchanger_ntu_and_overall_coefficient():
    # Bergman et al. (2011) Eq. (11.29b): NTU = ln((epsilon - 1)/(epsilon*C_r - 1))/(C_r - 1)
    NTU = formulas.counterflow_effectiveness.evaluate("NTU", epsilon=0.8, C_r=0.5)
    assert NTU.magnitude == pytest.approx(math.log((0.8 - 1)/(0.8*0.5 - 1))/(0.5 - 1))
    # Example 11.3's answers, from UA = 10 kW/K
    C_min, C_h = Quantity(3, "kW/K"), Quantity(6, "kW/K")
    epsilon = formulas.counterflow_effectiveness(
        NTU=formulas.number_of_transfer_units(UA=Quantity(10, "kW/K"), C_min=C_min),
        C_r=formulas.capacity_rate_ratio(C_min=C_min, C_max=C_h))
    q_max = formulas.maximum_heat_transfer_rate(
        C_min=C_min, T_h_i=Quantity(60, "degC"), T_c_i=Quantity(30, "degC"))
    assert (epsilon*q_max).to("kW").magnitude == pytest.approx(80.614, rel=1e-4)
    # U_o A_o = U_i A_i, whatever the length
    given = dict(h_i=Quantity(5000, "W/m^2/K"), h_o=Quantity(100, "W/m^2/K"), D_i=Quantity(22, "mm"),
                 D_o=Quantity(27, "mm"), k=Quantity(15, "W/m/K"),
                 Rprimeprime_f_i=Quantity(4e-4, "m^2*K/W"), Rprimeprime_f_o=Quantity(2e-4, "m^2*K/W"))
    U_o = formulas.tube_overall_heat_transfer_coefficient(**given, basis="outer surface")
    U_i = formulas.tube_overall_heat_transfer_coefficient(**given, basis="inner surface")
    assert (U_o*given["D_o"]).to("W/m/K").magnitude == pytest.approx((U_i*given["D_i"]).to("W/m/K").magnitude)
    UA = formulas.overall_heat_transfer_coefficient(
        h_c=given["h_i"], A_c=math.pi*given["D_i"]*Quantity(1, "m"), Rprimeprime_f_c=given["Rprimeprime_f_i"],
        R_w=(math.log(27/22)/(2*math.pi*given["k"]*Quantity(1, "m"))),
        h_h=given["h_o"], A_h=math.pi*given["D_o"]*Quantity(1, "m"), Rprimeprime_f_h=given["Rprimeprime_f_o"])
    assert UA.to("W/K").magnitude == pytest.approx((U_o*math.pi*given["D_o"]*Quantity(1, "m")).to("W/K").magnitude)


def test_the_textbooks_set_has_a_subset_for_each_book():
    params["formulas.textbooks"] = ["bergman7"]
    books = formulas.textbooks
    bergman = books.bergman7
    assert bergman is formulas.sets()["textbooks.bergman7"]
    assert bergman.parent is books and books.subsets == {"bergman7": bergman, "bergman8": books.bergman8}
    assert len(books) == len(bergman) == 0
    assert formulas.hilpert.source.endswith("Bergman et al. (2011), Eq. (7.52) (textbooks.bergman7)")
    assert formulas.moody_friction_factor.citations[-1].where == "Eq. (8.19), laminar; Eq. (8.20), Colebrook"
    # every book is known, whichever the notebook's
    assert [(c.key, c.where, c.added_by) for c in formulas.hilpert.textbook_citations] == [
        ("Bergman2011", "Eq. (7.52)", "textbooks.bergman7"), ("Bergman2017", "Eq. (7.52)", "textbooks.bergman8")]
    assert (formulas.hilpert, {"schema": 1, "extends": "heat_transfer.hilpert",
                               "references": [{"key": "Bergman2011", "where": "Eq. (7.52)"}]}) in bergman.additions
    assert "| `textbooks.bergman7` |" in books._repr_markdown_()
    assert "- Hilpert (`heat_transfer.hilpert`): Bergman et al. (2011), Eq. (7.52)" in bergman._repr_markdown_()
    assert "| ID |" not in bergman._repr_markdown_()
    with pytest.raises(AttributeError, match="no formula or subset 'bergmann7'; did you mean 'bergman7'"):
        books.bergmann7
    assert formulas.validate() == []


def test_a_course_adds_a_book_to_the_textbooks_set(tmp_path, monkeypatch, setup_undone):
    course = tmp_path / "ME325"
    _write(course, "kilojoule.toml", "")
    book = course / "formulas" / "textbooks" / "text2"  # no set.toml for textbooks/: it joins the built-in one
    _write(book, "set.toml", """\
        schema = 1
        title = "A Textbook, 2nd ed."
        [[references]]
        key = "Text2020"
        authors = ["A. Author"]
        year = 2020
        title = "A Textbook"
        publication = "A Publisher"
    """)
    _write(book, "dittus_boelter.toml", """\
        schema = 1
        extends = "heat_transfer.dittus_boelter"
        references = [{ key = "Text2020", where = "Eq. (8.60)" }]
    """)
    _write(book, "doubling.toml", SIMPLE)
    monkeypatch.chdir(course)
    formulas.reload()
    assert formulas.problems() == []
    assert set(formulas.textbooks.subsets) == {"bergman7", "bergman8", "text2"}
    assert "Author" not in formulas.dittus_boelter.source
    kj.setup("heat transfer", textbook="text2", quiet=True)
    assert formulas.textbooks.place == "built-in" and formulas.textbooks.text2.place == "project"
    assert formulas.dittus_boelter.source.endswith("Author (2020), Eq. (8.60) (textbooks.text2)")
    assert formulas.doubling.qualified_id == "textbooks.text2.doubling"
    assert formulas.get("textbooks.text2.doubling") is formulas.textbooks.text2.doubling


def test_a_subset_reads_its_parents_references_and_applies_to(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    folder = tmp_path / "formulas" / "course"
    _write(folder, "set.toml", """\
        schema = 1
        [applies_to]
        flow = ["internal"]
        [[references]]
        key = "Text2020"
        authors = ["A. Author"]
        year = 2020
        title = "A Textbook"
        publication = "A Publisher"
    """)
    _write(folder / "week1", "dittus.toml", """\
        schema = 1
        extends = "heat_transfer.dittus_boelter"
        references = [{ key = "Text2020", where = "Eq. (8.60)" }]
    """)
    _write(folder / "week1", "doubling.toml", SIMPLE + '\n[applies_to]\nflow = "internal"\n')
    _write(folder / "figures", "plot.txt", "not a set")
    formulas.reload()
    assert set(formulas.sets()) >= {"course", "course.week1"} and "course.figures" not in formulas.sets()
    assert formulas.dittus_boelter.source.endswith("Author (2020), Eq. (8.60) (course.week1)")
    assert formulas.course.week1.applies_to == {"flow": ("internal",)}
    assert formulas.validate() == []


def test_a_set_skipped_for_its_name_takes_its_subsets_with_it(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    _write(tmp_path / "formulas" / "heat_transfer", "set.toml", "schema = 1\n")
    _write(tmp_path / "formulas" / "heat_transfer" / "mine", "doubling.toml", SIMPLE)
    with pytest.warns(FormulaFileWarning, match="a set named 'heat_transfer' is already loaded"):
        formulas.reload()
    assert "heat_transfer.mine" not in formulas.sets()
    assert "mine" not in formulas.heat_transfer.subsets


def test_validate_a_folder(tmp_path):
    folder = tmp_path / "set"
    _write(folder, "set.toml", 'schema = 1\n[applies_to]\nflow = ["internal"]\n')
    _write(folder, "doubling.toml", SIMPLE + """
    [applies_to]
    flow = "externall"

    [[examples]]
    given = { x = 2 }
    expect = { y = 5 }
    """)
    messages = formulas.validate(folder)
    assert any("'externall' isn't one of internal" in m for m in messages)
    assert any("example 1: y is 4, not 5" in m for m in messages)


def test_validate_checks_see_also(tmp_path):
    folder = tmp_path / "set"
    _write(folder, "doubling.toml", 'see_also = ["tripling", "haaland", "fluids.nonesuch", "doubling"]\n' + SIMPLE)
    _write(folder, "tripling.toml", SIMPLE.replace("Doubling", "Tripling").replace("2*x", "3*x"))
    messages = formulas.validate(folder)
    assert not any("'tripling'" in m or "'haaland'" in m for m in messages)  # its set's, and the library's
    assert any("see_also 'fluids.nonesuch': the set 'fluids' has no formula 'nonesuch'" in m for m in messages)
    assert any("see_also 'doubling' is the formula itself" in m for m in messages)


@pytest.mark.parametrize("field, message", [
    ("valid", "valid is now range"),
    ("variants", "variants is now see_also"),
    ("tables", "if it was written for a newer kiloJoule than this one"),
])
def test_an_unknown_field_says_what_it_may_be(tmp_path, field, message):
    folder = tmp_path / "set"
    _write(folder, "doubling.toml", f"{field} = []\n" + SIMPLE)
    messages = formulas.validate(folder)
    assert any(message in m for m in messages), messages
    if field != "tables":
        assert not any("newer kiloJoule" in m for m in messages)
    symbol = SIMPLE.replace('x = { quantity = "input" }', 'x = { quantity = "input", unit = "m" }')
    _write(folder, "doubling.toml", symbol)
    assert any("symbol x has unit; it takes" in m and "upgrade kiloJoule" in m for m in formulas.validate(folder))


def test_see_also_links_to_the_formulas_it_names():
    from kilojoule.formulas import _docs

    text = formulas.gnielinski.markdown()
    moody = formulas.moody_friction_factor
    assert f"**See also:** " in text and f"[Moody friction factor]({moody.docs_url}) `fluids.moody_friction_factor`" in text
    assert "[Moody friction factor](#formula-fluids-moody-friction-factor)" in _docs.formula_section(formulas.haaland)
    assert f"[Moody friction factor]({moody.docs_url})" in _docs.formula_section(formulas.gnielinski)
    assert [f.id for f in formulas.flat_plate_laminar_local.related()] == [
        "flat_plate_laminar_average", "flat_plate_turbulent_local", "flat_plate_mixed_average"]


def test_a_template_has_a_placeholder_for_every_argument():
    assert formulas.dittus_boelter.template() == (
        "# Dittus–Boelter, from Dittus and Boelter (1930); Winterton (1998)\n"
        "Nu_D = kj.formulas.dittus_boelter(\n"
        "    Re_D=...,     # Reynolds number\n"
        "    Pr=...,       # Prandtl number\n"
        '    process=...,  # "heating" or "cooling"\n'
        "    # D=...,      # tube diameter (m); optional: checks L/D >= 10\n"
        "    # L=...,      # tube length (m); optional: checks L/D >= 10\n"
        ")\n")
    moody = formulas.moody_friction_factor.template()
    assert "    epsilon=...,   # roughness height (m); only when Re_D > Re_cr\n" in moody
    assert "    # Re_cr=2300,  # critical Reynolds number; optional, default 2300\n" in moody
    # a symbol a case's condition tests is needed to choose the case, even
    # when only one case's equation uses it
    bank = formulas.zukauskas_tube_bank.template()
    assert "    S_T=...,          # transverse pitch (m)\n" in bank and "only when" not in bank
    # no output: evaluate, finding its first symbol; another target likewise
    gas = formulas.ideal_gas_law.template()
    assert 'p = kj.formulas.ideal_gas_law.evaluate(\n    "p",\n    v=...,' in gas
    assert "giving every symbol checks that the sides agree" in gas
    assert formulas.hilpert.template("Re_D").startswith(
        '# Hilpert, from Hilpert (1933); Knudsen and Katz (1958)\nRe_D = kj.formulas.hilpert.evaluate(\n    "Re_D",\n    Nubar_D=...,')
    assert "kilojoule.formulas.hilpert(" in formulas.hilpert.template(prefix="kilojoule.formulas")
    with pytest.raises(ValueError, match="isn't a symbol"):
        formulas.hilpert.template("C")
    # a string, shown in a notebook as a block of code
    shown = formulas.hilpert.template()._repr_markdown_()
    assert shown.startswith("```python\n# Hilpert") and shown.endswith(")\n```")
    # a default with units is written as a quantity
    assert '    # b=qty(0.2, "m"),  # b (m); optional, default 0.2 m\n' in _line(b={"default": "20 cm"}).template()


def test_the_templates_placeholders_must_be_replaced():
    with pytest.raises(TypeError, match=r"Re_D is \.\.\., the template's placeholder: replace it with its value"):
        formulas.hilpert(Re_D=..., Pr=0.7)
    with pytest.raises(TypeError, match="process is ..., the template's placeholder: replace it with a choice"):
        formulas.dittus_boelter(Re_D=5e4, Pr=0.7, process=...)


def test_a_template_runs_once_its_placeholders_are_filled(notebook):
    template = formulas.moody_friction_factor.template()
    filled = (template.replace("Re_D=...", "Re_D=25000").replace("epsilon=...", "epsilon=Quantity(0, 'm')")
              .replace("D=...", "D=Quantity(5, 'cm')"))
    exec(filled, notebook)
    assert notebook["f"].magnitude == pytest.approx(0.0245207, rel=1e-5)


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


# ----------------------------------------------------- in %%kilojoule


@pytest.fixture
def notebook():
    """A notebook's namespace, as its two import lines leave it"""
    from kilojoule._showcalc import unknowns

    unknowns.reset()
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    yield namespace
    unknowns.reset()


def _cell(source, namespace, **kwargs):
    from kilojoule.display import Calculations

    return Calculations(namespace=namespace, input_string=textwrap.dedent(source), **kwargs).cell_output


def test_a_calculation_shows_the_formula_expanded(notebook):
    output = _cell("""\
        Re_air = 5e4
        Pr_air = 0.7
        Nu_air = kj.formulas.dittus_boelter(Re_D=Re_air, Pr=Pr_air, process="cooling")
        """, notebook)
    block = output.split("Nu_{\\mathrm{air}} &=")[1]
    assert "0.023" in block and "{Re_{\\mathrm{air}}}^{\\frac{ 4 }{ 5 }}" in block
    assert "{Pr_{\\mathrm{air}}}^{0.3}" in block  # the case's coefficient, as a number
    # its name and source introduce it, and a sentence after it says what the names are and which case it is
    lead, after = output.split("\\begin{align}\n  Nu_{\\mathrm{air}}")
    assert lead.rstrip().endswith("\nDittus–Boelter (Dittus and Boelter, 1930; Winterton, 1998):"
                                  '<sup data-kilojoule-note="1">†</sup>')
    assert (r"where $Nu_{\mathrm{air}}$ is the Nusselt number, $Re_{\mathrm{air}}$ is the Reynolds number, "
            r"$Pr_{\mathrm{air}}$ is the Prandtl number, and $n = 0.3$ for process = cooling. "
            "Properties at the mean temperature") in after
    # its uncertainty is a footnote
    assert '<sup>†</sup> Uncertainty of Dittus–Boelter: ±25 % (' in after.split("<hr data-kilojoule-notes")[1]
    # the statement as written ran: the formula's value
    expected = formulas.dittus_boelter(Re_D=5e4, Pr=0.7, process="cooling")
    assert notebook["Nu_air"].to("").magnitude == pytest.approx(expected.magnitude)


POWER = "Pdot=Quantity(10, 'W'), Delta_p=Quantity(5, 'Pa')"


def test_a_variable_is_named_where_it_first_appears(notebook):
    output = _cell("""\
        Re = Quantity(2.0e4, '')
        Pr = Quantity(0.70, '')
        Nu_1 = kj.formulas.hilpert(Re_D=Re, Pr=Pr)
        Nu_2 = kj.formulas.churchill_bernstein(Re_D=Re, Pr=Pr)
        """, notebook)
    first, second = output.split("Churchill–Bernstein (")
    assert ("where $Nu_{1}$ is the average Nusselt number, $Re$ is the Reynolds number, "
            "$Pr$ is the Prandtl number, $C = 0.193$, and $m = ") in first
    # the line above said what Re and Pr are
    assert "where $Nu_{2}$ is the average Nusselt number. Properties at the film temperature" in second


def test_a_hidden_line_names_nothing_for_the_lines_after_it(notebook):
    output = _cell("""\
        Re = Quantity(2.0e4, '')
        Nu_1 = kj.formulas.hilpert(Re_D=Re, Pr=0.7)  #[hide]
        Nu_2 = kj.formulas.churchill_bernstein(Re_D=Re, Pr=0.7)
        """, notebook)
    assert "Hilpert" not in output
    assert "where $Nu_{2}$ is the average Nusselt number and $Re$ is the Reynolds number." in output


def test_only_a_name_is_said_to_be_something(notebook):
    # a number, a longer expression, and a result that is part of a larger one have no name to say anything of
    output = _cell("Nu = 1*kj.formulas.hilpert(Re_D=2*1e4, Pr=0.7)\n", notebook)
    assert "\n\nwhere $C = 0.193$ and $m = 0.618$ for $4000" in output


def test_a_line_that_shows_no_symbols_names_only_its_result(notebook):
    output = _cell("""\
        Re = Quantity(2.0e4, '')
        Nu = kj.formulas.churchill_bernstein(Re_D=Re, Pr=0.7)  #[show=r]
        """, notebook)
    assert "where $Nu$ is the average Nusselt number. Properties at the film temperature" in output


def test_the_result_is_named_through_a_unit_conversion(notebook):
    output = _cell(f"V = kj.formulas.pumping_power.solved_for('Vdot')({POWER}).to('L/s')\n", notebook)
    assert "where $V$ is the volume flow rate" in output


def test_a_name_that_ends_in_its_author_says_the_author_once():
    assert formulas.get("chen_flow_boiling")._shown().lead == "Flow boiling in a tube (Chen, 1966)"
    assert formulas.get("pipe_flow_rate_swamee_jain")._shown().lead == (
        "Flow rate of a pipe at a head loss (Swamee and Jain, 1976)")
    assert formulas.get("ribbed_tube_friction")._shown().lead == "Ribbed tube, friction factor (Webb et al., 1971)"
    # the ending stays where the source is someone else's, names fewer people, or isn't who wrote it
    for name, lead in (("shah_flow_boiling", "Flow boiling in a tube (Shah) (Kim and Mudawar, 2014"),
                       ("critical_heat_flux_body", "Critical heat flux on a finite body (Lienhard and Dhir) (Lienhard, 1987"),
                       ("stefan_tube_evaporation", "Evaporation in a column (Stefan tube) (Bird et al., 2002")):
        assert formulas.get(name)._shown().lead.startswith(lead)
    # its footnote says the whole name
    assert formulas.get("chen_flow_boiling")._shown().name == "Flow boiling in a tube (Chen)"


def test_a_default_with_units_has_them_upright(notebook):
    output = _cell("p = kj.formulas.hydrostatic_pressure(rho=Quantity(998., 'kg/m^3'), h=Quantity(2., 'm'))\n", notebook)
    assert (r", $p_0 = 101325\ \mathrm{Pa}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default)."
            in output)


def test_the_where_sentence_is_one_list(notebook):
    # its only "and" comes before its last item, however many coefficients and defaults it has
    output = _cell("""\
        Nu = kj.formulas.hilpert(Re_D=Re_air, Pr=Pr_air)
        p = kj.formulas.hydrostatic_pressure(rho=rho_w, h=h_w)
        """, {**notebook, "Re_air": 2e4, "Pr_air": 0.7, "rho_w": Quantity(998.0, "kg/m^3"), "h_w": Quantity(2.0, "m")})
    sentences = [line.split(". ")[0] for line in output.splitlines() if line.startswith("where ")]
    assert len(sentences) == 2
    for sentence in sentences:
        assert sentence.count(" and ") == 1 and ", and " in sentence
        assert ", " not in sentence.split(", and ")[1]


def test_no_note_repeats_what_a_symbol_is():
    # the sentence before the note says it
    import re

    for formula in map(formulas.get, formulas.ids()):
        for name, symbol in formula.symbols.items():
            said = re.compile(rf"(?<![\w*/^(=]){re.escape(name)} is the {re.escape(symbol.label)}(?=[.;,]|$)")
            assert not any(said.search(note) for note in formula.notes), (formula.name, name)


def test_a_case_chosen_by_a_value_is_named(notebook):
    output = _cell("Nu = kj.formulas.hilpert(Re_D=2e4, Pr=0.7)\n", notebook)
    assert "0.193" in output and "0.618" in output
    assert r", $C = 0.193$, and $m = 0.618$ for $4000 \le \mathrm{Re}_D < 4 \times 10^{4}$." in output


def test_the_notebooks_names_dont_replace_the_formulas_own(notebook):
    # m is a column of states, and C could be anything
    notebook["C"] = 99
    _cell("Nu = kj.formulas.hilpert(Re_D=2e4, Pr=0.7)\n", notebook)
    assert notebook["Nu"].magnitude == pytest.approx(formulas.hilpert(Re_D=2e4, Pr=0.7).magnitude)
    assert not [name for name in notebook if name.startswith("__kj_formula_")]


def test_outside_its_range_is_a_note_under_the_line(notebook):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FormulaRangeWarning)
        output = _cell("Nu = kj.formulas.dittus_boelter(Re_D=2e3, Pr=0.7, process='heating')\n", notebook)
    assert r"**Outside its range:** Dittus–Boelter holds for $\mathrm{Re}_D \ge 10^{4}$" in output
    assert r"here $\mathrm{Re}_D = 2000$" in output


def test_a_hidden_line_outside_its_range_warns(notebook):
    with pytest.warns(FormulaRangeWarning):
        _cell("Nu = kj.formulas.dittus_boelter(Re_D=2e3, Pr=0.7, process='heating')  #[hide]\n", notebook)


def test_an_unknown_keeps_the_expanded_formula(notebook):
    from kilojoule._showcalc import unknowns

    output = _cell("Nu = kj.formulas.dittus_boelter(Re_D=Re_x, Pr=0.7, process='heating')\n", notebook)
    assert r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu Re_{x}}}}" in output and "0.023" in output
    source = unknowns.registry(notebook).entries["Nu"].source
    # written out, times the 1 that carries the correlation's own uncertainty
    assert source.startswith("0.023 * Re_x ** (4 / 5)") and source.count("formulas") == 1
    assert "dittus_boelter._accuracy_factor(" in source


def test_a_case_an_unknown_decides_isnt_expanded(notebook):
    output = _cell("Nu = kj.formulas.hilpert(Re_D=Re_x, Pr=0.7)\n", notebook)
    assert "hilpert" in output  # shown as the call
    assert "| When |" in output  # with the cases under it


def test_an_implicit_formula_is_shown_as_the_call(notebook):
    output = _cell("f = kj.formulas.moody_friction_factor(Re_D=1e5, epsilon=Quantity(0.01, 'mm'), "
                   "D=Quantity(10, 'cm'))\n", notebook)
    assert r"moody\_friction\_factor" in output and "Moody friction factor (Moody, 1944; Colebrook, 1939):" in output
    assert "where $f$ is the Darcy friction factor, " in output  # the case that applies
    assert r"$\mathrm{Re}_{cr} = 2300$ (its default), and $\frac{ 1 }{ \sqrt{f} }" in output
    assert r" for $\mathrm{Re}_D > \mathrm{Re}_{cr}$." in output
    assert notebook["f"].magnitude == pytest.approx(0.0185, rel=0.01)


def test_a_formula_in_an_equals_statement(notebook):
    output = _cell("""\
        Nu = kj.formulas.hilpert(Re_D=2e4, Pr=0.7)
        Nu == kj.formulas.hilpert(Re_D=2e4, Pr=0.7)
        """, notebook)
    second = output.split(r"\end{align}")[1]
    assert "0.193" in second and r"\checkmark" in second


STEADY_FLOW = """\
    mdot = Quantity(2, "kg/s")
    h_1 = Quantity(3000, "kJ/kg")
    h_2 = Quantity(2500, "kJ/kg")
    V = Quantity(0, "m/s")
    z = Quantity(0, "m")
    Qdot = Quantity(0, "kW")
    Wdot = Quantity(1000, "kW")
    """


def test_a_bare_call_giving_every_symbol_is_an_equation(notebook):
    output = _cell(STEADY_FLOW + "kj.formulas.steady_flow_energy(Qdot=Qdot, Wdot=Wdot, mdot=mdot, h_i=h_1, h_e=h_2, "
                   "Vel_i=V, Vel_e=V, z_i=z, z_e=z)\n", notebook)
    block = output.split(r"\dot{Q} - \dot{W}")[1]
    assert "g" in block and "9.8067" in block  # the constant, as a symbol then its value
    assert r"-1000\ \mathrm{kW} &= -1000" in block and r"\mathrm{kW} \quad \checkmark" in block
    assert "First law, steady flow" in output


def test_a_bare_call_that_doesnt_balance_shows_the_residual(notebook):
    output = _cell(STEADY_FLOW + "kj.formulas.steady_flow_energy(Qdot=Qdot, Wdot=Wdot, mdot=mdot, h_i=h_1, h_e=h_2, "
                   "Vel_i=V, Vel_e=V, z_i=z, z_e=Quantity(10, 'm'))\n", notebook)
    assert r"\neq -999.8\ \mathrm{kW}" in output and "residual" in output


def test_a_bare_call_with_an_unknown_isnt_checked(notebook):
    output = _cell(STEADY_FLOW + "kj.formulas.steady_flow_energy(Qdot=Qdot, Wdot=W_x, mdot=mdot, h_i=h_1, h_e=h_2, "
                   "Vel_i=V, Vel_e=V, z_i=z, z_e=z)\n", notebook)
    assert r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu W_{x}}}}" in output and r"\checkmark" not in output


def test_a_bare_call_leaving_a_symbol_out_of_a_law_raises(notebook):
    with pytest.raises(TypeError, match="no single output"):
        _cell(STEADY_FLOW + "kj.formulas.steady_flow_energy(Qdot=Qdot, Wdot=Wdot, mdot=mdot, h_i=h_1, h_e=h_2)\n",
              notebook)


def test_strict_mode_raises_for_an_undefined_name(notebook):
    with pytest.raises(NameError):
        _cell("Nu = kj.formulas.dittus_boelter(Re_D=Re_q, Pr=0.7, process='heating')\n", notebook, strict=True)


def test_an_equation_line_shows_a_formula(notebook):
    output = _cell("#= formulas.hilpert\n", notebook)
    assert r"\overline{\mathrm{Nu}}_D" in output and "| When |" in output
    assert output.startswith("Hilpert (Hilpert, 1933; Knudsen and Katz, 1958):")
    assert (r"where $\overline{\mathrm{Nu}}_D$ is the average Nusselt number, $\mathrm{Re}_D$ is the Reynolds number, "
            r"and $\mathrm{Pr}$ is the Prandtl number. The table below gives $C$ and $m$.") in output


def test_an_equation_line_shows_a_formula_with_the_cells_names(notebook):
    output = _cell("""\
        Re_air = 5e4
        #= formulas.dittus_boelter(Nu_D=Nu_air, Re_D=Re_air, Pr=Pr_air, process="cooling")  #[show=sn]
        """, notebook)
    assert "Re_{\\mathrm{air}}" in output and r"5\times 10^{4}" in output and "{ 0.3 }" not in output.split("&=")[1]
    assert "Nu_air" not in notebook  # nothing ran
    assert "and $n = 0.3$ for process = cooling." in output


@pytest.mark.parametrize("prefix", ["kj.formulas", "kilojoule.formulas", "formulas.heat_transfer"])
def test_an_equation_line_reaches_the_library_through_the_package(notebook, prefix):
    output = _cell(f"#= {prefix}.hilpert\n", notebook)
    assert "Hilpert (Hilpert, 1933; Knudsen and Katz, 1958):" in output


def test_a_calculation_expands_the_equation_of_the_case_it_decides(notebook):
    output = _cell("""\
        f_lam = kj.formulas.moody_friction_factor(Re_D=1000)
        f_t = kj.formulas.moody_friction_factor(Re_D=1e5, epsilon=Quantity(0.05, 'mm'), D=Quantity(5, 'cm'))
        """, notebook)
    lam, turbulent = output.split("f_{t} &=")
    assert r"\frac{ 64 }{ 1000 }" in lam
    # the case goes with the name, and its equation, written out, isn't said again
    assert (r"Moody friction factor (Moody, 1944; Colebrook, 1939), for $\mathrm{Re}_D \le \mathrm{Re}_{cr}$:"
            in lam.split("f_{\\mathrm{lam}} &=")[0])
    assert r"$f = \frac{ 64 }{ \mathrm{Re}_D }$" not in lam
    # Colebrook is implicit: the call, and its equation underneath
    assert "moody" in turbulent and r"$\frac{ 1 }{ \sqrt{f} } = " in turbulent
    assert r" for $\mathrm{Re}_D > \mathrm{Re}_{cr}$." in turbulent and r"$\mathrm{Re}_{cr} = 2300$ (its default), and" in turbulent


def test_a_calculation_expands_a_formula_reached_through_the_package(notebook):
    exec("import kilojoule as kj", notebook)
    output = _cell("Nu = kj.formulas.hilpert(Re_D=2e4, Pr=0.7)\n", notebook)
    assert "0.193" in output and "Hilpert (Hilpert, 1933" in output


@pytest.mark.parametrize("line", [
    f"kj.formulas.pumping_power.solved_for('Vdot')({POWER})",
    f"kj.formulas.fluids.pumping_power.solved_for('Vdot')({POWER})",
    f"2*kj.formulas.pumping_power.solved_for('Vdot')({POWER})/2",
    f"kj.formulas.pumping_power.solved_for('Vdot')({POWER}).to('m^3/s')",
])
def test_a_calculation_expands_a_formula_solved_for_a_symbol(notebook, line):
    output = _cell(f"V = {line}\n", notebook)
    assert notebook["V"].to("m^3/s").magnitude == pytest.approx(2.0)
    assert r"\frac{ 10\ \mathrm{W} }{ 5\ \mathrm{Pa} }" in output
    assert r"Pumping power, solved for $\dot{V}$" in output and r"solved\_for" not in output


def test_a_formula_solved_for_a_symbol_on_the_line_shows_as_one_with_a_name(notebook):
    """With its case, its sources and its correlation's uncertainty"""
    given = "(Nu_D=100, Pr=0.7, process='heating')"
    on_the_line = _cell(f"Re = kj.formulas.dittus_boelter.solved_for('Re_D'){given}\n", notebook)
    notebook["rearranged"] = kj.formulas.dittus_boelter.solved_for("Re_D")
    named = _cell(f"Re = rearranged{given}\n", notebook)
    assert on_the_line == named and "Winterton" in named and "process = heating" in named and "Uncertainty" in named


def test_a_calculation_picks_one_of_a_formulas_roots(notebook):
    roots = kj.formulas.nozzle_exit_velocity.solved_for("Vel_i")
    given = "(Vel_e=Quantity(300, 'm/s'), h_i=Quantity(500, 'kJ/kg'), h_e=Quantity(480, 'kJ/kg'))"
    assert len(roots) == 2
    for index in (0, 1, -1):
        output = _cell(f"Vel = kj.formulas.nozzle_exit_velocity.solved_for('Vel_i')[{index}]{given}\n", notebook)
        assert r"\sqrt{" in output and "solved for" in output
        assert notebook["Vel"].to("m/s").magnitude == pytest.approx((-1 if index == 0 else 1)*50000**0.5)


def test_a_formula_solved_for_a_symbol_is_compared_and_kept_for_the_solver(notebook):
    notebook["V"] = kj.Quantity(2, "m^3/s")
    output = _cell(f"V == kj.formulas.pumping_power.solved_for('Vdot')({POWER})\n", notebook)
    assert r"\quad \checkmark" in output and r"\frac{ 10\ \mathrm{W} }{ 5\ \mathrm{Pa} }" in output
    output = _cell("Q = kj.formulas.pumping_power.solved_for('Vdot')(Pdot=P_new, Delta_p=Quantity(5, 'Pa'))\n", notebook)
    assert "P_{\\mathrm{new}}" in output and "solved for" in output


def test_a_formula_solved_for_a_symbol_the_code_works_out_shows_as_the_call(notebook):
    output = _cell(f"name = 'Vdot'\nV = kj.formulas.pumping_power.solved_for(name)({POWER})\n", notebook)
    assert r"solved\_for" in output and notebook["V"].to("m^3/s").magnitude == pytest.approx(2.0)


def test_a_formula_without_a_closed_form_says_so_from_a_calculation(notebook):
    with pytest.raises(ValueError, match="no closed form"):
        _cell("Re = kj.formulas.churchill_bernstein.solved_for('Re_D')(Nubar_D=50, Pr=0.7)\n", notebook)


def test_an_equation_line_shows_a_formula_solved_for_a_symbol(notebook):
    output = _cell('#= formulas.carnot_efficiency.solved_for("T_L")  #[box]\n', notebook)
    assert r"\boxed{" in output and "T_{L}" in output and "solved for $T_{L}$" in output


@pytest.mark.parametrize("line, message", [
    ("#= formulas.hilbert", "did you mean 'hilpert'"),
    ("#= formulas.heat_transfer", "is a set of formulas"),
    ("#= formulas.hilpert(2e4)", "given by name"),
])
def test_an_equation_line_naming_no_formula_raises(notebook, line, message):
    with pytest.raises((LookupError, TypeError), match=message):
        _cell(line + "\n", notebook)


def test_an_equation_line_in_a_loop_shows_a_formula(notebook):
    output = _cell("""\
        for i in [1, 2]:
            #= formulas.reynolds_number
            x = i
        """, notebook)
    assert r"\mathrm{Re}" in output


def test_a_range_warning_in_a_loop_stays_a_warning(notebook):
    with pytest.warns(FormulaRangeWarning):
        _cell("""\
            for Re_i in [2e3, 3e3]:
                Nu_i = kj.formulas.dittus_boelter(Re_D=Re_i, Pr=0.7, process="heating")
            """, notebook)


def test_equation_of_a_formula_with_cases_lists_them():
    eq = Equation(formulas.hilpert, hide=True)
    assert "| When |" in eq.note and "0.193" in eq.note


# ------------------------------------------------- finding formulas


def test_search_matches_every_word_in_any_order():
    found = formulas.search("cylinder nusselt")
    assert {"heat_transfer.hilpert", "heat_transfer.churchill_bernstein"} <= set(found.ids)
    assert "heat_transfer.dittus_boelter" not in found.ids
    assert formulas.search("NUSSELT CYLINDER").ids == found.ids


def test_search_ignores_accents_and_the_kind_of_dash():
    assert formulas.search("Dittus-Boelter").ids == ["heat_transfer.dittus_boelter"]
    assert formulas.search("dittus–boelter").ids == ["heat_transfer.dittus_boelter"]


def test_search_puts_matches_in_the_name_first():
    found = formulas.search("Colebrook")  # Haaland's description names it
    assert found.ids[0] == "fluids.moody_friction_factor" and "fluids.haaland" in found.ids


def test_search_with_nothing_lists_every_formula():
    assert len(formulas.search()) == len(formulas.ids())


def test_a_formula_list_is_a_list_reached_by_id_too():
    found = formulas.search("Nusselt")
    assert found.hilpert is formulas.hilpert and found["heat_transfer.hilpert"] is formulas.hilpert
    assert "hilpert" in found and formulas.hilpert in found
    assert isinstance(found[:2], type(found)) and len(found[:2]) == 2
    assert list(found) == [found[i] for i in range(len(found))]
    with pytest.raises(AttributeError, match="did you mean 'hilpert'"):
        found.hilbert


def test_where_keeps_an_applies_to_value():
    found = formulas.search("Nusselt").where(flow="external")
    assert set(found.ids) == {f.qualified_id for f in formulas.search("Nusselt")
                              if "external" in f.applies_to.get("flow", ())}
    assert "heat_transfer.hilpert" in found.ids and "heat_transfer.dittus_boelter" not in found.ids
    either = formulas.search("Nusselt").where(regime=["laminar", "transition"])
    assert "heat_transfer.gnielinski" in either.ids and "heat_transfer.laminar_isoflux_tube" in either.ids
    assert "heat_transfer.dittus_boelter" not in either.ids


def test_where_refuses_a_value_or_a_name_it_doesnt_know():
    with pytest.raises(ValueError, match="did you mean 'external'"):
        formulas.search("Nusselt").where(flow="externall")
    with pytest.raises(ValueError, match="Did you mean 'flow'"):
        formulas.search("Nusselt").where(flo="external")


def test_where_a_value_keeps_the_formulas_whose_range_admits_it():
    found = formulas.search("Nusselt").where(Re_D=2e3)
    assert "heat_transfer.laminar_isothermal_tube" in found.ids
    left_out = {f.id: why for f, why in found.left_out}
    assert "outside its range" in left_out["dittus_boelter"]
    assert "gnielinski" in left_out


def test_where_a_value_shows_the_case_that_applies():
    found = formulas.search("cylinder").where(Re_D=2e4)
    text = found.markdown()
    assert r"$4000 \le \mathrm{Re}_D < 4 \times 10^{4}$: $C = 0.193$" in text
    assert "not checked" in text  # Churchill–Bernstein's Re_D*Pr needs Pr too


def test_where_a_value_without_a_stated_range_stays_marked():
    found = formulas.search("convection").where(T_s=Quantity(80, "degC"))
    assert "heat_transfer.newton_cooling" in found.ids
    assert "not stated" in found.markdown()


def test_where_a_value_reaches_the_range_of_what_it_gives():
    found = formulas.search("film boiling small cylinder").where(**SMALL_CYLINDER, D=Quantity(10, "m"))
    left_out = {f.id: why for f, why in found.left_out}
    assert "outside its range" in left_out["film_boiling_small_cylinder"]
    found = formulas.search("film boiling small cylinder").where(D=Quantity(10, "m"))
    assert "not checked: $R' < 1.86$" in found.markdown()   # the radius needs the densities too


def test_where_a_value_in_other_units_leaves_the_formula_out():
    found = formulas.search("convection").where(T_s=Quantity(2, "m"))
    assert not found and "doesn't convert" in found.left_out[0][1]


def test_where_drops_formulas_that_dont_use_the_symbol():
    found = formulas.search().where(Re_D=2e4)
    assert all("Re_D" in f.symbols for f in found)


def test_a_formula_list_shows_what_narrows_it():
    found = formulas.search("Nusselt")
    text = found.markdown()
    flows = [f.applies_to.get("flow", ()) for f in found]
    internal, external = (sum(v in flow for flow in flows) for v in ("internal", "external"))
    assert f'**{len(found)} formulas for "Nusselt"**' in text
    assert f"- flow: internal ({internal}), external ({external})" in text
    ranges = text.split("ranges: ")[1].split(", e.g.")[0].split(", ")
    assert {"`Pr`", "`Re_D`"} <= set(ranges)
    assert f"flow: internal ({internal}), external ({external})" in repr(found)
    # a value every formula shares is nothing to narrow by
    assert "flow:" not in formulas.search("Nusselt").where(flow="internal").markdown()


def test_a_set_searches_and_narrows():
    cylinders = formulas.heat_transfer.where(geometry="circular cylinder")
    assert {"heat_transfer.churchill_bernstein", "heat_transfer.hilpert"} <= set(cylinders.ids)
    assert all("circular cylinder" in f.applies_to["geometry"] for f in cylinders)
    assert formulas.fluids.search("Haaland").ids == ["fluids.haaland"]


def test_a_search_in_a_showcalc_cell_shows_the_table(notebook):
    output = _cell('kj.formulas.search("Nusselt").where(flow="external")\n', notebook)
    # the table a cell of its own shows, with the formulas' figures
    assert "| Formula | Figure | Gives |" in output and "Hilpert" in output


# --------------------------------------------------- generated docs


def test_a_set_page_has_its_applies_to_values_and_every_formula():
    from kilojoule.formulas._docs import set_page

    from kilojoule.formulas._docs import topic_page

    page = set_page(formulas.heat_transfer)
    assert page.startswith("---\ntitle: Heat transfer\n")
    flows = [f.applies_to.get("flow", ()) for f in formulas.heat_transfer]
    counts = ", ".join(f"{v} ({n})" for v in formulas.heat_transfer.applies_to["flow"]
                       if (n := sum(v in flow for flow in flows)))
    assert f"| `flow` | {counts} |" in page
    # the set has a page for each topic: its own page lists them, and each formula's section is on its topic's
    external = next(p for p in formulas.heat_transfer.pages if p.name == "external-convection")
    assert formulas.heat_transfer.page_of(formulas.hilpert) == external
    assert "- [External forced convection](heat_transfer-external-convection.md)  \n" in page
    assert ":hidden:\n\nheat_transfer-steady-conduction\nheat_transfer-fins\n" in page
    assert "\n## Topics\n" in page and "\n## Formulas\n" in page and "\n### " not in page.split("## Formulas")[1]
    topic = topic_page(formulas.heat_transfer, external)
    assert topic.startswith("---\ntitle: Heat transfer, External forced convection\nset: heat_transfer\n"
                            "page: external-convection\n")
    assert "# External forced convection\n" in topic and "[Heat transfer formulas](heat_transfer.md)" in topic
    on_it = [f for f in formulas.heat_transfer if formulas.heat_transfer.page_of(f) == external]
    assert f"{len(on_it)} of the {len(formulas.heat_transfer)} formulas of" in topic
    assert "[Formulas and theory](index.md) › [Heat transfer](heat_transfer.md) › External forced convection" in topic
    for formula in formulas.heat_transfer:
        assert (f"### {formula.name}\n" in topic) == (formula in on_it)
    hilpert = topic.split("### Hilpert\n")[1].split("\n### ")[0]
    assert "[Heat transfer](heat_transfer.md) › [External forced convection](heat_transfer-external-convection.md)" in hilpert
    assert "$$\n\\begin{aligned}" in hilpert and "| When |" in hilpert
    assert "Nubar_D = kj.formulas.hilpert(\n    Re_D=...,  # Reynolds number\n" in hilpert
    assert "`kj.formulas.hilpert.template()` gives this too" in hilpert
    assert "Hilpert (1933)" in hilpert and "elif" in hilpert  # its sources, and its code


def test_docs_are_written_only_when_they_change(tmp_path):
    from kilojoule.formulas._docs import write

    sets = list(formulas.sets().values())
    written = write(tmp_path, sets)
    assert {p.name for p in written if p.suffix == ".md" and p.parent == tmp_path} == {
        "index.md", *(f"{s.name}.md" for s in sets), *(f"{s.name}-{p.name}.md" for s in sets for p in s.pages)}
    concepts = {p.stem for p in (Path(formulas.__file__).parent / "concepts").glob("*.md")}
    assert {p.stem for p in written if p.parent == tmp_path / "concepts"} == concepts  # a page for each, and their list
    assert write(tmp_path, sets) == []
    (tmp_path / "notes.md").write_text("mine", encoding="utf-8")
    write(tmp_path, sets[:1])  # a set gone: its page goes, a page of yours stays
    assert not (tmp_path / f"{sets[1].name}.md").exists() and (tmp_path / "notes.md").exists()


def test_command_line_docs(tmp_path):
    folder = tmp_path / "set"
    _write(folder, "doubling.toml", SIMPLE)
    out = tmp_path / "out"
    result = subprocess.run([sys.executable, "-m", "kilojoule.formulas", "docs", str(out), str(folder)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (out / "set.md").is_file() and "set.md" in (out / "index.md").read_text(encoding="utf-8")


def test_docs_pages_for_a_set_with_subsets_and_a_book(tmp_path):
    from kilojoule.formulas._docs import write
    from kilojoule.formulas._sphinx import builtin_sets

    write(tmp_path, builtin_sets())
    index = (tmp_path / "index.md").read_text(encoding="utf-8")
    assert "- [Textbooks](textbooks.md)  \n" in index and "*2 subsets*" in index and "textbooks.bergman7" not in index
    books = (tmp_path / "textbooks.md").read_text(encoding="utf-8")
    numbered = len(list((Path(formulas.__file__).parent / "textbooks" / "bergman7").glob("*.toml"))) - 1
    assert "[Bergman, Lavine, Incropera and DeWitt, Fundamentals of Heat and Mass Transfer, 7th ed.]" \
           f"(textbooks.bergman7.md) `textbooks.bergman7` | 0 | {numbered} |" in books
    assert ":hidden:\n\ntextbooks.bergman7\ntextbooks.bergman8\n```" in books
    bergman = (tmp_path / "textbooks.bergman7.md").read_text(encoding="utf-8")
    assert "A subset of [Textbooks](textbooks.md) `textbooks`." in bergman
    assert ("| [Hilpert](heat_transfer-external-convection.md#formula-heat-transfer-hilpert) `heat_transfer.hilpert` "
            "| Bergman et al. (2011), Eq. (7.52) |") in bergman  # on its topic's page
    assert "## " not in bergman  # no formulas of its own
    assert 'A notebook cites it with `kj.setup(..., textbook="bergman7")`' in bergman
    heat = (tmp_path / "heat_transfer-external-convection.md").read_text(encoding="utf-8")
    assert ("**In textbooks:** Bergman et al. (2011), Eq. (7.52) (`bergman7`); "
            "Bergman et al. (2017), Eq. (7.52) (`bergman8`). "
            'A notebook cites one with `kj.setup(..., textbook="NAME")`.') in heat
    assert "[added by textbooks" not in heat


def test_the_sphinx_extension_writes_the_built_in_sets(tmp_path):
    from types import SimpleNamespace

    from kilojoule.formulas import _sphinx

    config = SimpleNamespace(kilojoule_formulas_dir="formulas", kilojoule_formulas_title="Formulas and theory",
                             kilojoule_formulas_walkthroughs="", kilojoule_formulas_toctree=False)
    app = SimpleNamespace(srcdir=str(tmp_path), config=config)
    _sphinx._generate(app)
    assert {p.name for p in (tmp_path / "formulas").iterdir()} == {
        "index.md", "dynamics.md", "fluids.md", "heat_transfer.md", "mass_transfer.md", "solids.md", "textbooks.md",
        "textbooks.bergman7.md", "textbooks.bergman8.md", "thermo.md", "_figures", "_slides", "concepts",
        *(f"{s.name}-{p.name}.md" for s in (formulas.heat_transfer, formulas.fluids, formulas.solids, formulas.thermo,
                                           formulas.mass_transfer, formulas.dynamics) for p in s.pages)}
    index = (tmp_path / "formulas" / "index.md").read_text(encoding="utf-8")
    assert index.startswith("---\ntitle: Formulas and theory\n") and "{toctree}" not in index  # the docs' contents list them
    assert (tmp_path / "formulas" / "concepts" / "reynolds-number.md").is_file()


# ------------------------------------------------------------ a set's pages

PAGED = """\
    schema = 1
    docs = "https://example.org/shapes.html"

    [applies_to]
    shape = ["round", "square", "flat"]
    size = ["small", "large"]

    [[pages]]
    name = "round-things"
    title = "Round things"
    description = "Circles and spheres."

    [[pages]]
    name = "small-things"
    title = "Small things"
    ids = ["listed"]

    [[page_rules]]
    page = "round-things"
    where = { shape = "round" }

    [[page_rules]]
    page = "small-things"
    where = { size = true, shape = ["square", "flat"] }
"""


def _paged(tmp_path, monkeypatch, set_toml=PAGED):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    folder = tmp_path / "formulas" / "shapes"
    _write(folder, "set.toml", set_toml)
    for name, applies in (("ball", 'shape = "round"\nsize = "small"'), ("tile", 'shape = "square"\nsize = "large"'),
                          ("listed", 'shape = "round"'), ("plank", 'shape = "flat"'), ("plain", "")):
        _write(folder, f"{name}.toml", SIMPLE.replace('name = "Doubling"', f'name = "{name.title()}"')
               + (f"\n    [applies_to]\n    " + applies.replace("\n", "\n    ") + "\n" if applies else ""))
    formulas.reload()
    return formulas.sets().get("shapes")  # None for a set.toml that's refused


def test_a_formula_goes_on_the_page_that_lists_it_or_the_first_rule_it_fits(tmp_path, monkeypatch):
    shapes = _paged(tmp_path, monkeypatch)
    assert formulas.problems() == [] and formulas.validate(tmp_path / "formulas") == []
    assert [p.name for p in shapes.pages] == ["round-things", "small-things"]
    on = {f.id: getattr(shapes.page_of(f), "name", None) for f in shapes}
    assert on == {
        "ball": "round-things",    # the first rule it fits, though the second would take it too
        "tile": "small-things",    # any size, and one of the shapes
        "listed": "small-things",  # the page lists it, whatever it applies to
        "plank": None,             # one of the shapes, but no size: the rule wants both
        "plain": None,             # applies to nothing: it stays on the set's own page
    }
    assert formulas.ball.docs_url == "https://example.org/shapes-round-things.html#formula-shapes-ball"
    assert formulas.plain.docs_url == "https://example.org/shapes.html#formula-shapes-plain"
    assert shapes.page_url(shapes.pages[1]) == "https://example.org/shapes-small-things.html"
    assert f"[**Ball**]({formulas.ball.docs_url})" in formulas.search("ball").markdown()


def test_a_sets_pages_are_written_with_links_between_them(tmp_path, monkeypatch):
    from kilojoule.formulas._docs import write

    shapes = _paged(tmp_path, monkeypatch)
    out = tmp_path / "docs"
    write(out, [shapes])
    assert {p.name for p in out.glob("*.md")} == {"index.md", "shapes.md", "shapes-round-things.md",
                                                 "shapes-small-things.md"}
    home = (out / "index.md").read_text(encoding="utf-8")
    assert "- [shapes](shapes.md)  \n" in home and "*5 formulas on 2 pages*" in home
    own = (out / "shapes.md").read_text(encoding="utf-8")
    assert "- [Round things](shapes-round-things.md)  \n  Circles and spheres.  \n  *1 formula*" in own
    assert "2 formulas on no topic's page are on this one, below." in own
    assert ":hidden:\n\nshapes-round-things\nshapes-small-things\n```" in own
    # every formula is in the set's table, linked to its section, here or on its page
    assert "| [Ball](shapes-round-things.md#formula-shapes-ball) | `ball` |" in own
    assert "| [Plain](#formula-shapes-plain) | `plain` |" in own
    assert "### Plain\n" in own and "### Plank\n" in own and "### Ball\n" not in own
    small = (out / "shapes-small-things.md").read_text(encoding="utf-8")
    assert "# Small things\n" in small and "2 of the 5 formulas of [shapes](shapes.md)" in small
    assert "### Tile\n" in small and "### Listed\n" in small and "### Ball\n" not in small
    assert "[← Round things](shapes-round-things.md) · [shapes](shapes.md)" in small  # the topic before, and the set
    # a page whose formulas are gone goes with them
    (tmp_path / "formulas" / "shapes" / "ball.toml").unlink()
    formulas.reload()
    write(out, [formulas.shapes])
    assert not (out / "shapes-round-things.md").exists()
    assert "shapes-round-things" not in (out / "shapes.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("change, message", [
    (('name = "round-things"', 'name = "Round things"'), "a page's name is lower-case letters, digits and hyphens"),
    (('name = "small-things"', 'name = "round-things"'), "two pages are named 'round-things'"),
    (('title = "Round things"\n', ""), "the page 'round-things' needs a title"),
    (('page = "round-things"', 'page = "rounds"'), "a page rule names the page 'rounds'"),
    (('where = { shape = "round" }', 'where = { shap = "round" }'), "'shap', which isn't one of the set's applies_to keys. "
                                                                    "Did you mean 'shape'?"),
    (('where = { shape = "round" }', 'where = { shape = "rond" }'), "shape = 'rond', which the set's applies_to doesn't "
                                                                    "list. Did you mean 'round'?"),
    (('where = { shape = "round" }', 'where = { shape = 3 }'), "a page rule's shape is a value, a list of values, or true"),
    (('ids = ["listed"]', 'ids = "listed"'), "ids is a list of formula IDs"),
])
def test_a_set_toml_whose_pages_cant_be_followed_is_refused(tmp_path, monkeypatch, change, message):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    assert change[0] in textwrap.dedent(PAGED)
    with pytest.warns(FormulaFileWarning):
        assert _paged(tmp_path, monkeypatch, PAGED.replace(*change)) is None
    assert any(message in text for _, text in formulas.problems()), formulas.problems()


def test_validate_lists_a_pages_ids_that_arent_formulas(tmp_path, monkeypatch):
    _paged(tmp_path, monkeypatch, PAGED.replace('ids = ["listed"]', 'ids = ["listed", "gone"]')
           .replace('description = "Circles and spheres."', 'ids = ["listed"]'))
    found = formulas.validate(tmp_path / "formulas")
    assert any("the page 'small-things' lists 'gone', which isn't one of the set's formulas" in m for m in found)
    assert any("'listed' is listed on two pages, 'round-things' and 'small-things'" in m for m in found)


def test_every_heat_transfer_formula_is_on_a_topic_page():
    """A new formula that fits no rule would sit alone on the set's own page: give it a rule, or list it
    in a page's ids, in kilojoule/formulas/heat_transfer/set.toml"""
    ht = formulas.heat_transfer
    assert [f.id for f in ht if ht.page_of(f) is None] == []
    assert all(any(ht.page_of(f) == page for f in ht) for page in ht.pages)  # and no page is empty
    assert formulas.hilpert.docs_url.endswith("/formulas/heat_transfer-external-convection.html#formula-heat-transfer-hilpert")
    assert formulas.fin_efficiency.docs_url.endswith("/formulas/heat_transfer-fins.html#formula-heat-transfer-fin-efficiency")
    # where a few that could go either way are
    on = {i: ht.page_of(ht.formulas[i]).name for i in ("variable_h_lumped_temperature", "lumped_radiation_time",
                                                       "meyer_tube", "film_boiling_radiation", "packed_bed",
                                                       "overall_surface_efficiency", "film_temperature")}
    assert on == {"variable_h_lumped_temperature": "transient-conduction", "lumped_radiation_time": "transient-conduction",
                  "meyer_tube": "internal-convection", "film_boiling_radiation": "boiling-condensation",
                  "packed_bed": "external-convection", "overall_surface_efficiency": "fins",
                  "film_temperature": "convection-basics"}


def test_every_solids_formula_is_on_a_topic_page():
    """As for heat transfer: a new formula needs a topic a rule names, or a place in a page's ids, in
    kilojoule/formulas/solids/set.toml"""
    solids = formulas.solids
    assert [f.id for f in solids if solids.page_of(f) is None] == []
    assert all(any(solids.page_of(f) == page for f in solids) for page in solids.pages)
    assert [page.name for page in solids.pages] == ["basics", "axial", "torsion", "bending", "deflection", "sections",
                                                    "transformation", "failure", "vessels", "columns", "energy", "fatigue",
                                                    "fracture", "contact-springs-plates"]
    on = {i: solids.page_of(solids.formulas[i]).name for i in (
        "hookes_law", "flexure_formula", "beam_maximum_moment", "strain_energy_density", "fatigue_notch_factor",
        "paris_law", "octahedral_shear_stress", "polar_second_moment", "euler_buckling_load", "helical_spring_rate")}
    assert on == {"hookes_law": "basics", "flexure_formula": "bending", "beam_maximum_moment": "deflection",
                  "strain_energy_density": "basics", "fatigue_notch_factor": "fatigue", "paris_law": "fracture",
                  "octahedral_shear_stress": "transformation", "polar_second_moment": "sections",
                  "euler_buckling_load": "columns", "helical_spring_rate": "contact-springs-plates"}
    assert formulas.flexure_formula.docs_url.endswith("/formulas/solids-bending.html#formula-solids-flexure-formula")


def test_every_fluids_formula_is_on_a_topic_page():
    """As for heat transfer: a new formula needs a rule it fits, or a place in a page's ids, in
    kilojoule/formulas/fluids/set.toml"""
    fluids = formulas.fluids
    assert [f.id for f in fluids if fluids.page_of(f) is None] == []
    assert all(any(fluids.page_of(f) == page for f in fluids) for page in fluids.pages)
    from kilojoule.formulas import _docs

    # a title with a colon is quoted in the page's front matter, which is YAML
    page = next(page for page in fluids.pages if page.name == "external-flow")
    text = _docs.topic_page(fluids, page, {}, {}, _docs._files([fluids]))
    assert text.splitlines()[1] == 'title: "Fluid mechanics, External flow: drag, lift and boundary layers"'
    assert _docs._yaml("Heat transfer, Fins") == "Heat transfer, Fins" and _docs._yaml("- a") == '"- a"'
    assert [page.name for page in fluids.pages] == ["basics", "statics", "kinematics", "potential-flow", "pipe-flow",
                                                    "pumps-meters", "external-flow", "open-channel", "compressible",
                                                    "two-phase-porous"]
    on = {i: fluids.page_of(fluids.formulas[i]).name for i in (
        "reynolds_number", "mach_number", "weir_flow_rate", "pump_power", "pumping_power", "ergun",
        "tube_bank_pressure_drop", "martin_chevron_friction", "capillary_rise")}
    assert on == {"reynolds_number": "basics", "mach_number": "compressible", "weir_flow_rate": "open-channel",
                  "pump_power": "pumps-meters", "pumping_power": "pipe-flow", "ergun": "two-phase-porous",
                  "tube_bank_pressure_drop": "external-flow", "martin_chevron_friction": "pipe-flow",
                  "capillary_rise": "statics"}


def test_every_link_between_the_built_in_sets_pages_finds_its_section(tmp_path):
    import re

    from kilojoule.formulas._docs import write
    from kilojoule.formulas._sphinx import builtin_sets

    import posixpath

    from kilojoule.formulas._docs import _slug

    write(tmp_path, builtin_sets())
    texts = {p.relative_to(tmp_path).as_posix(): p.read_text(encoding="utf-8") for p in tmp_path.rglob("*.md")}
    anchors = {name: set(re.findall(r'<a id="([^"]+)"></a>', text)) for name, text in texts.items()}
    sections = [a for found in anchors.values() for a in found if not re.search(r"-figure-\d+$", a)]
    assert len(sections) == len(set(sections)) == len(formulas.ids())  # each formula's section, once
    headings = {name: {_slug(h) for h in re.findall(r"^#+ (.+)$", text, re.M)} for name, text in texts.items()}
    broken = []
    for name, text in texts.items():
        for target in re.findall(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text):
            file, _, fragment = target.partition("#")
            there = posixpath.normpath(posixpath.join(posixpath.dirname(name), file)) if file else name
            if target.startswith("http") or there.startswith(("_figures/", "..")):
                continue  # the web, a picture, or a page of the docs outside these
            if there not in texts or (fragment and fragment not in anchors[there] | headings[there]):
                broken.append(f"{name}: {target}")
    assert broken == []


def test_the_docs_build_is_told_of_a_generated_pages_anchors():
    from types import SimpleNamespace

    pytest.importorskip("docutils")  # with Sphinx, the docs extra

    from docutils import nodes
    from docutils.utils import new_document

    from kilojoule.formulas._sphinx import anchors_transform

    Anchors = anchors_transform()

    def read(docname):
        document = new_document("page.md")
        # as MyST reads `<a id="..."></a>` on a line of its own: two pieces of HTML in a paragraph
        document += nodes.paragraph("", "", nodes.raw("", '<a id="formula-fluids-moody-friction-factor">', format="html"),
                                    nodes.raw("", "</a>", format="html"))
        document += nodes.raw("", "<b>not one</b>", format="html")
        document.myst_slugs = {"moody": (3, "moody", "Moody friction factor")}
        env = SimpleNamespace(docname=docname, config=SimpleNamespace(kilojoule_formulas_dir="formulas"),
                              metadata={docname: {}})
        document.settings.env = env
        Anchors(document).apply()
        return document.myst_slugs, env.metadata[docname]

    slugs, metadata = read("formulas/fluids")
    assert slugs["formula-fluids-moody-friction-factor"][1] == "formula-fluids-moody-friction-factor"
    assert set(slugs) == {"moody", "formula-fluids-moody-friction-factor"} and metadata["myst_slugs"] is slugs
    slugs, metadata = read("solver")  # a page of the docs' own is left alone
    assert set(slugs) == {"moody"} and metadata == {}


# ------------------------------------------------------------------ figures

PNG = bytes.fromhex(  # 1 x 1 pixel
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360f8cf00000301010018dd8db00000000049454e44ae426082")


@pytest.fixture
def shown(monkeypatch):
    """What IPython's display() is given, in order"""
    import IPython.display

    calls = []
    monkeypatch.setattr(IPython.display, "display", lambda obj, raw=False: calls.append(obj))
    return calls


def test_a_formula_has_figures():
    h = formulas.hilpert
    [figure] = h.figures
    assert figure.file == "figures/cylinder_crossflow.svg" and figure.path.is_file()
    assert figure.caption.startswith("A circular cylinder of diameter D")
    assert figure.mimetype == "image/svg+xml"
    assert "<svg" in figure._repr_mimebundle_()["image/svg+xml"][:400]
    assert "**Figure** (`.figures` shows it):" in h.markdown()
    assert "`figures/cylinder_crossflow.svg`" in h.markdown()
    assert formulas.flat_plate_laminar_local.solved_for("Re_x").figures == formulas.flat_plate_laminar_local.figures
    assert formulas.prandtl_number.figures == ()


def test_figures_are_shown_with_their_captions(shown):
    h = formulas.hilpert
    h.figures._ipython_display_()
    bundle, caption = shown
    assert "image/svg+xml" in bundle and caption.data.startswith("*Figure 1.* A circular cylinder")
    shown.clear()
    h._ipython_display_()  # the formula: its figures under its general form
    head, bundle, caption, tail = shown
    assert "\\overline{\\mathrm{Nu}}_D" in head.data and "**Range:**" not in head.data
    assert "image/svg+xml" in bundle and "**Range:**" in tail.data


def test_a_calculation_never_shows_figures(notebook):
    output = _cell("Nu = formulas.hilpert(Re_D=2e4, Pr=0.7)\n", notebook)
    assert "svg" not in output and "Figure" not in output


def test_search_results_show_their_formulas_figures(shown):
    found = formulas.search("nusselt cylinder").where(convection="forced", geometry="circular cylinder")
    figures = found.figures
    assert len(figures) == 1  # four formulas share it
    assert figures.labels == (
        "**Circular cylinder, forward stagnation point; Churchill–Bernstein; Hilpert; Zukauskas**",)
    assert "`.figures` shows the figure of these formulas." in found.markdown()
    assert "figures" not in formulas.search("stoichiometric").markdown()  # none of them has one
    figures._ipython_display_()
    assert shown[0].data == "**Circular cylinder, forward stagnation point; Churchill–Bernstein; Hilpert; Zukauskas**"
    # a formula can have more than one; the formulas sharing one head it once
    free = formulas.search("free convection").figures
    assert free.labels[:2] == ("**Horizontal plate, free convection**",) * 2
    assert ("**Vertical plate, free convection, power law; Churchill–Chu, vertical plate; "
            "Churchill–Chu, vertical plate, laminar; Vertical plate, uniform heat flux, surface temperature; "
            "Ostrach, laminar vertical plate (similarity solution)**") in free.labels


def test_a_figure_of_ones_own(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    folder = tmp_path / "formulas" / "mine"
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "sketch.png").write_bytes(PNG)
    _write(folder, "doubling.toml", SIMPLE + """
    [[figures]]
    file = "figures/sketch.png"
    caption = "What x and y measure"
    alt = "A sketch"

    [[figures]]
    file = "figures/sketch.png"
    """)
    formulas.reload()
    first, second = formulas.doubling.figures
    assert first.mimetype == "image/png" and first.text == "A sketch" and second.text == "figures/sketch.png"
    assert first._repr_mimebundle_()["image/png"] == "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAMBAQAY3Y2wAAAAAElFTkSuQmCC"
    assert "*Figure 2.*" in formulas.doubling.markdown()


@pytest.mark.parametrize("entry, message", [
    ({"file": "figures/none.svg"}, "there's no file figures/none.svg"),
    ({"file": "../outside.svg"}, "outside the set's folder"),
    ({"file": "figures/sketch.gif"}, "isn't one of the formats"),
    ({"file": "figures/sketch.png", "size": 3}, "has size; a figure takes file, caption, alt, credit"),
    ({"caption": "no file"}, "needs file"),
])
def test_invalid_figures_are_refused(tmp_path, entry, message):
    folder = tmp_path / "set"
    (folder / "figures").mkdir(parents=True)
    for name in ("sketch.png", "sketch.gif"):
        (folder / "figures" / name).write_bytes(PNG)
    (tmp_path / "outside.svg").write_text("<svg/>")
    with pytest.raises(FormulaError, match=message.replace("(", r"\(")):
        Formula("doubling", name="Doubling", kind="definition", equation="y = 2*x", symbols={"y": {}, "x": {}},
                figures=[entry], source=folder / "doubling.toml")


def test_extends_adds_figures(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    folder = tmp_path / "formulas" / "course"
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "bank.png").write_bytes(PNG)
    _write(folder, "hilpert_course.toml", """\
        schema = 1
        extends = "heat_transfer.hilpert"
        figures = [{ file = "figures/bank.png", caption = "The tube bank of homework 7" }]
    """)
    formulas.reload()
    own, added = formulas.hilpert.figures
    assert added.added_by == "course" and added.caption == "The tube bank of homework 7"
    assert "[added by course]" in added.caption_markdown()


def test_docs_pages_have_the_figures(tmp_path):
    from kilojoule.formulas._docs import write
    from kilojoule.formulas._sphinx import builtin_sets

    stale = tmp_path / "_figures" / "gone" / "old.svg"
    stale.parent.mkdir(parents=True)
    stale.write_text("<svg/>")
    write(tmp_path, builtin_sets())
    copied = tmp_path / "_figures" / "heat_transfer" / "figures" / "cylinder_crossflow.svg"
    assert copied.read_bytes() == formulas.hilpert.figures[0].path.read_bytes()
    page = (tmp_path / "heat_transfer-external-convection.md").read_text(encoding="utf-8")  # hilpert's topic
    assert "](_figures/heat_transfer/figures/cylinder_crossflow.svg)" in page
    assert page.split("\n## Formulas\n")[1].count("cylinder_crossflow.svg") == 4  # once in each formula's section
    assert not stale.exists() and not stale.parent.exists()
    assert write(tmp_path, builtin_sets()) == []  # nothing changed


def test_the_symbol_table_refers_to_the_figures_that_show_each_symbol():
    h = formulas.horizontal_plate_free_convection
    assert h.figures.numbers("Ra_L") == [2] and h.figures.numbers("orientation") == [1]
    text = h.markdown()
    assert "| $\\mathrm{Ra}_L$ | Rayleigh number based on $L = A_{s}/P$ (Figure 2) | — |" in text
    assert "`'hot facing down'` (Figure 1)" in text
    page = formula_section(h)
    anchor = "formula-heat-transfer-horizontal-plate-free-convection-figure-2"
    assert f'<a id="{anchor}"></a>' in page
    assert f"Rayleigh number based on $L = A_{{s}}/P$ ([Figure 2](#{anchor}))" in page
    assert "| $f$ | Darcy friction factor | — |" in formulas.moody_friction_factor.markdown()  # not drawn
    # a figure of a search result is headed by its formulas, not numbered
    assert formulas.search("horizontal plate").figures.labels


def test_a_figure_shows_only_symbols_the_formula_has(tmp_path, monkeypatch):
    folder = tmp_path / "set"
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "sketch.png").write_bytes(PNG)
    with pytest.raises(FormulaError, match="figure 1 shows z, which isn't one of its symbols"):
        Formula("doubling", name="Doubling", kind="definition", equation="y = 2*x", symbols={"y": {}, "x": {}},
                figures=[{"file": "figures/sketch.png", "symbols": ["x", "z"]}], source=folder / "doubling.toml")
    f = Formula("doubling", name="Doubling", kind="definition", equation="y = 2*x", symbols={"y": {}, "x": {}},
                figures=[{"file": "figures/sketch.png", "symbols": ["x"]}], source=folder / "doubling.toml")
    assert f._fields()["figures"] == [{"file": "figures/sketch.png", "symbols": ["x"]}]
    # one an extends file adds is checked when the set is validated
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path))
    course = tmp_path / "formulas" / "course"
    (course / "figures").mkdir(parents=True)
    (course / "figures" / "bank.png").write_bytes(PNG)
    _write(course, "hilpert_course.toml", """\
        schema = 1
        extends = "heat_transfer.hilpert"
        figures = [{ file = "figures/bank.png", symbols = ["S_T"] }]
    """)
    formulas.reload()
    assert any("figure 2 shows S_T, which isn't one of its symbols or options" in m for m in formulas.validate())


def test_a_notebook_shows_thumbnails_in_the_search_table():
    found = formulas.search("free convection")
    shown = found._repr_markdown_()
    assert "| Formula | Figure | Gives |" in shown
    plate = next(line for line in shown.splitlines() if "`heat_transfer.horizontal_plate_free_convection`" in line)
    cell = plate.split(" | ")[1]
    assert cell.count('<img src="data:image/png;base64,') == 2 and "<br>" in cell  # each figure's small copy
    assert 'height="72"' in cell and 'title="The length in Ra_L is L = A_s/P' in cell
    grashof = next(line for line in shown.splitlines() if "`heat_transfer.grashof_number`" in line)
    assert grashof.split(" | ")[1] == ""  # no figure, an empty cell
    # text stays text: printing, markdown() and the docs have none
    assert "<img" not in str(found) and "<img" not in found.markdown()
    assert "| Figure |" not in formulas.search("stoichiometric")._repr_markdown_()
    default = params["formulas.thumbnails"]
    try:
        params["formulas.thumbnails"] = False
        assert "<img" not in found._repr_markdown_()
    finally:
        params["formulas.thumbnails"] = default


def test_a_thumbnail_escapes_its_text(tmp_path):
    folder = tmp_path / "set"
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "sketch.png").write_bytes(PNG)
    f = Formula("doubling", name="Doubling", kind="definition", equation="y = 2*x", symbols={"y": {}, "x": {}},
                figures=[{"file": "figures/sketch.png", "caption": 'a "quoted" | piped <b>'}],
                source=folder / "doubling.toml")
    thumbnail = f.figures[0].thumbnail()
    assert thumbnail.startswith('<img src="data:image/png;base64,iVBOR')
    assert 'title="a &quot;quoted&quot; &#124; piped &lt;b&gt;"' in thumbnail

