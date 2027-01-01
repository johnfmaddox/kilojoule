# -*- coding: utf-8 -*-
"""Tests for formulas' intermediates, function_of, special functions (Bessel
functions, erf) and charts, and the fin formulas built on them, checked
against Bergman's Examples 3.9 and 3.10"""

import math
import textwrap
import warnings

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity, formulas, params
from kilojoule.formulas import Formula, FormulaError
from kilojoule.formulas._sets import library


@pytest.fixture(autouse=True)
def _clean_library(monkeypatch, restore_formula_library):
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    params["formulas.textbooks"] = ()
    yield
    library._session.clear()
    params["formulas.out_of_range"] = "warn"
    params["formulas.textbooks"] = ()
    monkeypatch.undo()
    restore_formula_library()


def Q(value, units):
    return Quantity(value, units)


D = Q(5, "mm")
# Bergman Example 3.9: a copper rod 5 mm across, its base at 100 °C in air at 25 °C
ROD = dict(h=Q(100, "W/m^2/K"), P=math.pi * D, k=Q(398, "W/m/K"), A_c=math.pi * D**2 / 4,
           T_b=Q(100, "degC"), T_inf=Q(25, "degC"))


def _magnitude(value, units):
    return value.to(units).magnitude


# --------------------------------------------------------------- intermediates

def test_intermediates_are_worked_out_unless_given():
    q = formulas.fin_heat_rate(**ROD, L=Q(50, "mm"), tip="adiabatic")
    m = formulas.fin_parameter(h=ROD["h"], P=ROD["P"], k=ROD["k"], A_c=ROD["A_c"])
    assert _magnitude(m, "1/m") == pytest.approx(14.178, abs=1e-3)
    # m given in place of h, P, k and A_c: M still needs them, so give M too
    M = math.sqrt(100 * 398 * math.pi * 0.005 * math.pi * 0.005**2 / 4) * 75
    given = formulas.fin_heat_rate(m=m, M=Q(M, "W"), L=Q(50, "mm"), tip="adiabatic")
    assert _magnitude(given, "W") == pytest.approx(_magnitude(q, "W"))


def test_solving_for_a_symbol_inside_an_intermediate():
    q = formulas.fin_heat_rate(**ROD, L=Q(50, "mm"), tip="adiabatic")
    rest = {k: v for k, v in ROD.items() if k != "h"}
    h = formulas.fin_heat_rate.evaluate("h", **rest, L=Q(50, "mm"), tip="adiabatic", q_f=q)
    assert _magnitude(h, "W/m^2/K") == pytest.approx(100, rel=1e-6)


def test_intermediates_are_shown_code_and_template():
    f = formulas.fin_temperature
    assert "where $\\theta_b = T_{b} - T_{\\infty}$" in f.markdown()
    code = f.code(tip="adiabatic")
    assert "theta_b = T_b - T_inf" in code and "m = sqrt(h*P/(k*A_c))" in code
    template = f.template()
    assert "# m=...," in template and "in place of h, P, k, A_c" in template
    assert "# x=...," in template  # function_of: leave it out for T(x)


def test_intermediates_must_be_declared(tmp_path):
    symbols = {"y": {"units": ""}, "a": {"units": ""}, "b": {"units": ""}}
    with pytest.raises(FormulaError, match="uses c, which isn't declared"):
        Formula("t", name="t", kind="model", output="y", equation="y = c*b",
                intermediates={"c": "2*a"}, symbols=symbols)
    with pytest.raises(FormulaError, match="uses c, d, which aren't declared"):
        Formula("t", name="t", kind="model", output="y", equation="y = a*b",
                intermediates={"a": "2*c*d"}, symbols=symbols)
    with pytest.raises(FormulaError, match="depends on itself"):
        Formula("t", name="t", kind="model", output="y", equation="y = a*b",
                intermediates={"a": "2*a"}, symbols=symbols)


def test_a_calculation_writes_the_intermediates_out(notebook):
    output = _cell("""\
        D = qty(5, "mm")
        q_fin = kj.formulas.fin_heat_rate(h=qty(100, "W/m^2/K"), P=pi*D, k=qty(398, "W/m/K"), A_c=pi*D**2/4, T_b=qty(100, "degC"), T_inf=qty(25, "degC"), L=qty(50, "mm"), tip="adiabatic")
        """, notebook)
    block = output.split("q_{\\mathrm{fin}} &=")[1]
    assert "\\mathrm{ tanh }" in block and "\\sqrt{" in block
    assert "5.0686\\ \\mathrm{W}" in output
    assert "$m = " not in output and "$M = " not in output  # written out, not named
    # the result is the only name to say anything of: the arguments are numbers and expressions
    assert "where $q_{\\mathrm{fin}}$ is the heat rate from the fin" in output


# --------------------------------------------------------- function_of = "x"

def test_leaving_out_x_gives_temperature_as_a_function_of_x():
    f = formulas.fin_temperature
    T = f(**ROD, L=Q(50, "mm"), tip="adiabatic")
    at = f(**ROD, L=Q(50, "mm"), tip="adiabatic", x=Q(20, "mm"))
    assert _magnitude(T(Q(20, "mm")), "K") == pytest.approx(_magnitude(at, "K"))
    along = T(Q(np.array([0, 25, 50.0]), "mm"))
    assert along.to("degC").magnitude == pytest.approx([100, 88.204, 84.432], abs=1e-3)
    assert "cosh" in repr(T)  # closed form
    assert "{}^{\\circ}C" in T.describe_latex()  # shown in the units T_b was given in


def test_an_array_given_gives_a_function_for_each_element():
    T = formulas.fin_temperature(**dict(ROD, k=Q(np.array([398, 180, 14.0]), "W/m/K")),
                                 L=Q(50, "mm"), tip="adiabatic")
    assert len(T) == 3
    values = T(Q(np.linspace(0, 50, 5), "mm"))
    assert values.shape == (3, 5)
    one = formulas.fin_temperature(**dict(ROD, k=Q(180, "W/m/K")), L=Q(50, "mm"), tip="adiabatic")
    assert values[1].to("K").magnitude == pytest.approx(one(Q(np.linspace(0, 50, 5), "mm")).to("K").magnitude)


def test_a_variable_given_gives_a_function_kj_d_takes():
    x = kj.Variable("m", name="x")
    T = formulas.fin_temperature(**ROD, tip="infinite", x=x)
    slope = kj.d(T) / kj.d(x)
    # dT/dx at the base of an infinite fin: -m*theta_b
    assert _magnitude(slope(Q(0, "m")), "K/m") == pytest.approx(-14.178 * 75, rel=1e-4)


def test_array_inputs_broadcast():
    q = formulas.fin_heat_rate(**ROD, L=Q(np.array([10, 50, 200.0]), "mm"), tip="adiabatic")
    assert q.to("W").magnitude.shape == (3,)
    assert q.to("W").magnitude[1] == pytest.approx(5.0686, abs=1e-4)


# ------------------------------------------------------ Bessel functions, erf

def test_special_functions_take_numbers_arrays_and_quantities():
    from scipy import special

    from kilojoule._math import I_0, I_1, K_0, K_1, J_0, erf, erfc

    assert I_0(0.5) == pytest.approx(special.i0(0.5))
    assert K_1(np.array([0.5, 1.0])) == pytest.approx(special.k1([0.5, 1.0]))
    assert I_1(Q(0.5, "")) == pytest.approx(special.i1(0.5))
    assert J_0(1.0) == pytest.approx(special.j0(1.0))
    assert K_0(1.0) == pytest.approx(special.k0(1.0))
    assert erf(0.5) + erfc(0.5) == pytest.approx(1)


def test_special_functions_render():
    from kilojoule._showcalc.render import _SPECIAL_FUNCTIONS

    assert _SPECIAL_FUNCTIONS["I_0"] == "I_{0}"
    assert "erf" in _SPECIAL_FUNCTIONS["erf"]


def test_copied_code_for_a_bessel_formula_runs():
    f = formulas.fin_efficiency
    code = f.code(profile="annular rectangular")
    assert "from scipy.special import k1 as K_1" in code
    namespace = dict(h=50.0, k=186.0, t=0.006, r_1=0.025, r_2=0.045)
    exec(code, namespace)
    assert namespace["eta_f"] == pytest.approx(0.978552, abs=1e-6)


def test_annular_temperature_is_a_closed_form_in_r():
    T = formulas.annular_fin_temperature(h=Q(50, "W/m^2/K"), k=Q(186, "W/m/K"), t=Q(6, "mm"),
                                         r_1=Q(25, "mm"), r_2=Q(45, "mm"),
                                         T_b=Q(500, "K"), T_inf=Q(300, "K"))
    assert "besseli" in repr(T) or "I_{0}" in T.describe_latex() or "I" in repr(T)
    assert _magnitude(T(Q(35, "mm")), "K") == pytest.approx(496.644, abs=1e-3)
    assert _magnitude(T(Q(25, "mm")), "K") == pytest.approx(500)


@pytest.mark.parametrize("name, reference", [
    ("Y_0", "y0"), ("Y_1", "y1"), ("erfinv", "erfinv"), ("Gamma", "gamma"), ("exp1", "exp1"),
    ("ierfc", None),
])
def test_more_special_functions_in_formulas(name, reference):
    from scipy import special

    expected = 2 * (getattr(special, reference)(0.4) if reference
                    else math.exp(-0.16) / math.sqrt(math.pi) - 0.4 * math.erfc(0.4))
    symbols = {"y": {"units": ""}, "a": {"units": ""}, "b": {"units": ""}}
    f = Formula("t", name="t", kind="model", output="y", equation=f"y = a*{name}(b)", symbols=symbols)
    assert f(a=2.0, b=0.4).magnitude == pytest.approx(expected)
    assert f.evaluate("a", y=expected, b=0.4).magnitude == pytest.approx(2)  # rearranged by sympy
    namespace = dict(a=2.0, b=0.4)
    exec(f.code(), namespace)  # copied code imports it from scipy
    assert namespace["y"] == pytest.approx(expected)
    of_b = Formula("t", name="t", kind="model", output="y", equation=f"y = a*{name}(b)", symbols=symbols,
                   function_of="b")
    assert of_b(a=2.0)(0.4).magnitude == pytest.approx(expected)  # closed form, evaluated


# --------------------------------------------------------------------- charts

def test_fin_efficiency_charts():
    from kilojoule.formulas import _charts

    charts = formulas.fin_efficiency.charts
    assert len(charts) == 2
    curves = _charts.data(formulas.fin_efficiency, formulas.fin_efficiency._charts[1], points=20)
    assert len(curves) == 4  # r2c/r1 = 1, 2, 3, 5
    for label, x, y in curves:
        assert np.all(np.diff(y) < 0)  # efficiency falls as the fin gets longer
        assert y[0] == pytest.approx(100, abs=2)  # in percent, as Figure 3.20


def test_a_chart_svg_is_the_same_each_time():
    from kilojoule.formulas import _charts

    chart = formulas.fin_efficiency._charts[0]
    first = _charts.svg(formulas.fin_efficiency, chart)
    assert first == _charts.svg(formulas.fin_efficiency, chart)
    assert first.lstrip().startswith("<?xml") or "<svg" in first[:400]


def test_an_ad_hoc_plot():
    import matplotlib

    matplotlib.use("Agg")
    figure = formulas.fin_heat_rate.plot(**ROD, L=(Q(1, "mm"), Q(100, "mm")), tip=["adiabatic", "convection"])
    lines = figure.axes[0].get_lines()
    assert len(lines) == 2


def test_a_chart_needs_a_sweep():
    with pytest.raises(Exception, match="it needs sweep"):
        Formula("t", name="t", kind="model", output="y", equation="y = 2*a",
                symbols={"y": {"units": ""}, "a": {"units": ""}},
                charts=[{"caption": "c", "x": "a"}])


# --------------------------------------------------- the fins against Bergman

def test_example_3_9_heat_rates():
    infinite = formulas.fin_heat_rate(**ROD, tip="infinite")
    assert _magnitude(infinite, "W") == pytest.approx(8.3, abs=0.05)
    rates = {tip: formulas.fin_heat_rate(**ROD, L=Q(50, "mm"), tip=tip)
             for tip in ("convection", "adiabatic")}
    assert _magnitude(rates["convection"], "W") == pytest.approx(5.16, abs=0.01)
    assert _magnitude(rates["adiabatic"], "W") == pytest.approx(5.07, abs=0.01)
    corrected = formulas.fin_heat_rate(**ROD, L_c=Q(50 + 5 / 4, "mm"), tip="corrected length")
    assert _magnitude(corrected, "W") == pytest.approx(_magnitude(rates["convection"], "W"), rel=1e-3)


def test_a_prescribed_tip_is_at_its_temperature():
    T = formulas.fin_temperature(**ROD, L=Q(50, "mm"), T_L=Q(40, "degC"), tip="prescribed")
    assert _magnitude(T(Q(50, "mm")), "degC") == pytest.approx(40)
    assert _magnitude(T(Q(0, "mm")), "degC") == pytest.approx(100)


def test_example_3_10_annular_fins():
    # 8th edition numbers: h = 75 W/m^2 K, t = 4 mm; Bergman: eta_f ~ 0.96 from Eq. 3.97
    eta = formulas.fin_efficiency(profile="annular rectangular", h=Q(75, "W/m^2/K"), k=Q(186, "W/m/K"),
                                  t=Q(4, "mm"), r_1=Q(25, "mm"), r_2=Q(45, "mm"))
    assert _magnitude(eta, "") == pytest.approx(0.96, abs=0.005)
    area = formulas.fin_surface_area(profile="annular rectangular", t=Q(4, "mm"), r_1=Q(25, "mm"),
                                     r_2=Q(45, "mm"))
    assert _magnitude(area, "m^2") == pytest.approx(0.00995, abs=1e-5)


def test_efficiency_and_heat_rate_agree():
    given = dict(h=Q(50, "W/m^2/K"), k=Q(186, "W/m/K"), t=Q(6, "mm"), r_1=Q(25, "mm"))
    eta = formulas.fin_efficiency(profile="annular rectangular", r_2=Q(45, "mm"), **given)
    area = formulas.fin_surface_area(profile="annular rectangular", r_2=Q(45, "mm"), t=given["t"],
                                     r_1=given["r_1"])
    from_eta = formulas.fin_heat_rate_from_efficiency(eta_f=eta, h=given["h"], A_f=area,
                                                     T_b=Q(500, "K"), T_inf=Q(300, "K"))
    direct = formulas.annular_fin_heat_rate(r_2=Q(48, "mm"), T_b=Q(500, "K"), T_inf=Q(300, "K"), **given)
    assert _magnitude(from_eta, "W") == pytest.approx(_magnitude(direct, "W"), rel=1e-6)


def test_the_textbook_numbers_the_fin_formulas():
    params["formulas.textbooks"] = ["bergman8"]
    assert formulas.fin_efficiency.source.endswith("Eqs. (3.95), (3.97)-(3.102); Figs. 3.19, 3.20 (textbooks.bergman8)")
    params["formulas.textbooks"] = ["bergman7"]
    assert "Eqs. (3.94), (3.96), (3.98)-(3.102)" in formulas.fin_efficiency.source
    assert formulas.overall_surface_efficiency.citations[-1].where == "Eq. (3.107); Eq. (11.3)"


# ------------------------------------------------------------------ notebook

@pytest.fixture
def notebook():
    from kilojoule._showcalc import unknowns

    unknowns.reset()
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    yield namespace
    unknowns.reset()


def _cell(source, namespace):
    from kilojoule.display import Calculations

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculations(namespace=namespace, input_string=textwrap.dedent(source)).cell_output
