# -*- coding: utf-8 -*-
"""Tests for kilojoule.display's FormatCalculation -- specifically a
double-escaping regression: calling a method whose name has an underscore
on an attribute (e.g. `air.c_v(T)`) rendered as `c\\_v` in the Attribute
branch of the renderer (now kilojoule._showcalc.render; a real LaTeX
underscore escape), which the Call branch then escaped a *second* time
into `c\\\\_v` -- a literal backslash-underscore in the compiled PDF
instead of a subscript, since the Call branch didn't know the Attribute
branch had already done it.
"""

import ast

from kilojoule.display import FormatCalculation


class _Dummy:
    def c_v(self, T):
        return 5.0


def _format(src, namespace):
    tree = ast.parse(src)
    node = tree.body[0]
    fc = FormatCalculation(
        input_node=node, namespace=namespace, progression=True,
        source_code=src, input_lines=src.split("\n"),
    )
    return fc.output_string


def test_method_call_on_attribute_escapes_underscore_exactly_once():
    output = _format("result = obj.c_v(1)", {"obj": _Dummy()})
    assert r"c\_v" in output
    assert r"c\\_v" not in output  # the double-escaping bug this guards against


def test_plain_function_call_with_underscore_still_escapes():
    """The fix only skips escaping for the ast.Attribute case (already
    escaped by that branch); a plain top-level function call must still
    escape its own underscore -- it goes through no other branch that
    would have done so already."""

    def my_func(x):
        return x

    output = _format("result = my_func(1)", {"my_func": my_func})
    assert r"my\_func" in output


def test_to_numeric_finds_names_when_called_inside_a_function():
    """Regression: on Python 3.13+ a function's frame locals are a
    FrameLocalsProxy, which eval() rejects, so every lookup in the
    caller's namespace came back as "??"."""
    from kilojoule.display import to_numeric
    from kilojoule.units import Quantity

    def calc():
        L_pipe = Quantity(2.5, "m")
        return to_numeric("L_pipe")

    assert "2.5" in calc()


def test_get_caller_namespace_at_module_level_is_the_real_globals():
    """A notebook cell's top level must get the live namespace, not a
    copy, or the names a calculation assigns would be lost."""
    from kilojoule.common import get_caller_namespace

    ns = {"get_caller_namespace": get_caller_namespace}
    exec("def probe():\n    return get_caller_namespace()\nresult = probe()", ns)
    assert ns["result"] is ns


def test_to_numeric_undefined_multi_subscript_name_is_latex_safe():
    """An undefined name falls back to its raw code; with two or more
    underscores that raw code is a LaTeX "Double subscript" error, so it
    must come back as escaped literal code instead."""
    from kilojoule.display import to_numeric

    assert to_numeric("eta_II_DL", namespace={}) == r"\mathtt{eta\_II\_DL}"
    # single-subscript fallback is valid LaTeX and stays as it was
    assert to_numeric("T_1", namespace={}) == "T_1"


import pytest


@pytest.mark.parametrize(
    "name, latex",
    [
        ("rel_hum", r"\phi"),
        ("rel_hum[9]", r"{ \phi }_{ 9 }"),
        ("rel_hum_9", r"\phi_{9}"),
        ("rel_hum_in", r"\phi_{\mathrm{in}}"),
        ("rel_humidity", r"\mathrm{rel}_{\mathrm{humidity}}"),  # a different name
    ],
)
def test_relative_humidity_displays_as_phi(name, latex):
    from kilojoule.display import to_latex

    assert to_latex(name, namespace={}) == latex


def test_relative_humidity_in_a_calculation_displays_as_phi():
    out = _format("x = rel_hum[10]*2", {"rel_hum": {10: 0.5}})
    assert r"{\phi}_{ {10} }" in out and "rel" not in out


@pytest.mark.parametrize(
    "name, latex",
    [
        # names that sympy read as its own functions and objects
        ("beta", r"\beta"),
        ("gamma", r"\gamma"),
        ("Gamma", r"\Gamma"),
        ("E", "E"),
        ("I", "I"),
        ("S", "S"),
        ("Lambda", r"\Lambda"),
        ("max", r"\mathrm{max}"),
        ("Le", "Le"),
        ("Nu_D", "Nu_{D}"),
        ("Eta", r"\mathrm{Eta}"),  # not sympy's capital eta, an H
        ("what", r"\mathrm{what}"),  # not sympy's w with a hat
        # Delta_ is a difference, in the order written (sympy sorted factors)
        ("Delta_T", r"\Delta{}T"),
        ("Delta_A", r"\Delta{}A"),
        ("Delta_S", r"\Delta{}S"),
        ("delta_T", r"\delta_{T}"),  # the letter, not a difference
        ("delta_t_lam", r"\delta_{t,\mathrm{lam}}"),
        ("delta__L", r"\delta_{L}"),  # the old escape, still a subscript
        ("delta__t_L", r"\delta_{t,L}"),
        ("Delta__x", r"\Delta_{x}"),
        # what sympy's printer did, unchanged
        ("c_p_air", r"c_{p,\mathrm{air}}"),
        ("mdot_in", r"\dot{m}_{\mathrm{in}}"),
        ("h_bar_L", r"\overline{h}_{L}"),
        ("varepsilon_regen", r"\varepsilon_{\mathrm{regen}}"),
        ("CO2", r"\mathrm{CO}_{2}"),
        ("Q_1_to_2", r"Q_{1\to{}2}"),
        ("T_inf", r"T_{\infty}"),
        # parts that change or join others, matched only as whole parts
        ("x_barrier", r"x_{\mathrm{barrier}}"),
        ("x_dot_dot", r"\dot{\dot{x}}"),
        ("Delta_h_bar", r"\Delta{}\overline{h}"),
        ("T_Delta_x", r"T_{\Delta,x}"),
        ("Delta_1", r"\Delta_{1}"),
        ("Delta_rel_hum", r"\Delta{}\phi"),
        ("theta_dimensionless", r"\theta"),
        ("inf_x", r"\infty_{x}"),
        ("T_inf_2", r"T_{\infty,2}"),
        ("Q_1_to_2_to_3", r"Q_{1\to{}2\to{}3}"),
        ("T_x_equals_0", "T_{x=0}"),
        # primes and molar names
        ("T_prime", "T'"),
        ("T_prime_1", "T'_{1}"),
        ("T_1_prime", "T_{1'}"),
        ("T_prime_prime", "T''"),
        ("T_primed", r"T_{\mathrm{primed}}"),
        ("T_doubleprime_1", "T''_{1}"),
        ("h_molar", r"\overline{h}"),
        ("h_f_molar", r"\overline{h}_{f}"),
        ("ho_f_molar", r"\overline{h}^{\circ}_{f}"),
        ("ho_f_molar_CO2", r"\overline{h}^{\circ}_{f,\mathrm{CO2}}"),
        # indices: a quoted one as its text, as %%kilojoule shows it
        ("s['2s']", r"{ s }_{ 2s }"),
        ("T['exit']", r"{ T }_{ \mathrm{exit} }"),
        ("h['tank exit']", r"{ h }_{ \mathrm{tank}\,\mathrm{exit} }"),
        ("A[0, 1]", r"{ A }_{ \mathtt{0,\ 1} }"),
    ],
)
def test_name_to_latex(name, latex):
    from kilojoule.display import name_to_latex

    assert name_to_latex(name) == latex


def test_post_rules_see_subscripts_joined_by_commas(monkeypatch):
    """kilojoule.fluids' post rules (Density -> rho, dudx_s -> du/dx at s)
    are written for this form of the symbol"""
    from kilojoule import display

    monkeypatch.setitem(display.post_latex_substitutions, r"(?i)Density", r"{\\rho}")
    assert display.name_to_latex("Density_water_in") == r"{\rho}_{\mathrm{water},\mathrm{in}}"


def test_a_pre_rule_can_turn_a_name_into_latex(monkeypatch):
    from kilojoule import display

    monkeypatch.setitem(display.pre_latex_substitutions, "^ratio$", r"\\frac{a}{b}")
    assert display.name_to_latex("ratio") == r"\frac{a}{b}"


def test_the_rule_tables_old_names_are_the_same_tables():
    from kilojoule import display

    assert display.pre_sympy_latex_substitutions is display.pre_latex_substitutions
    assert display.post_sympy_latex_substitutions is display.post_latex_substitutions


@pytest.mark.parametrize("style", ["box", "boxed", "sol", "solution"])
def test_boxed_quantities_box_each_pair_with_boxed(style):
    """Each `symbol = value` pair is boxed whole with `\\boxed`, from its
    column's alignment point, as `_showcalc.equations.boxed_row` boxes an
    equation: KaTeX, which draws notebook math in VS Code, has no
    mathtools `\\Aboxed`"""
    from kilojoule.display import Quantities
    from kilojoule.units import Quantity

    namespace = {"T_1": Quantity(300, "K"), "p_2": Quantity(100, "kPa"), "x_3": Quantity(0.5, "")}
    latex = str(Quantities(["T_1", "p_2", "x_3"], n_col=2, style=style, namespace=namespace))
    assert "Aboxed" not in latex
    rows = latex.removeprefix(r"\begin{align}").removesuffix(r"\end{align}").split(r"\\")
    assert len(rows) == 2  # three entries at n_col=2
    first = r"{  }&{ \boxed{ T_{1} = 300\ \mathrm{K} } }&{  }&{ \boxed{ p_{2} = 100\ \mathrm{kPa} } }"
    assert rows[0] == first
    assert rows[1].startswith(r"{  }&{ \boxed{ x_{3} = 0.5 } }")
    assert latex.count(r"\boxed{") == 3


def test_unboxed_quantities_align_on_the_equals_sign():
    from kilojoule.display import Quantities
    from kilojoule.units import Quantity

    namespace = {"T_1": Quantity(300, "K")}
    latex = str(Quantities(["T_1"], namespace=namespace))
    assert latex == r"\begin{align}{ T_{1} }&={ 300\ \mathrm{K} }&{  }\end{align}"
