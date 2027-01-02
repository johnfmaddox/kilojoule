# -*- coding: utf-8 -*-
"""Tests for the transient (semi-infinite solid) and two-dimensional
conduction formulas, checked against Bergman's examples; a formula called
with an unknown; and the math functions taking unknowns in a solved cell"""

import math
import textwrap
import warnings

import numpy as np
import pytest

from kilojoule import Quantity, formulas, params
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


# ------------------------------------------------------- semi-infinite solid

# Bergman Example 5.4 (7th ed.): a water main in soil at 20 °C whose surface
# drops to -15 °C for 60 days; the soil is at 0 °C at a depth of about 0.68 m
MAIN = dict(alpha=Q(0.138e-6, "m^2/s"), t=Q(60, "day"), T_i=Q(20, "degC"), T_s=Q(-15, "degC"),
            surface="constant temperature")


def test_frost_reaches_about_0_68_m():
    T = formulas.semi_infinite_solid_temperature(x=Q(0.68, "m"), **MAIN)
    assert T.to("degC").magnitude == pytest.approx(0, abs=0.1)


def test_semi_infinite_temperature_is_a_function_of_x():
    T = formulas.semi_infinite_solid_temperature(**MAIN)
    assert T(Q(0, "m")).to("degC").magnitude == pytest.approx(-15)
    deep = T(Q(np.array([0.68, 5.0]), "m")).to("degC").magnitude
    assert deep[0] == pytest.approx(0, abs=0.1) and deep[1] == pytest.approx(20, abs=0.01)


def test_a_large_h_nears_the_constant_temperature_surface():
    # h sqrt(alpha t)/k = 20, below where the exponential overflows (~25)
    given = dict(alpha=Q(1e-5, "m^2/s"), t=Q(1000, "s"), T_i=Q(300, "K"), x=Q(0.05, "m"))
    fixed = formulas.semi_infinite_solid_temperature(T_s=Q(400, "K"), surface="constant temperature", **given)
    change = {}
    for h in (400, 4000):
        T = formulas.semi_infinite_solid_temperature(T_inf=Q(400, "K"), h=Q(h, "W/m^2/K"), k=Q(20, "W/m/K"),
                                                     surface="convection", **given)
        change[h] = (T - given["T_i"]).to("K").magnitude / (fixed - given["T_i"]).to("K").magnitude
    assert change[400] < change[4000] < 1
    assert change[4000] == pytest.approx(1, abs=0.05)


def test_contact_temperature_is_weighted_by_effusivity():
    skin = dict(k=Q(0.37, "W/m/K"), rho=Q(1000, "kg/m^3"), c_p=Q(3800, "J/kg/K"))
    e_skin = formulas.thermal_effusivity(**skin)
    assert e_skin.to("W*s^0.5/m^2/K").magnitude == pytest.approx(math.sqrt(0.37 * 1000 * 3800))
    T = formulas.contact_temperature(e_A=e_skin, T_Ai=Q(35, "degC"), e_B=e_skin, T_Bi=Q(15, "degC"))
    assert T.to("degC").magnitude == pytest.approx(25)


def test_surface_heat_flux_and_penetration_depth():
    q = formulas.semi_infinite_surface_heat_flux(k=Q(1, "W/m/K"), T_s=Q(400, "K"), T_i=Q(300, "K"),
                                                 alpha=Q(1e-6, "m^2/s"), t=Q(1, "s"))
    assert q.to("W/m^2").magnitude == pytest.approx(100 / math.sqrt(math.pi * 1e-6))
    depth = formulas.penetration_depth(alpha=Q(1e-6, "m^2/s"), t=Q(1, "s"), f=0.99)
    T = formulas.semi_infinite_solid_temperature(x=depth, T_s=Q(400, "K"), T_i=Q(300, "K"),
                                                 alpha=Q(1e-6, "m^2/s"), t=Q(1, "s"),
                                                 surface="constant temperature")
    assert T.to("K").magnitude == pytest.approx(301)  # 99% of the way from T_s to T_i


# ------------------------------------------------------- shape factors

def test_example_4_1_eccentric_wire():
    # Bergman Example 4.1: R' = 0.91 m·K/W
    S = formulas.conduction_shape_factor(system="eccentric cylinder", D=Q(46, "mm"), d=Q(5, "mm"),
                                         z=Q(10, "mm"), L=Q(1, "m"))
    R = formulas.shape_factor_resistance(S=S, k=Q(0.35, "W/m/K"))
    assert R.to("K/W").magnitude == pytest.approx(0.91, abs=0.005)


def test_a_concentric_cylinder_is_the_cylindrical_wall():
    S = formulas.conduction_shape_factor(system="eccentric cylinder", D=Q(46, "mm"), d=Q(5, "mm"),
                                         z=Q(0, "mm"), L=Q(1, "m"))
    assert S.to("m").magnitude == pytest.approx(2 * math.pi / math.log(46 / 5))


def test_a_deep_buried_cylinder_tends_to_the_log_form():
    deep = formulas.conduction_shape_factor(system="buried horizontal cylinder", D=Q(0.1, "m"),
                                            z=Q(50, "m"), L=Q(1, "m"))
    assert deep.to("m").magnitude == pytest.approx(2 * math.pi / math.log(4 * 50 / 0.1), rel=1e-6)


def test_square_channel_switches_form_at_1_41():
    narrow = formulas.conduction_shape_factor(system="square channel", W=Q(0.5, "m"), w=Q(0.4, "m"),
                                              L=Q(1, "m"))
    wide = formulas.conduction_shape_factor(system="square channel", W=Q(0.6, "m"), w=Q(0.3, "m"),
                                            L=Q(1, "m"))
    assert narrow.to("m").magnitude == pytest.approx(2 * math.pi / (0.785 * math.log(1.25)))
    assert wide.to("m").magnitude == pytest.approx(2 * math.pi / (0.930 * math.log(2) - 0.050))


def test_shape_factor_heat_rate_and_resistance_agree():
    S = Q(2.5, "m")
    q = formulas.shape_factor_heat_rate(S=S, k=Q(1.2, "W/m/K"), T_1=Q(350, "K"), T_2=Q(300, "K"))
    R = formulas.shape_factor_resistance(S=S, k=Q(1.2, "W/m/K"))
    assert q.to("W").magnitude == pytest.approx((50 / R).to("W/K").magnitude)


def test_a_sphere_in_an_infinite_medium():
    # q_ss* = 1 for a sphere: q = 2 pi D k ΔT, the buried sphere's S far down
    q = formulas.infinite_medium_conduction(object="sphere", D=Q(0.2, "m"), k=Q(1, "W/m/K"),
                                            T_1=Q(310, "K"), T_2=Q(300, "K"))
    assert q.to("W").magnitude == pytest.approx(2 * math.pi * 0.2 * 10)


def test_inverse_hyperbolic_functions_are_plain_numbers():
    value = np.arccosh(Q(3, "mm/mm"))
    assert value.units == Q(1, "").units  # not rad
    S = formulas.conduction_shape_factor(system="buried horizontal cylinder", D=Q(25, "mm"),
                                         z=Q(75, "mm"), L=Q(1, "m"))
    assert S.units == Q(1, "m").units


# ------------------------------------------------------- finite differences

@pytest.mark.parametrize("node, given, expected", [
    ("interior", dict(T_above=300, T_below=310, T_right=320, T_left=330), 315),
    ("plane surface, heat flux", dict(T_above=300, T_below=300, T_left=300), None),
])
def test_finite_difference_nodes(node, given, expected):
    values = {k: Q(v, "K") for k, v in given.items()}
    if expected is None:
        # no flux: the node is at its neighbors' temperature
        values.update(q_s=Q(0, "W/m^2"), Delta_x=Q(0.01, "m"), k=Q(1, "W/m/K"))
        expected = 300
    T = formulas.finite_difference_node(node=node, **values)
    assert T.to("K").magnitude == pytest.approx(expected)


def test_a_convection_node_tends_to_the_fluid_as_h_grows():
    T = formulas.finite_difference_node(node="plane surface, convection", T_left=Q(400, "K"),
                                        T_above=Q(400, "K"), T_below=Q(400, "K"), T_inf=Q(300, "K"),
                                        h=Q(1e9, "W/m^2/K"), Delta_x=Q(0.01, "m"), k=Q(1, "W/m/K"))
    assert T.to("K").magnitude == pytest.approx(300, abs=1e-3)


def test_the_textbook_numbers_the_conduction_formulas():
    params["formulas.textbooks"] = ["bergman7"]
    assert "Table 4.2" in formulas.finite_difference_node.source
    assert "Eq. (5.61)" in formulas.semi_infinite_surface_heat_flux.source
    params["formulas.textbooks"] = ["bergman8"]
    assert "Table 4.1(a)" in formulas.conduction_shape_factor.source


# ------------------------------------------------------- unknowns

def test_a_formula_called_with_an_unknown_is_an_expression_in_its_units():
    from kilojoule import Unknown
    from kilojoule._showcalc import unknowns

    unknowns.reset()
    try:
        z = Unknown("mm")
        S = formulas.conduction_shape_factor(system="row of buried cylinders", D=Q(25, "mm"), z=z,
                                             w=Q(200, "mm"), L=Q(1, "m"))
        assert S.units == Q(1, "m").units
        assert unknowns.is_unknown(S)
        # an unknown temperature in °C goes through its offset
        T = Unknown("degC")
        q = formulas.shape_factor_heat_rate(S=Q(2, "m"), k=Q(1, "W/m/K"), T_1=T, T_2=Q(0, "degC"))
        symbol = next(iter(unknowns._magnitude(q).free_symbols))
        assert float(unknowns._magnitude(q).subs(symbol, 283.15)) == pytest.approx(20)
    finally:
        unknowns.reset()


def test_a_case_decided_by_an_unknown_waits():
    from kilojoule import Unknown
    from kilojoule._showcalc import unknowns

    unknowns.reset()
    try:
        with pytest.raises(TypeError, match="depends on an unknown"):
            formulas.conduction_shape_factor(system="square channel", W=Unknown("m"), w=Q(0.3, "m"),
                                             L=Q(1, "m"))
    finally:
        unknowns.reset()


@pytest.fixture
def notebook():
    from kilojoule._showcalc import unknowns

    unknowns.reset()
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    yield namespace
    unknowns.reset()


def _cell(source, namespace, **kwargs):
    from kilojoule.display import Calculations

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculations(namespace=namespace, input_string=textwrap.dedent(source), **kwargs).cell_output


def test_the_solver_finds_a_depth_through_a_formula(notebook):
    # Ex 2.8a (d): how deep a row of tubes can go and still deliver 300 W/m²
    output = _cell("""\
        D = qty(25, "mm")
        w = qty(200, "mm")
        L = qty(1, "m")
        z_max = Unknown('mm', bounds=(D, w))
        S_max = kj.formulas.conduction_shape_factor(system='row of buried cylinders', D=D, z=z_max, w=w, L=L)
        kj.formulas.shape_factor_heat_rate(S=S_max, k=qty(1.4, "W/m/K"), T_1=qty(35, "degC"), T_2=qty(0, "degC"))/(L*w) == qty(300, "W/m^2")
        """, notebook, solve=True)
    assert "**Not solved**" not in output
    S = 300 * 0.2 / (1.4 * 35)
    expected = math.asinh(math.pi / 16 * math.exp(2 * math.pi / S)) * 200 / (2 * math.pi)
    assert notebook["z_max"].to("mm").magnitude == pytest.approx(expected, rel=1e-6)


def test_math_functions_outside_a_formula_are_still_solved_numerically(notebook):
    # only a formula's expansion takes an unknown through sinh symbolically:
    # elsewhere, which root the solver reports stays as it was
    output = _cell("""\
        x = Unknown('')
        y = sinh(x) + log(exp(x)) + erf(x)
        y == 2
        """, notebook, solve=True)
    assert "**Not solved**" not in output and "numerically" in output
    x = notebook["x"]
    x = float(getattr(x, "magnitude", x))
    assert math.sinh(x) + x + math.erf(x) == pytest.approx(2)
