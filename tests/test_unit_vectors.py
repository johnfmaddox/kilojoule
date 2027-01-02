"""A vector's value written with unit vectors: the display.vector_form
setting and a cell's --unit-vectors"""

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations, array_latex
from kilojoule.units import Quantity

I, J, K = r"\,\mathbf{i}", r"\,\mathbf{j}", r"\,\mathbf{k}"


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


@pytest.fixture
def unit_vectors():
    params["display.vector_form"] = "ijk"


def _shown(source, **values):
    namespace = {"kj": kj, "np": np, "Quantity": Quantity, "Unknown": Unknown, **values}
    return " ".join(Calculations(namespace=namespace, input_string=source).cell_output.split())


def exact(values, units):
    return kj.vector([Quantity(v, units, exact=True) for v in values])


def test_a_column_unless_the_setting_says_otherwise():
    assert "pmatrix" in array_latex(exact([3.0, 4.0], "kN"))
    assert params["display.vector_form"] == "column"


def test_components_along_i_j_and_k(unit_vectors):
    text = array_latex(exact([3.0, 4.0, 5.0], "kN"))
    assert "pmatrix" not in text
    assert text == rf"\left\{{ 3.0{I} + 4.0{J} + 5.0{K} \right\}}\ \mathrm{{kN}}"


def test_a_negative_component_is_subtracted(unit_vectors):
    assert array_latex(exact([0.3, -0.4], "m")) == rf"\left\{{ 0.3{I} - 0.4{J} \right\}}\ \mathrm{{m}}"
    assert array_latex(exact([-0.3, 0.4], "m")) == rf"\left\{{ -0.3{I} + 0.4{J} \right\}}\ \mathrm{{m}}"


def test_a_component_of_zero_is_left_out(unit_vectors):
    assert array_latex(exact([0.0, 0.0, 2.0], "rad/s")) == rf"2.0{K}\ \frac{{\mathrm{{rad}}}}{{\mathrm{{s}}}}"
    assert array_latex(exact([0.0, 0.0, 0.0], "m")) == r"0\ \mathrm{m}"


def test_a_zero_with_an_uncertainty_is_kept(unit_vectors):
    text = array_latex(kj.vector([Quantity(0.0, "m", uncertainty=0.1), Quantity(2.0, "m", exact=True)]))
    assert I in text and J in text and r"\pm" in text


def test_a_value_with_its_uncertainty_is_in_parentheses(unit_vectors):
    text = array_latex(kj.vector([Quantity(3.0, "m", uncertainty=0.2), Quantity(-4.0, "m", uncertainty=0.2)]))
    first, second = text.split(I)
    assert first.startswith(r"\left\{ \left(") and r"\pm" in first  # the sum in braces, the value in parentheses
    assert second.lstrip().startswith(r"- \left(")


def test_a_vector_without_units(unit_vectors):
    assert array_latex(kj.vector([0.6, 0.8])) == rf"\left\{{ 0.6{I} + 0.8{J} \right\}}"


def test_more_than_three_elements_stay_a_column(unit_vectors):
    assert "pmatrix" in array_latex(exact([1.0, 2.0, 3.0, 4.0], "m"))


def test_elements_in_units_of_their_own_stay_a_column(unit_vectors):
    mixed = kj.vector([Quantity(2.0, "mm"), Quantity(0.1, "rad")])
    assert "pmatrix" in array_latex(mixed)


def test_a_cells_lines(unit_vectors):
    output = _shown(
        "omega = kj.vector([0, 0, 2.0], 'rad/s')\n"
        "r_BA = kj.vector([0.3, -0.4, 0.0], 'm')\n"
        "v_B = kj.cross(omega, r_BA)\n")
    assert "pmatrix" not in output
    assert rf"2.0{K}\ \frac{{\mathrm{{rad}}}}{{\mathrm{{s}}}} \times \left\{{ 0.3{I} - 0.4{J} \right\}}\ \mathrm{{m}}" in output
    assert rf"\left\{{ 0.8{I} + 0.6{J} \right\}}\ \frac{{\mathrm{{m}}}}{{\mathrm{{s}}}}" in output


def test_a_vector_of_functions_and_its_derivative(unit_vectors):
    output = _shown(
        "t = kj.Variable('s')\n"
        "r = kj.vector([Quantity(2.0, 'm/s')*t, Quantity(1.0, 'm/s^2')*t**2 - Quantity(3.0, 'm')])\n"
        "v = kj.d(r)/kj.d(t)\n")
    # a component that is a sum is in parentheses, as written and as a value
    assert rf"\left( t^{{2}} - 3.0 \right){J}" in output
    assert rf"\left\{{ 2.0{I} + 2.0 t{J} \right\}}\ \frac{{\mathrm{{m}}}}{{\mathrm{{s}}}}" in output


def test_a_line_with_a_matrix_keeps_its_columns(unit_vectors):
    output = _shown(
        "K = kj.matrix([[2, -1], [-1, 2]], 'kN/mm')\n"
        "d = kj.vector([1.0, 2.0], 'mm')\n"
        "F = K @ d\n")
    product = output.split(r"\boldsymbol{F} &=")[1]
    assert "pmatrix" in product and r"\mathbf{i}" not in product
    assert rf"\left\{{ 1.0{I} + 2.0{J} \right\}}\ \mathrm{{mm}}" in output  # the vector's own line


def test_an_unknown_component_is_its_symbol(unit_vectors):
    output = _shown("v = kj.vector([Unknown('m/s'), Quantity(0, 'm/s')])\n")
    assert I in output and "pmatrix" not in output
