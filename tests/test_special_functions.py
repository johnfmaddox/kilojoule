"""The special functions ``kilojoule.symbols`` gives: values, arguments,
how ``%%kilojoule`` shows them, and the solver"""

import math

import numpy as np
import pytest

import kilojoule
import kilojoule.symbols
from kilojoule import _math
from kilojoule.display import Calculations
from kilojoule.units import Quantity

SPECIAL = ["I_0", "I_1", "I_2", "K_0", "K_1", "J_0", "J_1", "Y_0", "Y_1",
           "erf", "erfc", "erfinv", "ierfc", "Gamma", "exp1"]


def test_symbols_and_the_package_give_every_special_function():
    for name in SPECIAL:
        assert getattr(kilojoule.symbols, name) is getattr(_math, name)
        assert name in kilojoule.symbols.__all__


def test_gamma_is_still_the_heat_capacity_ratio_column():
    assert kilojoule.symbols.gamma is not _math.Gamma
    assert "gamma" not in _math.__all__


@pytest.mark.parametrize(("name", "x", "expected"), [
    ("erf", 0.5, 0.5204998778130465),
    ("erfc", 0.5, 0.4795001221869535),
    ("erfinv", 0.5204998778130465, 0.5),
    ("ierfc", 0.0, 1 / math.sqrt(math.pi)),
    ("ierfc", 0.5, math.exp(-0.25) / math.sqrt(math.pi) - 0.5 * 0.4795001221869535),
    ("Gamma", 5.0, 24.0),
    ("Gamma", 0.5, math.sqrt(math.pi)),
    ("exp1", 1.0, 0.21938393439552029),
    ("Y_0", 1.0, 0.08825696421567697),
    ("Y_1", 1.0, -0.7812128213002887),
])
def test_values(name, x, expected):
    assert getattr(_math, name)(x) == pytest.approx(expected, rel=1e-12)


def test_a_dimensionless_quantity_or_an_array_works_as_an_argument():
    assert _math.erf(Quantity(0.5, "")) == pytest.approx(0.5204998778130465)
    # a ratio of lengths is dimensionless once it's reduced
    assert _math.erf(Quantity(5, "mm") / Quantity(1, "cm")) == pytest.approx(0.5204998778130465)
    np.testing.assert_allclose(_math.erfc(np.array([0.0, 0.5])), [1.0, 0.4795001221869535])
    np.testing.assert_allclose(_math.ierfc(Quantity([0.0, 0.5], "")),
                               [1 / math.sqrt(math.pi), _math.ierfc(0.5)])


@pytest.mark.parametrize("name", [*SPECIAL, "blackbody_fraction"])
def test_a_quantity_gives_a_quantity_and_a_number_gives_a_number(name):
    import inspect

    function = getattr(_math, name)
    # 0.5, or 3000 μm·K, as a number and as an exact quantity
    x, exact, units = (3000, Quantity(3, "mm*K"), "micrometer*K") if name == "blackbody_fraction" else (
        0.5, Quantity(1, "cm") / Quantity(2, "cm"), "")
    number, of_exact = function(x), function(exact)
    assert not hasattr(number, "units") and not hasattr(function(np.array([x, x])), "units")
    assert of_exact.dimensionless and of_exact.is_exact
    assert of_exact.magnitude == pytest.approx(number, rel=1e-12)
    several = function(Quantity(np.array([x, x]), units))
    assert several.dimensionless and several.magnitude == pytest.approx([number, number], rel=1e-12)
    assert inspect.signature(function).return_annotation == "Quantity | float | np.ndarray"


def test_units_that_cancel_are_converted_before_the_function_is_evaluated():
    m, r_o = Quantity(20, "1/m"), Quantity(50, "mm")
    assert str((m * r_o).units) != "dimensionless"  # 1000 mm/m, which is 1
    assert _math.I_0(m * r_o).magnitude == pytest.approx(1.2660658777520084)
    assert (2 * _math.I_1(m * r_o) / (m * r_o * _math.I_0(m * r_o))).to("").magnitude == pytest.approx(0.8927799)


def test_an_argument_with_dimensions_is_an_error():
    import pint

    with pytest.raises(pint.DimensionalityError):
        _math.erf(Quantity(1, "m"))


def _calc(source, namespace=None):
    namespace = {"Quantity": Quantity, **vars(kilojoule.symbols), **(namespace or {})}
    return Calculations(namespace=namespace, input_string=source)


@pytest.mark.parametrize(("call", "latex"), [
    ("erf(x)", r"\operatorname{erf}\left( x \right)"),
    ("erfinv(x)", r"\operatorname{erf}^{-1}\left( x \right)"),
    ("ierfc(x)", r"\operatorname{ierfc}\left( x \right)"),
    ("Gamma(x)", r"\Gamma\left( x \right)"),
    ("exp1(x)", r"E_{1}\left( x \right)"),
    ("Y_0(x)", r"Y_{0}\left( x \right)"),
])
def test_showcalc_writes_them_as_mathematics_does(call, latex):
    output = _calc(f"y = {call}\n", {"x": Quantity(0.5, "")}).cell_output
    assert " ".join(latex.split()) in " ".join(output.split())


def test_the_solver_solves_an_equation_with_one():
    namespace = {"Quantity": Quantity, **vars(kilojoule.symbols)}
    source = "eta = Unknown('', bounds=(0, 3))\nerfc(eta) == Quantity(0.01, '')\n"
    Calculations(namespace=namespace, input_string=source, solve=True)
    assert float(namespace["eta"]) == pytest.approx(1.8213863677184496, rel=1e-6)
