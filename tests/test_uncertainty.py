"""Uncertainty carried through calculations

A value is the plain number it always was, with its uncertainty beside it. These tests check that the
numbers themselves don't change, that the uncertainties are those the ``uncertainties`` package gives
for the same arithmetic, that a typed number's digits are read, and that the display follows the
settings.
"""

import math
import re
import warnings

import numpy as np
import pytest
from uncertainties import ufloat, umath

import kilojoule as kj
from kilojoule import display, styles
from kilojoule._params import ParameterError, params
from kilojoule._uncertainty import _core, _digits, _infer, _properties, _text
from kilojoule.display import Calculations
from kilojoule.units import Quantity, qty

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits")


@pytest.fixture(autouse=True)
def _defaults():
    params.reset(user_file=False)
    yield
    params.reset(user_file=False)


def u(quantity):
    """A value's uncertainty as a number, in its units"""
    return quantity.uncertainty.magnitude


#: a 95 % interval is this many standard uncertainties to each side
K95 = 1.959964
#: a rounded number's ±, in units of its last digit: K95 times 1/√12 (JCGM 100:2008, F.2.2.1)
ROUNDED = K95/math.sqrt(12)


# ------------------------------------------------------------------ as typed


@pytest.mark.parametrize("value, last_digit", [
    (Quantity(2.5, "m"), 0.1),
    (Quantity(2.50, "m"), 0.01),
    (Quantity(300., "K"), 1.0),
    (Quantity(1.5e3, "Pa"), 100.0),
    (Quantity(-0.25, "m"), 0.01),
    (Quantity(0.0, "m"), 0.1),
    (qty(2.50, "m"), 0.01),
    (Quantity(
        25.00,
        "degC"), 0.01),
    (Quantity(value=2.50, units="m"), 0.01),
    # no decimal point: exact
    (Quantity(300, "K"), 0.0),
    (Quantity(1e-3, "m"), 0.0),
    (Quantity(-7, ""), 0.0),
    # text says as much as a number
    (Quantity("2.50 m"), 0.01),
    (Quantity("300 K"), 0.0),
])
def test_a_typed_number_is_uncertain_by_what_rounding_it_loses(value, last_digit):
    assert u(value) == pytest.approx(ROUNDED*last_digit)
    assert value.is_exact == (last_digit == 0)


def test_only_a_number_written_out_has_digits():
    x = 2.5
    assert Quantity(x, "m").is_exact  # a name
    assert Quantity(2.5*2, "m").is_exact  # an expression
    assert Quantity(1/3, "").is_exact
    assert Quantity(np.linspace(0.0, 1.0, 5), "m").is_exact
    assert 2.5*kj.ureg.m == Quantity(2.5, "m") and (2.5*kj.ureg.m).is_exact  # no Quantity(...) call


@pytest.mark.usefixtures("whole_last_digit")
def test_each_number_of_a_list_has_its_own():
    lengths = Quantity([1.0, 2.50, 3], "m")
    assert u(lengths) == pytest.approx([0.1, 0.01, 0.0])
    assert u(Quantity(np.array([1.5, 2.25]), "s")) == pytest.approx([0.1, 0.01])
    assert np.allclose(u(Quantity([[1.0, 2.00], [3, 4.5]], "m")), [[0.1, 0.01], [0.0, 0.1]])
    # each its own: the difference of two has both
    assert u(lengths[1] - lengths[0]) == pytest.approx(math.hypot(0.1, 0.01))
    assert u(lengths - lengths) == pytest.approx([0, 0, 0])


def test_the_values_are_the_same_numbers():
    typed, exact = Quantity(2.50, "m"), Quantity(2.50, "m", exact=True)
    assert typed.magnitude == exact.magnitude == 2.5 and type(typed.magnitude) is float
    area = typed*Quantity(0.30, "m")
    assert area.magnitude == 2.5*0.3 and type(area.magnitude) is float
    assert typed == exact and hash(typed) == hash(exact)
    assert float(typed/Quantity(1.0, "m")) == 2.5


def test_given_explicitly():
    assert u(Quantity(2.5, "m", uncertainty=0.3)) == pytest.approx(0.3)
    assert u(Quantity(2.5, "m", uncertainty="2 %")) == pytest.approx(0.05)
    assert u(Quantity(2.5, "m", uncertainty="5 mm")) == pytest.approx(0.005)
    assert u(Quantity(2.5, "m", uncertainty=Quantity(5, "mm"))) == pytest.approx(0.005)
    assert u(Quantity(300, "K", uncertainty=2)) == 2
    assert Quantity(2.5, "m", uncertainty=0).is_exact
    assert Quantity(2.5, "m", exact=True).is_exact
    assert Quantity(2.5, "m").exact().is_exact and Quantity(2.5, "m").exact() == Quantity(2.5, "m")
    # a temperature's is a difference
    T = Quantity(25.0, "degC", uncertainty=Quantity(0.5, "K"))
    assert u(T) == pytest.approx(0.5) and T.uncertainty.units == kj.ureg.delta_degC
    assert u(T.to("K")) == pytest.approx(0.5) and u(T.to("degF")) == pytest.approx(0.9)
    with pytest.raises(TypeError, match="exact or has an uncertainty"):
        Quantity(2.5, "m", uncertainty=0.1, exact=True)
    with pytest.raises(ValueError, match="negative"):
        Quantity(2.5, "m", uncertainty=-0.1)


@pytest.mark.parametrize("text, value, size", [
    ("2.5 ± 0.2 m", 2.5, 0.2),
    ("2.5 +/- 0.2 m", 2.5, 0.2),
    ("(2.5 ± 0.2) m", 2.5, 0.2),
    ("2.50(5) m", 2.5, K95*0.05),  # a standard uncertainty; pint reads it as 2.5 ± 0.5
    ("1.234(12)e3 m", 1234.0, K95*12.0),
    ("300(2) K", 300, K95*2),
    ("-1.50(5) m", -1.5, K95*0.05),
    ("2.5 m ± 2 %", 2.5, 0.05),
    ("2.5 m ± 5 mm", 2.5, 0.005),
])
def test_written_as_text(text, value, size):
    found = Quantity(text)
    assert found.magnitude == pytest.approx(value) and u(found) == pytest.approx(size)
    assert not hasattr(found.magnitude, "std_dev")  # not a number of the uncertainties package


def test_the_uncertainties_packages_numbers_are_taken():
    # theirs are standard uncertainties, and a ± here is a 95 % interval
    assert u(Quantity(ufloat(2.5, 0.3), "m")) == pytest.approx(K95*0.3)
    measured = Quantity(20.0, "mph").plus_minus(2.5)
    assert type(measured.magnitude) is float and u(measured) == pytest.approx(2.5)
    assert u(Quantity(20.0, "mph").plus_minus(0.1, relative=True)) == pytest.approx(2.0)
    assert u(Quantity(20.0, "mph").plus_minus("10 %")) == pytest.approx(2.0)


def test_a_standard_uncertainty_becomes_a_95_percent_interval():
    given = Quantity(2.5, "m", standard_uncertainty=0.1)
    assert u(given) == pytest.approx(K95*0.1)
    assert given.standard_uncertainty.magnitude == pytest.approx(0.1) and given.standard_uncertainty.units == given.units
    assert u(Quantity(2.5, "m", standard_uncertainty=Quantity(5, "cm"))) == pytest.approx(K95*0.05)
    assert u(Quantity([1.0, 2.0], "m", standard_uncertainty=[0.1, 0.2])) == pytest.approx([K95*0.1, K95*0.2])
    assert u(Quantity(20.0, "mph").plus_minus(0.5, standard=True)) == pytest.approx(K95*0.5)
    assert u(Quantity(20.0, "mph").plus_minus("10 %", standard=True)) == pytest.approx(K95*2.0)
    # one given as it is reads back as a standard uncertainty too, through a calculation
    area = Quantity(2.5, "m", uncertainty=0.1)*Quantity(2, "m")
    assert area.standard_uncertainty.magnitude == pytest.approx(0.2/K95)
    assert Quantity(2, "m").standard_uncertainty.magnitude == 0
    with pytest.raises(TypeError, match="standard_uncertainty"):
        Quantity(2.5, "m", uncertainty=0.1, standard_uncertainty=0.1)
    # another level is another number of standard uncertainties
    with params.context(uncertainty={"level": 0.99}):
        assert u(Quantity(2.5, "m", standard_uncertainty=0.1)) == pytest.approx(0.25758, rel=1e-4)
        assert u(Quantity("2.5(1) m")) == pytest.approx(0.25758, rel=1e-4)
        assert u(Quantity("2.5 ± 0.1 m")) == 0.1  # a ± is what it says


def test_digits_in_parentheses_are_a_standard_uncertainty():
    # the Newtonian constant of gravitation as CODATA publishes it
    G = Quantity("6.67430(15)e-11 m^3/kg/s^2")
    assert G.standard_uncertainty.magnitude == pytest.approx(0.00015e-11, rel=1e-9)
    assert u(G) == pytest.approx(K95*0.00015e-11)
    T = Quantity("25.0(5) degC")
    assert T.standard_uncertainty.magnitude == pytest.approx(0.5) and T.uncertainty.units == kj.ureg.delta_degC
    # one given beside the text is used in its place, for what it says it is
    assert u(Quantity("2.50(5) m", uncertainty=0.03)) == 0.03
    assert u(Quantity("2.50 ± 0.05 m", standard_uncertainty=0.03)) == pytest.approx(K95*0.03)
    assert Quantity("2.50(5) m", exact=True).is_exact


def test_typed_is_a_setting():
    assert params["uncertainty.typed"] == "GUM"
    with params.context(uncertainty={"typed": "last digit"}):
        assert u(Quantity(2.5, "m")) == pytest.approx(0.1) and u(Quantity("300. K")) == pytest.approx(1)
    with params.context(uncertainty={"typed": "half digit"}):
        assert u(Quantity(2.5, "m")) == pytest.approx(0.05)
    with params.context(uncertainty={"typed": "GUM"}):
        assert Quantity(2.5, "m").standard_uncertainty.magnitude == pytest.approx(0.1/math.sqrt(12))
        assert u(Quantity("300. K")) == pytest.approx(ROUNDED)
        assert u(Quantity([1.0, 2.25], "m")) == pytest.approx([0.1*ROUNDED, 0.01*ROUNDED])
        assert Quantity(300, "K").is_exact and u(Quantity(2.5, "m", uncertainty=0.1)) == pytest.approx(0.1)
    with params.context(uncertainty={"typed": "exact"}):
        assert Quantity(2.5, "m").is_exact
        assert u(Quantity(2.5, "m", uncertainty=0.1)) == pytest.approx(0.1)  # one given still counts
    with params.context(uncertainty={"track": False}):
        assert Quantity(2.5, "m", uncertainty=0.1).is_exact
        assert (Quantity(2.5, "m")*2).is_exact
    with pytest.raises(ParameterError):
        params["uncertainty.typed"] = "both"


def test_the_place_of_a_typed_numbers_last_digit():
    assert [_infer.place(text) for text in ("2.50", "300.", "1.5e3", "1e-3", "300", ".5", "-0.25", "1_000.0")] == [
        -2, 0, 2, None, None, -1, -2, -1]
    assert _text.leading_number("2.50 m/s") == "2.50" and _text.leading_number("2*3 m") is None


# ----------------------------------------------------------------- arithmetic

A, B, C = (Quantity(2.5, "m", uncertainty=0.3), Quantity(4.0, "m", uncertainty=0.2),
           Quantity(1.5, "s", uncertainty=0.1))
UA, UB, UC = ufloat(2.5, 0.3), ufloat(4.0, 0.2), ufloat(1.5, 0.1)


@pytest.mark.parametrize("name, mine, theirs", [
    ("a+b", A + B, UA + UB), ("a-b", A - B, UA - UB), ("a*b", A*B, UA*UB), ("a/b", A/B, UA/UB),
    ("a-a", A - A, UA - UA), ("a/a", A/A, UA/UA), ("a*a", A*A, UA*UA), ("a**2", A**2, UA**2),
    ("a**0.5", A**0.5, UA**0.5), ("2*a", 2*A, 2*UA), ("a/2", A/2, UA/2), ("1/a", 1/A, 1/UA),
    ("(a+b)/c", (A + B)/C, (UA + UB)/UC), ("a*b/(a+b)", A*B/(A + B), UA*UB/(UA + UB)),
    ("-a", -A, -UA), ("a**(b/a)", A**(B/A), UA**(UB/UA)), ("(a-b)*(a+b)", (A - B)*(A + B), (UA - UB)*(UA + UB)),
    ("a+a+a-3a", A + A + A - 3*A, UA + UA + UA - 3*UA), ("mm", A.to("mm") + B, 1000*UA + 1000*UB),
])
def test_arithmetic_is_as_the_uncertainties_package_has_it(name, mine, theirs):
    assert float(mine.magnitude) == pytest.approx(theirs.nominal_value, rel=1e-12, abs=1e-12)
    assert float(u(mine)) == pytest.approx(theirs.std_dev, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name, mine, theirs", [
    ("sqrt", np.sqrt(A*B), umath.sqrt(UA*UB)), ("exp", np.exp(A/B), umath.exp(UA/UB)),
    ("log", np.log(B/A), umath.log(UB/UA)), ("sin", np.sin(A/B), umath.sin(UA/UB)),
    ("2**x", 2**(A/B), 2**(UA/UB)), ("erf", kj.erf(A/B), umath.erf(UA/UB)),
])
def test_other_functions_go_by_sequential_perturbation(name, mine, theirs):
    # f(x + u) and f(x - u): the same to first order, and a little different where f curves
    assert float(mine.magnitude) == pytest.approx(theirs.nominal_value, rel=1e-12)
    assert float(u(mine)) == pytest.approx(theirs.std_dev, rel=2e-2)


def test_in_place():
    x = Quantity(2.5, "m", uncertainty=0.3)
    x += Quantity(4.0, "m", uncertainty=0.2)
    assert u(x) == pytest.approx(math.hypot(0.3, 0.2))
    x *= 2
    assert u(x) == pytest.approx(2*math.hypot(0.3, 0.2))
    x /= Quantity(2.0, "s", exact=True)
    assert u(x) == pytest.approx(math.hypot(0.3, 0.2))
    y = Quantity(4.0, "m", uncertainty=0.2)
    y **= 2
    assert u(y) == pytest.approx(1.6)


@pytest.mark.usefixtures("whole_last_digit")
def test_temperatures():
    T_1, T_2 = Quantity(25.0, "degC"), Quantity(80.0, "degC")
    assert u(T_2 - T_1) == pytest.approx(math.hypot(0.1, 0.1))
    assert u(T_1.to("K")*2) == pytest.approx(0.2)
    assert u(T_1 + Quantity(5.0, "delta_degC")) == pytest.approx(math.hypot(0.1, 0.1))
    assert T_1.relative_uncertainty == pytest.approx(0.1/298.15)  # of the absolute temperature


def test_what_two_values_share_is_known():
    x = Quantity(10.0, "m", uncertainty=1.0)
    y = 3*x
    assert u(y - 2*x) == pytest.approx(1.0) and (y - 3*x).is_exact
    assert (x/x).is_exact and (x - x).is_exact
    copy = Quantity(x)
    assert (copy - x).is_exact  # the same value, not another as uncertain
    assert u(Quantity(x, "cm")) == pytest.approx(100.0) and (Quantity(x, "cm") - x).is_exact


@pytest.mark.usefixtures("whole_last_digit")
def test_arrays_and_numpy():
    x = Quantity([1.0, 2.0, 3.0], "m")
    a = Quantity(2.5, "m", uncertainty=0.3)
    assert u(x[1]) == pytest.approx(0.1) and u(x*2) == pytest.approx([0.2]*3)
    assert u(x[1:] - x[:-1]) == pytest.approx([math.hypot(0.1, 0.1)]*2)
    assert float(u(np.sum(x))) == pytest.approx(0.1*math.sqrt(3))
    assert float(u(x.sum())) == pytest.approx(0.1*math.sqrt(3))
    assert float(u(np.mean(x))) == pytest.approx(0.1/math.sqrt(3))
    assert float(u(x.mean() - x[0])) == pytest.approx(0.1*math.sqrt(6)/3)
    assert u(np.cumsum(x)) == pytest.approx([0.1, 0.1*math.sqrt(2), 0.1*math.sqrt(3)])
    assert u(np.concatenate([x, x])) == pytest.approx([0.1]*6)
    assert u(x*a) == pytest.approx([math.hypot(0.1*2.5, 1*0.3), math.hypot(0.1*2.5, 2*0.3), math.hypot(0.1*2.5, 3*0.3)])
    assert float(u(np.sum(x*a))) == pytest.approx(math.hypot(0.1*2.5*math.sqrt(3), 6*0.3))
    assert u(np.linspace(1, 3, 3)*a) == pytest.approx([0.3, 0.6, 0.9])
    assert u([1, 2]*a) == pytest.approx([0.3, 0.6])
    assert [float(u(element)) for element in x] == pytest.approx([0.1]*3)
    z = Quantity(np.zeros(3), "m")
    z[1] = a
    z[2] = Quantity(1.0, "mm")
    assert u(z) == pytest.approx([0, 0.3, 1e-4])
    assert np.argmax(x*a) == 2 and bool(np.all(x*a > Quantity(0, "m^2")))
    with pytest.raises(TypeError):
        iter(a)  # not an array, so not iterable: matplotlib asks this way


def test_many_values_of_an_array_are_sampled():
    data = Quantity(np.ones(5000), "m", uncertainty=0.1)
    total = np.sum(data)
    assert float(u(total)) == pytest.approx(0.1*math.sqrt(5000), rel=0.15)


def test_propagate_for_a_function_of_ones_own():
    def stripped(x, n):
        return float(x.to("m").magnitude)**n

    x = Quantity(2.0, "m", uncertainty=0.1)
    assert not hasattr(stripped(x, 3), "uncertainty")
    cubed = kj.propagate(stripped)(x, 3)
    assert float(cubed.magnitude) == 8.0 and float(u(cubed)) == pytest.approx(3*4*0.1, rel=1e-2)
    assert kj.propagate(stripped)(x.exact(), 3) == 8.0  # nothing uncertain: as the function gives it

    @kj.propagate
    def both(x):
        return x.magnitude**2, {"half": x.magnitude/2}

    square, more = both(x)
    assert float(u(square)) == pytest.approx(0.4, rel=1e-2) and float(u(more["half"])) == pytest.approx(0.05)


def test_a_value_out_of_a_functions_range_on_one_side_uses_the_other():
    x = Quantity(0.05, "", uncertainty=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        root = np.sqrt(x)  # sqrt(-0.05) isn't a number
    assert float(u(root)) == pytest.approx(math.sqrt(0.15) - math.sqrt(0.05))


@pytest.mark.usefixtures("whole_last_digit")
def test_a_budget_names_the_causes():
    L = Quantity(2.50, "m")
    k = Quantity(0.6, "W/m/K")
    R = L/k
    budget = R.uncertainty_budget()
    assert [row[0] for row in budget] == ["k", "L"]
    assert sum(row[2] for row in budget) == pytest.approx(1.0)
    assert budget[0][1] == pytest.approx(2.5/0.6**2*0.1) and "last digit" in budget[0][3]
    assert "| k |" in budget._repr_markdown_()
    assert list(Quantity(3, "m").uncertainty_budget()) == []


def test_speed_of_an_exact_value_is_untouched():
    # nothing is followed for values with no uncertainty: pint's own code runs
    a, b = Quantity(2.5, "m", exact=True), Quantity(4.0, "m", exact=True)
    assert "_spread" not in (a*b + a*a).__dict__
    with _core.untracked():
        assert (Quantity(2.5, "m", uncertainty=0.1)*2).is_exact


# -------------------------------------------------------------------- display


def _latex(source, namespace=None, **options):
    namespace = {"Quantity": Quantity, "np": np, "kj": kj, **(namespace or {})}
    output = Calculations(namespace=namespace, input_string=source, return_latex=True, **options).cell_output
    return output, namespace


@pytest.mark.parametrize("value, size, one, two", [
    (2.5, 0.1, ("2.5", "0.1", None), ("2.50", "0.10", None)),
    (1.25, 0.25, ("1.3", "0.3", None), ("1.25", "0.25", None)),  # halves round up, as on paper
    (300.0, 1.0, ("300", "1", None), ("300.0", "1.0", None)),
    (1500.0, 100.0, ("1.5", "0.1", 3), ("1.50", "0.10", 3)),
    (228020.0, 300.0, ("2.280", "0.003", 5), ("2.2802", "0.0030", 5)),
    (9.96, 0.1, ("10.0", "0.1", None), ("9.96", "0.10", None)),
    (0.03, 0.5, ("0.0", "0.5", None), ("0.03", "0.50", None)),
    (1.234e-6, 2e-8, ("1.23", "0.02", -6), ("1.234", "0.020", -6)),
    (3.14159, 0.097, ("3.1", "0.1", None), ("3.142", "0.097", None)),
])
def test_a_value_is_rounded_where_its_uncertainty_is(value, size, one, two):
    assert _digits.rounded(value, size, 1) == one
    assert _digits.rounded(value, size, 2) == two


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_digits_follow_the_uncertainty_shown_or_not():
    source = 'L = Quantity(2.50, "m")\nW = Quantity(0.5, "m")\nn = Quantity(3, "")\nA = L*W\nB = A/n'
    output, _ = _latex(source)
    assert r"L &=  2.50\ \mathrm{m}" in output and r"&= 1.25\ \mathrm{m}^{2}" in output
    assert r"&= 0.417\ \mathrm{m}^{2}" in output and r"\pm" not in output
    with params.context(display={"show": "SNru"}, styles={"uncertainty": None}):
        output, _ = _latex(source)
    assert r"L &=  \left(2.50 \pm 0.01\right)\ \mathrm{m}" in output
    assert r"&=  2.50\ \mathrm{m}  \cdot  0.5\ \mathrm{m}" in output  # substituted values: no ±
    assert r"&= \left(1.25 \pm 0.25\right)\ \mathrm{m}^{2}" in output
    with params.context(display={"show": "SNuru"}, styles={"uncertainty": None}):
        output, _ = _latex(source)
    assert r"\left(2.50 \pm 0.01\right)\ \mathrm{m}  \cdot  \left(0.5 \pm 0.1\right)\ \mathrm{m}" in output
    with params.context(display={"show": "SNru", "uncertainty_form": "relative"}, styles={"uncertainty": None}):
        output, _ = _latex(source)
    assert r"L &=  2.50\ \mathrm{m} \pm 0.40\,\%" in output and r"&= 1.25\ \mathrm{m}^{2} \pm 20\,\%" in output


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_a_number_of_figures_overrides():
    source = 'L = Quantity(2.50, "m")\nW = Quantity(0.5, "m")\nA = L*W/3'
    with params.context(display={"significant_figures": 4}):
        output, _ = _latex(source)
    assert r"&= 0.4167\ \mathrm{m}^{2}" in output
    output, _ = _latex(source + " #[sigfigs=2]")
    assert r"&= 0.42\ \mathrm{m}^{2}" in output and r"L &=  2.50\ \mathrm{m}" in output
    with params.context(display={"significant_figures": 4}):
        output, _ = _latex(source + " #[sigfigs=auto]")
    assert r"&= 0.417\ \mathrm{m}^{2}" in output


@pytest.mark.parametrize("number, place, parts", [
    ("442.46", 2, ("4", "42.46")), ("442.46", 0, ("442", ".46")), ("442.46", -1, ("442.4", "6")),
    ("-0.0423", -2, ("-0.04", "23")), ("442", 3, ("", "442")), ("-9.96", 1, ("-", "9.96")), ("2.5", -3, ("2.5", "")),
])
def test_a_number_is_cut_after_its_last_certain_digit(number, place, parts):
    assert _digits.split(number, place) == parts


def test_a_number_that_was_entered_keeps_its_digits():
    """A typed number's ± comes from its digits alone: a second digit of it, 2.500 ± 0.057, says nothing"""
    hidden = {"uncertainty": "hide"}
    typed, given = Quantity(2.5, "m"), Quantity(300.0, "K", uncertainty=2)
    assert str(typed) == "(2.50 ± 0.06) m" and str(given) == "(300 ± 2) K"
    assert str(Quantity(2.5, "m", uncertainty=0.25)) == "(2.50 ± 0.25) m"
    assert str(typed*Quantity(1.25, "m")) == "(3.125 ± 0.072) m²"
    with params.context(display=hidden):
        assert str(typed) == "2.5 m" and str(given) == "300 K"  # as typed, where nothing says how uncertain it is
    with params.context(uncertainty={"typed": "last digit"}):
        typed = Quantity(2.5, "m")
        assert str(typed) == "(2.5 ± 0.1) m"
        with params.context(display=hidden):
            assert str(typed) == "2.5 m"
        assert str(typed*Quantity(1.25, "m")) == "(3.13 ± 0.13) m²"


@pytest.mark.parametrize("number, inputs, correlation, exponent, zones", [
    ("114.86", -1, 1, 0, ("1", "14", ".86")), ("114.86", -1, None, 0, ("114", "", ".86")),
    ("1.1486", -1, 1, 2, ("1", ".14", "86")), ("114.86", 1, -1, 0, ("1", "", "14.86")),
    ("-114.86", -1, 1, 0, ("-1", "14", ".86")), ("287.70", None, 1, 0, ("2", "87.70", "")),
    ("0.05", 0, None, 0, ("", "", "0.05")), ("nan", 0, None, 0, ("nan", "", "")),
])
def test_a_number_is_cut_where_each_uncertainty_starts(number, inputs, correlation, exponent, zones):
    assert _digits.zones(number, inputs, correlation, exponent) == zones


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_the_uncertain_digits_can_have_a_style():
    q = Quantity(442.46, "W", uncertainty=11)
    shown = display.numeric_to_string
    assert shown(q) == r"442\ \mathrm{W}"
    with params.context(styles={"uncertain_digits": {"color": "gray"}}):
        assert shown(q) == r"4{\color{gray}{42}}\ \mathrm{W}"
        # an exact value, and a whole number, have none
        assert shown(Quantity(1/3, "m")) == r"0.33333\ \mathrm{m}" and shown(Quantity(80, "degC")).startswith("80\\")
    with params.context(display={"significant_figures": 5}):
        assert shown(q) == r"442.46\ \mathrm{W}"
        with params.context(styles={"uncertain_digits": {"color": "gray"}}):
            assert shown(q) == r"4{\color{gray}{42.46}}\ \mathrm{W}"
            assert shown(Quantity(101325.0, "Pa", uncertainty=300)) == (
                r"1.01{\color{gray}{33}}\times 10^{5}\ \mathrm{Pa}")
            assert shown(Quantity([1.0, 2.2512], "m", uncertainty=0.1)) == (
                r"\begin{pmatrix}1{\color{gray}{.0}} & 2{\color{gray}{.2512}}\end{pmatrix}\ \mathrm{m}")


@pytest.mark.usefixtures("whole_last_digit")
def test_what_solving_leaves_of_a_cancelled_term_isnt_an_uncertainty():
    # T_2 depends on c_p as it was solved for, and c_p*(T_2 - T_1) doesn't, to about eleven digits
    namespace = {"T_1": Quantity(300, "K"), "c_p": Quantity(1.005, "kJ/kg/K")}
    _, namespace = _latex("q = c_p*(T_2 - T_1)\nq == Quantity(50, 'kJ/kg')\nq_again = c_p*(T_2 - T_1)", namespace, solve=True)
    assert namespace["T_2"].uncertainty.magnitude > 0.04
    assert namespace["q_again"].is_exact


@pytest.mark.usefixtures("whole_last_digit")
@pytest.mark.parametrize("marker", ["", "  #[solve=numeric]"])
def test_a_balance_of_several_terms_is_exact_when_its_total_is(marker):
    from kilojoule._showcalc.unknowns import Unknown

    # most of A's change cancels in the first term, and the rest with the second
    source = ('T_s = Unknown("K")\n'
              f'Q == h*A*(T_s - T_inf) + eps*sigma*A*(T_s**4 - T_inf**4){marker}\n'
              'Q_again = h*A*(T_s - T_inf) + eps*sigma*A*(T_s**4 - T_inf**4)\n')
    namespace = {"Unknown": Unknown, "Q": Quantity(500, "W"), "h": Quantity(10.0, "W/m^2/K"),
                 "A": Quantity(1.0, "m^2"), "T_inf": Quantity(300.0, "K"), "eps": Quantity(0.80, ""),
                 "sigma": Quantity(5.67e-8, "W/m^2/K^4")}
    output, n = _latex(source, namespace, solve=True)
    assert float(u(n["T_s"])) > 3
    assert n["Q_again"].is_exact
    assert "500.00" not in output


def test_an_unknown_of_two_equations_has_none_of_what_cancels_in_it():
    from kilojoule._showcalc.unknowns import Unknown

    source = ("Q_1 = Unknown('W')\nT_x = Unknown('degC')\n"
              "Q_1 + UA*(T_x - T_inf) == Quantity(800, 'W')\nQ_1 - UA*(T_x - T_inf) == Quantity(200, 'W')\n")
    namespace = {"UA": Quantity(10.5, "W/K"), "T_inf": Quantity(21.0, "degC"), "Unknown": Unknown}
    _, n = _latex(source, namespace, solve=True)
    assert float(n["Q_1"].magnitude) == pytest.approx(500)
    assert n["Q_1"].is_exact  # half of 800 + 200, whatever UA and T_inf are
    assert n["T_x"].uncertainty.magnitude > 0.1


def test_a_table_colors_the_same_digits():
    kj.setup("thermo", units="kSI", T="K", quiet=True, display={"digit_style": "plain"})
    kj.T[1] = Quantity(300.0, "K", exact=True)
    kj.T[2] = Quantity(451.37, "K", uncertainty=3)
    with params.context(display={"significant_figures": 5}):
        assert "<td>451.4</td>" in kj.states.display(show=False)
        with params.context(styles={"uncertain_digits": {"color": "gray"}}):
            table = kj.states.display(show=False)
            assert '<td>45<span style="color: gray">1.4</span></td>' in table and "<td>300.0</td>" in table
            from kilojoule.export._pdf import html_table_to_latex

            assert r"45{\color{gray}1.4}" in html_table_to_latex(table)  # and in a PDF
            assert "451.4" in str(kj.states.to_pandas(formatted=True))
    kj.setup("thermo", quiet=True)


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_a_marker_says_for_one_line():
    source = ('L = Quantity(2.50, "m") #[show=snru]\n'
              'W = Quantity(0.5, "m") #[uncertainty=relative]\n'
              'A = L*W #[show=snuru uncertainty=relative]\n'
              'B = 2*A\n')
    with params.context(styles={"uncertainty": None}):
        output, _ = _latex(source)
    assert r"L &=  \left(2.50 \pm 0.01\right)\ \mathrm{m}" in output
    assert r"W &=  0.5\ \mathrm{m} \pm 20\,\%" in output
    assert r"2.50\ \mathrm{m} \pm 0.40\,\%  \cdot  0.5\ \mathrm{m} \pm 20\,\%" in output
    assert r"&= 2.50\ \mathrm{m}^{2}" in output and output.count(r"\pm") == 5
    with params.context(display={"show": "SNuru"}):
        output, _ = _latex('L = Quantity(2.50, "m") #[show=snr]')
    assert r"\pm" not in output


@pytest.mark.usefixtures("whole_last_digit")
def test_the_letters_put_the_uncertainty_on_the_terms_the_result_or_both():
    source = 'L = Quantity(2.50, "m") #[show=sr]\nW = Quantity(0.5, "m") #[show=sr]\nA = L*W #[show={}]\n'
    with params.context(styles={"uncertainty": None}):
        terms = _latex(source.format("snur"))[0]
        result = _latex(source.format("snru"))[0]
        both = _latex(source.format("snuru"))[0]
        neither = _latex(source.format("snr"))[0]
    substituted = r"\left(2.50 \pm 0.01\right)\ \mathrm{m}  \cdot  \left(0.5 \pm 0.1\right)\ \mathrm{m}"
    assert substituted in terms and r"&= 1.25\ \mathrm{m}^{2}" in terms
    assert substituted not in result and r"\left(1.25 \pm 0.25\right)\ \mathrm{m}^{2}" in result
    assert substituted in both and r"\left(1.25 \pm 0.25\right)\ \mathrm{m}^{2}" in both
    assert r"\pm" not in neither


def test_a_marker_kilojoule_cant_read_says_so():
    from kilojoule._markers import marker_problem, parse_marker

    assert parse_marker("[uncertainty=sometimes]") is None
    assert "takes hide, or any of terms, result and details" in marker_problem("[uncertainty=sometimes]")
    assert "takes hide, or any of terms, result and details" in marker_problem("[uncertainty=none]")
    assert "contradict" in marker_problem("[uncertainty=hide,result]")
    marker = parse_marker("[show=snuru uncertainty=relative sigfigs=4]")
    assert (marker.uncertainty, marker.uncertainty_form, marker.sigfigs) == (("terms", "result"), "relative", 4)
    assert "repeats" in marker_problem("[uncertainty=relative uncertainty=absolute]")
    assert "1 to 15 or auto" in marker_problem("[sigfigs=0]") and parse_marker("[sigfigs=auto]").sigfigs == "auto"


@pytest.mark.usefixtures("whole_last_digit")
def test_the_uncertainty_has_a_style_of_its_own():
    assert styles.style("uncertainty") == styles.Style(color="gray", size="small")
    L = Quantity(2.50, "m")
    with params.context(display={"show": "SNru"}):
        # a styled ± has its spaces written: TeX leaves them out in a smaller size, and at a group's start
        assert display.numeric_to_string(L) == r"\left(2.50\,{\color{gray}{{\scriptstyle \pm\,0.01}}}\right)\ \mathrm{m}"
        params["styles.uncertainty"] = None  # as the value is set
        assert display.numeric_to_string(L) == r"\left(2.50 \pm 0.01\right)\ \mathrm{m}"
        params["styles.uncertainty"] = {"size": "smaller"}
        assert display.numeric_to_string(L) == r"\left(2.50\,{\scriptscriptstyle \pm\,0.01}\right)\ \mathrm{m}"
        params["styles.uncertainty"] = styles.Style(color="blue")
        assert r"2.50\:{\color{blue}{\pm\:0.01}}" in display.numeric_to_string(L)
        params["display.uncertainty_form"] = "relative"
        assert display.numeric_to_string(L) == r"2.50\ \mathrm{m}\ {\color{blue}{\pm\:0.40\,\%}}"
    with pytest.raises(ParameterError, match="size"):
        params["styles.uncertainty"] = {"size": "huge"}


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_powers_of_ten_temperatures_and_arrays():
    with params.context(display={"show": "SNru"}, styles={"uncertainty": None}):
        assert display.numeric_to_string(Quantity(101325.0, "Pa", uncertainty=300)) == (
            r"\left(1.013 \pm 0.003\right)\times 10^{5}\ \mathrm{Pa}")
        assert display.numeric_to_string(Quantity(0.250, "")) == r"0.250 \pm 0.001"
        assert display.numeric_to_string(Quantity([1.0, 2.25], "m")) == (
            r"\begin{pmatrix}1.0 \pm 0.1 & 2.25 \pm 0.01\end{pmatrix}\ \mathrm{m}")
        params["display.uncertainty_form"] = "relative"
        # a percentage of a temperature in °C would mislead: always in its units
        assert display.numeric_to_string(Quantity(25.0, "degC")) == r"\left(25.0 \pm 0.1\right)\ \mathrm{{}^{\circ}C}"
    assert display.numeric_to_string(Quantity(101325.0, "Pa", uncertainty=300)) == r"1.013\times 10^{5}\ \mathrm{Pa}"
    assert display.numeric_to_string(Quantity([1.0, 2.25], "m")) == r"\begin{pmatrix}1.0 & 2.25\end{pmatrix}\ \mathrm{m}"


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_printing_follows_the_settings():
    L = Quantity(2.50, "m")
    assert str(L) == "2.50 m" and str(2*L) == "5.00 m" and str(L.exact()/3) == "0.83333 m"
    assert f"{L:.4f~P}" == "2.5000 m"  # a format of one's own is used as it is
    with params.context(display={"show": "SNru"}):
        assert str(L) == "(2.50 ± 0.01) m" and str(Quantity(25.0, "degC")) == "(25.0 ± 0.1) °C"
    with params.context(display={"show": "SNru", "uncertainty_form": "relative"}):
        assert str(L) == "2.50 m ± 0.40 %"


@pytest.mark.usefixtures("whole_last_digit")
def test_a_cells_digits_are_the_ones_typed():
    # the statement runs from its text and its values are shown from the cell's nodes: both read 2.50
    _, namespace = _latex('L = Quantity(2.50, "m")\nfor i in range(2):\n    y = Quantity(1.250, "m")*L\n')
    assert u(namespace["L"]) == pytest.approx(0.01)
    assert u(namespace["y"]) == pytest.approx(math.hypot(0.001*2.5, 1.25*0.01))


def test_a_table_shows_each_entry_to_its_last_certain_digit():
    kj.setup("thermo", units="kSI", T="K", quiet=True)
    kj.T[1] = Quantity(300.0, "K")
    kj.T[2] = Quantity(451.37, "K", uncertainty=3)
    shown = kj.states.to_pandas(formatted=True) if hasattr(kj.states, "to_pandas") else None
    text = str(shown)
    assert "300.0" in text and "451" in text and "451.4" not in text
    kj.setup("thermo", quiet=True)


# ----------------------------------------------------------------- properties


def test_a_property_has_its_sources_uncertainty():
    water = kj.realfluid.Properties("Water", unit_system="kSI")
    T, p = Quantity(300, "degC"), Quantity(1000, "kPa")
    h = water.h(T=T, p=p)
    assert h.relative_uncertainty == pytest.approx(0.002)  # IAPWS-95's heat capacity
    rho, v = water.rho(T=T, p=p), water.v(T=T, p=p)
    assert rho.relative_uncertainty == pytest.approx(v.relative_uncertainty) and (rho*v).is_exact
    budget = h.uncertainty_budget()
    assert budget[0][0] == "heat capacity of water" and "Wagner" in budget[0][3]
    assert water.T_critical.is_exact and water.phase(T=T, p=p) is not None


def test_two_values_from_one_equation_are_off_the_same_way():
    water = kj.realfluid.Properties("Water", unit_system="kSI")
    p_1, p_2 = Quantity(1000, "kPa"), Quantity(100, "kPa")
    h_1 = water.h(T=Quantity(300, "degC"), p=p_1)
    s_1 = water.s(T=Quantity(300, "degC"), p=p_1)
    h_2 = water.h(p=p_2, s=s_1)
    # the difference is uncertain by the heat capacity's share of itself, not of each enthalpy
    assert (h_1 - h_2).relative_uncertainty == pytest.approx(0.002, rel=1e-3)
    h_fg = water.h(p=p_2, x=1) - water.h(p=p_2, x=0)
    assert h_fg.relative_uncertainty == pytest.approx(0.002, rel=2e-2)
    # found backwards, from a property the equation calculates
    T_2 = water.T(p=p_2, h=h_1.exact())
    assert 0 < float(u(T_2)) < 5


@pytest.mark.usefixtures("whole_last_digit")
def test_a_lookups_inputs_are_perturbed():
    water = kj.realfluid.Properties("Water", unit_system="kSI")
    T, p = Quantity(300.0, "degC"), Quantity(1000., "kPa", uncertainty="1 %")
    with params.context(uncertainty={"properties": False}):
        h = water.h(T=T, p=p)
        above, below = water.h(T=Quantity(300.1, "degC", exact=True), p=p.exact()), water.h(
            T=Quantity(299.9, "degC", exact=True), p=p.exact())
        up, down = water.h(T=T.exact(), p=1.01*p.exact()), water.h(T=T.exact(), p=0.99*p.exact())
        expected = math.hypot((above - below).magnitude/2, (up - down).magnitude/2)
        assert float(u(h)) == pytest.approx(expected, rel=1e-6)
        assert water.h(T=T.exact(), p=p.exact()).is_exact
    assert float(u(water.h(T=T, p=p))) > float(u(h))  # with the source's too


@pytest.mark.usefixtures("whole_last_digit")
def test_a_quality_of_0_or_1_names_a_phase():
    water = kj.realfluid.Properties("Water", unit_system="kSI")
    T = Quantity(45, "degC")
    named = water.v(T=T, x=Quantity(1, ""))
    assert float(u(water.v(T=T, x=Quantity(1.0, "")))) == pytest.approx(float(u(named)))
    assert float(u(water.v(T=T, quality=Quantity(0.0, "")))) == pytest.approx(float(u(water.v(T=T, x=Quantity(0, "")))))
    # any other, and one said to be uncertain, still is
    assert float(u(water.v(T=T, x=Quantity(0.9, "")))) > 1
    assert float(u(water.v(T=T, x=Quantity(1.0, "", uncertainty=0.01)))) > 5*float(u(named))
    # each element of an array on its own
    several = u(water.v(T=T, x=Quantity([0.0, 0.5, 1.0], "")))
    assert several[0] < 1e-5 and several[1] > 1 and several[2] < 0.01
    # in a table of states too, and only for a quality
    states = kj.QuantityTable()
    states[1, "x"], states[2, "x"], states[1, "v"] = Quantity(1.0, ""), Quantity(0.9, ""), Quantity(1.0, "m^3/kg")
    assert states[1, "x"].is_exact and float(u(states[2, "x"])) == pytest.approx(0.1)
    assert float(u(states[1, "v"])) == pytest.approx(0.1)


@pytest.mark.parametrize("keyword", ["rel_hum", "relative_humidity", "phi"])
def test_a_relative_humidity_of_0_or_1_names_a_state(keyword):
    air = kj.humidair.Properties(unit_system="kSI")
    T = Quantity(25, "degC")

    def off(humidity):
        return float(u(air.T_dp(T=T, **{keyword: humidity})))

    named = off(Quantity(1, ""))
    assert off(Quantity(1.0, "")) == pytest.approx(named) and off(Quantity(100.0, "percent")) == pytest.approx(named)
    # any other, and one said to be uncertain, still is
    assert off(Quantity(0.9, "")) > 5*named and off(Quantity(1.0, "", uncertainty=0.01)) > 1.2*named
    # in a table of states too
    states = kj.QuantityTable()
    states.add_property("rel_hum", units="")
    states[1, "rel_hum"], states[2, "rel_hum"] = Quantity(1.0, ""), Quantity(0.9, "")
    assert states[1, "rel_hum"].is_exact and not states[2, "rel_hum"].is_exact


def test_a_plain_quality_has_the_figure_a_quantity_has():
    water = kj.realfluid.Properties("Water", unit_system="kSI")
    T = Quantity(45, "degC")
    for x in (0, 1, 1.0):
        for name in ("density", "specific_enthalpy", "pressure", "dynamic_viscosity"):
            find = getattr(water, name)
            assert float(u(find(T=T, x=x))) == pytest.approx(float(u(find(T=T, x=Quantity(int(x), "")))), rel=1e-9)


def test_a_temperature_and_pressure_at_saturation_do_not_fix_the_state():
    water = kj.realfluid.Properties("Water", unit_system="kSI")
    p = Quantity(10.0, "kPa")  # saturated at 45.8 °C

    def entropy(T, **uncertainty):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s = water.s(T=Quantity(T, "degC", **uncertainty), p=p)
        return s, [str(w.message) for w in caught if issubclass(w.category, kj.UncertaintyWarning)]

    # the uncertainty is that of the phase it's in, not of a jump to the other
    vapor, said = entropy(45.9, uncertainty=0.1)
    assert float(u(vapor)) < 0.03 and vapor.magnitude > 8
    assert "45.9 °C and 10 kPa" in said[0] and "could be vapor or liquid" in said[0] and "the quality" in said[0]
    liquid, said = entropy(45.7, uncertainty=0.1)
    assert float(u(liquid)) < 0.005 and "could be liquid or vapor" in said[0]
    # away from saturation nothing changes, and nothing is said
    for T in (44, 47):
        assert entropy(T, uncertainty=0.1)[1] == []
    several, said = entropy([44, 45.9, 47], uncertainty=0.1)
    assert len(said) == 1 and max(u(several)) < 0.03
    # above the critical temperature there's no saturation
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert float(u(water.s(T=Quantity(400, "degC", uncertainty=1), p=Quantity(25, "MPa", uncertainty=0.1)))) > 0


def test_in_two_phases_the_one_of_temperature_and_pressure_given_fixes_the_other():
    r134a = kj.realfluid.Properties("R134a", unit_system="kSI")
    p, x = Quantity(200, "kPa"), Quantity(0.3344, "", exact=True)
    curve = "vapor pressure of R134a"

    def causes(value):
        return [] if value.is_exact else [row[0] for row in value.uncertainty_budget()]

    # from a pressure, the temperature is as uncertain as the vapor-pressure curve, whatever the second input is
    T = r134a.T(p=p, x=x)
    second = {name: getattr(r134a, name)(p=p, x=x).exact() for name in ("h", "s", "v", "u")}
    for name, value in second.items():
        found = r134a.T(p=p, **{name: value})
        assert float(u(found)) == pytest.approx(float(u(T)), rel=1e-6) and causes(found) == [curve]
        assert (found - T).is_exact  # off the same way, as two values from one curve are
    assert curve in causes(r134a.s(p=p, h=second["h"]))  # and so is another property found from it
    # from a temperature, the pressure is
    T_sat = Quantity(float(T.to("K").magnitude), "K", exact=True)
    p_x = r134a.p(T=T_sat, x=x)
    for name in ("s", "v"):
        found = r134a.p(T=T_sat, **{name: second[name]})
        assert float(u(found)) == pytest.approx(float(u(p_x)), rel=1e-6) and causes(found) == [curve]
    # the given one's own uncertainty reaches the other, by the slope of the curve
    p_given = Quantity(200, "kPa", uncertainty=2)
    slope = (r134a.T(p=Quantity(202, "kPa"), x=x) - r134a.T(p=Quantity(198, "kPa"), x=x)).to("delta_degC").magnitude/4
    for found in (r134a.T(p=p_given, x=x), r134a.T(p=p_given, h=second["h"]), r134a.T(p=p_given, s=second["s"])):
        assert float(u(found)) == pytest.approx(math.hypot(2*slope, float(u(T))), rel=1e-4)
    T_given = Quantity(float(T.to("K").magnitude), "K", uncertainty=0.5)
    for name in ("s", "v"):
        assert float(u(r134a.p(T=T_given, **{name: second[name]}))) == pytest.approx(
            float(u(r134a.p(T=T_given, x=x))), rel=1e-6)
    # only in two phases: a liquid, a vapor, a supercritical fluid and a state on the saturation line that's
    # found from its enthalpy have what the equation's own properties give them
    liquid, vapor = Quantity(150, "kJ/kg", exact=True), Quantity(420, "kJ/kg", exact=True)
    dense = r134a.h(T=Quantity(400, "K"), p=Quantity(5, "MPa")).exact()
    on_the_line = [r134a.h(p=p, x=quality).exact() for quality in (0, 1)]
    for h, at in ((liquid, p), (vapor, p), (dense, Quantity(5, "MPa")), (on_the_line[0], p), (on_the_line[1], p)):
        assert curve not in causes(r134a.T(p=at, h=h)) and curve not in causes(r134a.v(p=at, h=h))
    assert causes(r134a.p(T=Quantity(300, "K"), v=r134a.v(T=Quantity(300, "K"), p=p).exact())) == ["density of R134a"]
    # each state of several on its own
    several = r134a.T(p=p, h=Quantity([150, second["h"].magnitude, 420], "kJ/kg", exact=True))
    assert list(u(several)) == pytest.approx(
        [float(u(r134a.T(p=p, h=liquid))), float(u(T)), float(u(r134a.T(p=p, h=vapor)))], rel=1e-6)
    # a valve's outlet is such a state: its temperature is the saturation temperature at the outlet's pressure
    valve = kj.devices.Valve(r134a)
    valve.inlet(p=Quantity(800, "kPa"), x=0)
    valve.solve(p_out=p)
    assert float(u(valve.T_out)) == pytest.approx(float(u(T)), rel=1e-6)


@pytest.mark.parametrize("level, factor", [(0.6826895, 1/1.959964), (0.99, 2.575829/1.959964)])
def test_a_sources_figure_is_converted_to_another_level(level, factor):
    water, air = kj.realfluid.Properties("water"), kj.idealgas.Properties("Air")
    T, p = Quantity(300, "K"), Quantity(100, "kPa")

    def found():
        return [water.thermal_conductivity(T=T, p=p), water.density(T=T, p=p), water.specific_enthalpy(T=T, p=p),
                water.temperature(p=p, s=Quantity(1, "kJ/kg/K")), air.isobaric_specific_heat(T=T)]

    usual = found()
    with params.context(uncertainty={"level": level}):
        other = found()
        assert [value.magnitude for value in other] == [value.magnitude for value in usual]
        # as good a value as it was, so of the same standard uncertainty
        ratios = [u(new)/u(old) for new, old in zip(other, usual)]
        assert ratios == pytest.approx([factor]*5, rel=1e-3)
        assert "taken as a 95 % interval" in str(other[0].uncertainty_budget())
    assert "taken as" not in str(usual[0].uncertainty_budget())


def test_an_estimate_is_noted_as_one():
    kj.setup("thermo", quiet=True)
    air = kj.idealgas.Properties("Air")
    cp = air.cp(T=Quantity(400, "K"))
    assert cp.relative_uncertainty == pytest.approx(0.01)
    note = cp.uncertainty_budget()[0][3]
    assert note.startswith("kiloJoule's estimate") and "states none" in note
    assert ("air", "heat capacity") in _properties.notes()
    sources = kj.Sources()
    assert "Estimated uncertainties" in sources.markdown() and "kiloJoule's estimate, 1 % for heat capacity" in str(sources)
    # an enthalpy's is of the part that isn't its zero: the enthalpy of formation isn't off by 1 %
    h = air.h(T=Quantity(400, "K"))
    assert float(u(h)) == pytest.approx(0.01*abs((h - air.h(T=Quantity(298.15, "K"))).magnitude), rel=1e-6)
    assert float(u(air.T(h=h.exact()))) == pytest.approx(1.0, rel=0.05)
    kj.setup("thermo", quiet=True)
    assert _properties.notes() == {}  # setup() starts the list again


def test_solids_liquids_and_pairs_of_gases():
    copper = kj.solid.Properties("copper")
    assert copper.k(T=Quantity(300, "K")).relative_uncertainty == pytest.approx(0.03)  # NSRDS-NBS 8, near room temperature
    assert copper.k(T=Quantity(1000, "K")).relative_uncertainty == pytest.approx(0.05)
    assert float(u(copper.emissivity(T=Quantity(600, "K")))) == pytest.approx(0.01)  # ±0.01, in its own units
    batt = kj.solid.Properties("glass fiber batt").k(T=Quantity(300, "K"))
    assert batt.relative_uncertainty == pytest.approx(0.06) and "twice" in batt.uncertainty_budget()[0][3]
    glycol = kj.realfluid.Properties("ethylene glycol")
    assert glycol.mu(T=Quantity(300, "K")).relative_uncertainty == pytest.approx(0.045)
    sodium = kj.realfluid.Properties("sodium")
    assert sodium.rho(T=Quantity(600, "K")).relative_uncertainty == pytest.approx(0.003)
    assert sodium.rho(T=Quantity(900, "K")).relative_uncertainty == pytest.approx(0.004)
    pair = kj.diffusion.Properties("H2O", "air")
    assert 0.01 <= pair.D_AB(T=Quantity(300, "K"), p=Quantity(1, "atm")).relative_uncertainty <= 0.1
    with params.context(uncertainty={"properties": False}):
        assert copper.k(T=Quantity(300, "K")).is_exact


def test_a_gas_above_its_critical_temperature_gets_the_gas_figures():
    # CoolProp calls nitrogen at room conditions supercritical_gas; its source states a figure for the dilute gas
    nitrogen = kj.realfluid.Properties("Nitrogen")
    room = dict(T=Quantity(350, "K"), p=Quantity(1, "atm"))
    viscosity = nitrogen.mu(**room)
    assert viscosity.relative_uncertainty == pytest.approx(0.002)
    assert "0.2 % for viscosity" in viscosity.uncertainty_budget()[0][3]
    # far from dilute, the figure for the whole range
    dense = nitrogen.mu(T=Quantity(350, "K"), p=Quantity(200, "atm"))
    assert dense.relative_uncertainty == pytest.approx(0.08)
    state = _properties._fluid_state(nitrogen, room)
    assert (state["phase"], state["also"]) == ("vapor", "supercritical")


def test_what_the_sources_report_is_well_formed():
    data = _properties.reported()
    assert len(data) > 150
    for key, entry in data.items():
        assert entry["found"] in ("paper", "abstract", "secondary", "none"), key
        assert entry["rows"] or entry["found"] == "none" or entry["note"], key
        for row in entry["rows"]:
            assert row["value"] > 0 and row["unit"], (key, row)
            if row["unit"] == "%":
                assert row["value"] <= 60, (key, row)
            assert row.get("phase") in (None, "liquid", "vapor", "dilute", "supercritical", "critical"), (key, row)
    assert _properties._clauses("3 % at 300 K, 4 % at 500 K, 10 % at 1000 K") == (
        (3.0, True, "at", 0.0, 300.0), (4.0, True, "at", 0.0, 500.0), (10.0, True, "at", 0.0, 1000.0))
    assert _properties._clauses("0.3 % to 700 K, 0.4 % to 1400 K") == (
        (0.3, True, "to", 0.0, 700.0), (0.4, True, "to", 0.0, 1400.0))
    assert _properties._clauses("3 to 5 %") == ((5.0, True, "", 0.0, 0.0),)
    assert _properties._clauses("±0.01 from 50 K to 800 K and ±0.02 from 900 K to 1200 K") == (
        (0.01, False, "from", 50.0, 800.0), (0.02, False, "from", 900.0, 1200.0))


@pytest.mark.parametrize("system, units", [("SI_K", "N/m"), ("English_F", "lbf/ft")])
def test_a_figure_in_units_is_converted_to_the_propertys(system, units):
    # 0.38 mN/m is stated for water at 320 K
    sigma = kj.realfluid.Properties("Water", unit_system=system).sigma(T=Quantity(320, "K"), x=0)
    assert sigma.units == Quantity(1, units).units
    assert sigma.uncertainty.to("mN/m").magnitude == pytest.approx(0.38, rel=1e-3)
    assert sigma.relative_uncertainty == pytest.approx(0.0055, rel=0.02)


def test_an_absolute_figure_for_a_property_in_other_units():
    change = _properties._absolute_change
    density = _properties.Stated(2.0, "", absolute=True, unit="kg/m^3")
    assert change(density, 1, Quantity(1000, "kg/m^3")) == 2
    assert change(density, 1, Quantity(1, "g/cm^3")) == pytest.approx(0.002)
    assert change(density, -1, Quantity(0.001, "m^3/kg")) == pytest.approx(-2e-6)
    assert change(density, 1, Quantity(1, "W/m/K")) is None
    degrees = _properties.Stated(0.1, "", absolute=True, unit="K")
    assert change(degrees, 1, Quantity(20, "degC")) == pytest.approx(0.1)
    assert change(degrees, 1, Quantity(np.array([68, 70]), "degF")) == pytest.approx([0.18, 0.18])
    assert change(_properties.Stated(0.05, "", absolute=True), 1, Quantity(0.8, "")) == 0.05



def test_the_page_that_lists_the_data_is_current():
    """docs/uncertainty-data.md is written from the data: tools/build_uncertainty_docs.py"""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "tools" / "build_uncertainty_docs.py"
    spec = importlib.util.spec_from_file_location("build_uncertainty_docs", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.main(["--check"]) == 0


# ----------------------------------------------------- formulas and the solver


@pytest.mark.usefixtures("whole_last_digit")
def test_a_formula_carries_it_and_so_does_a_root():
    params["uncertainty.correlations"] = "off"  # its inputs' only; tests/test_correlation_uncertainty.py has its own
    formula = kj.formulas.get("heat_transfer.dittus_boelter")
    Re, Pr = Quantity(5.0e4, ""), Quantity(0.70, "")
    Nu = formula(Re_D=Re, Pr=Pr, process="heating")
    expected = math.hypot(0.8*0.1e4/5.0e4, 0.4*0.01/0.70)
    assert Nu.relative_uncertainty == pytest.approx(expected, rel=1e-2)
    back = formula.evaluate("Re_D", Nu_D=Nu.exact(), Pr=Pr, process="heating")  # found numerically
    assert float(back.magnitude) == pytest.approx(5.0e4) and back.relative_uncertainty == pytest.approx(
        0.4/0.8*0.01/0.70, rel=1e-2)
    assert formula(Re_D=Re.exact(), Pr=Pr.exact(), process="heating").is_exact


def test_a_value_nudged_for_the_uncertainty_isnt_reported_out_of_range(restore_formula_library):
    # Pr = 0.62 ± 0.05 is within the formula's range (Pr >= 0.6), and 0.57, tried for the uncertainty, isn't
    source = ('Re_D = Quantity(5.0e4, "")\nPr = Quantity(0.62, "", uncertainty=0.05)\n'
              'Nu = dittus_boelter(Re_D=Re_D, Pr=Pr, process="heating")\n')
    formula = kj.formulas.get("heat_transfer.dittus_boelter")
    output, namespace = _latex(source, {"dittus_boelter": formula})
    assert "Outside its range" not in output and not namespace["Nu"].is_exact
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        formula(Re_D=Quantity(5.0e4, ""), Pr=Quantity(0.62, "", uncertainty=0.05), process="heating")
    # the value itself outside the range is still reported, once
    output, _ = _latex(source.replace("0.62", "0.55"), {"dittus_boelter": formula})
    assert output.count("Outside its range") == 1


@pytest.mark.usefixtures("whole_last_digit")
def test_special_functions():
    x = Quantity(1.50, "")
    assert float(u(kj.I_0(x))) == pytest.approx(float(kj.I_1(1.5))*0.01, rel=1e-3)
    assert isinstance(kj.I_0(1.5), float) and kj.I_0(x.exact()) == kj.I_0(1.5)


def test_the_solver_gives_what_the_same_calculation_does():
    source = ('h = Quantity(25.0, "W/m^2/K")\nA = Quantity(2.00, "m^2")\nT_inf = Quantity(20.0, "degC")\n'
              'q = Quantity(1500., "W")\nq == h*A*(T_s - T_inf)\n')
    _, namespace = _latex(source, solve=True)
    T_s = namespace["T_s"]
    direct = (namespace["q"]/(namespace["h"]*namespace["A"])).to("delta_degC") + namespace["T_inf"]
    assert float(T_s.to("degC").magnitude) == pytest.approx(50.0)
    assert float(u(T_s)) == pytest.approx(float(u(direct)), rel=1e-6)
    assert [row[0] for row in T_s.uncertainty_budget(namespace)] == ["A", "h", "T_inf", "q"]


def test_the_solver_with_a_lookup_and_two_unknowns():
    source = ('water = kj.realfluid.Properties("Water", unit_system="kSI")\nmdot = Quantity(2.00, "kg/s")\n'
              'T_1 = Quantity(20.0, "degC")\np = Quantity(101.325, "kPa")\nQdot = Quantity(150., "kW")\n'
              'Qdot == mdot*(h_2 - water.h(T=T_1, p=p))\nh_2 == water.h(T=T_2, p=p)\n')
    _, namespace = _latex(source, solve=True)
    T_2 = namespace["T_2"]
    assert 0.1 < float(u(T_2)) < 0.3
    causes = [row[0] for row in T_2.uncertainty_budget(namespace)]
    assert set(causes[:3]) == {"Qdot", "T_1", "mdot"} and "heat capacity of water" in causes


# ------------------------------------------------------- matrices and vectors


def _springs():
    k_1, k_2, F_2 = Quantity(2.0, "kN/mm"), Quantity(1.0, "kN/mm"), Quantity(3.0, "kN")
    by_hand = [(F_2/k_1).to("mm"), (F_2/k_1 + F_2/k_2).to("mm")]
    return k_1, k_2, F_2, by_hand


def test_a_matrix_product_sums_over_rows_and_columns():
    A = Quantity(np.array([[2., 1.], [1., 3.]]), "N/m").plus_minus(0.1)
    d = Quantity(np.array([1.5, 4.5]), "mm").plus_minus(0.05)
    # each element of A @ d is a sum of products, of elements that are uncertain one by one
    assert u(A @ d) == pytest.approx([math.sqrt(0.15**2 + 0.45**2 + 0.1**2 + 0.05**2),
                                      math.sqrt(0.15**2 + 0.45**2 + 0.05**2 + 0.15**2)])
    assert u(A @ A) == pytest.approx(u(kj.propagate(lambda X: X.magnitude @ X.magnitude)(A)), rel=1e-3)
    # a vector with itself is one number, with one uncertainty
    assert float(u(d @ d)) == pytest.approx(2*0.05*math.hypot(1.5, 4.5))
    assert float(u(kj.dot(d, d))) == pytest.approx(float(u(d @ d)))
    plain = np.array([[1., 2.], [3., 4.]])
    assert u(plain @ d) == pytest.approx([0.05*math.hypot(1, 2), 0.25])
    assert u(d @ plain) == pytest.approx([0.05*math.hypot(1, 3), 0.05*math.hypot(2, 4)])


@pytest.mark.usefixtures("whole_last_digit")
def test_a_matrix_keeps_what_its_elements_share():
    k_1, k_2, F_2, by_hand = _springs()
    K = kj.matrix([[k_1 + k_2, -k_2], [-k_2, k_2]])
    F = kj.vector([0*F_2, F_2])
    assert u(K) == pytest.approx(np.array([[math.hypot(0.1, 0.1), 0.1], [0.1, 0.1]]))
    for found in ((kj.inv(K) @ F).to("mm"), np.linalg.solve(K, F).to("mm")):
        assert found.magnitude == pytest.approx([1.5, 4.5])
        # k_2 is in the matrix four times, and is the same spring each time
        assert u(found) == pytest.approx([float(u(d)) for d in by_hand], rel=2e-2)
    assert float(u(kj.det(K))) == pytest.approx(float(u(k_1*k_2)), rel=1e-3)
    assert u(K.T) == pytest.approx(u(K).T)
    assert kj.matrix([[1, 2], [3, 4]], "m").is_exact


@pytest.mark.usefixtures("whole_last_digit")
def test_index_notation_and_products_of_vectors():
    k_1, k_2, F_2, by_hand = _springs()
    K = kj.matrix([[k_1 + k_2, -k_2], [-k_2, k_2]])
    F = kj.vector([0*F_2, F_2])
    i, j = kj.Index("i"), kj.Index("j")
    found = kj.tensor(kj.inv(K)[i, j]*F[j]).to("mm")
    assert u(found) == pytest.approx([float(u(d)) for d in by_hand], rel=2e-2)
    assert u(kj.tensor(K[j, i], i, j)) == pytest.approx(u(K).T)
    a = kj.vector([Quantity(1.0, "m"), Quantity(2.0, "m"), Quantity(3.0, "m")])
    b = kj.vector([1, 0, 0], "N")
    assert u(kj.cross(a, b)) == pytest.approx([0, 0.1, 0.1])
    assert float(u(kj.norm(a))) == pytest.approx(0.1, rel=1e-2)


@pytest.mark.usefixtures("whole_last_digit")
def test_a_matrix_of_mixed_units():
    EI, L = Quantity(200.0, "kN*m^2"), Quantity(2.00, "m")
    K = kj.matrix([[12*EI/L**3, 6*EI/L**2], [6*EI/L**2, 4*EI/L]])
    flexibility = kj.inv(K)
    corner = flexibility.items[0, 0]  # L³/(3 EI)
    assert float(corner.to("m/kN").magnitude) == pytest.approx(8/600)
    assert float(u(corner)/corner.magnitude) == pytest.approx(math.hypot(3*0.01/2, 0.1/200), rel=2e-2)
    assert float(u(kj.det(K))/kj.det(K).magnitude) == pytest.approx(math.hypot(2*0.1/200, 4*0.01/2), rel=2e-2)


def test_the_solver_with_a_matrix_equation():
    source = ('k_1 = Quantity(2.0, "kN/mm")\nk_2 = Quantity(1.0, "kN/mm")\nF_2 = Quantity(3.0, "kN")\n'
              'K = kj.matrix([[k_1 + k_2, -k_2], [-k_2, k_2]])\nF = kj.vector([Quantity(0, "kN"), F_2])\n'
              'K @ d == F\n')
    _, namespace = _latex(source, solve=True)
    d = namespace["d"].to("mm")
    by_hand = _springs()[3]
    assert d.magnitude == pytest.approx([1.5, 4.5])
    assert u(d) == pytest.approx([float(u(x)) for x in by_hand], rel=1e-6)
    # the two displacements share the first spring: their difference doesn't have its uncertainty
    assert float(u(d[1] - d[0])) == pytest.approx(float(u((namespace["F_2"]/namespace["k_2"]).to("mm"))), rel=1e-6)


# ------------------------------------------- derivatives, integrals, functions


def _fin():
    x = kj.Variable("m", name="x")
    given = (Quantity(100.0, "degC"), Quantity(25.0, "degC"), Quantity(2.50, "1/m"), Quantity(0.200, "m"))
    T_s, T_inf, m, L = given
    return x, T_inf + (T_s - T_inf)*np.exp(-m*x), given


@pytest.mark.usefixtures("whole_last_digit")
def test_a_function_of_a_variable_at_a_point():
    x, T, (T_s, T_inf, m, L) = _fin()
    found = kj.at(T, x=L)
    direct = T_inf + (T_s - T_inf)*np.exp(-m*L)
    assert float(found.magnitude) == pytest.approx(float(direct.magnitude))
    assert float(u(found)) == pytest.approx(float(u(direct)), rel=1e-4)  # the point's own uncertainty too
    assert float(u(kj.at(T, x=L.exact()))) < float(u(found))
    assert float(u(kj.at(T - T, x=L))) == 0
    # at an array of points, for a plot
    along = kj.at(T, x=Quantity(np.array([0, 0.1, 0.2]), "m"))
    assert u(along)[0] == pytest.approx(0.1) and u(along)[2] == pytest.approx(float(u(kj.at(T, x=L.exact()))))


def test_a_derivative():
    x, T, (T_s, T_inf, m, L) = _fin()
    slope = kj.at(kj.d(T)/kj.d(x), x=L)
    direct = (-m*(T_s - T_inf)*np.exp(-m*L)).to("K/m")
    assert float(slope.to("K/m").magnitude) == pytest.approx(float(direct.magnitude))
    assert float(u(slope.to("K/m"))) == pytest.approx(float(u(direct)), rel=1e-4)
    k = Quantity(15.0, "W/m/K")
    flux = kj.at(-k*kj.d(T)/kj.d(x), x=Quantity(0, "m"))
    assert float(u(flux)) == pytest.approx(float(u((k*m*(T_s - T_inf)).to(flux.units))), rel=1e-4)
    assert [row[0] for row in flux.uncertainty_budget({"k": k, "m": m})][:2] == ["k", "m"]


def test_an_integral():
    x, T, (T_s, T_inf, m, L) = _fin()
    direct = ((T_s - T_inf)/m*(1 - np.exp(-m*L))).to("K*m")
    found = kj.Integral(T - T_inf, (x, Quantity(0, "m"), L))
    assert float(found.magnitude) == pytest.approx(float(direct.magnitude))
    assert float(u(found)) == pytest.approx(float(u(direct)), rel=1e-4)  # with its limit's uncertainty
    # as a function of its upper limit, and that function's derivative
    function = kj.Integral(T - T_inf, x)
    assert float(u(function(L))) == pytest.approx(float(u(direct)), rel=1e-4)
    assert float(u(function.derivative()(L))) == pytest.approx(float(u(kj.at(T - T_inf, x=L))), rel=1e-4)
    # one sympy has no closed form of
    hard = kj.Integral(np.exp(-(m*x)**2)*(T_s - T_inf), (x, Quantity(0, "m"), L))
    again = kj.propagate(lambda a, b, c, d: kj.Integral(np.exp(-(c*x)**2)*(a - b), (x, Quantity(0, "m"), d)))(
        T_s, T_inf, m, L)
    assert float(u(hard)) == pytest.approx(float(u(again)), rel=1e-3)


def test_a_field_and_its_gradient():
    x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
    k, a, L = Quantity(15.0, "W/m/K"), Quantity(40.0, "K/m^2"), Quantity(0.50, "m")
    T = Quantity(300.0, "K") + a*x**2 + a*x*y
    q = kj.at(-k*kj.grad(T, kj.Cartesian(x, y)), x=L, y=L)
    direct = [(-k*3*a*L).to("W/m^2"), (-k*a*L).to("W/m^2")]
    assert q.to("W/m^2").magnitude == pytest.approx([-900, -300])
    assert u(q.to("W/m^2")) == pytest.approx([float(u(d)) for d in direct], rel=1e-4)


def test_tracking_off_keeps_none_of_it():
    with _core.untracked():
        x, T, (T_s, T_inf, m, L) = _fin()
        assert kj.at(kj.d(T)/kj.d(x), x=L).is_exact


# ------------------------------------------------------ differential equations


_COOLING = ('M = Quantity(2.0, "kg")\nc_p = Quantity(0.90, "kJ/kg/K")\nUA = Quantity(10.0, "W/K")\n'
            'T_a = Quantity(20.0, "degC")\nT_i = Quantity(90.0, "degC")\nt = kj.Variable("min")\n'
            'T_b = Unknown("degC", of=t)\nM*c_p*kj.d(T_b)/kj.d(t) == -UA*(T_b - T_a)\n'
            'T_b(Quantity(0, "min")) == T_i\n{marker}'
            't_1 = Quantity(10, "min")\nT_1 = T_b(t_1)\nrate = kj.at(kj.d(T_b)/kj.d(t), t=t_1)\n'
            'Q = kj.Integral(UA*(T_b - T_a), (t, 0*t_1, t_1))\n')


@pytest.mark.parametrize("marker", ["", "#[solve=numeric]\n"])
def test_a_solved_function_has_the_uncertainty_of_its_equations(marker):
    from kilojoule._showcalc.unknowns import Unknown

    source = _COOLING.format(marker="")
    if marker:
        source = source.replace("M*c_p*kj.d(T_b)/kj.d(t) == -UA*(T_b - T_a)\n",
                                "M*c_p*kj.d(T_b)/kj.d(t) == -UA*(T_b - T_a)  #[solve=numeric]\n")
    _, n = _latex(source, {"Unknown": Unknown}, solve=True)
    M, c_p, UA, T_a, T_i, t_1 = (n[name] for name in ("M", "c_p", "UA", "T_a", "T_i", "t_1"))
    closed = T_a + (T_i - T_a)*np.exp(-UA*t_1/(M*c_p))
    assert n["T_b"].symbolic is (not marker)
    assert float(n["T_1"].to("degC").magnitude) == pytest.approx(float(closed.to("degC").magnitude), rel=1e-6)
    # each value raised and lowered by its whole uncertainty: close to the slope's, not the same
    assert float(u(n["T_1"])) == pytest.approx(float(u(closed)), rel=2e-2)
    assert [row[0] for row in n["T_1"].uncertainty_budget(n)][0] == "M"
    rate = (-UA*(closed - T_a)/(M*c_p)).to("K/min")
    assert float(u(n["rate"].to("K/min"))) == pytest.approx(float(u(rate)), rel=2e-2)
    heat = (M*c_p*(T_i - closed)).to("kJ")
    assert float(u(n["Q"].to("kJ"))) == pytest.approx(float(u(heat)), rel=2e-2)


@pytest.mark.parametrize("marker", ["", "  #[solve=numeric]"])
def test_a_function_is_exact_where_an_exact_value_is_given(marker):
    from kilojoule._showcalc.unknowns import Unknown

    # solved again with k and qdot moved, it's the same there but for rounding
    source = ('k = Quantity(43.1, "W/m/K")\nqdot = Quantity(2.5e5, "W/m^3")\nL = Quantity(15, "cm")\n'
              'x_0 = Quantity(0, "m")\nx = kj.Variable("m")\nT = Unknown("degC", of=x)\n'
              f'k*kj.d(kj.d(T)/kj.d(x))/kj.d(x) == -qdot{marker}\n'
              'T(x_0) == Quantity(95, "degC")\nkj.at(kj.d(T)/kj.d(x), x=L) == Quantity(0, "K/m")\n'
              'T_0 = T(x_0)\ns_L = kj.at(kj.d(T)/kj.d(x), x=L)\nT_L = T(L)\n'
              'T_x = T(np.array([0, 15])*Quantity(1, "cm"))\n')
    with params.context(display={"significant_figures": "auto"}):
        output, n = _latex(source, {"Unknown": Unknown}, solve=True)
    assert n["T"].symbolic is (not marker), output
    assert n["T_0"].is_exact and n["s_L"].is_exact
    assert float(u(n["T_L"])) > 1
    sizes = u(n["T_x"])
    assert sizes[0] == 0 and sizes[1] == pytest.approx(float(u(n["T_L"])), rel=1e-6)
    rows = [row for row in output.splitlines() if r"\quad \checkmark" in row]
    assert len(rows) == 2
    assert not any("0000" in re.sub(r"\{\\color\{gray\}\{([\d.]*)\}\}", r"\1", row) for row in rows), rows


def test_an_unknown_found_with_a_function():
    from kilojoule._showcalc.unknowns import Unknown

    # how long until it has cooled to 40 °C: an unknown in a condition
    source = ('M = Quantity(2.0, "kg")\nc_p = Quantity(0.90, "kJ/kg/K")\nUA = Quantity(10.0, "W/K")\n'
              'T_a = Quantity(20.0, "degC")\nT_i = Quantity(90.0, "degC")\nT_f = Quantity(40.0, "degC")\n'
              't = kj.Variable("min")\nT_b = Unknown("degC", of=t)\ntau = Unknown("min", guess=5)\n'
              'M*c_p*kj.d(T_b)/kj.d(t) == -UA*(T_b - T_a)\nT_b(Quantity(0, "min")) == T_i\nT_b(tau) == T_f\n')
    _, n = _latex(source, {"Unknown": Unknown}, solve=True)
    M, c_p, UA, T_a, T_i, T_f = (n[name] for name in ("M", "c_p", "UA", "T_a", "T_i", "T_f"))
    closed = (M*c_p/UA*np.log((T_i - T_a)/(T_f - T_a))).to("min")
    assert float(n["tau"].to("min").magnitude) == pytest.approx(float(closed.magnitude), rel=1e-6)
    assert float(u(n["tau"].to("min"))) == pytest.approx(float(u(closed)), rel=2e-2)


def test_a_formulas_function():
    formula = kj.formulas.heat_transfer.lumped_capacitance_temperature
    given = dict(T_i=Quantity(90.0, "degC"), T_inf=Quantity(20.0, "degC"), tau_t=Quantity(180., "s"))
    t_1 = Quantity(600, "s")
    T = formula(**given)
    direct = formula(**given, t=t_1)
    assert float(u(T(t_1))) == pytest.approx(float(u(direct)), rel=1e-3)
    rate = (-(given["T_i"] - given["T_inf"])/given["tau_t"]*np.exp(-t_1/given["tau_t"])).to("K/s")
    assert float(u(T.derivative()(t_1).to("K/s"))) == pytest.approx(float(u(rate)), rel=1e-2)


def test_a_condition_typed_in_a_numeric_solution():
    from kilojoule._showcalc.unknowns import Unknown

    source = ('tau = Quantity(180., "s")\nT_a = Quantity(20.0, "degC")\nt = kj.Variable("s")\n'
              'T_b = Unknown("degC", of=t)\n'
              'tau*kj.d(T_b)/kj.d(t) == -(T_b - T_a)  #[solve=numeric]\n'
              'T_b(Quantity(0, "s")) == Quantity(90.0, "degC")\nT_1 = T_b(Quantity(180, "s"))\n')
    _, n = _latex(source, {"Unknown": Unknown}, solve=True)
    closed = n["T_a"] + (Quantity(90.0, "degC") - n["T_a"])*np.exp(-Quantity(180, "s")/n["tau"])
    assert float(u(n["T_1"])) == pytest.approx(float(u(closed)), rel=2e-2)


_SHELL = ('r = kj.Variable("m")\nT = Unknown("K", of=r)\n'
          'r_i = Quantity(0.25, "m", uncertainty=0.05)\nr_o = Quantity(0.40, "m", uncertainty=0.02)\n'
          'T_i = Quantity(100, "K", uncertainty=3)\n'
          'kj.d(r**2*kj.d(T)/kj.d(r))/kj.d(r) == 0{marker}\n'
          'T(r={place}) == {value}\nT(r=r_o) == Quantity(300, "K")\n'
          'T_m = T(r=Quantity(0.30, "m", uncertainty=0))\n')


def _shell_uncertainty(r):
    """By hand, for the temperature at `r` in the spherical shell of
    ``_SHELL``: its parts from r_i, r_o and T_i"""
    def temperature(r_i=0.25, r_o=0.40, T_i=100.0):
        return T_i + (300.0 - T_i)*(1/r_i - 1/r)/(1/r_i - 1/r_o)

    parts = []
    for name, value, size in (("r_i", 0.25, 0.05), ("r_o", 0.40, 0.02), ("T_i", 100.0, 3.0)):
        step = 1e-6*value
        parts.append(size*(temperature(**{name: value + step}) - temperature(**{name: value - step}))/(2*step))
    return math.hypot(*parts)


@pytest.mark.parametrize("marker", ["", "  #[solve=numeric]"])
@pytest.mark.parametrize("place, value", [
    ("r_i", "T_i"),
    ('Quantity(0.25, "m", uncertainty=0.05)', 'Quantity(100, "K", uncertainty=3)'),
])
def test_where_a_condition_is(place, value, marker):
    from kilojoule._showcalc.unknowns import Unknown

    _, n = _latex(_SHELL.format(place=place, value=value, marker=marker), {"Unknown": Unknown}, solve=True)
    assert float(u(n["T_m"])) == pytest.approx(_shell_uncertainty(0.30), rel=1e-3)
    # the solution is held at the boundary, wherever that is: nothing's left there from its place
    assert float(u(n["T"](r=n["r_o"]))) == pytest.approx(0, abs=1e-9)
    if place == "r_i":
        assert float(u(n["T"](r=n["r_i"]))) == pytest.approx(3, rel=1e-3)


def test_where_a_slope_is_given():
    from kilojoule._showcalc.unknowns import Unknown

    # a plane wall that generates heat, insulated at x_0: T = T_s + g*((L - x_0)**2 - (x - x_0)**2)/2
    source = ('x = kj.Variable("m")\nT = Unknown("K", of=x)\ng = Quantity(5000, "K/m^2", uncertainty=0)\n'
              'x_0 = Quantity(0.02, "m", uncertainty=0.004)\nL = Quantity(0.10, "m", uncertainty=0)\n'
              'kj.d(T, 2)/kj.d(x)**2 == -g\nkj.at(kj.d(T)/kj.d(x), x=x_0) == 0\nT(x=L) == Quantity(300, "K")\n'
              'T_m = T(x=Quantity(0.05, "m", uncertainty=0))\n')
    _, n = _latex(source, {"Unknown": Unknown}, solve=True)
    assert float(u(n["T_m"])) == pytest.approx(5000*(0.10 - 0.05)*0.004, rel=1e-3)


def _cylinder(first="center"):
    """A solid cylinder that generates heat, whose equation divides by zero
    at the center, where one of its conditions is"""
    conditions = ["kj.at(r*kj.d(T)/kj.d(r), r=Quantity(0, 'mm')) == Quantity(0, 'K')", "T(r=r_o) == T_s"]
    if first == "edge":
        conditions.reverse()
    return ('r = kj.Variable("mm")\nT = Unknown("K", of=r)\nr_o = Quantity(0.50, "mm", uncertainty=0.02)\n'
            'k = Quantity(12, "W/m/K", uncertainty=0.6)\nqdot = Quantity(5e9, "W/m^3", uncertainty=0)\n'
            'T_s = Quantity(400, "K", uncertainty=1)\nk/r*kj.d(r*kj.d(T)/kj.d(r))/kj.d(r) + qdot == 0\n'
            + "\n".join(conditions) + '\nT_c = T(r=Quantity(0, "mm"))\n')


@pytest.mark.parametrize("first", ["center", "edge"])
def test_a_solid_cylinder(first):
    from kilojoule._showcalc.unknowns import Unknown

    params["solver.time_limit"] = 60  # on a busy computer too
    _, n = _latex(_cylinder(first), {"Unknown": Unknown}, solve=True)
    rise = 5e9*0.5e-3**2/(4*12)
    assert float(n["T_c"].magnitude) == pytest.approx(400 + rise)
    assert float(u(n["T_c"])) == pytest.approx(math.hypot(1, rise*0.05, rise*2*0.04), rel=5e-3)


def _told(source, namespace, **options):
    """Run a cell that solves: the uncertainty warnings it gives"""
    from kilojoule._showcalc.unknowns import Unknown

    namespace.update(Quantity=Quantity, np=np, kj=kj, Unknown=Unknown)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Calculations(namespace=namespace, input_string=source, return_latex=True, solve=True, **options).cell_output
    return [str(w.message) for w in caught if issubclass(w.category, kj.UncertaintyWarning)]


def _out_of_time(monkeypatch, namespace, name):
    """Have each symbolic step of solving again with `name` moved run out
    of time: the causes solved again for, in order"""
    from kilojoule._showcalc import solver

    real, tried = solver._timed, []

    def timed(work, *args, **options):
        moved = solver._MOVED.get()
        if moved is None:
            return real(work, *args, **options)
        tried.append(moved[0])
        return None if moved[0] in _core.spread_of(namespace[name]).causes() else real(work, *args, **options)

    monkeypatch.setattr(solver, "_timed", timed)
    return tried


@pytest.mark.parametrize("late", ["r_o", "k", "T_s"])
@pytest.mark.parametrize("first", ["center", "edge"])
def test_an_input_that_cannot_be_solved_again_for(first, late, monkeypatch):
    params["solver.time_limit"] = 60
    n = {}
    tried = _out_of_time(monkeypatch, n, late)
    message, = _told(_cylinder(first), n)
    assert message.startswith(f"The uncertainty of T couldn't be found: the differential equation couldn't be solved "
                              f"again with {late} raised or lowered by its uncertainty (no symbolic solution within 60 s).")
    assert "It's left out of T and of what's calculated from it." in message and "{'time_limit': 120}" in message
    # no part of it is shown as if it were the whole
    assert not n["T"].changes and n["T_c"].is_exact
    assert float(n["T_c"].magnitude) == pytest.approx(400 + 5e9*0.5e-3**2/(4*12))
    # and the others aren't waited for
    late, = _core.spread_of(n[late]).causes()
    assert tried[-1] == late and tried.count(late) <= 2


def test_an_input_that_cannot_be_solved_again_for_numerically(monkeypatch):
    n = {}
    _out_of_time(monkeypatch, n, "r_o")
    message, = _told(_SHELL.format(place="r_i", value="T_i", marker="  #[solve=numeric]"), n)
    assert "with r_o raised or lowered by its uncertainty" in message and "within 5 s)" in message
    assert "'time_limit': 10" in message and "$" not in message
    assert n["T_m"].is_exact


def test_a_typed_value_that_cannot_be_solved_again_for(monkeypatch):
    from kilojoule._showcalc import solver

    real = solver._shoot
    monkeypatch.setattr(solver, "_shoot", lambda *args: real(*args) if solver._MOVED.get() is None else (None, "$T$"))
    source = _SHELL.format(place='Quantity(0.25, "m", uncertainty=0.05)', value='Quantity(100, "K", uncertainty=3)',
                           marker="  #[solve=numeric]").replace(', uncertainty=0.02', ', uncertainty=0')
    message, = _told(source, {})
    assert "with a given value raised or lowered by its uncertainty. It's left out" in message
    assert "time_limit" not in message


def test_an_uncertainty_that_fails_for_another_reason(monkeypatch):
    from kilojoule._showcalc import calculus

    def broken(*args):
        raise ArithmeticError("no difference")

    monkeypatch.setattr(calculus, "half_difference", broken)
    n = {}
    message, = _told(_SHELL.format(place="r_i", value="T_i", marker=""), n)
    assert message == "The uncertainty of T couldn't be found. It's left out of T and of what's calculated from it."
    assert n["T_m"].is_exact


def test_a_solved_function_says_nothing_of_an_uncertainty_it_has():
    source = _SHELL.format(place="r_i", value="T_i", marker="")
    assert not _told(source, {})
    assert not _told(source, {}, uncertainty="quick") and not _told(source, {}, uncertainty="off")


def test_where_a_missing_uncertainty_is_told(monkeypatch):
    from kilojoule._showcalc import solver

    r = kj.Variable("m")
    T = kj.Unknown("K", of=r)  # noqa: F841
    T_i = Quantity(100.0, "K", uncertainty=3)  # noqa: F841
    real = solver._shoot
    monkeypatch.setattr(solver, "_shoot", lambda *args: real(*args) if solver._MOVED.get() is None else (None, "no"))
    monkeypatch.setattr(solver, "_dsolve", lambda *args: (None, "no"))
    with pytest.warns(kj.UncertaintyWarning, match="with T_i raised or lowered") as told:
        kj.solve("kj.d(T)/kj.d(r) = Quantity(5, 'K/m')", "T(r=Quantity(0, 'm')) = T_i")
    assert [w.filename for w in told] == [__file__]


@pytest.mark.parametrize("how", ["numeric", "symbolic"])
def test_a_typed_number_that_multiplies_the_function(how):
    from kilojoule._showcalc.unknowns import Unknown

    source = ('t = kj.Variable("s")\ny = Unknown("m", of=t)\ntau = Quantity(100, "s", uncertainty=0)\n'
              f'tau*kj.d(y)/kj.d(t) == -y  #[solve={how}]\n'
              'Quantity(2.0, "kg", uncertainty=0.1)*y(t=0) == Quantity(6, "kg*m", uncertainty=0)\n'
              'y_1 = y(t=Quantity(100, "s", uncertainty=0))\n')
    _, n = _latex(source, {"Unknown": Unknown}, solve=True)
    assert float(u(n["y_1"])) == pytest.approx(3*math.exp(-1)*0.05, rel=1e-3)


# ------------------------------------------------------------ turning it off


_WALL = 'L = Quantity(2.50, "m")\nW = Quantity(0.5, "m"){marker}\nA = L*W\n'


@pytest.mark.usefixtures("whole_last_digit")
def test_a_line_or_a_cell_can_turn_it_off():
    _, n = _latex(_WALL.format(marker="  #[uncertainty=off]"))
    assert n["W"].is_exact and u(n["L"]) == pytest.approx(0.01) and u(n["A"]) == pytest.approx(0.005)
    _, n = _latex(_WALL.format(marker=""), uncertainty="off")
    assert all(n[name].is_exact for name in "LWA") and n["A"].magnitude == 1.25
    # and back on, inside one that's off
    _, n = _latex(_WALL.format(marker="  #[uncertainty=on]"), uncertainty=False)
    assert n["L"].is_exact and u(n["W"]) == pytest.approx(0.1) and n["A"].is_exact
    with params.context(uncertainty={"track": False}):
        _, n = _latex(_WALL.format(marker=""))
        assert n["A"].is_exact
        _, n = _latex(_WALL.format(marker=""), uncertainty=True)
        assert u(n["A"]) == pytest.approx(math.hypot(0.01*0.5, 0.1*2.5))
    with pytest.raises(TypeError):
        _latex(_WALL.format(marker=""), uncertainty="some")


@pytest.mark.usefixtures("whole_last_digit")
def test_off_is_not_hide():
    shown, n = _latex(_WALL.format(marker="  #[uncertainty=hide]"), namespace=None)
    assert u(n["W"]) == pytest.approx(0.1)  # hidden, and still there
    _, n = _latex('L = Quantity(2.50, "m")  #[uncertainty=sometimes]\n')
    assert u(n["L"]) == pytest.approx(0.01)  # a marker that can't be read changes nothing


def test_the_magic_takes_it():
    from IPython.core.magic_arguments import parse_argstring

    from kilojoule.magics import KilojouleMagics

    magic = KilojouleMagics.kilojoule
    assert parse_argstring(magic, "").uncertainty is None
    assert parse_argstring(magic, "--no-uncertainty").uncertainty == "off"
    assert parse_argstring(magic, "--uncertainty").uncertainty == "on"
    assert parse_argstring(magic, "--uncertainty quick --solve").uncertainty == "quick"


@pytest.mark.parametrize("how", ["setting", "cell", "line"])
def test_the_slow_ones_can_be_left_out(how):
    from kilojoule._showcalc.unknowns import Unknown

    source = _COOLING.format(marker="")
    options, setting = {}, {}
    if how == "cell":
        options = {"uncertainty": "quick"}
    elif how == "line":
        source = source.replace('T_b(Quantity(0, "min")) == T_i\n', 'T_b(Quantity(0, "min")) == T_i  #[uncertainty=quick]\n')
    else:
        setting = {"slow": False}
    with params.context(uncertainty=setting):
        _, n = _latex(source + "tau = M*c_p/UA\n", {"Unknown": Unknown}, solve=True, **options)
        assert n["T_1"].is_exact and n["rate"].is_exact and not n["tau"].is_exact  # the rest is still followed
        formula = kj.formulas.heat_transfer.lumped_capacitance_temperature
        given = dict(T_i=Quantity(90.0, "degC"), T_inf=Quantity(20.0, "degC"), tau_t=Quantity(180., "s"))
        if how == "setting":
            assert formula(**given)(Quantity(600, "s")).is_exact
            _, n = _latex(source, {"Unknown": Unknown}, solve=True, uncertainty="on")  # a cell says otherwise
            assert not n["T_1"].is_exact


# ------------------------------------------- correlated values, calibrations

#: the GUM's thermometer calibration (JCGM 100:2008, H.3, Table H.6): readings in °C, corrections in Δ°C
_GUM_T = [21.521, 22.012, 22.512, 23.003, 23.507, 23.999, 24.513, 25.002, 25.503, 26.010, 26.511]
_GUM_B = [-0.171, -0.169, -0.166, -0.159, -0.164, -0.165, -0.156, -0.157, -0.159, -0.161, -0.160]


def test_values_given_with_their_covariance():
    covariance = [[0.04, -0.015], [-0.015, 0.01]]
    a, b = kj.correlated([1.0, 2.0], covariance)
    assert (float(a.magnitude), float(b.magnitude)) == (1.0, 2.0)
    for x in (0.0, 1.5, 3.0):  # a covariance is of standard uncertainties
        assert float(u(a + b*x)) == pytest.approx(K95*math.sqrt(0.04 - 2*x*0.015 + x*x*0.01))
    rows = (a + b*1.5).uncertainty_budget()
    assert len(rows) == 1 and rows[0][2] == pytest.approx(1.0)  # their causes are one row
    # with uncertainties and a correlation, and units; fully correlated values need one cause
    p, q = kj.correlated([Quantity(5, "m"), Quantity(2, "s")], uncertainties=[0.1, 0.05], correlation=[[1, 1], [1, 1]])
    assert float(u(p/q)) == pytest.approx(2.5*abs(0.1/5 - 0.05/2))
    x, y = kj.correlated([1.0, 2.0], uncertainties=[0.3, 0.4], units="m")
    assert float(u(x + y)) == pytest.approx(0.5) and f"{x.units:~}" == "m"
    x, y = kj.correlated([1.0, 2.0], standard_uncertainties=[0.3, 0.4], correlation=[[1, 0.5], [0.5, 1]])
    assert float(u(x)) == pytest.approx(K95*0.3)
    assert float(u(x + y)) == pytest.approx(K95*math.sqrt(0.09 + 0.16 + 0.12))
    with pytest.raises(TypeError):
        kj.correlated([1, 2], uncertainties=[1, 1], standard_uncertainties=[1, 1])
    with pytest.raises(ValueError, match="positive semidefinite"):
        kj.correlated([1, 2], [[1, 2], [2, 1]])
    with pytest.raises(ValueError, match="symmetric"):
        kj.correlated([1, 2], [[1, 0.5], [0.2, 1]])
    with pytest.raises(TypeError):
        kj.correlated([1, 2], covariance, uncertainties=[1, 1])
    with _core.untracked():
        assert all(value.is_exact for value in kj.correlated([1.0, 2.0], covariance))


def test_a_calibration_is_shared_by_its_readings():
    thermometer = kj.Calibration("linear", [0.0, 1.000], uncertainties=[0.2, 0.005], reading_units="degC",
                                 units="degC", name="thermometer")
    T_1, T_2 = thermometer(Quantity(80, "degC")), thermometer(Quantity(20, "degC"))
    assert float(T_1.to("degC").magnitude) == pytest.approx(80.0)
    assert float(u(T_1)) == pytest.approx(math.hypot(0.2, 0.4)) and float(u(T_2)) == pytest.approx(math.hypot(0.2, 0.1))
    assert float(u(T_1 - T_2)) == pytest.approx(0.3)  # the offset cancels: the scale's part of the difference
    assert [row[0] for row in T_1.uncertainty_budget()] == ["thermometer's scale", "thermometer's offset"]
    # a reading in other units, a plain number, an array, and a reading with an uncertainty of its own
    assert float(u(thermometer(Quantity(353.15, "K", exact=True)))) == pytest.approx(float(u(T_1)))
    assert u(thermometer([20, 80])) == pytest.approx([float(u(T_2)), float(u(T_1))])
    read = Quantity(80, "degC").plus_minus(0.3)
    assert float(u(thermometer(read))) == pytest.approx(math.sqrt(0.2**2 + 0.4**2 + 0.3**2))
    with pytest.raises(TypeError, match="reading in degC"):
        thermometer(Quantity(2, "m"))


def test_the_forms_of_a_calibration():
    c = [0.10, 2.00, 0.050]
    sizes = [0.02, 0.01, 0.005]
    quadratic = kj.Calibration("quadratic", c, uncertainties=sizes)
    assert float(quadratic(3.0).magnitude) == pytest.approx(0.10 + 6.0 + 0.45)
    assert float(u(quadratic(3.0))) == pytest.approx(math.sqrt(0.02**2 + 0.03**2 + 0.045**2))
    assert float(u(kj.Calibration(2, c, uncertainties=sizes)(3.0))) == pytest.approx(float(u(quadratic(3.0))))
    log = kj.Calibration("log", c[:2], uncertainties=sizes[:2])
    assert float(u(log(3.0))) == pytest.approx(math.hypot(0.02, 0.01*math.log(3)))
    power = kj.Calibration(lambda x, a, n: a*x**n, [2.0, 0.5], uncertainties=[0.1, 0.01])
    assert float(power(4.0).magnitude) == pytest.approx(4.0)
    assert float(u(power(4.0))) == pytest.approx(math.hypot(0.1*2, 0.01*4*math.log(4)), rel=1e-3)
    # coefficients with units, with the uncertainty they have
    couple = kj.Calibration("linear", [Quantity(0.2, "degC", uncertainty=0.1), Quantity(25.0, "K/mV", uncertainty=0.1)],
                            reading_units="mV", units="degC")
    assert float(couple(Quantity(2000, "uV")).to("degC").magnitude) == pytest.approx(50.2)
    assert float(u(couple(Quantity(2000, "uV")))) == pytest.approx(math.hypot(0.1, 0.2))
    # a certificate's standard uncertainties
    standard = kj.Calibration("linear", c[:2], standard_uncertainties=sizes[:2])
    assert float(u(standard(3.0))) == pytest.approx(K95*math.hypot(0.02, 0.03))
    assert standard.covariance[0, 0] == pytest.approx(0.02**2)
    with pytest.raises(ValueError, match="2 coefficients"):
        kj.Calibration("linear", [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="form"):
        kj.Calibration("exponential", [1.0, 2.0])


def test_a_fitted_calibration_is_the_gums():
    readings, corrections = Quantity(_GUM_T, "degC"), Quantity(_GUM_B, "delta_degC")
    calibration = kj.Calibration.fit("linear", readings, corrections, name="thermometer")
    at_20, at_30 = calibration(Quantity(20, "degC")), calibration(Quantity(30, "degC"))
    # H.3.3 and H.3.4: the intercept at 20 °C, the scatter, the slope, and the correction at 30 °C, each with its
    # standard uncertainty. With nine degrees of freedom, a 95 % interval is Student's t of 2.262 times that
    t = 2.262157
    assert (round(float(at_20.magnitude), 4), round(float(u(at_20))/t, 4)) == (-0.1712, 0.0029)
    assert round(calibration.scatter, 4) == 0.0035 and calibration.points == 11
    assert round(float(calibration.coefficients[1].magnitude), 5) == 0.00218
    assert round(math.sqrt(calibration.covariance[1, 1]), 5) == 0.00067
    assert (round(float(at_30.magnitude), 4), round(float(u(at_30))/t, 4)) == (-0.1494, 0.0041)
    assert at_30.units == Quantity(1, "delta_degC").units
    assert [row[0] for row in at_30.uncertainty_budget()] == ["thermometer's calibration"]
    # two corrections share the fit; each reading's own scatter is its own
    assert float(u(at_30 - at_20))/t == pytest.approx(10*0.00067, rel=1e-2)
    noisy = kj.Calibration.fit("linear", readings, corrections, repeatability="scatter")
    pair = noisy(Quantity([30, 30], "degC"))
    assert float(u(pair[0] - pair[1])) == pytest.approx(t*math.sqrt(2)*calibration.scatter)


def test_fits_of_other_forms_and_with_given_uncertainties():
    x = np.linspace(1, 10, 12)
    noise = np.random.default_rng(3).normal(0, 0.02, x.size)
    for form, true, start in ((2, lambda x: 0.5 + 2*x + 0.1*x**2, None), ("log", lambda x: 1 + 3*np.log(x), None),
                              (lambda x, a, n: a*x**n, lambda x: 2*x**0.5, [1, 1])):
        calibration = kj.Calibration.fit(form, x, true(x) + noise, start=start)
        value = calibration(5.0)
        assert abs(float(value.magnitude) - true(5.0)) < 2*float(u(value)) < 0.1
    # each point's uncertainty given: the mean of three points of ±0.05
    points = Quantity([1.1, 2.0, 2.9], "V", uncertainty=0.05)
    for sigma in ("own", 0.05, Quantity(50, "mV")):
        assert float(u(kj.Calibration.fit(1, [1, 2, 3], points, sigma=sigma)(2.0))) == pytest.approx(0.05/math.sqrt(3))
    # without it the scatter says, whatever uncertainty the points were typed with
    assert float(u(kj.Calibration.fit(1, [1, 2, 3], points)(2.0))) == pytest.approx(
        float(u(kj.Calibration.fit(1, [1, 2, 3], [1.1, 2.0, 2.9])(2.0))))
    with pytest.warns(kj.UncertaintyWarning, match="goes through them all"):
        assert kj.Calibration.fit(1, [1, 2], [1.1, 2.0])(2.5).is_exact
    with pytest.raises(ValueError, match="at least 2"):
        kj.Calibration.fit(1, [1], [1.1])
