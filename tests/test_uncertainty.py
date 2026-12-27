"""Uncertainty carried through calculations (roadmap feature 28)

A value is the plain number it always was, with its uncertainty beside it. These tests check that the
numbers themselves don't change, that the uncertainties are those the ``uncertainties`` package gives
for the same arithmetic, that a typed number's digits are read, and that the display follows the
settings.
"""

import math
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


@pytest.fixture(autouse=True)
def _defaults():
    params.reset(user_file=False)
    yield
    params.reset(user_file=False)


def u(quantity):
    """A value's uncertainty as a number, in its units"""
    return quantity.uncertainty.magnitude


# ------------------------------------------------------------------ as typed


@pytest.mark.parametrize("value, expected", [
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
def test_a_typed_number_is_uncertain_in_its_last_digit(value, expected):
    assert u(value) == pytest.approx(expected)
    assert value.is_exact == (expected == 0)


def test_only_a_number_written_out_has_digits():
    x = 2.5
    assert Quantity(x, "m").is_exact  # a name
    assert Quantity(2.5*2, "m").is_exact  # an expression
    assert Quantity(1/3, "").is_exact
    assert Quantity(np.linspace(0.0, 1.0, 5), "m").is_exact
    assert 2.5*kj.ureg.m == Quantity(2.5, "m") and (2.5*kj.ureg.m).is_exact  # no Quantity(...) call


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
    ("2.50(5) m", 2.5, 0.05),  # pint reads this as 2.5 ± 0.5
    ("1.234(12)e3 m", 1234.0, 12.0),
    ("2.5 m ± 2 %", 2.5, 0.05),
    ("2.5 m ± 5 mm", 2.5, 0.005),
])
def test_written_as_text(text, value, size):
    found = Quantity(text)
    assert found.magnitude == pytest.approx(value) and u(found) == pytest.approx(size)
    assert type(found.magnitude) is float  # not a number of the uncertainties package


def test_the_uncertainties_packages_numbers_are_taken():
    assert u(Quantity(ufloat(2.5, 0.3), "m")) == pytest.approx(0.3)
    measured = Quantity(20.0, "mph").plus_minus(2.5)
    assert type(measured.magnitude) is float and u(measured) == pytest.approx(2.5)
    assert u(Quantity(20.0, "mph").plus_minus(0.1, relative=True)) == pytest.approx(2.0)
    assert u(Quantity(20.0, "mph").plus_minus("10 %")) == pytest.approx(2.0)


def test_typed_is_a_setting():
    with params.context(uncertainty={"typed": "half digit"}):
        assert u(Quantity(2.5, "m")) == pytest.approx(0.05)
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
        iter(a)  # not an array, as before: matplotlib asks this way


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
    # nothing is followed for values with no uncertainty: the same code runs as before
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


def test_digits_follow_the_uncertainty_shown_or_not():
    source = 'L = Quantity(2.50, "m")\nW = Quantity(0.5, "m")\nn = Quantity(3, "")\nA = L*W\nB = A/n'
    output, _ = _latex(source)
    assert r"L &=  2.50\ \mathrm{m}" in output and r"&= 1.3\ \mathrm{m}^{2}" in output
    assert r"&= 0.42\ \mathrm{m}^{2}" in output and r"\pm" not in output
    with params.context(display={"uncertainty": "results"}, styles={"uncertainty": None}):
        output, _ = _latex(source)
    assert r"L &=  \left(2.50 \pm 0.01\right)\ \mathrm{m}" in output
    assert r"&=  2.50\ \mathrm{m}  \cdot  0.5\ \mathrm{m}" in output  # substituted values: no ±
    assert r"&= \left(1.3 \pm 0.3\right)\ \mathrm{m}^{2}" in output
    with params.context(display={"uncertainty": "all"}, styles={"uncertainty": None}):
        output, _ = _latex(source)
    assert r"\left(2.50 \pm 0.01\right)\ \mathrm{m}  \cdot  \left(0.5 \pm 0.1\right)\ \mathrm{m}" in output
    with params.context(display={"uncertainty": "results", "uncertainty_form": "relative"}, styles={"uncertainty": None}):
        output, _ = _latex(source)
    assert r"L &=  2.50\ \mathrm{m} \pm 0.40\,\%" in output and r"&= 1.3\ \mathrm{m}^{2} \pm 20\,\%" in output


def test_a_number_of_figures_overrides():
    source = 'L = Quantity(2.50, "m")\nW = Quantity(0.5, "m")\nA = L*W/3'
    with params.context(display={"significant_figures": 4}):
        output, _ = _latex(source)
    assert r"&= 0.4167\ \mathrm{m}^{2}" in output
    output, _ = _latex(source + " #[sigfigs=3]")
    assert r"&= 0.417\ \mathrm{m}^{2}" in output and r"L &=  2.50\ \mathrm{m}" in output
    with params.context(display={"significant_figures": 4}):
        output, _ = _latex(source + " #[sigfigs=auto]")
    assert r"&= 0.42\ \mathrm{m}^{2}" in output


@pytest.mark.parametrize("number, place, parts", [
    ("442.46", 2, ("4", "42.46")), ("442.46", 0, ("442", ".46")), ("442.46", -1, ("442.4", "6")),
    ("-0.0423", -2, ("-0.04", "23")), ("442", 3, ("", "442")), ("-9.96", 1, ("-", "9.96")), ("2.5", -3, ("2.5", "")),
])
def test_a_number_is_cut_after_its_last_certain_digit(number, place, parts):
    assert _digits.split(number, place) == parts


def test_the_digits_past_the_last_certain_one_can_be_set_back():
    """With a set number of figures and a style for them; without a style the number is written whole"""
    q = Quantity(442.46, "W", uncertainty=110)
    shown = display.numeric_to_string
    with params.context(display={"significant_figures": 5}):
        assert shown(q) == r"442.46\ \mathrm{W}"
        with params.context(styles={"uncertain_digits": {"color": "gray"}}):
            assert shown(q) == r"4{\color{gray}{42.46}}\ \mathrm{W}"
            assert shown(Quantity(101325.0, "Pa", uncertainty=300)) == (
                r"1.013{\color{gray}{2}}\times 10^{5}\ \mathrm{Pa}")
            assert shown(Quantity([1.0, 2.2512], "m", uncertainty=0.1)) == (
                r"\begin{pmatrix}1.0 & 2.2{\color{gray}{512}}\end{pmatrix}\ \mathrm{m}")
            # an exact value, and a whole number, have none
            assert shown(Quantity(1/3, "m")) == r"0.33333\ \mathrm{m}" and shown(Quantity(80, "degC")).startswith("80\\")
    with params.context(styles={"uncertain_digits": {"color": "gray"}}):
        assert "gray" not in shown(q)  # "auto" doesn't show those digits


def test_a_table_sets_the_same_digits_back():
    kj.setup("thermo", units="kSI", T="K", quiet=True)
    kj.T[1] = Quantity(300.0, "K")
    kj.T[2] = Quantity(451.37, "K", uncertainty=3)
    with params.context(display={"significant_figures": 5}):
        assert "<td>451.4</td>" in kj.states.display(show=False)
        with params.context(styles={"uncertain_digits": {"color": "gray"}}):
            table = kj.states.display(show=False)
            assert '<td>451<span style="color: gray">.4</span></td>' in table and "<td>300.0</td>" in table
            from kilojoule.export._pdf import html_table_to_latex

            assert r"451{\color{gray}.4}" in html_table_to_latex(table)  # and in a PDF
            assert "451.4" in str(kj.states.to_pandas(formatted=True))
    kj.setup("thermo", quiet=True)


def test_a_marker_says_for_one_line():
    source = ('L = Quantity(2.50, "m") #[uncertainty=results]\n'
              'W = Quantity(0.5, "m") #[uncertainty=relative]\n'
              'A = L*W #[uncertainty=all uncertainty=relative]\n'
              'B = 2*A\n')
    with params.context(styles={"uncertainty": None}):
        output, _ = _latex(source)
    assert r"L &=  \left(2.50 \pm 0.01\right)\ \mathrm{m}" in output
    assert r"W &=  0.5\ \mathrm{m} \pm 20\,\%" in output
    assert r"2.50\ \mathrm{m} \pm 0.40\,\%  \cdot  0.5\ \mathrm{m} \pm 20\,\%" in output
    assert r"&= 2.5\ \mathrm{m}^{2}" in output and output.count(r"\pm") == 5
    with params.context(display={"uncertainty": "all"}):
        output, _ = _latex('L = Quantity(2.50, "m") #[uncertainty=none]')
    assert r"\pm" not in output


def test_a_marker_kilojoule_cant_read_says_so():
    from kilojoule.rubric._markers import marker_problem, parse_marker

    assert parse_marker("[uncertainty=sometimes]") is None
    assert "needs none, results or all, or absolute or relative" in marker_problem("[uncertainty=sometimes]")
    marker = parse_marker("[uncertainty=all uncertainty=relative sigfigs=4]")
    assert (marker.uncertainty, marker.uncertainty_form, marker.sigfigs) == ("all", "relative", 4)
    assert "repeats" in marker_problem("[uncertainty=all uncertainty=none]")
    assert "1 to 15 or auto" in marker_problem("[sigfigs=0]") and parse_marker("[sigfigs=auto]").sigfigs == "auto"


def test_the_uncertainty_has_a_style_of_its_own():
    assert styles.style("uncertainty") == styles.Style(color="gray", size="small")
    L = Quantity(2.50, "m")
    with params.context(display={"uncertainty": "results"}):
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


def test_powers_of_ten_temperatures_and_arrays():
    with params.context(display={"uncertainty": "results"}, styles={"uncertainty": None}):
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


def test_printing_follows_the_settings():
    L = Quantity(2.50, "m")
    assert str(L) == "2.50 m" and str(2*L) == "5.00 m" and str(L.exact()/3) == "0.83333 m"
    assert f"{L:.4f~P}" == "2.5000 m"  # a format of one's own is used as it is
    with params.context(display={"uncertainty": "results"}):
        assert str(L) == "(2.50 ± 0.01) m" and str(Quantity(25.0, "degC")) == "(25.0 ± 0.1) °C"
    with params.context(display={"uncertainty": "results", "uncertainty_form": "relative"}):
        assert str(L) == "2.50 m ± 0.40 %"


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


def test_a_formula_carries_it_and_so_does_a_root():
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
