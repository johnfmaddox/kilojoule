"""The uncertainty a correlation adds to what's calculated with it

A correlation is a fit to measurements, so its values are uncertain by the scatter its source states,
whatever the uncertainty of the values put in it. A law or a definition adds nothing. These tests
check the library's figures, that they're carried whichever symbol a formula is asked for and however
it's solved, and that the part they're of a result is shown by itself.
"""

import math

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import formulas
from kilojoule._params import ParameterError, params
from kilojoule._showcalc.unknowns import Unknown
from kilojoule.display import Calculations
from kilojoule.formulas import _accuracy
from kilojoule.formulas._formula import Formula
from kilojoule.units import Quantity

LIBRARY = [f for part in formulas.sets().values() for f in part]
CORRELATIONS = [f for f in LIBRARY if f.kind == "correlation"]


@pytest.fixture(autouse=True)
def _defaults():
    params.reset(user_file=False)
    kj.references._sources.clear()
    yield
    params.reset(user_file=False)
    kj.references._sources.clear()


def exact(value, units=""):
    return Quantity(value, units, exact=True)


def nusselt(Re=5e4, Pr=0.7):
    """Dittus and Boelter's, good to 25 %"""
    return formulas.dittus_boelter(Re_D=exact(Re), Pr=exact(Pr), process="heating")


def run(source, **options):
    space = {"Quantity": Quantity, "np": np, "kj": kj, "formulas": formulas, "Unknown": Unknown}
    shown = Calculations(namespace=space, input_string=source, return_latex=True, **options).cell_output
    return shown, space


def made(**changes):
    """A correlation written here: y = 2 x"""
    fields = {"name": "Mine", "kind": "correlation", "equation": "y = 2*x", "output": "y",
              "symbols": {"y": {}, "x": {}}, "references": ["Gnielinski1975"], **changes}
    return Formula("mine", **fields)


# --------------------------------------------------------------- the library


def test_every_correlation_says_how_accurate_it_is():
    silent = [f.id for f in CORRELATIONS if not f.uncertainty]
    assert not silent, f"give each an uncertainty, or say why there's none: {silent}"


def test_no_range_is_left_unsaid():
    # each example of each correlation is in a range that has a figure, or says there's none
    unsaid = []
    for f in CORRELATIONS:
        for example in f.examples:
            given = {**f.defaults, **example["given"], **example["expect"]}
            options = {name: value for name, value in given.items() if name in f.options}
            numbers = {name: float(value) for name, value in given.items() if isinstance(value, (int, float))}
            if not _accuracy.chosen(f.uncertainty, options, numbers):
                unsaid.append(f.id)
    assert not unsaid


def test_only_what_is_fitted_has_an_uncertainty():
    assert [f.id for f in LIBRARY if f.uncertainty and f.kind != "correlation"] == []
    for kind in ("law", "definition"):
        with pytest.raises(ValueError, match="exact"):
            made(kind=kind, uncertainty=[{"within": 10}])


def test_every_stated_figure_names_its_source():
    for f in CORRELATIONS:
        for row in f.uncertainty:
            if row.value is not None:
                assert row.source, f"{f.id}: who states {row.describe()}?"
                assert 0 < row.percent <= 100
            if row.source:
                assert f._reference(row.source) is not None, f"{f.id}: {row.source} isn't in the bibliography"


def test_no_figure_is_a_fraction_of_an_offset_temperature():
    # a percentage of 20 °C means nothing
    for f in CORRELATIONS:
        if any(row.value is not None for row in f.uncertainty):
            units = Quantity(1, f.symbols[f._uncertain].units or "")
            assert units._is_multiplicative, f.id


# ----------------------------------------------------------- what's stated


@pytest.mark.parametrize("stated, percent", [
    ({"within": 25}, 25),
    ({"within": 20, "covers": 90}, 20*1.95996/1.64485),
    ({"rms": 10}, 19.5996),
    ({"mean": 10}, 19.5996*math.sqrt(math.pi/2)),
    ({"mean": 90}, 100),
])
def test_a_figure_is_brought_to_a_95_percent_interval(stated, percent):
    f = made(uncertainty=[stated])
    assert f.uncertainty[0].percent == pytest.approx(percent, rel=1e-4)
    assert f(x=exact(3)).relative_uncertainty == pytest.approx(percent/100, rel=1e-4)


@pytest.mark.parametrize("stated, percent", [
    ({"within": 25}, 25/1.959964),
    ({"within": 20, "covers": 90}, 20/1.644854),
    ({"rms": 10}, 10),
    ({"mean": 10}, 10*math.sqrt(math.pi/2)),
])
def test_a_figure_is_brought_to_the_level_thats_set(stated, percent):
    f = made(uncertainty=[stated])
    with params.context(uncertainty={"level": 0.6826895}):  # one standard deviation to each side
        assert f.uncertainty[0].percent == pytest.approx(percent, rel=1e-4)
        assert f(x=exact(3)).relative_uncertainty == pytest.approx(percent/100, rel=1e-4)
        assert f"±{percent:.0f} %" in f.markdown()
    with params.context(uncertainty={"level": 0.99}):
        assert made(uncertainty=[{"within": 90}]).uncertainty[0].percent == 100  # and no more


@pytest.mark.parametrize("stated, says", [
    ({"within": -5}, "percentage"),
    ({"within": 5, "mean": 3}, "one of"),
    ({"about": 5}, "it takes"),
    ({"mean": 5, "covers": 90}, "covers goes with within"),
    ({"within": 5, "covers": 100}, "percentage"),
    ({"unstated": ""}, "says why"),
    ({"within": 5, "when": {"process": "heating"}}, "isn't one of its options"),
])
def test_a_figure_that_says_nothing_is_an_error(stated, says):
    with pytest.raises(ValueError, match=says):
        made(uncertainty=[stated])


def test_figures_by_range():
    f = made(uncertainty=[{"within": 10, "when": "x < 5"}, {"none": "exact there", "when": "x > 50"}, {"within": 30}])
    assert f(x=exact(1)).relative_uncertainty == pytest.approx(0.1)
    assert f(x=exact(100)).is_exact
    several = f(x=Quantity(np.array([1, 20, 100]), ""))
    assert (several.uncertainty/several).magnitude == pytest.approx([0.1, 0.3, 0])


# ------------------------------------------------------------- carried along


def test_a_correlation_adds_its_scatter_and_a_law_adds_nothing():
    Nu = nusselt()
    assert Nu.relative_uncertainty == pytest.approx(0.25)
    q = formulas.newton_cooling(h=exact(10, "W/m^2/K"), A_s=exact(2, "m^2"), T_s=exact(350, "K"), T_inf=exact(300, "K"))
    assert q.is_exact
    # with an uncertain input, the two add as independent causes do
    both = formulas.dittus_boelter(Re_D=Quantity(5e4, "", uncertainty="10 %"), Pr=exact(0.7), process="heating")
    assert both.relative_uncertainty == pytest.approx(math.hypot(0.25, 0.08), rel=1e-3)
    assert "Dittus" in both.uncertainty_budget()[0][0]


def test_two_values_of_one_correlation_are_off_together():
    assert (nusselt()/nusselt()).uncertainty.magnitude == pytest.approx(0, abs=1e-12)
    difference = nusselt(6e4) - nusselt(5e4)
    assert difference.relative_uncertainty == pytest.approx(0.25)


def test_asked_for_another_symbol():
    # Nu varies as Re^0.8, so Re is uncertain by 0.25/0.8
    given = {"Nu_D": exact(100), "Pr": exact(0.7), "process": "heating"}
    Re = formulas.dittus_boelter.evaluate("Re_D", **given)
    assert Re.relative_uncertainty == pytest.approx(0.25/0.8, rel=1e-3)
    again = formulas.dittus_boelter.solved_for("Re_D")(**given)
    assert again.uncertainty.magnitude == pytest.approx(Re.uncertainty.magnitude, rel=1e-3)
    assert (again/Re).uncertainty.magnitude == pytest.approx(0, abs=1e-6)


CALL = 'formulas.dittus_boelter(Re_D=Re, Pr=Quantity(0.7, "", exact=True), process="heating")'


@pytest.mark.parametrize("equations", [
    f'Nu == {CALL}',
    f'Nu_2 = {CALL}\nNu_2 == Nu',
    f'h = {CALL}*Quantity(2, "W/m^2/K")\nh == Quantity(200, "W/m^2/K")',
])
def test_solved_for(equations):
    _, space = run(f'Re = Unknown("", guess=4e4)\nNu = Quantity(100, "")\n{equations}\n', solve=True)
    assert space["Re"].relative_uncertainty == pytest.approx(0.25/0.8, rel=1e-3)


def test_a_function_a_correlation_gives():
    _, space = run('Re = kj.Variable("")\nNu = formulas.dittus_boelter(Re_D=Re, Pr=0.7, process="heating")\n'
                   'Nu_1 = Nu(Quantity(50000, ""))\n')
    assert space["Nu_1"].relative_uncertainty == pytest.approx(0.25, rel=1e-3)


# ------------------------------------------------------------ the setting


SHOWN = """Nu = formulas.dittus_boelter(Re_D=Quantity(5.0e4, ""), Pr=Quantity(0.70, ""), process="heating")
h = Nu*Quantity(1.5, "W/m^2/K", uncertainty="1 %")  #[show=ru]
"""


def test_its_part_is_shown_by_itself():
    params["display.show"] = "SNru"
    shown, space = run(SHOWN)
    assert r"\mathrm{corr}" in shown
    assert str(space["h"]).count("±") == 2 and "_corr" in str(space["h"])
    # the value itself, by contrast, is rounded by the whole only where the two are written together
    total = space["h"].relative_uncertainty
    assert total == pytest.approx(math.hypot(0.25, 0.01, 0.016, 0.4*0.01/0.7), rel=1e-2)
    params["uncertainty.correlations"] = "combined"
    shown, space = run(SHOWN)
    assert r"\mathrm{corr}" not in shown and str(space["h"]).count("±") == 1
    assert space["h"].relative_uncertainty == pytest.approx(total)


@pytest.mark.usefixtures("whole_last_digit")
def test_the_value_is_rounded_by_its_inputs():
    values = {}
    for choice in ("separate", "off", "combined"):
        params["uncertainty.correlations"] = choice
        given = formulas.dittus_boelter(Re_D=Quantity(5.00e4, ""), Pr=Quantity(0.705, ""), process="heating")
        exactly = formulas.dittus_boelter(Re_D=50000, Pr=exact(0.7), process="heating")
        with params.context(display={"show": "SNru"}):
            values[choice] = (str(given*1), str(exactly*1))
        assert values[choice][0].startswith(str(given*1))  # the same digits with the ± hidden
    assert values["separate"] == ("114.86 ± 0.19 ± 29_corr", "114.54 ± 29_corr")
    assert values["off"] == ("114.86 ± 0.19", "114.54")
    assert values["combined"] == ("115 ± 29", "115 ± 29")


def test_the_two_parts_can_be_read():
    Nu = formulas.dittus_boelter(Re_D=Quantity(5.00e4, ""), Pr=Quantity(0.705, ""), process="heating")
    h = Nu*Quantity(0.0263, "W/m/K")/Quantity(0.0200, "m")
    assert h.correlation_uncertainty.to("W/m^2/K").magnitude == pytest.approx(0.25*h.magnitude, rel=1e-9)
    assert math.hypot(h.input_uncertainty.magnitude, h.correlation_uncertainty.magnitude) == pytest.approx(
        h.uncertainty.magnitude)
    assert Quantity(2.5, "m").correlation_uncertainty.magnitude == 0
    assert Quantity(2.5, "m", exact=True).input_uncertainty.magnitude == 0
    assert (Nu/Nu).correlation_uncertainty.magnitude == 0


@pytest.mark.usefixtures("whole_last_digit")
def test_each_part_has_colors_of_its_own():
    params["display.show"] = "SNru"
    for role, color in (("uncertain_digits", "blue"), ("uncertainty", "blue"), ("correlation_digits", "orange"),
                        ("correlation_uncertainty", "orange")):
        params[f"styles.{role}"] = {"color": color}
    Nu = formulas.dittus_boelter(Re_D=Quantity(5.00e4, ""), Pr=Quantity(0.705, ""), process="heating")
    from kilojoule.display import numeric_to_string

    assert numeric_to_string(Nu*1) == (r"1{\color{orange}{14}}{\color{blue}{.86}}\:{\color{blue}{\pm\:0.19}}"
                                       r"\:{\color{orange}{\pm\:29_{\mathrm{corr}}}}")
    params["display.correlation_label"] = ""
    assert "corr" not in numeric_to_string(Nu*1) and "corr" not in str(Nu*1)
    with pytest.raises(ParameterError):
        params["display.correlation_label"] = "$x$"


def test_each_part_is_propagated_by_itself():
    source = SHOWN.replace('process="heating")', 'process="heating")  #[show=ruU]').replace("[show=ru]", "[show=ruU]")
    shown, _ = run(source)
    first, second = r"u_{h} &=", r"u_{h,\,\mathrm{corr}} &="
    assert first in shown and second in shown and shown.index(first) < shown.index(second)
    assert r"u_{Nu,\,\text{Dittus–Boelter}}" in shown  # where it arises
    # Nu's uncertainty from the correlation goes into the coefficient's and k's doesn't
    assert r"u_{Nu,\,\mathrm{corr}}" in shown[shown.index(second):]
    params["uncertainty.correlations"] = "combined"
    shown, _ = run(source)
    assert first in shown and r"\mathrm{corr}" not in shown


def test_no_label_where_no_correlation_was_used():
    shown, space = run('A = Quantity(2.5, "m")*Quantity(2, "m")  #[show=ru]\n')
    assert r"\pm" in shown and "corr" not in shown and "corr" not in str(space["A"])


def test_turned_off():
    params["uncertainty.correlations"] = "off"
    assert nusselt().is_exact
    uncertain = formulas.dittus_boelter(Re_D=Quantity(5e4, "", uncertainty="10 %"), Pr=exact(0.7), process="heating")
    assert uncertain.relative_uncertainty == pytest.approx(0.08, rel=1e-3)
    params["uncertainty.correlations"] = "separate"
    params["uncertainty.track"] = False
    assert nusselt().is_exact
    with pytest.raises(ParameterError):
        params["uncertainty.correlations"] = "hidden"


# --------------------------------------------------------------- the notes


def test_a_formula_says_how_accurate_it_is():
    shown = formulas.dittus_boelter.markdown()
    assert "**Uncertainty:**" in shown and "±25 %" in shown
    none = next(f for f in CORRELATIONS if {row.measure for row in f.uncertainty} == {"unstated"})
    assert "no published figure was found" in none.markdown()
    assert "ncertainty" not in formulas.newton_cooling.markdown()


def test_the_sources_list_the_figures_and_what_has_none():
    nusselt()
    sources = kj.Sources()
    assert "(uncertainty)" in str(sources) and not sources.unstated
    f = made(uncertainty=[{"unstated": "the paper gives none"}])
    assert f(x=exact(3)).is_exact
    sources = kj.Sources()
    assert sources.unstated == {"Mine": "the paper gives none"}
    assert "Mine" in sources.markdown() and "the paper gives none" in sources.markdown()


def test_only_the_range_used_is_noted():
    f = made(uncertainty=[{"within": 10, "when": "x < 5"}, {"unstated": "no data there"}])
    f(x=exact(1))
    assert not kj.Sources().unstated
    f(x=exact(9))
    assert kj.Sources().unstated == {"Mine": "no data there"}


def test_the_footnote_of_a_calculation_is_for_its_values():
    def note(Re):
        shown, _ = run(f'Nu = formulas.churchill_bernstein(Re_D=Quantity({Re}, ""), Pr=Quantity(0.7, ""))\n')
        assert 'Churchill–Bernstein (Churchill and Bernstein, 1977):<sup data-kilojoule-note="1">†</sup>' in shown
        return shown.split('<small data-kilojoule-note="1"><sup>†</sup> ')[1].split("</small>")[0]

    assert note(8000) == "Uncertainty of Churchill–Bernstein: ±10 % (Lienhard V and Lienhard IV, 2024, p. 392)."
    assert note(100000) == "Uncertainty of Churchill–Bernstein: ±20 % (Lienhard V and Lienhard IV, 2024, p. 391)."
    assert note(1000000) == "No published uncertainty was found for Churchill–Bernstein."
    # an equation shown without values says them all
    shown, _ = run("#= formulas.churchill_bernstein\n")
    assert "Uncertainty of Churchill–Bernstein: ±10 % to ±20 %, depending on its range (" in shown


def test_a_correlation_used_twice_in_a_cell_has_one_footnote():
    shown, _ = run('Nu_1 = formulas.churchill_bernstein(Re_D=Quantity(8000, ""), Pr=Quantity(0.7, ""))\n'
                   'Nu_2 = formulas.churchill_bernstein(Re_D=Quantity(9000, ""), Pr=Quantity(0.7, ""))\n'
                   'Nu_3 = formulas.dittus_boelter(Re_D=Quantity(20000, ""), Pr=Quantity(0.7, ""), process="heating")\n')
    assert shown.count('<sup data-kilojoule-note="1">†</sup>') == 2
    assert shown.count('<sup data-kilojoule-note="2">‡</sup>') == 1
    assert shown.count("<small data-kilojoule-note=") == 2


def test_a_law_has_no_footnote():
    shown, _ = run('q = formulas.newton_cooling(h=Quantity(25, "W/m^2/K"), A_s=Quantity(2, "m^2"), '
                   'T_s=Quantity(80, "degC"), T_inf=Quantity(20, "degC"))\n')
    assert shown.startswith("Newton's law of cooling:\n") and "data-kilojoule-note" not in shown
