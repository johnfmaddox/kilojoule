"""
    test_uneven_uncertainty
    ~~~~~~~~~~~~~~~~~~~~~~~
    An uncertainty given by its two sides, ``(+0.02, -0.01)``: what its
    trials are, how it's shown, and what's done with it where Monte Carlo
    is off.
"""

import math
import pickle
import statistics
import warnings

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity, params
from kilojoule._uncertainty import _check, _core, _monte_carlo
from kilojoule.display import Calculations

TWO_SIDED = statistics.NormalDist().inv_cdf(0.975)


@pytest.fixture(autouse=True)
def nothing_said_yet(monkeypatch):
    """Each test starts with no warning given: outside a notebook, one is
    given once for a line"""
    monkeypatch.setattr(_check, "_said", (None, set()))


@pytest.fixture
def monte_carlo():
    with params.context(uncertainty={"monte_carlo": True}):
        yield


@pytest.fixture
def many_trials():
    """For a result compared with another evaluation of it. Which trials it gets depends on how many values the tests
    before it made, and by chance 10,000 of them can be further off than the comparison allows"""
    with params.context(uncertainty={"monte_carlo": True, "trials": 100_000}):
        yield


def _uneven(value=1.00, up=0.02, down=0.01, units="m"):
    return Quantity(value, units, uncertainty=(+up, -down))


def _ends(value):
    return [float(end.magnitude) for end in value.interval]


def _lognormal(up, down, count=2_000_000, seed=5):
    """An independent evaluation: a lognormal distribution moved to have
    its median at 0 and 2.5 % of itself beyond `up` and beyond -`down`"""
    scale, shape = up*down/(up - down), math.log(up/down)/TWO_SIDED
    return scale*np.expm1(shape*np.random.default_rng(seed).standard_normal(count))


# ------------------------------------------------------------------ giving it


@pytest.mark.usefixtures("monte_carlo")
class TestGivingIt:
    @pytest.mark.parametrize("sides", [(+0.02, -0.01), (-0.01, +0.02), (0.02, -0.01), ("+2 %", "-1 %"),
                                       ("2 cm", "-10 mm"), ("+2 cm", "\N{MINUS SIGN}1 cm")])
    def test_either_order_and_as_text(self, sides):
        x = Quantity(1.00, "m", uncertainty=sides)
        assert x.magnitude == 1.00 and _ends(x) == pytest.approx([0.99, 1.02], abs=1e-12)

    def test_as_quantities_of_a_temperature(self):
        T = Quantity(25.0, "degC", uncertainty=(Quantity(0.5, "K"), Quantity(-0.2, "K")))
        assert _ends(T) == pytest.approx([24.8, 25.5]) and f"{T.uncertainty.units:~P}" == "Δ°C"

    def test_plus_minus(self):
        x = Quantity(1.00, "m")
        assert _ends(x.plus_minus((+0.02, -0.01))) == pytest.approx([0.99, 1.02])
        assert _ends(Quantity(2.00, "m").plus_minus((+0.02, -0.01), relative=True)) == pytest.approx([1.98, 2.04])
        assert x.is_exact or _ends(x) != pytest.approx([0.99, 1.02])  # a copy: x is as it was

    def test_the_two_sides_alike_are_a_plain_uncertainty(self):
        x = Quantity(1.00, "m", uncertainty=(+0.02, -0.02))
        assert _ends(x) == pytest.approx([0.98, 1.02]) and float(x.uncertainty.magnitude) == pytest.approx(0.02)
        assert "to" not in str(x)

    def test_each_element_of_an_array(self):
        lengths = Quantity([1.0, 2.0, 4.0], "m", uncertainty=("+2 %", "-1 %"))
        low, high = (end.magnitude for end in lengths.interval)
        assert low == pytest.approx([0.99, 1.98, 3.96]) and high == pytest.approx([1.02, 2.04, 4.08])
        assert _ends(lengths[2]) == pytest.approx([3.96, 4.08])
        mixed = Quantity([1.0, 2.0], "m", uncertainty=(np.array([0.02, 0.03]), np.array([-0.01, -0.03])))
        assert _ends(mixed[0]) == pytest.approx([0.99, 1.02]) and _ends(mixed[1]) == pytest.approx([1.97, 2.03])
        # each element is its own: their sum is narrower than three times one of them
        assert float(Quantity([1.0, 1.0, 1.0], "m", uncertainty=(+0.02, -0.01)).sum().uncertainty.magnitude) < 0.03

    @pytest.mark.parametrize("sides, says", [
        ((0.02, 0.01), "the lower with a minus sign"), ((+0.02, -0.0), "each more than zero"),
        (("+2 %", "1 %"), "the lower with a minus sign"), ((-0.02, -0.01), "given by its two sides"),
        (("+0 %", "-1 %"), "more than zero")])
    def test_sides_that_arent_two_sides(self, sides, says):
        with pytest.raises(ValueError, match=says):
            Quantity(1.00, "m", uncertainty=sides)

    def test_an_exact_value_has_none(self):
        with pytest.raises(TypeError, match="exact or has an uncertainty"):
            Quantity(1.00, "m", uncertainty=(+0.02, -0.01), exact=True)

    def test_a_pair_for_an_array_of_two_is_still_one_for_each(self):
        pair = Quantity([1.0, 2.0], "m", uncertainty=(0.1, 0.2))
        assert list(pair.uncertainty.magnitude) == pytest.approx([0.1, 0.2])


# ------------------------------------------------------------------ its trials


@pytest.mark.usefixtures("monte_carlo")
class TestItsTrials:
    def test_as_many_above_the_value_as_below(self):
        trials = _uneven().trials.magnitude
        assert np.median(trials) == pytest.approx(1.0, abs=1e-5)
        assert np.mean(trials > 1.02) == pytest.approx(0.025, abs=2e-4)
        assert np.mean(trials < 0.99) == pytest.approx(0.025, abs=2e-4)

    def test_they_are_a_lognormal_distribution_from_a_lowest_value(self):
        trials, check = _uneven().trials.magnitude - 1.0, _lognormal(0.02, 0.01)
        assert trials.mean() == pytest.approx(check.mean(), abs=2e-5) and trials.std() == pytest.approx(check.std(), rel=5e-3)
        assert trials.min() > -0.02  # the lowest it can be: up*down/(up - down) below the value
        assert np.quantile(trials, [0.1, 0.3, 0.7, 0.9]) == pytest.approx(np.quantile(check, [0.1, 0.3, 0.7, 0.9]), abs=3e-5)

    def test_the_longer_side_can_be_below(self):
        trials = _uneven(up=0.01, down=0.03).trials.magnitude - 1.0
        assert np.median(trials) == pytest.approx(0.0, abs=1e-5) and trials.mean() < 0 and trials.max() < 0.015
        mirrored = _uneven(up=0.03, down=0.01).trials.magnitude - 1.0
        assert np.sort(trials) == pytest.approx(np.sort(-mirrored))

    @pytest.mark.parametrize("level", [0.68, 0.95])
    def test_the_sides_hold_the_level(self, level):
        with params.context(uncertainty={"monte_carlo": True, "level": level}):
            x = _uneven()
            trials = x.trials.magnitude
            assert np.mean((trials > 0.99) & (trials < 1.02)) == pytest.approx(level, abs=3e-4)
            assert _ends(x) == pytest.approx([0.99, 1.02])

    def test_the_uncertainty_is_half_of_the_two_together(self):
        x = _uneven()
        assert float(x.uncertainty.magnitude) == pytest.approx(0.015) and x.relative_uncertainty == pytest.approx(0.015)

    def test_it_is_the_same_again_and_after_pickling(self):
        x = _uneven()
        assert np.array_equal(x.trials.magnitude, x.trials.magnitude)
        spread = pickle.loads(pickle.dumps(_core.spread_of(x)))
        assert _monte_carlo.draws_of(spread, ()) == pytest.approx(x.trials.magnitude - 1.0, abs=1e-15)


# ------------------------------------------------------------------ what follows from it


@pytest.mark.usefixtures("monte_carlo")
class TestWhatFollows:
    def test_a_sum_of_four(self, many_trials):
        four = [_uneven() for _ in range(4)]
        total = four[0] + four[1] + four[2] + four[3]
        check = sum(_lognormal(0.02, 0.01, seed=seed) for seed in range(4))
        assert total.magnitude == 4.0
        # the true interval isn't the two sides added in quadrature, +0.040 and -0.020
        assert _ends(total) == pytest.approx(4 + np.quantile(check, [0.025, 0.975]), abs=1.5e-3)
        assert _ends(total)[0] < 3.9795

    def test_through_a_curve(self):
        x = _uneven(value=0.5, up=0.2, down=0.1, units="")
        assert _ends(1/x) == pytest.approx([1/0.7, 1/0.4], rel=2e-3)
        assert _ends(x**2) == pytest.approx([0.16, 0.49], rel=2e-3)

    def test_the_other_way_round_for_a_negative(self):
        x = _uneven()
        assert _ends(-x) == pytest.approx([-1.02, -0.99], abs=2e-5) and _ends(Quantity(3, "m") - 2*x) == pytest.approx(
            [0.96, 1.02], abs=5e-5)

    def test_what_two_values_share_stays_shared(self):
        x = _uneven()
        assert (x - x).magnitude == 0 and (x - x).is_exact
        assert _ends(x + x) == pytest.approx([1.98, 2.04], abs=5e-5)

    def test_with_an_even_one(self, many_trials):
        total = _uneven() + Quantity(2.00, "m", uncertainty=0.03)
        check = _lognormal(0.02, 0.01) + 0.03/TWO_SIDED*np.random.default_rng(9).standard_normal(2_000_000)
        assert _ends(total) == pytest.approx(3 + np.quantile(check, [0.025, 0.975]), abs=1.5e-3)

    def test_a_value_calculated_before_monte_carlo_was_on(self, many_trials):
        with params.context(uncertainty={"monte_carlo": False}), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x = _uneven()
            y = 2*x + Quantity(1.00, "m", uncertainty=0.01)
        assert _ends(x) == pytest.approx([0.99, 1.02])
        check = 2*_lognormal(0.02, 0.01) + 0.01/TWO_SIDED*np.random.default_rng(9).standard_normal(2_000_000)
        assert _ends(y) == pytest.approx(3 + np.quantile(check, [0.025, 0.975]), abs=1.5e-3)

    def test_a_list_of_values_put_together(self, monkeypatch):
        monkeypatch.setattr(_core, "_MAX_GATHERED", 2)
        with params.context(uncertainty={"monte_carlo": False}), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            together = kj.vector([_uneven(), -_uneven(), _uneven(up=0.01, down=0.01)])
        low, high = (end.magnitude for end in together.interval)
        assert low == pytest.approx([0.99, -1.02, 0.99], abs=3e-5) and high == pytest.approx([1.02, -0.99, 1.01], abs=3e-5)


# ------------------------------------------------------------------ showing it


def _shown(source, **options):
    namespace = {"kj": kj, "Quantity": Quantity}
    return Calculations(namespace=namespace, input_string=source, **options).cell_output, namespace


@pytest.mark.usefixtures("plain_digits")
class TestShowingIt:
    @pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
    def test_by_its_two_ends_with_the_digits_it_was_given(self, monte_carlo):
        assert str(_uneven()) == "1.00 m"
        with params.context(display={"uncertainty": "result"}):
            assert str(_uneven()) == "1.00 (0.99 to 1.02) m"
            assert str(_uneven(up=0.025, down=0.010)) == "1.000 (0.990 to 1.025) m"
            assert str(Quantity(2.50e5, "Pa", uncertainty=(+4e3, -1e3))) == "(2.50 (2.49 to 2.54))e+05 Pa"

    def test_in_a_cell(self, monte_carlo):
        output, _ = _shown("L = Quantity(1.00, 'm', uncertainty=(+0.02, -0.01))\nA = L**2\n", uncertainty="result")
        assert r"L &=  1.00\ {\color{gray}{{\scriptstyle (0.99\ \mathrm{to}\ 1.02)}}}\ \mathrm{m}" in output
        assert r"(0.980\ \mathrm{to}\ 1.040)" in output

    def test_a_result_has_the_digits_of_its_own_uncertainty(self, monte_carlo):
        with params.context(display={"uncertainty": "result"}):
            # two digits of half its width, whether it comes from an even uncertainty or from two sides
            assert str(1/Quantity(25, "m", uncertainty=8)) == "0.040 (0.030 to 0.059) 1/m"
            assert str(_uneven()/3) == "0.3333 (0.3300 to 0.3400) m"
            assert str(_uneven()**2) == "1.000 (0.980 to 1.040) m²"

    def test_nearly_even_is_a_plus_minus(self, monte_carlo):
        with params.context(display={"uncertainty": "result"}):
            assert "to" not in str(_uneven(up=0.021, down=0.020)) and "±" in str(_uneven(up=0.021, down=0.020))


# ------------------------------------------------------------------ without Monte Carlo


class TestWithoutMonteCarlo:
    def test_it_is_taken_as_half_of_the_two_together_and_says_so(self):
        with pytest.warns(_core.UncertaintyWarning, match=r"\+0.02 and -0.01 m, is followed by Monte Carlo only.*± 0.015 m"):
            x = _uneven()
        assert float(x.uncertainty.magnitude) == pytest.approx(0.015) and _ends(x) == pytest.approx([0.985, 1.015])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y = 2*_uneven() + _uneven()
        assert float(y.uncertainty.magnitude) == pytest.approx(math.hypot(0.03, 0.015))

    def test_an_array_says_it_without_the_numbers(self):
        with pytest.warns(_core.UncertaintyWarning, match="taken as a ± of half of its two sides together"):
            Quantity([1.0, 2.0], "m", uncertainty=("+2 %", "-1 %"))

    def test_nothing_is_said_with_monte_carlo_or_with_no_uncertainties(self, monte_carlo):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _uneven()
            with params.context(uncertainty={"track": False}):
                assert Quantity(1.00, "m", uncertainty=(+0.02, -0.01)).is_exact

    def test_a_line_says_it_once(self):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            for _ in range(3):
                _uneven()
        assert len(said) == 1

    def test_a_cell_says_it_unless_its_by_monte_carlo(self):
        source = "L = Quantity(1.00, 'm', uncertainty=(+0.02, -0.01))\n"
        with pytest.warns(_core.UncertaintyWarning, match="followed by Monte Carlo only"):
            _shown(source)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _shown(source, uncertainty="monte-carlo")
