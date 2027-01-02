"""Tests for the search for unknown values that each take a whole solution
to try, with plain functions in place of the solutions."""

import math

import numpy as np
import pytest

from kilojoule._showcalc import search
from kilojoule._showcalc.search import Range


def test_one_value_over_many_orders_of_magnitude():
    for exact in (3e-13, 0.0371, 1.0, 52.4, 8.1e5, 4e9):
        looked = search.one(lambda x, exact=exact: math.exp(-x/exact) - math.exp(-1), Range(0))
        assert looked.roots == pytest.approx([exact], rel=1e-5)
        assert len(looked.tried) < 60


def test_two_values_close_together():
    looked = search.one(lambda x: (math.log(x) - 1)**2 - 0.05, Range(0))
    assert looked.roots == pytest.approx([math.exp(1 - 0.05**0.5), math.exp(1 + 0.05**0.5)], rel=1e-5)
    near = search.one(lambda x: (math.log(x) - 1)**2 - 0.05, Range(0, guess=3.3))
    assert near.roots[0] == pytest.approx(math.exp(1 + 0.05**0.5), rel=1e-5)


def test_negative_values_and_bounds():
    def line(x):
        return 3*x + 700

    assert search.one(line, Range()).roots == pytest.approx([-700/3], rel=1e-5)
    assert search.one(line, Range(0)).roots == []  # one that can only be positive
    assert search.one(lambda x: x - 0.35, Range(0, 1)).roots == pytest.approx([0.35], rel=1e-5)
    looked = search.one(lambda x: x - 3, Range(0, 1))
    assert not looked.roots and 0 <= min(looked.tried) and max(looked.tried) <= 1


def test_no_value():
    looked = search.one(lambda x: 200 - 113*x/(1 + x) - 250, Range(0))
    assert looked.roots == []
    assert min(looked.differences) == pytest.approx(-163, abs=0.1) and max(looked.differences) == pytest.approx(-50, abs=0.1)
    assert looked.span() == pytest.approx(113, abs=0.1)

    def fails(x):
        raise ValueError("can't be")

    looked = search.one(fails, Range(0))
    assert looked.tried == [] and str(looked.why) == "can't be"


def test_values_that_cant_be_tried_are_passed_over():
    def difference(x):
        if x < 1e-3:
            raise ValueError("too thin")
        return math.log(x) - 2

    assert search.one(difference, Range(0)).roots == pytest.approx([math.exp(2)], rel=1e-5)


def test_several_values():
    def differences(x):
        first = x[0]*math.exp(-min(x[1], 700))
        return np.array([first - 2, x[0] + x[1] - 40]), np.array([max(first, 2), max(x[0] + x[1], 40)])

    within = [Range(0), Range(0)]
    found = search.several(differences, within)
    slopes = search.slopes(lambda x: differences(x)[0], found, within)
    found, holds = search.polished(lambda x: (differences(x)[0], np.full(2, 1e-10)), found, slopes)
    assert holds and np.max(np.abs(differences(found)[0])) <= 1e-10
    assert search.several(lambda x: (np.array([x[0] + 1, x[1] + 1]), x + 1), within) is None


def test_a_step_that_goes_too_far_is_shortened():
    def differences(x):
        if x[0] > 5:
            raise ValueError("too large")
        return np.array([x[0]**2 - 9]), np.array([1e-10])

    found, holds = search.polished(differences, np.array([1.0]), np.array([[0.5]]))
    assert holds and found == pytest.approx([3], abs=1e-9)
