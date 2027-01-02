"""A vector whose elements are functions of a variable: its derivative,
element by element, and its length"""

import numpy as np
import pytest

import kilojoule as kj
from kilojoule._tensors._matrix import MixedArray, is_marked
from kilojoule.units import Quantity


def exact(value, units):
    return Quantity(value, units, exact=True)


@pytest.fixture
def t():
    return kj.Variable("s", name="t")


def at(value, t, seconds):
    return kj.at(value, t=exact(seconds, "s"))


def test_the_derivative_of_a_position_is_a_velocity_vector(t):
    r = kj.vector([exact(2.0, "m/s")*t, exact(1.0, "m/s^2")*t**2])
    v = kj.d(r)/kj.d(t)
    assert is_marked(v)
    assert f"{v.units:~}" == "m / s"
    assert np.allclose(np.asarray(at(v, t, 3.0).magnitude, dtype=float), [2.0, 6.0])


def test_the_second_derivative_either_way(t):
    r = kj.vector([exact(2.0, "m/s")*t, exact(1.0, "m/s^2")*t**2])
    once = kj.d(kj.d(r)/kj.d(t))/kj.d(t)
    twice = kj.d(r, 2)/kj.d(t)**2
    for a in (once, twice):
        assert f"{a.units:~}" == "m / s ** 2"
        assert np.allclose(np.asarray(a.magnitude, dtype=float), [0.0, 2.0])


def test_an_element_that_is_constant_has_a_derivative_of_zero(t):
    r = kj.vector([exact(2.0, "m/s")*t, exact(3.0, "m"), exact(0.5, "m/s^3")*t**3])
    v = at(kj.d(r)/kj.d(t), t, 2.0)
    assert np.allclose(np.asarray(v.magnitude, dtype=float), [2.0, 0.0, 6.0])


def test_motion_around_a_circle_against_omega_cross_r(t):
    omega, R = exact(1.5, "rad/s"), exact(0.25, "m")
    theta = omega*t
    r = kj.vector([R*kj.cos(theta), R*kj.sin(theta), 0*R])
    v = kj.d(r)/kj.d(t)
    crossed = kj.cross(kj.vector([0, 0, omega]), r)
    for seconds in (0.0, 0.4, 1.7):
        a, b = at(v, t, seconds), at(crossed, t, seconds)
        assert np.allclose(np.asarray(a.to("m/s").magnitude, dtype=float),
                           np.asarray(b.to("m/s").magnitude, dtype=float))
    acceleration = at(kj.d(r, 2)/kj.d(t)**2, t, 0.4)
    assert np.linalg.norm(np.asarray(acceleration.magnitude, dtype=float)) == pytest.approx(1.5**2*0.25)


def test_elements_in_units_of_their_own(t):
    q = kj.vector([exact(2.0, "m/s")*t, exact(0.1, "rad/s")*t])
    rate = kj.d(q)/kj.d(t)
    assert isinstance(rate, MixedArray)
    first, second = rate.items
    assert first.to("m/s").magnitude == pytest.approx(2.0)
    assert second.to("rad/s").magnitude == pytest.approx(0.1)


def test_the_derivative_of_a_matrix(t):
    theta = exact(1.5, "rad/s")*t
    turn = kj.matrix([[kj.cos(theta), -kj.sin(theta)], [kj.sin(theta), kj.cos(theta)]])
    rate = at(kj.d(turn)/kj.d(t), t, 0.0)
    assert np.allclose(np.asarray(rate.to("1/s").magnitude, dtype=float), [[0.0, -1.5], [1.5, 0.0]])


def test_the_length_of_a_vector_of_functions_is_a_function(t):
    r = kj.vector([exact(2.0, "m/s")*t, exact(1.0, "m/s^2")*t**2])
    speed = kj.norm(kj.d(r)/kj.d(t))
    assert f"{speed.units:~}" == "m / s"
    assert at(speed, t, 2.0).magnitude == pytest.approx((2.0**2 + 4.0**2)**0.5)
    # its derivative is the acceleration along the path
    along = at(kj.d(speed)/kj.d(t), t, 2.0)
    assert along.to("m/s^2").magnitude == pytest.approx(4.0*2.0/(2.0**2 + 4.0**2)**0.5)


def test_the_length_of_a_vector_of_numbers_is_unchanged():
    assert kj.norm(kj.vector([3.0, 4.0], "m")).magnitude == pytest.approx(5.0)


def test_the_uncertainty_of_a_coefficient_follows_the_derivative(t):
    r = kj.vector([Quantity(2.0, "m/s", uncertainty=0.1)*t, exact(1.0, "m/s^2")*t**2])
    v = at(kj.d(r)/kj.d(t), t, 2.0)
    assert np.allclose(np.asarray(v.uncertainty.to("m/s").magnitude, dtype=float), [0.1, 0.0])
