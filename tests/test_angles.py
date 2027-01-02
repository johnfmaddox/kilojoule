"""Units of angle: a radian dropped from a product, and Hz as cycles per second"""

import numpy as np
import pytest

import kilojoule as kj
from kilojoule.units import Quantity


def exact(value, units):
    return Quantity(value, units, exact=True)


def units(quantity):
    return f"{quantity.units:~}"


OMEGA = exact(2.0, "rad/s")
ALPHA = exact(4.0, "rad/s^2")
R = exact(3.0, "m")
T = exact(2.0, "s")


# -- a radian that multiplies another unit


@pytest.mark.parametrize("product, value, shown", [
    (lambda: OMEGA*R, 6.0, "m / s"),
    (lambda: R*OMEGA, 6.0, "m / s"),
    (lambda: ALPHA*R, 12.0, "m / s ** 2"),
    (lambda: OMEGA**2*R, 12.0, "m / s ** 2"),
    (lambda: exact(6.0, "m/s")/OMEGA, 3.0, "m"),
    (lambda: 2*np.pi/OMEGA, np.pi, "s"),
    (lambda: np.sqrt(OMEGA**2*R**2), 6.0, "m / s"),
])
def test_a_radian_is_dropped_from_a_product(product, value, shown):
    found = product()
    assert units(found) == shown
    assert found.magnitude == pytest.approx(value)


@pytest.mark.parametrize("product, value, shown", [
    (lambda: 1*OMEGA, 2.0, "rad / s"),
    (lambda: OMEGA*T, 4.0, "rad"),
    (lambda: ALPHA*T**2/2, 8.0, "rad"),
    (lambda: ALPHA*T, 8.0, "rad / s"),
    (lambda: OMEGA**2, 4.0, "rad ** 2 / s ** 2"),
    (lambda: OMEGA/T, 1.0, "rad / s ** 2"),
])
def test_an_angle_alone_or_with_time_keeps_its_unit(product, value, shown):
    found = product()
    assert units(found) == shown
    assert found.magnitude == pytest.approx(value)


def test_torque_times_angular_speed_is_a_power():
    power = exact(10.0, "N*m")*exact(100.0, "rad/s")
    assert "rad" not in units(power)
    assert power.to("W").magnitude == pytest.approx(1000.0)


def test_an_angle_in_degrees_is_converted_before_it_is_dropped():
    arc = exact(30.0, "deg")*exact(2.0, "m")
    assert units(arc) == "m"
    assert arc.magnitude == pytest.approx(np.pi/3)


def test_a_speed_in_rpm_gives_a_velocity_per_second():
    speed = exact(1200.0, "rpm")*exact(0.1, "m")
    assert units(speed) == "m / s"
    assert speed.magnitude == pytest.approx(1200*2*np.pi/60*0.1)


def test_a_ratio_of_angles_in_different_units_is_a_number():
    ratio = exact(90.0, "deg")/exact(np.pi, "rad")
    assert ratio.dimensionless and not ratio.units._units
    assert ratio.magnitude == pytest.approx(0.5)


def test_units_as_typed_or_asked_for_keep_their_radian():
    stiffness = Quantity(500.0, "N*m/rad")
    assert "rad" in units(stiffness)
    assert "rad" in units(Quantity("500.0 N*m/rad"))
    found = exact(10.0, "N*m")/exact(0.1, "rad")
    assert "rad" not in units(found)
    assert "rad" in units(found.to("N*m/rad"))
    assert found.to("N*m/rad").magnitude == pytest.approx(100.0)


def test_a_steradian_is_not_an_angle_to_drop():
    assert "sr" in units(exact(5.0, "W/m^2/sr")*exact(2.0, "m^2"))


def test_arrays_and_vectors_follow_the_rule():
    speeds = Quantity(np.array([1.0, 2.0]), "rad/s")*Quantity(np.array([3.0, 4.0]), "m")
    assert units(speeds) == "m / s"
    assert units(np.multiply(Quantity(np.array([1.0, 2.0]), "rad/s"), Quantity(np.array([3.0, 4.0]), "m"))) == "m / s"
    omega = kj.vector([0, 0, 2.0], "rad/s")
    r = kj.vector([0.3, 0.4, 0.0], "m")
    v = kj.cross(omega, r)
    assert units(v) == "m / s"
    assert np.allclose(v.magnitude, [-0.8, 0.6, 0.0])


def test_multiplying_in_place_follows_the_rule():
    x = exact(2.0, "rad/s")
    x *= R
    assert units(x) == "m / s"
    assert x.magnitude == pytest.approx(6.0)


def test_the_uncertainty_is_converted_with_the_value():
    arc = Quantity(30.0, "deg", uncertainty=1.0)*exact(2.0, "m")
    assert arc.uncertainty.to("m").magnitude == pytest.approx(2.0*np.pi/180, rel=1e-6)
    # at zero, where the slope can't be had from the result's size
    arc = Quantity(0.0, "deg", uncertainty=1.0)*exact(2.0, "m")
    assert arc.uncertainty.to("m").magnitude == pytest.approx(2.0*np.pi/180, rel=1e-6)


# -- Hz


@pytest.mark.parametrize("value, source, target, expected", [
    (1.0, "Hz", "rad/s", 2*np.pi),
    (2*np.pi, "rad/s", "Hz", 1.0),
    (60.0, "rpm", "Hz", 1.0),
    (1.0, "kHz", "rpm", 60000.0),
    (1.0, "Hz", "deg/s", 360.0),
    (1.0, "Hz", "1/s", 1.0),
    (1.0, "1/s", "Hz", 1.0),
    (1.0, "1/s", "rad/s", 1.0),
    (60.0, "rpm", "rad/s", 2*np.pi),
])
def test_hertz_is_cycles_per_second_against_the_rate_of_an_angle(value, source, target, expected):
    assert exact(value, source).to(target).magnitude == pytest.approx(expected)


def test_a_frequency_from_a_period_or_a_speed_is_unchanged():
    assert (1/exact(0.5, "s")).to("Hz").magnitude == pytest.approx(2.0)
    assert (0.2*exact(10.0, "m/s")/exact(0.05, "m")).to("Hz").magnitude == pytest.approx(40.0)
    assert (exact(2.0, "m")*exact(3.0, "Hz")).to("m/s").magnitude == pytest.approx(6.0)


def test_hertz_converts_in_place_in_arrays_and_in_sums():
    f = exact(1.0, "Hz")
    f.ito("rad/s")
    assert f.magnitude == pytest.approx(2*np.pi)
    assert np.allclose(Quantity(np.array([1.0, 2.0]), "Hz").to("rad/s").magnitude, [2*np.pi, 4*np.pi])
    assert (exact(1.0, "Hz") + exact(2*np.pi, "rad/s")).to("Hz").magnitude == pytest.approx(2.0)


# -- what a %%kilojoule line shows


def _shown(source):
    from kilojoule.display import Calculations

    namespace = {"Quantity": Quantity, "pi": np.pi}
    return " ".join(Calculations(namespace=namespace, input_string=source).cell_output.split())


def test_a_dropped_radian_is_no_conversion_to_show():
    output = _shown('omega = Quantity(12, "rad/s")\nr = Quantity(0.15, "m", exact=True)\n'
                    'v = omega*r\nperiod = 2*pi/omega\n')
    assert "\\frac{ 1 }" not in output and "1\\ \\mathrm{rad}" not in output
    assert "1.8\\ \\frac{\\mathrm{m}}{\\mathrm{s}}" in output


def test_degrees_and_rpm_show_their_factor():
    output = _shown('r = Quantity(0.15, "m", exact=True)\narc = Quantity(30, "deg")*r\n')
    assert "57.29578\\ \\mathrm{deg}" in output
    output = _shown('r = Quantity(0.15, "m", exact=True)\nv_rim = Quantity(1200, "rpm")*r\n')
    assert "\\mathrm{rpm} \\cdot \\mathrm{s}" in output


def test_hertz_to_an_angular_speed_shows_two_pi():
    output = _shown('f = Quantity(50, "Hz")\nomega = f.to("rad/s")\n')
    assert "\\frac{ 6.283185\\ \\mathrm{rad}/\\mathrm{s} }{ 1\\ \\mathrm{Hz} }" in output
    assert "314.16" in output
