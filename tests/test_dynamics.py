"""kj.dynamics: a projectile's flight against closed forms and against the
formula library, its aiming, its uncertainty, its steps and its picture"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import kilojoule as kj
from kilojoule import formulas, params
from kilojoule._showcalc import unknowns
from kilojoule.units import Quantity

G = 9.81


def SI(value, units):
    return Quantity(value, units, exact=True)


def g():
    return SI(G, "m/s^2")


def number(quantity, units):
    return float(quantity.to(units).magnitude)


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    plt.close("all")
    unknowns.reset()
    params.reset(user_file=False)


def test_reached_as_kj_dynamics():
    from kilojoule import dynamics

    assert kj.dynamics is dynamics


# ---------------------------------------------------------------- projectile


@pytest.mark.parametrize("speed, degrees", [(20.0, 30.0), (12.5, 45.0), (40.0, 72.0)])
def test_a_flight_over_level_ground_against_the_closed_forms(speed, degrees):
    shot = kj.dynamics.Projectile(v_0=SI(speed, "m/s"), angle=SI(degrees, "deg"), g=g())
    theta = math.radians(degrees)
    assert number(shot.range, "m") == pytest.approx(speed**2*math.sin(2*theta)/G)
    assert number(shot.time_of_flight, "s") == pytest.approx(2*speed*math.sin(theta)/G)
    assert number(shot.peak_height, "m") == pytest.approx((speed*math.sin(theta))**2/(2*G))
    assert number(shot.impact_speed, "m/s") == pytest.approx(speed)
    assert number(shot.impact_angle, "deg") == pytest.approx(-degrees)


def test_the_tool_and_the_formulas_it_names_agree():
    v_0, theta = SI(20.0, "m/s"), SI(30.0, "deg")
    shot = kj.dynamics.Projectile(v_0=v_0, angle=theta, g=g())
    assert {f.id for f in shot.formulas} >= {"projectile_height", "projectile_horizontal_position",
                                            "projectile_vertical_velocity", "projectile_peak_height"}
    assert number(shot.range, "m") == pytest.approx(number(formulas.projectile_range(v_0=v_0, theta=theta, g=g()), "m"))
    assert number(shot.time_of_flight, "s") == pytest.approx(
        number(formulas.projectile_time_of_flight(v_0=v_0, theta=theta, g=g()), "s"))
    assert number(shot.peak_height, "m") == pytest.approx(
        number(formulas.projectile_peak_height(v_0=v_0, theta=theta, g=g()), "m"))
    then = shot.at(t=SI(1.2, "s"))
    assert number(then.y, "m") == pytest.approx(
        number(formulas.projectile_height(v_0=v_0, theta=theta, t=SI(1.2, "s"), g=g()), "m"))
    assert number(then.y, "m") == pytest.approx(
        number(formulas.projectile_trajectory(x=then.x, v_0=v_0, theta=theta, g=g()), "m"))


def test_a_launch_from_a_height_lands_where_its_height_is_zero():
    cliff = kj.dynamics.Projectile(v_0=SI(15.0, "m/s"), angle=SI(20.0, "deg"), y_0=SI(30.0, "m"), g=g())
    landing = cliff.impact
    assert number(landing.y, "m") == pytest.approx(0.0, abs=1e-9)
    assert number(landing.x, "m") == pytest.approx(number(cliff.range, "m"))
    # energy: the speed it lands with is the launch speed and the fall's together
    assert number(cliff.impact_speed, "m/s") == pytest.approx(math.sqrt(15.0**2 + 2*G*30.0))
    assert number(cliff.peak_height, "m") == pytest.approx(30.0 + (15.0*math.sin(math.radians(20.0)))**2/(2*G))
    assert number(cliff.peak.v_y, "m/s") == pytest.approx(0.0, abs=1e-12)


def test_a_launch_downward_has_its_peak_at_the_launch():
    drop = kj.dynamics.Projectile(v_0=SI(10.0, "m/s"), angle=SI(-25.0, "deg"), y_0=SI(12.0, "m"), g=g())
    assert number(drop.peak_height, "m") == pytest.approx(12.0)
    assert number(drop.impact.y, "m") == pytest.approx(0.0, abs=1e-9)


def test_gravity_is_standard_unless_given():
    shot = kj.dynamics.Projectile(v_0=SI(20.0, "m/s"), angle=SI(45.0, "deg"))
    assert number(shot.g, "m/s^2") == pytest.approx(9.80665)
    assert number(shot.range, "m") == pytest.approx(400/9.80665)
    moon = kj.dynamics.Projectile(v_0=SI(20.0, "m/s"), angle=SI(45.0, "deg"), g=SI(1.62, "m/s^2"))
    assert number(moon.range, "m") == pytest.approx(400/1.62)


def test_an_instant_by_time_or_by_distance():
    shot = kj.dynamics.Projectile(v_0=SI(20.0, "m/s"), angle=SI(30.0, "deg"), g=g())
    by_time = shot.at(t=SI(1.0, "s"))
    by_distance = shot.at(x=by_time.x)
    assert number(by_distance.t, "s") == pytest.approx(1.0)
    assert np.allclose(np.asarray(by_time.velocity.to("m/s").magnitude, dtype=float),
                       [20*math.cos(math.radians(30)), 10 - G])
    assert np.allclose(np.asarray(by_time.position.to("m").magnitude, dtype=float),
                       [number(by_time.x, "m"), number(by_time.y, "m")])
    assert number(by_time.speed, "m/s") == pytest.approx(math.hypot(20*math.cos(math.radians(30)), 10 - G))
    with pytest.raises(TypeError, match="one of them"):
        shot.at()
    with pytest.raises(ValueError, match="after the launch"):
        shot.at(t=SI(-1.0, "s"))


# -- aiming


def test_two_angles_reach_a_range_and_add_to_ninety_degrees():
    low = kj.dynamics.Projectile(v_0=SI(20.0, "m/s"), range=SI(30.0, "m"), g=g())
    high = kj.dynamics.Projectile(v_0=SI(20.0, "m/s"), range=SI(30.0, "m"), g=g(), path="high")
    assert number(low.range, "m") == pytest.approx(30.0) and number(high.range, "m") == pytest.approx(30.0)
    assert number(low.angle, "deg") < 45 < number(high.angle, "deg")
    assert number(low.angle, "deg") + number(high.angle, "deg") == pytest.approx(90.0)
    assert [number(a, "deg") for a in low.angles] == pytest.approx([number(a, "deg") for a in high.angles])
    assert number(high.time_of_flight, "s") > number(low.time_of_flight, "s")


def test_an_angle_that_was_given_is_the_only_one():
    shot = kj.dynamics.Projectile(v_0=SI(20.0, "m/s"), angle=SI(30.0, "deg"))
    assert len(shot.angles) == 1


def test_a_path_through_a_target_above_the_launch():
    target = (SI(25.0, "m"), SI(4.0, "m"))
    for path in ("low", "high"):
        shot = kj.dynamics.Projectile(v_0=SI(22.0, "m/s"), target=target, y_0=SI(1.5, "m"), g=g(), path=path)
        assert number(shot.at(x=target[0]).y, "m") == pytest.approx(4.0)
    speed = kj.dynamics.Projectile(angle=SI(40.0, "deg"), target=target, y_0=SI(1.5, "m"), g=g())
    assert number(speed.at(x=target[0]).y, "m") == pytest.approx(4.0)
    assert {f.id for f in speed.formulas} >= {"projectile_trajectory"}


def test_a_point_out_of_reach_says_how_far_it_gets():
    with pytest.raises(ValueError, match="can't reach a point 30 m away.*farthest"):
        kj.dynamics.Projectile(v_0=SI(5.0, "m/s"), range=SI(30.0, "m"))
    with pytest.raises(ValueError, match="line of sight"):
        kj.dynamics.Projectile(angle=SI(5.0, "deg"), target=(SI(10.0, "m"), SI(5.0, "m")))


@pytest.mark.parametrize("arguments, error, message", [
    ({"v_0": 20, "angle": SI(30.0, "deg")}, TypeError, "given as a quantity"),
    ({"v_0": SI(20.0, "m/s")}, TypeError, "launch speed and the launch angle"),
    ({"v_0": SI(20.0, "m/s"), "angle": SI(30.0, "deg"), "range": SI(10.0, "m")}, TypeError, "one of them"),
    ({"v_0": SI(20.0, "m/s"), "range": SI(10.0, "m"), "target": (SI(1.0, "m"), SI(1.0, "m"))}, TypeError, "not both"),
    ({"v_0": SI(20.0, "m/s"), "angle": SI(30.0, "kg")}, ValueError, "units that convert"),
    ({"v_0": SI(-2.0, "m/s"), "angle": SI(30.0, "deg")}, ValueError, "positive"),
    ({"v_0": SI(20.0, "m/s"), "angle": SI(95.0, "deg")}, ValueError, "between -90 and 90"),
    ({"v_0": SI(20.0, "m/s"), "range": SI(10.0, "m"), "path": "middle"}, ValueError, "'low' or 'high'"),
])
def test_what_it_refuses(arguments, error, message):
    with pytest.raises(error, match=message):
        kj.dynamics.Projectile(**arguments)


# -- uncertainty, steps, picture


def test_uncertainty_reaches_the_range_as_first_order_gives_it():
    shot = kj.dynamics.Projectile(v_0=Quantity(20.0, "m/s", uncertainty=0.5),
                                  angle=Quantity(30.0, "deg", uncertainty=1.0), g=g())
    R = 400*math.sin(math.radians(60))/G
    expected = math.hypot(2*R/20*0.5, 2*400*math.cos(math.radians(60))/G*math.radians(1.0))
    assert number(shot.range.uncertainty, "m") == pytest.approx(expected, rel=0.02)
    assert number(shot.at(t=SI(1.0, "s")).x.uncertainty, "m") > 0
    exact = kj.dynamics.Projectile(v_0=SI(20.0, "m/s"), angle=SI(30.0, "deg"), g=g())
    assert exact.range.is_exact


@pytest.mark.parametrize("arguments", [
    {"v_0": SI(20.0, "m/s"), "angle": SI(30.0, "deg")},
    {"v_0": SI(15.0, "m/s"), "angle": SI(20.0, "deg"), "y_0": SI(30.0, "m")},
    {"v_0": SI(10.0, "m/s"), "angle": SI(-25.0, "deg"), "y_0": SI(12.0, "m")},
    {"v_0": SI(20.0, "m/s"), "range": SI(30.0, "m"), "path": "high"},
    {"v_0": SI(22.0, "m/s"), "target": (SI(25.0, "m"), SI(4.0, "m")), "y_0": SI(1.5, "m")},
    {"angle": SI(40.0, "deg"), "target": (SI(25.0, "m"), SI(4.0, "m")), "y_0": SI(1.5, "m")},
])
def test_the_steps_done_by_hand_give_what_the_tool_gives(arguments):
    shot = kj.dynamics.Projectile(**arguments, g=g())
    steps = shot.steps()
    shown = steps.markdown()
    found = steps.values
    assert number(found["R"], "m") == pytest.approx(number(shot.range, "m"))
    assert number(found["t_f"], "s") == pytest.approx(number(shot.time_of_flight, "s"))
    assert number(found["v_f"], "m/s") == pytest.approx(number(shot.impact_speed, "m/s"))
    assert number(found["theta_f"], "deg") == pytest.approx(number(shot.impact_angle, "deg"))
    assert number(found["theta"], "deg") == pytest.approx(number(shot.angle, "deg"))
    assert number(found["v_0"], "m/s") == pytest.approx(number(shot.v_0, "m/s"))
    assert "**A projectile.**" in shown and "Traceback" not in shown


def test_a_line_that_ends_in_the_tool_shows_its_steps():
    from kilojoule.display import Calculations

    namespace = {"kj": kj, "Quantity": Quantity}
    shown = Calculations(namespace=namespace, input_string=(
        "shot = kj.dynamics.Projectile(v_0=Quantity(20, 'm/s'), angle=Quantity(30, 'deg'))\nshot\n")).cell_output
    assert "**A projectile.**" in shown and r"t_{f}" in shown


def test_it_draws_and_tabulates():
    shot = kj.dynamics.Projectile(v_0=SI(15.0, "m/s"), angle=SI(20.0, "deg"), y_0=SI(30.0, "m"))
    ax = shot.plot()
    assert len(ax.lines) >= 3 and len(ax.patches) == 3  # the path, the ground and the marks; three velocities
    assert len(shot.plot(vectors=False).patches) == 0
    own = plt.subplots()[1]
    assert shot.plot(own) is own
    assert "range = " in shot.table() and "<table>" in shot._repr_html_()
    assert repr(shot).startswith("Projectile(v_0=15 m/s")
