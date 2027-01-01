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


# -------------------------------------------------------------------- motion


@pytest.fixture
def t():
    return kj.Variable("s", name="t")


def at(motion, seconds):
    state = motion.at(SI(seconds, "s"))
    return [float(q.to_base_units().magnitude) for q in (state.s, state.v, state.a)]


def test_from_a_position_the_others_are_its_rates(t):
    motion = kj.dynamics.Motion(s=SI(1.0, "m/s^3")*t**3 - SI(6.0, "m/s^2")*t**2 + SI(9.0, "m/s")*t, time=t)
    assert motion.given == "s" and motion.time is t
    for seconds in (0.0, 1.5, 4.0):
        assert at(motion, seconds) == pytest.approx(
            [seconds**3 - 6*seconds**2 + 9*seconds, 3*seconds**2 - 12*seconds + 9, 6*seconds - 12])
    assert f"{motion.v.units:~}" == "m / s" and f"{motion.a.units:~}" == "m / s ** 2"


def test_from_an_acceleration_with_where_it_starts(t):
    motion = kj.dynamics.Motion(a=SI(6.0, "m/s^3")*t - SI(4.0, "m/s^2"), v_0=SI(2.0, "m/s"), s_0=SI(1.0, "m"), time=t)
    assert at(motion, 0.0) == pytest.approx([1.0, 2.0, -4.0])
    assert at(motion, 3.0) == pytest.approx([27 - 18 + 6 + 1, 27 - 12 + 2, 14.0])


def test_a_constant_acceleration_against_the_librarys_relations():
    a_c, v_0, s_0, time = SI(-2.5, "m/s^2"), SI(12.0, "m/s"), SI(5.0, "m"), SI(4.0, "s")
    motion = kj.dynamics.Motion(a=a_c, v_0=v_0, s_0=s_0)
    state = motion.at(time)
    assert number(state.v, "m/s") == pytest.approx(
        number(formulas.constant_acceleration_velocity(v_0=v_0, a_c=a_c, t=time), "m/s"))
    assert number(state.s, "m") == pytest.approx(
        number(formulas.constant_acceleration_position(s_0=s_0, v_0=v_0, a_c=a_c, t=time), "m"))
    assert {f.id for f in motion.formulas} >= {"constant_acceleration_velocity", "particle_velocity"}
    assert [number(stop, "s") for stop in motion.stops()] == pytest.approx([4.8])
    # the velocity is zero where the third relation says it is
    assert number(motion.at(motion.stops()[0]).s, "m") == pytest.approx(
        number(formulas.constant_acceleration_speed(v=SI(0.0, "m/s"), v_0=v_0, a_c=a_c, s_0=s_0), "m"))


def test_a_start_at_another_time(t):
    motion = kj.dynamics.Motion(v=SI(3.0, "m/s^2")*t, s_0=SI(10.0, "m"), t_0=SI(2.0, "s"), time=t)
    assert number(motion.at(SI(2.0, "s")).s, "m") == pytest.approx(10.0)
    assert number(motion.at(SI(4.0, "s")).s, "m") == pytest.approx(10.0 + 1.5*(16 - 4))
    assert [number(stop, "s") for stop in motion.stops()] == []  # it stops at t = 0, before it starts


def test_the_stops_and_the_distance_of_a_particle_that_turns_back(t):
    motion = kj.dynamics.Motion(s=SI(1.0, "m/s^3")*t**3 - SI(6.0, "m/s^2")*t**2 + SI(9.0, "m/s")*t, time=t)
    assert [number(stop, "s") for stop in motion.stops()] == pytest.approx([1.0, 3.0])
    assert [number(stop, "s") for stop in motion.stops(until=SI(2.0, "s"))] == pytest.approx([1.0])
    start, end = SI(0.0, "s"), SI(4.0, "s")
    assert number(motion.displacement(start, end), "m") == pytest.approx(4.0)
    assert number(motion.distance(start, end), "m") == pytest.approx(12.0)  # 4 out, 4 back, 4 out
    assert number(motion.average_velocity(start, end), "m/s") == pytest.approx(1.0)
    assert number(motion.average_speed(start, end), "m/s") == pytest.approx(3.0)
    with pytest.raises(ValueError, match="earlier time"):
        motion.distance(end, start)


def test_a_velocity_that_isnt_a_polynomial_needs_a_time_to_look_to(t):
    motion = kj.dynamics.Motion(s=SI(0.2, "m")*kj.sin(SI(3.0, "rad/s")*t), time=t)
    with pytest.raises(ValueError, match="until="):
        motion.stops()
    stops = [number(stop, "s") for stop in motion.stops(until=SI(2.0, "s"))]
    assert stops == pytest.approx([math.pi/6, math.pi/2])
    # a quarter of a swing out and back: twice the amplitude
    assert number(motion.distance(SI(0.0, "s"), SI(math.pi/3, "s")), "m") == pytest.approx(0.4)


def test_a_turn_about_an_axis_is_the_same_motion():
    spin = kj.dynamics.Motion(a=SI(4.0, "rad/s^2"), v_0=SI(0.0, "rad/s"), s_0=SI(0.0, "rad"))
    state = spin.at(SI(3.0, "s"))
    assert number(state.s, "rad") == pytest.approx(18.0) and number(state.v, "rad/s") == pytest.approx(12.0)
    assert number(state.s, "turn") == pytest.approx(18/(2*math.pi))


def test_a_variable_of_ones_own():
    tau = kj.Variable("min", name="tau")
    motion = kj.dynamics.Motion(v=SI(2.0, "m/min^2")*tau, s_0=SI(0.0, "m"), time=tau)
    assert motion.time is tau
    assert number(motion.at(SI(3.0, "min")).s, "m") == pytest.approx(9.0)
    assert number(motion.at(SI(120.0, "s")).s, "m") == pytest.approx(4.0)


def test_uncertainty_follows_a_motion():
    motion = kj.dynamics.Motion(a=Quantity(-2.5, "m/s^2", uncertainty=0.1), v_0=Quantity(12.0, "m/s", uncertainty=0.2),
                                s_0=SI(0.0, "m"))
    state = motion.at(SI(4.0, "s"))
    assert number(state.v.uncertainty, "m/s") == pytest.approx(math.hypot(0.2, 0.1*4.0), rel=0.02)
    assert number(state.s.uncertainty, "m") == pytest.approx(math.hypot(0.2*4.0, 0.1*8.0), rel=0.02)


def test_uncertainty_follows_a_rate_that_comes_out_constant(t):
    motion = kj.dynamics.Motion(s=Quantity(2.0, "m/s", uncertainty=0.1)*t, time=t)
    state = motion.at(SI(3.0, "s"))
    assert number(state.v, "m/s") == pytest.approx(2.0)
    assert number(state.v.uncertainty, "m/s") == pytest.approx(0.1)
    assert number(state.s.uncertainty, "m") == pytest.approx(0.3)
    assert number(state.a, "m/s^2") == 0.0


@pytest.mark.parametrize("arguments, error, message", [
    ({}, TypeError, "one of s=, v= and a="),
    ({"a": SI(1.0, "m/s^2")}, TypeError, "needs s_0= and v_0="),
    ({"v": SI(1.0, "m/s")}, TypeError, "needs s_0="),
    ({"a": SI(1.0, "m/s^2"), "v_0": SI(1.0, "m/s"), "s_0": SI(1.0, "s")}, ValueError, "starting position must be in m"),
    ({"a": 2.0, "v_0": SI(1.0, "m/s"), "s_0": SI(1.0, "m")}, TypeError, "with units"),
    ({"a": SI(1.0, "m/s^2"), "v_0": SI(1.0, "m/s"), "s_0": SI(1.0, "m"), "time": SI(1.0, "s")}, TypeError, "kj.Variable"),
])
def test_what_a_motion_refuses(arguments, error, message):
    with pytest.raises(error, match=message):
        kj.dynamics.Motion(**arguments)


def test_a_start_that_follows_from_what_is_given_is_refused(t):
    with pytest.raises(TypeError, match="isn't needed"):
        kj.dynamics.Motion(s=SI(1.0, "m/s")*t, v_0=SI(1.0, "m/s"), time=t)
    with pytest.raises(TypeError, match="give the time it is a function of"):
        kj.dynamics.Motion(s=SI(1.0, "m/s")*t)
    x = kj.Variable("m", name="x")
    with pytest.raises(ValueError, match="not of the time t alone"):
        kj.dynamics.Motion(s=SI(1.0, "m/s")*t + x, time=t)


@pytest.mark.parametrize("make", [
    lambda t: kj.dynamics.Motion(s=SI(1.0, "m/s^3")*t**3 - SI(6.0, "m/s^2")*t**2 + SI(9.0, "m/s")*t, time=t),
    lambda t: kj.dynamics.Motion(v=SI(3.0, "m/s^2")*t, s_0=SI(10.0, "m"), t_0=SI(2.0, "s"), time=t),
    lambda t: kj.dynamics.Motion(a=SI(6.0, "m/s^3")*t - SI(4.0, "m/s^2"), v_0=SI(2.0, "m/s"), s_0=SI(1.0, "m"), time=t),
    lambda t: kj.dynamics.Motion(a=SI(-2.5, "m/s^2"), v_0=SI(12.0, "m/s"), s_0=SI(5.0, "m"), time=t),
])
def test_a_motions_steps_done_by_hand_give_what_it_gives(t, make):
    from kilojoule import dynamics

    motion = make(t)
    steps = motion.steps()
    shown = steps.markdown()
    assert "**Motion along a line.**" in shown and "Traceback" not in shown
    probe = SI(3.0, "s")
    state = motion.at(probe)
    for name, expected in (("s", state.s), ("v", state.v)):
        found = dynamics._at(dynamics._expression(steps.values[name]), motion.time, "t", probe)
        assert float(found.to_base_units().magnitude) == pytest.approx(float(expected.to_base_units().magnitude))


def test_a_motion_draws_three_graphs_and_tabulates(t):
    motion = kj.dynamics.Motion(s=SI(1.0, "m/s^3")*t**3 - SI(6.0, "m/s^2")*t**2 + SI(9.0, "m/s")*t, time=t)
    axes = motion.plot(until=SI(4.0, "s"))
    assert len(axes) == 3 and axes[0].get_ylabel() == "position, m" and axes[2].get_xlabel() == "time, s"
    assert all(len(ax.lines) >= 4 for ax in axes)  # the curve, the zero line and the two stops
    with pytest.raises(ValueError, match="after the motion's start"):
        motion.plot(until=SI(0.0, "s"))
    assert "velocity = " in motion.table() and "<table>" in motion._repr_html_()
    assert repr(motion) == "Motion(from its position, a function of t)"


# ---------------------------------------------------------------------- path


def vector_numbers(vector, units):
    return np.asarray(vector.to(units).magnitude, dtype=float)


def parabola(t):
    """x = 2 t, y = t²: the path y = x²/4"""
    return kj.dynamics.Path(kj.vector([SI(2.0, "m/s")*t, SI(1.0, "m/s^2")*t**2]), time=t)


def test_a_paths_velocity_and_acceleration_are_the_positions_rates(t):
    path = parabola(t)
    point = path.at(SI(1.5, "s"))
    assert np.allclose(vector_numbers(point.r, "m"), [3.0, 2.25])
    assert np.allclose(vector_numbers(point.v, "m/s"), [2.0, 3.0])
    assert np.allclose(vector_numbers(point.a, "m/s^2"), [0.0, 2.0])
    assert number(point.speed, "m/s") == pytest.approx(math.hypot(2.0, 3.0))


def test_the_parts_of_the_acceleration_along_and_across_the_path(t):
    path = parabola(t)
    point = path.at(SI(1.0, "s"))
    # v = (2, 2), a = (0, 2): half of a along v, half across
    assert number(point.a_t, "m/s^2") == pytest.approx(math.sqrt(2))
    assert number(point.a_n, "m/s^2") == pytest.approx(math.sqrt(2))
    assert number(point.a_t, "m/s^2")**2 + number(point.a_n, "m/s^2")**2 == pytest.approx(4.0)
    # the tangential part is the rate of the speed
    rate = kj.d(path.speed)/kj.d(t)
    assert number(kj.at(rate, t=SI(1.0, "s")), "m/s^2") == pytest.approx(number(point.a_t, "m/s^2"))


def test_the_radius_of_curvature_against_the_librarys_formula(t):
    path = parabola(t)
    point = path.at(SI(1.0, "s"))  # x = 2 m on y = x²/4: slope 1, its rate 1/2 per m
    expected = formulas.path_radius_of_curvature(slope=1.0, bend=SI(0.5, "1/m"))
    assert number(point.rho, "m") == pytest.approx(number(expected, "m"))
    assert number(point.a_n, "m/s^2") == pytest.approx(
        number(formulas.normal_acceleration(v=point.speed, rho=point.rho), "m/s^2"))


def test_motion_around_a_circle(t):
    R, omega = SI(0.25, "m"), SI(1.5, "rad/s")
    circle = kj.dynamics.Path(kj.vector([R*kj.cos(omega*t), R*kj.sin(omega*t)]), time=t)
    # a constant speed, so nothing along the path; all of it toward the center
    assert number(circle.speed, "m/s") == pytest.approx(0.375)
    assert number(circle.a_t, "m/s^2") == pytest.approx(0.0, abs=1e-12)
    assert number(circle.a_n, "m/s^2") == pytest.approx(1.5**2*0.25)
    assert number(circle.rho, "m") == pytest.approx(0.25)
    assert number(circle.v_r, "m/s") == pytest.approx(0.0, abs=1e-12)
    assert number(circle.v_theta, "m/s") == pytest.approx(0.375)
    assert number(circle.a_r, "m/s^2") == pytest.approx(-1.5**2*0.25)


def test_polar_parts_against_the_librarys_formulas(t):
    r_0, r_dot, theta_dot = SI(0.1, "m"), SI(0.05, "m/s"), SI(2.0, "rad/s")
    spiral = kj.dynamics.Path.polar(r=r_0 + r_dot*t, theta=theta_dot*t, time=t)
    point = spiral.at(SI(1.5, "s"))
    r = SI(0.175, "m")
    assert number(point.v_r, "m/s") == pytest.approx(0.05)
    assert number(point.v_theta, "m/s") == pytest.approx(number(formulas.transverse_velocity(r=r, omega=theta_dot), "m/s"))
    assert number(point.a_r, "m/s^2") == pytest.approx(
        number(formulas.radial_acceleration(r_ddot=SI(0.0, "m/s^2"), r=r, omega=theta_dot), "m/s^2"))
    assert number(point.a_theta, "m/s^2") == pytest.approx(
        number(formulas.transverse_acceleration(r=r, alpha=SI(0.0, "rad/s^2"), r_dot=r_dot, omega=theta_dot), "m/s^2"))
    assert number(spiral.at(SI(1.5, "s")).speed, "m/s") == pytest.approx(math.hypot(0.05, 0.35))


def test_a_path_in_space_has_no_polar_parts(t):
    helix = kj.dynamics.Path(kj.vector([SI(1.0, "m")*kj.cos(SI(2.0, "rad/s")*t), SI(1.0, "m")*kj.sin(SI(2.0, "rad/s")*t),
                                        SI(0.5, "m/s")*t]), time=t)
    point = helix.at(SI(0.7, "s"))
    assert number(point.speed, "m/s") == pytest.approx(math.hypot(2.0, 0.5))
    assert number(point.a_n, "m/s^2") == pytest.approx(4.0)
    assert number(point.rho, "m") == pytest.approx((4.0 + 0.25)/4.0)
    assert not hasattr(point, "v_r")
    with pytest.raises(AttributeError, match="in a plane"):
        helix.v_theta


def test_one_path_seen_from_another(t):
    a = kj.dynamics.Path(kj.vector([SI(3.0, "m/s")*t, SI(0.0, "m")]), time=t)
    b = kj.dynamics.Path(kj.vector([SI(1.0, "m"), SI(2.0, "m/s")*t]), time=t)
    seen = b.relative_to(a).at(SI(2.0, "s"))
    assert np.allclose(vector_numbers(seen.r, "m"), [1.0 - 6.0, 4.0])
    assert np.allclose(vector_numbers(seen.v, "m/s"), [-3.0, 2.0])
    with pytest.raises(TypeError, match="same time"):
        b.relative_to(kj.dynamics.Path(kj.vector([SI(1.0, "m"), SI(1.0, "m")]), time=kj.Variable("s", name="u")))


@pytest.mark.parametrize("r, message, error", [
    (lambda t: SI(1.0, "m/s")*t, "vector of two or three", TypeError),
    (lambda t: kj.vector([SI(1.0, "m/s")*t, SI(0.1, "rad/s")*t]), "vector of two or three", TypeError),
    (lambda t: kj.vector([SI(1.0, "m/s")*t, SI(1.0, "m/s")*kj.Variable("s", name="u")]), "not of the time t alone",
     ValueError),
])
def test_what_a_path_refuses(t, r, message, error):
    with pytest.raises(error, match=message):
        kj.dynamics.Path(r(t), time=t)
    with pytest.raises(TypeError, match="kj.Variable"):
        kj.dynamics.Path(kj.vector([SI(1.0, "m"), SI(1.0, "m")]), time=SI(1.0, "s"))


def test_uncertainty_follows_a_path(t):
    path = kj.dynamics.Path(kj.vector([Quantity(2.0, "m/s", uncertainty=0.1)*t, SI(1.0, "m/s^2")*t**2]), time=t)
    point = path.at(SI(1.0, "s"))
    assert np.allclose(np.asarray(point.v.uncertainty.to("m/s").magnitude, dtype=float), [0.1, 0.0])
    # speed = sqrt(vx² + vy²): its change with vx is vx/speed
    assert number(point.speed.uncertainty, "m/s") == pytest.approx(0.1*2/math.hypot(2, 2), rel=0.02)


def test_a_paths_steps_done_by_hand_give_what_it_gives(t):
    path = parabola(t)
    steps = path.steps(SI(1.0, "s"))
    shown = steps.markdown()
    assert "**Motion along a curved path.**" in shown and "Traceback" not in shown
    point, found = path.at(SI(1.0, "s")), steps.values
    for name in ("speed", "a_t", "a_n", "rho"):
        assert float(found[f"{name}_1"].to_base_units().magnitude) == pytest.approx(
            float(getattr(point, name).to_base_units().magnitude)), name
    straight = kj.dynamics.Path(kj.vector([SI(2.0, "m/s")*t, SI(1.0, "m/s")*t]), time=t)
    assert "the path is straight" in straight.steps().markdown()


def test_a_path_draws_and_tabulates(t):
    path = parabola(t)
    ax = path.plot(until=SI(3.0, "s"))
    assert len(ax.patches) == 6  # a velocity and an acceleration at each of three instants
    assert len(path.plot(until=SI(3.0, "s"), at=[]).patches) == 0
    assert len(path.plot(until=SI(3.0, "s"), at=[SI(1.0, "s")]).patches) == 2
    with pytest.raises(ValueError, match="after the start"):
        path.plot(until=SI(0.0, "s"))
    assert "speed = " in path.table() and "<table>" in path._repr_html_()
    assert repr(path) == "Path(2 components, a function of t)"
