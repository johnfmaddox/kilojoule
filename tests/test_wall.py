"""
kj.wall: a wall's scales, the law of the wall, and the velocity across a
pipe in turbulent flow.

Each is checked against what it must satisfy (the sublayer's line near
the wall and the logarithmic law far from it; a pipe's profile adding up
to its flow rate), the same thing worked another way, and the formula
library's own entries.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from kilojoule import Quantity  # noqa: E402
from kilojoule import formulas as F  # noqa: E402
from kilojoule._uncertainty import _core as uncertainty  # noqa: E402
from kilojoule.pipes import _friction  # noqa: E402
from kilojoule.wall import B, KAPPA, PipeProfile, Wall  # noqa: E402

AIR = dict(rho=Quantity(12, "dg/L"), mu=Quantity(18, "uPa*s"))            # 1.2 kg/m^3, 1.8e-5 Pa s
WATER = dict(rho=Quantity(998, "kg/m^3"), mu=Quantity(1, "mPa*s"))


def SI(value, units=""):
    """A quantity's number in `units`, or its numbers for an array"""
    number = np.asarray(value.to(units).magnitude if hasattr(value, "to") else value, dtype=float)
    return number if number.ndim else float(number)


def test_a_wall_s_scales_are_its_shear_stress_s():
    wall = Wall(tau_w=Quantity(3, "Pa"), **AIR)
    u_tau = math.sqrt(3/1.2)
    assert SI(wall.u_tau, "m/s") == pytest.approx(u_tau) and SI(wall.viscous_length, "m") == pytest.approx(1.5e-5/u_tau)
    assert SI(wall.u_tau, "m/s") == pytest.approx(SI(F.friction_velocity(tau_w=Quantity(3, "Pa"), rho=AIR["rho"]), "m/s"))
    y = Quantity(2, "mm")
    assert SI(wall.y_plus(y)) == pytest.approx(0.002*u_tau/1.5e-5)
    assert SI(wall.y_plus(y)) == pytest.approx(SI(F.wall_coordinate(y=y, u_tau=wall.u_tau, nu=Quantity(1.5e-5, "m^2/s"))))
    # the distance at a value of y+, and back
    assert SI(wall.y_plus(wall.y(1))) == pytest.approx(1) and SI(wall.y([1, 30]), "m") == pytest.approx([1.5e-5/u_tau, 30*1.5e-5/u_tau])
    assert SI(wall.sublayer_thickness, "m") == pytest.approx(5*1.5e-5/u_tau)
    assert [wall.layer(wall.y(value)) for value in (2, 12, 200)] == ["viscous sublayer", "buffer layer", "logarithmic layer"]
    assert "friction velocity" in wall.table() and SI(wall.tau_w, "Pa") == 3
    with pytest.raises(ValueError, match="positive"):
        Wall(tau_w=Quantity(0, "Pa"), **AIR)
    with pytest.raises(ValueError, match="negative"):
        wall.u(Quantity(-1, "mm"))
    # an input that has units is a quantity: a plain number could be in any
    with pytest.raises(TypeError, match="given as a quantity"):
        wall.u(0.002)
    with pytest.raises(TypeError, match="given as a quantity"):
        Wall(tau_w=3, **AIR)


def test_spalding_s_formula_is_the_sublayer_s_line_and_the_logarithmic_law():
    wall = Wall(tau_w=Quantity(3, "Pa"), **AIR)
    # next to the wall the velocity is the distance, in wall units
    assert SI(wall.u_plus(0.5)) == pytest.approx(0.5, rel=1e-3) and SI(wall.u_plus(0)) == 0
    # far from it the logarithmic law
    for y_plus in (300, 3000):
        assert SI(wall.u_plus(y_plus)) == pytest.approx(math.log(y_plus)/KAPPA + B, rel=2e-3)
        assert SI(F.log_law_of_the_wall(y_plus=y_plus)) == pytest.approx(math.log(y_plus)/KAPPA + B)
    # between them it is below both, and rises steadily
    values = SI(wall.u_plus(np.geomspace(0.5, 3000, 60)))
    assert np.all(np.diff(values) > 0) and SI(wall.u_plus(11)) < min(11, math.log(11)/KAPPA + B)
    # the library's entry solves the same formula, which gives y+ from u+
    u = SI(wall.u_plus(40))
    k = KAPPA*u
    assert u + math.exp(-KAPPA*B)*(math.exp(k) - 1 - k - k*k/2 - k**3/6) == pytest.approx(40, rel=1e-10)
    assert SI(F.spalding_law_of_the_wall(y_plus=40)) == pytest.approx(u, rel=1e-8)
    assert SI(F.viscous_sublayer(y_plus=3)) == 3
    # a velocity, from the wall's scales
    y = Quantity(2, "mm")
    assert SI(wall.u(y), "m/s") == pytest.approx(SI(wall.u_tau, "m/s")*SI(wall.u_plus(wall.y_plus(y))))


def test_a_plate_s_and_a_pipe_s_walls_have_their_friction_s_shear_stress():
    plate = Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(15, "dm"), **AIR)
    Re = 1.2*20*1.5/1.8e-5
    assert SI(plate.tau_w, "Pa") == pytest.approx(0.0592*Re**-0.2*1.2*20**2/2)
    assert SI(plate.tau_w, "Pa") == pytest.approx(SI(F.flat_plate_turbulent_friction_local(Re_x=Re))*1.2*20**2/2)
    pipe = Wall.of_pipe(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), **WATER)
    assert SI(pipe.tau_w, "Pa") == pytest.approx(_friction(998*2*0.1/1e-3, 0.0)*998*2**2/8)
    assert plate.source == "plate" and pipe.source == "pipe" and Wall(tau_w=Quantity(3, "Pa"), **AIR).source is None
    names = lambda wall: {formula.id.split(".")[-1] for formula in wall.formulas}  # noqa: E731
    assert {"friction_velocity", "wall_coordinate", "spalding_law_of_the_wall"} <= names(pipe)
    assert "flat_plate_turbulent_friction_local" in names(plate) and "churchill_friction_factor" in names(pipe)


def test_a_pipe_s_profile_adds_up_to_its_flow_rate_by_either_law():
    profile = PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), **WATER)
    R = 0.05
    r = np.linspace(0, R, 40001)
    for law in ("wall", "power"):
        u = SI(profile.u(Quantity(r, "m"), law=law), "m/s")
        assert 2*np.trapezoid(u*r, r)/R**2 == pytest.approx(2, rel=1e-4)
        assert u[-1] == pytest.approx(0, abs=1e-9)
    assert SI(profile.u(Quantity(0, "cm")), "m/s") == pytest.approx(SI(profile.U_max, "m/s"))
    assert SI(profile.U_max_power, "m/s") == pytest.approx(2*8*15/(2*49))
    assert SI(profile.U_max_power, "m/s")*2*49/(8*15) == pytest.approx(SI(F.power_law_mean_velocity(U_max=profile.U_max_power), "m/s"))
    assert SI(F.turbulent_pipe_power_law(U_max=profile.U_max_power, r=Quantity(2.5, "cm"), R=Quantity(5, "cm")), "m/s") == pytest.approx(
        SI(profile.u(Quantity(2.5, "cm"), law="power"), "m/s"))
    # the friction factor the law of the wall gives is near the correlation's
    assert SI(profile.f) == pytest.approx(_friction(SI(profile.Re), 0.0), rel=0.1)
    assert SI(profile.wall.tau_w, "Pa") == pytest.approx(SI(profile.f)*998*2**2/8) and profile.wall.source == "profile"
    # a blunter power law has a lower velocity on the axis
    assert SI(PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), n=9, **WATER).U_max_power, "m/s") < SI(profile.U_max_power, "m/s")
    assert "power law" in profile.table()
    with pytest.raises(ValueError, match="isn't turbulent"):
        PipeProfile(V=Quantity(1, "cm/s"), D=Quantity(10, "cm"), **WATER)
    with pytest.raises(ValueError, match="'wall' or 'power'"):
        profile.u(Quantity(1, "cm"), law="log")
    with pytest.raises(ValueError, match="radius is from 0"):
        profile.u(Quantity(6, "cm"))


def test_an_uncertain_value_is_followed_and_the_steps_find_the_results_again():
    wall = Wall(tau_w=Quantity(3.0, "Pa", uncertainty=0.3), **AIR)
    y = Quantity(2, "mm")
    for value in (wall.u_tau, wall.viscous_length, wall.y(1), wall.y_plus(y), wall.u(y)):
        assert uncertainty.spread_of(value) is not None
    assert uncertainty.spread_of(Wall(tau_w=Quantity(3, "Pa"), **AIR).u(y)) is None
    profile = PipeProfile(V=Quantity(2.0, "m/s", uncertainty=0.1), D=Quantity(10, "cm"), **WATER)
    assert uncertainty.spread_of(profile.U_max) is not None and uncertainty.spread_of(profile.u(Quantity(1, "cm"))) is not None
    plate = Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(15, "dm"), **AIR)
    for distance, layer, word in ((plate.y(2), "viscous sublayer", "proportion"), (plate.y(12), "buffer layer", "Spalding"),
                                  (plate.y(200), "logarithmic layer", "logarithmic layer")):
        steps = plate.steps(distance)
        text = steps.markdown()
        assert plate.layer(distance) == layer and word in text
        assert SI(steps.values["u_tau"], "m/s") == pytest.approx(SI(plate.u_tau, "m/s"), rel=1e-8)
        assert SI(steps.values["u"], "m/s") == pytest.approx(SI(plate.u(distance), "m/s"), rel=0.02)
        assert SI(steps.values["y_1"], "mm") == pytest.approx(SI(plate.y(1), "mm"), rel=1e-8)
    steps = Wall.of_pipe(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), **WATER).steps()
    assert "friction factor" in steps.markdown() and "u_plus" not in steps.values


def test_each_draws_itself():
    plate = Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(15, "dm"), **AIR)
    axes = plate.plot(y=Quantity([50, 2000], "um"))
    assert axes.get_xscale() == "log" and axes.get_ylabel().startswith("Velocity")
    plt.close(axes.figure)
    plt.close(plate.plot().figure)
    plt.close(PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), **WATER).plot().figure)
    for name in ("friction_velocity", "wall_coordinate", "viscous_sublayer", "log_law_of_the_wall", "spalding_law_of_the_wall",
                 "turbulent_pipe_power_law", "power_law_mean_velocity"):
        assert F.get(f"fluids.{name}").figures, name
