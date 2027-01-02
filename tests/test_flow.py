"""
kj.flow: a plane flow's velocity field with its stream function,
potential, vorticity, acceleration, stagnation points, streamlines,
pressure and forces; the potential flows that add up to a half body, an
oval and a cylinder; and the panel method.

Each is checked against a closed form, a conservation law, or the same
thing worked another way: a stream function against the velocity it gives
back, a force against the Kutta-Joukowski theorem, a panel solution
against the exact flow around a cylinder.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import kilojoule as kj  # noqa: E402
from kilojoule import Quantity  # noqa: E402
from kilojoule import formulas as F  # noqa: E402
from kilojoule._uncertainty import _core as uncertainty  # noqa: E402

x = kj.Variable("m", name="x")
y = kj.Variable("m", name="y")
xy = kj.Cartesian(x, y)
r = kj.Variable("m", name="r")
theta = kj.Variable("rad", name="theta")
polar = kj.Cylindrical(r, theta)


def SI(value, units):
    return float(value.to(units).magnitude)


def at(value, px, py):
    """A field of x and y at a point, in its own units"""
    return float(kj.at(value, x=Quantity(px, "m"), y=Quantity(py, "m")).magnitude)


def point(px, py):
    return {"x": Quantity(px, "m"), "y": Quantity(py, "m")}


def converging():
    """A flow that speeds up along x and closes in along y"""
    return kj.flow.Field(kj.vector([Quantity(8.0, "m/s") + Quantity(3.0, "1/s")*x, -Quantity(3.0, "1/s")*y]), xy)


# ------------------------------------------------------------------- fields

def test_a_stream_function_and_a_potential_give_the_velocity_back():
    flow = converging()
    assert flow.is_incompressible and flow.is_irrotational
    assert SI(flow.divergence, "1/s") == 0 and SI(flow.vorticity, "1/s") == 0
    for px, py in ((2.0, 1.0), (-0.7, 3.2)):
        u, v = 8 + 3*px, -3*py
        assert at(kj.d(flow.psi)/kj.d(y), px, py) == pytest.approx(u) and at(-kj.d(flow.psi)/kj.d(x), px, py) == pytest.approx(v)
        assert at(kj.d(flow.phi)/kj.d(x), px, py) == pytest.approx(u) and at(kj.d(flow.phi)/kj.d(y), px, py) == pytest.approx(v)
    # the acceleration is the velocity's change along the particle's path
    there = flow.at(**point(2.0, 1.0))
    assert [SI(part, "m/s^2") for part in there.acceleration] == pytest.approx([3*14, 9*1])
    assert SI(there.speed, "m/s") == pytest.approx(math.hypot(14, 3)) and SI(there.psi, "m^2/s") == pytest.approx(14.0)
    strain = flow.strain_rate
    assert [SI(strain[0, 0], "1/s"), SI(strain[1, 1], "1/s"), SI(strain[0, 1], "1/s")] == [3, -3, 0]
    assert flow.stagnation_points()[0]["x"].magnitude == pytest.approx(-8/3)


def test_a_flow_that_does_not_conserve_mass_or_that_turns_has_no_such_function():
    swelling = kj.flow.Field(kj.vector([Quantity(2.5, "1/s")*x + Quantity(0.44, "1/s")*y,
                                        -Quantity(3.2, "1/s")*x - Quantity(2.4, "1/s")*y]), xy)
    assert not swelling.is_incompressible and SI(swelling.divergence, "1/s") == pytest.approx(0.1)
    with pytest.raises(ValueError, match="no stream function"):
        swelling.psi
    shear = kj.flow.Field(psi=Quantity(1.5, "1/s")*y**2, coordinates=xy)
    assert SI(shear.vorticity, "1/s") == pytest.approx(-3.0) and not shear.is_irrotational
    assert SI(shear.shear_strain_rate, "1/s") == pytest.approx(3.0) and SI(shear.rotation, "1/s") == pytest.approx(-1.5)
    with pytest.raises(ValueError, match="no velocity potential"):
        shear.phi
    # the flow between two streamlines, and the vorticity inside a square
    assert SI(shear.flow_rate(point(0, 0), point(0, 2)), "m^2/s") == pytest.approx(6.0)
    corners = [point(0, 0), point(1, 0), point(1, 1), point(0, 1)]
    assert SI(shear.circulation(points=corners), "m^2/s") == pytest.approx(-3.0)


def test_a_streamline_is_a_line_of_one_stream_function():
    flow = converging()
    line = flow.streamline(**point(2.0, 1.0))
    xs, ys = line.points(x=(0, 10), y=(-5, 5))
    values = [at(flow.psi, px, py) for px, py in zip(xs.magnitude[::15], ys.magnitude[::15])]
    assert values == pytest.approx([14.0]*len(values), rel=1e-6)
    assert repr(line) == "<streamline through x = 2 m, y = 1 m>"
    branch, = line.equation
    assert float(kj.at(branch, x=Quantity(4.0, "m")).magnitude) == pytest.approx(14/(3*4 + 8))


def test_polar_and_cartesian_coordinates_describe_one_flow():
    U, R = Quantity(10.0, "m/s"), Quantity(2.0, "m")
    around = kj.flow.Field(kj.vector([U*np.cos(theta)*(1 - R**2/r**2), -U*np.sin(theta)*(1 + R**2/r**2)]), polar)
    assert around.is_incompressible and around.is_irrotational
    here = {"r": Quantity(3.0, "m"), "theta": Quantity(0.7, "rad")}
    assert float(kj.at(around.psi, **{"r": here["r"]}, theta=here["theta"]).magnitude) == pytest.approx(
        10*math.sin(0.7)*(3 - 4/3))
    stagnation = sorted(float(found["theta"].magnitude) for found in around.stagnation_points())
    assert stagnation == pytest.approx([0.0, math.pi]) and around.stagnation_points()[0]["r"].magnitude == pytest.approx(2.0)
    flat = around.cartesian()
    px, py = 3*math.cos(0.7), 3*math.sin(0.7)
    along, across = [float(part.magnitude) for part in around.at(**here).V]
    u, v = [float(part.magnitude) for part in flat.at(x=Quantity(px, "m"), y=Quantity(py, "m")).V]
    assert u == pytest.approx(along*math.cos(0.7) - across*math.sin(0.7)) and v == pytest.approx(
        along*math.sin(0.7) + across*math.cos(0.7))
    back = kj.flow.Cylinder(U, R).polar()
    assert [float(part.magnitude) for part in back.at(**here).V] == pytest.approx([along, across])


def test_a_particle_follows_a_flow_that_changes_with_time():
    t = kj.Variable("s", name="t")
    level = Quantity(1.0, "m/s") + 0*x/Quantity(1, "s")
    flow = kj.flow.Field(kj.vector([level, Quantity(1.0, "m/s")*np.sin(Quantity(2.0, "1/s")*t) + 0*x/Quantity(1, "s")]), xy,
                         time=t)
    path = flow.pathline((0, Quantity(3, "s")), **point(0, 0))
    assert SI(path.x[-1], "m") == pytest.approx(3.0) and SI(path.y[-1], "m") == pytest.approx((1 - math.cos(6))/2, rel=1e-6)
    streak = flow.streakline((0, Quantity(3, "s")), **point(0, 0), n=20)
    assert len(streak.x.magnitude) == 20 and SI(streak.x[0], "m") == pytest.approx(0.0)
    # the local acceleration: the velocity's change with time at a place
    assert float(kj.at(flow.acceleration[1], t=Quantity(0.0, "s")).magnitude) == pytest.approx(2.0)


def test_the_pressure_balances_the_acceleration():
    spin = Quantity(3.0, "1/s")
    turning = kj.flow.Field(kj.vector([-spin*y, spin*x]), xy)
    pressure = turning.pressure(Quantity(1000.0, "kg/m^3"), at=point(0, 0))
    assert at(pressure, 0.3, 0.4) == pytest.approx(1000*3**2*0.25/2)
    with pytest.raises(ValueError, match="only along a streamline"):
        turning.pressure(Quantity(1000.0, "kg/m^3"), V_ref=Quantity(1.0, "m/s"))
    flow = converging()
    gage = flow.pressure(Quantity(1.2, "kg/m^3"), V_ref=Quantity(8.0, "m/s"))
    assert at(gage, 2.0, 1.0) == pytest.approx(1.2*(8**2 - (14**2 + 3**2))/2)
    assert at(flow.pressure_coefficient(Quantity(8.0, "m/s")), 0.0, 0.0) == pytest.approx(0.0)


# ----------------------------------------------------------- potential flows

def test_potential_flows_add_and_keep_their_circulation_and_their_flow():
    U, m, turn = Quantity(10.0, "m/s"), Quantity(4.0, "m^2/s"), Quantity(-50.0, "m^2/s")
    flow = kj.flow.uniform(U) + kj.flow.source(m, at=(Quantity(0.5, "m"), Quantity(0.0, "m"))) + kj.flow.vortex(turn)
    assert flow.is_irrotational and flow.is_incompressible
    assert SI(flow.circulation(radius=Quantity(2.0, "m")), "m^2/s") == pytest.approx(-50.0)
    assert SI(flow.circulation(center=point(3, 0), radius=Quantity(1.0, "m")), "m^2/s") == pytest.approx(0.0, abs=1e-9)
    px, py = 1.3, 0.8
    assert at(kj.d(flow.psi)/kj.d(y), px, py) == pytest.approx(SI(flow.at(**point(px, py)).V[0], "m/s"))
    assert at(kj.d(flow.phi)/kj.d(y), px, py) == pytest.approx(SI(flow.at(**point(px, py)).V[1], "m/s"))
    # the library's own formulas, at a point
    source = kj.flow.source(m)
    angle = math.atan2(py, px)
    assert at(source.psi, px, py) == pytest.approx(SI(F.source_stream_function(m=m, theta=Quantity(angle, "rad")), "m^2/s"))
    assert SI(source.at(**point(px, py)).speed, "m/s") == pytest.approx(
        SI(F.source_velocity(m=m, r=Quantity(math.hypot(px, py), "m")), "m/s"))
    doublet = kj.flow.doublet(Quantity(40.0, "m^3/s"))
    assert at(doublet.psi, px, py) == pytest.approx(SI(F.doublet_stream_function(
        K=Quantity(40.0, "m^3/s"), r=Quantity(math.hypot(px, py), "m"), theta=Quantity(angle, "rad")), "m^2/s"))
    corner = kj.flow.corner(Quantity(3.0, "m^2/s"), 1.5)
    assert at(corner.psi, px, py) == pytest.approx(SI(F.corner_flow_stream_function(
        A=Quantity(3.0, "m^2/s"), r=Quantity(math.hypot(px, py), "m"), theta=Quantity(angle, "rad"), n=1.5), "m^2/s"))
    turned = kj.flow.uniform(U, Quantity(30, "deg"))
    assert [SI(part, "m/s") for part in turned.at(**point(1, 1)).V] == pytest.approx([10*math.cos(math.pi/6), 5.0])
    with pytest.raises(TypeError, match="same coordinates"):
        flow + kj.flow.uniform(U, coordinates=kj.Cartesian(kj.Variable("m", name="a"), kj.Variable("m", name="b")))


def test_a_half_body_and_an_oval_have_the_dimensions_of_their_formulas():
    nose = kj.flow.HalfBody(Quantity(10.0, "m/s"), Quantity(4.0, "m^2/s"))
    found, = nose.stagnation_points()
    assert SI(found["x"], "m") == pytest.approx(-4/(20*math.pi)) and SI(nose.b, "m") == pytest.approx(4/(20*math.pi))
    assert SI(nose.width, "m") == pytest.approx(0.4)
    # the surface is the streamline through the stagnation point
    distance = SI(nose.surface(Quantity(70, "deg")), "m")
    on_it = point(distance*math.cos(math.radians(70)), distance*math.sin(math.radians(70)))
    assert SI(nose.at(**on_it).psi, "m^2/s") == pytest.approx(2.0)
    # the source's fluid pushes on what holds the source: rho U m, against the stream
    force = nose.force(Quantity(1.2, "kg/m^3"), Quantity(1.0, "m"))
    assert [SI(part, "N/m") for part in force] == pytest.approx([-48.0, 0.0], abs=1e-9)

    oval = kj.flow.Oval(Quantity(5.0, "m/s"), Quantity(8.0, "m^2/s"), Quantity(1.0, "m"))
    ends = sorted(SI(found["x"], "m") for found in oval.stagnation_points())
    assert ends == pytest.approx([-SI(oval.half_length, "m"), SI(oval.half_length, "m")])
    assert SI(oval.length, "m") == pytest.approx(2*math.sqrt(1 + 8/(5*math.pi)))
    top = point(0.0, SI(oval.half_width, "m"))
    assert SI(oval.at(**top).psi, "m^2/s") == pytest.approx(0.0, abs=1e-9)
    # a closed body in a potential flow feels no force
    assert [SI(part, "N/m") for part in oval.force(Quantity(1.2, "kg/m^3"), Quantity(3.0, "m"))] == pytest.approx(
        [0.0, 0.0], abs=1e-9)


def test_a_cylinder_with_circulation_is_lifted_as_kutta_and_joukowski_say():
    cylinder = kj.flow.Cylinder(Quantity(10.0, "m/s"), Quantity(2.0, "m"), Quantity(-50.0, "m^2/s"))
    rho = Quantity(1.2, "kg/m^3")
    assert SI(cylinder.lift(rho), "N/m") == pytest.approx(600.0)
    assert [SI(part, "N/m") for part in cylinder.force(rho, Quantity(3.0, "m"))] == pytest.approx([0.0, 600.0], abs=1e-8)
    assert SI(cylinder.circulation(radius=Quantity(2.5, "m")), "m^2/s") == pytest.approx(-50.0)
    on_top = cylinder.at(**point(0.0, 2.0))
    assert SI(on_top.V[0], "m/s") == pytest.approx(-SI(cylinder.surface_velocity(Quantity(90, "deg")), "m/s"))
    assert SI(on_top.psi, "m^2/s") == pytest.approx(0.0, abs=1e-12)
    speed = SI(on_top.speed, "m/s")
    assert float(cylinder.surface_pressure_coefficient(Quantity(90, "deg"))) == pytest.approx(1 - (speed/10)**2)
    angle = SI(cylinder.stagnation_angle, "rad")
    places = sorted((SI(found["x"], "m"), SI(found["y"], "m")) for found in cylinder.stagnation_points())
    assert places[1] == pytest.approx((2*math.cos(angle), 2*math.sin(angle)))
    assert {formula.id for formula in cylinder.formulas} >= {"kutta_joukowski_lift", "doublet_stream_function",
                                                             "vortex_stream_function", "cylinder_stagnation_angle"}
    spinning = kj.flow.Cylinder(Quantity(10.0, "m/s"), Quantity(2.0, "m"), Quantity(-300.0, "m^2/s"))
    with pytest.raises(ValueError, match="left the\\s+cylinder"):
        spinning.stagnation_angle
    # one of the two points where the velocity is zero is inside the cylinder, the other in the flow below it
    off, = [found for found in spinning.stagnation_points(within={"x": (-6, 6), "y": (-6, 6)}) if SI(found["y"], "m") < -2]
    assert SI(off["x"], "m") == pytest.approx(0.0, abs=1e-9)


def test_an_uncertain_stream_gives_an_uncertain_body():
    nose = kj.flow.HalfBody(Quantity(10.0, "m/s", uncertainty=1.0), Quantity(4.0, "m^2/s", uncertainty=0.4))
    found, = nose.stagnation_points()
    moved, expected = uncertainty.spread_of(found["x"]), uncertainty.spread_of(nose.b)
    assert moved is not None and expected is not None
    assert uncertainty.doubt(moved) is not None
    # the same two causes move the point as move the formula's distance
    # (to first order: the formula's, found by raising and lowering each value, differ in the second)
    assert sorted(abs(change) for change in moved.shared.values()) == pytest.approx(
        sorted(abs(change) for change in expected.shared.values()), rel=2e-2)
    # the body's surface, from a point of it: where it is depends on the stream and the source
    xs, ys = nose.streamline(**point(0.0, 0.1)).points(x=(-0.4, 0.8), y=(-0.4, 0.4))
    assert uncertainty.spread_of(ys) is not None and len(xs.magnitude) > 20
    exact = kj.flow.HalfBody(Quantity(10, "m/s"), Quantity(4, "m^2/s"))
    assert uncertainty.spread_of(exact.stagnation_points()[0]["x"]) is None


# ------------------------------------------------------------- what it shows

def test_the_steps_reach_the_field_s_own_results():
    flow = kj.flow.Field(kj.vector([Quantity(2.0, "1/s")*x + Quantity(3.0, "1/s")*y,
                                    Quantity(3.0, "1/s")*x - Quantity(2.0, "1/s")*y]), xy)
    steps = flow.steps()
    shown = steps.markdown()
    for name, own in (("psi", flow.psi), ("phi", flow.phi)):
        assert at(steps.values[name], 1.3, -0.4) == pytest.approx(at(own, 1.3, -0.4))
    assert SI(steps.values["omega_z"], "1/s") == 0 and r"\partial \psi" in shown and "conserves mass" in shown
    assert at(steps.values["a_x"], 1.3, -0.4) == pytest.approx(at(flow.acceleration[0], 1.3, -0.4))
    with pytest.raises(ValueError, match="steps\\(\\) shows"):
        flow.steps("lift")

    around = kj.flow.Field(kj.vector([Quantity(10.0, "m/s")*np.cos(theta)*(1 - Quantity(4.0, "m^2")/r**2),
                                      -Quantity(10.0, "m/s")*np.sin(theta)*(1 + Quantity(4.0, "m^2")/r**2)]), polar)
    steps = around.steps("psi")
    steps.markdown()
    there = {"r": Quantity(3.0, "m"), "theta": Quantity(0.7, "rad")}
    assert float(kj.at(steps.values["psi"], **there).magnitude) == pytest.approx(float(kj.at(around.psi, **there).magnitude))


def test_the_steps_of_the_bodies_reach_their_dimensions():
    nose = kj.flow.HalfBody(Quantity(10.0, "m/s"), Quantity(4.0, "m^2/s"))
    steps = nose.steps()
    assert "stagnation" in steps.markdown() and SI(steps.values["b"], "m") == pytest.approx(SI(nose.b, "m"))
    assert SI(steps.values["w"], "m") == pytest.approx(SI(nose.width, "m"))
    oval = kj.flow.Oval(Quantity(5.0, "m/s"), Quantity(8.0, "m^2/s"), Quantity(1.0, "m"))
    steps = oval.steps()
    steps.markdown()
    assert SI(steps.values["width"], "m") == pytest.approx(SI(oval.width, "m"))
    cylinder = kj.flow.Cylinder(Quantity(10.0, "m/s"), Quantity(2.0, "m"), Quantity(-50.0, "m^2/s"))
    steps = cylinder.steps()
    assert "Kutta" in steps.markdown() and SI(steps.values["theta_s"], "deg") == pytest.approx(
        SI(cylinder.stagnation_angle, "deg"))
    assert "psi" in nose.steps("psi").markdown()


def test_the_flows_are_drawn():
    nose = kj.flow.HalfBody(Quantity(10.0, "m/s", uncertainty=1.0), Quantity(4.0, "m^2/s"))
    ax = nose.plot(x=(-0.4, 0.8), y=(-0.4, 0.4), streamlines=9)
    assert any(patch.get_closed() for patch in ax.patches if hasattr(patch, "get_closed"))    # the body, shaded
    assert any(collection.get_label() == "_uncertainty" for collection in [*ax.collections, *ax.patches])
    plt.close(ax.figure)
    ax = converging().plot(x=(0, 10), y=(-5, 5), vectors=True, color="speed", through=point(2.0, 1.0))
    assert ax.get_xlabel() == "$x$ (m)" and len(ax.lines) >= 2 and len(ax.collections) > 2
    plt.close(ax.figure)
    with pytest.raises(TypeError, match="give the window"):
        nose.plot()


# ------------------------------------------------------------------- panels

def test_the_panel_method_finds_the_flow_around_a_cylinder():
    angles = np.linspace(0, 2*np.pi, 121)[:-1]
    body = kj.flow.Panels(Quantity(np.cos(angles), "m"), Quantity(np.sin(angles), "m"), U=Quantity(10.0, "m/s"),
                          lifting=False)
    around = np.arctan2(body.y.magnitude, body.x.magnitude)
    assert np.allclose(body.C_p.magnitude, 1 - 4*np.sin(around)**2, atol=1e-10)
    assert float(body.C_d_pressure) == pytest.approx(0.0, abs=1e-12) and float(body.gamma.magnitude) == 0
    u, _ = body.velocity(Quantity([0.0, 2.0], "m"), Quantity([2.0, 0.0], "m"))
    assert SI(u[0], "m/s") == pytest.approx(12.5, rel=3e-3) and SI(u[1], "m/s") == pytest.approx(7.5, rel=5e-3)


def test_the_panel_method_lifts_an_airfoil():
    chord = Quantity(1.0, "m")
    wing = kj.flow.Panels(*kj.flow.naca4("2412", n=160, chord=chord), U=Quantity(40.0, "m/s"), alpha=Quantity(4.0, "deg"))
    # the circulation and the pressures give the same lift, and no drag
    assert float(wing.C_l) == pytest.approx(float(wing.C_l_pressure), rel=2e-3)
    assert float(wing.C_d_pressure) == pytest.approx(0.0, abs=1e-3)
    assert 0.70 < float(wing.C_l) < 0.76 and -0.07 < float(wing.C_m) < -0.045      # as measured sections do
    assert float(wing.C_l) == pytest.approx(float(F.circulation_lift_coefficient(
        Gamma_c=wing.circulation, U=wing.U, c=wing.chord)))
    assert SI(wing.lift(Quantity(1.2, "kg/m^3")), "N/m") == pytest.approx(float(wing.C_l)*0.5*1.2*40**2)
    level = kj.flow.Panels(*kj.flow.naca4("0012", n=160, chord=chord), U=Quantity(40.0, "m/s"))
    assert float(level.C_l) == pytest.approx(0.0, abs=1e-9)
    # more panels change the answer little
    fine = kj.flow.Panels(*kj.flow.naca4("2412", n=240, chord=chord), U=Quantity(40.0, "m/s"),
                          alpha=Quantity(4.0, "deg"))
    assert float(fine.C_l) == pytest.approx(float(wing.C_l), rel=5e-3)
    unsure = kj.flow.Panels(*kj.flow.naca4("2412", n=80, chord=chord), U=Quantity(40.0, "m/s"),
                            alpha=Quantity(4.0, "deg", uncertainty=0.5))
    assert uncertainty.spread_of(unsure.C_l) is not None and uncertainty.spread_of(unsure.C_p) is not None
    steps = wing.steps()
    assert "Kutta condition" in steps.markdown() and float(steps.values["C_l"]) == pytest.approx(float(wing.C_l))
    for axes in (wing.plot(streamlines=7), unsure.plot_pressure()):
        plt.close(axes.figure)
    with pytest.raises(ValueError, match="four digits"):
        kj.flow.naca4("12")


def test_an_airfoil_has_the_chord_it_is_given():
    shape, _ = kj.flow.naca4("2412", n=80)
    assert not hasattr(shape, "units") and shape.max() == 1.0          # fractions of the chord
    small, large = (kj.flow.Panels(*kj.flow.naca4("2412", n=80, chord=chord), U=Quantity(40.0, "m/s"),
                                   alpha=Quantity(4.0, "deg")) for chord in (Quantity(50, "cm"), Quantity(2, "m")))
    assert SI(small.chord, "m") == pytest.approx(0.5) and SI(large.chord, "m") == pytest.approx(2.0)
    assert float(small.C_l) == pytest.approx(float(large.C_l))
    assert SI(large.circulation, "m^2/s") == pytest.approx(4*SI(small.circulation, "m^2/s"))


# -------------------------------------------------------------------- units

U, M, GAMMA, K = Quantity(10.0, "m/s"), Quantity(4.0, "m^2/s"), Quantity(-50.0, "m^2/s"), Quantity(40.0, "m^3/s")
ONE, RHO = Quantity(1.0, "m"), Quantity(1.2, "kg/m^3")


def waving():
    t = kj.Variable("s", name="t")
    return kj.flow.Field(kj.vector([Quantity(1.0, "m/s") + 0*x/Quantity(1, "s"),
                                    Quantity(1.0, "m/s")*np.sin(Quantity(2.0, "1/s")*t) + 0*x/Quantity(1, "s")]),
                         xy, time=t)


@pytest.mark.parametrize("what, given", [
    ("the stream's speed", lambda: kj.flow.uniform(10)),
    ("the stream's angle", lambda: kj.flow.uniform(U, 30)),
    ("a source's strength", lambda: kj.flow.source(4)),
    ("a source's position", lambda: kj.flow.source(M, at=(1, 0))),
    ("a sink's strength", lambda: kj.flow.sink(4)),
    ("a vortex's circulation", lambda: kj.flow.vortex(-50)),
    ("a doublet's strength", lambda: kj.flow.doublet(40)),
    ("the doublet's angle", lambda: kj.flow.doublet(K, angle=0.5)),
    ("a corner flow's strength", lambda: kj.flow.corner(3)),
    ("the reference distance", lambda: kj.flow.corner(M, r_ref=2)),
    ("the distance a", lambda: kj.flow.Oval(U, M, 1)),
    ("the radius", lambda: kj.flow.Cylinder(U, 2)),
    ("the circulation", lambda: kj.flow.Cylinder(U, ONE, -50)),
    ("the angle", lambda: kj.flow.Cylinder(U, ONE).surface_velocity(90)),
    ("the angle", lambda: kj.flow.HalfBody(U, M).surface(70)),
    ("the density", lambda: kj.flow.Cylinder(U, ONE, GAMMA).lift(1.2)),
    ("the density", lambda: kj.flow.uniform(U).pressure(1.2, V_ref=U)),
    ("the reference pressure", lambda: kj.flow.uniform(U).pressure(RHO, 100, V_ref=U)),
    ("the reference speed", lambda: kj.flow.uniform(U).pressure(RHO, V_ref=10)),
    ("the free stream's speed", lambda: kj.flow.uniform(U).pressure_coefficient(10)),
    ("the circle's radius", lambda: kj.flow.Cylinder(U, ONE).force(RHO, 3)),
    ("the circle's radius", lambda: kj.flow.vortex(GAMMA).circulation(radius=3)),
    ("the circle's center's x", lambda: kj.flow.vortex(GAMMA).circulation(center={"x": 3, "y": 0}, radius=ONE)),
    ("a corner's y", lambda: kj.flow.vortex(GAMMA).circulation(points=[{"x": ONE, "y": 1}]*3)),
    ("a point's x", lambda: kj.flow.uniform(U).at(x=2, y=ONE)),
    ("a point's y", lambda: kj.flow.uniform(U).flow_rate(point(0, 0), {"x": ONE, "y": 2})),
    ("a streamline's point's x", lambda: kj.flow.uniform(U).streamline(x=2, y=ONE)),
    ("a streamline's point's x", lambda: converging().plot(x=(0, 10), y=(-5, 5), through={"x": 2, "y": ONE})),
    ("the end time t_1", lambda: waving().pathline((0, 3), x=0, y=0)),
    ("the start time t_0", lambda: waving().streakline((1, Quantity(3, "s")), x=0, y=0)),
    ("the time t", lambda: waving().streamline(t=2, x=0, y=0)),
    ("the time t", lambda: waving().stagnation_points(within={"x": (-1, 1), "y": (-1, 1)}, t=2)),
    ("the time t", lambda: waving().plot(x=(0, 1), y=(0, 1), t=2)),
    ("the chord", lambda: kj.flow.naca4("2412", chord=1.5)),
    ("the outline's corners", lambda: kj.flow.Panels(*kj.flow.naca4("2412"), U=U)),
    ("the stream's speed", lambda: kj.flow.Panels(*kj.flow.naca4("2412", chord=ONE), U=40)),
    ("the stream's angle", lambda: kj.flow.Panels(*kj.flow.naca4("2412", chord=ONE), U=U, alpha=4)),
    ("the density", lambda: kj.flow.Panels(*kj.flow.naca4("2412", chord=ONE), U=U).lift(1.2)),
    ("the points' y", lambda: kj.flow.Panels(*kj.flow.naca4("2412", chord=ONE), U=U).velocity(ONE, 2)),
])
def test_an_input_with_units_is_not_a_plain_number(what, given):
    with pytest.raises(TypeError, match=f"^{what} ha(s|ve) units"):
        given()
    plt.close("all")


def test_zero_needs_no_units_and_a_window_may_be_in_the_coordinates_own():
    nose = kj.flow.HalfBody(U, M)
    assert SI(nose.at(x=0, y=ONE).speed, "m/s") == pytest.approx(SI(nose.at(**point(0, 1)).speed, "m/s"))
    assert SI(kj.flow.source(M, at=(0, ONE)).at(x=ONE, y=ONE).speed, "m/s") == pytest.approx(4/(2*math.pi))
    assert SI(kj.flow.Cylinder(U, ONE).surface_velocity(0), "m/s") == pytest.approx(0.0)
    assert SI(kj.flow.uniform(U).pressure(RHO, 0, V_ref=U).to("Pa"), "Pa") == pytest.approx(0.0, abs=1e-9)
    inches = tuple(Quantity(end, "m").to("inch") for end in (-0.4, 0.8))
    for window in ((-0.4, 0.8), inches):
        xs, _ = nose.streamline(x=0, y=Quantity(10, "cm")).points(x=window, y=(-0.4, 0.4))
        assert SI(xs[-1], "m") == pytest.approx(0.8, rel=1e-6)


# ------------------------------------------------------------ what it needed

def test_an_angle_and_an_integral_of_a_field():
    angle = np.arctan2(y, x)
    assert at(angle, -1.0, 1.0) == pytest.approx(3*math.pi/4)
    assert at(kj.d(angle)/kj.d(y), 2.0, 1.0) == pytest.approx(2/5)
    held = kj.Integral(Quantity(3.0, "1/s")*x*y, y)
    assert at(held, 2.0, 3.0) == pytest.approx(3*2*9/2) and held.is_compatible_with("m^3/s")
    # a formula that is only shown names the symbols it shows
    assert not F.stream_function.computes and set(F.stream_function.symbols) == {"psi", "u", "y"}
    # what there is to paste for it is the line that shows it
    assert F.stream_function.template() == "#= kj.formulas.stream_function\n"


# ------------------------------------------------------ what examples found

def test_the_steps_show_when_the_first_integral_has_one_coordinate():
    """Toward a wall u = a x, so integrating it over x gives a potential's
    first part with no y in it: the next line can't take its derivative
    with y, and the second equation gives the slope as it stands"""
    flow = kj.flow.Field(kj.vector([Quantity(3.0, "1/s")*x, -Quantity(3.0, "1/s")*y]), xy)
    steps = flow.steps("phi")
    assert "f_prime = v\n" in steps.source and "kj.d(phi_1)" not in steps.source
    assert "has no y in it" in steps.source
    assert r"\phi" in steps.markdown() and flow.steps().markdown()
    # the stream function's first part has both coordinates, and keeps its line
    assert "kj.d(psi_1)/kj.d(x)" in flow.steps("psi").source


def test_the_flow_reads_its_own_fields_at_a_point():
    """Whatever the notebook's x and y hold, the flow knows its coordinates"""
    U = Quantity(10.0, "m/s")
    flow = kj.flow.uniform(U) + kj.flow.source(Quantity(4.0, "m^2/s"))
    there = flow.at(x=Quantity(0, "m"), y=Quantity(1, "m"))
    C_p = flow.at(flow.pressure_coefficient(U), x=Quantity(0, "m"), y=Quantity(1, "m"))
    assert SI(C_p, "") == pytest.approx(1 - SI(there.speed, "m/s")**2/100)
    p = flow.pressure(Quantity(1.2, "kg/m^3"), Quantity(100, "kPa"), V_ref=U)
    assert SI(flow.at(p, x=Quantity(0, "m"), y=Quantity(1, "m")), "Pa") == pytest.approx(
        1e5 + 0.6*(100 - SI(there.speed, "m/s")**2))
    uncertain = Quantity(10.0, "m/s").plus_minus(0.5)
    stream = kj.flow.uniform(uncertain) + kj.flow.source(Quantity(4.0, "m^2/s"))
    assert uncertainty.spread_of(stream.at(stream.pressure_coefficient(uncertain), x=Quantity(0, "m"),
                                           y=Quantity(1, "m"))) is not None
    with pytest.raises(TypeError, match="given as a quantity"):
        flow.at(flow.pressure_coefficient(U), x=0.5, y=Quantity(1, "m"))


def test_a_corner_of_a_panel_outline_has_no_velocity_and_no_warning():
    import warnings

    px, py = kj.flow.naca4("2412", n=60, chord=Quantity(1, "m"))
    wing = kj.flow.Panels(px, py, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u, v = wing.velocity(px[3], py[3])
        assert np.isnan(u.magnitude) and np.isnan(v.magnitude)
        # the color grid of this window has a point on the trailing edge
        plt.close(wing.plot(x=(-0.5, 1.5), y=(-0.5, 0.5), color="pressure", streamlines=5).figure)
    u, v = wing.velocity(Quantity(25, "cm"), Quantity(20, "cm"))
    assert np.isfinite(u.magnitude) and np.isfinite(v.magnitude)


def test_a_half_body_s_surface_at_its_nose_and_below_the_centerline():
    import warnings

    nose = kj.flow.HalfBody(U=Quantity(10, "m/s"), m=Quantity(4, "m^2/s"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert SI(nose.surface(Quantity(180, "deg")), "m") == pytest.approx(SI(nose.b, "m"))
        assert SI(nose.surface(Quantity(179.99, "deg")), "m") == pytest.approx(SI(nose.b, "m"), rel=1e-6)
        for angle in (-90, 270, -450):
            assert SI(nose.surface(Quantity(angle, "deg")), "m") == pytest.approx(0.1)
        assert SI(nose.surface(Quantity(-45, "deg")), "m") == pytest.approx(SI(nose.surface(Quantity(45, "deg")), "m"))
    for angle in (0, 360):
        with pytest.raises(ValueError, match="no end downstream"):
            nose.surface(Quantity(angle, "deg"))
    below = nose.surface(Quantity(-90, "deg").plus_minus(2))
    above = nose.surface(Quantity(90, "deg").plus_minus(2))
    assert uncertainty.spread_of(below).size() == pytest.approx(uncertainty.spread_of(above).size())


def test_what_is_zero_by_symmetry_is_zero():
    U, R = Quantity(10, "m/s"), Quantity(2, "m")
    flow = kj.flow.uniform(U) + kj.flow.source(Quantity(4, "m^2/s"))
    found, = flow.stagnation_points(within={"x": (Quantity(-1, "m"), Quantity(1, "m")),
                                            "y": (Quantity(-1, "m"), Quantity(1, "m"))})
    assert found["y"].magnitude == 0 and SI(found["x"], "m") == pytest.approx(-4/(2*math.pi*10))
    still = kj.flow.Cylinder(U, R)
    assert still.surface_pressure_coefficient(Quantity(30, "deg")).magnitude == 0
    assert still.surface_velocity(Quantity(180, "deg")).magnitude == 0
    assert SI(still.surface_velocity(Quantity(90, "deg")), "m/s") == pytest.approx(-20)
    force = still.force(Quantity(1.2, "kg/m^3"), Quantity(3, "m"))
    assert force[0].magnitude == 0 and force[1].magnitude == 0          # d'Alembert
    turning = kj.flow.Cylinder(U=Quantity(10, "m/s").plus_minus(0.5), R=R, Gamma=Quantity(-50, "m^2/s"))
    force = turning.force(Quantity(1.2, "kg/m^3"), Quantity(3, "m"))
    assert force[0].magnitude == 0 and uncertainty.spread_of(force[0]) is None
    assert SI(force[1], "N/m") == pytest.approx(600) and uncertainty.spread_of(force[1]) is not None
    # a value that is zero with a real uncertainty keeps it
    cancelled = kj.flow.Cylinder(U=Quantity(10, "m/s").plus_minus(0.5), R=R, Gamma=-Quantity(4*math.pi*10*2, "m^2/s"))
    below = cancelled.surface_velocity(Quantity(-90, "deg"))
    assert abs(SI(below, "m/s")) < 1e-9 and uncertainty.spread_of(below).size() == pytest.approx(1.0)


def test_a_constant_component_needs_no_coordinate_in_it():
    t = kj.Variable("s", name="t")
    flow = kj.flow.Field(kj.vector([Quantity(1.0, "m/s"), Quantity(1.0, "m/s")*np.sin(Quantity(2.0, "1/s")*t)]), xy, time=t)
    path = flow.pathline((Quantity(0, "s"), Quantity(3, "s")), x=Quantity(0, "m"), y=Quantity(0, "m"))
    assert SI(path.x[-1], "m") == pytest.approx(3.0) and SI(path.y[-1], "m") == pytest.approx((1 - math.cos(6))/2, rel=1e-6)
