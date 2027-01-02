"""
kj.channels: a channel's sections, its normal and critical depths, the
flow at a depth, alternate and sequent depths, a hydraulic jump, and the
water surface of a gradually varied flow.

Each is checked against the balances it must satisfy (Manning's equation
at the normal depth, a Froude number of 1 at the critical depth, one
specific energy at alternate depths, one momentum function across a
jump), the same thing worked another way (closed forms for a rectangle,
the differential equation integrated by another routine, the direct step
method), and the formula library's own entries.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import integrate  # noqa: E402

from kilojoule import Quantity  # noqa: E402
from kilojoule import formulas as F  # noqa: E402
from kilojoule._uncertainty import _core as uncertainty  # noqa: E402
from kilojoule.channels import Channel, Circle, Rectangle, Trapezoid, Triangle  # noqa: E402

g = 9.80665


def SI(value, units=""):
    """A quantity's number in `units`, or its numbers for an array"""
    number = np.asarray(value.to(units).magnitude if hasattr(value, "to") else value, dtype=float)
    return number if number.ndim else float(number)


def closed(axes):
    plt.close(axes.figure)


def m(value):
    return Quantity(value, "m")


def rectangle(slope=0.0008, Q=12, n=0.013):
    return Channel(Rectangle(b=m(4)), Q=Quantity(Q, "m^3/s"), n=n, slope=slope)


def canal():
    return Channel(Trapezoid(b=m(6), z=2), Q=Quantity(11, "m^3/s"), n=0.025, slope=0.0016)


# ------------------------------------------------------------------ sections

def test_a_section_s_area_perimeter_and_width():
    trapezoid = Trapezoid(b=m(3), z=2)
    assert SI(trapezoid.area(m(1.2)), "m^2") == pytest.approx((3 + 2*1.2)*1.2)
    assert SI(trapezoid.wetted_perimeter(m(1.2)), "m") == pytest.approx(3 + 2*1.2*math.sqrt(5))
    assert SI(trapezoid.top_width(m(1.2)), "m") == pytest.approx(3 + 4*1.2)
    assert SI(trapezoid.hydraulic_radius(m(1.2)), "m") == pytest.approx(6.48/(3 + 2.4*math.sqrt(5)))
    assert SI(trapezoid.hydraulic_depth(m(1.2)), "m") == pytest.approx(6.48/7.8)
    assert SI(Rectangle(b=m(4)).area(m(1.5)), "m^2") == pytest.approx(6) and SI(Rectangle(b=m(4)).top_width(m(1.5)), "m") == 4
    assert SI(Triangle(z=1.5).area(m(2)), "m^2") == pytest.approx(6) and SI(Triangle(z=1.5).top_width(m(2)), "m") == pytest.approx(6)
    pipe = Circle(D=m(1.2))
    assert SI(pipe.area(m(0.6)), "m^2") == pytest.approx(math.pi*1.2**2/8)
    assert SI(pipe.wetted_perimeter(m(0.6)), "m") == pytest.approx(math.pi*0.6)
    assert SI(pipe.top_width(m(0.6)), "m") == pytest.approx(1.2)
    assert SI(pipe.area(m(1.2)), "m^2") == pytest.approx(math.pi*1.2**2/4)
    # the library's entries give the same
    theta = F.circular_section_angle(y=m(0.4), D=m(1.2))
    assert SI(F.channel_flow_area(D=m(1.2), theta=theta, section="circle"), "m^2") == pytest.approx(SI(pipe.area(m(0.4)), "m^2"))
    assert SI(F.channel_top_width(D=m(1.2), theta=theta, section="circle"), "m") == pytest.approx(SI(pipe.top_width(m(0.4)), "m"))
    assert SI(F.channel_wetted_perimeter(b=m(3), z=2, y=m(1.2), section="trapezoid"), "m") == pytest.approx(
        SI(trapezoid.wetted_perimeter(m(1.2)), "m"))
    with pytest.raises(ValueError, match="section's height"):
        pipe.area(m(1.3))
    with pytest.raises(ValueError, match="positive"):
        Rectangle(b=m(0))
    with pytest.raises(TypeError, match="section"):
        Channel(4, Q=Quantity(1, "m^3/s"), n=0.013)
    # an input that has units is a quantity: a plain number could be in any
    with pytest.raises(TypeError, match="given as a quantity"):
        Rectangle(b=4)
    with pytest.raises(TypeError, match="given as a quantity"):
        Channel(Rectangle(b=m(4)), Q=12, n=0.013)
    with pytest.raises(TypeError, match="given as a quantity"):
        rectangle().profile(2.5)
    with pytest.raises(TypeError, match="given as a quantity"):
        rectangle().plot(depths=[0.5, 1.5])
    with pytest.raises(TypeError, match="given as a quantity"):
        rectangle().plot_section(1.5)


def test_a_circle_s_first_moment_of_area_is_the_integral_of_its_widths():
    D, y = 1.2, 0.85
    _, _, _, moment = Circle._geometry(y, D)
    width = lambda h: 2*math.sqrt(max(h*(D - h), 0.0))  # noqa: E731
    assert moment == pytest.approx(integrate.quad(lambda h: (y - h)*width(h), 0, y)[0], rel=1e-9)


# ---------------------------------------------------- normal, critical depth

def test_the_normal_depth_carries_the_flow_by_manning_s_equation():
    for channel in (rectangle(), canal(), Channel(Circle(D=m(1.2)), Q=Quantity(1, "m^3/s"), n=0.013, slope=0.002),
                    Channel(Triangle(z=1.5), Q=Quantity(2, "m^3/s"), n=0.02, slope=0.005)):
        y = channel.normal_depth
        A, R = SI(channel.section.area(y), "m^2"), channel.section.hydraulic_radius(y)
        V = F.manning(n=SI(channel.n), R_h=R, S_0=SI(channel.slope))
        assert SI(V, "m/s")*A == pytest.approx(SI(channel.Q, "m^3/s"), rel=1e-9)
        # and the flow is critical at the critical depth
        y_c = channel.critical_depth
        assert SI(F.critical_flow(A=channel.section.area(y_c), B=channel.section.top_width(y_c)), "m^3/s") == pytest.approx(
            SI(channel.Q, "m^3/s"), rel=1e-9)
        assert SI(channel.at(y_c).Fr) == pytest.approx(1, rel=1e-8)
    # a rectangle's critical depth has a closed form
    assert SI(rectangle().critical_depth, "m") == pytest.approx(SI(F.critical_depth(q=Quantity(3, "m^2/s")), "m"), rel=1e-10)


def test_a_slope_is_mild_steep_or_neither():
    mild, steep = rectangle(0.0008), rectangle(0.02)
    assert mild.kind == "mild" and SI(mild.normal_depth, "m") > SI(mild.critical_depth, "m")
    assert steep.kind == "steep" and SI(steep.normal_depth, "m") < SI(steep.critical_depth, "m")
    # at the critical slope the two depths are one
    assert SI(rectangle(SI(mild.critical_slope)).normal_depth, "m") == pytest.approx(SI(mild.critical_depth, "m"), rel=1e-8)
    assert rectangle(SI(mild.critical_slope)).kind == "critical"
    assert rectangle(0).kind == "horizontal" and rectangle(-0.001).kind == "adverse"
    with pytest.raises(ValueError, match="no normal depth"):
        rectangle(0).normal_depth
    assert "normal depth" not in rectangle(0).table() and "mild" in mild.table()
    with pytest.raises(ValueError, match="runs full"):
        Channel(Circle(D=m(0.5)), Q=Quantity(5, "m^3/s"), n=0.013, slope=0.001).normal_depth


# -------------------------------------------------- a state, paired depths

def test_the_flow_at_a_depth():
    state = rectangle().at(m(1.5))
    assert SI(state.V, "m/s") == pytest.approx(2) and SI(state.A, "m^2") == pytest.approx(6)
    assert SI(state.Fr) == pytest.approx(2/math.sqrt(g*1.5)) and state.regime == "subcritical"
    assert SI(state.E, "m") == pytest.approx(SI(F.specific_energy(y=m(1.5), q=Quantity(3, "m^2/s")), "m"))
    assert SI(state.S_f) == pytest.approx((0.013*2/(6/7)**(2/3))**2)
    assert SI(state.S_f) == pytest.approx(SI(F.friction_slope_manning(n=0.013, Vdot=Quantity(12, "m^3/s"), A=state.A, R_h=state.R_h)))
    assert SI(state.M, "m^3") == pytest.approx(12**2/(g*6) + 6*0.75)
    assert rectangle().at(m(0.4)).regime == "supercritical"
    steps = state.steps()
    steps.markdown()
    assert SI(steps.values["Fr"]) == pytest.approx(SI(state.Fr)) and SI(steps.values["E_s"], "m") == pytest.approx(SI(state.E, "m"))
    assert "specific energy" in state.table()


def test_alternate_depths_share_an_energy_and_sequent_depths_a_momentum():
    for channel in (rectangle(), canal(), Channel(Circle(D=m(2)), Q=Quantity(3, "m^3/s"), n=0.013, slope=0.002)):
        low = Quantity(0.6*SI(channel.critical_depth, "m"), "m")
        high = channel.alternate_depth(low)
        assert SI(high, "m") > SI(channel.critical_depth, "m")
        assert SI(channel.at(high).E, "m") == pytest.approx(SI(channel.at(low).E, "m"), rel=1e-9)
        assert SI(channel.alternate_depth(high), "m") == pytest.approx(SI(low, "m"), rel=1e-8)
        after = channel.sequent_depth(low)
        assert SI(channel.at(after).M, "m^3") == pytest.approx(SI(channel.at(low).M, "m^3"), rel=1e-9)
        # a jump loses head, so the depth after it is below the alternate depth
        assert SI(channel.critical_depth, "m") < SI(after, "m") < SI(high, "m")
    assert SI(rectangle().alternate_depth(rectangle().critical_depth), "m") == pytest.approx(SI(rectangle().critical_depth, "m"))


def test_a_hydraulic_jump_in_a_rectangle_has_its_closed_form():
    channel = rectangle()
    jump = channel.jump(m(0.4), rho=Quantity(998, "kg/m^3"))
    Fr = 7.5/math.sqrt(g*0.4)
    assert SI(jump.Fr_1) == pytest.approx(Fr)
    assert SI(jump.y_2, "m") == pytest.approx(SI(F.hydraulic_jump(y_1=m(0.4), Fr_1=Fr), "m"), rel=1e-9)
    assert SI(jump.head_loss, "m") == pytest.approx(SI(F.hydraulic_jump_head_loss(y_1=m(0.4), y_2=jump.y_2), "m"), rel=1e-8)
    assert SI(jump.power, "W") == pytest.approx(998*g*12*SI(jump.head_loss, "m"), rel=1e-9)
    assert SI(jump.Fr_2) < 1 and jump.kind == "oscillating"
    steps = jump.steps()
    assert "momentum" in steps.markdown() and SI(steps.values["y_2"], "m") == pytest.approx(SI(jump.y_2, "m"), rel=1e-8)
    assert SI(steps.values["Wdot"], "kW") == pytest.approx(SI(jump.power, "kW"), rel=1e-8)
    closed(jump.plot())
    with pytest.raises(ValueError, match="supercritical"):
        channel.jump(m(1.5))
    # in another section it is found numerically, and loses head too
    other = canal().jump(m(0.3))
    assert SI(other.head_loss, "m") > 0 and "power" not in other.table()
    steps = other.steps()
    assert "Brent" in steps.markdown() and SI(steps.values["h_L"], "m") == pytest.approx(SI(other.head_loss, "m"), rel=1e-8)


# ------------------------------------------------------- water surface profiles

def test_a_profile_is_named_by_its_slope_and_its_zone():
    mild, steep, flat = rectangle(0.0008), rectangle(0.02), rectangle(0)
    y_n, y_c = SI(mild.normal_depth, "m"), SI(mild.critical_depth, "m")
    found = {name: mild.profile(m(depth)) for name, depth in (("M1", 2.5), ("M2", 1.2), ("M3", 0.3))}
    found.update({name: steep.profile(m(depth)) for name, depth in (("S1", 1.5), ("S2", 0.8), ("S3", 0.3))})
    found["H3"] = flat.profile(m(0.3))
    for name, profile in found.items():
        assert profile.kind == name
    # a subcritical surface is followed upstream, a supercritical one downstream
    assert [found[name].direction for name in ("M1", "M2", "M3", "S1", "S2", "S3", "H3")] == [
        "upstream", "upstream", "downstream", "upstream", "downstream", "downstream", "downstream"]
    # each ends near the normal depth, which it only approaches, or at the critical depth
    assert SI(found["M1"].y_end, "m") == pytest.approx(1.01*y_n) and SI(found["M2"].y_end, "m") == pytest.approx(0.99*y_n)
    assert SI(found["M3"].y_end, "m") == pytest.approx(y_c, rel=1e-5)
    s_n, s_c = SI(steep.normal_depth, "m"), SI(steep.critical_depth, "m")
    assert SI(found["S1"].y_end, "m") == pytest.approx(s_c, rel=1e-5) and SI(found["S2"].y_end, "m") == pytest.approx(1.01*s_n)
    assert SI(found["S3"].y_end, "m") == pytest.approx(0.99*s_n)
    with pytest.raises(ValueError, match="no end of its own"):
        flat.profile(m(1.5))
    with pytest.raises(ValueError, match="stays between"):
        mild.profile(m(2.5), to=m(1.0))
    with pytest.raises(ValueError, match="normal depth"):
        mild.profile(mild.normal_depth)
    with pytest.raises(TypeError, match="not both"):
        mild.profile(m(2.5), to=m(2), length=m(-100))


def test_a_profile_s_length_is_the_surface_s_equation_integrated():
    channel = canal()
    y_0, y_1 = 1.6, 1.2
    profile = channel.profile(m(y_0), to=m(y_1))
    Q, n, S, geometry, numbers = channel._numbers(channel._given())

    def slope(x, y):
        state = channel.at(m(float(y[0])))
        return [(S - SI(state.S_f))/(1 - SI(state.Fr)**2)]

    # by another routine: dy/dx integrated along the channel, upstream, over the length found
    length = SI(profile.length, "m")
    assert length < 0 and profile.kind == "M1"
    other = integrate.solve_ivp(slope, (0, length), [y_0], rtol=1e-9, atol=1e-11)
    assert other.y[0][-1] == pytest.approx(y_1, rel=1e-6)
    # a point along it, and a length in place of a depth
    assert SI(profile.at(Quantity(length/2, "m")), "m") == pytest.approx(
        integrate.solve_ivp(slope, (0, length/2), [y_0], rtol=1e-9, atol=1e-11).y[0][-1], rel=1e-3)
    assert SI(channel.profile(m(y_0), length=Quantity(length, "m")).y_end, "m") == pytest.approx(y_1, rel=1e-8)
    assert len(SI(profile.x, "m")) == 81 and SI(profile.x, "m")[0] == 0
    with pytest.raises(ValueError, match="runs from"):
        profile.at(m(10))
    # a long way upstream of a dam the flow is uniform
    far = channel.profile(m(y_0), length=Quantity(-50, "km"))
    assert SI(far.y_end, "m") == pytest.approx(SI(channel.normal_depth, "m"), rel=1e-8)
    assert SI(far.length, "m") == pytest.approx(-50000)
    # a profile that reaches the critical depth ends there
    with pytest.raises(ValueError, match="ends before that length"):
        rectangle().profile(m(0.3), length=m(5000))


def test_the_direct_step_method_comes_to_the_integral_with_more_steps():
    profile = canal().profile(m(1.6), to=m(1.2))
    length = SI(profile.length, "m")

    def by_steps(rows):
        steps = profile.steps(rows)
        text = steps.markdown()
        return float(text.split("The steps add up to ")[1].split(" m")[0]), steps, text

    few, steps, text = by_steps(4)
    many, _, _ = by_steps(40)
    assert abs(many - length) < abs(few - length) and many == pytest.approx(length, rel=1e-3)
    assert "direct step" in text and "M1 profile" in text and text.count("\n| ") >= 6
    # the first step in full is the table's first
    first = float(text.split("\n| ")[4].split("|")[7])
    assert SI(steps.values["Delta_x"], "m") == pytest.approx(first, rel=1e-3)
    with pytest.raises(ValueError, match="whole number"):
        profile.steps(0)


# ---------------------------------------------- uncertainty, steps, plots, sources

def test_an_uncertain_value_is_followed_into_every_result():
    channel = Channel(Rectangle(b=m(4)), Q=Quantity(12.0, "m^3/s", uncertainty=0.6), n=Quantity(0.013, "", uncertainty=0.001),
                      slope=0.0008)
    for value in (channel.normal_depth, channel.critical_depth, channel.at(m(2)).Fr, channel.jump(m(0.4)).y_2,
                  channel.profile(m(2.5)).length, channel.profile(m(2.5)).x, channel.profile(m(2.5)).at(m(-300))):
        assert uncertainty.spread_of(value) is not None
    # the roughness isn't in the critical depth, which friction has no part in
    rough = Channel(Rectangle(b=m(4)), Q=Quantity(12, "m^3/s"), n=Quantity(0.013, "", uncertainty=0.001), slope=0.0008)
    assert uncertainty.spread_of(rough.critical_depth) is None and uncertainty.spread_of(rough.normal_depth) is not None
    assert uncertainty.spread_of(rectangle().normal_depth) is None


def test_a_channel_s_steps_find_its_depths_again():
    for channel in (canal(), Channel(Circle(D=m(1.2)), Q=Quantity(1, "m^3/s"), n=0.013, slope=0.002), rectangle(0)):
        steps = channel.steps()
        text = steps.markdown()
        assert "Brent" in text and SI(steps.values["Vdot_c"], "m^3/s") == pytest.approx(SI(channel.Q, "m^3/s"), rel=1e-8)
        if channel.kind != "horizontal":
            assert SI(steps.values["Vdot_n"], "m^3/s") == pytest.approx(SI(channel.Q, "m^3/s"), rel=1e-8)
        else:
            assert "no normal depth" in text


def test_each_result_draws_itself():
    channel = canal()
    axes = channel.profile(m(1.6)).plot()
    assert axes.get_xlabel().startswith("Distance") and "M1 profile" in axes.get_title(loc="left")
    closed(axes)
    closed(rectangle(0.02).profile(m(0.8)).plot())
    closed(rectangle(0).profile(m(0.3)).plot())
    closed(channel.plot())
    closed(channel.plot(depths=[m(0.5), channel.alternate_depth(m(0.5))]))
    closed(channel.plot(depths=Quantity([0.5, 1.2], "m")))
    closed(channel.plot_section())
    closed(Channel(Circle(D=m(1.2)), Q=Quantity(1, "m^3/s"), n=0.013, slope=0.002).plot_section(m(0.9)))
    closed(Channel(Triangle(z=1.5), Q=Quantity(2, "m^3/s"), n=0.02, slope=0.005).plot_section())
    closed(rectangle(0).plot_section())


def test_each_result_names_the_library_s_formulas_it_rests_on():
    channel = canal()
    names = lambda result: {formula.id.split(".")[-1] for formula in result.formulas}  # noqa: E731
    assert {"manning", "critical_flow"} <= names(channel)
    assert {"gradually_varied_flow", "friction_slope_manning", "direct_step"} <= names(channel.profile(m(1.6)))
    assert {"momentum_function", "hydraulic_jump"} <= names(rectangle().jump(m(0.4)))
    assert "hydraulic_jump" not in names(channel.jump(m(0.3)))
    assert {"channel_flow_area", "froude_number", "specific_energy_section"} <= names(channel.at(m(1)))
    for name in ("channel_flow_area", "channel_wetted_perimeter", "channel_top_width", "circular_section_angle",
                 "hydraulic_depth", "critical_flow", "specific_energy_section", "friction_slope_manning",
                 "gradually_varied_flow", "direct_step", "momentum_function"):
        assert F.get(f"fluids.{name}").figures, name


def test_a_section_follows_the_uncertainty_of_the_depth_and_of_its_own_dimensions():
    section = Trapezoid(b=Quantity(3, "m"), z=2)
    depth = Quantity(1.2, "m").plus_minus(0.05)
    state = Channel(section, Q=Quantity(20, "m^3/s"), n=0.015, slope=0.001).at(depth)
    for found, same in ((section.area(depth), state.A), (section.wetted_perimeter(depth), state.P),
                        (section.top_width(depth), state.B), (section.hydraulic_radius(depth), state.R_h)):
        assert SI(found, found.units) == pytest.approx(SI(same, found.units))
        assert uncertainty.spread_of(found).size() == pytest.approx(uncertainty.spread_of(same.to(found.units)).size())
    # dA/dy is the top width
    assert uncertainty.spread_of(section.area(depth)).size() == pytest.approx(0.05*7.8, rel=1e-6)
    assert uncertainty.spread_of(section.hydraulic_depth(depth)) is not None
    assert uncertainty.spread_of(section.area(Quantity(2, "m"))) is None          # a whole number is exact
    wide = Trapezoid(b=Quantity(3, "m").plus_minus(0.1), z=2)
    assert uncertainty.spread_of(wide.area(Quantity(2, "m"))).size() == pytest.approx(0.1*2)
    with pytest.raises(ValueError, match="section's height"):
        Circle(D=Quantity(1.2, "m")).area(Quantity(1.5, "m"))


def test_each_section_has_its_own_case_of_the_formulas():
    m = lambda value: Quantity(value, "m")      # noqa: E731
    for name, formula in (("A", F.channel_flow_area), ("P_w", F.channel_wetted_perimeter), ("B", F.channel_top_width)):
        width = {"b": m(4)} if name == "B" else {"b": m(4), "y": m(1.5)}
        assert SI(formula(**width, section="rectangle"), "m^2" if name == "A" else "m") == pytest.approx(
            SI(formula(b=m(4), z=0, y=m(1.5), section="trapezoid"), "m^2" if name == "A" else "m"))
        assert SI(formula(z=1.5, y=m(1.2), section="triangle"), "m^2" if name == "A" else "m") == pytest.approx(
            SI(formula(b=m(0), z=1.5, y=m(1.2), section="trapezoid"), "m^2" if name == "A" else "m"))
    # the steps name the section the channel has
    for section in (Rectangle(b=m(4)), Trapezoid(b=m(3), z=2), Triangle(z=1.5), Circle(D=m(2))):
        canal = Channel(section, Q=Quantity(3, "m^3/s"), n=0.015, slope=0.001)
        state = canal.at(m(0.5))
        source = state.steps().source
        assert f"section='{section.shape}'" in source and source.count("section=") == source.count(f"'{section.shape}'")
        assert state.steps().markdown()


def test_a_table_gives_a_result_as_it_prints_by_itself():
    canal = Channel(Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013, slope=0.0008)
    jump = canal.jump(Quantity(0.4, "m"))
    assert "±" in str(jump.y_2) and f"depth after = {jump.y_2}" in jump.table()
    assert f"head lost = {jump.head_loss}" in jump.table()
    state = canal.at(Quantity(2.0, "m").plus_minus(0.1))
    assert f"flow area = {state.A}" in state.table() and "±" in str(state.A)
    assert "critical depth = 0.97179 m" in canal.table()
