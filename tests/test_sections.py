"""
kj.sections: the area, centroid, second moments of area and section
moduli of a section built of simple shapes.

Each shape is checked against its closed form and the formula library's
entry, a built-up section against the same section made another way and
against a table worked by hand, and the first moment of area against the
integral it stands for.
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
from kilojoule import sections  # noqa: E402
from kilojoule._uncertainty import _core as uncertainty  # noqa: E402


def mm(value):
    return Quantity(value, "mm")


def SI(value, units=""):
    return float(value.to(units).magnitude) if hasattr(value, "to") else float(value)


def test_a_rectangle():
    s = sections.rectangle(mm(60), mm(120))
    assert SI(s.A, "mm^2") == pytest.approx(7200) and [SI(v, "mm") for v in s.centroid] == pytest.approx([0, 0], abs=1e-12)
    assert SI(s.I_x, "mm^4") == pytest.approx(60*120**3/12) and SI(s.I_y, "mm^4") == pytest.approx(120*60**3/12)
    assert SI(s.I_xy, "mm^4") == pytest.approx(0, abs=1e-6) and SI(s.J, "mm^4") == pytest.approx(SI(s.I_x + s.I_y, "mm^4"))
    assert SI(s.S_x, "mm^3") == pytest.approx(60*120**2/6) and SI(s.Z_x, "mm^3") == pytest.approx(60*120**2/4)
    assert SI(s.shape_factor) == pytest.approx(1.5) and SI(s.r_x, "mm") == pytest.approx(120/math.sqrt(12))
    assert SI(s.r_min, "mm") == pytest.approx(60/math.sqrt(12)) and SI(s.c, "mm") == pytest.approx(60)
    assert SI(s.c_top, "mm") == pytest.approx(60) and SI(s.width, "mm") == pytest.approx(60) and SI(s.height, "mm") == pytest.approx(120)
    assert s.I_x.units == mm(1).units**4
    assert SI(s.I_x, "m^4") == pytest.approx(SI(F.second_moment_of_area(shape="rectangle", b=mm(60), h=mm(120)), "m^4"))
    # the first moment of the area above a cut, and the parabola of the shear stress it gives
    for y in (-60, -20, 0, 30, 60):
        assert SI(s.Q(mm(y)), "mm^3") == pytest.approx(60/2*(60**2 - y**2), abs=1e-6)
        assert SI(s.width_at(mm(y)), "mm") == pytest.approx(60 if abs(y) < 60 else SI(s.width_at(mm(y)), "mm"))
    V = Quantity(20, "kN")
    tau = F.transverse_shear_stress(V=V, Q=s.Q(mm(30)), I=s.I_x, t=s.width_at(mm(30)))
    assert SI(tau, "MPa") == pytest.approx(SI(F.rectangular_section_shear_stress(V=V, b=mm(60), h=mm(120), y=mm(30)), "MPa"))
    with pytest.raises(ValueError, match="outside the section"):
        s.Q(mm(61))
    assert "Section(rectangle: A = 7200 mm" in repr(s) and "I_x" in s.table() and "<table>" in s._repr_html_()


def test_a_table_and_a_printed_property_show_the_same_digits():
    s = sections.angle(b=mm(100), h=mm(150), t=mm(10))  # I_x is 5576250 mm⁴, a five after five figures
    assert str(s.I_x) == "5.5763×10⁶ mm⁴" and str(s.I_xy) == "-1.9688×10⁶ mm⁴"
    assert f"I_x = {s.I_x}" in s.table() and f"I_x = {s.I_x})" in repr(s)


def test_round_shapes_are_exact():
    c = sections.circle(mm(40))
    assert SI(c.A, "mm^2") == pytest.approx(math.pi*400) and SI(c.I_x, "mm^4") == pytest.approx(math.pi*40**4/64)
    assert SI(c.J, "mm^4") == pytest.approx(math.pi*40**4/32) and SI(c.Z_x, "mm^3") == pytest.approx(40**3/6)
    assert SI(c.shape_factor) == pytest.approx(16/(3*math.pi)) and SI(c.Q(mm(0)), "mm^3") == pytest.approx(40**3/12)
    assert SI(c.width_at(mm(12)), "mm") == pytest.approx(2*math.sqrt(400 - 144))
    t = sections.tube(mm(50), mm(40))
    assert SI(t.I_x, "mm^4") == pytest.approx(math.pi*(50**4 - 40**4)/64) and SI(t.Z_x, "mm^3") == pytest.approx((50**3 - 40**3)/6)
    assert SI(t.width_at(mm(0)), "mm") == pytest.approx(10) and SI(t.Q(mm(0)), "mm^3") == pytest.approx((50**3 - 40**3)/12)
    assert SI(sections.tube(mm(50), t=mm(5)).I_x, "mm^4") == pytest.approx(SI(t.I_x, "mm^4"))
    assert SI(t.I_x, "m^4") == pytest.approx(SI(F.second_moment_of_area(shape="hollow circle", d_o=mm(50), d_i=mm(40)), "m^4"))
    h = sections.semicircle(mm(50))
    assert SI(h.A, "mm^2") == pytest.approx(math.pi*2500/2) and SI(h.I_x, "mm^4") == pytest.approx((math.pi/8 - 8/(9*math.pi))*50**4)
    assert SI(h.I_y, "mm^4") == pytest.approx(math.pi*50**4/8) and SI(h.c_bottom, "mm") == pytest.approx(4*50/(3*math.pi))
    assert SI(h.c_top, "mm") == pytest.approx(50 - 4*50/(3*math.pi))
    with pytest.raises(TypeError, match="inner diameter, d_i=, or the wall's thickness"):
        sections.tube(mm(50))
    with pytest.raises(ValueError, match="smaller than the outer"):
        sections.tube(mm(40), mm(50))


def test_a_triangle_and_a_polygon():
    t = sections.triangle(mm(60), mm(90))
    assert SI(t.A, "mm^2") == pytest.approx(2700) and SI(t.I_x, "mm^4") == pytest.approx(60*90**3/36)
    assert SI(t.c_bottom, "mm") == pytest.approx(30) and SI(t.c_top, "mm") == pytest.approx(60)
    assert SI(t.S_x, "mm^3") == pytest.approx(60*90**3/36/60) and SI(t.S_bottom, "mm^3") == pytest.approx(60*90**3/36/30)
    right = sections.triangle(mm(60), mm(90), apex=mm(0))
    assert SI(right.I_x, "mm^4") == pytest.approx(60*90**3/36) and SI(right.I_y, "mm^4") == pytest.approx(90*60**3/36)
    assert SI(right.I_xy, "mm^4") == pytest.approx(-60**2*90**2/72)
    same = sections.polygon([(mm(0), mm(0)), (mm(60), mm(0)), (mm(0), mm(90))])
    for name in ("A", "I_x", "I_y", "I_xy", "Z_x"):
        assert SI(getattr(same, name), f"mm^{same._POWERS[name]}") == pytest.approx(SI(getattr(right, name), f"mm^{same._POWERS[name]}"))
    assert [SI(v, "mm") for v in same.centroid] == pytest.approx([20, 30])
    clockwise = sections.polygon([(mm(0), mm(90)), (mm(60), mm(0)), (mm(0), mm(0))])
    assert SI(clockwise.I_x, "mm^4") == pytest.approx(SI(same.I_x, "mm^4"))
    with pytest.raises(ValueError, match="three corners"):
        sections.polygon([(mm(0), mm(0)), (mm(1), mm(1))])


def test_the_rolled_shapes_against_the_library_and_themselves():
    dims = dict(b=mm(100), h=mm(200), t_w=mm(6), t_f=mm(10))
    beam = sections.I(**dims)
    assert SI(beam.I_x, "m^4") == pytest.approx(SI(F.second_moment_of_area(shape="I-section", **dims), "m^4"))
    assert SI(beam.A, "mm^2") == pytest.approx(2*1000 + 180*6) and SI(beam.I_y, "mm^4") == pytest.approx(2*10*100**3/12 + 180*6**3/12)
    web, flange = sections.rectangle(mm(6), mm(180)), sections.rectangle(mm(100), mm(10))
    built = flange.at(y=mm(-95)) + web + flange.at(y=mm(95))
    for name in ("A", "I_x", "I_y", "Z_x"):
        assert SI(getattr(built, name), f"mm^{beam._POWERS[name]}") == pytest.approx(SI(getattr(beam, name), f"mm^{beam._POWERS[name]}"))
    assert SI(beam.Z_x, "mm^3") == pytest.approx(2*(1000*95 + 90*6*45))
    assert SI(beam.Q(mm(0)), "mm^3") == pytest.approx(1000*95 + 90*6*45) and SI(beam.Q(mm(90)), "mm^3") == pytest.approx(1000*95)
    assert SI(beam.width_at(mm(0)), "mm") == pytest.approx(6) and 1.1 < SI(beam.shape_factor) < 1.2
    tube = sections.box(mm(60), mm(100), mm(5))
    assert SI(tube.I_x, "m^4") == pytest.approx(SI(F.second_moment_of_area(shape="rectangular tube", b=mm(60), h=mm(100), t=mm(5)), "m^4"))
    assert SI(tube.width_at(mm(0)), "mm") == pytest.approx(10)
    solid = sections.rectangle(mm(60), mm(100)) - sections.rectangle(mm(50), mm(90))
    assert SI(solid.I_x, "mm^4") == pytest.approx(SI(tube.I_x, "mm^4")) and "- rectangle" in repr(solid)
    channel = sections.channel(mm(80), mm(200), mm(8), mm(12))
    assert SI(channel.I_xy, "mm^4") == pytest.approx(0, abs=1e-3) and SI(channel.c_top, "mm") == pytest.approx(100)
    assert SI(channel.c_left, "mm") < 40 < SI(channel.c_right, "mm")
    assert SI(channel.I_x, "mm^4") == pytest.approx((80*200**3 - 72*176**3)/12)
    with pytest.raises(ValueError, match="thinner"):
        sections.I(b=mm(100), h=mm(200), t_w=mm(6), t_f=mm(120))


def test_a_tee_worked_by_hand():
    tee = sections.tee(b=mm(150), h=mm(200), t_w=mm(12), t_f=mm(20))
    stem, flange = 12*180, 150*20
    ybar = (stem*90 + flange*190)/(stem + flange)
    I_x = 12*180**3/12 + stem*(90 - ybar)**2 + 150*20**3/12 + flange*(190 - ybar)**2
    assert SI(tee.A, "mm^2") == pytest.approx(stem + flange) and SI(tee.c_bottom, "mm") == pytest.approx(ybar)
    assert SI(tee.c_top, "mm") == pytest.approx(200 - ybar) and SI(tee.I_x, "mm^4") == pytest.approx(I_x)
    assert SI(tee.S_x, "mm^3") == pytest.approx(I_x/ybar) and SI(tee.S_top, "mm^3") == pytest.approx(I_x/(200 - ybar))
    assert SI(tee.about(-tee.c_bottom), "mm^4") == pytest.approx(I_x + (stem + flange)*ybar**2)
    # the first moment of area is largest at the centroid, and is the integral of y over the area beyond the cut
    ys = np.linspace(-ybar, 200 - ybar, 41)
    Q = [SI(tee.Q(mm(y)), "mm^3") for y in ys]
    assert max(Q) == pytest.approx(SI(tee.Q(mm(0)), "mm^3"), rel=1e-3) and Q[0] == pytest.approx(0, abs=1e-3) and Q[-1] == pytest.approx(0, abs=1e-6)
    assert SI(tee.Q(mm(0)), "mm^3") == pytest.approx(12*ybar**2/2)
    # the plastic neutral axis halves the area: here it lies in the flange, this far below the top
    depth = (stem + flange)/2/150
    assert SI(tee.Z_x, "mm^3") == pytest.approx(150*depth**2/2 + 150*(20 - depth)**2/2 + stem*(200 - depth - 90))
    steps = tee.steps()
    text = steps.markdown()
    assert "parallel axis theorem" in text and "Part 2, a rectangle" in text
    assert SI(steps.values["I_x"], "mm^4") == pytest.approx(I_x) and SI(steps.values["ybar"], "mm") == pytest.approx(ybar)      # above the bottom
    assert SI(steps.values["S_x"], "mm^3") == pytest.approx(I_x/ybar)


def test_an_angle_s_principal_axes():
    angle = sections.angle(b=mm(100), h=mm(150), t=mm(10))
    matrix = np.array([[SI(angle.I_x, "mm^4"), -SI(angle.I_xy, "mm^4")], [-SI(angle.I_xy, "mm^4"), SI(angle.I_y, "mm^4")]])
    low, high = np.linalg.eigvalsh(matrix)
    assert SI(angle.I_1, "mm^4") == pytest.approx(high) and SI(angle.I_2, "mm^4") == pytest.approx(low)
    assert SI(angle.I_xy, "mm^4") < 0                            # both legs lie in the quadrants where x y is negative
    t = math.radians(SI(angle.theta_p, "deg"))
    direction = np.array([math.cos(t), math.sin(t)])
    assert direction @ matrix @ direction == pytest.approx(high)
    assert SI(F.principal_second_moments(I_x=angle.I_x, I_y=angle.I_y, I_xy=angle.I_xy, which="maximum"), "mm^4") == pytest.approx(high)
    assert SI(angle.r_min, "mm") == pytest.approx(math.sqrt(low/SI(angle.A, "mm^2")))
    corners = [(0, 0), (100, 0), (100, 10), (10, 10), (10, 150), (0, 150)]
    same = sections.polygon([(mm(x), mm(y)) for x, y in corners])
    assert SI(same.I_x, "mm^4") == pytest.approx(SI(angle.I_x, "mm^4")) and SI(same.I_xy, "mm^4") == pytest.approx(SI(angle.I_xy, "mm^4"))
    ax = angle.plot()
    assert any(text.get_text() == "1" for text in ax.texts)
    plt.close(ax.figure)


def test_parts_added_and_taken_away():
    plate = sections.rectangle(mm(120), mm(20))
    drilled = plate - sections.circle(mm(10))
    assert SI(drilled.A, "mm^2") == pytest.approx(2400 - math.pi*25)
    assert SI(drilled.I_x, "mm^4") == pytest.approx(120*20**3/12 - math.pi*10**4/64)
    assert SI(drilled.width_at(mm(0)), "mm") == pytest.approx(110)
    beam = sections.I(b=mm(100), h=mm(200), t_w=mm(6), t_f=mm(10))
    covered = beam + sections.rectangle(mm(100), mm(12)).at(y=mm(106))
    assert SI(covered.centroid[1], "mm") > 0 and SI(covered.I_x, "mm^4") > SI(beam.I_x, "mm^4")
    assert SI(covered.height, "mm") == pytest.approx(212)
    moved = beam.at(x=mm(300), y=mm(-40))
    assert [SI(v, "mm") for v in moved.centroid] == pytest.approx([300, -40]) and SI(moved.I_x, "mm^4") == pytest.approx(SI(beam.I_x, "mm^4"))
    assert SI(sections.rectangle(mm(20), mm(20)).at(y=mm(10)).about(mm(-10)), "mm^4") == pytest.approx(20*20**3/3)
    with pytest.raises(ValueError, match="holes take away"):
        sections.circle(mm(10)) - sections.circle(mm(20))
    steps = drilled.steps()
    assert "taken away" in steps.markdown() and SI(steps.values["I_x"], "mm^4") == pytest.approx(SI(drilled.I_x, "mm^4"))
    assert SI(steps.values["A"], "mm^2") == pytest.approx(SI(drilled.A, "mm^2"))


def test_the_steps_of_one_shape_and_the_formulas_named():
    circle = sections.circle(mm(40))
    steps = circle.steps()
    assert "It is a circle" in steps.markdown() and SI(steps.values["I_x"], "mm^4") == pytest.approx(math.pi*40**4/64)
    assert SI(steps.values["r_x"], "mm") == pytest.approx(10)
    assert [formula.id for formula in circle.formulas] == ["second_moment_of_area", "section_modulus", "radius_of_gyration"]
    tee = sections.tee(b=mm(150), h=mm(200), t_w=mm(12), t_f=mm(20))
    assert "parallel_axis_theorem" in [formula.id for formula in tee.formulas] and kj.sections.tee is sections.tee
    ax = tee.plot()
    assert "mm" in ax.get_xlabel() and any(text.get_text() == "C" for text in ax.texts)
    plt.close(ax.figure)


def test_lengths_come_with_their_units_and_their_uncertainty():
    with pytest.raises(TypeError, match="give the width with its units"):
        sections.rectangle(60, mm(120))
    with pytest.raises(ValueError, match="the height"):
        sections.rectangle(mm(60), Quantity(3, "kg"))
    with pytest.raises(ValueError, match="must be positive"):
        sections.circle(mm(-5))
    inches = sections.rectangle(Quantity(2, "in"), Quantity(4, "in"))
    assert inches.I_x.units == Quantity(1, "in").units**4 and SI(inches.I_x, "in^4") == pytest.approx(2*4**3/12)
    s = sections.rectangle(mm(60), Quantity(120, "mm", uncertainty=1.2))
    spread = uncertainty.spread_of(s.I_x)
    assert spread is not None and uncertainty.spread_of(sections.rectangle(mm(60), mm(120)).I_x) is None
    change, = spread.shared.values()
    given, = uncertainty.spread_of(s._parts[0][1]["h"]).shared.values()
    assert abs(float(change))/SI(s.I_x, "mm^4") == pytest.approx(3*abs(float(given))/120, rel=2e-2)      # I goes as h cubed
    assert uncertainty.spread_of(s.S_x) is not None and uncertainty.spread_of(s.Q(mm(0))) is not None
    assert uncertainty.spread_of(s.I_y) is not None                # it goes as h too, to the first power


def test_a_symmetric_section_has_zeros_and_not_their_rounding():
    for s in (sections.channel(mm(80), mm(200), mm(8), mm(12)), sections.triangle(mm(60), mm(90)),
              sections.I(mm(100), mm(200), mm(6), mm(10)).at(x=mm(300), y=mm(500))):
        assert s.I_xy.magnitude == 0
    assert [value.magnitude for value in sections.channel(mm(80), mm(200), mm(8), mm(12)).centroid] == [0, 0]
    # the axis of the larger second moment of area: across a tall section, up a wide one
    assert SI(sections.rectangle(mm(20), mm(100)).theta_p, "deg") == 0
    assert SI(sections.rectangle(mm(100), mm(20)).theta_p, "deg") == pytest.approx(90)
    assert sections.angle(b=mm(100), h=mm(150), t=mm(10)).I_xy.magnitude == -1968750


def test_a_thin_section_keeps_a_small_product_of_inertia():
    s = sections.rectangle(mm(100), mm(20)) + sections.rectangle(mm(0.01), mm(0.01)).at(x=mm(40), y=mm(8))
    assert SI(s.I_xy, "mm^4") == pytest.approx(0.01**2*40*8, rel=1e-4)
