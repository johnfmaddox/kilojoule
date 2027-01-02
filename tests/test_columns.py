"""
kj.columns: the load a column buckles under.

Each column is checked against the formula library's own entries, the
limits every column must keep to (Johnson's parabola meets Euler's curve
at half the yield strength; a load on the axis stresses the section
evenly), and a column worked by hand.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

import kilojoule as kj  # noqa: E402
from kilojoule import Quantity  # noqa: E402
from kilojoule import formulas as F  # noqa: E402
from kilojoule import sections  # noqa: E402
from kilojoule._uncertainty import _core as uncertainty  # noqa: E402
from kilojoule.columns import Column  # noqa: E402

E, S_y = Quantity(200, "GPa"), Quantity(250, "MPa")
STEEL = dict(E=E, S_y=S_y)


def m(value):
    return Quantity(value, "m")


def mm(value):
    return Quantity(value, "mm")


def kN(value):
    return Quantity(value, "kN")


def SI(value, units=""):
    return float(value.to(units).magnitude) if hasattr(value, "to") else float(value)


def pipe():
    return sections.tube(mm(60), mm(50))


def beam():
    return sections.I(mm(100), mm(200), mm(6), mm(10))


def test_a_long_column_follows_euler():
    column = Column(m(3), section=pipe(), **STEEL)
    I, r = math.pi*(0.06**4 - 0.05**4)/64, math.sqrt(0.06**2 + 0.05**2)/4
    assert column.kind == "long" and SI(column.slenderness) == pytest.approx(3/r)
    assert SI(column.P_cr, "N") == pytest.approx(math.pi**2*200e9*I/9) and SI(column.P_cr, "N") == SI(column.P_E, "N")
    assert SI(column.P_cr, "N") == pytest.approx(SI(F.euler_buckling_load(E=E, I=pipe().I_x, L=m(3)), "N"))
    assert SI(column.sigma_cr, "Pa") == pytest.approx(SI(F.critical_buckling_stress(E=E, L=m(3), r=pipe().r_x), "Pa"))
    assert SI(column.transition_slenderness) == pytest.approx(SI(F.transition_slenderness(E=E, S_y=S_y)))


def test_a_shorter_column_follows_johnson():
    column = Column(m(2), section=pipe(), **STEEL)
    assert column.kind == "intermediate" and SI(column.P_cr, "N") < SI(column.P_E, "N") and SI(column.P_cr, "N") < SI(column.P_y, "N")
    assert SI(column.sigma_cr, "Pa") == pytest.approx(SI(F.johnson_column(S_y=S_y, L=m(2), r=pipe().r_x, E=E), "Pa"))
    # the two formulas meet at the transition, at half the yield strength
    turn = SI(column.transition_slenderness)*SI(pipe().r_x, "m")
    for length in (turn*(1 - 1e-9), turn*(1 + 1e-9)):
        assert SI(Column(m(length), section=pipe(), **STEEL).sigma_cr, "MPa") == pytest.approx(125, rel=1e-6)


@pytest.mark.parametrize("ends, times", [("pinned-pinned", 1), ("fixed-fixed", 4), ("fixed-free", 0.25), ("free-fixed", 0.25),
                                         ("fixed-pinned", 2.0457), ("pinned-fixed", 2.0457)])
def test_the_ends_change_the_critical_load(ends, times):
    pinned, held = Column(m(8), section=pipe(), E=E), Column(m(8), section=pipe(), E=E, ends=ends)
    assert SI(held.P_cr/pinned.P_cr) == pytest.approx(times, rel=1e-4)
    assert SI(held.L_e, "m") == pytest.approx(8*SI(held.K))


def test_a_given_factor_takes_the_place_of_the_ideal_one():
    column = Column(m(8), section=pipe(), E=E, ends="fixed-fixed", K=0.65)
    assert SI(column.K) == 0.65 and SI(column.L_e, "m") == pytest.approx(5.2)


def test_a_column_bends_about_its_weakest_axis():
    section = beam()
    assert SI(Column(m(6), section=section, **STEEL).r, "mm") == pytest.approx(SI(section.r_y, "mm"))
    turned = sections.angle(b=mm(100), h=mm(150), t=mm(10))                     # its principal axes aren't x and y
    assert SI(Column(m(6), section=turned, **STEEL).r, "mm") == pytest.approx(SI(turned.r_min, "mm"))
    plain = Column(m(6), A=section.A, I=section.I_y, **STEEL)
    assert SI(plain.P_cr, "N") == pytest.approx(SI(Column(m(6), section=section, **STEEL).P_cr, "N"))


def test_bracing_gives_each_axis_its_own_length():
    section = beam()
    braced = Column(m(6), section=section, L_y=m(2), **STEEL)
    along, across = Column(m(6), A=section.A, I=section.I_x, **STEEL), Column(m(2), A=section.A, I=section.I_y, **STEEL)
    assert SI(braced.P_cr, "N") == pytest.approx(min(SI(along.P_cr, "N"), SI(across.P_cr, "N")))
    assert braced.axis == "y" and Column(m(6), section=section, L_y=m(1), **STEEL).axis == "x"
    assert Column(m(6), section=section, L_y=m(2), ends_y="fixed-fixed", **STEEL).axis == "x"
    assert Column(m(6), section=section, **STEEL).axis == "weakest"


def test_a_load_off_the_axis_bends_the_column():
    column = Column(m(3), section=pipe(), **STEEL)
    assert SI(column.stress(kN(20), e=mm(0)), "Pa") == pytest.approx(20e3/SI(pipe().A, "m^2"))
    expected = F.secant_formula(P=kN(20), A=pipe().A, e=mm(10), c=mm(30), r=pipe().r_x, L=m(3), E=E)
    assert SI(column.stress(kN(20), e=mm(10)), "Pa") == pytest.approx(SI(expected, "Pa"))
    load = column.yield_load(e=mm(10))
    assert SI(load, "N") < SI(column.P_cr, "N") and SI(column.stress(load, e=mm(10)), "MPa") == pytest.approx(250)
    assert SI(column.yield_load(e=mm(20)), "N") < SI(load, "N")
    with pytest.raises(ValueError, match="must be below Euler's, 72.24 kN"):
        column.stress(kN(80), e=mm(10))
    # about each axis of a braced column, with that axis's own length and fiber
    braced, section = Column(m(6), section=beam(), L_y=m(2), **STEEL), beam()
    for about, length, c, r in (("x", 6, 100, section.r_x), ("y", 2, 50, section.r_y)):
        expected = F.secant_formula(P=kN(50), A=section.A, e=mm(20), c=mm(c), r=r, L=m(length), E=E)
        assert SI(braced.stress(kN(50), mm(20), about=about), "Pa") == pytest.approx(SI(expected, "Pa"))


def test_the_allowable_load_and_the_safety_factor():
    column = Column(m(3), section=pipe(), **STEEL)
    assert SI(column.allowable_load(2), "N") == pytest.approx(SI(column.P_cr, "N")/2)
    assert SI(column.safety_factor(column.allowable_load(2.5))) == pytest.approx(2.5)


def test_a_material_gives_its_stiffness_and_strength():
    from kilojoule import solid

    names = [name for name in solid.materials() if _has(solid, name, "yield_strength")]
    metal = solid.Properties(names[0])
    column = Column(m(3), section=pipe(), material=metal)
    assert SI(column._E, "Pa") == SI(metal.modulus_of_elasticity(), "Pa") and SI(column._S_y, "Pa") == SI(metal.yield_strength(), "Pa")
    woods = [name for name in solid.materials() if _has(solid, name, "compressive_strength")]
    with pytest.raises(AttributeError, match="needs the yield strength"):
        Column(m(3), section=pipe(), material=solid.Properties(woods[0])).kind


def _has(solid, name, what):
    try:
        getattr(solid.Properties(name), what)()
    except Exception:
        return False
    return True


def test_what_a_column_refuses():
    with pytest.raises(TypeError, match="with its units"):
        Column(3, section=pipe(), **STEEL)
    with pytest.raises(ValueError, match="length must be positive"):
        Column(m(0), section=pipe(), **STEEL)
    with pytest.raises(TypeError, match="needs its section"):
        Column(m(3), A=Quantity(800, "mm^2"), **STEEL)
    with pytest.raises(TypeError, match="not both"):
        Column(m(3), section=pipe(), A=Quantity(800, "mm^2"), **STEEL)
    with pytest.raises(TypeError, match="modulus of elasticity"):
        Column(m(3), section=pipe())
    with pytest.raises(ValueError, match="'fixed-free', not 'welded'"):
        Column(m(3), section=pipe(), ends="welded", **STEEL)
    with pytest.raises(ValueError, match="aren't its principal axes"):
        Column(m(3), section=sections.angle(b=mm(100), h=mm(150), t=mm(10)), L_y=m(1), **STEEL)
    with pytest.raises(AttributeError, match="give c="):
        Column(m(3), A=Quantity(800, "mm^2"), I=Quantity(3e5, "mm^4"), **STEEL).stress(kN(5), e=mm(5))
    with pytest.raises(ValueError, match="weakest axis"):
        Column(m(3), section=pipe(), **STEEL).stress(kN(5), e=mm(5), about="x")
    with pytest.raises(AttributeError, match="needs the yield strength"):
        Column(m(3), section=pipe(), E=E).transition_slenderness


def test_us_units_come_back_as_us_units():
    column = Column(Quantity(10, "ft"), A=Quantity(4, "in^2"), I=Quantity(3, "in^4"), E=Quantity(29000, "ksi"))
    assert column.P_cr.units == Quantity(1, "kip").units and column.r.units == Quantity(1, "in").units
    assert SI(column.P_cr, "kip") == pytest.approx(math.pi**2*29000*3/120**2)


def test_an_uncertain_input_is_followed_into_every_result():
    column = Column(m(3), section=pipe(), E=Quantity(200, "GPa", uncertainty=10), S_y=S_y)
    change, = uncertainty.spread_of(column.P_cr).shared.values()
    given, = uncertainty.spread_of(column._E).shared.values()
    assert abs(float(change))/SI(column.P_cr, "kN") == pytest.approx(abs(float(given))/200, rel=1e-3)           # in proportion
    assert uncertainty.spread_of(column.slenderness) is None and uncertainty.spread_of(column.yield_load(e=mm(10))) is not None


@pytest.mark.parametrize("options", [dict(L=m(3)), dict(L=m(2), ends="fixed-pinned"), dict(L=m(2), ends="fixed-fixed", K=0.65)])
def test_the_steps_reach_the_same_load(options):
    column = Column(section=pipe(), **STEEL, **options)
    steps = column.steps()
    text = steps.markdown()
    assert SI(steps.values["P_cr"], "N") == pytest.approx(SI(column.P_cr, "N"))
    assert ("Euler's formula gives" if column.kind == "long" else "Johnson's formula gives") in text
    assert [formula.id for formula in column.formulas][-1] == ("critical_buckling_stress" if column.kind == "long" else "johnson_column")


def test_the_steps_of_a_braced_column_take_both_axes():
    column = Column(m(6), section=beam(), L_y=m(2), **STEEL)
    steps = column.steps()
    text = steps.markdown()
    assert "Bending about the x axis" in text and "Bending about the y axis" in text and "the y axis." in text
    assert SI(steps.values["P_cr"], "N") == pytest.approx(SI(column.P_cr, "N"))


@pytest.mark.parametrize("length", [0.3, 1.0, 1.3, 2.0, 2.4, 2.6, 3.0, 3.2, 3.5, 6.0])
def test_no_two_labels_of_the_curve_overlap(length):
    axes = Column(Quantity(length, "m", uncertainty=0), section=pipe(), **STEEL).plot()
    axes[1].figure.canvas.draw()
    boxes = [text.get_window_extent() for text in axes[1].texts]
    assert len(boxes) == 4 and not any(a.overlaps(b) for k, a in enumerate(boxes) for b in boxes[k + 1:])
    assert all(box.x0 >= axes[1].bbox.x0 for box in boxes)
    plt.close(axes[0].figure)


def test_the_column_is_drawn():
    for options in (dict(S_y=S_y), dict(), dict(S_y=S_y, ends="fixed-free"), dict(S_y=S_y, ends="fixed-fixed"), dict(S_y=S_y, ends="pinned-fixed")):
        axes = Column(m(3), section=pipe(), E=E, **options).plot()
        assert len(axes) == 2 and "Slenderness" in axes[1].get_xlabel() and "(MPa)" in axes[1].get_ylabel()
        plt.close(axes[0].figure)
    assert kj.columns.Column is Column and "<table>" in Column(m(3), section=pipe(), E=E)._repr_html_()


def test_the_tables_of_the_solid_mechanics_tools_keep_each_uncertainty():
    load, stiff = Quantity(10, "kN", uncertainty=0.5), Quantity(200, "GPa", uncertainty=10)
    state = kj.stress.State(sigma_x=Quantity(80, "MPa", uncertainty=4), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
    for tool, name in ((Column(m(3), section=pipe(), E=stiff, S_y=S_y), "critical load"), (state, "von Mises stress"),
                       (sections.tube(Quantity(60, "mm", uncertainty=1), mm(50)), "area"),
                       (kj.beams.simply_supported(m(4)).force(load, x=m(2)), "largest bending moment")):
        row, = (line for line in tool.table().splitlines() if line.startswith(f"{name} ="))
        assert "±" in row and "±" in tool._repr_html_()
    assert "±" not in Column(m(3), section=pipe(), **STEEL).table()
