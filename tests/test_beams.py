"""
kj.beams: a beam on any supports under any loads.

Each beam is checked against what must hold for every beam (the forces
and the moments on it balance; the shear force is the slope of the moment
and the load the slope of the shear force; the curvature is the moment
over E I; nothing moves at a support), the closed forms of the usual
cases, which the formula library has too, and beams worked by hand.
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
from kilojoule.beams import Beam, cantilever, simply_supported  # noqa: E402

E, I = Quantity(200, "GPa"), Quantity(8.64e-6, "m^4")
EI = 200e9*8.64e-6
STIFF = dict(E=E, I=I)


def m(value):
    return Quantity(value, "m")


def kN(value):
    return Quantity(value, "kN")


def SI(value, units=""):
    return float(value.to(units).magnitude) if hasattr(value, "to") else float(value)


def test_a_simply_supported_beam_under_a_uniform_load():
    w, L = 5e3, 4.0
    beam = simply_supported(m(4), **STIFF).load(Quantity(5, "kN/m"))
    assert [SI(r, "N") for r in beam.reactions] == pytest.approx([w*L/2, w*L/2]) and beam.determinate
    assert SI(beam.M_max, "N*m") == pytest.approx(w*L**2/8) and SI(beam.x_M_max, "m") == pytest.approx(2.0)
    assert SI(beam.V_max, "N") == pytest.approx(w*L/2)
    assert SI(beam.deflection_max, "m") == pytest.approx(5*w*L**4/(384*EI)) and SI(beam.x_deflection_max, "m") == pytest.approx(2.0)
    assert SI(beam.deflection(m(2)), "m") == pytest.approx(-5*w*L**4/(384*EI))          # downward
    assert SI(beam.slope(m(0)), "rad") == pytest.approx(-w*L**3/(24*EI)) and SI(beam.slope(m(4)), "rad") == pytest.approx(w*L**3/(24*EI))
    assert SI(beam.slope_max, "rad") == pytest.approx(w*L**3/(24*EI))
    # the library's table says the same, as sizes
    given = dict(w=Quantity(5, "kN/m"), L=m(4), E=E, I=I)
    assert SI(beam.deflection_max, "m") == pytest.approx(SI(F.beam_maximum_deflection(support="simply supported", load="uniform load", **given), "m"))
    assert SI(beam.M_max, "N*m") == pytest.approx(SI(F.beam_maximum_moment(support="simply supported", load="uniform load", w=given["w"], L=m(4)), "N*m"))
    for x in (0.5, 1.3, 3.1):
        expected = F.simply_supported_beam_deflection(load="uniform load", x=m(x), **given)
        assert SI(beam.deflection(m(x)), "m") == pytest.approx(-SI(expected, "m"))
    assert beam.M_max.units == Quantity(1, "kN*m").units and beam.deflection_max.units == Quantity(1, "mm").units
    assert "Beam(4 m: pin at 0 m, roller at 4 m; 1 load)" == repr(beam) and "largest bending moment" in beam.table()


@pytest.mark.parametrize("a", [1.0, 2.0, 3.2])
def test_a_force_anywhere_on_a_simply_supported_beam(a):
    P, L = 10e3, 4.0
    beam = simply_supported(m(4), **STIFF).force(kN(10), x=m(a))
    assert [SI(r, "N") for r in beam.reactions] == pytest.approx([P*(L - a)/L, P*a/L])
    assert SI(beam.M_max, "N*m") == pytest.approx(P*a*(L - a)/L) and SI(beam.x_M_max, "m") == pytest.approx(a)
    assert SI(beam.M(m(a)), "N*m") == pytest.approx(P*a*(L - a)/L)
    for x in (0.4, 1.9, 2.6, 3.7):
        expected = F.simply_supported_beam_deflection(load="force at a", P=kN(10), a=m(a), x=m(x), L=m(4), E=E, I=I)
        assert SI(beam.deflection(m(x)), "m") == pytest.approx(-SI(expected, "m"))
    # the shear force jumps by the force where it acts: the value there is the one just to its right
    assert SI(beam.V(m(a)), "N") == pytest.approx(-P*a/L) and SI(beam.V(m(a - 1e-6)), "N") == pytest.approx(P*(L - a)/L)


def test_a_cantilever_against_the_library():
    L = 2.0
    given = dict(L=m(2), E=E, I=I)
    force = cantilever(m(2), **STIFF).force(kN(1), x=m(2))
    assert not force._supports[0][0] != "fixed" and force.determinate
    assert SI(force.reactions[0], "N") == pytest.approx(1000) and SI(force.fixing_moment(m(0)), "N*m") == pytest.approx(1000*L)
    assert SI(force.M(m(0)), "N*m") == pytest.approx(-2000) and SI(force.M_max, "N*m") == pytest.approx(2000)
    assert SI(force.deflection(m(2)), "m") == pytest.approx(-1000*L**3/(3*EI)) and SI(force.slope(m(2)), "rad") == pytest.approx(-1000*L**2/(2*EI))
    uniform = cantilever(m(2), **STIFF).load(Quantity(2, "kN/m"))
    falling = cantilever(m(2), **STIFF).load(Quantity(6, "kN/m"), w_end=Quantity(0, "kN/m"))
    couple = cantilever(m(2), **STIFF).moment(Quantity(-3, "kN*m"), x=m(2))               # clockwise: it bends the beam down
    for x in (0.5, 1.2, 2.0):
        for beam, load, value in ((force, "end force", dict(P=kN(1))), (uniform, "uniform load", dict(w=Quantity(2, "kN/m"))),
                                  (falling, "triangular load", dict(w=Quantity(6, "kN/m"))),
                                  (couple, "end moment", dict(M_0=Quantity(3, "kN*m")))):
            expected = F.cantilever_beam_deflection(load=load, x=m(x), **value, **given)
            assert SI(beam.deflection(m(x)), "m") == pytest.approx(-SI(expected, "m")), load
    assert SI(uniform.deflection_max, "m") == pytest.approx(2000*L**4/(8*EI)) and SI(uniform.x_deflection_max, "m") == pytest.approx(2.0)
    assert SI(falling.reactions[0], "N") == pytest.approx(6000) and SI(falling.fixing_moment(m(0)), "N*m") == pytest.approx(6000*L/3)
    assert SI(couple.reactions[0], "N") == pytest.approx(0, abs=1e-6) and SI(couple.M(m(1)), "N*m") == pytest.approx(-3000)
    with pytest.raises(ValueError, match="puts no moment"):
        simply_supported(m(2)).force(kN(1), x=m(1)).fixing_moment(m(0))


def test_beams_that_statics_alone_cannot_solve():
    w, L = 5e3, 4.0
    load = Quantity(5, "kN/m")
    both = Beam(m(4), **STIFF).fixed(m(0)).fixed(m(4)).load(load)
    assert not both.determinate and [SI(r, "N") for r in both.reactions] == pytest.approx([w*L/2, w*L/2])
    assert SI(both.fixing_moment(m(0)), "N*m") == pytest.approx(w*L**2/12) and SI(both.fixing_moment(m(4)), "N*m") == pytest.approx(-w*L**2/12)
    assert SI(both.M(m(2)), "N*m") == pytest.approx(w*L**2/24) and SI(both.M_max, "N*m") == pytest.approx(w*L**2/12)
    assert SI(both.deflection_max, "m") == pytest.approx(w*L**4/(384*EI))
    center = Beam(m(4), **STIFF).fixed(m(0)).fixed(m(4)).force(kN(10), x=m(2))
    assert SI(center.deflection_max, "m") == pytest.approx(10e3*L**3/(192*EI)) and SI(center.M_max, "N*m") == pytest.approx(10e3*L/8)
    for x in (0.6, 2.0, 3.3):
        expected = F.fixed_beam_deflection(load="center force", P=kN(10), x=m(x), L=m(4), E=E, I=I)
        assert SI(center.deflection(m(x)), "m") == pytest.approx(-SI(expected, "m"))
    propped = Beam(m(4), **STIFF).fixed(m(0)).roller(m(4)).load(load)
    assert SI(propped.reaction(m(4)), "N") == pytest.approx(3*w*L/8) and SI(propped.reaction(m(0)), "N") == pytest.approx(5*w*L/8)
    assert SI(propped.fixing_moment(m(0)), "N*m") == pytest.approx(w*L**2/8)
    assert SI(propped.deflection_max, "m") == pytest.approx((39 + 55*math.sqrt(33))*w*L**4/(65536*EI))
    assert SI(propped.x_deflection_max, "m") == pytest.approx((15 - math.sqrt(33))/16*L)
    assert SI(propped.deflection(m(2)), "m") == pytest.approx(
        -SI(F.propped_cantilever_deflection(w=load, x=m(2), L=m(4), E=E, I=I), "m"))
    # two equal spans under one load: the middle support takes five eighths of it
    two = Beam(m(8)).pin(m(0)).roller(m(4)).roller(m(8)).load(load)
    assert [SI(r, "N") for r in two.reactions] == pytest.approx([0.375*w*L, 1.25*w*L, 0.375*w*L])
    assert SI(two.M(m(4)), "N*m") == pytest.approx(-w*L**2/8)
    steps = propped.steps()
    assert "statically indeterminate" in steps.markdown() and "no slope at a built-in end" in steps.markdown()


def test_a_beam_with_an_overhang_worked_by_hand():
    beam = Beam(m(6), **STIFF).pin(m(0)).roller(m(4)).load(Quantity(5, "kN/m")).force(kN(8), x=m(6))
    assert SI(beam.reaction(m(4)), "kN") == pytest.approx((5*6*3 + 8*6)/4) and SI(beam.reaction(m(0)), "kN") == pytest.approx(38 - 34.5)
    assert SI(beam.M(m(4)), "kN*m") == pytest.approx(-(5*2*1 + 8*2)) and SI(beam.M_max, "kN*m") == pytest.approx(26)
    assert SI(beam.x_M_max, "m") == pytest.approx(4.0) and SI(beam.V_max, "kN") == pytest.approx(18)
    assert SI(beam.deflection(m(0)), "mm") == pytest.approx(0, abs=1e-9) and SI(beam.deflection(m(4)), "mm") == pytest.approx(0, abs=1e-9)
    assert SI(beam.deflection(m(6)), "mm") < 0
    steps = beam.steps()
    text = steps.markdown()
    assert "moments about A balance" in text and "Shear force and bending moment" in text and "0 to 4" in text
    assert SI(steps.values["R_B"], "kN") == pytest.approx(34.5) and SI(steps.values["R_A"], "kN") == pytest.approx(3.5)
    assert SI(steps.values["W_1"], "kN") == pytest.approx(30)


def mixed():
    beam = Beam(m(5), **STIFF).pin(m(0.5)).roller(m(4)).fixed(m(5))
    beam.load(Quantity(3, "kN/m"), start=m(0), end=m(2.5), w_end=Quantity(7, "kN/m")).load(Quantity(-2, "kN/m"), start=m(3), end=m(4.5))
    return beam.force(kN(6), x=m(1.5)).force(kN(-4), x=m(3.5)).moment(Quantity(5, "kN*m"), x=m(2))


def test_what_holds_for_every_beam():
    beam = mixed()
    loads = (3 + 7)/2*2.5 - 2*1.5 + 6 - 4
    assert sum(SI(r, "kN") for r in beam.reactions) == pytest.approx(loads)
    assert SI(beam.V(m(0)), "kN") == pytest.approx(0, abs=1e-9) and SI(beam.M(m(0)), "kN*m") == pytest.approx(0, abs=1e-9)
    for kind, x in beam._supports:
        assert SI(beam.deflection(x), "mm") == pytest.approx(0, abs=1e-9)
        if kind == "fixed":
            assert SI(beam.slope(x), "rad") == pytest.approx(0, abs=1e-12)
    h = 1e-4

    def load(x):
        return 3 + 4*x/2.5 if x < 2.5 else -2.0 if 3 < x < 4.5 else 0.0

    for x in (0.2, 0.9, 1.8, 2.3, 2.8, 3.2, 3.8, 4.3, 4.8):
        V, M = (lambda at: SI(beam.V(m(at)), "kN")), (lambda at: SI(beam.M(m(at)), "kN*m"))
        v = lambda at: SI(beam.deflection(m(at)), "m")  # noqa: E731
        assert (M(x + h) - M(x - h))/(2*h) == pytest.approx(V(x), abs=1e-5)
        assert (V(x + h) - V(x - h))/(2*h) == pytest.approx(-load(x), abs=1e-5)
        assert SI(beam.slope(m(x)), "rad") == pytest.approx((v(x + h) - v(x - h))/(2*h), rel=1e-5, abs=1e-12)
        slope = lambda at: SI(beam.slope(m(at)), "rad")  # noqa: E731
        assert (slope(x + h) - slope(x - h))/(2*h)*EI == pytest.approx(M(x)*1e3, rel=1e-5, abs=1e-3)
    # the couple makes the moment jump, and the values are given for arrays of places too
    assert SI(beam.M(m(2)), "kN*m") - SI(beam.M(m(2 - 1e-9)), "kN*m") == pytest.approx(-5, abs=1e-6)
    many = beam.M(Quantity(np.array([0.0, 1.0, 2.0]), "m"))
    assert many.magnitude.shape == (3,) and SI(many[1], "kN*m") == pytest.approx(SI(beam.M(m(1)), "kN*m"))


def test_loads_add():
    one = Beam(m(5), **STIFF).pin(m(0)).roller(m(5)).force(kN(6), x=m(1.5))
    other = Beam(m(5), **STIFF).pin(m(0)).roller(m(5)).load(Quantity(3, "kN/m"), start=m(2), end=m(4))
    both = Beam(m(5), **STIFF).pin(m(0)).roller(m(5)).force(kN(6), x=m(1.5)).load(Quantity(3, "kN/m"), start=m(2), end=m(4))
    for x in (0.7, 2.2, 3.9):
        for name in ("V", "M", "deflection", "slope"):
            total = getattr(one, name)(m(x)) + getattr(other, name)(m(x))
            assert getattr(both, name)(m(x)).to_base_units().magnitude == pytest.approx(total.to_base_units().magnitude, rel=1e-9, abs=1e-9)


def test_a_load_that_grows_evenly():
    w, L = 6e3, 3.0
    beam = simply_supported(m(3), **STIFF).load(Quantity(0, "kN/m"), w_end=Quantity(6, "kN/m"))
    assert [SI(r, "N") for r in beam.reactions] == pytest.approx([w*L/6, w*L/3])
    assert SI(beam.M_max, "N*m") == pytest.approx(w*L**2/(9*math.sqrt(3))) and SI(beam.x_M_max, "m") == pytest.approx(L/math.sqrt(3))
    assert SI(beam.deflection_max, "m") == pytest.approx(0.00652*w*L**4/EI, rel=2e-3)
    steps = beam.steps()
    assert "area of its diagram" in steps.markdown()
    assert SI(steps.values["xbar_1"], "m") == pytest.approx(2.0) and SI(steps.values["R_B"], "N") == pytest.approx(w*L/3)
    couple = simply_supported(m(4), **STIFF).moment(Quantity(6, "kN*m"), x=m(4))
    expected = F.simply_supported_beam_deflection(load="end moment", M_0=Quantity(6, "kN*m"), x=m(2.5), L=m(4), E=E, I=I)
    assert SI(couple.deflection(m(2.5)), "m") == pytest.approx(-SI(expected, "m"))
    assert [SI(r, "N") for r in couple.reactions] == pytest.approx([1500, -1500])


def test_the_stresses_of_a_beam_with_a_section():
    section = sections.rectangle(Quantity(60, "mm"), Quantity(120, "mm"))
    beam = simply_supported(m(4), E=E, section=section).load(Quantity(5, "kN/m"))
    assert SI(beam.sigma_max, "MPa") == pytest.approx(5e3*16/8/(0.06*0.12**2/6)/1e6)
    assert SI(beam.tau_max, "MPa") == pytest.approx(1.5*10e3/(0.06*0.12)/1e6)
    assert SI(beam.deflection_max, "m") == pytest.approx(5*5e3*4**4/(384*EI))
    assert beam.sigma_max.units == Quantity(1, "MPa").units
    steps = beam.steps()
    assert "**Stress.**" in steps.markdown() and SI(steps.values["sigma_max"], "MPa") == pytest.approx(SI(beam.sigma_max, "MPa"))
    with pytest.raises(AttributeError, match="needs the beam's section"):
        simply_supported(m(4), **STIFF).load(Quantity(5, "kN/m")).sigma_max
    with pytest.raises(TypeError, match="not both"):
        Beam(m(4), E=E, I=I, section=section)


def test_what_a_beam_needs_and_refuses():
    with pytest.raises(TypeError, match="give the beam's length with its units"):
        Beam(4)
    with pytest.raises(TypeError, match="give the force with its units"):
        simply_supported(m(4)).force(10, x=m(1))
    with pytest.raises(ValueError, match="must be on the beam"):
        simply_supported(m(4)).force(kN(10), x=m(5))
    with pytest.raises(ValueError, match="a support at 4 m already"):
        simply_supported(m(4)).pin(m(4))
    with pytest.raises(ValueError, match="end to the right"):
        simply_supported(m(4)).load(Quantity(5, "kN/m"), start=m(3), end=m(1))
    with pytest.raises(ValueError, match="don't hold the beam still"):
        Beam(m(4)).pin(m(1)).force(kN(10), x=m(3)).reactions
    with pytest.raises(ValueError, match="don't hold the beam still"):
        Beam(m(4)).force(kN(10), x=m(3)).M_max
    bare = simply_supported(m(4)).force(kN(10), x=m(1))
    assert SI(bare.M_max, "kN*m") == pytest.approx(7.5)                       # no stiffness needed for this
    with pytest.raises(AttributeError, match="needs the beam's stiffness"):
        bare.deflection(m(2))
    with pytest.raises(ValueError, match="no support at 2 m"):
        bare.reaction(m(2))
    feet = simply_supported(Quantity(12, "ft"), E=Quantity(29000, "ksi"), I=Quantity(100, "in^4")).load(Quantity(2, "kip/ft"))
    assert feet.M_max.units == Quantity(1, "kip*ft").units and SI(feet.M_max, "kip*ft") == pytest.approx(36)
    assert feet.deflection_max.units == Quantity(1, "in").units
    assert SI(feet.deflection_max, "in") == pytest.approx(5*(2/12)*144**4/(384*29000*100))


def test_an_uncertain_load_is_followed_into_every_result():
    beam = simply_supported(m(4), E=Quantity(200, "GPa", uncertainty=10), I=I).force(Quantity(10, "kN", uncertainty=0.5), x=m(1))
    assert all(uncertainty.spread_of(value) is not None for value in (beam.M_max, beam.reactions[0], beam.V(m(0.5)), beam.deflection_max))
    moment, = uncertainty.spread_of(beam.M_max).shared.values()
    force, = uncertainty.spread_of(beam._forces[0][0]).shared.values()
    assert abs(float(moment))/SI(beam.M_max, "kN*m") == pytest.approx(abs(float(force))/10, rel=2e-2)        # in proportion
    assert len(uncertainty.spread_of(beam.deflection_max).shared) > len(uncertainty.spread_of(beam.M_max).shared)   # the modulus's too
    assert uncertainty.spread_of(simply_supported(m(4), **STIFF).force(kN(10), x=m(1)).M_max) is None


def test_the_diagrams_are_drawn():
    axes = mixed().plot()
    assert len(axes) == 4 and "Shear Force" in axes[1].get_ylabel() and "Bending Moment" in axes[2].get_ylabel()
    assert "Deflection" in axes[3].get_ylabel() and "(mm)" in axes[3].get_ylabel() and "Position" in axes[3].get_xlabel()
    plt.close(axes[0].figure)
    axes = simply_supported(m(4)).force(kN(10), x=m(1)).plot()
    assert len(axes) == 3
    plt.close(axes[0].figure)
    with pytest.raises(ValueError, match="take 3 axes"):
        figure, many = plt.subplots(2, 1)
        try:
            simply_supported(m(4)).force(kN(10), x=m(1)).plot(many)
        finally:
            plt.close(figure)


def test_a_beam_names_the_library_s_formulas_and_shows_its_steps():
    beam = cantilever(m(2), **STIFF).force(kN(1), x=m(2)).load(Quantity(2, "kN/m"))
    assert [formula.id for formula in beam.formulas] == ["moment_shear_relation", "shear_load_relation"]
    steps = beam.steps()
    text = steps.markdown()
    assert "moment the support holds the beam with" in text and "**Deflection.**" in text and "x^" in text
    assert SI(steps.values["R_A"], "kN") == pytest.approx(5) and SI(steps.values["M_A"], "kN*m") == pytest.approx(2 + 4)
    assert kj.beams.Beam is Beam and "<table>" in beam._repr_html_()


def test_the_shear_and_the_moment_at_an_end_are_those_just_inside_it():
    beam = simply_supported(m(4)).force(kN(10), x=m(1))
    assert SI(beam.V(m(0)), "kN") == 7.5 and SI(beam.V(m(4)), "kN") == -2.5
    assert np.asarray(beam.V(m([0, 1, 4])).to("kN").magnitude) == pytest.approx([7.5, -2.5, -2.5])
    assert beam.M(m(4)).magnitude == 0
    # built in at either end, it carries the same moment there
    left, right = Beam(m(2)).fixed(m(0)).force(kN(3), x=m(2)), Beam(m(2)).fixed(m(2)).force(kN(3), x=m(0))
    assert SI(left.M(m(0)), "kN*m") == SI(right.M(m(2)), "kN*m") == -6
    assert SI(left.V(m(0)), "kN") == 3 and SI(right.V(m(2)), "kN") == -3
    # a couple at the right end is carried there too
    assert SI(simply_supported(m(4)).moment(Quantity(8, "kN*m"), x=m(4)).M(m(4)), "kN*m") == 8


def test_results_don_t_carry_the_rounding_of_the_calculation():
    beam = simply_supported(m(4), **STIFF).force(kN(10), x=m(2))
    assert [value.magnitude for value in beam.reactions] == [5, 5]
    assert beam.slope(m(2)).magnitude == 0 and beam.deflection(m(4)).magnitude == 0
    bent = simply_supported(m(4)).moment(kN(5)*m(1), x=m(0)).moment(-kN(5)*m(1), x=m(4))      # no shear anywhere
    assert bent.V_max.magnitude == 0 and [value.magnitude for value in bent.reactions] == [0, 0]
