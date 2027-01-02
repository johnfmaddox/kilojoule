"""
kj.stress: the stress and the strain at a point.

Each result is checked against what must hold whatever the numbers are
(turning the element changes none of the principal stresses; the
principal directions carry no shear; the strains of a rosette give its
readings back), a state worked by hand, and the formula library's own
entries.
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
from kilojoule.stress import State, Strain  # noqa: E402


def MPa(value):
    return Quantity(value, "MPa")


def SI(value, units=""):
    return float(value.to(units).magnitude) if hasattr(value, "to") else float(value)


def plane(sigma_x=80, sigma_y=-40, tau_xy=25):
    return State(sigma_x=MPa(sigma_x), sigma_y=MPa(sigma_y), tau_xy=MPa(tau_xy))


GIVEN = dict(sigma_x=MPa(80), sigma_y=MPa(-40), tau_xy=MPa(25))


def test_a_state_of_plane_stress_worked_by_hand():
    state = plane()
    assert [SI(value, "MPa") for value in (state.sigma_1, state.sigma_2, state.sigma_3)] == pytest.approx([85, 0, -45])
    assert [SI(value, "MPa") for value in state.principal] == pytest.approx([85, -45])
    assert SI(state.sigma_avg, "MPa") == pytest.approx(20) and SI(state.tau_max, "MPa") == pytest.approx(65)
    assert SI(state.theta_p, "deg") == pytest.approx(math.degrees(math.atan2(25, 60))/2)
    assert SI(state.theta_s, "deg") == pytest.approx(SI(state.theta_p, "deg") - 45)
    assert SI(state.tau_abs, "MPa") == pytest.approx(65) and SI(state.tresca, "MPa") == pytest.approx(130)
    assert SI(state.von_mises, "MPa") == pytest.approx(math.sqrt(13075))
    assert SI(state.mean, "MPa") == pytest.approx(40/3)
    assert state.sigma_1.units == MPa(1).units and state.in_plane
    # the library's entries say the same
    assert SI(F.principal_stresses(**GIVEN, which="maximum"), "MPa") == pytest.approx(SI(state.sigma_1, "MPa"))
    assert SI(F.principal_stresses(**GIVEN, which="minimum"), "MPa") == pytest.approx(SI(state.sigma_3, "MPa"))
    assert SI(F.principal_angle(**GIVEN), "deg") == pytest.approx(SI(state.theta_p, "deg"))
    assert SI(F.maximum_in_plane_shear_stress(**GIVEN), "MPa") == pytest.approx(SI(state.tau_max, "MPa"))
    assert SI(F.von_mises_stress(**GIVEN, state="plane stress"), "MPa") == pytest.approx(SI(state.von_mises, "MPa"))
    assert SI(F.octahedral_shear_stress(sigma_1=state.sigma_1, sigma_2=state.sigma_2, sigma_3=state.sigma_3), "MPa") == (
        pytest.approx(SI(state.octahedral, "MPa")))
    assert "State(sigma_x=80 MPa" in repr(state) and repr(state) in state.table() and "<table>" in state._repr_html_()


@pytest.mark.parametrize("angle", [-70, 17, 30, 90, 145])
def test_turning_the_element_changes_no_principal_stress(angle):
    state = plane(30, 110, -45)
    turned = state.turned(Quantity(angle, "deg"))
    assert SI(turned.sigma_x + turned.sigma_y, "MPa") == pytest.approx(140)
    for name in ("sigma_1", "sigma_2", "sigma_3", "tau_max", "von_mises", "tresca"):
        assert SI(getattr(turned, name), "MPa") == pytest.approx(SI(getattr(state, name), "MPa"))
    # the library's transformation equations
    given = dict(sigma_x=MPa(30), sigma_y=MPa(110), tau_xy=MPa(-45), theta=Quantity(angle, "deg"))
    assert SI(turned.sigma_x, "MPa") == pytest.approx(SI(F.plane_stress_normal(**given), "MPa"))
    assert SI(turned.tau_xy, "MPa") == pytest.approx(SI(F.plane_stress_shear(**given), "MPa"))
    # the direction of the larger principal stress turns back by the same angle
    difference = (SI(state.theta_p, "deg") - angle - SI(turned.theta_p, "deg")) % 180
    assert min(difference, 180 - difference) == pytest.approx(0, abs=1e-9)


def test_the_principal_directions_carry_no_shear():
    for state in (plane(), plane(30, 110, -45), plane(-20, -20, 35), plane(50, 50, 0), plane(0, 0, 40)):
        along = state.turned(state.theta_p)
        assert SI(along.tau_xy, "MPa") == pytest.approx(0, abs=1e-9)
        assert SI(along.sigma_x, "MPa") == pytest.approx(SI(state.principal[0], "MPa"))
        assert SI(along.sigma_y, "MPa") == pytest.approx(SI(state.principal[1], "MPa"))
        # and the planes of the largest shear stress carry the average normal stress
        shear = state.turned(state.theta_s)
        assert abs(SI(shear.tau_xy, "MPa")) == pytest.approx(SI(state.tau_max, "MPa"))
        assert SI(shear.sigma_x, "MPa") == pytest.approx(SI(state.sigma_avg, "MPa"))


def test_the_largest_shear_stress_can_be_out_of_the_plane():
    state = plane(120, 40, 0)
    assert SI(state.tau_max, "MPa") == pytest.approx(40)                  # in the plane
    assert SI(state.tau_abs, "MPa") == pytest.approx(60)                  # between 120 and the zero stress along z
    assert [SI(value, "MPa") for value in (state.sigma_1, state.sigma_2, state.sigma_3)] == pytest.approx([120, 40, 0])
    squeezed = State(sigma_x=MPa(120), sigma_y=MPa(40), sigma_z=MPa(-30))
    assert squeezed.in_plane and SI(squeezed.tau_abs, "MPa") == pytest.approx(75) and SI(squeezed.tau_max, "MPa") == pytest.approx(40)
    assert np.allclose(squeezed.directions, np.eye(3))


def test_a_state_in_three_dimensions_against_its_matrix():
    parts = dict(sigma_x=60, sigma_y=-25, sigma_z=40, tau_xy=30, tau_yz=-15, tau_zx=20)
    state = State(**{name: MPa(value) for name, value in parts.items()})
    matrix = np.array([[60, 30, 20], [30, -25, -15], [20, -15, 40]], float)
    expected = sorted(np.linalg.eigvalsh(matrix), reverse=True)
    found = [SI(value, "MPa") for value in (state.sigma_1, state.sigma_2, state.sigma_3)]
    assert found == pytest.approx(expected) and not state.in_plane
    for value, direction in zip(found, state.directions):
        assert np.allclose(matrix @ direction, value*direction) and np.linalg.norm(direction) == pytest.approx(1)
    general = F.von_mises_stress(**{name: MPa(value) for name, value in parts.items()}, state="general")
    assert SI(state.von_mises, "MPa") == pytest.approx(SI(general, "MPa"))
    assert SI(state.mean, "MPa") == pytest.approx(25) and SI(state.tau_abs, "MPa") == pytest.approx((expected[0] - expected[2])/2)
    with pytest.raises(AttributeError, match="not a principal plane"):
        state.theta_p
    with pytest.raises(AttributeError, match="not a principal plane"):
        state.turned(Quantity(10, "deg"))
    # a stress equal in all directions adds nothing to the von Mises stress
    more = State(**{name: MPa(value + (50 if name.startswith("sigma") else 0)) for name, value in parts.items()})
    assert SI(more.von_mises, "MPa") == pytest.approx(SI(state.von_mises, "MPa"))


def test_the_factor_of_safety_by_each_criterion():
    state = plane()
    S_y = MPa(250)
    assert SI(state.safety_factor(S_y)) == pytest.approx(250/math.sqrt(13075))
    assert SI(state.safety_factor(S_y, criterion="maximum shear stress")) == pytest.approx(250/130)
    assert SI(state.safety_factor(S_y)) >= SI(state.safety_factor(S_y, criterion="maximum shear stress"))
    brittle = dict(S_ut=MPa(300), S_uc=MPa(900))
    for values in ((100, -200, 0), (100, 20, 0), (-50, -300, 0), (80, -40, 25)):
        one = plane(*values)
        expected = F.brittle_coulomb_mohr(sigma_1=one.sigma_1, sigma_3=one.sigma_3, **brittle)
        assert SI(one.safety_factor(**brittle)) == pytest.approx(SI(expected))
    assert SI(plane(100, -200, 0).safety_factor(S_ut=MPa(300), S_uc=MPa(900), criterion="maximum normal stress")) == pytest.approx(3.0)
    assert SI(plane(100, -200, 0).safety_factor(S_ut=MPa(300))) == pytest.approx(1.5)          # the same strength both ways
    with pytest.raises(TypeError, match="yield strength"):
        state.safety_factor(criterion="distortion energy")
    with pytest.raises(TypeError, match="compression"):
        state.safety_factor(S_ut=MPa(300), criterion="Coulomb-Mohr")
    with pytest.raises(ValueError, match="criterion is one of"):
        state.safety_factor(S_y, criterion="von Mises")


def test_values_come_with_their_units():
    with pytest.raises(TypeError, match="with its units, such as Quantity"):
        State(sigma_x=80)
    with pytest.raises(ValueError, match="normal stress along y"):
        State(sigma_x=MPa(80), sigma_y=Quantity(3, "m"))
    with pytest.raises(TypeError, match="give the stresses"):
        State()
    with pytest.raises(TypeError, match="the angle with its units"):
        plane().turned(30)
    psi = State(sigma_x=Quantity(10, "ksi"), tau_xy=Quantity(4000, "psi"))
    assert psi.sigma_1.units == Quantity(1, "ksi").units and SI(psi.sigma_1, "ksi") == pytest.approx(5 + math.sqrt(41))


def test_strains_and_their_principal_directions():
    strain = Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
    radius = math.hypot(400, 100)
    assert SI(strain.epsilon_1)*1e6 == pytest.approx(100 + radius) and SI(strain.epsilon_2)*1e6 == pytest.approx(100 - radius)
    assert SI(strain.gamma_max)*1e6 == pytest.approx(2*radius) and SI(strain.theta_p, "deg") == pytest.approx(math.degrees(math.atan2(100, 400))/2)
    given = dict(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
    assert SI(F.principal_strains(**given, which="maximum")) == pytest.approx(SI(strain.epsilon_1))
    assert SI(F.maximum_in_plane_shear_strain(**given)) == pytest.approx(SI(strain.gamma_max))
    along = strain.turned(strain.theta_p)
    assert SI(along.gamma_xy) == pytest.approx(0, abs=1e-15) and SI(along.epsilon_x) == pytest.approx(SI(strain.epsilon_1))
    turned = strain.turned(Quantity(30, "deg"))
    assert SI(turned.epsilon_x) == pytest.approx(SI(F.plane_strain_normal(**given, theta=Quantity(30, "deg"))))
    assert SI(turned.gamma_xy) == pytest.approx(SI(F.plane_strain_shear(**given, theta=Quantity(30, "deg"))))
    assert "Strain(epsilon_x=0.0005" in repr(strain) and "epsilon_1" in strain.table()


@pytest.mark.parametrize("rosette, angles", [("rectangular", (0, 45, 90)), ("delta", (0, 60, 120))])
def test_a_rosette_s_strains_give_its_readings_back(rosette, angles):
    readings = (60e-6, 135e-6, 264e-6)
    strain = Strain.from_rosette(*readings, rosette=rosette)
    for angle, reading in zip(angles, readings):
        assert SI(strain.turned(Quantity(angle, "deg")).epsilon_x) == pytest.approx(reading)
    gauges = dict(epsilon_a=readings[0], epsilon_b=readings[1], epsilon_c=readings[2], rosette=rosette)
    for name in ("epsilon_x", "epsilon_y", "gamma_xy"):
        assert SI(getattr(strain, name)) == pytest.approx(SI(F.strain_rosette(**gauges, component=name)))
    assert strain.formulas[0].id == "strain_rosette"
    steps = strain.steps()
    assert f"{rosette} rosette" in steps.markdown() and SI(steps.values["epsilon_1"]) == pytest.approx(SI(strain.epsilon_1))
    with pytest.raises(ValueError, match="'rectangular'"):
        Strain.from_rosette(*readings, rosette="star")


def test_stress_to_strain_and_back():
    state = plane()
    E, nu = Quantity(200, "GPa"), 0.3
    strain = state.strain(E, nu)
    assert SI(strain.epsilon_x) == pytest.approx((80 + 0.3*40)/200e3) and SI(strain.epsilon_y) == pytest.approx((-40 - 0.3*80)/200e3)
    assert SI(strain.gamma_xy) == pytest.approx(25*2.6/200e3) and SI(strain.epsilon_z) == pytest.approx(-0.3*40/200e3)
    back = strain.stress(E, nu)
    for name in ("sigma_x", "sigma_y", "tau_xy"):
        assert SI(getattr(back, name), "MPa") == pytest.approx(SI(getattr(state, name), "MPa"))
    assert back.sigma_x.units == MPa(1).units
    # in an isotropic material the principal directions of stress and of strain are the same
    assert SI(strain.theta_p, "deg") == pytest.approx(SI(state.theta_p, "deg"))
    assert SI(F.plane_stress_from_strains(E=E, nu=nu, epsilon_x=strain.epsilon_x, epsilon_y=strain.epsilon_y), "MPa") == pytest.approx(80)


def test_the_steps_find_the_same_by_hand():
    for state in (plane(), plane(30, 110, -45), plane(50, 50, 20), State(sigma_x=MPa(120), sigma_y=MPa(40), sigma_z=MPa(-30))):
        steps = state.steps()
        text = steps.markdown()
        assert "Mohr's circle" in text and "von Mises" in text
        assert SI(steps.values["sigma_vm"], "MPa") == pytest.approx(SI(state.von_mises, "MPa"))
        assert SI(steps.values["tau_abs"], "MPa") == pytest.approx(SI(state.tau_abs, "MPa"))
        assert SI(steps.values["sigma_p1"], "MPa") == pytest.approx(SI(state.principal[0], "MPa"))
    assert "smaller principal stress's" in plane(30, 110, -45).steps().markdown()
    assert "45 degrees" in plane(50, 50, 20).steps().markdown()
    solid = State(sigma_x=MPa(60), sigma_y=MPa(-25), sigma_z=MPa(40), tau_xy=MPa(30), tau_yz=MPa(-15), tau_zx=MPa(20))
    steps = solid.steps()
    assert "eigenvalues" in steps.markdown() and SI(steps.values["I_1"], "MPa") == pytest.approx(75)
    assert SI(steps.values["sigma_vm"], "MPa") == pytest.approx(SI(solid.von_mises, "MPa"))
    strain = Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
    steps = strain.steps()
    assert "principal strains" in steps.markdown() and SI(steps.values["gamma_max"]) == pytest.approx(SI(strain.gamma_max))


def test_an_uncertain_stress_is_followed_into_every_result():
    state = State(sigma_x=Quantity(80, "MPa", uncertainty=4), sigma_y=MPa(-40), tau_xy=MPa(25))
    for value in (state.sigma_1, state.sigma_3, state.theta_p, state.tau_max, state.von_mises):
        assert uncertainty.spread_of(value) is not None
    change, = uncertainty.spread_of(state.sigma_1).shared.values()
    given, = uncertainty.spread_of(state.sigma_x).shared.values()
    slope = 0.5 + 0.5*60/65                              # how fast sigma_1 grows with sigma_x
    assert abs(float(change)) == pytest.approx(slope*abs(float(given)), rel=2e-2)
    assert uncertainty.spread_of(plane().sigma_1) is None
    assert uncertainty.spread_of(state.turned(Quantity(30, "deg")).sigma_x) is not None
    assert uncertainty.spread_of(state.safety_factor(MPa(250))) is not None
    assert uncertainty.spread_of(state.strain(Quantity(200, "GPa"), 0.3).epsilon_1) is not None


def test_mohr_s_circle_is_drawn():
    elements, circle = plane().plot()
    assert circle.yaxis_inverted() and "Normal Stress" in circle.get_xlabel() and "MPa" in circle.get_ylabel()
    assert any("X" == text.get_text() for text in circle.texts) and not elements.axison
    plt.close(circle.figure)
    solid = State(sigma_x=MPa(60), sigma_y=MPa(-25), sigma_z=MPa(40), tau_xy=MPa(30), tau_yz=MPa(-15), tau_zx=MPa(20))
    circle = solid.plot()
    assert len(circle.lines) >= 4 and any("abs" in text.get_text() for text in circle.texts)
    plt.close(circle.figure)
    figure, ax = plt.subplots()
    assert plane().plot(ax) is ax
    plt.close(figure)
    ax = Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6).plot()
    assert "Strain" in ax.get_xlabel()
    plt.close(ax.figure)


def test_a_state_names_the_library_s_formulas_it_rests_on():
    for tool in (plane(), Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)):
        assert tool.formulas and all(formula.set == "solids" for formula in tool.formulas)
    assert kj.stress.State is State


def test_a_stress_or_strain_that_should_be_zero_is_zero():
    state = plane()
    assert state.turned(state.theta_p).tau_xy.magnitude == 0
    strain = Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
    assert float(strain.turned(strain.theta_p).gamma_xy) == 0
    even = State(sigma_x=MPa(50), sigma_y=MPa(50), sigma_z=MPa(50))      # the same push from every side
    assert even.von_mises.magnitude == 0
    for criterion in ("distortion energy", "maximum shear stress"):
        assert math.isinf(SI(even.safety_factor(S_y=MPa(250), criterion=criterion)))


@pytest.mark.parametrize("x, y, shear", [(500, -300, 200), (500, -300, -200), (-300, 500, 200), (20, 90, 10), (80, -40, 0)])
def test_no_two_labels_of_a_circle_overlap(x, y, shear):
    for drawn in (Strain(x*1e-6, y*1e-6, shear*1e-6), plane(x, y, shear/2)):
        figure, axes = plt.subplots(figsize=(5, 4.6))
        drawn.plot(axes)
        figure.canvas.draw()
        boxes = [text.get_window_extent() for text in axes.texts if text.get_text()]
        # X, Y and the two ends of the circle
        assert not any(a.overlaps(b) for k, a in enumerate(boxes[:4]) for b in boxes[k + 1:4])
        plt.close(figure)
