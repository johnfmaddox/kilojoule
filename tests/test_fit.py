"""Tests for unknowns fitted to more measurements than there are unknowns
(``#[fit]``): the search for the least sum of squares, with plain functions;
and the fits a cell makes, of a partial differential equation's unknowns, an
ordinary one's, and those of equations with no derivative, each checked
against scipy's fit of the same model."""

import logging
import math

import numpy as np
import pytest
from scipy.optimize import brentq, curve_fit
from scipy.stats import t as students

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._markers import parse_marker
from kilojoule._showcalc import parse_cell, search, unknowns
from kilojoule._showcalc.search import Range
from kilojoule._uncertainty._core import spread_of
from kilojoule.display import Calculations
from kilojoule.units import Quantity

pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


# ---------------------------------------------------------------- the search

TIMES = np.linspace(0, 10, 21)
#: what's added to a model's values to make measurements of them: the same in every run
NOISE = np.array([0.021, -0.013, 0.008, -0.027, 0.016, 0.003, -0.019, 0.024, -0.006, 0.011, -0.022,
                  0.017, -0.004, 0.009, -0.015, 0.026, -0.011, 0.002, 0.019, -0.023, 0.007])


def interval(variance, measurements, unknowns=1):
    """The half-width of the interval that holds 95 % for a fitted value
    with `variance`, by Student's t distribution: what its ± is"""
    return math.sqrt(variance)*students.ppf(0.975, measurements - unknowns)


def test_a_line_is_the_one_of_ordinary_least_squares():
    values = 2.5 - 0.25*TIMES + NOISE
    fit = search.fitted(lambda x: x[0] + x[1]*TIMES - values, [Range(), Range()])
    slope, intercept = np.polyfit(TIMES, values, 1)
    assert fit.x == pytest.approx([intercept, slope], rel=1e-6)
    _, covariance = np.polyfit(TIMES, values, 1, cov="unscaled")
    scatter = math.sqrt(float(fit.differences @ fit.differences)/(TIMES.size - 2))
    assert fit.scatter == pytest.approx(scatter)
    assert fit.covariance == pytest.approx(scatter**2*covariance[::-1, ::-1], rel=1e-4)


def test_two_values_many_orders_of_magnitude_apart():
    def model(time, size, rate):
        return size*np.exp(-rate*time)

    for size, rate in ((3.0, 0.2), (4e5, 0.031), (2e-4, 1.7)):
        values = model(TIMES, size, rate)*(1 + NOISE)
        fit = search.fitted(lambda x, values=values: model(TIMES, *x) - values, [Range(0), Range(0)])
        expected, covariance = curve_fit(model, TIMES, values, p0=(size, rate))
        assert fit.x == pytest.approx(expected, rel=1e-5)
        assert np.sqrt(np.diag(fit.covariance)) == pytest.approx(np.sqrt(np.diag(covariance)), rel=1e-3)


def test_a_value_within_its_bounds_and_near_a_guess():
    values = np.sin(1.3*TIMES) + NOISE
    low = search.fitted(lambda x: np.sin(x[0]*TIMES) - values, [Range(0, 2, guess=1.2)])
    assert low.x == pytest.approx([1.3], abs=0.01)
    held = search.fitted(lambda x: x[0]*TIMES - values, [Range(0.5, 1)])
    assert 0.5 <= held.x[0] <= 1


def test_as_many_equations_as_values_have_no_scatter():
    fit = search.fitted(lambda x: np.array([x[0] - 3.0, x[0]*x[1] - 12.0]), [Range(0), Range(0)])
    assert fit.x == pytest.approx([3, 4], rel=1e-6) and fit.covariance is None and math.isnan(fit.scatter)


def test_values_the_equations_cannot_tell_apart_have_no_covariance():
    values = 3.0*TIMES + NOISE
    fit = search.fitted(lambda x: (x[0] + x[1])*TIMES - values, [Range(0), Range(0)])
    assert fit.x.sum() == pytest.approx(3, abs=0.01) and fit.covariance is None


def test_no_value_can_be_tried():
    def fails(x):
        raise ValueError("can't be")

    assert search.fitted(fails, [Range(0)]) is None


def test_values_that_cannot_be_tried_are_passed_over():
    values = 2.0*np.log(1 + TIMES) + NOISE

    def differences(x):
        if x[0] > 50:
            raise ValueError("too large")
        return x[0]*np.log(1 + TIMES) - values

    assert search.fitted(differences, [Range(0)]).x == pytest.approx([2.0], abs=0.01)


def test_a_rough_trial_finds_where_to_start(monkeypatch):
    values = 5.0*np.exp(-0.4*TIMES) + NOISE
    counts = {"exact": 0, "rough": 0}

    def exact(x):
        counts["exact"] += 1
        return x[0]*np.exp(-0.4*TIMES) - values

    def rough(x):
        counts["rough"] += 1
        return 1.01*x[0]*np.exp(-0.4*TIMES) - values

    fit = search.fitted(exact, [Range(0)], rough=rough)
    assert fit.x == pytest.approx([5.0], abs=0.02)
    assert counts["rough"] > counts["exact"]
    again = dict(counts)
    near = search.fitted(exact, [Range(0)], rough=rough, start=fit.x)
    assert near.x == pytest.approx(fit.x, rel=1e-8) and counts["rough"] == again["rough"]


# ---------------------------------------------------------------- a partial differential equation's unknowns

WALL = """\
rho*c_p*kj.d(T(t, x))/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2
T(t=t_0, x=x) == T_i
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0
kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L) - T_inf)
"""
HOURS = np.array([0.5, 1, 1.5, 2, 3])
#: what a thermocouple reads too high or too low, in K
OFF = np.array([0.3, -0.8, 0.6, -0.4, 0.5])


def _namespace(**values):
    """A concrete wall, 10 cm thick, insulated on one side"""
    given = dict(k=Quantity(1.4, "W/m/K"), rho=Quantity(2300, "kg/m^3"), c_p=Quantity(880, "J/kg/K"),
                 L=Quantity(10, "cm"), h=Quantity(25, "W/m^2/K"), T_i=Quantity(200, "degC"), T_inf=Quantity(20, "degC"),
                 x_0=Quantity(0, "m"), t_0=Quantity(0, "s"), t_m=Quantity(HOURS, "hr"))
    return {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np} | given | values


def _solve(source, namespace, solve=True, **kwargs):
    return Calculations(namespace=namespace, input_string=source, solve=solve, **kwargs).cell_output


def wall(hours, h, k=1.4, place=0.0):
    """The wall's temperature from its series, in °C, `place` of its
    thickness from the insulated side"""
    Bi = h*0.1/k
    Fo = k/(2300*880)*np.asarray(hours, dtype=float)*3600/0.1**2
    total = np.zeros_like(Fo)
    for n in range(40):
        root = brentq(lambda z: z*math.sin(z) - Bi*math.cos(z), n*math.pi, n*math.pi + math.pi/2)
        total = total + 4*math.sin(root)/(2*root + math.sin(2*root))*np.exp(-root**2*Fo)*math.cos(root*place)
    return 20 + 180*total


#: how a cell is told to solve: as it finds best, which is exactly for a wall, or numerically
BOTH = pytest.mark.parametrize("method", [True, "numeric"], ids=["exact", "numeric"])


@BOTH
def test_a_coefficient_from_five_temperatures(method):
    params["uncertainty.typed"] = "exact"
    measured = wall(HOURS, 25) + OFF
    namespace = _namespace(h=Unknown("W/m^2/K"), T_m=Quantity(measured, "degC"))
    output = _solve(WALL + "T(t=t_m, x=x_0) == T_m  #[fit]\nT_c = T(t=Quantity(2.5, 'hr'), x=x_0)\n", namespace, method)
    expected, covariance = curve_fit(lambda hours, h: wall(hours, h), HOURS, measured, p0=(20,))
    found = namespace["h"].to("W/m^2/K")
    assert found.magnitude == pytest.approx(expected[0], rel=2e-3 if method == "numeric" else 1e-5)
    assert "$h$ fitted to the 5 measurements of line 6, by least squares" in output
    assert "a scatter that leaves an uncertainty of" in output and "\\approx T_{m}" in output
    assert ("separating the variables" in output) == (method is True)
    # the scatter is the unknown's uncertainty, and that of what's read from the solution
    assert spread_of(found).size() == pytest.approx(interval(covariance[0, 0], 5), rel=0.02)
    assert "(a 95 % interval)" in output
    slope = (wall(2.5, expected[0] + 0.01) - wall(2.5, expected[0] - 0.01))/0.02
    assert spread_of(namespace["T_c"]).size() == pytest.approx(abs(slope)*interval(covariance[0, 0], 5), rel=0.03)


def test_a_line_for_each_measurement_is_fitted_at_the_cells_end():
    params["uncertainty.typed"] = "exact"
    measured = wall(HOURS, 25) + OFF
    lines = "".join(f"T(t=Quantity({hours}, 'hr'), x=x_0) == Quantity({value:.2f}, 'degC')  #[fit]\n"
                    for hours, value in zip(HOURS, measured))
    namespace = _namespace(h=Unknown("W/m^2/K"))
    output = _solve(WALL + lines + "Bi = (h*L/k).to('')\n", namespace)
    expected, _ = curve_fit(lambda hours, h: wall(hours, h), HOURS, np.round(measured, 2), p0=(20,))
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(expected[0], rel=1e-5)
    assert "fitted to the 5 measurements of lines 6, 7, 8, 9 and 10" in output
    assert namespace["Bi"].magnitude == pytest.approx(expected[0]*0.1/1.4, rel=1e-5)


def test_two_unknowns_from_two_thermocouples():
    params["uncertainty.typed"] = "exact"
    center, surface = wall(HOURS, 25) + OFF, wall(HOURS, 25, place=1.0) - OFF[::-1]
    namespace = _namespace(h=Unknown("W/m^2/K"), k=Unknown("W/m/K"), T_c=Quantity(center, "degC"),
                           T_s=Quantity(surface, "degC"))
    output = _solve(WALL + "T(t=t_m, x=x_0) == T_c  #[fit]\nT(t=t_m, x=L) == T_s  #[fit]\n", namespace)

    def both(hours, h, k):
        return np.concatenate([wall(HOURS, h, k), wall(HOURS, h, k, place=1.0)])

    expected, covariance = curve_fit(both, HOURS, np.concatenate([center, surface]), p0=(20, 1.0))
    found = namespace["h"].to("W/m^2/K"), namespace["k"].to("W/m/K")
    assert [value.magnitude for value in found] == pytest.approx(expected, rel=1e-4)
    assert "fitted to the 10 measurements of lines 6 and 7" in output
    assert [spread_of(value).size() for value in found] == pytest.approx(
        [interval(variance, 10, 2) for variance in np.diag(covariance)], rel=0.02)
    assert "(95 % intervals)" in output
    # what the two share is followed, into what's calculated from both
    slopes = np.array([1/expected[1], -expected[0]/expected[1]**2])
    assert spread_of(found[0]/found[1]).size() == pytest.approx(interval(slopes @ covariance @ slopes, 10, 2), rel=0.03)


def test_an_input_is_followed_by_fitting_again():
    params["uncertainty.typed"] = "exact"
    measured = wall(HOURS, 25)  # with no scatter, the thickness is all the uncertainty

    def fitted(thickness):
        params.reset(user_file=False)
        unknowns.reset()
        params["uncertainty.typed"] = "exact"
        namespace = _namespace(h=Unknown("W/m^2/K"), T_m=Quantity(measured, "degC"), L=thickness)
        _solve(WALL + "T(t=t_m, x=x_0) == T_m  #[fit]\n", namespace)
        return namespace["h"].to("W/m^2/K")

    followed = fitted(Quantity(10, "cm").plus_minus(0.2))
    higher, lower = (fitted(Quantity(10 + sign*0.02, "cm")) for sign in (1, -1))
    assert spread_of(followed).size() == pytest.approx(abs(higher.magnitude - lower.magnitude)*5, rel=0.01)


def test_the_digits_of_a_measurement_are_not_a_cause():
    measured = wall(HOURS, 25) + OFF
    lines = "".join(f"T(t=Quantity({hours}, 'hr'), x=x_0) == Quantity({value:.1f}, 'degC')  #[fit]\n"
                    for hours, value in zip(HOURS, measured))
    namespace = _namespace(h=Unknown("W/m^2/K"), k=Quantity(1.4, "W/m/K").exact())
    _solve(WALL + lines, namespace)
    causes = spread_of(namespace["h"]).shared
    assert [cause.kind for cause in causes] == ["fit"]


@pytest.mark.parametrize("source, why", [
    (WALL.replace("== T_i", "== T_i  #[fit]") + "T(t=t_m, x=x_0) == T_m  #[fit]\n",
     "line 3 is a condition of the differential equation, which holds exactly"),
    (WALL + "T(t=t_m, x=x_0) == T_m\n", "To fit the unknowns to measurements, mark each measurement's line `#[fit]`"),
])
def test_why_a_field_is_not_fitted(source, why):
    namespace = _namespace(h=Unknown("W/m^2/K"), T_m=Quantity(wall(HOURS, 25) + OFF, "degC"))
    output = _solve(source, namespace)
    assert "**Not solved:**" in output and why in output and isinstance(namespace["h"], type(Unknown("W/m^2/K")))


def test_as_many_measurements_as_unknowns():
    params["uncertainty.typed"] = "exact"
    namespace = _namespace(h=Unknown("W/m^2/K"), T_1=Quantity(float(wall(2, 25)), "degC"))
    output = _solve(WALL + "T(t=Quantity(2, 'hr'), x=x_0) == T_1  #[fit]\n", namespace)
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(25, rel=1e-4)
    assert "$h$ from the measurement of line 6" in output and "scatter" not in output


def test_temperatures_and_a_flux_fitted_together_count_alike():
    params["uncertainty.typed"] = "exact"
    center = wall(HOURS, 25) + OFF
    flux = 25*(wall(HOURS, 25, place=1.0) - 20)*(1 + OFF/100)
    namespace = _namespace(h=Unknown("W/m^2/K"), T_m=Quantity(center, "degC"), q_m=Quantity(flux, "W/m^2"))
    output = _solve(WALL + "T(t=t_m, x=x_0) == T_m  #[fit]\nkj.at(-k*kj.d(T)/kj.d(x), t=t_m, x=L) == q_m  #[fit]\n",
                    namespace)

    def both(hours, h):
        return np.concatenate([wall(HOURS, h)/np.ptp(center), h*(wall(HOURS, h, place=1.0) - 20)/np.ptp(flux)])

    expected, _ = curve_fit(both, HOURS, np.concatenate([center/np.ptp(center), flux/np.ptp(flux)]), p0=(20,))
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(expected[0], rel=1e-3)
    assert "K (root mean square)" in output and "W/m² (root mean square)" in output


# ---------------------------------------------------------------- an ordinary differential equation's

SECONDS = np.array([0, 300, 600, 900, 1200, 1800, 2400, 3000.])
COOLING = """\
m*c*kj.d(T(t))/kj.d(t) == -h*A*(T - T_inf)
"""


def cooling(seconds, h, start=90.0):
    """A lumped body's temperature, in °C"""
    return 20 + (start - 20)*np.exp(-h*0.0100*np.asarray(seconds, dtype=float)/(0.50*900))


def _body(**values):
    given = dict(m=Quantity(0.50, "kg"), c=Quantity(900, "J/kg/K"), A=Quantity(0.0100, "m^2"),
                 T_inf=Quantity(20, "degC"), T_i=Quantity(90, "degC"), t_0=Quantity(0, "s"),
                 t_m=Quantity(SECONDS, "s"))
    return {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np} | given | values


#: what the body's thermocouple reads too high or too low, in K
SCATTER = np.array([0.6, -0.7, 0.2, -0.3, 0.1, 0.4, -0.5, 0.3])


@BOTH
def test_a_cooling_curve(method):
    params["uncertainty.typed"] = "exact"
    measured = cooling(SECONDS, 15) + SCATTER
    namespace = _body(h=Unknown("W/m^2/K"), T_m=Quantity(measured, "degC"))
    output = _solve(COOLING + "T(t=t_0) == T_i\nT(t=t_m) == T_m  #[fit]\nT_end = T(t=Quantity(1, 'hr'))\n",
                    namespace, method)
    expected, covariance = curve_fit(lambda seconds, h: cooling(seconds, h), SECONDS, measured, p0=(10,))
    found = namespace["h"].to("W/m^2/K")
    assert found.magnitude == pytest.approx(expected[0], rel=1e-5)
    assert spread_of(found).size() == pytest.approx(interval(covariance[0, 0], 8), rel=0.01)
    assert "$h$ fitted to the 8 measurements of line 4, by least squares" in output
    # the steps have the unknown as a name, and the measurements aren't among them
    assert ("separating the variables" in output) == (method is True)
    assert ("\\text{(putting the constant in)}" in output) == (method is True)
    slope = (cooling(3600, expected[0] + 0.01) - cooling(3600, expected[0] - 0.01))/0.02
    assert spread_of(namespace["T_end"]).size() == pytest.approx(abs(slope)*interval(covariance[0, 0], 8), rel=0.02)


@BOTH
def test_a_start_that_is_not_known_is_fitted_too(method):
    params["uncertainty.typed"] = "exact"
    measured = cooling(SECONDS[1:], 15) + SCATTER[1:]
    namespace = _body(h=Unknown("W/m^2/K"), T_start=Unknown("degC"), t_m=Quantity(SECONDS[1:], "s"),
                      T_m=Quantity(measured, "degC"))
    _solve(COOLING + "T(t=t_0) == T_start\nT(t=t_m) == T_m  #[fit]\n", namespace, method)
    expected, covariance = curve_fit(cooling, SECONDS[1:], measured, p0=(10, 80))
    assert namespace["h"].to("W/m^2/K").magnitude == pytest.approx(expected[0], rel=1e-4)
    assert namespace["T_start"].to("degC").magnitude == pytest.approx(expected[1], rel=1e-4)
    assert spread_of(namespace["h"]).size() == pytest.approx(interval(covariance[0, 0], 7, 2), rel=0.02)


def test_an_equation_with_no_closed_form():
    params["uncertainty.typed"] = "exact"
    source = """\
m*c*kj.d(T(t))/kj.d(t) == -eps*sigma*A*(T**4 - T_sur**4)
T(t=t_0) == T_hot
T(t=t_m) == T_m  #[fit]
"""
    seconds = np.array([0, 60, 120, 240, 480, 900.])
    namespace = _body(m=Quantity(0.20, "kg"), c=Quantity(450, "J/kg/K"), sigma=Quantity(5.67e-8, "W/m^2/K^4"),
                      T_sur=Quantity(300, "K"), T_hot=Quantity(900, "K"), t_m=Quantity(seconds, "s"),
                      eps=Quantity(0.6, ""))
    _solve(source.replace("T(t=t_m) == T_m  #[fit]\n", "T_x = T(t=t_m)\n"), namespace)
    exact = namespace["T_x"].to("K").magnitude
    params.reset(user_file=False)
    unknowns.reset()
    params["uncertainty.typed"] = "exact"
    measured = exact + np.array([0.0, 2.0, -3.0, 1.5, -2.5, 3.0])
    namespace = namespace | {"eps": Unknown(""), "T_m": Quantity(measured, "K")}
    for name in ("T", "t", "T_x"):
        namespace.pop(name, None)
    output = _solve(source, namespace)
    assert namespace["eps"].magnitude == pytest.approx(0.6, abs=0.01)
    assert "numerically ($\\mathrm{eps}$ fitted to the 6 measurements of line 4" in output
    assert 0.001 < spread_of(namespace["eps"]).size() < 0.02


def test_a_function_with_nothing_to_fit():
    namespace = _body(h=Quantity(15, "W/m^2/K"), T_m=Quantity(cooling(SECONDS, 15) + SCATTER, "degC"))
    output = _solve(COOLING + "T(t=t_0) == T_i\nT(t=t_m) == T_m  #[fit]\n", namespace)
    # its condition gives it: the measurements are compared with it, as nearly equal
    assert "**Solved** lines 2 and 3 for $T$" in output and "\\approx" in output and "apart by" in output


# ---------------------------------------------------------------- equations with no derivative

REYNOLDS = np.array([2e3, 5e3, 1e4, 2e4, 5e4, 1e5])
NUSSELT = np.array([20.21, 30.98, 52.15, 77.69, 137.35, 212.32])


def test_a_correlation_of_two_constants():
    params["uncertainty.typed"] = "exact"
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np, "Re_m": Quantity(REYNOLDS, ""),
                 "Nu_m": Quantity(NUSSELT, ""), "C": Unknown(""), "n": Unknown("")}
    output = _solve("Nu_m == C*Re_m**n  #[fit]\nNu_3 = C*Quantity(3e4, '')**n\n", namespace)
    expected, covariance = curve_fit(lambda Re, C, n: C*Re**n, REYNOLDS, NUSSELT, p0=(0.2, 0.6))
    assert [float(namespace[name].magnitude) for name in ("C", "n")] == pytest.approx(expected, rel=1e-4)
    assert [spread_of(namespace[name]).size() for name in ("C", "n")] == pytest.approx(
        [interval(variance, 6, 2) for variance in np.diag(covariance)], rel=0.01)
    assert "$C$ and $n$ fitted to the 6 measurements of line 2, by least squares" in output
    # the two are found together: what's calculated from both is surer than either's own uncertainty says
    slopes = np.array([3e4**expected[1], expected[0]*3e4**expected[1]*math.log(3e4)])
    assert spread_of(namespace["Nu_3"]).size() == pytest.approx(interval(slopes @ covariance @ slopes, 6, 2), rel=0.01)


def test_a_line_through_points_with_units():
    params["uncertainty.typed"] = "exact"
    speeds = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    coefficients = np.array([12.1, 17.8, 24.3, 29.6, 36.2])
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np, "V_m": Quantity(speeds, "m/s"),
                 "h_m": Quantity(coefficients, "W/m^2/K"), "a": Unknown("W/m^2/K"), "b": Unknown("W*s/m^3/K")}
    _solve("h_m == a + b*V_m  #[fit]\n", namespace)
    slope, intercept = np.polyfit(speeds, coefficients, 1)
    assert namespace["a"].to("W/m^2/K").magnitude == pytest.approx(intercept, rel=1e-5)
    assert namespace["b"].to("W*s/m^3/K").magnitude == pytest.approx(slope, rel=1e-5)


def test_an_input_of_fitted_equations_is_followed():
    speeds = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    powers = np.array([24.9, 36.1, 47.6, 60.2, 71.0])

    def fitted(area):
        params.reset(user_file=False)
        unknowns.reset()
        params["uncertainty.typed"] = "exact"
        namespace = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np, "V_m": Quantity(speeds, "m/s"),
                     "Q_m": Quantity(powers, "W"), "A": area, "dT": Quantity(20, "delta_degC"),
                     "a": Unknown("W/m^2/K"), "b": Unknown("W*s/m^3/K")}
        _solve("Q_m == (a + b*V_m)*A*dT  #[fit]\n", namespace)
        return namespace["a"].to("W/m^2/K")

    followed = fitted(Quantity(0.1, "m^2").plus_minus(0.002))
    higher, lower = (fitted(Quantity(0.1 + sign*0.0002, "m^2")) for sign in (1, -1))
    ours = {cause.kind: abs(change) for cause, change in spread_of(followed).shared.items()}
    assert ours["given"] == pytest.approx(abs(higher.magnitude - lower.magnitude)*5, rel=0.01)
    assert set(ours) == {"given", "fit"}


def test_an_exact_equation_with_fitted_ones_is_not_solved():
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np, "x_m": Quantity(np.arange(4.0), ""),
                 "y_m": Quantity(np.array([1.0, 3.1, 4.9, 7.2]), ""), "a": Unknown(""), "b": Unknown("")}
    output = _solve("y_m == a + b*x_m  #[fit]\na + b == 3\n", namespace)
    assert "holds exactly and line 2 as nearly as can be, which the solver doesn't do together yet" in output


# ---------------------------------------------------------------- a whole cell


@pytest.mark.parametrize("setting, flag, fits", [
    (False, None, False), (False, True, True), (True, None, True), (True, False, False)])
def test_a_cell_fits_its_lists_of_measurements(setting, flag, fits):
    params["uncertainty.typed"] = "exact"
    params["solver.fit"] = setting
    names = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np, "Re_m": Quantity(REYNOLDS, ""),
             "Nu_m": Quantity(NUSSELT, ""), "C": Unknown(""), "n": Unknown("")}
    output = _solve("Nu_m == C*Re_m**n\n", names, fit=flag)
    assert ("$C$ and $n$ fitted to the 6 measurements of line 2, by least squares" in output) is fits
    assert ("\\approx" in output) is fits
    if fits:
        expected, _ = curve_fit(lambda Re, C, n: C*Re**n, REYNOLDS, NUSSELT, p0=(0.2, 0.6))
        assert [float(names[name].magnitude) for name in ("C", "n")] == pytest.approx(expected, rel=1e-4)


def test_a_cell_that_fits_takes_its_other_equations_as_exact():
    namespace = _body(h=Unknown("W/m^2/K"), T_m=Quantity(cooling(SECONDS, 15) + SCATTER, "degC"))
    output = _solve(COOLING + "T(t=t_0) == T_i\nT(t=t_m) == T_m\n", namespace, fit=True)
    assert "$h$ fitted to the 8 measurements of line 4" in output
    # a single reading is exact too: it gives h by itself, and nothing is left to fit
    unknowns.reset()
    one = _body(h=Unknown("W/m^2/K"), T_1=Quantity(77.4, "degC"), t_1=Quantity(10, "min"))
    output = _solve(COOLING + "T(t=t_0) == T_i\nT(t=t_1) == T_1\n", one, fit=True)
    assert "**Solved**" in output and "fitted" not in output and "\\approx" not in output


@pytest.mark.parametrize("source", [
    "x = Unknown('', size=2)\nK @ x == b\n",
    "p, q = Unknown(''), Unknown('')\nv = np.array([p, q])\nK @ v == b\n"], ids=["one unknown", "a list of them"])
def test_a_system_of_equations_is_not_measurements(source):
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np,
                 "K": np.array([[2.0, 1.0], [1.0, 3.0]]), "b": np.array([3.0, 5.0])}
    output = _solve(source, namespace, fit=True)
    assert "**Solved**" in output and "fitted" not in output and "\\approx" not in output


@pytest.mark.parametrize("marker, flag", [("  #[fit]", None), ("", True)])
def test_a_model_on_a_line_of_its_own_is_not_fitted_as_one_number(marker, flag):
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np, "Re_m": Quantity(REYNOLDS, ""),
                 "Nu_m": Quantity(NUSSELT, ""), "C": Unknown(""), "n": Unknown("")}
    output = _solve(f"Nu = C*Re_m**n\nNu_m == Nu{marker}\n", namespace, fit=flag)
    assert "**Solved**" not in output
    assert "line 2 makes $Nu$ a list with unknowns of its own" in output
    assert "write the right side of line 2 in place of $Nu$" in output


def test_the_flag_in_a_cell_that_is_not_solved(caplog):
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np}
    with caplog.at_level(logging.WARNING, logger="kilojoule"):
        _solve("a = Quantity(2, 'm')\n", namespace, solve=False, fit=True)
    assert "%%kilojoule --fit: nothing is fitted in a cell that isn't solved. Add --solve" in caplog.text


# ---------------------------------------------------------------- the marker


def test_the_marker():
    assert parse_marker("[fit]").fit and parse_marker("[3 fit box]").fit and not parse_marker("[box]").fit
    cell = parse_cell("y_m == a + b*x_m  #[fit]\n")
    assert next(iter(cell.display_options.values())).fit and not cell.marker_problems
    on_a_line_shown = parse_cell("#= a = b  #[fit]\n")
    assert any("`fit` marks a statement" in problem for _, problem in on_a_line_shown.marker_problems)


def test_a_marked_line_with_no_unknown_is_shown_as_nearly_equal(caplog):
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "kj": kj, "np": np}
    with caplog.at_level(logging.WARNING, logger="kilojoule"):
        output = _solve("a = Quantity(2, 'm')\nb = Quantity(2.1, 'm')\na == b  #[fit]\n", namespace)
    assert "`fit` applies to no equation the solver uses" in caplog.text
    assert "\\approx" in output and "apart by" in output and "\\neq" not in output
