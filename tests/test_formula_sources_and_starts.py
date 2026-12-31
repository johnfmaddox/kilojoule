"""
Heat sources on a large body, more starts for a semi-infinite solid and
for the solid around a spherical cavity, screen and felt matrices, and
film boiling on a small cylinder: each against a limit, a conservation
law, a direct integration, or the source's own numbers.
"""

import math

import pytest
from scipy import integrate

from kilojoule import Quantity, formulas as F

HT, FL = F.heat_transfer, F.fluids


def value(formula, unit="", **given):
    """The formula's output as a number; a plain number given for a symbol
    with units is taken to be in them"""
    for name, number in given.items():
        symbol = formula.symbols.get(name)
        if symbol is not None and symbol.units and not hasattr(number, "to") and not isinstance(number, str):
            given[name] = Quantity(number, symbol.units)
    out = formula.evaluate(formula.output, **given)
    return float(out.to(unit).magnitude) if hasattr(out, "to") else float(out)


# ------------------------------------------------- sources on a large body

def test_a_circle_is_the_limit_of_the_other_sources():
    k, a = 150.0, 0.004
    for source in ("isothermal", "isoflux, average", "isoflux, center"):
        disk = value(HT.half_space_disk_resistance, "K/W", k=k, a=a, source=source)
        assert value(HT.half_space_ellipse_resistance, "K/W", k=k, a=a, b=a, source=source) == pytest.approx(disk)
    center = value(HT.half_space_disk_resistance, "K/W", k=k, a=a, source="isoflux, center")
    assert value(HT.half_space_polygon_resistance, "K/W", k=k, r_i=a, N=2000) == pytest.approx(center, rel=1e-5)
    # the average of a uniform source is 8/(3 pi) of its center, and an isothermal one is lower still
    average = value(HT.half_space_disk_resistance, "K/W", k=k, a=a, source="isoflux, average")
    isothermal = value(HT.half_space_disk_resistance, "K/W", k=k, a=a, source="isothermal")
    assert average/center == pytest.approx(8/(3*math.pi)) and isothermal < average < center


def test_a_uniform_source_against_the_integral_of_its_potential():
    """The temperature at a point of the surface is q''/(2 pi k) times the
    integral of 1/r over the source: at the center, the integral over
    direction of the distance to the edge"""
    k, a, b = 150.0, 0.006, 0.0025

    def center(edge, points=None):
        return integrate.quad(edge, 0, 2*math.pi, limit=400, points=points)[0]/(2*math.pi*k)

    def rectangle(theta):
        c, s = abs(math.cos(theta)), abs(math.sin(theta))
        return min(a/c if c > 1e-15 else math.inf, b/s if s > 1e-15 else math.inf)
    exact = center(rectangle)/(4*a*b)
    assert value(HT.half_space_rectangle_resistance, "K/W", k=k, a=a, b=b, temperature="center") == pytest.approx(exact, rel=1e-5)
    ellipse = lambda theta: a*b/math.hypot(b*math.cos(theta), a*math.sin(theta))       # noqa: E731
    exact = center(ellipse)/(math.pi*a*b)
    assert value(HT.half_space_ellipse_resistance, "K/W", k=k, a=a, b=b, source="isoflux, center") == pytest.approx(exact, rel=1e-8)
    N, r_i = 5, 0.004
    half = math.pi/N
    polygon = lambda theta: r_i/math.cos((theta % (2*half)) - half)       # noqa: E731
    exact = center(polygon, points=[2*half*j for j in range(1, N)])/(N*r_i**2*math.tan(half))
    assert value(HT.half_space_polygon_resistance, "K/W", k=k, r_i=r_i, N=N) == pytest.approx(exact, rel=1e-8)
    # a square is a rectangle and a polygon of four sides; the sides of a rectangle can be given either way round
    square = value(HT.half_space_rectangle_resistance, "K/W", k=k, a=r_i, b=r_i, temperature="center")
    assert value(HT.half_space_polygon_resistance, "K/W", k=k, r_i=r_i, N=4) == pytest.approx(square)
    for temperature in ("average", "center"):
        assert value(HT.half_space_rectangle_resistance, "K/W", k=k, a=a, b=b, temperature=temperature) == pytest.approx(
            value(HT.half_space_rectangle_resistance, "K/W", k=k, a=b, b=a, temperature=temperature))
    # the average over a square, from the potential of a rectangle at any point of it
    def potential(x, y, s=r_i):
        g = lambda u, v: (u*math.asinh(v/abs(u)) if u else 0.0) + (v*math.asinh(u/abs(v)) if v else 0.0)   # noqa: E731
        return (g(s - x, s - y) + g(s + x, s - y) + g(s - x, s + y) + g(s + x, s + y))/(2*math.pi*k)
    mean = integrate.dblquad(lambda y, x: potential(x, y), 0, r_i, 0, r_i)[0]/r_i**2
    assert value(HT.half_space_rectangle_resistance, "K/W", k=k, a=r_i, b=r_i, temperature="average") == pytest.approx(
        mean/(4*r_i**2), rel=1e-5)


# ----------------------------------------------- a semi-infinite solid

SOLID = dict(alpha=1.2e-5, t=300.0, T_i=293.15)
K = 40.0


def test_an_energy_pulse_stays_in_the_solid():
    T = lambda x: value(HT.semi_infinite_energy_pulse_temperature, "K", **SOLID, k=K, E_s=2e6, x=x)    # noqa: E731
    stored = integrate.quad(lambda x: T(x) - 293.15, 0, 0.6)[0]*K/SOLID["alpha"]       # rho c = k/alpha
    assert stored == pytest.approx(2e6, rel=1e-6)
    later = value(HT.semi_infinite_energy_pulse_temperature, "K", **{**SOLID, "t": 1200.0}, k=K, E_s=2e6, x=0)
    assert (T(0) - 293.15)/(later - 293.15) == pytest.approx(2)        # the surface cools as 1/sqrt(t)


def test_a_ramp_is_a_run_of_steps():
    b, x = 0.2, 0.02
    ramp = value(HT.semi_infinite_ramp_temperature, "K", **SOLID, b=b, x=x)
    step = lambda tau: value(HT.semi_infinite_solid_temperature, "K", alpha=SOLID["alpha"], t=tau, T_i=0.0 + 1e-9,       # noqa: E731
                             T_s=1.0, x=x, surface="constant temperature")
    summed = 293.15 + b*integrate.quad(lambda s: step(SOLID["t"] - s), 0, SOLID["t"]*(1 - 1e-9))[0]
    assert ramp == pytest.approx(summed, rel=1e-6)
    assert value(HT.semi_infinite_ramp_temperature, "K", **SOLID, b=b, x=0) == pytest.approx(293.15 + b*300)


def test_layers_that_start_at_another_temperature():
    layer = lambda start, x: value(HT.semi_infinite_initial_layer_temperature, "K", **SOLID, a=0.02, Delta_T=80.0,    # noqa: E731
                                   x=x, start=start)
    for x in (0.0, 0.01, 0.05):
        assert layer("warm layer", x) + layer("cool layer", x) == pytest.approx(2*293.15 + 80)
    # an insulated surface keeps the energy the layer began with
    for start, energy in (("warm layer", 80*0.02), ("linear layer", 80*0.02/2)):
        held = integrate.quad(lambda x: layer(start, x) - 293.15, 0, 0.8, limit=200)[0]
        assert held == pytest.approx(energy, rel=1e-6)
    # at the start nothing has moved
    early = dict(SOLID, t=1e-4)
    assert value(HT.semi_infinite_initial_layer_temperature, "K", **early, a=0.02, Delta_T=80.0, x=0.005,
                 start="linear layer") == pytest.approx(293.15 + 80*0.75, abs=1e-3)
    # long after, a warm layer is an energy pulse of rho c Delta_T a
    late = dict(SOLID, t=3e4)
    pulse = value(HT.semi_infinite_energy_pulse_temperature, "K", **late, k=K, E_s=K/1.2e-5*80*0.02, x=0.05)
    assert value(HT.semi_infinite_initial_layer_temperature, "K", **late, a=0.02, Delta_T=80.0, x=0.05,
                 start="warm layer") == pytest.approx(pulse, abs=0.01)


def test_a_gradient_with_a_surface_flux():
    given = dict(alpha=1.2e-5, t=300.0, T_is=293.15, b=300.0, k=K)
    # the flux the gradient already carries changes nothing
    assert value(HT.semi_infinite_gradient_flux_temperature, "K", **given, q_o=-K*300.0, x=0.03) == pytest.approx(293.15 + 9)
    # without a gradient it is the plain flux solution
    plain = value(HT.semi_infinite_solid_temperature, "K", alpha=1.2e-5, t=300.0, T_i=293.15, k=K, q_o=4e4, x=0.02,
                  surface="constant heat flux")
    assert value(HT.semi_infinite_gradient_flux_temperature, "K", **{**given, "b": 0.0}, q_o=4e4, x=0.02) == pytest.approx(plain)


def test_a_periodic_flux_is_the_flux_at_the_surface():
    given = dict(T_i=293.15, q_a=5e4, k=K, omega=2*math.pi/60, alpha=1.2e-5)
    T = lambda x, t: value(HT.periodic_flux_temperature, "K", **given, x=x, t=t)       # noqa: E731
    for t in (3.0, 20.0, 41.0):
        dx = 1e-6
        flux = -K*(T(dx, t) - T(0, t))/dx
        assert flux == pytest.approx(5e4*math.sin(given["omega"]*t), abs=40)
    # the surface's swing, as periodic_heating_surface_heat_flux relates the two
    swing = max(T(0, t) for t in [60*j/400 for j in range(400)]) - 293.15
    assert swing == pytest.approx(5e4/K*math.sqrt(1.2e-5/given["omega"]), rel=1e-4)


def test_the_solid_around_a_cavity():
    cavity = lambda t, **more: value(HT.spherical_cavity_temperature, "K", alpha=1.2e-5, t=t, T_i=293.15, r_o=0.03,   # noqa: E731
                                     r=0.05, **more)
    # each settles to a steady state, slowly: the difference falls as 1/sqrt(t)
    assert cavity(1e13, T_s=393.15, surface="constant temperature") == pytest.approx(293.15 + 100*0.03/0.05, abs=1e-3)
    assert cavity(1e13, q_o=5e4, k=K, surface="constant heat flux") == pytest.approx(293.15 + 5e4*0.03**2/(K*0.05), abs=1e-3)
    Bi = 2500*0.03/K
    assert cavity(1e13, T_inf=393.15, h=2500.0, k=K, surface="convection") == pytest.approx(
        293.15 + 100*Bi/(1 + Bi)*0.03/0.05, abs=1e-3)
    # a very large coefficient holds the surface at the fluid's temperature
    assert cavity(300.0, T_inf=393.15, h=1e9, k=K, surface="convection") == pytest.approx(
        cavity(300.0, T_s=393.15, surface="constant temperature"), abs=1e-4)
    # early on, a thin layer at the wall behaves as a plane surface would
    near = value(HT.spherical_cavity_temperature, "K", alpha=1.2e-5, t=0.01, T_i=293.15, r_o=0.03, r=0.0302,
                 T_s=393.15, surface="constant temperature")
    plane = value(HT.semi_infinite_solid_temperature, "K", alpha=1.2e-5, t=0.01, T_i=293.15, T_s=393.15, x=0.0002,
                  surface="constant temperature")
    assert near == pytest.approx(plane, abs=0.5)


# ----------------------------------------------------- screens and felts

def test_screen_and_felt_matrices():
    """The report's fits, at its own numbers"""
    assert value(FL.matrix_hydraulic_diameter, "um", d_w=Quantity(55.9, "um"), phi=0.781) == pytest.approx(55.9*0.781/0.219)
    assert value(FL.matrix_friction_factor, Re_dh=100, matrix="woven screens") == pytest.approx(129/100 + 2.91*100**-0.103)
    assert value(FL.matrix_friction_factor, Re_dh=20, matrix="metal felt") == pytest.approx(192/20 + 4.53*20**-0.067)
    # creeping flow: f Re tends to the first constant
    assert value(FL.matrix_friction_factor, Re_dh=0.5, matrix="woven screens")*0.5 == pytest.approx(129, rel=0.02)
    assert value(HT.matrix_nusselt_number, Re_dh=200, Pr=0.7, phi=0.7, matrix="woven screens") == pytest.approx(
        (1 + 0.99*140**0.66)*0.7**1.79)
    assert value(HT.matrix_nusselt_number, Re_dh=50, Pr=0.7, phi=0.8, matrix="metal felt") == pytest.approx(
        (1 + 1.16*35**0.66)*0.8**2.61)
    with pytest.warns(Warning):
        value(FL.matrix_friction_factor, Re_dh=9000, matrix="woven screens")


def test_film_boiling_on_a_small_cylinder_joins_bromley():
    water = dict(rho_l=957.9, rho_v=0.4902, sigma=0.0589)
    capillary = math.sqrt(0.0589/(9.80665*(957.9 - 0.4902)))
    at_limit = value(HT.film_boiling_small_cylinder, Nubar_Bromley=20, D=2*1.859*capillary, **water)
    assert at_limit == pytest.approx(20, rel=1e-3)
    wire = value(HT.film_boiling_small_cylinder, Nubar_Bromley=20, D=1e-3, **water)
    R = 0.5e-3/capillary
    assert wire == pytest.approx(20*(0.715 + 0.263/R)*R**0.25) and wire > 20


def test_flow_boiling_in_a_micro_fin_tube_against_the_reports_data():
    """Rows of NISTIR 7243's Appendix A: the measured Nusselt number, then
    what it was measured at. The fit holds 95% of such points within 9%."""
    rows = [  # Nu, Re, quality, Bo, p/p_c, M, Pr
        (265.7, 8024, 0.161, 1.79e-4, 0.088, 102.03, 3.76),      # R134a
        (341.4, 7997, 0.259, 2.70e-4, 0.087, 102.03, 3.77),
        (127.5, 8368, 0.047, 4.10e-5, 0.119, 86.47, 2.61),       # R22
    ]
    for Nu, Re, X, Bo, p_r, M, Pr in rows:
        found = value(HT.hamilton_microfin_boiling, Re_lo=Re, Pr_l=Pr, p_r=p_r, Bo=Bo, M=M, X=X)
        assert found == pytest.approx(Nu, rel=0.15)
    # at zero quality only the Reynolds number, the boiling number, the pressure and the molar mass remain
    found = value(HT.hamilton_microfin_boiling, Re_lo=8000, Pr_l=3.0, p_r=0.1, Bo=1e-4, M=100.0, X=0.0)
    assert found == pytest.approx(482.18*8000**0.3*1e-4**0.54*100**0.25, rel=1e-9)
