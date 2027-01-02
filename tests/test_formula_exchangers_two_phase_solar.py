"""
Compact heat exchanger surfaces, fin efficiency around tubes, heat sinks
and joints; flow boiling, condensation, void fraction and two-phase
pressure drop; sun angles, sky temperature and collectors. Each against
its limits, an independent evaluation, or the exact solution it
approximates.
"""

import math

import numpy as np
import pytest
from scipy import integrate, special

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


# ------------------------------------------------------- compact surfaces

def test_offset_strip_fins():
    fins = dict(s=1.5e-3, b=5e-3, t=0.15e-3, l=3e-3)
    D_h = value(HT.offset_strip_fin_hydraulic_diameter, "m", **fins)
    s, b, t, l = fins.values()
    assert D_h == pytest.approx(4*(s*b)*l/(2*(s*l + b*l + t*b) + t*s))        # 4 A_c L / A_wetted of one strip
    j = lambda Re: value(HT.offset_strip_fin_colburn, Re_Dh=Re, **fins)
    f = lambda Re: value(FL.offset_strip_fin_friction, Re_Dh=Re, **fins)
    # near the laminar ends of the fits, j ~ Re^-0.5403 and f ~ Re^-0.7422
    assert math.log(j(240)/j(120))/math.log(2) == pytest.approx(-0.5403, abs=0.02)
    assert math.log(f(240)/f(120))/math.log(2) == pytest.approx(-0.7422, abs=0.02)
    # toward turbulent flow both level off, the friction factor more
    assert -0.5403 < math.log(j(1e4)/j(5e3))/math.log(2) < -0.2 and -0.3 < math.log(f(1e4)/f(5e3))/math.log(2) < 0
    assert 0.008 < j(1000) < 0.02 and 0.03 < f(1000) < 0.08 and 3 < f(1000)/j(1000) < 6


def test_louvered_fins_and_finned_tubes():
    louver = dict(theta=Quantity(28, "deg"), F_p=1.8e-3, L_p=1.4e-3, F_l=8e-3, T_d=22e-3, L_l=6.5e-3, T_p=10e-3, delta_f=0.1e-3)
    j = lambda **more: value(HT.louvered_fin_colburn, **{"Re_Lp": 500, **louver, **more})
    assert j(Re_Lp=1000)/j() == pytest.approx(2**-0.49)
    assert j(theta=Quantity(56, "deg"))/j() == pytest.approx(2**0.27)
    assert j(theta=Quantity(math.radians(28), "rad")) == pytest.approx(j())
    assert 0.02 < j() < 0.04
    Nu = lambda **more: value(HT.briggs_young, **{"Re_D": 8000, "Pr": 0.7, "s": 2.3e-3, "l": 16e-3, "t": 0.4e-3, **more})
    assert Nu(Re_D=16000)/Nu() == pytest.approx(2**0.681) and 40 < Nu() < 60


@pytest.mark.parametrize("ratio, m_r", [(1.5, 0.5), (2.0, 0.5), (3.0, 0.2), (2.0, 1.0)])
def test_schmidts_annular_fin_against_the_bessel_solution(ratio, m_r):
    I0, I1, K0, K1 = special.i0, special.i1, special.k0, special.k1
    r1, r2, m = 1.0, ratio, m_r
    exact = 2*r1/(m*(r2**2 - r1**2))*(K1(m*r1)*I1(m*r2) - I1(m*r1)*K1(m*r2))/(I0(m*r1)*K1(m*r2) + K0(m*r1)*I1(m*r2))
    assert value(HT.schmidt_fin_efficiency, m=m, r=r1, r_2=r2, fin="annular") == pytest.approx(exact, rel=0.016)


def test_schmidts_plate_fins_and_a_regenerator():
    get = lambda fin, **size: value(HT.schmidt_fin_efficiency, m=50.0, r=0.01, fin=fin, **size)
    # a square piece of plate fin is close to the annular fin of the same area
    square = get("rectangular, tubes in line", M=0.02, L=0.02)
    assert square == pytest.approx(get("annular", r_2=0.02*math.sqrt(4/math.pi)), rel=0.02)
    # a hexagon of the same M and L has a little less metal far from the tube than the rectangle
    assert get("hexagonal, tubes staggered", M=0.02, L=0.03) > get("rectangular, tubes in line", M=0.02, L=0.03)
    assert get("rectangular, tubes in line", M=0.02, L=0.03) < square < 1
    wheel = lambda C_r: value(HT.regenerator_effectiveness, epsilon_cf=0.85, C_r=C_r)
    assert wheel(1e6) == pytest.approx(0.85) and wheel(5) > 0.99*0.85 and wheel(1) == pytest.approx(0.85*8/9)


def test_a_heat_sinks_channels_between_their_limits():
    Nu = lambda Re_b, b=2e-3, L=50e-3: value(HT.teertstra_heat_sink, Re_b=Re_b, Pr=0.71, b=b, L=L)
    # long narrow channels: the air leaves at the fins' temperature, Re* Pr/2
    assert Nu(5) == pytest.approx(5*(2/50)*0.71/2, rel=1e-3)
    # short wide ones: a flat plate's boundary layer on each fin
    star = 2e5*(20e-3/20e-3)
    assert Nu(2e5, b=20e-3, L=20e-3) == pytest.approx(0.664*math.sqrt(star)*0.71**(1/3)*math.sqrt(1 + 3.65/math.sqrt(star)), rel=1e-3)
    assert Nu(800) < min(800*(2/50)*0.71/2, 0.664*math.sqrt(32)*0.71**(1/3)*math.sqrt(1 + 3.65/math.sqrt(32)))


def test_a_joints_conductances():
    joint = dict(k_s=150.0, m_s=0.1, sigma_s=Quantity(2, "um"))
    plastic = lambda P: value(HT.contact_conductance, "W/m^2/K", P=Quantity(P, "MPa"), H_c=Quantity(1.5, "GPa"), deformation="plastic", **joint)
    assert plastic(2)/plastic(1) == pytest.approx(2**0.95)
    assert plastic(1) == pytest.approx(1.25*150*0.1/2e-6*(1/1500)**0.95)
    elastic = value(HT.contact_conductance, "W/m^2/K", P=Quantity(1, "MPa"), E_c=Quantity(110, "GPa"), deformation="elastic", **joint)
    assert elastic == pytest.approx(1.55*150*0.1/2e-6*(math.sqrt(2)*1e6/(110e9*0.1))**0.94)
    gap = lambda **more: value(HT.gap_conductance, "W/m^2/K", **{"k_g": 0.028, "sigma_s": Quantity(2, "um"), "P": Quantity(1, "MPa"),
                                                                 "H_c": Quantity(1.5, "GPa"), **more})
    assert gap() == pytest.approx(0.028/(1.53*2e-6*(1/1500)**-0.097))
    assert gap(M_g=Quantity(0.3, "um")) < gap() < gap(P=Quantity(10, "MPa"))
    assert value(HT.asperity_slope, sigma_s=Quantity(2, "um")) == pytest.approx(0.125*2**0.402)
    # a rough, lightly loaded aluminum joint in air: the gas carries more than the solid spots
    assert gap(M_g=Quantity(0.3, "um")) > plastic(0.1)


# --------------------------------------------------------------- two-phase

WATER = dict(rho_l=943.0, rho_v=1.13, mu_l=2.32e-4, mu_v=1.28e-5, k_l=0.683, Pr_l=1.44)


def liquid_alone(G, X, D):
    return 0.023*(G*(1 - X)*D/WATER["mu_l"])**0.8*WATER["Pr_l"]**0.4*WATER["k_l"]/D


def test_chen_against_its_own_parts():
    G, X, D, dT, dp = 500.0, 0.4, 0.02, 6.0, 0.38e5
    sigma, h_fg, c_pl = 0.055, 2202e3, 4250.0
    found = value(HT.chen_flow_boiling, "W/m^2/K", m_flux=G, X=X, D=D, c_pl=c_pl, sigma=sigma, h_fg=h_fg, Delta_T=dT, Delta_p=dp, **WATER)
    inverse = (X/(1 - X))**0.9*(WATER["rho_l"]/WATER["rho_v"])**0.5*(WATER["mu_v"]/WATER["mu_l"])**0.1
    enhancement = 2.35*(inverse + 0.213)**0.736
    suppression = 1/(1 + 2.53e-6*(G*(1 - X)*D/WATER["mu_l"]*enhancement**1.25)**1.17)
    pool = (0.00122*WATER["k_l"]**0.79*c_pl**0.45*WATER["rho_l"]**0.49
            / (sigma**0.5*WATER["mu_l"]**0.29*h_fg**0.24*WATER["rho_v"]**0.24)*dT**0.24*dp**0.75)
    assert found == pytest.approx(enhancement*liquid_alone(G, X, D) + suppression*pool)
    assert enhancement > 1 > suppression > 0
    # almost no vapor: no enhancement, and the liquid's own coefficient plus the boiling
    barely = value(HT.chen_flow_boiling, "W/m^2/K", m_flux=G, X=1e-6, D=D, c_pl=c_pl, sigma=sigma, h_fg=h_fg, Delta_T=dT, Delta_p=dp, **WATER)
    assert barely == pytest.approx(liquid_alone(G, 0, D) + pool/(1 + 2.53e-6*(G*D/WATER["mu_l"])**1.17), rel=1e-4)


def test_the_winterton_correlations_and_shah():
    G, X, D, q, h_fg, p_r, M = 300.0, 0.2, 0.015, 2e5, 2202e3, 0.0092, 18.015
    cooper = 55*p_r**0.12*(-math.log10(p_r))**-0.55*M**-0.5*q**0.67
    assert cooper == pytest.approx(value(HT.cooper_pool_boiling, "W/m^2/K", q_s=q, p_r=p_r, M=M, heater="general"), rel=1e-6)
    Bo = q/(G*h_fg)
    gw = value(HT.gungor_winterton, "W/m^2/K", m_flux=G, X=X, D=D, q_flux=q, h_fg=h_fg, p_r=p_r, M=M, **WATER)
    inverse = (X/(1 - X))**0.9*(WATER["rho_l"]/WATER["rho_v"])**0.5*(WATER["mu_v"]/WATER["mu_l"])**0.1
    E = 1 + 24000*Bo**1.16 + 1.37*inverse**0.86
    S = 1/(1 + 1.15e-6*E**2*(G*(1 - X)*D/WATER["mu_l"])**1.17)
    assert gw == pytest.approx(E*liquid_alone(G, X, D) + S*cooper)
    liquid = {k: v for k, v in WATER.items() if k != "mu_v"}
    lw = lambda X: value(HT.liu_winterton, "W/m^2/K", m_flux=G, X=X, D=D, q_flux=q, p_r=p_r, M=M, **liquid)
    all_liquid = liquid_alone(G, 0, D)
    E = (1 + X*WATER["Pr_l"]*(WATER["rho_l"]/WATER["rho_v"] - 1))**0.35
    S = 1/(1 + 0.055*E**0.1*(G*D/WATER["mu_l"])**0.16)
    assert lw(X) == pytest.approx(math.hypot(E*all_liquid, S*cooper))
    assert lw(1e-9) == pytest.approx(math.hypot(all_liquid, cooper/(1 + 0.055*(G*D/WATER["mu_l"])**0.16)), rel=1e-5)
    # the three agree within a factor of 1.6 here, as correlations of flow boiling do
    N = value(HT.shah_boiling_parameter, X=X, rho_l=WATER["rho_l"], rho_v=WATER["rho_v"], orientation="vertical")
    shah = value(HT.shah_flow_boiling, "W/m^2/K", N=N, m_flux=G, X=X, D=D, mu_l=WATER["mu_l"], k_l=WATER["k_l"], Pr_l=WATER["Pr_l"],
                 q_flux=q, h_fg=h_fg)
    assert max(gw, lw(X), shah)/min(gw, lw(X), shah) < 1.6


def test_shahs_chart_in_pieces():
    base = dict(m_flux=300.0, X=0.2, D=0.015, mu_l=WATER["mu_l"], k_l=WATER["k_l"], Pr_l=WATER["Pr_l"], h_fg=2202e3)
    h_l = liquid_alone(300.0, 0.2, 0.015)
    psi = lambda N, q: value(HT.shah_flow_boiling, "W/m^2/K", N=N, q_flux=q, **base)/h_l
    Bo = lambda q: q/(300.0*2202e3)
    assert psi(2.0, 2e5) == pytest.approx(max(230*Bo(2e5)**0.5, 1.8/2**0.8))
    assert psi(2.0, 1e4) == pytest.approx(max(1 + 46*Bo(1e4)**0.5, 1.8/2**0.8))
    assert psi(0.5, 2e5) == pytest.approx(max(15.43*Bo(2e5)**0.5*math.exp(2.74*0.5**-0.1), 1.8/0.5**0.8))
    assert psi(0.05, 1e6) == pytest.approx(max(14.7*Bo(1e6)**0.5*math.exp(2.47*0.05**-0.15), 1.8/0.05**0.8))
    assert psi(0.05, 1e3) == pytest.approx(1.8/0.05**0.8)                    # convection alone
    # a horizontal tube at a low Froude number: N above the convection number
    N = lambda **more: value(HT.shah_boiling_parameter, X=0.2, rho_l=943.0, rho_v=1.13, **more)
    Co = (0.8/0.2)**0.8*(1.13/943)**0.5
    assert N(orientation="vertical") == pytest.approx(Co) == pytest.approx(N(orientation="horizontal", m_flux=400.0, D=0.015))
    Fr = (50/943)**2/(9.80665*0.015)
    assert Fr < 0.04 and N(orientation="horizontal", m_flux=50.0, D=0.015) == pytest.approx(0.38*Fr**-0.3*Co)


def test_shahs_condensation():
    given = dict(m_flux=300.0, D=0.015, mu_l=WATER["mu_l"], Pr_l=WATER["Pr_l"], k_l=WATER["k_l"], p_r=0.2)
    h = lambda X: value(HT.shah_condensation, "W/m^2/K", X=X, **given)
    all_liquid = liquid_alone(300.0, 0, 0.015)
    assert h(0.0) == pytest.approx(all_liquid)
    assert h(0.5)/all_liquid == pytest.approx(0.5**0.8 + 3.8*0.5**0.76*0.5**0.04/0.2**0.38)
    # the mean over a whole condenser, which Shah gives as 0.55 + 2.09/p_r^0.38
    mean, _ = integrate.quad(lambda X: h(X)/all_liquid, 0, 1)
    assert mean == pytest.approx(0.55 + 2.09/0.2**0.38, rel=0.02)


def test_void_fractions_and_mixture_properties():
    void = lambda model, X=0.2, **more: value(FL.void_fraction, X=X, rho_l=943.0, rho_v=1.13, model=model, **more)
    viscous = dict(mu_l=2.32e-4, mu_v=1.28e-5)
    density = value(FL.homogeneous_density, "kg/m^3", X=0.2, rho_l=943.0, rho_v=1.13)
    homogeneous = void("homogeneous")
    # the homogeneous mixture's density is the void-weighted mean of the phases'
    assert homogeneous*1.13 + (1 - homogeneous)*943.0 == pytest.approx(density)
    others = [void("Zivi"), void("Lockhart-Martinelli", **viscous), void("Thom", **viscous), void("Baroczy", **viscous)]
    assert all(0.5 < other < homogeneous for other in others)
    assert void("Zivi", X=0.999999) == pytest.approx(1, abs=1e-5) and void("Zivi", X=1e-9) < 1e-5
    # Zivi's slip ratio is the cube root of the density ratio
    zivi = void("Zivi")
    assert (0.2/0.8)*(943/1.13)*(1 - zivi)/zivi == pytest.approx((943/1.13)**(1/3))
    assert value(FL.mcadams_viscosity, "Pa*s", X=0.0, **viscous) == pytest.approx(2.32e-4)
    assert value(FL.mcadams_viscosity, "Pa*s", X=1.0, **viscous) == pytest.approx(1.28e-5)


def test_two_phase_pressure_drop_meets_single_phase_at_both_ends():
    fluid = dict(m_flux=300.0, D=0.015, rho_l=943.0, rho_v=1.13, mu_l=2.32e-4, mu_v=1.28e-5, sigma=0.055, f_lo=0.0058, f_vo=0.0031)
    friedel = lambda X: value(FL.friedel_multiplier, X=X, **fluid)
    assert friedel(1e-9) == pytest.approx(1, abs=1e-4)
    # all vapor: the vapor-only gradient over the liquid-only one, f_vo rho_l/(f_lo rho_v)
    assert friedel(1.0) == pytest.approx(0.0031*943/(0.0058*1.13), rel=1e-9)
    assert 1 < friedel(0.05) < friedel(0.2) < friedel(0.6)
    msh = lambda X: value(FL.muller_steinhagen_heck, "Pa/m", dp_dz_lo=220.0, dp_dz_vo=95000.0, X=X)
    assert (msh(0.0), msh(1.0)) == pytest.approx((220.0, 95000.0))
    assert msh(0.2) == pytest.approx((220 + 2*(95000 - 220)*0.2)*0.8**(1/3) + 95000*0.2**3)
    # the two methods, on the same single-phase gradients, within a factor of 2
    lo = 2*0.0058*300**2/(943*0.015)
    vo = 2*0.0031*300**2/(1.13*0.015)
    assert 0.5 < friedel(0.2)*lo/value(FL.muller_steinhagen_heck, "Pa/m", dp_dz_lo=lo, dp_dz_vo=vo, X=0.2) < 2
    C = [value(FL.lockhart_martinelli_parameter, regimes=regimes) for regimes in FL.lockhart_martinelli_parameter.options["regimes"]]
    assert C == [20, 12, 10, 5]


def test_the_peak_heat_flux_depends_on_the_bodys_size():
    fluid = dict(h_fg=2202e3, rho_v=1.13, rho_l=943.0, sigma=0.055)
    q_Z = math.pi/24*1.13**0.5*2202e3*(0.055*9.80665*(943 - 1.13))**0.25
    L_b = math.sqrt(0.055/(9.80665*(943 - 1.13)))
    peak = lambda geometry, R=None: value(HT.critical_heat_flux_body, "W/m^2", geometry=geometry, **fluid,
                                          **({} if R is None else {"R_b": R*L_b}))
    assert peak("large flat plate") == pytest.approx(1.14*q_Z)
    assert peak("horizontal cylinder", 0.5) == pytest.approx((0.89 + 2.27*math.exp(-3.44*math.sqrt(0.5)))*q_Z)
    assert peak("horizontal cylinder", 5) == pytest.approx(0.90*q_Z)
    # the sphere's two branches meet at R' = 4.26
    assert peak("sphere", 4.2599) == pytest.approx(peak("sphere", 4.2601), rel=1e-3)
    assert peak("sphere", 1) == pytest.approx(1.734*q_Z) and peak("sphere", 20) == pytest.approx(0.84*q_Z)
    # Zuber's value is the library's critical heat flux with its constant
    zuber = value(HT.critical_heat_flux, "W/m^2", geometry="horizontal cylinder, sphere or large finite surface", **fluid)
    assert zuber == pytest.approx(q_Z, rel=2e-3)


# ------------------------------------------------------------------- solar

def sun_and_surface(phi, delta, omega, beta=0.0, gamma=0.0):
    """The direction to the sun and a surface's normal as (east, north, up)"""
    sun = np.array([-math.cos(delta)*math.sin(omega),
                    math.sin(delta)*math.cos(phi) - math.cos(delta)*math.sin(phi)*math.cos(omega),
                    math.cos(delta)*math.cos(phi)*math.cos(omega) + math.sin(delta)*math.sin(phi)])
    normal = np.array([-math.sin(beta)*math.sin(gamma), -math.sin(beta)*math.cos(gamma), math.cos(beta)])
    return sun, normal


@pytest.mark.parametrize("phi, delta, omega, beta, gamma", [(38, -13.62, -22.5, 45, 15), (52, 20, 60, 30, -40), (-34, -23.45, 10, 34, 180),
                                                             (10, 5, -75, 90, -90)])
def test_sun_angles_are_the_dot_products_they_stand_for(phi, delta, omega, beta, gamma):
    angles = [Quantity(v, "deg") for v in (phi, delta, omega, beta, gamma)]
    sun, normal = sun_and_surface(*[math.radians(v) for v in (phi, delta, omega, beta, gamma)])
    assert np.linalg.norm(sun) == pytest.approx(1)
    zenith = value(HT.solar_zenith_angle, "deg", phi=angles[0], delta=angles[1], omega=angles[2])
    assert math.cos(math.radians(zenith)) == pytest.approx(sun[2])
    incidence = value(HT.solar_incidence_angle, "deg", phi=angles[0], delta=angles[1], omega=angles[2], beta=angles[3], gamma=angles[4])
    assert math.cos(math.radians(incidence)) == pytest.approx(float(sun @ normal))
    flat = value(HT.solar_incidence_angle, "deg", phi=angles[0], delta=angles[1], omega=angles[2], beta=Quantity(0, "deg"))
    assert flat == pytest.approx(zenith)


def test_the_suns_year_and_day():
    declination = lambda n: value(HT.solar_declination, "deg", n=n)
    assert declination(172) == pytest.approx(23.45, abs=0.01) and declination(355) == pytest.approx(-23.45, abs=0.01)
    assert abs(declination(81)) < 0.5 and abs(declination(264)) < 1.0                 # the equinoxes
    time = lambda n: value(HT.equation_of_time, "min", n=n)
    assert time(45) == pytest.approx(-14.3, abs=0.2) and time(307) == pytest.approx(16.4, abs=0.2)
    assert abs(sum(time(n) for n in range(1, 366))/365) < 0.1                         # it averages out over the year
    solar = value(HT.solar_time, "h", t_std=10.5, L_st=Quantity(90, "deg"), L_loc=Quantity(89.4, "deg"), E_t=Quantity(-14.3, "min"))
    assert solar == pytest.approx(10.5 + 0.6*4/60 - 14.3/60)
    assert value(HT.solar_hour_angle, "deg", t_sol=solar) == pytest.approx(15*(solar - 12))
    day = lambda phi, delta: value(HT.day_length, "h", phi=Quantity(phi, "deg"), delta=Quantity(delta, "deg"))
    assert day(38, 23.45) + day(38, -23.45) == pytest.approx(24) and day(0, 23.45) == pytest.approx(12)
    # at sunset the zenith angle is 90 degrees
    sunset = Quantity(15*day(38, 10)/2, "deg")
    assert value(HT.solar_zenith_angle, "deg", phi=Quantity(38, "deg"), delta=Quantity(10, "deg"), omega=sunset) == pytest.approx(90)
    outside = lambda n: value(HT.extraterrestrial_irradiance, "W/m^2", n=n, S_c=1361.0)
    assert outside(3)/outside(185) == pytest.approx(1.033/0.967, rel=1e-3)


def test_the_sky_and_tilted_surfaces():
    sky = lambda model, **more: value(HT.sky_temperature, "K", T_a=288.15, model=model, **more)
    assert sky("Swinbank") == pytest.approx(0.0552*288.15**1.5) and 265 < sky("Swinbank") < 288.15
    dry, humid = sky("Berdahl and Martin", T_dp=263.15), sky("Berdahl and Martin", T_dp=285.15)
    assert dry < humid < 288.15
    assert sky("Berdahl and Martin", T_dp=Quantity(5, "degC")) == pytest.approx(288.15*(0.711 + 0.56*0.05 + 0.73*0.05**2)**0.25)
    tilted = lambda **more: value(HT.tilted_surface_irradiance, "W/m^2", **{"G_b": 600.0, "G_d": 150.0, "theta": Quantity(30, "deg"),
                                                                           "theta_z": Quantity(50, "deg"), "beta": Quantity(45, "deg"), **more})
    assert tilted(theta=Quantity(50, "deg"), beta=Quantity(0, "deg")) == pytest.approx(750)       # the horizontal itself
    # a vertical wall sees half the sky and half the ground
    assert tilted(beta=Quantity(90, "deg"), rho_g=0.5) == pytest.approx(600*math.cos(math.radians(30))/math.cos(math.radians(50)) + 75 + 750*0.25)


def test_a_flat_plate_collector():
    removal = lambda m_dot: value(HT.collector_heat_removal_factor, m_dot=m_dot, c_p=4180.0, A_c=2.0, U_L=5.0, F_p=0.9)
    assert removal(1e3) == pytest.approx(0.9, rel=1e-4) and removal(0.003) < removal(0.03) < 0.9
    F_R = removal(0.03)
    gain = value(HT.collector_useful_gain, "W", A_c=2.0, F_R=F_R, S=0.8*800.0, U_L=5.0, T_i=313.15, T_a=293.15)
    efficiency = value(HT.collector_efficiency, F_R=F_R, tau_alpha=0.8, U_L=5.0, T_i=313.15, T_a=293.15, G_T=800.0)
    assert efficiency == pytest.approx(gain/(2.0*800.0))
    # the fluid's own energy balance along the collector gives the same gain
    outlet = 293.15 + 640/5 - (640/5 - 20)*math.exp(-2*5*0.9/(0.03*4180))
    assert gain == pytest.approx(0.03*4180*(outlet - 313.15))
    # with no flow the collector stagnates where it gains nothing
    assert value(HT.collector_useful_gain, "W", A_c=2.0, F_R=F_R, S=640.0, U_L=5.0, T_i=293.15 + 640/5, T_a=293.15) == pytest.approx(0, abs=1e-9)
