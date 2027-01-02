"""
Conduction topics beyond the textbooks' main line: melting and freezing
(the Stefan and Neumann solutions against an enthalpy-method simulation,
the quasi-steady times against their own differential equations), the
bioheat equation against a boundary-value solver, thermoelectric modules
against scans over the load and the current, effective conductivities
against their bounds and defining equations, and heat pipes' limits.
"""

import math

import numpy as np
import pytest
from scipy import integrate, optimize

from kilojoule import Quantity, formulas as F


HT = F.heat_transfer


def value(formula, unit="", want=None, **given):
    """The formula's output (or `want`) as a number; a plain number given
    for a symbol with units is taken to be in them"""
    for name, number in given.items():
        symbol = formula.symbols.get(name)
        if symbol is not None and symbol.units and not hasattr(number, "to") and not isinstance(number, str):
            given[name] = Quantity(number, symbol.units)
    out = formula.evaluate(want or formula.output, **given)
    return float(out.to(unit).magnitude) if hasattr(out, "to") else float(out)


# ------------------------------------------------------ melting and freezing

@pytest.mark.parametrize("Ste", [0.01, 0.1, 0.5, 1.0, 3.0])
def test_the_stefan_constant_solves_its_equation(Ste):
    root = value(HT.stefan_growth_constant, Ste=Ste)
    assert root*math.exp(root**2)*math.erf(root) == pytest.approx(Ste/math.sqrt(math.pi), rel=1e-9)
    # the corrected quasi-steady estimate the notes quote
    if Ste <= 1:
        assert math.sqrt(Ste/(2*(1 + Ste/3))) == pytest.approx(root, rel=0.013)


def test_neumann_is_stefan_for_a_body_at_its_melting_temperature():
    given = dict(Ste=0.4, k_1=2.2, k_2=0.6, alpha_1=1.1e-6, alpha_2=1.4e-7, T_s=253.15, T_m=273.15)
    assert value(HT.neumann_growth_constant, T_i=273.15, **given) == pytest.approx(value(HT.stefan_growth_constant, Ste=0.4), rel=1e-9)
    # a warmer liquid freezes more slowly; so does one that conducts better
    assert value(HT.neumann_growth_constant, T_i=293.15, **given) < value(HT.neumann_growth_constant, T_i=283.15, **given)
    # melting is the same problem with the roles exchanged
    melting = dict(Ste=0.4, k_1=0.6, k_2=2.2, alpha_1=1.4e-7, alpha_2=1.1e-6, T_s=293.15, T_m=273.15, T_i=263.15)
    assert 0 < value(HT.neumann_growth_constant, **melting) < value(HT.stefan_growth_constant, Ste=0.4)


def enthalpy_method(k_s, k_l, c_s, c_l, rho, h_sf, T_m, T_s, T_i, t_end, depth, cells=160):
    """Thickness frozen on a wall at T_s, by an explicit finite-volume
    solution of the enthalpy form of the conduction equation"""
    dx = depth/cells
    H = np.full(cells, rho*h_sf + rho*c_l*(T_i - T_m))          # per volume, zero for solid at T_m
    dt = 0.2*dx*dx*rho*min(c_s, c_l)/max(k_s, k_l)
    steps = int(math.ceil(t_end/dt))
    dt = t_end/steps
    for _ in range(steps):
        T = np.where(H < 0, T_m + H/(rho*c_s), np.where(H > rho*h_sf, T_m + (H - rho*h_sf)/(rho*c_l), T_m))
        k = k_s + (k_l - k_s)*np.clip(H/(rho*h_sf), 0, 1)
        flux = np.zeros(cells + 1)
        flux[1:-1] = -2*k[:-1]*k[1:]/(k[:-1] + k[1:])*(T[1:] - T[:-1])/dx
        flux[0] = -k[0]*(T[0] - T_s)/(dx/2)
        H -= dt*(flux[1:] - flux[:-1])/dx
    return float(np.sum(1 - np.clip(H/(rho*h_sf), 0, 1))*dx)


@pytest.mark.parametrize("T_i", [0.0, 10.0])
def test_the_freezing_front_matches_a_simulation(T_i):
    k_s, k_l, c_s, c_l, rho, h_sf, T_m, T_s, t = 2.2, 0.6, 2000.0, 4200.0, 1000.0, 334e3, 0.0, -20.0, 3600.0
    Ste = value(HT.stefan_number, c_p=c_s, Delta_T=T_m - T_s, h_sf=h_sf)
    growth = value(HT.neumann_growth_constant, Ste=Ste, k_1=k_s, k_2=k_l, alpha_1=k_s/(rho*c_s), alpha_2=k_l/(rho*c_l),
                   T_s=T_s + 273.15, T_m=T_m + 273.15, T_i=T_i + 273.15)
    X = value(HT.phase_change_front, "m", lambda_f=growth, alpha=k_s/(rho*c_s), t=t)
    assert X == pytest.approx(enthalpy_method(k_s, k_l, c_s, c_l, rho, h_sf, T_m, T_s, T_i, t, 0.12), rel=0.02)
    # the front is at the melting temperature, and the surface's flux is the layer's conduction there
    given = dict(T_s=T_s + 273.15, T_m=T_m + 273.15, alpha=k_s/(rho*c_s), t=t, lambda_f=growth)
    assert value(HT.phase_change_temperature, "K", x=X, **given) == pytest.approx(273.15)
    slope = (value(HT.phase_change_temperature, "K", x=1e-7, **given) - (T_s + 273.15))/1e-7
    assert value(HT.phase_change_surface_heat_flux, "W/m^2", k=k_s, **given) == pytest.approx(-k_s*slope, rel=1e-4)
    # four times as long for twice the thickness
    assert value(HT.phase_change_front, "s", want="t", X=2*X, lambda_f=growth, alpha=k_s/(rho*c_s)) == pytest.approx(4*t)


def test_quasi_steady_times_follow_from_their_rate_equations():
    rho, h_sf, k, h, dT = 1000.0, 334e3, 2.2, 50.0, 20.0
    given = dict(rho=rho, h_sf=h_sf, T_m=273.15, T_inf=253.15, k=k)
    get = lambda geometry, **more: value(HT.quasi_steady_phase_change_time, "s", geometry=geometry, **given, **more)
    # a plane layer: rho h_sf dX/dt = dT/(X/k + 1/h)
    solved = integrate.solve_ivp(lambda t, X: [dT/(rho*h_sf*(X[0]/k + 1/h))], [0, get("plane layer", X=0.05, h=h)], [0.0],
                                 rtol=1e-10, atol=1e-13)
    assert solved.y[0, -1] == pytest.approx(0.05, rel=1e-6)
    # with the surface itself at T_inf it's the Stefan solution's small-Ste limit, X = sqrt(2 alpha Ste t)
    assert get("plane layer", X=0.05) == pytest.approx(0.05**2*rho*h_sf/(2*k*dT))
    # Plank's P and R: a slab cooled on both sides, a cylinder and a sphere of the same D, at large and small h
    D = 0.1
    slab, cylinder, sphere = get("plane layer", X=D/2, h=1e9), get("cylinder frozen through", D=D, h=1e9), get("sphere frozen through", D=D, h=1e9)
    assert (slab/sphere, cylinder/sphere) == pytest.approx((3, 1.5))
    slab, cylinder, sphere = get("plane layer", X=D/2, h=1e-6), get("cylinder frozen through", D=D, h=1e-6), get("sphere frozen through", D=D, h=1e-6)
    assert (slab/sphere, cylinder/sphere) == pytest.approx((3, 1.5), rel=1e-4)
    # a sphere's front from the surface inward: rho h_sf 4 pi r^2 (-dr/dt) = dT/((1/r - 1/R)/(4 pi k) + 1/(4 pi R^2 h))
    R = D/2
    rate = lambda t, r: [-dT/(rho*h_sf*r[0]**2*((1/r[0] - 1/R)/k + 1/(R*R*h)))]
    gone = integrate.solve_ivp(rate, [0, 0.999*get("sphere frozen through", D=D, h=h)], [R], rtol=1e-10, atol=1e-13)
    assert gone.y[0, -1] < 0.12*R                    # all but the last thousandth of the time, and the core is nearly gone
    # ice growing on a tube: rho h_sf 2 pi r dr/dt = dT/(ln(r/r_o)/(2 pi k) + 1/(2 pi r_o h))
    r_o = 0.01
    grown = integrate.solve_ivp(lambda t, r: [dT/(rho*h_sf*r[0]*(math.log(r[0]/r_o)/k + 1/(r_o*500.0)))],
                                [0, get("layer on a tube", r=0.03, r_o=r_o, h=500.0)], [r_o], rtol=1e-10, atol=1e-13)
    assert grown.y[0, -1] == pytest.approx(0.03, rel=1e-6)


# ----------------------------------------------------------------- bioheat

def test_the_bioheat_layer_solves_pennes_equation():
    omega, rho_b, c_b, k, qdot_m, T_a = 0.0005, 1000.0, 3600.0, 0.5, 700.0, 310.15
    T_1, T_2, L = 307.15, 300.15, 0.03
    m_b = value(HT.bioheat_perfusion_parameter, "1/m", omega=omega, rho_b=rho_b, c_b=c_b, k=k)
    T_eq = value(HT.bioheat_equilibrium_temperature, "K", T_a=T_a, qdot_m=qdot_m, omega=omega, rho_b=rho_b, c_b=c_b)
    solved = integrate.solve_bvp(lambda x, y: np.vstack([y[1], -(qdot_m + omega*rho_b*c_b*(T_a - y[0]))/k]),
                                 lambda a, b: np.array([a[0] - T_1, b[0] - T_2]), np.linspace(0, L, 41),
                                 np.vstack([np.linspace(T_1, T_2, 41), np.zeros(41)]), tol=1e-9)
    for x in (0.005, 0.015, 0.027):
        found = value(HT.bioheat_temperature, "K", T_eq=T_eq, T_1=T_1, T_2=T_2, m_b=m_b, L=L, x=x)
        assert found == pytest.approx(float(solved.sol(x)[0]), abs=1e-5)
    flux = value(HT.bioheat_surface_heat_flux, "W/m^2", k=k, m_b=m_b, T_eq=T_eq, T_1=T_1, T_2=T_2, L=L)
    assert flux == pytest.approx(-k*float(solved.sol(0)[1]), rel=1e-6)
    # a thick layer: k m (T_1 - T_eq)
    deep = value(HT.bioheat_surface_heat_flux, "W/m^2", k=k, m_b=m_b, T_eq=T_eq, T_1=T_1, T_2=T_2, L=1.0)
    assert deep == pytest.approx(k*m_b*(T_1 - T_eq), rel=1e-9)


# ----------------------------------------------------------- thermoelectric

def test_a_thermoelectric_generator_balances_and_peaks_where_it_should():
    S, R_e, K_t, T_h, T_c = 0.05, 4.0, 0.4, 500.0, 300.0
    Z = value(HT.thermoelectric_figure_of_merit, "1/K", S=S, R_e=R_e, K_t=K_t, of="module")

    def efficiency(R_L):
        I = value(HT.thermoelectric_generator_current, "A", S=S, T_h=T_h, T_c=T_c, R_e=R_e, R_L=R_L)
        P = value(HT.thermoelectric_generator_power, "W", S=S, T_h=T_h, T_c=T_c, R_e=R_e, R_L=R_L)
        hot, cold = (value(HT.thermoelectric_generator_heat_rate, "W", K_t=K_t, S=S, I=I, R_e=R_e, T_h=T_h, T_c=T_c, side=side)
                     for side in ("hot", "cold"))
        assert hot - cold == pytest.approx(P)
        return P/hot

    best = optimize.minimize_scalar(lambda R_L: -efficiency(R_L), bounds=(0.5, 40), method="bounded", options={"xatol": 1e-9})
    assert value(HT.thermoelectric_generator_efficiency, Z=Z, T_h=T_h, T_c=T_c) == pytest.approx(-best.fun, rel=1e-9)
    assert best.x/R_e == pytest.approx(math.sqrt(1 + Z*(T_h + T_c)/2), rel=1e-4)
    # the most power is with a matched load
    most = optimize.minimize_scalar(lambda R_L: -value(HT.thermoelectric_generator_power, "W", S=S, T_h=T_h, T_c=T_c, R_e=R_e, R_L=R_L),
                                    bounds=(0.5, 40), method="bounded", options={"xatol": 1e-9})
    assert (most.x, -most.fun) == pytest.approx((R_e, S**2*(T_h - T_c)**2/(4*R_e)), rel=1e-5)
    # a material's Z from its properties: bismuth telluride near room temperature, Z T about 0.8
    assert 300*value(HT.thermoelectric_figure_of_merit, "1/K", S=200e-6, rho_e=1e-5, k=1.5, of="material") == pytest.approx(0.8)


def test_a_thermoelectric_cooler_balances_and_peaks_where_it_should():
    S, R_e, K_t, T_h, T_c = 0.05, 4.0, 0.4, 300.0, 270.0
    Z = S**2/(R_e*K_t)

    def cooling(I, T_c=T_c):
        return value(HT.thermoelectric_cooler_heat_rate, "W", K_t=K_t, S=S, I=I, R_e=R_e, T_h=T_h, T_c=T_c, side="cold")

    def cop(I):
        P = value(HT.thermoelectric_cooler_power, "W", S=S, I=I, R_e=R_e, T_h=T_h, T_c=T_c)
        hot = value(HT.thermoelectric_cooler_heat_rate, "W", K_t=K_t, S=S, I=I, R_e=R_e, T_h=T_h, T_c=T_c, side="hot")
        assert hot - cooling(I) == pytest.approx(P)
        return cooling(I)/P

    best = optimize.minimize_scalar(lambda I: -cop(I), bounds=(0.1, 10), method="bounded", options={"xatol": 1e-10})
    assert value(HT.thermoelectric_cooler_cop, Z=Z, T_h=T_h, T_c=T_c) == pytest.approx(-best.fun, rel=1e-9)
    most = optimize.minimize_scalar(lambda I: -cooling(I), bounds=(0.1, 10), method="bounded", options={"xatol": 1e-10})
    assert (most.x, -most.fun) == pytest.approx((S*T_c/R_e, S**2*T_c**2/(2*R_e) - K_t*(T_h - T_c)), rel=1e-6)
    # at the largest temperature difference there's no cooling left, even at the best current
    limit = value(HT.thermoelectric_cooler_max_temperature_difference, "K", Z=Z, T_c=T_c)
    assert value(HT.thermoelectric_cooler_heat_rate, "W", K_t=K_t, S=S, I=S*T_c/R_e, R_e=R_e, T_h=T_c + limit, T_c=T_c,
                 side="cold") == pytest.approx(0, abs=1e-9)
    assert value(HT.thermoelectric_cooler_cop, Z=Z, T_h=T_c + limit, T_c=T_c) < 0.01


# --------------------------------------------------- effective conductivity

@pytest.mark.parametrize("k_1, k_2, phi", [(1.0, 10.0, 0.3), (0.026, 1.4, 0.6), (400.0, 0.2, 0.15)])
def test_effective_conductivities_keep_their_order(k_1, k_2, phi):
    series = value(HT.effective_conductivity_bounds, "W/m/K", k_1=k_1, k_2=k_2, phi=phi, arrangement="series")
    parallel = value(HT.effective_conductivity_bounds, "W/m/K", k_1=k_1, k_2=k_2, phi=phi, arrangement="parallel")
    # Hashin and Shtrikman's bounds: Maxwell with each material as the matrix
    low, high = sorted((value(HT.maxwell_effective_conductivity, "W/m/K", k_m=k_1, k_d=k_2, phi=1 - phi),
                        value(HT.maxwell_effective_conductivity, "W/m/K", k_m=k_2, k_d=k_1, phi=phi)))
    mixture = value(HT.bruggeman_effective_conductivity, "W/m/K", k_1=k_1, k_2=k_2, phi=phi)
    assert series <= low <= mixture <= high <= parallel
    # Bruggeman's own equation: each material's grains in the mixture, on average no disturbance
    assert phi*(k_1 - mixture)/(k_1 + 2*mixture) + (1 - phi)*(k_2 - mixture)/(k_2 + 2*mixture) == pytest.approx(0, abs=1e-12)
    mean = value(HT.geometric_mean_conductivity, "W/m/K", k_s=k_2, k_f=k_1, epsilon=phi)
    assert series <= mean <= parallel and mean == pytest.approx(k_1**phi*k_2**(1 - phi))


def test_maxwell_at_its_limits_and_with_other_shapes():
    get = lambda phi: value(HT.maxwell_effective_conductivity, "W/m/K", k_m=1.0, k_d=5.0, phi=phi)
    assert (get(0), get(1)) == pytest.approx((1.0, 5.0))
    assert (get(1e-6) - 1)/1e-6 == pytest.approx(3*(5 - 1)/(5 + 2), rel=1e-5)        # a few far-apart spheres
    spheres = value(HT.hamilton_crosser, "W/m/K", k_f=1.0, k_p=5.0, phi=0.1)
    assert spheres == pytest.approx(get(0.1))
    assert value(HT.hamilton_crosser, "W/m/K", k_f=1.0, k_p=500.0, phi=0.1, psi=0.5) > value(HT.hamilton_crosser, "W/m/K", k_f=1.0, k_p=500.0, phi=0.1)


def test_a_thin_film_conducts_less_than_the_bulk():
    get = lambda direction, L: value(HT.thin_film_conductivity, "W/m/K", k=100.0, lambda_mfp=Quantity(40, "nm"), L=Quantity(L, "nm"),
                                     direction=direction)
    assert get("across the film", 7*40) == pytest.approx(95, abs=0.3)
    assert get("along the film", 4.5*40) == pytest.approx(95, abs=0.3)
    assert get("across the film", 80) < get("along the film", 80) < 100
    assert get("along the film", 4e6) == pytest.approx(100, abs=1e-3)


# -------------------------------------------------------------- heat pipes

def test_the_capillary_limit_is_the_wick_pressure_balance():
    fluid = dict(rho_l=958.4, sigma=0.0589, h_fg=2257e3, mu_l=2.82e-4)
    wick = dict(K=1.5e-10, A_w=2.0e-5, r_eff=6.35e-5)
    L_eff = value(HT.heat_pipe_effective_length, "m", L_a=0.1, L_e=0.1, L_c=0.2)
    assert L_eff == pytest.approx(0.25)
    q = value(HT.heat_pipe_capillary_limit, "W", **fluid, **wick, L_eff=L_eff, L_t=0.4)
    # Darcy's law for the liquid's flow at that heat rate uses up the capillary pressure
    flow = q/fluid["h_fg"]
    assert fluid["mu_l"]*L_eff*flow/(fluid["rho_l"]*wick["K"]*wick["A_w"]) == pytest.approx(2*fluid["sigma"]/wick["r_eff"])
    assert q == pytest.approx(value(HT.heat_pipe_merit_number, "W/m^2", **fluid)*wick["K"]*wick["A_w"]/L_eff*2/wick["r_eff"])
    # against gravity less, with gravity more, and the lift alone is rho g L sin(phi)
    up = value(HT.heat_pipe_capillary_limit, "W", **fluid, **wick, L_eff=L_eff, L_t=0.4, phi=Quantity(10, "deg"))
    down = value(HT.heat_pipe_capillary_limit, "W", **fluid, **wick, L_eff=L_eff, L_t=0.4, phi=Quantity(-10, "deg"))
    assert up < q < down and q - up == pytest.approx(down - q)
    lift = fluid["rho_l"]*9.80665*0.4*math.sin(math.radians(10))
    assert (q - up)/q == pytest.approx(lift/(2*fluid["sigma"]/wick["r_eff"]))


def test_wick_properties_and_the_other_limits():
    N, d = 3937.0, 6.35e-5                                  # 100 mesh per inch, 0.0025 in wire
    epsilon = value(HT.screen_wick_porosity, N=N, d=d)
    assert epsilon == pytest.approx(1 - 1.05*math.pi*N*d/4) and 0.5 < epsilon < 0.9
    assert value(HT.wick_pore_radius, "m", N=N, wick="screen") == pytest.approx(0.0254/100/2, rel=1e-4)
    K = value(HT.wick_permeability, "m^2", d=d, epsilon=epsilon, wick="screen")
    assert K == pytest.approx(d**2*epsilon**3/(122*(1 - epsilon)**2)) and 1e-11 < K < 1e-9
    assert value(HT.wick_permeability, "m^2", d=1e-4, epsilon=0.4, wick="sintered spheres")*150/122 == pytest.approx(
        value(HT.wick_permeability, "m^2", d=1e-4, epsilon=0.4, wick="screen"))
    for wick in ("screen", "sintered spheres"):
        get = lambda epsilon: value(HT.wick_effective_conductivity, "W/m/K", k_l=0.679, k_w=400.0, epsilon=epsilon, wick=wick)
        assert (get(1.0), get(0.0)) == pytest.approx((0.679, 400.0))
        assert 0.679 < get(0.6) < 400
    # sintered metal conducts far better than a screen of the same porosity
    assert value(HT.wick_effective_conductivity, "W/m/K", k_l=0.679, k_w=400.0, epsilon=0.6, wick="sintered spheres") > 20*value(
        HT.wick_effective_conductivity, "W/m/K", k_l=0.679, k_w=400.0, epsilon=0.6, wick="screen")
    vapor = dict(A_v=math.pi*0.004**2, h_fg=2257e3, rho_v=0.5977)
    sonic = value(HT.heat_pipe_sonic_limit, "W", p_v=101325.0, **vapor)
    # 0.474 rho_v h_fg times a speed close to the vapor's speed of sound, sqrt(p/rho)
    assert sonic/(vapor["A_v"]*vapor["h_fg"]*vapor["rho_v"]) == pytest.approx(0.474*math.sqrt(101325/0.5977))
    entrainment = value(HT.heat_pipe_entrainment_limit, "W", sigma=0.0589, r_hs=9.5e-5, **vapor)
    speed = entrainment/(vapor["A_v"]*vapor["h_fg"]*vapor["rho_v"])
    assert vapor["rho_v"]*speed**2*2*9.5e-5/0.0589 == pytest.approx(1)              # a Weber number of 1
    boiling = lambda r_n: value(HT.heat_pipe_boiling_limit, "W", L_e=0.1, k_eff=1.35, T_v=373.15, sigma=0.0589, h_fg=2257e3,
                                rho_v=0.5977, r_i=0.005, r_v=0.004, r_n=r_n, r_eff=1.27e-4)
    assert boiling(2.5e-7) > boiling(2.5e-6) > 0 and boiling(1.27e-4) == pytest.approx(0, abs=1e-9)
