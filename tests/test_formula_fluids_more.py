"""
Fluid mechanics beyond friction factors: statics, Bernoulli and flow
meters, pipe systems, exact viscous flows, drag and lift, open channels,
compressible flow, porous media and turbomachines. Each against a
conservation law, a published table value, a limit, or the formula it
approximates.
"""

import math

import numpy as np
import pytest
from scipy import integrate, optimize

from kilojoule import Quantity, formulas as F


FL = F.fluids
g = 9.80665


def value(formula, unit="", want=None, **given):
    """The formula's output (or `want`) as a number; a plain number given
    for a symbol with units is taken to be in them"""
    bounds = given.pop("bounds", None)
    for name, number in given.items():
        symbol = formula.symbols.get(name)
        if symbol is not None and symbol.units and not hasattr(number, "to") and not isinstance(number, str):
            given[name] = Quantity(number, symbol.units)
    out = formula.evaluate(want or formula.output, **given, **({} if bounds is None else {"bounds": bounds}))
    return float(out.to(unit).magnitude) if hasattr(out, "to") else float(out)


# ------------------------------------------------------------------ statics

def test_a_gate_feels_the_integral_of_the_pressure_on_it():
    # a vertical rectangular gate 2 m wide from 1 m to 4 m below the surface
    b, top, bottom, rho = 2.0, 1.0, 4.0, 1000.0
    force, _ = integrate.quad(lambda h: rho*g*h*b, top, bottom)
    moment, _ = integrate.quad(lambda h: rho*g*h*b*h, top, bottom)
    A, y_c = b*(bottom - top), (top + bottom)/2
    assert value(FL.hydrostatic_force, "N", rho=rho, h_c=y_c, A=A) == pytest.approx(force)
    assert value(FL.center_of_pressure, "m", y_c=y_c, I_c=b*(bottom - top)**3/12, A=A) == pytest.approx(moment/force)
    assert value(FL.hydrostatic_pressure, "Pa", rho=rho, h=bottom, p_0=0.0) == pytest.approx(rho*g*bottom)
    # a mercury barometer at one standard atmosphere
    assert value(FL.manometer_pressure_difference, "Pa", rho_m=13595.1, h=0.76) == pytest.approx(101325, rel=1e-4)


def test_floating_and_moving_liquids():
    # a rectangular barge 10 by 4 m drawing 1 m, its center of gravity 1.3 m above the keel
    L, W, draft = 10.0, 4.0, 1.0
    assert value(FL.buoyant_force, "N", rho=1000.0, V_d=L*W*draft) == pytest.approx(1000*g*40)
    GM = value(FL.metacentric_height, "m", I_w=L*W**3/12, V_d=L*W*draft, BG=1.3 - draft/2)
    assert GM == pytest.approx(W**2/(12*draft) - 0.8) and GM > 0
    # a tank accelerating at g has its surface at 45 degrees; a spinning one keeps its volume
    assert value(FL.accelerating_free_surface, "deg", a_x=g) == pytest.approx(45)
    R, omega = 0.1, 10.0
    rim = value(FL.rotating_free_surface, "m", omega=omega, r=R)
    volume, _ = integrate.quad(lambda r: 2*math.pi*r*value(FL.rotating_free_surface, "m", omega=omega, r=r), 0, R)
    assert volume == pytest.approx(math.pi*R**2*rim/2)                # half of the cylinder around the paraboloid
    assert value(FL.capillary_rise, "m", sigma=0.0728, rho=998.0, r=Quantity(0.5, "mm"))*998*g == pytest.approx(
        value(FL.young_laplace, "Pa", sigma=0.0728, R=Quantity(0.5, "mm")))


# --------------------------------------------------- Bernoulli, meters, pipes

def test_bernoulli_and_the_meters_built_on_it():
    p_2 = value(FL.bernoulli, "Pa", p_1=200e3, rho=1000.0, V_1=2.0, V_2=8.0, z_2=3.0)
    assert 200e3 + 1000*2**2/2 == pytest.approx(p_2 + 1000*8**2/2 + 1000*g*3)
    # solved the other way round
    assert value(FL.bernoulli, "m/s", want="V_2", p_1=200e3, p_2=p_2, rho=1000.0, V_1=2.0, z_2=3.0, bounds=(0, 100)) == pytest.approx(8.0)
    assert value(FL.pitot_tube, "m/s", p_0=101325 + 0.5*1.2*30**2, p=101325.0, rho=1.2) == pytest.approx(30)
    assert value(FL.torricelli, "m/s", h=5.0) == pytest.approx(math.sqrt(2*g*5))
    # an ideal venturi: Bernoulli and continuity between the pipe and the throat
    D, d, rho, Q = 0.1, 0.05, 1000.0, 0.008
    V_1, V_2 = Q/(math.pi*D**2/4), Q/(math.pi*d**2/4)
    drop = rho*(V_2**2 - V_1**2)/2
    assert value(FL.obstruction_flow_meter, "m^3/s", C_d=1.0, d=d, beta=d/D, Delta_p=drop, rho=rho) == pytest.approx(Q)
    orifice = lambda Re: value(FL.discharge_coefficient, beta=0.5, Re_D=Re, meter="orifice")
    assert 0.60 < orifice(1e7) < orifice(1e5) < orifice(1e4) < 0.66
    assert 0.93 < value(FL.discharge_coefficient, beta=0.5, Re_D=1e5, meter="flow nozzle") < 0.99


def test_a_pipe_systems_energy_balance():
    # pumping water 20 m up through 100 m of 50 mm pipe with fittings
    f, L, D, K, V, rho = 0.02, 100.0, 0.05, 5.0, 2.0, 1000.0
    loss = value(FL.head_loss, "m", f=f, L=L, D=D, K_sum=K, V=V)
    friction = value(FL.darcy_weisbach, "Pa", f=f, rho=rho, u_m=V, L=L, D=D)
    fittings = value(FL.minor_loss, "Pa", K_L=K, rho=rho, V=V)
    assert rho*g*loss == pytest.approx(friction + fittings)
    assert value(FL.equivalent_length, "m", K_L=K, D=D, f=f)*f/D == pytest.approx(K)
    head = value(FL.mechanical_energy_balance, "m", p_1=101325.0, p_2=101325.0, rho=rho, z_2=20.0, h_L=loss)
    assert head == pytest.approx(20 + loss)
    flow = V*math.pi*D**2/4
    power = value(FL.pump_power, "W", rho=rho, Vdot=flow, h_pump=head, eta=0.7)
    assert power*0.7 == pytest.approx(value(FL.pumping_power, "W", Delta_p=rho*g*head, Vdot=flow))
    # fittings: an expansion into a tank loses all the kinetic energy; a contraction from one, 0.42 of it
    assert value(FL.sudden_expansion_loss, d=0.05, D=1e6) == pytest.approx(1) and value(FL.sudden_contraction_loss, d=0.05, D=1e6) == pytest.approx(0.42)
    # Borda-Carnot from the momentum balance: the head lost is (V_1 - V_2)^2/(2 g)
    V_1, ratio = 3.0, (0.05/0.1)**2
    assert value(FL.sudden_expansion_loss, d=0.05, D=0.1)*V_1**2/(2*g) == pytest.approx((V_1 - V_1*ratio)**2/(2*g))


def test_pumps_scale_and_must_not_cavitate():
    laws = lambda quantity, **more: value(FL.pump_affinity_laws, N_1=Quantity(1750, "rpm"), N_2=Quantity(1450, "rpm"), quantity=quantity, **more)
    flow, head, power = laws("flow rate"), laws("head"), laws("power")
    assert power == pytest.approx(flow*head)                          # power goes as flow times head
    assert laws("power", D_ratio=1.1, rho_ratio=0.8) == pytest.approx(0.8*power*1.1**5)
    N_s = value(FL.pump_specific_speed, omega=Quantity(1750, "rpm"), Vdot=0.05, h_pump=30.0)
    assert N_s == pytest.approx(1750*2*math.pi/60*math.sqrt(0.05)/(g*30)**0.75) and 0.3 < N_s < 1.5      # a centrifugal pump
    # the same machine at another speed has the same specific speed
    assert value(FL.pump_specific_speed, omega=Quantity(1450, "rpm"), Vdot=0.05*flow, h_pump=30.0*head) == pytest.approx(N_s)
    npsh = value(FL.npsh_available, "m", p_in=60e3, p_v=2.34e3, rho=998.0, V_in=2.0)
    assert npsh == pytest.approx((60e3 + 998*2**2/2 - 2.34e3)/(998*g))


@pytest.mark.parametrize("Re, roughness", [(4e3, 0.0), (1e5, 0.001), (1e7, 0.0001), (3e5, 0.02)])
def test_churchills_friction_factor_follows_colebrook(Re, roughness):
    colebrook = value(FL.moody_friction_factor, Re_D=Re, epsilon=roughness, D=1.0)
    assert value(FL.churchill_friction_factor, Re_D=Re, e_D=roughness) == pytest.approx(colebrook, rel=0.04)


def test_laminar_friction_water_hammer_and_hazen_williams():
    assert value(FL.churchill_friction_factor, Re_D=500) == pytest.approx(64/500, rel=1e-6)
    # no jump across the transition
    assert value(FL.churchill_friction_factor, Re_D=2299) == pytest.approx(value(FL.churchill_friction_factor, Re_D=2301), rel=0.01)
    rigid = value(FL.pressure_wave_speed, "m/s", K_f=2.2e9, rho=1000.0, D=0.5, E=1e30, t=0.01)
    steel = value(FL.pressure_wave_speed, "m/s", K_f=2.2e9, rho=1000.0, D=0.5, E=200e9, t=0.01)
    assert rigid == pytest.approx(math.sqrt(2.2e9/1000)) and 1000 < steel < rigid
    assert value(FL.water_hammer, "bar", rho=1000.0, a=steel, Delta_V=1.0) == pytest.approx(steel/100)
    # Hazen-Williams against Darcy-Weisbach for water in a new cast iron pipe: the same within 15%
    L, Q, D = 100.0, 0.01, 0.1
    V = Q/(math.pi*D**2/4)
    f = value(FL.moody_friction_factor, Re_D=V*D/1.0e-6, epsilon=0.26e-3, D=D)
    darcy = value(FL.head_loss, "m", f=f, L=L, D=D, V=V)
    assert value(FL.hazen_williams, "m", L=L, Vdot=Q, C_HW=130, D=D) == pytest.approx(darcy, rel=0.15)


def test_exact_viscous_flows_agree_with_one_another():
    dp, mu, L = 1000.0, 1e-3, 1.0
    tube = value(FL.hagen_poiseuille, "m^3/s", D=0.01, Delta_p=dp, mu=mu, L=L)
    # 64/Re in the Darcy-Weisbach equation
    V = tube/(math.pi*0.01**2/4)
    Re = 1000*V*0.01/mu
    assert value(FL.darcy_weisbach, "Pa", f=64/Re, rho=1000.0, u_m=V, L=L, D=0.01) == pytest.approx(dp)
    # an annulus: the velocity profile integrated, from r u'' + u' = -r dp/(mu L) with no slip at both walls
    r_i, r_o = 0.002, 0.005
    profile = integrate.solve_bvp(lambda r, u: np.vstack([u[1], -dp/(mu*L) - u[1]/r]), lambda a, b: np.array([a[0], b[0]]),
                                  np.linspace(r_i, r_o, 81), np.zeros((2, 81)), tol=1e-10)
    through, _ = integrate.quad(lambda r: 2*math.pi*r*float(profile.sol(r)[0]), r_i, r_o)
    assert value(FL.annulus_poiseuille, "m^3/s", Delta_p=dp, mu=mu, L=L, r_o=r_o, r_i=r_i) == pytest.approx(through, rel=1e-6)
    # a thin annulus is nearly a slot
    r_o, gap = 0.1, 0.0005
    slot = value(FL.plane_poiseuille, "m^3/s", b=2*math.pi*(r_o - gap/2), h=gap, Delta_p=dp, mu=mu, L=L)
    assert value(FL.annulus_poiseuille, "m^3/s", Delta_p=dp, mu=mu, L=L, r_o=r_o, r_i=r_o - gap) == pytest.approx(slot, rel=1e-3)
    assert value(FL.couette_shear_stress, "Pa", mu=0.1, V=2.0, h=0.001) == pytest.approx(200)
    # a falling film: the weight of the film is carried by the wall, tau_w = rho g delta, and u_mean = rho g delta^2/(3 mu)
    rho, flow = 1000.0, 0.1
    delta = value(FL.falling_film_thickness, "m", mu=mu, Gamma_f=flow, rho=rho)
    assert rho*(rho*g*delta**2/(3*mu))*delta == pytest.approx(flow)


def test_dimensionless_groups_keep_their_relations():
    rho, V, L, sigma, mu = 1000.0, 2.0, 1e-3, 0.0728, 1e-3
    We = value(FL.weber_number, rho=rho, V=V, L=L, sigma=sigma)
    Ca = value(FL.capillary_number, mu=mu, V=V, sigma=sigma)
    Oh = value(FL.ohnesorge_number, mu=mu, rho=rho, sigma=sigma, L=L)
    Re = rho*V*L/mu
    assert We == pytest.approx(Re*Ca) and Oh == pytest.approx(math.sqrt(We)/Re)
    assert value(FL.froude_number, V=3.0, L=0.5) == pytest.approx(3/math.sqrt(g*0.5))
    assert value(FL.mach_number, V=250.0, c=340.0) == pytest.approx(250/340)
    assert value(FL.strouhal_number, f=40.0, L=0.05, V=10.0) == pytest.approx(0.2)
    assert value(FL.knudsen_number, lambda_mfp=Quantity(68, "nm"), L=Quantity(1, "um")) == pytest.approx(0.068)
    assert value(FL.pressure_coefficient, p=101325 + 0.5*1.2*20**2, p_inf=101325.0, rho=1.2, V=20.0) == pytest.approx(1)      # a stagnation point
    assert value(FL.cavitation_number, p=2340 + 0.5*998*12**2, p_v=2340.0, rho=998.0, V=12.0) == pytest.approx(1)


# ------------------------------------------------------------ external flow

def test_drag_of_spheres_cylinders_and_bluff_bodies():
    sphere = lambda Re: value(FL.sphere_drag_coefficient, Re_D=Re)
    assert sphere(0.01) == pytest.approx(24/0.01, rel=0.01)                    # Stokes
    assert sphere(100) == pytest.approx(1.09, abs=0.03) and 0.38 < sphere(1e4) < 0.48 and 0.42 < sphere(1e5) < 0.52
    assert value(FL.cylinder_drag_coefficient, Re_D=1e4) == pytest.approx(1.02, abs=0.01)
    shapes = {shape: value(FL.bluff_body_drag_coefficient, shape=shape) for shape in FL.bluff_body_drag_coefficient.options["shape"]}
    assert len(shapes) == 10 and max(shapes.values()) == 2.3 and min(shapes.values()) == 0.38
    assert shapes["hollow hemisphere, open side upstream"] > 3*shapes["hollow hemisphere, open side downstream"]      # why a cup anemometer turns


def test_a_falling_sphere_balances_its_weight():
    D, rho_p, rho, mu = 1e-3, 2500.0, 1000.0, 1e-3
    # weight less buoyancy against the drag, with the drag coefficient at the speed found
    speed = optimize.brentq(lambda V: value(FL.terminal_velocity, "m/s", D=D, rho_p=rho_p, rho=rho,
                                            C_D=value(FL.sphere_drag_coefficient, Re_D=rho*V*D/mu)) - V, 1e-4, 2)
    C_D = value(FL.sphere_drag_coefficient, Re_D=rho*speed*D/mu)
    drag = C_D*math.pi*D**2/4*rho*speed**2/2
    assert drag == pytest.approx(math.pi*D**3/6*(rho_p - rho)*g, rel=1e-6)
    assert 0.1 < speed < 0.2
    # a fine particle: Stokes's drag, 3 pi mu D V
    small = 50e-6
    slow = value(FL.stokes_settling_velocity, "m/s", rho_p=rho_p, rho=rho, D=small, mu=mu)
    assert 3*math.pi*mu*small*slow == pytest.approx(math.pi*small**3/6*(rho_p - rho)*g) and rho*slow*small/mu < 0.5


def test_wings_vortices_and_jets():
    flat = value(FL.airfoil_lift_coefficient, alpha=Quantity(5, "deg"), wing="infinite span")
    assert flat == pytest.approx(2*math.pi*math.radians(5))
    finite = value(FL.airfoil_lift_coefficient, alpha=Quantity(5, "deg"), alpha_0=Quantity(-2, "deg"), AR=8, wing="finite span")
    assert finite == pytest.approx(2*math.pi*math.radians(7)/1.25)
    assert value(FL.induced_drag_coefficient, C_L=finite, AR=8) == pytest.approx(finite**2/(math.pi*8))
    lift = value(FL.lift_coefficient, F_L=5000.0, A_p=16.0, rho=1.2, V=50.0)
    assert lift*16*1.2*50**2/2 == pytest.approx(5000)
    f = value(FL.cylinder_vortex_shedding, "Hz", Re_D=1e4, V=10.0, D=0.05)
    assert value(FL.strouhal_number, f=f, L=0.05, V=10.0) == pytest.approx(0.198*(1 - 19.7/1e4))
    rough = lambda which: value(FL.rough_plate_friction, x=2.0, epsilon=Quantity(0.5, "mm"), value=which)
    assert 0.004 < rough("local") < rough("average") < 0.01
    jet = lambda theta: value(FL.jet_force_on_vane, "N", rho=1000.0, A=1e-3, V=20.0, theta=Quantity(theta, "deg"))
    assert jet(180) == pytest.approx(2*jet(90)) and jet(90) == pytest.approx(1000*1e-3*20*20) and jet(0) == pytest.approx(0, abs=1e-9)


# ------------------------------------------------------------ open channels

def test_open_channel_flow():
    # a rectangular concrete channel 2 m wide running 1 m deep on a slope of 0.001
    b, y, n, slope = 2.0, 1.0, 0.013, 0.001
    R_h = value(FL.hydraulic_radius, "m", A=b*y, P_w=b + 2*y)
    V = value(FL.manning, "m/s", n=n, R_h=R_h, S_0=slope)
    assert V == pytest.approx(R_h**(2/3)*math.sqrt(slope)/n) and 1.0 < V < 2.0
    q = V*y
    critical = value(FL.critical_depth, "m", q=q)
    # at the critical depth the Froude number is 1 and the specific energy is least, 1.5 y_c
    assert value(FL.froude_number, V=q/critical, L=critical) == pytest.approx(1)
    energy = lambda depth: value(FL.specific_energy, "m", y=depth, q=q)
    assert energy(critical) == pytest.approx(1.5*critical)
    assert energy(critical) < min(energy(0.95*critical), energy(1.05*critical))
    assert y > critical                                             # this flow is subcritical


def test_a_hydraulic_jump_conserves_momentum_and_loses_energy():
    y_1, Fr = 0.3, 4.0
    q = Fr*math.sqrt(g*y_1)*y_1
    y_2 = value(FL.hydraulic_jump, "m", y_1=y_1, Fr_1=Fr)
    momentum = lambda y: q**2/(g*y) + y**2/2                        # the specific force per width
    assert momentum(y_1) == pytest.approx(momentum(y_2))
    lost = value(FL.hydraulic_jump_head_loss, "m", y_1=y_1, y_2=y_2)
    assert lost == pytest.approx(value(FL.specific_energy, "m", y=y_1, q=q) - value(FL.specific_energy, "m", y=y_2, q=q))
    assert lost > 0 and value(FL.froude_number, V=q/y_2, L=y_2) < 1
    assert value(FL.hydraulic_jump, "m", y_1=y_1, Fr_1=1.0) == pytest.approx(y_1)        # no jump at Froude number 1


def test_weirs_and_gates():
    weir = lambda kind, **more: value(FL.weir_flow_rate, "m^3/s", H=0.3, weir=kind, **more)
    sharp = weir("sharp-crested rectangular", b=2.0, P_w=1.0)
    assert sharp == pytest.approx((0.598 + 0.0897*0.3)*2/3*math.sqrt(2*g)*2*0.3**1.5)
    # over a broad crest the flow is critical with a specific energy of H
    broad = weir("broad-crested", b=2.0)
    assert value(FL.critical_depth, "m", q=broad/2.0) == pytest.approx(2*0.3/3)
    assert weir("V-notch", theta=Quantity(60, "deg")) == pytest.approx(weir("V-notch")*math.tan(math.radians(30)))
    # under a gate: Bernoulli between the upstream depth and the contracted jet, 0.61 of the opening
    b, a, y_1 = 3.0, 0.2, 2.0
    Q = value(FL.sluice_gate_flow_rate, "m^3/s", b=b, a=a, y_1=y_1)
    y_2 = 0.61*a
    assert y_1 + (Q/(b*y_1))**2/(2*g) == pytest.approx(y_2 + (Q/(b*y_2))**2/(2*g), rel=2e-3)


# ---------------------------------------------------------- compressible flow

def test_isentropic_flow_matches_the_gas_tables():
    ratio = lambda prop, Ma: value(FL.isentropic_flow_ratio, Ma=Ma, gamma=1.4, property=prop)
    # NACA Report 1135, Table II, at Mach 2: p/p_0 = 0.1278, rho/rho_0 = 0.2300, T/T_0 = 0.5556, A/A* = 1.688
    assert (1/ratio("pressure", 2), 1/ratio("density", 2), 1/ratio("temperature", 2)) == pytest.approx((0.1278, 0.2300, 0.5556), abs=5e-5)
    assert value(FL.area_mach_ratio, Ma=2, gamma=1.4) == pytest.approx(1.6875)
    assert value(FL.area_mach_ratio, Ma=1, gamma=1.4) == pytest.approx(1)
    assert value(FL.critical_pressure_ratio, gamma=1.4) == pytest.approx(1/ratio("pressure", 1)) == pytest.approx(0.5283, abs=5e-5)
    low, high = value(FL.nozzle_mach_subsonic, A_ratio=1.6875, gamma=1.4), value(FL.nozzle_mach_supersonic, A_ratio=1.6875, gamma=1.4)
    assert high == pytest.approx(2.0) and low == pytest.approx(0.3722, abs=2e-4)
    assert value(FL.speed_of_sound, "m/s", gamma=1.4, R_gas=287.05, T=288.15) == pytest.approx(340.3, abs=0.1)


def test_a_choked_nozzle_passes_what_its_throat_allows():
    A, p_0, T_0, gamma, R = 1e-4, 500e3, 300.0, 1.4, 287.05
    flow = value(FL.choked_mass_flow, "kg/s", A_t=A, p_0=p_0, T_0=T_0, gamma=gamma, R_gas=R)
    # rho* c* A at the sonic throat, from the isentropic ratios at Mach 1
    T = T_0/value(FL.isentropic_flow_ratio, Ma=1, gamma=gamma, property="temperature")
    rho = p_0/(R*T_0)/value(FL.isentropic_flow_ratio, Ma=1, gamma=gamma, property="density")
    assert flow == pytest.approx(rho*value(FL.speed_of_sound, "m/s", gamma=gamma, R_gas=R, T=T)*A)
    assert flow == pytest.approx(0.0404*A*p_0/math.sqrt(T_0), rel=2e-3)                       # the rule for air


@pytest.mark.parametrize("Ma_1, gamma", [(2.0, 1.4), (1.2, 1.4), (5.0, 1.4), (3.0, 1.67)])
def test_a_normal_shock_conserves_mass_momentum_and_energy(Ma_1, gamma):
    get = lambda prop: value(FL.normal_shock, Ma_1=Ma_1, gamma=gamma, property=prop)
    Ma_2, p, rho, T, p_0 = (get(n) for n in ("Mach number behind", "pressure", "density", "temperature", "stagnation pressure"))
    # with p_1 = rho_1 = T_1 = 1 and velocities in units of sqrt(gamma R T_1)
    V_1, V_2 = Ma_1, Ma_2*math.sqrt(T)
    assert rho*V_2 == pytest.approx(V_1)                                                      # mass
    assert p + gamma*rho*V_2**2 == pytest.approx(1 + gamma*V_1**2)                            # momentum
    assert T*(1 + (gamma - 1)/2*Ma_2**2) == pytest.approx(1 + (gamma - 1)/2*Ma_1**2)          # energy: the same T_0
    assert p == pytest.approx(rho*T) and Ma_2 < 1 < Ma_1
    stagnation = lambda Ma: value(FL.isentropic_flow_ratio, Ma=Ma, gamma=gamma, property="pressure")
    assert p_0 == pytest.approx(p*stagnation(Ma_2)/stagnation(Ma_1)) and p_0 < 1              # entropy rises


def test_shock_and_expansion_tables():
    get = lambda prop: value(FL.normal_shock, Ma_1=2, gamma=1.4, property=prop)
    # NACA Report 1135, Table II, at Mach 2: Ma_2 = 0.5774, p_2/p_1 = 4.500, rho_2/rho_1 = 2.667, T_2/T_1 = 1.688, p_02/p_01 = 0.7209
    found = [get(n) for n in ("Mach number behind", "pressure", "density", "temperature", "stagnation pressure")]
    assert found == pytest.approx([0.5774, 4.5, 2.6667, 1.6875, 0.7209], abs=5e-5)
    assert value(FL.prandtl_meyer_angle, "deg", Ma=2, gamma=1.4) == pytest.approx(26.38, abs=0.005)
    assert value(FL.prandtl_meyer_angle, "deg", Ma=1e6, gamma=1.4) == pytest.approx(130.45, abs=0.01)
    # an oblique shock: a 10 degree wedge at Mach 2 has a weak shock at 39.31 degrees
    deflection = lambda beta: value(FL.oblique_shock_deflection, "deg", beta=Quantity(beta, "deg"), Ma_1=2, gamma=1.4)
    assert deflection(39.31) == pytest.approx(10.0, abs=0.01)
    assert deflection(30.0) == pytest.approx(0, abs=1e-9) and deflection(90.0) == pytest.approx(0, abs=1e-9)     # a Mach wave; a normal shock
    # Fanno and Rayleigh flow at Mach 0.5 and 2, as tabulated for gamma = 1.4
    assert value(FL.fanno_length, Ma=0.5, gamma=1.4) == pytest.approx(1.0691, abs=5e-5)
    assert value(FL.fanno_length, Ma=2, gamma=1.4) == pytest.approx(0.3050, abs=5e-5)
    assert value(FL.fanno_length, Ma=1, gamma=1.4) == pytest.approx(0, abs=1e-12)
    assert value(FL.rayleigh_stagnation_temperature, Ma=0.5, gamma=1.4) == pytest.approx(0.6914, abs=5e-5)
    assert value(FL.rayleigh_stagnation_temperature, Ma=2, gamma=1.4) == pytest.approx(0.7934, abs=5e-5)


# ------------------------------------------------- porous media, turbomachines

def test_packed_and_fluidized_beds():
    bed = dict(mu=1.8e-5, rho=1.2, epsilon=0.4, d_p=Quantity(0.5, "mm"))
    drop = lambda V: value(FL.ergun, "Pa", L=1.0, V=V, **bed)
    # slow flow: Darcy's law with the Blake-Kozeny permeability, 180/150 of Kozeny and Carman's
    K = value(FL.kozeny_carman, "m^2", epsilon=0.4, d_p=Quantity(0.5, "mm"))*180/150
    assert value(FL.darcy_law, "m/s", K=K, Delta_p=drop(1e-6), mu=1.8e-5, L=1.0) == pytest.approx(1e-6, rel=1e-4)
    assert drop(1e4)/drop(5e3) == pytest.approx(4, rel=1e-3)                                   # fast flow: as V squared
    # at minimum fluidization the pressure drop carries the bed's weight, for the void fraction Wen and Yu fitted (about 0.4 to 0.5)
    V_mf = value(FL.minimum_fluidization_velocity, "m/s", mu=1.8e-5, rho=1.2, d_p=Quantity(0.5, "mm"), rho_p=2500.0)
    weight = lambda epsilon: (1 - epsilon)*(2500 - 1.2)*g
    balance = optimize.brentq(lambda e: value(FL.ergun, "Pa", L=1.0, V=V_mf, mu=1.8e-5, rho=1.2, epsilon=e, d_p=Quantity(0.5, "mm")) - weight(e), 0.3, 0.7)
    assert 0.38 < balance < 0.5
    assert value(FL.archimedes_number, L=Quantity(0.5, "mm"), rho=1.2, rho_p=2500.0, mu=1.8e-5) == pytest.approx(g*(0.5e-3)**3*1.2*(2500 - 1.2)/(1.8e-5)**2)


def test_turbomachines():
    head = value(FL.euler_turbomachine_head, "m", U_2=30.0, V_t2=20.0)
    assert head*g == pytest.approx(600)
    betz = value(FL.wind_turbine_power, "W", rho=1.225, A=5000.0, V=10.0)
    # the actuator disk: the most power is taken when the air slows to a third of the wind speed far behind
    def taken(a):                                                   # a: the fraction of the wind speed lost at the disk
        return 2*1.225*5000.0*10**3*a*(1 - a)**2
    best = optimize.minimize_scalar(lambda a: -taken(a), bounds=(0, 0.5), method="bounded", options={"xatol": 1e-10})
    assert best.x == pytest.approx(1/3, abs=1e-6) and betz == pytest.approx(-best.fun, rel=1e-9)
    assert value(FL.wind_turbine_power, "W", C_P=0.45, rho=1.225, A=5000.0, V=20.0) == pytest.approx(8*0.45/(16/27)*betz)


# ------------------------------------------------------ standard atmosphere

def test_the_standard_atmosphere_is_hydrostatic_through_its_layers():
    T = lambda h: value(FL.standard_atmosphere_temperature, "K", h=h)
    p = lambda h: value(FL.standard_atmosphere_pressure, "Pa", h=h)
    assert (T(0.0), T(11e3), T(15e3), T(20e3), T(32e3), T(47e3)) == pytest.approx((288.15, 216.65, 216.65, 216.65, 228.65, 270.65))
    # U.S. Standard Atmosphere, 1976, Table I: 54 020 Pa at 5 km, 22 632 Pa at 11 km, 5474.9 Pa at 20 km, 868.02 Pa at 32 km
    assert (p(0.0), p(5e3), p(11e3), p(20e3), p(32e3)) == pytest.approx((101325, 54020, 22632, 5474.9, 868.02), rel=2e-5)
    assert p(0.0)/(287.053*T(0.0)) == pytest.approx(1.225, abs=5e-4)
    # dp/dh = -rho g, with the standard's own gas constant and molar mass, integrated from sea level
    lapse = 9.80665*0.0289644/8.31432
    solved = integrate.solve_ivp(lambda h, y: [-y[0]*lapse/T(h)], [0, 47e3], [101325.0], rtol=1e-10, atol=1e-8,
                                 t_eval=[5e3, 11e3, 15e3, 25e3, 40e3, 47e3], max_step=250.0)
    for h, expected in zip(solved.t, solved.y[0]):
        assert p(h) == pytest.approx(expected, rel=1e-5)
    # no steps where the layers meet
    for edge in (11e3, 20e3, 32e3):
        assert p(edge - 1e-6) == pytest.approx(p(edge + 1e-6), rel=1e-7) and T(edge - 1e-6) == pytest.approx(T(edge + 1e-6), abs=1e-6)
    assert value(FL.speed_of_sound, "m/s", gamma=1.4, R_gas=287.053, T=T(11e3)) == pytest.approx(295.07, abs=0.02)
