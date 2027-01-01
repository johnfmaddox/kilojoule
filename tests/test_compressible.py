"""
kj.compressible: a state of a gas flow, shocks, an expansion fan, a cone,
a nozzle at any back pressure, and ducts with friction and with heating.

Each is checked against the balances it must satisfy (mass, momentum and
energy across a shock; the same flow at a nozzle's throat and exit), the
same thing worked another way (a differential equation integrated, a root
found by another route), published table values, and the formula
library's own entries.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import integrate, optimize  # noqa: E402

import kilojoule as kj  # noqa: E402
from kilojoule import Quantity  # noqa: E402
from kilojoule import formulas as F  # noqa: E402
from kilojoule._uncertainty import _core as uncertainty  # noqa: E402
from kilojoule.compressible import Cone, Expansion, Fanno, Flow, NormalShock, Nozzle, ObliqueShock, Rayleigh  # noqa: E402
from kilojoule.formulas import _compressible as core  # noqa: E402

AIR = kj.idealgas.Properties("Air")
G, R = 1.4, Quantity(287.05, "J/kg/K")


def SI(value, units=""):
    return float(value.to(units).magnitude) if hasattr(value, "to") else float(value)


def closed(figure_or_axes):
    axes = figure_or_axes[0] if isinstance(figure_or_axes, (list, tuple, np.ndarray)) else figure_or_axes
    plt.close(axes.figure)


# --------------------------------------------------------------------- flow

def test_a_state_and_its_stagnation_values():
    flow = Flow(G, Ma=2.0, T=Quantity(220, "K"), p=Quantity(30, "kPa"), R=R)
    assert SI(flow.T_0, "K") == pytest.approx(220*1.8) and SI(flow.p_0, "kPa") == pytest.approx(30*7.8244, rel=1e-4)
    assert SI(flow.V, "m/s") == pytest.approx(2*math.sqrt(1.4*287.05*220)) and SI(flow.mach_angle, "deg") == pytest.approx(30)
    assert SI(flow.A_ratio) == pytest.approx(1.6875)
    # the energy balance, which the stagnation temperature is
    assert SI(flow.T_0, "K") == pytest.approx(SI(F.stagnation_temperature(T=flow.T, V=flow.V, c_p=1.4*R/0.4), "K"))
    # the same Mach number from a velocity, from two pressures and from two temperatures
    assert SI(Flow(G, V=flow.V, T=flow.T, R=R).Ma) == pytest.approx(2.0)
    assert SI(Flow(G, p=flow.p, p_0=flow.p_0).Ma) == pytest.approx(2.0)
    assert SI(Flow(G, T=flow.T, T_0=flow.T_0).Ma) == pytest.approx(2.0)
    slow = flow.at(A_ratio=flow.A_ratio, supersonic=False)
    assert SI(slow.Ma) == pytest.approx(core.mach_from_area(1.6875, G, False)) and SI(slow.T_0, "K") == pytest.approx(396.0)
    with pytest.raises(AttributeError, match="subsonic"):
        slow.mach_angle
    with pytest.raises(AttributeError, match="gas constant"):
        Flow(G, Ma=2.0, T=Quantity(220, "K")).V
    # a property object gives its own ratio of specific heats and gas constant
    air = Flow(AIR, Ma=0.5, T=Quantity(300, "K"), p=Quantity(100, "kPa"))
    assert SI(air.c, "m/s") == pytest.approx(SI(AIR.speed_of_sound(T=Quantity(300, "K")), "m/s"), rel=1e-6)
    steps = air.steps()
    assert "kinetic energy" in steps.markdown() and SI(steps.values["T_0"], "K") == pytest.approx(SI(air.T_0, "K"))


# ------------------------------------------------------------------- shocks

def test_a_normal_shock_keeps_mass_momentum_and_energy():
    shock = NormalShock(G, Ma=2.3, T=Quantity(300, "K"), p=Quantity(100, "kPa"), R=R)
    rho_1, rho_2, V_1, V_2 = (SI(value, units) for value, units in (
        (shock.rho_1, "kg/m^3"), (shock.rho_2, "kg/m^3"), (shock.V_1, "m/s"), (shock.V_2, "m/s")))
    p_1, p_2, c_p = SI(shock.p_1, "Pa"), SI(shock.p_2, "Pa"), 1.4*287.05/0.4
    assert rho_1*V_1 == pytest.approx(rho_2*V_2)
    assert p_1 + rho_1*V_1**2 == pytest.approx(p_2 + rho_2*V_2**2)
    assert c_p*300 + V_1**2/2 == pytest.approx(c_p*SI(shock.T_2, "K") + V_2**2/2)
    # the library's three balances say the same
    assert SI(F.shock_mass_balance(rho_1=shock.rho_1, V_1=shock.V_1, V_2=shock.V_2), "kg/m^3") == pytest.approx(rho_2)
    assert SI(F.shock_momentum_balance(p_1=shock.p_1, rho_1=shock.rho_1, V_1=shock.V_1, rho_2=shock.rho_2,
                                       V_2=shock.V_2), "Pa") == pytest.approx(p_2)
    # the entropy rises by what the stagnation pressure loses
    assert SI(shock.entropy_rise, "J/kg/K") == pytest.approx(-287.05*math.log(SI(shock.p_0_ratio)))
    assert SI(shock.entropy_rise, "J/kg/K") == pytest.approx(
        c_p*math.log(SI(shock.T_ratio)) - 287.05*math.log(SI(shock.p_ratio)))
    assert SI(shock.pitot_ratio) == pytest.approx(SI(F.rayleigh_pitot(Ma_1=2.3, gamma=G)))
    table = NormalShock(G, Ma=2.0)
    assert [SI(table.Ma_2), SI(table.p_ratio), SI(table.rho_ratio), SI(table.T_ratio), SI(table.p_0_ratio)] == pytest.approx(
        [0.57735, 4.5, 2.66667, 1.6875, 0.72087], rel=1e-5)
    with pytest.raises(ValueError, match="supersonic"):
        NormalShock(G, Ma=0.8)
    steps = shock.steps()
    assert "Mass, momentum and energy" in steps.markdown()
    assert SI(steps.values["p_2"], "kPa") == pytest.approx(SI(shock.p_2, "kPa")) and SI(steps.values["Delta_s"], "J/kg/K") == \
        pytest.approx(SI(shock.entropy_rise, "J/kg/K"))
    closed(shock.plot())


def test_an_oblique_shock_turns_the_flow_and_keeps_the_velocity_along_it():
    shock = ObliqueShock(G, Ma=2.0, theta=Quantity(10, "deg"), T=Quantity(300, "K"), p=Quantity(100, "kPa"), R=R)
    beta, theta = SI(shock.beta, "rad"), SI(shock.theta, "rad")
    assert SI(shock.beta, "deg") == pytest.approx(39.3139, abs=1e-4)
    assert SI(shock.V_1, "m/s")*math.cos(beta) == pytest.approx(SI(shock.V_2, "m/s")*math.cos(beta - theta))
    assert SI(shock.p_ratio) == pytest.approx(core.shock_pressure(2*math.sin(beta), G))
    # the closed form of the library, the weak shock and the strong one
    for strong in (False, True):
        angle = F.oblique_shock_angle(theta=Quantity(10, "deg"), Ma_1=2.0, gamma=G, shock="strong" if strong else "weak")
        again = ObliqueShock(G, Ma=2.0, theta=Quantity(10, "deg"), strong=strong)
        assert SI(angle, "deg") == pytest.approx(SI(again.beta, "deg"))
        assert SI(F.oblique_shock_deflection(beta=again.beta, Ma_1=2.0, gamma=G), "deg") == pytest.approx(10.0)
    assert SI(shock.theta_max, "deg") == pytest.approx(SI(F.oblique_shock_maximum_deflection(Ma_1=2.0, gamma=G), "deg"))
    most = optimize.minimize_scalar(lambda angle: -core.deflection(2.0, angle, G), bounds=(math.pi/6, math.pi/2),
                                    method="bounded", options={"xatol": 1e-12})
    assert SI(shock.theta_max, "rad") == pytest.approx(-most.fun)
    assert SI(ObliqueShock(G, Ma=2.0, beta=shock.beta).theta, "deg") == pytest.approx(10.0)
    with pytest.raises(ValueError, match="stands off the body"):
        ObliqueShock(G, Ma=2.0, theta=Quantity(30, "deg"))
    steps = shock.steps()
    steps.markdown()
    assert SI(steps.values["Ma_2"]) == pytest.approx(SI(shock.Ma_2)) and SI(steps.values["beta"], "deg") == pytest.approx(39.3139, abs=1e-4)
    closed(shock.plot())
    closed(shock.plot(chart=True))


def test_an_expansion_loses_nothing():
    fan = Expansion(G, Ma=2.0, theta=Quantity(15, "deg"), T=Quantity(300, "K"), p=Quantity(100, "kPa"), R=R)
    assert SI(fan.nu_2, "deg") == pytest.approx(SI(F.prandtl_meyer_angle(Ma=2.0, gamma=G), "deg") + 15)
    assert SI(fan.p_0_ratio) == 1 and SI(fan.p_02, "kPa") == pytest.approx(SI(fan.p_01, "kPa"))
    assert SI(fan.p_ratio) == pytest.approx(core.pressure_ratio(2.0, G)/core.pressure_ratio(SI(fan.Ma_2), G))
    assert SI(fan.mu_2, "deg") == pytest.approx(math.degrees(math.asin(1/SI(fan.Ma_2))))
    # the same fan by the Mach number behind it, and by its pressure ratio
    assert SI(Expansion(G, Ma=2.0, Ma_2=fan.Ma_2).theta, "deg") == pytest.approx(15.0)
    assert SI(Expansion(G, Ma=2.0, p_ratio=fan.p_ratio).theta, "deg") == pytest.approx(15.0)
    with pytest.raises(ValueError, match="can't turn that far"):
        Expansion(G, Ma=2.0, theta=Quantity(120, "deg"))
    steps = fan.steps()
    steps.markdown()
    assert SI(steps.values["Ma_2"]) == pytest.approx(SI(fan.Ma_2), rel=1e-6)
    closed(fan.plot())


def test_a_cone_s_shock_is_weaker_than_a_wedge_s():
    cone = Cone(G, Ma=2.0, theta_c=Quantity(10, "deg"), p=Quantity(100, "kPa"))
    assert SI(cone.beta, "deg") == pytest.approx(31.2, abs=0.05) and SI(cone.theta_max, "deg") == pytest.approx(40.7, abs=0.05)
    assert SI(cone.beta, "deg") < SI(ObliqueShock(G, Ma=2.0, theta=Quantity(10, "deg")).beta, "deg")
    assert SI(cone.theta_shock, "deg") < 10 and SI(cone.Ma_surface) < SI(cone.Ma_2) < 2
    assert SI(cone.beta, "deg") == pytest.approx(SI(F.cone_shock_angle(Ma_1=2.0, theta_c=Quantity(10, "deg"), gamma=G), "deg"))
    assert SI(cone.Ma_surface) == pytest.approx(float(F.cone_surface_mach(Ma_1=2.0, theta_c=Quantity(10, "deg"), gamma=G)))
    assert SI(cone.p_surface, "kPa") == pytest.approx(100*SI(cone.p_surface_ratio))
    with pytest.raises(ValueError, match="no attached shock"):
        Cone(G, Ma=2.0, theta_c=Quantity(45, "deg"))
    steps = cone.steps()
    assert "Taylor-Maccoll" in steps.markdown() and SI(steps.values["p_surface_ratio"]) == pytest.approx(SI(cone.p_surface_ratio))


# ------------------------------------------------------------------- nozzle

def nozzle(p_back, **more):
    given = dict(T_0=Quantity(300, "K"), p_0=Quantity(500, "kPa"), A_throat=Quantity(10, "cm^2"), A_exit=Quantity(30, "cm^2"),
                 R=R)
    given.update(more)
    return Nozzle(G, p_back=Quantity(p_back, "kPa"), **given)


def test_a_nozzle_at_every_back_pressure():
    regimes = {495: "subsonic", 400: "shock in the nozzle", 100: "overexpanded", 10: "underexpanded"}
    choked = 1e-3*5e5*math.sqrt(1.4/(287.05*300))*(2/2.4)**3
    for back, regime in regimes.items():
        found = nozzle(back)
        assert found.regime == regime
        # what flows through the exit is what flows through the throat
        exit_flow = SI(F.nozzle_mass_flow(A=Quantity(30, "cm^2"), Ma=found.Ma_exit, p_0=Quantity(500, "kPa")*found.p_0_exit_ratio
                                          if regime == "shock in the nozzle" else Quantity(500, "kPa"),
                                          T_0=Quantity(300, "K"), gamma=G, R_gas=R), "kg/s")
        assert SI(found.m_dot, "kg/s") == pytest.approx(exit_flow)
        assert (SI(found.m_dot, "kg/s") == pytest.approx(choked)) == found.choked
    top = nozzle(495)
    assert not top.choked and SI(top.Ma_throat) < 1 and SI(top.p_exit, "kPa") == pytest.approx(495)
    design = nozzle(SI(top.p_design, "kPa"))
    assert design.regime == "design" and SI(design.jet_turn, "deg") == 0
    assert SI(design.thrust, "N") == pytest.approx(SI(design.m_dot, "kg/s")*SI(design.V_exit, "m/s"))
    assert SI(nozzle(10).jet_turn, "deg") > 0 > SI(nozzle(100).jet_turn, "deg")
    assert SI(top.p_first, "kPa") > SI(top.p_second, "kPa") > SI(top.p_design, "kPa")
    with pytest.raises(ValueError, match="nothing flows"):
        nozzle(500)
    with pytest.raises(AttributeError, match="no shock"):
        top.A_shock


def test_a_shock_stands_in_a_nozzle_where_the_back_pressure_puts_it():
    found = nozzle(250)

    def exit_pressure(area):
        """The exit's pressure with a shock where the nozzle's area is `area` throats"""
        ahead = core.mach_from_area(area, G, True)
        loss = core.shock_stagnation_pressure(ahead, G)
        leaving = core.mach_from_area(3.0*loss, G, False)        # the sonic area grows as the stagnation pressure falls
        return 500*loss/core.pressure_ratio(leaving, G)

    where = optimize.brentq(lambda area: exit_pressure(area) - 250, 1.0001, 2.9999)
    assert SI(found.A_shock, "cm^2") == pytest.approx(10*where, rel=1e-9)
    assert SI(found.Ma_exit) == pytest.approx(float(F.nozzle_exit_mach_behind_shock(
        p_b=Quantity(250, "kPa"), A_e=Quantity(30, "cm^2"), p_0=Quantity(500, "kPa"), A_t=Quantity(10, "cm^2"), gamma=G)))
    assert SI(found.Ma_shock_2) == pytest.approx(core.shock_mach(SI(found.Ma_shock_1), G))
    # at the two ends of the range the shock is at the throat and at the exit
    assert SI(nozzle(SI(found.p_first, "kPa") - 1e-6).A_shock, "cm^2") == pytest.approx(10.0, rel=1e-3)
    assert SI(nozzle(SI(found.p_second, "kPa") + 1e-6).A_shock, "cm^2") == pytest.approx(30.0, rel=1e-6)
    steps = found.steps()
    assert "shock stands" in steps.markdown()
    assert SI(steps.values["A_s"], "cm^2") == pytest.approx(SI(found.A_shock, "cm^2"), rel=1e-6)
    assert SI(steps.values["m_dot"], "kg/s") == pytest.approx(SI(found.m_dot, "kg/s"))
    assert SI(steps.values["F"], "N") == pytest.approx(SI(found.thrust, "N"), rel=1e-6)
    closed(found.plot())
    closed(found.plot(x=np.array([0.0, 0.1, 0.2, 0.6]), A=np.array([25.0, 10.0, 15.0, 30.0])))


def test_a_nozzle_that_only_converges_chokes_at_the_critical_pressure():
    low = nozzle(100, A_exit=None)
    assert low.regime == "choked" and low.converging and SI(low.Ma_exit) == 1
    assert SI(low.p_exit, "kPa") == pytest.approx(500*SI(F.critical_pressure_ratio(gamma=G)))
    assert SI(low.m_dot, "kg/s") == pytest.approx(SI(F.choked_mass_flow(
        A_t=Quantity(10, "cm^2"), p_0=Quantity(500, "kPa"), T_0=Quantity(300, "K"), gamma=G, R_gas=R), "kg/s"))
    high = nozzle(400, A_exit=None)
    assert high.regime == "subsonic" and SI(high.Ma_exit) == pytest.approx(core.mach_from_pressure_ratio(1.25, G))
    for found in (low, high):
        steps = found.steps()
        steps.markdown()
        assert SI(steps.values["m_dot"], "kg/s") == pytest.approx(SI(found.m_dot, "kg/s"))
    closed(low.plot())


# -------------------------------------------------------------------- ducts

def test_friction_takes_a_duct_s_flow_toward_mach_1():
    pipe = Fanno(G, Ma=0.3, T=Quantity(300, "K"), p=Quantity(200, "kPa"), f=0.02, L=Quantity(10, "m"), D=Quantity(5, "cm"), R=R)

    # the Mach number along the duct, from the momentum balance of a slice of it
    def slope(_, square):
        return 1.4*square**2*(1 + 0.2*square)/(1 - square)*0.02/0.05

    along = integrate.solve_ivp(slope, (0, 10), [0.09], rtol=1e-10, atol=1e-12)
    assert SI(pipe.Ma_2) == pytest.approx(math.sqrt(along.y[0, -1]), rel=1e-6)
    # the same mass flows and the same stagnation temperature at both ends
    assert SI(pipe.p_2, "Pa")*SI(pipe.V_2, "m/s")/SI(pipe.T_2, "K") == pytest.approx(2e5*SI(pipe.V_1, "m/s")/300)
    assert SI(pipe.T_02, "K") == pytest.approx(SI(pipe.T_01, "K"))
    assert SI(pipe.p_ratio) == pytest.approx(float(F.fanno_flow_ratio(Ma=pipe.Ma_2, gamma=G, property="pressure"))
                                             / float(F.fanno_flow_ratio(Ma=0.3, gamma=G, property="pressure")))
    assert SI(pipe.L_star, "m") == pytest.approx(float(F.fanno_length(Ma=0.3, gamma=G))*0.05/0.02)
    with pytest.raises(ValueError, match="can't enter it"):
        Fanno(G, Ma=0.5, f=0.02, L=Quantity(10, "m"), D=Quantity(5, "cm"))
    most = Fanno(G, choked=True, f=0.02, L=Quantity(10, "m"), D=Quantity(5, "cm"))
    assert most.choked and float(F.fanno_length(Ma=most.Ma_1, gamma=G)) == pytest.approx(4.0)
    for found in (pipe, most):
        steps = found.steps()
        steps.markdown()
        assert SI(steps.values["Ma_2"] if found is pipe else steps.values["Ma_1"]) == pytest.approx(
            SI(found.Ma_2 if found is pipe else found.Ma_1), rel=1e-6)
    closed(pipe.plot())


def test_a_supersonic_duct_too_long_gets_a_shock():
    duct = Fanno(G, Ma=3.0, T=Quantity(300, "K"), p=Quantity(50, "kPa"), f=0.02, L=Quantity(2.0, "m"), D=Quantity(5, "cm"), R=R)
    assert duct.choked and SI(duct.L_star, "m") < 2.0 and 0 < SI(duct.x_shock, "m") < SI(duct.L_star, "m")
    # the friction lengths ahead of the shock and behind it add up to the duct's
    ahead = core.fanno_length(3.0, G) - core.fanno_length(SI(duct.Ma_shock_1), G)
    assert ahead + core.fanno_length(SI(duct.Ma_shock_2), G) == pytest.approx(0.02*2.0/0.05)
    assert SI(duct.Ma_shock_2) == pytest.approx(core.shock_mach(SI(duct.Ma_shock_1), G))
    assert SI(duct.T_02, "K") == pytest.approx(SI(duct.T_01, "K")) and SI(duct.p_0_ratio) < 1
    with pytest.raises(ValueError, match="shock\\s+moves upstream"):
        Fanno(G, Ma=3.0, f=0.02, L=Quantity(20.0, "m"), D=Quantity(5, "cm"))
    steps = duct.steps()
    assert "shock stands" in steps.markdown() and SI(steps.values["fL_star_b"]) == pytest.approx(SI(steps.values["fL_rest"]), rel=1e-6)
    closed(duct.plot())


def test_heating_takes_a_duct_s_flow_toward_mach_1():
    burner = Rayleigh(G, Ma=0.2, T=Quantity(500, "K"), p=Quantity(400, "kPa"), q=Quantity(600, "kJ/kg"), R=R)
    c_p = 1.4*287.05/0.4
    assert SI(burner.T_02, "K") - SI(burner.T_01, "K") == pytest.approx(600e3/c_p)
    rho_1, rho_2 = 4e5/(287.05*500), SI(burner.p_2, "Pa")/(287.05*SI(burner.T_2, "K"))
    V_1, V_2 = SI(burner.V_1, "m/s"), SI(burner.V_2, "m/s")
    assert rho_1*V_1 == pytest.approx(rho_2*V_2) and 4e5 + rho_1*V_1**2 == pytest.approx(SI(burner.p_2, "Pa") + rho_2*V_2**2)
    assert SI(burner.entropy_rise, "J/kg/K") > 0
    assert SI(burner.p_ratio) == pytest.approx(float(F.rayleigh_flow_ratio(Ma=burner.Ma_2, gamma=G, property="pressure"))
                                               / float(F.rayleigh_flow_ratio(Ma=0.2, gamma=G, property="pressure")))
    limit = Rayleigh(G, Ma=0.2, T=Quantity(500, "K"), choked=True, R=R)
    assert limit.choked and SI(limit.q, "kJ/kg") == pytest.approx(SI(burner.q_max, "kJ/kg"))
    with pytest.raises(ValueError, match="more heat than"):
        Rayleigh(G, Ma=0.2, T=Quantity(500, "K"), q=Quantity(6000, "kJ/kg"), R=R)
    cooled = Rayleigh(G, Ma=0.5, T=Quantity(800, "K"), T_0_out=Quantity(600, "K"), R=R)
    assert SI(cooled.Ma_2) < 0.5 and SI(cooled.q, "kJ/kg") < 0
    fast = Rayleigh(G, Ma=2.0, T=Quantity(300, "K"), q=Quantity(100, "kJ/kg"), R=R)
    assert 1 < SI(fast.Ma_2) < 2
    for found in (burner, limit, cooled):
        steps = found.steps()
        steps.markdown()
        assert SI(steps.values["Ma_2"]) == pytest.approx(SI(found.Ma_2), rel=1e-6)
    closed(burner.plot())


# ------------------------------------------------------- uncertainty, sources

def test_an_uncertain_value_is_followed_into_every_result():
    shock = NormalShock(G, Ma=Quantity(2.0, "", uncertainty=0.05), T=Quantity(300, "K"), p=Quantity(100, "kPa"), R=R)
    spread = uncertainty.spread_of(shock.p_2)
    assert spread is not None
    slope = (core.shock_pressure(2.001, G) - core.shock_pressure(1.999, G))/0.002*100
    change, = spread.shared.values()
    assert abs(float(change)) == pytest.approx(abs(slope*float(next(iter(uncertainty.spread_of(shock._given["Ma"]).shared.values())))),
                                               rel=2e-2)
    found = nozzle(250, p_0=Quantity(500, "kPa", uncertainty=10))
    assert all(uncertainty.spread_of(value) is not None for value in (found.A_shock, found.m_dot, found.Ma_exit))
    assert uncertainty.spread_of(nozzle(250).A_shock) is None
    # a result that doesn't depend on the uncertain value stays exact: the shock's angle on the gas constant
    ramp = ObliqueShock(G, Ma=2.0, theta=Quantity(10, "deg"), T=Quantity(300, "K"), p=Quantity(100, "kPa"),
                        R=Quantity(287.05, "J/kg/K", uncertainty=0.5))
    assert uncertainty.spread_of(ramp.beta) is None and uncertainty.spread_of(ramp.p_2) is None
    assert uncertainty.spread_of(ramp.V_2) is not None
    pipe = Fanno(G, Ma=0.3, f=Quantity(0.02, "", uncertainty=0.002), L=Quantity(10, "m"), D=Quantity(5, "cm"))
    assert uncertainty.spread_of(pipe.Ma_2) is not None
    closed(found.plot())


def test_each_tool_names_the_library_s_formulas_it_rests_on():
    tools = [Flow(G, Ma=2.0), NormalShock(G, Ma=2.0), ObliqueShock(G, Ma=2.0, theta=Quantity(10, "deg")),
             Expansion(G, Ma=2.0, theta=Quantity(10, "deg")), Cone(G, Ma=2.0, theta_c=Quantity(10, "deg")), nozzle(250),
             Fanno(G, Ma=0.3, f=0.02, L=Quantity(1, "m"), D=Quantity(5, "cm")),
             Rayleigh(G, Ma=0.2, T=Quantity(500, "K"), choked=True)]
    for tool in tools:
        assert tool.formulas and all(formula.set == "fluids" for formula in tool.formulas)
        assert repr(tool) in tool.table() and "<table>" in tool._repr_html_()
    with pytest.raises(TypeError, match="give the gas"):
        NormalShock(Ma=2.0)
    assert SI(AIR.speed_of_sound(T=Quantity(300, "K")), "m/s") == pytest.approx(math.sqrt(1.4*287.05*300), rel=2e-3)


# -------------------------------------------------------------------- units

T, P, AREA = Quantity(300, "K"), Quantity(500, "kPa"), Quantity(10, "cm^2")


@pytest.mark.parametrize("what, given", [
    ("the temperature", lambda: Flow(AIR, Ma=2, T=300)),
    ("the temperature", lambda: Flow(AIR, Ma=2, T=0)),
    ("the pressure", lambda: Flow(AIR, Ma=2, p=100)),
    ("the velocity", lambda: Flow(AIR, V=600, T=T)),
    ("the stagnation temperature", lambda: Flow(AIR, Ma=2, T_0=300)),
    ("the stagnation pressure", lambda: Flow(AIR, Ma=2, p_0=500)),
    ("the gas constant", lambda: Flow(1.4, Ma=2, T=T, R=287)),
    ("the pressure", lambda: Flow(AIR, Ma=2, p_0=P).at(p=100)),
    ("the temperature", lambda: NormalShock(AIR, Ma=2, T=300)),
    ("the pressure", lambda: NormalShock(AIR, Ma=2, p=100)),
    ("the deflection", lambda: ObliqueShock(AIR, Ma=2, theta=10)),
    ("the shock's angle", lambda: ObliqueShock(AIR, Ma=2, beta=40)),
    ("the turn", lambda: Expansion(AIR, Ma=2, theta=10)),
    ("the cone's half-angle", lambda: Cone(AIR, Ma=2, theta_c=10)),
    ("the throat's area", lambda: Nozzle(AIR, T_0=T, p_0=P, A_throat=10, p_back=P/2)),
    ("the exit's area", lambda: Nozzle(AIR, T_0=T, p_0=P, A_throat=AREA, A_exit=30, p_back=P/2)),
    ("the back pressure", lambda: Nozzle(AIR, T_0=T, p_0=P, A_throat=AREA, p_back=250)),
    ("the length", lambda: Fanno(AIR, Ma=0.3, f=0.02, L=2, D=Quantity(5, "cm"))),
    ("the diameter", lambda: Fanno(AIR, Ma=0.3, f=0.02, L=Quantity(2, "m"), D=5)),
    ("the heat added", lambda: Rayleigh(AIR, Ma=0.3, T=T, q=100)),
    ("the outlet's stagnation temperature", lambda: Rayleigh(AIR, Ma=0.3, T=T, T_0_out=400)),
])
def test_an_input_with_units_is_not_a_plain_number(what, given):
    with pytest.raises(TypeError, match=f"^{what} has units"):
        given()


def test_an_input_without_units_is_a_number():
    assert SI(Flow(1.4, Ma=2).at(A_ratio=1.5, supersonic=True).Ma) == pytest.approx(SI(Flow(1.4, Ma=Quantity(2, "")).at(
        A_ratio=Quantity(1.5, ""), supersonic=True).Ma))
    assert SI(Expansion(1.4, Ma=2, theta=0).Ma_2) == pytest.approx(2)           # a turn of 0 is 0 in any units


def test_another_state_of_a_flow_is_of_the_same_gas():
    jet = Flow(AIR, Ma=2.0, T=Quantity(220, "K"), p=Quantity(30, "kPa"))
    for there in (jet.at(Ma=1.0), jet.at(A_ratio=3.0), jet.at(p=Quantity(100, "kPa"))):
        assert there.gas is AIR and repr(there).startswith("Flow(Air, ")
        assert SI(there.gamma) == pytest.approx(SI(jet.gamma)) and SI(there.T_0, "K") == pytest.approx(SI(jet.T_0, "K"))
    assert repr(Flow(Ma=2.0, gamma=1.4).at(Ma=1.0)) == "Flow(gamma = 1.4, Ma=1)"
    with pytest.raises(TypeError, match="stagnation pressure"):
        Flow(Ma=2.0, gamma=1.4).at(p=Quantity(100, "kPa"))
