"""
kj.pipes: a pipe's head loss, a line of pipes in series and in parallel,
a pump's curve and where it runs on a system, its suction head, a pipe
sized for a flow, and a network of pipes.

Each is checked against the balances it must satisfy (one head loss by
every branch, the flows balanced at every junction, the head losses
around a loop adding to nothing), the same thing worked another way (the
formula library's entries, a root found by another route, a closed form
where there is one), and the results' uncertainty.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import optimize  # noqa: E402

import kilojoule as kj  # noqa: E402
from kilojoule import Quantity  # noqa: E402
from kilojoule import _error_bars, pipes  # noqa: E402
from kilojoule import formulas as F  # noqa: E402
from kilojoule._uncertainty import _core as uncertainty  # noqa: E402
from kilojoule.pipes import Bend, Network, Parallel, Pipe, Pump, System  # noqa: E402

RHO, MU = Quantity(998, "kg/m^3"), Quantity(1002e-6, "Pa*s")
g = 9.80665


def SI(value, units=""):
    """A quantity's number in `units`, or its numbers for an array"""
    number = np.asarray(value.to(units).magnitude if hasattr(value, "to") else value, dtype=float)
    return number if number.ndim else float(number)


def closed(axes):
    plt.close(axes.figure)


def steel(L=120, D=10, K=4.5, **more):
    return Pipe(L=Quantity(L, "m"), D=Quantity(D, "cm"), roughness=Quantity(45, "um"), K=K, **more)


def by_the_library(pipe, Q):
    """A pipe's head loss at the flow rate `Q`, m³/s, from the formula library's entries"""
    D, L = SI(pipe.D, "m"), SI(pipe.L, "m")
    V = Q/(math.pi*D**2/4)
    f = F.churchill_friction_factor(Re_D=SI(RHO, "kg/m^3")*V*D/SI(MU, "Pa*s"), e_D=SI(pipe.roughness, "m")/D)
    return SI(F.head_loss(f=f, L=Quantity(L, "m"), D=Quantity(D, "m"), K_sum=SI(pipe.K), V=Quantity(V, "m/s")), "m")


def curve():
    return Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"), efficiency=[0, 0.62, 0.78, 0.60],
                NPSH_r=Quantity([1.5, 1.8, 2.6, 4.0], "m"))


# ------------------------------------------------------------------- a pipe

def test_a_pipe_s_head_loss_is_the_library_s():
    pipe = steel()
    assert SI(pipe.head_loss(Quantity(18, "L/s"), RHO, MU), "m") == pytest.approx(by_the_library(pipe, 0.018), rel=1e-12)
    # in laminar flow it is Hagen-Poiseuille's: 32 mu L V/(rho g D^2)
    oil_rho, oil_mu = Quantity(880, "kg/m^3"), Quantity(0.25, "Pa*s")
    thin = Pipe(L=Quantity(20, "m"), D=Quantity(3, "cm"))
    V = 0.0004/(math.pi*0.03**2/4)
    assert 880*V*0.03/0.25 < 2000
    assert SI(thin.head_loss(Quantity(0.4, "L/s"), oil_rho, oil_mu), "m") == pytest.approx(32*0.25*20*V/(880*g*0.03**2), rel=1e-6)
    with pytest.raises(ValueError, match="positive"):
        Pipe(L=Quantity(0, "m"), D=Quantity(10, "cm"))
    with pytest.raises(ValueError, match="units"):
        Pipe(L=Quantity(3, "kg"), D=Quantity(10, "cm"))
    # an input that has units is a quantity: a plain number could be in any
    with pytest.raises(TypeError, match="given as a quantity"):
        Pipe(L=120, D=Quantity(10, "cm"))
    with pytest.raises(TypeError, match="given as a quantity"):
        System(steel(), rho=998, mu=MU)
    with pytest.raises(TypeError, match="given as a quantity"):
        Pump(shutoff_head=40, max_flow=Quantity(35, "L/s"))
    # a list of plain numbers is as unknown as one: only efficiencies, which have no units, are plain
    with pytest.raises(TypeError, match="given as a quantity"):
        Pump(Q=Quantity([0, 30], "L/s"), H=Quantity([40, 13], "m"), NPSH_r=[1.5, 4.0])
    assert SI(Pump(Q=Quantity([0, 30], "L/s"), H=Quantity([40, 13], "m"), efficiency=[0, 0.6]).efficiency(Quantity(30, "L/s"))) > 0
    # the state a fluid's properties are looked up at has units too
    water = kj.realfluid.Properties("Water")
    with pytest.raises(TypeError, match="given as a quantity"):
        System(steel(), fluid=water, T=20)
    with pytest.raises(TypeError, match="given as a quantity"):
        System(steel(), fluid=water, T=Quantity(20, "degC"), p=101325)


def test_a_pipe_is_sized_for_a_flow_and_a_head_loss():
    asked = dict(Q=Quantity(18, "L/s"), head_loss=Quantity(5, "m"), L=Quantity(120, "m"), rho=RHO, mu=MU,
                 roughness=Quantity(45, "um"))
    pipe = Pipe.sized(**asked)
    assert SI(pipe.head_loss(asked["Q"], RHO, MU), "m") == pytest.approx(5, rel=1e-9)
    # the explicit formula is close to it
    explicit = F.pipe_diameter_swamee_jain(Vdot=asked["Q"], h_L=asked["head_loss"], L=asked["L"], nu=MU/RHO,
                                           epsilon=asked["roughness"])
    assert SI(explicit, "m") == pytest.approx(SI(pipe.D, "m"), rel=0.03)
    # fittings need a wider pipe
    assert SI(Pipe.sized(**asked, K=6).D, "m") > SI(pipe.D, "m")
    steps = pipe.steps()
    assert "Brent" in steps.markdown() and SI(steps.values["h_check"], "m") == pytest.approx(5, rel=1e-6)
    with pytest.raises(ValueError, match="sized"):
        steel().steps()


def test_the_explicit_flow_rate_is_colebrook_s():
    D, L, h, e, nu = 0.1, 120.0, 5.0, 45e-6, 1.004e-6
    Q = SI(F.pipe_flow_rate_swamee_jain(D=Quantity(D, "m"), h_L=Quantity(h, "m"), L=Quantity(L, "m"),
                                        epsilon=Quantity(e, "m"), nu=Quantity(nu, "m^2/s")), "m^3/s")
    V = Q/(math.pi*D**2/4)
    f = h*D/L*2*g/V**2
    assert 1/math.sqrt(f) == pytest.approx(-2*math.log10(e/D/3.7 + 2.51/(V*D/nu*math.sqrt(f))), rel=2e-3)


# ------------------------------------------------------------------ a system

def test_a_system_solves_three_ways_that_agree():
    pipe = steel()
    line = System(pipe, rho=RHO, mu=MU, static_head=Quantity(12, "m"))
    line.solve(Q=Quantity(18, "L/s"))
    assert SI(line.head_loss, "m") == pytest.approx(by_the_library(pipe, 0.018), rel=1e-12)
    assert SI(line.head, "m") == pytest.approx(12 + by_the_library(pipe, 0.018), rel=1e-12)
    assert SI(line.pressure_drop, "Pa") == pytest.approx(998*g*SI(line.head_loss, "m"), rel=1e-12)
    assert SI(line.fluid_power, "W") == pytest.approx(998*g*0.018*SI(line.head, "m"), rel=1e-12)
    head = Quantity(SI(line.head, "m"), "m")
    assert SI(System(pipe, rho=RHO, mu=MU, static_head=Quantity(12, "m")).solve(head=head).Q, "L/s") == pytest.approx(18, rel=1e-9)
    # a pressure to pump against counts as a head
    tank = System(pipe, rho=RHO, mu=MU, pressure_rise=Quantity(150, "kPa")).solve(Q=Quantity(18, "L/s"))
    assert SI(tank.head, "m") == pytest.approx(150e3/(998*g) + by_the_library(pipe, 0.018), rel=1e-12)
    assert np.allclose(SI(line.curve(Quantity([0, 18], "L/s"))[1], "m"), SI(line.head, "m"))
    assert SI(line.curve(Quantity([0, 18], "L/s"))[0], "m") == pytest.approx(12)
    with pytest.raises(ValueError, match="drives no flow"):
        System(pipe, rho=RHO, mu=MU, static_head=Quantity(12, "m")).solve(head=Quantity(10, "m"))
    with pytest.raises(TypeError, match="one of"):
        line.solve()
    with pytest.raises(AttributeError, match="solve the system first"):
        System(pipe, rho=RHO, mu=MU).Q
    with pytest.raises(AttributeError, match="pump"):
        line.efficiency


def test_a_fluid_s_properties_are_looked_up():
    water = kj.realfluid.Properties("Water")
    T = Quantity(20, "degC")
    line = System(steel(), fluid=water, T=T, static_head=Quantity(12, "m"), z_pump=Quantity(3, "m")).solve(pump=curve())
    assert SI(line.rho, "kg/m^3") == pytest.approx(SI(water.density(T=T, p=Quantity(1, "atm")), "kg/m^3"))
    assert SI(line.p_vapor, "kPa") == pytest.approx(2.34, rel=0.01)
    assert SI(line.NPSH_available, "m") > 0
    with pytest.raises(TypeError, match="temperature"):
        System(steel(), fluid=water)
    with pytest.raises(TypeError, match="density and viscosity"):
        System(steel())


def test_pipes_in_series_add_their_head_losses():
    a, b = steel(40, 12, 1.3), steel(80, 8, 3.2)
    line = System(a, b, rho=RHO, mu=MU).solve(Q=Quantity(12, "L/s"))
    each = [by_the_library(a, 0.012), by_the_library(b, 0.012)]
    assert np.allclose(SI(line.head_losses, "m"), each, rtol=1e-12)
    assert SI(line.head_loss, "m") == pytest.approx(sum(each), rel=1e-12)
    assert np.allclose(SI(line.flow_rates, "L/s"), 12)
    assert np.allclose(SI(line.velocities, "m/s"), [0.012/(math.pi*0.12**2/4), 0.012/(math.pi*0.08**2/4)])


def test_pipes_in_parallel_share_one_head_loss():
    a, b, c = steel(100, 8, 0), steel(100, 8, 0), steel(150, 5, 2)
    twins = System(Parallel(a, b), rho=RHO, mu=MU).solve(Q=Quantity(20, "L/s"))
    assert np.allclose(SI(twins.flow_rates, "L/s"), 10)
    assert SI(twins.head_loss, "m") == pytest.approx(by_the_library(a, 0.010), rel=1e-9)
    # a branch of two pipes in series, beside one pipe, after a pipe in series with both
    first = steel()
    line = System(first, Parallel(a, [b, c]), rho=RHO, mu=MU).solve(Q=Quantity(20, "L/s"))
    Q = SI(line.flow_rates, "m^3/s")
    h = SI(line.head_losses, "m")
    assert Q[1] + Q[2] == pytest.approx(0.020, rel=1e-9) and Q[2] == pytest.approx(Q[3])
    assert h[1] == pytest.approx(h[2] + h[3], rel=1e-9)
    assert h[1] == pytest.approx(by_the_library(a, Q[1]), rel=1e-9)
    assert SI(line.head_loss, "m") == pytest.approx(h[0] + h[1], rel=1e-9)
    with pytest.raises(ValueError, match="two branches"):
        Parallel(a)
    with pytest.raises(TypeError, match="one or more pipes"):
        System(rho=RHO, mu=MU)


# -------------------------------------------------------------------- a pump

def test_a_pump_s_curve_goes_through_its_points():
    three = Pump(Q=Quantity([0, 15, 30], "L/s"), H=Quantity([40, 33, 13], "m"))
    assert np.allclose(SI(three.head(Quantity([0, 15, 30], "L/s")), "m"), [40, 33, 13])
    two = Pump(Q=Quantity([0, 30], "L/s"), H=Quantity([40, 13], "m"))
    assert SI(two.head(Quantity(15, "L/s")), "m") == pytest.approx(40 - 27/4)
    ends = Pump(shutoff_head=Quantity(40, "m"), max_flow=Quantity(35, "L/s"))
    assert SI(ends.head(Quantity(20, "L/s")), "m") == pytest.approx(
        SI(F.pump_curve_parabola(h_0=Quantity(40, "m"), Vdot=Quantity(20, "L/s"), Vdot_max=Quantity(35, "L/s")), "m"))
    assert SI(ends.shutoff_head, "m") == pytest.approx(40) and SI(ends.head(Quantity(35, "L/s")), "m") == pytest.approx(0, abs=1e-12)
    pump = curve()
    assert SI(pump.efficiency(Quantity(0, "L/s"))) == 0
    with pytest.raises(TypeError, match="points"):
        Pump(Q=Quantity([0, 1], "L/s"))
    with pytest.raises(ValueError, match="efficiency"):
        ends.efficiency(Quantity(1, "L/s"))
    with pytest.raises(ValueError, match="one for each point"):
        Pump(Q=Quantity([0, 30], "L/s"), H=Quantity([40, 13], "m"), efficiency=[0.5, 0.6, 0.7])


def test_speed_series_and_parallel_move_a_pump_s_curve():
    pump = curve()
    Q = Quantity(16, "L/s")
    # the affinity laws: flows as the speed, heads as its square
    assert SI(pump.at_speed(0.5).head(Q/2), "m") == pytest.approx(SI(pump.head(Q), "m")/4)
    assert SI(pump.at_speed(0.5).efficiency(Q/2)) == pytest.approx(SI(pump.efficiency(Q)))
    assert SI(pump.in_series(2).head(Q), "m") == pytest.approx(2*SI(pump.head(Q), "m"))
    assert SI(pump.in_parallel(2).head(2*Q), "m") == pytest.approx(SI(pump.head(Q), "m"))
    assert SI(pump.in_parallel(3).in_series(2).head(3*Q), "m") == pytest.approx(2*SI(pump.head(Q), "m"))
    with pytest.raises(ValueError, match="whole number"):
        pump.in_series(1.5)
    with pytest.raises(ValueError, match="positive"):
        pump.at_speed(0)


def test_a_pump_runs_where_its_curve_meets_the_system_s():
    pipe, pump = steel(), curve()
    line = System(pipe, rho=RHO, mu=MU, static_head=Quantity(12, "m")).solve(pump=pump)
    Q = SI(line.Q, "m^3/s")
    assert SI(pump.head(line.Q), "m") == pytest.approx(SI(line.head, "m"), rel=1e-10)
    # found another way: the root of the library's head loss against the fitted parabola
    c2, c1, c0 = np.polyfit([0, 0.01, 0.02, 0.03], [40, 37, 28, 13], 2)
    other = optimize.brentq(lambda q: c0 + c1*q + c2*q*q - 12 - by_the_library(pipe, q), 1e-4, 0.03)
    assert Q == pytest.approx(other, rel=1e-9)
    eta = SI(pump.efficiency(line.Q))
    assert SI(line.efficiency) == pytest.approx(eta)
    assert SI(line.power, "W") == pytest.approx(998*g*Q*SI(line.head, "m")/eta, rel=1e-10)
    assert SI(line.power, "W") == pytest.approx(SI(F.pump_power(rho=RHO, Vdot=line.Q, h_pump=line.head, eta=eta), "W"), rel=1e-9)
    # two pumps move more, by less than twice; a slower pump moves less
    run = lambda p: SI(System(pipe, rho=RHO, mu=MU, static_head=Quantity(12, "m")).solve(pump=p).Q, "m^3/s")  # noqa: E731
    assert Q < run(pump.in_series(2)) < 2*Q and Q < run(pump.in_parallel(2)) < 2*Q
    assert run(pump.at_speed(0.8)) < Q
    with pytest.raises(ValueError, match="can't start a flow"):
        System(pipe, rho=RHO, mu=MU, static_head=Quantity(50, "m")).solve(pump=pump)
    with pytest.raises(AttributeError, match="efficiency"):
        System(pipe, rho=RHO, mu=MU).solve(pump=Pump(shutoff_head=Quantity(40, "m"), max_flow=Quantity(35, "L/s"))).power


def test_the_suction_head_counts_the_lift_and_the_suction_line():
    suction, discharge = steel(8, 12, 1.3), steel(112, 10, 3.2)
    line = System(suction, discharge, rho=RHO, mu=MU, static_head=Quantity(12, "m"), pump_after=1, z_pump=Quantity(3, "m"),
                  p_vapor=Quantity(2.34, "kPa")).solve(pump=curve())
    lost = by_the_library(suction, SI(line.Q, "m^3/s"))
    assert SI(line.NPSH_available, "m") == pytest.approx((101325 - 2340)/(998*g) - 3 - lost, rel=1e-10)
    assert SI(line.NPSH_available, "m") == pytest.approx(SI(F.npsh_from_source(
        p_v=Quantity(2.34, "kPa"), rho=RHO, z_pump=Quantity(3, "m"), h_suction=Quantity(lost, "m")), "m"), rel=1e-10)
    assert SI(line.NPSH_required, "m") == pytest.approx(3.05, abs=0.05) and not line.cavitates
    high = System(suction, discharge, rho=RHO, mu=MU, static_head=Quantity(12, "m"), pump_after=1, z_pump=Quantity(8, "m"),
                  p_vapor=Quantity(2.34, "kPa")).solve(pump=curve())
    assert high.cavitates and "cavitates" in high.steps().markdown()
    with pytest.raises(AttributeError, match="z_pump"):
        System(suction, rho=RHO, mu=MU).solve(pump=curve()).NPSH_available
    with pytest.raises(ValueError, match="pump_after"):
        System(suction, rho=RHO, mu=MU, pump_after=2)


# ------------------------------------------------------------------ a network

def triangle(**more):
    net = Network(rho=RHO, mu=MU)
    net.reservoir("A", head=Quantity(60, "m"), at=(0, 1))
    net.junction("B", demand=Quantity(20, "L/s"), at=(2, 1))
    net.junction("C", demand=Quantity(35, "L/s"), elevation=Quantity(10, "m"), at=(1, 0))
    net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"))
    net.pipe("A", "C", L=Quantity(800, "m"), D=Quantity(20, "cm"))
    net.pipe("B", "C", L=Quantity(500, "m"), D=more.get("D", Quantity(15, "cm")))
    return net.solve()


def test_a_network_balances_at_every_junction_and_around_every_loop():
    net = triangle()
    Q, h, H = net.flows, net.head_losses, net.heads
    assert SI(Q["A-B"] - Q["B-C"], "L/s") == pytest.approx(20, rel=1e-9)
    assert SI(Q["A-C"] + Q["B-C"], "L/s") == pytest.approx(35, rel=1e-9)
    assert SI(h["A-B"] + h["B-C"] - h["A-C"], "m") == pytest.approx(0, abs=1e-9)
    assert net.unbalanced < 1e-9
    for name, start, end, pipe in net._links:
        assert SI(H[start] - H[end], "m") == pytest.approx(SI(h[name], "m"), rel=1e-9)
        assert SI(h[name], "m") == pytest.approx(by_the_library(pipe, SI(Q[name], "m^3/s")), rel=1e-8)
    assert SI(net.pressures["C"], "Pa") == pytest.approx(998*g*(SI(H["C"], "m") - 10), rel=1e-9)
    assert set(net.pressures) == {"C"}
    assert "A-B" in net.table()


def test_a_network_of_one_pipe_is_a_system():
    pipe = dict(L=Quantity(400, "m"), D=Quantity(15, "cm"), roughness=Quantity(45, "um"), K=2.0)
    net = Network(rho=RHO, mu=MU).reservoir("high", head=Quantity(30, "m")).reservoir("low", head=Quantity(22, "m"))
    net.junction("middle").pipe("high", "middle", **pipe).pipe("middle", "low", **pipe).solve()
    line = System(Pipe(**pipe), Pipe(**pipe), rho=RHO, mu=MU).solve(head=Quantity(8, "m"))
    assert SI(net.flows["high-middle"], "L/s") == pytest.approx(SI(line.Q, "L/s"), rel=1e-8)
    assert SI(net.heads["middle"], "m") == pytest.approx(26, rel=1e-8)
    # a pipe named the other way carries a negative flow
    back = Network(rho=RHO, mu=MU).reservoir("high", head=Quantity(30, "m")).junction("end", demand=Quantity(5, "L/s"))
    back.pipe("end", "high", L=Quantity(100, "m"), D=Quantity(10, "cm")).solve()
    assert SI(back.flows["end-high"], "L/s") == pytest.approx(-5, rel=1e-9)
    closed(back.plot())


def test_a_network_says_what_it_is_missing():
    net = Network(rho=RHO, mu=MU).junction("B", demand=Quantity(1, "L/s"))
    with pytest.raises(ValueError, match="reservoir"):
        net.solve()
    net.reservoir("A", head=Quantity(10, "m"))
    with pytest.raises(ValueError, match="needs pipes"):
        net.solve()
    with pytest.raises(ValueError, match="no place named"):
        net.pipe("A", "Z", L=Quantity(1, "m"), D=Quantity(1, "cm"))
    net.pipe("A", "B", L=Quantity(100, "m"), D=Quantity(5, "cm"))
    with pytest.raises(ValueError, match="already has a pipe"):
        net.pipe("A", "B", L=Quantity(100, "m"), D=Quantity(5, "cm"))
    net.junction("C")
    with pytest.raises(ValueError, match="no pipe reaches C"):
        net.solve()
    with pytest.raises(AttributeError, match="solve the network first"):
        net.flows


# --------------------------------------------------------------------- a bend

def test_the_force_on_a_bend_is_the_momentum_balance_s():
    bend = Bend(angle=Quantity(90, "deg"), D_in=Quantity(30, "cm"), D_out=Quantity(20, "cm"), Q=Quantity(200, "L/s"), rho=RHO,
                p_in=Quantity(150, "kPa"))
    A_1, A_2 = math.pi*0.3**2/4, math.pi*0.2**2/4
    V_1, V_2 = 0.2/A_1, 0.2/A_2
    p_2 = 150e3 + 998*(V_1**2 - V_2**2)/2
    assert SI(bend.V_in, "m/s") == pytest.approx(V_1) and SI(bend.V_out, "m/s") == pytest.approx(V_2)
    assert SI(bend.p_out, "Pa") == pytest.approx(p_2)
    assert SI(bend.p_out, "Pa") == pytest.approx(SI(F.bernoulli(p_1=Quantity(150, "kPa"), rho=RHO, V_1=bend.V_in, V_2=bend.V_out), "Pa"))
    assert SI(bend.F_x, "N") == pytest.approx(150e3*A_1 + 998*0.2*V_1) and SI(bend.F_y, "N") == pytest.approx(-(p_2*A_2 + 998*0.2*V_2))
    assert SI(bend.force, "N") == pytest.approx(math.hypot(SI(bend.F_x, "N"), SI(bend.F_y, "N")))
    assert SI(bend.direction, "deg") == pytest.approx(math.degrees(math.atan2(SI(bend.F_y, "N"), SI(bend.F_x, "N"))))
    # the library's entries give the same
    given = dict(rho=RHO, Vdot=Quantity(200, "L/s"), p_2=bend.p_out, A_2=Quantity(A_2, "m^2"), V_2=bend.V_out, theta=Quantity(90, "deg"))
    assert SI(F.pipe_bend_force_y(**given), "N") == pytest.approx(SI(bend.F_y, "N"), rel=1e-9)
    assert SI(F.pipe_bend_force_x(p_1=Quantity(150, "kPa"), A_1=Quantity(A_1, "m^2"), V_1=bend.V_in, **given), "N") == pytest.approx(
        SI(bend.F_x, "N"), rel=1e-9)
    steps = bend.steps()
    assert "control volume" in steps.markdown() and SI(steps.values["F"], "N") == pytest.approx(SI(bend.force, "N"), rel=1e-9)
    closed(bend.plot())
    assert {formula.id.split(".")[-1] for formula in bend.formulas} == {"pipe_bend_force_x", "pipe_bend_force_y", "bernoulli"}
    assert "force on the bend" in bend.table()


def test_a_nozzle_and_a_return_bend_are_bends_too():
    # a nozzle that discharges to the atmosphere pulls on its flange with the pressure force less the momentum it adds
    nozzle = Bend(angle=Quantity(0, "deg"), D_in=Quantity(10, "cm"), D_out=Quantity(4, "cm"), Q=Quantity(20, "L/s"), rho=RHO,
                  p_in=Quantity(120, "kPa"), p_out=Quantity(0, "kPa"))
    A_1 = math.pi*0.1**2/4
    V_1, V_2 = 0.02/A_1, 0.02/(math.pi*0.04**2/4)
    assert SI(nozzle.F_x, "N") == pytest.approx(120e3*A_1 - 998*0.02*(V_2 - V_1)) and SI(nozzle.F_y, "N") == 0
    assert SI(nozzle.direction, "deg") == 0 and nozzle.p_out_given
    assert {formula.id.split(".")[-1] for formula in nozzle.formulas} == {"pipe_bend_force_x", "pipe_bend_force_y"}
    steps = nozzle.steps()
    assert "is given" in steps.markdown() and SI(steps.values["F_x"], "N") == pytest.approx(SI(nozzle.F_x, "N"), rel=1e-9)
    closed(nozzle.plot())
    # a half turn doubles back: both ends push the same way, and a loss lowers the pressure where the flow leaves
    back = Bend(angle=Quantity(180, "deg"), D_in=Quantity(10, "cm"), Q=Quantity(20, "L/s"), rho=RHO,
                p_in=Quantity(120.0, "kPa", uncertainty=5), K=0.4)
    p_2 = 120e3 - 0.4*998*V_1**2/2
    assert SI(back.p_out, "Pa") == pytest.approx(p_2)
    assert SI(back.F_x, "N") == pytest.approx((120e3 + p_2)*A_1 + 2*998*0.02*V_1) and SI(back.F_y, "N") == 0
    assert uncertainty.spread_of(back.force) is not None and uncertainty.spread_of(back.V_in) is None
    steps = back.steps()
    assert "less the bend's loss" in steps.markdown() and SI(steps.values["p_2"], "Pa") == pytest.approx(p_2, rel=1e-9)
    closed(back.plot())
    with pytest.raises(TypeError, match="given as a quantity"):
        Bend(angle=90, D_in=Quantity(10, "cm"), Q=Quantity(20, "L/s"), rho=RHO, p_in=Quantity(120, "kPa"))


# ------------------------------------------------- uncertainty, steps, plots

def test_an_uncertain_value_is_followed_into_every_result():
    exact = System(steel(), rho=RHO, mu=MU, static_head=Quantity(12, "m")).solve(pump=curve())
    rough = Pipe(L=Quantity(120, "m"), D=Quantity(10.0, "cm", uncertainty=0.2), roughness=Quantity(45, "um"), K=4.5)
    line = System(rough, rho=RHO, mu=MU, static_head=Quantity(12, "m")).solve(pump=curve())
    assert SI(line.Q, "L/s") == pytest.approx(SI(exact.Q, "L/s"))
    for value in (line.Q, line.head, line.power, line.velocities):
        assert uncertainty.spread_of(value) is not None
    # a wider pipe carries more: the flow's change has the diameter's sign
    cause, change = next((c, v) for c, v in uncertainty.spread_of(line.Q).shared.items()
                         if c in uncertainty.spread_of(rough.D).shared)
    assert float(change)*float(uncertainty.spread_of(rough.D).shared[cause]) > 0
    net = triangle(D=Quantity(15.0, "cm", uncertainty=0.5))
    assert uncertainty.spread_of(net.flows["B-C"]) is not None and uncertainty.spread_of(net.heads["C"]) is not None
    sized = Pipe.sized(Q=Quantity(18.0, "L/s", uncertainty=0.5), head_loss=Quantity(5, "m"), L=Quantity(120, "m"), rho=RHO,
                       mu=MU)
    assert uncertainty.spread_of(sized.D) is not None


def test_the_friction_factor_s_own_uncertainty_is_in_the_results():
    line = System(steel(), rho=RHO, mu=MU, static_head=Quantity(12, "m")).solve(Q=Quantity(18, "L/s"))
    spread = uncertainty.spread_of(line.head_loss)
    if spread is None:
        pytest.skip("correlations' uncertainties aren't followed in this run")
    # the correlation is within 15 %, and the friction is most of this pipe's loss
    friction = SI(line.friction_factors[0])*120/0.1/(SI(line.friction_factors[0])*120/0.1 + 4.5)
    half = float(np.ravel(_error_bars._size(spread, ()))[0])
    assert half/SI(line.head_loss, "m") == pytest.approx(0.15*friction, rel=0.05)
    # in laminar flow the friction factor is exact
    oil = System(Pipe(L=Quantity(20, "m"), D=Quantity(3, "cm")), rho=Quantity(880, "kg/m^3"), mu=Quantity(250, "mPa*s"))
    assert uncertainty.spread_of(oil.solve(Q=Quantity(400, "mL/s")).head_loss) is None


# ------------------------------------------------- 64/Re and Colebrook's equation

COLEBROOK = dict(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(45, "um"), K=4.5, friction="Colebrook")
OIL = dict(rho=Quantity(880, "kg/m^3"), mu=Quantity(50, "mPa*s"))


def at_reynolds(Re, D=0.1):
    """The flow rate of the oil that has a Reynolds number in a pipe"""
    return Quantity(Re*0.05/(880*D)*math.pi*D**2/4, "m^3/s")


@pytest.mark.parametrize("roughness", [0, 45, 2000])
@pytest.mark.parametrize("Re", [500, 2300, 4001, 1e5, 1e8])
def test_colebrook_s_friction_factor_is_the_library_s(Re, roughness):
    expected = F.moody_friction_factor(Re_D=Re, epsilon=Quantity(roughness, "um"), D=Quantity(10, "cm"))
    assert pipes._friction(Re, roughness*1e-6/0.1, "Colebrook") == pytest.approx(SI(expected), rel=1e-10)


def test_a_pipe_takes_its_friction_factor_from_colebrook():
    assert steel().friction == "Churchill" and Pipe(**{**COLEBROOK, "friction": "colebrook"}).friction == "Colebrook"
    pipe, Q = Pipe(**COLEBROOK), Quantity(18, "L/s")
    assert "Colebrook" in repr(pipe) and "friction" not in repr(steel())
    line = System(pipe, rho=RHO, mu=MU, static_head=Quantity(12, "m")).solve(Q=Q)
    f = F.moody_friction_factor(Re_D=line.reynolds_numbers[0], epsilon=pipe.roughness, D=pipe.D)
    assert SI(line.friction_factors[0]) == pytest.approx(SI(f), rel=1e-9)
    assert SI(line.head_loss, "m") == pytest.approx(SI(pipe.head_loss(Q, RHO, MU), "m"), rel=1e-12)
    assert SI(line.head_loss, "m") == pytest.approx(SI(steel().head_loss(Q, RHO, MU), "m"), rel=0.03)
    assert SI(line.head_loss, "m") != pytest.approx(SI(steel().head_loss(Q, RHO, MU), "m"), rel=1e-4)
    names = [formula.id for formula in line.formulas]
    assert "moody_friction_factor" in names and "churchill_friction_factor" not in names
    # in laminar flow it is 64/Re
    assert SI(System(pipe, **OIL).solve(Q=at_reynolds(1600)).friction_factors[0]) == pytest.approx(64/1600, rel=1e-9)
    with pytest.raises(ValueError, match="'Churchill' or 'Colebrook', not 'Haaland'"):
        Pipe(**{**COLEBROOK, "friction": "Haaland"})


def test_colebrook_works_in_every_tool():
    sized = Pipe.sized(Q=Quantity(18, "L/s"), head_loss=Quantity(5, "m"), L=Quantity(120, "m"), rho=RHO, mu=MU,
                       roughness=Quantity(45, "um"), friction="Colebrook")
    assert sized.friction == "Colebrook"
    assert SI(sized.head_loss(Quantity(18, "L/s"), RHO, MU), "m") == pytest.approx(5, rel=1e-9)
    steps = sized.steps()
    assert "Colebrook" in steps.markdown() and "Churchill" not in steps.markdown()
    assert SI(steps.values["h_check"], "m") == pytest.approx(5, rel=1e-6)
    other = Pipe(**{**COLEBROOK, "L": Quantity(150, "m"), "D": Quantity(5, "cm")})
    line = System(Pipe(**COLEBROOK), Parallel(Pipe(**COLEBROOK), [other, steel(20, 5)]), rho=RHO, mu=MU)
    solved = line.solve(head=Quantity(30, "m"))
    steps = solved.steps()
    steps.markdown()
    assert SI(steps.values["h_sys"], "m") == pytest.approx(30, rel=1e-8)
    names = [formula.id for formula in solved.formulas]   # one of its pipes is by Churchill's equation
    assert {"moody_friction_factor", "churchill_friction_factor"} <= set(names)
    pumped = line.solve(pump=curve())
    assert SI(pumped.head, "m") == pytest.approx(SI(pumped.pump.head(pumped.Q), "m"), rel=1e-9)
    net = Network(rho=RHO, mu=MU).reservoir("A", head=Quantity(60, "m")).junction("B", demand=Quantity(20, "L/s"))
    net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"), friction="Colebrook")
    net.pipe("A", "B", L=Quantity(650, "m"), D=Quantity(15, "cm"), name="bypass", friction="Colebrook")
    steps = net.solve().steps()
    assert "Colebrook" in steps.markdown()
    assert SI(steps.values["h_A_B"], "m") == pytest.approx(SI(steps.values["Delta_H"], "m"), rel=1e-8)


def test_colebrook_s_range_and_its_jump_are_said():
    pipe = Pipe(**COLEBROOK)
    with pytest.warns(kj.formulas.FormulaRangeWarning, match="Moody"):
        pipe.head_loss(at_reynolds(3000), **OIL)
    with pytest.warns(kj.formulas.FormulaRangeWarning, match="Moody"):
        System(pipe, **OIL).solve(Q=at_reynolds(3000))
    # no flow has a head loss between the two equations' at the end of laminar flow
    low = SI(Pipe(**{**COLEBROOK, "K": 0}).head_loss(at_reynolds(2299.9), **OIL), "m")
    with pytest.warns(kj.formulas.FormulaRangeWarning, match="Moody"):
        high = SI(Pipe(**{**COLEBROOK, "K": 0}).head_loss(at_reynolds(2300.1), **OIL), "m")
    assert high > 1.5*low
    between = Quantity((low + high)/2, "m")
    smooth = {**COLEBROOK, "K": 0}
    with pytest.raises(ValueError, match="no steady flow fits"):
        System(Pipe(**smooth), **OIL).solve(head=between)
    with pytest.raises(ValueError, match="no steady flow fits"):
        Network(**OIL).reservoir("A", head=between).reservoir("B", head=Quantity(0, "m")).junction(
            "C", demand=Quantity(0, "L/s")).pipe("A", "B", **smooth).pipe("B", "C", **smooth).solve()
    assert SI(System(steel(K=0), **OIL).solve(head=between).head_loss, "m") == pytest.approx(SI(between, "m"), rel=1e-9)


def test_colebrook_s_own_uncertainty_is_in_the_results():
    spread = uncertainty.spread_of(Pipe(**COLEBROOK).head_loss(Quantity(18, "L/s"), RHO, MU))
    if spread is None:
        pytest.skip("correlations' uncertainties aren't followed in this run")
    assert uncertainty.spread_of(Pipe(**COLEBROOK).head_loss(at_reynolds(1600), **OIL)) is None


def test_the_steps_find_the_results_again():
    suction, discharge = steel(8, 12, 1.3), steel(112, 10, 3.2)
    line = System(suction, discharge, rho=RHO, mu=MU, static_head=Quantity(12, "m"), pump_after=1, z_pump=Quantity(3, "m"),
                  p_vapor=Quantity(2.34, "kPa")).solve(pump=curve())
    steps = line.steps()
    text = steps.markdown()
    assert "Brent" in text and "operating" in text.lower()
    assert SI(steps.values["h_sys"], "m") == pytest.approx(SI(line.head, "m"), rel=1e-9)
    assert SI(steps.values["Wdot"], "kW") == pytest.approx(SI(line.power, "kW"), rel=1e-9)
    assert SI(steps.values["NPSH"], "m") == pytest.approx(SI(line.NPSH_available, "m"), rel=1e-9)
    branched = System(steel(), Parallel(steel(100, 8, 0), [steel(100, 8, 0), steel(150, 5, 2)]), rho=RHO, mu=MU,
                      pressure_rise=Quantity(50, "kPa")).solve(head=Quantity(30, "m"))
    steps = branched.steps()
    assert "in parallel" in steps.markdown()
    assert SI(steps.values["h_sys"], "m") == pytest.approx(30, rel=1e-8)
    ends = System(steel(), rho=RHO, mu=MU).solve(pump=Pump(shutoff_head=Quantity(40, "m"), max_flow=Quantity(35, "L/s")))
    steps = ends.steps()
    steps.markdown()
    assert SI(steps.values["h_pump"], "m") == pytest.approx(SI(ends.head, "m"), rel=1e-9)
    net = triangle()
    steps = net.steps()
    assert "Hardy Cross" in steps.markdown() and "Newton" in steps.markdown()
    assert SI(steps.values["h_A_B"], "m") == pytest.approx(SI(steps.values["Delta_H"], "m"), rel=1e-8)


def test_each_tool_draws_itself():
    line = System(steel(8, 12, 1.3), Parallel(steel(100, 8, 0), steel(150, 5, 2)), rho=RHO, mu=MU,
                  static_head=Quantity(12, "m"), pump_after=1).solve(pump=curve())
    axes = line.plot()
    assert len(axes.lines) >= 3 and axes.get_xlabel().startswith("Flow")
    closed(axes)
    axes = line.plot_grade_lines()
    # the energy grade line ends at the static head
    assert axes.lines[0].get_ydata()[-1] == pytest.approx(12, rel=1e-9)
    closed(axes)
    closed(System(steel(), rho=RHO, mu=MU).solve(Q=Quantity(18, "L/s")).plot())
    closed(triangle().plot())
    around = Network(rho=RHO, mu=MU).reservoir("A", head=Quantity(20, "m")).junction("B", demand=Quantity(3, "L/s"))
    closed(around.pipe("A", "B", L=Quantity(50, "m"), D=Quantity(5, "cm")).solve().plot())


def test_each_tool_names_the_library_s_formulas_it_rests_on():
    line = System(steel(), steel(), rho=RHO, mu=MU, z_pump=Quantity(1, "m"), p_vapor=Quantity(2.34, "kPa")).solve(pump=curve())
    names = {formula.id.split(".")[-1] for formula in line.formulas}
    assert {"system_head", "head_loss", "churchill_friction_factor", "pipes_in_series", "pump_operating_point", "pump_power",
            "npsh_from_source"} <= names
    assert {formula.id.split(".")[-1] for formula in triangle().formulas} >= {"node_continuity", "loop_head_balance"}
    for name in ("system_head", "pump_operating_point", "pump_curve_parabola", "pumps_in_series", "pumps_in_parallel",
                 "pipes_in_series", "pipes_in_parallel", "npsh_from_source", "energy_grade_line", "hydraulic_grade_line",
                 "node_continuity", "loop_head_balance", "hardy_cross_correction", "pipe_diameter_swamee_jain",
                 "pipe_flow_rate_swamee_jain"):
        assert F.get(f"fluids.{name}").figures, name


def test_a_network_and_a_table_are_worded_for_what_they_hold():
    net = Network(rho=RHO, mu=MU)
    net.reservoir("A", head=Quantity(60, "m"))
    assert repr(net) == "Network(1 place, 0 pipes, not solved)"
    net.junction("B", demand=Quantity(20, "L/s"))
    net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"))
    assert repr(net) == "Network(2 places, 1 pipe, not solved)"
    # a table gives a result as the result prints by itself, with its uncertainty
    line = System(steel(), rho=RHO, mu=MU, static_head=Quantity(12, "m"))
    line.solve(pump=Pump(shutoff_head=Quantity(40, "m"), max_flow=Quantity(40, "L/s")))
    assert f"head = {line.head}" in line.table() and "±" in str(line.head)
    bend = Bend(angle=Quantity(90, "deg"), D_in=Quantity(30, "cm"), D_out=Quantity(20, "cm"), Q=Quantity(0.2, "m^3/s"),
                rho=RHO, p_in=Quantity(150, "kPa").plus_minus(5))
    assert f"force on the bend = {bend.force}" in bend.table() and "±" in str(bend.force)
