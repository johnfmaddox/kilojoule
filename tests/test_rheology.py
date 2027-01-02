"""
kj.rheology: power-law fluids and Bingham plastics, and their flow in a
pipe.

Each is checked against the balance it must satisfy (the velocity across
the pipe adds up to the flow rate; the wall's shear stress balances the
pressure drop), its Newtonian limit, the same thing solved the other way
round, and the formula library's own entries.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from kilojoule import Quantity  # noqa: E402
from kilojoule import formulas as F  # noqa: E402
from kilojoule._uncertainty import _core as uncertainty  # noqa: E402
from kilojoule.pipes import _friction  # noqa: E402
from kilojoule.rheology import Bingham, PipeFlow, PowerLaw  # noqa: E402

D, L = Quantity(5, "cm"), Quantity(20, "m")
AREA = math.pi*0.05**2/4


def SI(value, units=""):
    """A quantity's number in `units`, or its numbers for an array"""
    number = np.asarray(value.to(units).magnitude if hasattr(value, "to") else value, dtype=float)
    return number if number.ndim else float(number)


def gel():
    return PowerLaw(K=Quantity(25, "dPa*s**0.6"), n=Quantity(6, "dimensionless")/10, rho=Quantity(1050, "kg/m^3"))


def mud():
    return Bingham(tau_y=Quantity(8, "Pa"), mu_p=Quantity(20, "mPa*s"), rho=Quantity(1200, "kg/m^3"))


def integral(flow):
    """The flow rate that a flow's velocity profile adds up to, m³/s"""
    r = np.linspace(0, 0.025, 20001)
    return 2*math.pi*np.trapezoid(SI(flow.velocity(Quantity(r, "m")), "m/s")*r, r)


# ------------------------------------------------------------------ the fluids

def test_a_power_law_fluid_s_stress_is_a_power_of_its_shear_rate():
    fluid = gel()
    rate = Quantity(100, "1/s")
    assert SI(fluid.stress(rate), "Pa") == pytest.approx(2.5*100**0.6)
    assert SI(fluid.apparent_viscosity(rate), "Pa*s") == pytest.approx(2.5*100**-0.4)
    assert SI(fluid.stress(rate), "Pa") == pytest.approx(SI(F.power_law_fluid(K=fluid.K_stress, gamma_dot=rate, n=0.6), "Pa"))
    # the consistency index is taken in Pa s^n or as a stress at 1/s: one fluid
    for K in (Quantity(2.5, "Pa"), Quantity(2.5, "Pa*s**0.6")):
        same = PowerLaw(K=K, n=0.6, rho=Quantity(1050, "kg/m^3"))
        assert SI(same.stress(rate), "Pa") == pytest.approx(2.5*100**0.6) and SI(same.K_stress, "Pa") == pytest.approx(2.5)
    with pytest.raises(ValueError, match="positive"):
        PowerLaw(K=Quantity(2.5, "Pa"), n=0, rho=Quantity(1050, "kg/m^3"))
    # an input that has units is a quantity: a plain number could be in any
    with pytest.raises(TypeError, match="given as a quantity"):
        PowerLaw(K=2.5, n=0.6, rho=Quantity(1050, "kg/m^3"))
    with pytest.raises(TypeError, match="given as a quantity"):
        PipeFlow(fluid, D=0.05, L=L)


def test_a_bingham_plastic_s_stress_is_its_yield_stress_and_a_viscous_part():
    fluid = mud()
    rate = Quantity(100, "1/s")
    assert SI(fluid.stress(rate), "Pa") == pytest.approx(10) and SI(fluid.apparent_viscosity(rate), "Pa*s") == pytest.approx(0.1)
    assert SI(F.bingham_plastic(tau_y=fluid.tau_y, mu_p=fluid.mu_p, gamma_dot=rate), "Pa") == pytest.approx(10)
    with pytest.raises(TypeError, match="PowerLaw"):
        PipeFlow("water", D=D, L=L)


# ------------------------------------------------------------- power law flow

def test_a_power_law_fluid_s_laminar_flow_is_the_exact_solution():
    flow = PipeFlow(gel(), D=D, L=L).solve(Q=Quantity(2, "L/s"))
    V = 0.002/AREA
    dp = 4*2.5*20/0.05*(8*V/0.05*(3*0.6 + 1)/(4*0.6))**0.6
    assert flow.regime == "laminar" and SI(flow.V, "m/s") == pytest.approx(V)
    assert SI(flow.pressure_drop, "Pa") == pytest.approx(dp, rel=1e-10)
    assert SI(flow.f)*SI(flow.Re) == pytest.approx(64) and SI(flow.wall_shear_stress, "Pa") == pytest.approx(0.05*dp/(4*20))
    # the shear stress at the wall is the fluid's, at the wall's shear rate
    assert SI(gel().stress(flow.wall_shear_rate), "Pa") == pytest.approx(SI(flow.wall_shear_stress, "Pa"), rel=1e-9)
    assert SI(flow.head_loss, "m") == pytest.approx(dp/(1050*9.80665))
    # the library's entries, and the velocity across the pipe
    fluid = gel()
    assert SI(F.metzner_reed_reynolds_number(rho=fluid.rho, V=flow.V, D=D, K=fluid.K_stress, n=0.6)) == pytest.approx(SI(flow.Re))
    assert SI(F.power_law_pipe_pressure_drop(K=fluid.K_stress, L=L, D=D, V=flow.V, n=0.6), "Pa") == pytest.approx(dp, rel=1e-9)
    assert integral(flow) == pytest.approx(0.002, rel=1e-6)
    assert SI(flow.velocity(Quantity(0, "mm")), "m/s") == pytest.approx(V*(3*0.6 + 1)/(0.6 + 1))
    assert SI(flow.velocity(Quantity(25, "mm")), "m/s") == pytest.approx(0, abs=1e-12)
    assert SI(F.power_law_velocity_profile(V=flow.V, n=0.6, r=Quantity(1, "cm"), R=Quantity(2.5, "cm")), "m/s") == pytest.approx(
        SI(flow.velocity(Quantity(1, "cm")), "m/s"))
    # the other way round
    assert SI(PipeFlow(gel(), D=D, L=L).solve(pressure_drop=flow.pressure_drop).Q, "L/s") == pytest.approx(2, rel=1e-9)
    with pytest.raises(ValueError, match="radius is from 0"):
        flow.velocity(Quantity(3, "cm"))
    with pytest.raises(AttributeError, match="Bingham plastic's"):
        flow.plug_radius


def test_a_newtonian_fluid_is_a_power_law_fluid_with_an_index_of_1():
    water = PowerLaw(K=Quantity(1, "mPa*s"), n=1, rho=Quantity(998, "kg/m^3"))
    slow = PipeFlow(water, D=D, L=L).solve(Q=Quantity(50, "mL/s"))
    V = 50e-6/AREA
    assert slow.regime == "laminar" and SI(slow.Re) == pytest.approx(998*V*0.05/1e-3)
    assert SI(slow.pressure_drop, "Pa") == pytest.approx(32*1e-3*20*V/0.05**2, rel=1e-9)     # Hagen-Poiseuille
    assert SI(slow.velocity(Quantity(0, "mm")), "m/s") == pytest.approx(2*V)
    fast = PipeFlow(water, D=D, L=L).solve(Q=Quantity(2, "L/s"))
    # Dodge and Metzner's equation is von Karman's there, which the all-regime friction factor is close to
    assert fast.regime == "turbulent" and SI(fast.f) == pytest.approx(_friction(SI(fast.Re), 0.0), rel=0.02)
    with pytest.raises(ValueError, match="turbulent"):
        fast.velocity(Quantity(1, "cm"))
    with pytest.raises(ValueError, match="turbulent"):
        fast.plot()


def test_a_power_law_fluid_s_turbulent_flow_is_dodge_and_metzner_s():
    flow = PipeFlow(gel(), D=D, L=L).solve(Q=Quantity(20, "L/s"))
    assert flow.regime == "turbulent" and SI(flow.Re) > 2100
    f_F = SI(F.dodge_metzner_friction_factor(Re_MR=SI(flow.Re), n=0.6))
    assert SI(flow.f) == pytest.approx(4*f_F, rel=1e-9)
    assert 1/math.sqrt(f_F) == pytest.approx(4/0.6**0.75*math.log10(SI(flow.Re)*f_F**0.7) - 0.4/0.6**1.2, rel=1e-9)
    assert SI(flow.pressure_drop, "Pa") == pytest.approx(SI(flow.f)*20/0.05*1050*SI(flow.V, "m/s")**2/2, rel=1e-9)
    assert SI(PipeFlow(gel(), D=D, L=L).solve(pressure_drop=flow.pressure_drop).Q, "L/s") == pytest.approx(20, rel=1e-8)
    # the correlation's own uncertainty is in the pressure drop
    assert uncertainty.spread_of(flow.pressure_drop) is not None
    assert uncertainty.spread_of(PipeFlow(gel(), D=D, L=L).solve(Q=Quantity(2, "L/s")).pressure_drop) is None
    steps = flow.steps()
    assert "Dodge and Metzner" in steps.markdown()
    assert SI(steps.values["Delta_p"], "Pa") == pytest.approx(SI(flow.pressure_drop, "Pa"), rel=1e-8)


# ---------------------------------------------------------------- Bingham flow

def test_a_bingham_plastic_flows_with_a_plug():
    flow = PipeFlow(mud(), D=D, L=L).solve(pressure_drop=Quantity(20, "kPa"))
    wall = 0.05*20e3/(4*20)
    x = 8/wall
    Q = math.pi*0.025**4*20e3/(8*0.02*20)*(1 - 4*x/3 + x**4/3)
    assert SI(flow.wall_shear_stress, "Pa") == pytest.approx(wall) and SI(flow.Q, "m^3/s") == pytest.approx(Q, rel=1e-10)
    assert SI(flow.plug_radius, "m") == pytest.approx(x*0.025) and SI(flow.hedstrom_number) == pytest.approx(1200*0.05**2*8/0.02**2)
    assert integral(flow) == pytest.approx(Q, rel=1e-6)
    assert SI(flow.velocity(Quantity(0, "mm")), "m/s") == pytest.approx(SI(flow.plug_velocity, "m/s"))
    assert SI(flow.velocity(flow.plug_radius), "m/s") == pytest.approx(SI(flow.plug_velocity, "m/s"))
    assert SI(flow.Re) == pytest.approx(1200*Q/AREA*0.05/0.02) and flow.regime == "laminar"
    # the library's entries
    assert SI(F.buckingham_reiner(D=D, Delta_p=Quantity(20, "kPa"), mu_p=mud().mu_p, L=L, tau_y=mud().tau_y,
                                  tau_w=flow.wall_shear_stress), "m^3/s") == pytest.approx(Q, rel=1e-9)
    assert SI(F.bingham_plug_radius(tau_y=mud().tau_y, L=L, Delta_p=Quantity(20, "kPa")), "m") == pytest.approx(x*0.025)
    assert SI(F.hedstrom_number(rho=mud().rho, D=D, tau_y=mud().tau_y, mu_p=mud().mu_p)) == pytest.approx(SI(flow.hedstrom_number))
    # the other way round, and the laminar limit
    assert SI(PipeFlow(mud(), D=D, L=L).solve(Q=flow.Q).pressure_drop, "kPa") == pytest.approx(20, rel=1e-9)
    x_c = SI(F.bingham_critical_yield_ratio(He=SI(flow.hedstrom_number)))
    assert 16800*x_c/(1 - x_c)**3 == pytest.approx(SI(flow.hedstrom_number), rel=1e-8)
    assert SI(flow.critical_reynolds) == pytest.approx(SI(F.bingham_laminar_reynolds(He=SI(flow.hedstrom_number), x=x_c)), rel=1e-8)
    # the Reynolds number at a yield ratio is the Buckingham-Reiner equation's
    assert SI(F.bingham_laminar_reynolds(He=SI(flow.hedstrom_number), x=x)) == pytest.approx(SI(flow.Re), rel=1e-9)


def test_a_bingham_plastic_s_flow_has_its_limits():
    pipe = PipeFlow(mud(), D=D, L=L)
    with pytest.raises(ValueError, match="doesn't move the plastic"):
        pipe.solve(pressure_drop=Quantity(10, "kPa"))
    with pytest.raises(ValueError, match="isn't laminar"):
        pipe.solve(pressure_drop=Quantity(30, "kPa"))
    with pytest.raises(TypeError, match="flow rate"):
        pipe.solve()
    with pytest.raises(AttributeError, match="solve the flow first"):
        PipeFlow(mud(), D=D, L=L).Q
    # without a yield stress to speak of, the limit is the Newtonian one
    thin = Bingham(tau_y=Quantity(1, "uPa"), mu_p=Quantity(20, "mPa*s"), rho=Quantity(1200, "kg/m^3"))
    assert SI(PipeFlow(thin, D=D, L=L).solve(Q=Quantity(1, "L/s")).critical_reynolds) == pytest.approx(2100, rel=1e-3)


# ---------------------------------------------- uncertainty, steps, plots, sources

def test_an_uncertain_value_is_followed_into_every_result():
    rough = PowerLaw(K=Quantity(2.5, "Pa*s**0.6", uncertainty=0.2), n=0.6, rho=Quantity(1050, "kg/m^3"))
    flow = PipeFlow(rough, D=D, L=L).solve(Q=Quantity(2, "L/s"))
    for value in (flow.pressure_drop, flow.Re, flow.wall_shear_stress, rough.stress(Quantity(100, "1/s")), rough.K_stress):
        assert uncertainty.spread_of(value) is not None
    assert uncertainty.spread_of(flow.V) is None
    thick = Bingham(tau_y=Quantity(8.0, "Pa", uncertainty=1), mu_p=Quantity(20, "mPa*s"), rho=Quantity(1200, "kg/m^3"))
    slow = PipeFlow(thick, D=D, L=L).solve(pressure_drop=Quantity(20, "kPa"))
    assert uncertainty.spread_of(slow.Q) is not None and uncertainty.spread_of(slow.plug_radius) is not None


def test_the_steps_find_the_results_again():
    flow = PipeFlow(gel(), D=D, L=L).solve(Q=Quantity(2, "L/s"))
    steps = flow.steps()
    assert "exact solution" in steps.markdown()
    assert SI(steps.values["Delta_p"], "Pa") == pytest.approx(SI(flow.pressure_drop, "Pa"), rel=1e-8)
    assert SI(steps.values["Re_MR"]) == pytest.approx(SI(flow.Re), rel=1e-8)
    other = PipeFlow(gel(), D=D, L=L).solve(pressure_drop=Quantity(90, "kPa")).steps()
    assert "solved for the velocity" in other.markdown() and SI(other.values["Delta_p"], "kPa") == pytest.approx(90, rel=1e-8)
    for solved in (PipeFlow(mud(), D=D, L=L).solve(pressure_drop=Quantity(20, "kPa")), PipeFlow(mud(), D=D, L=L).solve(Q=Quantity(1.5, "L/s"))):
        steps = solved.steps()
        assert "plug" in steps.markdown() and SI(steps.values["Vdot"], "L/s") == pytest.approx(SI(solved.Q, "L/s"), rel=1e-8)
        assert SI(steps.values["r_p"], "mm") == pytest.approx(SI(solved.plug_radius, "mm"), rel=1e-8)
        assert SI(steps.values["Re_c"]) == pytest.approx(SI(solved.critical_reynolds), rel=1e-8)


def test_each_flow_draws_itself_and_names_its_formulas():
    for flow in (PipeFlow(gel(), D=D, L=L).solve(Q=Quantity(2, "L/s")), PipeFlow(mud(), D=D, L=L).solve(pressure_drop=Quantity(20, "kPa"))):
        axes = flow.plot()
        assert axes.get_xlabel().startswith("Velocity") and "regime" in flow.table()
        plt.close(axes.figure)
    names = lambda flow: {formula.id.split(".")[-1] for formula in flow.formulas}  # noqa: E731
    assert {"metzner_reed_reynolds_number", "power_law_pipe_pressure_drop"} <= names(PipeFlow(gel(), D=D, L=L).solve(Q=Quantity(2, "L/s")))
    assert {"dodge_metzner_friction_factor"} <= names(PipeFlow(gel(), D=D, L=L).solve(Q=Quantity(20, "L/s")))
    assert {"buckingham_reiner", "bingham_critical_yield_ratio"} <= names(PipeFlow(mud(), D=D, L=L).solve(pressure_drop=Quantity(20, "kPa")))
    for name in ("power_law_fluid", "metzner_reed_reynolds_number", "power_law_pipe_pressure_drop", "power_law_velocity_profile",
                 "dodge_metzner_friction_factor", "bingham_plastic", "buckingham_reiner", "bingham_plug_radius", "hedstrom_number",
                 "bingham_critical_yield_ratio", "bingham_laminar_reynolds", "pipe_bend_force_x", "pipe_bend_force_y"):
        assert F.get(f"fluids.{name}").figures, name


def test_the_velocity_across_the_pipe_has_the_uncertainty_of_the_flow():
    uncertain = Bingham(tau_y=Quantity(8, "Pa"), mu_p=Quantity(20, "mPa*s").plus_minus("5 %"), rho=Quantity(1200, "kg/m^3"))
    slurry = PipeFlow(uncertain, D=Quantity(5, "cm"), L=Quantity(20, "m")).solve(pressure_drop=Quantity(20, "kPa"))
    axis, plug = slurry.velocity(Quantity(0, "mm")), slurry.plug_velocity
    assert SI(axis, "m/s") == pytest.approx(SI(plug, "m/s"))
    assert uncertainty.spread_of(axis).size() == pytest.approx(uncertainty.spread_of(plug).size(), rel=1e-6)
    across = slurry.velocity(Quantity([0, 10, 20, 25], "mm"))
    assert np.all(uncertainty.spread_of(across).size()[:3] > 0)
    flow = PipeFlow(gel(), D=Quantity(5, "cm"), L=Quantity(20, "m")).solve(Q=Quantity(2, "L/s").plus_minus(0.1))
    axis = flow.velocity(Quantity(0, "cm"))
    # the profile's shape is fixed by n, so the axis has the mean velocity's relative uncertainty
    assert uncertainty.spread_of(axis).size()/SI(axis, "m/s") == pytest.approx(0.1/2, rel=1e-6)
    exact = PipeFlow(mud(), D=Quantity(5, "cm"), L=Quantity(20, "m")).solve(pressure_drop=Quantity(20, "kPa"))
    assert uncertainty.spread_of(exact.velocity(Quantity(0, "mm"))) is None
    assert f"pressure drop = {flow.pressure_drop}" in flow.table() and "±" in str(flow.pressure_drop)
